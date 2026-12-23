"""Shared helpers for the CroPI regional-extraction scripts (s01, s02).

Purpose
-------
Both extraction scripts walk the same gridded inputs (zone label rasters, CroPI
rasters, seasonal cultivation area, GGCP10 production and harvested area,
production-weighting snapshots) and aggregate them to the same analysis scales.
This module holds that shared machinery so ``s01_extract_quarterly_stats.py``
and ``s02_extract_annual_stats.py`` differ only in the aggregation window they
apply (independent quarter vs. cumulative quarters) and in the extra columns
they report.

Design notes
------------
Aggregation is a streaming single pass over the inputs rather than a cache of
every raster in memory. Pixels are grouped once per scale by stably sorting the
zone label raster, so one region's values can be sliced out of any input with a
single gather instead of a full-grid boolean mask. The gather keeps ascending
raster order within every zone, which is the order a boolean mask returns, so
sums and weighted means are identical to the direct ``array[mask]`` formulation.

Statistical definitions are preserved unchanged: regional totals sum strictly
positive grid cells only; CroPI is aggregated twice (weighted by seasonal
cultivation area and by historical production of the latest snapshot year not
after the target year); the production anomaly index (PAI) divides observed
production by a linear yield trend fitted over the full production period
multiplied by the mean harvested area of the preceding five years.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from sklearn.linear_model import LinearRegression

LOGGER = logging.getLogger(__name__)

# Pixel filters available for the per-region sums. ``none`` is the setting under
# which the published regional tables were produced; the remaining methods are
# kept so alternative filter variants can be reproduced for sensitivity work.
FILTER_METHODS = ("none", "iqr", "modified_zscore", "percentile")
FILTER_IQR_FACTOR = 3.0
FILTER_ZSCORE_THRESHOLD = 3.5

# GGCP10 production is stored in thousand tonnes.
PRODUCTION_TO_MT = 1000.0

# Length of the reference window used for the expected-production denominator.
AREA_REFERENCE_YEARS = 5

MIN_TREND_YEARS = 3


# ---------------------------------------------------------------------------
# Raster reading
# ---------------------------------------------------------------------------
def read_band(path: str | Path) -> np.ndarray | None:
    """Read band 1 of ``path`` exactly as stored, or return ``None`` if absent."""
    path = Path(path)
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        return src.read(1)


def read_profile(path: str | Path) -> dict[str, Any]:
    """Return the rasterio profile of ``path``."""
    with rasterio.open(path) as src:
        return dict(src.profile)


def fill_nan(arr: np.ndarray) -> np.ndarray:
    """Replace NaN by zero, preserving the array dtype."""
    return np.nan_to_num(arr, nan=0.0)


# ---------------------------------------------------------------------------
# Configuration access
# ---------------------------------------------------------------------------
# ``cropi_lib.config.Config`` stores the configuration file path on the same
# attribute name as its path-resolving method, which makes ``cfg.path(...)``,
# ``cfg.input_file(...)``, ``cfg.out(...)`` and ``cfg.scale(...)`` unusable.
# The shared library is import-only, so the helpers below reimplement the same
# resolution on top of the working accessors (``get``/``resolve``/``fmt``).
def config_path(cfg, dotted_key: str) -> Path:
    """Resolve a configured path, relative to the configuration directory."""
    value = cfg.get(dotted_key)
    if value is None:
        raise KeyError(f"Missing configuration key: {dotted_key}")
    return cfg.resolve(value)


def input_path(cfg, dataset_key: str, pattern_key: str = "pattern", **kwargs) -> Path:
    """Resolve one configured input file."""
    base = config_path(cfg, f"{dataset_key}.dir")
    pattern = cfg.get(f"{dataset_key}.{pattern_key}")
    return base / cfg.fmt(pattern, **kwargs)


def output_path(cfg, *parts: str) -> Path:
    """Resolve a path below ``outputs.dir`` and create its directory."""
    target = config_path(cfg, "outputs.dir").joinpath(*parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


# Published scale identifiers. The GAEZ zones are labelled by their analysis
# name in the manuscript tables; the package uses the shorter configuration key.
SCALE_LABELS = {"gaez": "aez_gaez"}


def scale_label(scale: str) -> str:
    """Published name of an aggregation scale, as used in the output tables."""
    return SCALE_LABELS.get(scale, scale)


def scale_paths(cfg, name: str) -> dict[str, Any]:
    """Absolute zone raster and boundary paths plus field names for one scale."""
    info = dict(cfg.get(f"zones.scales.{name}", {}))
    zone_dir = config_path(cfg, "zones.dir")
    for key in ("zone_raster", "boundaries", "map_boundaries"):
        if key in info:
            value = Path(info[key])
            info[key] = value if value.is_absolute() else zone_dir / value
    return info


# ---------------------------------------------------------------------------
# Region definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Region:
    """One analysis region carried by the zone boundary layer."""

    code: int
    name: str | None
    hemisphere: str | None


def load_regions(cfg, scale: str) -> list[Region]:
    """Load region codes, names and hemispheres for one aggregation scale.

    Feature order follows the boundary file, which fixes the row order of the
    output tables. A code that occurs more than once keeps its first position
    but takes the attributes of its last occurrence, matching the dictionary
    semantics of the original extraction.
    """
    import geopandas as gpd
    import pandas as pd

    info = scale_paths(cfg, scale)
    code_field = info["code_field"]
    name_field = info["name_field"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = gpd.read_file(info["boundaries"], columns=[code_field, name_field])
        if frame.crs is not None and not frame.crs.is_geographic:
            frame = frame.to_crs(4326)
        # Centroids are taken in decimal degrees; the hemisphere split only
        # needs the sign of the latitude.
        latitudes = frame.geometry.centroid.y.to_numpy()

    ordered: dict[int, Region] = {}
    for raw_code, raw_name, lat in zip(frame[code_field].to_numpy(),
                                       frame[name_field].to_numpy(),
                                       latitudes):
        try:
            code = int(raw_code)
        except (TypeError, ValueError):
            continue
        name = None if pd.isna(raw_name) else raw_name
        ordered[code] = Region(code=code, name=name, hemisphere="NH" if float(lat) >= 0 else "SH")
    return list(ordered.values())


class ZoneIndex:
    """Pixel grouping of a single-band zone label raster.

    ``order`` sorts every pixel by zone code with a stable sort, so the pixels of
    one zone become contiguous and, inside the zone, keep ascending raster order
    - the order a boolean mask would return them in.
    """

    def __init__(self, label_path: str | Path):
        labels = read_band(label_path)
        if labels is None:
            raise FileNotFoundError(f"Zone raster not found: {label_path}")
        labels = np.asarray(labels)
        self.shape = labels.shape
        flat = labels.ravel()
        self.order = np.argsort(flat, kind="stable")
        codes, starts, counts = np.unique(flat[self.order], return_index=True, return_counts=True)
        self.spans: dict[int, tuple[int, int]] = {
            int(code): (int(start), int(start) + int(count))
            for code, start, count in zip(codes, starts, counts)
        }

    @property
    def codes(self) -> list[int]:
        """Zone codes present in the raster, ascending."""
        return list(self.spans)

    def has(self, code: int) -> bool:
        return code in self.spans

    def gather(self, arr: np.ndarray) -> np.ndarray:
        """Flatten ``arr`` and reorder it to the zone-sorted pixel layout."""
        return np.take(np.asarray(arr).ravel(), self.order)


def active_regions(regions: Sequence[Region], index: ZoneIndex) -> list[Region]:
    """Regions of the boundary layer that contain at least one raster cell."""
    return [region for region in regions if index.has(region.code)]


# ---------------------------------------------------------------------------
# Per-region reductions
# ---------------------------------------------------------------------------
def filtered_sum(values: np.ndarray, method: str = "none",
                 iqr_factor: float = FILTER_IQR_FACTOR,
                 zscore_threshold: float = FILTER_ZSCORE_THRESHOLD) -> tuple[float, int]:
    """Sum of strictly positive values in ``values`` after optional outlier removal.

    Non-positive and missing entries are dropped before summing, so no-data
    cells never enter a regional total.
    """
    if method not in FILTER_METHODS:
        raise ValueError(f"Unknown pixel filter: {method!r}. Expected one of {FILTER_METHODS}.")
    valid = values[values > 0]
    if valid.size == 0:
        return 0.0, 0
    if method == "none":
        return np.sum(valid), int(valid.size)
    if method == "iqr":
        q1, q3 = np.percentile(valid, 25), np.percentile(valid, 75)
        iqr = q3 - q1
        keep = (valid >= q1 - iqr_factor * iqr) & (valid <= q3 + iqr_factor * iqr)
    elif method == "modified_zscore":
        median = np.median(valid)
        mad = np.median(np.abs(valid - median))
        if mad == 0:
            return np.sum(valid), int(valid.size)
        keep = np.abs(0.6745 * (valid - median) / mad) < zscore_threshold
    else:  # percentile
        low, high = np.percentile(valid, 2), np.percentile(valid, 98)
        keep = (valid >= low) & (valid <= high)
    kept = valid[keep]
    return np.sum(kept), int(kept.size)


def region_sums(gathered: np.ndarray, spans: dict[int, tuple[int, int]],
                method: str = "none") -> dict[int, float]:
    """Filtered sum for every region of a zone-sorted array."""
    return {code: filtered_sum(gathered[start:end], method)[0]
            for code, (start, end) in spans.items()}


def region_weighted_mean(values: np.ndarray, weights: np.ndarray,
                         spans: dict[int, tuple[int, int]]) -> dict[int, float]:
    """Regional mean of ``values`` weighted by ``weights`` (same pixel layout).

    Non-positive values count as missing and only cells with a strictly positive
    weight contribute. Regions whose weights vanish yield NaN.
    """
    out: dict[int, float] = {}
    for code, (start, end) in spans.items():
        value = values[start:end].copy()
        value[value <= 0] = np.nan
        weight = weights[start:end]
        valid = (~np.isnan(value)) & (weight > 0)
        total_weight = np.sum(weight[valid])
        out[code] = np.nan if total_weight == 0 else np.sum(value[valid] * weight[valid]) / total_weight
    return out


# ---------------------------------------------------------------------------
# Input table assembly
# ---------------------------------------------------------------------------
def snapshot_year(target_year: int, snapshot_years: Sequence[int]) -> int | None:
    """Latest production-weighting snapshot year not after ``target_year``."""
    eligible = [year for year in snapshot_years if year <= target_year]
    return max(eligible) if eligible else None


def production_tables(cfg, index: ZoneIndex, crops: Sequence[str], years: Sequence[int],
                      method: str = "none") -> tuple[dict[int, dict[int, float]],
                                                      dict[int, dict[int, float]]]:
    """Regional production and harvested-area totals for every crop-year.

    Returns ``({year: {code: total}}, {year: {code: total}})``. Crop totals are
    accumulated in the configured crop order, which is the order in which the
    regional series are built.
    """
    production: dict[int, dict[int, float]] = {year: {} for year in years}
    harvested: dict[int, dict[int, float]] = {year: {} for year in years}
    for year in years:
        for crop in crops:
            _accumulate(cfg, index, "data.ggcp10_production", year, crop, production[year], method)
            _accumulate(cfg, index, "data.ggcp10_harvested_area", year, crop, harvested[year], method)
    return production, harvested


def _accumulate(cfg, index: ZoneIndex, dataset: str, year: int, crop: str,
                totals: dict[int, float], method: str) -> None:
    """Add the regional totals of one crop-year raster of ``dataset`` to ``totals``."""
    arr = read_band(input_path(cfg, dataset, year=year, crop=crop))
    if arr is None:
        LOGGER.warning("Missing %s raster for %s %s", dataset, crop, year)
        return
    for code, total in region_sums(index.gather(arr), index.spans, method).items():
        totals[code] = totals.get(code, 0.0) + total


def yield_potential_arrays(cfg, index: ZoneIndex, crops: Sequence[str],
                           snapshot_years: Sequence[int]) -> dict[int, np.ndarray]:
    """Historical production weight per snapshot year, in the sorted pixel layout.

    The four crop production rasters of a snapshot year are summed cell by cell
    and the result is reordered once, so the per-region weights are the exact
    pixel values of the summed grid.
    """
    weights: dict[int, np.ndarray] = {}
    for year in snapshot_years:
        total: np.ndarray | None = None
        for crop in crops:
            arr = read_band(input_path(cfg, "data.production_weighting_snapshots", year=year, crop=crop))
            if arr is None:
                LOGGER.warning("Missing weighting snapshot for %s %s", crop, year)
                continue
            filled = fill_nan(arr)
            # The snapshot grids carry large sentinel values, so the cell-wise
            # sum can exceed the float32 range; such cells end up with an
            # infinite weight and are dropped by the weighted mean below.
            with np.errstate(over="ignore"):
                total = filled if total is None else total + filled
        if total is None:
            LOGGER.warning("No weighting snapshot rasters found for %s", year)
            continue
        weights[int(year)] = index.gather(total)
        del total
    return weights


def cropland_stats(cfg, index: ZoneIndex, regions: Sequence[Region]) -> dict[int, dict[str, float]]:
    """Cropland cell count and cropland fraction per region.

    The static cropland mask is compared against the value 1 cell by cell;
    the fraction divides by every cell the region occupies in the zone raster.
    """
    mask = read_band(config_path(cfg, "zones.dir") / cfg.get("zones.cropland_mask"))
    if mask is None:
        raise FileNotFoundError("Cropland mask raster not found")
    gathered = index.gather(mask)
    stats: dict[int, dict[str, float]] = {}
    for region in regions:
        start, end = index.spans[region.code]
        cells = end - start
        cropland = int(np.sum(gathered[start:end] == 1))
        stats[region.code] = {
            "Cropland_Area_Pixels": cropland,
            "Cropland_Fraction": float(cropland / cells) if cells > 0 else 0.0,
        }
    return stats


# ---------------------------------------------------------------------------
# Regional series and the production anomaly index
# ---------------------------------------------------------------------------
def regional_series(code: int, production: dict[int, dict[int, float]],
                    harvested: dict[int, dict[int, float]],
                    years: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Production (Mt) and harvested-area series for one region."""
    prod = np.array([production[year].get(code, np.nan) / PRODUCTION_TO_MT for year in years])
    area = np.array([harvested[year].get(code, np.nan) for year in years])
    return prod, area


def fit_yield_trend(years: Sequence[int], production: np.ndarray,
                    area: np.ndarray) -> np.ndarray | None:
    """Linear trend of yield (production / harvested area) over ``years``.

    Returns the trend yield predicted for every year of the period, or ``None``
    when fewer than three years carry a usable observation.
    """
    year_values = np.asarray(list(years))
    usable = (area > 0) & (~np.isnan(production))
    if int(np.sum(usable)) < MIN_TREND_YEARS:
        return None
    yields = production[usable] / area[usable]
    model = LinearRegression()
    model.fit(year_values[usable].reshape(-1, 1), yields)
    return model.predict(year_values.reshape(-1, 1))


def expected_production(trend_yield: np.ndarray, area: np.ndarray,
                        position: int) -> tuple[float, float]:
    """Mean harvested area of the reference window and the expected production.

    ``position`` is the index of the target year inside the production period;
    the first five years average everything available up to and including the
    year, later years average the five preceding years.
    """
    if position < AREA_REFERENCE_YEARS:
        reference_area = np.nanmean(area[:position + 1])
    else:
        reference_area = np.nanmean(area[position - AREA_REFERENCE_YEARS:position])
    trend = trend_yield[position]
    return reference_area, trend * reference_area
