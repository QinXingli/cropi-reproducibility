#!/usr/bin/env python3
"""VCIx-only sensitivity of the CroPI–PAI relationship (Fig. S1).

Purpose
-------
CroPI combines the vegetation condition index (VCIx) with the cropped-area
likelihood (CALF). This script measures the sensitivity of the CroPI–PAI
association to the extent component by fixing CALF at 1.0 (``VCIx-only``),
aggregating the result like the operational product and comparing its pooled
correlations with those of the full index.

Construction
------------
1. Quarterly VCIx-only CroPI per grid cell:
   ``(A_rf*a_rf*VCIx_rf + A_ir*a_ir*VCIx_ir) / (A_rf*a_rf + A_ir*a_ir)``
   with ``a_rf = 1.0``, ``a_ir = 1.5`` and VCIx values outside ``(0, 2]`` discarded.
2. Annual rolling value per quarter: cumulative seasonal-area weighted mean of the
   quarterly fields, identical to the operational aggregation.
3. Zone aggregation: production-weighted mean over each GAEZ zone, using the
   multi-crop production snapshot of the latest snapshot year not after the target
   year.
4. Inner merge with the annual regional statistics and Pearson/Spearman
   correlations per quarter on production anomalies in ``(0, 5)``.

Inputs (config keys)
--------------------
``data.vcix_indicators``            VCIx and area rasters per year and quarter
    (upstream archive; optional when the packaged regional table is used).
``data.vcix_only_regional``         Packaged zone-year VCIx-only CroPI table,
    derived from the upstream indicator archive. Used automatically when the
    upstream indicators are not configured (release-boundary default).
``data.seasonal_cultivation_area``  seasonal cultivation-area weights.
``data.production_weighting_snapshots``  multi-crop production snapshots.
``zones.scales.gaez.zone_raster``   zone identifier raster.
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``gaez_annual.csv`` - annual regional statistics for the full-index side.

Outputs
-------
``outputs/vcix_sensitivity/vcix_only_regional.csv``
    Zone-level VCIx-only CroPI per year and quarter (intermediate product).
``outputs/vcix_sensitivity/stats.csv``
    Correlation comparison per quarter (published layout).
``outputs/vcix_sensitivity/comparison.csv``
    Merged observation table used for the correlations.

Manuscript items
----------------
Fig. S1: Q4 pooled Pearson r = 0.42918 for full CroPI and 0.33219 for
VCIx-only CroPI (relative reduction 22.598%). The comparison measures the
sensitivity of the pooled correlation to the extent component.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s09_vcix_sensitivity")

ALPHA_RF = 1.0
ALPHA_IR = 1.5
VCIX_MAX = 2.0
PAI_LOWER, PAI_UPPER = 0.0, 5.0
MIN_OBSERVATIONS = 10


def output_path(cfg: Config, *parts: str) -> Path:
    """Absolute output path (parent directories created)."""
    path = cfg.resolve(cfg.get("outputs.dir")).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def regional_stats_dir(cfg: Config) -> Path:
    """Directory holding the regenerated regional statistics tables."""
    override = cfg.get("data.regional_stats")
    if override:
        return cfg.resolve(override)
    return cfg.resolve(cfg.get("outputs.dir")) / "regional_stats"


def input_file(cfg: Config, dataset_key: str, pattern_key: str = "pattern",
               **kwargs: object) -> Path:
    """Resolve one configured input file (local equivalent of Config.input_file)."""
    base = cfg.resolve(cfg.get(f"{dataset_key}.dir"))
    pattern = cfg.get(f"{dataset_key}.{pattern_key}")
    return base / cfg.fmt(pattern, **kwargs)


def zone_raster_path(cfg: Config) -> Path:
    """Absolute path of the GAEZ zone identifier raster."""
    scale = cfg.get("zones.scales.gaez", {})
    return cfg.resolve(cfg.get("zones.dir")) / scale["zone_raster"]


def read_raster(path: Path) -> np.ndarray | None:
    """Read band 1 as a float32 array (NoData kept as stored); None if missing."""
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def vcix_only_quarterly(cfg: Config, year: int, quarter: int) -> np.ndarray | None:
    """VCIx-only CroPI field for one year and quarter."""
    base_setting = cfg.get("data.vcix_indicators.dir")
    if base_setting is None:
        raise KeyError("Configuration key 'data.vcix_indicators' is required by the "
                       "VCIx-only sensitivity step; provide the VCIx/area rasters "
                       "or rerun with --reuse-regional on a packaged regional table.")
    base = cfg.resolve(base_setting)
    patterns = cfg.get("data.vcix_indicators", {})
    paths = {key: base / cfg.fmt(patterns[key], year=year, quarter=quarter)
             for key in ("vcix_rainfed_pattern", "vcix_irrigation_pattern",
                         "area_rainfed_pattern", "area_irrigation_pattern")}
    fields = {key: read_raster(path) for key, path in paths.items()}
    vcix_rf = fields["vcix_rainfed_pattern"]
    area_rf = fields["area_rainfed_pattern"]
    if vcix_rf is None or area_rf is None:
        return None

    vcix_rf = np.nan_to_num(vcix_rf, nan=0.0)
    area_rf = np.nan_to_num(area_rf, nan=0.0)
    vcix_rf = np.where((vcix_rf > 0) & (vcix_rf <= VCIX_MAX), vcix_rf, 0.0)

    numerator = area_rf * ALPHA_RF * vcix_rf
    denominator = area_rf * ALPHA_RF

    vcix_ir = fields["vcix_irrigation_pattern"]
    area_ir = fields["area_irrigation_pattern"]
    if vcix_ir is not None and area_ir is not None:
        vcix_ir = np.nan_to_num(vcix_ir, nan=0.0)
        area_ir = np.nan_to_num(area_ir, nan=0.0)
        vcix_ir = np.where((vcix_ir > 0) & (vcix_ir <= VCIX_MAX), vcix_ir, 0.0)
        numerator = numerator + area_ir * ALPHA_IR * vcix_ir
        denominator = denominator + area_ir * ALPHA_IR

    return np.where(denominator > 0, numerator / denominator, 0.0).astype(np.float32)


def seasonal_weight(cfg: Config, year: int, quarter: int) -> np.ndarray | None:
    """Seasonal cultivation-area weight for one quarter (negatives clipped to 0)."""
    path = input_file(cfg, "data.seasonal_cultivation_area", year=year, season=quarter)
    weights = read_raster(path)
    if weights is None:
        return None
    return np.maximum(np.nan_to_num(weights, nan=0.0), 0.0)


def annual_rolling(quarterly: dict[int, np.ndarray], cfg: Config,
                   year: int) -> dict[int, np.ndarray]:
    """Cumulative seasonal-area weighted annual value per quarter."""
    annual: dict[int, np.ndarray] = {}
    cumulative_weighted = None
    cumulative_weight = None
    for quarter in sorted(quarterly):
        weights = seasonal_weight(cfg, year, quarter)
        if weights is None:
            continue
        field = quarterly[quarter]
        valid = field > 0
        weighted = np.where(valid, weights * field, 0.0)
        weight = np.where(valid, weights, 0.0)
        if cumulative_weighted is None:
            cumulative_weighted = weighted.copy()
            cumulative_weight = weight.copy()
        else:
            cumulative_weighted += weighted
            cumulative_weight += weight
        annual[quarter] = np.where(cumulative_weight > 0,
                                   cumulative_weighted / cumulative_weight, 0.0)
    return annual


def production_weights(cfg: Config, year: int) -> np.ndarray | None:
    """Multi-crop production total of the latest snapshot year not after ``year``."""
    snapshots = sorted(int(y) for y in cfg.get("analysis.weighting_snapshot_years", []))
    usable = [y for y in snapshots if y <= year]
    if not usable:
        return None
    snapshot = max(usable)
    total = None
    for crop in cfg.get("analysis.crops", []):
        field = read_raster(input_file(cfg, "data.production_weighting_snapshots",
                                       crop=crop, year=snapshot))
        if field is None:
            continue
        field = np.maximum(np.nan_to_num(field, nan=0.0), 0.0)
        total = field if total is None else total + field
    return total


def zone_index(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Flattened zone identifier per pixel and the list of zone codes."""
    path = zone_raster_path(cfg)
    with rasterio.open(path) as src:
        zones = src.read(1)
    codes = np.unique(zones)
    codes = codes[codes > 0]
    return zones.ravel(), codes


class ZoneSlices:
    """Pixel slices of one zone in raster order (used for exact zone means)."""

    def __init__(self, index: np.ndarray, codes: np.ndarray):
        order = np.argsort(index, kind="stable")
        sorted_index = index[order]
        self.codes = codes
        self.order = order
        self.starts = np.searchsorted(sorted_index, codes, side="left")
        self.ends = np.searchsorted(sorted_index, codes, side="right")

    def means(self, flat_field: np.ndarray, flat_weight: np.ndarray) -> np.ndarray:
        """Production-weighted zone means accumulated in the input precision.

        Accumulating the products in single precision inside each zone reproduces
        the reference implementation, whose per-zone masked sums run in the
        raster's float32 precision.
        """
        product = flat_field * flat_weight
        out = np.full(len(self.codes), np.nan)
        for position, (start, end) in enumerate(zip(self.starts, self.ends)):
            if end <= start:
                continue
            segment = self.order[start:end]
            values = flat_field[segment]
            weights = flat_weight[segment]
            valid = (values > 0) & (weights > 0)
            if not np.any(valid):
                continue
            total_weight = np.sum(weights[valid])
            if total_weight == 0:
                continue
            out[position] = np.sum(product[segment][valid]) / total_weight
        return out


def build_regional_table(cfg: Config, years: tuple[int, int]) -> pd.DataFrame:
    """Zone-level VCIx-only CroPI for every year and quarter."""
    index, codes = zone_index(cfg)
    slices = ZoneSlices(index, codes)
    LOGGER.info("Zone raster: %d pixels, %d zones", len(index), len(codes))

    rows = []
    for year in range(years[0], years[1] + 1):
        start = time.time()
        quarterly = {}
        for quarter in range(1, 5):
            field = vcix_only_quarterly(cfg, year, quarter)
            if field is not None:
                quarterly[quarter] = field
        annual = annual_rolling(quarterly, cfg, year)
        if len(annual) < 4:
            LOGGER.warning("%d: only %d quarters available, skipped", year, len(annual))
            continue

        weights = production_weights(cfg, year)
        if weights is None:
            LOGGER.warning("%d: no production weights available, skipped", year)
            continue
        weights_flat = weights.ravel()

        values = {q: slices.means(annual[q].ravel(), weights_flat)
                  for q in range(1, 5)}
        for position, code in enumerate(codes):
            row = {"region_code": int(code), "year": year}
            row.update({f"VCIx_only_Q{q}": values[q][position] for q in range(1, 5)})
            rows.append(row)
        LOGGER.info("%d: aggregated %d zones in %.1fs", year, len(codes),
                    time.time() - start)
        del quarterly, annual, weights, weights_flat

    table = pd.DataFrame(rows)
    return table.dropna(subset=["VCIx_only_Q4"]).reset_index(drop=True)


def add_region_names(cfg: Config, table: pd.DataFrame) -> pd.DataFrame:
    """Attach zone names and hemispheres from the annual regional statistics."""
    path = regional_stats_dir(cfg) / "gaez_annual.csv"
    if not path.exists():
        return table
    names = (pd.read_csv(path, usecols=["region_code", "region_name", "hemisphere"])
             .drop_duplicates("region_code"))
    return table.merge(names, on="region_code", how="left")


def correlation_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Pearson/Spearman comparison of full and VCIx-only CroPI against PAI."""
    rows = []
    for quarter in range(1, 5):
        original = f"CroPI_Q{quarter}_weighted"
        vcix_only = f"VCIx_only_Q{quarter}"
        pai = "Production_anomaly"
        valid = merged[
            merged[original].notna() & merged[vcix_only].notna()
            & merged[pai].notna()
            & (merged[pai] > PAI_LOWER) & (merged[pai] < PAI_UPPER)]
        if len(valid) < MIN_OBSERVATIONS:
            LOGGER.warning("Q%d: too few observations (%d)", quarter, len(valid))
            continue
        r_original, p_original = pearsonr(valid[original], valid[pai])
        r_vcix, p_vcix = pearsonr(valid[vcix_only], valid[pai])
        rho_original, _ = spearmanr(valid[original], valid[pai])
        rho_vcix, _ = spearmanr(valid[vcix_only], valid[pai])
        delta = r_original - r_vcix
        rows.append({"Quarter": f"Q{quarter}", "N": len(valid),
                     "R_original": r_original, "p_original": p_original,
                     "R_vcix_only": r_vcix, "p_vcix_only": p_vcix,
                     "R_delta": delta,
                     "R_pct_drop": (delta / abs(r_original) * 100) if r_original else 0.0,
                     "Rho_original": rho_original, "Rho_vcix_only": rho_vcix})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--reuse-regional", action="store_true",
                        help="Reuse an existing vcix_only_regional.csv instead of "
                             "re-reading the indicator rasters.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    years = cfg.get("analysis.years_cropi", [2005, 2025])
    pai_years = cfg.get("analysis.years_pai", [2005, 2022])
    years = (int(years[0]), int(pai_years[1]))

    regional_path = output_path(cfg, "vcix_sensitivity", "vcix_only_regional.csv")
    packaged = cfg.get("data.vcix_only_regional")
    has_upstream = cfg.get("data.vcix_indicators.dir") is not None
    reuse = args.reuse_regional or (packaged is not None and not has_upstream)
    if reuse:
        source = regional_path if regional_path.exists() else (cfg.resolve(packaged) if packaged else None)
        if source is None or not source.exists():
            raise FileNotFoundError(
                "VCIx-only regional table not found; configure data.vcix_only_regional "
                "or provide the upstream indicator rasters.")
        table = pd.read_csv(source)
        if source != regional_path:
            table.to_csv(regional_path, index=False)
        LOGGER.info("Reused %d zone-year rows from %s", len(table), source)
    else:
        table = build_regional_table(cfg, years)
        table = add_region_names(cfg, table)
        table.to_csv(regional_path, index=False)
        LOGGER.info("VCIx-only regional table written: %d rows", len(table))

    annual = pd.read_csv(regional_stats_dir(cfg) / "gaez_annual.csv")
    merged = annual.merge(table[["region_code", "year"]
                                 + [f"VCIx_only_Q{q}" for q in range(1, 5)]],
                          on=["region_code", "year"], how="inner")
    stats_table = correlation_table(merged)

    stats_table.to_csv(output_path(cfg, "vcix_sensitivity", "stats.csv"), index=False)
    merged.to_csv(output_path(cfg, "vcix_sensitivity", "comparison.csv"), index=False)
    for _, row in stats_table.iterrows():
        LOGGER.info("%s: R %.3f -> %.3f (delta %.3f, %.1f%%), n=%d",
                    row["Quarter"], row["R_original"], row["R_vcix_only"],
                    row["R_delta"], row["R_pct_drop"], row["N"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
