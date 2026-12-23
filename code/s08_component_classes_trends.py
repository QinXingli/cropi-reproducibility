"""Component classes and per-pixel trends of annual CroPI (Fig. 4).

Purpose
-------
Splits the annual CroPI record (2005-2025) into
  (a) the frequency of suppressed years (annual CroPI below a threshold),
  (b) a per-pixel attribution of those suppressed years to an intensity
      (yield/climate) or an extent (harvested-area/human) anomaly, and
  (c) a per-pixel monotonic trend of annual CroPI with significance.
Pixels whose annual CroPI never falls below the suppression threshold form
their own class (code 0, reported as "No suppressed years").

Inputs (config keys)
--------------------
data.cropi_annual_components.dir / .cropi_pattern / .intensity_pattern /
    .extent_pattern           annual CroPI, intensity and extent rasters
analysis.years_cropi          first and last year of the stack
analysis.suppression_threshold / .suppression_threshold_sensitivity
                              suppression thresholds (0.95 main, 0.90 sensitivity)
analysis.dominance_schemes    list of {name, intensity_gt, intensity_lt}
analysis.main_dominance_scheme
                              scheme written to the class raster
analysis.trend_alpha          two-sided significance level of the trend test

Outputs (written to <outputs.dir>/fig4/)
----------------------------------------
frequency_095.tif                 share of valid years with CroPI < 0.95
frequency_090.tif                 share of valid years with CroPI < 0.90
component_class.tif               class codes 0/1/2/3 (main dominance scheme)
trend_class.tif                   -1 degrading, 0 stable, +1 improving
trend_slope.tif                   Theil-Sen slope (CroPI units per year)
trend_pvalue.tif                  two-sided Mann-Kendall p-value
sensitivity_class_proportions.csv class shares for every dominance scheme
sensitivity_source_trend_cross_table.csv
                                  class x trend counts and within-class shares
sensitivity_degrading_composition.csv
                                  class composition of significantly degrading pixels

Manuscript items: Fig. 4a (suppression frequency), Fig. 4b (component class),
Fig. 4c (trend class), Fig. 4d (class x trend cross tables, main scheme 60/40).

Method notes preserved from the production analysis
---------------------------------------------------
* A pixel is valid when it holds at least 15 non-missing annual values; NoData
  (stored as 0) is masked to NaN before any statistic.
* A suppressed year is ``CroPI < 0.95`` (strict inequality).
* For each suppressed year the relative anomaly of each component is taken
  against that component's multi-year mean; the component with the larger
  absolute anomaly is dominant for that year. Ties go to extent (the
  comparison is strict ``|intensity| > |extent|``).
* The intensity-dominated share s of suppressed years defines the class:
  s > upper -> intensity (1), s < lower -> extent (2), otherwise mixed (3);
  pixels without any suppressed year -> 0.
* Trend: Theil-Sen slope over the year index and a two-sided Mann-Kendall test
  (Kendall tau), computed on the years available at that pixel; at least 10
  observations are required. Class: p < alpha and slope > 0 -> +1,
  p < alpha and slope < 0 -> -1, p >= alpha -> 0. A pixel with a significant
  p-value but an exactly zero slope belongs to no class and stays NoData.
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio
from scipy.stats import kendalltau, theilslopes

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s08_component_classes_trends")

# The annual CroPI product closes the calendar year at quarter 4.
ANNUAL_QUARTER = 4
# Stored NoData value of the annual component rasters.
NODATA_VALUE = 0.0
# Minimum number of non-missing years for a pixel to enter the analysis.
MIN_VALID_YEARS = 15
# Minimum number of non-missing years for the per-pixel trend test.
MIN_TREND_YEARS = 10
# Progress reporting interval of the trend loop (pixels).
PROGRESS_EVERY = 50_000

CLASS_LABELS: dict[int, str] = {
    0: "No suppressed years",
    1: "Intensity-dominant",
    2: "Extent-dominant",
    3: "Mixed",
}
TREND_LABELS: dict[int, str] = {-1: "Degrading", 0: "Stable", 1: "Improving"}
# Row order of every table: the manuscript always lists class 0 first.
CLASS_ORDER: tuple[int, ...] = (0, 1, 2, 3)
TREND_ORDER: tuple[int, ...] = (-1, 0, 1)


# --------------------------------------------------------------------------- #
# Input / output
# --------------------------------------------------------------------------- #
def dataset_file(cfg: Config, dataset_key: str, pattern_key: str, **kwargs) -> Path:
    """Resolve one file of a configured dataset.

    ``cropi_lib.config.Config.input_file`` cannot be used here: the class binds
    ``self.path`` to the configuration file, which shadows its own ``path()``
    helper. The same lookup is expressed with ``get`` + ``resolve``.
    """
    base = cfg.resolve(cfg.get(f"{dataset_key}.dir"))
    pattern = cfg.get(f"{dataset_key}.{pattern_key}")
    return base / cfg.fmt(pattern, **kwargs)


def load_stack(
    cfg: Config,
    pattern_key: str,
    years: Sequence[int],
) -> tuple[npt.NDArray[np.float32], dict]:
    """Stack one annual component over ``years`` into (n_years, rows, cols).

    NoData (0) is masked to NaN. The raster profile of the first year is
    returned so that every output keeps the input grid definition.
    """
    arrays: list[npt.NDArray[np.float32]] = []
    profile: dict = {}
    for index, year in enumerate(years):
        path = dataset_file(
            cfg,
            "data.cropi_annual_components",
            pattern_key,
            year=year,
            quarter=ANNUAL_QUARTER,
        )
        with rasterio.open(path) as src:
            band = src.read(1).astype(np.float32)
            band[band == NODATA_VALUE] = np.nan
            arrays.append(band)
            if index == 0:
                profile = src.profile.copy()
    LOGGER.info("Loaded %s: %d years, grid %s", pattern_key, len(years), arrays[0].shape)
    return np.stack(arrays, axis=0), profile


def write_raster(path: Path, data: npt.NDArray, profile: dict) -> None:
    """Write a single-band float32 GeoTIFF with NaN NoData."""
    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1, nodata=np.nan)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(data.astype(np.float32), 1)
    LOGGER.info("Wrote %s", path.name)


# --------------------------------------------------------------------------- #
# Suppression frequency
# --------------------------------------------------------------------------- #
def suppression_frequency(
    cropi_stack: npt.NDArray[np.float32],
    threshold: float,
    valid_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Share of observed years with annual CroPI strictly below ``threshold``."""
    suppressed = cropi_stack < threshold
    n_observed = np.sum(~np.isnan(cropi_stack), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frequency = np.nansum(suppressed, axis=0) / n_observed
    frequency[~valid_mask] = np.nan
    return frequency


# --------------------------------------------------------------------------- #
# Component attribution
# --------------------------------------------------------------------------- #
def component_ratio(
    cropi_stack: npt.NDArray[np.float32],
    intensity_stack: npt.NDArray[np.float32],
    extent_stack: npt.NDArray[np.float32],
    threshold: float,
    valid_mask: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Intensity-dominated share of suppressed years and the suppressed count.

    For every suppressed year the relative anomaly of each component is taken
    against that component's valid-year mean. The component with the larger
    absolute anomaly wins; equal magnitudes resolve to extent because the
    comparison is strict.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        intensity_mean = np.nanmean(intensity_stack, axis=0)
        extent_mean = np.nanmean(extent_stack, axis=0)

    intensity_anomaly = (intensity_stack - intensity_mean[np.newaxis, :, :]) / np.where(
        intensity_mean == 0, np.nan, intensity_mean
    )[np.newaxis, :, :]
    extent_anomaly = (extent_stack - extent_mean[np.newaxis, :, :]) / np.where(
        extent_mean == 0, np.nan, extent_mean
    )[np.newaxis, :, :]

    is_suppressed = cropi_stack < threshold
    intensity_dominant = np.abs(intensity_anomaly) > np.abs(extent_anomaly)

    n_suppressed = np.nansum(is_suppressed.astype(np.float64), axis=0)
    n_intensity = np.nansum(
        np.where(is_suppressed, intensity_dominant.astype(np.float64), 0.0), axis=0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_suppressed > 0, n_intensity / n_suppressed, np.nan)
    ratio[n_suppressed == 0] = np.nan
    ratio[~valid_mask] = np.nan
    return ratio, n_suppressed


def classify_components(
    ratio: npt.NDArray[np.float64],
    n_suppressed: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    upper: float,
    lower: float,
) -> npt.NDArray[np.float64]:
    """Assign class codes 0/1/2/3 from the intensity-dominated share."""
    classes = np.full(ratio.shape, np.nan, dtype=np.float64)
    suppressed = n_suppressed > 0
    classes[suppressed & (ratio > upper) & valid_mask] = 1
    classes[suppressed & (ratio < lower) & valid_mask] = 2
    classes[suppressed & (ratio >= lower) & (ratio <= upper) & valid_mask] = 3
    # A symmetric scheme (upper == lower) sends shares above the cut to the
    # intensity class, shares below it to the extent class, and an exactly
    # balanced share to the mixed class through the inclusive band.
    classes[(n_suppressed == 0) & valid_mask] = 0
    return classes


# --------------------------------------------------------------------------- #
# Trend
# --------------------------------------------------------------------------- #
def trend_per_pixel(
    cropi_stack: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Theil-Sen slope and two-sided Mann-Kendall p-value for every valid pixel."""
    n_years = cropi_stack.shape[0]
    slope = np.full(valid_mask.shape, np.nan, dtype=np.float64)
    pvalue = np.full(valid_mask.shape, np.nan, dtype=np.float64)
    year_index = np.arange(n_years)

    positions = np.argwhere(valid_mask)
    LOGGER.info("Trend test on %s pixels", f"{len(positions):,}")
    skipped = 0
    for count, (row, col) in enumerate(positions):
        if count and count % PROGRESS_EVERY == 0:
            LOGGER.info("  trend progress: %s/%s", f"{count:,}", f"{len(positions):,}")
        series = cropi_stack[:, row, col]
        observed = ~np.isnan(series)
        if int(observed.sum()) < MIN_TREND_YEARS:
            skipped += 1
            continue
        x = year_index[observed]
        y = series[observed]
        try:
            pixel_slope, _, _, _ = theilslopes(y, x)
            _, pixel_pvalue = kendalltau(x, y)
        except (ValueError, ZeroDivisionError):
            skipped += 1
            continue
        slope[row, col] = pixel_slope
        pvalue[row, col] = pixel_pvalue

    if skipped:
        LOGGER.info("Trend not estimable for %d valid pixels", skipped)
    LOGGER.info("Trend test finished")
    return slope, pvalue


def classify_trends(
    slope: npt.NDArray[np.float64],
    pvalue: npt.NDArray[np.float64],
    alpha: float,
    valid_mask: npt.NDArray[np.bool_],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    """Trend class raster (-1/0/+1) plus the improving/stable/degrading masks."""
    improving = (pvalue < alpha) & (slope > 0) & valid_mask
    degrading = (pvalue < alpha) & (slope < 0) & valid_mask
    stable = (pvalue >= alpha) & valid_mask

    classes = np.full(valid_mask.shape, np.nan, dtype=np.float64)
    classes[improving] = 1
    classes[stable] = 0
    classes[degrading] = -1
    return classes, improving, stable, degrading


# --------------------------------------------------------------------------- #
# Cross tables
# --------------------------------------------------------------------------- #
def class_proportions(
    classes: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    scheme: str,
    upper: float,
    lower: float,
) -> list[dict]:
    """Per-class pixel counts and shares of all valid pixels."""
    n_valid = int(np.sum(valid_mask))
    rows = []
    for code in CLASS_ORDER:
        count = int(np.sum(classes == code))
        rows.append(
            {
                "scheme": scheme,
                "upper": upper,
                "lower": lower,
                "class_code": code,
                "class_label": CLASS_LABELS[code],
                "count_pixels": count,
                "pct_global_valid": count / n_valid * 100.0,
            }
        )
    return rows


def source_trend_cross_table(
    classes: npt.NDArray[np.float64],
    trend_classes: npt.NDArray[np.float64],
    scheme: str,
    upper: float,
    lower: float,
) -> list[dict]:
    """Per-class pixel counts by trend direction and within-class shares."""
    rows = []
    for code in CLASS_ORDER:
        in_class = classes == code
        counts = [
            int(np.sum(in_class & (trend_classes == trend_code))) for trend_code in TREND_ORDER
        ]
        # The share is taken over the pixels of the class that carry a trend
        # class; pixels with a non-estimable trend (e.g. zero Theil-Sen slope at
        # a significant p-value) are excluded from the denominator.
        total = sum(counts)
        for trend_code, count in zip(TREND_ORDER, counts):
            shares = count / total * 100.0 if total > 0 else np.nan
            rows.append(
                {
                    "scheme": scheme,
                    "upper": upper,
                    "lower": lower,
                    "driver_class": CLASS_LABELS[code],
                    "trend_class": TREND_LABELS[trend_code],
                    "count_pixels": count,
                    "pct_within_driver_class": shares,
                }
            )
    return rows


def degrading_composition(
    classes: npt.NDArray[np.float64],
    trend_classes: npt.NDArray[np.float64],
    scheme: str,
    upper: float,
    lower: float,
) -> list[dict]:
    """Per-class composition of the significantly degrading pixels."""
    degrading = trend_classes == -1
    total = int(np.sum(degrading))
    rows = []
    for code in CLASS_ORDER:
        count = int(np.sum((classes == code) & degrading))
        share = count / total * 100.0 if total > 0 else np.nan
        rows.append(
            {
                "scheme": scheme,
                "upper": upper,
                "lower": lower,
                "driver_class": CLASS_LABELS[code],
                "count_degrading_pixels": count,
                "pct_within_global_degrading": share,
            }
        )
    return rows


def scheme_table(schemes: Iterable[dict]) -> list[tuple[str, float, float]]:
    """Normalise the configured dominance schemes to (name, upper, lower)."""
    table = []
    for scheme in schemes:
        name = str(scheme["name"])
        table.append((name, float(scheme["intensity_gt"]), float(scheme["intensity_lt"])))
    return table


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = Config(args.config)

    first_year, last_year = cfg.get("analysis.years_cropi")
    years = list(range(int(first_year), int(last_year) + 1))
    threshold_main = float(cfg.get("analysis.suppression_threshold"))
    threshold_sensitivity = float(cfg.get("analysis.suppression_threshold_sensitivity"))
    alpha = float(cfg.get("analysis.trend_alpha"))
    schemes = scheme_table(cfg.get("analysis.dominance_schemes"))
    main_scheme = str(cfg.get("analysis.main_dominance_scheme"))
    main_upper, main_lower = next(
        (upper, lower) for name, upper, lower in schemes if name == main_scheme
    )

    out_dir = cfg.resolve(cfg.get("outputs.dir")) / "fig4"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- load annual stacks ------------------------------------------------
    cropi_stack, profile = load_stack(cfg, "cropi_pattern", years)
    intensity_stack, _ = load_stack(cfg, "intensity_pattern", years)
    extent_stack, _ = load_stack(cfg, "extent_pattern", years)

    n_valid_years = np.sum(~np.isnan(cropi_stack), axis=0)
    valid_mask = n_valid_years >= MIN_VALID_YEARS
    n_valid = int(np.sum(valid_mask))
    LOGGER.info("Valid pixels (>= %d observed years): %s", MIN_VALID_YEARS, f"{n_valid:,}")

    # --- Fig. 4a: suppression frequency -----------------------------------
    frequency_main = suppression_frequency(cropi_stack, threshold_main, valid_mask)
    frequency_sens = suppression_frequency(cropi_stack, threshold_sensitivity, valid_mask)
    write_raster(out_dir / "frequency_095.tif", frequency_main, profile)
    write_raster(out_dir / "frequency_090.tif", frequency_sens, profile)
    LOGGER.info("Median suppression frequency (%.2f): %.4f", threshold_main, np.nanmedian(frequency_main))
    LOGGER.info(
        "Median suppression frequency (%.2f): %.4f", threshold_sensitivity, np.nanmedian(frequency_sens)
    )

    # --- Fig. 4b: component classes ---------------------------------------
    ratio, n_suppressed = component_ratio(
        cropi_stack, intensity_stack, extent_stack, threshold_main, valid_mask
    )
    del intensity_stack, extent_stack

    main_classes = classify_components(ratio, n_suppressed, valid_mask, main_upper, main_lower)
    write_raster(out_dir / "component_class.tif", main_classes, profile)

    # --- Fig. 4c: trends ---------------------------------------------------
    slope, pvalue = trend_per_pixel(cropi_stack, valid_mask)
    trend_classes, improving, stable, degrading = classify_trends(slope, pvalue, alpha, valid_mask)
    write_raster(out_dir / "trend_slope.tif", slope, profile)
    write_raster(out_dir / "trend_pvalue.tif", pvalue, profile)
    write_raster(out_dir / "trend_class.tif", trend_classes, profile)

    LOGGER.info(
        "Trends: improving %s (%.1f%%), stable %s (%.1f%%), degrading %s (%.1f%%)",
        f"{int(improving.sum()):,}",
        improving.sum() / n_valid * 100.0,
        f"{int(stable.sum()):,}",
        stable.sum() / n_valid * 100.0,
        f"{int(degrading.sum()):,}",
        degrading.sum() / n_valid * 100.0,
    )

    # --- Fig. 4d: cross tables for every dominance scheme ------------------
    proportion_rows: list[dict] = []
    cross_rows: list[dict] = []
    composition_rows: list[dict] = []
    for name, upper, lower in schemes:
        classes = classify_components(ratio, n_suppressed, valid_mask, upper, lower)
        proportion_rows.extend(class_proportions(classes, valid_mask, name, upper, lower))
        cross_rows.extend(source_trend_cross_table(classes, trend_classes, name, upper, lower))
        composition_rows.extend(degrading_composition(classes, trend_classes, name, upper, lower))

    pd.DataFrame(proportion_rows).to_csv(
        out_dir / "sensitivity_class_proportions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(cross_rows).to_csv(
        out_dir / "sensitivity_source_trend_cross_table.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(composition_rows).to_csv(
        out_dir / "sensitivity_degrading_composition.csv", index=False, encoding="utf-8-sig"
    )

    # --- run summary (main scheme) ----------------------------------------
    proportions = pd.DataFrame(proportion_rows).query("scheme == @main_scheme")
    composition = pd.DataFrame(composition_rows).query("scheme == @main_scheme")
    cross = pd.DataFrame(cross_rows).query("scheme == @main_scheme")

    LOGGER.info("Main scheme %s: class shares (%%)", main_scheme)
    for _, row in proportions.iterrows():
        LOGGER.info(
            "  %-20s %8s pixels  %6.2f%%",
            row["class_label"],
            f"{row['count_pixels']:,}",
            row["pct_global_valid"],
        )

    LOGGER.info("Main scheme %s: within-class trend shares (%%)", main_scheme)
    for code in CLASS_ORDER:
        subset = cross[cross["driver_class"] == CLASS_LABELS[code]].set_index("trend_class")
        LOGGER.info(
            "  %-20s degrading %5.2f  stable %6.2f  improving %5.2f",
            CLASS_LABELS[code],
            subset.loc["Degrading", "pct_within_driver_class"],
            subset.loc["Stable", "pct_within_driver_class"],
            subset.loc["Improving", "pct_within_driver_class"],
        )

    LOGGER.info("Main scheme %s: composition of degrading pixels and over-representation", main_scheme)
    shares = proportions.set_index("class_label")["pct_global_valid"]
    for _, row in composition.iterrows():
        label = row["driver_class"]
        over_rep = row["pct_within_global_degrading"] / shares[label]
        LOGGER.info(
            "  %-20s %8s pixels  %6.2f%%  over-representation %.2f",
            label,
            f"{row['count_degrading_pixels']:,}",
            row["pct_within_global_degrading"],
            over_rep,
        )

    LOGGER.info("Outputs written to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())