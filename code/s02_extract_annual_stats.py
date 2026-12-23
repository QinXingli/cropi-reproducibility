"""Extract annual (cumulative-quarter) CroPI regional statistics.

Purpose
-------
Aggregate the annual CroPI rasters and the GGCP10 production/harvested-area
inputs into one table per analysis scale. The quarters of the annual product are
cumulative (Q1 = first quarter only, Q4 = the whole year), so the cultivation
area that weights CroPI is accumulated quarter by quarter within each year.
Each region also carries the hemisphere of its boundary centroid, which the
climate-driver analysis uses to align seasons.

Inputs (config keys)
--------------------
``analysis.scales``                     scales to aggregate (gaez, country, province)
``analysis.crops``                      crops entering production totals
``analysis.quarters``                   quarters to aggregate (1-4)
``analysis.years_pai``                  reported window (paired CroPI-PAI period)
``analysis.years_production``           production period used for the yield trend
``analysis.weighting_snapshot_years``   years with production-weighting rasters
``data.cropi_annual``                   annual CroPI rasters
``data.seasonal_cultivation_area``      seasonal cultivation-area rasters
``data.ggcp10_production``              production (yield trend)
``data.ggcp10_harvested_area``          harvested area (yield trend)
``data.production_weighting_snapshots`` production weights for the CroPI mean
``zones.scales.<scale>``                zone raster and boundary layer
``zones.cropland_mask``                 static cropland mask (cropland columns)

Outputs
-------
``<outputs.dir>/regional_stats/<scale>_annual.csv`` with the columns
``scale, region_code, region_name, hemisphere, year, CroPI_Qn_weighted_area,
CroPI_Qn_weighted (n = 1..4), Production_total_MT, Production_anomaly,
Avg_HarvArea_5yr, Trend_Yield``; the GAEZ table additionally reports
``Cropland_Area_Pixels`` and ``Cropland_Fraction``.

Manuscript items
----------------
Supports the annual CroPI-PAI validation (Fig. 1), the progressive risk
classification (Fig. 1b, Fig. S5), the hemisphere-aligned driver matrices
(Fig. 3c/d) and the event maps of Fig. 2a-d (through ``s12``).
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from cropi_lib.config import Config, add_config_arg
import cropi_extract_common as common

LOGGER = logging.getLogger("s02_extract_annual_stats")

# Layout of the published annual tables, by scale: the GAEZ table reports the
# cropland-area summary columns and is stored rounded to nine decimal places,
# the country and province tables keep the unrounded layout without them.
PUBLISHED_LAYOUT: dict[str, dict[str, object]] = {
    "gaez": {"cropland": True, "decimals": 9},
    "country": {"cropland": False, "decimals": None},
    "province": {"cropland": False, "decimals": None},
}
DEFAULT_LAYOUT: dict[str, object] = {"cropland": False, "decimals": None}

COLUMNS = ["scale", "region_code", "region_name", "hemisphere", "year"]
for _quarter in (1, 2, 3, 4):
    COLUMNS += [f"CroPI_Q{_quarter}_weighted_area", f"CroPI_Q{_quarter}_weighted"]
COLUMNS += ["Production_total_MT", "Production_anomaly", "Avg_HarvArea_5yr", "Trend_Yield"]
CROPLAND_COLUMNS = ["Cropland_Area_Pixels", "Cropland_Fraction"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--scale", action="append", dest="scales", metavar="NAME",
                        help="Aggregation scale to run (repeatable); default: analysis.scales.")
    parser.add_argument("--filter", default="none", choices=common.FILTER_METHODS,
                        help="Per-region pixel filter applied to production and harvested area. "
                             "The published tables use 'none'; the config's annual_filter block "
                             "documents a percentile variant that the original chain never applied.")
    return parser.parse_args(argv)


def year_range(value) -> list[int]:
    """Expand a ``[first, last]`` configuration entry into an inclusive list."""
    first, last = int(value[0]), int(value[1])
    return list(range(first, last + 1))


def cumulative_means(cfg: Config, index: common.ZoneIndex, years: list[int],
                     quarters: list[int], weights: dict[int, np.ndarray],
                     snapshots: list[int]) -> tuple[dict, dict, set[int]]:
    """Area- and production-weighted CroPI for every region, year and quarter.

    Cultivation area is accumulated over the quarters of each year, matching the
    cumulative definition of the annual CroPI product.
    """
    by_area: dict[int, dict[int, dict[int, float]]] = {}
    by_production: dict[int, dict[int, dict[int, float]]] = {}
    complete: set[int] = set()

    for year in years:
        cropi: dict[int, np.ndarray] = {}
        area: dict[int, np.ndarray] = {}
        cumulative: np.ndarray | None = None
        for quarter in quarters:
            cpi_arr = common.read_band(common.input_path(cfg, "data.cropi_annual", year=year, quarter=quarter))
            if cpi_arr is not None:
                cropi[quarter] = index.gather(cpi_arr)
            area_arr = common.read_band(common.input_path(cfg, "data.seasonal_cultivation_area",
                                                       year=year, season=quarter))
            if area_arr is not None:
                filled = common.fill_nan(area_arr)
                cumulative = filled if cumulative is None else cumulative + filled
                area[quarter] = index.gather(cumulative)
        if len(cropi) < len(quarters) or len(area) < len(quarters):
            LOGGER.warning("Incomplete CroPI/cultivation-area stack for %s, skipped", year)
            continue

        weight_year = common.snapshot_year(year, snapshots)
        production_weights = weights.get(weight_year) if weight_year is not None else None

        by_area[year] = {}
        by_production[year] = {}
        for quarter in quarters:
            by_area[year][quarter] = common.region_weighted_mean(cropi[quarter], area[quarter], index.spans)
            by_production[year][quarter] = common.region_weighted_mean(
                cropi[quarter], production_weights, index.spans
            ) if production_weights is not None else {code: np.nan for code in index.spans}
        complete.add(year)
        del cropi, area, cumulative
    return by_area, by_production, complete


def aggregate_scale(cfg: Config, scale: str, method: str) -> pd.DataFrame:
    """Build the annual statistics table for one aggregation scale."""
    crops = list(cfg.get("analysis.crops"))
    quarters = [int(q) for q in cfg.get("analysis.quarters")]
    years = year_range(cfg.get("analysis.years_pai"))
    prod_years = list(range(int(cfg.get("analysis.years_production")[0]),
                            int(cfg.get("analysis.years_production")[1]) + 1))
    snapshots = [int(year) for year in cfg.get("analysis.weighting_snapshot_years")]

    LOGGER.info("[%s] indexing zone raster", scale)
    index = common.ZoneIndex(common.scale_paths(cfg, scale)["zone_raster"])
    regions = common.active_regions(common.load_regions(cfg, scale), index)
    LOGGER.info("[%s] %d regions with grid cells", scale, len(regions))

    production, harvested = common.production_tables(cfg, index, crops, prod_years, method)
    weights = common.yield_potential_arrays(cfg, index, crops, snapshots)
    by_area, by_production, complete = cumulative_means(cfg, index, years, quarters, weights, snapshots)
    del weights

    layout = PUBLISHED_LAYOUT.get(scale, DEFAULT_LAYOUT)
    with_cropland = bool(layout["cropland"])
    cropland = common.cropland_stats(cfg, index, regions) if with_cropland else {}

    rows: list[dict] = []
    for region in regions:
        prod, area = common.regional_series(region.code, production, harvested, prod_years)
        trend_yield = common.fit_yield_trend(prod_years, prod, area)
        if trend_yield is None:
            continue
        for year in years:
            if year not in complete:
                continue
            if np.isnan(by_production[year][4].get(region.code, np.nan)):
                continue
            position = year - prod_years[0]
            if position < 0 or position >= len(prod_years):
                LOGGER.warning("Year %s outside the production period, skipped", year)
                continue
            reference_area, expected = common.expected_production(trend_yield, area, position)
            production_total = prod[position]
            if np.isnan(production_total) or trend_yield[position] <= 0 or reference_area <= 0:
                continue
            row = {
                "scale": common.scale_label(scale),
                "region_code": region.code,
                "region_name": region.name,
                "hemisphere": region.hemisphere,
                "year": year,
            }
            for quarter in quarters:
                row[f"CroPI_Q{quarter}_weighted_area"] = by_area[year][quarter].get(region.code, np.nan)
            for quarter in quarters:
                row[f"CroPI_Q{quarter}_weighted"] = by_production[year][quarter].get(region.code, np.nan)
            row["Production_total_MT"] = production_total
            row["Production_anomaly"] = production_total / expected
            row["Avg_HarvArea_5yr"] = reference_area
            row["Trend_Yield"] = trend_yield[position]
            if with_cropland:
                row.update(cropland[region.code])
            rows.append(row)

    columns = COLUMNS + (CROPLAND_COLUMNS if with_cropland else [])
    frame = pd.DataFrame(rows, columns=columns)
    if layout["decimals"] is not None:
        frame = frame.round(int(layout["decimals"]))
    LOGGER.info("[%s] %d rows", scale, len(frame))
    return frame


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = Config(args.config)
    scales = args.scales or list(cfg.get("analysis.scales"))

    configured_filter = cfg.get("analysis.annual_filter.method", "none")
    if configured_filter != args.filter:
        LOGGER.warning(
            "analysis.annual_filter requests %r but the published tables were produced with %r; "
            "pass --filter %s to reproduce that variant instead",
            configured_filter, args.filter, configured_filter,
        )

    for scale in scales:
        frame = aggregate_scale(cfg, scale, args.filter)
        target = common.output_path(cfg, "regional_stats", f"{scale}_annual.csv")
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        LOGGER.info("wrote %s", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
