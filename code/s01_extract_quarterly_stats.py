"""Extract quarterly (independent-quarter) CroPI regional statistics.

Purpose
-------
Aggregate the quarterly CroPI rasters and the GGCP10 production/harvested-area
inputs into one table per analysis scale. Each quarter is treated as a stand
alone season (Q4 is the fourth quarter only, not the annual cumulative value),
so the resulting table describes within-year seasonal dynamics.

Inputs (config keys)
--------------------
``analysis.scales``                     scales to aggregate (gaez, country, province)
``analysis.crops``                      crops entering production totals
``analysis.quarters``                   quarters to aggregate (1-4)
``analysis.years_pai``                  reported window (paired CroPI-PAI period)
``analysis.years_production``           production period used for the yield trend
``analysis.weighting_snapshot_years``   years with production-weighting rasters
``data.cropi_quarterly``                quarterly CroPI rasters
``data.seasonal_cultivation_area``      seasonal cultivation-area rasters
``data.ggcp10_production``              production (yield trend)
``data.ggcp10_harvested_area``          harvested area (yield trend)
``data.production_weighting_snapshots`` production weights for the CroPI mean
``zones.scales.<scale>``                zone raster and boundary layer

Outputs
-------
``<outputs.dir>/regional_stats/<scale>_quarterly.csv`` with the columns
``scale, region_code, region_name, year, CroPI_Qn_weighted_area,
CroPI_Qn_weighted (n = 1..4), Production_total_MT, Production_anomaly,
Avg_HarvArea_5yr, Trend_Yield``.

Manuscript items
----------------
Supports the multi-scale CroPI-PAI correlations behind Fig. 1a and the seasonal
risk-pathway analysis of Fig. 3 (through the derived regional-indicator and
risk-classification tables), i.e. the quarterly counterpart of ``s02``.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from cropi_lib.config import Config, add_config_arg
import cropi_extract_common as common

LOGGER = logging.getLogger("s01_extract_quarterly_stats")

COLUMNS = ["scale", "region_code", "region_name", "year"]
for _quarter in (1, 2, 3, 4):
    COLUMNS += [f"CroPI_Q{_quarter}_weighted_area", f"CroPI_Q{_quarter}_weighted"]
COLUMNS += ["Production_total_MT", "Production_anomaly", "Avg_HarvArea_5yr", "Trend_Yield"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--scale", action="append", dest="scales", metavar="NAME",
                        help="Aggregation scale to run (repeatable); default: analysis.scales.")
    parser.add_argument("--filter", default="none", choices=common.FILTER_METHODS,
                        help="Per-region pixel filter applied to production and harvested area. "
                             "The published tables use 'none'.")
    return parser.parse_args(argv)


def year_range(value) -> list[int]:
    """Expand a ``[first, last]`` configuration entry into an inclusive list."""
    first, last = int(value[0]), int(value[1])
    return list(range(first, last + 1))


def quarterly_means(cfg: Config, index: common.ZoneIndex, years: list[int],
                    quarters: list[int], weights: dict[int, np.ndarray],
                    snapshots: list[int]) -> tuple[dict, dict, set[int]]:
    """Area- and production-weighted CroPI for every region, year and quarter.

    Returns ``({year: {quarter: {code: value}}}, same for production weights},
    complete_years)`` where ``complete_years`` holds the years for which all
    quarters of both the CroPI and the cultivation-area stack were available.
    """
    by_area: dict[int, dict[int, dict[int, float]]] = {}
    by_production: dict[int, dict[int, dict[int, float]]] = {}
    complete: set[int] = set()

    for year in years:
        cropi: dict[int, np.ndarray] = {}
        area: dict[int, np.ndarray] = {}
        for quarter in quarters:
            cpi_arr = common.read_band(common.input_path(cfg, "data.cropi_quarterly", year=year, quarter=quarter))
            if cpi_arr is not None:
                cropi[quarter] = index.gather(cpi_arr)
            area_arr = common.read_band(common.input_path(cfg, "data.seasonal_cultivation_area",
                                                       year=year, season=quarter))
            if area_arr is not None:
                area[quarter] = index.gather(common.fill_nan(area_arr))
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
        del cropi, area
    return by_area, by_production, complete


def aggregate_scale(cfg: Config, scale: str, method: str) -> pd.DataFrame:
    """Build the quarterly statistics table for one aggregation scale."""
    crops = list(cfg.get("analysis.crops"))
    quarters = [int(q) for q in cfg.get("analysis.quarters")]
    years = year_range(cfg.get("analysis.years_pai"))
    prod_years = year_range(cfg.get("analysis.years_production"))
    snapshots = [int(year) for year in cfg.get("analysis.weighting_snapshot_years")]

    LOGGER.info("[%s] indexing zone raster", scale)
    index = common.ZoneIndex(common.scale_paths(cfg, scale)["zone_raster"])
    regions = common.active_regions(common.load_regions(cfg, scale), index)
    LOGGER.info("[%s] %d regions with grid cells", scale, len(regions))

    production, harvested = common.production_tables(cfg, index, crops, prod_years, method)
    weights = common.yield_potential_arrays(cfg, index, crops, snapshots)
    by_area, by_production, complete = quarterly_means(cfg, index, years, quarters, weights, snapshots)
    del weights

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
            rows.append(row)

    frame = pd.DataFrame(rows, columns=COLUMNS)
    LOGGER.info("[%s] %d rows", scale, len(frame))
    return frame


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = Config(args.config)
    scales = args.scales or list(cfg.get("analysis.scales"))

    for scale in scales:
        frame = aggregate_scale(cfg, scale, args.filter)
        target = common.output_path(cfg, "regional_stats", f"{scale}_quarterly.csv")
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        LOGGER.info("wrote %s", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
