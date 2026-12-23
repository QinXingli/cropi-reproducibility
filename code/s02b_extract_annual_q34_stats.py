"""Extract the Q3+Q4-only annual CroPI regional statistics (rolling early state).

Purpose
-------
The northern hemisphere is observed inside one calendar year, so its early
growing-season state is the current-year Q2 area-weighted CroPI. The southern
hemisphere grows across the calendar boundary, so its early state is the
**previous-year** Q3+Q4 cumulative CroPI of a synthesis that uses only the third
and fourth quarter rasters. This script produces that Q3+Q4-only annual table.

The aggregation is the annual extraction (see ``s02_extract_annual_stats.py``)
restricted to a subset of quarters:

* cultivation area is still accumulated over all four seasons of a year, so a
  quarter's weight is the area of every season up to and including it
  (Q3 = seasons 1-3, Q4 = seasons 1-4); the rasters are cumulative;
* the production weight is the mean historical production of the five years
  before the first reported year, held fixed for every year of the table;
* quarters outside the subset are reported as missing, keeping the column
  layout identical to the full-quarter table;
* production, the yield trend and the production anomaly index (PAI) are
  unchanged.

Inputs (config keys)
--------------------
``analysis.scales``                     optional scale list; the default is gaez only
``analysis.crops``                      crops entering production totals
``analysis.years_pai``                  reported window
``analysis.years_production``           production period used for the yield trend
``analysis.selected_quarters``          optional quarter subset (default 3, 4)
``data.cropi_annual_selective_q34``     Q3+Q4-only annual CroPI rasters
``data.seasonal_cultivation_area``      seasonal cultivation-area rasters
``data.ggcp10_production``              production (yield trend, historical weight)
``data.ggcp10_harvested_area``          harvested area (yield trend)
``zones.scales.<scale>``                zone raster and boundary layer

Outputs
-------
``<outputs.dir>/regional_stats/<scale>_annual_q34.csv`` with the columns
``scale, region_code, region_name, hemisphere, year, selected_quarters,
CroPI_Qn_weighted_area, CroPI_Qn_weighted (n = 1..4), Production_total_MT,
Production_anomaly, Avg_HarvArea_5yr, Trend_Yield``.

Manuscript items
----------------
Provides the southern-hemisphere early state of the hemisphere-aligned driver
matrix (Fig. 3d) read by ``s07_climate_risk_matrix.py``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cropi_lib.config import Config, add_config_arg
import cropi_extract_common as common

LOGGER = logging.getLogger("s02b_extract_annual_q34_stats")

# Quarters of the selective synthesis used by the published southern-hemisphere
# early state, and the full set of seasons whose cultivation area is accumulated.
DEFAULT_SELECTED_QUARTERS = (3, 4)
SEASONS = (1, 2, 3, 4)

# Length of the production window averaged into the historical weight, counted
# backwards from the first reported year.
HISTORY_YEARS = 5

COLUMNS = ["scale", "region_code", "region_name", "hemisphere", "year", "selected_quarters"]
for _quarter in SEASONS:
    COLUMNS += [f"CroPI_Q{_quarter}_weighted_area", f"CroPI_Q{_quarter}_weighted"]
COLUMNS += ["Production_total_MT", "Production_anomaly", "Avg_HarvArea_5yr", "Trend_Yield"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--scale", action="append", dest="scales", metavar="NAME",
                        help="Aggregation scale to run (repeatable); default: gaez.")
    parser.add_argument("--quarters", nargs="+", type=int, default=None, metavar="Q",
                        help="Quarters of the selective synthesis to aggregate "
                             "(default: analysis.selected_quarters, else 3 4).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output CSV path; default <outputs.dir>/regional_stats/"
                             "<scale>_annual_q34.csv.")
    return parser.parse_args(argv)


def year_range(value) -> list[int]:
    """Expand a ``[first, last]`` configuration entry into an inclusive list."""
    first, last = int(value[0]), int(value[1])
    return list(range(first, last + 1))


def resolve_quarters(cfg: Config, override: list[int] | None) -> tuple[int, ...]:
    """Quarters to aggregate, from the command line, the config or the default."""
    if override:
        quarters = override
    else:
        quarters = cfg.get("analysis.selected_quarters")
        if quarters is None:
            quarters = list(DEFAULT_SELECTED_QUARTERS)
    selected = tuple(sorted({int(quarter) for quarter in quarters}))
    if not selected or any(quarter not in SEASONS for quarter in selected):
        raise ValueError(f"Selected quarters must be a subset of {SEASONS}, got {selected}")
    return selected


def historical_production_weight(cfg: Config, index: common.ZoneIndex,
                                 crops: list[str], first_year: int) -> np.ndarray:
    """Mean production of the five years before ``first_year``, in the sorted layout.

    The four crop rasters of a year are summed cell by cell and the sum is
    averaged over the years that carry data, so the per-region weight is the
    exact pixel mean of the historical production grid.
    """
    years = list(range(first_year - HISTORY_YEARS, first_year))
    total: np.ndarray | None = None
    available: int = 0
    for year in years:
        yearly: np.ndarray | None = None
        for crop in crops:
            arr = common.read_band(common.input_path(cfg, "data.ggcp10_production",
                                                     year=year, crop=crop))
            if arr is None:
                LOGGER.warning("Missing production raster for %s %s", crop, year)
                continue
            filled = common.fill_nan(arr)
            yearly = filled if yearly is None else yearly + filled
        if yearly is None:
            LOGGER.warning("No production rasters for %s, excluded from the mean", year)
            continue
        total = yearly if total is None else total + yearly
        available += 1
        del yearly
    if total is None or available == 0:
        raise FileNotFoundError(
            f"No historical production rasters for {years[0]}-{years[-1]}"
        )
    LOGGER.info("Historical production weight: mean of %d year(s), %d-%d",
                available, years[0], years[-1])
    return index.gather(total / float(available))


def selective_means(cfg: Config, index: common.ZoneIndex, years: list[int],
                    selected: tuple[int, ...], weights: np.ndarray
                    ) -> tuple[dict[int, dict[int, dict[int, float]]],
                               dict[int, dict[int, dict[int, float]]], set[int]]:
    """Area- and production-weighted CroPI for every region, year and quarter.

    Cultivation area is accumulated over all four seasons before a quarter is
    used, matching the cumulative definition of the annual CroPI product.
    """
    by_area: dict[int, dict[int, dict[int, float]]] = {}
    by_production: dict[int, dict[int, dict[int, float]]] = {}
    complete: set[int] = set()

    for year in years:
        cropi: dict[int, np.ndarray] = {}
        area: dict[int, np.ndarray] = {}
        cumulative: np.ndarray | None = None
        for season in SEASONS:
            area_arr = common.read_band(common.input_path(cfg, "data.seasonal_cultivation_area",
                                                          year=year, season=season))
            if area_arr is not None:
                filled = common.fill_nan(area_arr)
                cumulative = filled if cumulative is None else cumulative + filled
                area[season] = index.gather(cumulative)
        for quarter in selected:
            cpi_arr = common.read_band(common.input_path(cfg, "data.cropi_annual_selective_q34",
                                                         year=year, quarter=quarter))
            if cpi_arr is not None:
                cropi[quarter] = index.gather(cpi_arr)
        if len(cropi) < len(selected) or any(quarter not in area for quarter in selected):
            LOGGER.warning("Incomplete selective CroPI/area stack for %s, skipped", year)
            continue

        by_area[year] = {quarter: common.region_weighted_mean(cropi[quarter], area[quarter],
                                                              index.spans)
                         for quarter in selected}
        by_production[year] = {quarter: common.region_weighted_mean(cropi[quarter], weights,
                                                                    index.spans)
                               for quarter in selected}
        complete.add(year)
        del cropi, area, cumulative
    return by_area, by_production, complete


def aggregate_scale(cfg: Config, scale: str, selected: tuple[int, ...]) -> pd.DataFrame:
    """Build the Q3+Q4-only annual statistics table for one aggregation scale."""
    crops = list(cfg.get("analysis.crops"))
    years = year_range(cfg.get("analysis.years_pai"))
    prod_years = list(range(int(cfg.get("analysis.years_production")[0]),
                            int(cfg.get("analysis.years_production")[1]) + 1))

    LOGGER.info("[%s] indexing zone raster", scale)
    index = common.ZoneIndex(common.scale_paths(cfg, scale)["zone_raster"])
    regions = common.active_regions(common.load_regions(cfg, scale), index)
    LOGGER.info("[%s] %d regions with grid cells", scale, len(regions))

    production, harvested = common.production_tables(cfg, index, crops, prod_years, "none")
    weights = historical_production_weight(cfg, index, crops, years[0])
    by_area, by_production, complete = selective_means(cfg, index, years, selected, weights)
    del weights

    last_quarter = max(selected)
    rows: list[dict] = []
    for region in regions:
        prod, area = common.regional_series(region.code, production, harvested, prod_years)
        trend_yield = common.fit_yield_trend(prod_years, prod, area)
        if trend_yield is None:
            continue
        for year in years:
            if year not in complete:
                continue
            if np.isnan(by_production[year][last_quarter].get(region.code, np.nan)):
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
                "selected_quarters": str(list(selected)),
            }
            for quarter in SEASONS:
                if quarter in selected:
                    row[f"CroPI_Q{quarter}_weighted_area"] = by_area[year][quarter].get(
                        region.code, np.nan)
                    row[f"CroPI_Q{quarter}_weighted"] = by_production[year][quarter].get(
                        region.code, np.nan)
                else:
                    row[f"CroPI_Q{quarter}_weighted_area"] = np.nan
                    row[f"CroPI_Q{quarter}_weighted"] = np.nan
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
    # Only the GAEZ table feeds the climate-matrix step; other scales stay
    # available through --scale but are not built by default.
    scales = args.scales or ["gaez"]
    selected = resolve_quarters(cfg, args.quarters)

    if args.output is not None and len(scales) > 1:
        raise SystemExit("--output accepts a single scale; run the scales separately")
    if args.output is not None:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)

    for scale in scales:
        frame = aggregate_scale(cfg, scale, selected)
        if args.output is None:
            target = common.output_path(cfg, "regional_stats", f"{scale}_annual_q34.csv")
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        LOGGER.info("wrote %s", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())