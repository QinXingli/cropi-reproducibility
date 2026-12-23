"""Export the regional indicator tables as zone raster maps (event maps).

Purpose
-------
Rasterise a regional statistic back onto the GAEZ zone grid: every cell of a
zone receives the value the regional table reports for that zone, and cells
outside any zone keep the no-data value. Two products are written per year, the
second-quarter CroPI and the production anomaly index (PAI), which are the map
panels of Fig. 2.

Inputs (config keys)
--------------------
``outputs.dir``                       source of ``regional_stats/<scale>_annual.csv``
``zones.scales.gaez.zone_raster``     zone label raster used as the map template
``zones.scales.gaez``                 zone label raster used as the map template

Outputs (``<outputs.dir>/event_maps/``)
---------------------------------------
``event_cropi_q2_<year>.tif``   Q2 CroPI by zone
``event_pai_<year>.tif``        production anomaly index by zone

Manuscript items
----------------
Fig. 2a-d (GAEZ-zone CroPI and PAI maps for 2010 and 2012).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from cropi_lib.config import Config, add_config_arg
import cropi_extract_common as common

LOGGER = logging.getLogger("s12_export_event_maps")

SCALE = "gaez"
# Years shown in the manuscript maps.
EVENT_YEARS = (2010, 2012)
# Regional statistic mapped to each event-map product: (column, output pattern).
PRODUCTS = {
    "cropi_q2": ("CroPI_Q2_weighted", "event_cropi_q2_{year}.tif"),
    "pai": ("Production_anomaly", "event_pai_{year}.tif"),
}
NODATA = -9999.0
CODE_FIELD = "region_code"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--year", action="append", dest="years", type=int, metavar="YEAR",
                        help="Year to export (repeatable); default: the published map years.")
    return parser.parse_args(argv)


def zone_values(table: pd.DataFrame, year: int, column: str) -> dict[int, float]:
    """Zone-code to value lookup for one year; missing values are skipped."""
    subset = table.loc[table["year"] == year]
    if subset.empty:
        raise ValueError(f"No regional statistics for {year}")
    if column not in subset.columns:
        raise KeyError(f"Column {column!r} missing from the regional statistics table")
    return subset.set_index(CODE_FIELD)[column].dropna().to_dict()


def write_map(output: Path, zones: np.ndarray, profile: dict, values: dict[int, float]) -> None:
    """Paint the zone values onto the template grid and write a float32 GeoTIFF."""
    grid = np.full(zones.shape, NODATA, dtype=np.float32)
    for code, value in values.items():
        grid[zones == code] = float(value)
    profile = dict(profile)
    profile.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA, compress="deflate")
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(grid, 1)
    LOGGER.info("wrote %s (%d zones)", output, len(values))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = Config(args.config)
    years = args.years or list(EVENT_YEARS)

    zone_path = common.scale_paths(cfg, SCALE)["zone_raster"]
    zones = common.read_band(zone_path)
    if zones is None:
        raise FileNotFoundError(f"Zone raster not found: {zone_path}")
    profile = common.read_profile(zone_path)

    table_path = common.config_path(cfg, "outputs.dir") / "regional_stats" / f"{SCALE}_annual.csv"
    if not table_path.exists():
        raise FileNotFoundError(f"Regional statistics not found: {table_path}. Run s02 first.")
    table = pd.read_csv(table_path)

    for year in years:
        for name, (column, pattern) in PRODUCTS.items():
            output = common.config_path(cfg, "outputs.dir") / "event_maps" / pattern.format(year=year)
            write_map(output, np.asarray(zones), profile, zone_values(table, year, column))
            LOGGER.debug("%s -> %s", name, output.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())