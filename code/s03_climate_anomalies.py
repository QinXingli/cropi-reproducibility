"""Build the quarterly temperature and rainfall tables with rolling anomalies.

Purpose
-------
Merge the monthly GAEZ-aggregated ERA5-Land tables into a single monthly record,
aggregate the months into the four overlapping reporting quarters, and derive
temperature and rainfall anomalies against two rolling baselines (the preceding
five years and the preceding fifteen years). The quarterly tables feed the
climate-driver analysis of the risk matrices.

Reporting quarters (overlapping, as used by the analysis)
    Q1  previous October-December plus January
    Q2  January-April
    Q3  April-July
    Q4  July-October
A month that belongs to two quarters therefore contributes to both.

Inputs (config keys)
--------------------
``data.climate_monthly``  directory and filename pattern of the monthly ERA5-Land
                          tables (``era5land_gaez_monthly_{year}.csv``)

Outputs (``<outputs.dir>/climate/``)
------------------------------------
``monthly_temperature_rainfall.csv``  merged monthly record, 1984 onwards
``quarterly_anomaly.csv``             quarterly means/sums plus both baselines
``quarterly_temperature.csv``         quarterly temperature and its anomalies
``quarterly_rainfall.csv``            quarterly rainfall and its anomalies

Manuscript items
----------------
Supplies the temperature and rainfall anomalies behind the climate-driver risk
matrices of Fig. 3c/d (through ``s07``).
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from cropi_lib.config import Config, add_config_arg
import cropi_extract_common as common

LOGGER = logging.getLogger("s03_climate_anomalies")

# First analysis year of the anomaly tables; the monthly record starts earlier so
# that the fifteen-year baseline is complete from this year onwards.
FIRST_ANOMALY_YEAR = 2000

# Rolling baselines: (length in years, minimum number of years required).
BASELINES = {"5y": (5, 3), "15y": (15, 10)}

# Month -> [(year offset, quarter), ...] for the overlapping reporting quarters.
QUARTER_ASSIGNMENT: dict[int, list[tuple[int, int]]] = {
    1: [(0, 1), (0, 2)],
    2: [(0, 2)],
    3: [(0, 2)],
    4: [(0, 2), (0, 3)],
    5: [(0, 3)],
    6: [(0, 3)],
    7: [(0, 3), (0, 4)],
    8: [(0, 4)],
    9: [(0, 4)],
    10: [(0, 4), (1, 1)],
    11: [(1, 1)],
    12: [(1, 1)],
}

QUARTERS = (1, 2, 3, 4)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    return parser.parse_args(argv)


def merge_monthly(cfg: Config) -> pd.DataFrame:
    """Concatenate the yearly monthly tables into one chronologically sorted record."""
    directory = common.config_path(cfg, "data.climate_monthly.dir")
    pattern = cfg.get("data.climate_monthly.pattern")
    files = sorted(directory.glob(pattern.format(year="*")))
    if not files:
        raise FileNotFoundError(f"No monthly climate tables found in {directory}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        LOGGER.debug("%s: %d rows", path.name, len(frame))
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["region_code", "year", "month"]).reset_index(drop=True)
    LOGGER.info("merged %d rows (%d-%d)", len(combined), combined["year"].min(), combined["year"].max())
    return combined


def to_quarters(monthly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the monthly record into the overlapping reporting quarters."""
    expanded = monthly[["region_code", "year", "month", "temperature_mean", "rainfall_sum"]].copy()
    expanded["assignment"] = expanded["month"].astype(int).map(QUARTER_ASSIGNMENT)
    expanded = expanded.explode("assignment", ignore_index=True)
    offsets = np.array([item[0] for item in expanded["assignment"]], dtype=int)
    expanded["quarter"] = [item[1] for item in expanded["assignment"]]
    expanded["q_year"] = expanded["year"].astype(int) + offsets
    expanded = expanded.drop(columns=["assignment"])

    quarters = expanded.groupby(["region_code", "q_year", "quarter"], as_index=False).agg(
        temperature_mean=("temperature_mean", "mean"),
        rainfall_sum=("rainfall_sum", "sum"),
        month_count=("temperature_mean", "count"),
    )
    quarters = quarters.rename(columns={"q_year": "year"})
    quarters = quarters.sort_values(["region_code", "year", "quarter"]).reset_index(drop=True)
    LOGGER.info("quarterly aggregation: %d rows", len(quarters))
    return quarters


def baseline(values: dict[tuple[int, int], tuple[float, float]], year: int, quarter: int,
             length: int, minimum: int) -> tuple[float, float, float, float] | None:
    """Mean baseline values of the ``length`` years before ``year`` and their anomalies.

    Returns ``(temperature base, temperature anomaly, rainfall base, rainfall
    anomaly percent)`` or ``None`` when fewer than ``minimum`` baseline years are
    available.
    """
    temperatures: list[float] = []
    rainfall: list[float] = []
    for baseline_year in range(year - length, year):
        values_row = values.get((baseline_year, quarter))
        if values_row is None:
            continue
        temperatures.append(values_row[0])
        rainfall.append(values_row[1])
    if len(temperatures) < minimum:
        return None
    temperature_base = np.mean(temperatures)
    rainfall_base = np.mean(rainfall)
    current_temperature, current_rainfall = values[(year, quarter)]
    temperature_anomaly = current_temperature - temperature_base
    rainfall_anomaly = (current_rainfall - rainfall_base) / rainfall_base * 100 if rainfall_base > 0 else np.nan
    return temperature_base, temperature_anomaly, rainfall_base, rainfall_anomaly


def quarterly_anomalies(quarters: pd.DataFrame, last_year: int) -> pd.DataFrame:
    """Attach five-year and fifteen-year baselines and anomalies to every quarter.

    The table runs from the first analysis year to ``last_year``, the last year
    of the monthly record; a quarter that opens the following year (the October
    to December months of a Q1) is therefore excluded.
    """
    records: list[dict] = []

    for region, region_frame in quarters.groupby("region_code", sort=True):
        values = {
            (int(year), int(quarter)): (float(temperature), float(rainfall))
            for year, quarter, temperature, rainfall in zip(
                region_frame["year"], region_frame["quarter"],
                region_frame["temperature_mean"], region_frame["rainfall_sum"])
        }
        for quarter in QUARTERS:
            for year in range(FIRST_ANOMALY_YEAR, last_year + 1):
                if (year, quarter) not in values:
                    continue
                current_temperature, current_rainfall = values[(year, quarter)]
                record: dict[str, float | int | str] = {
                    "region_code": region,
                    "year": year,
                    "quarter": quarter,
                    "temperature_mean": round(current_temperature, 3),
                    "rainfall_sum": round(current_rainfall, 3),
                }
                for label, (length, minimum) in BASELINES.items():
                    result = baseline(values, year, quarter, length, minimum)
                    if result is None:
                        record[f"temp_base_{label}"] = np.nan
                        record[f"temp_anomaly_{label}"] = np.nan
                        record[f"rain_base_{label}"] = np.nan
                        record[f"rain_anomaly_pct_{label}"] = np.nan
                        continue
                    temperature_base, temperature_anomaly, rainfall_base, rainfall_anomaly = result
                    record[f"temp_base_{label}"] = round(temperature_base, 3)
                    record[f"temp_anomaly_{label}"] = round(temperature_anomaly, 3)
                    record[f"rain_base_{label}"] = round(rainfall_base, 3)
                    record[f"rain_anomaly_pct_{label}"] = (round(rainfall_anomaly, 2)
                                                           if not np.isnan(rainfall_anomaly) else np.nan)
                records.append(record)

    columns = ["region_code", "year", "quarter", "temperature_mean", "rainfall_sum"]
    for label in BASELINES:
        columns += [f"temp_base_{label}", f"temp_anomaly_{label}",
                    f"rain_base_{label}", f"rain_anomaly_pct_{label}"]
    frame = pd.DataFrame(records, columns=columns)
    frame = frame.sort_values(["region_code", "year", "quarter"]).reset_index(drop=True)
    LOGGER.info("anomaly table: %d rows", len(frame))
    return frame


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = Config(args.config)

    monthly = merge_monthly(cfg)
    monthly.to_csv(common.output_path(cfg, "climate", "monthly_temperature_rainfall.csv"), index=False)

    quarters = to_quarters(monthly)
    anomaly = quarterly_anomalies(quarters, int(monthly["year"].max()))
    anomaly.to_csv(common.output_path(cfg, "climate", "quarterly_anomaly.csv"), index=False)

    temperature = anomaly[["region_code", "year", "quarter", "temperature_mean",
                           "temp_anomaly_5y", "temp_anomaly_15y"]]
    temperature.to_csv(common.output_path(cfg, "climate", "quarterly_temperature.csv"), index=False)

    rainfall = anomaly[["region_code", "year", "quarter", "rainfall_sum",
                        "rain_anomaly_pct_5y", "rain_anomaly_pct_15y"]]
    rainfall.to_csv(common.output_path(cfg, "climate", "quarterly_rainfall.csv"), index=False)
    LOGGER.info("climate tables written to %s", common.config_path(cfg, "outputs.dir") / "climate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())