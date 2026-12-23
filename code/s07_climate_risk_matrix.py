#!/usr/bin/env python3
"""Early-season biophysical state crossed with late-season climate stress (Fig. 3, Table S3).

Purpose
-------
Test whether the early-season CroPI state locks in the production outcome
independently of the late-season weather. Observations are split by hemisphere,
because the growing season sits inside the calendar year in the north and
straddles two years in the south:

* northern hemisphere (NH): early state = current-year Q2 area-weighted CroPI,
  late-season weather = Q3-Q4;
* southern hemisphere (SH): early state = previous-year Q3+Q4 cumulative CroPI,
  late-season weather = Q1-Q2.

The early state is binned into ``<0.90``, ``0.90-0.95``, ``0.95-1.00``,
``1.00-1.05`` and ``>=1.05``; the late-season weather is classified from the
mean temperature and rainfall anomaly into five physical classes (hot & dry,
hot, dry, near-normal, cool & wet). Each cell reports the shortfall frequency,
its percentile bootstrap interval, the lift over the hemisphere-wide frequency
and a one-sided binomial test against 0.5. Counterfactual contrasts compare a
poor early state under normal weather with a good early state under hot-dry
weather (one-sided Fisher exact test), and the intermediate band under normal
versus hot-dry weather.

Inputs (config keys)
--------------------
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``gaez_annual.csv``  - annual regional statistics.
    ``gaez_quarterly.csv`` - quarterly regional statistics (NH early state).
``data.regional_stats_q34`` (optional, default ``<outputs>/regional_stats``)
    ``gaez_annual_q34.csv`` - Q3+Q4-only annual rolling CroPI (SH early state).
``data.climate_quarterly_anomaly`` (optional)
    quarterly temperature/rainfall anomaly table; default
    ``<outputs>/climate/quarterly_anomaly.csv``.
``analysis.weather_thresholds``  hot/cool temperature and dry/wet rainfall limits.
``analysis.risk_matrix_bootstrap_seed``  bootstrap seed (default 42).
``analysis.bootstrap_resamples``  bootstrap replicates (1,000).

Outputs
-------
``outputs/climate_matrix/nh.csv``  NH matrix (published layout).
``outputs/climate_matrix/sh.csv``  SH matrix (published layout).
``outputs/climate_matrix/early_state_summary.csv``
    Shortfall frequency by hemisphere and early-state bin (all weather classes).
``outputs/climate_matrix/counterfactual.csv``
    Counterfactual scenarios A1/A2/B1/B2/C1/C2 per hemisphere.
``outputs/climate_matrix/tests.csv``
    Fisher exact tests of the counterfactual contrasts.

Manuscript items
----------------
Fig. 3 and the Section 2.3 statistics: NH 50.5% (n = 713) for the low early
state versus 30.8% (n = 1,791) for the high early state; hot-dry with a good
early state 56.7% (n = 326); intermediate band 42.7% versus 61.8%
(Fisher P = 0.0002); SH 33.0%, and 25.7% -> 57.0% (n = 79).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s07_climate_risk_matrix")

EARLY_BINS = [0.90, 0.95, 1.00, 1.05]
EARLY_LABELS = ["<0.9", "0.9-0.95", "0.95-1.0", "1.0-1.05", "\u22651.05"]
LATE_QUARTERS = {"NH": [3, 4], "SH": [1, 2]}
WEATHER_ORDER = ["Hot & Dry\n(severe)", "Hot\n(moderate)", "Dry\n(moderate)",
                 "Near-normal", "Cool & Wet\n(favorable)"]
MIN_CELL_SAMPLES = 15
DEFAULT_BOOTSTRAP_SEED = 42
HOT_DRY = WEATHER_ORDER[0]
NEAR_NORMAL = WEATHER_ORDER[3]
COOL_WET = WEATHER_ORDER[4]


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


def climate_table_path(cfg: Config) -> Path:
    """Quarterly anomaly table produced by the climate step."""
    override = cfg.get("data.climate_quarterly_anomaly")
    if override:
        return cfg.resolve(override)
    return cfg.resolve(cfg.get("outputs.dir")) / "climate" / "quarterly_anomaly.csv"


def weather_thresholds(cfg: Config) -> dict[str, float]:
    """Physical weather thresholds in degrees Celsius and per cent of normal."""
    raw = cfg.get("analysis.weather_thresholds", {}) or {}
    return {"hot": float(raw.get("hot", 0.5)),
            "cool": float(raw.get("cool", -0.3)),
            "dry": float(raw.get("dry", -0.15)) * 100.0,
            "wet": float(raw.get("wet", 0.10)) * 100.0}


def classify_weather(temp: float, rain: float, limits: dict[str, float]) -> str:
    """Physical class of the late-season weather."""
    if np.isnan(temp) or np.isnan(rain):
        return NEAR_NORMAL
    if temp > limits["hot"] and rain < limits["dry"]:
        return HOT_DRY
    if temp > limits["hot"]:
        return WEATHER_ORDER[1]
    if rain < limits["dry"]:
        return WEATHER_ORDER[2]
    if temp < limits["cool"] and rain > limits["wet"]:
        return COOL_WET
    return NEAR_NORMAL


def load_panel(cfg: Config, scale: str, years: tuple[int, int]) -> pd.DataFrame:
    """Merge climate anomalies with the annual and quarterly CroPI tables."""
    stats_dir = regional_stats_dir(cfg)
    annual = pd.read_csv(stats_dir / f"{scale}_annual.csv")
    quarterly = pd.read_csv(stats_dir / f"{scale}_quarterly.csv")
    climate = pd.read_csv(climate_table_path(cfg))
    climate = climate[(climate["year"] >= years[0]) & (climate["year"] <= years[1])]

    climate_annual = climate.groupby(["region_code", "year"]).agg(
        temp_anomaly_mean=("temp_anomaly_5y", "mean"),
        rain_anomaly_mean=("rain_anomaly_pct_5y", "mean")).reset_index()
    climate_quarterly = climate.pivot_table(
        index=["region_code", "year"], columns="quarter",
        values=["temp_anomaly_5y", "rain_anomaly_pct_5y"], aggfunc="first")
    climate_quarterly.columns = [f"{name}_Q{quarter}"
                                 for name, quarter in climate_quarterly.columns]
    climate_quarterly = climate_quarterly.reset_index()

    panel = annual.merge(climate_annual, left_on=["region_name", "year"],
                         right_on=["region_code", "year"], how="inner",
                         suffixes=("", "_climate"))
    panel = panel.merge(climate_quarterly, left_on=["region_name", "year"],
                        right_on=["region_code", "year"], how="left",
                        suffixes=("", "_climate_q"))

    early_nh = quarterly[["region_name", "year", "CroPI_Q2_weighted"]].rename(
        columns={"CroPI_Q2_weighted": "early_cropi_NH"})
    panel = panel.merge(early_nh, on=["region_name", "year"], how="left")

    q34_dir = cfg.get("data.regional_stats_q34")
    q34_path = (cfg.resolve(q34_dir) if q34_dir else stats_dir) / f"{scale}_annual_q34.csv"
    if q34_path.exists():
        q34 = pd.read_csv(q34_path)[["region_code", "region_name", "year",
                                     "CroPI_Q4_weighted"]]
        q34 = q34.rename(columns={"CroPI_Q4_weighted": "early_cropi_SH"})
        q34["year"] = q34["year"] + 1
        panel = panel.merge(q34, on=["region_name", "year"], how="left")
    else:
        LOGGER.warning("Q3+Q4-only rolling table not found (%s). The SH early state "
                       "falls back to the full-year Q4 value, which does NOT reproduce "
                       "the published SH matrix; supply %s to recover it.",
                       q34_path, q34_path)
        panel["early_cropi_SH"] = panel["CroPI_Q4_weighted"]

    panel = panel.dropna(subset=["CroPI_Q4_weighted", "Production_anomaly"]).copy()
    panel["is_reduction"] = (panel["Production_anomaly"] < 1.0).astype(int)
    return panel


def bootstrap_interval(values: np.ndarray, resamples: int, seed: int,
                       alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of a binary vector.

    A dedicated generator per cell reproduces the reference implementation,
    which seeded a new generator for every interval.
    """
    if len(values) < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean()
             for _ in range(resamples)]
    return tuple(np.percentile(means, [alpha / 2 * 100, (1 - alpha / 2) * 100]))


def hemisphere_panel(panel: pd.DataFrame, hemisphere: str,
                     limits: dict[str, float]) -> tuple[pd.DataFrame, float]:
    """Restrict to one hemisphere, define the early state and the weather classes.

    The hemisphere-wide shortfall frequency is measured before observations
    without an early state are dropped, which is the reference the published
    lift values use.
    """
    subset = panel[panel["hemisphere"] == hemisphere].copy()
    baseline = float(subset["is_reduction"].mean())
    subset = subset.dropna(subset=[f"early_cropi_{hemisphere}"]).copy()
    subset["early_cropi"] = subset[f"early_cropi_{hemisphere}"]

    late = LATE_QUARTERS[hemisphere]
    subset["late_temp"] = subset[[f"temp_anomaly_5y_Q{q}" for q in late]].mean(axis=1)
    subset["late_rain"] = subset[[f"rain_anomaly_pct_5y_Q{q}" for q in late]].mean(axis=1)
    subset["weather"] = [classify_weather(t, r, limits)
                         for t, r in zip(subset["late_temp"], subset["late_rain"])]
    subset["early_bin"] = pd.cut(subset["early_cropi"],
                                 bins=[-np.inf] + EARLY_BINS + [np.inf],
                                 labels=EARLY_LABELS)
    LOGGER.info("%s: %d observations with an early state, shortfall rate %.1f%%",
                hemisphere, len(subset), baseline * 100)
    return subset, baseline


def risk_matrix(subset: pd.DataFrame, baseline: float, resamples: int,
                seed: int) -> pd.DataFrame:
    """Shortfall frequency matrix (weather class x early-state bin)."""
    rows = []
    for weather in WEATHER_ORDER:
        for label in EARLY_LABELS:
            cell = subset[(subset["weather"] == weather) & (subset["early_bin"] == label)]
            n = len(cell)
            if n >= MIN_CELL_SAMPLES:
                events = int(cell["is_reduction"].sum())
                prob = events / n
                ci_low, ci_high = bootstrap_interval(cell["is_reduction"].to_numpy(),
                                                     resamples, seed)
                p_value = stats.binomtest(events, n, 0.5, alternative="greater").pvalue
                rows.append({"Climate_Stress": weather, "Early_CroPI_State": label,
                             "Sample_Size": n, "Reduction_Prob": prob,
                             "Lift": prob / baseline if baseline > 0 else np.nan,
                             "CI_Lower": ci_low, "CI_Upper": ci_high,
                             "P_Value": p_value})
            else:
                rows.append({"Climate_Stress": weather, "Early_CroPI_State": label,
                             "Sample_Size": n, "Reduction_Prob": np.nan,
                             "Lift": np.nan, "CI_Lower": np.nan, "CI_Upper": np.nan,
                             "P_Value": np.nan})
    return pd.DataFrame(rows)


def early_state_summary(subset: pd.DataFrame, hemisphere: str) -> pd.DataFrame:
    """Shortfall frequency by early-state bin, pooled over weather classes."""
    rows = []
    for label in EARLY_LABELS:
        cell = subset[subset["early_bin"] == label]
        rows.append({"hemisphere": hemisphere, "early_bin": label,
                     "n": len(cell),
                     "reduction_prob": cell["is_reduction"].mean() if len(cell) else np.nan})
    return pd.DataFrame(rows)


def counterfactual(subset: pd.DataFrame, hemisphere: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contrasts between early state and late-season weather."""
    low = subset["early_cropi"] < 0.90
    high = subset["early_cropi"] >= 1.05
    medium = (subset["early_cropi"] >= 0.95) & (subset["early_cropi"] < 1.05)

    scenarios = [
        ("A1", "Bad foundation + Normal weather", "Early<0.90 & Near-normal", low, NEAR_NORMAL),
        ("A2", "Bad foundation + Best weather", "Early<0.90 & Cool & Wet", low, COOL_WET),
        ("B1", "Good foundation + Worst weather", "Early>=1.05 & Hot & Dry", high, HOT_DRY),
        ("B2", "Good foundation + Normal weather", "Early>=1.05 & Near-normal", high, NEAR_NORMAL),
        ("C1", "Medium foundation + Normal weather",
         "0.95<=Early<1.05 & Near-normal", medium, NEAR_NORMAL),
        ("C2", "Medium foundation + Worst weather",
         "0.95<=Early<1.05 & Hot & Dry", medium, HOT_DRY),
    ]
    rows = []
    for code, description, condition, mask, weather in scenarios:
        group = subset[mask & (subset["weather"] == weather)]
        n = len(group)
        events = int(group["is_reduction"].sum())
        rows.append({"hemisphere": hemisphere, "scenario": code,
                     "description": description, "condition": condition,
                     "n": n, "events": events,
                     "reduction_prob": events / n if n else np.nan})
    data = pd.DataFrame(rows).set_index("scenario")

    def fisher(code_a: str, code_b: str, alternative: str, label: str) -> None:
        n_a, n_b = int(data.loc[code_a, "n"]), int(data.loc[code_b, "n"])
        if n_a < 10 or n_b < 10:
            tests.append({"hemisphere": hemisphere, "contrast": label,
                          "odds_ratio": np.nan, "p_value": np.nan})
            return
        k_a = int(data.loc[code_a, "events"])
        k_b = int(data.loc[code_b, "events"])
        odds_ratio, p_value = stats.fisher_exact([[k_a, n_a - k_a], [k_b, n_b - k_b]],
                                                 alternative=alternative)
        LOGGER.info("%s %s: %.1f%% (n=%d) vs %.1f%% (n=%d), Fisher P=%.4g",
                    hemisphere, label, 100 * k_a / n_a, n_a, 100 * k_b / n_b, n_b, p_value)
        tests.append({"hemisphere": hemisphere, "contrast": label,
                      "odds_ratio": odds_ratio, "p_value": p_value})

    tests: list[dict[str, object]] = []
    fisher("A1", "B1", "greater", "bad_foundation_normal_vs_good_foundation_hot_dry")
    fisher("C1", "C2", "less", "medium_foundation_normal_vs_hot_dry")
    return data.reset_index().drop(columns=["events"]), pd.DataFrame(tests)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    scale = cfg.get("analysis.scales", ["gaez"])[0]
    years = tuple(cfg.get("analysis.years_cropi", [2005, 2025]))
    years = (int(years[0]), min(int(years[1]), int(cfg.get("analysis.years_pai", [2005, 2022])[1])))
    resamples = int(cfg.get("analysis.bootstrap_resamples", 1000))
    seed = int(cfg.get("analysis.risk_matrix_bootstrap_seed", DEFAULT_BOOTSTRAP_SEED))
    limits = weather_thresholds(cfg)

    panel = load_panel(cfg, scale, years)
    LOGGER.info("Merged panel: %d observations, %d zones, years %d-%d",
                len(panel), panel["region_name"].nunique(),
                panel["year"].min(), panel["year"].max())

    summary_frames, counter_frames, test_frames = [], [], []
    for hemisphere in ("NH", "SH"):
        subset, baseline = hemisphere_panel(panel, hemisphere, limits)
        matrix = risk_matrix(subset, baseline, resamples, seed)
        matrix.to_csv(output_path(cfg, "climate_matrix", f"{hemisphere.lower()}.csv"),
                      index=False)
        summary_frames.append(early_state_summary(subset, hemisphere))
        counter, tests = counterfactual(subset, hemisphere)
        counter_frames.append(counter)
        test_frames.append(tests)

        pivot = matrix.pivot(index="Climate_Stress", columns="Early_CroPI_State",
                             values="Reduction_Prob").reindex(columns=EARLY_LABELS)
        LOGGER.info("%s shortfall probability matrix:\n%s", hemisphere,
                    pivot.to_string(float_format="{:.3f}".format))

    pd.concat(summary_frames, ignore_index=True).to_csv(
        output_path(cfg, "climate_matrix", "early_state_summary.csv"), index=False)
    pd.concat(counter_frames, ignore_index=True).to_csv(
        output_path(cfg, "climate_matrix", "counterfactual.csv"), index=False)
    pd.concat(test_frames, ignore_index=True).to_csv(
        output_path(cfg, "climate_matrix", "tests.csv"), index=False)
    LOGGER.info("Risk matrices written to %s",
                output_path(cfg, "climate_matrix", "nh.csv").parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
