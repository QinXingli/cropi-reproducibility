#!/usr/bin/env python3
"""Conditional shortfall risk by early-season state and its persistence (Fig. 2b, Fig. 2c).

Purpose
-------
Quantify how the early-season CroPI state conditions the probability of a
production shortfall, and how often an early deficit persists to the end of the
growing season.

Panel A groups observations by the Q1 area-weighted CroPI into
``<0.90``, ``0.90-0.95``, ``0.95-1.00`` and ``>=1.00``, and reports the observed
shortfall frequency, its Wilson 95% confidence interval, the lift with respect to
the sample-wide frequency and the difference in percentage points.
Panel B follows the observations with a low Q1 state (``<0.90``) and reports how
they end the season in Q4: persistent low (``<0.90``), partial recovery
(``0.90-1.00``) or recovered (``>=1.00``).

Inputs (config keys)
--------------------
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``gaez_quarterly.csv`` - quarterly regional statistics.
``analysis.scales``               first scale is analysed (the GAEZ scale).
``analysis.q1_low_threshold``     low early-state threshold (0.90).
``analysis.shortfall_threshold``  PAI threshold defining a shortfall (1.0).

Outputs
-------
``outputs/risk_pathways/panel_a.csv``  Q1 group: n, events, probability, Wilson CI, lift.
``outputs/risk_pathways/panel_b.csv``  Q4 outcome of the low-Q1 cohort: n, share.

Manuscript items
----------------
Fig. 2b (Q1-conditional shortfall probability) and Fig. 2c (persistence and
recovery of the low-Q1 cohort): 55.1% (Wilson 52.7-57.4, n = 1,522, lift 1.34)
for Q1 < 0.90 versus 37.4% (lift 0.91) for Q1 >= 1.00; 340 / 363 / 819
observations (22.3% / 23.9% / 53.8%) for the 1,522 low-Q1 observations.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s06_risk_pathways")

Z_95 = 1.96
BIN_EDGES = [0.90, 0.95, 1.00]
BIN_LABELS = ["<0.90", "0.90-0.95", "0.95-1.00", "\u22651.00"]
OUTCOME_ROWS = [
    ("Persistent low", "Q4 <0.90"),
    ("Partial recovery", "0.90-1.00"),
    ("Recovered", "Q4 \u22651.00"),
]


def regional_stats_dir(cfg: Config) -> Path:
    """Directory holding the regenerated regional statistics tables."""
    override = cfg.get("data.regional_stats")
    if override:
        return cfg.resolve(override)
    return cfg.resolve(cfg.get("outputs.dir")) / "regional_stats"


def output_path(cfg: Config, *parts: str) -> Path:
    """Absolute output path (parent directories created)."""
    path = cfg.resolve(cfg.get("outputs.dir")).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def wilson_interval(events: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    p = events / total
    denominator = 1 + z ** 2 / total
    center = (p + z ** 2 / (2 * total)) / denominator
    half_width = z * np.sqrt((p * (1 - p) + z ** 2 / (4 * total)) / total) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def load_cohort(cfg: Config, scale: str, pai_column: str,
                shortfall_threshold: float) -> pd.DataFrame:
    """Quarterly table restricted to complete cases of all four stages plus PAI."""
    path = regional_stats_dir(cfg) / f"{scale}_quarterly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Quarterly regional table not found: {path}")
    df = pd.read_csv(path)
    required = [f"CroPI_Q{i}_weighted" for i in range(1, 5)] + [pai_column]
    df = df.dropna(subset=required).copy()
    df["shortfall"] = (df[pai_column] < shortfall_threshold).astype(int)
    return df


def panel_a(df: pd.DataFrame, baseline: float) -> pd.DataFrame:
    """Shortfall frequency by Q1 CroPI group, with Wilson CI and lift."""
    bins = [-np.inf] + BIN_EDGES + [np.inf]
    groups = pd.cut(df["CroPI_Q1_weighted"], bins=bins, labels=BIN_LABELS, right=False)
    rows = []
    for label in BIN_LABELS:
        subset = df[groups == label]
        n = len(subset)
        k = int(subset["shortfall"].sum())
        prob = k / n if n else np.nan
        ci_low, ci_high = wilson_interval(k, n) if n else (np.nan, np.nan)
        rows.append({"group": label, "n": n, "k": k, "prob": prob,
                     "ci_low": ci_low, "ci_high": ci_high,
                     "lift": prob / baseline if n else np.nan,
                     "pp_vs_baseline": (prob - baseline) * 100 if n else np.nan})
    return pd.DataFrame(rows)


def panel_b(df: pd.DataFrame, low_threshold: float) -> pd.DataFrame:
    """Q4 outcome distribution of the low-Q1 cohort."""
    cohort = df[df["CroPI_Q1_weighted"] < low_threshold]
    n_total = len(cohort)
    q4 = cohort["CroPI_Q4_weighted"].to_numpy()
    masks = [q4 < low_threshold,
             (q4 >= low_threshold) & (q4 < 1.0),
             q4 >= 1.0]
    rows = []
    for (state, detail), mask in zip(OUTCOME_ROWS, masks):
        count = int(np.sum(mask))
        rows.append({"state": state, "detail": detail, "n": count,
                     "share": count / n_total if n_total else np.nan})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    scale = cfg.get("analysis.scales", ["gaez"])[0]
    low_threshold = float(cfg.get("analysis.q1_low_threshold", 0.90))
    pai_column = "Production_anomaly"
    shortfall_threshold = float(cfg.get("analysis.shortfall_threshold", 1.0))

    df = load_cohort(cfg, scale, pai_column, shortfall_threshold)
    baseline = float(df["shortfall"].mean())
    LOGGER.info("%s cohort: %d complete observations, shortfall rate %.1f%%",
                scale, len(df), baseline * 100)

    groups = panel_a(df, baseline)
    groups.to_csv(output_path(cfg, "risk_pathways", "panel_a.csv"), index=False)
    for _, row in groups.iterrows():
        LOGGER.info("%-9s n=%4d P(shortfall)=%.1f%% (Wilson %.1f-%.1f) lift=%.2f",
                    row["group"], row["n"], row["prob"] * 100,
                    row["ci_low"] * 100, row["ci_high"] * 100, row["lift"])

    outcomes = panel_b(df, low_threshold)
    outcomes.to_csv(output_path(cfg, "risk_pathways", "panel_b.csv"), index=False)
    for _, row in outcomes.iterrows():
        LOGGER.info("%-17s (%s) n=%3d share=%.1f%%",
                    row["state"], row["detail"], row["n"], row["share"] * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
