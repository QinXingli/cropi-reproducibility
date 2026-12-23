#!/usr/bin/env python3
"""Progressive ROC analysis of quarterly CroPI as a shortfall classifier (Fig. 1b, Fig. S5).

Purpose
-------
Score every zone-year observation with an empirical, quintile-conditioned
shortfall probability and measure how the resulting ROC curve sharpens as the
growing-season stages accumulate (Q1 -> Q1-Q2 -> Q1-Q3 -> Q1-Q4).

For a cumulative set of quarters the scorer
1. bins each quarter's area-weighted CroPI into five quantile bins,
2. looks up P(PAI < 1.0) for every observed bin combination, keeping only
   combinations with at least ``MIN_PATTERN_SAMPLES`` observations,
3. assigns the overall shortfall frequency to observations whose combination is
   missing, and
4. computes the ROC curve and AUC of the shortfall score against the binary
   shortfall label.

Inputs (config keys)
--------------------
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``gaez_quarterly.csv`` - quarterly regional statistics.
``analysis.scales``      first scale is analysed (the figure uses the GAEZ scale).
``analysis.shortfall_threshold``  PAI threshold defining a shortfall (1.0).

Outputs
-------
``outputs/roc/auc_table.csv``   stage label, quarters, pattern count, n, AUC.
``outputs/roc/roc_curves.csv``   full ROC curve coordinates for every stage.

Manuscript items
----------------
Fig. 1b (progressive ROC curves; AUC 0.561 / 0.616 / 0.656 / 0.695 for
Q1, Q1-Q2, Q1-Q3, Q1-Q4, n = 8,566) and Fig. S5 (ROC curve data).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s05_roc_analysis")

N_BINS = 5                     # quintile bins per quarter
MIN_PATTERN_SAMPLES = 5        # minimum observations per bin combination
STAGES = [("Q1", ["Q1"]), ("Q1-Q2", ["Q1", "Q2"]),
          ("Q1-Q3", ["Q1", "Q2", "Q3"]), ("Q1-Q4", ["Q1", "Q2", "Q3", "Q4"])]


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


def load_quarterly(cfg: Config, scale: str) -> pd.DataFrame:
    """Quarterly regional statistics for one scale."""
    path = regional_stats_dir(cfg) / f"{scale}_quarterly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Quarterly regional table not found: {path}")
    return pd.read_csv(path)


def add_shortfall_label(df: pd.DataFrame, pai_column: str,
                        threshold: float) -> pd.DataFrame:
    """Binary label: production anomaly below the shortfall threshold."""
    df = df.copy()
    df["shortfall"] = (df[pai_column] < threshold).astype(int)
    return df


def build_lookup(df: pd.DataFrame, quarters: list[str]) -> dict[tuple, dict[str, float]]:
    """Mean shortfall probability per observed quintile-bin combination.

    Bin edges are quantiles of each quarter's CroPI values over the whole table;
    combinations with fewer than ``MIN_PATTERN_SAMPLES`` observations are dropped
    and later fall back to the overall shortfall frequency.
    """
    working = df.copy()
    bin_cols = []
    for quarter in quarters:
        column = f"CroPI_{quarter}_weighted"
        bin_col = f"{quarter}_bin"
        working[bin_col] = pd.qcut(working[column], q=N_BINS, labels=False,
                                   duplicates="drop")
        bin_cols.append(bin_col)

    lookup = (working.groupby(bin_cols, dropna=True)
              .agg(reduction_prob=("shortfall", "mean"),
                   sample_size=("shortfall", "count"))
              .reset_index())
    lookup = lookup[lookup["sample_size"] >= MIN_PATTERN_SAMPLES]
    return {tuple(row[bin_cols].to_numpy()): {"reduction_prob": row["reduction_prob"],
                                              "sample_size": row["sample_size"]}
            for _, row in lookup.iterrows()}


def score_observations(df: pd.DataFrame, quarters: list[str],
                       lookup: dict[tuple, dict[str, float]],
                       baseline: float) -> np.ndarray:
    """Shortfall score per observation (baseline when the pattern is unseen)."""
    bin_cols = [f"{q}_bin" for q in quarters]
    working = df.copy()
    for quarter in quarters:
        working[f"{quarter}_bin"] = pd.qcut(working[f"CroPI_{quarter}_weighted"],
                                            q=N_BINS, labels=False, duplicates="drop")
    scores = [lookup.get(tuple(row[bin_cols].to_numpy()), {"reduction_prob": baseline})
              ["reduction_prob"] for _, row in working.iterrows()]
    return np.asarray(scores, dtype=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    scale = cfg.get("analysis.scales", ["gaez"])[0]
    threshold = float(cfg.get("analysis.shortfall_threshold", 1.0))
    pai_column = "Production_anomaly"

    df = load_quarterly(cfg, scale)
    df = add_shortfall_label(df, pai_column, threshold)
    baseline = float(df["shortfall"].mean())
    LOGGER.info("%s quarterly table: %d observations, overall shortfall rate %.1f%%",
                scale, len(df), baseline * 100)

    auc_rows, curve_frames = [], []
    for label, quarters in STAGES:
        lookup = build_lookup(df, quarters)
        scores = score_observations(df, quarters, lookup, baseline)
        fpr, tpr, _ = roc_curve(df["shortfall"].to_numpy(), scores)
        auc_score = auc(fpr, tpr)
        LOGGER.info("%-6s AUC = %.4f (patterns=%d, n=%d)",
                    label, auc_score, len(lookup), len(df))
        auc_rows.append({"stage": label, "quarters": "+".join(quarters),
                         "n_bins": N_BINS, "min_pattern_samples": MIN_PATTERN_SAMPLES,
                         "n_patterns": len(lookup), "n_observations": len(df),
                         "baseline_rate": baseline, "AUC": auc_score})
        curve_frames.append(pd.DataFrame({"stage": label, "fpr": fpr, "tpr": tpr}))

    pd.DataFrame(auc_rows).to_csv(output_path(cfg, "roc", "auc_table.csv"), index=False)
    pd.concat(curve_frames, ignore_index=True).to_csv(
        output_path(cfg, "roc", "roc_curves.csv"), index=False)
    LOGGER.info("AUC table and ROC curves written to %s",
                output_path(cfg, "roc", "auc_table.csv").parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
