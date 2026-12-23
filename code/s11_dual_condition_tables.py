#!/usr/bin/env python3
"""Multi-quarter low-CroPI rule table for production shortfalls (Table S2).

Purpose
-------
Screen every combination of quarter-specific CroPI thresholds
(``<0.85``, ``<0.90``, ``<0.95``, ``<1.00`` applied to Q1, Q2, Q3 and Q4) and
report, for the combinations with enough observations, the observed shortfall
frequency, a percentile bootstrap confidence interval, a one-sided binomial test
against 0.5, the lift over the sample-wide frequency and a qualitative level.

Inputs (config keys)
--------------------
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``gaez_quarterly.csv`` - quarterly regional statistics.
``analysis.scales``               first scale is analysed (the GAEZ scale).
``analysis.shortfall_threshold``  PAI threshold defining a shortfall (1.0).
``analysis.bootstrap_resamples``  bootstrap replicates (1,000).
``analysis.random_seed``          bootstrap seed.

Outputs
-------
``outputs/dual_condition/q4_reduction_lookup.xlsx``
    Ranked rule table (top 50) with the columns used in Table S2.

Manuscript items
----------------
Table S2: leading combination ``Q1<0.85 & Q2<0.95 & Q3<0.85 & Q4<0.85``,
90.1% shortfall frequency (83.1-95.8%), lift 2.19.
"""
from __future__ import annotations

import argparse
import logging
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s11_dual_condition_tables")

REDUCTION_THRESHOLDS = [0.85, 0.90, 0.95, 1.00]
MIN_SAMPLES = 10
TOP_N = 50
BOOTSTRAP_ALPHA = 0.05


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


def bootstrap_interval(values: np.ndarray, resamples: int, rng: np.random.Generator,
                       alpha: float = BOOTSTRAP_ALPHA) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of a binary vector."""
    if len(values) < 10:
        return np.nan, np.nan
    means = [rng.choice(values, size=len(values), replace=True).mean()
             for _ in range(resamples)]
    return tuple(np.percentile(means, [alpha / 2 * 100, (1 - alpha / 2) * 100]))


def significance_label(p_value: float) -> str:
    """Star notation used in the table."""
    if pd.isna(p_value):
        return "-"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def level_label(prob: float) -> str:
    """Qualitative risk level attached to a shortfall frequency."""
    if pd.isna(prob):
        return "-"
    if prob >= 0.85:
        return "Critical"
    if prob >= 0.75:
        return "High"
    if prob >= 0.65:
        return "Medium"
    return "Low"


def build_rules(df: pd.DataFrame, baseline: float, resamples: int,
                rng: np.random.Generator) -> pd.DataFrame:
    """Compute every threshold combination and its statistics."""
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    rows = []
    for thresholds in product(REDUCTION_THRESHOLDS, repeat=len(quarters)):
        mask = np.logical_and.reduce(
            [df[f"CroPI_{q}_weighted"] < t for q, t in zip(quarters, thresholds)])
        subset = df[mask]
        n = len(subset)
        condition = " & ".join(f"{q}<{t}" for q, t in zip(quarters, thresholds))
        row = {"condition": condition, "sample_size": n}
        if n < MIN_SAMPLES:
            row.update({"prob": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                        "p_value": np.nan, "lift": np.nan})
        else:
            events = int(subset["shortfall"].sum())
            prob = events / n
            ci_low, ci_high = bootstrap_interval(subset["shortfall"].to_numpy(),
                                                 resamples, rng)
            p_value = stats.binomtest(k=events, n=n, p=0.5,
                                      alternative="greater").pvalue
            row.update({"prob": prob, "ci_low": ci_low, "ci_high": ci_high,
                        "p_value": p_value,
                        "lift": prob / baseline if baseline > 0 else 0.0})
        rows.append(row)
    return pd.DataFrame(rows)


def format_table(rules: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Rank by shortfall frequency and lay out the published columns."""
    valid = rules.dropna(subset=["prob"]).sort_values("prob", ascending=False).head(top_n)
    out = pd.DataFrame({
        "condition": valid["condition"],
        "sample_size": valid["sample_size"],
        "Reduction_Prob_%": (valid["prob"] * 100).round(1),
        "95%_CI": [f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"
                   for lo, hi in zip(valid["ci_low"], valid["ci_high"])],
        "Significance": valid["p_value"].apply(significance_label),
        "Lift": valid["lift"].round(2),
        "Level": valid["prob"].apply(level_label),
    })
    return out.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    parser.add_argument("--scale", default="gaez",
                        help="Aggregation scale of the rule screen (default: gaez, Table S2).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    pai_column = "Production_anomaly"
    shortfall_threshold = float(cfg.get("analysis.shortfall_threshold", 1.0))
    resamples = int(cfg.get("analysis.bootstrap_resamples", 1000))
    seed = int(cfg.get("analysis.random_seed", 0))

    path = regional_stats_dir(cfg) / f"{args.scale}_quarterly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Quarterly regional table not found: {path}")
    df = pd.read_csv(path)
    df = df.dropna(subset=[f"CroPI_Q{i}_weighted" for i in range(1, 5)] + [pai_column]).copy()
    df["shortfall"] = (df[pai_column] < shortfall_threshold).astype(int)
    baseline = float(df["shortfall"].mean())
    LOGGER.info("%s cohort: %d observations, shortfall rate %.1f%%",
                args.scale, len(df), baseline * 100)

    rng = np.random.default_rng(seed)
    rules = build_rules(df, baseline, resamples, rng)
    table = format_table(rules, TOP_N)
    table.to_excel(output_path(cfg, "dual_condition", "q4_reduction_lookup.xlsx"), index=False)

    top = table.iloc[0]
    LOGGER.info("Top rule: %s -> %.1f%% %s, lift %.2f (n=%d)",
                top["condition"], top["Reduction_Prob_%"], top["95%_CI"],
                top["Lift"], top["sample_size"])
    LOGGER.info("Rule table (%d rows) written to %s", len(table),
                output_path(cfg, "dual_condition", "q4_reduction_lookup.xlsx"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
