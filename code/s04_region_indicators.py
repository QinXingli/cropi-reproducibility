#!/usr/bin/env python3
"""Regional indicators of CroPI-versus-PAI agreement (Fig. 1a, Fig. 1c).

Purpose
-------
Aggregate the per-region yearly statistics produced by ``s02_extract_annual_stats``
into (i) zone-level agreement indicators, (ii) pooled correlations by spatial
scale and quarter, and (iii) cropland-area quartile statistics used for the
area-dependence panel.

Inputs (config keys)
--------------------
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``{scale}_annual.csv`` - annual regional statistics with columns
    ``scale, region_code, region_name, hemisphere, year, CroPI_Q1..Q4_weighted,``
    ``Production_total_MT, Production_anomaly, ..., Cropland_Area_Pixels,``
    ``Cropland_Fraction`` (the last two only for the GAEZ scale).
``analysis.scales``      scales to process.
``analysis.quarters``    quarters for the pooled correlation table.

Outputs
-------
``outputs/region_indicators/{scale}.csv``
    Per-zone Pearson R, R2, Spearman rho, Kendall tau, directional accuracy (DA)
    and anomaly agreement index (AAI), computed on the annual (Q4 rolling) series.
``outputs/fig1/region_level_summary.csv``
    Zone-level table (R, P value, mean production, cropland fraction, cropland
    area in pixels) for the GAEZ zones with at least ten valid years.
``outputs/fig1/cropland_area_group_stats.csv``
    Quartile statistics of R by cropland area, with the bottom/top quartile
    Welch t-test reported on stdout.
``outputs/pooled_r_by_scale.csv``
    Pooled Pearson R by scale, table (annual/quarterly), quarter, n.

Manuscript items
----------------
Fig. 1a (pooled correlation by scale and growing-season stage), Fig. 1c
(correlation versus cropland area of GAEZ zones; medians 0.290 / 0.378,
Welch t-test P = 0.269).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr, ttest_ind

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s04_region_indicators")

# Frozen reference files carry the legacy scale label for the bio-physical zones.
SCALE_LABELS = {"gaez": "aez_gaez", "country": "country", "province": "province"}

MIN_YEARS_INDICATOR = 3      # minimum years for a zone-level indicator row
MIN_YEARS_AREA = 10          # minimum valid years for the Fig. 1c zone table
CROPI_ANOMALY_THRESHOLD = 0.0
PAI_ANOMALY_THRESHOLD = 0.0

AREA_QUARTILE_LABELS = [
    "Bottom 25%\n(Small cropland area)",
    "Middle-Low",
    "Middle-High",
    "Top 25%\n(Large cropland area)",
]


def output_path(cfg: Config, *parts: str) -> Path:
    """Absolute output path (parent directories created)."""
    path = cfg.resolve(cfg.get("outputs.dir")).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def output_dir(cfg: Config, *parts: str) -> Path:
    """Absolute output directory (created if needed)."""
    path = cfg.resolve(cfg.get("outputs.dir")).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def regional_stats_dir(cfg: Config) -> Path:
    """Directory holding the regenerated regional statistics tables."""
    override = cfg.get("data.regional_stats")
    if override:
        return cfg.resolve(override)
    return cfg.resolve(cfg.get("outputs.dir")) / "regional_stats"


def load_table(cfg: Config, scale: str, table: str) -> pd.DataFrame:
    """Read one regional statistics table (``table`` is ``annual`` or ``quarterly``)."""
    path = regional_stats_dir(cfg) / f"{scale}_{table}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Regional statistics table not found: {path}")
    return pd.read_csv(path)


def zone_indicators(group: pd.DataFrame) -> dict[str, float] | None:
    """Agreement indicators for one zone, computed on its annual series."""
    group = group.sort_values("year")
    cropi = group["CroPI_Q4_weighted"].to_numpy(dtype=float)
    pai = group["Production_anomaly"].to_numpy(dtype=float)
    if len(cropi) < MIN_YEARS_INDICATOR:
        return None

    pearson_r, _ = pearsonr(cropi, pai)
    spearman_r, _ = spearmanr(cropi, pai)
    kendall_r, _ = kendalltau(cropi, pai)

    cropi_diff = np.sign(np.diff(cropi))
    pai_diff = np.sign(np.diff(pai))
    da_count = int(np.sum(cropi_diff == pai_diff))

    cropi_flags = np.abs(cropi - 1.0) >= CROPI_ANOMALY_THRESHOLD
    pai_flags = np.abs(pai - 1.0) >= PAI_ANOMALY_THRESHOLD
    both = int(np.sum(cropi_flags & pai_flags))
    union = int(np.sum(cropi_flags | pai_flags))

    return {
        "R": pearson_r,
        "R2": pearson_r ** 2,
        "Spearman_rho": spearman_r,
        "Kendall_tau": kendall_r,
        "DA": da_count / len(cropi_diff),
        "DA_years_match": da_count,
        "Total_years_changes": len(cropi_diff),
        "AAI": both / union if union > 0 else np.nan,
        "AAI_both_count": both,
        "AAI_total_union": union,
    }


def build_indicators(df: pd.DataFrame, scale: str) -> pd.DataFrame:
    """Zone-level indicator table for one scale."""
    rows: list[dict[str, object]] = []
    for (_, code), group in df.groupby(["scale", "region_code"]):
        metrics = zone_indicators(group)
        if metrics is None:
            continue
        rows.append({"scale": SCALE_LABELS.get(scale, scale), "region_code": code, **metrics})
    return pd.DataFrame(rows)


def pooled_r_table(tables: dict[str, pd.DataFrame], scale: str) -> pd.DataFrame:
    """Pooled Pearson R between each quarter's CroPI and PAI, per table."""
    rows = []
    for table_name, df in tables.items():
        valid_pai = df.dropna(subset=["Production_anomaly"])
        quarter_cols = [c for c in df.columns
                        if c.startswith("CroPI_Q") and c.endswith("_weighted")]
        for column in sorted(quarter_cols, key=lambda name: int(name[7:-9])):
            quarter = int(column[7:-9])
            valid = valid_pai.dropna(subset=[column])
            r, p = pearsonr(valid[column], valid["Production_anomaly"])
            rows.append({
                "scale": scale, "table": table_name, "quarter": f"Q{quarter}",
                "n": len(valid), "R": r, "p_value": p,
            })
    return pd.DataFrame(rows)


def region_level_summary(df: pd.DataFrame, quarter_col: str,
                         min_years: int) -> pd.DataFrame:
    """Zone-level R, mean production, cropland fraction and cropland area (pixels)."""
    rows = []
    for code, group in df.groupby("region_code"):
        valid = group.dropna(subset=[quarter_col, "Production_anomaly"])
        if len(valid) < min_years:
            continue
        try:
            r, p = pearsonr(valid[quarter_col], valid["Production_anomaly"])
        except ValueError:
            continue
        rows.append({
            "region_code": code,
            "R": r,
            "P_value": p,
            "Avg_Prod_MMT": valid["Production_total_MT"].mean() / 1e6,
            "Cropland_Fraction": group["Cropland_Fraction"].iloc[0],
            "Cropland_Area_Pixels": group["Cropland_Area_Pixels"].iloc[0],
        })
    return pd.DataFrame(rows)


def quartile_group_stats(df: pd.DataFrame, value_col: str, group_col: str,
                         labels: list[str]) -> pd.DataFrame:
    """Quartile summary of R for a grouping variable."""
    grouped = df.copy()
    grouped[group_col] = pd.qcut(grouped[value_col], 4, labels=labels, duplicates="drop")
    summary = grouped.groupby(group_col, observed=False).agg(
        n_regions=("R", "count"),
        R_mean=("R", "mean"),
        R_std=("R", "std"),
        R_min=("R", "min"),
        R_q1=("R", lambda x: x.quantile(0.25)),
        R_median=("R", "median"),
        R_q3=("R", lambda x: x.quantile(0.75)),
        R_max=("R", "max"),
        GroupVar_mean=(value_col, "mean"),
        GroupVar_min=(value_col, "min"),
        GroupVar_q1=(value_col, lambda x: x.quantile(0.25)),
        GroupVar_median=(value_col, "median"),
        GroupVar_q3=(value_col, lambda x: x.quantile(0.75)),
        GroupVar_max=(value_col, "max"),
    ).reset_index()
    return summary


def compare_extremes(df: pd.DataFrame, group_col: str, value_col: str = "R") -> tuple[float, float]:
    """Welch t-test of R between the top and bottom quartiles."""
    labels = list(df[group_col].cat.categories)
    bottom = df.loc[df[group_col] == labels[0], value_col].dropna()
    top = df.loc[df[group_col] == labels[-1], value_col].dropna()
    t_stat, p_val = ttest_ind(top, bottom, equal_var=False)
    LOGGER.info("Top quartile: n=%d mean=%.4f median=%.4f", len(top), top.mean(), top.median())
    LOGGER.info("Bottom quartile: n=%d mean=%.4f median=%.4f",
                len(bottom), bottom.mean(), bottom.median())
    LOGGER.info("Welch t-test top vs bottom: t=%.4f, P=%.6f", t_stat, p_val)
    return t_stat, p_val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    scales = cfg.get("analysis.scales", ["gaez", "country", "province"])
    indicators_dir = output_dir(cfg, "region_indicators")
    fig1_dir = output_dir(cfg, "fig1")

    pooled_frames = []
    for scale in scales:
        annual = load_table(cfg, scale, "annual")
        quarterly = load_table(cfg, scale, "quarterly")

        indicators = build_indicators(annual, scale)
        indicators.to_csv(output_path(cfg, "region_indicators", f"{scale}.csv"), index=False)
        LOGGER.info("%s: %d zones with indicators, %d rows in annual table",
                    scale, len(indicators), len(annual))

        pooled_frames.append(pooled_r_table({"annual": annual, "quarterly": quarterly}, scale))

    pooled = pd.concat(pooled_frames, ignore_index=True)
    pooled.to_csv(output_path(cfg, "pooled_r_by_scale.csv"), index=False)
    for _, row in pooled[pooled.table == "annual"].iterrows():
        LOGGER.info("pooled R (%s, %s, %s): %.4f (n=%d)",
                    row.scale, row.table, row.quarter, row.R, row.n)

    # Fig. 1c uses the bio-physical (GAEZ) zones.
    gaez_annual = load_table(cfg, "gaez", "annual")
    region_df = region_level_summary(gaez_annual, "CroPI_Q4_weighted", MIN_YEARS_AREA)
    region_df.to_csv(fig1_dir / "region_level_summary.csv", index=False)
    LOGGER.info("GAEZ zone-level table: %d zones", len(region_df))

    area_stats = quartile_group_stats(region_df, "Cropland_Area_Pixels", "Area_Group",
                                      AREA_QUARTILE_LABELS)
    area_stats.to_csv(fig1_dir / "cropland_area_group_stats.csv", index=False)
    compare_extremes(
        region_df.assign(
            Area_Group=pd.qcut(region_df["Cropland_Area_Pixels"], 4,
                               labels=AREA_QUARTILE_LABELS, duplicates="drop")),
        "Area_Group",
    )
    LOGGER.info("Region indicators written to %s, figure tables to %s",
                indicators_dir, fig1_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
