#!/usr/bin/env python3
"""External comparison with the Harmonized Food Insecurity Dataset (Fig. S4).

Purpose
-------
Compare country-year CroPI with independently reported food-insecurity levels.
The dataset is dominated by structurally food-insecure countries, so between-
country differences confound the pooled correlation; the primary test therefore
removes each country's own mean from both series and correlates the within-country
anomalies. Per-country correlations, the persistence of the early-season signal,
a lock-in contrast (CroPI < 0.90 versus other years inside the same country) and
a cross-country ROC are reported as supporting evidence.

Inputs (config keys)
--------------------
``data.hfid``  HFID country-month file (``hfid_v1.csv``).
``outputs.dir`` (or ``data.regional_stats`` when set)
    ``country_annual.csv`` - country-level annual regional statistics.
``analysis.years_pai``  analysis window.

Outputs
-------
``outputs/hfid/merged.csv``      merged country-year table.
``outputs/hfid/demeaned.csv``    within-country anomalies of the eligible countries.
``outputs/hfid/per_country.csv`` per-country correlations.
``outputs/hfid/stats.csv``       headline statistics.

Manuscript items
----------------
Fig. S4 and Section 3.5: 297 within-country paired deviations in 38 countries,
Spearman rho = -0.04626 (P = 0.4270); cross-country Pearson r = 0.04970
(P = 0.3886; n = 303).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import auc, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cropi_lib.config import Config, add_config_arg  # noqa: E402

LOGGER = logging.getLogger("s10_hfid_comparison")

# HFID ADMIN0 name -> CroPI region_name (naming-convention differences).
COUNTRY_NAME_MAP = {
    "C\u00f4te d'Ivoire": "Cote d'Ivoire",
    "Democratic Republic of the Congo": "Democratic Republic of the Congo",
    "Republic of Congo": "Congo",
    "Congo": "Congo",
    "Swaziland": "Eswatini",
    "eSwatini": "Eswatini",
    "Lao PDR": "Lao People's Democratic Republic",
    "Laos": "Lao People's Democratic Republic",
    "Myanmar": "Myanmar",
    "Syria": "Syrian Arab Republic",
    "Tanzania": "United Republic of Tanzania",
    "Venezuela": "Venezuela, Bolivarian Republic of",
    "Viet Nam": "Viet Nam",
    "Palestine": "Palestine, State of",
    "Gambia": "Gambia",
    "Iran": "Iran, Islamic Republic of",
    "South Korea": "Republic of Korea",
    "North Korea": "Democratic People's Republic of Korea",
    "Bolivia": "Bolivia, Plurinational State of",
}

CROPI_STATE_EDGES = [-np.inf, 0.90, 0.95, 1.00, 1.05, np.inf]
CROPI_STATE_LABELS = ["<0.90", "0.90-0.95", "0.95-1.00", "1.00-1.05", ">=1.05"]
MIN_YEARS_DEMEAN = 3
MIN_YEARS_PER_COUNTRY = 4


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


def load_hfid_country_year(hfid_path: Path, years: tuple[int, int]) -> pd.DataFrame:
    """Aggregate the sub-national monthly HFID records to country-year indicators."""
    df = pd.read_csv(hfid_path, keep_default_na=False)
    for column in ["ipc_phase_fews", "ipc_phase_ipcch", "fcs_lit", "rcsi_lit",
                   "fcs_rt mean"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["year"] = df["year_month"].str[:4].astype(int)
    df = df[(df["year"] >= years[0]) & (df["year"] <= years[1])]
    LOGGER.info("HFID records %d-%d: %d, countries: %d",
                years[0], years[1], len(df), df["iso3"].nunique())

    df["phase_best"] = df["ipc_phase_ipcch"].fillna(df["ipc_phase_fews"])
    df_phase = df[df["phase_best"].notna()].copy()
    df_phase["is_crisis"] = (df_phase["phase_best"] >= 3).astype(int)
    df_phase["is_emergency"] = (df_phase["phase_best"] >= 4).astype(int)

    region_map = (df[["iso3", "region"]].drop_duplicates()
                  .groupby("iso3")["region"].first().reset_index())
    phase_cy = df_phase.groupby(["iso3", "ADMIN0", "year"]).agg(
        n_admin_units=("is_crisis", "count"),
        crisis_frac=("is_crisis", "mean"),
        emergency_frac=("is_emergency", "mean"),
        mean_phase=("phase_best", "mean"),
        max_phase=("phase_best", "max"),
    ).reset_index()
    phase_cy["any_crisis"] = (phase_cy["crisis_frac"] > 0).astype(int)
    phase_cy = phase_cy.merge(region_map, on="iso3", how="left")

    df_fcs = df[df["fcs_rt mean"].notna()].copy()
    if len(df_fcs) > 0:
        fcs_cy = df_fcs.groupby(["iso3", "year"]).agg(
            fcs_insuf_mean=("fcs_rt mean", "mean"),
            fcs_insuf_max=("fcs_rt mean", "max"),
        ).reset_index()
        phase_cy = phase_cy.merge(fcs_cy, on=["iso3", "year"], how="left")
    LOGGER.info("HFID country-year records: %d", len(phase_cy))
    return phase_cy


def load_cropi_country(path: Path) -> pd.DataFrame:
    """Country-level annual CroPI table with state classes."""
    df = pd.read_csv(path)
    df["cropi_annual"] = df["CroPI_Q4_weighted"]
    df["is_reduction"] = (df["Production_anomaly"] < 1.0).astype(int)
    df["cropi_state"] = pd.cut(df["cropi_annual"], bins=CROPI_STATE_EDGES,
                               labels=CROPI_STATE_LABELS)
    return df


def match_country_names(hfid_cy: pd.DataFrame, cropi: pd.DataFrame) -> pd.DataFrame:
    """Harmonize HFID country names onto the CroPI naming convention."""
    cropi_names = cropi["region_name"].unique()
    cropi_lower = {name.lower(): name for name in cropi_names}

    def find_match(name: str) -> str:
        mapped = COUNTRY_NAME_MAP.get(name, name)
        if mapped in cropi_names:
            return mapped
        if mapped.lower() in cropi_lower:
            return cropi_lower[mapped.lower()]
        return mapped

    out = hfid_cy.copy()
    out["country_match"] = out["ADMIN0"].map(find_match)
    return out


def merge_hfid_cropi(hfid_cy: pd.DataFrame, cropi: pd.DataFrame) -> pd.DataFrame:
    """Inner merge of the HFID country-year table with the CroPI country table."""
    merged = hfid_cy.merge(
        cropi[["region_name", "year", "cropi_annual", "is_reduction",
               "Production_anomaly", "cropi_state",
               "CroPI_Q1_weighted", "CroPI_Q2_weighted",
               "CroPI_Q3_weighted", "CroPI_Q4_weighted"]],
        left_on=["country_match", "year"], right_on=["region_name", "year"],
        how="inner")
    LOGGER.info("Matched country-year records: %d, countries: %d",
                len(merged), merged["ADMIN0"].nunique())
    return merged


def within_country_anomalies(valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Remove country means from CroPI and from the crisis fraction."""
    country_stats = valid.groupby("iso3").agg(
        n_years=("year", "count"),
        cropi_mean=("cropi_annual", "mean"),
        crisis_mean=("crisis_frac", "mean"))
    eligible = country_stats[country_stats["n_years"] >= MIN_YEARS_DEMEAN].index

    demeaned = valid[valid["iso3"].isin(eligible)].copy()
    demeaned = demeaned.merge(country_stats[["cropi_mean", "crisis_mean"]],
                              on="iso3", how="left")
    demeaned["cropi_demeaned"] = demeaned["cropi_annual"] - demeaned["cropi_mean"]
    demeaned["crisis_frac_demeaned"] = demeaned["crisis_frac"] - demeaned["crisis_mean"]
    return demeaned, eligible


def analyse(merged: pd.DataFrame) -> dict[str, object]:
    """Headline statistics: cross-country, within-country, per-country, lock-in, ROC."""
    valid = merged.dropna(subset=["cropi_annual", "crisis_frac"]).copy()
    results: dict[str, object] = {}

    r_pearson, p_pearson = stats.pearsonr(valid["cropi_annual"], valid["crisis_frac"])
    rho_cross, p_cross = stats.spearmanr(valid["cropi_annual"], valid["crisis_frac"])
    results["cross_country"] = {"n": len(valid), "pearson_r": r_pearson,
                                "pearson_p": p_pearson, "spearman_rho": rho_cross,
                                "spearman_p": p_cross}
    LOGGER.info("Cross-country (n=%d): Pearson r=%.3f (P=%.3f), Spearman rho=%.3f (P=%.3f)",
                len(valid), r_pearson, p_pearson, rho_cross, p_cross)

    demeaned, eligible = within_country_anomalies(valid)
    rho_within, p_within = stats.spearmanr(demeaned["cropi_demeaned"],
                                           demeaned["crisis_frac_demeaned"])
    r_within, p_within_r = stats.pearsonr(demeaned["cropi_demeaned"],
                                          demeaned["crisis_frac_demeaned"])
    results["within_country"] = {"n_obs": len(demeaned), "n_countries": len(eligible),
                                 "spearman_rho": rho_within, "spearman_p": p_within,
                                 "pearson_r": r_within, "pearson_p": p_within_r}
    results["demeaned_df"] = demeaned
    LOGGER.info("Within-country (n=%d obs, %d countries): Spearman rho=%.3f (P=%.3f), "
                "Pearson r=%.3f (P=%.3f)", len(demeaned), len(eligible), rho_within,
                p_within, r_within, p_within_r)

    country_stats = valid.groupby("iso3").agg(n_years=("year", "count"))
    eligible_4 = country_stats[country_stats["n_years"] >= MIN_YEARS_PER_COUNTRY].index
    per_country = []
    for iso3 in eligible_4:
        sub = valid[valid["iso3"] == iso3]
        r_country, p_country = stats.pearsonr(sub["cropi_annual"], sub["crisis_frac"])
        per_country.append({"iso3": iso3, "ADMIN0": sub["ADMIN0"].iloc[0],
                            "region": sub["region"].iloc[0] if "region" in sub else "",
                            "n_years": len(sub), "pearson_r": r_country,
                            "pearson_p": p_country})
    per_country_df = pd.DataFrame(per_country)
    results["per_country"] = per_country_df
    if len(per_country_df):
        n_negative = int((per_country_df["pearson_r"] < 0).sum())
        results["per_country_summary"] = {
            "n_countries": len(per_country_df), "n_negative": n_negative,
            "median_r": per_country_df["pearson_r"].median(),
            "mean_r": per_country_df["pearson_r"].mean()}
        LOGGER.info("Per-country (n=%d): %d negative, median r=%.3f",
                    len(per_country_df), n_negative,
                    per_country_df["pearson_r"].median())

    demeaned["is_lockin"] = (demeaned["cropi_annual"] < 0.90).astype(int)
    counts = demeaned.groupby("iso3")["is_lockin"].agg(["sum", "count"])
    paired = counts[(counts["sum"] >= 1) & (counts["count"] - counts["sum"] >= 1)].index
    if len(paired) >= 3:
        paired_data = demeaned[demeaned["iso3"].isin(paired)].copy()
        lockin = paired_data[paired_data["is_lockin"] == 1]["crisis_frac_demeaned"]
        nonlockin = paired_data[paired_data["is_lockin"] == 0]["crisis_frac_demeaned"]
        _, p_mw = stats.mannwhitneyu(lockin, nonlockin, alternative="greater")
        diffs = np.array([
            paired_data.loc[(paired_data["iso3"] == iso3) & (paired_data["is_lockin"] == 1),
                            "crisis_frac"].mean()
            - paired_data.loc[(paired_data["iso3"] == iso3) & (paired_data["is_lockin"] == 0),
                              "crisis_frac"].mean()
            for iso3 in paired])
        if len(diffs) >= 6:
            _, p_wilcox = stats.wilcoxon(diffs, alternative="greater")
        else:
            p_wilcox = np.nan
        results["lockin_event"] = {
            "n_countries": len(paired), "n_lockin_obs": len(lockin),
            "lockin_demeaned_mean": lockin.mean(),
            "frac_country_increase": float((diffs > 0).mean()),
            "mw_p": p_mw, "wilcoxon_p": p_wilcox}
        LOGGER.info("Lock-in cohort (%d countries): demeaned crisis %.4f vs %.4f, "
                    "Mann-Whitney P=%.3f, %.0f%% of countries increase",
                    len(paired), lockin.mean(), nonlockin.mean(), p_mw,
                    100 * (diffs > 0).mean())

    roc_valid = merged.dropna(subset=["cropi_annual", "any_crisis"])
    if roc_valid["any_crisis"].nunique() == 2:
        fpr, tpr, _ = roc_curve(roc_valid["any_crisis"], -roc_valid["cropi_annual"])
        results["roc"] = {"auc": auc(fpr, tpr), "n": len(roc_valid)}
        LOGGER.info("Cross-country ROC of CroPI on any crisis: AUC=%.3f (n=%d)",
                    results["roc"]["auc"], len(roc_valid))
    return results


def export_results(merged: pd.DataFrame, results: dict[str, object], cfg: Config) -> None:
    """Write the merged, demeaned, per-country and statistics tables."""
    merged.to_csv(output_path(cfg, "hfid", "merged.csv"), index=False)

    demeaned = results.get("demeaned_df")
    if isinstance(demeaned, pd.DataFrame) and len(demeaned):
        columns = ["iso3", "ADMIN0", "region", "year", "cropi_annual", "crisis_frac",
                   "cropi_mean", "crisis_mean", "cropi_demeaned",
                   "crisis_frac_demeaned", "cropi_state"]
        demeaned[[c for c in columns if c in demeaned.columns]].to_csv(
            output_path(cfg, "hfid", "demeaned.csv"), index=False)

    per_country = results.get("per_country")
    if isinstance(per_country, pd.DataFrame) and len(per_country):
        per_country.to_csv(output_path(cfg, "hfid", "per_country.csv"), index=False)

    summary = []
    cross = results["cross_country"]
    summary.append({"metric": "CrossCountry_Pearson_r", "value": cross["pearson_r"],
                    "p_value": cross["pearson_p"], "n": cross["n"],
                    "note": "biased_by_structural_differences"})
    summary.append({"metric": "CrossCountry_Spearman_rho", "value": cross["spearman_rho"],
                    "p_value": cross["spearman_p"], "n": cross["n"],
                    "note": "biased_by_structural_differences"})
    within = results["within_country"]
    summary.append({"metric": "WithinCountry_Spearman_rho", "value": within["spearman_rho"],
                    "p_value": within["spearman_p"], "n": within["n_obs"],
                    "note": f"{within['n_countries']}_countries"})
    summary.append({"metric": "WithinCountry_Pearson_r", "value": within["pearson_r"],
                    "p_value": within["pearson_p"], "n": within["n_obs"],
                    "note": f"{within['n_countries']}_countries"})

    pcs = results.get("per_country_summary")
    if pcs:
        summary.append({"metric": "PerCountry_median_r", "value": pcs["median_r"],
                        "p_value": np.nan, "n": pcs["n_countries"],
                        "note": f"{pcs['n_negative']}_negative_of_{pcs['n_countries']}"})

    lockin = results.get("lockin_event")
    if lockin:
        summary.append({"metric": "LockIn_demeaned_crisis_mean",
                        "value": lockin["lockin_demeaned_mean"],
                        "p_value": lockin["mw_p"], "n": lockin["n_lockin_obs"],
                        "note": f"{lockin['n_countries']}_countries_paired"})
        summary.append({"metric": "LockIn_frac_countries_increase",
                        "value": lockin["frac_country_increase"],
                        "p_value": lockin["wilcoxon_p"], "n": lockin["n_countries"],
                        "note": "fraction_of_countries_with_higher_crisis_during_lockin"})
    if "roc" in results:
        summary.append({"metric": "ROC_AUC", "value": results["roc"]["auc"],
                        "p_value": np.nan, "n": results["roc"]["n"],
                        "note": "cross_country_biased"})
    pd.DataFrame(summary).to_csv(output_path(cfg, "hfid", "stats.csv"), index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arg(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = Config(args.config)
    years = cfg.get("analysis.years_pai", [2005, 2022])
    years = (int(years[0]), int(years[1]))

    hfid_path = cfg.resolve(cfg.get("data.hfid"))
    if not hfid_path.exists():
        raise FileNotFoundError(f"HFID table not found: {hfid_path}")
    cropi_path = regional_stats_dir(cfg) / "country_annual.csv"
    if not cropi_path.exists():
        raise FileNotFoundError(f"Country regional table not found: {cropi_path}")

    hfid_cy = load_hfid_country_year(hfid_path, years)
    cropi_country = load_cropi_country(cropi_path)
    hfid_cy = match_country_names(hfid_cy, cropi_country)
    merged = merge_hfid_cropi(hfid_cy, cropi_country)
    results = analyse(merged)
    export_results(merged, results, cfg)
    LOGGER.info("HFID outputs written to %s", output_path(cfg, "hfid", "stats.csv").parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
