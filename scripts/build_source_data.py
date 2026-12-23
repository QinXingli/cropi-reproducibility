#!/usr/bin/env python3
"""Build all main and supplementary source-data workbooks from archived values.

The script reads only a ScienceDB data directory containing reference_outputs/
and data/. It writes eleven new workbooks (Figs. 1–4, Figs. S1–S5 and Tables
S1–S2); it never modifies the archived inputs.
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from openpyxl import Workbook
from openpyxl.styles import Font
from scipy.stats import pearsonr, ttest_ind

LABEL0_OLD = "High Resilience"
LABEL0_NEW = "No suppressed years"


def norm0(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.copy()
    out[col] = out[col].replace({LABEL0_OLD: LABEL0_NEW})
    return out


def strip_office_identity(path: Path) -> None:
    tmp = path.with_suffix(".tmp.xlsx")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                text = data.decode("utf-8")
                text = re.sub(r"<dc:creator>.*?</dc:creator>", "<dc:creator></dc:creator>", text)
                text = re.sub(
                    r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>",
                    "<cp:lastModifiedBy></cp:lastModifiedBy>",
                    text,
                )
                data = text.encode("utf-8")
            zout.writestr(item, data)
    tmp.replace(path)


def write_wb(out_dir: Path, name: str, sheets: dict[str, pd.DataFrame], readme: list[tuple[str, str]]) -> Path:
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.title = f"{name} — CroPI source data"
    wb.properties.subject = "A satellite crop production index reveals early signals of regional production shortfalls"
    wb.properties.description = f"Source data for {name}, CroPI release 1.0.0, generated 2026-12-22 from the ScienceDB reference values."
    wb.properties.keywords = "CroPI; source data; reproducibility; Nature Food"
    wb.properties.created = datetime(2026, 12, 22)
    wb.properties.modified = datetime(2026, 12, 22)
    wb.properties.creator = ""
    wb.properties.lastModifiedBy = ""
    ws = wb.create_sheet("README")
    ws.append(["Field", "Description"])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for key, value in readme:
        ws.append([key, value])
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 110
    ws.freeze_panes = "A2"
    for sheet_name, df in sheets.items():
        ws = wb.create_sheet(sheet_name)
        ws.append(list(df.columns))
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for row in df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
    path = out_dir / f"{name}_source_data.xlsx"
    wb.save(path)
    strip_office_identity(path)
    print(f"wrote {path.name}: {list(sheets)}")
    return path


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def build(science_db_dir: Path, out_dir: Path, report_path: Path | None) -> dict:
    ref = science_db_dir / "reference_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"science_db_dir": str(science_db_dir), "workbooks": []}

    ann = {s: pd.read_csv(ref / f"regional_stats/{s}_annual.csv") for s in ["gaez", "country", "province"]}

    # Figure 1: pooled correlations and progressive AUC.
    rows = []
    for scale, label in [("country", "Country"), ("province", "Province"), ("gaez", "GAEZ")]:
        d = ann[scale]
        for q in range(1, 5):
            col = f"CroPI_Q{q}_weighted"
            mask = d[col].notna() & d["Production_anomaly"].notna()
            r_value, p_value = pearsonr(d.loc[mask, col], d.loc[mask, "Production_anomaly"])
            rows.append({
                "scale": label,
                "quarter": f"Q{q}",
                "pearson_r": r_value,
                "p_value": p_value,
                "n_regions": int(d.loc[mask, "region_code"].nunique()),
                "n_rows": int(mask.sum()),
            })
    fig1a = pd.DataFrame(rows)
    auc = pd.read_csv(ref / "roc/auc_table.csv")
    fig1b = auc[["stage", "AUC", "n_observations"]].rename(
        columns={"stage": "combination", "n_observations": "n_obs"}
    )

    reg = pd.read_csv(ref / "fig1/region_level_summary.csv")
    grp = pd.read_csv(ref / "fig1/cropland_area_group_stats.csv")
    gaez_reg = reg[reg["scale"] == "aez_gaez"].copy() if "scale" in reg.columns else reg.copy()
    area = gaez_reg["Cropland_Area_Pixels"].to_numpy()
    r_values = gaez_reg["R"].to_numpy()
    quartiles = np.nanquantile(area, [0.25, 0.5, 0.75])
    bins = np.digitize(area, quartiles, right=True)
    _, t_p = ttest_ind(
        r_values[bins == 0][~np.isnan(r_values[bins == 0])],
        r_values[bins == 3][~np.isnan(r_values[bins == 3])],
        equal_var=False,
    )
    smallest = r_values[bins == 0][~np.isnan(r_values[bins == 0])]
    largest = r_values[bins == 3][~np.isnan(r_values[bins == 3])]
    var_small = float(np.var(smallest, ddof=1))
    var_large = float(np.var(largest, ddof=1))
    welch_df = (var_small / len(smallest) + var_large / len(largest)) ** 2 / (
        (var_small / len(smallest)) ** 2 / (len(smallest) - 1)
        + (var_large / len(largest)) ** 2 / (len(largest) - 1)
    )
    t_stat = (float(np.mean(smallest)) - float(np.mean(largest))) / np.sqrt(
        var_small / len(smallest) + var_large / len(largest)
    )
    fig1c_test = pd.DataFrame([{
        "comparison": "Smallest versus largest cropland-area quartile",
        "n_smallest": len(smallest),
        "n_largest": len(largest),
        "welch_t": t_stat,
        "welch_df": welch_df,
        "p_value": t_p,
    }])

    # Fig. 1d uses all 479 paired zones. The quartile summary has 478 zones
    # because zone 39 has fewer than ten paired years; supplement it from the
    # complete zone-indicator table while preserving the published R values.
    indicators = pd.read_csv(ref / "region_indicators/gaez.csv")
    area_by_zone = (
        ann["gaez"].groupby("region_code", as_index=False)["Cropland_Area_Pixels"].first()
    )
    fig1d = indicators[["region_code", "R"]].rename(columns={"R": "R_complete"})
    fig1d = fig1d.merge(
        gaez_reg[["region_code", "R"]].rename(columns={"R": "R_quartile"}),
        on="region_code",
        how="left",
    )
    fig1d["R"] = fig1d["R_quartile"].combine_first(fig1d["R_complete"])
    fig1d = fig1d.merge(area_by_zone, on="region_code", how="left", validate="one_to_one")
    fig1d = fig1d[["region_code", "R", "Cropland_Area_Pixels"]].sort_values("region_code")
    if len(fig1d) != 479 or fig1d.isna().any().any():
        raise ValueError("Fig. 1d must contain 479 complete zone records")

    paths = [write_wb(out_dir, "Fig1", {
        "Fig1a_scale_correlation": fig1a,
        "Fig1b_progressive_AUC": fig1b,
        "Fig1c_extent_quartiles": grp,
        "Fig1c_test": fig1c_test,
        "Fig1d_zone_correlations": fig1d,
    }, [
        ("Figure", "Fig. 1 | Agreement with production anomalies across scales and reporting quarters"),
        ("Fig1a_scale_correlation", "Pooled Pearson r between quarterly CroPI and the production anomaly index (PAI), 2005-2022, by aggregation scale and reporting quarter. n_regions = spatial units with paired data; n_rows = region-year observations. The annual-synthesis Q4 analysis has 8,596 GAEZ rows; the independent quarterly-input ROC analysis has 8,566 rows."),
        ("Fig1b_progressive_AUC", "In-sample AUC of empirical risk scores using one to four quarterly inputs (quintile bins, minimum bin size 5). n_obs = 8,566 GAEZ-years. The same observations define and evaluate the scores."),
        ("Fig1c_extent_quartiles", "Zone-level annual CroPI-PAI correlations grouped by cropland-area quartile (medians and interquartile ranges). GroupVar columns contain cropland-area pixel counts."),
        ("Fig1c_test", "Welch independent-samples t-test comparing the smallest and largest quartiles; includes t statistic, degrees of freedom and two-sided P value."),
        ("Fig1d_zone_correlations", "Zone-level annual Pearson r for the 479 GAEZ zones with paired data, joined to zone boundaries on new_id."),
        ("Period", "2005-2022 (18 years); CroPI annual synthesis with historical planting weights; PAI with linear yield trend fitted over 2000-2022."),
    ])]

    # Figure 2: event-year tables and four regional trajectories.
    g = ann["gaez"]
    sheets2 = {}
    for year in [2010, 2012]:
        sheets2[f"Fig2_{year}"] = g[g["year"] == year][[
            "region_code", "region_name", "CroPI_Q1_weighted", "CroPI_Q2_weighted",
            "CroPI_Q4_weighted", "Production_anomaly",
        ]].copy()
    sheets2["Fig2_trajectories"] = g[g["region_code"].isin([426, 267, 186, 463])][[
        "region_code", "region_name", "year", "CroPI_Q1_weighted", "CroPI_Q2_weighted", "CroPI_Q4_weighted",
        "Production_anomaly",
    ]].sort_values(["region_code", "year"])
    sheets2["Fig2_trajectories"].insert(
        2, "zone_label",
        sheets2["Fig2_trajectories"]["region_code"].map({
            426: "US Corn Belt", 267: "Northern Black Sea",
            186: "North China Plain", 463: "Paraná basin",
        }),
    )
    paths.append(write_wb(out_dir, "Fig2", sheets2, [
        ("Figure", "Fig. 2 | Production conditions during the 2010 and 2012 shocks"),
        ("Fig2_2010 / Fig2_2012", "Zone-level Q1/Q2 CroPI, annual (Q4) CroPI and PAI for GAEZ zones with records in the event year. Maps display the underlying 10 km rasters (data/event_maps); these tables give the regional synthesis values."),
        ("Fig2_trajectories", "Annual series 2005-2022 for four selected zones with region codes and geographic labels: 426 US Corn Belt, 267 northern Black Sea, 186 North China Plain, 463 Paraná basin (panels e-h). Includes Q1, Q2, annual Q4 CroPI and PAI."),
        ("Display range", "Maps use a common 0.5-1.5 display range centred on 1; values outside the range are retained in the data and indicated by colour-bar extensions."),
    ]))

    # Figure 3: observed frequencies, Wilson intervals and climate matrices.
    pa = pd.read_csv(ref / "risk_pathways/panel_a.csv")
    pb = pd.read_csv(ref / "risk_pathways/panel_b.csv")
    n_low = int(pb["n"].sum())
    pb_out = pb.copy()
    cis = [wilson(int(k), n_low) for k in pb["n"]]
    pb_out["ci_low"] = [c[0] for c in cis]
    pb_out["ci_high"] = [c[1] for c in cis]
    nh = pd.read_csv(ref / "climate_matrix/nh.csv")
    nh["hemisphere"] = "NH"
    sh = pd.read_csv(ref / "climate_matrix/sh.csv")
    sh["hemisphere"] = "SH"
    total_n = int(pa["n"].sum())
    total_k = int(pa["k"].sum())
    baseline = total_k / total_n
    paths.append(write_wb(out_dir, "Fig3", {
        "Fig3a_Q1_conditional": pa,
        "Fig3b_subsequent_states": pb_out,
        "Fig3c_NH_risk_matrix": nh,
        "Fig3c_SH_risk_matrix": sh,
    }, [
        ("Figure", "Fig. 3 | Observed shortfall frequencies conditional on early CroPI and later weather"),
        ("Baseline", f"Overall shortfall frequency (PAI < 1) = {baseline * 100:.1f}% ({total_k:,} of {total_n:,} complete GAEZ-years, 2005-2022)."),
        ("Fig3a_Q1_conditional", "Shortfall frequency by first-quarter CroPI group. prob = k/n; ci_low/ci_high = 95% Wilson score interval; lift = probability ratio versus the overall frequency; pp_vs_baseline = percentage-point difference."),
        ("Fig3b_subsequent_states", "Fourth-quarter CroPI states of the 1,522 observations with Q1 CroPI < 0.90: persistent low (Q4 < 0.90), partial recovery (0.90-1.00), recovered (Q4 >= 1.00). Wilson intervals use n = 1,522."),
        ("Fig3c risk matrices", "Early CroPI state x later observed weather, Northern and Southern Hemispheres. Early window: current-year Q1-Q2 (NH) / previous-year Q3-Q4 (SH); later weather: the subsequent hemisphere-specific window. Weather classes from ERA5-Land quarterly anomalies versus the preceding 5 years (hot > +0.5 C, dry < -15%, cool < -0.3 C, wet > +10%)."),
        ("Statistics", "Cell intervals: 1,000-resample percentile bootstrap. Asterisks: one-sided binomial test of cell frequency > 0.5 (*P<0.05, **P<0.01, ***P<0.001), unadjusted. Intermediate-band near-normal versus hot-and-dry comparison: one-sided Fisher exact test. Dagger marks n < 20. All associations are retrospective."),
    ]))

    # Figure 4: pixel frequency, component classes and trends.
    with rasterio.open(ref / "fig4/frequency_095.tif") as src:
        f95 = src.read(1).astype(float)
    with rasterio.open(ref / "fig4/frequency_090.tif") as src:
        f90 = src.read(1).astype(float)
    with rasterio.open(science_db_dir / "data/zones/gaez_zone_raster.tif") as src:
        zones = src.read(1)
    valid95 = np.isfinite(f95)
    valid90 = np.isfinite(f90)
    rows4a = []
    for zid in range(1, 493):
        m95 = (zones == zid) & valid95
        m90 = (zones == zid) & valid90
        if m95.sum() == 0:
            continue
        rows4a.append({
            "region_code": zid,
            "n_pixels": int(m95.sum()),
            "mean_frequency_095": float(f95[m95].mean()),
            "mean_frequency_090": float(f90[m90].mean()) if m90.sum() else np.nan,
        })
    fig4a = pd.DataFrame(rows4a)
    med95 = float(np.nanmedian(f95[valid95]))
    med90 = float(np.nanmedian(f90[valid90]))
    global_valid = int(valid95.sum())
    zonal_valid = int(fig4a["n_pixels"].sum())
    fig4a_global = pd.DataFrame([{
        "global_valid_pixels": global_valid,
        "zonal_valid_pixels": zonal_valid,
        "valid_pixels_without_gaez_zone": global_valid - zonal_valid,
        "zones_with_zonal_records": int(len(fig4a)),
        "median_frequency_095": med95,
        "median_frequency_090": med90,
    }])
    if (global_valid, zonal_valid) != (486100, 464503):
        raise ValueError("Unexpected Fig. 4 global/zonal valid-pixel domains")

    glob_src = pd.read_csv(ref / "fig4/sensitivity_class_proportions.csv")
    deg_src = pd.read_csv(ref / "fig4/sensitivity_degrading_composition.csv")
    key_g = "class_label" if "class_label" in glob_src.columns else "driver_class"
    key_d = "class_label" if "class_label" in deg_src.columns else "driver_class"
    glob = norm0(glob_src, key_g)
    deg = norm0(deg_src, key_d)
    cross = norm0(pd.read_csv(ref / "fig4/sensitivity_source_trend_cross_table.csv"), "driver_class")
    cross["trend_class"] = cross["trend_class"].replace({"Degrading": "Declining"})
    share_col_g = [c for c in glob.columns if c.startswith("pct_")][0]
    share_col_d = [c for c in deg.columns if c.startswith("pct_")][0]
    or_rows = []
    for scheme in ["50_50", "60_40", "70_30"]:
        for cls in [LABEL0_NEW, "Intensity-dominant", "Extent-dominant", "Mixed"]:
            gv = float(glob[(glob.scheme == scheme) & (glob[key_g] == cls)][share_col_g].iloc[0])
            dv = float(deg[(deg.scheme == scheme) & (deg[key_d] == cls)][share_col_d].iloc[0])
            or_rows.append({
                "scheme": scheme,
                "driver_class": cls,
                "share_global_pct": gv,
                "share_among_declining_pct": dv,
                "over_representation_ratio": dv / gv if gv > 0 else np.nan,
            })
    fig4d_or = pd.DataFrame(or_rows)
    tr_rows = []
    for scheme in ["50_50", "60_40", "70_30"]:
        sub = cross[cross.scheme == scheme]
        total = sub["count_pixels"].sum()
        for trend in ["Declining", "Stable", "Improving"]:
            count = int(sub[sub.trend_class == trend]["count_pixels"].sum())
            tr_rows.append({
                "scheme": scheme,
                "trend_class": trend,
                "n_pixels": count,
                "pct_of_classified_pixels": 100 * count / total,
            })
    fig4c = pd.DataFrame(tr_rows)
    paths.append(write_wb(out_dir, "Fig4", {
        "Fig4a_frequency_zonal": fig4a,
        "Fig4a_global_summary": fig4a_global,
        "Fig4b_class_shares": glob,
        "Fig4c_trend_shares": fig4c,
        "Fig4d_composition": deg,
        "Fig4d_over_rep_ratio": fig4d_or,
        "Fig4e_within_class_trends": cross,
    }, [
        ("Figure", "Fig. 4 | Frequency, dominant components and trends of annual CroPI, 2005-2025"),
        ("Suppressed year", "Annual CroPI < 0.95 (sensitivity threshold 0.90). Frequency = suppressed years / valid years per pixel."),
        ("Fig4a_frequency_zonal", "Per-GAEZ-zone mean suppressed-year frequency at both thresholds, from the 10 km frequency rasters. The zonal table covers 478 zones and 464,503 valid pixels."),
        ("Fig4a_global_summary", "Global valid-pixel counts and medians: 486,100 valid pixels, of which 464,503 have an assigned GAEZ zone in the zonal summary; 21,597 valid pixels have no zone assignment. Global medians are computed before the zonal join."),
        ("Component classes", "Per suppressed year, the component (intensity VCIx or extent CALF) with the larger absolute relative anomaly versus its 2005-2025 valid-year mean is dominant; ties go to extent. Pixel class by intensity-dominated share s: s > 0.6 intensity-dominant, s < 0.4 extent-dominant, otherwise mixed; pixels with no suppressed years form the 'No suppressed years' class (code 0). Codes: 0 no suppressed years, 1 intensity, 2 extent, 3 mixed."),
        ("Fig4b_class_shares", "Global class shares under the three dominance thresholds (50/50, 60/40 main, 70/30)."),
        ("Fig4c_trend_shares", "Theil-Sen slope + two-sided Mann-Kendall test, alpha = 0.1, unadjusted for spatial multiplicity. pct_of_classified_pixels gives shares among the 485,965 classified trend pixels; 135 significant zero-slope pixels are not assigned a trend class."),
        ("Fig4d_composition / over_rep_ratio", "Class composition among declining pixels and over-representation ratio = share among declining / global share. Main scheme 60/40: extent 2.23, intensity 0.77, mixed 1.18."),
        ("Fig4e_within_class_trends", "Within each component class, the fractions with declining, stable and improving trends (all schemes)."),
        ("Valid pixels", "Agricultural pixels with at least 15 valid annual CroPI observations during 2005-2025; the cropland mask defines the agricultural domain."),
    ]))

    # Supplementary Fig. S1: full-CroPI versus VCIx-only sensitivity.
    vcix_stats = pd.read_csv(ref / "vcix_sensitivity/stats.csv")
    paths.append(write_wb(out_dir, "FigS1", {"FigS1_sensitivity": vcix_stats}, [
        ("Figure", "Supplementary Fig. S1 | Agreement with PAI after removing the extent component"),
        ("FigS1_sensitivity", "Pooled Pearson and Spearman correlations for full CroPI and VCIx-only CroPI by reporting quarter. N gives paired observations: 8,519, 8,555, 8,594 and 8,594."),
        ("Headline", "Q4 pooled Pearson r = 0.42918 for full CroPI and 0.33219 for VCIx-only CroPI; relative reduction = 22.598%."),
        ("Input boundary", "The regional VCIx-only series is supplied as data/derived_inputs/vcix_only_regional.csv; upstream raw-NDVI preprocessing is outside this release boundary."),
    ]))

    # Supplementary Fig. S2: complete paired pixel values and global summaries.
    pair_mask = valid95 & valid90
    figs2_pairs = pd.DataFrame({
        "pixel_id": np.arange(1, int(pair_mask.sum()) + 1),
        "frequency_095": f95[pair_mask],
        "frequency_090": f90[pair_mask],
    })
    paths.append(write_wb(out_dir, "FigS2", {
        "FigS2_global_summary": fig4a_global,
        "FigS2_zonal_frequency": fig4a,
        "FigS2_paired_pixels": figs2_pairs,
    }, [
        ("Figure", "Supplementary Fig. S2 | Sensitivity of suppressed-year frequency"),
        ("FigS2_global_summary", "Global valid-pixel counts and medians at annual CroPI thresholds 0.95 and 0.90: 486,100 valid pixels; medians 0.285714 and 0.142857."),
        ("FigS2_zonal_frequency", "Zonal means for 478 zones with 464,503 valid assigned pixels; 21,597 valid pixels have no GAEZ zone assignment and are included only in the global summary."),
        ("FigS2_paired_pixels", "All 486,100 paired valid-pixel frequencies used by the hexbin and cumulative-distribution panels. Pixel IDs are row identifiers, not spatial coordinates."),
        ("Map source", "Fig. S2a is rendered from reference_outputs/fig4/frequency_090.tif; the paired frequency_095.tif and frequency_090.tif rasters support all three panels."),
    ]))

    # Supplementary Fig. S3 and Table S1: three dominance schemes.
    paths.append(write_wb(out_dir, "FigS3", {
        "FigS3_class_shares": glob,
        "FigS3_declining_composition": deg,
        "FigS3_within_class_trends": cross,
    }, [
        ("Figure", "Supplementary Fig. S3 | Component-class sensitivity"),
        ("FigS3_class_shares", "Global class shares under 50/50, 60/40 and 70/30 dominance rules."),
        ("FigS3_declining_composition", "Class composition among declining pixels under each dominance rule."),
        ("FigS3_within_class_trends", "Within-class shares of declining, stable and improving pixels under each dominance rule."),
        ("Labels", "Archived class 0 is labelled No suppressed years, consistent with the manuscript; class codes and numeric values are unchanged."),
    ]))

    table_s1_rows = []
    for scheme in ["50_50", "60_40", "70_30"]:
        for cls in [LABEL0_NEW, "Intensity-dominant", "Extent-dominant", "Mixed"]:
            global_share = float(glob[(glob.scheme == scheme) & (glob[key_g] == cls)][share_col_g].iloc[0])
            declining_composition = float(deg[(deg.scheme == scheme) & (deg[key_d] == cls)][share_col_d].iloc[0])
            declining_within = float(cross[(cross.scheme == scheme) & (cross.driver_class == cls) & (cross.trend_class == "Declining")]["pct_within_driver_class"].iloc[0])
            ratio = float(fig4d_or[(fig4d_or.scheme == scheme) & (fig4d_or.driver_class == cls)]["over_representation_ratio"].iloc[0])
            table_s1_rows.append({
                "Scheme": scheme.replace("_", "/"),
                "Component class": cls,
                "Global share (%)": global_share,
                "Declining within class (%)": declining_within,
                "Share among declining (%)": declining_composition,
                "Over-representation": ratio if cls in ["Intensity-dominant", "Extent-dominant"] else np.nan,
            })
    table_s1 = pd.DataFrame(table_s1_rows)
    paths.append(write_wb(out_dir, "TableS1", {"TableS1": table_s1}, [
        ("Table", "Supplementary Table S1 | Component-class shares and declining trends under alternative dominance thresholds"),
        ("TableS1", "Twelve rows cover three dominance schemes and four component classes. Blank over-representation cells follow the manuscript's dash convention for classes not tabulated as single-component ratios."),
        ("Population", "For 2005–2025, global share uses 486,100 valid agricultural pixels. Declining within class uses the classified pixels in each component class; share among declining uses 18,105 declining pixels. The suppressed-year threshold is annual CroPI < 0.95."),
    ]))

    # Supplementary Fig. S4: HFID comparisons, including the null result.
    hfid_demeaned = pd.read_csv(ref / "hfid/demeaned.csv")
    hfid_stats = pd.read_csv(ref / "hfid/stats.csv")
    hfid_country = pd.read_csv(ref / "hfid/per_country.csv")
    paths.append(write_wb(out_dir, "FigS4", {
        "FigS4a_paired_deviations": hfid_demeaned,
        "FigS4b_associations": hfid_stats,
        "FigS4_per_country": hfid_country,
    }, [
        ("Figure", "Supplementary Fig. S4 | CroPI and food-insecurity outcomes"),
        ("FigS4a_paired_deviations", "All 297 within-country paired deviations across 38 countries with at least three matched annual observations."),
        ("FigS4b_associations", "Cross-country and within-country association estimates. Within-country Spearman rho = -0.04626 (P = 0.4270; n = 297); no statistically significant association was observed."),
        ("FigS4_per_country", "Country-specific Pearson correlations for 30 countries with at least four matched annual observations; 14 of 30 correlations are negative."),
        ("Source", "Harmonized Food Insecurity Dataset v1.1.1; the matched analysis record covers 2011-2022."),
    ]))

    # Supplementary Fig. S5: AUC values and complete ROC coordinates.
    figs5_auc = auc[["stage", "AUC", "n_observations"]].copy()
    figs5_roc = pd.read_csv(ref / "roc/roc_curves.csv")
    paths.append(write_wb(out_dir, "FigS5", {
        "FigS5_AUC": figs5_auc,
        "FigS5_ROC_curves": figs5_roc,
    }, [
        ("Figure", "Supplementary Fig. S5 | In-sample ROC curves for empirical quarterly risk groups"),
        ("FigS5_AUC", "AUC = 0.561177, 0.615981, 0.656493 and 0.695462 for Q1, Q1-Q2, Q1-Q3 and Q1-Q4; n = 8,566 GAEZ-years."),
        ("FigS5_ROC_curves", "All 292 false-positive-rate/true-positive-rate coordinates used to draw the four curves."),
        ("Interpretation", "Empirical quintile-bin scores are constructed and evaluated in sample on the same observations."),
    ]))

    # Supplementary Table S2: published top 20 plus all 50 archived combinations.
    dual = pd.read_excel(ref / "dual_condition/q4_reduction_lookup.xlsx")
    dual_standard = pd.DataFrame({
        "Rank": np.arange(1, len(dual) + 1),
        "Quarterly conditions": dual["condition"],
        "n": dual["sample_size"],
        "Shortfalls (%)": dual["Reduction_Prob_%"],
        "Bootstrap 95% interval": dual["95%_CI"],
        "Lift": dual["Lift"],
    })
    paths.append(write_wb(out_dir, "TableS2", {
        "TableS2_top20": dual_standard.head(20).copy(),
        "TableS2_all50": dual_standard,
    }, [
        ("Table", "Supplementary Table S2 | Top empirical low-CroPI quarterly combinations and shortfall frequencies"),
        ("TableS2_top20", "The 20 combinations printed in the manuscript, ranked by observed in-sample shortfall frequency."),
        ("TableS2_all50", "All 50 archived combinations retained for inspection and reproducibility."),
        ("Statistics", "Observed frequencies use PAI < 1.0; lift is relative to the 41.2% overall rate. Intervals are percentile bootstrap intervals from 1,000 resamples; the 50-combination search is exploratory and unadjusted for selection or spatiotemporal dependence."),
    ]))

    report.update({
        "fig1d_zones": int(len(fig1d)),
        "fig1c_welch_p": float(t_p),
        "fig3_complete_observations": total_n,
        "fig3_shortfalls": total_k,
        "fig3_baseline": float(baseline),
        "fig4_median_frequency_095": med95,
        "fig4_median_frequency_090": med90,
        "fig4_global_valid_pixels": global_valid,
        "fig4_zonal_valid_pixels": zonal_valid,
        "fig4_valid_pixels_without_gaez_zone": global_valid - zonal_valid,
        "figS2_paired_pixels": int(len(figs2_pairs)),
        "supplementary_workbooks": 7,
        "workbooks": [str(p) for p in paths],
    })
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--science-db-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = build(args.science_db_dir.resolve(), args.output_dir.resolve(), args.report)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
