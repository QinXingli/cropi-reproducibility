#!/usr/bin/env python3
"""Compare regenerated outputs with the frozen ScienceDB reference values.

Tables: exact row/column structure and text, numeric values with relative
1e-6 and absolute 2e-6 tolerances; numeric-looking text is normalized.
Rasters: identical shape, dtype, CRS, transform, finite values and NaN mask.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
from cropi_lib.config import Config  # noqa: E402

RTOL, ATOL = 1e-6, 2e-6
LABEL_MAP = {"High Resilience": "No suppressed years"}
results: list[tuple[str, str, bool]] = []
OUT = Path()
REF = Path()


def norm_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].replace(LABEL_MAP)
    return df


def numeric_values(series: pd.Series) -> np.ndarray | None:
    """Return numeric values when every nonblank cell is numeric.

    This normalizes harmless text differences such as ``2`` versus ``2.0``
    while retaining exact comparison for genuinely textual columns.
    """
    text = series.astype(str).str.strip()
    converted = pd.to_numeric(text.where(text != ""), errors="coerce")
    if converted[text != ""].notna().all():
        return converted.to_numpy(dtype=float)
    return None


def record(name: str, note: str, ok: bool) -> None:
    results.append((name, note, bool(ok)))


def cmp_csv(rel_out: str, rel_ref: str | None = None, label_norm: bool = False) -> None:
    rel_ref = rel_ref or rel_out
    po, pr = OUT / rel_out, REF / rel_ref
    if not po.exists():
        record(rel_out, "MISSING output", False)
        return
    if not pr.exists():
        record(rel_ref, "MISSING reference", False)
        return
    a = pd.read_csv(po, keep_default_na=False, low_memory=False)
    b = pd.read_csv(pr, keep_default_na=False, low_memory=False)
    if label_norm:
        a, b = norm_labels(a), norm_labels(b)
    if list(a.columns) != list(b.columns):
        record(rel_out, "column mismatch", False)
        return
    if len(a) != len(b):
        record(rel_out, f"row count {len(a)} vs {len(b)}", False)
        return
    bad = 0
    maxdiff = 0.0
    text_diff = 0
    for col in a.columns:
        xv, yv = numeric_values(a[col]), numeric_values(b[col])
        if xv is not None and yv is not None:
            close = np.isclose(xv, yv, rtol=RTOL, atol=ATOL, equal_nan=True)
            bad += int((~close).sum())
            delta = np.abs(xv - yv)
            delta = delta[np.isfinite(delta)]
            if len(delta):
                maxdiff = max(maxdiff, float(delta.max()))
        else:
            unequal = a[col].astype(str).to_numpy() != b[col].astype(str).to_numpy()
            text_diff += int(unequal.sum())
            bad += int(unequal.sum())
    record(rel_out, f"rows={len(a)}, max_abs_diff={maxdiff:.3g}, text_diff_cells={text_diff}", bad == 0)


def cmp_tif(rel_out: str, rel_ref: str | None = None) -> None:
    rel_ref = rel_ref or rel_out
    po, pr = OUT / rel_out, REF / rel_ref
    if not po.exists() or not pr.exists():
        record(rel_out, f"missing (out={po.exists()} ref={pr.exists()})", False)
        return
    with rasterio.open(po) as sa, rasterio.open(pr) as sb:
        a, b = sa.read(1), sb.read(1)
        equal_nan = np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating)
        ok = (
            a.shape == b.shape
            and a.dtype == b.dtype
            and sa.crs == sb.crs
            and sa.transform == sb.transform
            and np.array_equal(a, b, equal_nan=equal_nan)
        )
    record(rel_out, "array_equal_including_nan_mask" if ok else "ARRAY/GRID MISMATCH", ok)


def main() -> int:
    global OUT, REF
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cfg = Config(args.config)
    OUT = cfg.path("outputs.dir")
    REF = cfg.path("reference_outputs.dir")

    for scale in ["gaez", "country", "province"]:
        cmp_csv(f"regional_stats/{scale}_annual.csv")
        cmp_csv(f"regional_stats/{scale}_quarterly.csv")
        cmp_csv(f"region_indicators/{scale}.csv")
    cmp_csv("regional_stats/gaez_annual_q34.csv")
    cmp_csv("pooled_r_by_scale.csv")
    cmp_csv("fig1/region_level_summary.csv")
    cmp_csv("fig1/cropland_area_group_stats.csv")
    cmp_csv("risk_pathways/panel_a.csv")
    cmp_csv("risk_pathways/panel_b.csv")
    for name in ["nh.csv", "sh.csv", "counterfactual.csv", "early_state_summary.csv", "tests.csv"]:
        cmp_csv(f"climate_matrix/{name}")
    for name in ["quarterly_anomaly.csv", "quarterly_temperature.csv", "quarterly_rainfall.csv", "monthly_temperature_rainfall.csv"]:
        cmp_csv(f"climate/{name}")
    for name in ["auc_table.csv", "roc_curves.csv"]:
        cmp_csv(f"roc/{name}")
    for name in ["stats.csv", "comparison.csv", "vcix_only_regional.csv"]:
        cmp_csv(f"vcix_sensitivity/{name}")
    for name in ["stats.csv", "demeaned.csv", "merged.csv", "per_country.csv"]:
        cmp_csv(f"hfid/{name}")
    for name in ["sensitivity_class_proportions.csv", "sensitivity_degrading_composition.csv", "sensitivity_source_trend_cross_table.csv"]:
        cmp_csv(f"fig4/{name}", label_norm=True)
    for name in ["frequency_095.tif", "frequency_090.tif", "component_class.tif", "trend_class.tif", "trend_slope.tif", "trend_pvalue.tif"]:
        cmp_tif(f"fig4/{name}")
    for year in [2010, 2012]:
        for kind in ["cropi_q2", "pai"]:
            cmp_tif(f"event_maps/event_{kind}_{year}.tif")

    auc_path = OUT / "roc/auc_table.csv"
    if auc_path.exists():
        auc = pd.read_csv(auc_path)
        workbook = Path(cfg.get("figures.source_data")) / "Fig1_source_data.xlsx"
        expected = pd.read_excel(workbook, sheet_name="Fig1b_progressive_AUC")["AUC"].to_numpy(dtype=float)
        got = auc["AUC"].to_numpy(dtype=float)
        ok = len(got) == 4 and np.allclose(got, expected, rtol=1e-9)
        record("roc/auc_table.csv vs Source Data", f"AUC {np.round(got, 6).tolist()}", ok)
    else:
        record("roc/auc_table.csv vs Source Data", "MISSING", False)

    try:
        xo = pd.read_excel(OUT / "dual_condition/q4_reduction_lookup.xlsx")
        xr = pd.read_excel(REF / "dual_condition/q4_reduction_lookup.xlsx")
        numeric = [c for c in xr.columns if pd.api.types.is_numeric_dtype(xr[c])]
        ok = len(xo) == len(xr)
        maxdiff = 0.0
        for col in numeric:
            if col not in xo.columns:
                ok = False
                continue
            delta = np.abs(xo[col].to_numpy(float) - xr[col].to_numpy(float))
            delta = delta[np.isfinite(delta)]
            if len(delta):
                maxdiff = max(maxdiff, float(delta.max()))
            ok = ok and bool(np.allclose(xo[col].to_numpy(float), xr[col].to_numpy(float), rtol=RTOL, atol=ATOL, equal_nan=True))
        record("dual_condition/q4_reduction_lookup.xlsx", f"rows={len(xo)}, numeric max_diff={maxdiff:.3g}", ok)
    except Exception as exc:
        record("dual_condition/q4_reduction_lookup.xlsx", f"ERROR {exc}", False)

    manifest = OUT / "figures/panel_manifest.json"
    if manifest.exists():
        content = json.loads(manifest.read_text(encoding="utf-8"))
        count = len(content) if isinstance(content, list) else len(content.get("panels", []))
        record("figures/panel_manifest.json", f"panels={count}", count == 31)
    else:
        record("figures/panel_manifest.json", "MISSING", False)

    passed = sum(1 for _, _, ok in results if ok)
    for name, note, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {note}")
    summary = {"passed": passed, "total": len(results), "status": "PASS" if passed == len(results) else "FAIL", "results": [
        {"name": name, "note": note, "pass": ok} for name, note, ok in results
    ]}
    print(f"\n{passed}/{len(results)} passed")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
