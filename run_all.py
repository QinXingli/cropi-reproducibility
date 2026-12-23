#!/usr/bin/env python3
"""Run the full CroPI analysis pipeline in dependency order.

Usage:
    python run_all.py [--config config.yaml] [--only KEYWORD] [--start STEP]

Each step is a standalone script under code/ that accepts --config. Outputs are
written under the configured outputs directory; figure scripts read either the
fresh outputs or the shipped reference outputs depending on
figures.use_reference_outputs in the configuration.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS: list[tuple[str, str]] = [
    ("s01_extract_quarterly_stats.py", "Quarterly regional CroPI statistics"),
    ("s02_extract_annual_stats.py", "Annual regional CroPI statistics and PAI"),
    ("s02b_extract_annual_q34_stats.py", "Q3+Q4 selective-quarter annual statistics (SH early state)"),
    ("s03_climate_anomalies.py", "ERA5-Land quarterly climate tables"),
    ("s04_region_indicators.py", "Zone-level indicators and scale correlations"),
    ("s05_roc_analysis.py", "Progressive ROC and AUC"),
    ("s06_risk_pathways.py", "First-quarter risk groups and subsequent states"),
    ("s07_climate_risk_matrix.py", "Early-state by later-weather risk matrices"),
    ("s08_component_classes_trends.py", "Component classes and annual trends"),
    ("s09_vcix_sensitivity.py", "Extent-component sensitivity"),
    ("s10_hfid_comparison.py", "Food-insecurity comparison (HFID)"),
    ("s11_dual_condition_tables.py", "Quarterly combination tables (Table S2)"),
    ("s12_export_event_maps.py", "2010 and 2012 event maps"),
    ("s13_build_figures.py", "Figure panels and previews"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.yaml")
    parser.add_argument("--only", type=str, default=None, help="Run only steps whose filename contains this keyword.")
    parser.add_argument("--start", type=str, default=None, help="Start at this step filename (inclusive).")
    args = parser.parse_args()

    code_dir = Path(__file__).resolve().parent / "code"
    steps = STEPS
    if args.start:
        idx = next((i for i, (fn, _) in enumerate(steps) if fn.startswith(args.start)), None)
        if idx is None:
            print(f"Unknown start step: {args.start}")
            return 2
        steps = steps[idx:]
    if args.only:
        steps = [(fn, desc) for fn, desc in steps if args.only in fn]

    failures = []
    for fn, desc in steps:
        script = code_dir / fn
        if not script.exists():
            print(f"[SKIP] {fn} not present")
            failures.append(fn)
            continue
        print(f"\n=== {fn}: {desc} ===", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(script), "--config", str(args.config)])
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {fn} (exit {proc.returncode}, {dt:.1f}s)")
            failures.append(fn)
        else:
            print(f"[OK] {fn} ({dt:.1f}s)")
    print("\n=== summary ===")
    if failures:
        print("failed/skipped:", ", ".join(failures))
        return 1
    print(f"all {len(steps)} steps completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
