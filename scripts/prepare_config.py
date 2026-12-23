#!/usr/bin/env python3
"""Create a local run configuration linked to an extracted ScienceDB archive.

Only the newly written configuration contains machine-specific absolute paths.
The repository template and the ScienceDB files are left unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def linked(value: object, science_db_dir: Path) -> object:
    if isinstance(value, dict):
        return {key: linked(item, science_db_dir) for key, item in value.items()}
    if isinstance(value, list):
        return [linked(item, science_db_dir) for item in value]
    if isinstance(value, str):
        if value == "source_data" or value.startswith("source_data/"):
            return str(science_db_dir / value)
        if value == "reference_outputs" or value.startswith("reference_outputs/"):
            return str(science_db_dir / value)
        if value.startswith("data/"):
            return str(science_db_dir / value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--science-db-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    science_db_dir = args.science_db_dir.resolve()
    output = args.output.resolve()
    template = args.template.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; choose a new path or pass --overwrite: {output}")
    required = [
        science_db_dir / "data",
        science_db_dir / "reference_outputs",
        science_db_dir / "source_data",
        science_db_dir / "reference_outputs/roc/auc_table.csv",
        *[
            science_db_dir / f"source_data/{name}_source_data.xlsx"
            for name in ["Fig1", "Fig2", "Fig3", "Fig4", "FigS1", "FigS2", "FigS3", "FigS4", "FigS5", "TableS1", "TableS2"]
        ],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required ScienceDB inputs:\n" + "\n".join(missing))

    with template.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config = linked(config, science_db_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=False)

    summary = {
        "template": str(template),
        "science_db_dir": str(science_db_dir),
        "output": str(output),
        "outputs_dir": str(output.parent / config["outputs"]["dir"]),
        "status": "PASS",
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
