"""Configuration loading for the CroPI reproducibility package.

All scripts accept ``--config <path>`` (default: ``config.yaml`` at the package
root). Relative paths in the configuration resolve against the directory that
contains the configuration file, so the package is relocatable.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Thin wrapper over the YAML configuration with path resolution helpers."""

    def __init__(self, path: str | Path):
        self.file = Path(path).resolve()
        self.root = self.file.parent
        with open(self.file, "r", encoding="utf-8") as fh:
            self._doc: dict[str, Any] = yaml.safe_load(fh)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        node: Any = self._doc
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def resolve(self, value: str | Path) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.root / p)

    def path(self, dotted_key: str) -> Path:
        value = self.get(dotted_key)
        if value is None:
            raise KeyError(f"Missing configuration key: {dotted_key}")
        return self.resolve(value)

    def crop_label(self, crop: str) -> str:
        labels = self.get("crop_labels", {}) or {}
        return labels.get(crop, crop)

    def fmt(self, pattern: str, **kwargs: Any) -> str:
        if "crop" in kwargs:
            kwargs["crop"] = self.crop_label(str(kwargs["crop"]))
        return pattern.format(**kwargs)

    def input_file(self, dataset_key: str, pattern_key: str = "pattern", **kwargs: Any) -> Path:
        """Resolve one input file, e.g. input_file('data.cropi_quarterly', year=2010, quarter=2)."""
        base = self.path(f"{dataset_key}.dir")
        pattern = self.get(f"{dataset_key}.{pattern_key}")
        return base / self.fmt(pattern, **kwargs)

    def scale(self, name: str) -> dict[str, Any]:
        """Absolute paths and field names for one aggregation scale."""
        info = dict(self.get(f"zones.scales.{name}", {}))
        zdir = self.path("zones.dir")
        for key in ("zone_raster", "boundaries", "map_boundaries"):
            if key in info:
                info[key] = self.resolve(info[key]) if Path(info[key]).is_absolute() else zdir / info[key]
        return info

    def out(self, *parts: str) -> Path:
        p = self.path("outputs.dir").joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def ref(self, *parts: str) -> Path:
        return self.path("reference_outputs.dir").joinpath(*parts)

    def figure_source(self, *parts: str) -> Path:
        """Data root for figure scripts: frozen reference or fresh outputs."""
        if self.get("figures.use_reference_outputs", True):
            return self.ref(*parts)
        return self.path("outputs.dir").joinpath(*parts)


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    default = Path(__file__).resolve().parents[2] / "config.yaml"
    parser.add_argument("--config", type=Path, default=default, help="Path to the YAML configuration file.")


def load_from_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser()
    add_config_arg(parser)
    args, _ = parser.parse_known_args(argv)
    return Config(args.config)
