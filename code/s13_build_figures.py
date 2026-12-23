#!/usr/bin/env python3
"""Build every figure panel of the CroPI manuscript from configured data sources.

Purpose
-------
Regenerate the 31 independent manuscript panels (Fig. 1a-d, Fig. 2a-h, Fig. 3a-d,
Fig. 4a-e, Fig. S1, Fig. S2a-c, Fig. S3a-c, Fig. S4a-b, Fig. S5) together with the
panel manifest and the per-figure preview composites. Every plotted quantity is
read from the configured data sources; no statistic is written into this module.

Inputs (config keys)
--------------------
``figures.source_data``                 Excel source-data workbooks (Fig1-4).
``figures.use_reference_outputs``       true: read ``reference_outputs``; false: read ``outputs``.
``<figure source root>/regional_stats``  ``gaez_annual.csv``, ``gaez_quarterly.csv``.
``<figure source root>/region_indicators`` ``gaez.csv`` (zone-level Pearson r).
``<figure source root>/fig1``            ``region_level_summary.csv``, ``cropland_area_group_stats.csv``.
``<figure source root>/risk_pathways``   ``panel_a.csv``, ``panel_b.csv``.
``<figure source root>/climate_matrix``  ``nh.csv``, ``sh.csv``.
``<figure source root>/fig4``            frequency/class rasters and sensitivity CSVs.
``<figure source root>/vcix_sensitivity`` ``stats.csv``.
``<figure source root>/hfid``            ``demeaned.csv``, ``stats.csv``.
``data.event_maps.*`` pattern            Fig. 2a-d event rasters (2010, 2012).
``zones.natural_earth_land``             land polygons for all map panels.
``zones.scales.gaez.map_boundaries``     GAEZ zone polygons for Fig. 1d.
``analysis.*``                           thresholds, seed, main dominance scheme.
``figures.dir``                          output root.

Notes
-----
Panel lettering, palette and panel sizes are fixed manuscript style, not data.
The class-0 component class is always displayed as "No suppressed years", whether
the sensitivity tables carry that label or the legacy label "High Resilience".
Fig. 2a-d need the event-map rasters resolved through ``data.event_maps``.

Outputs (under ``figures.dir``)
-------------------------------
``panels/<name>.pdf|.svg|.png``  31 panel files (600 dpi PNG).
``previews/<fig>_preview.pdf|.png``  Fig1-4 and FigS1-S5 composites.
``panel_manifest.json``          panel name, data source, width and height in mm.

Manuscript items: Fig. 1a-d, Fig. 2a-h, Fig. 3a-d, Fig. 4a-e, Fig. S1, Fig. S2a-c,
Fig. S3a-c, Fig. S4a-b, Fig. S5.

Usage
-----
    python code/s13_build_figures.py --config config.yaml [--only Fig1a,Fig3c]
                                     [--skip-previews]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymupdf as fitz  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import (  # noqa: E402
    BoundaryNorm,
    ListedColormap,
    Normalize,
    TwoSlopeNorm,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import pearsonr, ttest_ind  # noqa: E402
from sklearn.metrics import auc as curve_auc  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from cropi_lib.config import Config  # noqa: E402

LOGGER = logging.getLogger("s13_build_figures")

MM_PER_INCH = 25.4
PT_PER_MM = 72.0 / MM_PER_INCH
PANEL_DPI = 600
PREVIEW_DPI = 300

# Journal palette. Fixed by the manuscript style, not by the data.
RED = "#B34F46"
BLUE = "#356C8C"
GOLD = "#BF9145"
PURPLE = "#8061A3"
GREEN = "#548C79"
GRAY = "#858585"
INK = "#252525"
CLASS_COLORS = (BLUE, PURPLE, GREEN)

# Component classes in drawing order. Labels follow the manuscript wording:
# class 0 is reported as "No suppressed years"; older frozen tables still carry
# the legacy label "High Resilience" and both labels are treated as class 0.
NO_SUPPRESSED = "No suppressed years"
NO_SUPPRESSED_ALIASES = frozenset({"No suppressed years", "High Resilience"})
DRIVER_CLASSES = (NO_SUPPRESSED, "Intensity-dominant", "Extent-dominant", "Mixed")
DRIVER_CLASS_COLORS = ("#B8B8B5",) + CLASS_COLORS
DRIVER_SHORT = {
    NO_SUPPRESSED: "No suppressed years",
    "Intensity-dominant": "Intensity",
    "Extent-dominant": "Extent",
    "Mixed": "Mixed",
}
MAP_LEGEND = (
    ("No suppressed years", "#B8B8B5"),
    ("Intensity", BLUE),
    ("Extent", PURPLE),
    ("Mixed", GREEN),
)

# Q1 -> Q4 state labels of the early-warning panels (low to high).
LOCKIN_STATE_LABELS = ("<0.90", "0.90\u20131.00", "\u22651.00")

# Joint risk-matrix axis definitions (rows: weather, columns: early state).
STRESS_ORDER = (
    "Hot & Dry\n(severe)",
    "Hot\n(moderate)",
    "Dry\n(moderate)",
    "Near-normal",
    "Cool & Wet\n(favorable)",
)
STRESS_LABELS = ("Hot & dry", "Hot", "Dry", "Near-normal", "Cool & wet")
STATE_ORDER = ("<0.9", "0.9-0.95", "0.95-1.0", "1.0-1.05", "\u22651.05")
STATE_LABELS = ("<0.90", "0.90\u20130.95", "0.95\u20131.00", "1.00\u20131.05", "\u22651.05")
THIN_N = 20

# Progressive-window ROC: cumulative quarter windows and their display labels.
QUARTER_COMBOS = (("Q1",), ("Q1", "Q2"), ("Q1", "Q2", "Q3"), ("Q1", "Q2", "Q3", "Q4"))
ROC_LABELS = ("Q1", "Q1\u2013Q2", "Q1\u2013Q3", "Q1\u2013Q4")
ROC_COLORS = ("#9BAEBB", "#708EA4", "#466D8B", "#214C6A")

# Region codes of the Fig. 2e-h case-study trajectories.
TRAJECTORY_ZONES = (
    ("e", 426, "US Corn Belt"),
    ("f", 267, "Northern Black Sea"),
    ("g", 186, "North China Plain"),
    ("h", 463, "Paran\u00e1 basin"),
)

# Event-map panels of Fig. 2a-d: (letter, year, event-map pattern key, short label).
EVENT_MAP_PANELS = (
    ("a", 2010, "cropi_q2_pattern", "Q2 CroPI"),
    ("b", 2010, "pai_pattern", "Annual PAI"),
    ("c", 2012, "cropi_q2_pattern", "Q2 CroPI"),
    ("d", 2012, "pai_pattern", "Annual PAI"),
)

# Trajectory panels: canvas shortened from 66 mm so that no blank strip is left
# above the title; the plot box keeps its absolute millimetre geometry, hence the
# fractional margins below.
TRAJECTORY_HEIGHT_MM = 62.68
TRAJECTORY_BOTTOM_MM = 13.2
TRAJECTORY_TOP_MM = 49.5
TRAJECTORY_TITLE_FRAC = 0.90 * 66.0 / TRAJECTORY_HEIGHT_MM
TRAJECTORY_NOTE_FRAC = 0.825 * 66.0 / TRAJECTORY_HEIGHT_MM

# Preview composite layouts: name -> (width_mm, height_mm, slots).
# A slot is (panel stem, letter or "", x, y, width, height) in millimetres.
PREVIEW_LAYOUTS: dict[str, tuple[float, float, tuple[tuple[str, str, float, float, float, float], ...]]] = {
    "Fig1": (
        184.0,
        158.0,
        (
            ("Fig1a_scale", "a", 0, 0, 60, 45),
            ("Fig1b_auc", "b", 62, 0, 60, 45),
            ("Fig1c_extent", "c", 124, 0, 60, 45),
            ("Fig1d_map", "d", 0, 49, 184, 100),
        ),
    ),
    "Fig2": (
        184.0,
        246.0,
        (
            ("Fig2a_map", "a", 0, 0, 90, 46),
            ("Fig2b_map", "b", 94, 0, 90, 46),
            ("Fig2c_map", "c", 0, 49, 90, 46),
            ("Fig2d_map", "d", 94, 49, 90, 46),
            ("Fig2e_trajectory", "e", 0, 101, 90, 69),
            ("Fig2f_trajectory", "f", 94, 101, 90, 69),
            ("Fig2g_trajectory", "g", 0, 175, 90, 69),
            ("Fig2h_trajectory", "h", 94, 175, 90, 69),
        ),
    ),
    "Fig3": (
        184.0,
        226.0,
        (
            ("Fig3a_risk", "a", 0, 0, 90, 72),
            ("Fig3b_states", "b", 94, 0, 90, 72),
            ("Fig3c_matrix", "c", 0, 76, 184, 72),
            ("Fig3d_matrix", "d", 0, 152, 184, 72),
        ),
    ),
    "Fig4": (
        184.0,
        234.0,
        (
            ("Fig4a_frequency", "a", 0, 0, 184, 55),
            ("Fig4b_components", "b", 0, 57, 184, 55),
            ("Fig4c_trends", "c", 0, 114, 184, 55),
            ("Fig4d_representation", "d", 0, 174, 90, 60),
            ("Fig4e_trend_shares", "e", 94, 174, 90, 60),
        ),
    ),
    "FigS1": (105.0, 76.0, (("FigS1_sensitivity", "", 0, 0, 105, 76),)),
    "FigS2": (
        184.0,
        170.0,
        (
            ("FigS2a_map", "a", 0, 0, 184, 90),
            ("FigS2b_paired", "b", 0, 92, 90, 75),
            ("FigS2c_distribution", "c", 94, 92, 90, 75),
        ),
    ),
    "FigS3": (
        184.0,
        156.0,
        (
            ("FigS3a_shares", "a", 0, 0, 90, 74),
            ("FigS3b_shares", "b", 94, 0, 90, 74),
            ("FigS3c_within", "c", 45, 78, 94, 76),
        ),
    ),
    "FigS4": (
        184.0,
        76.0,
        (("FigS4a_hfid", "a", 0, 0, 90, 76), ("FigS4b_associations", "b", 94, 0, 90, 76)),
    ),
    "FigS5": (105.0, 105.0, (("FigS5_roc", "", 0, 0, 105, 105),)),
}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
def apply_style() -> None:
    """Set the fixed manuscript style (Arial, 8 pt base, thin spines)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#777777",
            "savefig.facecolor": "white",
        }
    )


def chart(width_mm: float, height_mm: float) -> tuple[Figure, plt.Axes]:
    """Single axes panel with the standard margins."""
    fig, ax = plt.subplots(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    fig.subplots_adjust(left=0.19, right=0.94, bottom=0.21, top=0.85)
    return fig, ax


def horizontal_grid(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#E5E5E5", lw=0.45)
    ax.set_axisbelow(True)


def en_dash(label: str) -> str:
    """Replace range hyphens with en dashes for display labels."""
    return label.replace("-", "\u2013")


def normalize_driver_class(value: object) -> str:
    """Map the legacy and current class-0 labels onto the manuscript label."""
    text = str(value).strip()
    return NO_SUPPRESSED if text in NO_SUPPRESSED_ALIASES else text


def typographic_minus(text: str) -> str:
    """Use the typographic minus sign (U+2212) in signed numeric annotations."""
    return text.replace("-", "\u2212")


def config_path(cfg: Config, dotted_key: str) -> Path:
    """Resolve a dotted configuration key to an absolute path.

    ``Config.path`` is shadowed by the ``Config.path`` attribute set in its
    constructor, so the key lookup is done here with ``get`` plus ``resolve``.
    """
    value = cfg.get(dotted_key)
    if value is None:
        raise KeyError(f"Missing configuration key: {dotted_key}")
    return cfg.resolve(value)


def figure_root(cfg: Config) -> Path:
    """Root of the figure inputs: frozen references or freshly regenerated outputs."""
    if cfg.get("figures.use_reference_outputs", True):
        return config_path(cfg, "reference_outputs.dir")
    return config_path(cfg, "outputs.dir")


def zone_file(cfg: Config, key: str) -> Path:
    """Resolve a file inside the zones directory; absolute entries are kept."""
    value = Path(str(cfg.get(f"zones.{key}")))
    return value if value.is_absolute() else config_path(cfg, "zones.dir") / value


def scale_config(cfg: Config, name: str) -> dict[str, object]:
    """Absolute paths and attribute fields of one aggregation scale."""
    info = dict(cfg.get(f"zones.scales.{name}", {}))
    zone_dir = config_path(cfg, "zones.dir")
    for key in ("zone_raster", "boundaries", "map_boundaries"):
        if key in info:
            value = Path(str(info[key]))
            info[key] = value if value.is_absolute() else zone_dir / value
    return info


def event_map_path(cfg: Config, pattern_key: str, year: int) -> Path:
    """Path of one Fig. 2 event map, resolved from the data.event_maps patterns."""
    pattern = cfg.get(f"data.event_maps.{pattern_key}")
    if pattern is None:
        raise KeyError(f"Missing configuration key: data.event_maps.{pattern_key}")
    return config_path(cfg, "data.event_maps.dir") / cfg.fmt(str(pattern), year=year)


# ---------------------------------------------------------------------------
# Numeric sources
# ---------------------------------------------------------------------------
def load_risk_matrix(path: Path) -> pd.DataFrame:
    """Load a NH/SH risk-matrix table with normalized categorical labels."""
    df = pd.read_csv(path)
    df["Climate_Stress"] = df["Climate_Stress"].map(lambda s: str(s).replace("\\n", "\n"))
    df["Early_CroPI_State"] = df["Early_CroPI_State"].map(
        lambda s: "\u22651.05" if str(s) == ">=1.05" else str(s)
    )
    return df


def matrix_to_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn a long risk-matrix table into probability, sample-size and p arrays."""
    prob = np.full((len(STRESS_ORDER), len(STATE_ORDER)), np.nan)
    sizes = np.zeros((len(STRESS_ORDER), len(STATE_ORDER)), dtype=int)
    pvals = np.full((len(STRESS_ORDER), len(STATE_ORDER)), np.nan)
    for i, stress in enumerate(STRESS_ORDER):
        for j, state in enumerate(STATE_ORDER):
            sub = df[(df["Climate_Stress"] == stress) & (df["Early_CroPI_State"] == state)]
            if sub.empty:
                continue
            row = sub.iloc[0]
            prob[i, j] = float(row["Reduction_Prob"])
            sizes[i, j] = int(row["Sample_Size"])
            pvals[i, j] = float(row["P_Value"])
    return prob, sizes, pvals


def significance_stars(p: float) -> str:
    """Three-level significance marker used in the matrix cells."""
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def progressive_rocs(quarterly_csv: Path) -> dict[str, dict[str, object]]:
    """ROC curves of the progressive CroPI windows via empirical bin lookup.

    Per-quarter quintile bins (``qcut``, duplicates dropped), group shortfall
    frequency with a minimum of five observations and fallback to the overall
    frequency, then ROC of the looked-up probability.
    """
    df = pd.read_csv(quarterly_csv).dropna(subset=["Production_anomaly"]).copy()
    df["reduction"] = (df["Production_anomaly"] < 1.0).astype(int)
    results: dict[str, dict[str, object]] = {}
    for combo, label in zip(QUARTER_COMBOS, ROC_LABELS):
        working = df.copy()
        for quarter in combo:
            working[f"{quarter}_bin"] = pd.qcut(
                working[f"CroPI_{quarter}_weighted"], q=5, labels=False, duplicates="drop"
            )
        bin_cols = [f"{quarter}_bin" for quarter in combo]
        lookup = working.groupby(bin_cols).agg({"reduction": ["mean", "count"]}).reset_index()
        lookup.columns = bin_cols + ["reduction_prob", "sample_size"]
        lookup = lookup[lookup["sample_size"] >= 5]
        table = {
            tuple(row[bin_cols].to_numpy()): float(row["reduction_prob"])
            for _, row in lookup.iterrows()
        }
        baseline = float(working["reduction"].mean())
        scores = np.array(
            [table.get(tuple(row[bin_cols].to_numpy()), baseline) for _, row in working.iterrows()]
        )
        truth = working["reduction"].to_numpy()
        fpr, tpr, _ = roc_curve(truth, scores)
        results[label] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": float(curve_auc(fpr, tpr)),
            "n_obs": int(len(working)),
        }
    return results


def read_map_window(path: Path) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Read a global raster cropped to the panel window (58S-84N), native resolution.

    No class averaging and no hidden downsampling: rows are cropped only.
    """
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype(float).filled(np.nan)
        bounds = src.bounds
        row0 = max(0, int((bounds.top - 84) / (bounds.top - bounds.bottom) * src.height))
        row1 = min(
            src.height,
            int(np.ceil((bounds.top + 58) / (bounds.top - bounds.bottom) * src.height)),
        )
        north = bounds.top - row0 * (bounds.top - bounds.bottom) / src.height
        south = bounds.top - row1 * (bounds.top - bounds.bottom) / src.height
    return data[row0:row1], (bounds.left, bounds.right, south, north)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
@dataclass
class Panel:
    """A rendered panel and the data source that produced it."""

    fig: Figure
    source: str


@dataclass
class FigureBuilder:
    """Renders every panel, the manifest and the preview composites."""

    cfg: Config
    panel_dir: Path
    preview_dir: Path
    manifest_path: Path
    source_data_dir: Path
    seed: int
    main_scheme: str
    suppression_threshold: float
    sensitivity_threshold: float
    _land: gpd.GeoDataFrame | None = field(default=None, repr=False)
    _manifest: list[dict[str, object]] = field(default_factory=list, repr=False)

    # -- configuration plumbing ---------------------------------------------
    @classmethod
    def from_config(cls, cfg: Config) -> "FigureBuilder":
        figure_dir = config_path(cfg, "figures.dir")
        return cls(
            cfg=cfg,
            panel_dir=figure_dir / "panels",
            preview_dir=figure_dir / "previews",
            manifest_path=figure_dir / "panel_manifest.json",
            source_data_dir=config_path(cfg, "figures.source_data"),
            seed=int(cfg.get("analysis.random_seed", 0)),
            main_scheme=str(cfg.get("analysis.main_dominance_scheme", "60_40")),
            suppression_threshold=float(cfg.get("analysis.suppression_threshold", 0.95)),
            sensitivity_threshold=float(cfg.get("analysis.suppression_threshold_sensitivity", 0.90)),
        )

    def source_data(self, filename: str) -> Path:
        path = self.source_data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing figure source-data workbook: {path}")
        return path

    def sheet(self, workbook: str, sheet: str) -> pd.DataFrame:
        """Read one source-data sheet, retrying once if the workbook is busy."""
        path = self.source_data(workbook)
        for attempt in (1, 2):
            try:
                return pd.read_excel(path, sheet_name=sheet)
            except (OSError, PermissionError):
                if attempt == 2:
                    raise
                LOGGER.warning("workbook busy, retrying once: %s", path)
                time.sleep(2.0)
        raise RuntimeError(f"Unreachable: could not read {path}")

    def sensitivity_table(self, filename: str) -> pd.DataFrame:
        """Sensitivity CSV with class labels normalized to the manuscript wording."""
        table = pd.read_csv(self.frozen("fig4", filename))
        for column in ("class_label", "driver_class"):
            if column in table.columns:
                table[column] = table[column].map(normalize_driver_class)
        return table

    def frozen(self, *parts: str) -> Path:
        """Path under the configured figure data root (reference or fresh)."""
        path = figure_root(self.cfg).joinpath(*parts)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing figure input: {path} (check figures.use_reference_outputs)"
            )
        return path

    def zone_boundaries(self) -> gpd.GeoDataFrame:
        return gpd.read_file(scale_config(self.cfg, "gaez")["map_boundaries"])

    @property
    def land(self) -> gpd.GeoDataFrame:
        if self._land is None:
            self._land = gpd.read_file(zone_file(self.cfg, "natural_earth_land"))
        return self._land

    # -- drawing primitives --------------------------------------------------
    def map_panel(self, width_mm: float = 120.0, height_mm: float = 62.0) -> tuple[Figure, plt.Axes]:
        fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
        ax = fig.add_axes([0.025, 0.19, 0.95, 0.72])
        self.land.plot(ax=ax, color="#E9E9E7", edgecolor="#CBCBC7", linewidth=0.2)
        ax.set(xlim=(-180, 180), ylim=(-58, 84))
        ax.set_aspect("equal")
        ax.set_axis_off()
        return fig, ax

    @staticmethod
    def colorbar(
        fig: Figure,
        mappable,
        label: str,
        ticks: Sequence[float] | None = None,
        extend: str = "neither",
    ) -> None:
        cax = fig.add_axes([0.27, 0.11, 0.46, 0.035])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, pad=2, labelsize=7)
        cb.set_label(label, fontsize=8, labelpad=3)
        if ticks is not None:
            cb.set_ticks(ticks)

    @staticmethod
    def colorbar_label_above(fig: Figure, mappable, label: str, extend: str = "neither") -> None:
        """Colorbar strip with the caption above it.

        The caption is drawn as figure text so that its descenders stay inside
        the fixed 62 mm canvas of the frequency maps.
        """
        cax = fig.add_axes([0.27, 0.09, 0.46, 0.035])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, pad=2, labelsize=7)
        fig.text(0.50, 0.142, label, ha="center", va="bottom", fontsize=8)

    def raster_panel(
        self,
        path: Path,
        title: str,
        cmap,
        norm,
        label: str | None = None,
        categories: Sequence[tuple[str, str]] | None = None,
        extend: str = "neither",
        label_above: bool = False,
    ) -> Panel:
        """Global map panel from a raster plus a colorbar or a categorical legend."""
        fig, ax = self.map_panel()
        data, extent = read_map_window(path)
        image = ax.imshow(
            data,
            extent=extent,
            origin="upper",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            zorder=2,
        )
        ax.set(xlim=(-180, 180), ylim=(-58, 84))
        ax.set_title(title, loc="right", pad=5)
        if categories:
            fig.legend(
                handles=[Patch(color=color, label=text) for text, color in categories],
                loc="lower center",
                bbox_to_anchor=(0.5, 0.05),
                ncol=len(categories),
                frameon=False,
                fontsize=7,
            )
        elif label_above:
            self.colorbar_label_above(fig, image, str(label), extend=extend)
        else:
            self.colorbar(fig, image, str(label), extend=extend)
        return Panel(fig, path.name)

    # -- Fig. 1 --------------------------------------------------------------
    def fig1a_scale(self) -> Panel:
        df = self.sheet("Fig1_source_data.xlsx", "Fig1a_scale_correlation")
        fig, ax = chart(88, 64)
        for label, color, marker in (("Country", GRAY, "o"), ("Province", GOLD, "s"), ("GAEZ", BLUE, "D")):
            sub = df[df["scale"] == label]
            if sub.empty:
                raise ValueError(f"Fig1a sheet has no rows for scale {label!r}")
            values = sub["pearson_r"].to_numpy()
            # The label reports the zones represented anywhere in the four-quarter
            # window; per-quarter valid counts can be smaller.
            n_regions = int(sub["n_regions"].max())
            ax.plot(
                range(len(values)),
                values,
                c=color,
                marker=marker,
                ms=4,
                lw=1.3,
                label=f"{label} (n = {n_regions:,})",
            )
            ax.text(3.10, values[-1], f"{values[-1]:.2f}", color=color, va="center", fontsize=7)
        ax.set(
            xlim=(-0.15, 3.7),
            ylim=(0, 0.45),
            xticks=range(4),
            xticklabels=["Q1", "Q2", "Q3", "Q4"],
            ylabel="Pooled Pearson r",
            xlabel="Reporting stage",
            title="Agreement across spatial scales",
        )
        ax.legend(frameon=False, loc="upper left")
        horizontal_grid(ax)
        return Panel(fig, "Fig1_source_data.xlsx :: Fig1a_scale_correlation")

    def fig1b_auc(self) -> Panel:
        df = self.sheet("Fig1_source_data.xlsx", "Fig1b_progressive_AUC")
        auc = df["AUC"].to_numpy(dtype=float)
        fig, ax = chart(88, 64)
        ax.axhline(0.5, c=GRAY, ls="--", lw=0.7)
        ax.plot(range(len(auc)), auc, "o-", color=BLUE, lw=1.5, ms=4)
        for i, value in enumerate(auc):
            ax.text(i, value + 0.013, f"{value:.3f}", ha="center", fontsize=8)
        ax.set(
            xticks=range(len(auc)),
            xticklabels=[en_dash(str(c)) for c in df["combination"]],
            ylim=(0.48, 0.75),
            ylabel="In-sample AUC",
            xlabel="Quarterly inputs",
            title="Retrospective discrimination",
        )
        horizontal_grid(ax)
        return Panel(fig, "Fig1_source_data.xlsx :: Fig1b_progressive_AUC")

    def fig1c_extent(self) -> Panel:
        regions = pd.read_csv(self.frozen("fig1", "region_level_summary.csv"))
        groups = pd.read_csv(self.frozen("fig1", "cropland_area_group_stats.csv"))
        fig, ax = chart(88, 64)
        edges = np.nanquantile(regions["Cropland_Area_Pixels"], [0.25, 0.5, 0.75])
        bins = np.digitize(regions["Cropland_Area_Pixels"], edges, right=True)
        rng = np.random.default_rng(self.seed)
        for i in range(4):
            values = regions["R"][bins == i].dropna()
            ax.scatter(
                i + rng.uniform(-0.18, 0.18, len(values)),
                values,
                s=6,
                color=BLUE,
                alpha=0.24,
                edgecolors="none",
            )
            ax.plot([i, i], [groups["R_q1"].iloc[i], groups["R_q3"].iloc[i]], lw=2, color="#303030")
            ax.scatter(
                i,
                groups["R_median"].iloc[i],
                s=25,
                color=BLUE,
                ec="white",
                lw=0.5,
                zorder=4,
            )
        smallest = regions["R"][bins == 0].dropna()
        largest = regions["R"][bins == 3].dropna()
        p_value = float(ttest_ind(smallest, largest, equal_var=False).pvalue)
        ax.axhline(0, c=GRAY, lw=0.6, ls=":")
        ax.set(
            xticks=range(4),
            xticklabels=["Smallest", "2", "3", "Largest"],
            ylim=(-0.7, 1),
            ylabel="Zone-level Pearson r",
            xlabel="Cropland-area quartile",
            title="Agreement across cropland extents",
        )
        ax.text(
            0.97,
            0.94,
            f"Smallest versus largest\nP = {p_value:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
        )
        return Panel(fig, "region_level_summary.csv; cropland_area_group_stats.csv; Welch t-test")

    def fig1d_map(self) -> Panel:
        indicators = pd.read_csv(self.frozen("region_indicators", "gaez.csv"))
        indicators = indicators[indicators["scale"] == "aez_gaez"]
        zones = self.zone_boundaries()
        code_field = scale_config(self.cfg, "gaez")["code_field"]
        lookup = indicators[["region_code", "R"]].rename(columns={"R": "zone_r"})
        merged = zones.merge(lookup, left_on=code_field, right_on="region_code", how="left")
        matched = int(merged["zone_r"].notna().sum())
        if matched != len(lookup):
            raise ValueError(f"Zone join matched {matched} of {len(lookup)} zone-level r values")

        fig, ax = self.map_panel(178, 88)
        norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        merged.plot(column="zone_r", ax=ax, cmap="RdBu", norm=norm, edgecolor="none")
        ax.set(xlim=(-180, 180), ylim=(-58, 84))
        ax.set_title("Annual CroPI and production anomalies", loc="left", pad=5)
        self.colorbar(
            fig,
            plt.cm.ScalarMappable(norm=norm, cmap="RdBu"),
            "Zone-level Pearson r",
            [-1, -0.5, 0, 0.5, 1],
        )
        return Panel(fig, "gaez_map_zones.shp joined on zone code; region_indicators/gaez.csv")

    # -- Fig. 2 --------------------------------------------------------------
    def fig2_event_map(self, letter: str, year: int, pattern_key: str, short: str) -> Panel:
        path = event_map_path(self.cfg, pattern_key, year)
        if not path.exists():
            raise FileNotFoundError(f"Missing event map raster: {path}")
        fig, ax = self.map_panel()
        data, extent = read_map_window(path)
        image = ax.imshow(
            data,
            extent=extent,
            origin="upper",
            cmap="RdBu",
            norm=Normalize(0.5, 1.5),
            interpolation="nearest",
            zorder=2,
        )
        ax.set(xlim=(-180, 180), ylim=(-58, 84))
        ax.set_title(f"{year}  |  {short}", loc="right", pad=5)
        self.colorbar(fig, image, short, extend="both")
        return Panel(fig, path.name)

    def fig2_trajectory(self, zone_id: int, title: str) -> Panel:
        stats = pd.read_csv(self.frozen("regional_stats", "gaez_annual.csv"))
        data = stats[stats["region_code"] == zone_id].sort_values("year")
        if data.empty:
            raise ValueError(f"No annual statistics for GAEZ zone {zone_id}")
        fig, ax = chart(88, TRAJECTORY_HEIGHT_MM)
        fig.subplots_adjust(
            left=0.16,
            right=0.96,
            bottom=TRAJECTORY_BOTTOM_MM / TRAJECTORY_HEIGHT_MM,
            top=TRAJECTORY_TOP_MM / TRAJECTORY_HEIGHT_MM,
        )
        ax.axhline(1, c="#AAAAAA", lw=0.7, ls="--")
        for year in (2010, 2012):
            ax.axvspan(year - 0.4, year + 0.4, color="#F0E7DD")
        series = (
            ("CroPI_Q2_weighted", "Q2 CroPI", RED, "-"),
            ("CroPI_Q4_weighted", "Annual CroPI", BLUE, "-"),
            ("Production_anomaly", "PAI", "#333333", "--"),
        )
        for column, label, color, style in series:
            ax.plot(
                data["year"],
                data[column],
                label=label,
                color=color,
                ls=style,
                lw=1.1,
                marker="o",
                ms=2,
            )
        correlations = [
            pearsonr(
                *data[["CroPI_Q2_weighted", "Production_anomaly"]].dropna().to_numpy().T
            )[0],
            pearsonr(
                *data[["CroPI_Q4_weighted", "Production_anomaly"]].dropna().to_numpy().T
            )[0],
        ]
        fig.text(0.16, TRAJECTORY_TITLE_FRAC, title, fontsize=9, va="top")
        fig.text(
            0.16,
            TRAJECTORY_NOTE_FRAC,
            f"r(Q2, PAI) = {correlations[0]:.2f}    r(Q4, PAI) = {correlations[1]:.2f}",
            fontsize=7,
            color="#555555",
        )
        ax.set(
            xticks=[2005, 2010, 2015, 2020],
            xlim=(2004.5, 2022.5),
            xlabel="Year",
            ylabel="Index",
        )
        fig.legend(
            ncol=3,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.55, 0.01),
            fontsize=6.5,
            handlelength=1.6,
            columnspacing=0.9,
        )
        horizontal_grid(ax)
        return Panel(fig, f"regional_stats/gaez_annual.csv :: GAEZ zone {zone_id}")

    # -- Fig. 3 --------------------------------------------------------------
    def fig3a_risk(self) -> Panel:
        risk = pd.read_csv(self.frozen("risk_pathways", "panel_a.csv"))
        overall = float(risk["k"].sum() / risk["n"].sum())
        fig, ax = chart(88, 70)
        fig.subplots_adjust(left=0.24, right=0.96, top=0.82, bottom=0.18)
        positions = np.arange(len(risk))[::-1]
        ax.axvline(overall * 100, c=GRAY, ls="--", lw=0.8)
        labels = []
        for j, (_, row) in enumerate(risk.iterrows()):
            y = positions[j]
            ax.errorbar(
                row["prob"] * 100,
                y,
                xerr=[
                    [100 * (row["prob"] - row["ci_low"])],
                    [100 * (row["ci_high"] - row["prob"])],
                ],
                fmt="o",
                ms=4,
                color=RED if j == 0 else BLUE,
                capsize=2,
                lw=1,
            )
            ax.text(64, y, f"{100 * row['prob']:.1f}%\nn = {int(row['n']):,}", fontsize=7, va="center")
            labels.append(en_dash(str(row["group"])))
        ax.set(
            yticks=positions,
            yticklabels=labels,
            xlim=(30, 79),
            xticks=[30, 40, 50, 60],
            ylim=(-0.5, 3.5),
            xlabel="Shortfall frequency (%)",
            ylabel="Q1 CroPI",
        )
        ax.set_title("Risk by first-quarter state", loc="left", pad=20)
        ax.text(overall * 100, 3.62, f"Overall {overall * 100:.1f}%", ha="center", fontsize=7, color=GRAY)
        return Panel(fig, "risk_pathways/panel_a.csv")

    def fig3b_states(self) -> Panel:
        states = pd.read_csv(self.frozen("risk_pathways", "panel_b.csv"))
        total = int(states["n"].sum())
        fig, ax = chart(88, 70)
        fig.subplots_adjust(left=0.32, right=0.96, top=0.82, bottom=0.18)
        colors = (RED, GOLD, BLUE)
        for j, (_, row) in enumerate(states.iterrows()):
            p = float(row["share"])
            z = 1.96
            center = (p + z * z / (2 * total)) / (1 + z * z / total)
            half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
            ax.barh(2 - j, p * 100, color=colors[j], height=0.48)
            ax.errorbar(
                p * 100,
                2 - j,
                xerr=[[100 * (p - (center - half))], [100 * (center + half - p)]],
                fmt="none",
                ecolor="#333333",
                capsize=2,
                lw=0.8,
            )
            ax.text(p * 100 + 3, 2 - j, f"{p * 100:.1f}%\nn = {int(row['n']):,}", fontsize=7, va="center")
        ax.set(
            yticks=[2, 1, 0],
            yticklabels=list(LOCKIN_STATE_LABELS),
            xlim=(0, 84),
            xticks=[0, 20, 40, 60],
            xlabel="Share of low-Q1 observations (%)",
            ylabel="Q4 CroPI",
        )
        ax.set_title("Later states after Q1 < 0.90", loc="left", pad=20)
        return Panel(fig, f"risk_pathways/panel_b.csv (n = {total:,} low-Q1 observations)")

    def fig3_risk_matrix(self, hemisphere: str) -> Panel:
        path = self.frozen("climate_matrix", f"{hemisphere.lower()}.csv")
        prob, sizes, pvals = matrix_to_arrays(load_risk_matrix(path))
        fig, ax = plt.subplots(figsize=(122 / MM_PER_INCH, 94 / MM_PER_INCH))
        fig.subplots_adjust(left=0.2, right=0.98, bottom=0.3, top=0.88)
        image = ax.imshow(prob, vmin=0, vmax=1, cmap="cividis", aspect="auto")
        for i in range(prob.shape[0]):
            for j in range(prob.shape[1]):
                value = prob[i, j]
                size = int(sizes[i, j])
                text = f"{value * 100:.1f}%{significance_stars(pvals[i, j])}\nn = {size}"
                if size < THIN_N:
                    text += " \u2020"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value < 0.5 else "#202020",
                    linespacing=1.5,
                )
        ax.set(
            xticks=range(5),
            xticklabels=list(STATE_LABELS),
            yticks=range(5),
            yticklabels=list(STRESS_LABELS),
            xlabel="Early CroPI state",
            ylabel="Later observed weather",
            title="Northern Hemisphere" if hemisphere == "NH" else "Southern Hemisphere",
        )
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 5), minor=True)
        ax.set_yticks(np.arange(-0.5, 5), minor=True)
        ax.grid(which="minor", c="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        cax = fig.add_axes([0.32, 0.1, 0.52, 0.035])
        cb = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
        cb.ax.set_xticklabels(["0", "25", "50", "75", "100"])
        cb.set_label("Observed shortfall frequency (%)", fontsize=8)
        cb.outline.set_visible(False)
        return Panel(fig, f"climate_matrix/{path.name}")

    # -- Fig. 4 --------------------------------------------------------------
    def fig4a_frequency(self) -> Panel:
        path = self.frozen("fig4", "frequency_095.tif")
        return self.raster_panel(
            path,
            "Frequency of suppressed production conditions",
            "cividis",
            Normalize(0, 0.6),
            f"Fraction of valid years with CroPI < {self.suppression_threshold:.2f}",
            extend="max",
            label_above=True,
        )

    def fig4b_components(self) -> Panel:
        path = self.frozen("fig4", "component_class.tif")
        return self.raster_panel(
            path,
            "Dominant component during suppressed years",
            ListedColormap(["#B8B8B5"] + list(CLASS_COLORS)),
            BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
            categories=MAP_LEGEND,
        )

    def fig4c_trends(self) -> Panel:
        path = self.frozen("fig4", "trend_class.tif")
        return self.raster_panel(
            path,
            "Trends in annual CroPI",
            ListedColormap([RED, "#CDCDCA", BLUE]),
            BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3),
            categories=(("Declining", RED), ("No significant trend", "#CDCDCA"), ("Increasing", BLUE)),
        )

    def _sensitivity_tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        shares = self.sensitivity_table("sensitivity_class_proportions.csv")
        composition = self.sensitivity_table("sensitivity_degrading_composition.csv")
        return shares, composition

    def fig4d_representation(self) -> Panel:
        shares, composition = self._sensitivity_tables()
        scheme = self.main_scheme
        rows = []
        for driver, color in (("Extent-dominant", PURPLE), ("Mixed", GREEN), ("Intensity-dominant", BLUE)):
            global_share = float(
                shares[(shares["scheme"] == scheme) & (shares["class_label"] == driver)]["pct_global_valid"].iloc[0]
            )
            declining_share = float(
                composition[
                    (composition["scheme"] == scheme) & (composition["driver_class"] == driver)
                ]["pct_within_global_degrading"].iloc[0]
            )
            rows.append((DRIVER_SHORT[driver], declining_share / global_share, color))

        fig, ax = chart(88, 65)
        fig.subplots_adjust(left=0.25, right=0.93, bottom=0.22, top=0.85)
        for y, (label, ratio, color) in zip((2, 1, 0), rows):
            ax.plot([1, ratio], [y, y], color=color, lw=1.8)
            ax.scatter(ratio, y, s=25, color=color)
            ax.text(
                ratio + 0.08 if ratio > 1 else ratio,
                y if ratio > 1 else y + 0.23,
                f"{ratio:.2f}",
                ha="left" if ratio > 1 else "center",
                va="center",
                fontsize=8,
            )
        ax.axvline(1, c=GRAY, ls="--", lw=0.8)
        ax.set(
            yticks=[2, 1, 0],
            yticklabels=[row[0] for row in rows],
            xlim=(0.5, 2.7),
            ylim=(-0.5, 2.6),
            xlabel="Over-representation ratio",
            title="Representation among declining pixels",
        )
        return Panel(
            fig,
            f"fig4 sensitivity CSVs :: scheme {scheme} (declining share / global share)",
        )

    def fig4e_trend_shares(self) -> Panel:
        cross = self.sensitivity_table("sensitivity_source_trend_cross_table.csv")
        cross = cross[cross["scheme"] == self.main_scheme]
        fig, ax = chart(88, 65)
        fig.subplots_adjust(left=0.35, right=0.96, bottom=0.2, top=0.80)
        for j, driver in enumerate(DRIVER_CLASSES):
            subset = cross[cross["driver_class"] == driver]
            if subset.empty:
                raise ValueError(
                    f"Trend cross table lacks driver class {driver!r}: {cross['driver_class'].unique()}"
                )
            for delta, trend, color in ((0.14, "Degrading", RED), (-0.14, "Improving", BLUE)):
                value = float(
                    subset[subset["trend_class"] == trend]["pct_within_driver_class"].iloc[0]
                )
                ax.barh(3 - j + delta, value, height=0.23, color=color)
                ax.text(value + 0.2, 3 - j + delta, f"{value:.1f}", fontsize=6.5, va="center")
        ax.set(
            yticks=[3, 2, 1, 0],
            yticklabels=["No suppressed\nyears", "Intensity", "Extent", "Mixed"],
            xlim=(0, 10.5),
            xlabel="Pixels within class (%)",
            title="Trends within component classes",
        )
        fig.legend(
            handles=[Patch(color=RED, label="Declining"), Patch(color=BLUE, label="Increasing")],
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.62, 0.99),
            fontsize=7,
        )
        return Panel(fig, f"fig4 sensitivity_source_trend_cross_table.csv :: scheme {self.main_scheme}")

    # -- Supplementary -------------------------------------------------------
    def figs1_sensitivity(self) -> Panel:
        stats = pd.read_csv(self.frozen("vcix_sensitivity", "stats.csv"))
        fig, ax = chart(100, 72)
        for column, label, color, marker in (
            ("R_original", "Full CroPI", BLUE, "o"),
            ("R_vcix_only", "VCIx only", GOLD, "s"),
        ):
            ax.plot(range(len(stats)), stats[column], marker=marker, color=color, label=label, lw=1.4, ms=4)
        ax.set(
            xticks=range(len(stats)),
            xticklabels=stats["Quarter"].tolist(),
            ylim=(0, 0.5),
            ylabel="Pooled Pearson r with PAI",
            xlabel="Reporting quarter",
            title="Contribution of the extent component",
        )
        ax.legend(frameon=False)
        horizontal_grid(ax)
        return Panel(fig, "vcix_sensitivity/stats.csv")

    def figs2a_map(self) -> Panel:
        path = self.frozen("fig4", "frequency_090.tif")
        return self.raster_panel(
            path,
            f"Suppressed-year frequency at CroPI < {self.sensitivity_threshold:.2f}",
            "cividis",
            Normalize(0, 0.6),
            "Fraction of valid years",
            extend="max",
            label_above=True,
        )

    def _frequency_pair(self) -> tuple[np.ndarray, np.ndarray]:
        strict, _ = read_map_window(self.frozen("fig4", "frequency_095.tif"))
        loose, _ = read_map_window(self.frozen("fig4", "frequency_090.tif"))
        return strict, loose

    def figs2b_paired(self) -> Panel:
        strict, loose = self._frequency_pair()
        mask = np.isfinite(strict) & np.isfinite(loose)
        fig, ax = chart(88, 70)
        fig.subplots_adjust(right=0.78)
        image = ax.hexbin(
            strict[mask],
            loose[mask],
            gridsize=25,
            mincnt=1,
            bins="log",
            cmap="cividis",
            linewidths=0,
        )
        ax.plot([0, 1], [0, 1], c=GRAY, ls="--", lw=0.7)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel=f"Frequency at CroPI < {self.suppression_threshold:.2f}",
            ylabel=f"Frequency at CroPI < {self.sensitivity_threshold:.2f}",
            title="Paired pixel frequencies",
        )
        cb = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.045)
        cb.set_label("Pixel count", fontsize=7)
        return Panel(fig, "fig4 frequency_095.tif and frequency_090.tif")

    def figs2c_distribution(self) -> Panel:
        strict, loose = self._frequency_pair()
        fig, ax = chart(88, 70)
        for values, color, label in (
            (strict[np.isfinite(strict)], BLUE, f"CroPI < {self.suppression_threshold:.2f}"),
            (loose[np.isfinite(loose)], GOLD, f"CroPI < {self.sensitivity_threshold:.2f}"),
        ):
            ordered = np.sort(values)
            ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), c=color, label=label, lw=1.4)
        ax.set(
            xlabel="Fraction of suppressed years",
            ylabel="Cumulative fraction of pixels",
            xlim=(0, 1),
            ylim=(0, 1),
            title="Frequency distributions",
        )
        ax.legend(frameon=False, loc="lower right")
        horizontal_grid(ax)
        return Panel(fig, "valid pixels of fig4 frequency_095.tif and frequency_090.tif")

    def _stacked_shares(self, table: pd.DataFrame, share_column: str, title: str) -> Panel:
        class_key = "class_label" if "class_label" in table.columns else "driver_class"
        if share_column not in table.columns:
            candidates = [c for c in table.columns if c.startswith("pct_")]
            if len(candidates) != 1:
                raise ValueError(f"Cannot resolve share column, candidates: {candidates}")
            share_column = candidates[0]
        schemes = [s["name"] for s in self.cfg.get("analysis.dominance_schemes", [])]
        fig, ax = chart(100, 74)
        fig.subplots_adjust(left=0.17, right=0.96, bottom=0.30, top=0.86)
        bottom = np.zeros(len(schemes))
        for driver, color in zip(DRIVER_CLASSES, DRIVER_CLASS_COLORS):
            values = np.array(
                [
                    float(
                        table[(table["scheme"] == scheme) & (table[class_key] == driver)][
                            share_column
                        ].iloc[0]
                    )
                    for scheme in schemes
                ]
            )
            ax.bar(range(len(schemes)), values, bottom=bottom, color=color, width=0.6, label=DRIVER_SHORT[driver])
            bottom += values
        ax.set(
            xticks=range(len(schemes)),
            xticklabels=[scheme.replace("_", "/") for scheme in schemes],
            ylabel="Pixels (%)",
            ylim=(0, 100),
            xlabel="Dominance threshold",
            title=title,
        )
        fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.01), fontsize=7)
        return Panel(fig, f"sensitivity CSVs :: {share_column}")

    def figs3a_shares(self) -> Panel:
        shares, _ = self._sensitivity_tables()
        return self._stacked_shares(shares, "pct_global_valid", "Global class shares")

    def figs3b_shares(self) -> Panel:
        _, composition = self._sensitivity_tables()
        return self._stacked_shares(
            composition, "pct_within_global_degrading", "Class shares among declining pixels"
        )

    def figs3c_within(self) -> Panel:
        cross = self.sensitivity_table("sensitivity_source_trend_cross_table.csv")
        schemes = [s["name"] for s in self.cfg.get("analysis.dominance_schemes", [])]
        fig, ax = chart(100, 74)
        for driver, color in zip(DRIVER_CLASSES, DRIVER_CLASS_COLORS):
            values = [
                float(
                    cross[
                        (cross["scheme"] == scheme)
                        & (cross["driver_class"] == driver)
                        & (cross["trend_class"] == "Degrading")
                    ]["pct_within_driver_class"].iloc[0]
                )
                for scheme in schemes
            ]
            ax.plot(range(len(schemes)), values, "o-", c=color, label=DRIVER_SHORT[driver], ms=4)
        ax.set(
            xticks=range(len(schemes)),
            xticklabels=[scheme.replace("_", "/") for scheme in schemes],
            ylabel="Declining pixels within class (%)",
            xlabel="Dominance threshold",
            ylim=(0, 11),
            title="Within-class decline frequencies",
        )
        ax.legend(frameon=False, ncol=2, fontsize=6.5)
        horizontal_grid(ax)
        return Panel(fig, "fig4 sensitivity_source_trend_cross_table.csv")

    def figs4a_hfid(self) -> Panel:
        data = pd.read_csv(self.frozen("hfid", "demeaned.csv"))
        stats = pd.read_csv(self.frozen("hfid", "stats.csv"))
        row = stats[stats["metric"] == "WithinCountry_Spearman_rho"].iloc[0]
        fig, ax = chart(100, 76)
        ax.scatter(
            data["cropi_demeaned"],
            data["crisis_frac_demeaned"],
            s=12,
            color=BLUE,
            alpha=0.55,
            edgecolors="none",
        )
        ax.axvline(0, c=GRAY, lw=0.6)
        ax.axhline(0, c=GRAY, lw=0.6)
        ax.set(
            xlabel="CroPI deviation from country mean",
            ylabel="Food-crisis fraction deviation",
            title="Within-country deviations",
        )
        ax.text(
            0.98,
            0.96,
            typographic_minus(
                f"Spearman \u03c1 = {row['value']:.3f}\nP = {row['p_value']:.3f}; n = {int(row['n'])}"
            ),
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=8,
        )
        return Panel(fig, "hfid/demeaned.csv; hfid/stats.csv")

    def figs4b_associations(self) -> Panel:
        stats = pd.read_csv(self.frozen("hfid", "stats.csv"))
        fig, ax = chart(100, 76)
        fig.subplots_adjust(left=0.30, right=0.95, top=0.85, bottom=0.22)
        for y, metric, label in (
            (1, "CrossCountry_Spearman_rho", "Across countries"),
            (0, "WithinCountry_Spearman_rho", "Within countries"),
        ):
            row = stats[stats["metric"] == metric].iloc[0]
            ax.scatter(row["value"], y, c=BLUE, s=35)
            ax.text(
                0.13,
                y,
                f"P = {row['p_value']:.3f}\nn = {int(row['n'])}",
                va="center",
                fontsize=8,
            )
        ax.axvline(0, c=GRAY, ls="--", lw=0.8)
        ax.set(
            yticks=[1, 0],
            yticklabels=["Across countries", "Within countries"],
            ylim=(-0.6, 1.6),
            xlim=(-0.15, 0.3),
            xticks=[-0.1, 0, 0.1],
            xlabel="Spearman \u03c1",
            title="Association estimates",
        )
        return Panel(fig, "hfid/stats.csv")

    def figs5_roc(self) -> Panel:
        rocs = progressive_rocs(self.frozen("regional_stats", "gaez_quarterly.csv"))
        auc_table = self.sheet("Fig1_source_data.xlsx", "Fig1b_progressive_AUC")
        for label, expected in zip(ROC_LABELS, auc_table["AUC"].to_numpy(dtype=float)):
            if abs(float(rocs[label]["auc"]) - expected) > 0.001:
                raise ValueError(
                    f"ROC recomputation mismatch for {label}: "
                    f"{rocs[label]['auc']:.6f} vs {expected:.6f}"
                )
        fig, ax = chart(100, 100)
        fig.subplots_adjust(left=0.19, right=0.94, bottom=0.17, top=0.9)
        ax.plot([0, 1], [0, 1], c=GRAY, lw=0.7, ls="--")
        for label, color in zip(ROC_LABELS, ROC_COLORS):
            curve = rocs[label]
            ax.plot(
                curve["fpr"],
                curve["tpr"],
                color=color,
                lw=1.4,
                label=f"{label}: {curve['auc']:.3f}",
            )
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="False positive rate",
            ylabel="True positive rate",
            title="In-sample shortfall discrimination",
        )
        ax.set_aspect("equal")
        ax.legend(
            frameon=False,
            loc="lower right",
            title="Quarterly inputs: AUC",
            fontsize=7,
            title_fontsize=7,
        )
        return Panel(fig, f"regional_stats/gaez_quarterly.csv (n = {rocs[ROC_LABELS[0]]['n_obs']:,})")

    # -- output --------------------------------------------------------------
    def registry(self) -> tuple[tuple[str, Callable[[], Panel]], ...]:
        """Panel name and builder in manifest order."""
        return (
            ("Fig1a_scale", self.fig1a_scale),
            ("Fig1b_auc", self.fig1b_auc),
            ("Fig1c_extent", self.fig1c_extent),
            ("Fig1d_map", self.fig1d_map),
            ("Fig2a_map", lambda: self.fig2_event_map(*EVENT_MAP_PANELS[0])),
            ("Fig2b_map", lambda: self.fig2_event_map(*EVENT_MAP_PANELS[1])),
            ("Fig2c_map", lambda: self.fig2_event_map(*EVENT_MAP_PANELS[2])),
            ("Fig2d_map", lambda: self.fig2_event_map(*EVENT_MAP_PANELS[3])),
            ("Fig2e_trajectory", lambda: self.fig2_trajectory(TRAJECTORY_ZONES[0][1], TRAJECTORY_ZONES[0][2])),
            ("Fig2f_trajectory", lambda: self.fig2_trajectory(TRAJECTORY_ZONES[1][1], TRAJECTORY_ZONES[1][2])),
            ("Fig2g_trajectory", lambda: self.fig2_trajectory(TRAJECTORY_ZONES[2][1], TRAJECTORY_ZONES[2][2])),
            ("Fig2h_trajectory", lambda: self.fig2_trajectory(TRAJECTORY_ZONES[3][1], TRAJECTORY_ZONES[3][2])),
            ("Fig3a_risk", self.fig3a_risk),
            ("Fig3b_states", self.fig3b_states),
            ("Fig3c_matrix", lambda: self.fig3_risk_matrix("NH")),
            ("Fig3d_matrix", lambda: self.fig3_risk_matrix("SH")),
            ("Fig4a_frequency", self.fig4a_frequency),
            ("Fig4b_components", self.fig4b_components),
            ("Fig4c_trends", self.fig4c_trends),
            ("Fig4d_representation", self.fig4d_representation),
            ("Fig4e_trend_shares", self.fig4e_trend_shares),
            ("FigS1_sensitivity", self.figs1_sensitivity),
            ("FigS2a_map", self.figs2a_map),
            ("FigS2b_paired", self.figs2b_paired),
            ("FigS2c_distribution", self.figs2c_distribution),
            ("FigS3a_shares", self.figs3a_shares),
            ("FigS3b_shares", self.figs3b_shares),
            ("FigS3c_within", self.figs3c_within),
            ("FigS4a_hfid", self.figs4a_hfid),
            ("FigS4b_associations", self.figs4b_associations),
            ("FigS5_roc", self.figs5_roc),
        )

    def _write_panel(self, name: str, panel: Panel) -> None:
        panel.fig.savefig(self.panel_dir / f"{name}.pdf")
        panel.fig.savefig(self.panel_dir / f"{name}.svg")
        panel.fig.savefig(self.panel_dir / f"{name}.png", dpi=PANEL_DPI)
        self._manifest.append(
            {
                "panel": name,
                "source": panel.source,
                "width_mm": round(panel.fig.get_figwidth() * MM_PER_INCH, 1),
                "height_mm": round(panel.fig.get_figheight() * MM_PER_INCH, 1),
            }
        )
        plt.close(panel.fig)

    def build_panels(self, only: set[str] | None = None) -> None:
        self.panel_dir.mkdir(parents=True, exist_ok=True)
        for name, builder in self.registry():
            if only and not any(name == token or name.startswith(f"{token}_") for token in only):
                continue
            panel = builder()
            self._write_panel(name, panel)
            LOGGER.info("panel %s -> %s", name, panel.source)

    def write_manifest(self) -> int:
        """Write the panel manifest, merging entries from earlier partial runs."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        records = {entry["panel"]: entry for entry in self._manifest}
        if self.manifest_path.exists():
            try:
                previous = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                previous = []
            for entry in previous:
                records.setdefault(entry.get("panel"), entry)
        order = [name for name, _ in self.registry()]
        ordered = [records[name] for name in order if name in records]
        ordered += [entry for name, entry in records.items() if name not in order]
        self.manifest_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("manifest: %d panels -> %s", len(ordered), self.manifest_path)
        return len(ordered)

    def build_previews(self) -> None:
        """Composite each main/supplementary figure, preserving panel aspect ratios."""
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        for figure_name, (width_mm, height_mm, slots) in PREVIEW_LAYOUTS.items():
            doc = fitz.open()
            page = doc.new_page(width=width_mm * PT_PER_MM, height=height_mm * PT_PER_MM)
            for stem, letter, x, y, slot_w, slot_h in slots:
                source_pdf = self.panel_dir / f"{stem}.pdf"
                if not source_pdf.exists():
                    raise FileNotFoundError(f"Panel needed for {figure_name} preview is missing: {source_pdf}")
                with fitz.open(source_pdf) as src:
                    rect = fitz.Rect(
                        (x + 3) * PT_PER_MM,
                        (y + 2) * PT_PER_MM,
                        (x + slot_w) * PT_PER_MM,
                        (y + slot_h) * PT_PER_MM,
                    )
                    page.show_pdf_page(rect, src, 0)
                if letter:
                    page.insert_text(
                        ((x + 1) * PT_PER_MM, (y + 4) * PT_PER_MM),
                        letter,
                        fontsize=10,
                        fontname="hebo",
                    )
            doc.save(self.preview_dir / f"{figure_name}_preview.pdf")
            page.get_pixmap(dpi=PREVIEW_DPI).save(self.preview_dir / f"{figure_name}_preview.png")
            doc.close()
            LOGGER.info("preview %s (%d slots)", figure_name, len(slots))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build CroPI manuscript figure panels.")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument("--only", default="", help="Comma-separated panel names to rebuild.")
    parser.add_argument("--skip-previews", action="store_true", help="Do not build preview composites.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = Config(args.config)
    only = {token.strip() for token in args.only.split(",") if token.strip()} or None

    apply_style()
    builder = FigureBuilder.from_config(cfg)
    builder.build_panels(only)
    total = builder.write_manifest()
    if not args.skip_previews:
        builder.build_previews()
    LOGGER.info("done: %d panels rebuilt, manifest holds %d panels", len(builder._manifest), total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())