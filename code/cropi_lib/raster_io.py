"""Raster I/O helpers (rasterio-based) used across the pipeline."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import rasterio


def read_array(path: str | Path) -> np.ndarray:
    """Read band 1 as a raw array (NoData values kept as stored)."""
    with rasterio.open(path) as src:
        return src.read(1)


def read_masked(path: str | Path) -> np.ndarray:
    """Read band 1 as float with NoData masked to NaN."""
    with rasterio.open(path) as src:
        return src.read(1, masked=True).astype(float).filled(np.nan)


def read_profile(path: str | Path) -> dict:
    with rasterio.open(path) as src:
        return dict(src.profile)


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact equality including NoData bit patterns (lossless check)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b))
