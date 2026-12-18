"""Dataset access: CNN input tensors per configuration + labels transformed into crop pixels.

Labels are stored once, in native pixels (labels.csv). Every crop/resize label is derived here
from the same CropSpec that produced the image, so images and labels cannot drift apart.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from camera import CropSpec, PinholeCamera, load_calibration
from common import CONFIGS, DATA_DIR


def calib(ws: str) -> tuple[PinholeCamera, dict[str, CropSpec]]:
    return load_calibration(DATA_DIR / ws / "calibration.json")


def labels(ws: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / ws / "labels.csv")


def input_path(key: str, split: str) -> Path:
    ws, _ = CONFIGS[key]
    return DATA_DIR / ws / "inputs" / key / f"{split}.npy"


def crop_labels(df: pd.DataFrame, crop: CropSpec) -> pd.DataFrame:
    """Add crop-pixel columns: cu, cv (centre of the top face), bw, bh (visible bbox size)."""
    out = df.copy()
    s = crop.scale
    out["cu"] = (df["u"] - crop.u0) * s
    out["cv"] = (df["v"] - crop.v0) * s
    out["bu0"] = (df["bb_u0"] - crop.u0) * s
    out["bv0"] = (df["bb_v0"] - crop.v0) * s
    out["bu1"] = (df["bb_u1"] - crop.u0) * s
    out["bv1"] = (df["bb_v1"] - crop.v0) * s
    out["bw"] = out["bu1"] - out["bu0"]
    out["bh"] = out["bv1"] - out["bv0"]
    return out


def load(key: str, split: str, mmap: bool = False) -> tuple[np.ndarray, pd.DataFrame]:
    ws, _ = CONFIGS[key]
    cam, crops = calib(ws)
    df = labels(ws)
    df = df[df["split"] == split].sort_values("idx").reset_index(drop=True)
    x = np.load(input_path(key, split), mmap_mode="r" if mmap else None)
    assert len(x) == len(df), (key, split, len(x), len(df))
    return x, crop_labels(df, crops[key])
