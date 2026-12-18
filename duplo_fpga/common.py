"""Shared constants for duplo_fpga (one place for each fact).

Geometry, colours, the bin and the camera model come from ../duplo_vla/duplo_env.py, cut down
to this task: exactly one 2x2 Duplo brick (red or blue), one fixed bin, one fixed top camera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"

# --------------------------------------------------------------------------- robot / sim
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30
DT = 1.0 / FPS
PHYSICS_DT = 1.0 / 300.0          # 10 physics steps per 30 Hz control step (as duplo_vla)
SUBSTEPS = 10
GRIPPER_RANGE = (-0.174533, 1.745329)   # rad, from so101.xml
PAN_AXIS_XY = np.array([0.0388353, 0.0])

# Ready pose (duplo_vla): arm folded above the middle of the workspace, gripper open.
READY_Q = np.array([0.0, -0.75, 0.55, 1.50, 0.0, 1.0])
# Park pose: arm swung to the right of the base and folded, out of the camera's view of the
# spawn area. Used for every perception image (chosen by park_search.py).
PARK_Q = np.array([-1.90, -1.74, 0.381, 1.60, 0.0, 0.40])

# --------------------------------------------------------------------------- Duplo 2x2 brick
PITCH = 0.016                     # stud pitch
BRICK_H = 0.0192                  # body height (studs on top are visual only)
STUD_R = 0.0047
STUD_H = 0.0044
BRICK_SIDE = 2 * PITCH - 0.0002   # collision body side, 31.8 mm
BRICK_HALF = BRICK_SIDE / 2
BRICK_HALF_DIAG = BRICK_HALF * math.sqrt(2)
COLORS = {"red": (0.80, 0.08, 0.08), "blue": (0.02, 0.30, 0.78)}   # fixed shades, no jitter
COLOR_NAMES = ["red", "blue"]

# --------------------------------------------------------------------------- bin (fixed)
BIN_CENTER = np.array([0.105, -0.215])
BIN_INNER = np.array([0.120, 0.120])
BIN_WALL_H = 0.030
BIN_WALL_T = 0.004

# --------------------------------------------------------------------------- camera (fixed)
# Same camera model as duplo_vla's "top" camera (52 cm high, straight down, fovy 46 deg,
# 640x480), re-centred over the spawn area so the whole full-workspace arc is in view.
IMG_W, IMG_H = 640, 480
CAM_POS = np.array([0.2115, 0.0368, 0.52])
CAM_XYAXES = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0)   # image right = world -y, image down = world -x
CAM_FOVY = 46.0
# The CNN locates the centre of the brick's top face; pixel->world intersects that plane.
LABEL_Z = BRICK_H

# --------------------------------------------------------------------------- workspaces
CROP_PAD = 0.030   # crop margin around the spawn area: brick half-diagonal (22.5 mm) + 7.5 mm


@dataclass(frozen=True)
class Workspace:
    """Spawn area for the brick centre: a band in polar coordinates around the pan axis."""

    name: str
    r_min: float
    r_max: float
    th_min_deg: float
    th_max_deg: float

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        r = math.sqrt(rng.uniform(self.r_min**2, self.r_max**2))          # uniform over area
        th = rng.uniform(math.radians(self.th_min_deg), math.radians(self.th_max_deg))
        return PAN_AXIS_XY + r * np.array([math.cos(th), math.sin(th)])

    def contains(self, xy, margin: float = 0.0) -> bool:
        rel = np.asarray(xy, dtype=float) - PAN_AXIS_XY
        r = float(np.hypot(rel[0], rel[1]))
        th = math.degrees(math.atan2(rel[1], rel[0]))
        dth = math.degrees(margin / max(r, 1e-6))
        return (self.r_min - margin <= r <= self.r_max + margin) and (
            self.th_min_deg - dth <= th <= self.th_max_deg + dth
        )

    def boundary(self, n: int = 200) -> np.ndarray:
        th = np.radians(np.linspace(self.th_min_deg, self.th_max_deg, n))
        rr = np.linspace(self.r_min, self.r_max, n)
        pts = [
            np.stack([self.r_min * np.cos(th), self.r_min * np.sin(th)], 1),
            np.stack([self.r_max * np.cos(th), self.r_max * np.sin(th)], 1),
            np.stack([rr * math.cos(th[0]), rr * math.sin(th[0])], 1),
            np.stack([rr * math.cos(th[-1]), rr * math.sin(th[-1])], 1),
        ]
        return PAN_AXIS_XY + np.concatenate(pts)

    def bbox(self, pad: float = 0.0) -> tuple[float, float, float, float]:
        b = self.boundary()
        return b[:, 0].min() - pad, b[:, 0].max() + pad, b[:, 1].min() - pad, b[:, 1].max() + pad

    def area(self) -> float:
        return 0.5 * (self.r_max**2 - self.r_min**2) * math.radians(self.th_max_deg - self.th_min_deg)


WORKSPACES = {
    # duplo_vla's spawn arc
    "full": Workspace("full", 0.150, 0.275, -38.0, 62.0),
    # same radii, +-21 deg around straight ahead: a ~26 cm square crop
    "narrow": Workspace("narrow", 0.150, 0.275, -21.0, 21.0),
}

# CNN input configurations compared before fixing the architecture: key -> (workspace, side)
CONFIGS = {
    "narrow128": ("narrow", 128),
    "full128": ("full", 128),
    "full160": ("full", 160),
    "full192": ("full", 192),
}

# --------------------------------------------------------------------------- seeds
# Disjoint seed ranges per use, so no scene is ever shared between them.
SEED_BASE = {
    "train": 1_000_000,
    "val": 2_000_000,
    "test": 3_000_000,
    "e2e": 4_000_000,
    "oracle": 5_000_000,
    "tolerance": 5_500_000,
    "subset_empty": 6_000_000,
    "subset_occlusion": 6_100_000,
    "subset_lighting": 6_200_000,
    "bench": 7_000_000,
}
WS_SEED_OFFSET = {"full": 0, "narrow": 50_000}


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap90(a):
    """Wrap an angle to [-45, 45) degrees (radians in, radians out): the 2x2 brick's symmetry."""
    q = math.pi / 2
    return (np.asarray(a) + q / 2) % q - q / 2


def rad_to_robot(q: np.ndarray) -> np.ndarray:
    """Sim radians -> LeRobot-style units (deg, gripper 0..100)."""
    out = np.empty(6, dtype=np.float32)
    out[:5] = np.degrees(q[:5])
    out[5] = 100.0 * (q[5] - GRIPPER_RANGE[0]) / (GRIPPER_RANGE[1] - GRIPPER_RANGE[0])
    return out
