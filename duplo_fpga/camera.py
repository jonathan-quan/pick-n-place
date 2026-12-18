"""Fixed top camera: intrinsics, extrinsics, projection, pixel -> world, and the CNN crop.

Pixel convention everywhere: continuous coordinates, pixel (i, j) covers [i, i+1) x [j, j+1),
so its centre is (i + 0.5, j + 0.5). u grows to the right, v grows down. MuJoCo's principal
point is the image centre (W/2, H/2) in these coordinates.

Crop + resize is a pure scale and shift in these coordinates:
    u_crop = (u_native - u0) * out / size,   v_crop = (v_native - v0) * out / size
which is exactly what cv2.resize does with pixel-centre alignment, so labels and images stay
consistent through cropping, zero-padding and resizing.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common import CAM_FOVY, CAM_POS, CAM_XYAXES, CONFIGS, CROP_PAD, IMG_H, IMG_W, LABEL_Z, WORKSPACES


@dataclass
class PinholeCamera:
    width: int
    height: int
    fovy_deg: float
    pos: np.ndarray          # camera centre in world (m)
    R: np.ndarray            # 3x3, columns = camera x, y, z axes in world (MuJoCo cam_xmat)

    # ------------------------------------------------------------------ intrinsics
    @property
    def f(self) -> float:
        return (self.height / 2) / math.tan(math.radians(self.fovy_deg) / 2)

    @property
    def cx(self) -> float:
        return self.width / 2

    @property
    def cy(self) -> float:
        return self.height / 2

    def K(self) -> np.ndarray:
        """OpenCV-style intrinsic matrix (camera looking along +z', v down)."""
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    # ------------------------------------------------------------------ geometry
    def project(self, P) -> np.ndarray:
        """World points (..., 3) -> continuous pixel coords (..., 2)."""
        P = np.asarray(P, dtype=float)
        Pc = (P - self.pos) @ self.R            # world -> camera frame (= R^T (P - pos))
        depth = -Pc[..., 2]                     # MuJoCo cameras look along their -z axis
        u = self.cx + self.f * Pc[..., 0] / depth
        v = self.cy - self.f * Pc[..., 1] / depth
        return np.stack([u, v], axis=-1)

    def unproject(self, uv, z: float = LABEL_Z) -> np.ndarray:
        """Continuous pixel coords (..., 2) -> world point on the plane Z = z (..., 3)."""
        uv = np.asarray(uv, dtype=float)
        d_c = np.stack(
            [(uv[..., 0] - self.cx) / self.f, -(uv[..., 1] - self.cy) / self.f, -np.ones(uv.shape[:-1])], axis=-1
        )
        d_w = d_c @ self.R.T
        t = (z - self.pos[2]) / d_w[..., 2]
        return self.pos + t[..., None] * d_w

    def image_angle(self, xy, yaw: float, z: float = LABEL_Z) -> float:
        """Image-plane angle (rad, atan2(dv, du)) of the world direction `yaw` at `xy`."""
        p0 = np.array([xy[0], xy[1], z])
        p1 = p0 + 0.01 * np.array([math.cos(yaw), math.sin(yaw), 0.0])
        a, b = self.project(np.stack([p0, p1]))
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def world_yaw(self, uv, phi: float, z: float = LABEL_Z) -> float:
        """Inverse of image_angle: world yaw of the image direction `phi` at pixel `uv`."""
        uv = np.asarray(uv, dtype=float)
        p0, p1 = self.unproject(np.stack([uv, uv + 5.0 * np.array([math.cos(phi), math.sin(phi)])]), z)
        return math.atan2(p1[1] - p0[1], p1[0] - p0[0])

    def mm_per_px(self, z: float = LABEL_Z) -> float:
        """Native ground sampling distance at height z (straight-down camera)."""
        return 1000.0 * (self.pos[2] - z) / self.f

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return dict(
            width=self.width, height=self.height, fovy_deg=self.fovy_deg,
            fx=self.f, fy=self.f, cx=self.cx, cy=self.cy,
            pos=self.pos.tolist(), R_world_from_cam=self.R.tolist(),
            convention="continuous pixels (pixel i spans [i,i+1)); camera looks along its -z; image v down",
        )

    @classmethod
    def from_dict(cls, d: dict) -> "PinholeCamera":
        return cls(int(d["width"]), int(d["height"]), float(d["fovy_deg"]), np.array(d["pos"]), np.array(d["R_world_from_cam"]))

    @classmethod
    def nominal(cls) -> "PinholeCamera":
        x = np.array(CAM_XYAXES[:3])
        y = np.array(CAM_XYAXES[3:])
        z = np.cross(x, y)
        return cls(IMG_W, IMG_H, CAM_FOVY, CAM_POS.copy(), np.stack([x, y, z], axis=1))

    @classmethod
    def from_mujoco(cls, model, data, cam_id: int, width: int = IMG_W, height: int = IMG_H) -> "PinholeCamera":
        return cls(width, height, float(model.cam_fovy[cam_id]), data.cam_xpos[cam_id].copy(), data.cam_xmat[cam_id].reshape(3, 3).copy())


# --------------------------------------------------------------------------- crop
@dataclass(frozen=True)
class CropSpec:
    key: str
    workspace: str
    out: int        # CNN input side (pixels)
    u0: int         # native crop origin (may be negative / past the frame: zero padding)
    v0: int
    size: int       # native crop side (pixels)

    @property
    def scale(self) -> float:
        return self.out / self.size

    def native_to_crop(self, uv) -> np.ndarray:
        return (np.asarray(uv, dtype=float) - np.array([self.u0, self.v0])) * self.scale

    def crop_to_native(self, uv) -> np.ndarray:
        return np.asarray(uv, dtype=float) / self.scale + np.array([self.u0, self.v0])

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Native RGB frame -> out x out CNN input (zero padding outside the sensor)."""
        H, W = img.shape[:2]
        S = self.size
        canvas = np.zeros((S, S, 3), dtype=np.uint8)
        su0, sv0 = max(self.u0, 0), max(self.v0, 0)
        su1, sv1 = min(self.u0 + S, W), min(self.v0 + S, H)
        canvas[sv0 - self.v0 : sv1 - self.v0, su0 - self.u0 : su1 - self.u0] = img[sv0:sv1, su0:su1]
        return cv2.resize(canvas, (self.out, self.out), interpolation=cv2.INTER_AREA)

    def mm_per_px(self, cam: PinholeCamera) -> float:
        return cam.mm_per_px() / self.scale

    def to_dict(self, cam: PinholeCamera | None = None) -> dict:
        d = dict(key=self.key, workspace=self.workspace, out=self.out, u0=self.u0, v0=self.v0, size=self.size, scale=self.scale)
        if cam is not None:
            d["mm_per_px"] = self.mm_per_px(cam)
        return d


def make_crop(cam: PinholeCamera, key: str) -> CropSpec:
    ws_name, out = CONFIGS[key]
    x0, x1, y0, y1 = WORKSPACES[ws_name].bbox(pad=CROP_PAD)
    corners = np.array([[x, y, LABEL_Z] for x in (x0, x1) for y in (y0, y1)])
    uv = cam.project(corners)
    uc = 0.5 * (uv[:, 0].min() + uv[:, 0].max())
    vc = 0.5 * (uv[:, 1].min() + uv[:, 1].max())
    size = int(math.ceil(max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1]))))
    size += size % 2
    return CropSpec(key, ws_name, out, int(round(uc - size / 2)), int(round(vc - size / 2)), size)


def save_calibration(cam: PinholeCamera, path: Path) -> dict:
    d = dict(camera=cam.to_dict(), label_plane_z=LABEL_Z, crops={k: make_crop(cam, k).to_dict(cam) for k in CONFIGS})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2))
    return d


def load_calibration(path: Path) -> tuple[PinholeCamera, dict[str, CropSpec]]:
    d = json.loads(Path(path).read_text())
    cam = PinholeCamera.from_dict(d["camera"])
    crops = {k: CropSpec(v["key"], v["workspace"], v["out"], v["u0"], v["v0"], v["size"]) for k, v in d["crops"].items()}
    return cam, crops
