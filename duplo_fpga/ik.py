"""Copied unchanged from ../duplo_vla/ik.py (only the import of PAN_AXIS_XY moved to common.py).

Pose IK for the SO-101 (damped least squares on a 6-D pose error).

The arm has 5 joints, so a full 6-D pose is over-constrained in general. The
poses the expert asks for ("fingers pointing down, tilted by `lean` in the
arm's own vertical plane, jaws turned to `jaw_yaw`") are the ones a 5-joint
arm can actually reach, so the solver converges to ~0 error for them and
degrades gracefully (position first) otherwise.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from common import PAN_AXIS_XY


def grasp_rotation(xy: np.ndarray, jaw_yaw: float, lean: float) -> np.ndarray:
    """Target orientation of the gripper body (columns = body x, y, z in world).

    body -z is the finger direction, body +x is the jaw opening direction
    (from the fixed jaw towards the moving jaw).
    lean = 0   -> fingers point straight down.
    lean > 0   -> fingers tilt outwards (away from the base) by that angle.
    jaw_yaw    -> world yaw of the jaw opening direction (exact when lean = 0).
    """
    radial = np.asarray(xy, dtype=float) - PAN_AXIS_XY
    radial = radial / (np.linalg.norm(radial) + 1e-9)
    f = np.array([math.sin(lean) * radial[0], math.sin(lean) * radial[1], -math.cos(lean)])
    a = np.array([math.cos(jaw_yaw), math.sin(jaw_yaw), 0.0])
    x = a - np.dot(a, f) * f
    x /= np.linalg.norm(x)
    z = -f
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class PoseIK:
    def __init__(self, model: mujoco.MjModel, site_id: int, qadr: np.ndarray, dadr: np.ndarray, limits: np.ndarray):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = site_id
        self.qadr = qadr[:5]
        self.dadr = dadr[:5]
        self.lo = limits[:5, 0] + 1e-3
        self.hi = limits[:5, 1] - 1e-3
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(
        self,
        q_init: np.ndarray,
        pos: np.ndarray,
        rot: np.ndarray,
        iters: int = 40,
        rot_weight: float = 0.06,
        damping: float = 0.02,
        max_step: float = 0.35,
        tol: float = 2e-4,
    ) -> tuple[np.ndarray, float, float]:
        """Returns (q5, position error [m], orientation error [rad])."""
        q = np.clip(np.asarray(q_init[:5], dtype=float), self.lo, self.hi)
        pe = re = 0.0
        for _ in range(iters):
            p, R = self.fk(q)
            dp = pos - p
            Rerr = rot @ R.T
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, Rerr.flatten())
            rv = np.zeros(3)
            mujoco.mju_quat2Vel(rv, quat, 1.0)
            pe, re = float(np.linalg.norm(dp)), float(np.linalg.norm(rv))
            if pe < tol and re < 5e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], rot_weight * self._jr[:, self.dadr]])
            e = np.concatenate([dp, rot_weight * rv])
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
            n = np.abs(dq).max()
            if n > max_step:
                dq *= max_step / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, pe, re
