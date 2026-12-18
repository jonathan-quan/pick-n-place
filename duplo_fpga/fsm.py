"""Laptop-side pick-and-place controller: plan checks + a finite-state machine.

Adapted from ../duplo_vla/expert.py (same IK, polar motion profile, grasp geometry and speeds).
What changed:
* It never reads the simulator. Inputs are the joint readings and one object estimate
  {x, y, yaw} in world coordinates: from the CNN, or (oracle mode) from MuJoCo ground truth.
* Every step is an explicit state with its own exit test and timeout, plus plan-time checks
  (workspace, IK reachability, joint limits, collision of the grasp pose with table / bin).
* The "did we pick it up" test uses only the gripper reading (as duplo_vla/grasp_guard.py):
  a brick between the jaws keeps the reading above the close command.

    READY -> APPROACH -> ALIGN -> DESCEND -> CLOSE -> LIFT -> TRANSPORT -> RELEASE -> RETURN -> DONE
    any state -> FAILED(reason): no_object, outside_workspace, unreachable, collision_risk,
                                 missed_grasp, dropped, timeout_<STATE>
    (FAILED opens the gripper, lifts and returns to READY so the arm ends safe.)

The robot starts in PARK (out of the camera's view); READY is step 1 of the sequence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from common import BIN_CENTER, BRICK_SIDE, DT, JOINT_NAMES, PAN_AXIS_XY, READY_Q, WORKSPACES, wrap
from ik import PoseIK, grasp_rotation

# Gripper geometry in the gripper-body frame (measured in duplo_vla/expert.py):
#   fixed-jaw pad surface is 16 mm on the -x side of the "tcp" site;
#   pad gap [m] ~= 0.015 + 0.0765 * gripper_angle [rad] for small angles.
FIXED_PAD_OFFSET = 0.016
GAP0, GAP_PER_RAD = 0.015, 0.0765


def lean_for(r: float, z: float) -> float:
    """Fingers tilt outwards a little when the hand is high or far out (from expert.py)."""
    deg = max(0.0, (z - 0.035) / 0.06) * (6.0 + max(0.0, r - 0.20) * 120.0)
    return math.radians(min(deg, 32.0))


@dataclass
class FSMParams:
    hover_z: float = 0.075
    grasp_z: float = 0.016          # tcp height when gripping (fingertips ~5 mm above the table)
    carry_z: float = 0.088
    drop_z: float = 0.070
    # Grasp point, centred on the measured tolerance window (tolerance_sweep.py): duplo_vla used
    # fixed_clear = 5 mm, perp_offset = 0, which tolerated only -12..+6 mm along the jaw axis.
    fixed_clear: float = 0.008      # gap between fixed-jaw pad and brick side at the grasp point
    perp_offset: float = 0.002      # shift of the grasp point along the finger pads (m)
    open_extra: float = 0.022       # jaw gap minus brick width when open (before the +0.06 rad below)
    close_squeeze: float = 0.30     # close command this far past the contact angle (rad)
    grasp_gap_min: float = 0.08     # gripper reading - command above this = holding something (rad)
    ws_margin: float = 0.015        # estimate may lie this far outside the spawn area
    workspace: str = "full"
    timeouts: dict = field(default_factory=lambda: dict(
        READY=150, APPROACH=150, ALIGN=45, DESCEND=75, CLOSE=30, LIFT=45, TRANSPORT=200, RELEASE=20, RETURN=150, FAILED=150))
    max_steps: int = 900


class PickPlaceFSM:
    def __init__(self, model: mujoco.MjModel, params: FSMParams | None = None):
        self.p = params or FSMParams()
        self.m = model
        n2i = lambda t, n: mujoco.mj_name2id(model, t, n)  # noqa: E731
        qadr = np.array([model.jnt_qposadr[n2i(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES])
        dadr = np.array([model.jnt_dofadr[n2i(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES])
        act = np.array([n2i(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        self.limits = model.actuator_ctrlrange[act].copy()
        self.ik = PoseIK(model, n2i(mujoco.mjtObj.mjOBJ_SITE, "tcp"), qadr, dadr, self.limits)
        self.qadr = qadr
        # known world model for the plan-time collision check (robot, table, bin; not the brick)
        base = n2i(mujoco.mjtObj.mjOBJ_BODY, "base")
        binb = n2i(mujoco.mjtObj.mjOBJ_BODY, "bin")
        self._arm = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == base and model.geom_bodyid[g] != base}
        self._world = {n2i(mujoco.mjtObj.mjOBJ_GEOM, "table")} | {g for g in range(model.ngeom) if model.geom_bodyid[g] == binb}
        self._scratch = mujoco.MjData(model)
        self.ws = WORKSPACES[self.p.workspace]
        self.width = BRICK_SIDE
        self.open_angle = float(np.clip((self.width + self.p.open_extra - GAP0) / GAP_PER_RAD + 0.06, 0.2, 1.2))
        self.close_angle = float(max(-0.17, (self.width - GAP0) / GAP_PER_RAD - self.p.close_squeeze))
        self.state = "IDLE"
        self.done = False
        self.reason = ""
        self.log: list[tuple[int, str]] = []

    # ------------------------------------------------------------------ planning
    def start(self, q_meas: np.ndarray, est: dict | None) -> bool:
        """Plan for one object estimate. Returns False (state FAILED) if the plan is rejected."""
        self.t = 0
        self.est = est
        self.q_cmd = np.asarray(q_meas[:5], dtype=float).copy()
        self.grip_cmd = float(q_meas[5])
        self.flags: list[str] = []
        self.grip_gap = float("nan")
        if est is None or not est.get("present", True):
            return self._fail("no_object", planning=True)
        self.c_xy = np.array([est["x"], est["y"]], dtype=float)
        if not self.ws.contains(self.c_xy, self.p.ws_margin):
            return self._fail("outside_workspace", planning=True)
        self.jaw_yaw = self._choose_jaw_yaw(self.c_xy, float(est["yaw"]))
        gxy = self._grasp_xy()
        q_seed = READY_Q[:5].copy()
        for z in (self.p.hover_z, self.p.grasp_z):
            R = grasp_rotation(gxy, self.jaw_yaw, lean_for(float(np.hypot(*(gxy - PAN_AXIS_XY))), z))
            q, pe, re = self.ik.solve(q_seed, np.array([gxy[0], gxy[1], z]), R, iters=200)
            if pe > 0.002 or re > 0.05:
                return self._fail("unreachable", planning=True)
            if np.any(q <= self.ik.lo + 1e-6) or np.any(q >= self.ik.hi - 1e-6):
                self.flags.append("at_joint_limit")
            q_seed = q
        if self._pose_collides(q_seed):
            return self._fail("collision_risk", planning=True)
        self.plan = dict(grasp_xy=gxy.tolist(), jaw_yaw=self.jaw_yaw, q_grasp=q_seed.tolist())
        self._goto("READY")
        return True

    def _choose_jaw_yaw(self, c: np.ndarray, yaw: float) -> float:
        """2x2 brick: either side works; pick the jaw axis closest to radial (smallest wrist roll)."""
        th = math.atan2(c[1] - PAN_AXIS_XY[1], c[0] - PAN_AXIS_XY[0])
        best = None
        for a in (yaw, yaw + math.pi / 2):
            rel = wrap(a - th)
            if rel > math.pi / 2:
                rel -= math.pi
            elif rel < -math.pi / 2:
                rel += math.pi
            if best is None or abs(rel) < abs(best):
                best = rel
        return th + best

    def _grasp_xy(self) -> np.ndarray:
        """tcp position that puts the fixed-jaw pad `fixed_clear` away from the brick side."""
        ax = np.array([math.cos(self.jaw_yaw), math.sin(self.jaw_yaw)])
        perp = np.array([-ax[1], ax[0]])
        return self.c_xy - ax * (self.width / 2 + self.p.fixed_clear - FIXED_PAD_OFFSET) + perp * self.p.perp_offset

    def _pose_collides(self, q5: np.ndarray) -> bool:
        d = self._scratch
        d.qpos[:] = self.m.qpos0
        d.qpos[self.qadr[:5]] = q5
        d.qpos[self.qadr[5]] = self.open_angle
        mujoco.mj_forward(self.m, d)
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            if (g1 in self._arm and g2 in self._world) or (g2 in self._arm and g1 in self._world):
                if d.contact[i].dist < -0.001:
                    return True
        return False

    # ------------------------------------------------------------------ motion helpers
    def _sync_cmd(self):
        p, R = self.ik.fk(self.q_cmd)
        rel = p[:2] - PAN_AXIS_XY
        self.c_r, self.c_th, self.c_z = float(np.hypot(*rel)), float(math.atan2(rel[1], rel[0])), float(p[2])
        self.c_yaw = float(math.atan2(R[1, 0], R[0, 0]))

    def _move_polar(self, goal_xy, goal_z, goal_yaw, v_lin, v_ang, v_z) -> bool:
        rel = np.asarray(goal_xy) - PAN_AXIS_XY
        g_r, g_th = float(np.hypot(*rel)), float(math.atan2(rel[1], rel[0]))
        self.c_r += float(np.clip(g_r - self.c_r, -v_lin * DT, v_lin * DT))
        self.c_th += float(np.clip(wrap(g_th - self.c_th), -v_ang * DT, v_ang * DT))
        self.c_z += float(np.clip(goal_z - self.c_z, -v_z * DT, v_z * DT))
        self.c_yaw += float(np.clip(wrap(goal_yaw - self.c_yaw), -3.0 * DT, 3.0 * DT))
        return (abs(g_r - self.c_r) < 1e-4 and abs(wrap(g_th - self.c_th)) < 1e-3
                and abs(goal_z - self.c_z) < 1e-4 and abs(wrap(goal_yaw - self.c_yaw)) < 2e-2)

    def _solve(self):
        xy = PAN_AXIS_XY + self.c_r * np.array([math.cos(self.c_th), math.sin(self.c_th)])
        R = grasp_rotation(xy, self.c_yaw, lean_for(self.c_r, self.c_z))
        q, _, _ = self.ik.solve(self.q_cmd, np.array([xy[0], xy[1], self.c_z]), R, iters=25)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.12, 0.12)

    def _grip_towards(self, target: float, rate: float):
        self.grip_cmd += float(np.clip(target - self.grip_cmd, -rate * DT, rate * DT))

    def _joint_towards(self, q_goal: np.ndarray, rate: float = 1.6) -> bool:
        self.q_cmd = self.q_cmd + np.clip(q_goal - self.q_cmd, -rate * DT, rate * DT)
        return bool(np.abs(q_goal - self.q_cmd).max() < 1e-3)

    def _goto(self, s: str):
        self.state = s
        self.st = 0
        self.log.append((self.t, s))

    def _fail(self, reason: str, planning: bool = False) -> bool:
        self.reason = reason
        self._goto("FAILED")
        self.fail_planning = planning
        if planning:
            self.done = True
        return False

    def command(self) -> np.ndarray:
        return np.concatenate([self.q_cmd, [self.grip_cmd]])

    # ------------------------------------------------------------------ step
    def act(self, q_meas: np.ndarray) -> np.ndarray:
        """One 30 Hz step: joint readings (rad) in, 6 joint targets (rad) out."""
        self.t += 1
        self.st += 1
        s, p = self.state, self.p
        if self.done:
            return self.command()
        if self.t > p.max_steps and s not in ("FAILED", "DONE"):
            self._fail("timeout")
            s = self.state
        if s not in ("DONE", "FAILED", "DESCEND") and self.st > p.timeouts.get(s, 10**9):
            self._fail(f"timeout_{s}")
            s = self.state
        tcp, Rm = self.ik.fk(np.asarray(q_meas[:5], dtype=float))      # forward kinematics of the readings
        yaw_meas = math.atan2(Rm[1, 0], Rm[0, 0])

        if s == "READY":
            self._grip_towards(self.open_angle, 4.0)
            arrived = self._joint_towards(READY_Q[:5])
            if arrived and np.abs(q_meas[:5] - READY_Q[:5]).max() < 0.03:
                self._sync_cmd()
                self._goto("APPROACH")

        elif s == "APPROACH":
            self._grip_towards(self.open_angle, 4.0)
            goal = self._grasp_xy()
            arrived = self._move_polar(goal, p.hover_z, self.jaw_yaw, 0.22, 1.6, 0.20)
            self._solve()
            if arrived and np.linalg.norm(tcp[:2] - goal) < 0.012 and abs(tcp[2] - p.hover_z) < 0.02:
                self._goto("ALIGN")

        elif s == "ALIGN":
            goal = self._grasp_xy()
            self._move_polar(goal, p.hover_z, self.jaw_yaw, 0.08, 0.6, 0.11)
            self._solve()
            yaw_err = abs(wrap(yaw_meas - self.jaw_yaw))
            if self.st >= 4 and yaw_err < math.radians(3.0) and np.linalg.norm(tcp[:2] - goal) < 0.004:
                self._goto("DESCEND")
            elif self.st >= p.timeouts["ALIGN"]:
                self.flags.append("align_timeout")
                self._goto("DESCEND")

        elif s == "DESCEND":
            goal = self._grasp_xy()
            arrived = self._move_polar(goal, p.grasp_z, self.jaw_yaw, 0.08, 0.6, 0.11)
            self._solve()
            close_enough = np.linalg.norm(tcp[:2] - goal) < 0.004 and abs(tcp[2] - p.grasp_z) < 0.004
            if (arrived and close_enough) or self.st > p.timeouts["DESCEND"]:
                if not close_enough:
                    self.flags.append("descend_timeout")
                self._goto("CLOSE")

        elif s == "CLOSE":
            self._grip_towards(self.close_angle, 3.5)
            if abs(self.grip_cmd - self.close_angle) < 1e-3 and self.st >= 9:
                self._goto("LIFT")

        elif s == "LIFT":
            xy = PAN_AXIS_XY + self.c_r * np.array([math.cos(self.c_th), math.sin(self.c_th)])
            arrived = self._move_polar(xy, p.carry_z, self.c_yaw, 0.1, 0.5, 0.16)
            self._solve()
            if arrived or self.st > 40:
                self.grip_gap = float(q_meas[5] - self.grip_cmd)
                if self.grip_gap > p.grasp_gap_min:
                    self._goto("TRANSPORT")
                else:
                    self._fail("missed_grasp")

        elif s == "TRANSPORT":
            goal = BIN_CENTER
            rel = goal - PAN_AXIS_XY
            g_th = math.atan2(rel[1], rel[0])
            z = p.carry_z if abs(wrap(g_th - self.c_th)) > 0.25 else p.drop_z
            arrived = self._move_polar(goal, z, self.c_th, 0.18, 1.5, 0.12)
            self._solve()
            if float(q_meas[5] - self.grip_cmd) < 0.5 * p.grasp_gap_min:
                self._fail("dropped")
            elif arrived and np.linalg.norm(tcp[:2] - goal) < 0.02:
                self._goto("RELEASE")

        elif s == "RELEASE":
            self._grip_towards(self.open_angle + 0.15, 4.0)
            if self.st >= 12:
                self._goto("RETURN")

        elif s == "RETURN":
            if self.st <= 8:      # straight up out of the bin first
                xy = PAN_AXIS_XY + self.c_r * np.array([math.cos(self.c_th), math.sin(self.c_th)])
                self._move_polar(xy, p.carry_z + 0.02, self.c_yaw, 0.1, 0.5, 0.16)
                self._solve()
            elif self._joint_towards(READY_Q[:5]):
                self._goto("DONE")

        elif s == "DONE":
            self.done = True

        elif s == "FAILED":          # open, lift clear, go to READY
            self._grip_towards(self.open_angle, 4.0)
            if self.st <= 10:
                self._sync_cmd()
                xy = PAN_AXIS_XY + self.c_r * np.array([math.cos(self.c_th), math.sin(self.c_th)])
                self._move_polar(xy, max(self.c_z, p.hover_z), self.c_yaw, 0.1, 0.5, 0.16)
                self._solve()
            elif self._joint_towards(READY_Q[:5]) or self.st > p.timeouts["FAILED"]:
                self.done = True

        return self.command()
