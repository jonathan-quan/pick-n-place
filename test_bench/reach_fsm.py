"""Extended-reach pick-and-place controller for the simulated SO-101 (laptop side).

duplo_fpga's PickPlaceFSM grips with the fingers straight down, which reaches about 285 mm from the
shoulder axis, and it only accepts targets inside the trained blue band. This subclass keeps every
state, speed, grasp check and safety retreat of that controller and changes only the grip planning:

* Grip candidates, smallest tilt first: fingers straight down (0 deg), then tilted outward in the
  arm's own vertical plane by 10, 20, 30 and 32 deg. That pitch is the one orientation freedom a
  5-joint arm can choose. A tilted grip closes the jaws across the pair of brick faces nearest to
  sideways (tangential), so the jaw axis stays as close to horizontal as the brick's angle allows.
* A candidate is used only if IK (several starting poses) reaches its grasp pose, a hover pose
  above it and a lift height (< 2 mm, < 0.05 rad error) and the open gripper at the grasp pose does
  not touch the table or the bin. The first candidate that passes is used.
* The tilt ramps in with the distance from the shoulder on the way out, is held during the pick
  (align, descend, close, lift) and ramps out on the way back, so the wrist turns gradually. While
  carrying, the jaws keep their angle to the arm, so a tilted brick is not twisted in the jaws.
* Below 150 mm, try four wrist rolls vertically before considering shallow tilts.
* Jaw angle: the 2x2 brick can be gripped across either pair of faces, from either side, so four
  jaw angles are tried (the preferred one first). Near the base the preferred, jaws-radial grip
  makes the gripper hit the arm's own shoulder link, and rolling the wrist the wrong way makes the
  camera mount hit the upper arm; one of the other jaw angles avoids both (found with the arm lab:
  a hand-driven grip at 99 mm with the wrist rolled to -110 deg).
* Every candidate is dry-run before it is accepted: the controller's own motion from the start
  pose to the grasp (READY, APPROACH, ALIGN, DESCEND), with perfect tracking, checked at each step
  for the arm hitting itself or the table / bin (> 1 mm overlap). The original controller checks
  only the final grasp pose against the table and bin.
* Grasp geometry and joint limits determine outer reach. A private servo rollout checks edge
  candidates for contact and grip loss using only the supplied brick estimate. (Until 2026-12-15 there was also a 110 mm "too close to the
  base" rule; it covered up the self-collision above and is gone.) Refusal reasons: too_far,
  unreachable (no pose), grasp_collision or path_collision (geometry), or a motion timeout.

Like the original, it receives only the joint readings and one estimate {x, y, yaw}.
duplo_fpga/fsm.py is imported, not modified.
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import mujoco
import numpy as np

from common import BRICK_H, JOINT_NAMES, PAN_AXIS_XY, READY_Q, SUBSTEPS, wrap
from fsm import FIXED_PAD_OFFSET, FSMParams, PickPlaceFSM, lean_for
from ik import grasp_rotation

TILTS_DEG = (0.0, 10.0, 20.0, 30.0, 32.0)
GRASP_Z = (0.016, 0.019)          # tcp height at the grasp (the original uses 16 mm)
HOVER_Z = (0.075, 0.060, 0.050)   # first reachable one is used (the original uses 75 mm)
LIFT_Z = (0.088, 0.075, 0.060)    # first reachable one is used (the original carries at 88 mm)
R_MIN, R_MAX = 0.0, 0.40          # distance from the shoulder pan axis (no inner rule: plans decide)
OVERLAP = 0.001                   # contact distance below -1 mm counts as a collision in the dry run
_KEEP = ("m", "ik", "_scratch", "ws", "_arm", "_world", "_robot", "qadr", "limits", "p0")
RAMP_START = 0.25                 # the tilt ramps in beyond this distance
TILT_MIN_R = 0.15                 # tilted grips only from here out (closer, they missed in simulation)


class ReachFSM(PickPlaceFSM):
    def __init__(self, model, params: FSMParams | None = None, tilts=None):
        super().__init__(model, params or FSMParams())
        self.tilts = tuple(tilts) if tilts is not None else TILTS_DEG
        self.tilt = 0.0
        self.r_grasp = 0.0
        self.rel_jaw = 0.0
        self.grasp_plan = None
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self._robot = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == base}

    # ------------------------------------------------------------------ collision dry run
    def _config_collides(self, q5, grip) -> bool:
        """Arm against itself (any two robot bodies MuJoCo checks) or against the table / bin."""
        d = self._scratch
        d.qpos[:] = self.m.qpos0
        d.qpos[self.qadr[:5]] = q5
        d.qpos[self.qadr[5]] = grip
        mujoco.mj_forward(self.m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -OVERLAP:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._robot and g2 in self._robot:
                return True
            if (g1 in self._arm and g2 in self._world) or (g2 in self._arm and g1 in self._world):
                return True
        return False

    def _dry_run(self, q_meas, max_steps=400):
        """Run this plan's motion up to the grasp with perfect tracking; return the state where the
        arm would collide, or None. The controller's state is restored afterwards."""
        snap = {k: copy.deepcopy(v) for k, v in self.__dict__.items() if k not in _KEEP}
        hit = "path_timeout"
        try:
            q = np.asarray(q_meas, dtype=float).copy()
            for _ in range(max_steps):
                cmd = self.act(q)
                q = cmd.copy()
                if self._config_collides(cmd[:5], cmd[5]):
                    hit = "path_collision"
                    break
                if self.state == "CLOSE":
                    hit = "descend_timeout" if "descend_timeout" in self.flags else None
                    break
                if self.done or self.state == "FAILED":
                    hit = self.reason or "path_timeout"
                    break
        finally:
            self.__dict__.update(snap)
        return hit

    def _predict_lift(self, q_meas):
        """Test servo tracking in private MjData with a nominal brick at the supplied estimate."""
        d = mujoco.MjData(self.m)
        d.qpos[self.qadr] = q_meas
        acts = [self.m.actuator(name).id for name in JOINT_NAMES]
        d.ctrl[acts] = q_meas
        j = int(self.m.joint("duplo_free").qposadr[0])
        yaw = self.est["yaw"]
        d.qpos[j:j+7] = [*self.c_xy, BRICK_H/2, math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        mujoco.mj_forward(self.m, d)
        snap = {k: copy.deepcopy(v) for k,v in self.__dict__.items() if k not in _KEEP}
        try:
            hold = 0
            for _ in range(450):
                if self.state == "TRANSPORT":
                    hold += 1
                else:
                    d.ctrl[acts] = self.act(d.qpos[self.qadr])
                for _ in range(SUBSTEPS):
                    mujoco.mj_step(self.m, d)
                    for c in d.contact:
                        a,b = int(c.geom1),int(c.geom2)
                        if (a in self._arm and b in self._world) or (b in self._arm and a in self._world):
                            return "predicted_arm_contact"
                        if a in self._robot and b in self._robot and c.dist < -OVERLAP:
                            return "predicted_self_collision"
                if self.state == "FAILED":
                    return self.reason
                if hold == 30:
                    return None if d.qpos[j+2] > BRICK_H/2 + .025 else "predicted_slip"
            return "path_timeout"
        finally:
            self.__dict__.update(snap)

    # ------------------------------------------------------------------ grip choice
    def _jaw_for(self, c: np.ndarray, yaw: float, tilt: float) -> float:
        if tilt == 0:
            return self._choose_jaw_yaw(c, yaw)           # original: jaw axis nearest radial
        th = math.atan2(c[1] - PAN_AXIS_XY[1], c[0] - PAN_AXIS_XY[0])
        tang = th + math.pi / 2
        best = None
        for a in (yaw, yaw + math.pi / 2):                # either pair of brick faces
            rel = wrap(a - tang)
            if rel > math.pi / 2:
                rel -= math.pi
            elif rel < -math.pi / 2:
                rel += math.pi
            if best is None or abs(rel) < abs(best):
                best = rel
        return tang + best

    def _jaw_options(self, c: np.ndarray, yaw: float, tilt: float):
        """The preferred jaw angle first, then the other three ways to grip a 2x2 brick."""
        a = self._jaw_for(c, yaw, tilt)
        return [wrap(a + k) for k in (0.0, math.pi / 2, -math.pi / 2, math.pi)]

    def _grasp_xy(self):
        if not getattr(self, "side_grip", False):
            return super()._grasp_xy()
        # With horizontal jaws, a rotated square spans the sum of its projected sides.
        delta = self.jaw_yaw - float(self.est["yaw"])
        half_width = 0.5 * self.width * (abs(math.cos(delta)) + abs(math.sin(delta)))
        ax = np.array([math.cos(self.jaw_yaw), math.sin(self.jaw_yaw)])
        radial = (self.c_xy - PAN_AXIS_XY) / self.r_grasp
        # At pitch the pad tips project outward from the TCP.
        return self.c_xy - ax * (half_width + self.p.fixed_clear - FIXED_PAD_OFFSET) - radial * (0.008 * math.sin(self.tilt))

    def _lean(self, r: float, z: float, full: bool = False) -> float:
        base = lean_for(r, z)
        if self.tilt < 0:
            # Blend from the normal approach attitude above the near-base hover.
            weight = float(np.clip((0.12 - z) / 0.055, 0, 1))
            return base * (1 - weight) + self.tilt * weight
        if self.tilt == 0:
            return base
        if full:
            return max(base, self.tilt)
        span = max(self.r_grasp - RAMP_START, 1e-3)
        return max(base, self.tilt * float(np.clip((r - RAMP_START) / span, 0.0, 1.0)))

    def _reach(self, seeds, xy, z, lean):
        R = grasp_rotation(xy, self.jaw_yaw, lean)
        for seed in seeds:
            q, pe, re = self.ik.solve(seed, np.array([xy[0], xy[1], z]), R, iters=200)
            if pe <= 0.002 and re <= 0.05:
                return True, q
        return False, None

    def start(self, q_meas: np.ndarray, est: dict | None) -> bool:
        self.t = 0
        self.est = est
        self.q_cmd = np.asarray(q_meas[:5], dtype=float).copy()
        self.grip_cmd = float(q_meas[5])
        self.flags = []
        self.grip_gap = float("nan")
        self.grasp_plan = None
        self.hover_joints = None
        if est is None or not est.get("present", True):
            return self._fail("no_object", planning=True)
        self.c_xy = np.array([est["x"], est["y"]], dtype=float)
        r = float(np.hypot(*(self.c_xy - PAN_AXIS_XY)))
        if r < R_MIN:
            return self._fail("too_close_to_base", planning=True)
        base_p = self.p
        self.p0 = base_p
        last_failure = "unreachable"
        th = math.atan2(self.c_xy[1] - PAN_AXIS_XY[1], self.c_xy[0] - PAN_AXIS_XY[0])
        seeds = (READY_Q[:5], np.array([th, 0.3, -0.3, 0.6, 0.0]), np.array([th, 0.9, -0.9, 0.3, 0.0]),
                 np.array([th, 1.3, -1.2, 0.0, 0.0]))
        # Farther out, preserve the tangential jaw axis through the tilt search.
        # Near the base, first try all wrist rolls with the fingers vertical.
        if r >= TILT_MIN_R:
            candidates = [(tilt, jaw) for jaw in range(4) for tilt in self.tilts]
            if r > 0.30:
                # A horizontal closing axis keeps the lower pad clear of the table.
                extra = [(tilt, jaw) for jaw in (4, 5) for tilt in (28, 34, 39, 45, 52, 60)]
                candidates = candidates[:len(self.tilts)] + extra + candidates[len(self.tilts):]
        else:
            candidates = ((tilt, jaw) for tilt in (0.0, 2.0, 5.0, 10.0, -12.0, -24.0, -36.0) for jaw in range(4))
        for tilt_deg, jaw_i in candidates:
            self.tilt, self.r_grasp = math.radians(tilt_deg), r
            self.side_grip = jaw_i >= 4
            if self.side_grip:
                self.jaw_yaw = wrap(th + (math.pi / 2 if jaw_i == 4 else -math.pi / 2))
            else:
                self.jaw_yaw = self._jaw_options(self.c_xy, float(est["yaw"]), self.tilt)[jaw_i]
            gxy = self._grasp_xy()
            for gz in ((0.017, 0.014, 0.021) if self.side_grip else GRASP_Z):
                ok, qg = self._reach(seeds, gxy, gz, self._lean(r, gz, True))
                if not ok:
                    continue
                if self._pose_collides(qg):
                    if last_failure == "unreachable":
                        last_failure = "grasp_collision"
                    continue
                hz = next((h for h in HOVER_Z if self._reach((qg,) + seeds, gxy, h, self._lean(r, h, True))[0]), None)
                lz = next((z for z in LIFT_Z if self._reach((qg,) + seeds, gxy, z, self._lean(r, z, True))[0]), None)
                if hz is None or lz is None:
                    continue
                self.p = replace(base_p, grasp_z=gz, hover_z=hz, carry_z=lz)
                self.rel_jaw = wrap(self.jaw_yaw - th)
                self.flags = []
                self._goto("READY")
                hit = self._dry_run(q_meas)
                if hit is None and (r > 0.285 or r < 0.110):
                    hit = self._predict_lift(q_meas)
                if hit is not None and r < 0.110:
                    # Try the hover IK branch directly when the polar approach cuts across the base.
                    _, self.hover_joints = self._reach((qg,) + seeds, gxy, hz, self._lean(r,hz,True))
                    hit = self._dry_run(q_meas)
                    if hit is None:
                        hit = self._predict_lift(q_meas)
                if hit is not None:
                    self.hover_joints = None
                    last_failure = hit
                    continue
                if np.any(qg <= self.ik.lo + 1e-6) or np.any(qg >= self.ik.hi - 1e-6):
                    self.flags.append("at_joint_limit")
                if tilt_deg:
                    self.flags.append(f"tilt_{tilt_deg:.0f}")
                if jaw_i:
                    self.flags.append(f"jaw_option_{jaw_i}")
                self.grasp_plan = dict(tilt_deg=tilt_deg, r_mm=1000 * r, grasp_z=gz, hover_z=hz, lift_z=lz,
                                       jaw_yaw_deg=math.degrees(self.jaw_yaw), jaw_option=jaw_i)
                self.plan = dict(grasp_xy=gxy.tolist(), jaw_yaw=self.jaw_yaw, q_grasp=qg.tolist())
                return True
        self.p, self.tilt = base_p, 0.0
        self.state, self.done = "IDLE", False
        return self._fail(last_failure, planning=True)

    # ------------------------------------------------------------------ motion
    def act(self, q_meas):
        if self.state == "APPROACH" and self.hover_joints is not None:
            self.st += 1
            self.t += 1
            self._grip_towards(self.open_angle, 4.0)
            reached = self._joint_towards(self.hover_joints, rate=1.35)
            if reached and np.max(np.abs(q_meas[:5] - self.hover_joints)) < 0.035:
                self._sync_cmd()
                self._goto("ALIGN")
            elif self.st >= self.p.timeouts["APPROACH"]:
                self._fail("timeout_APPROACH")
            return self.command()
        return super().act(q_meas)

    def _solve(self):
        xy = PAN_AXIS_XY + self.c_r * np.array([math.cos(self.c_th), math.sin(self.c_th)])
        full = self.state in ("ALIGN", "DESCEND", "CLOSE", "LIFT")
        R = grasp_rotation(xy, self.c_yaw, self._lean(self.c_r, self.c_z, full))
        q, _, _ = self.ik.solve(self.q_cmd, np.array([xy[0], xy[1], self.c_z]), R, iters=25)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.12, 0.12)

    def _move_polar(self, goal_xy, goal_z, goal_yaw, v_lin, v_ang, v_z) -> bool:
        if self.state == "TRANSPORT" and self.tilt > 0:
            goal_yaw = goal_yaw + self.rel_jaw              # keep the jaws' angle to the arm while carrying
        return super()._move_polar(goal_xy, goal_z, goal_yaw, v_lin, v_ang, v_z)
