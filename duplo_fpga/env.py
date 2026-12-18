"""MuJoCo scene: SO-101, one 2x2 Duplo brick (red or blue), one fixed bin, one fixed top camera.

Built the same way as ../duplo_vla/duplo_env.py (Menagerie so101.xml + a tool-centre-point site
+ table, light, bin, brick), but with a single brick, a static bin and no camera jitter.

Ground truth (brick pose, masks) is exposed for dataset labels, the oracle controller and the
evaluation metrics only. The CNN-driven controller never calls those methods.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np

from camera import PinholeCamera
from common import (
    BIN_CENTER, BIN_INNER, BIN_WALL_H, BIN_WALL_T, BRICK_H, BRICK_HALF, BRICK_HALF_DIAG, CAM_FOVY, CAM_POS,
    CAM_XYAXES, COLOR_NAMES, COLORS, HERE, IMG_H, IMG_W, JOINT_NAMES, PARK_Q, PHYSICS_DT, PITCH, READY_Q,
    STUD_H, STUD_R, SUBSTEPS, WORKSPACES, wrap90,
)

PARK_XY = (3.0, 3.0)     # where the brick waits in an empty scene

# Lighting: "train" is the modest variation used for the dataset; "shifted" is the separate
# evaluation subset (outside the training range on purpose); "fixed" is nominal.
LIGHTING = {
    "fixed": None,
    "train": dict(pos=(0.15, 0.15, 0.10), diffuse=[(0.85, 1.15)], head=(0.90, 1.10)),
    "shifted": dict(pos=(0.40, 0.40, 0.25), diffuse=[(0.45, 0.70), (1.30, 1.60)], head=(0.60, 1.40)),
}


def find_so101_dir() -> Path:
    env = os.environ.get("SO101_MODEL_DIR")
    cands = [Path(env)] if env else []
    cands += [HERE.parent / "mujoco_menagerie" / "robotstudio_so101", HERE / "robotstudio_so101"]
    for c in cands:
        if (c / "so101.xml").exists():
            return c
    raise FileNotFoundError("so101.xml not found; looked in " + ", ".join(map(str, cands)))


def _piece_xml() -> str:
    h, hz = BRICK_HALF, BRICK_H / 2
    g = [f'<geom name="duplo_body" class="piece" type="box" size="{h:.5f} {h:.5f} {hz:.5f}"/>']
    for k, (i, j) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        g.append(
            f'<geom name="duplo_stud{k}" class="stud" type="cylinder" size="{STUD_R} {STUD_H / 2:.5f}" '
            f'pos="{i * PITCH / 2:.5f} {j * PITCH / 2:.5f} {hz + STUD_H / 2:.5f}"/>'
        )
    return f'<body name="duplo" pos="{PARK_XY[0]} {PARK_XY[1]} {hz}"><freejoint name="duplo_free"/>' + "".join(g) + "</body>"


def build_scene_xml() -> str:
    so101_dir = find_so101_dir()
    xml = (so101_dir / "so101.xml").read_text()
    assert 'meshdir="assets"' in xml, "unexpected so101.xml layout"
    xml = xml.replace('meshdir="assets"', f'meshdir="{(so101_dir / "assets").as_posix()}"')
    marker = '<site group="3" name="gripperframe"'
    assert marker in xml
    xml = xml.replace(marker, '<site group="3" name="tcp" pos="0.008 0 -0.092" size="0.002"/>\n                ' + marker, 1)

    ix, iy = BIN_INNER / 2
    t, h = BIN_WALL_T / 2, BIN_WALL_H / 2
    bin_xml = f"""
    <body name="bin" pos="{BIN_CENTER[0]} {BIN_CENTER[1]} 0">
      <geom name="bin_floor" class="bin" type="box" size="{ix + 2 * t} {iy + 2 * t} 0.0015" pos="0 0 0.0015" rgba="0.30 0.31 0.34 1"/>
      <geom name="bin_wall_xp" class="bin" type="box" size="{t} {iy + 2 * t} {h}" pos="{ix + t} 0 {h}"/>
      <geom name="bin_wall_xn" class="bin" type="box" size="{t} {iy + 2 * t} {h}" pos="{-ix - t} 0 {h}"/>
      <geom name="bin_wall_yp" class="bin" type="box" size="{ix} {t} {h}" pos="0 {iy + t} {h}"/>
      <geom name="bin_wall_yn" class="bin" type="box" size="{ix} {t} {h}" pos="0 {-iy - t} {h}"/>
    </body>"""
    cam_xy = " ".join(f"{v:g}" for v in CAM_XYAXES)
    extra = f"""
  <option timestep="{PHYSICS_DT}"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.78 0.82" rgb2="0.45 0.47 0.50" width="256" height="1536"/>
    <texture type="2d" name="table_tex" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" mark="random" markrgb="0.93 0.93 0.93" random="0.02" width="512" height="512"/>
    <material name="table_mat" texture="table_tex" texuniform="true" texrepeat="3 3" reflectance="0.02" rgba="0.62 0.60 0.56 1"/>
  </asset>
  <default>
    <default class="piece">
      <geom density="450" friction="0.6 0.005 0.0001" condim="4" solref="0.005 1" contype="1" conaffinity="1"/>
    </default>
    <default class="stud">
      <geom contype="0" conaffinity="0" mass="0"/>
    </default>
    <default class="bin">
      <geom contype="1" conaffinity="1" rgba="0.20 0.21 0.24 1" friction="0.6 0.005 0.0001"/>
    </default>
  </default>
  <worldbody>
    <light name="key" pos="0.2 -0.3 1.2" dir="0 0.2 -1" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1" castshadow="true"/>
    <geom name="table" type="plane" size="0 0 0.05" material="table_mat" friction="0.7 0.005 0.0001"/>
    <camera name="top" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" xyaxes="{cam_xy}" fovy="{CAM_FOVY}"/>
    {bin_xml}
    {_piece_xml()}
  </worldbody>
"""
    assert xml.rstrip().endswith("</mujoco>")
    return xml.rstrip()[: -len("</mujoco>")] + extra + "</mujoco>\n"


class DuploEnv:
    def __init__(self, workspace: str = "full", render: bool = True, width: int = IMG_W, height: int = IMG_H):
        self.model = mujoco.MjModel.from_xml_string(build_scene_xml())
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.ws = WORKSPACES[workspace]
        n2i = lambda t, n: mujoco.mj_name2id(m, t, n)  # noqa: E731
        self.jnt_qadr = np.array([m.jnt_qposadr[n2i(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES])
        self.act_ids = np.array([n2i(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        self.ctrl_range = m.actuator_ctrlrange[self.act_ids].copy()
        self.tcp_site = n2i(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.cam_id = n2i(mujoco.mjtObj.mjOBJ_CAMERA, "top")
        self.light_id = n2i(mujoco.mjtObj.mjOBJ_LIGHT, "key")
        self.table_geom = n2i(mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.piece_body = n2i(mujoco.mjtObj.mjOBJ_BODY, "duplo")
        self.piece_qadr = int(m.jnt_qposadr[m.body_jntadr[self.piece_body]])
        self.piece_dadr = int(m.body_dofadr[self.piece_body])
        self.piece_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == self.piece_body])
        base = n2i(mujoco.mjtObj.mjOBJ_BODY, "base")
        bin_body = n2i(mujoco.mjtObj.mjOBJ_BODY, "bin")
        self.arm_geoms = np.array([g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == base])
        # geoms that count as an arm collision when they touch the table / bin (the base sits on the table)
        self._arm_moving = {int(g) for g in self.arm_geoms if m.geom_bodyid[g] != base}
        self._bin_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == bin_body}
        self._nom = dict(
            light_pos=m.light_pos[self.light_id].copy(),
            light_diffuse=m.light_diffuse[self.light_id].copy(),
            headlight=m.vis.headlight.diffuse.copy(),
        )
        mujoco.mj_forward(m, self.data)
        self.camera = PinholeCamera.from_mujoco(m, self.data, self.cam_id, width, height)

        self.renderer = self.seg_renderer = None
        if render:
            self.renderer = mujoco.Renderer(m, height, width)
            self.seg_renderer = mujoco.Renderer(m, height, width)
            self.seg_renderer.enable_segmentation_rendering()
        self._opt_noarm = mujoco.MjvOption()
        self._opt_noarm.geomgroup[1] = 0          # arm visual meshes are in groups 1 and 2
        self._opt_noarm.geomgroup[2] = 0
        self.color = "red"
        self.present = True
        self.lighting = "fixed"
        self.t = 0

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int, color: str | None = None, empty: bool = False, lighting: str = "train",
              arm: str = "park", xy=None, yaw: float | None = None, arm_q=None) -> dict:
        rng = np.random.default_rng(seed)
        self.rng = rng
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.color = str(color) if color is not None else str(rng.choice(COLOR_NAMES))
        m.geom_rgba[self.piece_geoms, :3] = COLORS[self.color]
        self.present = not empty
        if xy is None:
            for _ in range(1000):
                xy = self.ws.sample(rng)
                if not self.near_bin(xy, BRICK_HALF_DIAG + 0.030):
                    break
        if yaw is None:
            yaw = float(rng.uniform(-math.pi, math.pi))
        hz = BRICK_H / 2
        if empty:
            d.qpos[self.piece_qadr : self.piece_qadr + 7] = [PARK_XY[0], PARK_XY[1], hz, 1, 0, 0, 0]
        else:
            d.qpos[self.piece_qadr : self.piece_qadr + 7] = [xy[0], xy[1], hz + 0.0005, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self._apply_lighting(lighting, rng)
        q0 = np.asarray(arm_q if arm_q is not None else (PARK_Q if arm == "park" else READY_Q), dtype=float)
        d.qpos[self.jnt_qadr] = q0
        d.ctrl[self.act_ids] = q0
        mujoco.mj_forward(m, d)
        for _ in range(60):          # let the brick settle
            mujoco.mj_step(m, d)
        self.t = 0
        return self.ground_truth()

    def _apply_lighting(self, mode: str, rng) -> None:
        m = self.model
        m.light_pos[self.light_id] = self._nom["light_pos"]
        m.light_diffuse[self.light_id] = self._nom["light_diffuse"]
        m.vis.headlight.diffuse[:] = self._nom["headlight"]
        self.lighting = mode
        p = LIGHTING[mode]
        if p is None:
            return
        m.light_pos[self.light_id] = self._nom["light_pos"] + rng.uniform(-1, 1, size=3) * np.array(p["pos"])
        lo, hi = p["diffuse"][int(rng.integers(len(p["diffuse"])))]
        m.light_diffuse[self.light_id] = self._nom["light_diffuse"] * rng.uniform(lo, hi)
        m.vis.headlight.diffuse[:] = self._nom["headlight"] * rng.uniform(*p["head"])

    def near_bin(self, xy, margin: float) -> bool:
        half = BIN_INNER / 2 + BIN_WALL_T + margin
        return bool(np.all(np.abs(np.asarray(xy) - BIN_CENTER) < half))

    # ------------------------------------------------------------------ control
    def step(self, q_target: np.ndarray) -> tuple[int, int]:
        """One 30 Hz control step. Returns (arm-table, arm-bin) contact counts over the substeps."""
        q = np.clip(np.asarray(q_target, dtype=float), self.ctrl_range[:, 0], self.ctrl_range[:, 1])
        self.data.ctrl[self.act_ids] = q
        tab = binc = 0
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            a, b = self._arm_contacts()
            tab += a
            binc += b
        self.t += 1
        return tab, binc

    def hold(self, steps: int) -> None:
        for _ in range(steps):
            self.step(self.data.ctrl[self.act_ids].copy())

    def _arm_contacts(self) -> tuple[int, int]:
        d = self.data
        tab = binc = 0
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            a1, a2 = g1 in self._arm_moving, g2 in self._arm_moving
            if a1 == a2:
                continue
            other = g2 if a1 else g1
            if other == self.table_geom:
                tab += 1
            elif other in self._bin_geoms:
                binc += 1
        return tab, binc

    def qpos(self) -> np.ndarray:
        """Joint readings (rad), the only robot state the controller gets."""
        return self.data.qpos[self.jnt_qadr].copy()

    # ------------------------------------------------------------------ rendering
    # The top-camera renderer is never used for any other view: rendering a free camera with the
    # same mujoco.Renderer changed later top-camera images (measured: mean 168 -> 130). Other
    # views get their own renderer (render_view).
    def render_rgb(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.cam_id)
        return self.renderer.render().copy()

    def render_view(self, cam: mujoco.MjvCamera, height: int = IMG_H, width: int = IMG_W) -> np.ndarray:
        if getattr(self, "_view_renderer", None) is None:
            self._view_renderer = mujoco.Renderer(self.model, height, width)
        self._view_renderer.update_scene(self.data, camera=cam)
        return self._view_renderer.render().copy()

    def _seg(self, option=None) -> np.ndarray:
        if option is None:
            self.seg_renderer.update_scene(self.data, camera=self.cam_id)
        else:
            self.seg_renderer.update_scene(self.data, camera=self.cam_id, scene_option=option)
        s = self.seg_renderer.render()
        ids = s[..., 0].copy()
        ids[s[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
        return ids

    def masks(self) -> dict:
        """Ground-truth pixel masks: visible brick, brick with the arm hidden, arm."""
        seg = self._seg()
        seg_noarm = self._seg(self._opt_noarm)
        return dict(
            visible=np.isin(seg, self.piece_geoms),
            full=np.isin(seg_noarm, self.piece_geoms),
            arm=np.isin(seg, self.arm_geoms),
        )

    # ------------------------------------------------------------------ ground truth (labels / metrics only)
    def ground_truth(self) -> dict:
        d = self.data
        pos = d.xpos[self.piece_body]
        R = d.xmat[self.piece_body].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        return dict(
            present=self.present, color=self.color, x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
            yaw=yaw, yaw90=float(wrap90(yaw)), tilt=float(math.degrees(math.acos(min(1.0, abs(R[2, 2]))))),
            lighting=self.lighting,
        )

    def piece_pos(self) -> np.ndarray:
        return self.data.xpos[self.piece_body].copy()

    def piece_speed(self) -> float:
        return float(np.linalg.norm(self.data.qvel[self.piece_dadr : self.piece_dadr + 3]))

    def in_bin(self) -> bool:
        p = self.piece_pos()
        inside = np.all(np.abs(p[:2] - BIN_CENTER) < BIN_INNER / 2 + 0.002)
        return bool(inside and p[2] < BIN_WALL_H + 0.01)

    def gripper_open(self) -> bool:
        return bool(self.data.qpos[self.jnt_qadr[5]] > 0.35)

    def success(self) -> bool:
        return bool(self.present and self.in_bin() and self.piece_speed() < 0.05 and self.gripper_open())

    def close(self):
        for r in (self.renderer, self.seg_renderer):
            if r is not None:
                r.close()
        self.renderer = self.seg_renderer = None
