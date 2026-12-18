"""SO-101 arm lab: you drive the simulated arm yourself (simulation only).

Two windows open:
* a MuJoCo 3D window with the SO-101, the table, the bin and one Duplo brick, and
* a control panel with one slider per joint (degrees, the simulator's own joint limits), the
  gripper, a "move the gripper tip" pad, brick placement and a live readout.

No pick-and-place controller and no distance rule is involved. The sliders set the targets of
the simulated position servos directly (rate-limited so a big slider jump does not fling the arm),
and the physics decides whether the brick is held. The brick starts in the patch the
extended-reach controller refuses (under 110 mm from the shoulder axis).

The tip pad is only a helper: it moves the gripper tip 5 mm at a time (or tilts the fingers 5 deg)
by solving the arm's IK from the current slider pose, then moves the sliders there.

Recordings of your motion (servo targets at 30 Hz plus the full start state) go to
selftest_out/arm_lab/, so a grip you demonstrate can be replayed exactly and turned into a
controller motion. "Save this pose" appends the current pose to selftest_out/arm_lab/poses.json.

    python arm_lab.py                  # the two windows
    python arm_lab.py --x 134 --y 8    # brick somewhere else (mm, world frame)
    python arm_lab.py --selftest       # headless check: placement, readout, tip pad, record + replay

Simulation only: no FPGA, no UART, no camera, no physical arm.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "duplo_fpga"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SIM), str(HERE)]

import mujoco                                   # noqa: E402
import numpy as np                              # noqa: E402
from common import BRICK_H, DT, JOINT_NAMES, PAN_AXIS_XY, READY_Q, SUBSTEPS   # noqa: E402
from env import DuploEnv                        # noqa: E402
from fsm import FSMParams                       # noqa: E402
from ik import PoseIK                           # noqa: E402
from reach_fsm import R_MIN, ReachFSM           # noqa: E402

OUT = HERE / "selftest_out" / "arm_lab"
# Spots from the reach sweep that ReachFSM refuses as too close to the base (mm, world frame):
# straight ahead first, then around the base. Closer spots sit on the base itself.
NEAR_BASE_MM = [(134, 8), (134, 38), (134, -22), (134, -52), (104, 68), (104, 38), (104, 8), (104, -22),
                (104, -52), (104, -82), (74, 98), (74, 68), (74, -52), (74, -82), (44, 98)]
LABELS = {"shoulder_pan": "Shoulder pan (turn)", "shoulder_lift": "Shoulder lift", "elbow_flex": "Elbow",
          "wrist_flex": "Wrist pitch", "wrist_roll": "Wrist roll", "gripper": "Gripper (closed <-> open)"}
MAX_RATE = 0.06          # rad per 30 Hz step the servo targets may move (about 100 deg/s)
GRIP_OPEN, GRIP_CLOSED = 1.0, -0.15


class Lab:
    """Simulation, servo targets, readout, recording and replay. No GUI."""

    def __init__(self):
        self.env = e = DuploEnv("full", render=False)
        self.m, self.d = e.model, e.data
        self.lo, self.hi = e.ctrl_range[:, 0].copy(), e.ctrl_range[:, 1].copy()
        dadr = np.array([self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES])
        self.ik = PoseIK(self.m, e.tcp_site, e.jnt_qadr, dadr, e.ctrl_range)
        self.piece = {int(g) for g in e.piece_geoms}
        self.arm = {int(g) for g in e.arm_geoms}
        self.target = READY_Q.copy()      # what the sliders ask for
        self.cmd = READY_Q.copy()         # what the servos get (rate-limited towards target)
        self.rate = MAX_RATE
        self.t = 0
        self.rest_z = BRICK_H / 2
        self.brick = None
        self.verdict = ""
        self.max_lift = 0.0
        self.rec = None
        self.rec_start = None
        self.replay = None
        self.last_file = None

    # ------------------------------------------------------------------ scene
    def place(self, x_mm: float, y_mm: float, yaw_deg: float = 0.0, color: str = "red", arm_q=None) -> dict:
        x, y = x_mm / 1000.0, y_mm / 1000.0
        q0 = np.asarray(arm_q if arm_q is not None else READY_Q, dtype=float)
        gt = self.env.reset(seed=1, color=color, lighting="fixed", xy=(x, y), yaw=math.radians(yaw_deg), arm_q=q0)
        self.target, self.cmd = q0.copy(), q0.copy()
        self.t, self.max_lift, self.rest_z, self.replay = 0, 0.0, gt["z"], None
        flat = math.hypot(gt["x"] - x, gt["y"] - y) < 0.003 and gt["tilt"] < 5 and gt["z"] < BRICK_H / 2 + 0.003
        r = math.hypot(gt["x"] - PAN_AXIS_XY[0], gt["y"] - PAN_AXIS_XY[1])
        fsm = ReachFSM(self.m, FSMParams(workspace="full"))     # own IK data: does not touch the scene
        planned = fsm.start(self.env.qpos(), dict(x=gt["x"], y=gt["y"], yaw=gt["yaw"], present=True))
        if planned:
            self.verdict = f"would try it ({fsm.grasp_plan['tilt_deg']:.0f} deg tilt)"
        elif fsm.reason == "too_close_to_base":
            self.verdict = f"refuses: too close to the base (my rule: under {1000 * R_MIN:.0f} mm)"
        else:
            self.verdict = f"refuses: {fsm.reason.replace('_', ' ')}"
        self.brick = dict(x_mm=x_mm, y_mm=y_mm, yaw_deg=yaw_deg, color=color, r_mm=1000 * r, flat=flat,
                          settled_mm=[1000 * gt["x"], 1000 * gt["y"], 1000 * gt["z"]], verdict=self.verdict)
        return self.brick

    # ------------------------------------------------------------------ stepping
    def step(self) -> None:
        if self.replay is not None:
            if self.replay["i"] < len(self.replay["frames"]):
                self.target = np.array(self.replay["frames"][self.replay["i"]], dtype=float)
                self.replay["i"] += 1
                self.cmd = self.target.copy()     # recorded values are already the servo commands
            else:
                self.replay["done"] = True
        tgt = np.clip(self.target, self.lo, self.hi)
        if self.replay is None:
            self.cmd = self.cmd + (np.clip(tgt - self.cmd, -self.rate, self.rate) if self.rate else tgt - self.cmd)
        self.d.ctrl[self.env.act_ids] = self.cmd
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.m, self.d)
        self.t += 1
        if self.rec is not None:
            self.rec.append([float(v) for v in self.cmd])      # full precision: replay is exact

    def state(self) -> dict:
        d, e = self.d, self.env
        tcp = d.site_xpos[e.tcp_site].copy()
        R = d.site_xmat[e.tcp_site].reshape(3, 3)
        f = -R[:, 2]                                     # finger direction
        rel = tcp[:2] - PAN_AXIS_XY
        rn = float(np.hypot(*rel))
        out = float(np.dot(f[:2], rel / rn)) if rn > 1e-6 else 0.0
        brick = d.xpos[e.piece_body].copy()
        lift = float(brick[2] - self.rest_z)
        arm_brick = brick_table = arm_table = 0
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            p1, p2 = g1 in self.piece, g2 in self.piece
            if p1 != p2:
                other = g2 if p1 else g1
                if other in self.arm:
                    arm_brick += 1
                elif other == e.table_geom:
                    brick_table += 1
            else:
                a1, a2 = g1 in e._arm_moving, g2 in e._arm_moving
                if a1 != a2 and (g2 if a1 else g1) == e.table_geom:
                    arm_table += 1
        held = lift > 0.010 and arm_brick > 0 and brick_table == 0
        if held:
            self.max_lift = max(self.max_lift, lift)
        q = e.qpos()
        at_limit = [LABELS[n].split(" (")[0] for i, n in enumerate(JOINT_NAMES[:5])
                    if q[i] <= self.lo[i] + 0.01 or q[i] >= self.hi[i] - 0.01]
        return dict(tcp_mm=(1000 * tcp).tolist(), r_mm=1000 * rn, tilt_deg=math.degrees(math.acos(float(np.clip(-f[2], -1, 1)))),
                    lean="outward" if out > 0.02 else "inward" if out < -0.02 else "",
                    jaw_deg=math.degrees(float(q[5])), brick_mm=(1000 * brick).tolist(), lift_mm=1000 * lift,
                    brick_r_mm=1000 * float(np.hypot(*(brick[:2] - PAN_AXIS_XY))), arm_brick=arm_brick,
                    brick_table=brick_table, arm_table=arm_table, held=held, max_lift_mm=1000 * self.max_lift,
                    in_bin=e.in_bin(), success=e.success(), at_limit=at_limit, q_deg=np.degrees(q).round(2).tolist())

    # ------------------------------------------------------------------ tip pad (helper)
    def nudge(self, radial=0.0, tangential=0.0, up=0.0, tilt_deg=0.0):
        """Move the target pose's gripper tip by (radial, tangential, up) m and/or tilt the fingers
        outward by tilt_deg, keeping the rest of the orientation. Returns the IK position error (m)."""
        q5 = np.clip(self.target[:5], self.ik.lo, self.ik.hi)
        p, R = self.ik.fk(q5)
        rel = p[:2] - PAN_AXIS_XY
        u = rel / max(float(np.hypot(*rel)), 1e-6)
        u3, t3 = np.array([u[0], u[1], 0.0]), np.array([-u[1], u[0], 0.0])
        goal = p + radial * u3 + tangential * t3 + np.array([0.0, 0.0, up])
        if tilt_deg:
            best = None
            want = 1.0 if tilt_deg > 0 else -1.0          # > 0: finger tips outward, < 0: inward
            for sgn in (1.0, -1.0):
                Rt = _axis_rot(t3, sgn * math.radians(abs(tilt_deg))) @ R
                gain = want * (float(np.dot(-Rt[:2, 2], u)) - float(np.dot(-R[:2, 2], u)))
                if best is None or gain > best[0]:
                    best = (gain, Rt)
            R = best[1]
        q, pe, _ = self.ik.solve(q5, goal, R, iters=150)
        self.target[:5] = q
        return pe

    # ------------------------------------------------------------------ record / replay / save
    def start_recording(self):
        self.rec = []
        self.rec_start = dict(qpos=self.d.qpos.tolist(), qvel=self.d.qvel.tolist(), ctrl=self.d.ctrl.tolist(),
                              act=self.d.act.tolist(), qacc_warmstart=self.d.qacc_warmstart.tolist(), time=float(self.d.time),
                              cmd=self.cmd.tolist(), rest_z=self.rest_z, brick=self.brick)
        self.max_lift = 0.0

    def stop_recording(self, path=None) -> Path:
        s = self.state()
        OUT.mkdir(parents=True, exist_ok=True)
        path = Path(path) if path else OUT / f"demo_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(dict(
            what="SO-101 arm lab recording: servo targets (rad, joint order below) at 30 Hz, 10 physics steps each",
            joints=JOINT_NAMES, start=self.rec_start, frames=self.rec,
            summary=dict(frames=len(self.rec), seconds=round(len(self.rec) * DT, 2), max_lift_mm=round(s["max_lift_mm"], 1),
                         held_at_end=s["held"], in_bin_at_end=s["in_bin"], success_at_end=s["success"],
                         final_brick_mm=[round(v, 2) for v in s["brick_mm"]])), indent=1))
        self.rec, self.last_file = None, path
        return path

    def start_replay(self, path=None) -> bool:
        path = Path(path) if path else self.last_file
        if path is None or not path.exists():
            return False
        rec = json.loads(path.read_text())
        st = rec["start"]
        b = st["brick"] or {}
        self.env.reset(seed=1, color=b.get("color", "red"), lighting="fixed",
                       xy=(b.get("x_mm", 134) / 1000, b.get("y_mm", 8) / 1000), arm_q=READY_Q)
        for name in ("qpos", "qvel", "ctrl", "act", "qacc_warmstart"):
            getattr(self.d, name)[:] = st[name]
        self.d.time = st["time"]
        self.cmd = np.array(st["cmd"], dtype=float)
        self.target = self.cmd.copy()
        self.rest_z, self.brick, self.max_lift = st["rest_z"], st["brick"], 0.0
        self.replay = dict(frames=rec["frames"], i=0, done=False, path=path)
        return True

    def end_replay(self):
        self.replay = None
        self.target = self.cmd.copy()

    def save_pose(self) -> Path:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "poses.json"
        poses = json.loads(path.read_text()) if path.exists() else []
        s = self.state()
        poses.append(dict(saved=time.strftime("%Y-%m-%d %H:%M:%S"), joints=JOINT_NAMES, target_rad=self.target.round(5).tolist(),
                          measured_deg=s["q_deg"], tip_mm=[round(v, 1) for v in s["tcp_mm"]], tip_r_mm=round(s["r_mm"], 1),
                          tilt_deg=round(s["tilt_deg"], 1), lean=s["lean"], held=s["held"], lift_mm=round(s["lift_mm"], 1),
                          brick=self.brick))
        path.write_text(json.dumps(poses, indent=1))
        return path


def _axis_rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def readout(lab: Lab, s: dict) -> str:
    b = lab.brick or {}
    lines = [
        f"Gripper tip  x {s['tcp_mm'][0]:6.1f}  y {s['tcp_mm'][1]:6.1f}  z {s['tcp_mm'][2]:6.1f} mm",
        f"             {s['r_mm']:5.0f} mm from the shoulder axis",
        f"Fingers      {s['tilt_deg']:4.0f} deg from straight down {s['lean']}",
        f"Jaw          {s['jaw_deg']:4.0f} deg ({'open' if s['jaw_deg'] > 20 else 'closed'})",
        f"Brick        {s['brick_r_mm']:5.0f} mm from the shoulder, lifted {max(s['lift_mm'], 0):5.1f} mm",
        f"             touching the arm: {s['arm_brick']}   touching the table: {s['brick_table']}",
        f"HELD: {'YES' if s['held'] else 'no '}   best lift while held: {s['max_lift_mm']:5.1f} mm   in bin: {'YES' if s['in_bin'] else 'no'}",
        f"Arm touching table: {'YES (' + str(s['arm_table']) + ')' if s['arm_table'] else 'no'}"
        + (f"   at joint limit: {', '.join(s['at_limit'])}" if s["at_limit"] else ""),
        f"Brick spot: ({b.get('x_mm', 0):.0f}, {b.get('y_mm', 0):.0f}) mm   reach controller {lab.verdict}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------- GUI
def run_gui(lab: Lab, spot):
    import tkinter as tk
    import mujoco.viewer

    lab.place(*spot)
    root = tk.Tk()
    root.title("SO-101 arm lab - you drive the arm (simulation only)")
    BG, FG, ACC = "#11161c", "#e6edf3", "#7ee0a1"
    root.configure(bg=BG)
    viewer = mujoco.viewer.launch_passive(lab.m, lab.d, show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.lookat[:] = (0.10, 0.0, 0.04)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.55, 215.0, -28.0

    font, small, mono = ("Segoe UI", 10), ("Segoe UI", 9), ("Consolas", 10)
    pad = dict(padx=6, pady=2)

    def lbl(parent, text, **kw):
        return tk.Label(parent, text=text, bg=BG, fg=kw.pop("fg", FG), font=kw.pop("font", font), justify="left", anchor="w", **kw)

    def btn(parent, text, cmd):
        return tk.Button(parent, text=text, command=cmd, font=small, bg="#243040", fg=FG, activebackground="#33445a",
                         activeforeground=FG, relief="flat", padx=8, pady=2)

    lbl(root, "Move the sliders to drive each joint. No controller, no distance rule:\n"
              "the simulated servos follow the sliders and the physics decides if the brick is held.",
        fg=ACC).pack(fill="x", **pad)

    # brick
    fb = tk.LabelFrame(root, text=" Brick ", bg=BG, fg=FG, font=font)
    fb.pack(fill="x", **pad)
    brick_lbl = lbl(fb, "", font=small)
    brick_lbl.pack(fill="x", padx=6)
    row = tk.Frame(fb, bg=BG)
    row.pack(fill="x", padx=6, pady=3)
    ent = {}
    for name, val in (("x mm", spot[0]), ("y mm", spot[1]), ("angle deg", 0)):
        lbl(row, name, font=small).pack(side="left")
        e = tk.Entry(row, width=6, font=small)
        e.insert(0, str(val))
        e.pack(side="left", padx=(2, 8))
        ent[name] = e
    spot_i = [NEAR_BASE_MM.index(tuple(spot)) if tuple(spot) in NEAR_BASE_MM else -1]
    status = tk.StringVar(value="")

    def show_brick():
        b = lab.brick
        brick_lbl.configure(text=f"At ({b['x_mm']:.0f}, {b['y_mm']:.0f}) mm, {b['r_mm']:.0f} mm from the shoulder axis. "
                                 f"Reach controller {lab.verdict}."
                                 + ("" if b["flat"] else "\nThe brick did not sit flat there (the base is in the way)."))

    def do_place(x, y, yaw=0.0):
        if lab.rec is not None:
            status.set("Stop the recording first.")
            return
        with viewer.lock():
            lab.place(x, y, yaw)
        for k, v in (("x mm", x), ("y mm", y), ("angle deg", yaw)):
            ent[k].delete(0, "end")
            ent[k].insert(0, f"{v:g}")
        sync_sliders()
        show_brick()
        status.set("Brick placed, arm back at the ready pose.")

    def place_entry():
        try:
            do_place(float(ent["x mm"].get()), float(ent["y mm"].get()), float(ent["angle deg"].get()))
        except ValueError:
            status.set("x, y and angle must be numbers.")

    def next_spot():
        spot_i[0] = (spot_i[0] + 1) % len(NEAR_BASE_MM)
        do_place(*NEAR_BASE_MM[spot_i[0]])

    btn(row, "Place here", place_entry).pack(side="left", padx=2)
    btn(row, "Next near-base spot", next_spot).pack(side="left", padx=2)
    btn(row, "Reset", lambda: do_place(lab.brick["x_mm"], lab.brick["y_mm"], lab.brick["yaw_deg"])).pack(side="left", padx=2)

    # joints
    fj = tk.LabelFrame(root, text=" Joints (degrees) ", bg=BG, fg=FG, font=font)
    fj.pack(fill="x", **pad)
    vars_ = []

    def on_slider(i, val):
        if lab.replay is not None:
            return
        lab.target[i] = math.radians(float(val))

    for i, name in enumerate(JOINT_NAMES):
        lo, hi = math.degrees(lab.lo[i]), math.degrees(lab.hi[i])
        v = tk.DoubleVar(value=math.degrees(lab.target[i]))
        tk.Scale(fj, from_=lo, to=hi, resolution=0.5, orient="horizontal", length=470, variable=v,
                 label=f"{LABELS[name]}   ({lo:.0f} to {hi:.0f})", command=lambda val, i=i: on_slider(i, val),
                 bg=BG, fg=FG, troughcolor="#2a3644", highlightthickness=0, font=small).pack(fill="x", padx=6)
        vars_.append(v)

    def sync_sliders():
        for i, v in enumerate(vars_):
            v.set(round(math.degrees(lab.target[i]) * 2) / 2)

    rowp = tk.Frame(fj, bg=BG)
    rowp.pack(fill="x", padx=6, pady=3)

    def set_q(q):
        if lab.replay is None:
            lab.target[:] = q
            sync_sliders()

    def set_grip(g):
        if lab.replay is None:
            lab.target[5] = g
            sync_sliders()

    btn(rowp, "Ready pose", lambda: set_q(np.r_[READY_Q[:5], lab.target[5]])).pack(side="left", padx=2)
    btn(rowp, "Open gripper", lambda: set_grip(GRIP_OPEN)).pack(side="left", padx=2)
    btn(rowp, "Close gripper", lambda: set_grip(GRIP_CLOSED)).pack(side="left", padx=2)
    lbl(rowp, "  click a slider, then arrow keys = 0.5 deg", font=small, fg="#9aa7b4").pack(side="left")

    # tip pad
    ft = tk.LabelFrame(root, text=" Move the gripper tip (helper, 5 mm / 5 deg steps, uses IK) ", bg=BG, fg=FG, font=font)
    ft.pack(fill="x", **pad)
    rowt = tk.Frame(ft, bg=BG)
    rowt.pack(fill="x", padx=6, pady=3)

    def nudge(**kw):
        if lab.replay is not None:
            return
        pe = lab.nudge(**kw)
        sync_sliders()
        status.set("" if pe < 0.002 else f"The arm can't go exactly there: {1000 * pe:.0f} mm off.")

    for text, kw in (("Out", dict(radial=0.005)), ("In", dict(radial=-0.005)), ("Left", dict(tangential=0.005)),
                     ("Right", dict(tangential=-0.005)), ("Up", dict(up=0.005)), ("Down", dict(up=-0.005)),
                     ("Tilt out", dict(tilt_deg=5)), ("Tilt in", dict(tilt_deg=-5))):
        btn(rowt, text, lambda kw=kw: nudge(**kw)).pack(side="left", padx=2)

    # record / save
    fr = tk.LabelFrame(root, text=" Record ", bg=BG, fg=FG, font=font)
    fr.pack(fill="x", **pad)
    rowr = tk.Frame(fr, bg=BG)
    rowr.pack(fill="x", padx=6, pady=3)
    rec_btn = btn(rowr, "Start recording", None)

    def toggle_rec():
        if lab.replay is not None:
            return
        if lab.rec is None:
            with viewer.lock():
                lab.start_recording()
            rec_btn.configure(text="Stop and save", bg="#7a2630")
            status.set("Recording your motion...")
        else:
            with viewer.lock():
                p = lab.stop_recording()
            rec_btn.configure(text="Start recording", bg="#243040")
            s = json.loads(p.read_text())["summary"]
            status.set(f"Saved {p.name}: {s['seconds']} s, best lift while held {s['max_lift_mm']} mm, in bin {s['in_bin_at_end']}.")

    def replay():
        if lab.rec is not None:
            status.set("Stop the recording first.")
            return
        with viewer.lock():
            ok = lab.start_replay()
        status.set(f"Replaying {lab.last_file.name}..." if ok else "No recording yet.")

    def save_pose():
        with viewer.lock():
            p = lab.save_pose()
        status.set(f"Pose added to {p.parent.name}/{p.name}.")

    rec_btn.configure(command=toggle_rec)
    rec_btn.pack(side="left", padx=2)
    btn(rowr, "Replay last recording", replay).pack(side="left", padx=2)
    btn(rowr, "Save this pose", save_pose).pack(side="left", padx=2)

    # readout
    fo = tk.LabelFrame(root, text=" Live readout ", bg=BG, fg=FG, font=font)
    fo.pack(fill="x", **pad)
    out = lbl(fo, "", font=mono)
    out.pack(fill="x", padx=6, pady=3)
    lbl(root, "", font=small, fg=ACC, textvariable=status).pack(fill="x", **pad)
    lbl(root, "3D window: left-drag rotate, right-drag move, scroll zoom.  Close either window to quit.",
        font=small, fg="#9aa7b4").pack(fill="x", **pad)

    show_brick()
    root.update_idletasks()
    root.geometry(f"+{max(root.winfo_screenwidth() - root.winfo_reqwidth() - 10, 0)}+10")

    k, due = [0], [time.perf_counter()]

    def on_close():
        if lab.rec is not None:
            lab.stop_recording()
        try:
            viewer.close()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    def tick():
        if not viewer.is_running():
            on_close()
            return
        with viewer.lock():
            lab.step()
            if lab.replay is not None and lab.replay["done"]:
                name = lab.replay["path"].name
                lab.end_replay()
                status.set(f"Replay of {name} finished.")
            s = lab.state()
        viewer.sync()
        k[0] += 1
        if k[0] % 3 == 0:
            out.configure(text=readout(lab, s), fg=ACC if s["held"] or s["success"] else FG)
            if lab.replay is not None:
                sync_sliders()
            try:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  ("REPLAY  " if lab.replay is not None else "REC  " if lab.rec is not None else "")
                                  + ("HELD" if s["held"] else "not held") + ("  |  IN BIN" if s["in_bin"] else ""),
                                  f"brick {s['brick_r_mm']:.0f} mm from shoulder, lifted {max(s['lift_mm'], 0):.0f} mm"))
            except Exception:
                pass
        due[0] += DT
        lag = due[0] - time.perf_counter()
        if lag < -0.25:
            due[0] = time.perf_counter()
        root.after(max(1, int(1000 * lag)), tick)

    root.after(50, tick)
    root.mainloop()


# ---------------------------------------------------------------------- headless check
def selftest() -> bool:
    lab = Lab()
    ok_all = True
    print("near-base spots (reach controller verdict, brick sits flat):")
    for x, y in NEAR_BASE_MM:
        b = lab.place(x, y)
        print(f"  ({x:4d}, {y:4d}) mm  r {b['r_mm']:4.0f}  flat {b['flat']}  controller {b['verdict']}")
    b = lab.place(*NEAR_BASE_MM[0])
    ok = b["flat"] and "too close" in b["verdict"]
    print(f"default spot flat and refused by the controller: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    # tip pad: 5 mm steps from the ready pose land within 2 mm of the requested point
    lab.place(*NEAR_BASE_MM[0])
    p0, _ = lab.ik.fk(lab.target[:5])
    errs = [lab.nudge(up=-0.005) for _ in range(4)]
    p1, _ = lab.ik.fk(lab.target[:5])
    ok = max(errs) < 0.002 and abs((p1[2] - p0[2]) + 0.020) < 0.002
    print(f"tip pad: 4 x down 5 mm -> moved {1000 * (p1[2] - p0[2]):.1f} mm, max IK error {1000 * max(errs):.2f} mm: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok
    t0 = lab.ik.fk(lab.target[:5])[1]
    lab.nudge(tilt_deg=5)
    t1 = lab.ik.fk(lab.target[:5])[1]
    dt = math.degrees(math.acos(np.clip(-t1[2, 2], -1, 1))) - math.degrees(math.acos(np.clip(-t0[2, 2], -1, 1)))
    lab.nudge(tilt_deg=-5)
    t2 = lab.ik.fk(lab.target[:5])[1]
    dt2 = math.degrees(math.acos(np.clip(-t2[2, 2], -1, 1))) - math.degrees(math.acos(np.clip(-t1[2, 2], -1, 1)))
    print(f"tip pad: tilt out 5 deg -> finger angle from vertical {dt:+.1f} deg, then tilt in 5 deg -> {dt2:+.1f} deg")

    # readout flags HELD during a real grasp: let ReachFSM pick a band brick through this lab's servos
    lab.place(230, 60)
    lab.rate = None
    fsm = ReachFSM(lab.m, FSMParams(workspace="full"))
    gt = lab.env.ground_truth()
    fsm.start(lab.env.qpos(), dict(x=gt["x"], y=gt["y"], yaw=gt["yaw"], present=True))
    held_seen, n = False, 0
    while not fsm.done and n < 1200:
        lab.target = np.asarray(fsm.act(lab.env.qpos()), dtype=float)
        lab.step()
        held_seen |= lab.state()["held"]
        n += 1
    for _ in range(20):
        lab.step()
    s = lab.state()
    ok = held_seen and s["success"] and not s["held"]
    print(f"readout during a controller pick at (230, 60) mm: HELD seen {held_seen}, in bin {s['success']}: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok
    lab.rate = MAX_RATE

    # record a slider motion, replay it from the saved file, compare
    lab.place(*NEAR_BASE_MM[0])
    lab.start_recording()
    goal = np.array([0.0, 0.2, 0.6, 1.2, 0.0, GRIP_OPEN])
    for i in range(90):
        lab.target = goal if i < 60 else np.r_[goal[:5], GRIP_CLOSED]
        lab.step()
    a = (lab.env.qpos().copy(), lab.env.piece_pos().copy())
    path = lab.stop_recording(OUT / "selftest_recording.json")
    lab.start_replay(path)
    while not lab.replay["done"]:
        lab.step()
    lab.end_replay()
    b = (lab.env.qpos().copy(), lab.env.piece_pos().copy())
    dq, dp = float(np.abs(a[0] - b[0]).max()), float(np.abs(a[1] - b[1]).max())
    ok = dq < 1e-4 and dp < 1e-4
    print(f"record {len(json.loads(path.read_text())['frames'])} frames + replay from file: joint diff {math.degrees(dq):.6f} deg, "
          f"brick diff {1000 * dp:.6f} mm: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok
    p = lab.save_pose()
    poses = json.loads(p.read_text())
    poses.pop()                                     # keep the user's poses file free of the test entry
    if poses:
        p.write_text(json.dumps(poses, indent=1))
    else:
        p.unlink()
    print("save pose: PASS")
    print("SELFTEST", "PASS" if ok_all else "FAIL")
    return ok_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", type=float, default=NEAR_BASE_MM[0][0], help="brick x (mm, world frame)")
    ap.add_argument("--y", type=float, default=NEAR_BASE_MM[0][1], help="brick y (mm, world frame)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    run_gui(Lab(), (a.x, a.y))


if __name__ == "__main__":
    main()
