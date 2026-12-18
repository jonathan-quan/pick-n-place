"""Random ("sporadic") brick spots, full pipeline: detector camera -> detector -> ReachFSM -> arm.

After three brick angles at (134, 8) mm, spots are drawn uniformly over the part of the table the detector crop can see (the whole brick in
view), not on the bin, with a random brick angle, colour and
training-range lighting. The arm is aimed only by the detector's 34-byte packet (decoded with the
deployed calibration). Simulator ground truth is used only to score (env.success()).

Detector source: the CPU reference (model/full128/reference_int8.py, the same packets as the FPGA)
by default, or the Basys 3 with --fpga COM6.

    python reach_demo.py --test 60              # headless, prints every spot and a summary
    python reach_demo.py                        # live MuJoCo window: 10 spots across the crop, then stays open
    python reach_demo.py --spots 12 --fpga COM6 # live window, Basys 3 for every detection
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

import dashboard as D                                         # noqa: E402  (calibration, perceivers, UART helpers)
import numpy as np                                            # noqa: E402
from common import BRICK_H, BRICK_HALF_DIAG, COLOR_NAMES, DT, IMG_H, LABEL_Z, PAN_AXIS_XY, WORKSPACES   # noqa: E402
from env import DuploEnv                                      # noqa: E402
from fsm import FSMParams                                     # noqa: E402
from reach_fsm import ReachFSM                  # noqa: E402

BAND = WORKSPACES["full"]


def sample_spot(env, rng, r_max=math.inf):
    """A random table point whose brick lies fully inside the detector crop and camera image."""
    c, cam = D.CROP, env.camera
    while True:
        u = rng.uniform(max(c.u0, 0) + 25, c.u0 + c.size - 25)
        v = rng.uniform(25, IMG_H - 25)
        x, y = cam.unproject([u, v], LABEL_Z)[:2]
        if env.near_bin((x, y), BRICK_HALF_DIAG + 0.010):
            continue
        if math.hypot(x - PAN_AXIS_XY[0], y - PAN_AXIS_XY[1]) <= r_max:
            return float(x), float(y)


def place(env, rng, seed, k, r_max=math.inf):
    # Start with the demonstrated position, then sample throughout the detector crop.
    if k < 3:
        x, y = 0.134, 0.008
        yaw = math.radians((1.4, -30, 30)[k])
    else:
        x, y = sample_spot(env, rng, r_max)
        yaw = float(rng.uniform(-math.pi, math.pi))
    gt = env.reset(seed=seed, color=str(rng.choice(COLOR_NAMES)), lighting="train",
                   arm="park", xy=(x, y), yaw=yaw)
    return gt


class Detector:
    def __init__(self, port=None):
        self.port = port
        self.cpu = D.PacketPerceiver(D.MODEL)
        self.board = D.BoardPerceiver(D.MODEL)
        self.label = f"FPGA / UART {port}" if port else "CPU reference (same packets as the FPGA)"

    def __call__(self, native):
        if self.port is None:
            return self.cpu.infer(native)

        def on_board(dev):
            D.check_status(dev)
            self.board.dev = dev
            return self.board.infer(native)
        return D.with_board(self.port, on_board)


def run_test(n, port):
    env = DuploEnv("full", render=True)
    det = Detector(port)
    rng = np.random.default_rng(20261215)
    rows = []
    print(f"{n} spots, detector: {det.label}", flush=True)
    for k in range(n):
        gt = place(env, rng, 8_300_000 + k, k)
        est, info = det(env.render_rgb())
        aim = 1000 * math.hypot(est["x"] - gt["x"], est["y"] - gt["y"]) if est else None
        fsm = ReachFSM(env.model, FSMParams(workspace="full"))
        ok = fsm.start(env.qpos(), est)
        steps = 0
        while not fsm.done and steps < 1200:
            env.step(fsm.act(env.qpos()))
            steps += 1
        env.hold(20)
        r = 1000 * math.hypot(gt["x"] - PAN_AXIS_XY[0], gt["y"] - PAN_AXIS_XY[1])
        row = dict(k=k, x=round(1000 * gt["x"], 1), y=round(1000 * gt["y"], 1), r_mm=round(r), color=gt["color"],
                   in_band=BAND.contains((gt["x"], gt["y"])), detected=est is not None, aim_err_mm=aim,
                   planned=ok, tilt=(fsm.grasp_plan or {}).get("tilt_deg"), reason=fsm.reason, success=env.success())
        rows.append(row)
        what = "PASS" if row["success"] else f"FAIL ({'not detected' if est is None else fsm.reason or 'not in bin'})"
        aim_s = f"{aim:5.1f} mm" if aim is not None else "   -    "
        print(f"  {k + 1:3d}  ({row['x']:6.1f}, {row['y']:6.1f}) mm  r {r:4.0f}  {'band ' if row['in_band'] else 'outer'}  "
              f"aim error {aim_s}  tilt {row['tilt'] if row['tilt'] is not None else '-'}  {what}", flush=True)
    env.close()
    for name, sub in (("all spots", rows), ("inside the blue band", [r for r in rows if r["in_band"]]),
                      ("outside the blue band", [r for r in rows if not r["in_band"]])):
        if not sub:
            continue
        aims = [r["aim_err_mm"] for r in sub if r["aim_err_mm"] is not None]
        print(f"{name}: {sum(r['success'] for r in sub)}/{len(sub)} picked and placed; detected {sum(r['detected'] for r in sub)}/{len(sub)}"
              + (f", aim error mean {np.mean(aims):.1f} mm, max {max(aims):.1f} mm" if aims else "")
              + f"; arm refused {sum(r['detected'] and not r['planned'] for r in sub)}", flush=True)
    out = HERE / "selftest_out" / ("reach_demo_near_base_fpga.json" if port else "reach_demo_near_base_cpu.json")
    out.write_text(json.dumps(dict(detector=det.label, rows=rows), indent=1))
    return rows


def run_viewer(n, port, r_max=math.inf):
    import mujoco.viewer
    env = DuploEnv("full", render=True)
    det = Detector(port)
    rng = np.random.default_rng(20261215)
    m, d = env.model, env.data
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = D.OVERVIEW["lookat"]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.95, D.OVERVIEW["azimuth"], D.OVERVIEW["elevation"]

        def say(left, right=""):
            print(left.replace("\n", "  |  ") + ("  |  " + right.replace("\n", "  |  ") if right else ""), flush=True)
            try:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
            except Exception:
                pass

        def marker(pos):
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                if pos is not None:
                    mujoco.mjv_initGeom(scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.007, 0, 0]),
                                        np.array([pos[0], pos[1], 0.035]), np.eye(3).flatten(), np.array([1.0, 0.3, 0.85, 0.9]))
                    scn.ngeom = 1

        passed = 0
        for k in range(n):
            if not viewer.is_running():
                break
            with viewer.lock():
                gt = place(env, rng, 8_300_000 + k, k, r_max)
                native = env.render_rgb()
            r = 1000 * math.hypot(gt["x"] - PAN_AXIS_XY[0], gt["y"] - PAN_AXIS_XY[1])
            head = f"Spot {k + 1}/{n}: {gt['color']} brick, {r:.0f} mm from the shoulder"
            marker(None)
            viewer.sync()
            say(head + "\nDetecting (arm parked)", f"detector: {det.label}")
            try:
                est, info = det(native)
            except Exception as e:
                say(head + f"\nNO VALID FPGA RESPONSE: {type(e).__name__}: {e}\nArm not moved")
                time.sleep(3)
                continue
            fsm = ReachFSM(m, FSMParams(workspace="full"))
            ok = fsm.start(env.qpos(), est)
            marker((est["x"], est["y"]) if est else None)
            plan = fsm.grasp_plan or {}
            grip = (f"grip tilt {plan['tilt_deg']:.0f} deg" if ok else f"refused: {fsm.reason}")
            say(head + f"\nTarget from packet ({'magenta dot'}): {grip}",
                f"aim error {1000 * math.hypot(est['x'] - gt['x'], est['y'] - gt['y']):.1f} mm (ground truth, scoring only)" if est else "no brick in packet")
            time.sleep(1.2)
            steps, t0 = 0, time.perf_counter()
            while not fsm.done and steps < 1200 and viewer.is_running():
                with viewer.lock():
                    env.step(fsm.act(env.qpos()))
                steps += 1
                viewer.sync()
                if steps % 6 == 0:
                    say(head + f"\nStage: {D.STAGE_NAME.get(fsm.state, fsm.state)}   {grip}", f"t = {steps * DT:.1f} s")
                time.sleep(max(0.0, t0 + steps * DT - time.perf_counter()))
            for _ in range(20):
                with viewer.lock():
                    env.step(env.data.ctrl[env.act_ids].copy())
                viewer.sync()
                time.sleep(DT)
            ok_run = env.success()
            passed += ok_run
            say(head + f"\n{'PASS: brick in the bin' if ok_run else 'FAIL: ' + (fsm.reason or 'brick not in the bin')}",
                f"{passed}/{k + 1} passed so far")
            time.sleep(2.0)
        say(f"Done: {passed} of {n} spots picked and placed", "Close this window when you are finished")
        while viewer.is_running():
            time.sleep(0.2)
    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0, help="headless: this many spots")
    ap.add_argument("--spots", type=int, default=10, help="live window: this many spots")
    ap.add_argument("--fpga", default=None, help="Basys 3 UART port (FT2232 only), e.g. COM6")
    ap.add_argument("--max-r", type=float, default=math.inf, help="optional radius cap in metres for random live spots after the three exact-spot runs")
    a = ap.parse_args()
    if a.fpga and a.fpga not in D.fpga_ports():
        sys.exit(f"{a.fpga} is not an FT2232 (Basys 3) UART")
    if a.test:
        run_test(a.test, a.fpga)
    else:
        run_viewer(a.spots, a.fpga, a.max_r)
