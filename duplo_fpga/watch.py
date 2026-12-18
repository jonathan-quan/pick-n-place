"""Interactive viewer: MuJoCo window + camera/CNN window, with the CNN driving the arm.

    python watch.py                          # final pipeline: full128, INT8 reference -> 34-byte packet -> decode
    python watch.py --pipeline torch         # Gate 2 comparison: 4 configs x 2 scenes, FP32
    python watch.py --pipeline torch --configs full128 --precision int8 --per-config 5

Keys (in either window): R = new scene, N = next config, SPACE = pause, Q = quit.

Camera window: left = overhead camera (live) with the CNN crop (yellow), the predicted box,
centre and brick-side directions (magenta) and the ground-truth centre (green, debug only);
right = the CNN input (what the network sees, enlarged) with the same prediction.
The controller only ever receives the CNN estimate; ground truth is drawn for debugging.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

# The venv has opencv-python-headless (no windows); the GUI build of the same OpenCV version
# lives in .pydeps_gui and is used by this viewer only.
sys.path.insert(0, str(Path(__file__).resolve().parent / ".pydeps_gui"))
import cv2  # noqa: E402
import mujoco
import mujoco.viewer
import numpy as np

from cnn_runtime import CNNPerceiver
from common import COLOR_NAMES, CONFIGS, DT, LABEL_Z, SEED_BASE, WORKSPACES, WS_SEED_OFFSET, wrap90
from env import DuploEnv
from eval_cnn import CONF_T
from fsm import FSMParams, PickPlaceFSM

WIN = "duplo_fpga - camera / CNN"
KEY = {"r": False, "n": False, "q": False, "pause": False}


def on_key(code: int):
    c = chr(code).lower() if 0 < code < 256 else ""
    if c == " ":
        KEY["pause"] = not KEY["pause"]
    elif c in ("r", "n", "q"):
        KEY[c] = True


def put(img, text, org, color=(255, 255, 255), scale=0.5, th=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_pred(img, cx, cy, w, h, phi, s, color=(255, 0, 255)):
    cv2.rectangle(img, (int((cx - w / 2) * s), int((cy - h / 2) * s)), (int((cx + w / 2) * s), int((cy + h / 2) * s)), color, 1)
    L = 0.55 * max(w, h) * s
    for q in range(4):
        a = phi + q * math.pi / 2
        cv2.line(img, (int(cx * s), int(cy * s)), (int(cx * s + L * math.cos(a)), int(cy * s + L * math.sin(a))), color, 1, cv2.LINE_AA)
    cv2.circle(img, (int(round(cx * s)), int(round(cy * s))), 3, color, -1)


def frame(env, p: CNNPerceiver, cfg, precision, info, est, gt, fsm, tally, banner=None):
    rgb = env.render_rgb()
    cam = rgb[:, :, ::-1].copy()
    crop = p.crop
    cv2.rectangle(cam, (crop.u0, crop.v0), (crop.u0 + crop.size, crop.v0 + crop.size), (0, 220, 255), 1)
    g = env.camera.project([gt["x"], gt["y"], LABEL_Z])
    k = 1.0 / crop.scale                       # input px -> native px
    if info.get("conf", 0) >= CONF_T:
        draw_pred(cam, info["nu"], info["nv"], info["w"] * k, info["h"] * k, info["phi"], 1.0)
    cv2.drawMarker(cam, (int(round(g[0])), int(round(g[1]))), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    N = crop.out
    s = 480 / N
    inp = cv2.resize(np.ascontiguousarray(info["input_img"][:, :, ::-1]), (480, 480), interpolation=cv2.INTER_NEAREST)
    if info.get("conf", 0) >= CONF_T:
        draw_pred(inp, info["u"], info["v"], info["w"], info["h"], info["phi"], s)
    gc = crop.native_to_crop(g)
    cv2.drawMarker(inp, (int(round(gc[0] * s)), int(round(gc[1] * s))), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
    put(inp, f"CNN input {N}x{N} ({crop.mm_per_px(env.camera):.2f} mm/px)", (8, 20))
    bar = np.full((150, 1120, 3), 30, np.uint8)
    put(bar, f"config {cfg}  [{precision.upper()}]   workspace {CONFIGS[cfg][0]}   brick {gt['color']}", (10, 24), (0, 220, 255), 0.6)
    if "packet_hex" in info:
        put(bar, f"FPGA -> laptop packet ({len(info['packet_hex'].split())} bytes): {info['packet_hex']}", (10, 138), (200, 200, 200), 0.42)
    if est is not None:
        err = 1000 * math.hypot(est["x"] - gt["x"], est["y"] - gt["y"])
        yerr = abs(math.degrees(float(wrap90(est["yaw"] - gt["yaw"]))))
        put(bar, f"CNN: conf {info['conf']:.3f}   centre error {err:.2f} mm   orientation error {yerr:.1f} deg   "
                 f"inference {info['cnn_ms']:.2f} ms", (10, 52))
    else:
        put(bar, f"CNN: no brick detected (conf {info.get('conf', 0):.3f})", (10, 52), (0, 0, 255))
    put(bar, f"controller state: {fsm.state}" + (f"  ({fsm.reason})" if fsm.reason else ""), (10, 80), (255, 255, 0), 0.6)
    t = "   ".join(f"{c}: {a}/{b}" for c, (a, b) in tally.items())
    put(bar, f"success so far  {t}", (10, 108))
    put(bar, "R new scene   N next config   SPACE pause   Q quit", (690, 108), (160, 160, 160), 0.45)
    if banner:
        txt, col = banner
        put(cam, txt, (20, 60), col, 1.3, 3)
    put(cam, "magenta = CNN   green + = ground truth (debug)   yellow = CNN crop", (8, 470), (230, 230, 230), 0.42)
    out = np.vstack([np.hstack([cam, inp]), bar])
    frame.last = out
    cv2.imshow(WIN, out)
    k = cv2.waitKey(1) & 0xFF
    if k != 255:
        on_key(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="final", choices=["final", "torch"],
                    help="final = full128, bit-exact INT8 reference -> 34-byte best-cell packet -> laptop decode")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "int8"], help="torch pipeline only")
    ap.add_argument("--per-config", type=int, default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    ap.add_argument("--quit-after", type=int, default=0, help="exit after this many scenes (0 = run until Q)")
    ap.add_argument("--snapshot", default="", help="save the last camera/CNN window frame to this PNG on exit")
    a = ap.parse_args()
    if a.pipeline == "final":
        from packet_runtime import PacketPerceiver
        a.configs, a.precision = ["full128"], "int8 + 34-byte packet"
        a.per_config = a.per_config or 4
        perceivers = {"full128": PacketPerceiver()}
    else:
        a.configs = a.configs or list(CONFIGS)
        a.per_config = a.per_config or 2
        perceivers = {c: CNNPerceiver(c, a.precision, refine=True) for c in a.configs}
    env = DuploEnv("full", render=True)
    tally = {c: [0, 0] for c in a.configs}
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    viewer = mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key, show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.lookat[:] = [0.15, -0.02, 0.06]
        viewer.cam.distance = 0.85
        viewer.cam.azimuth = 200
        viewer.cam.elevation = -32
    ci, n_run = 0, 0
    scene = 0
    auto = len(a.configs) * a.per_config
    while viewer.is_running() and not KEY["q"]:
        cfg = a.configs[ci]
        ws = CONFIGS[cfg][0]
        env.ws = WORKSPACES[ws]
        seed = SEED_BASE["e2e"] + WS_SEED_OFFSET[ws] + 1000 + scene     # new scenes, not used anywhere else
        color = COLOR_NAMES[scene % 2]
        scene += 1
        gt = env.reset(seed=seed, color=color, lighting="train", arm="park")
        viewer.sync()
        p = perceivers[cfg]
        est, info = p.infer(env.render_rgb())                 # one shot, arm parked
        fsm = PickPlaceFSM(env.model, FSMParams(workspace=ws))
        fsm.start(env.qpos(), est)
        t_end = time.time() + 1.5                               # let the detection be seen first
        while time.time() < t_end and viewer.is_running():
            frame(env, p, cfg, a.precision, info, est, gt, fsm, tally, ("CNN detection", (255, 0, 255)))
            time.sleep(0.03)
        KEY["r"] = KEY["n"] = False
        while not fsm.done and viewer.is_running() and not (KEY["q"] or KEY["r"] or KEY["n"]):
            t0 = time.time()
            if not KEY["pause"]:
                env.step(fsm.act(env.qpos()))
                viewer.sync()
            frame(env, p, cfg, a.precision, info, est, gt, fsm, tally)
            time.sleep(max(0.0, DT / a.speed - (time.time() - t0)))
        if fsm.done:
            for _ in range(20):
                env.step(env.data.ctrl[env.act_ids].copy())
                viewer.sync()
            ok = env.success()
            tally[cfg][0] += int(ok)
            tally[cfg][1] += 1
            banner = ("SUCCESS - brick in bin", (0, 220, 0)) if ok else (f"FAILED: {fsm.reason or 'not in bin'}", (0, 0, 255))
            t_end = time.time() + 1.5
            while time.time() < t_end and viewer.is_running() and not KEY["q"]:
                frame(env, p, cfg, a.precision, info, est, gt, fsm, tally, banner)
                time.sleep(0.03)
        n_run += 1
        if a.quit_after and n_run >= a.quit_after:
            break
        if KEY["n"] or (n_run <= auto and n_run % a.per_config == 0):
            ci = (ci + 1) % len(a.configs)
        KEY["n"] = KEY["r"] = False
        if n_run == auto:
            print("demo finished:", {c: f"{s}/{t}" for c, (s, t) in tally.items()}, "- free play: R new scene, N next config, Q quit", flush=True)
    if a.snapshot and getattr(frame, "last", None) is not None:
        cv2.imwrite(a.snapshot, frame.last)
    viewer.close()
    cv2.destroyAllWindows()
    print("final tally:", {c: f"{s}/{t}" for c, (s, t) in tally.items()}, flush=True)


if __name__ == "__main__":
    main()
