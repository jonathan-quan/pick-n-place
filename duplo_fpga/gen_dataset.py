"""Render the labelled image dataset (labelled images only, no robot trajectories).

    python gen_dataset.py --workspace full
    python gen_dataset.py --workspace narrow

Per workspace
* train 8,000 / val 1,000 / test 1,000 scenes, exactly 50/50 red/blue in every split, each scene
  from its own seed in a split-specific seed range (common.SEED_BASE), arm parked;
* evaluation subsets of 200 scenes each: "empty" (no brick), "occlusion" (arm hovering so it
  covers 15-95 % of the brick), "lighting" (light outside the training range).

Originals are kept as lossless 640x480 PNG (data/<ws>/images/<split>/<idx>.png) so any CNN input
resolution can be produced later by make_inputs.py without re-rendering. Labels go to
data/<ws>/labels.csv in native pixel coordinates and world coordinates (see README for columns).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import shutil
import time

import numpy as np

from common import COLOR_NAMES, DATA_DIR, LABEL_Z, OUT_DIR, PAN_AXIS_XY, READY_Q, SEED_BASE, WS_SEED_OFFSET, wrap90

SPLITS = [  # name, count, lighting, special
    ("train", 8000, "train", None),
    ("val", 1000, "train", None),
    ("test", 1000, "train", None),
    ("empty", 200, "train", "empty"),
    ("occlusion", 200, "train", "occlusion"),
    ("lighting", 200, "shifted", None),
]
SEED_KEY = {"train": "train", "val": "val", "test": "test", "empty": "subset_empty",
            "occlusion": "subset_occlusion", "lighting": "subset_lighting"}

_ENV = _IK = _WS = None


def _init(ws):
    global _ENV, _IK, _WS
    import mujoco  # noqa: F401
    from env import DuploEnv
    from ik import PoseIK
    _ENV = DuploEnv(ws, render=True)
    _IK = PoseIK(_ENV.model, _ENV.tcp_site, _ENV.jnt_qadr, _dofadr(_ENV), _ENV.ctrl_range)
    _WS = ws


def _dofadr(env):
    import mujoco
    from common import JOINT_NAMES
    m = env.model
    return np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES])


def _occlude(env, ik, rng) -> float:
    """Put the arm over/near the brick so it covers part of it. Returns visibility (or -1)."""
    import mujoco
    from fsm import lean_for
    from ik import grasp_rotation
    gt = env.ground_truth()
    c = np.array([gt["x"], gt["y"]])
    for _ in range(40):
        ang = rng.uniform(0, 2 * math.pi)
        txy = c + rng.uniform(0.0, 0.035) * np.array([math.cos(ang), math.sin(ang)])
        z = rng.uniform(0.05, 0.14)
        R = grasp_rotation(txy, rng.uniform(-math.pi, math.pi), lean_for(float(np.hypot(*(txy - PAN_AXIS_XY))), z))
        q, pe, _ = ik.solve(READY_Q[:5], np.array([txy[0], txy[1], z]), R, iters=150)
        if pe > 0.005:
            continue
        env.data.qpos[env.jnt_qadr] = np.concatenate([q, [rng.uniform(0.2, 1.2)]])
        mujoco.mj_forward(env.model, env.data)
        m = env.masks()
        vis = m["visible"].sum() / max(1, m["full"].sum())
        if 0.15 <= vis <= 0.95:
            return float(vis)
    return -1.0


def _render(job):
    import cv2
    split, idx, seed, color, lighting, special, img_dir = job
    env, cam = _ENV, _ENV.camera
    rng = np.random.default_rng(seed + 77)
    env.reset(seed=seed, color=color, empty=(special == "empty"), lighting=lighting, arm="park")
    arm = "park"
    if special == "occlusion":
        if _occlude(env, _IK, rng) < 0:
            env.reset(seed=seed, color=color, lighting=lighting, arm="park")   # fall back (counted below)
        else:
            arm = "occluding"
    gt = env.ground_truth()
    rgb = env.render_rgb()
    m = env.masks()
    path = f"{img_dir}/{idx:05d}.png"
    cv2.imwrite(path, rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    row = dict(split=split, idx=idx, seed=seed, file=f"images/{split}/{idx:05d}.png", present=int(gt["present"]),
               color=gt["color"] if gt["present"] else "none", lighting=lighting, arm=arm,
               x=gt["x"], y=gt["y"], z=gt["z"], yaw=gt["yaw"], yaw90=gt["yaw90"], tilt_deg=gt["tilt"])
    nan = float("nan")
    if gt["present"]:
        u, v = cam.project([gt["x"], gt["y"], LABEL_Z])
        phi = cam.image_angle((gt["x"], gt["y"]), gt["yaw"])
        vis, full = m["visible"], m["full"]
        def bbox(mask):
            ys, xs = np.nonzero(mask)
            return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (nan,) * 4
        b, fb = bbox(vis), bbox(full)
        row.update(u=u, v=v, phi90=float(wrap90(phi)), bb_u0=b[0], bb_v0=b[1], bb_u1=b[2], bb_v1=b[3],
                   fbb_u0=fb[0], fbb_v0=fb[1], fbb_u1=fb[2], fbb_v1=fb[3],
                   vis_px=int(vis.sum()), full_px=int(full.sum()), visibility=float(vis.sum() / max(1, full.sum())))
    else:
        row.update(u=nan, v=nan, phi90=nan, bb_u0=nan, bb_v0=nan, bb_u1=nan, bb_v1=nan,
                   fbb_u0=nan, fbb_v0=nan, fbb_u1=nan, fbb_v1=nan, vis_px=0, full_px=0, visibility=0.0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="full", choices=["full", "narrow"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of each split (for a quick test)")
    a = ap.parse_args()
    root = DATA_DIR / a.workspace
    jobs = []
    for split, n, lighting, special in SPLITS:
        n = max(2, int(round(n * a.scale)))
        d = root / "images" / split
        d.mkdir(parents=True, exist_ok=True)
        base = SEED_BASE[SEED_KEY[split]] + WS_SEED_OFFSET[a.workspace]
        for i in range(n):
            jobs.append((split, i, base + i, COLOR_NAMES[i % 2], lighting, special, str(d)))
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.workspace,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_render, jobs, chunksize=16)):
            rows.append(r)
            if (k + 1) % 1000 == 0:
                print(f"{k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    order = {s[0]: i for i, s in enumerate(SPLITS)}
    rows.sort(key=lambda r: (order[r["split"]], r["idx"]))
    with (root / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    shutil.copy(OUT_DIR / "calibration.json", root / "calibration.json")
    seeds = [r["seed"] for r in rows]
    manifest = dict(workspace=a.workspace, wall_s=time.time() - t0, n_images=len(rows), unique_seeds=len(set(seeds)),
                    bytes_png=sum(p.stat().st_size for p in (root / "images").rglob("*.png")), splits={})
    for split, *_ in SPLITS:
        s = [r for r in rows if r["split"] == split]
        manifest["splits"][split] = dict(n=len(s), red=sum(r["color"] == "red" for r in s), blue=sum(r["color"] == "blue" for r in s),
                                         present=sum(r["present"] for r in s), arm_occluding=sum(r["arm"] == "occluding" for r in s),
                                         visibility_mean=float(np.mean([r["visibility"] for r in s])) if s else 0.0,
                                         visibility_min=float(np.min([r["visibility"] for r in s])) if s else 0.0)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
