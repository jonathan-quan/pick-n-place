"""Pick-and-place across the whole detector camera view, original controller vs ReachFSM.

Every grid point gets three full simulated episodes per controller (three brick angles), run the same way as
duplo_fpga/episode.run_episode (reset with the arm parked, one estimate, FSM, 20 settle steps,
env.success()). The estimate is the brick's TRUE pose, so this measures the arm and controller
only, not the detector. The original controller runs with its blue-band check switched off, so
the comparison is "straight-down grip only" vs "straight-down or tilted grip".

    python reach_sweep.py [--step 0.03] [--workers 12]
Writes selftest_out/reach_sweep.json and selftest_out/reach_sweep.png.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "duplo_fpga"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SIM), str(HERE)]

import numpy as np                                                           # noqa: E402

_ENV = None


def _init():
    global _ENV
    from common import WORKSPACES, Workspace
    from env import DuploEnv
    WORKSPACES["anywhere"] = Workspace("anywhere", 0.0, 2.0, -180.0, 180.0)   # analysis only
    _ENV = DuploEnv("full", render=False)


def _episode(job):
    from common import BRICK_H, COLOR_NAMES
    from episode import classify
    from fsm import FSMParams, PickPlaceFSM
    from reach_fsm import ReachFSM
    k, i, x, y, yaw, which = job
    env = _ENV
    gt = env.reset(seed=8_100_000 + 3 * k + i, color=COLOR_NAMES[(k + i) % 2], lighting="fixed", arm="park", xy=(x, y), yaw=yaw)
    if math.hypot(gt["x"] - x, gt["y"] - y) > 0.003 or gt["tilt"] > 5 or gt["z"] > BRICK_H / 2 + 0.003:
        return dict(k=k, i=i, x=x, y=y, which=which, outcome="blocked", success=False, tilt=None)   # brick could not lie there
    est = dict(present=True, x=gt["x"], y=gt["y"], yaw=gt["yaw"])
    fsm = (ReachFSM if which == "reach" else PickPlaceFSM)(env.model, FSMParams(workspace="anywhere"))
    plan_ok = fsm.start(env.qpos(), est)
    grasped, prev, steps, tab, binc = None, fsm.state, 0, 0, 0
    while not fsm.done and steps < 1200:
        a, b = env.step(fsm.act(env.qpos()))
        tab, binc, steps = tab + a, binc + b, steps + 1
        if prev == "LIFT" and fsm.state != "LIFT" and grasped is None:
            grasped = bool(env.piece_pos()[2] > 0.04)
        prev = fsm.state
    env.hold(20)
    r = dict(success=env.success(), plan_ok=plan_ok, reason=fsm.reason, grasped=bool(grasped))
    plan = getattr(fsm, "grasp_plan", None) or {}
    return dict(k=k, i=i, x=x, y=y, yaw=yaw, which=which, outcome=classify(r), success=r["success"], reason=fsm.reason,
                tilt=plan.get("tilt_deg", 0.0 if plan_ok else None), steps=steps, contacts=tab + binc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from dashboard import CROP
    from common import BRICK_HALF_DIAG, IMG_H, IMG_W, LABEL_Z, WORKSPACES
    from env import DuploEnv
    env = DuploEnv("full", render=True)
    cam = env.camera
    c = cam.unproject(np.array([[0, 0], [IMG_W, 0], [0, IMG_H], [IMG_W, IMG_H]], float), LABEL_Z)
    rng = np.random.default_rng(11)
    pts = []
    for x in np.arange(c[:, 0].min() + 0.015, c[:, 0].max(), a.step):
        for y in np.arange(c[:, 1].min() + 0.015, c[:, 1].max(), a.step):
            u, v = cam.project([x, y, LABEL_Z])
            if 25 <= u < IMG_W - 25 and 25 <= v < IMG_H - 25 and not env.near_bin((x, y), BRICK_HALF_DIAG + 0.004):
                pts.append((float(x), float(y), [float(rng.uniform(-math.pi / 4, math.pi / 4)) for _ in range(3)]))
    jobs = [(k, i, x, y, yaws[i], which) for k, (x, y, yaws) in enumerate(pts) for i in range(3) for which in ("original", "reach")]
    print(f"{len(pts)} table spots x 3 brick angles x 2 controllers = {len(jobs)} episodes, {a.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(_episode, jobs, chunksize=2)):
            res.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    band = WORKSPACES["full"]
    refused = ("unreachable", "too_close_to_base", "too_far", "outside_workspace", "path_collision", "grasp_collision", "path_timeout", "descend_timeout", "timeout_APPROACH")
    spots = {}
    for r in res:
        spots.setdefault((r["which"], r["k"]), []).append(r)
    summary = {}
    for which in ("original", "reach"):
        eps = [r for r in res if r["which"] == which and r["outcome"] != "blocked"]
        out = {}
        for r in eps:
            out[r["outcome"]] = out.get(r["outcome"], 0) + 1
        sp = [v for (w, _), v in spots.items() if w == which and any(r["outcome"] != "blocked" for r in v)]
        inb = [r for r in eps if band.contains((r["x"], r["y"]))]
        yellow = [r for r in res if r["which"] == which and CROP.u0 <= cam.project([r["x"], r["y"], LABEL_Z])[0] < CROP.u0 + CROP.size]
        summary[which] = dict(yellow_total=len(yellow), yellow_success=sum(r["success"] for r in yellow), episodes=len(eps), success=sum(r["success"] for r in eps), outcomes=out,
                              spots=len(sp), spots_all_3=sum(all(r["success"] for r in v) for v in sp),
                              spots_any=sum(any(r["success"] for r in v) for v in sp),
                              band_episodes=len(inb), band_success=sum(r["success"] for r in inb),
                              tilts_of_successes={str(t): sum(1 for r in eps if r["success"] and r["tilt"] == t) for t in sorted({r["tilt"] for r in eps if r["success"]})})
        print(which, json.dumps(summary[which]), flush=True)
    attempted_fail = [r for r in res if r["which"] == "reach" and not r["success"] and r["outcome"] not in refused + ("blocked",)]
    print("reach controller, planned but failed:", [(round(1000 * r["x"]), round(1000 * r["y"]), r["outcome"], r["tilt"]) for r in attempted_fail], flush=True)
    out_dir = HERE / "selftest_out" / "reach_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reach_sweep.json").write_text(json.dumps(dict(summary=summary, results=res), indent=1))
    from PIL import Image, ImageDraw, ImageFont
    import dashboard_placement as P
    import dashboard as D
    env.reset(seed=1, empty=True, lighting="fixed", arm="park")
    base = Image.fromarray(env.render_rgb())
    panels = []
    for which, title in (("original", "Original controller: straight-down grip only"), ("reach", "ReachFSM: straight-down or tilted grip")):
        im = base.copy()
        dr = ImageDraw.Draw(im)
        for (w, k), v in spots.items():
            if w != which:
                continue
            u, vv = cam.project([v[0]["x"], v[0]["y"], LABEL_Z])
            n_ok = sum(r["success"] for r in v)
            if all(r["outcome"] == "blocked" for r in v):
                fill = (150, 150, 150)
            elif n_ok == 3:
                fill = (60, 200, 90)
            elif n_ok > 0:
                fill = (200, 220, 60)
            elif all(r["outcome"] in refused + ("blocked",) for r in v):
                fill = (230, 60, 60)
            else:
                fill = (255, 150, 0)
            dr.ellipse((u - 5, vv - 5, u + 5, vv + 5), fill=fill)
            tilts = [r["tilt"] for r in v if r["success"] and r["tilt"]]
            if which == "reach" and tilts:
                dr.text((u + 6, vv - 6), f"{max(set(tilts), key=tilts.count):.0f}", fill=(20, 20, 20))
        dr.line(P.spawn_outline(cam), fill=P.SPAWN, width=3)
        dr.rectangle((D.CROP.u0, D.CROP.v0, D.CROP.u0 + D.CROP.size - 1, D.CROP.v0 + D.CROP.size - 1), outline=D.GOLD, width=3)
        sm = summary[which]
        canvas = Image.new("RGB", (IMG_W, IMG_H + 46), (16, 24, 32))
        canvas.paste(im, (0, 46))
        d2 = ImageDraw.Draw(canvas)
        try:
            f = ImageFont.truetype("arial.ttf", 15)
        except OSError:
            f = None
        d2.text((8, 4), title, fill=(237, 243, 245), font=f)
        d2.text((8, 24), f"{sm['success']}/{sm['episodes']} runs picked and placed  ·  {sm['spots_all_3']}/{sm['spots']} spots 3 of 3  ·  blue band {sm['band_success']}/{sm['band_episodes']}",
                fill=(102, 221, 197), font=f)
        panels.append(canvas)
    legend = Image.new("RGB", (2 * IMG_W, 30), (16, 24, 32))
    dl = ImageDraw.Draw(legend)
    x0 = 8
    for name, fill in (("3 of 3 brick angles", (60, 200, 90)), ("1-2 of 3", (200, 220, 60)), ("tried, failed", (255, 150, 0)),
                       ("refused (out of reach / too close)", (230, 60, 60)), ("blocked by parked arm", (150, 150, 150)),
                       ("number = grip tilt (deg)", None)):
        if fill:
            dl.ellipse((x0, 10, x0 + 10, 20), fill=fill)
        dl.text((x0 + 16, 7), name, fill=(237, 243, 245))
        x0 += 208
    sheet = Image.new("RGB", (2 * IMG_W, IMG_H + 46 + 30), (16, 24, 32))
    sheet.paste(panels[0], (0, 0))
    sheet.paste(panels[1], (IMG_W, 0))
    sheet.paste(legend, (0, IMG_H + 46))
    sheet.save(out_dir / "reach_sweep.png")
    print(f"done in {time.time() - t0:.0f} s; {out_dir / 'reach_sweep.png'}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
