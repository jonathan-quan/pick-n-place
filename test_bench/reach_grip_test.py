"""Measure contact-free, held lifts on the historical yellow-crop grid. Simulation only."""
import argparse
from collections import Counter
import csv
import importlib.machinery
import importlib.util
import json
import math
import multiprocessing as mp

import reach_sweep as sweep
import numpy as np
from common import BRICK_H, COLOR_NAMES, LABEL_Z
from env import DuploEnv
from fsm import FSMParams
from reach_fsm import ReachFSM

OUT = sweep.HERE / "selftest_out" / "grip_verification"
DATA = sweep.HERE / "selftest_out" / "reach_verification" / "reach_sweep.json"


def init():
    global before
    sweep._init()
    path = sweep.HERE / "reach_fsm.before-grip-pass.py.bak"
    loader = importlib.machinery.SourceFileLoader("reach_baseline", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    before = importlib.util.module_from_spec(spec)
    loader.exec_module(before)


def pinched(env):
    bodies = set()
    for contact in env.data.contact:
        if contact.dist > 0:
            continue
        a, b = int(contact.geom1), int(contact.geom2)
        if b in env.piece_geoms:
            a, b = b, a
        if a in env.piece_geoms:
            bodies.add(env.model.body(env.model.geom_bodyid[b]).name)
    return {"gripper", "moving_jaw_so101_v1"} <= bodies


def episode(r, controller, viewer=None):
    env = sweep._ENV
    k, i = r["k"], r["i"]
    gt = env.reset(seed=8100000 + 3*k+i, color=COLOR_NAMES[(k+i)%2], lighting="fixed",
                   arm="park", xy=(r["x"], r["y"]), yaw=r["yaw"])
    row = dict(lift=False, drop=False, table=0, bin=0, later_contacts=0, rise_mm=0, reason="blocked_spawn")
    if math.hypot(gt["x"]-r["x"], gt["y"]-r["y"]) > .003 or gt["tilt"] > 5 or gt["z"] > BRICK_H/2+.003:
        return row
    fsm = controller(env.model, FSMParams(workspace="anywhere"))
    fsm.start(env.qpos(), {key: gt[key] for key in ("x","y","yaw")})
    held_tested = False

    def step(cmd):
        tab, bin_hits = env.step(cmd)
        if held_tested:
            row["later_contacts"] += tab + bin_hits
        else:
            row["table"] += tab
            row["bin"] += bin_hits
        if viewer is not None:
            import time
            viewer.sync()
            time.sleep(1/30)

    for _ in range(1200):
        if fsm.done:
            break
        prev = fsm.state
        command = fsm.act(env.qpos())
        step(command)
        if prev == "LIFT" and fsm.state == "TRANSPORT":
            points = []
            both_jaws = True
            for t in range(30):
                step(command)
                if t >= 10:
                    points.append(env.piece_pos().copy())
                    both_jaws &= pinched(env)
            points = np.asarray(points)
            row["rise_mm"] = round(1000*(points[:,2].min()-gt["z"]), 2)
            stable = np.linalg.norm(points-points[0], axis=1).max() < .003
            if row["table"] or row["bin"]:
                row["reason"] = "arm_contact"
            elif not both_jaws or not stable or row["rise_mm"] < 25:
                row["reason"] = "unstable_lift"
            else:
                row.update(lift=True, reason="held")
            held_tested = True
    env.hold(20)
    if not held_tested:
        row["reason"] = fsm.reason or "no_lift"
    row.update(drop=bool(env.success()), plan=fsm.grasp_plan, flags=fsm.flags)
    return row


def pair(r):
    return dict(k=r["k"], i=r["i"], x_mm=1000*r["x"], y_mm=1000*r["y"], yaw_deg=math.degrees(r["yaw"]),
                previous_drop=r["success"], before=episode(r,before.ReachFSM), after=episode(r,ReachFSM))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--case", nargs=2, type=int, metavar=("SPOT","ANGLE_INDEX"))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a=ap.parse_args()
    from dashboard import CROP
    env=DuploEnv("full",render=True)
    rows=[]
    for r in json.loads(DATA.read_text())["results"]:
        if r["which"] != "reach":
            continue
        u,v=env.camera.project([r["x"],r["y"],LABEL_Z])
        if CROP.u0 <= u < CROP.u0+CROP.size and CROP.v0 <= v < CROP.v0+CROP.size:
            rows.append(r)
    env.close()
    rows.sort(key=lambda r:(r["k"],r["i"]))
    if a.case:
        r=next(r for r in rows if [r["k"],r["i"]]==a.case)
        init()
        if a.live:
            import mujoco.viewer
            env=sweep._ENV
            with mujoco.viewer.launch_passive(env.model,env.data) as view:
                print(episode(r,ReachFSM,view),flush=True)
        else:
            print(json.dumps(pair(r),indent=2))
        return
    if a.live:
        ap.error("--live requires --case")
    assert len(rows)==504 and sum(r["success"] for r in rows)==428
    with mp.get_context("spawn").Pool(a.workers, initializer=init) as pool:
        results=[]
        for row in pool.imap_unordered(pair,rows):
            results.append(row)
            if len(results)%50==0:
                print(len(results),"/",len(rows),flush=True)
    results.sort(key=lambda r:(r["k"],r["i"]))
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"paired.json").write_text(json.dumps(results,indent=1))
    with (OUT/"failures.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["spot","angle_index","x_mm","y_mm","yaw_deg","reason","lift_mm","table_contacts","bin_contacts","optional_drop"])
        for r in results:
            v=r["after"]
            if not v["lift"]:
                writer.writerow([r["k"],r["i"],round(r["x_mm"],3),round(r["y_mm"],3),round(r["yaw_deg"],3),v["reason"],v["rise_mm"],v["table"],v["bin"],v["drop"]])
    for version in ("before","after"):
        print(version,Counter(r[version]["reason"] for r in results),flush=True)

if __name__=="__main__":
    main()

