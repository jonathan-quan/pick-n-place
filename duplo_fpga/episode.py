"""One pick-and-place episode: perceive once with the arm parked, plan, run the FSM, score it.

`perceive(env) -> (estimate | None, info)` is the only place an estimate comes from:
* oracle_perceive reads MuJoCo ground truth (oracle baseline only);
* the CNN perceiver (cnn_runtime.py) gets nothing but the rendered camera image.
Scoring afterwards uses ground truth, which is allowed for evaluation metrics.
"""
from __future__ import annotations

import math
import time

import numpy as np

from common import FPS, wrap, wrap90
from env import DuploEnv
from fsm import FSMParams, PickPlaceFSM


def oracle_perceive(env: DuploEnv):
    gt = env.ground_truth()
    if not gt["present"]:
        return None, {}
    return dict(present=True, x=gt["x"], y=gt["y"], yaw=gt["yaw"]), {}


def run_episode(env: DuploEnv, perceive, seed: int, color: str | None = None, params: FSMParams | None = None,
                lighting: str = "train", reset_kw: dict | None = None, perturb=None, on_step=None,
                settle: int = 20, step_cap: int = 1200) -> dict:
    gt = env.reset(seed=seed, color=color, lighting=lighting, **(reset_kw or {}))
    t0 = time.perf_counter()
    est, pinfo = perceive(env)
    perception_s = time.perf_counter() - t0
    fsm = PickPlaceFSM(env.model, params)
    if perturb is not None and est is not None:      # tolerance sweep: offsets in the jaw frame
        fsm.start(env.qpos(), est)
        est = perturb(est, getattr(fsm, "jaw_yaw", 0.0))
        fsm = PickPlaceFSM(env.model, params)
    plan_ok = fsm.start(env.qpos(), est)

    grasped = None
    tab = binc = 0
    steps = 0
    prev = fsm.state
    t1 = time.perf_counter()
    while not fsm.done and steps < step_cap:
        q = fsm.act(env.qpos())
        a, b = env.step(q)
        tab += a
        binc += b
        steps += 1
        if prev == "LIFT" and fsm.state != "LIFT" and grasped is None:
            grasped = bool(env.piece_pos()[2] > 0.04)
        prev = fsm.state
        if on_step is not None:
            on_step(env, fsm)
    env.hold(settle)
    control_wall_s = time.perf_counter() - t1

    r = dict(
        seed=seed, color=gt["color"], present=gt["present"], lighting=gt["lighting"],
        gt_x=gt["x"], gt_y=gt["y"], gt_yaw_deg=math.degrees(gt["yaw"]),
        plan_ok=plan_ok, final_state="DONE" if fsm.state == "DONE" else fsm.state, reason=fsm.reason,
        flags="|".join(sorted(set(getattr(fsm, "flags", []))) ),
        grasped=grasped if grasped is not None else False, success=env.success(),
        contacts_table=tab, contacts_bin=binc, collision=bool(tab + binc > 0),
        steps=steps, sim_time_s=steps / FPS, perception_ms=1000 * perception_s, control_wall_s=control_wall_s,
        grip_gap=getattr(fsm, "grip_gap", float("nan")),
        final_x=float(env.piece_pos()[0]), final_y=float(env.piece_pos()[1]), final_z=float(env.piece_pos()[2]),
    )
    if est is not None:
        ex, ey = est["x"] - gt["x"], est["y"] - gt["y"]
        r.update(est_x=est["x"], est_y=est["y"], est_yaw_deg=math.degrees(est["yaw"]),
                 err_mm=1000 * math.hypot(ex, ey),
                 yaw_err_deg=abs(math.degrees(float(wrap90(est["yaw"] - gt["yaw"])))))
        if plan_ok:
            jy = fsm.jaw_yaw
            r.update(jaw_yaw_deg=math.degrees(jy),
                     err_par_mm=1000 * (ex * math.cos(jy) + ey * math.sin(jy)),
                     err_perp_mm=1000 * (-ex * math.sin(jy) + ey * math.cos(jy)))
    r.update({f"p_{k}": v for k, v in pinfo.items() if np.isscalar(v)})
    r["outcome"] = classify(r)
    return r


def classify(r: dict) -> str:
    if r["success"]:
        return "success"
    if not r["plan_ok"]:
        return r["reason"] or "plan_rejected"
    if r["reason"] == "missed_grasp" or not r["grasped"]:
        return "missed_grasp"
    if r["reason"] == "dropped":
        return "dropped"
    if r["reason"].startswith("timeout"):
        return r["reason"]
    return "place_failed"


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    out = dict(n=n)
    if n == 0:
        return out
    def rate(key, sub=None):
        s = [r for r in rows if sub is None or sub(r)]
        return (sum(bool(r[key]) for r in s) / len(s)) if s else float("nan")
    out["success_rate"] = rate("success")
    out["grasp_rate"] = rate("grasped")
    for c in ("red", "blue"):
        out[f"success_{c}"] = rate("success", lambda r, c=c: r["color"] == c)
        out[f"n_{c}"] = sum(r["color"] == c for r in rows)
    outcomes = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    out["outcomes"] = outcomes
    out["unreachable"] = sum(r["reason"] == "unreachable" for r in rows)
    out["collision_episodes"] = sum(r["collision"] for r in rows)
    ok = [r["sim_time_s"] for r in rows if r["success"]]
    out["mean_completion_s"] = float(np.mean(ok)) if ok else float("nan")
    out["mean_control_wall_s"] = float(np.mean([r["control_wall_s"] for r in rows]))
    out["mean_perception_ms"] = float(np.mean([r["perception_ms"] for r in rows]))
    return out
