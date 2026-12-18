"""End-to-end evaluation: camera -> CNN -> pixel-to-world -> IK -> FSM -> SO-101, on unseen scenes.

    python eval_e2e.py --config full128 --precision fp32 --episodes 100

Scenes: seeds SEED_BASE["e2e"] (never used for training, validation or test), 50 red / 50 blue,
random reachable position and yaw, fixed bin and camera. One CNN inference with the arm parked,
then the whole sequence on that estimate (no re-perception, no retries).
The same scenes are also run with the oracle (ground-truth) estimate for comparison.
Ground truth is used only for scoring.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from cnn_runtime import CNNPerceiver
from common import COLOR_NAMES, CONFIGS, OUT_DIR, SEED_BASE, WS_SEED_OFFSET
from env import DuploEnv
from episode import oracle_perceive, run_episode, summarize
from fsm import FSMParams
from oracle_eval import write_rows

POS_TOL_MM = 10.0     # measured grasp tolerance (tolerance_sweep.py, centred grasp)
YAW_TOL_DEG = 35.0


def attribute(r: dict) -> str:
    """Most likely cause of a failed episode (ground truth used for scoring only)."""
    if r["success"]:
        return "success"
    if not r["plan_ok"]:
        if r["reason"] == "no_object":
            return "missed_detection"
        return "plan_" + r["reason"]
    if r.get("err_mm", 0) > POS_TOL_MM:
        return "cnn_localization"
    if r.get("yaw_err_deg", 0) > YAW_TOL_DEG:
        return "orientation"
    return "grasp_or_controller"


def cnn_latency(p: CNNPerceiver, env: DuploEnv, n=200) -> dict:
    env.reset(seed=123, lighting="fixed")
    rgb = env.render_rgb()
    for _ in range(10):
        p.infer(rgb)
    t = [p.infer(rgb)[1] for _ in range(n)]
    return {k: float(np.median([x[k] for x in t])) for k in ("preprocess_ms", "cnn_ms", "decode_ms")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--precision", default="fp32", choices=["fp32", "int8"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--decode", default="auto", choices=["auto", "argmax", "refine3x3"],
                    help="auto = whichever had the lower VALIDATION mean error in eval_cnn.py")
    ap.add_argument("--pipeline", default="torch", choices=["torch", "packet"],
                    help="packet = the deployed path: INT8 reference -> 34-byte best-cell packet -> laptop decode (full128 only)")
    ap.add_argument("--seed-start", type=int, default=0, help="first scene index (Gate 2 used 0..99)")
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    a = ap.parse_args()
    if a.pipeline == "packet":
        assert a.config == "full128"
        a.precision, a.decode = "int8", "argmax"
    if a.decode == "auto":
        m = json.loads((OUT_DIR / "eval" / a.config / "metrics.json").read_text())
        a.decode = min(("argmax", "refine3x3"), key=lambda d: m[d]["val"]["err_mm_mean"])
    a.refine = a.decode == "refine3x3"
    ws, N = CONFIGS[a.config]
    env = DuploEnv(ws, render=True)
    params = FSMParams(workspace=ws)
    if a.pipeline == "packet":
        from packet_runtime import PacketPerceiver
        p = PacketPerceiver()
    else:
        p = CNNPerceiver(a.config, a.precision, refine=a.refine, device="cpu")
    seeds = [SEED_BASE["e2e"] + WS_SEED_OFFSET[ws] + a.seed_start + i for i in range(a.episodes)]
    t0 = time.time()
    rows, orows = [], []
    for i, s in enumerate(seeds):
        c = COLOR_NAMES[i % 2]
        r = run_episode(env, p.perceive, seed=s, color=c, params=params, lighting="train")
        r["cause"] = attribute(r)
        rows.append(r)
        o = run_episode(env, oracle_perceive, seed=s, color=c, params=params, lighting="train")
        orows.append(o)
    lat_cpu = cnn_latency(p, env)
    lat_gpu = None
    if a.precision == "fp32" and a.pipeline == "torch" and torch.cuda.is_available():
        pg = CNNPerceiver(a.config, "fp32", refine=a.refine, device="cuda")
        lat_gpu = cnn_latency(pg, env)
    s = summarize(rows)
    errs = np.array([r["err_mm"] for r in rows if "err_mm" in r])
    yerr = np.array([r["yaw_err_deg"] for r in rows if "yaw_err_deg" in r])
    causes = {}
    for r in rows:
        causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    s.update(config=a.config, precision=a.precision, pipeline=a.pipeline, seed_start=a.seed_start,
             decode="refine3x3" if a.refine else "argmax", episodes=a.episodes,
             wall_s=time.time() - t0, causes=causes,
             detections=int(sum(r["plan_ok"] or r["reason"] != "no_object" for r in rows)),
             incorrect_center_gt_5mm=int((errs > 5).sum()), incorrect_center_gt_10mm=int((errs > POS_TOL_MM).sum()),
             orientation_err_gt_35deg=int((yerr > YAW_TOL_DEG).sum()),
             perception_err_mm=dict(mean=float(errs.mean()), median=float(np.median(errs)), p95=float(np.percentile(errs, 95)), max=float(errs.max())),
             perception_yaw_err_deg=dict(mean=float(yerr.mean()), max=float(yerr.max())),
             missed_grasps=int(sum((not r["grasped"]) and r["plan_ok"] for r in rows)),
             motion_planning_failures=int(sum((not r["plan_ok"]) and r["reason"] in ("unreachable", "collision_risk", "outside_workspace") for r in rows)),
             cnn_latency_cpu_ms=lat_cpu, cnn_latency_gpu_ms=lat_gpu,
             oracle_same_scenes=summarize(orows))
    out = OUT_DIR / "e2e" / f"{a.config}_{a.precision}{a.tag}"
    write_rows(rows, out / "episodes.csv")
    write_rows(orows, out / "oracle_episodes.csv")
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(f"{a.config} {a.precision}: success {s['success_rate']:.2%} (red {s['success_red']:.2%}, blue {s['success_blue']:.2%}), "
          f"grasp {s['grasp_rate']:.2%}, causes {causes}, oracle {s['oracle_same_scenes']['success_rate']:.2%}, "
          f"err mean {s['perception_err_mm']['mean']:.2f} max {s['perception_err_mm']['max']:.2f} mm, CNN cpu {lat_cpu['cnn_ms']:.2f} ms")


if __name__ == "__main__":
    main()
