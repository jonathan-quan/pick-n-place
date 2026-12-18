"""Oracle baseline: the FSM + IK controller fed MuJoCo ground-truth brick poses.

    python oracle_eval.py --workspace full --trials 200
    python oracle_eval.py --workspace narrow --trials 200

Balanced red/blue (alternating), seeds from SEED_BASE["oracle"] (never used elsewhere).
Writes outputs/oracle/<workspace>/trials.csv and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path

from common import COLOR_NAMES, OUT_DIR, SEED_BASE, WS_SEED_OFFSET

_ENV = None
_WS = None


def _init(ws: str):
    global _ENV, _WS
    from env import DuploEnv
    _ENV = DuploEnv(ws, render=False)
    _WS = ws


def _run(args):
    i, seed, color, params_kw = args
    from episode import oracle_perceive, run_episode
    from fsm import FSMParams
    params = FSMParams(workspace=_WS, **params_kw)
    r = run_episode(_ENV, oracle_perceive, seed=seed, color=color, params=params, lighting="train")
    r["trial"] = i
    return r


def run_trials(ws: str, n: int, seed_base: int, params_kw: dict | None = None, workers: int = 8) -> list[dict]:
    jobs = [(i, seed_base + WS_SEED_OFFSET[ws] + i, COLOR_NAMES[i % 2], params_kw or {}) for i in range(n)]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(ws,)) as pool:
        rows = pool.map(_run, jobs, chunksize=4)
    return sorted(rows, key=lambda r: r["trial"])


def write_rows(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    from episode import summarize
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="full", choices=["full", "narrow"])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--params", default="{}", help="JSON overrides for FSMParams")
    a = ap.parse_args()
    t0 = time.time()
    rows = run_trials(a.workspace, a.trials, SEED_BASE["oracle"], json.loads(a.params), a.workers)
    out = OUT_DIR / "oracle" / (a.workspace + a.tag)
    write_rows(rows, out / "trials.csv")
    s = summarize(rows)
    s.update(workspace=a.workspace, params=json.loads(a.params), wall_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    fails = [r for r in rows if not r["success"]]
    for r in fails[:20]:
        print({k: r.get(k) for k in ("trial", "seed", "color", "outcome", "reason", "flags", "gt_x", "gt_y", "gt_yaw_deg", "grip_gap", "final_z")})


if __name__ == "__main__":
    main()
