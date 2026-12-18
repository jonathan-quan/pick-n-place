"""Grasp tolerance: how wrong can the object estimate be before pick-and-place fails?

The oracle estimate is perturbed in the jaw frame of the planned grasp:
  par  = along the jaw opening axis (+ = towards the moving jaw, i.e. the fixed jaw lands closer to the brick)
  perp = across it (along the finger pads)
  yaw  = orientation error
and the full episode is run. Gives the error budget the CNN must meet (in mm and degrees).

    python tolerance_sweep.py --workspace full --params "{}" --tag default
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time

import numpy as np

from common import COLOR_NAMES, OUT_DIR, SEED_BASE, WS_SEED_OFFSET
from oracle_eval import write_rows

_ENV = None
_WS = None


def _init(ws):
    global _ENV, _WS
    from env import DuploEnv
    _ENV = DuploEnv(ws, render=False)
    _WS = ws


def _run(job):
    sweep, value, i, seed, color, dpar, dperp, dyaw, params_kw = job
    from episode import oracle_perceive, run_episode
    from fsm import FSMParams

    def perturb(est, jy):
        e = dict(est)
        e["x"] += dpar * math.cos(jy) - dperp * math.sin(jy)
        e["y"] += dpar * math.sin(jy) + dperp * math.cos(jy)
        e["yaw"] += dyaw
        return e

    r = run_episode(_ENV, oracle_perceive, seed=seed, color=color, params=FSMParams(workspace=_WS, **params_kw), perturb=perturb)
    r.update(sweep=sweep, value=value, i=i, dpar_mm=1000 * dpar, dperp_mm=1000 * dperp, dyaw_deg=math.degrees(dyaw))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="full")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pk = json.loads(a.params)
    base = SEED_BASE["tolerance"] + WS_SEED_OFFSET[a.workspace]
    jobs = []
    rng = np.random.default_rng(0)
    for v in range(-16, 17, 2):                     # mm
        for i in range(a.n):
            jobs.append(("par", v, i, base + i, COLOR_NAMES[i % 2], v / 1000, 0.0, 0.0, pk))
            jobs.append(("perp", v, i, base + i, COLOR_NAMES[i % 2], 0.0, v / 1000, 0.0, pk))
    for v in range(-40, 41, 5):                     # deg
        for i in range(a.n):
            jobs.append(("yaw", v, i, base + i, COLOR_NAMES[i % 2], 0.0, 0.0, math.radians(v), pk))
    for v in (0, 2, 4, 6, 8, 10, 12, 14):           # mm, random direction
        for i in range(a.n):
            ang = rng.uniform(0, 2 * math.pi)
            jobs.append(("radial", v, i, base + i, COLOR_NAMES[i % 2], v / 1000 * math.cos(ang), v / 1000 * math.sin(ang), 0.0, pk))
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.workspace,)) as pool:
        rows = pool.map(_run, jobs, chunksize=8)
    out = OUT_DIR / "tolerance" / f"{a.workspace}_{a.tag}"
    write_rows(rows, out / "trials.csv")
    table = {}
    for r in rows:
        table.setdefault(r["sweep"], {}).setdefault(r["value"], []).append(r["success"])
    summ = {s: {str(v): float(np.mean(x)) for v, x in sorted(d.items())} for s, d in table.items()}
    # widest symmetric band (around 0) where success >= 98 %
    band = {}
    for s, d in summ.items():
        vals = sorted((int(v), p) for v, p in d.items())
        ok = {v for v, p in vals if p >= 0.98}
        lo = 0
        while -(lo + (5 if s == "yaw" else 2)) in ok:
            lo += 5 if s == "yaw" else 2
        hi = 0
        while (hi + (5 if s == "yaw" else 2)) in ok:
            hi += 5 if s == "yaw" else 2
        band[s] = dict(neg=-lo, pos=hi)
    res = dict(workspace=a.workspace, params=pk, n_per_point=a.n, success=summ, band_98pct=band, wall_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
