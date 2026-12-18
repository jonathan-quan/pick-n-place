"""Near-base check: ReachFSM with the 110 mm "too close to the base" rule switched off.

Runs the 15 near-base spots from arm_lab.py (63-108 mm from the shoulder axis), 3 brick angles
each, the same way as reach_sweep.py (arm parked, true brick pose as the estimate, 20 settle
steps, env.success()). Single process so an open arm-lab window stays real time.

    python near_base_test.py [--r-min 0]
Writes selftest_out/near_base_test.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "duplo_fpga"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SIM), str(HERE)]

import numpy as np                                            # noqa: E402
import reach_fsm                                              # noqa: E402
from arm_lab import NEAR_BASE_MM                              # noqa: E402
from common import BRICK_H, COLOR_NAMES, PAN_AXIS_XY, WORKSPACES, Workspace   # noqa: E402
from env import DuploEnv                                      # noqa: E402
from episode import classify                                  # noqa: E402
from fsm import FSMParams                                     # noqa: E402

WORKSPACES["anywhere"] = Workspace("anywhere", 0.0, 2.0, -180.0, 180.0)   # analysis only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-min", type=float, default=0.0, help="replacement for the 110 mm rule (m)")
    a = ap.parse_args()
    reach_fsm.R_MIN = a.r_min
    env = DuploEnv("full", render=False)
    rng = np.random.default_rng(5)
    rows = []
    for k, (xm, ym) in enumerate(NEAR_BASE_MM):
        for i in range(3):
            yaw = float(rng.uniform(-math.pi / 4, math.pi / 4))
            gt = env.reset(seed=8_700_000 + 3 * k + i, color=COLOR_NAMES[(k + i) % 2], lighting="fixed", arm="park",
                           xy=(xm / 1000, ym / 1000), yaw=yaw)
            if math.hypot(gt["x"] - xm / 1000, gt["y"] - ym / 1000) > 0.003 or gt["tilt"] > 5 or gt["z"] > BRICK_H / 2 + 0.003:
                rows.append(dict(x=xm, y=ym, yaw_deg=math.degrees(yaw), outcome="blocked", success=False))
                continue
            fsm = reach_fsm.ReachFSM(env.model, FSMParams(workspace="anywhere"))
            plan_ok = fsm.start(env.qpos(), dict(present=True, x=gt["x"], y=gt["y"], yaw=gt["yaw"]))
            grasped, prev, steps, states = None, fsm.state, 0, []
            while not fsm.done and steps < 1200:
                env.step(fsm.act(env.qpos()))
                steps += 1
                if prev == "LIFT" and fsm.state != "LIFT" and grasped is None:
                    grasped = bool(env.piece_pos()[2] > 0.04)
                if fsm.state != prev:
                    states.append(fsm.state)
                prev = fsm.state
            env.hold(20)
            r = dict(success=env.success(), plan_ok=plan_ok, reason=fsm.reason, grasped=bool(grasped))
            plan = fsm.grasp_plan or {}
            row = dict(x=xm, y=ym, r_mm=round(1000 * math.hypot(gt["x"] - PAN_AXIS_XY[0], gt["y"] - PAN_AXIS_XY[1])),
                       yaw_deg=round(math.degrees(yaw), 1), outcome=classify(r), success=r["success"], reason=fsm.reason,
                       flags=list(fsm.flags), states=states, plan=plan, brick_end_mm=[round(1000 * v, 1) for v in env.piece_pos()])
            rows.append(row)
            print(f"({xm:4d}, {ym:4d}) r {row['r_mm']:4d}  yaw {row['yaw_deg']:6.1f}  {row['outcome']:18s} reason {fsm.reason}  "
                  f"grasp_z {plan.get('grasp_z')}  hover {plan.get('hover_z')}  flags {','.join(fsm.flags)}  states {'>'.join(states)}", flush=True)
    ok = sum(r["success"] for r in rows)
    print(f"near-base spots, 110 mm rule off (r_min {1000 * a.r_min:.0f} mm): {ok}/{len(rows)} picked and placed")
    out = HERE / "selftest_out" / "near_base_test.json"
    out.write_text(json.dumps(dict(r_min=a.r_min, rows=rows), indent=1))


if __name__ == "__main__":
    main()
