"""Reachability of the spawn area: run the FSM's plan-time checks (workspace, IK at hover and
grasp height, joint limits, grasp-pose collision with table/bin) on a dense polar grid covering
each workspace, at several brick yaws. Every allowed spawn position must plan.

    python reach_check.py
"""
from __future__ import annotations

import json
import math

import numpy as np

from common import OUT_DIR, PAN_AXIS_XY, PARK_Q, WORKSPACES
from env import DuploEnv
from fsm import FSMParams, PickPlaceFSM


def main():
    report = {}
    for name, ws in WORKSPACES.items():
        env = DuploEnv(name, render=False)
        q0 = PARK_Q.copy()
        n = fails = 0
        worst = []
        lim = 0
        for r in np.linspace(ws.r_min, ws.r_max, 14):
            for th in np.radians(np.linspace(ws.th_min_deg, ws.th_max_deg, 26)):
                xy = PAN_AXIS_XY + r * np.array([math.cos(th), math.sin(th)])
                if env.near_bin(xy, 0.0225 + 0.030):
                    continue
                for yaw in np.radians(np.arange(0, 90, 11.25)):
                    fsm = PickPlaceFSM(env.model, FSMParams(workspace=name))
                    ok = fsm.start(q0, dict(x=xy[0], y=xy[1], yaw=yaw))
                    n += 1
                    lim += "at_joint_limit" in fsm.flags
                    if not ok:
                        fails += 1
                        worst.append(dict(r=round(r, 4), th_deg=round(math.degrees(th), 1), yaw_deg=round(math.degrees(yaw), 1), reason=fsm.reason))
        report[name] = dict(poses_checked=n, plan_failures=fails, at_joint_limit=lim, failures=worst[:20])
        print(name, report[name]["poses_checked"], "poses,", fails, "plan failures,", lim, "at a joint limit")
    (OUT_DIR / "oracle").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "oracle" / "reach_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
