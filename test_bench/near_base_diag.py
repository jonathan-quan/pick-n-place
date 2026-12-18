"""Why does ReachFSM miss near the base? Step-by-step log of one episode (110 mm rule off).

    python near_base_diag.py [--x 134 --y 8 --yaw 1.4]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "duplo_fpga"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SIM), str(HERE)]

import mujoco                                                 # noqa: E402
import numpy as np                                            # noqa: E402
import reach_fsm                                              # noqa: E402
from common import PAN_AXIS_XY, WORKSPACES, Workspace, wrap   # noqa: E402
from env import DuploEnv                                      # noqa: E402
from fsm import FSMParams                                     # noqa: E402
from ik import grasp_rotation                                 # noqa: E402

WORKSPACES["anywhere"] = Workspace("anywhere", 0.0, 2.0, -180.0, 180.0)


def contacts(env):
    m, d = env.model, env.data
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or "world"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or "world"
        if {n1, n2} != {"world", "base"}:
            out.append(f"{n1}-{n2}")
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=134)
    ap.add_argument("--y", type=float, default=8)
    ap.add_argument("--yaw", type=float, default=1.4)
    ap.add_argument("--sideways", action="store_true", help="force the jaw axis tangential (sideways), like the arm-lab demo")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    reach_fsm.R_MIN = 0.0
    if a.sideways:
        orig = reach_fsm.ReachFSM._jaw_for
        reach_fsm.ReachFSM._jaw_for = lambda self, c, yaw, tilt: orig(self, c, yaw, max(tilt, 1e-6))
    env = DuploEnv("full", render=False)
    gt = env.reset(seed=1, color="red", lighting="fixed", arm="park", xy=(a.x / 1000, a.y / 1000), yaw=math.radians(a.yaw))
    fsm = reach_fsm.ReachFSM(env.model, FSMParams(workspace="anywhere"))
    ok = fsm.start(env.qpos(), dict(present=True, x=gt["x"], y=gt["y"], yaw=gt["yaw"]))
    print("plan", ok, fsm.reason, fsm.grasp_plan, "jaw_yaw", round(math.degrees(fsm.jaw_yaw), 1))
    print("q_grasp (deg)", np.degrees(fsm.plan["q_grasp"]).round(1) if ok else None)
    print("limits lo", np.degrees(fsm.ik.lo).round(1), "hi", np.degrees(fsm.ik.hi).round(1))
    steps = 0
    while not fsm.done and steps < 600:
        q = env.qpos()
        cmd = fsm.act(q)
        s = fsm.state
        if s in ("APPROACH", "ALIGN", "DESCEND", "CLOSE", "LIFT") or (s == "FAILED" and fsm.st < 3):
            tcp, Rm = fsm.ik.fk(q[:5])
            goal = fsm._grasp_xy()
            yaw_meas = math.atan2(Rm[1, 0], Rm[0, 0])
            xy = PAN_AXIS_XY + fsm.c_r * np.array([math.cos(fsm.c_th), math.sin(fsm.c_th)])
            R = grasp_rotation(xy, fsm.c_yaw, fsm._lean(fsm.c_r, fsm.c_z, s in ("ALIGN", "DESCEND", "CLOSE", "LIFT")))
            _, pe, re = fsm.ik.solve(fsm.q_cmd, np.array([xy[0], xy[1], fsm.c_z]), R, iters=200)
            if not a.quiet and (steps % 6 == 0 or s == "FAILED"):
                print(f"{steps:4d} {s:9s} st {fsm.st:3d}  tcp-goal {1000 * np.linalg.norm(tcp[:2] - goal):5.1f} mm  "
                      f"z {1000 * tcp[2]:5.1f} (cmd {1000 * fsm.c_z:5.1f})  yaw err {math.degrees(abs(wrap(yaw_meas - fsm.jaw_yaw))):5.1f}  "
                      f"IK(cmd pose) pe {1000 * pe:5.2f} mm re {math.degrees(re):5.2f} deg  "
                      f"|cmd-meas| {math.degrees(np.abs(cmd[:5] - q[:5]).max()):5.1f} deg  "
                      f"q {np.degrees(q[:5]).round(0)}  grip {math.degrees(q[5]):5.1f}")
                print("       per-joint cmd-meas (deg)", np.degrees(cmd[:5] - q[:5]).round(1), " contacts:", contacts(env))
        env.step(cmd)
        steps += 1
    env.hold(20)
    print("result", fsm.reason or "ok", "flags", fsm.flags, "success", env.success())


if __name__ == "__main__":
    main()
