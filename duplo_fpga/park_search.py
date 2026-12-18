"""Search a park pose that keeps the arm AND its shadow out of the camera's view of the spawn area.

Score = pixels inside the (dilated) full spawn area where the image with the arm differs from
the image with the arm hidden, summed over a few lighting draws. Poses that touch the table or
bin are rejected. Prints the best candidates; the chosen one goes into common.PARK_Q.
"""
from __future__ import annotations

import itertools
import math

import cv2
import mujoco
import numpy as np

from common import LABEL_Z, WORKSPACES
from env import DuploEnv


def spawn_region(env: DuploEnv, grow_m: float) -> np.ndarray:
    cam, ws = env.camera, WORKSPACES["full"]
    H, W = cam.height, cam.width
    vv, uu = np.mgrid[0:H, 0:W]
    pts = cam.unproject(np.stack([uu + 0.5, vv + 0.5], -1).reshape(-1, 2), LABEL_Z)[:, :2]
    inside = np.array([ws.contains(p, margin=grow_m) for p in pts]).reshape(H, W)
    return inside


def main():
    env = DuploEnv("full", render=True)
    region = spawn_region(env, grow_m=0.0225 + 0.010)
    m, d = env.model, env.data
    seeds = [11, 12, 13, 14]
    # reference images with the arm hidden, one per lighting draw
    ref = []
    for s in seeds:
        env.reset(seed=s, empty=True, lighting="train", arm="park")
        env.renderer.update_scene(d, camera=env.cam_id, scene_option=env._opt_noarm)
        ref.append(env.renderer.render().astype(np.int16))
    results = []
    grid = itertools.product([-1.90, -1.70], np.linspace(-1.74, 0.0, 8), np.linspace(-0.6, 1.69, 8), np.linspace(-1.6, 1.6, 7))
    for pan, lift, elbow, wrist in grid:
        q = np.array([pan, lift, elbow, wrist, 0.0, 0.4])
        d.qpos[env.jnt_qadr] = q
        mujoco.mj_forward(m, d)
        if any(a + b for a, b in [env._arm_contacts()]):
            continue
        # every arm geom must stay above the table
        if np.min(d.geom_xpos[list(env._arm_moving), 2]) < 0.02:
            continue
        score = 0
        for s, r in zip(seeds, ref):
            env.reset(seed=s, empty=True, lighting="train", arm_q=q)
            img = env.render_rgb().astype(np.int16)
            diff = np.abs(img - r).max(-1) > 6
            score += int(np.logical_and(diff, region).sum())
        tcp = d.site_xpos[env.tcp_site].copy()
        results.append((score, q.round(3).tolist(), tcp.round(3).tolist()))
    results.sort(key=lambda x: x[0])
    for r in results[:12]:
        print(r)
    best = np.array(results[0][1])
    env.reset(seed=11, color="red", lighting="train", arm_q=best)
    img = env.render_rgb()[:, :, ::-1].copy()
    img[region & ~np.zeros_like(region)] = (0.7 * img[region] + 0.3 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.imwrite("outputs/setup/park_best.png", img)


if __name__ == "__main__":
    main()
