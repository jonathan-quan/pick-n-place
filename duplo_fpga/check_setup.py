"""Setup checks (run before anything else):

1. The camera model in camera.py matches MuJoCo's renderer: for every pixel near the brick, a ray
   cast with mj_ray along our unprojected direction must hit the brick exactly where the
   segmentation render shows the brick (IoU and mismatch count).
2. pixel -> world -> pixel round trip.
3. The park pose keeps the arm out of the camera's view of both spawn areas.
4. Writes outputs/calibration.json and annotated sample images to outputs/setup/.

    .\\.venv\\Scripts\\python.exe check_setup.py           (uses duplo_vla's venv; see README)
"""
from __future__ import annotations

import json
import math

import cv2
import mujoco
import numpy as np

from camera import PinholeCamera, make_crop, save_calibration
from common import CONFIGS, LABEL_Z, OUT_DIR, READY_Q, WORKSPACES
from env import DuploEnv


def ray_mask(env: DuploEnv, cam: PinholeCamera, box) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    u0, v0, u1, v1 = box
    mask = np.zeros((v1 - v0, u1 - u0), bool)
    geomid = np.zeros(1, np.int32)
    piece = set(env.piece_geoms.tolist())
    for j, v in enumerate(range(v0, v1)):
        for i, u in enumerate(range(u0, u1)):
            p = cam.unproject(np.array([u + 0.5, v + 0.5]), z=0.0)
            vec = p - cam.pos
            vec /= np.linalg.norm(vec)
            mujoco.mj_ray(env.model, env.data, cam.pos, vec, None, 1, -1, geomid)
            mask[j, i] = int(geomid[0]) in piece
    return mask, box


def main():
    out = OUT_DIR / "setup"
    out.mkdir(parents=True, exist_ok=True)
    env = DuploEnv("full", render=True)
    cam = env.camera
    nom = PinholeCamera.nominal()
    report = dict(
        cam_pos_err_m=float(np.abs(cam.pos - nom.pos).max()), cam_R_err=float(np.abs(cam.R - nom.R).max()),
        f_px=cam.f, native_mm_per_px_at_label_plane=cam.mm_per_px(),
    )
    calib = save_calibration(cam, OUT_DIR / "calibration.json")
    report["crops"] = calib["crops"]

    # ---- 1 + 2: projection model vs renderer
    ious, mism, rt, cdiff = [], [], [], []
    for k in range(12):
        gt = env.reset(seed=900 + k, color=["red", "blue"][k % 2], lighting="fixed", arm="park")
        vis = env.masks()["visible"]
        ys, xs = np.nonzero(vis)
        box = (xs.min() - 3, ys.min() - 3, xs.max() + 4, ys.max() + 4)
        rm, _ = ray_mask(env, cam, box)
        seg = vis[box[1]:box[3], box[0]:box[2]]
        inter, uni = np.logical_and(rm, seg).sum(), np.logical_or(rm, seg).sum()
        ious.append(inter / uni)
        mism.append(int(np.logical_xor(rm, seg).sum()))
        cr = np.array(np.nonzero(rm)).mean(1)
        cs = np.array(np.nonzero(seg)).mean(1)
        cdiff.append(cr - cs)          # (dv, du) centroid shift, native px
        uv = cam.project([gt["x"], gt["y"], LABEL_Z])
        back = cam.unproject(uv, LABEL_Z)
        rt.append(float(np.hypot(back[0] - gt["x"], back[1] - gt["y"])))
    report.update(ray_vs_seg_iou_min=float(min(ious)), ray_vs_seg_iou_mean=float(np.mean(ious)),
                  ray_vs_seg_mismatch_px_max=int(max(mism)), roundtrip_err_m_max=float(max(rt)),
                  ray_minus_seg_centroid_px_mean_dv_du=np.mean(cdiff, 0).round(4).tolist(),
                  ray_minus_seg_centroid_px_maxabs=float(np.abs(cdiff).max()))

    # ---- 3: park pose vs spawn areas
    env.reset(seed=1, lighting="fixed", arm="park", empty=True)
    arm = env.masks()["arm"]
    rgb_park = env.render_rgb()
    # distance (in the brick-top plane) from every arm pixel to the spawn area of brick centres;
    # must exceed the brick half-diagonal (22.5 mm) so the parked arm never covers a brick
    vs, us = np.nonzero(arm)
    pts = cam.unproject(np.stack([us + 0.5, vs + 0.5], -1), LABEL_Z)[:, :2]
    park = {}
    for name, ws in WORKSPACES.items():
        b = ws.boundary(2000)[::4]
        dmin = np.min(np.linalg.norm(pts[:, None, :] - b[None, :, :], axis=2), axis=1).min()
        inside = int(sum(ws.contains(p) for p in pts))
        park[name] = dict(arm_px_inside=inside, min_dist_mm=round(1000 * float(dmin), 1),
                          clear_of_brick_mm=round(1000 * float(dmin) - 22.5, 1))
    report["park_arm_vs_spawn_area"] = park

    # ---- 4: annotated images
    for arm_pose, q in (("park", None), ("ready", READY_Q)):
        env.reset(seed=3, color="red", lighting="fixed", arm=arm_pose)
        img = env.render_rgb()[:, :, ::-1].copy()
        for name, ws in WORKSPACES.items():
            poly = cam.project(np.c_[ws.boundary(400), np.full(1600, LABEL_Z)])
            col = (0, 200, 0) if name == "full" else (0, 200, 255)
            pts = np.round(poly).astype(np.int32)
            for seg in np.split(pts, 4):
                cv2.polylines(img, [seg], False, col, 1)
        for key in CONFIGS:
            c = make_crop(cam, key)
            if key.endswith("128"):
                col = (0, 200, 0) if c.workspace == "full" else (0, 200, 255)
                cv2.rectangle(img, (c.u0, c.v0), (c.u0 + c.size, c.v0 + c.size), col, 1)
        cv2.imwrite(str(out / f"scene_{arm_pose}.png"), img)
    for key in CONFIGS:
        c = make_crop(cam, key)
        cv2.imwrite(str(out / f"crop_{key}.png"), c.apply(rgb_park)[:, :, ::-1])
    (out / "check_setup.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    env.close()


if __name__ == "__main__":
    main()
