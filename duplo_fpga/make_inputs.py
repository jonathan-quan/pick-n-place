"""Build CNN input tensors from the kept native renders (no re-rendering).

    python make_inputs.py --workspace full      # full128, full160, full192 from the same PNGs
    python make_inputs.py --workspace narrow    # narrow128

Each PNG is read once and cropped/resized for every configuration of that workspace
(camera.CropSpec.apply: fixed square crop, zero padding outside the sensor, cv2 INTER_AREA).
Writes data/<ws>/inputs/<config>/<split>.npy (uint8, n x N x N x 3, RGB) and a label-check
contact sheet per configuration to outputs/gate2/label_check_<config>.png.
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import CONFIGS, DATA_DIR, OUT_DIR
from data import calib, crop_labels, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="full")
    ap.add_argument("--configs", nargs="*", default=None, help="default: all configs of this workspace")
    a = ap.parse_args()
    ws = a.workspace
    keys = a.configs or [k for k, (w, _) in CONFIGS.items() if w == ws]
    cam, crops = calib(ws)
    df = labels(ws)
    root = DATA_DIR / ws
    t0 = time.time()
    for split in df["split"].unique():
        sdf = df[df["split"] == split].sort_values("idx")
        files = [root / f for f in sdf["file"]]

        def load_one(p):
            rgb = cv2.imread(str(p), cv2.IMREAD_COLOR)[:, :, ::-1]
            return [crops[k].apply(rgb) for k in keys]

        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(load_one, files))
        for j, k in enumerate(keys):
            arr = np.stack([r[j] for r in res])
            p = root / "inputs" / k / f"{split}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, arr)
        print(f"{split}: {len(files)} images -> {keys}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- label check: draw the transformed labels on the CNN inputs
    out = OUT_DIR / "gate2"
    out.mkdir(parents=True, exist_ok=True)
    for k in keys:
        x = np.load(root / "inputs" / k / "train.npy", mmap_mode="r")
        lab = crop_labels(df[df["split"] == "train"].sort_values("idx").reset_index(drop=True), crops[k])
        occ_x = np.load(root / "inputs" / k / "occlusion.npy", mmap_mode="r")
        occ = crop_labels(df[df["split"] == "occlusion"].sort_values("idx").reset_index(drop=True), crops[k])
        tiles = []
        for imgs, lb, idxs in ((x, lab, range(12)), (occ_x, occ, range(4))):
            for i in idxs:
                im = np.ascontiguousarray(imgs[i][:, :, ::-1])
                big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                r = lb.iloc[i]
                c = (r.cu * 3, r.cv * 3)
                cv2.rectangle(big, (int(r.bu0 * 3), int(r.bv0 * 3)), (int(r.bu1 * 3), int(r.bv1 * 3)), (0, 255, 0), 1)
                cv2.circle(big, (int(round(c[0])), int(round(c[1]))), 3, (0, 255, 255), -1)
                for q in range(4):          # the 4 symmetric orientations
                    ang = r.phi90 + q * math.pi / 2
                    L = 0.5 * max(r.bw, r.bh) * 3
                    cv2.line(big, (int(c[0]), int(c[1])), (int(c[0] + L * math.cos(ang)), int(c[1] + L * math.sin(ang))), (255, 0, 255), 1)
                cv2.putText(big, f"{r.split}{int(r.idx)} vis{r.visibility:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(big)
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]
        cv2.imwrite(str(out / f"label_check_{k}.png"), np.vstack(rows))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
