"""Vision-only evaluation of a trained configuration on the held-out test split and the subsets.

    python eval_cnn.py --config full128 [--int8]

Errors are measured in the world (mm on the table) after the full deployment chain:
CNN output -> decode -> crop px -> native px -> ray / top-face plane intersection.
Orientation error respects the 90-degree symmetry of the 2x2 brick.
Detection: confidence threshold 0.5; a detection counts as correct (TP) if it is within 10 mm
of the true centre; detections on empty scenes, or > 10 mm off, are false positives.
Writes outputs/eval/<config>[_int8]/metrics.json and predictions.csv.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from common import CONFIGS, OUT_DIR, wrap90
from data import calib, load
from model import DuploNet, decode, to_input, to_world

CONF_T = 0.5
TP_MM = 10.0


def load_model(config: str, device="cpu", ckpt="best.pt") -> DuploNet:
    m = DuploNet()
    sd = torch.load(OUT_DIR / "train" / config / ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"])
    return m.to(device).eval()


@torch.no_grad()
def predict(forward, X: np.ndarray, dev, bs=250) -> torch.Tensor:
    outs = []
    for k in range(0, len(X), bs):
        outs.append(forward(to_input(torch.from_numpy(np.array(X[k:k + bs])).to(dev))).float().cpu())
    return torch.cat(outs)


def err_stats(e: np.ndarray, prefix: str = "") -> dict:
    if len(e) == 0:
        return {}
    return {f"{prefix}mean": float(np.mean(e)), f"{prefix}median": float(np.median(e)), f"{prefix}p95": float(np.percentile(e, 95)),
            f"{prefix}max": float(np.max(e)), f"{prefix}n": int(len(e))}


def iou(a, b):
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def score_split(out: torch.Tensor, df: pd.DataFrame, cam, crop, refine: bool) -> pd.DataFrame:
    dec = decode(out, refine=refine)
    w = to_world(dec, cam, crop)
    p = df[["split", "idx", "seed", "present", "color", "lighting", "arm", "visibility", "x", "y", "yaw", "cu", "cv"]].copy()
    p["conf"] = dec["conf"]
    p["det"] = dec["conf"] >= CONF_T
    p["pred_x"], p["pred_y"], p["pred_yaw"] = w["x"], w["y"], w["yaw"]
    p["err_mm"] = 1000 * np.hypot(w["x"] - df["x"], w["y"] - df["y"])
    p["err_px"] = np.hypot(dec["u"] - df["cu"], dec["v"] - df["cv"])          # CNN-input pixels
    p["yaw_err_deg"] = np.abs(np.degrees(wrap90(w["yaw"] - df["yaw"])))
    pb = np.stack([dec["u"] - dec["w"] / 2, dec["v"] - dec["h"] / 2, dec["u"] + dec["w"] / 2, dec["v"] + dec["h"] / 2], 1)
    gb = df[["bu0", "bv0", "bu1", "bv1"]].to_numpy()
    p["iou"] = iou(pb, gb)
    p.loc[p["present"] == 0, ["err_mm", "err_px", "yaw_err_deg", "iou"]] = np.nan
    return p


def summarize_preds(p: pd.DataFrame, mm_per_px: float) -> dict:
    pos = p[p["present"] == 1]
    s = dict(err_stats(pos["err_mm"].to_numpy(), "err_mm_"), **err_stats(pos["err_px"].to_numpy(), "err_px_"))
    if len(pos):
        e = pos["err_mm"].to_numpy()
        s.update(pct_over_5mm=float(100 * np.mean(e > 5)), pct_over_10mm=float(100 * np.mean(e > 10)),
                 **err_stats(pos["yaw_err_deg"].to_numpy(), "yaw_err_deg_"),
                 iou_mean=float(pos["iou"].mean()), iou_median=float(pos["iou"].median()),
                 recall=float((pos["det"] & (pos["err_mm"] < TP_MM)).mean()), missed=int((~pos["det"]).sum()))
        for c in ("red", "blue"):
            q = pos[pos["color"] == c]
            s[c] = dict(**err_stats(q["err_mm"].to_numpy(), "err_mm_"), yaw_err_deg_mean=float(q["yaw_err_deg"].mean()),
                        pct_over_5mm=float(100 * np.mean(q["err_mm"] > 5)), recall=float((q["det"] & (q["err_mm"] < TP_MM)).mean()))
    neg = p[p["present"] == 0]
    if len(neg):
        s["false_positive_rate_empty"] = float(neg["det"].mean())
        s["conf_empty_max"] = float(neg["conf"].max())
    s["mm_per_input_px"] = mm_per_px
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--int8", action="store_true", help="integer-exact INT8 emulation (quantize.py)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ws, N = CONFIGS[a.config]
    cam, crops = calib(ws)
    crop = crops[a.config]
    dev = torch.device(a.device if not a.int8 else "cpu")
    if a.int8:
        from quantize import load_qmodel
        qm = load_qmodel(a.config)
        forward = qm.forward_float_out
    else:
        forward = load_model(a.config, dev)
    res, preds = {}, []
    for refine in (False, True):
        key = "refine3x3" if refine else "argmax"
        res[key] = {}
        for split in ("val", "test", "empty", "occlusion", "lighting"):
            X, df = load(a.config, split, mmap=True)
            t0 = time.perf_counter()
            out = predict(forward, X, dev)
            dt = time.perf_counter() - t0
            p = score_split(out, df, cam, crop, refine)
            res[key][split] = summarize_preds(p, crop.mm_per_px(cam))
            res[key][split]["batch_infer_ms_per_img"] = 1000 * dt / len(X)
            if split == "occlusion":
                pos = p[p["present"] == 1]
                for lo, hi in ((0.15, 0.4), (0.4, 0.7), (0.7, 0.96)):
                    q = pos[(pos["visibility"] >= lo) & (pos["visibility"] < hi)]
                    res[key][split][f"vis_{lo}_{hi}"] = dict(n=len(q), err_mm_median=float(q["err_mm"].median()) if len(q) else None,
                                                             recall=float((q["det"] & (q["err_mm"] < TP_MM)).mean()) if len(q) else None)
            p["decode"] = key
            preds.append(p)
        # detection precision / recall on test + empty scenes
        t = pd.concat([x for x in preds if x["decode"].iloc[0] == key and x["split"].iloc[0] in ("test", "empty")])
        tp = int((t["det"] & (t["present"] == 1) & (t["err_mm"] < TP_MM)).sum())
        fp = int((t["det"] & ((t["present"] == 0) | (t["err_mm"] >= TP_MM))).sum())
        fn = int(((~t["det"]) & (t["present"] == 1)).sum() + (t["det"] & (t["present"] == 1) & (t["err_mm"] >= TP_MM)).sum())
        res[key]["detection_test_plus_empty"] = dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                                                     conf_threshold=CONF_T, tp_radius_mm=TP_MM)
    out_dir = OUT_DIR / "eval" / (a.config + ("_int8" if a.int8 else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(preds).to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    for key in res:
        t = res[key]["test"]
        print(f"{a.config}{' INT8' if a.int8 else ''} [{key}] test: mean {t['err_mm_mean']:.3f} median {t['err_mm_median']:.3f} p95 {t['err_mm_p95']:.3f} "
              f"max {t['err_mm_max']:.3f} mm | >5mm {t['pct_over_5mm']:.1f}% >10mm {t['pct_over_10mm']:.1f}% | yaw mean {t['yaw_err_deg_mean']:.2f} deg "
              f"| IoU {t['iou_mean']:.3f} | det P/R {res[key]['detection_test_plus_empty']['precision']:.3f}/{res[key]['detection_test_plus_empty']['recall']:.3f}")


if __name__ == "__main__":
    main()
