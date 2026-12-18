"""Collect every Gate 2 result into tables + plots (all numbers read from result files).

    python gate2_report.py   -> outputs/gate2/tables.md, outputs/gate2/*.png, outputs/gate2/gate2_results.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import CONFIGS, HERE, OUT_DIR

sys.path.append(str(HERE / ".pydeps"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

G2 = OUT_DIR / "gate2"
KEYS = list(CONFIGS)
TARGET_MEAN, TARGET_P95, TARGET_SUCCESS = 2.0, 5.0, 0.95


def j(p):
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    hw = j(G2 / "hw_estimates.json")
    R = {}
    for k in KEYS:
        R[k] = dict(train=j(OUT_DIR / "train" / k / "summary.json"), eval=j(OUT_DIR / "eval" / k / "metrics.json"),
                    eval8=j(OUT_DIR / "eval" / f"{k}_int8" / "metrics.json"), e2e=j(OUT_DIR / "e2e" / f"{k}_fp32" / "summary.json"),
                    e2e8=j(OUT_DIR / "e2e" / f"{k}_int8" / "summary.json"), q=j(OUT_DIR / "quant" / k / "qparams.json"), hw=hw[k])
    dec = {k: ("argmax" if R[k]["eval"] is None or R[k]["eval"]["argmax"]["val"]["err_mm_mean"] <= R[k]["eval"]["refine3x3"]["val"]["err_mm_mean"] else "refine3x3") for k in KEYS}
    L = []
    P = L.append

    # ---------------------------------------------------------------- accuracy
    P("### Localization accuracy on the 1,000-image test split (FP32, measured)\n")
    P("| Config | mm / input px | Mean (mm) | Median | p95 | Max | > 5 mm | > 10 mm | Mean (px) | Orientation mean / p95 / max (deg) | Box IoU | Det. precision / recall | Decode |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in KEYS:
        e = R[k]["eval"]
        if e is None:
            continue
        t, d = e[dec[k]]["test"], e[dec[k]]["detection_test_plus_empty"]
        P(f"| {k} | {t['mm_per_input_px']:.2f} | {t['err_mm_mean']:.3f} | {t['err_mm_median']:.3f} | {t['err_mm_p95']:.3f} | {t['err_mm_max']:.3f} | "
          f"{t['pct_over_5mm']:.1f} % | {t['pct_over_10mm']:.1f} % | {t['err_px_mean']:.3f} | {t['yaw_err_deg_mean']:.2f} / {t['yaw_err_deg_p95']:.2f} / {t['yaw_err_deg_max']:.2f} | "
          f"{t['iou_mean']:.3f} | {d['precision']:.3f} / {d['recall']:.3f} | {dec[k]} |")
    P("")
    P("### Red vs blue (test split, FP32)\n")
    P("| Config | Red mean / p95 / max (mm) | Blue mean / p95 / max (mm) | Red orient. mean (deg) | Blue orient. mean (deg) | Red > 5 mm | Blue > 5 mm |")
    P("|---|---|---|---|---|---|---|")
    for k in KEYS:
        e = R[k]["eval"]
        if e is None:
            continue
        t = e[dec[k]]["test"]
        r, b = t["red"], t["blue"]
        P(f"| {k} | {r['err_mm_mean']:.3f} / {r['err_mm_p95']:.3f} / {r['err_mm_max']:.3f} | {b['err_mm_mean']:.3f} / {b['err_mm_p95']:.3f} / {b['err_mm_max']:.3f} | "
          f"{r['yaw_err_deg_mean']:.2f} | {b['yaw_err_deg_mean']:.2f} | {r['pct_over_5mm']:.1f} % | {b['pct_over_5mm']:.1f} % |")
    P("")
    P("### Robustness subsets (FP32; not used for training or model selection)\n")
    P("| Config | Empty scenes: false detections | Empty: max confidence | Arm occlusion (15–95 % visible): median / p95 (mm), recall | Occl. 15–40 % visible: median (mm), recall | Shifted lighting: mean / p95 / max (mm) |")
    P("|---|---|---|---|---|---|")
    for k in KEYS:
        e = R[k]["eval"]
        if e is None:
            continue
        s = e[dec[k]]
        em, oc, li = s["empty"], s["occlusion"], s["lighting"]
        lo = oc.get("vis_0.15_0.4", {})
        P(f"| {k} | {em['false_positive_rate_empty'] * 200:.0f} / 200 | {em['conf_empty_max']:.3f} | {oc['err_mm_median']:.2f} / {oc['err_mm_p95']:.2f}, {oc['recall']:.2%} | "
          f"{fmt(lo.get('err_mm_median'))}, {fmt(lo.get('recall'), 2)} (n={lo.get('n')}) | {li['err_mm_mean']:.3f} / {li['err_mm_p95']:.3f} / {li['err_mm_max']:.3f} |")
    P("")

    # ---------------------------------------------------------------- robot
    P("### Pick-and-place, 100 unseen scenes per config (50 red / 50 blue), one CNN shot with the arm parked (measured)\n")
    P("| Config | Precision | Success | Red | Blue | Grasp success | Missed grasps | Centre error > 10 mm | Orientation > 35° | Planning failures | Oracle on same scenes | Avg completion (s, sim) | Failure causes |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in KEYS:
        for prec, key in (("FP32", "e2e"), ("INT8", "e2e8")):
            s = R[k][key]
            if s is None:
                continue
            causes = ", ".join(f"{c}: {n}" for c, n in sorted(s["causes"].items()) if c != "success") or "none"
            P(f"| {k} | {prec} | {s['success_rate']:.0%} | {s['success_red']:.0%} | {s['success_blue']:.0%} | {s['grasp_rate']:.0%} | {s['missed_grasps']} | "
              f"{s['incorrect_center_gt_10mm']} | {s['orientation_err_gt_35deg']} | {s['motion_planning_failures']} | {s['oracle_same_scenes']['success_rate']:.0%} | "
              f"{s['mean_completion_s']:.2f} | {causes} |")
    P("")

    # ---------------------------------------------------------------- fp32 vs int8
    P("### FP32 vs INT8 (post-training quantisation, integer-exact emulation; test split)\n")
    P("| Config | Calibration | FP32 mean / p95 / max (mm) | INT8 mean / p95 / max (mm) | FP32 orient. mean (deg) | INT8 orient. mean (deg) | FP32 P&P | INT8 P&P |")
    P("|---|---|---|---|---|---|---|---|")
    for k in KEYS:
        e, e8 = R[k]["eval"], R[k]["eval8"]
        if e is None or e8 is None:
            continue
        a, b = e[dec[k]]["test"], e8[dec[k]]["test"]
        s, s8 = R[k]["e2e"], R[k]["e2e8"]
        P(f"| {k} | {R[k]['q']['method'] if R[k]['q'] else '–'} | {a['err_mm_mean']:.3f} / {a['err_mm_p95']:.3f} / {a['err_mm_max']:.3f} | "
          f"{b['err_mm_mean']:.3f} / {b['err_mm_p95']:.3f} / {b['err_mm_max']:.3f} | {a['yaw_err_deg_mean']:.2f} | {b['yaw_err_deg_mean']:.2f} | "
          f"{s['success_rate']:.0%} | {(f'{s8['success_rate']:.0%}') if s8 else '–'} |")
    P("")

    # ---------------------------------------------------------------- training
    P("### Training (measured on the RTX 5060 Laptop GPU; identical settings for every config)\n")
    P("| Config | Total training time | Epochs run (best) | Mean epoch | Mean step | Samples / s | GPU util. (mean, whole GPU) | GPU memory used (max, whole GPU) | PyTorch peak alloc. | Checkpoint size |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for k in KEYS:
        t = R[k]["train"]
        if t is None:
            continue
        P(f"| {k} | {t['total_train_s']:.0f} s | {t['epochs_run']} ({t['best_epoch']}) | {t['mean_epoch_s']:.2f} s | {t['mean_step_ms']:.1f} ms | "
          f"{t['mean_samples_per_s']:.0f} | {t['gpu_util_mean_pct']:.0f} % | {t['gpu_mem_used_max_mib']:.0f} MiB | {t['torch_max_allocated_mib']:.0f} MiB | {t['checkpoint_bytes'] / 1024:.1f} KiB |")
    t0 = R[KEYS[0]]["train"]
    if t0:
        p = t0["params"]
        P(f"\nParameters (identical for every config, the network is fully convolutional): **{p['trainable_params']:,} trainable** "
          f"({p['conv_weights']:,} conv weights + {p['bn_affine']} BN scale/shift + {p['head_bias']} head biases; plus {p['bn_running_stats']} BN running statistics). "
          f"**Deployed after BN folding: {p['deployed_params_total']:,}** = {p['deployed_weights']:,} weights + {p['deployed_biases']} biases.\n")

    # ---------------------------------------------------------------- hardware
    P("### Hardware estimates per config (THEORETICAL — computed, not synthesised)\n")
    P("| Config | MACs / inference | INT8 weights | Bias + quant. metadata | Activations: input / act1 / act2 / act3 / act4 (bytes) | Peak ping-pong pair | BRAM18 (of 100): A full buffers / B streamed input / C line-buffered | Ideal latency, 64 PE | 64 PE at 50 % util. | 8×8 mapping example | UART image (1 Mbaud) | Image + compute + result |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in KEYS:
        h = R[k]["hw"]
        a = h["activation_bytes_int8"]
        m = h["array_mapping_example"]["8x8"]
        P(f"| {k} | {h['total_macs']:,} | {h['weight_bytes_int8']:,} B | {h['metadata_total_bytes']:,} B | {a['input']:,} / {a['act1']:,} / {a['act2']:,} / {a['act3']:,} / {a['act4']:,} | "
          f"{h['peak_pingpong_bytes']:,} B | {h['bram18_total_A']} / {h['bram18_total_B']} / {h['bram18_total_C']} | {h['perf']['64']['ideal_latency_ms']:.3f} ms | "
          f"{h['perf']['64']['latency_ms']['50pct']:.3f} ms | {m['latency_ms']:.3f} ms ({m['utilization']:.0%} util.) | {h['uart']['image_tx_ms']:.0f} ms | "
          f"{h['uart']['end_to_end_ms_64pe_50pct_argmax_result']:.0f} ms |")
    P("")
    k0 = KEYS[1]
    P(f"#### Compute-only performance at 100 MHz (THEORETICAL), per PE count\n")
    P("| Config | PEs | Peak GMAC/s | Ideal cycles | Ideal latency | Latency at 75 / 50 / 25 % util. | Compute-only FPS at 100 / 75 / 50 / 25 % |")
    P("|---|---|---|---|---|---|---|")
    for k in KEYS:
        if k == "narrow128":
            continue
        for Pn, pf in R[k]["hw"]["perf"].items():
            l, f = pf["latency_ms"], pf["fps_compute_only"]
            P(f"| {k} | {Pn} | {pf['peak_gmac_s']:.1f} | {pf['ideal_cycles']:,} | {pf['ideal_latency_ms']:.3f} ms | {l['75pct']:.3f} / {l['50pct']:.3f} / {l['25pct']:.3f} ms | "
              f"{f['100pct']:.0f} / {f['75pct']:.0f} / {f['50pct']:.0f} / {f['25pct']:.0f} |")
    P("\n(narrow128 has exactly the same workload as full128.)\n")

    # ---------------------------------------------------------------- selection
    sel_rows = []
    for k in KEYS:
        e, s = R[k]["eval"], R[k]["e2e"]
        if e is None or s is None:
            continue
        t = e[dec[k]]["test"]
        e8, s8 = R[k]["eval8"], R[k]["e2e8"]
        ok = t["err_mm_mean"] < TARGET_MEAN and t["err_mm_p95"] < TARGET_P95 and s["success_rate"] >= TARGET_SUCCESS
        ok8 = None
        if e8 is not None and s8 is not None:
            t8 = e8[dec[k]]["test"]
            ok8 = t8["err_mm_mean"] < TARGET_MEAN and t8["err_mm_p95"] < TARGET_P95 and s8["success_rate"] >= TARGET_SUCCESS
        sel_rows.append(dict(config=k, workspace=CONFIGS[k][0], input=CONFIGS[k][1], meets_fp32=ok, meets_int8=ok8))
    P("### Targets (mean < 2 mm, p95 < 5 mm, pick-and-place ≥ 95 %)\n")
    P("| Config | Workspace | Input | Meets targets, FP32 | Meets targets, INT8 |")
    P("|---|---|---|---|---|")
    for r in sel_rows:
        P(f"| {r['config']} | {r['workspace']} | {r['input']} | {'yes' if r['meets_fp32'] else 'NO'} | {'–' if r['meets_int8'] is None else ('yes' if r['meets_int8'] else 'NO')} |")
    cands = [r for r in sel_rows if r["meets_fp32"] and r["meets_int8"] is not False]
    cands.sort(key=lambda r: (r["input"], 0 if r["workspace"] == "full" else 1))
    choice = cands[0]["config"] if cands else None
    P(f"\nSelection rule (from the Gate 2 brief): lowest input resolution that meets all three targets in FP32 and INT8; full workspace preferred at equal resolution. **Result: {choice}**\n")
    (G2 / "tables.md").write_text("\n".join(L), encoding="utf-8")
    (G2 / "gate2_results.json").write_text(json.dumps(dict(selection=choice, decode=dec, rows=sel_rows), indent=2))

    # ---------------------------------------------------------------- plots
    colors = dict(narrow128="#1b9e77", full128="#d95f02", full160="#7570b3", full192="#e7298a")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k in KEYS:
        f = OUT_DIR / "train" / k / "log.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        ax[0].plot(d["epoch"], d["train_loss"], color=colors[k], label=f"{k} train")
        ax[0].plot(d["epoch"], d["val_loss"], color=colors[k], ls="--", label=f"{k} val")
        ax[1].plot(d["epoch"], d["val_mean_mm"], color=colors[k], label=f"{k} mean")
        ax[1].plot(d["epoch"], d["val_p95_mm"], color=colors[k], ls=":", label=f"{k} p95")
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].set_title("Training and validation loss"); ax[0].legend(fontsize=7, ncol=2)
    ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation localisation error (mm)"); ax[1].axhline(2, color="k", lw=0.6); ax[1].axhline(5, color="k", lw=0.6, ls=":")
    ax[1].set_title("Validation error (solid mean, dotted p95)"); ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(G2 / "training_curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for k in KEYS:
        f = OUT_DIR / "eval" / k / "predictions.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        e = np.sort(d[(d["split"] == "test") & (d["decode"] == dec[k])]["err_mm"].to_numpy())
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=colors[k], label=k)
    for x in (2, 5, 10):
        ax.axvline(x, color="k", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("centre error on the table (mm), test split"); ax.set_ylabel("fraction of images ≤ error"); ax.set_title("Localisation error CDF (FP32)")
    ax.legend(); fig.tight_layout(); fig.savefig(G2 / "error_cdf.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(KEYS))
    m32 = [R[k]["eval"][dec[k]]["test"]["err_mm_mean"] if R[k]["eval"] else np.nan for k in KEYS]
    p32 = [R[k]["eval"][dec[k]]["test"]["err_mm_p95"] if R[k]["eval"] else np.nan for k in KEYS]
    m8 = [R[k]["eval8"][dec[k]]["test"]["err_mm_mean"] if R[k]["eval8"] else np.nan for k in KEYS]
    p8 = [R[k]["eval8"][dec[k]]["test"]["err_mm_p95"] if R[k]["eval8"] else np.nan for k in KEYS]
    ax.bar(x - 0.3, m32, 0.2, label="FP32 mean"); ax.bar(x - 0.1, m8, 0.2, label="INT8 mean")
    ax.bar(x + 0.1, p32, 0.2, label="FP32 p95"); ax.bar(x + 0.3, p8, 0.2, label="INT8 p95")
    ax.set_xticks(x, KEYS); ax.set_ylabel("mm"); ax.set_title("Test localisation error, FP32 vs INT8"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(G2 / "fp32_vs_int8.png", dpi=130); plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
