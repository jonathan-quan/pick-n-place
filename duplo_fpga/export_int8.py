"""Export the selected detector (full128) as a self-contained INT8 package for RTL work.

    python export_int8.py          -> export/full128/   (regenerated from scratch, then self-checked)

Inputs: outputs/train/full128/best.pt, outputs/quant/full128/qparams.json (quantize.py),
data/full/ (test images for the reference vectors), export_src/ (reference, checker, spec template).
Checks written to export/full128/checks.json:
  1. the NumPy reference equals the PyTorch integer emulation (quantize.QModel) bit for bit,
  2. the deployed path (reference -> 34-byte packet -> laptop decode -> world) accuracy on the
     test split and the subsets,
  3. verify_vectors.py passes on the written vectors.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch

from common import HERE, LABEL_Z, OUT_DIR, wrap90
from data import calib, load
from quantize import fold_bn, load_qmodel

CFG = "full128"
EXP = HERE / "export" / CFG
SRC = HERE / "export_src"
CH_NAMES = ["objectness", "dx", "dy", "log_w", "log_h", "cos4phi", "sin4phi", "reserved"]


def save_tensor(base, arr, bits, signed, np_dtype, R):
    """base: Path without suffix -> base.npy, base.mem (hex, two's complement), base.bin (little-endian)."""
    np.save(base.with_name(base.name + ".npy"), arr.astype(np_dtype))
    R.write_mem(base.with_name(base.name + ".mem"), arr, bits)
    arr.astype(np.dtype(np_dtype).newbyteorder("<")).tofile(base.with_name(base.name + ".bin"))


def main():
    if EXP.exists():
        shutil.rmtree(EXP)
    for d in ("weights", "vectors", "fp32"):
        (EXP / d).mkdir(parents=True)
    for f in ("reference_int8.py", "verify_vectors.py"):
        shutil.copy(SRC / f, EXP / f)
    sys.path.insert(0, str(EXP))
    import reference_int8 as R

    q = json.loads((OUT_DIR / "quant" / CFG / "qparams.json").read_text())
    cam, crops = calib("full")
    crop = crops[CFG]
    calib_d = dict(camera=cam.to_dict(), crop=crop.to_dict(cam), label_plane_z=LABEL_Z)
    (EXP / "calibration.json").write_text(json.dumps(calib_d, indent=2))

    # ------------------------------------------------------------------ parameters
    layers, qp, shapes = [], [], {"input": [128, 128, 3]}
    concat = {"w": [], "b": [], "M0": [], "shift": []}
    mmap = {"all_weights_int8.mem": {}, "all_bias_int32.mem": {}, "all_M0_uint16.mem": {}, "all_shift_uint8.mem": {}}
    H = 128
    for L in q["layers"]:
        name, k, s = L["name"], L["kernel"], L["stride"]
        p, cin, cout = k // 2, L["in_ch"], L["out_ch"]
        w = np.array(L["w_q"], dtype=np.int64).transpose(0, 2, 3, 1)           # OIHW -> [cout][ky][kx][cin]
        b = np.array(L["b_q"], dtype=np.int64)
        assert w.min() >= -127 and w.max() <= 127 and np.abs(b).max() < 2**31
        Ho = (H + 2 * p - k) // s + 1
        wd = EXP / "weights"
        save_tensor(wd / f"{name}_w", w, 8, True, np.int8, R)
        save_tensor(wd / f"{name}_b", b, 32, True, np.int32, R)
        files = dict(weights_npy=f"weights/{name}_w.npy", weights_mem=f"weights/{name}_w.mem", weights_bin=f"weights/{name}_w.bin",
                     bias_npy=f"weights/{name}_b.npy", bias_mem=f"weights/{name}_b.mem", bias_bin=f"weights/{name}_b.bin")
        requant = L["M0"] is not None
        for key, arr in (("w", w.ravel()), ("b", b)):
            fname = "all_weights_int8.mem" if key == "w" else "all_bias_int32.mem"
            mmap[fname][name] = dict(offset=sum(len(x) for x in concat[key]), count=int(arr.size))
            concat[key].append(arr)
        entry = dict(name=name, type="conv2d", kernel=k, stride=s, pad=p, in_shape=[H, H, cin], out_shape=[Ho, Ho, cout],
                     in_ch=cin, out_ch=cout, macs=Ho * Ho * k * k * cin * cout,
                     weights=dict(dtype="int8", shape=[cout, k, k, cin], layout="[cout][ky][kx][cin]", count=int(w.size)),
                     bias=dict(dtype="int32", count=cout), requant=requant, files=files)
        qe = dict(name=name, input_scale=L["in_scale"], weight_scale_per_cout=L["w_scale"], acc_scale_per_cout=L["acc_scale"])
        if requant:
            M0 = np.array(L["M0"], dtype=np.int64)
            sh = np.array(L["shift"], dtype=np.int64)
            assert M0.min() >= 2**14 and M0.max() < 2**15
            save_tensor(wd / f"{name}_M0", M0, 16, False, np.uint16, R)
            save_tensor(wd / f"{name}_shift", sh, 8, False, np.uint8, R)
            files.update(M0_npy=f"weights/{name}_M0.npy", M0_mem=f"weights/{name}_M0.mem", shift_npy=f"weights/{name}_shift.npy", shift_mem=f"weights/{name}_shift.mem")
            for key, arr, fname in (("M0", M0, "all_M0_uint16.mem"), ("shift", sh, "all_shift_uint8.mem")):
                mmap[fname][name] = dict(offset=sum(len(x) for x in concat[key]), count=int(arr.size))
                concat[key].append(arr)
            real = np.array(L["acc_scale"]) / L["out_scale"]
            fixed = M0 / 2.0**sh
            entry.update(activation="ReLU (the clamp at 0 in requantisation)",
                         output=dict(dtype="uint8", scale=L["out_scale"], zero_point=0),
                         requant_formula="y = clamp((acc*M0[c] + 2^(shift[c]-1)) >> shift[c], 0, 255), >> arithmetic")
            qe.update(output_scale=L["out_scale"], output_zero_point=0, M0=M0.tolist(), shift=sh.tolist(),
                      real_multiplier=real.tolist(), fixed_multiplier=fixed.tolist(),
                      max_rel_error=float(np.max(np.abs(fixed - real) / real)))
            shapes[f"{name}_out"] = [Ho, Ho, cout]
        else:
            entry.update(activation="none", output=dict(dtype="int32 accumulator (bias included)"))
            qe.update(output="int32 accumulator; laptop dequantises f[c] = acc[c] * acc_scale[c]")
        shapes[f"{name}_acc"] = [Ho, Ho, cout]
        layers.append(entry)
        qp.append(qe)
        H = Ho
    for key, fname, bits in (("w", "all_weights_int8.mem", 8), ("b", "all_bias_int32.mem", 32), ("M0", "all_M0_uint16.mem", 16), ("shift", "all_shift_uint8.mem", 8)):
        R.write_mem(EXP / "weights" / fname, np.concatenate(concat[key]), bits)
    (EXP / "weights" / "memory_map.json").write_text(json.dumps(mmap, indent=2))

    head_scale = q["layers"][-1]["acc_scale"]
    n_w = sum(L["weights"]["count"] for L in layers)
    n_b = sum(L["bias"]["count"] for L in layers)
    n_rq = sum(L["out_ch"] for L in layers if L["requant"])
    cfg = dict(
        name="duplo_fpga full128 Duplo-brick detector", config=CFG, source_checkpoint="outputs/train/full128/best.pt",
        calibration_method=q["method"],
        input=dict(shape=[128, 128, 3], dtype="uint8", layout="HWC, RGB, row-major", scale=1 / 255, zero_point=0,
                   wire_order="row 0: (x0 R,G,B), (x1 R,G,B), ...; then row 1 ...; 49,152 bytes",
                   preprocessing=dict(crop_u0=crop.u0, crop_v0=crop.v0, crop_size=crop.size, outside_frame=0,
                                      resize="cv2.resize INTER_AREA to 128x128 (OpenCV 4.13)", source="640x480 RGB top camera")),
        layers=layers,
        output=dict(grid=[16, 16], stride=8, channels=8, dtype="int32", channel_names=CH_NAMES),
        head_dequant=dict(acc_scale=head_scale, channel_names=CH_NAMES, note="f[c] = acc[c] * acc_scale[c] (laptop side)"),
        best_cell_rule="argmax of head channel 0 (signed int32) over the 16x16 grid; ties -> first in raster order (row i, then column j)",
        presence_rule="present if acc0 >= 0 (sigmoid(f0) >= 0.5)",
        packet=dict(bytes=34, python_struct="<BB8i", byte_order="little-endian",
                    fields=[dict(bytes="0", name="i", type="uint8"), dict(bytes="1", name="j", type="uint8")] +
                           [dict(bytes=f"{2 + 4 * c}-{5 + 4 * c}", name=f"acc[i,j,{c}] ({CH_NAMES[c]})", type="int32 two's complement") for c in range(8)]),
        decode=dict(u="8*(j + f1)", v="8*(i + f2)", w="8*exp(f3)", h="8*exp(f4)", phi="atan2(f6, f5)/4",
                    native="u_n = u*size/128 + u0, v_n = v*size/128 + v0", world="ray-plane intersection at z = label_plane_z"),
        totals=dict(weights=n_w, biases=n_b, requant_channels=n_rq, macs=sum(L["macs"] for L in layers),
                    int8_parameter_bytes=dict(weights_int8=n_w, biases_int32=4 * n_b, M0_uint16=2 * n_rq, shift_uint8=n_rq,
                                              total=n_w + 4 * n_b + 3 * n_rq),
                    laptop_side_float_constants="8 head acc_scale (float64) + camera/crop calibration"),
    )
    (EXP / "model_config.json").write_text(json.dumps(cfg, indent=2))
    (EXP / "quant_params.json").write_text(json.dumps(dict(scheme="per-channel symmetric int8 weights; per-tensor uint8 activations, zero point 0; int32 bias/accumulators; "
                                                                 "fixed-point requantisation M0 (15-bit) / 2^shift", input_scale=1 / 255, input_zero_point=0,
                                                           calibration=q["method"], layers=qp), indent=2))

    # ------------------------------------------------------------------ fp32 reference
    shutil.copy(OUT_DIR / "train" / CFG / "best.pt", EXP / "fp32" / "best.pt")
    sd = torch.load(OUT_DIR / "train" / CFG / "best.pt", map_location="cpu", weights_only=False)["model"]
    folded = fold_bn(sd)
    names = ["conv1", "conv2", "conv3", "conv4", "head"]
    np.savez(EXP / "fp32" / "folded_fp32.npz", **{f"{n}_w_OIHW": W.astype(np.float32) for n, (W, _, _) in zip(names, folded)},
             **{f"{n}_b": b.astype(np.float32) for n, (_, b, _) in zip(names, folded)})

    # ------------------------------------------------------------------ vectors
    m = R.Int8Model(EXP)
    vec = []
    for split, idxs in (("test", range(14)), ("empty", range(2)), ("lighting", range(2)), ("occlusion", range(2))):
        X, df = load(CFG, split, mmap=True)
        for i in idxs:
            r = df.iloc[i]
            vec.append((f"{split}{i}", np.array(X[i]), dict(source=f"data/full split={split} idx={i} seed={int(r.seed)}", present=bool(r.present),
                                                              color=r.color, x=float(r.x), y=float(r.y), yaw=float(r.yaw), visibility=float(r.visibility))))
    rng = np.random.default_rng(0)
    vec.append(("zeros", np.zeros((128, 128, 3), np.uint8), dict(source="synthetic: all-zero image")))
    vec.append(("full255", np.full((128, 128, 3), 255, np.uint8), dict(source="synthetic: all-255 image")))
    vec.append(("random", rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), dict(source="synthetic: uniform random bytes, numpy seed 0")))
    index = []
    for n, (name, img, meta) in enumerate(vec):
        d = EXP / "vectors" / f"v{n:02d}_{name}"
        d.mkdir()
        res = m.run(img)
        R.write_mem(d / "input.mem", img, 8)
        cv2.imwrite(str(d / "input.png"), img[:, :, ::-1])
        arrays = {"input": img.astype(np.uint8)}
        for L in layers:
            R.write_mem(d / f"{L['name']}_acc.mem", res[f"{L['name']}_acc"], 32)
            arrays[f"{L['name']}_acc"] = res[f"{L['name']}_acc"].astype(np.int32)
            if L["requant"]:
                R.write_mem(d / f"{L['name']}_out.mem", res[f"{L['name']}_out"], 8)
                arrays[f"{L['name']}_out"] = res[f"{L['name']}_out"].astype(np.uint8)
        (d / "packet.bin").write_bytes(res["packet"])
        (d / "packet.hex").write_text(res["packet"].hex(" ") + "\n")
        np.savez_compressed(d / "tensors.npz", **arrays)
        dec = R.decode_packet(res["packet"], m.cfg)
        wd = R.input_px_to_world(dec["u"], dec["v"], dec["phi"], calib_d)
        exp = dict(name=d.name, **meta, best_cell=list(res["best_cell"]), packet_hex=res["packet"].hex(" "),
                   decoded={k: (float(v) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in dec.items()},
                   world=dict(x=wd["x"], y=wd["y"], yaw=wd["yaw"]))
        if meta.get("present"):
            exp["error_mm"] = 1000 * math.hypot(wd["x"] - meta["x"], wd["y"] - meta["y"])
            exp["yaw_error_deg"] = abs(math.degrees(float(wrap90(wd["yaw"] - meta["yaw"]))))
        (d / "expected.json").write_text(json.dumps(exp, indent=2))
        index.append(exp)
    (EXP / "vectors" / "index.json").write_text(json.dumps(dict(tensor_shapes=shapes, vectors=index), indent=2))

    # ------------------------------------------------------------------ checks
    qm = load_qmodel(CFG)
    checks = {}
    n_imgs = n_equal_head = n_equal_all = 0
    perf = {}
    for split in ("test", "empty", "lighting", "occlusion"):
        X, df = load(CFG, split, mmap=True)
        errs, yerrs, det = [], [], []
        for s0 in range(0, len(X), 100):
            xb = np.array(X[s0:s0 + 100])
            acc_t, acts_t = qm.forward_int(torch.from_numpy(xb).permute(0, 3, 1, 2).double(), collect=True)
            for k in range(len(xb)):
                res = m.run(xb[k])
                n_imgs += 1
                same_head = np.array_equal(res["head_acc"], acc_t[k].permute(1, 2, 0).numpy())
                n_equal_head += same_head
                n_equal_all += same_head and all(np.array_equal(res[f"conv{l + 1}_out"], acts_t[l][k].permute(1, 2, 0).numpy()) for l in range(4))
                dec = R.decode_packet(res["packet"], m.cfg)
                det.append(dec["present"])
                r = df.iloc[s0 + k]
                if r.present:
                    wd = R.input_px_to_world(dec["u"], dec["v"], dec["phi"], calib_d)
                    errs.append(1000 * math.hypot(wd["x"] - r.x, wd["y"] - r.y))
                    yerrs.append(abs(math.degrees(float(wrap90(wd["yaw"] - r.yaw)))))
        e = np.array(errs)
        perf[split] = dict(n=len(X), detected=int(np.sum(det)))
        if len(e):
            perf[split].update(err_mm_mean=float(e.mean()), err_mm_median=float(np.median(e)), err_mm_p95=float(np.percentile(e, 95)),
                               err_mm_max=float(e.max()), pct_over_5mm=float(100 * np.mean(e > 5)), pct_over_10mm=float(100 * np.mean(e > 10)),
                               yaw_err_deg_mean=float(np.mean(yerrs)), yaw_err_deg_max=float(np.max(yerrs)))
    checks["numpy_reference_vs_torch_integer_emulation"] = dict(images=n_imgs, head_acc_identical=n_equal_head, all_layers_identical=n_equal_all)
    checks["deployed_path_accuracy"] = perf
    v = subprocess.run([sys.executable, "verify_vectors.py"], cwd=EXP, capture_output=True, text=True)
    checks["verify_vectors"] = dict(exit_code=v.returncode, output=v.stdout.strip())
    (EXP / "checks.json").write_text(json.dumps(checks, indent=2))

    # ------------------------------------------------------------------ SPEC.md
    ic = json.loads((OUT_DIR / "gate2" / "int8_check.json").read_text())[CFG]["layers"]
    lt = ["| Layer | Input (H×W×C) | Output | Kernel / stride / pad | Weights | Biases | MACs | Output type |", "|---|---|---|---|---|---|---|---|"]
    for L in layers:
        o = "uint8, scale %.6g" % L["output"]["scale"] if L["requant"] else "int32 accumulator"
        lt.append(f"| {L['name']} | {'×'.join(map(str, L['in_shape']))} | {'×'.join(map(str, L['out_shape']))} | {L['kernel']}×{L['kernel']} / {L['stride']} / {L['pad']} | "
                  f"{L['weights']['count']:,} | {L['bias']['count']} | {L['macs']:,} | {o} |")
    t = cfg["totals"]
    lt.append(f"| **total** | | | | **{t['weights']:,}** | **{t['biases']}** | **{t['macs']:,}** | |")
    lt.append(f"\nINT8 parameter bytes: {t['int8_parameter_bytes']['weights_int8']:,} (weights) + {t['int8_parameter_bytes']['biases_int32']} (int32 biases) + "
              f"{t['int8_parameter_bytes']['M0_uint16']} (M0) + {t['int8_parameter_bytes']['shift_uint8']} (shift) = **{t['int8_parameter_bytes']['total']:,} bytes**.")
    M0s = np.concatenate([np.array(x["M0"]) for x in qp if "M0" in x])
    shs = np.concatenate([np.array(x["shift"]) for x in qp if "shift" in x])
    hs = "| ch | name | acc_scale |\n|---|---|---|\n" + "\n".join(f"| {c} | {CH_NAMES[c]} | {head_scale[c]:.9e} |" for c in range(8))
    wt = ["| Layer | Dot-product length | Max abs. accumulator on 1,000 test images | Bits needed (signed) | Worst-case bound | Bits (signed) | Max abs. bias (bits) |", "|---|---|---|---|---|---|---|"]
    for x in ic:
        wt.append(f"| {x['layer']} | {x['dot_len']} | {x['max_abs_acc_test']:,} | {x['bits_needed_test']} | {x['worst_case_bound']:,} | {x['bits_worst_case']} | {x['max_abs_bias_q']:,} ({x['bits_bias']}) |")
    wt.append("\nWorst case = dot length × 255 × 127 + max |bias|. A 32-bit accumulator always suffices; 25 bits is the tight bound. "
              "The requantisation product acc × M0 needs at most 25 + 16 = 41 bits signed (fits a DSP48E1 25×18 multiplier and its 48-bit adder).")
    vt = ["| Vector | Source | Brick | Best cell | Packet present | Decoded error (mm) | Orientation error (deg) |", "|---|---|---|---|---|---|---|"]
    for e in index:
        vt.append(f"| {e['name']} | {e['source']} | {e.get('color', '–')} | {tuple(e['best_cell'])} | {e['decoded']['present']} | "
                  f"{e['error_mm']:.3f} | {e['yaw_error_deg']:.2f} |" if "error_mm" in e else
                  f"| {e['name']} | {e['source']} | {e.get('color', '–')} | {tuple(e['best_cell'])} | {e['decoded']['present']} | – | – |")
    spec = (SRC / "SPEC_template.md").read_text(encoding="utf-8")
    rep = {"{{U0}}": str(crop.u0), "{{V0}}": str(crop.v0), "{{SIZE}}": str(crop.size), "{{LABEL_Z}}": f"{LABEL_Z}", "{{FPX}}": f"{cam.f:.4f}",
           "{{LAYER_TABLE}}": "\n".join(lt), "{{M0_RANGE}}": f"M0 in [{M0s.min()}, {M0s.max()}] (all in [2^14, 2^15)), shift in [{shs.min()}, {shs.max()}]",
           "{{HEAD_SCALES}}": hs, "{{EXAMPLE_PACKET}}": index[0]["packet_hex"], "{{WIDTH_TABLE}}": "\n".join(wt), "{{VECTOR_TABLE}}": "\n".join(vt)}
    for k, v in rep.items():
        spec = spec.replace(k, v)
    assert "{{" not in spec
    (EXP / "SPEC.md").write_text(spec, encoding="utf-8")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
