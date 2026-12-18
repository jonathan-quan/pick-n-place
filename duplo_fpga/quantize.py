"""Post-training INT8 quantisation with an integer-exact reference implementation.

    python quantize.py --config full128            # fold BN, calibrate, save qparams, check vs FP32

Scheme (chosen to be simple in RTL):
* Input  : the uint8 RGB pixels themselves. The FP32 network sees x/255, so s_in = 1/255, zero point 0.
* Weights: BN folded into each conv; symmetric per-output-channel INT8 in [-127, 127],
           s_w[c] = max|W_c| / 127.
* Bias   : INT32, b_q[c] = round(b[c] / (s_x * s_w[c]))  (s_x = scale of that layer's input).
* Act.   : after ReLU, UNSIGNED 8-bit [0, 255], zero point 0 (so zero padding stays exactly 0),
           one scale per tensor, s_a = calibrated range / 255.
* MAC    : uint8 x int8 products, INT32 accumulation (needs <= 25 bits, see hw_estimates.py).
* Requant (conv1..conv4): y = clamp((acc * M0[c] + 2^(sh[c]-1)) >> sh[c], 0, 255),
           M0[c] in [2^14, 2^15) (15-bit unsigned), M0 / 2^sh ~= s_x * s_w[c] / s_a.
           acc (25 bit) x M0 (16 bit signed) fits one DSP48E1 (25 x 18).  ReLU is the clamp at 0.
* Head   : no requantisation; the INT32 accumulator is the output. The host dequantises
           out[c] = acc[c] * s_x * s_w[c]. (Decoding needs only the argmax cell, so the FPGA
           could also send just that cell.)

The integer forward pass runs torch conv2d in float64 on integer-valued tensors: every partial
sum is an integer below 2^53, so the result is bit-exact.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from common import CONFIGS, OUT_DIR
from data import load
from model import CH, OUT_CH

LAYERS = [("conv1", "bn1", 2), ("conv2", "bn2", 2), ("conv3", "bn3", 2), ("conv4", "bn4", 1)]
M_BITS = 15


def fold_bn(sd: dict) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Returns [(W (out,in,k,k), b (out,), stride)] for conv1..conv4 + head, BN folded, float64."""
    layers = []
    for conv, bn, stride in LAYERS:
        W = sd[f"{conv}.weight"].double().numpy()
        g, beta = sd[f"{bn}.weight"].double().numpy(), sd[f"{bn}.bias"].double().numpy()
        mu, var = sd[f"{bn}.running_mean"].double().numpy(), sd[f"{bn}.running_var"].double().numpy()
        a = g / np.sqrt(var + 1e-5)
        layers.append((W * a[:, None, None, None], beta - mu * a, stride))
    layers.append((sd["head.weight"].double().numpy(), sd["head.bias"].double().numpy(), 1))
    return layers


def float_forward(layers, x: torch.Tensor, collect=False):
    """BN-folded FP64 forward; x float in [0,1]. Optionally returns post-ReLU activations."""
    acts = []
    for i, (W, b, s) in enumerate(layers):
        x = F.conv2d(x, torch.from_numpy(W), torch.from_numpy(b), stride=s, padding=W.shape[-1] // 2)
        if i < len(layers) - 1:
            x = F.relu(x)
            acts.append(x)
    return (x, acts) if collect else x


def quant_multiplier(m: float) -> tuple[int, int]:
    """m > 0 -> (M0, sh) with M0 in [2^14, 2^15), m ~= M0 / 2^sh."""
    sh = int(math.floor(math.log2((2**M_BITS - 1) / m)))
    M0 = int(round(m * 2**sh))
    if M0 >= 2**M_BITS:
        sh -= 1
        M0 = int(round(m * 2**sh))
    return M0, sh


class QModel:
    def __init__(self, q: dict):
        self.q = q
        self.W = [torch.from_numpy(np.asarray(L["w_q"], dtype=np.float64)) for L in q["layers"]]
        self.B = [torch.from_numpy(np.asarray(L["b_q"], dtype=np.float64)) for L in q["layers"]]
        self.M0 = [torch.tensor(L["M0"], dtype=torch.int64) if L["M0"] is not None else None for L in q["layers"]]
        self.SH = [torch.tensor(L["shift"], dtype=torch.int64) if L["shift"] is not None else None for L in q["layers"]]
        self.stride = [L["stride"] for L in q["layers"]]
        self.out_scale = torch.tensor(q["layers"][-1]["acc_scale"], dtype=torch.float64)

    def forward_int(self, x_u8: torch.Tensor, collect=False):
        """x_u8: (B,3,H,W) integer-valued. Returns head INT32 accumulators (int64 tensor)."""
        x = x_u8.double()
        acts = []
        for i in range(len(self.W)):
            acc = F.conv2d(x, self.W[i], self.B[i], stride=self.stride[i], padding=self.W[i].shape[-1] // 2)
            acc = acc.round().to(torch.int64)                    # already integral; round() guards fp noise
            if self.M0[i] is None:
                return (acc, acts) if collect else acc
            m0, sh = self.M0[i].view(1, -1, 1, 1), self.SH[i].view(1, -1, 1, 1)
            y = torch.bitwise_right_shift(acc * m0 + torch.bitwise_left_shift(torch.ones_like(sh), sh - 1), sh)
            y = y.clamp(0, 255)
            acts.append(y)
            x = y.double()

    def forward_float_out(self, x01: torch.Tensor) -> torch.Tensor:
        """Same interface as the FP32 model: x float in [0,1] -> dequantised head output (float32)."""
        x_u8 = (x01.cpu().double() * 255).round()
        acc = self.forward_int(x_u8)
        return (acc.double() * self.out_scale.view(1, -1, 1, 1)).float()


def calibrate(config: str, ckpt="best.pt", n_calib=512, method="p99.99") -> dict:
    sd = torch.load(OUT_DIR / "train" / config / ckpt, map_location="cpu", weights_only=False)["model"]
    layers = fold_bn(sd)
    X, _ = load(config, "train", mmap=True)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(X), n_calib, replace=False))
    x = torch.from_numpy(np.ascontiguousarray(X[idx])).permute(0, 3, 1, 2).double() / 255
    _, acts = float_forward(layers, x, collect=True)
    ranges = []
    for a in acts:
        v = a.flatten().numpy()
        if method == "max":
            r = float(v.max())
        else:
            r = float(np.percentile(v, float(method[1:])))
        ranges.append(max(r, 1e-6))
    s_x = 1.0 / 255
    q = dict(config=config, method=method, n_calib=n_calib, input=dict(scale=s_x, zero_point=0, dtype="uint8"), layers=[])
    for i, (W, b, stride) in enumerate(layers):
        s_w = np.maximum(np.abs(W).reshape(W.shape[0], -1).max(1), 1e-12) / 127.0
        w_q = np.clip(np.round(W / s_w[:, None, None, None]), -127, 127).astype(np.int64)
        acc_scale = s_x * s_w
        b_q = np.round(b / acc_scale).astype(np.int64)
        L = dict(name=["conv1", "conv2", "conv3", "conv4", "head"][i], stride=stride, kernel=int(W.shape[-1]),
                 in_ch=int(W.shape[1]), out_ch=int(W.shape[0]), in_scale=s_x, w_scale=s_w.tolist(), acc_scale=acc_scale.tolist(),
                 w_q=w_q.tolist(), b_q=b_q.tolist())
        if i < len(acts):
            s_a = ranges[i] / 255.0
            mm = [quant_multiplier(float(s_x * s_w[c] / s_a)) for c in range(len(s_w))]
            L.update(out_scale=s_a, out_zero_point=0, out_dtype="uint8", M0=[m[0] for m in mm], shift=[m[1] for m in mm],
                     requant="y = clamp((acc*M0 + 2^(shift-1)) >> shift, 0, 255)")
            s_x = s_a
        else:
            L.update(out_scale=None, out_dtype="int32 accumulator", M0=None, shift=None,
                     dequant="out[c] = acc[c] * acc_scale[c]")
        q["layers"].append(L)
    return q


def save_q(q: dict, config: str):
    d = OUT_DIR / "quant" / config
    d.mkdir(parents=True, exist_ok=True)
    (d / "qparams.json").write_text(json.dumps(q))
    return d


def load_qmodel(config: str) -> QModel:
    return QModel(json.loads((OUT_DIR / "quant" / config / "qparams.json").read_text()))


def main():
    from eval_cnn import load_model, predict, score_split
    from data import calib
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    a = ap.parse_args()
    ws, N = CONFIGS[a.config]
    cam, crops = calib(ws)
    crop = crops[a.config]
    Xv, dv = load(a.config, "val", mmap=True)
    fp32 = load_model(a.config, "cpu")
    out_fp = predict(fp32, Xv, torch.device("cpu"))
    base = score_split(out_fp, dv, cam, crop, refine=False)["err_mm"].mean()
    # BN folding must not change the function
    sd = torch.load(OUT_DIR / "train" / a.config / "best.pt", map_location="cpu", weights_only=False)["model"]
    xs = torch.from_numpy(np.ascontiguousarray(Xv[:64])).permute(0, 3, 1, 2).double() / 255
    fold_err = float((float_forward(fold_bn(sd), xs).float() - out_fp[:64]).abs().max())
    results = {}
    best = None
    for method in ("max", "p99.99", "p99.9"):
        q = calibrate(a.config, method=method)
        qm = QModel(q)
        out_q = predict(qm.forward_float_out, Xv, torch.device("cpu"))
        e = score_split(out_q, dv, cam, crop, refine=False)["err_mm"].mean()
        results[method] = float(e)
        print(f"{a.config}: calibration {method:7s} -> val mean error {e:.4f} mm (FP32 {base:.4f} mm)")
        if best is None or e < best[0]:
            best = (e, q)
    q = best[1]
    q["val_mean_mm_by_method"] = results
    q["val_mean_mm_fp32"] = float(base)
    q["bn_fold_max_abs_diff"] = fold_err
    d = save_q(q, a.config)
    print(f"chosen {q['method']}; BN-fold max |diff| {fold_err:.2e}; saved {d}")


if __name__ == "__main__":
    main()
