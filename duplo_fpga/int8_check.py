"""Check the INT8 design numbers against data (not just bounds).

For each configuration: largest |accumulator| per layer over the 1,000 test images (+ the
worst-case bound), bits needed, requant multiplier/shift ranges, how often activations saturate
at 255, and the fraction of exact zeros (ReLU sparsity, relevant for zero-skipping hardware).

    python int8_check.py  -> outputs/gate2/int8_check.json
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from common import CONFIGS, OUT_DIR
from data import load
from quantize import load_qmodel


def bits_signed(v: int) -> int:
    return int(math.ceil(math.log2(abs(v) + 1))) + 1


def main():
    res = {}
    for k in CONFIGS:
        qm = load_qmodel(k)
        X, _ = load(k, "test", mmap=True)
        mx = [0] * 5
        sat = [0] * 4
        zeros = [0] * 4
        tot = [0] * 4
        for s in range(0, len(X), 100):
            x = torch.from_numpy(np.array(X[s:s + 100])).permute(0, 3, 1, 2).double()
            h = x
            for i in range(5):
                acc = torch.nn.functional.conv2d(h, qm.W[i], qm.B[i], stride=qm.stride[i], padding=qm.W[i].shape[-1] // 2).round().to(torch.int64)
                mx[i] = max(mx[i], int(acc.abs().max()))
                if i < 4:
                    m0, sh = qm.M0[i].view(1, -1, 1, 1), qm.SH[i].view(1, -1, 1, 1)
                    y = torch.bitwise_right_shift(acc * m0 + torch.bitwise_left_shift(torch.ones_like(sh), sh - 1), sh)
                    sat[i] += int((y > 255).sum())
                    y = y.clamp(0, 255)
                    zeros[i] += int((y == 0).sum())
                    tot[i] += y.numel()
                    h = y.double()
        layers = []
        for i, L in enumerate(qm.q["layers"]):
            K = L["kernel"] ** 2 * L["in_ch"]
            bound = K * 255 * 127 + max(abs(b) for b in L["b_q"])
            d = dict(layer=L["name"], dot_len=K, max_abs_acc_test=mx[i], bits_needed_test=bits_signed(mx[i]),
                     worst_case_bound=bound, bits_worst_case=bits_signed(bound),
                     max_abs_bias_q=max(abs(b) for b in L["b_q"]), bits_bias=bits_signed(max(abs(b) for b in L["b_q"])))
            if i < 4:
                d.update(M0_min=min(L["M0"]), M0_max=max(L["M0"]), shift_min=min(L["shift"]), shift_max=max(L["shift"]),
                         saturated_255_fraction=sat[i] / tot[i], zero_fraction=zeros[i] / tot[i],
                         product_bits_worst=bits_signed(bound) + 15)
            layers.append(d)
        res[k] = dict(calibration=qm.q["method"], layers=layers)
        print(k, [(d["layer"], d["bits_needed_test"], d["bits_worst_case"], round(d.get("zero_fraction", 0), 3)) for d in layers])
    (OUT_DIR / "gate2" / "int8_check.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
