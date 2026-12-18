"""Analytic FPGA estimates per input configuration (THEORETICAL: nothing here is synthesised).

    python hw_estimates.py            -> outputs/gate2/hw_estimates.json

Target: Basys 3, Artix-7 XC7A35T: 20,800 LUT, 41,600 FF, 90 DSP48E1, 50 BRAM36 (= 100 BRAM18,
225 KiB nominal), 100 MHz, no external DRAM. UART 1 Mbaud, 8N1 (10 bits per byte).

BRAM model: a BRAM18 holds 2,048 bytes at 8-bit width (2K x 9; the 9th bit unused), a BRAM36
4,096 bytes. A buffer split into k banks for parallel access uses k * ceil(size / k / 2048) BRAM18.
Three activation-buffering strategies are compared (none is implemented):
  A  layer-by-layer, whole tensors in two ping-pong buffers (A holds input/act2/act4, B act1/act3/out)
  B  input streamed from the UART through a line buffer (input never stored whole), the
     intermediate tensors still held whole in ping-pong buffers
  C  fully line-buffered layer pipeline: each 3x3 layer keeps (k + 1) = 4 rows of its input
"""
from __future__ import annotations

import json
import math

from common import CONFIGS, OUT_DIR

LAYERS = [("conv1", 3, 3, 8, 2), ("conv2", 3, 8, 16, 2), ("conv3", 3, 16, 32, 2), ("conv4", 3, 32, 32, 1), ("head", 1, 32, 8, 1)]
BRAM18_BYTES, BRAM18_TOTAL, DSP_TOTAL = 2048, 100, 90
F_CLK = 100e6
UART_BYTES_PER_S = 1_000_000 / 10
PES = (1, 4, 16, 32, 64)
UTILS = (1.0, 0.75, 0.5, 0.25)


def bram18(size_bytes: int, banks: int = 8) -> int:
    return banks * math.ceil(size_bytes / banks / BRAM18_BYTES) if size_bytes > 0 else 0


def layer_table(N: int) -> list[dict]:
    rows, H = [], N
    for name, k, cin, cout, s in LAYERS:
        Ho = H // s
        rows.append(dict(layer=name, kernel=k, stride=s, in_shape=[H, H, cin], out_shape=[Ho, Ho, cout],
                         weights=k * k * cin * cout, biases=cout, macs=Ho * Ho * k * k * cin * cout,
                         in_bytes=H * H * cin, out_bytes=Ho * Ho * cout, dot_len=k * k * cin,
                         acc_bits_worst=math.ceil(math.log2(k * k * cin * 255 * 128 + 2**24)) + 1))
        H = Ho
    return rows


def array_cycles(rows, rows_pe: int, cols_pe: int) -> int:
    """Cycle count for one illustrative mapping: the array computes rows_pe input channels x
    cols_pe output channels per cycle, one kernel tap at a time (no other parallelism)."""
    c = 0
    for r in rows:
        Ho = r["out_shape"][0]
        cin, cout, k = r["in_shape"][2], r["out_shape"][2], r["kernel"]
        c += Ho * Ho * k * k * math.ceil(cin / rows_pe) * math.ceil(cout / cols_pe)
    return c


def estimate(key: str) -> dict:
    ws, N = CONFIGS[key]
    rows = layer_table(N)
    macs = sum(r["macs"] for r in rows)
    w = sum(r["weights"] for r in rows)
    b = sum(r["biases"] for r in rows)
    acts = [rows[0]["in_bytes"]] + [r["out_bytes"] for r in rows]          # input, act1..act4, out(int8 equiv.)
    head_out_int32 = rows[-1]["out_bytes"] * 4
    # ---- memory
    weight_bytes = w                                                       # INT8
    meta = dict(bias_int32=4 * b, requant_M0_int16=2 * sum(r["biases"] for r in rows[:4]),
                requant_shift_int8=sum(r["biases"] for r in rows[:4]), head_dequant_fp32=4 * rows[-1]["biases"],
                input_scale_fp32=4)
    meta_bytes = sum(meta.values())
    A_buf = max(acts[0], acts[2], acts[4])
    B_buf = max(acts[1], acts[3], head_out_int32)
    stratA = dict(buffer_A_bytes=A_buf, buffer_B_bytes=B_buf, total_bytes=A_buf + B_buf,
                  bram18=bram18(A_buf) + bram18(B_buf))
    lb_in = 4 * N * 3
    A_b = max(acts[2], acts[4])
    B_b = max(acts[1], acts[3], head_out_int32)
    stratB = dict(input_line_buffer_bytes=lb_in, buffer_A_bytes=A_b, buffer_B_bytes=B_b, total_bytes=lb_in + A_b + B_b,
                  bram18=bram18(lb_in, 3) + bram18(A_b) + bram18(B_b))
    lbs = [4 * r["in_shape"][1] * r["in_shape"][2] for r in rows if r["kernel"] == 3]
    stratC = dict(line_buffers_bytes=lbs, output_map_bytes=head_out_int32, total_bytes=sum(lbs) + head_out_int32,
                  bram18=sum(bram18(x, min(8, r["in_shape"][2])) for x, r in zip(lbs, rows)) + bram18(head_out_int32))
    w_bram = bram18(weight_bytes)
    # ---- compute
    perf = {}
    for P in PES:
        cyc = macs / P
        perf[P] = dict(peak_gmac_s=P * F_CLK / 1e9, ideal_cycles=round(cyc), ideal_latency_ms=1000 * cyc / F_CLK,
                       latency_ms={f"{int(u * 100)}pct": 1000 * cyc / F_CLK / u for u in UTILS},
                       fps_compute_only={f"{int(u * 100)}pct": u * F_CLK / cyc for u in UTILS})
    mapping = {}
    for (rp, cp) in ((4, 4), (8, 8)):
        c = array_cycles(rows, rp, cp)
        mapping[f"{rp}x{cp}"] = dict(cycles=c, latency_ms=1000 * c / F_CLK, utilization=macs / (c * rp * cp))
    # ---- UART
    in_bytes = N * N * 3
    uart = dict(image_bytes=in_bytes, image_tx_ms=1000 * in_bytes / UART_BYTES_PER_S,
                result_full_map_int32_bytes=head_out_int32, result_full_map_int32_ms=1000 * head_out_int32 / UART_BYTES_PER_S,
                result_full_map_int16_ms=1000 * head_out_int32 / 2 / UART_BYTES_PER_S,
                result_argmax_cell_bytes=2 + 8 * 4, result_argmax_cell_ms=1000 * (2 + 8 * 4) / UART_BYTES_PER_S)
    comp50 = perf[64]["latency_ms"]["50pct"]
    uart["end_to_end_ms_64pe_50pct_argmax_result"] = uart["image_tx_ms"] + comp50 + uart["result_argmax_cell_ms"]
    uart["end_to_end_ms_64pe_50pct_int16_map"] = uart["image_tx_ms"] + comp50 + uart["result_full_map_int16_ms"]
    return dict(config=key, workspace=ws, input=N, grid=N // 8, layers=rows, total_macs=macs, conv_weights=w, biases=b,
                deployed_params=w + b, weight_bytes_int8=weight_bytes, weight_bram18_8banks=w_bram,
                metadata_bytes=meta, metadata_total_bytes=meta_bytes, activation_bytes_int8=dict(zip(["input", "act1", "act2", "act3", "act4", "head_int8"], acts)),
                head_out_int32_bytes=head_out_int32, peak_pingpong_bytes=max(acts[i] + acts[i + 1] for i in range(4)),
                strategy_A_full_buffers=stratA, strategy_B_stream_input=stratB, strategy_C_line_buffered=stratC,
                bram18_total_A=w_bram + stratA["bram18"], bram18_total_B=w_bram + stratB["bram18"], bram18_total_C=w_bram + stratC["bram18"],
                bram18_available=BRAM18_TOTAL, acc_bits_worst=max(r["acc_bits_worst"] for r in rows),
                dsp_for_64_macs="64 DSP48E1 if every MAC uses a DSP (of 90); INT8 x 8-bit MACs can also be packed 2 per DSP or built in LUTs",
                perf=perf, array_mapping_example=mapping, uart=uart)


def main():
    res = {k: estimate(k) for k in CONFIGS}
    (OUT_DIR / "gate2").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate2" / "hw_estimates.json").write_text(json.dumps(res, indent=2))
    for k, r in res.items():
        print(f"{k}: MACs {r['total_macs']:,}  weights {r['weight_bytes_int8']:,} B  peak ping-pong {r['peak_pingpong_bytes']:,} B  "
              f"BRAM18 A/B/C {r['bram18_total_A']}/{r['bram18_total_B']}/{r['bram18_total_C']} of 100  "
              f"64PE@50% {r['perf'][64]['latency_ms']['50pct']:.3f} ms  8x8 map {r['array_mapping_example']['8x8']['latency_ms']:.3f} ms "
              f"(util {r['array_mapping_example']['8x8']['utilization']:.0%})  UART img {r['uart']['image_tx_ms']:.0f} ms")


if __name__ == "__main__":
    main()
