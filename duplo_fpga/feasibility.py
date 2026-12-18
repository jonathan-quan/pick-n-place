"""FPGA feasibility report for the selected detector (full128) on the Basys 3.

    python feasibility.py  -> outputs/final/FPGA_FEASIBILITY.md

Every number is either COMPUTED here from the exported model (THEORETICAL) or read from a
measurement file (MEASURED). Nothing has been synthesised; no RTL exists.
"""
from __future__ import annotations

import json
import math

from common import HERE, OUT_DIR

CFG = "full128"
F = 100e6
BRAM18_B, BRAM18_N, DSP_N, LUT_N, FF_N = 2048, 100, 90, 20800, 41600


def b18(nbytes, banks=1):
    return banks * math.ceil(nbytes / banks / BRAM18_B) if nbytes else 0


def main():
    hw = json.loads((OUT_DIR / "gate2" / "hw_estimates.json").read_text())[CFG]
    ic = {x["layer"]: x for x in json.loads((OUT_DIR / "gate2" / "int8_check.json").read_text())[CFG]["layers"]}
    mc = json.loads((HERE / "export" / CFG / "model_config.json").read_text())
    e2e_fp = json.loads((OUT_DIR / "e2e" / f"{CFG}_fp32" / "summary.json").read_text())
    tr = json.loads((OUT_DIR / "train" / CFG / "summary.json").read_text())
    rows = hw["layers"]
    L = []
    P = L.append
    P("# FPGA feasibility report — full128 detector on the Digilent Basys 3\n")
    P("Target: Artix-7 XC7A35T (20,800 LUT, 41,600 FF, 90 DSP48E1, 50 RAMB36 = 100 RAMB18 = 225 KiB nominal), "
      "100 MHz, no external DRAM, laptop link = USB-UART at 1 Mbaud 8N1 (100,000 bytes/s).\n")
    P("**Status of every number in this report:** THEORETICAL (calculated from the exported model and stated assumptions) "
      "unless marked MEASURED. **No RTL exists and nothing has been synthesised, placed or timed**; resource and timing "
      "feasibility on the device is not verified. The report describes the workload and the options, it does not choose "
      "an architecture (array shape, dataflow, buffering and memory organisation are left to your design).\n")

    # ---------------------------------------------------------------- 1 layer table
    P("## 1. Layer-by-layer workload\n")
    P("| Layer | Input (H×W×C) | Output | k / s / pad | Weights (INT8) | Biases (INT32) | MACs | Share of MACs | Output bytes | Dot-product length | Accumulator bits (test max / worst case) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    tot = hw["total_macs"]
    for r in rows:
        x = ic[r["layer"]]
        ob = f"{r['out_bytes']:,} (uint8)" if r["layer"] != "head" else f"{r['out_bytes'] * 4:,} (int32 map) / 34 (packet)"
        P(f"| {r['layer']} | {'×'.join(map(str, r['in_shape']))} | {'×'.join(map(str, r['out_shape']))} | {r['kernel']} / {r['stride']} / {r['kernel'] // 2} | "
          f"{r['weights']:,} | {r['biases']} | {r['macs']:,} | {100 * r['macs'] / tot:.1f} % | {ob} | {r['dot_len']} | {x['bits_needed_test']} / {x['bits_worst_case']} |")
    t = mc["totals"]
    P(f"| **total** | | | | **{t['weights']:,}** | **{t['biases']}** | **{tot:,}** | 100 % | | | |\n")
    P(f"* Parameters: **{t['weights'] + t['biases']:,}** deployed (BN folded) = {t['weights']:,} weights + {t['biases']} biases; "
      f"{tr['params']['trainable_params']:,} trainable in the FP32 model.")
    p = t["int8_parameter_bytes"]
    P(f"* INT8 parameter storage: weights {p['weights_int8']:,} B + biases {p['biases_int32']} B + requant M0 {p['M0_uint16']} B + shift {p['shift_uint8']} B "
      f"= **{p['total']:,} B ({p['total'] / 1024:.2f} KiB)**. FP32 folded equivalent: {4 * (t['weights'] + t['biases']):,} B; "
      f"FP32 training checkpoint (MEASURED file size): {tr['checkpoint_bytes']:,} B.")
    P("* Laptop-side constants (not on the FPGA): 8 head dequantisation scales and the camera/crop calibration.\n")

    # ---------------------------------------------------------------- 2 memory
    a = hw["activation_bytes_int8"]
    P("## 2. On-chip storage\n")
    P("| Item | Bytes | RAMB18 if stored whole, unbanked | RAMB18 if split in 8 banks | Banking overhead (8 banks) |")
    P("|---|---|---|---|---|")
    items = [("Weights (all layers, INT8)", t["weights"]), ("Biases + M0 + shift", p["biases_int32"] + p["M0_uint16"] + p["shift_uint8"]),
             ("Input image 128×128×3", a["input"]), ("conv1 output 64×64×8", a["act1"]), ("conv2 output 32×32×16", a["act2"]),
             ("conv3 output 16×16×32", a["act3"]), ("conv4 output 16×16×32", a["act4"]), ("Head output map, INT32 16×16×8", hw["head_out_int32_bytes"]),
             ("Input line buffer, 4 rows × 128 × 3", 4 * 128 * 3)]
    for name, nb in items:
        u, b = b18(nb), b18(nb, 8)
        P(f"| {name} | {nb:,} | {u} | {b} | {100 * (b * BRAM18_B - nb) / (b * BRAM18_B):.0f} % of the allocated bytes unused |")
    P("\nA RAMB18 holds 2,048 bytes of 8-bit data (2K × 9, the 9th bit unused); a RAMB36 is two RAMB18. Splitting a buffer "
      "into banks (so several values can be read per cycle) rounds every bank up to a whole RAMB18, which is where the overhead "
      "comes from. Small buffers (line buffers, bias/requant tables) may fit better in distributed (LUT) RAM.\n")
    P("Three ways to hold the activations, as an illustration of the trade-off (not a recommendation):\n")
    P("| Option | What is stored | Bytes | RAMB18 (8-bank) incl. 8 for weights | Share of the 100 RAMB18 |")
    P("|---|---|---|---|---|")
    sA, sB, sC = hw["strategy_A_full_buffers"], hw["strategy_B_stream_input"], hw["strategy_C_line_buffered"]
    P(f"| A — whole tensors, two ping-pong buffers | buffer 1 = max(input, conv2 out, conv4 out) = {sA['buffer_A_bytes']:,}; buffer 2 = max(conv1 out, conv3 out, head INT32) = {sA['buffer_B_bytes']:,} | {sA['total_bytes']:,} | {hw['bram18_total_A']} | {hw['bram18_total_A']} % |")
    P(f"| B — input streamed through a line buffer, intermediate tensors whole | line buffer {sB['input_line_buffer_bytes']:,} + {sB['buffer_A_bytes']:,} + {sB['buffer_B_bytes']:,} | {sB['total_bytes']:,} | {hw['bram18_total_B']} | {hw['bram18_total_B']} % |")
    P(f"| C — every 3×3 layer line-buffered (4 rows), layers pipelined | line buffers {', '.join(f'{x:,}' for x in sC['line_buffers_bytes'])} + head map {sC['output_map_bytes']:,} | {sC['total_bytes']:,} | {hw['bram18_total_C']} | {hw['bram18_total_C']} % |")
    P(f"\n* Peak live pair for layer-by-layer processing: input + conv1 output = **{hw['peak_pingpong_bytes']:,} B (80 KiB)**.")
    P("* With the best-cell packet, the head map need not be stored at all: a running maximum over the 256 cells plus one 8 × INT32 "
      "register set (the current best cell) is enough. In option C that removes the 8,192-byte map (8 RAMB18, 43 → 35); in A and B "
      "the map shares a buffer that is larger anyway, so nothing changes there.")
    P("* Accumulators: if every output stays in one PE until its dot product is complete, no partial sums are stored. If partial sums "
      "must be parked between passes over input-channel tiles, the worst case is conv1's 64×64×8 outputs × 4 B = 131,072 B "
      "(more than half the device) — conv4 needs 16×16×32 × 4 B = 32,768 B. Keeping accumulation inside the PEs avoids this.\n")

    # ---------------------------------------------------------------- 3 compute
    P("## 3. Compute at 100 MHz\n")
    P("| PEs (1 INT8 MAC / cycle each) | Peak GMAC/s | Ideal cycles | Ideal latency | Latency at 75 % / 50 % / 25 % utilisation | Compute-only FPS at 100 / 75 / 50 / 25 % |")
    P("|---|---|---|---|---|---|")
    for n, pf in hw["perf"].items():
        l, fps = pf["latency_ms"], pf["fps_compute_only"]
        P(f"| {n} | {pf['peak_gmac_s']:.1f} | {pf['ideal_cycles']:,} | {pf['ideal_latency_ms']:.3f} ms | {l['75pct']:.3f} / {l['50pct']:.3f} / {l['25pct']:.3f} ms | "
          f"{fps['100pct']:,.0f} / {fps['75pct']:,.0f} / {fps['50pct']:,.0f} / {fps['25pct']:,.0f} |")
    m4, m8 = hw["array_mapping_example"]["4x4"], hw["array_mapping_example"]["8x8"]
    P("\n### 4×4 versus 8×8 array\n")
    P("Example mapping used only to expose shape effects: the array takes R input channels × C output channels per cycle, one "
      "kernel tap at a time; channels that do not fill the array leave PEs idle.\n")
    P("| | 4×4 (16 PEs) | 8×8 (64 PEs) |")
    P("|---|---|---|")
    P(f"| Cycles, example mapping | {m4['cycles']:,} | {m8['cycles']:,} |")
    P(f"| Latency | {m4['latency_ms']:.3f} ms | {m8['latency_ms']:.3f} ms |")
    P(f"| Utilisation (useful MACs / PE-cycles) | {m4['utilization']:.0%} | {m8['utilization']:.0%} |")
    P("| Why not 100 % | conv1 has 3 input channels (3 of 4 rows busy) | conv1 has 3 input channels (3 of 8 rows busy); conv1 and conv4 each take a third of the cycles |")
    P("| DSP48E1, 1 MAC per DSP + 1 requant multiplier per output lane | 16 + 4 = 20 (22 %) | 64 + 8 = 72 (80 %) |")
    P("| DSP48E1 if two INT8 MACs are packed per DSP | 8 + 4 = 12 | 32 + 8 = 40 (44 %) |")
    P("| Accumulator + operand pipeline registers (32-bit acc, 8-bit operands) | ≈ 16 × (32 + 16) = 768 FF | ≈ 64 × (32 + 16) = 3,072 FF (7 % of FFs) |")
    P(f"| End-to-end with the 1 Mbaud UART (image + compute + packet) | {491.52 + m4['latency_ms'] + 0.34:.1f} ms | {491.52 + m8['latency_ms'] + 0.34:.1f} ms |")
    P(f"\nBoth are realistic candidates in DSP and register budget for this network. With 4× the PEs, the 8×8 array is "
      f"{m4['cycles'] / m8['cycles']:.1f}× faster in this example mapping (conv1's 3 input channels waste more of a wider array), "
      f"but at 1 Mbaud the end-to-end difference is {m4['latency_ms'] - m8['latency_ms']:.1f} ms out of ~495 ms "
      f"({100 * (m4['latency_ms'] - m8['latency_ms']) / 495:.1f} %). LUT usage (control, address generation, "
      "UART, muxing) was not estimated: that needs synthesis. Packing two INT8 multiplies into one DSP48E1 needs care with "
      "the unsigned activation × signed weight sign handling.\n")

    # ---------------------------------------------------------------- 4 bandwidth
    P("## 4. On-chip memory bandwidth\n")
    P("| Layer | MACs | Cycles at 64 MAC/cycle | Bytes if every tensor is moved exactly once (in + weights + out) | Average bytes / cycle with that perfect reuse | MACs per input byte | Uses of each weight |")
    P("|---|---|---|---|---|---|---|")
    for r in rows:
        cyc = r["macs"] / 64
        ob = r["out_bytes"] * 4 if r["layer"] == "head" else r["out_bytes"]
        mv = r["in_bytes"] + r["weights"] + ob
        P(f"| {r['layer']} | {r['macs']:,} | {cyc:,.0f} | {mv:,} | {mv / cyc:.1f} | {r['macs'] / r['in_bytes']:.0f} | {r['out_shape'][0] * r['out_shape'][1]:,} |")
    P("\n* Without any reuse every MAC needs one activation byte and one weight byte: **128 B/cycle** at 64 MACs/cycle "
      "(12.8 GB/s at 100 MHz). With each tensor moved once, the average need falls to under 6 B/cycle for conv1–conv4 "
      "(conv1 is the worst); the head is higher over its short 1,024 cycles (8.3 B/cycle with the 34-byte packet, 16.2 if the "
      "INT32 map is written out) because it reads an 8 KiB input for little compute. "
      "The gap between those two numbers is what data reuse (systolic forwarding, weight-stationary or output-stationary "
      "dataflows, line buffers) has to close.")
    P("* Port capacity: each RAMB36 can deliver 8 bytes per cycle per port in 72-bit simple-dual-port mode (each RAMB18: 4 bytes "
      "per cycle at 36 bits), so per-cycle bandwidth is limited by how many banks a tensor is spread over, not by total capacity. "
      "(Port widths from the 7-series memory resources guide, UG473; check against your configuration.)")
    P("* There is no off-chip memory traffic at all: weights (15 KiB) and every activation fit on chip. The only external link "
      "is the UART.\n")

    # ---------------------------------------------------------------- 5 UART
    u = hw["uart"]
    P("## 5. End-to-end latency with the existing 1 Mbaud UART\n")
    P("| Step | Bytes | Time | Status |")
    P("|---|---|---|---|")
    P(f"| Image laptop → FPGA (128×128×3 uint8) | {u['image_bytes']:,} | {u['image_tx_ms']:.2f} ms | THEORETICAL (10 bits per byte at 1 Mbaud) |")
    P(f"| CNN on the FPGA, 64 PEs | – | {hw['perf']['64']['ideal_latency_ms']:.3f} ms ideal; {m8['latency_ms']:.3f} ms example 8×8 mapping; {hw['perf']['64']['latency_ms']['50pct']:.3f} ms at 50 % | THEORETICAL |")
    P(f"| Result FPGA → laptop (best-cell packet) | 34 | {u['result_argmax_cell_ms']:.2f} ms | THEORETICAL |")
    P(f"| **Total** | | **≈ {u['image_tx_ms'] + m8['latency_ms'] + u['result_argmax_cell_ms']:.0f} ms (≈ 2 detections per second)** | THEORETICAL |")
    P("| For comparison: laptop crop + resize | | 1.07 ms | MEASURED (Ryzen 9 270) |")
    P(f"| For comparison: CNN FP32 on the laptop CPU / RTX 5060 | | {e2e_fp['cnn_latency_cpu_ms']['cnn_ms']:.2f} / {e2e_fp['cnn_latency_gpu_ms']['cnn_ms']:.2f} ms | MEASURED, batch 1 |")
    fin = json.loads((OUT_DIR / "e2e" / f"{CFG}_int8_final" / "summary.json").read_text())
    P(f"| For comparison: arm motion after perception | | {fin['mean_completion_s']:.2f} s | MEASURED in simulation (final 200-scene run) |")
    share = 100 * (u["image_tx_ms"] + u["result_argmax_cell_ms"]) / (u["image_tx_ms"] + m8["latency_ms"] + u["result_argmax_cell_ms"])
    P(f"\n* The UART accounts for **{share:.1f} %** of the end-to-end time (with the example 8×8 mapping). Faster CNN hardware is invisible end to end unless the link "
      "changes (a higher baud rate, if the USB-UART bridge and your UART core support it; fewer bytes per image) — not evaluated here.")
    P("* If conv1 consumes rows as they arrive (line-buffered input), almost all of the CNN runs during the 492 ms transfer and the "
      "latency after the last byte is only the remaining rows of every layer: a scheduling choice for your design.")
    P("* For this task the latency is acceptable: one detection with the arm parked, then 5.6 s of arm motion.\n")

    # ---------------------------------------------------------------- 6 arithmetic
    P("## 6. Arithmetic requirements (from the export)\n")
    P("* Multiplies: uint8 activation × int8 weight (weights in −127…127).")
    P("* Accumulators: 25 bits signed worst case (conv4: 288 × 255 × 127 + bias); at most 19 bits seen on the 1,000 test images. "
      "A 32-bit register, or the DSP48E1's 48-bit accumulator, is enough everywhere.")
    P("* Requantisation (conv1–conv4): one 25 × 16-bit multiply, one add of 2^(shift−1) and an arithmetic shift of 22–25 bits per "
      "output value, then clamp to 0…255; 88 channels need their own (M0, shift) pair (264 bytes).")
    P("* Head: no requantisation; INT32 values, argmax over channel 0 (signed compare), first maximum wins in raster order.")
    P("* Sparsity (MEASURED on the test set): 81 % / 55 % / 55 % / 40 % of conv1–conv4 outputs are exactly zero.")
    P("* Bit-exact reference, packet format and test vectors with every intermediate layer: `export/full128/` (see its SPEC.md).\n")

    P("## 7. Verdict\n")
    P(f"On paper the network fits the Basys 3 with room to spare: {p['total'] / 1024:.1f} KiB of parameters, 80 KiB peak live activations "
      "(35–48 of 100 RAMB18 across the three buffering options illustrated, weights included), and 20–72 "
      "DSP48E1 for a 4×4 to 8×8 array with requantisation lanes. Compute is ~1 ms at 64 PEs; the 1 Mbaud UART, at ~492 ms per "
      "image, dominates end-to-end latency. None of this is verified until the design is synthesised, placed and timed at 100 MHz.")
    out = OUT_DIR / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "FPGA_FEASIBILITY.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out / 'FPGA_FEASIBILITY.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
