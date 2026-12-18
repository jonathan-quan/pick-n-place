# FPGA feasibility report — full128 detector on the Digilent Basys 3

Target: Artix-7 XC7A35T (20,800 LUT, 41,600 FF, 90 DSP48E1, 50 RAMB36 = 100 RAMB18 = 225 KiB nominal), 100 MHz, no external DRAM, laptop link = USB-UART at 1 Mbaud 8N1 (100,000 bytes/s).

**Status of every number in this report:** THEORETICAL (calculated from the exported model and stated assumptions) unless marked MEASURED. **No RTL exists and nothing has been synthesised, placed or timed**; resource and timing feasibility on the device is not verified. The report describes the workload and the options, it does not choose an architecture (array shape, dataflow, buffering and memory organisation are left to your design).

## 1. Layer-by-layer workload

| Layer | Input (H×W×C) | Output | k / s / pad | Weights (INT8) | Biases (INT32) | MACs | Share of MACs | Output bytes | Dot-product length | Accumulator bits (test max / worst case) |
|---|---|---|---|---|---|---|---|---|---|---|
| conv1 | 128×128×3 | 64×64×8 | 3 / 2 / 1 | 216 | 8 | 884,736 | 15.6 % | 32,768 (uint8) | 27 | 19 / 21 |
| conv2 | 64×64×8 | 32×32×16 | 3 / 2 / 1 | 1,152 | 16 | 1,179,648 | 20.8 % | 16,384 (uint8) | 72 | 18 / 23 |
| conv3 | 32×32×16 | 16×16×32 | 3 / 2 / 1 | 4,608 | 32 | 1,179,648 | 20.8 % | 8,192 (uint8) | 144 | 19 / 24 |
| conv4 | 16×16×32 | 16×16×32 | 3 / 1 / 1 | 9,216 | 32 | 2,359,296 | 41.6 % | 8,192 (uint8) | 288 | 18 / 25 |
| head | 16×16×32 | 16×16×8 | 1 / 1 / 0 | 256 | 8 | 65,536 | 1.2 % | 8,192 (int32 map) / 34 (packet) | 32 | 17 / 22 |
| **total** | | | | **15,448** | **96** | **5,668,864** | 100 % | | | |

* Parameters: **15,544** deployed (BN folded) = 15,448 weights + 96 biases; 15,632 trainable in the FP32 model.
* INT8 parameter storage: weights 15,448 B + biases 384 B + requant M0 176 B + shift 88 B = **16,096 B (15.72 KiB)**. FP32 folded equivalent: 62,176 B; FP32 training checkpoint (MEASURED file size): 70,773 B.
* Laptop-side constants (not on the FPGA): 8 head dequantisation scales and the camera/crop calibration.

## 2. On-chip storage

| Item | Bytes | RAMB18 if stored whole, unbanked | RAMB18 if split in 8 banks | Banking overhead (8 banks) |
|---|---|---|---|---|
| Weights (all layers, INT8) | 15,448 | 8 | 8 | 6 % of the allocated bytes unused |
| Biases + M0 + shift | 648 | 1 | 8 | 96 % of the allocated bytes unused |
| Input image 128×128×3 | 49,152 | 24 | 24 | 0 % of the allocated bytes unused |
| conv1 output 64×64×8 | 32,768 | 16 | 16 | 0 % of the allocated bytes unused |
| conv2 output 32×32×16 | 16,384 | 8 | 8 | 0 % of the allocated bytes unused |
| conv3 output 16×16×32 | 8,192 | 4 | 8 | 50 % of the allocated bytes unused |
| conv4 output 16×16×32 | 8,192 | 4 | 8 | 50 % of the allocated bytes unused |
| Head output map, INT32 16×16×8 | 8,192 | 4 | 8 | 50 % of the allocated bytes unused |
| Input line buffer, 4 rows × 128 × 3 | 1,536 | 1 | 8 | 91 % of the allocated bytes unused |

A RAMB18 holds 2,048 bytes of 8-bit data (2K × 9, the 9th bit unused); a RAMB36 is two RAMB18. Splitting a buffer into banks (so several values can be read per cycle) rounds every bank up to a whole RAMB18, which is where the overhead comes from. Small buffers (line buffers, bias/requant tables) may fit better in distributed (LUT) RAM.

Three ways to hold the activations, as an illustration of the trade-off (not a recommendation):

| Option | What is stored | Bytes | RAMB18 (8-bank) incl. 8 for weights | Share of the 100 RAMB18 |
|---|---|---|---|---|
| A — whole tensors, two ping-pong buffers | buffer 1 = max(input, conv2 out, conv4 out) = 49,152; buffer 2 = max(conv1 out, conv3 out, head INT32) = 32,768 | 81,920 | 48 | 48 % |
| B — input streamed through a line buffer, intermediate tensors whole | line buffer 1,536 + 16,384 + 32,768 | 50,688 | 35 | 35 % |
| C — every 3×3 layer line-buffered (4 rows), layers pipelined | line buffers 1,536, 2,048, 2,048, 2,048 + head map 8,192 | 15,872 | 43 | 43 % |

* Peak live pair for layer-by-layer processing: input + conv1 output = **81,920 B (80 KiB)**.
* With the best-cell packet, the head map need not be stored at all: a running maximum over the 256 cells plus one 8 × INT32 register set (the current best cell) is enough. In option C that removes the 8,192-byte map (8 RAMB18, 43 → 35); in A and B the map shares a buffer that is larger anyway, so nothing changes there.
* Accumulators: if every output stays in one PE until its dot product is complete, no partial sums are stored. If partial sums must be parked between passes over input-channel tiles, the worst case is conv1's 64×64×8 outputs × 4 B = 131,072 B (more than half the device) — conv4 needs 16×16×32 × 4 B = 32,768 B. Keeping accumulation inside the PEs avoids this.

## 3. Compute at 100 MHz

| PEs (1 INT8 MAC / cycle each) | Peak GMAC/s | Ideal cycles | Ideal latency | Latency at 75 % / 50 % / 25 % utilisation | Compute-only FPS at 100 / 75 / 50 / 25 % |
|---|---|---|---|---|---|
| 1 | 0.1 | 5,668,864 | 56.689 ms | 75.585 / 113.377 / 226.755 ms | 18 / 13 / 9 / 4 |
| 4 | 0.4 | 1,417,216 | 14.172 ms | 18.896 / 28.344 / 56.689 ms | 71 / 53 / 35 / 18 |
| 16 | 1.6 | 354,304 | 3.543 ms | 4.724 / 7.086 / 14.172 ms | 282 / 212 / 141 / 71 |
| 32 | 3.2 | 177,152 | 1.772 ms | 2.362 / 3.543 / 7.086 ms | 564 / 423 / 282 / 141 |
| 64 | 6.4 | 88,576 | 0.886 ms | 1.181 / 1.772 / 3.543 ms | 1,129 / 847 / 564 / 282 |

### 4×4 versus 8×8 array

Example mapping used only to expose shape effects: the array takes R input channels × C output channels per cycle, one kernel tap at a time; channels that do not fill the array leave PEs idle.

| | 4×4 (16 PEs) | 8×8 (64 PEs) |
|---|---|---|
| Cycles, example mapping | 372,736 | 111,616 |
| Latency | 3.727 ms | 1.116 ms |
| Utilisation (useful MACs / PE-cycles) | 95% | 79% |
| Why not 100 % | conv1 has 3 input channels (3 of 4 rows busy) | conv1 has 3 input channels (3 of 8 rows busy); conv1 and conv4 each take a third of the cycles |
| DSP48E1, 1 MAC per DSP + 1 requant multiplier per output lane | 16 + 4 = 20 (22 %) | 64 + 8 = 72 (80 %) |
| DSP48E1 if two INT8 MACs are packed per DSP | 8 + 4 = 12 | 32 + 8 = 40 (44 %) |
| Accumulator + operand pipeline registers (32-bit acc, 8-bit operands) | ≈ 16 × (32 + 16) = 768 FF | ≈ 64 × (32 + 16) = 3,072 FF (7 % of FFs) |
| End-to-end with the 1 Mbaud UART (image + compute + packet) | 495.6 ms | 493.0 ms |

Both are realistic candidates in DSP and register budget for this network. With 4× the PEs, the 8×8 array is 3.3× faster in this example mapping (conv1's 3 input channels waste more of a wider array), but at 1 Mbaud the end-to-end difference is 2.6 ms out of ~495 ms (0.5 %). LUT usage (control, address generation, UART, muxing) was not estimated: that needs synthesis. Packing two INT8 multiplies into one DSP48E1 needs care with the unsigned activation × signed weight sign handling.

## 4. On-chip memory bandwidth

| Layer | MACs | Cycles at 64 MAC/cycle | Bytes if every tensor is moved exactly once (in + weights + out) | Average bytes / cycle with that perfect reuse | MACs per input byte | Uses of each weight |
|---|---|---|---|---|---|---|
| conv1 | 884,736 | 13,824 | 82,136 | 5.9 | 18 | 4,096 |
| conv2 | 1,179,648 | 18,432 | 50,304 | 2.7 | 36 | 1,024 |
| conv3 | 1,179,648 | 18,432 | 29,184 | 1.6 | 72 | 256 |
| conv4 | 2,359,296 | 36,864 | 25,600 | 0.7 | 288 | 256 |
| head | 65,536 | 1,024 | 16,640 | 16.2 | 8 | 256 |

* Without any reuse every MAC needs one activation byte and one weight byte: **128 B/cycle** at 64 MACs/cycle (12.8 GB/s at 100 MHz). With each tensor moved once, the average need falls to under 6 B/cycle for conv1–conv4 (conv1 is the worst); the head is higher over its short 1,024 cycles (8.3 B/cycle with the 34-byte packet, 16.2 if the INT32 map is written out) because it reads an 8 KiB input for little compute. The gap between those two numbers is what data reuse (systolic forwarding, weight-stationary or output-stationary dataflows, line buffers) has to close.
* Port capacity: each RAMB36 can deliver 8 bytes per cycle per port in 72-bit simple-dual-port mode (each RAMB18: 4 bytes per cycle at 36 bits), so per-cycle bandwidth is limited by how many banks a tensor is spread over, not by total capacity. (Port widths from the 7-series memory resources guide, UG473; check against your configuration.)
* There is no off-chip memory traffic at all: weights (15 KiB) and every activation fit on chip. The only external link is the UART.

## 5. End-to-end latency with the existing 1 Mbaud UART

| Step | Bytes | Time | Status |
|---|---|---|---|
| Image laptop → FPGA (128×128×3 uint8) | 49,152 | 491.52 ms | THEORETICAL (10 bits per byte at 1 Mbaud) |
| CNN on the FPGA, 64 PEs | – | 0.886 ms ideal; 1.116 ms example 8×8 mapping; 1.772 ms at 50 % | THEORETICAL |
| Result FPGA → laptop (best-cell packet) | 34 | 0.34 ms | THEORETICAL |
| **Total** | | **≈ 493 ms (≈ 2 detections per second)** | THEORETICAL |
| For comparison: laptop crop + resize | | 1.07 ms | MEASURED (Ryzen 9 270) |
| For comparison: CNN FP32 on the laptop CPU / RTX 5060 | | 0.68 / 1.08 ms | MEASURED, batch 1 |
| For comparison: arm motion after perception | | 5.63 s | MEASURED in simulation (final 200-scene run) |

* The UART accounts for **99.8 %** of the end-to-end time (with the example 8×8 mapping). Faster CNN hardware is invisible end to end unless the link changes (a higher baud rate, if the USB-UART bridge and your UART core support it; fewer bytes per image) — not evaluated here.
* If conv1 consumes rows as they arrive (line-buffered input), almost all of the CNN runs during the 492 ms transfer and the latency after the last byte is only the remaining rows of every layer: a scheduling choice for your design.
* For this task the latency is acceptable: one detection with the arm parked, then 5.6 s of arm motion.

## 6. Arithmetic requirements (from the export)

* Multiplies: uint8 activation × int8 weight (weights in −127…127).
* Accumulators: 25 bits signed worst case (conv4: 288 × 255 × 127 + bias); at most 19 bits seen on the 1,000 test images. A 32-bit register, or the DSP48E1's 48-bit accumulator, is enough everywhere.
* Requantisation (conv1–conv4): one 25 × 16-bit multiply, one add of 2^(shift−1) and an arithmetic shift of 22–25 bits per output value, then clamp to 0…255; 88 channels need their own (M0, shift) pair (264 bytes).
* Head: no requantisation; INT32 values, argmax over channel 0 (signed compare), first maximum wins in raster order.
* Sparsity (MEASURED on the test set): 81 % / 55 % / 55 % / 40 % of conv1–conv4 outputs are exactly zero.
* Bit-exact reference, packet format and test vectors with every intermediate layer: `export/full128/` (see its SPEC.md).

## 7. Verdict

On paper the network fits the Basys 3 with room to spare: 15.7 KiB of parameters, 80 KiB peak live activations (35–48 of 100 RAMB18 across the three buffering options illustrated, weights included), and 20–72 DSP48E1 for a 4×4 to 8×8 array with requantisation lanes. Compute is ~1 ms at 64 PEs; the 1 Mbaud UART, at ~492 ms per image, dominates end-to-end latency. None of this is verified until the design is synthesised, placed and timed at 100 MHz.