# Cycle schedule of the Gate 4 microarchitecture

Labels used throughout:

- **[T] theoretical:** exact arithmetic.
- **[E] estimate:** derived from the RTL's designed latencies and handshake rules by
  `scripts/schedule_model.py`, output in `reports/performance/schedule_estimate.json`.
- **[M] measured:** cycle counters in RTL simulation (section 8).

Clock: 100 MHz. One cycle = 10 ns.

## 1. Result

| | Cycles | ms | Array utilization | Basis |
|---|---:|---:|---:|---|
| Ideal (MACs / 64) | 88,576 | 0.886 | 100 % | T |
| **Gate 4 microarchitecture** | **89,651** | **0.897** | **98.8 %** | E |
| **RTL simulation** | **89,640** | **0.896** | **98.8 %** | **M** (section 8) |
| Feasibility: as specified, realistic | 105,822 | 1.058 | 83.7 % | E (Phase 1) |
| Feasibility: with R1 + R2 + I9 | 91,998 | 0.920 | 96.3 % | E (Phase 1) |

End to end:

- 491.6 ms UART upload + 0.897 ms CNN + 0.42 ms result frame = **492.9 ms** [T + E].
- The UART accounts for about 99.8 % of the end-to-end time.

## 2. Designed pipeline latencies

| Path | Latency | Where |
|---|---:|---|
| Buffer A / B read (address register → data) | 3 | BRAM, BRAM output register, split/role-mux register |
| Bank set, weight set, ROM read | 2 | BRAM + output register |
| Distributor source (tile buffer + 1 alignment register, or main buffer) | 3 | Same latency for both sources |
| Compute issue → array edge register | 3 | 2 (bank/weight read) + 1 |
| Edge register → PE(r, c) input | r + c | Row skew r, column skew c, 1 register per PE hop |
| PE input → result register | 4 | A/B reg → M reg → P reg (acc) → result capture |
| Extraction (row select) → requant output | 6 | Extraction register + 5-stage lane |
| Requant output → destination BRAM write | 2 | Write-request register + BRAM write edge |

## 3. Systolic wavefront, filling and draining

Suppose the compute controller registers the read address for reduction index k at clock edge e. Then:

```
edge e        : bank/weight read address k registered (plus first = (k==0), last = (k==K-1))
edge e+2      : bank word k (8 activations) and weight word k (8 weights) valid
edge e+3      : array edge register (bubble -> zeros, flags 0)
edge e+3+r+c  : the activation of row r and the weight of column c for index k meet at PE(r, c)
edge e+7+r+c  : if k = K-1, PE(r, c) result register holds the complete dot product
```

The 8×8 wavefront for one dot product (row r, column c; numbers are cycles after edge e+3 at which
PE(r, c) receives index k):

```
        c=0  1  2  3  4  5  6  7
  r=0    0   1  2  3  4  5  6  7
  r=1    1   2  3  4  5  6  7  8
  ...
  r=7    7   8  9 10 11 12 13 14     -> PE(7,7) sees index k 14 cycles after PE(0,0)
```

**Fill and drain are paid once per layer, not once per tile or per filter group.**

- Dot products are issued back to back: index 0 of dot product j+1 follows index K−1 of dot
  product j in the next cycle.
- Each PE resets its accumulator with the `first` flag, through the DSP48E1 OPMODE Z-mux selecting 0
  (measured in E2 v2), and captures the finished sum into its result register on `last`.
- So the next dot product streams in behind the previous one with no reset cycle and no gap.
- The 14-cycle wavefront skew and the 4-cycle PE pipeline therefore appear only:
  - at the start of a layer, inside the startup time of section 5, and
  - at the end of a layer, inside the 29-cycle drain below.

**Drain** [E], from the last compute issue to the last destination write:

| Stage | Cycles |
|---|---:|
| Read | 2 |
| Edge register | 1 |
| Column skew to column 7 | 7 |
| PE pipeline | 4 |
| Rows 1..7 extracted one per cycle | 7 |
| Requant | 6 |
| Write | 2 |
| **Total** | **29** |

Row r finishes r cycles after row 0, which is exactly the one-row-per-cycle extraction rate, so the
row skew is not counted twice.

**Staging safety [T].**

- PE(r, c) holds a result from edge e+7+r+c until it is overwritten by the next dot product,
  K cycles later or more.
- Row r is extracted at e+14+r.
- The margin is K − 7 + c ≥ 20 cycles for every layer (K ≥ 27).
- As a structural guarantee as well, the compute controller does not issue a dot product's last index
  while the previous job is still waiting in the output stage (the interlock in section 6). In normal
  operation the interlock never triggers.

## 4. Operand preparation and buffer ownership

Each double-buffered resource (activation bank sets ×2, weight sets ×2) has one FULL flag per set,
handled as a two-slot ring:

- The loader writes set `wp` only while FULL[wp] = 0, sets FULL[wp] after its last write, and then
  advances `wp`.
- Compute reads set `rp` only while FULL[rp] = 1, clears FULL[rp] when it registers the **last read
  address** of that set, and advances `rp`.

**Release at the last read is safe [T].**

- After the release at edge e, compute's only remaining access to the set is the BRAM read of address
  K−1 at edge e+1.
- Loaders always write a set in increasing address order starting at 0, and the earliest write is at
  edge e+2. Address a is written at edge e+2+a or later.
- Compute read address a at edge e+1−(K−1−a) or earlier.
- So no write ever overtakes a read. A simulation assertion in `tb_core` checks this on every write.

**Zero bubbles require the loader to be ready to write in the cycle after the release.** Each loader
therefore prefetches its next data while waiting for a free set:

| Loader | Prefetch structure | Steady-state work per tile | Compute per tile | Stall per tile [E] |
|---|---|---|---|---:|
| conv1 (R1, planar input) | 3 records × 6 words: O_t and E_t for 3 channels, per kernel row; byte 7 of the previous odd word cached per (ky, ci) | 18 main reads, 27 bank writes | 27 | 0 |
| conv2–conv4 (tiled) | Single tile buffer (Decision 7) + 3 × 8-word transpose (credit counter 24; 2 blocks were measured too slow, section 8) | fetch 51 / 102 / 120 words + 72 / 144 / 288 transposed bank writes, serialised through the tile buffer = 128 / 251 / 413 cycles | 144 / 576 / 1,152 | 0 (margin 16 / 325 / 739) |
| head (R2) | 3 × 8-word transpose, credits | 32 main reads, 32 bank writes | 32 | 0 |
| Weights, G = 4 (conv3, conv4) | 8-word ROM prefetch FIFO | K writes per group, from the release | K per group | 0 |
| Weights, G ≤ 2 (conv1, conv2, head) | — | Both sets loaded once per layer and kept | — | 0 |

**Implementation of I9.** You approved filling the inactive weight set over both ROM ports. A weight
set is one 512×72 RAMB36 with a single write port, so 2 words per cycle would need a second write port:
+2 RAMB36 (two 288-deep halves). I implemented I9's purpose a different way:

- The weight set is filled at 1 word per cycle from a prefetch FIFO that is already full when the set
  is released. That removes the gap the Phase 1 model assumed.
- ROM port B loads the layer's bias, M0 and shift table once at layer start.

The effect is the same as I9 (0 stall cycles), and it costs 0 BRAM.

## 5. Per-layer schedule [E]

Columns:

- **Startup:** layer start pulse → first compute issue. This is the first activation set (fetch +
  transpose, or conv1 records) and the first weight set, whichever is later. Bias, M0 and shift are
  ready earlier.
- **Steady:** tiles × G × K.
- **Drain:** section 3.
- **Barrier:** layer-done detection + role swap + start pulse.

| Layer | K | G | Tiles | Startup | Steady | Drain | Barrier | **Total** | ms | Array util. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conv1 | 27 | 1 | 512 | 39 | 13,824 | 29 | 3 | **13,895** | 0.139 | 99.5 % |
| conv2 | 72 | 2 | 128 | 141 | 18,432 | 29 | 3 | **18,605** | 0.186 | 99.1 % |
| conv3 | 144 | 4 | 32 | 264 | 18,432 | 29 | 3 | **18,728** | 0.187 | 98.4 % |
| conv4 | 288 | 4 | 32 | 426 | 36,864 | 29 | 3 | **37,322** | 0.373 | 98.8 % |
| head | 32 | 1 | 32 | 45 | 1,024 | 29 | 3 | **1,101** | 0.011 | 93.0 % |
| **Total** | | | | **915** | **88,576** | **145** | **15** | **89,651** | **0.897** | **98.8 %** |

That is 6.32 GMAC/s effective and 1,115 inferences/s for the CNN alone.

## 6. Stall sources

| Source | Can it occur? | Normal-operation cost |
|---|---|---:|
| Activation set not FULL at a tile start | Only if a loader is slower than compute; by design none is (section 4) | 0 [E] |
| Weight set not FULL at a group start | Same | 0 [E] |
| Tile buffer serialisation (single buffer) | Hidden behind G·K for conv2–4; margin ≥ 16 cycles per tile | 0 [E] |
| Output interlock (last index waits for the previous job's extraction) | Normal mode: extraction ends 21 cycles after the last issue, the next last issue is ≥ 27 cycles later | 0 [T] |
| Head debug mode (INT32 tensor → Buffer B, 4 words per output position) | Yes, by design | ≈ 14 cycles × 32 tiles ≈ 450 [E] (debug only) |
| Layer barrier (strict: no prefetch across layers) | Every layer | Counted as startup + drain + barrier above |

The layer barrier is the only systematic overhead: 1,075 cycles (1.2 %). Removing it would mean
prefetching the next layer's operands while the current layer drains. That is an optimisation I have
**not** made, because it weakens the "do not swap buffers before all writes are committed" rule.

## 7. Reconciliation with the Phase 1 estimates

| Item | Phase 1 "as specified, realistic" | Gate 4 design | Why |
|---|---:|---:|---|
| conv1 | 27,759 | 13,895 | R1: aligned planar reads, no serial tile-buffer step. The 3-record prefetch removes the per-tile overhead (the Phase 1 model assumed 4 cycles) |
| conv2–conv4 weight path | +1,024 (2-cycle gap per group) | 0 | Prefetch FIFO + release at the last read (I9 realised in section 4) |
| head | 2,367 | 1,101 | R2: no tile buffer for the 1×1 layer |
| Wavefront fill/drain | Modelled per layer | 29-cycle drain + startup per layer | Same principle; now exact latencies |
| Operand preparation before the first tile | Approximated | 915 cycles in total, explicit | conv4 alone needs 426 cycles (120-word fetch + 288 transposed words) |
| **Total** | **105,822** | **89,651** | |

## 8. Measured [M]

These figures come from the per-layer cycle counters in `accel_core` (START and RUN states of each
layer), read out by `tb_core` (xsim, RTL simulation, vector v00). The schedule has no data-dependent
control, so every image takes the same number of cycles.

| Layer | Estimate [E] | Measured [M] | Difference | Compute bubbles [M] (all at layer startup) |
|---|---:|---:|---:|---:|
| conv1 | 13,895 | 13,892 | −3 | 37 |
| conv2 | 18,605 | 18,603 | −2 | 140 |
| conv3 | 18,728 | 18,726 | −2 | 263 |
| conv4 | 37,322 | 37,320 | −2 | 425 |
| head | 1,101 | 1,098 | −3 | 44 |
| **Total** | **89,651** | **89,640** (0.896 ms) | **−11** | **909** |

- **Steady-state stalls: 0 [M].** Every compute bubble falls in the startup window of its layer.
  Unit test `tb_act_loader` confirms this: 0 stall cycles after the first tile in every layer, with
  the consumer holding each set for exactly G·K cycles. `tb_weight_loader` shows the same for the
  weight path.
- The remaining −2/−3 cycles per layer: the estimate counts one more cycle at the barrier and the
  first issue than the RTL uses.
- **Head-debug mode** (INT32 tensor → Buffer B): head = 1,496 cycles (+398) [M]. The estimate was
  ≈ 450.
- **Measured before the fix:** with a 2-block transpose, conv2–conv4 needed 156 / 295 / 493 cycles
  to their first tile and the head stalled 248 cycles. The transpose then sustained only 8 words per
  11 cycles. The 3-block transpose (24 credits) restores 1 word per cycle; the numbers above are with
  the fix.
