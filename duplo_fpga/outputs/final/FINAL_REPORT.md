# duplo_fpga — final technical report

FPGA-oriented CNN + mathematical IK pick-and-place of one DUPLO 2×2 brick with a simulated SO-101.
13 Dec 2026. Scope of this phase: simulation (MuJoCo) and PyTorch only — **no FPGA RTL, systolic
array, MAC engine or memory architecture has been implemented**.

**Convention:** every number is **MEASURED** (in simulation, or on the laptop: RTX 5060 Laptop
8 GB, Ryzen 9 270, Windows 11) unless it is marked **THEORETICAL** (calculated). FPGA numbers are
all theoretical; nothing has been synthesised.

Companion documents: `outputs/gate2/GATE2_REPORT.md` (resolution study),
`outputs/final/FPGA_FEASIBILITY.md` (hardware analysis), `export/full128/SPEC.md` (bit-exact model
and packet specification), `README.md` (how to reproduce).

## 1. Results at a glance

| | Result | Target |
|---|---|---|
| Oracle controller (ground-truth poses), 200 + 200 trials | **400 / 400** pick-and-place, 0 unreachable, 0 collisions | ≥ 98 % |
| Selected CNN | **full128**: full workspace (464 cm²), 128×128 input, 15,544 deployed parameters, 5,668,864 MACs | |
| Localisation, test split (1,000), **deployed INT8 path** | mean **0.532 mm**, median 0.504, p95 **1.014 mm**, max 1.597 mm | mean < 2 mm, p95 < 5 mm |
| Same, FP32 | mean 0.418 mm, p95 0.852 mm, max 1.258 mm | |
| Orientation error (INT8, test) | mean 1.22°, p95 3.10°, max 5.77° (tolerance measured: ±40°) | |
| Detection (test + 200 empty tables) | precision 1.000, recall 1.000; no false detections on empty tables | |
| **Pick-and-place, final pipeline** (INT8 → 34-byte packet → decode → IK → FSM), 200 unseen scenes | **200 / 200** (red 100/100, blue 100/100), grasp 200/200, 0 collisions | ≥ 95 % |
| Same scenes with FP32 / with the oracle | 200 / 200 / 200 / 200 | |
| INT8 parameter memory | 16,096 B (15.7 KiB) | |
| FPGA compute, 64 PEs at 100 MHz | 0.89 ms ideal, 1.12 ms in an example 8×8 mapping (THEORETICAL) | |
| End-to-end FPGA path with the 1 Mbaud UART | ≈ 493 ms, 99.8 % of it image transfer (THEORETICAL) | |

200/200 successes put the true success rate at ≥ 98.2 % with 95 % confidence (Clopper–Pearson).

## 2. System

```
Overhead camera (fixed, 640x480) ──► laptop: fixed crop + resize to 128x128 RGB uint8
                                      │  49,152 bytes (UART, later)
                                      ▼
                           CNN (INT8; FPGA later, bit-exact NumPy reference now)
                                      │  34-byte best-cell packet
                                      ▼
laptop: decode → pixel-to-world (ray / brick-top plane) → grasp planning → IK → FSM → SO-101 joint targets
```

The CNN does perception only. Everything else — coordinate transformation, grasp position and
height, gripper orientation, IK, trajectory, joint commands, sequencing and error handling — runs on
the laptop. The controller never reads the brick's ground-truth pose in CNN mode; ground truth is used
only for labels, the oracle baseline, metrics and the debug overlay.

## 3. Simulation

* MuJoCo 4.0.1, Menagerie SO-101 (`robotstudio_so101`), 300 Hz physics, 30 Hz control.
* One 2×2 DUPLO brick (31.8 × 31.8 × 19.2 mm body, visual studs), red or blue with fixed shades,
  random position and yaw; one fixed bin at (0.105, −0.215) m; no distractors.
* Spawn areas (polar band around the shoulder-pan axis, 15–27.5 cm): **full** −38° … +62° (464 cm²,
  duplo_vla's area), **narrow** ±21° (195 cm²).
* Camera: duplo_vla's top camera model (52 cm high, straight down, fovy 46°, 640×480, 0.886 mm/px
  at the brick top), re-centred over the spawn area so the whole full arc is visible. Calibration is
  constant (no jitter).
* Park pose: found by search so that neither the arm nor its shadow reaches the spawn area under the
  training lighting range (closest arm pixel 32.8 mm outside the spawn boundary, ≥ 10 mm beyond any
  brick).
* Checks: the camera model matches MuJoCo's own ray casting (mask IoU 0.98–0.99, mean centroid
  offset 0.025 px ≈ 0.02 mm); pixel→world→pixel round trip exact. A rendering pitfall was found and
  fixed: rendering another view with the top-camera renderer changed later top-camera images (mean
  brightness 168 → 130); each view now has its own renderer and the same scene renders
  pixel-identically.

## 4. Oracle controller baseline (ground-truth poses)

FSM: PARK → READY → APPROACH → ALIGN → DESCEND → CLOSE → LIFT → TRANSPORT → RELEASE → RETURN → DONE,
any state → FAILED(reason) with a safe retreat. Plan-time checks: workspace, IK reachability at hover
and grasp height, joint limits, grasp-pose collision with table/bin. Grasp check uses only the
gripper reading (held brick: reading − command ≈ 0.23 rad; empty: ≤ 0.003 rad). IK and motion profile
are reused from duplo_vla.

| | Full workspace | Narrow workspace |
|---|---|---|
| Trials (red / blue) | 200 (100 / 100) | 200 (100 / 100) |
| Pick-and-place success | 200 / 200 | 200 / 200 |
| Successful grasps / failed grasps | 200 / 0 | 200 / 0 |
| Unreachable / collision or planning failures | 0 / 0 | 0 / 0 |
| Mean completion time (simulated) | 5.59 s | 5.35 s |
| IK plan check over a dense grid (poses × 8 yaws) | 2,800 poses, 0 failures, 0 joint-limit hits | 2,912 poses, 0 failures |

**Grasp tolerance** (estimate deliberately perturbed, 40 trials per point, full workspace):

| Grasp point | Along jaw axis | Across jaw axis | Yaw | Any direction, 100 % success up to |
|---|---|---|---|---|
| duplo_vla's (fixed jaw 5 mm from the brick) | −12 … +6 mm | −6 … +10 mm | ±35° | 6 mm |
| **Centred (used)**: fixed jaw 8 mm, +2 mm along the pads | −10 … +10 mm | −10 … +8 mm | ±40° | **10 mm** (87.5 % at 12 mm) |

(Ranges are where success stays ≥ 98 %.) This 10 mm / 40° budget is what the CNN must meet; the
project targets (2 mm mean, 5 mm p95) are stricter.

## 5. Dataset

Per workspace: 8,000 train / 1,000 validation / 1,000 test scenes, exactly 50 % red / 50 % blue in
every split, one seed per scene from split-specific seed ranges (no leakage), arm parked, modest
lighting variation (light position ±15 cm, intensity ±15 %). Evaluation-only subsets of 200 each:
empty table, arm covering 15–95 % of the brick (mean visibility 0.48), lighting outside the training
range. Labels: presence, visible and unoccluded bounding boxes, top-face centre in pixels, symmetry-aware
angle (wrapped to ±45°), world pose, visibility, colour (evaluation only). Originals kept as lossless
640×480 PNG (1.2 GB per workspace, ~78 s to render 10,600 images); CNN inputs are made from them by
`make_inputs.py` (fixed crop, zero padding outside the sensor, area resize). No robot trajectories
were generated.

## 6. CNN

| Layer | Kernel / stride | Output | Weights | Biases (folded) | MACs |
|---|---|---|---|---|---|
| conv1 + BN + ReLU | 3×3 / 2 | 64×64×8 | 216 | 8 | 884,736 |
| conv2 + BN + ReLU | 3×3 / 2 | 32×32×16 | 1,152 | 16 | 1,179,648 |
| conv3 + BN + ReLU | 3×3 / 2 | 16×16×32 | 4,608 | 32 | 1,179,648 |
| conv4 + BN + ReLU | 3×3 / 1 | 16×16×32 | 9,216 | 32 | 2,359,296 |
| head | 1×1 / 1 | 16×16×8 | 256 | 8 | 65,536 |
| **total** | | | **15,448** | **96** | **5,668,864** |

The architecture is exactly the one in the brief (no changes were needed). 15,632 trainable
parameters (incl. 176 BN scale/shift); 15,544 after folding BN into the convolutions.

**Output encoding** (per grid cell (i, j), 8 px stride): ch0 objectness logit; ch1–2 sub-cell centre
offsets dx, dy (linear, trained on the centre cell and its 8 neighbours, so any winning cell gives a
valid position); ch3–4 log of the visible box width/height ÷ 8; ch5–6 cos 4φ, sin 4φ (the 2×2 brick
repeats every 90°, so 4φ is unambiguous); ch7 reserved (weights and bias fixed at 0, keeps the head a
multiple of 8 channels). Loss: CenterNet focal loss on a Gaussian heat map + smooth-L1 offsets +
L1 log-size + L2 angle vector. **Decoding (deployed):** argmax cell of ch0, centre = 8·(j + dx, i + dy),
φ = atan2(sin, cos)/4, present if the logit ≥ 0. A 3×3 confidence-weighted refinement was 12–17 %
more accurate in FP32 but needs 9 cells from the FPGA; you chose the single best cell.

## 7. Training

AdamW, lr 1e-3 cosine to 1e-5, weight decay 1e-4, batch 64, max 50 epochs, early stopping (patience 10)
on the **validation mean error in mm**, bf16 autocast, seed 0, photometric augmentation only, the whole
training split resident on the GPU.

| full128 (MEASURED) | |
|---|---|
| Total training time | 95 s (50 epochs; best epoch 46; early stopping did not trigger) |
| Time per epoch / per step | 1.84 s / 14.7 ms |
| Throughput | 4,544 images/s |
| GPU utilisation (whole GPU, sampled) | 29 % mean |
| GPU memory | 668 MiB peak by PyTorch; 4,304 MiB whole-GPU max (≈ 2.6 GB was already used by other apps) |
| Best validation error | 0.415 mm mean |
| Checkpoint size | 70,773 B |

Before training, a 2-epoch benchmark per configuration verified data loading, GPU use, falling loss
(full128: 8.5 at the first step, 0.68 averaged over epoch 2) and throughput, and predicted 2–3.3 minutes per run. The first
benchmark epoch ran at 100–150 ms per step against ~15 ms in steady state; the cause was one-off
CUDA/cuDNN warm-up in the first epoch plus run-to-run variation on the laptop (with monitoring switched
off, epoch 1 was still slow), so the benchmark now runs two epochs and estimates from the second. GPU
monitoring was also moved from `nvidia-smi` subprocess calls to in-process NVML as a precaution (its
own effect was not isolated). All four Gate 2
configurations trained in 86–121 s each. Curves: `outputs/gate2/training_curves.png`; validation
error was still falling slowly at epoch 50.

## 8. Resolution study (Gate 2, summary)

| Config | mm / input px | FP32 test mean / p95 (mm) | INT8 test mean / p95 (mm) | Pick-and-place FP32 / INT8 (100 scenes) | MACs |
|---|---|---|---|---|---|
| narrow128 | 2.02 | 0.152 / 0.310 | 0.213 / 0.405 | 100 / 100 | 5.67 M |
| **full128** | 3.70 | 0.368 / 0.763 | 0.455 / 0.902 | 100 / 100 | 5.67 M |
| full160 | 2.96 | 0.302 / 0.595 | 0.443 / 0.857 | 100 / 100 | 8.86 M |
| full192 | 2.46 | 0.243 / 0.474 | 0.514 / 0.876 | 100 / 100 | 12.75 M |

(3×3-refined decode.) All four met every target; full128 is the lowest resolution with the full
workspace. Higher resolution helps FP32, but post-training INT8 brings 128–192 to about the same
~0.45 mm. Details: `outputs/gate2/GATE2_REPORT.md`.

## 9. Vision results, full128 (test split, 1,000 images; argmax decode as deployed)

| | FP32 | INT8 (deployed, bit-exact) |
|---|---|---|
| Centre error mean / median / p95 / max | 0.418 / 0.384 / 0.852 / 1.258 mm | 0.532 / 0.504 / 1.014 / 1.597 mm |
| Errors > 5 mm / > 10 mm | 0 % / 0 % | 0 % / 0 % |
| Orientation error mean / p95 / max | 1.21° / 3.12° / 5.46° | 1.22° / 3.10° / 5.77° |
| Bounding-box IoU (mean) | 0.913 | 0.912 |
| Red: mean / p95 / max | 0.403 / 0.773 / 1.183 mm | 0.515 / 0.961 / 1.385 mm |
| Blue: mean / p95 / max | 0.434 / 0.902 / 1.258 mm | 0.549 / 1.088 / 1.597 mm |
| Detection precision / recall (test + 200 empty) | 1.000 / 1.000 | 1.000 / 1.000 |
| Empty tables: false detections, highest confidence | 0 / 200, 0.028 | 0 / 200, 0.029 |
| Lighting outside training range: mean / p95 / max, missed | 0.706 / 2.062 / 3.726 mm, 2 of 200 | 0.776 / 2.123 / 3.753 mm, 2 of 200 |
| Arm covering 15–95 % of the brick: found within 10 mm | 21.5 % | 21.5 % |

Red and blue differ by ≤ 0.04 mm in mean error. In pixels, the mean FP32 error is 0.11 input pixels.
The arm-occlusion weakness is expected — the network never saw the arm over the brick — and does
not affect this pipeline, which perceives only with the arm parked.

## 10. End-to-end evaluation

Final pipeline: camera → laptop crop → **bit-exact INT8 reference (FPGA stand-in) → 34-byte packet**
→ laptop decode → pixel-to-world → IK → FSM. One perception with the arm parked, no re-perception, no
retries. 200 scenes never used anywhere else (100 red, 100 blue).

| (MEASURED, 200 scenes) | INT8 packet pipeline | FP32 (argmax) | Oracle |
|---|---|---|---|
| Pick-and-place success | **200 / 200** | 200 / 200 | 200 / 200 |
| Red / blue | 100 / 100 · 100 / 100 | 100 / 100 · 100 / 100 | |
| Successful grasps / missed grasps | 200 / 0 | 200 / 0 | 200 / 0 |
| Centre error mean / median / p95 / max | 0.522 / 0.492 / 1.041 / 1.415 mm | 0.423 / 0.387 / 0.830 / 1.237 mm | 0 |
| Centre predictions > 5 mm / > 10 mm | 0 / 0 | 0 / 0 | |
| Orientation error mean / max | 1.17° / 4.48° | 1.13° / 4.79° | 0 |
| Motion-planning failures / collision episodes | 0 / 0 | 0 / 0 | 0 / 0 |
| Mean completion time (simulated) | 5.63 s | 5.63 s | 5.63 s |
| Perception step on the laptop (incl. MuJoCo render) | 8.2 ms | 6.1 ms | |

In Gate 2 the same held for all four configurations, FP32 and INT8, on another 100 scenes each (100 %).

**Failure analysis.** There were no failures to attribute in any end-to-end run. The planned
attribution (CNN localisation error > 10 mm, orientation error > 35°, IK / planning rejection,
grasp physics, sequencing) is implemented in `eval_e2e.py` and recorded per episode. Evidence that
each subsystem has margin: the largest CNN error (1.6 mm) is 6× inside the measured 10 mm grasp
tolerance; the largest orientation error (5.8°) is 7× inside ±40°; the oracle reaches 100 % on the
same scenes; the IK plan check passes everywhere in the spawn area; completion times equal the oracle's.
Camera-calibration error is zero in simulation by construction — see section 13 for its effect on
real hardware.

**Measured laptop latencies (full128, batch 1):** crop + resize ≈ 1.0 ms; CNN FP32 0.69 ms on CPU,
1.08 ms on the RTX 5060 (launch overhead dominates at this size); INT8 NumPy reference 3.6 ms (a
correctness reference, not optimised); packet decode + pixel-to-world 0.03 ms.

## 11. INT8 quantisation and export

* **Post-training quantisation was enough** (no QAT): BN folded; per-output-channel symmetric INT8
  weights; uint8 activations with zero point 0 (zero padding stays exact); INT32 biases and
  accumulators; requantisation `y = clamp((acc·M0 + 2^(sh−1)) >> sh, 0, 255)` with M0 15-bit
  (16,738 … 32,706) and shift 22 … 25 (fixed-point multipliers within 2.7·10⁻⁵ of the real ones);
  INT32 head output, no requantisation.
* **Calibration finding:** activation ranges must come from the maximum. The brick is the tail of the
  activation distribution, so percentile clipping (99.99th / 99.9th) raised the INT8 validation error
  from 0.53 mm to 1.96 / 5.35 mm.
* FP32 → INT8 cost: +0.11 mm mean, +0.16 mm p95 on the test split; no change in pick-and-place.
* **Sizes:** INT8 parameters 16,096 B (15,448 weights + 384 bias + 176 M0 + 88 shift); FP32 folded
  62,176 B; FP32 checkpoint 70,773 B.
* **Accumulators:** ≤ 19 bits used on the test set, 25 bits worst case; no activation saturates at 255;
  81 / 55 / 55 / 40 % of conv1–conv4 outputs are zero.
* **Export** (`export/full128/`, 415 files, 28 MB): `SPEC.md`, `model_config.json`, `quant_params.json`,
  `calibration.json`; weights, biases, M0 and shift per layer as `.mem` ($readmemh), `.bin` and `.npy`
  (weights `[cout][ky][kx][cin]`, activations HWC); FP32 checkpoint and folded FP32 weights; 23 reference
  vectors (14 test scenes, 2 empty, 2 shifted lighting, 2 occlusion, all-zero, all-255, random bytes),
  each with the input, **every layer's INT32 accumulators and uint8 outputs**, the full head map, the
  34-byte packet and the decoded result; `reference_int8.py` and `verify_vectors.py` (NumPy only).
* **Checks:** the NumPy reference equals the PyTorch integer emulation on all 1,600 test/subset images
  at every layer; `verify_vectors.py` reproduces all 230 stored tensors/packets bit-exactly; it also
  compares your RTL dumps (`--dut`).
* **34-byte packet:** byte 0 = row i, byte 1 = column j (uint8) of the first maximum of head channel 0
  in raster order; bytes 2–33 = the 8 INT32 head accumulators of that cell, little-endian two's complement
  (objectness, dx, dy, log w, log h, cos 4φ, sin 4φ, reserved = 0). Present ⇔ objectness accumulator ≥ 0.
  Full definition and decode formulas: `export/full128/SPEC.md`.

## 12. FPGA feasibility (THEORETICAL; details in `FPGA_FEASIBILITY.md`)

* Storage: 15.7 KiB of parameters; peak live activations 80 KiB (input + conv1 output); 35–48 of the
  100 RAMB18 for the three buffering options illustrated (weights included); no external memory needed.
* Compute at 100 MHz: 56.7 ms (1 PE), 14.2 ms (4), 3.54 ms (16), 1.77 ms (32), 0.886 ms (64) ideal;
  example 8×8 mapping 1.12 ms (79 % utilisation, conv1's 3 input channels are the main loss), 4×4 3.73 ms.
* DSP48E1: 20 (4×4) to 72 (8×8) at one MAC per DSP plus requantisation lanes, 40 for 8×8 if two INT8
  MACs are packed per DSP — of 90. Accumulator registers ≈ 3,072 FF for 8×8. LUTs not estimated.
* Bandwidth: 128 B/cycle with no reuse versus < 6 B/cycle (conv1–conv4) if every tensor moves once —
  data reuse is the design problem, not raw capacity.
* UART: image 491.5 ms + compute ~1 ms + packet 0.34 ms ≈ 493 ms; the link is 99.8 % of it.
* Both a 4×4 and an 8×8 array are realistic for this network; at 1 Mbaud their end-to-end latencies
  differ by 0.5 %.

## 13. Transfer to the real setup: what will matter

Camera-calibration sensitivity (COMPUTED: the image from the true camera is mapped to the world with a
slightly wrong calibration; worst and mean over the full spawn area):

| Calibration error | Mean / max position error |
|---|---|
| Camera position offset 1 / 2 / 5 mm (horizontal) | 1.0 / 2.0 / 5.0 mm (one-to-one) |
| Camera height 2 / 5 mm | 0.40 / 0.84 mm · 1.01 / 2.10 mm |
| Camera tilt 0.1° / 0.25° / 0.5° / 1° | 0.91 / 2.27 / 4.55 / 9.10 mm mean (max 10.3 mm at 1°) |
| Camera rotation about vertical 0.5° / 1° | 0.88 / 1.77 mm mean (max 3.68 mm at 1°) |
| Focal length −0.6 % (fovy +0.25°) | 0.61 mm mean, 1.28 mm max |
| Table-height error 5 mm | 1.01 mm mean, 2.10 mm max |

**Camera tilt is the critical parameter:** 1° of tilt error alone uses the whole 10 mm grasp tolerance.
For the real Hiwonder camera, plan to calibrate intrinsics (incl. lens distortion, which the simulation
does not have) and extrinsics to about ±0.2° and ±2 mm, e.g. with a calibration board on the table.
Other sim-to-real gaps: real images (noise, blur, exposure, background, shadows), table texture, the
real arm's joint offsets and gripper compliance (duplo_vla's README notes the real SO-101 zeros differ
from MuJoCo Menagerie's), and the brick's real friction.

## 14. Decisions and trade-offs

| Decision | Why | Cost / alternative |
|---|---|---|
| Single-piece env built from duplo_vla's geometry; IK copied, expert rewritten as an FSM that never reads the simulator | the CNN path must not see ground truth | duplo_vla code is copied, not imported (it stays untouched) |
| Camera re-centred 4–5 cm, same height/FOV | keep the whole full arc in view | differs slightly from duplo_vla's camera |
| New park pose | old ready pose covered the workspace in the camera image | extra READY move at the start (≈ 1 s) |
| Centred grasp point | widens the all-direction position tolerance from 6 to 10 mm | none measured (oracle still 100 %) |
| Fixed crop per workspace, square, zero padding | keeps aspect ratio and one exact label transform | full128: 44 % of the input rows lie outside the spawn area's bounding box (10 % is zero padding beyond the sensor) |
| Detection head trained on 3×3 neighbourhood + focal loss | any argmax cell decodes correctly; sub-pixel accuracy | – |
| full128 selected | lowest resolution meeting every target, full workspace | narrow128 is about 2.4× more accurate (FP32 mean) but covers 42 % of the area |
| Max activation calibration, PTQ only | percentiles clip the brick; INT8 error already 4× below target | QAT could recover ~0.1 mm (not tried) |
| uint8 activations, zero point 0; INT32 head | exact zero padding; no head precision loss | head output 32 bits per value |
| Best-cell 34-byte packet (your choice) | minimal UART traffic, simple decode | gives up the 3×3 refinement (~0.05 mm) |
| 2-epoch benchmark; GPU monitoring through NVML instead of nvidia-smi calls | epoch 1 includes one-off CUDA warm-up; avoid spawning processes during training (precaution) | – |
| Nothing installed in duplo_vla's venv; matplotlib / GUI OpenCV in `.pydeps*` | preserve duplo_vla | extra folders |

## 15. Measured versus theoretical

* **Measured (simulation / laptop):** all success rates, completion times, localisation and orientation
  errors, detection rates, training times and throughput, GPU utilisation and memory, laptop CPU/GPU
  inference latencies, INT8 accuracy (integer-exact emulation), accumulator ranges and sparsity on test data.
* **Theoretical:** every FPGA latency, cycle count, BRAM/DSP/FF estimate, bandwidth figure and UART
  timing; the calibration-sensitivity table. Nothing has been synthesised, placed or timed.

## 16. Limitations and next steps (outside this phase)

* Simulation only; see section 13. The next real-world step is camera calibration and a small set of
  real labelled images to measure the sim-to-real error before trusting the 0.5 mm figures.
* Perception with the arm parked only; looking again during the approach would need occlusion
  examples in training (recall under arm occlusion is 21.5 %).
* Two shifted-lighting scenes in 200 were missed (confidence < 0.5) in both FP32 and INT8; wider
  lighting augmentation would address it if the real lighting varies more than the training range.
* The UART dominates FPGA end-to-end latency; a faster link or fewer bytes per image would be needed to
  see the accelerator's speed end to end.
* Your FPGA work: design the array/dataflow/memory, then check it with `verify_vectors.py --dut`.

## 17. Deliverables

| # | Deliverable | Where |
|---|---|---|
| 1 | Separate project directory | `SO101Sim\duplo_fpga` (own git repo, local commits only) |
| 2 | Working MuJoCo simulation | `env.py`, `camera.py`, `common.py` |
| 3 | Verified oracle IK controller | `fsm.py`, `ik.py`, `oracle_eval.py`, `reach_check.py`, `tolerance_sweep.py`; `outputs/oracle/`, `outputs/tolerance/` |
| 4 | Dataset generation scripts | `gen_dataset.py`, `make_inputs.py`, `data.py` |
| 5 | Labelled image dataset | `data/full/`, `data/narrow/` (not in git: 2.4 GB) |
| 6 | CNN implementation | `model.py` |
| 7 | Training scripts | `train.py` |
| 8 | Evaluation scripts | `eval_cnn.py`, `eval_e2e.py`, `cnn_runtime.py`, `packet_runtime.py`, `calib_sensitivity.py` |
| 9 | Best FP32 checkpoint | `outputs/train/full128/best.pt` (copy in `export/full128/fp32/`) |
| 10 | Quantised INT8 model | `quantize.py`, `outputs/quant/full128/`, `export/full128/` |
| 11 | Exported weights and reference test vectors (with every intermediate layer) | `export/full128/` (`SPEC.md`) |
| 12 | Interactive MuJoCo viewer | `watch.py` (default: final INT8 packet pipeline; R / N / SPACE / Q) |
| 13 | Training-loss and localisation plots | `outputs/gate2/training_curves.png`, `error_cdf.png`, `fp32_vs_int8.png` |
| 14 | End-to-end robotic evaluation | `outputs/e2e/` (`full128_int8_final`, `full128_fp32_final`, Gate 2 runs) |
| 15 | FPGA feasibility report | `outputs/final/FPGA_FEASIBILITY.md` |
| 16 | README | `README.md` |
| – | Gate reports, this report | `outputs/gate2/GATE2_REPORT.md`, `outputs/final/FINAL_REPORT.md` |

![viewer](viewer_snapshot.png)
