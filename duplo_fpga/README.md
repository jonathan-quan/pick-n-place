# duplo_fpga — FPGA-friendly CNN + IK pick-and-place of one DUPLO brick (SO-101, MuJoCo)

A fixed overhead camera sees one 2×2 DUPLO brick (red or blue) on the table. A small CNN
(designed for a later INT8 systolic-array accelerator on a Basys 3) finds the brick centre and
orientation; the laptop turns that into world coordinates, plans with mathematical IK and runs a
finite-state machine that picks the brick and drops it in a fixed bin.

    overhead camera -> CNN -> brick (u, v, angle) -> pixel-to-world -> IK -> FSM -> SO-101

No VLA, no policy learning, no RL: only the vision CNN is trained. No FPGA RTL yet.
The previous SmolVLA project (`..\duplo_vla`) is untouched; this folder only reads its
Python environment and reuses copied/adapted code (IK, scripted grasp) with attribution.

## Status

| Gate | What | State |
|---|---|---|
| 1 | Single-piece sim, camera model, FSM + IK controller, oracle baseline, grasp-tolerance sweep | done, approved |
| 2 | Datasets, 4 input configurations trained and compared, INT8 PTQ, hardware estimates | done, approved: **full128** selected (`outputs/gate2/GATE2_REPORT.md`) |
| 3 | INT8 export with 34-byte best-cell packet, reference vectors with every layer, final 200-scene evaluation, FPGA feasibility report, interactive viewer, final report | done (`outputs/final/FINAL_REPORT.md`, `outputs/final/FPGA_FEASIBILITY.md`, `export/full128/SPEC.md`) |
| next | Your FPGA design (array, dataflow, memory); verify it with `export/full128/verify_vectors.py --dut <dumps>` | not started (no RTL in this project) |

Headline (MEASURED in simulation): deployed INT8 path 0.53 mm mean / 1.01 mm p95 localisation error on
1,000 test images; 200/200 pick-and-place on unseen scenes (100 red, 100 blue).

## Environment

* Windows, PowerShell, run from this folder.
* Python: `..\duplo_vla\.venv\Scripts\python.exe` (Python 3.12, torch 2.14.1+cu130, mujoco 4.0.1).
  Nothing was installed into that venv. matplotlib (plots only) lives in `.pydeps\` (used by
  `gate2_report.py`) and the GUI build of OpenCV 4.13 in `.pydeps_gui\` (used by `watch.py`; the
  venv's OpenCV is the headless build). Recreate them with
  `..\duplo_vla\.tools\Scripts\uv.exe pip install --python ..\duplo_vla\.venv\Scripts\python.exe --target .pydeps --no-deps matplotlib contourpy cycler fonttools kiwisolver pyparsing`
  and `... --target .pydeps_gui --no-deps "opencv-python==4.13.*"`.
* Arm model: `..\mujoco_menagerie\robotstudio_so101` (or `SO101_MODEL_DIR`).

In the commands below, `py` means `..\duplo_vla\.venv\Scripts\python.exe`.

## Reproduce

```powershell
py check_setup.py                       # camera model vs renderer, park pose, calibration.json
py reach_check.py                       # IK/plan check over a dense grid of both spawn areas
py oracle_eval.py --workspace full --trials 200      # oracle baseline (ground-truth poses)
py oracle_eval.py --workspace narrow --trials 200
py tolerance_sweep.py --workspace full --tag centred # how wrong may an estimate be?

py gen_dataset.py --workspace full      # 10,600 lossless 640x480 renders + labels (~75 s)
py gen_dataset.py --workspace narrow
py make_inputs.py --workspace full      # full128 / full160 / full192 tensors from the same PNGs
py make_inputs.py --workspace narrow    # narrow128

py train.py --config full128 --bench    # 2-epoch benchmark: data, GPU, loss, throughput, ETA
py train.py --config full128            # ~1.5-2 min on the RTX 5060 Laptop
py eval_cnn.py --config full128 --device cpu         # test split + subsets, mm errors
py quantize.py --config full128                      # BN fold + INT8 PTQ (integer-exact)
py eval_cnn.py --config full128 --int8
py eval_e2e.py --config full128 --precision fp32     # 100 unseen scenes, CNN-driven robot
py eval_e2e.py --config full128 --precision int8
py hw_estimates.py                      # MACs, memory, BRAM, latency, UART (theoretical)
py int8_check.py                        # accumulator widths, requant ranges, sparsity on test data
py gate2_report.py                      # tables + plots for the Gate 2 report

# Gate 3 (selected model full128)
py export_int8.py                       # export/full128/: SPEC.md, weights (.mem/.bin/.npy), vectors, self-checks
py eval_e2e.py --config full128 --pipeline packet --episodes 200 --seed-start 2000 --tag _final
py eval_e2e.py --config full128 --precision fp32 --decode argmax --episodes 200 --seed-start 2000 --tag _final
py calib_sensitivity.py                 # effect of camera-calibration errors (computed)
py feasibility.py                       # outputs/final/FPGA_FEASIBILITY.md
py watch.py                             # interactive viewer, final pipeline (R new scene, SPACE pause, Q quit)
py watch.py --pipeline torch            # viewer, the four Gate 2 configurations
```

The export folder is self-contained and needs only NumPy:

```powershell
cd export\full128
py reference_int8.py vectors\v00_test0\input.mem   # packet + decoded estimate for one input
py verify_vectors.py                               # all 23 vectors, every layer, bit-exact
py verify_vectors.py --dut C:\path\to\rtl_dumps    # compare your RTL's .mem dumps
```

## Files

| File | Purpose |
|---|---|
| `common.py` | Every shared constant: geometry, colours, bin, camera, workspaces, CNN configs, seed ranges |
| `camera.py` | Pinhole model (projection, pixel→world on the brick-top plane, image↔world angle), crop/resize spec |
| `env.py` | MuJoCo scene (Menagerie SO-101 + table + fixed bin + one brick), rendering, masks, ground truth |
| `ik.py` | Damped-least-squares pose IK, copied unchanged from duplo_vla |
| `fsm.py` | Laptop-side controller: plan checks + READY→APPROACH→ALIGN→DESCEND→CLOSE→LIFT→TRANSPORT→RELEASE→RETURN |
| `episode.py` | One episode: perceive once (arm parked) → plan → run FSM → score |
| `oracle_eval.py`, `reach_check.py`, `tolerance_sweep.py` | Gate 1 controller validation |
| `park_search.py`, `check_setup.py` | Park pose search; camera/renderer consistency checks |
| `gen_dataset.py`, `make_inputs.py`, `data.py` | Dataset rendering, CNN inputs, label transforms |
| `model.py` | CNN, output encoding, loss, decoding (the encoding is documented at the top of the file) |
| `train.py`, `eval_cnn.py`, `cnn_runtime.py`, `eval_e2e.py` | Training, vision metrics, deployed perception, robot evaluation |
| `quantize.py` | BN folding, INT8 post-training quantisation, integer-exact reference forward pass |
| `hw_estimates.py`, `gate2_report.py`, `int8_check.py` | Hardware estimates; Gate 2 tables and plots; INT8 width/sparsity check |
| `export_int8.py`, `export_src/` | Builds `export/full128/` (spec template, NumPy reference, vector checker) |
| `packet_runtime.py` | Deployed perception path: crop → INT8 reference → 34-byte packet → laptop decode → world |
| `calib_sensitivity.py`, `feasibility.py` | Camera-calibration sensitivity; FPGA feasibility report |
| `watch.py` | Interactive MuJoCo viewer + camera/CNN overlay window (GUI OpenCV from `.pydeps_gui`) |

## Data layout

`data/<workspace>/images/<split>/<idx>.png` — lossless 640×480 originals (kept so other input
resolutions can be made without re-rendering); `labels.csv` — native-pixel and world labels;
`calibration.json` — camera + crops; `inputs/<config>/<split>.npy` — uint8 CNN inputs.

`labels.csv` columns: `split, idx, seed, file, present, color, lighting, arm` (park / occluding),
`x, y, z` (brick centre, m), `yaw` (rad), `yaw90` (yaw wrapped to ±45°, the 2×2 symmetry),
`tilt_deg`, `u, v` (top-face centre, native px, continuous coordinates), `phi90` (image-plane
angle of a brick side, wrapped to ±45°), `bb_*` (visible-pixel box), `fbb_*` (box with the arm
hidden), `vis_px, full_px, visibility` (fraction of the brick not covered by the arm).

Splits: train 8,000 / val 1,000 / test 1,000 (exactly 50 % red / 50 % blue each), plus
evaluation-only subsets of 200: `empty`, `occlusion` (arm covering 15–95 % of the brick),
`lighting` (light outside the training range). Every scene has its own seed from a
split-specific range, so no scene appears in two splits.
