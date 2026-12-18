# Extended-reach gripping for the simulated SO-101 — research notes and status

Paused 2026-12-15 19:47 EST. Simulation only. Nothing in `duplo_fpga`, `pick_n_place_FPGA`, the CNN,
the FPGA bitstream or the physical arm was changed. No process is left running.

## Goal

Let the simulated arm pick the brick anywhere the FPGA detector can see it, not only inside the
trained blue band. The detector already finds bricks outside the band; the limit was the controller.

## Why the arm refused far spots

* duplo_fpga's controller (`fsm.py`) accepts only targets inside the blue band (+15 mm) and always
  grips with the fingers straight down.
* Measured in this MuJoCo model: a straight-down grip at table height reaches about **285 mm** from
  the shoulder pan axis. The blue band is 150–275 mm, so the arm could already reach about twice
  the band with the same grip (green on `selftest_out/reach_map.png`).
* The spot in the screenshot (x 329, y 153 mm) is 328 mm out: refused as `outside_workspace`, and
  also `unreachable` with a straight-down grip.

## Research findings

* The SO-101 has 5 arm joints + gripper. A 5-joint arm cannot match every position *and* every
  gripper orientation; IK tracks position exactly and orientation best-effort (NVIDIA IsaacTeleop
  SO-101 notes; Vatsal & Hoffman on 5-DoF IK being over-constrained).
* The free choice a 5-joint arm has is the gripper **pitch** in the arm's vertical plane. Small
  4–5-DOF arms are commanded as x, y, z + pitch (Interbotix interface; the hobby example computes the
  wrist angle that keeps a chosen gripper pitch).
* Reachability-aware grip selection: generate grip candidates, drop the ones IK cannot reach, use
  the best remaining one (Learning to Generate 6-DoF Grasp Poses with Reachability Awareness).
* Non-top grips should close the jaws perpendicular to gravity (horizontal) (Hierarchical Salient
  Object Detection for Assisted Grasping). With fingers tilted along the arm's plane, that means the
  jaws close sideways (tangential), across the brick faces nearest to that direction.
* The TCP must be between the jaws, not on the fixed jaw tip, or IK-aligned grips collide (NVIDIA
  forum thread on SO-ARM101). duplo_fpga's env already defines a `tcp` site between the pads.
* Reach figures: one vendor page lists ~500 mm reach for the SO-101; the project itself publishes no
  official reach figure. Table-height gripping reach is less than the arm's stretched-out length.

### Measured reach of tilted grips (IK + table/bin collision check, grasp pose only, straight ahead)

| Fingers tilted outward | Farthest grip from shoulder |
|---|---|
| 0° (straight down) | 275–285 mm |
| 10° | 310–320 mm |
| 20° | 335 mm |
| 30° | 360 mm |
| ≥ 40° | none (gripper hits the table / pose not reachable) |

## What is built (dashboard folder only)

* `reach_fsm.py` — `ReachFSM`, a subclass of duplo_fpga's `PickPlaceFSM`. Same states, speeds,
  grasp check and safety retreat. Tries 0°, 10°, 20°, 30° outward tilt (smallest first), jaws
  sideways when tilted, IK from 4 starting poses at the grasp, hover (75/60/50 mm) and lift
  (88/75/60 mm) heights, plus the table/bin collision check. Tilt ramps in beyond 250 mm, is held
  during the pick and ramps out while carrying; jaws keep their angle to the arm while carrying.
  Refuses `too_close_to_base` (< 110 mm), `too_far` (> 400 mm) or `unreachable`.
* `reach_sweep.py` — full simulated pick-and-place on a 3 cm grid over the whole detector view,
  original controller vs ReachFSM, using the brick's TRUE pose (tests the arm/controller only).
  Writes `selftest_out/reach_sweep.png` and `.json`.

## Results so far

Sweep v1 (1 brick angle per spot, 186 spots):

| Controller | Picked and placed | Blue band |
|---|---|---|
| Original, straight-down only (band check off) | 105 / 186 | 50 / 50 |
| ReachFSM v1 (0–30° tilt) | 146 / 186 | 50 / 50 |

ReachFSM v1 used 0° at 108 spots, 10° at 4, 20° at 16, 30° at 18. Remaining failures:

* **Right next to the base (< ~110 mm from the shoulder):** forced-tilt tests with 0, −10, −20, −30°
  (fingers tilted back toward the base) all mostly failed (unreachable or missed grasp). From about
  110 mm out the straight-down grip worked. → R_MIN set to 110 mm.
* **Far corners (> ~360–400 mm):** out of reach at every tilt.
* **A few far spots depend on the brick's angle** (e.g. 305 mm: one angle unreachable at every
  tilt, another fine at 10°+). → v2 adds more IK starting poses.

## Not done yet (next steps)

1. Run sweep v2 (current `reach_fsm.py`: R_MIN 110 mm, multi-start IK) with **3 brick angles per
   spot** — `reach_sweep.py` is already updated for that but has not been run.
2. Fix any spots that pass planning but drop or miss the brick (check jaw alignment for bricks
   rotated ~45° from sideways at 20–30° tilt).
3. Add a controller choice to the placement bench (`dashboard_placement.py`): "Original (blue band,
   straight down)" / "Extended reach (tilted grips)", then one run with the FPGA estimate at a far
   spot such as (329, 153) mm.
4. Optional later: retrain the detector on the whole yellow box (asked about, then paused by you).

## Resume

```
cd C:\Coding_projects\so101_test_dashboard
"%USERPROFILE%\Documents\SO101Sim\.venv\Scripts\python.exe" -B reach_sweep.py --step 0.03 --workers 12
```

## Sources

* SO-101 specs (vendor, ~500 mm reach): https://www.roboticscenter.ai/en/hardware/so-101/specs
* SO-101 overview (no official reach figure): https://aiwiki.ai/wiki/so_101/raw
* NVIDIA IsaacTeleop, SO-101 5-DOF retargeter: https://nvidia.github.io/IsaacTeleop/release/1.3.x/references/retargeting/so101.html
* Vatsal & Hoffman, Analytical IK for a 5-DoF arm: https://arxiv.org/abs/2011.07286v1
* Interbotix Python-ROS interface: https://docs.trossenrobotics.com/interbotix_xsarms_docs/python_ros_interface.html
* PincherX-100 notes (4-DOF limits): https://campus-rover.gitbook.io/lab-notebook/fiiva/interbotixpincherx100
* Gripper-pitch arm example: https://wokwi.com/projects/433020712566591489
* Reachability-aware grasp selection: https://arxiv.org/pdf/1910.06404
* Top vs side grasps, jaws perpendicular to gravity: https://arxiv.org/pdf/1701.04284
* SO-ARM101 EE frame on the fixed jaw causing collisions: https://forums.developer.nvidia.com/t/so-arm101-ee-frame-alignment-issue-fixed-jaw-causes-collision-best-strategy-in-isaac-sim-with-lula-ik/368790
