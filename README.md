# Pick and Place

A MuJoCo simulation of an SO-101 picking up a red or blue DUPLO brick and dropping it into a bin. An overhead camera feeds a bit-exact INT8 detector reference; the decoded packet drives inverse kinematics and the simulated arm. The placement bench includes an interactive detector view, adjustable brick placement and a synchronized overview.

## Run on Windows (PowerShell)

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r test_bench\requirements.txt
    git clone https://github.com/google-deepmind/mujoco_menagerie.git
    git -C mujoco_menagerie checkout b0655057a9df2abe39ea7fc989914ba6f248301c
    .\test_bench\launch_placement.cmd

Select **CPU reference fallback** to run without hardware. Instead of cloning Menagerie into this directory, you can point SO101_MODEL_DIR at an existing robotstudio_so101 model folder. For training or the PyTorch viewer, install PyTorch separately.

## Check the simulation

    .\.venv\Scripts\python.exe -B test_bench\dashboard.py --selftest
    .\.venv\Scripts\python.exe -B test_bench\dashboard.py --simtest
    .\.venv\Scripts\python.exe -B test_bench\dashboard_placement.py --placement-test cpu

- duplo_fpga/: MuJoCo scene, IK, pick controller, dataset generator, training scripts, and exported model.
- test_bench/: interactive simulators, launchers, and reach/grip tests.
- model/full128/ and verification/vectors/: detector model and fixtures used by the dashboard.

The bench retains the optional detector UART client and read-only chip-map metadata. It does not command a physical arm. The FPGA build and bitstream, real-arm calibration and raw generated training datasets are not included.
