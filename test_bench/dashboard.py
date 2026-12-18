"""Local SO-101 detector bench. Run using launch.cmd. Simulation only: no physical-arm interface.

Both image panes come from ONE duplo_fpga MuJoCo scene (one DuploEnv, one MjData):
  left   = the fixed detector camera "top" (its own renderer). Its frame is cut with the deployed
           full128 calibration (pick_n_place_FPGA/model/full128/calibration.json, CropSpec.apply)
           into the 128x128 RGB input, exactly as duplo_fpga's packet_runtime does;
  middle = the wide overview camera (env.render_view: separate renderer, same MjData): arm, brick, bin.

"Run simulated pick-and-place" is duplo_fpga's episode (episode.run_episode) stepped live:
  one inference on the parked-arm detector frame -> 34-byte packet -> laptop decode and
  pixel-to-world (packet_runtime.PacketPerceiver) -> fsm.PickPlaceFSM -> env.step at 30 Hz in
  real time, both panes re-rendered from the same state. Simulator ground truth is used only to
  score the run (env.success(): brick in the bin, at rest, gripper open), never to aim.
  The estimate comes from the FPGA over UART. The CPU reference is used only when
  "CPU reference fallback" is selected, and is labelled as such everywhere.

    launch.cmd                            GUI
    python dashboard.py --selftest        23 saved golden vectors on the CPU reference (no window, no serial)
    python dashboard.py --simtest         same-scene checks + one detector test on golden scene v00 (no window, no serial)
    python dashboard.py --smoke           builds the GUI hidden, waits for the startup scene and CPU result, exits
    python dashboard.py --run-test fpga   hidden GUI, clicks "Run simulated pick-and-place" with the FPGA source
    python dashboard.py --run-test cpu    the same with the CPU reference fallback selected
"""
import csv
import hashlib
import json
import math
import queue
import re
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = ROOT / "model/full128"
GATE67 = ROOT / "reports/gate67/implementation"
SIM = HERE.parent / "duplo_fpga"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SIM), str(HERE / "deps"), str(ROOT / "host"), str(MODEL)]
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from chip_panel import ChipPanel
from serial.tools import list_ports
from env import DuploEnv
from camera import CropSpec, PinholeCamera, make_crop
from common import COLOR_NAMES, DT
from episode import classify
from fsm import FSMParams, PickPlaceFSM
from packet_runtime import PacketPerceiver
from accel_host import Accel, read_mem
from reference_int8 import Int8Model, decode_packet, input_px_to_world

BG, PANEL, TEXT, MUTED, GREEN, GOLD, RED = "#101820", "#192630", "#edf3f5", "#a5bac6", "#66ddc5", "#ffbf70", "#ff7a7a"
CPU_TAG, FPGA_TAG, TARGET = "#8ab8ff", "#ff9ad5", "#ff4fd8"
CHIP_W = 600                     # Gate 7 die map: canvas width of the full-height right-hand column (px)
PLACEMENT = HERE / "placement_export"   # Vivado placement export of implemented.dcp (export_placement.cmd)


def chip_width(root, want=CHIP_W):
    """Die-map column width: `want` px where the screen has room, never below 440."""
    return int(max(440, min(want, root.winfo_screenwidth() - 1320 - 80)))


def window_width(root, want=CHIP_W):
    """The original 1320 px bench plus the die-map column."""
    return 1320 + chip_width(root, want) + 34
model = Int8Model()
vectors = ROOT / "verification/vectors"
names = (vectors / "list.txt").read_text().split()
CALIB = json.loads((MODEL / "calibration.json").read_text())
CROP = CropSpec(**{k: CALIB["crop"][k] for k in ("key", "workspace", "out", "u0", "v0", "size")})
# The duplo_fpga watch.py viewer camera: arm, spawn area and the single bin in one view.
OVERVIEW = dict(lookat=(0.15, -0.02, 0.06), distance=0.85, azimuth=200.0, elevation=-32.0)
# duplo_fpga test scenes 0-13 (seed 3,000,000 + idx, red/blue alternating, "train" lighting,
# arm parked) are the sources of golden vectors v00-v13 (export_int8.py, gen_dataset.py).
TEST_SEED = 3_000_000
GOLDEN_SCENES = {TEST_SEED + i: f"v{i:02d}_test{i}" for i in range(14)}
SETTLE_STEPS, STEP_CAP = 20, 1200          # as episode.run_episode (settle=20, step_cap=1200)
UART_DEADLINE_S = 10.0
SOURCE_LABEL = {"fpga": "FPGA / UART", "cpu_fallback": "CPU FALLBACK (no FPGA)", "cpu": "CPU reference"}
STAGES = [
    ("INFER", "Infer", "One detector inference on the parked-arm detector frame"),
    ("PLAN", "Plan", "Checking workspace, IK reach and collisions for the packet's estimate"),
    ("READY", "Ready", "Moving from park to the ready pose"),
    ("APPROACH", "Reach", "Reaching above the brick"),
    ("ALIGN", "Align", "Turning the jaws to the brick"),
    ("DESCEND", "Descend", "Lowering to grasp height"),
    ("CLOSE", "Grip", "Closing the gripper on the brick"),
    ("LIFT", "Lift", "Lifting the brick"),
    ("TRANSPORT", "Carry", "Carrying the brick to the bin"),
    ("RELEASE", "Drop", "Opening the gripper over the bin"),
    ("RETURN", "Return", "Returning to the ready pose"),
    ("SETTLE", "Settle", "Holding still while the brick comes to rest"),
    ("VERIFY", "Verify", "Checking the result with simulator ground truth"),
]
STAGE_KEYS = [k for k, _, _ in STAGES]
STAGE_NAME = {k: n for k, n, _ in STAGES}
STAGE_DESC = {k: d for k, _, d in STAGES}


def inputs(name):
    image = bytes(read_mem(vectors / name / "img_hwc.mem", 2))
    expected = bytes(read_mem(vectors / name / "exp_packet.mem", 2))
    return np.frombuffer(image, np.uint8).reshape(128, 128, 3), expected


def reference(name):
    frame, expected = inputs(name)
    out = model.run(frame)
    return frame, out, out["packet"] == expected


def view_packet(frame, packet):
    d = decode_packet(packet, model.cfg)
    im = Image.fromarray(frame).resize((288, 288))
    if d["present"]:
        x, y, w, h = [d[k] * 2.25 for k in ("u", "v", "w", "h")]
        ImageDraw.Draw(im).rectangle((x-w/2, y-h/2, x+w/2, y+h/2), outline=GREEN, width=3)
    return im, f"{'Brick detected' if d['present'] else 'No brick'}   |   confidence {d['conf']:.1%}"


def estimate(packet):
    """Laptop decode of a 34-byte packet: input-pixel box -> table-top world point (deployed calibration)."""
    d = decode_packet(packet, model.cfg)
    return d, (input_px_to_world(d["u"], d["v"], d["phi"], CALIB) if d["present"] else None)


def gt_note(packet, gt):
    d, w = estimate(packet)
    if not d["present"]:
        return "Sim ground truth (debug only): a brick is present, but none was reported"
    return f"Sim ground truth (debug only): centre error {1000 * math.hypot(w['x'] - gt['x'], w['y'] - gt['y']):.1f} mm"


def scene_check(snap, packet):
    """Golden comparison for the 14 golden test scenes, plus a simulator ground-truth note."""
    notes, verdict = [gt_note(packet, snap["gt"])], None
    if snap["golden"]:
        gold_img, gold_pkt = inputs(snap["golden"])
        diff = int(np.count_nonzero(snap["crop"] != gold_img))
        if diff == 0:
            verdict = "PASS" if packet == gold_pkt else "FAIL"
            notes.insert(0, f"Golden scene {snap['golden']}: input bit-identical, packet "
                            f"{'matches' if verdict == 'PASS' else 'DIFFERS from'} the golden packet")
        else:
            notes.insert(0, f"Golden scene {snap['golden']}, but the rendered input differs in {diff} bytes; packet not compared")
    return verdict, "\n".join(notes)


def gate7_status():
    """Read-only summary of the canonical Gate 6/7 records (nothing is written)."""
    try:
        lines = (GATE67 / "timing_summary.rpt").read_text().splitlines()
        top = next(i for i, l in enumerate(lines) if "Design Timing Summary" in l)
        head = next(i for i in range(top, len(lines)) if lines[i].strip().startswith("WNS(ns)"))
        wns, _, setup_fail, _, whs, _, hold_fail = lines[head + 2].split()[:7]
        route = (GATE67 / "route_status.rpt").read_text()
        route_err = re.search(r"nets with routing errors\.*\s*:\s*(\d+)", route).group(1)
        gates = {}
        for line in (ROOT / "PROGRESS.md").read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 2 and cells[0].startswith(("Gates 6 and 7", "Gate 8")):
                gates[cells[0].split(":")[0]] = cells[1]
    except Exception as e:
        return None, f"Gate 7 status unavailable ({type(e).__name__})", ""
    ok = float(wns) >= 0 and float(whs) >= 0 and setup_fail == hold_fail == route_err == "0"
    timing = (f"Gate 7 post-route timing {'PASS' if ok else 'FAIL'}  ·  WNS {float(wns):+.3f} ns  ·  "
              f"WHS {float(whs):+.3f} ns  ·  {route_err} routing errors")
    record = f"PROGRESS.md:  Gates 6-7 {gates.get('Gates 6 and 7', '?')}  ·  Gate 8 {gates.get('Gate 8', '?')}"
    return ok, timing, record


def fpga_ports():
    """FT2232 (Basys 3) UARTs only. No other serial device is ever offered or opened."""
    return [p.device for p in list_ports.comports() if (p.vid, p.pid) == (0x0403, 0x6010)]


class WireTap:
    """Pass-through around the open Basys 3 serial port. Every call and every byte goes to the port
    unchanged; it only reports (note(kind, **info)) when a request frame starts and finishes leaving
    the laptop and when the first reply byte arrives. Used by the chip-map animation."""

    def __init__(self, port, note):
        object.__setattr__(self, "_port", port)
        object.__setattr__(self, "_note", note)
        object.__setattr__(self, "_wait", False)

    def _tell(self, kind, **info):
        try:
            self._note(kind, **info)
        except Exception:
            pass

    def write(self, data):
        cmd = data[2] if len(data) > 2 and bytes(data[:2]) == b"\xA5\x5A" else None
        self._tell("tx_start", cmd=cmd, n=len(data))
        n = self._port.write(data)
        self._tell("tx_done", cmd=cmd, n=len(data))
        object.__setattr__(self, "_wait", True)
        return n

    def read(self, size=1):
        b = self._port.read(size)
        if b and self._wait:
            object.__setattr__(self, "_wait", False)
            self._tell("rx_first")
        return b

    def __getattr__(self, name):
        return getattr(self._port, name)

    def __setattr__(self, name, value):
        setattr(self._port, name, value)


def with_board(port, fn, deadline=UART_DEADLINE_S, tap=None):
    """Open the Basys 3 UART, run fn(dev) and always close it. accel_host waits for a reply sync
    for as long as bytes keep arriving, so a watchdog closes the port at the deadline.
    tap: optional note(kind, **info) callback, given the request timing by a WireTap."""
    if port not in fpga_ports():
        raise RuntimeError(f"{port} is not an FT2232 (Basys 3) UART")
    dev = Accel(port, timeout=1)
    dev.s.write_timeout = 2
    if tap is not None:
        dev.s = WireTap(dev.s, tap)
    fired = threading.Event()

    def expire():
        fired.set()
        try:
            dev.s.close()
        except Exception:
            pass
    timer = threading.Timer(deadline, expire)
    timer.daemon = True
    timer.start()
    try:
        return fn(dev)
    except Exception as e:
        if fired.is_set():
            raise TimeoutError(f"no valid reply from {port} within {deadline:.0f} s") from e
        raise
    finally:
        timer.cancel()
        try:
            dev.s.close()
        except Exception:
            pass


def check_status(dev):
    status = dev.status()
    if status["status"] != "OK" or status["version"] != 1 or status["busy"] or status["err_flags"]:
        raise RuntimeError(f"STATUS not ready: {status}")
    return status


class BoardPerceiver(PacketPerceiver):
    """duplo_fpga's deployed perception path (packet_runtime.PacketPerceiver: crop -> packet ->
    decode -> pixel-to-world) with the real Basys 3 as the FPGA side instead of the reference."""
    dev = None
    on_packet = None                                   # optional callback(packet, input) after a CRC-checked reply

    def fpga_side(self, x):
        pkt = self.dev.infer(np.ascontiguousarray(x, dtype=np.uint8).tobytes())
        if len(pkt) != 34:
            raise ValueError(f"FPGA reply has {len(pkt)} bytes, expected the 34-byte packet")
        if self.on_packet is not None:
            self.on_packet(pkt, x)
        return pkt


def pov_image(native, size=(384, 288), target=None):
    """Native detector frame with the full128 crop drawn on it (the crop runs past the top and bottom
    edges) and, during a run, the arm's target from the packet (magenta +)."""
    im = Image.fromarray(native).copy()
    draw = ImageDraw.Draw(im)
    draw.rectangle((CROP.u0, CROP.v0, CROP.u0 + CROP.size - 1, CROP.v0 + CROP.size - 1), outline=GOLD, width=3)
    if target is not None:
        u, v = target
        draw.line((u - 14, v, u + 14, v), fill=TARGET, width=3)
        draw.line((u, v - 14, u, v + 14), fill=TARGET, width=3)
    return im.resize(size, Image.Resampling.BILINEAR)


def label(parent, text="", size=11, color=TEXT):
    return tk.Label(parent, text=text, bg=PANEL, fg=color, font=("Segoe UI", size), anchor="w", justify="left")


def tag(parent, text, color):
    return tk.Label(parent, text=f" {text} ", bg=color, fg=BG, font=("Consolas", 10, "bold"))


def picture(widget, im):
    widget.photo = ImageTk.PhotoImage(im)
    widget.configure(image=widget.photo, text="")


def empty(widget, msg):
    widget.configure(image="", text=msg)
    widget.photo = None


class SimScene:
    """One duplo_fpga DuploEnv. Both views render from the same env.data. Simulation only."""

    def __init__(self):
        self.env = DuploEnv(workspace="full", render=True)
        live = make_crop(PinholeCamera.from_mujoco(self.env.model, self.env.data, self.env.cam_id), "full128")
        if live != CROP:
            raise RuntimeError(f"detector camera crop {live} differs from the deployed calibration {CROP}")
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = OVERVIEW["lookat"]
        self.view.distance, self.view.azimuth, self.view.elevation = OVERVIEW["distance"], OVERVIEW["azimuth"], OVERVIEW["elevation"]
        # The first frame from a new overview renderer is brighter than every later one (measured
        # mean 119 vs 95, then identical frame to frame), so render it once and discard it.
        self.env.render_view(self.view)
        self.seed = self.gt = None
        self.fresh = False

    def reset(self, seed):
        self.gt = self.env.reset(seed=seed, color=COLOR_NAMES[(seed - TEST_SEED) % 2], lighting="train", arm="park")
        self.seed = seed
        self.fresh = True                              # arm parked, brick as spawned: golden-comparable
        return self.render()

    def step(self, q_target):
        """One 30 Hz control step of the simulated arm (env.step: 10 physics substeps)."""
        self.fresh = False
        return self.env.step(q_target)

    def state_id(self):
        d = self.env.data
        return hashlib.sha1(np.concatenate([[d.time], d.qpos]).tobytes()).hexdigest()[:8]

    def render(self):
        """Detector frame, its 128x128 crop and the overview, all from the current MjData."""
        state = self.state_id()
        native = self.env.render_rgb()                 # fixed "top" camera, dedicated renderer
        overview = self.env.render_view(self.view)     # free camera, separate renderer
        if self.state_id() != state:
            raise RuntimeError("simulation state changed between the two renders")
        return dict(seed=self.seed, state=state, t=float(self.env.data.time), gt=dict(self.gt), native=native,
                    crop=CROP.apply(native), overview=overview, golden=GOLDEN_SCENES.get(self.seed) if self.fresh else None)

    def close(self):
        renderer = getattr(self.env, "_view_renderer", None)
        if renderer is not None:
            renderer.close()
        self.env.close()


class PickRun:
    """One duplo_fpga episode (episode.run_episode's loop, settle and scoring), advanced one 30 Hz
    control step at a time so the GUI can render every state. The controller only receives the
    joint readings and the packet's estimate; ground truth is read only in score()."""

    def __init__(self, sim, est, source, info, packet, cpu_packet):
        self.sim, self.est, self.source, self.info, self.packet, self.cpu_packet = sim, est, source, info, packet, cpu_packet
        self.fsm = PickPlaceFSM(sim.env.model, FSMParams(workspace="full"))
        self.plan_ok = self.fsm.start(sim.env.qpos(), est)
        self.fail_at = None if self.plan_ok else "PLAN"
        self.steps = self.settled = 0
        self.grasped = None
        self.prev = self.fsm.state
        self.contacts = [0, 0]
        self.log = [(0.0, self.stage)]
        self.active = True
        self.t0 = None

    @property
    def stage(self):
        if self.fsm.done or self.fsm.state == "DONE":
            return "SETTLE" if self.settled < SETTLE_STEPS else "VERIFY"
        return self.fsm.state                          # READY ... RETURN, or FAILED (recovering)

    @property
    def sim_time(self):
        return (self.steps + self.settled) * DT

    def step(self):
        env = self.sim.env
        if not self.fsm.done and self.steps < STEP_CAP:
            before = self.fsm.state
            q = self.fsm.act(env.qpos())
            a, b = self.sim.step(q)
            self.contacts[0] += a
            self.contacts[1] += b
            self.steps += 1
            if self.fsm.state == "FAILED" and before != "FAILED":
                self.fail_at = before
            if self.prev == "LIFT" and self.fsm.state != "LIFT" and self.grasped is None:
                self.grasped = bool(env.piece_pos()[2] > 0.04)
            self.prev = self.fsm.state
        elif self.settled < SETTLE_STEPS:
            self.sim.step(env.data.ctrl[env.act_ids].copy())       # env.hold(): keep the last command
            self.settled += 1
        else:
            return False
        if self.stage != self.log[-1][1]:
            self.log.append((self.sim_time, self.stage))
        return True

    def score(self):
        """Simulator ground truth, used here and only here."""
        env, gt = self.sim.env, self.sim.gt
        p = env.piece_pos()
        r = dict(success=env.success(), plan_ok=self.plan_ok, reason=self.fsm.reason, grasped=bool(self.grasped),
                 in_bin=env.in_bin(), speed=env.piece_speed(), gripper_open=env.gripper_open(), final=p.tolist(),
                 final_state=self.fsm.state, steps=self.steps, contacts=list(self.contacts))
        r["outcome"] = classify(r)
        if self.est is not None:
            r["aim_err_mm"] = 1000 * math.hypot(self.est["x"] - gt["x"], self.est["y"] - gt["y"])
        return r


class Bench:
    DIRECT_PICK_PLACE_PORT = None
    CHIP_W = CHIP_W                                    # die-map column width (the placement bench widens it)
    def __init__(self, root, auto_confirm=False, capture=None):
        self.root = root
        self.auto_confirm = auto_confirm               # --run-test only: skip the UART confirmation dialog
        self.capture = capture                         # --run-test only: (folder, prefix) for stage snapshots
        root.title("SO-101 | Detector test bench")
        root.configure(bg=BG)
        root.geometry(f"{window_width(root, self.CHIP_W)}x{min(1000, root.winfo_screenheight() - 70)}")
        self.events = queue.Queue()
        self.sim = None
        self.snap = None
        self.seed = TEST_SEED - 1        # first scene = duplo_fpga test scene 0 (golden v00)
        self.frame = None
        self.busy = False
        self.run = None
        self.pending_run = None
        self.run_result = None
        self.target_uv = None
        self.last = {"cpu": None, "fpga": None}
        self.cpu_perceiver = PacketPerceiver(MODEL)
        self.board_perceiver = BoardPerceiver(MODEL)
        self.vector = tk.StringVar(value=names[0])
        self.port = tk.StringVar()
        self.src = tk.StringVar(value="fpga")
        chip = tk.Frame(root, bg=PANEL, padx=10, pady=8)            # full-height die-map column, packed first
        chip.pack(side="right", fill="y", padx=(0, 14), pady=10)
        title = tk.Frame(root, bg=BG)
        title.pack(fill="x", padx=18, pady=(10, 4))
        tk.Label(title, text="SO-101   /   Detector test bench", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 21)).pack(side="left")
        tk.Label(title, text="PHYSICAL ARM DISABLED  ·  SIMULATION ONLY", bg=BG, fg=GREEN, font=("Consolas", 11)).pack(side="right")
        self.state = tk.Label(root, text="", bg=BG, fg=GOLD, font=("Consolas", 12), anchor="w")
        self.state.pack(fill="x", padx=20)
        cpu = tk.Frame(root, bg=BG)
        cpu.pack(fill="x", padx=18, pady=(6, 2))
        tag(cpu, "CPU REFERENCE", CPU_TAG).pack(side="left")
        tk.Label(cpu, text="laptop NumPy INT8 model, no FPGA", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=(6, 12))
        ttk.Combobox(cpu, values=names, textvariable=self.vector, width=17, state="readonly").pack(side="left")
        ttk.Button(cpu, text="Test golden vector (CPU)", command=self.demo).pack(side="left", padx=3)
        fpga = tk.Frame(root, bg=BG)
        fpga.pack(fill="x", padx=18, pady=2)
        tag(fpga, "FPGA / UART", FPGA_TAG).pack(side="left")
        tk.Label(fpga, text="Basys 3 over UART, board path not yet verified", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=(6, 12))
        self.portbox = ttk.Combobox(fpga, textvariable=self.port, width=9, state="readonly")
        self.portbox.pack(side="left")
        ttk.Button(fpga, text="Refresh UART", command=self.ports).pack(side="left", padx=3)
        for text, mode in [("Check status", "status"), ("Test golden vector (FPGA)", "vector"), ("Infer this scene (FPGA)", "camera")]:
            ttk.Button(fpga, text=text, command=lambda m=mode: self.board(m)).pack(side="left", padx=2)
        self.link = tk.Label(fpga, text="UART disconnected", bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.link.pack(side="left", padx=4)
        run = tk.Frame(root, bg=BG)
        run.pack(fill="x", padx=18, pady=(6, 2))
        tag(run, "SIMULATED PICK-AND-PLACE", GREEN).pack(side="left")
        ttk.Button(run, text="Run simulated pick-and-place", command=self.run_pick_place).pack(side="left", padx=(8, 10))
        tk.Label(run, text="Brick estimate from:", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left")
        for text, value in [("FPGA over UART (one inference)", "fpga"), ("CPU reference fallback (no FPGA)", "cpu_fallback")]:
            tk.Radiobutton(run, text=text, value=value, variable=self.src, bg=BG, fg=TEXT, selectcolor=PANEL,
                           activebackground=BG, activeforeground=TEXT, font=("Segoe UI", 10)).pack(side="left", padx=4)
        self.verdict = tk.Label(run, text=" NOT RUN YET ", bg=MUTED, fg=BG, font=("Consolas", 11, "bold"))
        self.verdict.pack(side="right")
        strip = tk.Frame(root, bg=BG)
        strip.pack(fill="x", padx=18, pady=(2, 6))
        tk.Label(strip, text="Stage:", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=(0, 4))
        self.strip = {}
        for k in STAGE_KEYS:
            w = tk.Label(strip, text=f" {STAGE_NAME[k]} ", bg=BG, fg=MUTED, font=("Consolas", 10))
            w.pack(side="left", padx=1)
            self.strip[k] = w
        self.stage_text = tk.Label(strip, text="Idle", bg=BG, fg=TEXT, font=("Segoe UI", 10), anchor="w")
        self.stage_text.pack(side="left", padx=10)
        rows = tk.Frame(root, bg=BG)
        rows.pack(fill="both", expand=True, padx=14)
        rows.columnconfigure((0, 1, 2), weight=1, uniform="panels")
        rows.rowconfigure(0, weight=1)
        self.views = {}
        self.captions = {}
        for col, (key, heading) in enumerate((("Detector POV", "Detector POV"), ("Wide view", "Wide view  /  arm, brick, bin"),
                                               ("Last detector result", "Last detector result"))):
            p = tk.Frame(rows, bg=PANEL, padx=10, pady=8)
            p.grid(row=0, column=col, sticky="nsew", padx=4)
            label(p, heading, 15).pack(fill="x")
            if col == 2:
                self.badge = tk.Label(p, text=" NO RESULT YET ", bg=MUTED, fg=BG, font=("Consolas", 10, "bold"), anchor="w")
                self.badge.pack(fill="x", pady=(0, 4))
            widget = label(p, "No frame", 12, MUTED)
            widget.configure(anchor="center")
            widget.pack(fill="both", expand=True)
            self.views[key] = widget
            self.captions[key] = label(p, "Awaiting scene" if col < 2 else "Awaiting test", 10, MUTED)
            self.captions[key].configure(wraplength=390)
            self.captions[key].pack(fill="x")
            if col == 0:
                ttk.Button(p, text="Infer this scene (CPU)", command=self.sim_cpu).pack(anchor="w", pady=(4, 0))
            if col == 1:
                ttk.Button(p, text="Next simulated scene", command=self.scene).pack(anchor="w", pady=(4, 0))
                self.run_report = label(p, "", 10, MUTED)
                self.run_report.configure(wraplength=390)
                self.run_report.pack(fill="x")
            if col == 2:
                self.detail = label(p, "", 10, MUTED)
                self.detail.configure(wraplength=390)
                self.detail.pack(fill="x")
        lower = tk.Frame(root, bg=BG)
        lower.pack(fill="x", padx=18, pady=8)
        tk.Label(chip, text="THE CHIP", bg=PANEL, fg=TEXT, anchor="w", font=("Segoe UI Semibold", 15)).pack(fill="x")
        ok, timing, record = gate7_status()
        self.gate7_text = timing + "  |  " + record
        rec = label(chip, record, 9, MUTED)
        rec.configure(wraplength=chip_width(root, self.CHIP_W))
        rec.pack(side="bottom", fill="x")
        label(chip, timing, 10, GREEN if ok else GOLD).pack(side="bottom", fill="x")
        canvas = tk.Canvas(chip, width=chip_width(root, self.CHIP_W), height=760, bg=BG, highlightthickness=0)
        canvas.pack(fill="both", expand=True, pady=(2, 4))
        self.draw_map(canvas)
        r = tk.Frame(lower, bg=PANEL, padx=12, pady=6)
        r.pack(fill="both", expand=True)
        label(r, "Layer activations", 14).pack(fill="x")
        a = tk.Frame(r, bg=PANEL)
        a.pack()
        self.thumbs = []
        for i in range(4):
            f = tk.Frame(a, bg=PANEL)
            f.pack(side="left", padx=4)
            w = label(f, "—")
            w.pack()
            self.thumbs.append(w)
            label(f, f"Conv {i+1}", 9, MUTED).pack()
        self.source = label(r, "", 10, MUTED)
        self.source.pack(fill="x")
        self.stage = label(r, "", 11, GREEN)
        self.stage.pack(fill="x", pady=3)
        self.record = {"cpu": label(r, "CPU reference:  no result yet", 10, CPU_TAG),
                       "fpga": label(r, "FPGA / UART:  no board result in this session", 10, FPGA_TAG),
                       "run": label(r, "Pick-and-place:  not run yet", 10, GREEN)}
        for w in self.record.values():
            w.pack(fill="x")
        self.ports()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(60, self.tick)
        self.scene()
        self.sim_cpu()

    # ------------------------------------------------------------------ Gate 7 map
    def chip_note(self, kind, **info):
        """From any thread: queue a chip-map event with its time (perf_counter) and wall clock."""
        self.events.put(("chip", kind, time.perf_counter(), dict(info, wall=time.time())))

    def chip_event(self, kind, t, info):
        """Tk thread: chip-map events. The original bench has no animation; the placement bench overrides this."""

    def show_layer_thumbs(self, out, note):
        for i, w in enumerate(self.thumbs):
            arr = out[f"conv{i+1}_out"].max(axis=2).astype(np.uint8)
            picture(w, Image.fromarray(arr).resize((76, 76)))
        self.source.configure(text=note)

    def fpga_thumbs(self, frame):
        self.source.configure(text="FPGA / UART: INFER returns the final packet only, so no layer tensors")

    def draw_map(self, canvas):
        self.chip_panel = ChipPanel(canvas, PLACEMENT)
        self.map_counts = self.chip_panel.counts

    # ------------------------------------------------------------------ helpers
    def idle(self):
        return not self.busy and self.run is None and self.pending_run is None

    def ports(self):
        ports = fpga_ports()
        self.portbox.configure(values=ports)
        self.port.set(ports[0] if len(ports) == 1 else "")
        self.link.configure(text="UART disconnected" if ports else "No FT2232 UART found")

    def set_badge(self, source, pending=False):
        text, color = {"cpu": ("CPU REFERENCE  ·  laptop NumPy INT8 model  ·  not FPGA", CPU_TAG),
                       "cpu_fallback": ("CPU FALLBACK (selected)  ·  laptop reference, NOT the FPGA", CPU_TAG),
                       "fpga": ("FPGA / UART  ·  packet returned by the Basys 3", FPGA_TAG)}[source]
        self.badge.configure(text=" " + ("RUNNING  ·  " if pending else "") + text, bg=color)

    def set_strip(self, current, fail_at=None, final=None, note=None):
        ci = STAGE_KEYS.index(current) if current in STAGE_KEYS else -1
        fi = STAGE_KEYS.index(fail_at) if fail_at in STAGE_KEYS else None
        for i, k in enumerate(STAGE_KEYS):
            w = self.strip[k]
            if fi is not None and i == fi:
                w.configure(bg=RED, fg=BG)
            elif i == ci:
                w.configure(bg=GREEN if final == "PASS" else RED if final in ("FAIL", "NOT RUN") else GOLD, fg=BG)
            elif i < ci and (fi is None or i < fi):
                w.configure(bg=BG, fg=GREEN)
            else:
                w.configure(bg=BG, fg=MUTED)
        self.stage_text.configure(text=note or STAGE_DESC.get(current, current))

    def start(self, caption, fn, source):
        if not self.idle():
            return False
        self.busy = True
        self.state.configure(text=caption, fg=GOLD)
        self.stage.configure(text="Starting")
        self.set_badge(source, pending=True)
        empty(self.views["Last detector result"], "Awaiting result")
        self.captions["Last detector result"].configure(text=caption)
        self.detail.configure(text="")
        for w in self.thumbs:
            empty(w, "—")
        self.source.configure(text="UART INFER returns the final packet only." if source == "fpga" else "Awaiting CPU reference output")

        def worker():
            try:
                fn()
            except Exception as e:
                self.events.put(("error", source, f"{caption}  |  {type(e).__name__}: {e}"))
            finally:
                self.events.put(("done",))
        threading.Thread(target=worker, daemon=True).start()
        return True

    # ------------------------------------------------------------------ CPU / FPGA single inferences
    def demo(self):
        name = self.vector.get()

        def run():
            self.events.put(("stage", "Running the integer reference on the saved golden input"))
            self.chip_note("cpu")
            frame, out, ok = reference(name)
            verdict = "PASS" if ok else "FAIL"
            self.events.put(("result", "cpu", frame, out["packet"], out, f"CPU reference  /  golden {name}  /  {verdict}",
                             verdict, "Packet compared with the saved golden packet (exp_packet.mem)"))
        self.start("CPU reference  /  golden " + name, run, "cpu")

    def board(self, mode):
        if not self.idle():
            return
        port = self.port.get()
        if not port:
            self.state.configure(text="FPGA / UART  /  no port selected: Refresh UART, then pick the Basys 3 port", fg=GOLD)
            return
        if mode == "camera" and self.snap is None:
            self.state.configure(text="Simulator frame unavailable", fg=GOLD)
            return
        if not messagebox.askyesno("Detector-only UART", f"Use {port} exclusively for one detector test? Confirm it is the programmed Basys 3 UART and is free."):
            return
        name = self.vector.get()
        snap = self.snap

        def run():
            def on_board(dev):
                self.events.put(("stage", "Checking STATUS"))
                status = check_status(dev)
                self.chip_note("status_ok", **status)
                if mode == "status":
                    return status, None
                if mode == "vector":
                    image, expected = inputs(name)
                else:
                    image = snap["crop"]
                    self.events.put(("stage", "Computing the CPU reference packet for the same input"))
                    expected = model.run(image)["packet"]
                self.events.put(("stage", "INFER sent / awaiting CRC-checked reply"))
                pkt = dev.infer(image.tobytes())
                self.chip_note("packet_ok", n=len(pkt))
                if len(pkt) != 34:
                    raise ValueError("Unexpected inference packet size")
                return (image, expected), pkt
            first, pkt = with_board(port, on_board, tap=self.chip_note)
            if mode == "status":
                self.events.put(("status", f"FPGA STATUS complete  /  v1  /  idle  /  last cycles {first['last_cycles']}"))
                return
            image, expected = first
            what, against = ((f"golden {name}", "saved golden packet") if mode == "vector"
                             else (f"MuJoCo scene {snap['seed']}", "CPU reference packet for the same input"))
            verdict = "PASS" if pkt == expected else "FAIL"
            detail = f"Board packet {'matches' if verdict == 'PASS' else 'DIFFERS from'} the {against}"
            if mode == "camera":
                detail += "\n" + gt_note(pkt, snap["gt"])
            self.events.put(("result", "fpga", image, pkt, None, f"FPGA / UART  /  {what}  /  {verdict}", verdict, detail))
        self.start("FPGA / UART  /  " + mode, run, "fpga")

    def scene(self, keep_seed=False):
        if not self.idle():
            return
        try:
            if self.sim is None:
                self.sim = SimScene()
            if not keep_seed:
                self.seed += 1
            snap = self.sim.reset(self.seed)
            self.snap, self.frame, self.target_uv = snap, snap["crop"], None
            self.show_frames(snap, f"Scene {snap['seed']}  ·  state {snap['state']}  ·  paused, arm parked")
            empty(self.views["Last detector result"], "Awaiting inference")
            self.captions["Last detector result"].configure(text="Selected scene ready")
            self.detail.configure(text="")
            self.badge.configure(text=" NO RESULT FOR THIS SCENE YET ", bg=MUTED)
            for w in self.thumbs:
                empty(w, "—")
            self.stage.configure(text="Both views rendered from one simulation state")
            self.source.configure(text="")
            golden = f"  ·  golden scene {snap['golden']}" if snap["golden"] else ""
            self.state.configure(text=f"MuJoCo scene {snap['seed']} ready  ·  {snap['gt']['color']} brick{golden}", fg=GREEN)
        except Exception as e:
            self.snap = self.frame = None
            for k in self.views:
                empty(self.views[k], "Scene unavailable")
            self.state.configure(text=f"Simulation error  /  {e}", fg=GOLD)

    def show_frames(self, snap, stamp):
        picture(self.views["Detector POV"], pov_image(snap["native"], target=self.target_uv))
        picture(self.views["Wide view"], Image.fromarray(snap["overview"]).resize((384, 288), Image.Resampling.BILINEAR))
        target = "  ·  magenta + = arm target from the packet" if self.target_uv is not None else ""
        self.captions["Detector POV"].configure(text=f"{stamp}\nFixed top camera  ·  yellow = full128 crop (128×128 detector input){target}")
        self.captions["Wide view"].configure(text=f"{stamp}\nOverview camera  ·  same MjData as the detector view")

    def sim_cpu(self):
        if self.snap is None or not self.idle():
            return
        snap = self.snap
        caption = f"CPU reference  /  MuJoCo scene {snap['seed']}"

        def run():
            self.events.put(("stage", "Running the integer reference on the detector crop"))
            self.chip_note("cpu")
            out = model.run(snap["crop"])
            verdict, detail = scene_check(snap, out["packet"])
            self.events.put(("result", "cpu", snap["crop"], out["packet"], out, caption + "  /  " + (verdict or "decoded"), verdict, detail))
        self.start(caption, run, "cpu")

    # ------------------------------------------------------------------ simulated pick-and-place
    def run_pick_place(self):
        if not self.idle():
            return
        source = self.src.get()
        port = self.port.get()
        if self.sim is None:
            self.state.configure(text="Simulation unavailable", fg=GOLD)
            return
        if not self.sim.fresh:
            self.scene(keep_seed=True)                   # brick back where it spawned, arm parked
        if self.snap is None:
            return
        self.run_result = None
        self.verdict.configure(text=" RUNNING ", bg=GOLD)
        self.run_report.configure(text="")
        self.set_strip("INFER")
        if source == "fpga":
            if not port:
                self.not_run("No Basys 3 UART selected. Pick the FT2232 port (Refresh UART), or select "
                             "\"CPU reference fallback\" explicitly to run without the FPGA.")
                return
            if port.upper() != self.DIRECT_PICK_PLACE_PORT and not self.auto_confirm and not messagebox.askyesno(
                    "Simulated pick-and-place", f"Send one INFER of the detector frame to {port}? Only the simulated arm moves."):
                self.verdict.configure(text=" NOT RUN YET ", bg=MUTED)
                self.set_strip("", note="Idle")
                return
        snap = self.snap
        native = snap["native"]

        def work():
            if source == "fpga":
                self.events.put(("stage", f"{port}: STATUS, then one INFER of the detector frame"))

                def on_board(dev):
                    self.chip_note("status_ok", **check_status(dev))
                    self.board_perceiver.dev = dev
                    self.board_perceiver.on_packet = lambda pkt, x: self.chip_note("packet_ok", n=len(pkt))
                    return self.board_perceiver.infer(native)
                est, info = with_board(port, on_board, tap=self.chip_note)
                packet = bytes.fromhex(info["packet_hex"])
                cpu_packet = model.run(info["input_img"])["packet"]
            else:
                self.events.put(("stage", "CPU reference fallback (selected): one inference of the detector frame"))
                self.chip_note("cpu")
                est, info = self.cpu_perceiver.infer(native)
                packet = cpu_packet = bytes.fromhex(info["packet_hex"])
            self.events.put(("run_est", source, est, info, packet, cpu_packet))
        # Worker events are handled on this (Tk) thread, so pending_run is set before any of them is seen.
        if self.start(f"Simulated pick-and-place  /  {SOURCE_LABEL[source]}  /  scene {snap['seed']}  /  inference", work, source):
            self.pending_run = source

    def not_run(self, why):
        self.pending_run = None
        self.verdict.configure(text=" NOT RUN ", bg=RED)
        self.set_strip("INFER", fail_at="INFER", note="No valid estimate: the simulated arm was not moved")
        self.state.configure(text=f"Simulated pick-and-place NOT RUN  /  {why}", fg=RED)
        self.run_report.configure(text=f"NOT RUN: {why}\nThe simulated arm was not moved. Nothing fell back to the CPU.", fg=RED)
        self.record["run"].configure(text=f"Pick-and-place:  NOT RUN (no valid FPGA response)  ·  {time.strftime('%H:%M:%S')}", fg=RED)
        self.run_result = dict(verdict="NOT RUN", source=self.src.get(), error=why)

    def begin_motion(self, source, est, info, packet, cpu_packet):
        self.pending_run = None
        label_ = SOURCE_LABEL[source]
        im, desc = view_packet(info["input_img"], packet)
        picture(self.views["Last detector result"], im)
        self.captions["Last detector result"].configure(text=desc)
        self.set_badge(source)
        lines = []
        if est is None:
            lines.append(f"The {label_} packet reports no brick: nothing to pick")
        else:
            lines.append(f"Arm target from the {label_} packet: x {1000 * est['x']:.1f} mm, y {1000 * est['y']:.1f} mm, "
                         f"yaw {math.degrees(est['yaw']):.1f}°")
        if source == "fpga":
            lines.append("FPGA packet " + ("matches" if packet == cpu_packet else "DIFFERS from") + " the CPU reference for the same input")
        lines.append("packet " + info["packet_hex"])
        self.detail.configure(text="\n".join(lines))
        self.source.configure(text=f"{label_}: one inference, arm parked. Layer tensors are not shown for runs.")
        self.target_uv = (info["nu"], info["nv"]) if est is not None else None
        self.run = PickRun(self.sim, est, source, info, packet, cpu_packet)
        self.frames = 0
        self._cap_stage = None
        if not self.run.plan_ok:
            self.run_report.configure(text=f"Plan rejected: {self.run.fsm.reason}. The arm stays parked.", fg=RED)
        self.run.t0 = time.perf_counter()
        self.root.after(1, self.run_tick)

    def run_tick(self):
        r = self.run
        if r is None:
            return
        due = int((time.perf_counter() - r.t0) / DT) + 1      # control steps owed at 30 Hz real time
        n = 0
        while r.active and (r.steps + r.settled) < due and n < 4:
            r.active = r.step()
            n += 1
        snap = self.sim.render()
        self.snap, self.frame = snap, snap["crop"]
        wall = time.perf_counter() - r.t0
        stamp = (f"LIVE  ·  run t = {r.sim_time:5.2f} s  ·  state {snap['state']}  ·  "
                 f"real time ×{(r.sim_time / wall if wall > 0 else 1.0):.2f}")
        self.show_frames(snap, stamp)
        self.frames += 1
        stage = r.stage
        if stage == "FAILED":
            self.set_strip(r.fail_at, fail_at=r.fail_at,
                           note=f"Controller FAILED at {STAGE_NAME.get(r.fail_at, r.fail_at)} ({r.fsm.reason}): opening, lifting clear, returning to ready")
        else:
            self.set_strip(stage, fail_at=r.fail_at)
        self.stage.configure(text=f"Stage: {STAGE_NAME.get(stage, stage)}  ·  {r.steps} control steps")
        if self.capture is not None and stage != self._cap_stage:
            self._cap_stage = stage
            self.save_capture(f"{len(r.log):02d}_{stage}", snap, stamp)
        if r.active:
            self.root.after(5, self.run_tick)
        else:
            self.finish_run(snap, stamp, wall)

    def finish_run(self, snap, stamp, wall):
        r = self.run
        s = r.score()
        verdict = "PASS" if s["success"] else "FAIL"
        label_ = SOURCE_LABEL[r.source]
        x, y, z = (1000 * v for v in s["final"])
        why = "" if s["success"] else f"  ·  outcome {s['outcome']}" + (f" ({s['reason']})" if s["reason"] else "")
        lines = [
            f"{verdict}: brick {'IS' if s['in_bin'] else 'is NOT'} in the bin (simulator ground truth){why}",
            f"Brick at ({x:.0f}, {y:.0f}, {z:.0f}) mm  ·  speed {1000 * s['speed']:.0f} mm/s  ·  gripper {'open' if s['gripper_open'] else 'closed'}",
            f"Controller {s['final_state']} after {r.steps} steps ({r.steps * DT:.1f} s) + {SETTLE_STEPS} settle  ·  "
            f"{wall:.1f} s wall  ·  arm contacts table {s['contacts'][0]}, bin {s['contacts'][1]}",
            f"Aim came only from the {label_} packet" + (f"; its error vs ground truth was {s['aim_err_mm']:.1f} mm" if "aim_err_mm" in s else ""),
        ]
        self.run_report.configure(text="\n".join(lines), fg=GREEN if verdict == "PASS" else RED)
        self.verdict.configure(text=f" {verdict} ", bg=GREEN if verdict == "PASS" else RED)
        self.set_strip("VERIFY", fail_at=r.fail_at, final=verdict,
                       note=f"{verdict}: brick {'in' if s['in_bin'] else 'not in'} the bin" + (" and at rest, gripper open" if s["success"] else ""))
        msg = f"Simulated pick-and-place  /  {label_}  /  scene {self.sim.seed}  /  {verdict}"
        self.state.configure(text=msg, fg=GREEN if verdict == "PASS" else RED)
        self.stage.configure(text=f"Run finished: {verdict}")
        self.record["run"].configure(text=f"Pick-and-place:  {label_}  /  scene {self.sim.seed}  /  {verdict}  ·  {time.strftime('%H:%M:%S')}",
                                     fg=GREEN if verdict == "PASS" else RED)
        if self.capture is not None:
            self.save_capture("99_FINAL", snap, stamp)
        self.run_result = dict(verdict=verdict, source=r.source, seed=self.sim.seed, score=s, lines=lines, log=r.log,
                               frames=self.frames, wall=wall, sim_time=r.sim_time, packet=r.packet.hex(" "),
                               fpga_matches_cpu=(r.packet == r.cpu_packet), target=r.est)
        self.run = None

    def save_capture(self, name, snap, stamp):
        folder, prefix = self.capture
        pair = Image.new("RGB", (768, 312), BG)
        pair.paste(pov_image(snap["native"], target=self.target_uv), (0, 24))
        pair.paste(Image.fromarray(snap["overview"]).resize((384, 288), Image.Resampling.BILINEAR), (384, 24))
        ImageDraw.Draw(pair).text((6, 6), f"{name}   {stamp}".replace("×", "x").replace("·", "|"), fill=TEXT)
        pair.save(folder / f"{prefix}_{name}.png", compress_level=1)

    # ------------------------------------------------------------------ event loop
    def tick(self):
        while not self.events.empty():
            event, *args = self.events.get()
            if event == "done":
                self.busy = False
            elif event == "stage":
                self.stage.configure(text=args[0])
            elif event == "chip":
                self.chip_event(*args)
            elif event == "error":
                source, text = args
                if source == "fpga":
                    self.chip_event("error", time.perf_counter(), dict(text=text))
                if self.pending_run is not None:
                    self.not_run(text)
                    continue
                self.state.configure(text=text, fg=GOLD)
                self.stage.configure(text="Failed")
                key = "fpga" if source == "fpga" else "cpu"
                self.record[key].configure(text=("FPGA / UART" if key == "fpga" else "CPU reference") + ":  error  ·  " + time.strftime("%H:%M:%S"))
            elif event == "status":
                self.state.configure(text=args[0], fg=GREEN)
                self.stage.configure(text="STATUS received")
                self.record["fpga"].configure(text="FPGA / UART:  " + args[0] + "  ·  " + time.strftime("%H:%M:%S"))
            elif event == "run_est":
                if self.sim is not None:
                    self.begin_motion(*args)
            elif event == "result":
                source, frame, pkt, out, msg, verdict, detail = args
                im, desc = view_packet(frame, pkt)
                picture(self.views["Last detector result"], im)
                self.captions["Last detector result"].configure(text=desc)
                self.detail.configure(text=detail)
                self.set_badge(source)
                self.state.configure(text=msg, fg=GOLD if verdict == "FAIL" else GREEN)
                self.stage.configure(text={"PASS": "Packet matches", "FAIL": "Packet MISMATCH", None: "Packet decoded"}[verdict])
                self.last[source] = msg
                self.record[source].configure(text=msg.replace("  /  ", ":  ", 1) + "  ·  " + time.strftime("%H:%M:%S"))
                if out is not None:
                    self.show_layer_thumbs(out, "CPU reference  ·  maximum across channels")
                else:
                    self.fpga_thumbs(frame)
        self.root.after(50, self.tick)

    def close(self):
        self.run = None
        if self.sim is not None:
            self.sim.close()
            self.sim = None
        self.root.destroy()


def simtest():
    """Headless: both views follow one scene, and one detector test on golden scene v00. No window, no serial."""
    out_dir = HERE / "selftest_out"
    out_dir.mkdir(exist_ok=True)
    fails = 0

    def check(cond, text):
        nonlocal fails
        fails += not cond
        print(("[ok]   " if cond else "[FAIL] ") + text, flush=True)

    sim = SimScene()
    try:
        print(f"MuJoCo {mujoco.__version__}, deployed crop u0={CROP.u0} v0={CROP.v0} size={CROP.size} -> {CROP.out}x{CROP.out}")
        a = sim.reset(TEST_SEED)
        check(a["golden"] == "v00_test0", f"scene {a['seed']} ({a['gt']['color']} brick) is golden scene {a['golden']}")
        # 1. One scene, two views. GPU rasterisation can flip a pixel or two by one grey level
        # between renders of the same state; the 128x128 detector input must not change at all.
        def same_detector(x, y):
            diff = np.abs(x.astype(int) - y)
            return int((diff.max(axis=2) > 0).sum()) <= 4 and int(diff.max()) <= 1 and np.array_equal(CROP.apply(x), CROP.apply(y))

        again = sim.env.render_rgb()
        check(same_detector(again, a["native"]), "detector frame unchanged after rendering the overview (separate renderers; input crop identical)")
        check(np.array_equal(sim.env.render_view(sim.view), a["overview"]), "overview frame identical when rendered again from the same state")
        d, q = sim.env.data, sim.env.piece_qadr
        saved = d.qpos.copy(), d.qvel.copy()
        d.qpos[q:q + 2] = (3.0, 3.0)                     # move the brick off the table (env PARK_XY)
        mujoco.mj_forward(sim.env.model, d)
        b = sim.render()
        moved_det = np.any(b["native"] != a["native"], axis=2)
        moved_ovr = int(np.count_nonzero(np.any(b["overview"] != a["overview"], axis=2)))
        check(b["state"] != a["state"], f"state id follows MjData ({a['state']} -> {b['state']})")
        check(moved_det.sum() > 0 and 0 < moved_ovr < 0.02 * moved_det.size,
              f"moving the brick changes both views, locally ({int(moved_det.sum())} detector px, {moved_ovr} overview px of {moved_det.size})")
        vs, us = np.nonzero(moved_det)
        gu, gv = sim.env.camera.project([a["gt"]["x"], a["gt"]["y"], a["gt"]["z"]])
        off = math.hypot(us.mean() - gu, vs.mean() - gv)
        check(off < 15, f"detector pixels that changed are centred on the brick's projected position ({off:.1f} px away)")
        d.qpos[:], d.qvel[:] = saved
        mujoco.mj_forward(sim.env.model, d)
        c = sim.render()
        check(c["state"] == a["state"] and same_detector(c["native"], a["native"]) and np.array_equal(c["overview"], a["overview"]),
              "restoring the state restores both views (overview exactly, detector input crop exactly)")
        # Golden scenes 0-13 rendered after the overview renderer has been used: the inputs still match.
        bad = [i for i in range(14) if not np.array_equal(sim.reset(TEST_SEED + i)["crop"], inputs(GOLDEN_SCENES[TEST_SEED + i])[0])]
        check(not bad, f"detector inputs of golden scenes v00-v13 reproduced bit-exactly ({14 - len(bad)}/14)")
        a = sim.reset(TEST_SEED)
        # 2. One detector test (CPU reference) on the detector view
        gold_img, gold_pkt = inputs(a["golden"])
        diff = int(np.count_nonzero(a["crop"] != gold_img))
        check(diff == 0, f"128x128 detector input is bit-identical to golden {a['golden']} input ({diff} differing bytes)")
        t0 = time.perf_counter()
        res = model.run(a["crop"])
        ms = 1000 * (time.perf_counter() - t0)
        verdict, detail = scene_check(a, res["packet"])
        check(verdict == "PASS", f"CPU reference packet vs golden {a['golden']} packet: {verdict}")
        est, w = estimate(res["packet"])
        print(f"       packet {res['packet'].hex(' ')}")
        print(f"       decoded: present={est['present']} conf={est['conf']:.3f} brick at ({1000 * w['x']:.1f}, {1000 * w['y']:.1f}) mm, "
              f"ground truth ({1000 * a['gt']['x']:.1f}, {1000 * a['gt']['y']:.1f}) mm; CPU reference {ms:.0f} ms")
        print("       " + detail.replace("\n", "\n       "))
        print("       source: CPU reference only. No FPGA or UART was used.")
        pov_image(a["native"], (640, 480)).save(out_dir / "detector_pov.png")
        Image.fromarray(a["overview"]).save(out_dir / "overview.png")
        view_packet(a["crop"], res["packet"])[0].save(out_dir / "detector_result_cpu.png")
        print(f"       images: {out_dir}")
    finally:
        sim.close()
    print(("SIMTEST PASS" if fails == 0 else f"SIMTEST FAIL ({fails} checks)") + ": no window, no serial port, no FPGA, arm parked in simulation.")
    return fails == 0


def smoke():
    """Build the real GUI with its window hidden, wait for the startup scene and CPU result, print the panes, exit."""
    window = tk.Tk()
    window.withdraw()
    bench = Bench(window)
    t0 = time.time()
    result = {}

    def poll():
        if bench.last["cpu"] is None and time.time() - t0 < 120:
            window.after(200, poll)
            return
        for k in ("Detector POV", "Wide view", "Last detector result"):
            print(f"{k}: {bench.captions[k].cget('text')!r}")
        print("badge:", bench.badge.cget("text").strip())
        print("state:", bench.state.cget("text"))
        print("detail:", bench.detail.cget("text").replace("\n", " | "))
        print("map:", bench.map_counts)
        print("gate 7:", bench.gate7_text)
        print("records:", bench.record["cpu"].cget("text"), "||", bench.record["fpga"].cget("text"))
        result["ok"] = bool(bench.last["cpu"]) and bench.last["cpu"].endswith("PASS")
        print("SMOKE PASS" if result["ok"] else "SMOKE FAIL")
        bench.close()
    window.after(200, poll)
    window.mainloop()
    return result.get("ok", False)


def run_test(source):
    """Hidden GUI: select the estimate source, press "Run simulated pick-and-place" (the UART
    confirmation is answered yes), wait for the verdict and print what the panes showed."""
    out_dir = HERE / "selftest_out"
    out_dir.mkdir(exist_ok=True)
    value = {"fpga": "fpga", "cpu": "cpu_fallback"}[source]
    window = tk.Tk()
    window.withdraw()
    bench = Bench(window, auto_confirm=True, capture=(out_dir, f"run_{source}"))
    t0 = time.time()
    st = {"started": False}

    def poll():
        if not st["started"]:
            if not bench.idle() or bench.last["cpu"] is None:
                window.after(100, poll)
                return
            bench.src.set(value)
            print(f"Startup scene {bench.sim.seed} ready; FT2232 ports: {fpga_ports()}; selected port: {bench.port.get() or '(none)'}")
            print(f"Clicking 'Run simulated pick-and-place' with 'Brick estimate from' = {SOURCE_LABEL[value]}", flush=True)
            st["started"] = True
            bench.run_pick_place()
            window.after(100, poll)
            return
        if bench.run_result is None and time.time() - t0 < 240:
            window.after(100, poll)
            return
        res = bench.run_result or dict(verdict="TIMEOUT")
        print("verdict label:", bench.verdict.cget("text").strip())
        print("status line:", bench.state.cget("text"))
        print("stage line:", bench.stage_text.cget("text"))
        print("result badge:", bench.badge.cget("text").strip())
        print("result detail:", bench.detail.cget("text").replace("\n", " | "))
        print("run report:", bench.run_report.cget("text").replace("\n", " | "))
        if "log" in res:
            print("stages (run time s):", "  ".join(f"{STAGE_NAME.get(s, s)} {t:.2f}" for t, s in res["log"]))
            print(f"frames rendered {res['frames']}, run sim time {res['sim_time']:.2f} s, wall {res['wall']:.2f} s, "
                  f"{res['frames'] / res['wall']:.1f} frames/s, real-time factor {res['sim_time'] / res['wall']:.2f}")
            print("captions at the end:", bench.captions["Detector POV"].cget("text").split("\n")[0], "||",
                  bench.captions["Wide view"].cget("text").split("\n")[0])
        print("RUN TEST", res["verdict"], f"({SOURCE_LABEL[value]})")
        st["verdict"] = res["verdict"]
        bench.close()
    window.after(100, poll)
    window.mainloop()
    return st.get("verdict")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        for name in names:
            frame, out, ok = reference(name)
            assert ok, name
            view_packet(frame, out["packet"])
        print(f"PASS: {len(names)} CPU reference packets match goldens; no serial ports opened.")
    elif "--simtest" in sys.argv:
        sys.exit(0 if simtest() else 1)
    elif "--smoke" in sys.argv:
        sys.exit(0 if smoke() else 1)
    elif "--run-test" in sys.argv:
        src = sys.argv[sys.argv.index("--run-test") + 1] if len(sys.argv) > sys.argv.index("--run-test") + 1 else "fpga"
        sys.exit(0 if run_test(src) == "PASS" else 1)
    else:
        window = tk.Tk()
        Bench(window)
        window.mainloop()
