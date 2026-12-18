"""SO-101 detector bench, custom-placement version: you choose where the Duplo brick goes.

The original bench (dashboard.py, launch.cmd) is not changed. This version imports it and adds:
  * click anywhere on the Detector POV to drop the brick there (pixel -> table point through the
    duplo_fpga camera model), or type x / y in mm; yaw slider, red / blue brick, lighting;
  * the yellow detector crop, with a note when a spot is
    outside it, outside the detector crop, or where the brick could not lie flat. Spots on the bin
    are refused, because a brick that starts in the bin would score PASS without being picked;
  * every run puts the brick back exactly where you placed it (arm parked), then runs the same
    one-shot inference (FPGA over UART, or the explicitly selected CPU fallback) and the same
    simulated pick-and-place and ground-truth scoring as the original bench.

    launch_placement.cmd
    python dashboard_placement.py --placement-test fpga    hidden-window test: bin refusal, click placement, one run

Gate 7 chip map: this bench animates the die during each real FPGA-over-UART request (chip_anim.py):
Waiting -> Receiving image -> conv1 ... head -> Sending answer -> Waiting. Request start, upload,
first reply byte, CRC-checked packet, errors and timeouts are LIVE; the per-layer part is an
ILLUSTRATED LAYER REPLAY, because the Gate 7 bitstream reports no per-layer events. No FPGA
activity is shown for the CPU fallback.
"""
import math
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard as D                        # the original bench, reused unchanged
import numpy as np
from PIL import Image, ImageDraw
from common import BRICK_H, BRICK_HALF_DIAG, IMG_H, IMG_W, LABEL_Z, PAN_AXIS_XY, WORKSPACES
from fsm import FSMParams
from reach_fsm import ReachFSM
from chip_anim import ChipAnimator, load_layers
from chip_panel import ChipPanel

CUSTOM_SEED = 9_000_000                      # custom scenes never share a seed with the golden test scenes
WS = WORKSPACES["full"]                      # the spawn area the detector was trained on
FSM_MARGIN = FSMParams().ws_margin           # the controller still plans estimates this far outside it
SPAWN = (90, 210, 255)
POV_W, POV_H = 384, 288
LIGHTS = {"Fixed (nominal)": "fixed", "Training range (random)": "train", "Shifted (outside training)": "shifted"}


def spawn_outline(cam):
    """The trained spawn area (a polar band around the pan axis) in native detector pixels."""
    th = np.radians(np.linspace(WS.th_min_deg, WS.th_max_deg, 60))
    outer = [PAN_AXIS_XY + WS.r_max * np.array([math.cos(t), math.sin(t)]) for t in th]
    inner = [PAN_AXIS_XY + WS.r_min * np.array([math.cos(t), math.sin(t)]) for t in th[::-1]]
    pts = outer + inner + [outer[0]]
    uv = cam.project(np.array([[p[0], p[1], LABEL_Z] for p in pts]))
    return [(float(u), float(v)) for u, v in uv]


def pov_custom(native, outline, target=None):
    im = Image.fromarray(native).copy()
    draw = ImageDraw.Draw(im)
    c = D.CROP
    draw.rectangle((c.u0, c.v0, c.u0 + c.size - 1, c.v0 + c.size - 1), outline=D.GOLD, width=3)
    if target is not None:
        u, v = target
        draw.line((u - 14, v, u + 14, v), fill=D.TARGET, width=3)
        draw.line((u, v - 14, u, v + 14), fill=D.TARGET, width=3)
    return im.resize((POV_W, POV_H), Image.Resampling.BILINEAR)


class CustomScene(D.SimScene):
    """SimScene whose reset can put the brick at a chosen pose (duplo_fpga env.reset xy / yaw / colour / lighting)."""
    placement = None

    def reset(self, seed):
        p = self.placement
        if p is None:
            return super().reset(seed)
        self.gt = self.env.reset(seed=seed, color=p["color"], lighting=p["lighting"], arm="park",
                                 xy=(p["x"], p["y"]), yaw=p["yaw"])
        self.seed, self.fresh = seed, True
        snap = self.render()
        snap["golden"] = None
        return snap


class ExtendedPickRun(D.PickRun):
    """Use the same detector packet, but plan with ReachFSM."""
    def __init__(self, sim, est, source, info, packet, cpu_packet):
        self.sim, self.est, self.source, self.info, self.packet, self.cpu_packet = sim, est, source, info, packet, cpu_packet
        self.fsm = ReachFSM(sim.env.model, FSMParams(workspace="full"))
        self.plan_ok = self.fsm.start(sim.env.qpos(), est)
        self.fail_at = None if self.plan_ok else "PLAN"
        self.steps = self.settled = 0
        self.grasped = None
        self.prev = self.fsm.state
        self.contacts = [0, 0]
        self.log = [(0.0, self.stage)]
        self.active = True
        self.t0 = None

class CustomBench(D.Bench):
    DIRECT_PICK_PLACE_PORT = "COM6"  # The run button itself authorizes one simulated FPGA run.
    CHIP_W = 840                                 # wider die-map column: die plus the "now on the chip" column

    def __init__(self, root, **kw):
        self.custom_n = 0
        self.random_seed = D.TEST_SEED - 1
        self.outline = []
        self.extended_grip = tk.BooleanVar(master=root, value=True)
        super().__init__(root, **kw)
        root.title("SO-101 | Detector test bench | custom brick placement")
        root.geometry(f"{D.window_width(root, self.CHIP_W)}x{min(1060, root.winfo_screenheight() - 70)}")
        self.add_head_thumb()
        self.build_placement()
        pov = self.views["Detector POV"]
        pov.configure(cursor="crosshair")
        pov.bind("<Button-1>", self.on_pov_click)
        pov.bind("<Motion>", self.on_pov_motion)
        pov.bind("<Leave>", lambda e: self.cursor_info.configure(text=""))
        if self.snap is not None:
            self.show_frames(self.snap, f"Scene {self.snap['seed']}  ·  state {self.snap['state']}  ·  paused, arm parked")

    # ------------------------------------------------------------------ chip-map animation
    def draw_map(self, canvas):
        self.chip_panel = ChipPanel(canvas, D.PLACEMENT, animated=True)
        self.map_counts = self.chip_panel.counts
        self.chip_anim = ChipAnimator(self.root, self.chip_panel, load_layers(D.ROOT),
                                      on_layer=self.highlight_layer, deadline=D.UART_DEADLINE_S)

    def chip_event(self, kind, t, info):
        self.chip_anim.event(kind, t, info)

    def add_head_thumb(self):
        """A fifth thumbnail for the head layer, so every CNN layer has one; frames that can light up."""
        row = self.thumbs[0].master.master
        f = tk.Frame(row, bg=D.PANEL)
        f.pack(side="left", padx=4)
        w = D.label(f, "—")
        w.pack()
        self.thumbs.append(w)
        D.label(f, "Head", 9, D.MUTED).pack()
        for w in self.thumbs:
            w.master.configure(highlightthickness=2, highlightbackground=D.PANEL, highlightcolor=D.PANEL)

    def highlight_layer(self, i):
        for k, w in enumerate(getattr(self, "thumbs", [])):
            on = k == i
            w.master.configure(highlightbackground=D.GOLD if on else D.PANEL, highlightcolor=D.GOLD if on else D.PANEL)
            for child in w.master.winfo_children():
                if child is not w:
                    child.configure(fg=D.GOLD if on else D.MUTED)

    def show_layer_thumbs(self, out, note):
        for i, w in enumerate(self.thumbs):
            if i < 4:
                arr = out[f"conv{i+1}_out"].max(axis=2).astype(np.uint8)
            else:                                    # head: channel 0 (presence logit), INT32 scaled to 0..255
                h = out["head_acc"][:, :, 0].astype(np.float64)
                arr = (255 * (h - h.min()) / max(h.max() - h.min(), 1)).astype(np.uint8)
            D.picture(w, Image.fromarray(arr).resize((76, 76), Image.Resampling.NEAREST if i == 4 else Image.Resampling.BICUBIC))
        self.source.configure(text=note)

    def fpga_thumbs(self, frame):
        """INFER returns the packet only, so the layer maps come from the CPU reference of the same input."""
        self.show_layer_thumbs(D.model.run(frame), "CPU reference of the same 128x128 input (conv: max over channels; head: "
                                                   "channel 0). Not read back from the FPGA: INFER returns the packet only.")

    def run_thumbs(self, info, source):
        what = ("CPU reference of the same input, not read back from the FPGA (INFER returns the packet only)"
                if source == "fpga" else "CPU reference fallback for this run")
        self.show_layer_thumbs(D.model.run(info["input_img"]), what + "  ·  conv: max over channels, head: channel 0")

    # ------------------------------------------------------------------ placement controls
    def build_placement(self):
        rows = self.views["Detector POV"].master.master
        bar = tk.Frame(self.root, bg=D.BG)
        bar.pack(fill="x", padx=18, pady=(4, 0), before=rows)
        D.tag(bar, "CUSTOM BRICK PLACEMENT", "#5ad2ff").pack(side="left")
        self.vx, self.vy = tk.StringVar(value="200.0"), tk.StringVar(value="135.0")
        self.vyaw, self.vcolor, self.vlight = tk.IntVar(value=0), tk.StringVar(value="red"), tk.StringVar(value="Fixed (nominal)")

        def text(t, pad=(6, 2)):
            tk.Label(bar, text=t, bg=D.BG, fg=D.MUTED, font=("Segoe UI", 10)).pack(side="left", padx=pad)
        text("x")
        ex = tk.Entry(bar, textvariable=self.vx, width=7, bg=D.PANEL, fg=D.TEXT, insertbackground=D.TEXT, relief="flat")
        ex.pack(side="left")
        text("mm   y", (2, 2))
        ey = tk.Entry(bar, textvariable=self.vy, width=7, bg=D.PANEL, fg=D.TEXT, insertbackground=D.TEXT, relief="flat")
        ey.pack(side="left")
        text("mm   yaw", (2, 2))
        yaw = tk.Scale(bar, from_=-45, to=44, orient="horizontal", variable=self.vyaw, length=120, showvalue=True,
                       bg=D.BG, fg=D.TEXT, troughcolor=D.PANEL, highlightthickness=0, font=("Segoe UI", 8))
        yaw.pack(side="left")
        yaw.bind("<ButtonRelease-1>", lambda e: self.replace_same())
        text("°", (0, 8))
        for c in ("red", "blue"):
            tk.Radiobutton(bar, text=c, value=c, variable=self.vcolor, command=self.replace_same, bg=D.BG, fg=D.TEXT,
                           selectcolor=D.PANEL, activebackground=D.BG, activeforeground=D.TEXT, font=("Segoe UI", 10)).pack(side="left")
        light = ttk.Combobox(bar, values=list(LIGHTS), textvariable=self.vlight, width=22, state="readonly")
        light.pack(side="left", padx=8)
        light.bind("<<ComboboxSelected>>", lambda e: self.replace_same())
        ttk.Button(bar, text="Place brick", command=self.place_typed).pack(side="left", padx=3)
        ttk.Button(bar, text="Random spot", command=self.place_random).pack(side="left", padx=3)
        for e in (ex, ey):
            e.bind("<Return>", lambda ev: self.place_typed())
        info = tk.Frame(self.root, bg=D.BG)
        info.pack(fill="x", padx=18, pady=(2, 4), before=rows)
        tk.Checkbutton(info, text="Extended grip (sim only)", variable=self.extended_grip,
                       bg=D.BG, fg=D.GREEN, selectcolor=D.PANEL,
                       activebackground=D.BG, activeforeground=D.TEXT).pack(side="left")
        self.place_info = tk.Label(info, text="Click on the Detector POV to put the brick there, or type x / y and press Place brick. "
                                              "Yellow outline = detector crop.", bg=D.BG, fg=D.TEXT, font=("Segoe UI", 10), anchor="w")
        self.place_info.pack(side="left")
        self.cursor_info = tk.Label(info, text="", bg=D.BG, fg=D.MUTED, font=("Consolas", 10), anchor="e")
        self.cursor_info.pack(side="right")

    def event_native(self, event):
        """Mouse position on the Detector POV -> native 640x480 detector pixel (None outside the image)."""
        w = event.widget
        photo = getattr(w, "photo", None)
        if photo is None:
            return None
        px = event.x - (w.winfo_width() - photo.width()) / 2
        py = event.y - (w.winfo_height() - photo.height()) / 2
        if not (0 <= px < photo.width() and 0 <= py < photo.height()):
            return None
        return np.array([px * IMG_W / photo.width(), py * IMG_H / photo.height()])

    def table_point(self, event):
        uv = self.event_native(event)
        if uv is None or self.sim is None:
            return None
        return self.sim.env.camera.unproject(uv, LABEL_Z)       # where that pixel's ray meets the brick-top plane

    def on_pov_click(self, event):
        p = self.table_point(event)
        if p is None:
            return
        self.vx.set(f"{1000 * p[0]:.1f}")
        self.vy.set(f"{1000 * p[1]:.1f}")
        self.place(float(p[0]), float(p[1]), "clicked")

    def on_pov_motion(self, event):
        p = self.table_point(event)
        if p is None:
            self.cursor_info.configure(text="")
            return
        where = "in spawn area" if WS.contains(p[:2]) else "outside spawn area"
        self.cursor_info.configure(text=f"cursor  x {1000 * p[0]:6.1f} mm   y {1000 * p[1]:6.1f} mm   {where}")

    def place_typed(self):
        try:
            x, y = float(self.vx.get()) / 1000, float(self.vy.get()) / 1000
        except ValueError:
            self.place_info.configure(text="Not placed: x and y must be numbers in millimetres.", fg=D.RED)
            return
        self.place(x, y, "typed")

    def place_random(self):
        rng = np.random.default_rng()
        for _ in range(500):
            xy = WS.sample(rng)
            if not self.sim.env.near_bin(xy, BRICK_HALF_DIAG + 0.030):
                break
        self.vyaw.set(int(rng.integers(-45, 45)))
        self.vx.set(f"{1000 * xy[0]:.1f}")
        self.vy.set(f"{1000 * xy[1]:.1f}")
        self.place(float(xy[0]), float(xy[1]), "random spot")

    def replace_same(self):
        p = self.sim.placement if self.sim is not None else None
        if p is not None:
            self.place(p["x"], p["y"], p["how"])

    def check_spot(self, x, y):
        env = self.sim.env
        if not (math.isfinite(x) and math.isfinite(y)):
            return False, ["x and y must be numbers"]
        u, v = env.camera.project([x, y, LABEL_Z])
        if not (0 <= u < IMG_W and 0 <= v < IMG_H):
            return False, ["that spot is outside the detector camera's view; pick a point you can see in the Detector POV"]
        if env.near_bin((x, y), BRICK_HALF_DIAG + 0.004):
            return False, ["that spot is on the bin. Put the brick on the table: a brick that starts in the bin would score PASS without being picked"]
        notes = []
        cu, cv = D.CROP.native_to_crop([u, v])
        if not (0 <= cu < D.CROP.out and 0 <= cv < D.CROP.out):
            notes.append("outside the 128×128 detector crop, so the detector cannot see it")
        if not WS.contains((x, y), FSM_MARGIN):
            notes.append("outside the trained spawn area: detection may be less reliable; extended grip can try")
        elif not WS.contains((x, y)):
            notes.append("just outside the trained spawn area")
        return True, notes

    def place(self, x, y, how):
        if self.sim is None:
            return False
        if not self.idle():
            self.place_info.configure(text="Wait for the current run or inference to finish, then place the brick.", fg=D.GOLD)
            return False
        ok, notes = self.check_spot(x, y)
        if not ok:
            self.place_info.configure(text="Not placed: " + notes[0] + ".", fg=D.RED)
            return False
        self.custom_n += 1
        p = dict(x=x, y=y, yaw=math.radians(self.vyaw.get()), color=self.vcolor.get(), lighting=LIGHTS[self.vlight.get()], how=how)
        self.sim.placement = p
        self.seed = CUSTOM_SEED + self.custom_n
        self.scene(keep_seed=True)
        if self.snap is None:
            return False
        gt = self.sim.gt
        drift = 1000 * math.hypot(gt["x"] - x, gt["y"] - y)
        if drift > 3 or gt["tilt"] > 5 or gt["z"] > BRICK_H / 2 + 0.003:
            notes.append(f"the brick could not lie flat there: it settled {drift:.0f} mm away, tilted {gt['tilt']:.0f}° (it touched the arm or bin)")
        msg = (f"Placement #{self.custom_n} ({how}): {p['color']} brick at x {1000 * x:.1f} mm, y {1000 * y:.1f} mm, "
               f"yaw {self.vyaw.get()}°, {self.vlight.get().lower()} lighting")
        self.place_info.configure(text=msg + "  ·  " + ("; ".join(notes) if notes else "inside the trained spawn area"),
                                  fg=D.GOLD if notes else D.GREEN)
        self.verdict.configure(text=" NOT RUN YET ", bg=D.MUTED)
        self.set_strip("", note="Idle: press Run simulated pick-and-place")
        return True

    # ------------------------------------------------------------------ overrides of the original bench
    def scene(self, keep_seed=False):
        if not self.idle():
            return
        if self.sim is None:
            try:
                self.sim = CustomScene()
            except Exception as e:
                self.state.configure(text=f"Simulation error  /  {e}", fg=D.GOLD)
                return
            self.outline = spawn_outline(self.sim.env.camera)
        if not keep_seed and self.sim.placement is not None:        # "Next simulated scene": back to random scenes
            self.sim.placement = None
            self.seed = self.random_seed
            if hasattr(self, "place_info"):
                self.place_info.configure(text="Random scene. Click on the Detector POV to place the brick yourself.", fg=D.TEXT)
        super().scene(keep_seed)
        p = self.sim.placement
        if p is None:
            self.random_seed = self.seed
        elif self.snap is not None:
            snap = self.snap
            self.show_frames(snap, f"Placement #{self.custom_n}  ·  state {snap['state']}  ·  paused, arm parked")
            self.state.configure(text=f"Custom placement #{self.custom_n} ready  ·  {p['color']} brick  ·  x {1000 * p['x']:.1f} mm, "
                                      f"y {1000 * p['y']:.1f} mm, yaw {math.degrees(p['yaw']):.0f}°", fg=D.GREEN)

    def show_frames(self, snap, stamp):
        D.picture(self.views["Detector POV"], pov_custom(snap["native"], self.outline, self.target_uv))
        D.picture(self.views["Wide view"], Image.fromarray(snap["overview"]).resize((384, 288), Image.Resampling.BILINEAR))
        target = "  ·  magenta + = arm target from the packet" if self.target_uv is not None else ""
        self.captions["Detector POV"].configure(text=f"{stamp}\nClick to place the brick  ·  yellow = detector crop{target}")
        self.captions["Wide view"].configure(text=f"{stamp}\nOverview camera  ·  same MjData as the detector view")

    def save_capture(self, name, snap, stamp):
        """Test snapshots drawn like the live pane (with the detector crop outline)."""
        folder, prefix = self.capture
        pair = Image.new("RGB", (768, 312), D.BG)
        pair.paste(pov_custom(snap["native"], self.outline, self.target_uv), (0, 24))
        pair.paste(Image.fromarray(snap["overview"]).resize((384, 288), Image.Resampling.BILINEAR), (384, 24))
        ImageDraw.Draw(pair).text((6, 6), f"{name}   {stamp}".replace("×", "x").replace("·", "|"), fill=D.TEXT)
        pair.save(folder / f"{prefix}_{name}.png", compress_level=1)

    def begin_motion(self, source, est, info, packet, cpu_packet):
        if not self.extended_grip.get():
            super().begin_motion(source, est, info, packet, cpu_packet)
            self.run_thumbs(info, source)
            return
        self.pending_run = None
        label_ = D.SOURCE_LABEL[source]
        im, desc = D.view_packet(info["input_img"], packet)
        D.picture(self.views["Last detector result"], im)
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
        self.run_thumbs(info, source)
        self.target_uv = (info["nu"], info["nv"]) if est is not None else None
        self.run = ExtendedPickRun(self.sim, est, source, info, packet, cpu_packet)
        plan = self.run.fsm.grasp_plan
        if plan:
            lines.append(f"Extended grip: {plan['tilt_deg']:.0f} deg wrist tilt, {plan['r_mm']:.0f} mm from shoulder")
            self.detail.configure(text="\n".join(lines))
        self.frames = 0
        self._cap_stage = None
        if not self.run.plan_ok:
            self.run_report.configure(text=f"Plan rejected: {self.run.fsm.reason}. The arm stays parked.", fg=D.RED)
        self.run.t0 = time.perf_counter()
        self.root.after(1, self.run_tick)

    def finish_run(self, snap, stamp, wall):
        plan = getattr(self.run.fsm, "grasp_plan", None)
        extended = isinstance(self.run, ExtendedPickRun)
        super().finish_run(snap, stamp, wall)
        if extended and self.run_result is not None:
            self.run_result["grasp_plan"] = plan
            tail = f"; {plan['tilt_deg']:.0f} deg wrist tilt" if plan else ""
            self.run_report.configure(text=self.run_report.cget("text") + "\nExtended grip" + tail)
        p = self.sim.placement if self.sim is not None else None
        if p is not None:
            old, new = f"scene {self.sim.seed}", f"custom placement #{self.custom_n}"
            for w in (self.state, self.record["run"]):
                w.configure(text=w.cget("text").replace(old, new))
            if self.run_result is not None:
                self.run_result["placement"] = dict(p)


def placement_test(source):
    """Hidden window: a spot on the bin is refused; a click on the detector view places the brick
    there; then one simulated pick-and-place with the chosen estimate source."""
    out = D.HERE / "selftest_out"
    out.mkdir(exist_ok=True)
    window = tk.Tk()
    window.geometry("+-4000+-4000")              # mapped (real widget geometry for the click) but off screen
    window.attributes("-alpha", 0.0)
    bench = CustomBench(window, auto_confirm=True, capture=(out, f"placement_{source}"))
    st, t0, results = {"phase": 0}, time.time(), []
    target = np.array([0.200, 0.135])

    def check(cond, txt):
        results.append(bool(cond))
        print(("[ok]   " if cond else "[FAIL] ") + txt, flush=True)

    def poll():
        if st["phase"] == 0:
            if not bench.idle() or bench.last["cpu"] is None:
                window.after(100, poll)
                return
            window.update_idletasks()
            ok = bench.place(0.105, -0.215, "test")
            check(not ok and "bin" in bench.place_info.cget("text"), "a spot on the bin is refused: " + bench.place_info.cget("text"))
            bench.vyaw.set(30)
            bench.vcolor.set("blue")
            bench.vlight.set("Fixed (nominal)")
            w = bench.views["Detector POV"]
            ph = w.photo
            uv = bench.sim.env.camera.project([target[0], target[1], LABEL_Z])
            ex = (w.winfo_width() - ph.width()) / 2 + uv[0] * ph.width() / IMG_W
            ey = (w.winfo_height() - ph.height()) / 2 + uv[1] * ph.height() / IMG_H
            st["uv"] = uv
            bench.on_pov_click(type("Click", (), dict(x=int(round(ex)), y=int(round(ey)), widget=w)))
            p, gt = bench.sim.placement, bench.sim.gt
            err = 1000 * math.hypot(p["x"] - target[0], p["y"] - target[1]) if p else float("nan")
            check(p is not None and err < 2.5, f"click on the detector view at ({int(round(ex))}, {int(round(ey))}) placed the brick "
                                               f"{err:.1f} mm from the table point under the cursor")
            drift = 1000 * math.hypot(gt["x"] - p["x"], gt["y"] - p["y"])
            check(drift < 3 and gt["tilt"] < 5 and gt["color"] == "blue",
                  f"blue brick settled flat where placed (moved {drift:.1f} mm, tilt {gt['tilt']:.1f}°, yaw90 {math.degrees(gt['yaw90']):.1f}°)")
            check(bench.snap["golden"] is None, "custom scene is not compared with golden vectors")
            print("placement line:", bench.place_info.cget("text"))
            bench.src.set({"fpga": "fpga", "cpu": "cpu_fallback"}[source])
            print(f"Clicking 'Run simulated pick-and-place' with 'Brick estimate from' = {D.SOURCE_LABEL[bench.src.get()]}", flush=True)
            st["phase"] = 1
            bench.run_pick_place()
            window.after(100, poll)
            return
        if bench.run_result is None and time.time() - t0 < 240:
            window.after(100, poll)
            return
        res = bench.run_result or dict(verdict="TIMEOUT")
        print("verdict label:", bench.verdict.cget("text").strip())
        print("status line:", bench.state.cget("text"))
        print("result detail:", bench.detail.cget("text").replace("\n", " | "))
        print("run report:", bench.run_report.cget("text").replace("\n", " | "))
        if "log" in res:
            print("stages (run time s):", "  ".join(f"{D.STAGE_NAME.get(s, s)} {t:.2f}" for t, s in res["log"]))
            print(f"frames {res['frames']}, run {res['sim_time']:.2f} s sim / {res['wall']:.2f} s wall")
            if res.get("target"):
                aim = 1000 * math.hypot(res["target"]["x"] - target[0], res["target"]["y"] - target[1])
                print(f"detector estimate was {aim:.1f} mm from the clicked point")
        check(res["verdict"] == "PASS", f"simulated pick-and-place verdict: {res['verdict']}")
        print("PLACEMENT TEST", "PASS" if all(results) else "FAIL")
        st["ok"] = all(results)
        bench.close()
    window.after(100, poll)
    window.mainloop()
    return st.get("ok", False)


if __name__ == "__main__":
    if "--placement-test" in sys.argv:
        i = sys.argv.index("--placement-test")
        sys.exit(0 if placement_test(sys.argv[i + 1] if len(sys.argv) > i + 1 else "fpga") else 1)
    window = tk.Tk()
    CustomBench(window)
    window.mainloop()
