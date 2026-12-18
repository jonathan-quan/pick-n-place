"""Custom SO-101 simulation bench. The original dashboard is imported read-only."""
import math
import sys
import tkinter as tk
from tkinter import ttk

import dashboard as base
from common import BRICK_HALF_DIAG, COLOR_NAMES, LABEL_Z, WORKSPACES

WORK = WORKSPACES["full"]
SEED = base.TEST_SEED + 10000
START = (232.4, 62.8, 0.0, "red")
W, H, PAD = 286, 176, 15
X0, X1, Y0, Y1 = WORK.bbox(pad=0.008)
SCALE = min((W - 2 * PAD) / (X1 - X0), (H - 2 * PAD) / (Y1 - Y0))
OX = (W - SCALE * (X1 - X0)) / 2
OY = (H - SCALE * (Y1 - Y0)) / 2


def to_map(x, y):
    return OX + (x - X0) * SCALE, OY + (Y1 - y) * SCALE


def from_map(u, v):
    return (X0 + (u - OX) / SCALE) * 1000, (Y1 - (v - OY) / SCALE) * 1000


def parse_pose(raw):
    try:
        x, y, yaw = map(float, raw[:3])
    except ValueError:
        raise ValueError("Enter numbers for X, Y and angle.") from None
    if not all(math.isfinite(n) for n in (x, y, yaw)):
        raise ValueError("X, Y and angle must be finite.")
    if not WORK.contains((x / 1000, y / 1000)):
        raise ValueError("Place the brick inside the shaded workspace.")
    if raw[3] not in COLOR_NAMES:
        raise ValueError("Choose a supported brick color.")
    return x, y, (yaw + 180) % 360 - 180, raw[3]


class CustomScene(base.SimScene):
    pose = START

    def validate(self, pose):
        x, y, yaw, color = parse_pose(pose)
        xy = (x / 1000, y / 1000)
        if self.env.near_bin(xy, BRICK_HALF_DIAG + 0.03):
            raise ValueError("That position is too close to the bin.")
        u, v = self.env.camera.project([*xy, LABEL_Z])
        crop = base.CROP
        if not (crop.u0 <= u < crop.u0 + crop.size and crop.v0 <= v < crop.v0 + crop.size):
            raise ValueError("That position is outside the FPGA camera crop.")
        return x, y, yaw, color

    def reset(self, seed):
        x, y, yaw, color = self.validate(self.pose)
        self.gt = self.env.reset(seed=seed, xy=(x / 1000, y / 1000),
                                 yaw=math.radians(yaw), color=color, lighting="train", arm="park")
        self.seed = seed
        self.fresh = True
        return self.render()

    def render(self):
        snap = super().render()
        snap["golden"] = None
        return snap


class CustomBench(base.Bench):
    def __init__(self, root):
        self.pose = START
        self.pose_vars = [tk.StringVar(master=root, value=str(v)) for v in START]
        self.pose_status = tk.StringVar(master=root)
        super().__init__(root)
        root.title("SO-101 | Custom placement bench")
        children = root.pack_slaves()
        children[-1].pack_forget()  # Static Gate 7 panels stay available in the original bench.
        def retitle(widget):
            if isinstance(widget, ttk.Button) and widget.cget("text") == "Next simulated scene":
                widget.configure(text="Reset current placement", command=self.apply_pose)
            for child in widget.winfo_children():
                retitle(child)
        retitle(root)
        section = tk.Frame(root, bg=base.PANEL, padx=11, pady=6)
        section.pack(fill="x", padx=18, pady=6, before=root.pack_slaves()[2])
        self.map = tk.Canvas(section, width=W, height=H, bg=base.BG, highlightthickness=0)
        self.map.pack(side="left", padx=(0, 14))
        self.map.bind("<Button-1>", self.on_map)
        form = tk.Frame(section, bg=base.PANEL)
        form.pack(side="left", anchor="n", fill="x", expand=True)
        base.label(form, "Custom test scene", 15).pack(anchor="w")
        base.label(form, "Click the shaded map, or type an exact position.", 10, base.MUTED).pack(anchor="w")
        row = tk.Frame(form, bg=base.PANEL)
        row.pack(anchor="w", pady=(6, 0))
        for key, var in zip(("X (mm)", "Y (mm)", "Angle (deg)"), self.pose_vars[:3]):
            base.label(row, key, 10).pack(side="left", padx=(0, 4))
            entry = ttk.Entry(row, textvariable=var, width=8)
            entry.pack(side="left", padx=(0, 10))
            entry.bind("<Return>", lambda event: self.apply_pose())
        ttk.Combobox(row, values=COLOR_NAMES, textvariable=self.pose_vars[3], width=7,
                     state="readonly").pack(side="left", padx=(0, 10))
        ttk.Button(row, text="Place brick", command=self.apply_pose).pack(side="left")
        ttk.Button(row, text="Reset pose", command=self.reset_pose).pack(side="left", padx=5)
        tk.Label(form, textvariable=self.pose_status, bg=base.PANEL, fg=base.GREEN,
                 anchor="w", justify="left", wraplength=710).pack(fill="x", pady=6)
        self.refresh_position()

    def scene(self, keep_seed=False):
        if not self.idle():
            return
        if self.sim is None:
            try:
                self.sim = CustomScene()
            except Exception as exc:
                self.state.configure(text=f"Simulation error / {exc}", fg=base.GOLD)
                return
        self.seed = SEED
        self.sim.pose = self.pose
        super().scene(keep_seed=True)

    def clear_run_display(self):
        self.run_result = None
        self.verdict.configure(text=" NOT RUN YET ", bg=base.MUTED)
        self.run_report.configure(text="")
        self.set_strip("", note="Idle")
        self.record["run"].configure(text="Pick-and-place: not run for this placement yet")

    def apply_pose(self):
        if not self.idle():
            self.pose_status.set("Wait for the current inference or run to finish.")
            return False
        if self.sim is None:
            self.pose_status.set("The simulator did not start. Check the dashboard status.")
            return False
        try:
            pose = self.sim.validate(tuple(v.get() for v in self.pose_vars))
        except ValueError as exc:
            self.pose_status.set(str(exc) + " Previous placement kept.")
            return False
        self.pose = pose
        for var, value in zip(self.pose_vars, pose):
            var.set(str(value))
        self.scene()
        if self.snap is None:
            self.pose_status.set("Scene could not be rendered. Check the dashboard status.")
            return False
        self.clear_run_display()
        self.refresh_position()
        return True

    def run_pick_place(self):
        if self.idle():
            try:
                entered = parse_pose(tuple(v.get() for v in self.pose_vars))
            except ValueError as exc:
                self.pose_status.set(str(exc))
                return
            if entered != self.pose and not self.apply_pose():
                return
        super().run_pick_place()

    def on_map(self, event):
        x, y = from_map(event.x, event.y)
        if not WORK.contains((x / 1000, y / 1000)):
            self.pose_status.set("Click inside the shaded workspace.")
            return
        if not self.idle():
            self.pose_status.set("Wait for the current inference or run to finish.")
            return
        self.pose_vars[0].set(f"{x:.2f}")
        self.pose_vars[1].set(f"{y:.2f}")
        self.apply_pose()

    def reset_pose(self):
        if self.idle():
            for var, value in zip(self.pose_vars, START):
                var.set(str(value))
            self.apply_pose()

    def refresh_position(self):
        c = self.map
        c.delete("all")
        bounds = WORK.boundary(n=70)
        # Separate the inner/outer arcs so the fill follows the workspace boundary.
        coords = [n for p in [*bounds[:70], *bounds[70:140][::-1]] for n in to_map(*p)]
        c.create_polygon(*coords, fill="#214a48", outline=base.GREEN)
        for x in range(100, 351, 50):
            u, _ = to_map(x / 1000, 0)
            if OX <= u <= W - OX:
                c.create_line(u, OY, u, H - OY, fill="#496164", dash=(2, 5))
                c.create_text(u, H - 8, text=str(x), fill=base.MUTED, font=("Consolas", 8))
        for y in range(-150, 251, 50):
            _, v = to_map(0, y / 1000)
            if OY <= v <= H - OY:
                c.create_line(OX, v, W - OX, v, fill="#496164", dash=(2, 5))
                c.create_text(28, v, text=str(y), fill=base.MUTED, font=("Consolas", 8))
        x, y, yaw, color = self.pose
        u, v = to_map(x / 1000, y / 1000)
        c.create_oval(u - 5, v - 5, u + 5, v + 5,
                      fill="#ed665c" if color == "red" else "#5db5ff", outline="white")
        a = math.radians(yaw)
        c.create_line(u, v, u + 14 * math.cos(a), v - 14 * math.sin(a), fill="white")
        c.create_text(W - 14, H - 8, text="X", fill=base.MUTED)
        c.create_text(14, 12, text="Y", fill=base.MUTED)
        self.pose_status.set(
            f"Placed: X {x:.2f} mm, Y {y:.2f} mm, {yaw:.1f} deg, {color}. "
            "The detector sees the rendered image, not the typed coordinates.")


def verify_scene():
    s = CustomScene()
    try:
        samples = (START, (205, -25, 35, "blue"), (185, 115, -25, "red"))
        crops = []
        for pose in samples:
            s.pose = pose
            snap = s.reset(SEED)
            x, y, _, color = pose
            gt = snap["gt"]
            assert math.hypot(gt["x"] * 1000 - x, gt["y"] * 1000 - y) < 1, gt
            assert gt["color"] == color and snap["golden"] is None, snap["gt"]
            assert all(abs(a - b) < 1e-8 for a, b in zip(from_map(*to_map(x / 1000, y / 1000)), (x, y)))
            crops.append(snap["crop"].copy())
            print(f"PASS placement {x}, {y}, {color}: scene {snap['state']}", flush=True)
        assert all(not base.np.array_equal(crops[0], a) for a in crops[1:])
        s.pose = START
        snap = s.reset(SEED)
        assert base.np.array_equal(crops[0], snap["crop"]), "Replay changed detector crop"
        for bad in ((0, 0, 0, "red"), (math.nan, 0, 0, "red"), (232, 62, 0, "invalid")):
            try:
                s.validate(bad)
            except ValueError:
                continue
            raise AssertionError(f"Accepted invalid placement: {bad}")
        est, info = base.PacketPerceiver(base.MODEL).infer(snap["native"])
        packet = bytes.fromhex(info["packet_hex"])
        run = base.PickRun(s, est, "cpu_fallback", info, packet, packet)
        for _ in range(base.STEP_CAP + base.SETTLE_STEPS + 1):
            if not run.step():
                break
        score = run.score()
        print(f"CPU-only simulated pick-and-place: {'PASS' if score['success'] else 'FAIL'} {score}", flush=True)
        assert score["success"], score
    finally:
        s.close()


def verify_gui():
    root = tk.Tk()
    root.withdraw()
    bench = CustomBench(root)
    result = []

    def check():
        if not bench.idle():
            root.after(100, check)
            return
        try:
            assert root.title().endswith("Custom placement bench")
            assert bench.snap is not None and bench.src.get() == "fpga"
            for var, v in zip(bench.pose_vars, (205, -25, 35, "blue")):
                var.set(str(v))
            assert bench.apply_pose() and bench.snap["gt"]["color"] == "blue"
            bench.reset_pose()
            assert bench.pose == START and bench.snap["gt"]["color"] == "red"
            print("PASS custom GUI: placement, reset, FPGA default, no serial I/O", flush=True)
            result.append(True)
        finally:
            bench.close()

    root.after(100, check)
    root.after(30000, bench.close)
    root.mainloop()
    assert result, "GUI verification did not complete"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        verify_scene()
    elif "--smoke" in sys.argv:
        verify_gui()
    else:
        root = tk.Tk()
        CustomBench(root)
        root.mainloop()
