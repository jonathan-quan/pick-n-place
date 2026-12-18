"""Hover check for the Gate 7 chip map in the real placement-bench window.

Opens the same window as launch_placement.cmd, then sends Tk <Motion> events (no pointer warp: the
mouse is not moved) to the chip canvas over a few placed sites, one every 6 s, and prints what the
hover box shows. The window stays open afterwards; close it to quit. No UART, FPGA or arm action.

    python chip_hover_check.py
"""
import sys
import time
import tkinter as tk
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_placement as P              # noqa: E402
import chip_panel as CP                       # noqa: E402


def pick_sites(data):
    """A busy slice, a DSP, a block RAM and an IOB, all placed (first by name, so the pick is repeatable)."""
    used = sorted(data.cells)
    slices = sorted((s for s in used if data.sites[s][0] in ("SLICEL", "SLICEM")), key=lambda s: (-len(data.cells[s]), s))
    first = lambda st: next(s for s in used if data.sites[s][0] in st)          # noqa: E731
    return [slices[0], first(("DSP48E1",)), first(("RAMB36E1", "RAMBFIFO36E1")), first(("IOB33", "IOB33M", "IOB33S"))]


def main():
    window = tk.Tk()
    bench = P.CustomBench(window)
    panel = bench.chip_panel
    sites = pick_sites(panel.data)
    t0 = time.time()

    def hover(i=0):
        if i >= len(sites):
            print("HOVER CHECK DONE: window left open", flush=True)
            return
        site = sites[i]
        tile = panel.data.sites[site][1]
        box = next(b for s, b in panel.geo["hit"][tile] if s == site)
        mx, my = panel.map_xy
        x, y = mx + (box[0] + box[2]) // 2, my + (box[1] + box[3]) // 2
        panel.c.event_generate("<Motion>", x=x, y=y)
        window.update_idletasks()
        found = CP.site_at(panel.data, panel.geo, x - mx, y - my)
        shown = [panel.c.itemcget(it, "text") for it in panel.hover_items if panel.c.type(it) == "text"]
        print(f"--- hover {i + 1} at canvas ({x}, {y}), t={time.time() - t0:.1f} s: site under pointer {found and found[0]}", flush=True)
        print(shown[0] if shown else "(no hover box)", flush=True)
        ok = bool(shown) and shown[0].startswith(site) and found and found[0] == site
        print("HOVER", "PASS" if ok else "FAIL", site, flush=True)
        window.after(6000, lambda: hover(i + 1))

    window.after(4000, hover)
    window.mainloop()


if __name__ == "__main__":
    main()
