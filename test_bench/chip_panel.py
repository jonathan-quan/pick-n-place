"""Gate 7 chip map for the detector bench: the whole XC7A35T die from Vivado's placement export.

Everything drawn comes from placement_export/, written by export_placement.tcl (Vivado batch,
read-only open_checkpoint of build/gate67/baseline/implemented.dcp):
  tiles.tsv          the die's tile grid (column and row of every tile)
  sites.tsv          every site with its tile and clock region
  placed_cells.tsv   every leaf cell with its site (LOC) and BEL
  clock_regions.tsv  each clock region's corner tiles
Nothing is simulated or animated. A lit mark is a placed cell at its BEL (per slice: the LUT and
the flip-flops of rows A-D), a dim mark is an unused site, a box is a clock region drawn from its
corner tiles. Column widths follow the tile types (logic, block-RAM and DSP columns wide,
interconnect and break columns narrow) so the die reads like Vivado's device view.
"""
from __future__ import annotations

import bisect
import csv
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageTk

BG = "#090e15"
EDGE = "#273547"
INK = "#edf4fc"
MUTED = "#8d9db2"
DIE_BG = (3, 6, 11)
LUT_C, FF_C, SLICE_OFF = (70, 232, 220), (24, 168, 164), (15, 29, 45)
DSP_ON, DSP_OFF = (255, 201, 77), (78, 60, 22)
RAM_ON, RAM_OFF = (190, 150, 255), (58, 42, 92)
IO_ON, IO_OFF = (255, 140, 60), (60, 40, 22)
CLK_ON, CLK_COL = (255, 96, 64), (74, 46, 16)
HARD = (24, 31, 42)            # CMT, GTP, PCIe and other hard blocks (no cells placed there)
HCLK = (16, 28, 41)
REGION = {"X0Y0": (170, 218, 76), "X1Y0": (132, 108, 255), "X0Y1": (243, 140, 178),
          "X1Y1": (68, 216, 194), "X0Y2": (70, 146, 186), "X1Y2": (234, 196, 44)}
DIE_ASPECT = 0.64              # die width / height: each clock region close to square, as Vivado draws it
LEGEND = (("logic", "LUT", LUT_C), ("logic", "FF", FF_C), ("dsp", "DSP48E1", DSP_ON), ("bram", "Block RAM", RAM_ON),
          ("io", "IOB", IO_ON), ("clock", "BUFG", CLK_ON))
CATEGORY = {"SLICEL": "logic", "SLICEM": "logic", "DSP48E1": "dsp", "RAMB36E1": "bram", "RAMBFIFO36E1": "bram",
            "RAMB18E1": "bram", "FIFO18E1": "bram", "IOB33": "io", "IOB33M": "io", "IOB33S": "io",
            "BUFG": "clock", "BUFGCTRL": "clock"}
BEL_ORDER = {b: i for i, b in enumerate(
    [f"{l}{k}" for l in "ABCD" for k in ("6LUT", "5LUT", "FF", "5FF")] + ["CARRY4", "F7AMUX", "F7BMUX", "F8MUX"])}
LEGEND_CATS = {cat for cat, _, _ in LEGEND}
# Hardware blocks of the Gate 7 design, by the placed cells' hierarchy (names from placed_cells.tsv;
# roles from docs/ARCHITECTURE.md). Used only to light up the die during an FPGA request.
BLOCKS = {
    "uart": ("UART RX / TX", (64, 226, 176)),
    "host": ("Host interface: framing, CRC", (92, 196, 255)),
    "buf_a": ("Activation buffer A", (70, 214, 255)),
    "buf_b": ("Activation buffer B", (198, 146, 255)),
    "act": ("Activation loader + operand sets", (130, 162, 255)),
    "wgt": ("Weight loader + operand sets", (255, 178, 112)),
    "rom": ("Model ROM: weights, bias, scale", (255, 140, 72)),
    "mac": ("8x8 systolic MAC array", (255, 217, 92)),
    "oc": ("Result staging + requantize", (168, 248, 128)),
    "dec": ("Detection decoder", (255, 122, 192)),
    "ctrl": ("Core control", (226, 232, 242)),
}
_CORE = (("u_buf_a/", "buf_a"), ("u_buf_b/", "buf_b"), ("u_act/", "act"), ("u_wl/", "wgt"), ("u_rom/", "rom"),
         ("u_sa/", "mac"), ("u_oc/", "oc"), ("u_dec/", "dec"), ("u_cc/", "ctrl"))


def block_of(cell):
    """Hardware block of a placed leaf cell, or None (pins, clock, LEDs)."""
    if cell.startswith("u_core/"):
        rest = cell[7:]
        for pre, key in _CORE:
            if rest.startswith(pre):
                return key
        if ".u_aset/" in rest:
            return "act"
        if ".u_wset/" in rest:
            return "wgt"
        return "ctrl"
    if cell.startswith("u_host/"):
        return "host"
    if cell.startswith(("u_rx/", "u_tx/", "RsRx", "RsTx")):
        return "uart"
    return None
XY = re.compile(r"_X(\d+)Y(\d+)$")


def _read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _col_weight(tile_type):
    if tile_type.startswith(("CLBLL", "CLBLM")) or tile_type in ("BRAM_L", "BRAM_R", "DSP_L", "DSP_R"):
        return 4.0
    if tile_type.startswith(("GTP_CHANNEL", "GTP_COMMON")):
        return 4.0
    if tile_type.startswith(("LIOB33", "RIOB33")):
        return 2.4
    if tile_type.startswith(("LIOI3", "RIOI3")):
        return 2.0
    if tile_type.startswith("CMT_"):
        return 1.6
    if tile_type.startswith("CLK_"):
        return 1.4
    if tile_type in ("INT_L", "INT_R") or tile_type.startswith("INT_FEEDTHRU"):
        return 1.0
    return 0.45


def _spans(tile_type):
    """Hard-block tiles own the empty grid rows above them (a block RAM / DSP tile is 5 rows tall)."""
    return tile_type in ("BRAM_L", "BRAM_R", "DSP_L", "DSP_R") or tile_type.startswith(
        ("LIOB33", "RIOB33", "LIOI3", "RIOI3", "CMT_", "GTP_", "PCIE_TOP", "PCIE_BOT"))


def _xy(name):
    m = XY.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


class ChipData:
    """The export, indexed for drawing and hover. All coordinates are Vivado's tile grid."""

    def __init__(self, folder):
        folder = Path(folder)
        self.meta = {r["key"]: r["value"] for r in _read(folder / "export_meta.tsv")}
        self.tiles = {}
        grid = {}
        for r in _read(folder / "tiles.tsv"):
            x, y = int(r["grid_x"]), int(r["grid_y"])
            self.tiles[r["tile"]] = (r["type"], x, y)
            grid[(x, y)] = r["tile"]
        self.ncol = 1 + max(x for _, x, _ in self.tiles.values())
        self.nrow = 1 + max(y for _, _, y in self.tiles.values())
        self.sites = {}
        self.tile_sites = defaultdict(list)
        for r in _read(folder / "sites.tsv"):
            self.sites[r["site"]] = (r["site_type"], r["tile"], r["clock_region"], r["is_bonded"] == "1")
            self.tile_sites[r["tile"]].append(r["site"])
        self.cells = defaultdict(list)                      # site -> [(bel, ref, cell)]
        self.unplaced = Counter()
        for r in _read(folder / "placed_cells.tsv"):
            if r["site"]:
                self.cells[r["site"]].append((r["bel"].split(".")[-1], r["ref_name"], r["cell"]))
            else:
                self.unplaced[r["ref_name"]] += 1
        for v in self.cells.values():
            v.sort(key=lambda c: (BEL_ORDER.get(c[0], 99), c[2]))
        self.regions = [dict(name=r["name"], x0=int(r["tl_grid_x"]), y0=int(r["tl_grid_y"]),
                             x1=int(r["br_grid_x"]), y1=int(r["br_grid_y"])) for r in _read(folder / "clock_regions.tsv")]
        # column widths in "units"
        weight = [0.3] * self.ncol
        for t, x, _ in self.tiles.values():
            if t != "NULL":
                weight[x] = max(weight[x], _col_weight(t))
        self.u_edges = [0.0]
        for wgt in weight:
            self.u_edges.append(self.u_edges[-1] + wgt)
        # row span of every tile, and which tile owns each grid cell (for hover)
        self.span = {}
        self.owner = {}
        for x in range(self.ncol):
            last = -1
            for y in range(self.nrow):
                name = grid.get((x, y))
                if name is None:
                    continue
                t = self.tiles[name][0]
                if t == "NULL":
                    continue
                y0 = last + 1 if _spans(t) else y
                self.span[name] = (y0, y)
                if self.tile_sites.get(name):
                    for yy in range(y0, y + 1):
                        self.owner[(x, yy)] = name
                last = y
        self.boxes = {}                                     # site -> unit-space box (u0, v0, u1, v1)
        for name, sites in self.tile_sites.items():
            t, x, _ = self.tiles[name]
            y0, y1 = self.span.get(name, (self.tiles[name][2],) * 2)
            self.boxes.update(self._layout(t, self.u_edges[x], self.u_edges[x + 1], y0, y1 + 1, sites))
        self.counts = self._counts()
        self.block_sites = defaultdict(set)              # block -> sites holding at least one of its cells
        self.block_counts = defaultdict(Counter)
        for site, cells in self.cells.items():
            st = self.sites[site][0]
            for _, _, name in cells:
                b = block_of(name)
                if b:
                    self.block_sites[b].add(site)
                    self.block_counts[b]["cells"] += 1
            for b in {block_of(n) for _, _, n in cells} - {None}:
                if st == "DSP48E1":
                    self.block_counts[b]["DSP"] += 1
                elif st.startswith(("RAMB", "FIFO")):
                    self.block_counts[b]["BRAM"] += 1

    def _layout(self, t, u0, u1, v0, v1, sites):
        out = {}
        if t.startswith(("CLBLL", "CLBLM")):
            sl = sorted((s for s in sites if s.startswith("SLICE")), key=lambda s: _xy(s)[0])
            um = (u0 + u1) / 2
            for s, (a, b) in zip(sl, ((u0 + 0.3, um - 0.2), (um + 0.2, u1 - 0.3))):
                out[s] = (a, v0 + 0.12, b, v1 - 0.12)
            return out
        if t in ("BRAM_L", "BRAM_R", "DSP_L", "DSP_R") or t.startswith(("LIOB33", "RIOB33")):
            mid = (v0 + v1) / 2
            prefix = "IOB" if "IOB" in t else ("RAMB18" if t.startswith("BRAM") else "DSP48")
            halves = [s for s in sites if s.startswith(prefix)]
            for s in sites:
                st = self.sites[s][0]
                if st == "TIEOFF":
                    continue
                if s.startswith("RAMB36"):
                    out[s] = (u0 + 0.35, v0 + 0.2, u1 - 0.35, v1 - 0.2)
                elif len(halves) > 1 and s in halves:
                    upper = _xy(s)[1] % 2 == 1                 # odd Y = upper site of the pair
                    out[s] = (u0 + 0.35, (v0 + 0.2) if upper else (mid + 0.1), u1 - 0.35, (mid - 0.1) if upper else (v1 - 0.2))
                else:
                    out[s] = (u0 + 0.35, v0 + 0.2, u1 - 0.35, v1 - 0.2)
            return out
        box = (u0 + 0.1, v0 + 0.12, u1 - 0.1, v1 - 0.12)
        for s in sites:
            if self.sites[s][0] != "TIEOFF":
                out[s] = box
        return out

    def _counts(self):
        c = Counter()
        luts = set()
        for site, cells in self.cells.items():
            st = self.sites[site][0]
            if st in ("SLICEL", "SLICEM"):
                c["slices"] += 1
                c[st] += 1
            for bel, ref, _ in cells:
                c[ref] += 1
                if st in ("SLICEL", "SLICEM") and bel.endswith("LUT"):
                    luts.add((site, bel[0]))
                if st in ("SLICEL", "SLICEM") and bel.endswith("FF"):
                    c["FF"] += 1
            if CATEGORY.get(st) == "io":
                c["IOB"] += 1
        c["LUT"] = len(luts)
        return c


@lru_cache(maxsize=2)
def load(folder):
    return ChipData(folder)


@lru_cache(maxsize=16)
def _font(size, bold=True):
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    for n in names:
        for p in (Path("C:/Windows/Fonts") / n, Path("/usr/share/fonts/truetype/dejavu") / n):
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


def _rect(d, box, **kw):
    """ImageDraw.rectangle that accepts boxes collapsed by narrow columns (at least one pixel)."""
    x0, y0, x1, y1 = box
    d.rectangle((x0, y0, max(x0, x1), max(y0, y1)), **kw)


def _dim(c, on=True):
    return c if on else tuple(int(v * 0.28) for v in c)


def render(data: ChipData, w: int, h: int, focus=None):
    """Draw the die into a w x h image. Returns (image, geometry for hover)."""
    img = Image.new("RGB", (w, h), (9, 14, 21))
    die_h = min(h, w / DIE_ASPECT)
    die_w = die_h * DIE_ASPECT
    ox, oy = round((w - die_w) / 2), round((h - die_h) / 2)
    U = data.u_edges[-1]
    xs = [round(ox + u / U * die_w) for u in data.u_edges]
    ys = [round(oy + r / data.nrow * die_h) for r in range(data.nrow + 1)]

    def ux(u):
        i = min(int(bisect.bisect_right(data.u_edges, u)) - 1, data.ncol - 1)
        a, b = data.u_edges[i], data.u_edges[i + 1]
        return xs[i] + (u - a) / (b - a) * (xs[i + 1] - xs[i])

    def vy(v):
        return oy + v / data.nrow * die_h

    def box_px(b):
        return (round(ux(b[0])), round(vy(b[1])), max(round(ux(b[0])), round(ux(b[2])) - 1), max(round(vy(b[1])), round(vy(b[3])) - 1))

    d = ImageDraw.Draw(img)
    _rect(d, (xs[0], ys[0], xs[-1] - 1, ys[-1] - 1), fill=DIE_BG)
    on = lambda cat: focus is None or focus == cat        # noqa: E731
    # tile-level backgrounds: horizontal clock rows, the clock spine, hard blocks
    for name, (t, x, y) in data.tiles.items():
        if t.startswith("HCLK"):
            _rect(d, (xs[x], ys[y] + (ys[y + 1] - ys[y]) // 2, xs[x + 1] - 1, ys[y] + (ys[y + 1] - ys[y]) // 2), fill=HCLK)
        elif t.startswith("CLK_"):
            y0, y1 = data.span.get(name, (y, y))
            _rect(d, (xs[x] + 1, ys[y0], xs[x + 1] - 2, ys[y1 + 1] - 1), fill=_dim(CLK_COL, on("clock")))
        elif t.startswith(("CMT_", "GTP_", "PCIE", "LIOI3", "RIOI3")) or t in ("CFG_CENTER_TOP", "CFG_CENTER_MID", "CFG_CENTER_BOT"):
            y0, y1 = data.span.get(name, (y, y))
            _rect(d, (xs[x] + 1, ys[y0] + 1, xs[x + 1] - 2, ys[y1 + 1] - 2), fill=HARD)
    hit = defaultdict(list)                                # tile -> [(site, px box)]
    pxbox = {}                                             # site -> px box
    for site, b in data.boxes.items():
        st, tile = data.sites[site][:2]
        cat = CATEGORY.get(st)
        px = box_px(b)
        hit[tile].append((site, px))
        pxbox[site] = px
        cells = data.cells.get(site)
        if cat == "logic":
            x0, y0, x1, y1 = px
            if not cells:
                _rect(d, px, fill=_dim(SLICE_OFF, on("logic")))
                continue
            _rect(d, px, fill=_dim((10, 44, 52), on("logic")))
            used = {bel for bel, _, _ in cells}
            hgt = y1 - y0 + 1
            xm = x0 + max(0, (x1 - x0 + 1) // 2 - 1)
            for i, letter in enumerate("ABCD"):               # A at the bottom, as Vivado draws a slice
                b1 = y1 - round(i * hgt / 4)
                b0 = max(y1 - round((i + 1) * hgt / 4) + 1, y0)
                if b0 > b1:
                    continue
                if f"{letter}6LUT" in used or f"{letter}5LUT" in used:
                    _rect(d, (x0, b0, xm, b1), fill=_dim(LUT_C, on("logic")))
                if f"{letter}FF" in used or f"{letter}5FF" in used:
                    _rect(d, (min(xm + 1, x1), b0, x1, b1), fill=_dim(FF_C, on("logic")))
        elif cat == "dsp":
            _rect(d, px, fill=_dim(DSP_ON, on("dsp")) if cells else None, outline=_dim(DSP_OFF if not cells else (255, 232, 160), on("dsp")))
        elif cat == "bram":
            if st.startswith(("RAMB18", "FIFO18")) and not cells:
                continue                                   # the RAMB36 outline already shows the free tile
            _rect(d, px, fill=_dim(RAM_ON, on("bram")) if cells else None, outline=_dim(RAM_OFF if not cells else (232, 214, 255), on("bram")))
        elif cat == "io":
            _rect(d, px, fill=_dim(IO_ON if cells else IO_OFF, on("io")))
        elif cat == "clock" and cells:
            _rect(d, px, fill=_dim(CLK_ON, on("clock")))
    # clock regions: outline from the corner tiles, label at the lower left as in Vivado
    over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    rboxes = []
    for r in data.regions:
        col = REGION.get(r["name"], (200, 200, 200))
        x0, y0, x1, y1 = xs[r["x0"]], ys[r["y0"]], xs[r["x1"] + 1] - 1, ys[r["y1"] + 1] - 1
        rboxes.append((r["name"], (x0, y0, x1, y1)))
        od.rectangle((x0, y0, x1, y1), outline=col + (235,), width=2)
        size = int(max(13, min(36, (y1 - y0) * 0.12)))
        f = _font(size)
        tb = od.textbbox((0, 0), r["name"], font=f)
        od.text((x0 + 7, y1 - (tb[3] - tb[1]) - tb[1] - 8), r["name"], font=f, fill=col + (215,))
    img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    ImageDraw.Draw(img).rectangle((xs[0] - 1, ys[0] - 1, xs[-1], ys[-1]), outline=(39, 53, 71))
    return img, dict(xs=xs, ys=ys, hit=hit, regions=rboxes, box=pxbox, size=(w, h))


def glow_layer(data: ChipData, geo, block):
    """The block's sites lit in its colour, with a soft halo: added onto the dimmed die while it is active."""
    w, h = geo["size"]
    color = BLOCKS[block][1]
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for site in data.block_sites.get(block, ()):
        box = geo["box"].get(site)
        if box:
            x0, y0, x1, y1 = box
            _rect(d, (x0 - 1, y0, x1 + 1, y1), fill=color)
    halo = img.filter(ImageFilter.GaussianBlur(4))
    core = img.point(lambda v: min(255, int(v * 0.55 + 115)) if v else 0)  # whitened centres, like a hot cell
    return ImageChops.add(ImageChops.add(halo, halo), core)


def site_at(data: ChipData, geo, x, y):
    """The site under pixel (x, y) of the rendered image, or None."""
    xs, ys = geo["xs"], geo["ys"]
    if not (xs[0] <= x < xs[-1] and ys[0] <= y < ys[-1]):
        return None
    col, row = bisect.bisect_right(xs, x) - 1, bisect.bisect_right(ys, y) - 1
    tile = None
    for dc in (0, -1, 1):                                  # narrow columns: also look one column either side
        tile = data.owner.get((col + dc, row))
        if tile:
            break
    if tile is None:
        return None
    best = None
    for site, (x0, y0, x1, y1) in geo["hit"].get(tile, ()):
        dx = max(x0 - x, 0, x - x1)
        dy = max(y0 - y, 0, y - y1)
        dist = dx * dx + dy * dy
        if best is None or dist < best[0]:
            best = (dist, site, (x0, y0, x1, y1))
    return (best[1], best[2]) if best and best[0] <= 16 else None


def describe(data: ChipData, site, max_cells=7):
    st, tile, cr, bonded = data.sites[site]
    cells = data.cells.get(site, [])
    lines = [f"{site}  ·  {st}", f"tile {tile}  ·  clock region {cr or '-'}"]
    if st in ("SLICEL", "SLICEM"):
        luts = {b[0] for b, _, _ in cells if b.endswith("LUT")}
        ffs = sum(b.endswith("FF") for b, _, _ in cells)
        extra = Counter(r for b, r, _ in cells if not (b.endswith("LUT") or b.endswith("FF")))
        lines.append(f"{len(luts)}/4 LUTs  ·  {ffs}/8 FFs" + "".join(f"  ·  {n} {r}" for r, n in sorted(extra.items())))
    elif st.startswith("IOB"):
        lines.append("bonded pad" if bonded else "not bonded in this package")
    if not cells:
        lines.append("unused")
    for bel, ref, name in cells[:max_cells]:
        lines.append(f"{bel:<8} {ref:<9} {name}")
    if len(cells) > max_cells:
        lines.append(f"... {len(cells) - max_cells} more cells in this site")
    return "\n".join(lines)


_LUT = [[int(v * q / 15) for v in range(256)] * 3 for q in range(16)]
IDLE_STAGE = dict(title="Waiting for the next request", badge="", badge_color=MUTED, blocks=(), layer=None,
                  sub="Lights up when a real FPGA-over-UART INFER runs.", live=(), live_color=MUTED)


class ChipPanel:
    """Canvas view: the full die, a compact legend (click to isolate), and exact per-site hover.
    With animated=True, a side column (now on the chip, colour key of the hardware blocks, cycles
    per layer, live UART log) sits right of the die, and glow() lights blocks on the die."""

    HEAD, FOOT, SIDE = 38, 66, 268

    def __init__(self, canvas, folder, animated=False):
        self.c = canvas
        self.animated = animated
        self.stage = dict(IDLE_STAGE)
        self.layer_rows = []                     # [(name, cycles)] for the bars; set by the animator
        self.layer_note = ""
        self.levels = None                      # (weights, amp) currently shown
        self.base = self.base_dim = None
        self.glows = {}                         # block -> glow layer
        self.stage_glows = {}                   # weights key -> summed glow of a whole stage
        self.prepare = []                       # stage weights to build ahead of the first request
        self.frame_ms = []
        self.builds = 0
        self.focus = None
        self.img = None
        self.geo = None
        self.map_xy = (0, 0)
        self.pending = None
        self.hover_items = []
        try:
            self.data = load(str(folder))
            self.counts = self.data.counts
            self.error = None
        except FileNotFoundError as e:
            self.data, self.counts, self.error = None, Counter(), f"Placement export missing ({Path(e.filename).name}): run export_placement.cmd"
        self.c.bind("<Configure>", self.resize)
        self.c.bind("<Motion>", self.hover)
        self.c.bind("<Leave>", lambda _e: self.clear_hover())
        self.render(int(self.c.cget("width")), int(self.c.cget("height")))

    def resize(self, event):
        if self.pending is not None:
            self.c.after_cancel(self.pending)
        self.pending = self.c.after(60, lambda: self.render(event.width, event.height))

    def text(self, x, y, s, size=10, fill=INK, style="", anchor="nw", family="Segoe UI", **kw):
        return self.c.create_text(x, y, text=s, font=(family, size, style), fill=fill, anchor=anchor, **kw)

    def render(self, w, h):
        if self.pending is not None:
            self.c.after_cancel(self.pending)
            self.pending = None
        w, h = max(320, w), max(320, h)
        self._wh = (w, h)
        c = self.c
        c.delete("all")
        self.hover_items = []
        c.configure(bg=BG)
        c.create_rectangle(0, 0, w - 1, h - 1, outline=EDGE)
        self.text(12, 9, "XC7A35T", 13, INK, "bold")
        self.text(98, 12, "GATE 7  /  ROUTED PLACEMENT  /  FULL DIE", 9, MUTED, "bold")
        if self.data is None:
            self.text(12, 44, self.error, 10, "#ffbf70")
            return
        meta = self.data.meta
        self.text(w - 12, 12, f"Vivado {meta.get('vivado', '?')} export  ·  {meta.get('exported', '')[:16]}", 8, MUTED, anchor="ne")
        mw, mh = w - 16 - (self.SIDE if self.animated else 0), h - self.HEAD - self.FOOT
        bitmap, self.geo = render(self.data, mw, mh, self.focus)
        self.base, self.base_dim, self.glows, self.stage_glows = bitmap, None, {}, {}
        self.map_xy = (8, self.HEAD)
        self.img = ImageTk.PhotoImage(bitmap, master=c)
        c.create_image(8, self.HEAD, image=self.img, anchor="nw")
        self.legend(w, h)
        if self.animated:
            self.draw_side()
            if self.levels:
                self.glow(*self.levels)
            c.after(500, self._warm)

    # ------------------------------------------------------------------ animation support
    def _warm(self):
        """Build glow layers and stage composites in small steps of the Tk loop, ahead of the first request."""
        if self.geo is None or self.data is None:
            return
        for b in BLOCKS:
            if b not in self.glows:
                self.glows[b] = glow_layer(self.data, self.geo, b)
                self.builds += 1
                self.c.after(10, self._warm)
                return
        for w in self.prepare:
            if self._key(w) not in self.stage_glows:
                self._stage(w)
                self.c.after(10, self._warm)
                return

    @staticmethod
    def _key(weights):
        return tuple(sorted((k, round(v, 2)) for k, v in weights.items()))

    def _stage(self, weights):
        key = self._key(weights)
        g = self.stage_glows.get(key)
        if g is None:
            g = Image.new("RGB", self.base.size)
            for b, wgt in weights.items():
                layer = self.glows.get(b)
                if layer is None:
                    layer = self.glows[b] = glow_layer(self.data, self.geo, b)
                    self.builds += 1
                g = ImageChops.add(g, layer.point(_LUT[min(15, int(wgt * 15 + 0.5))]))
            self.stage_glows[key] = g
            self.builds += 1
        return g

    def glow(self, weights, amp=1.0):
        """Dim the die and add the glow of a stage: weights = {block: 0..1}, amp = pulse 0..1.
        weights=None restores the plain die. One cached composite per stage, so a frame is one blend."""
        if self.data is None or self.base is None:
            return
        if not weights:
            if self.levels:
                self.img.paste(self.base)
            self.levels = None
            return
        t0 = time.perf_counter()
        self.levels = (dict(weights), amp)
        if self.base_dim is None:
            self.base_dim = self.base.point(lambda v: int(v * 0.38))
        g = self._stage(weights)
        self.img.paste(ImageChops.add(self.base_dim, g.point(_LUT[max(0, min(15, int(amp * 15 + 0.5)))])))
        self.frame_ms.append(1000 * (time.perf_counter() - t0))
        del self.frame_ms[:-300]

    def set_stage(self, **kw):
        self.stage.update(kw)
        if self.animated and self.data is not None:
            self.draw_side()

    def draw_side(self):
        c, st = self.c, self.stage
        c.delete("side")
        W, H = self._wh
        x0 = W - self.SIDE + 4
        width = self.SIDE - 16
        tags = ("side",)

        def t(x, y, s, size=9, fill=INK, style="", family="Segoe UI", **kw):
            return self.text(x, y, s, size, fill, style, family=family, tags=tags, **kw)

        def hexc(col, on=True):
            return "#%02x%02x%02x" % (col if on else tuple(int(v * 0.32) for v in col))
        c.create_line(x0 - 8, self.HEAD, x0 - 8, H - self.FOOT - 4, fill=EDGE, tags=tags)
        y = self.HEAD
        t(x0, y, "NOW ON THE CHIP", 8, MUTED, "bold")
        y += 16
        if st.get("badge"):
            bt = t(x0 + 6, y, st["badge"], 8, BG, "bold")
            bb = c.bbox(bt)
            r = c.create_rectangle(bb[0] - 6, bb[1] - 1, bb[2] + 6, bb[3] + 1, fill=st["badge_color"], outline="", tags=tags)
            c.tag_raise(bt, r)
            y = bb[3] + 6
        y = c.bbox(t(x0, y, st["title"], 15, INK, "bold", width=width))[3] + 2
        y = c.bbox(t(x0, y, st["sub"], 9, MUTED, width=width))[3] + 12
        # colour key of the hardware blocks: the lit ones bright, the rest dim (as in the classifier demo)
        t(x0, y, "LIT ON THE DIE  ·  placed cells", 8, MUTED, "bold")
        y += 16
        lit = set(st.get("blocks") or ())
        for key, (name, col) in BLOCKS.items():
            on = key in lit
            k = self.data.block_counts.get(key, {})
            extra = "  ".join(f"{k[u]} {u}" for u in ("DSP", "BRAM") if k.get(u))
            c.create_rectangle(x0, y + 3, x0 + 9, y + 12, fill=hexc(col, on), outline="", tags=tags)
            t(x0 + 14, y, name, 8, INK if on else "#54657a")
            t(x0 + width, y, extra or f"{k.get('cells', 0):,}", 8, MUTED if on else "#3e4c5d", family="Consolas", anchor="ne")
            y += 15
        y += 10
        # cycles per layer (RTL simulation), current layer in yellow
        if self.layer_rows:
            t(x0, y, "CYCLES PER LAYER  ·  RTL SIMULATION", 8, MUTED, "bold")
            y += 16
            top = max(cyc for _, cyc in self.layer_rows) or 1
            for i, (name, cyc) in enumerate(self.layer_rows):
                cur = st.get("layer") == i
                t(x0, y, name, 8, INK if cur else MUTED, "bold" if cur else "")
                bx0, bx1 = x0 + 44, x0 + width - 56
                c.create_rectangle(bx0, y + 4, bx1, y + 10, fill="#17212d", outline="", tags=tags)
                c.create_rectangle(bx0, y + 4, bx0 + max(2, int((bx1 - bx0) * cyc / top)), y + 10,
                                   fill="#ffd84d" if cur else "#3b5068", outline="", tags=tags)
                t(x0 + width, y, f"{cyc:,}", 8, INK if cur else MUTED, family="Consolas", anchor="ne")
                y += 16
            if self.layer_note:
                y = c.bbox(t(x0, y + 2, self.layer_note, 7, "#6f8196", width=width))[3] + 10
        # live UART log
        t(x0, y, "LIVE  ·  FPGA-OVER-UART REQUEST", 8, MUTED, "bold")
        y += 16
        for line in st.get("live") or ("no request yet in this session",):
            y = c.bbox(t(x0, y, line, 8, st.get("live_color", MUTED), width=width))[3] + 2

    def legend(self, w, h):
        """Compact legend under the die, wrapped to the canvas width; click an item to isolate it."""
        c, k = self.c, self.counts
        counts = {"LUT": f"{k['LUT']:,}", "FF": f"{k['FF']:,}", "DSP48E1": str(k["DSP48E1"]),
                  "Block RAM": f"{k['RAMB36E1']} x 36K + {k['RAMB18E1']} x 18K", "IOB": str(k["IOB"]), "BUFG": str(k["BUFG"])}
        items = [(cat, title, col, counts[title]) for cat, title, col in LEGEND]
        items += [(None, "unused site", SLICE_OFF, ""), ("region", "clock region", REGION["X0Y0"], "")]
        x0, y = 12, h - self.FOOT + 6
        x = x0
        for i, (cat, title, col, num) in enumerate(items):
            on = cat in (None, "region") or self.focus is None or self.focus == cat
            tag = f"leg{i}"
            hexc = "#%02x%02x%02x" % (col if on else tuple(int(v * 0.35) for v in col))
            if cat == "region":
                c.create_rectangle(x, y + 2, x + 10, y + 13, outline=hexc, width=2, tags=(tag,))
            else:
                c.create_rectangle(x, y + 3, x + 9, y + 12, fill=hexc, outline="", tags=(tag,))
            t1 = self.text(x + 13, y, title, 9, INK if on and cat not in (None, "region") else MUTED, tags=(tag,))
            right = c.bbox(t1)[2]
            if num:
                right = c.bbox(self.text(right + 4, y, num, 9, MUTED, family="Consolas", tags=(tag,)))[2]
            if right > w - 12 and x > x0:                       # wrap the whole item to the next row
                c.move(tag, x0 - x, 20)
                right, y = right + x0 - x, y + 20
            if self.focus is not None and self.focus == cat:
                bb = c.bbox(tag)
                c.create_line(bb[0] + 13, bb[3] + 1, bb[2], bb[3] + 1, fill=hexc)
            if cat in LEGEND_CATS:
                c.tag_bind(tag, "<Button-1>", lambda _e, g=cat: self.select(g))
                c.tag_bind(tag, "<Enter>", lambda _e: c.configure(cursor="hand2"))
                c.tag_bind(tag, "<Leave>", lambda _e: c.configure(cursor=""))
            x = right + 16
        self.text(x0, y + 21, f"{k['slices']:,} slices placed  ·  hover a site for its exact cells  ·  click a legend item to isolate it",
                  8, MUTED)

    def select(self, cat):
        self.focus = None if self.focus == cat else cat
        self.render(self.c.winfo_width(), self.c.winfo_height())

    def clear_hover(self):
        for i in self.hover_items:
            self.c.delete(i)
        self.hover_items = []

    def hover(self, event):
        self.clear_hover()
        if self.geo is None:
            return
        mx, my = self.map_xy
        found = site_at(self.data, self.geo, event.x - mx, event.y - my)
        if found is None:
            return
        site, (x0, y0, x1, y1) = found
        c = self.c
        self.hover_items.append(c.create_rectangle(x0 + mx - 1, y0 + my - 1, x1 + mx + 1, y1 + my + 1, outline="#ffffff"))
        body = describe(self.data, site)
        t = c.create_text(0, 0, text=body, font=("Consolas", 9), fill=INK, anchor="nw")
        bx = c.bbox(t)
        tw, th = bx[2] - bx[0] + 16, bx[3] - bx[1] + 12
        W, H = c.winfo_width(), c.winfo_height()
        px = event.x + 16 if event.x + 16 + tw < W - 4 else max(4, event.x - 16 - tw)
        py = min(max(4, event.y + 14), max(4, H - th - 4))
        c.coords(t, px + 8, py + 6)
        r = c.create_rectangle(px, py, px + tw, py + th, fill="#0d1622", outline="#4fd1c5")
        c.tag_raise(t, r)
        self.hover_items += [r, t]
