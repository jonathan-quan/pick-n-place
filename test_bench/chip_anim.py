"""Inference animation for the Gate 7 chip map (custom-placement bench).

The sequence follows the Basys 3 classifier demo (recording of 2026-11-02):
Waiting -> Receiving image -> Layer 1 ... Layer 5 (conv1-conv4, head) -> Sending answer -> Waiting.

What is LIVE and what is ILLUSTRATED
* LIVE, measured on the laptop from the real FPGA-over-UART request: the INFER frame starting to leave
  the laptop, the frame handed to the USB driver, the first reply byte, the CRC-checked 34-byte packet,
  and any error or timeout. These come from dashboard.WireTap, a pass-through around the open serial
  port (the bytes on the wire are unchanged). The STATUS reply the bench already reads before every
  INFER adds the chip's own cycle counter (for the previous inference) and the busy / error flags.
* ILLUSTRATED LAYER REPLAY: the Gate 7 bitstream reports nothing per layer. INFER answers once, with
  the packet, after the whole CNN has run (0.896 ms in RTL simulation); STATUS holds one total cycle
  count. So the five layers are replayed after the packet arrives, in equal steps so they can be read
  on a recording, lighting the blocks each layer uses: source and destination buffer from the
  generated layer table (rtl/accel_layers_pkg.sv), datapath from docs/ARCHITECTURE.md. The cycle bars
  are the RTL-simulation counters of docs/CYCLE_SCHEDULE.md section 8, not board measurements.
* CPU fallback / CPU reference: no FPGA activity is shown.
* Error or timeout: the effect is cleared at once and the error is shown.
Everything runs on the Tk thread from queued events; the UART worker is never waited on.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

LAYER_S = 0.6            # illustrated step per layer (equal steps; not a measured duration)
SEND_S = 1.0
HOLD_S = 3.0             # error / CPU notes stay this long
FRAME_MS = 66            # about 15 frames per second while something is lit
LIVE, REPLAY, CPU_C, ERR = "#66ddc5", "#ffbf70", "#8d9db2", "#ff7a7a"
FRAME_BYTES = 49_160     # INFER request: 8 bytes framing + 49,152-byte image (docs/PROTOCOL.md)


def load_layers(root: Path):
    """Layer facts from the repo: model_config.json (shapes, MACs), the generated layer table
    (source / destination buffer) and CYCLE_SCHEDULE.md section 8 (RTL-simulation cycles)."""
    root = Path(root)
    layers = []
    try:
        cfg = json.loads((root / "model/full128/model_config.json").read_text(encoding="utf-8"))
        for L in cfg["layers"]:
            layers.append(dict(name=L["name"], k=L["kernel"], stride=L["stride"], cin=L["in_shape"][2],
                               cout=L["out_shape"][2], hin=L["in_shape"][0], hout=L["out_shape"][0], macs=L["macs"]))
    except Exception:
        return []
    try:
        pkg = (root / "rtl/accel_layers_pkg.sv").read_text(encoding="utf-8")
        for m in re.finditer(r"3'd(\d): begin(.*?)end\s*//\s*(\w+)", pkg):
            i, body, name = int(m.group(1)), m.group(2), m.group(3)
            src, dst = re.search(r"c\.src_b = (\d);", body), re.search(r"c\.dst = (\d);", body)
            if i < len(layers) and layers[i]["name"] == name and src and dst:
                layers[i]["src"] = "B" if src.group(1) == "1" else "A"
                layers[i]["dst"] = {"0": "A", "1": "B", "2": "decoder"}[dst.group(1)]
    except Exception:
        pass
    try:
        doc = (root / "docs/CYCLE_SCHEDULE.md").read_text(encoding="utf-8")
        sec = doc[doc.index("## 8."):]
        sim = {m.group(1): int(m.group(3).replace(",", ""))
               for m in re.finditer(r"^\| (conv\d|head) \| ([\d,]+) \| ([\d,]+) \|", sec, re.M)}
        for L in layers:
            if L["name"] in sim:
                L["cycles"] = sim[L["name"]]
        tot = re.search(r"^\| \*\*Total\*\* \| \*\*([\d,]+)\*\* \| \*\*([\d,]+)\*\*", sec, re.M)
        if tot and layers:
            layers[0]["total_cycles"] = int(tot.group(2).replace(",", ""))
    except Exception:
        pass
    return layers


RECV = {"uart": 1.0, "host": 0.85, "buf_a": 0.8}
STATUS = {"uart": 1.0, "host": 0.8}
SEND = {"uart": 1.0, "host": 0.85, "dec": 0.7}


def _layer_blocks(L):
    """Blocks a layer uses, with how strongly they glow (MAC array brightest)."""
    lv = {"mac": 1.0, "oc": 0.85, "act": 0.7, "wgt": 0.6, "rom": 0.6, "ctrl": 0.35}
    src = {"A": "buf_a", "B": "buf_b"}.get(L.get("src"))
    dst = {"A": "buf_a", "B": "buf_b", "decoder": "dec"}.get(L.get("dst"))
    if src:
        lv[src] = 0.9
    if dst:
        lv[dst] = 0.9
    return lv


class ChipAnimator:
    def __init__(self, root, panel, layers, on_layer=None, deadline=10.0):
        self.root, self.panel, self.layers, self.on_layer = root, panel, layers, on_layer
        self.deadline = deadline
        self.phase = "idle"
        self.req = {}
        self.status = None
        self.live = []
        self.job = None
        self.until = 0.0
        self.shown_layer = None
        panel.layer_rows = [(L["name"], L["cycles"]) for L in layers if "cycles" in L]
        panel.prepare = [RECV, STATUS, SEND] + [_layer_blocks(L) for L in layers]
        if panel.layer_rows and len(panel.layer_rows) == len(layers):
            total = layers[0].get("total_cycles") or sum(c for _, c in panel.layer_rows)
            panel.layer_note = (f"total {total:,} cycles = {total / 1e5:.3f} ms at 100 MHz  ·  docs/CYCLE_SCHEDULE.md §8 "
                                "(xsim counters). Gate 7 does not report per-layer cycles over UART.")
        self.idle()

    # ------------------------------------------------------------------ events from the bench (Tk thread)
    def event(self, kind, t, info):
        if kind == "tx_start" and info.get("cmd") == 0x01:
            self.start_request(t, info)
        elif kind == "tx_start" and info.get("cmd") == 0x04:
            if self.phase != "recv":
                self.phase = "status"
                self.req = dict(status_t=t, wall=info.get("wall", time.time()))
                self.show("Checking status", "STATUS request (no payload) -> 12-byte reply: version, error flags, busy, "
                          "cycles of the last inference.", "LIVE  ·  UART", LIVE, ("uart", "host"), live=self.live_lines(t))
                self.run()
        elif kind == "tx_done" and self.phase == "recv":
            self.req["tx_done"] = t
        elif kind == "rx_first" and self.phase == "recv":
            self.req["rx_first"] = t
        elif kind == "status_ok":
            self.status = info
            if self.phase == "status":
                self.until = time.perf_counter() + 0.6
        elif kind == "packet_ok" and self.phase == "recv":
            self.req["ok"] = t
            self.req["rn"] = info.get("n", 34)
            self.phase, self.t0 = "replay", time.perf_counter()
            self.shown_layer = None
        elif kind == "error":
            self.fail(info.get("text", "error"))
        elif kind == "cpu":
            self.cpu()

    def start_request(self, t, info):
        self.req = dict(t=t, wall=info.get("wall", time.time()), n=info.get("n"))
        self.phase = "recv"
        self.set_layer(None)
        self.show("Receiving image", "INFER: the 128x128 RGB crop (49,152 bytes) streams over the USB UART at 1 Mbaud into "
                  "activation buffer A. 491.6 ms on the wire for the whole frame (PROTOCOL.md).",
                  "LIVE  ·  UART REQUEST", LIVE, ("uart", "host", "buf_a"), live=self.live_lines(time.perf_counter()))
        self.run()

    def fail(self, text):
        was_active = self.phase in ("recv", "status", "replay", "send")
        self.phase, self.until = "error", time.perf_counter() + HOLD_S
        self.panel.glow(None)
        self.set_layer(None)
        lines = (self.live_lines(time.perf_counter(), done=False) if was_active else []) + [f"FAILED: {text[:180]}"]
        self.live = lines
        self.show("Request failed", "No FPGA result. The die effect was cleared; nothing is replayed for a failed request.",
                  "ERROR  ·  EFFECT CLEARED", ERR, (), live=lines, live_color=ERR)
        self.run()

    def cpu(self):
        self.phase, self.until = "cpu", time.perf_counter() + HOLD_S
        self.panel.glow(None)
        self.set_layer(None)
        self.show("CPU reference fallback", "This inference ran on the laptop's integer reference. Nothing was sent "
                  "to the Basys 3, so no FPGA activity is shown.", "NO FPGA ACTIVITY", CPU_C, (),
                  live=["no FPGA request for this inference"], live_color=CPU_C)
        self.run()

    # ------------------------------------------------------------------ display
    def show(self, title, sub, badge, color, blocks, live=None, live_color=None):
        self.panel.set_stage(title=title, sub=sub, badge=badge, badge_color=color, blocks=tuple(blocks),
                             layer=self.shown_layer if self.phase == "replay" else None,
                             live=tuple(live if live is not None else self.live), live_color=live_color or LIVE)

    def set_layer(self, i):
        self.shown_layer = i
        if self.on_layer:
            self.on_layer(i)

    def idle(self):
        self.phase = "idle"
        self.panel.glow(None)
        self.set_layer(None)
        self.panel.set_stage(title="Waiting for the next request", badge="", badge_color=CPU_C, blocks=(), layer=None,
                             sub="Lights up when a real FPGA-over-UART INFER runs. Gate 7 reports no per-layer events, "
                                 "so layers are an illustrated replay after the packet arrives.",
                             live=tuple(self.live), live_color=CPU_C)

    def live_lines(self, now, done=None):
        r = self.req
        if "t" not in r:
            return list(self.live)
        clock = time.strftime("%H:%M:%S", time.localtime(r["wall"])) + f".{int(r['wall'] * 1000) % 1000:03d}"
        ms = lambda k: 1000 * (r[k] - r["t"])                       # noqa: E731
        lines = [f"INFER sent {clock}  ·  {r.get('n') or FRAME_BYTES:,}-byte frame"]
        if "tx_done" in r:
            lines.append(f"frame handed to the USB driver  +{ms('tx_done'):.0f} ms")
        elif done is None:
            lines.append(f"sending ...  +{1000 * (now - r['t']):.0f} ms")
        if "rx_first" in r:
            lines.append(f"first reply byte  +{ms('rx_first'):.0f} ms")
        if "ok" in r:
            lines.append(f"{r.get('rn', 34)}-byte packet, CRC OK  +{ms('ok'):.0f} ms")
        s = self.status
        if s:
            lines.append(f"STATUS before it: v{s.get('version')}, {'busy' if s.get('busy') else 'idle'}, "
                         f"error flags {s.get('err_flags', 0)}, chip counter {s.get('last_cycles', 0):,} cycles "
                         "for the previous inference")
        return lines

    # ------------------------------------------------------------------ frame loop
    def run(self):
        if self.job is None:
            self.job = self.root.after(1, self.frame)

    def frame(self):
        self.job = None
        now = time.perf_counter()
        ph = self.phase
        pulse = 0.72 + 0.28 * math.sin(2 * math.pi * 1.6 * now)
        if ph == "recv":
            if now - self.req["t"] > self.deadline + 2:
                self.fail(f"no reply within {self.deadline:.0f} s (timeout)")
                return
            self.live = self.live_lines(now)
            self.show("Receiving image", self.panel.stage["sub"], "LIVE  ·  UART REQUEST", LIVE, ("uart", "host", "buf_a"))
            self.panel.glow(RECV, pulse)
        elif ph == "status":
            self.panel.glow(STATUS, pulse)
            if self.until and now > self.until:
                self.until = 0.0
                self.idle()
                return
        elif ph == "replay":
            i = int((now - self.t0) / LAYER_S)
            if i >= len(self.layers):
                self.phase, self.t1 = "send", now
                self.set_layer(None)
                self.live = self.live_lines(now)
                self.show("Sending answer", "Status byte + 34-byte packet (best cell i, j and its 8 head values) + CRC-16 "
                          "back over the UART: 42 bytes, 0.42 ms on the wire. Recorded live above.",
                          "LIVE  ·  RECORDED", LIVE, ("dec", "host", "uart"))
            else:
                L = self.layers[i]
                if self.shown_layer != i:
                    self.set_layer(i)
                    self.live = self.live_lines(now)
                    kind = f"conv {L['k']}x{L['k']}" + (f" /{L['stride']}" if L["stride"] > 1 else "")
                    dst = {"A": "buffer A", "B": "buffer B", "decoder": "the detection decoder (INT32, no requantize)"}.get(L.get("dst"), "?")
                    sub = (f"{kind}  ·  {L['cin']} -> {L['cout']} ch  ·  {L['hin']}x{L['hin']} -> {L['hout']}x{L['hout']}  ·  "
                           f"buffer {L.get('src', '?')} -> {dst}  ·  {L['macs']:,} multiply-adds. "
                           f"Equal {LAYER_S:.1f} s steps for reading; the whole CNN takes under 1 ms on the chip.")
                    self.show(f"Layer {i + 1} of {len(self.layers)}  ·  {L['name']}", sub,
                              "ILLUSTRATED LAYER REPLAY", REPLAY, tuple(_layer_blocks(L)))
                self.panel.glow(_layer_blocks(L), pulse)
        elif ph == "send":
            self.panel.glow(SEND, pulse)
            if now - self.t1 > SEND_S:
                self.idle()
                return
        elif ph in ("error", "cpu"):
            if now > self.until:
                self.idle()
                return
        else:
            return
        self.job = self.root.after(FRAME_MS, self.frame)
