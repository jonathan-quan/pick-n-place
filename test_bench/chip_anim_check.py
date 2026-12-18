"""Visual check of the chip-map animation in the real placement-bench window, without a Basys 3.

TEST ONLY. The bench (dashboard_placement.CustomBench) and the real host protocol code
(accel_host.Accel.request / infer / status, dashboard.with_board with its WireTap) run unchanged, but
the serial port is EmuSerial below: an emulated UART that answers INFER with the CPU-reference packet
and paces the bytes like a 1 Mbaud link (49,160-byte request about 0.49 s). The bench itself never
uses it. Every capture is stamped "EMULATED UART TEST - NO FPGA".

Scenarios, one after another: Infer this scene (FPGA) / reply with a bad CRC / no reply (timeout) /
CPU-fallback pick-and-place / FPGA pick-and-place. Only this window's own pixels are captured
(Windows PrintWindow, so other windows in front of it never appear), every 250 ms, into
selftest_out/chip_anim/, with a log of the chip-map stage at each capture.

    python chip_anim_check.py
"""
import ctypes
import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_placement as P              # noqa: E402
import dashboard as D                        # noqa: E402
import accel_host                            # noqa: E402
import numpy as np                           # noqa: E402
from ctypes import wintypes                  # noqa: E402
from PIL import Image, ImageDraw             # noqa: E402

OUT = HERE / "selftest_out" / "chip_anim"
MODE = {"mode": "ok"}
PORT = "EMU-TEST"


class EmuSerial:
    """Emulated Basys 3 UART (test only): answers STATUS and INFER like Gate 7 would, with the CPU-reference packet."""

    def __init__(self, mode):
        self.mode, self.buf, self.ready_at = mode, bytearray(), 0.0
        self.timeout, self.write_timeout, self.is_open = 1.0, None, True
        self.lock = threading.Lock()

    def reset_input_buffer(self):
        self.buf.clear()

    def write(self, data):
        data = bytes(data)
        time.sleep(len(data) * 10 / 1_000_000)              # 1 Mbaud, 10 bits per byte
        cmd, n = data[2], int.from_bytes(data[3:6], "little")
        if cmd == 0x04:
            body = bytes([1, 0, 0, 0]) + (0).to_bytes(4, "little") + bytes(4)     # emulator: no cycle count
        else:
            img = np.frombuffer(data[6:6 + n], np.uint8).reshape(128, 128, 3)
            body = D.model.run(img)["packet"]
        reply = b"\x5A\xA5" + bytes([0]) + len(body).to_bytes(3, "little") + body
        reply += accel_host.crc16(reply[2:]).to_bytes(2, "little")
        if self.mode == "crc" and cmd == 0x01:
            reply = reply[:-1] + bytes([reply[-1] ^ 0xFF])
        if self.mode == "silent" and cmd == 0x01:
            reply = b""
        with self.lock:
            self.ready_at = time.perf_counter() + 0.0009 + len(reply) * 1e-5
            self.buf += reply
        return len(data)

    def read(self, n=1):
        while time.perf_counter() < self.ready_at:
            time.sleep(0.0005)
        with self.lock:
            if not self.buf:
                pass
            else:
                out = bytes(self.buf[:n])
                del self.buf[:n]
                return out
        time.sleep(self.timeout or 0)
        return b""

    def close(self):
        self.is_open = False


def grab_own_window(window):
    """This Tk window's client area only (PrintWindow with PW_RENDERFULLCONTENT): works when covered."""
    u, g = ctypes.windll.user32, ctypes.windll.gdi32
    vp = ctypes.c_void_p
    u.GetDC.restype, u.GetDC.argtypes = vp, [vp]
    u.ReleaseDC.argtypes = [vp, vp]
    u.GetClientRect.argtypes = [vp, ctypes.POINTER(wintypes.RECT)]
    u.PrintWindow.argtypes = [vp, vp, ctypes.c_uint]
    g.CreateCompatibleDC.restype, g.CreateCompatibleDC.argtypes = vp, [vp]
    g.CreateCompatibleBitmap.restype, g.CreateCompatibleBitmap.argtypes = vp, [vp, ctypes.c_int, ctypes.c_int]
    g.SelectObject.restype, g.SelectObject.argtypes = vp, [vp, vp]
    g.GetDIBits.argtypes = [vp, vp, ctypes.c_uint, ctypes.c_uint, vp, vp, ctypes.c_uint]
    g.DeleteObject.argtypes, g.DeleteDC.argtypes = [vp], [vp]
    hwnd = int(window.wm_frame(), 16)
    r = wintypes.RECT()
    u.GetClientRect(hwnd, ctypes.byref(r))
    w, h = r.right - r.left, r.bottom - r.top
    hdc = u.GetDC(hwnd)
    mdc = g.CreateCompatibleDC(hdc)
    bmp = g.CreateCompatibleBitmap(hdc, w, h)
    old = g.SelectObject(mdc, bmp)
    u.PrintWindow(hwnd, mdc, 3)                      # PW_CLIENTONLY | PW_RENDERFULLCONTENT

    class BMI(ctypes.Structure):
        _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32), ("biHeight", ctypes.c_int32),
                    ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32), ("biYPelsPerMeter", ctypes.c_int32),
                    ("biClrUsed", ctypes.c_uint32), ("biClrImportant", ctypes.c_uint32), ("pad", ctypes.c_uint32 * 4)]
    bmi = BMI(40, w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    buf = ctypes.create_string_buffer(w * h * 4)
    g.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
    g.SelectObject(mdc, old)
    g.DeleteObject(bmp)
    g.DeleteDC(mdc)
    u.ReleaseDC(hwnd, hdc)
    return Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1)


class EmuAccel(accel_host.Accel):
    def __init__(self, port, baud=1_000_000, timeout=2.0):
        self.s = EmuSerial(MODE["mode"])
        self.s.timeout = timeout


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.jpg"):                      # this check's own earlier captures
        f.unlink()
    (OUT.parent / "chip_anim_frames.zip").unlink(missing_ok=True)
    D.fpga_ports = lambda: [PORT]
    D.Accel = EmuAccel
    D.messagebox.askyesno = lambda *a, **k: True
    window = tk.Tk()
    bench = P.CustomBench(window)
    window.title("SO-101 | placement bench | EMULATED UART TEST - NO FPGA")
    bench.ports()
    bench.port.set(PORT)
    log = []
    t0 = time.perf_counter()
    state = {"scenario": "startup", "k": 0}

    def grab():
        window.update_idletasks()                    # repaint first, so the capture matches the current state
        im = grab_own_window(window)
        ImageDraw.Draw(im).text((12, im.height - 16), "EMULATED UART TEST - NO FPGA", fill=(255, 80, 80))
        st = bench.chip_panel.stage
        name = f"{state['scenario']}_{state['k']:03d}"
        state["k"] += 1
        im.convert("RGB").save(OUT / f"{name}.jpg", quality=85)
        log.append(dict(t=round(time.perf_counter() - t0, 2), shot=name, phase=bench.chip_anim.phase, title=st["title"],
                        badge=st["badge"], layer=st.get("layer"), lit=list(st.get("blocks") or ()),
                        glowing=bool(bench.chip_panel.levels), live=list(st.get("live") or ())))

    def capture(seconds, then):
        end = time.perf_counter() + seconds

        def step():
            grab()
            if time.perf_counter() < end:
                window.after(250, step)
            else:
                window.after(200, then)
        step()

    def scenario(name, mode, action, seconds, then):
        def go():
            MODE["mode"] = mode
            state["scenario"], state["k"] = name, 0
            print(f"--- {name}", flush=True)
            action()
            capture(seconds, then)
        return go

    def wait_idle(then):
        def poll():
            if bench.idle() and bench.run is None:
                window.after(300, then)
            else:
                window.after(200, poll)
        return poll

    def finish():
        fm = bench.chip_panel.frame_ms
        summary = dict(frames=len(fm), frame_ms_mean=round(sum(fm) / max(len(fm), 1), 1), frame_ms_max=round(max(fm or [0]), 1),
                       frame_ms_p95=round(sorted(fm)[int(0.95 * (len(fm) - 1))] if fm else 0, 1),
                       glow_builds=bench.chip_panel.builds, last_run=bench.run_report.cget("text"))
        (OUT / "log.json").write_text(json.dumps(dict(summary=summary, log=log), indent=1))
        print("summary", summary, flush=True)
        print("CHECK DONE", flush=True)
        window.after(500, bench.close)

    def fpga_src():
        bench.src.set("fpga")
        bench.run_pick_place()

    def cpu_src():
        bench.src.set("cpu_fallback")
        bench.run_pick_place()

    s5 = scenario("5_fpga_pick_place", "ok", fpga_src, 8.0, lambda: wait_idle(finish)())
    s4 = scenario("4_cpu_fallback_run", "ok", cpu_src, 4.0, lambda: wait_idle(s5)())
    s3 = scenario("3_no_reply_timeout", "silent", lambda: bench.board("camera"), 8.0, lambda: wait_idle(s4)())
    s2 = scenario("2_bad_crc", "crc", lambda: bench.board("camera"), 4.0, lambda: wait_idle(s3)())
    s1 = scenario("1_infer_scene", "ok", lambda: bench.board("camera"), 6.5, lambda: wait_idle(s2)())
    window.after(4000, s1)
    window.mainloop()


if __name__ == "__main__":
    main()
