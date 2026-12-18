"""Laptop side of the Basys 3 accelerator link (docs/PROTOCOL.md).

    pip install pyserial numpy
    python host/accel_host.py --port COM5 status
    python host/accel_host.py --port COM5 selftest            # all golden vectors, bit-exact packet check
    python host/accel_host.py --port COM5 infer image.png     # 128x128 RGB (already preprocessed) -> packet
    python host/accel_host.py --port COM5 layers v00_test0    # every layer output + head tensor vs golden

The 34-byte payload of an INFER reply is exactly the SPEC section 5 packet; decode it with
model/full128/reference_int8.decode_packet.
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = {0: "OK", 1: "BUSY", 2: "CRC error", 3: "bad frame", 4: "core error"}
IMG_BYTES = 128 * 128 * 3


def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no final xor)."""
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def build_frame(cmd: int, payload: bytes = b"") -> bytes:
    body = bytes([cmd]) + len(payload).to_bytes(3, "little") + payload
    return b"\xA5\x5A" + body + crc16(body).to_bytes(2, "little")


class Accel:
    def __init__(self, port: str, baud: int = 1_000_000, timeout: float = 2.0):
        import serial  # pyserial
        self.s = serial.Serial(port, baud, timeout=timeout)
        self.s.reset_input_buffer()

    def _read(self, n: int) -> bytes:
        b = self.s.read(n)
        if len(b) != n:
            raise TimeoutError(f"expected {n} bytes, got {len(b)}")
        return b

    def request(self, cmd: int, payload: bytes = b"", reply_timeout: float = 5.0) -> tuple[int, bytes]:
        self.s.write(build_frame(cmd, payload))
        t0 = time.time()
        sync = b""
        while sync[-2:] != b"\x5A\xA5":                      # hunt for the reply sync
            c = self.s.read(1)
            if not c and time.time() - t0 > reply_timeout:
                raise TimeoutError("no reply")
            sync += c
        hdr = self._read(4)
        status, n = hdr[0], int.from_bytes(hdr[1:4], "little")
        payload = self._read(n)
        crc = int.from_bytes(self._read(2), "little")
        if crc != crc16(hdr + payload):
            raise IOError("reply CRC mismatch")
        return status, payload

    def status(self) -> dict:
        st, p = self.request(0x04)
        return dict(status=STATUS.get(st, st), version=p[0], err_flags=p[1], busy=p[2],
                    last_cycles=int.from_bytes(p[4:8], "little"), busy_frames=int.from_bytes(p[8:10], "little"))

    def infer(self, img_hwc: bytes) -> bytes:
        assert len(img_hwc) == IMG_BYTES
        st, p = self.request(0x01, img_hwc, reply_timeout=5.0)
        if st != 0:
            raise RuntimeError(f"inference failed: {STATUS.get(st, st)}")
        return p                                              # 34-byte packet

    def infer_debug(self, img_hwc: bytes, last_layer: int = 4, head_dump: bool = False) -> tuple[int, bytes]:
        flags = (last_layer & 7) | (8 if head_dump else 0)
        return self.request(0x02, bytes([flags]) + img_hwc, reply_timeout=5.0)

    def dump(self, buf_b: bool, start: int, n: int) -> list[int]:
        st, p = self.request(0x03, bytes([int(buf_b)]) + struct.pack("<HH", start, n), reply_timeout=5.0 + n * 8e-5)
        if st != 0:
            raise RuntimeError(f"dump failed: {STATUS.get(st, st)}")
        return [int.from_bytes(p[8 * i:8 * i + 8], "little") for i in range(n)]


def read_mem(path: Path, width_hex: int) -> list[int]:
    return [int(l, 16) for l in path.read_text().split() if l]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("cmd", choices=["status", "infer", "selftest", "layers"])
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args(argv)
    dev = Accel(a.port)
    vec = ROOT / "verification" / "vectors"
    if a.cmd == "status":
        print(dev.status())
    elif a.cmd == "infer":
        import numpy as np
        from PIL import Image
        img = np.asarray(Image.open(a.arg).convert("RGB").resize((128, 128)), dtype=np.uint8)
        t = time.time()
        pkt = dev.infer(img.tobytes())
        i, j, *acc = struct.unpack("<BB8i", pkt)
        print(f"best cell ({i}, {j}) acc {acc}  [{(time.time() - t) * 1e3:.1f} ms round trip]")
    elif a.cmd == "selftest":
        names = (vec / "list.txt").read_text().split()
        bad = 0
        for n in names:
            img = bytes(read_mem(vec / n / "img_hwc.mem", 2))
            pkt = dev.infer(img)
            ok = pkt == bytes(read_mem(vec / n / "exp_packet.mem", 2))
            bad += not ok
            print(f"{n:24s} {'OK' if ok else 'MISMATCH'}  {pkt.hex(' ')}")
        print(f"{len(names) - bad}/{len(names)} packets bit-exact; last inference {dev.status()['last_cycles']} cycles")
        return bad
    elif a.cmd == "layers":
        n = a.arg or "v00_test0"
        img = bytes(read_mem(vec / n / "img_hwc.mem", 2))
        checks = [(0, True, "exp_l1_B.mem", 4096), (1, False, "exp_l2_A.mem", 2048),
                  (2, True, "exp_l3_B.mem", 1024), (3, False, "exp_l4_A.mem", 1024)]
        bad = 0
        for last, in_b, f, words in checks:
            st, _ = dev.infer_debug(img, last_layer=last)
            got = dev.dump(in_b, 0, words)
            exp = read_mem(vec / n / f, 16)
            mism = sum(g != e for g, e in zip(got, exp))
            bad += mism
            print(f"layer {last + 1}: {words - mism}/{words} words match")
        st, pkt = dev.infer_debug(img, last_layer=4, head_dump=True)
        got = dev.dump(True, 0, 1024)
        mism = sum(g != e for g, e in zip(got, read_mem(vec / n / "exp_head_B.mem", 16)))
        print(f"head INT32 tensor: {1024 - mism}/1024 words match; packet {'OK' if pkt == bytes(read_mem(vec / n / 'exp_packet.mem', 2)) else 'MISMATCH'}")
        return bad + mism
    return 0


if __name__ == "__main__":
    sys.exit(main())
