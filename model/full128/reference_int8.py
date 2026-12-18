"""Bit-exact INT8 reference for the duplo_fpga full128 brick detector (NumPy only, no PyTorch).

It reads the exported integer parameters in this folder and computes every layer exactly as the
hardware must (see SPEC.md for the full description):

    acc  = sum(x_uint8 * w_int8) + b_int32                        (exact integer, fits in 25 bits)
    conv1..conv4:  y = clamp((acc * M0 + 2^(shift-1)) >> shift, 0, 255)   (>> = arithmetic shift)
    head:          output = acc (INT32, no requantisation)
    best cell    = first maximum of head channel 0 in raster order (row i, then column j)
    packet       = 34 bytes: i (u8), j (u8), head_acc[i, j, 0..7] (8 x int32, little-endian)

Tensor layout everywhere: HWC (row y, then column x, then channel), C order.
Weights: [cout][ky][kx][cin]. Zero padding (pad = 1 for 3x3 layers; zero point is 0, so the
padding value is exactly 0).

    python reference_int8.py path/to/image.png        # runs one image, prints the packet + decode
    python reference_int8.py vectors/v00_test0/input.mem
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKET_FMT = "<BB8i"          # little-endian: uint8 i, uint8 j, 8 x int32
PACKET_BYTES = struct.calcsize(PACKET_FMT)
assert PACKET_BYTES == 34


# --------------------------------------------------------------------------- .mem files
def write_mem(path: Path, arr: np.ndarray, bits: int) -> None:
    """One value per line, C order, two's complement, bits/4 hex digits (for $readmemh)."""
    a = np.asarray(arr).astype(np.int64).ravel()
    mask = (1 << bits) - 1
    digits = bits // 4
    path.write_text("\n".join(f"{int(v) & mask:0{digits}x}" for v in a) + "\n")


def read_mem(path: Path, bits: int, signed: bool, shape=None) -> np.ndarray:
    v = np.array([int(t, 16) for t in Path(path).read_text().split()], dtype=np.int64)
    if signed:
        v = np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)
    return v.reshape(shape) if shape is not None else v


# --------------------------------------------------------------------------- model
class Int8Model:
    def __init__(self, root: Path = HERE):
        self.root = Path(root)
        self.cfg = json.loads((self.root / "model_config.json").read_text())
        self.layers = []
        for L in self.cfg["layers"]:
            f = L["files"]
            d = dict(L)
            d["w"] = np.load(self.root / f["weights_npy"]).astype(np.int64)        # [cout][ky][kx][cin]
            d["b"] = np.load(self.root / f["bias_npy"]).astype(np.int64)
            d["M0"] = np.load(self.root / f["M0_npy"]).astype(np.int64) if L["requant"] else None
            d["sh"] = np.load(self.root / f["shift_npy"]).astype(np.int64) if L["requant"] else None
            self.layers.append(d)

    @staticmethod
    def conv_acc(x: np.ndarray, L: dict) -> np.ndarray:
        """x: (H, W, Cin) integers -> (Ho, Wo, Cout) int64 accumulators, bias included."""
        k, s, p = L["kernel"], L["stride"], L["pad"]
        H, W, C = x.shape
        Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
        xp = np.zeros((H + 2 * p, W + 2 * p, C), dtype=np.int64)
        xp[p:p + H, p:p + W] = x
        cols = np.empty((Ho, Wo, k, k, C), dtype=np.int64)
        for ky in range(k):
            for kx in range(k):
                cols[:, :, ky, kx, :] = xp[ky:ky + s * (Ho - 1) + 1:s, kx:kx + s * (Wo - 1) + 1:s, :]
        w = L["w"].reshape(L["w"].shape[0], -1)                    # (Cout, k*k*Cin), same [ky][kx][cin] order
        acc = cols.reshape(Ho * Wo, -1) @ w.T + L["b"]
        return acc.reshape(Ho, Wo, -1)

    @staticmethod
    def requant(acc: np.ndarray, M0: np.ndarray, sh: np.ndarray) -> np.ndarray:
        """Per output channel c: clamp((acc*M0[c] + 2^(sh[c]-1)) >> sh[c], 0, 255). ReLU = clamp at 0."""
        y = (acc * M0 + (np.int64(1) << (sh - 1))) >> sh            # NumPy >> on int64 is arithmetic
        return np.clip(y, 0, 255)

    def run(self, img: np.ndarray) -> dict:
        """img: (128, 128, 3) uint8 RGB, HWC. Returns every intermediate tensor (int64 arrays)."""
        assert img.shape == tuple(self.cfg["input"]["shape"]), img.shape
        x = img.astype(np.int64)
        out = {"input": x}
        for L in self.layers:
            acc = self.conv_acc(x, L)
            out[f"{L['name']}_acc"] = acc
            if L["requant"]:
                x = self.requant(acc, L["M0"], L["sh"])
                out[f"{L['name']}_out"] = x
        head = out["head_acc"]
        i, j = best_cell(head)
        out["best_cell"] = (i, j)
        out["packet"] = make_packet(head, i, j)
        return out


def best_cell(head_acc: np.ndarray) -> tuple[int, int]:
    """First maximum of channel 0 in raster order (row-major), as np.argmax defines it."""
    G = head_acc.shape[1]
    k = int(np.argmax(head_acc[:, :, 0].reshape(-1)))
    return k // G, k % G


def make_packet(head_acc: np.ndarray, i: int, j: int) -> bytes:
    vals = [int(v) for v in head_acc[i, j, :]]
    for v in vals:
        assert -(2**31) <= v < 2**31
    return struct.pack(PACKET_FMT, i, j, *vals)


def unpack_packet(b: bytes) -> tuple[int, int, list[int]]:
    assert len(b) == PACKET_BYTES
    i, j, *v = struct.unpack(PACKET_FMT, b)
    return i, j, v


# --------------------------------------------------------------------------- laptop-side decode
def decode_packet(b: bytes, cfg: dict) -> dict:
    """34-byte packet -> brick estimate in CNN-input pixels (128 x 128, continuous coordinates)."""
    i, j, acc = unpack_packet(b)
    s = cfg["head_dequant"]["acc_scale"]                         # per channel, float64
    stride = cfg["output"]["stride"]
    f = [acc[c] * s[c] for c in range(8)]                         # dequantised head values
    return dict(
        cell_i=i, cell_j=j,
        present=acc[0] >= 0,                                      # sigmoid(logit) >= 0.5  <=>  logit >= 0
        conf=1.0 / (1.0 + math.exp(-f[0])),
        u=stride * (j + f[1]), v=stride * (i + f[2]),             # brick top-face centre, input px
        w=stride * math.exp(f[3]), h=stride * math.exp(f[4]),     # visible box size, input px
        phi=math.atan2(f[6], f[5]) / 4.0,                         # image angle of a brick side (90-deg symmetric)
    )


def input_px_to_world(u: float, v: float, phi: float, calib: dict) -> dict:
    """CNN-input px -> native camera px -> ray / table-top-plane intersection (z = brick top)."""
    cr, cam = calib["crop"], calib["camera"]
    sc = cr["out"] / cr["size"]
    R, pos = np.array(cam["R_world_from_cam"]), np.array(cam["pos"])
    f, cx, cy, zp = cam["fx"], cam["cx"], cam["cy"], calib["label_plane_z"]

    def unproject(nu, nv):
        d = R @ np.array([(nu - cx) / f, -(nv - cy) / f, -1.0])
        t = (zp - pos[2]) / d[2]
        return pos + t * d

    nu, nv = u / sc + cr["u0"], v / sc + cr["v0"]
    p0 = unproject(nu, nv)
    p1 = unproject(nu + 5 * math.cos(phi), nv + 5 * math.sin(phi))
    return dict(native_u=nu, native_v=nv, x=float(p0[0]), y=float(p0[1]), yaw=math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def load_image(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p).astype(np.uint8)
    if p.suffix == ".mem":
        return read_mem(p, 8, False, (128, 128, 3)).astype(np.uint8)
    from PIL import Image  # only needed for PNG input
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


if __name__ == "__main__":
    m = Int8Model()
    img = load_image(sys.argv[1])
    r = m.run(img)
    d = decode_packet(r["packet"], m.cfg)
    calib = json.loads((HERE / "calibration.json").read_text())
    w = input_px_to_world(d["u"], d["v"], d["phi"], calib)
    print("packet (hex):", r["packet"].hex(" "))
    print("best cell:", r["best_cell"], " present:", d["present"], f" conf {d['conf']:.4f}")
    print(f"centre (input px): u {d['u']:.3f} v {d['v']:.3f}   angle {math.degrees(d['phi']):.2f} deg")
    print(f"world: x {w['x'] * 1000:.2f} mm  y {w['y'] * 1000:.2f} mm  yaw {math.degrees(w['yaw']):.2f} deg")
