"""Check reference test vectors (NumPy only).

    python verify_vectors.py                     # re-run the reference on every vector's input.mem
                                                 # and compare every stored intermediate tensor
    python verify_vectors.py --dut my_rtl_dumps  # compare YOUR dumps instead: for each vector folder
                                                 # name, put any of conv1_out.mem ... head_acc.mem,
                                                 # packet.bin in my_rtl_dumps/<vector>/ (same format)

Exit code 0 only if everything compared is bit-identical. On a mismatch it prints the first
differing element (layer, y, x, channel, expected, got).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works from any folder, also with python -I
from reference_int8 import HERE, Int8Model, read_mem

TENSORS = [  # name, bits, signed
    ("conv1_acc", 32, True), ("conv1_out", 8, False), ("conv2_acc", 32, True), ("conv2_out", 8, False),
    ("conv3_acc", 32, True), ("conv3_out", 8, False), ("conv4_acc", 32, True), ("conv4_out", 8, False),
    ("head_acc", 32, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dut", default=None, help="folder with your dumps, one sub-folder per vector")
    a = ap.parse_args()
    m = Int8Model()
    shapes = json.loads((HERE / "vectors" / "index.json").read_text())["tensor_shapes"]
    vecs = sorted(p for p in (HERE / "vectors").iterdir() if p.is_dir())
    bad = 0
    compared = 0
    for v in vecs:
        img = read_mem(v / "input.mem", 8, False, tuple(shapes["input"])).astype(np.uint8)
        ref = m.run(img)
        src = Path(a.dut) / v.name if a.dut else v
        for name, bits, signed in TENSORS:
            f = src / f"{name}.mem"
            if not f.exists():
                continue
            got = read_mem(f, bits, signed, tuple(shapes[name]))
            exp = ref[name]
            compared += 1
            if not np.array_equal(got, exp):
                idx = np.argwhere(got != exp)[0]
                print(f"MISMATCH {v.name}/{name} at (y, x, c) = {tuple(int(t) for t in idx)}: expected {int(exp[tuple(idx)])}, got {int(got[tuple(idx)])} "
                      f"({int((got != exp).sum())} of {exp.size} elements differ)")
                bad += 1
        pk = src / "packet.bin"
        if pk.exists():
            compared += 1
            if pk.read_bytes() != ref["packet"]:
                print(f"MISMATCH {v.name}/packet.bin: expected {ref['packet'].hex(' ')}, got {pk.read_bytes().hex(' ')}")
                bad += 1
    print(f"{len(vecs)} vectors, {compared} tensors/packets compared, {bad} mismatches")
    sys.exit(1 if bad or compared == 0 else 0)


if __name__ == "__main__":
    main()
