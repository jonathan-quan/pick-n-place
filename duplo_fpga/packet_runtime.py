"""The deployed perception path, with the FPGA replaced by its bit-exact reference:

    camera frame -> laptop crop/resize -> [FPGA: INT8 CNN -> best cell -> 34-byte packet]
                 -> laptop: decode packet -> pixel-to-world -> estimate for the IK/FSM

Only the 34 packet bytes cross from the "FPGA" side to the controller, exactly as on hardware.
The FPGA side is export/full128/reference_int8.py (NumPy only, verified bit-identical to the
PyTorch integer emulation on 1,600 images).
"""
from __future__ import annotations

import json
import sys
import time

from camera import CropSpec
from common import HERE

EXPORT = HERE / "export" / "full128"


class PacketPerceiver:
    def __init__(self, export_dir=EXPORT):
        sys.path.insert(0, str(export_dir))
        import reference_int8 as R
        self.R = R
        self.fpga = R.Int8Model(export_dir)
        self.calib = json.loads((export_dir / "calibration.json").read_text())
        c = self.calib["crop"]
        self.crop = CropSpec(c["key"], c["workspace"], c["out"], c["u0"], c["v0"], c["size"])
        self.refine = False
        self.precision = "int8-packet"

    def fpga_side(self, x):
        """What the FPGA does: 128x128x3 uint8 in, 34 bytes out."""
        return self.fpga.run(x)["packet"]

    def infer(self, rgb):
        R = self.R
        t0 = time.perf_counter()
        x = self.crop.apply(rgb)                                      # laptop
        t1 = time.perf_counter()
        packet = self.fpga_side(x)                                    # "FPGA" (reference)
        t2 = time.perf_counter()
        d = R.decode_packet(packet, self.fpga.cfg)                    # laptop: only the 34 bytes
        w = R.input_px_to_world(d["u"], d["v"], d["phi"], self.calib)
        t3 = time.perf_counter()
        info = dict(conf=d["conf"], preprocess_ms=1000 * (t1 - t0), cnn_ms=1000 * (t2 - t1), decode_ms=1000 * (t3 - t2),
                    u=d["u"], v=d["v"], w=d["w"], h=d["h"], phi=d["phi"], nu=w["native_u"], nv=w["native_v"],
                    packet_hex=packet.hex(" "), cell_i=d["cell_i"], cell_j=d["cell_j"], input_img=x)
        if not d["present"]:
            return None, info
        return dict(present=True, x=w["x"], y=w["y"], yaw=w["yaw"]), info

    def perceive(self, env):
        t0 = time.perf_counter()
        rgb = env.render_rgb()
        render_ms = 1000 * (time.perf_counter() - t0)
        est, info = self.infer(rgb)
        info["render_ms"] = render_ms
        return est, info
