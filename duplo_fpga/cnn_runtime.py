"""Laptop-side perception: camera image -> CNN -> decoded brick pose in world coordinates.

The only input is the rendered top-camera image (what the real USB camera would deliver).
Calibration (camera + crop) comes from data/<ws>/calibration.json, not from the simulator.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from common import CONFIGS
from data import calib
from eval_cnn import CONF_T, load_model
from model import decode, to_world


class CNNPerceiver:
    def __init__(self, config: str, precision: str = "fp32", refine: bool = False, device: str = "cpu", threads: int = 4):
        torch.set_num_threads(threads)
        ws, _ = CONFIGS[config]
        self.cam, crops = calib(ws)
        self.crop = crops[config]
        self.refine = refine
        self.precision = precision
        self.dev = torch.device(device)
        if precision == "int8":
            from quantize import load_qmodel
            self.forward = load_qmodel(config).forward_float_out
        else:
            self.forward = load_model(config, self.dev)

    @torch.no_grad()
    def infer(self, rgb: np.ndarray) -> tuple[dict | None, dict]:
        t0 = time.perf_counter()
        x = self.crop.apply(rgb)                                    # fixed crop + resize (laptop side)
        t1 = time.perf_counter()
        xt = torch.from_numpy(x).to(self.dev).permute(2, 0, 1)[None].float() / 255
        out = self.forward(xt).float()
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        dec = decode(out.cpu(), refine=self.refine)
        w = to_world(dec, self.cam, self.crop)
        t3 = time.perf_counter()
        info = dict(conf=float(dec["conf"][0]), preprocess_ms=1000 * (t1 - t0), cnn_ms=1000 * (t2 - t1), decode_ms=1000 * (t3 - t2),
                    u=float(dec["u"][0]), v=float(dec["v"][0]), w=float(dec["w"][0]), h=float(dec["h"][0]), phi=float(dec["phi"][0]),
                    nu=float(w["nu"][0]), nv=float(w["nv"][0]), input_img=x)
        if dec["conf"][0] < CONF_T:
            return None, info
        return dict(present=True, x=float(w["x"][0]), y=float(w["y"][0]), yaw=float(w["yaw"][0])), info

    def perceive(self, env):
        """episode.run_episode interface: renders the camera, nothing else from the simulator."""
        t0 = time.perf_counter()
        rgb = env.render_rgb()
        render_ms = 1000 * (time.perf_counter() - t0)
        est, info = self.infer(rgb)
        info["render_ms"] = render_ms
        return est, info
