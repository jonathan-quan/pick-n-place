"""Train the detector for one input configuration (identical settings for every configuration).

    python train.py --config full128 --bench    # short benchmark: data, GPU, loss falls, throughput, ETA
    python train.py --config full128            # full run

AdamW, lr 1e-3 cosine-decayed to 1e-5, weight decay 1e-4, batch 64, max 50 epochs, early stopping
(patience 10) on the validation MEAN LOCALISATION ERROR IN MM (not on the loss), bf16 autocast,
seed 0. The whole training split lives on the GPU as uint8; light photometric augmentation only
(no geometric augmentation: the camera is fixed). Writes outputs/train/<config>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time

import numpy as np
import torch

from common import CONFIGS, OUT_DIR
from data import calib, load
from model import STRIDE, DuploNet, build_targets, count_params, decode, detection_loss, to_input, to_world


class _Nvml:
    """Minimal NVML via ctypes (no pynvml in the venv). Used instead of launching nvidia-smi
    during training as a precaution; the slow first benchmark epoch turned out to be CUDA warm-up."""

    def __init__(self):
        import ctypes
        self.ct = ctypes
        self.lib = ctypes.WinDLL("nvml.dll") if hasattr(ctypes, "WinDLL") else ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2() == 0
        self.h = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h)) == 0

        class Util(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        class Mem(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        self.Util, self.Mem = Util, Mem

    def read(self):
        u, m = self.Util(), self.Mem()
        self.lib.nvmlDeviceGetUtilizationRates(self.h, self.ct.byref(u))
        self.lib.nvmlDeviceGetMemoryInfo(self.h, self.ct.byref(m))
        return float(u.gpu), m.used / 2**20


class GpuMonitor(threading.Thread):
    """Samples whole-GPU utilisation and memory (all processes) through NVML."""

    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop_flag = period, [], False
        try:
            self.nvml = _Nvml()
        except Exception:
            self.nvml = None

    def run(self):
        while not self.stop_flag and self.nvml is not None:
            try:
                util, mem = self.nvml.read()
                self.samples.append((time.perf_counter(), util, mem))
            except Exception:
                pass
            time.sleep(self.period)

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return float("nan"), float("nan")
        return float(np.mean([x[1] for x in s])), float(np.max([x[2] for x in s]))


def augment(x: torch.Tensor) -> torch.Tensor:
    B, dev = x.shape[0], x.device
    valid = (x.sum(1, keepdim=True) > 0).float()           # keep the zero padding exactly zero
    mean = x.mean((1, 2, 3), keepdim=True)
    contrast = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.2 - 0.1)
    bright = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.2 - 0.1)
    gain = 1 + (torch.rand(B, 3, 1, 1, device=dev) * 0.06 - 0.03)
    x = ((x - mean) * contrast + mean) * bright * gain + torch.randn_like(x) * (2 / 255)
    return x.clamp(0, 1) * valid


def label_tensors(df, dev):
    f = lambda c: torch.tensor(df[c].to_numpy(np.float32), device=dev)  # noqa: E731
    return dict(cu=f("cu"), cv=f("cv"), bw=f("bw"), bh=f("bh"), phi=f("phi90"))


@torch.no_grad()
def evaluate(model, X, lab, df, cam, crop, G, refine=False, bs=500):
    model.eval()
    outs, loss_sum = [], 0.0
    for k in range(0, len(X), bs):
        x = to_input(X[k:k + bs])
        out = model(x).float()
        sl = slice(k, k + bs)
        t = build_targets(lab["cu"][sl], lab["cv"][sl], lab["bw"][sl], lab["bh"][sl], lab["phi"][sl], G)
        loss_sum += detection_loss(out, t)[0].item() * len(x)
        outs.append(out)
    out = torch.cat(outs)
    dec = decode(out, refine=refine)
    w = to_world(dec, cam, crop)
    err = 1000 * np.hypot(w["x"] - df["x"].to_numpy(), w["y"] - df["y"].to_numpy())
    return dict(loss=loss_sum / len(X), mean_mm=float(err.mean()), median_mm=float(np.median(err)),
                p95_mm=float(np.percentile(err, 95)), max_mm=float(err.max())), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--monitor-period", type=float, default=2.0, help="GPU sampling period (s); 0 = off")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = torch.device("cuda")
    ws, N = CONFIGS[a.config]
    G = N // STRIDE
    cam, crops = calib(ws)
    crop = crops[a.config]
    out_dir = OUT_DIR / "train" / (a.config + a.tag + ("_bench" if a.bench else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    Xtr_np, dtr = load(a.config, "train")
    Xva_np, dva = load(a.config, "val")
    Xtr = torch.from_numpy(Xtr_np).to(dev)
    Xva = torch.from_numpy(Xva_np).to(dev)
    ltr, lva = label_tensors(dtr, dev), label_tensors(dva, dev)
    t_load = time.perf_counter() - t_load

    model = DuploNet().to(dev)
    params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(Xtr) // a.batch
    n_epochs = 2 if a.bench else a.epochs        # bench: epoch 1 includes one-off CUDA warm-up
    total_steps = steps_per_epoch * n_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=a.lr * 0.01)
    amp = not a.no_amp
    mon = GpuMonitor(period=a.monitor_period)
    if a.monitor_period > 0:
        mon.start()
    torch.cuda.reset_peak_memory_stats()

    log, best, best_ep, bad = [], float("inf"), -1, 0
    t_train0 = time.perf_counter()
    for ep in range(n_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        acc = {k: torch.zeros((), device=dev) for k in ("loss", "obj", "off", "size", "ang")}
        if ep == 0:
            first_losses = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(steps_per_epoch):
            idx = perm[k * a.batch:(k + 1) * a.batch]
            x = augment(to_input(Xtr[idx]))
            t = build_targets(ltr["cu"][idx], ltr["cv"][idx], ltr["bw"][idx], ltr["bh"][idx], ltr["phi"][idx], G)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model(x)
            loss, parts = detection_loss(out, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            acc["loss"] += loss.detach()
            for kk, v in parts.items():
                acc[kk] += v
            if a.bench and ep == 0 and k < 10:
                first_losses.append(loss.item())
        torch.cuda.synchronize()
        t_ep = time.perf_counter() - t0
        lr_now = sched.get_last_lr()[0]
        val, _ = evaluate(model, Xva, lva, dva, cam, crop, G)
        util, mem = mon.window(t0, t0 + t_ep)
        row = dict(epoch=ep + 1, lr=lr_now, epoch_s=t_ep, step_ms=1000 * t_ep / steps_per_epoch,
                   samples_per_s=steps_per_epoch * a.batch / t_ep, gpu_util_pct=util, gpu_mem_used_mib=mem,
                   **{f"train_{k}": (v / steps_per_epoch).item() for k, v in acc.items()},
                   val_loss=val["loss"], val_mean_mm=val["mean_mm"], val_median_mm=val["median_mm"], val_p95_mm=val["p95_mm"], val_max_mm=val["max_mm"])
        log.append(row)
        print(f"ep {ep + 1:2d}  loss {row['train_loss']:.4f}  val_loss {val['loss']:.4f}  val mm mean {val['mean_mm']:.3f} p95 {val['p95_mm']:.3f} max {val['max_mm']:.2f}"
              f"  {t_ep:.1f}s  {row['samples_per_s']:.0f} img/s  gpu {util:.0f}%", flush=True)
        if val["mean_mm"] < best - 1e-4:
            best, best_ep, bad = val["mean_mm"], ep + 1, 0
            torch.save(dict(model=model.state_dict(), config=a.config, epoch=ep + 1, val=val), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep + 1} (best epoch {best_ep})")
                break
    total_s = time.perf_counter() - t_train0
    mon.stop_flag = True
    torch.save(dict(model=model.state_dict(), config=a.config, epoch=len(log)), out_dir / "last.pt")

    with (out_dir / "log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    summ = dict(
        config=a.config, workspace=ws, input=N, grid=G, mm_per_input_px=crop.mm_per_px(cam), params=params,
        settings=dict(epochs_max=a.epochs, batch=a.batch, lr=a.lr, wd=a.wd, patience=a.patience, seed=a.seed, amp_bf16=amp,
                      optimizer="AdamW", schedule="cosine to 1e-5", early_stop_metric="val mean mm"),
        data_load_s=t_load, epochs_run=len(log), best_epoch=best_ep, best_val_mean_mm=best,
        total_train_s=total_s, mean_epoch_s=float(np.mean([r["epoch_s"] for r in log])),
        mean_step_ms=float(np.mean([r["step_ms"] for r in log])), mean_samples_per_s=float(np.mean([r["samples_per_s"] for r in log])),
        gpu_util_mean_pct=float(np.nanmean([r["gpu_util_pct"] for r in log])), gpu_mem_used_max_mib=float(np.nanmax([r["gpu_mem_used_mib"] for r in log])),
        torch_max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        checkpoint_bytes=(out_dir / "best.pt").stat().st_size, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
    )
    if a.bench:
        summ.update(first10_losses=first_losses, last_loss=log[-1]["train_loss"],
                    est_full_train_s_50_epochs=50 * (log[-1]["epoch_s"] + 0.5))
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("params", "settings")}, indent=1))


if __name__ == "__main__":
    main()
