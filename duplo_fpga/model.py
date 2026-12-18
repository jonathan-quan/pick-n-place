"""FPGA-friendly detector for one Duplo brick: architecture, output encoding, loss, decoding.

Architecture (input N x N x 3, N = 128 / 160 / 192; output grid G = N / 8):

    conv1 3x3 s2  3 -> 8   + BN + ReLU     N/2 x N/2 x 8
    conv2 3x3 s2  8 -> 16  + BN + ReLU     N/4 x N/4 x 16
    conv3 3x3 s2 16 -> 32  + BN + ReLU     N/8 x N/8 x 32
    conv4 3x3 s1 32 -> 32  + BN + ReLU     N/8 x N/8 x 32
    head  1x1 s1 32 -> 8   (+ bias)         N/8 x N/8 x 8

Same padding (pad 1 for 3x3). No pooling, no FC layer, no attention, ReLU only. BN is folded into
the conv weights/biases for deployment. The input is the RGB image scaled by 1/255 (no mean
subtraction), so on hardware the input is just the uint8 pixels.

Output encoding, per grid cell (i, j) covering input pixels [8j, 8j+8) x [8i, 8i+8):
    ch0  objectness logit     sigmoid -> confidence that the brick centre is in/near this cell
    ch1  dx                   brick centre u = (j + dx) * 8   (sub-cell offset, linear output)
    ch2  dy                   brick centre v = (i + dy) * 8
    ch3  log(w / 8)           visible bounding-box width  (input pixels) = 8 * exp(ch3)
    ch4  log(h / 8)           visible bounding-box height
    ch5  cos(4 phi)           phi = image-plane angle of a brick side; the 2x2 brick looks the same
    ch6  sin(4 phi)               every 90 deg, so 4*phi is unambiguous: phi = atan2(ch6, ch5) / 4
    ch7  reserved             weights and bias fixed at 0 (keeps the head a multiple of 8 channels)

dx/dy are trained on the centre cell AND its 8 neighbours (targets relative to each cell, so they
range about -1..2); whichever cell wins the argmax gives a valid sub-cell position.

Decoding: argmax of ch0 over the grid; confidence = sigmoid(max). Optional 3x3 refinement:
average the 9 neighbours' centre predictions weighted by their confidence.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 8
CH = (8, 16, 32, 32)
OUT_CH = 8
C_OBJ, C_DX, C_DY, C_LW, C_LH, C_COS, C_SIN, C_RES = range(8)


class DuploNet(nn.Module):
    def __init__(self):
        super().__init__()
        c1, c2, c3, c4 = CH
        self.conv1, self.bn1 = nn.Conv2d(3, c1, 3, 2, 1, bias=False), nn.BatchNorm2d(c1)
        self.conv2, self.bn2 = nn.Conv2d(c1, c2, 3, 2, 1, bias=False), nn.BatchNorm2d(c2)
        self.conv3, self.bn3 = nn.Conv2d(c2, c3, 3, 2, 1, bias=False), nn.BatchNorm2d(c3)
        self.conv4, self.bn4 = nn.Conv2d(c3, c4, 3, 1, 1, bias=False), nn.BatchNorm2d(c4)
        self.head = nn.Conv2d(c4, OUT_CH, 1, 1, 0, bias=True)
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[C_OBJ] = -math.log((1 - 0.01) / 0.01)    # prior: 1 % of cells hold the brick
            self.head.bias[C_DX] = 0.5
            self.head.bias[C_DY] = 0.5
            self.head.weight[C_RES].zero_()
        mask = torch.ones(OUT_CH, 1, 1, 1)
        mask[C_RES] = 0
        bmask = torch.ones(OUT_CH)
        bmask[C_RES] = 0
        self.head.weight.register_hook(lambda g: g * mask.to(g.device))
        self.head.bias.register_hook(lambda g: g * bmask.to(g.device))

    def features(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return F.relu(self.bn4(self.conv4(x)))

    def forward(self, x):          # x: float N x 3 x H x W in [0, 1]
        return self.head(self.features(x))


def count_params(model: nn.Module) -> dict:
    conv_w = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Conv2d))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bn_affine = sum(m.weight.numel() + m.bias.numel() for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    bn_buffers = sum(m.running_mean.numel() + m.running_var.numel() for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    deployed_bias = sum(CH) + OUT_CH            # BN folded -> one bias per output channel
    return dict(conv_weights=conv_w, trainable_params=trainable, bn_affine=bn_affine, bn_running_stats=bn_buffers,
                head_bias=OUT_CH, deployed_weights=conv_w, deployed_biases=deployed_bias,
                deployed_params_total=conv_w + deployed_bias)


# --------------------------------------------------------------------------- targets + loss
def build_targets(cu, cv, bw, bh, phi, G: int, sigma: float = 0.8):
    """cu, cv, bw, bh in input pixels; phi in rad. All (B,) tensors. Returns dict of (B, G, G)."""
    dev = cu.device
    gx, gy = cu / STRIDE, cv / STRIDE
    jj = torch.arange(G, device=dev).view(1, 1, G).float()
    ii = torch.arange(G, device=dev).view(1, G, 1).float()
    gxv, gyv = gx.view(-1, 1, 1), gy.view(-1, 1, 1)
    heat = torch.exp(-((jj + 0.5 - gxv) ** 2 + (ii + 0.5 - gyv) ** 2) / (2 * sigma**2))
    ci, cj = gy.floor().clamp(0, G - 1).long(), gx.floor().clamp(0, G - 1).long()
    b = torch.arange(len(cu), device=dev)
    heat[b, ci, cj] = 1.0
    near = ((ii - ci.view(-1, 1, 1)).abs() <= 1) & ((jj - cj.view(-1, 1, 1)).abs() <= 1)
    return dict(
        heat=heat, reg_w=heat * near.float(),
        tx=gxv - jj, ty=gyv - ii,
        lw=torch.log(bw.clamp(min=1.0) / STRIDE).view(-1, 1, 1), lh=torch.log(bh.clamp(min=1.0) / STRIDE).view(-1, 1, 1),
        c4=torch.cos(4 * phi).view(-1, 1, 1), s4=torch.sin(4 * phi).view(-1, 1, 1),
    )


def detection_loss(out, t, w_off=2.0, w_size=0.2, w_ang=0.5):
    out = out.float()
    p = torch.sigmoid(out[:, C_OBJ]).clamp(1e-4, 1 - 1e-4)
    pos = (t["heat"] == 1.0).float()
    neg = 1 - pos
    focal = -(pos * (1 - p) ** 2 * torch.log(p) + neg * (1 - t["heat"]) ** 4 * p**2 * torch.log(1 - p))
    n_pos = pos.sum().clamp(min=1)
    l_obj = focal.sum() / n_pos
    w = t["reg_w"]
    wsum = w.sum().clamp(min=1e-6)
    l_off = (w * (F.smooth_l1_loss(out[:, C_DX], t["tx"].expand_as(w), reduction="none", beta=0.05)
                  + F.smooth_l1_loss(out[:, C_DY], t["ty"].expand_as(w), reduction="none", beta=0.05))).sum() / wsum
    l_size = (w * ((out[:, C_LW] - t["lw"]).abs() + (out[:, C_LH] - t["lh"]).abs())).sum() / wsum
    l_ang = (w * ((out[:, C_COS] - t["c4"]) ** 2 + (out[:, C_SIN] - t["s4"]) ** 2)).sum() / wsum
    total = l_obj + w_off * l_off + w_size * l_size + w_ang * l_ang
    return total, dict(obj=l_obj.detach(), off=l_off.detach(), size=l_size.detach(), ang=l_ang.detach())


# --------------------------------------------------------------------------- decoding
@torch.no_grad()
def decode(out: torch.Tensor, refine: bool = False) -> dict:
    """out: (B, 8, G, G) float. Returns numpy arrays in input-pixel coordinates."""
    out = out.float()
    B, _, G, _ = out.shape
    logit = out[:, C_OBJ].reshape(B, -1)
    k = logit.argmax(1)
    ci, cj = k // G, k % G
    b = torch.arange(B, device=out.device)
    conf = torch.sigmoid(logit[b, k])
    jj = torch.arange(G, device=out.device).view(1, 1, G).float()
    ii = torch.arange(G, device=out.device).view(1, G, 1).float()
    px = jj + out[:, C_DX]                      # every cell's centre prediction, grid units
    py = ii + out[:, C_DY]
    if refine:
        p = torch.sigmoid(out[:, C_OBJ])
        win = ((ii - ci.view(-1, 1, 1)).abs() <= 1) & ((jj - cj.view(-1, 1, 1)).abs() <= 1)
        wgt = p * win.float()
        gx = (wgt * px).sum((1, 2)) / wgt.sum((1, 2))
        gy = (wgt * py).sum((1, 2)) / wgt.sum((1, 2))
    else:
        gx, gy = px[b, ci, cj], py[b, ci, cj]
    c, s = out[:, C_COS][b, ci, cj], out[:, C_SIN][b, ci, cj]
    return dict(
        conf=conf.cpu().numpy(), u=(gx * STRIDE).cpu().numpy(), v=(gy * STRIDE).cpu().numpy(),
        phi=(torch.atan2(s, c) / 4).cpu().numpy(),
        w=(STRIDE * torch.exp(out[:, C_LW][b, ci, cj])).cpu().numpy(), h=(STRIDE * torch.exp(out[:, C_LH][b, ci, cj])).cpu().numpy(),
        cell_i=ci.cpu().numpy(), cell_j=cj.cpu().numpy(),
    )


def to_world(dec: dict, cam, crop) -> dict:
    """Crop pixels -> native pixels -> world (top-face plane) for every decoded prediction."""
    uv = crop.crop_to_native(np.stack([dec["u"], dec["v"]], 1))
    xyz = cam.unproject(uv)
    yaw = np.array([cam.world_yaw(uv[i], float(dec["phi"][i])) for i in range(len(uv))])
    return dict(x=xyz[:, 0], y=xyz[:, 1], yaw=yaw, nu=uv[:, 0], nv=uv[:, 1])


def to_input(x_uint8: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1]."""
    return x_uint8.permute(0, 3, 1, 2).float().div_(255.0)
