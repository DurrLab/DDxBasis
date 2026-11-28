"""Concept features of a trained bottleneck, the input of the concept basis.

For every image: the 144 concept tokens, their presences, the bottleneck's logit sum, and each concept's pixel
colour (attention-weighted CIELAB mean and spread over its region; the frozen encoder keeps little colour and tone).
Training images also get three augmented views and recorded colour / tone / zoom edits with their parameters
(used to anchor the descriptors).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .backbone import layer_tokens

EDIT_SEEDS = {"colour": 11, "tone": 12, "zoom": 13}


def rgb_to_lab(x: torch.Tensor, mean, std) -> torch.Tensor:
    """normalised batch [B, 3, H, W] -> CIELAB [B, 3, H, W] (sRGB, D65)."""
    mu, sd = torch.tensor(mean, device=x.device)[:, None, None], torch.tensor(std, device=x.device)[:, None, None]
    rgb = (x * sd + mu).clamp(0, 1)
    rgb = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    Mx = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], device=x.device)
    xyz = torch.einsum("ij,bjhw->bihw", Mx, rgb) / torch.tensor([0.95047, 1.0, 1.08883], device=x.device)[:, None, None]
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def concept_colour(x: torch.Tensor, enc, mean, std) -> torch.Tensor:
    """Attention-weighted Lab mean and spread of every concept's region -> [B, U, 6]."""
    lab = rgb_to_lab(x, mean, std)
    g = int(round(enc[0][1].size(1) ** 0.5))
    m1 = F.adaptive_avg_pool2d(lab, g).flatten(2).transpose(1, 2)                 # [B, N, 3]
    m2 = F.adaptive_avg_pool2d(lab ** 2, g).flatten(2).transpose(1, 2)
    out = []
    for _, a in enc:
        w = a.float() / a.float().sum(1, keepdim=True).clamp_min(1e-8)
        mu = torch.einsum("bnm,bnc->bmc", w, m1)
        var = torch.einsum("bnm,bnc->bmc", w, m2) - mu ** 2
        out.append(torch.cat([mu, var.clamp_min(0).sqrt()], -1))
    return torch.cat(out, 1)


@torch.no_grad()
def concept_features(model, encoder, x: torch.Tensor, mean, std, logits: bool = True) -> Dict[str, torch.Tensor]:
    """Normalised images [B, 3, 224, 224] -> tokens [B, U, 128], presence [B, U] (max over G),
    presence_all [B, U, G], colour [B, U, 6] (all fp16, on the CPU) and logit_sum [B, C] (fp32)."""
    with torch.autocast(x.device.type, torch.bfloat16):
        enc, lg, _ = model(layer_tokens(encoder, x))
    g = torch.stack([g_.float() for g_ in model.gates], 1)                         # [B, L, M, G]
    out = {"tokens": torch.stack([t.float() for t, _ in enc], 1).flatten(1, 2).half().cpu(),
           "presence": g.amax(-1).flatten(1).half().cpu(),
           "presence_all": g.flatten(1, 2).half().cpu(),
           "colour": concept_colour(x, enc, mean, std).half().cpu()}
    if logits:
        out["logit_sum"] = torch.stack([l_.float() for l_ in lg], 1).sum(1).cpu()
    return out


def training_subset(dataset, per_class: int = 0, random_size: int = 0):
    """Optional fixed subset of the training images (large datasets): at most ``per_class`` images per class, or
    ``random_size`` random images. Seeded, so every bottleneck seed sees the same images."""
    if random_size:
        keep = np.sort(np.random.RandomState(0).permutation(len(dataset))[:random_size])
    elif per_class:
        y = np.asarray(dataset.labels)
        r = np.random.RandomState(0)
        keep = np.sort(np.concatenate([r.permutation(np.where(y == k)[0])[:per_class] for k in np.unique(y)]))
    else:
        return dataset
    return Subset(dataset, keep.tolist())


@torch.no_grad()
def encode_split(model, encoder, dataset, mean, std, device, batch_size: int = 256, seed: int = 0):
    """Concept features of a whole split, in dataset order. ``seed`` seeds the augmentations of a training view."""
    torch.manual_seed(seed)
    parts, ys = [], []
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=8,
                        worker_init_fn=lambda w: torch.manual_seed(seed * 100 + w))
    for x, y in loader:
        parts.append(concept_features(model, encoder, x.to(device), mean, std))
        ys.append(torch.as_tensor(y))
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    out["targets"] = torch.cat(ys)
    return out


def recorded_edit(x: torch.Tensor, family: str, gen: torch.Generator, mean, std):
    """Normalised batch -> edited normalised batch and its parameters theta [B, k], random magnitude per image:
        colour  per-channel gains, log-uniform within +-12%                      theta [B, 3]
        tone    brightness x [0.86, 1.16] and contrast c in [0.6, 1]            theta [B, 2]
        zoom    zoom s in [0.75, 1.33] about the centre (replicate padding)     theta [B, 1]"""
    dev = x.device
    mu, sd = torch.tensor(mean, device=dev)[:, None, None], torch.tensor(std, device=dev)[:, None, None]
    im = (x * sd + mu).clamp(0, 1)
    B = len(im)
    if family == "colour":
        th = (torch.rand(B, 3, generator=gen, device=dev) * 2 - 1) * 0.12
        out = im * th.exp()[:, :, None, None]
    elif family == "tone":
        th = torch.stack([(torch.rand(B, generator=gen, device=dev) * 2 - 1) * 0.15,
                          -torch.rand(B, generator=gen, device=dev) * 0.51], 1)
        c = th[:, 1].exp()[:, None, None, None]
        out = (c * im + (1 - c) * im.mean((1, 2, 3), keepdim=True)) * th[:, 0].exp()[:, None, None, None]
    elif family == "zoom":
        th = (torch.rand(B, 1, generator=gen, device=dev) * 2 - 1) * 0.29
        H = im.size(-1)
        out = []
        for i in range(B):
            s = float(th[i, 0].exp())
            if s >= 1:
                c_ = int(round(H / s))
                o = (H - c_) // 2
                out.append(F.interpolate(im[i:i + 1, :, o:o + c_, o:o + c_], size=(H, H), mode="bilinear", align_corners=False))
            else:
                c_ = int(round(H * s))
                o = (H - c_) // 2
                small = F.interpolate(im[i:i + 1], size=(c_, c_), mode="bilinear", align_corners=False)
                out.append(F.pad(small, (o, H - c_ - o, o, H - c_ - o), mode="replicate"))
        out = torch.cat(out)
    else:
        raise ValueError(family)
    return (out.clamp(0, 1) - mu) / sd, th


@torch.no_grad()
def encode_edits(model, encoder, dataset, family: str, mean, std, device, batch_size: int = 256):
    """Concept features of edited training images (eval transform) and the edit parameters 'theta'."""
    gen = torch.Generator(device=device).manual_seed(EDIT_SEEDS[family])
    parts, th = [], []
    for x, _ in DataLoader(dataset, batch_size=batch_size, num_workers=8):
        xe, t = recorded_edit(x.to(device), family, gen, mean, std)
        parts.append(concept_features(model, encoder, xe, mean, std, logits=False))
        th.append(t.float().cpu())
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    out["theta"] = torch.cat(th)
    return out
