#!/usr/bin/env python3
"""Train the concept bottleneck (stage 1) on a frozen DINOv3 ViT-B/16.

Phase 1 trains the slot pools, decoders and linear per-layer heads. Phase 2 starts from phase 1, adds the
presences with non-negative class weights (the only class path into the slots) and keeps the linear heads as an
auxiliary readout on detached tokens.

    python train_bottleneck.py --config configs/skin/bottleneck_phase1.yaml --seed 42
    python train_bottleneck.py --config configs/skin/bottleneck_phase2.yaml --seed 42

Writes the checkpoint and the val / test per-layer logits to the config's ``out`` path.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ddxbasis import losses as LS
from ddxbasis.backbone import layer_tokens, load_dinov3
from ddxbasis.config import fill, load_config, save_bottleneck
from ddxbasis.data import DATASETS, H5Dataset
from ddxbasis.evaluation import EVAL_BATCH, format_scores, predict, scores
from ddxbasis.model import ConceptBottleneck

N_POS_MEAN = 1024       # training images (eval transform) for the per-position mean of the reconstruction target
CLASS_PARAMS = ("class_weight_raw.", "class_bias.")      # trained at the class learning rate in phase 2


def position_mean(encoder, dataset, device):
    """Per-position mean of the layer-normalised patch tokens of N_POS_MEAN training images: 12 tensors [N, D].
    The decoders reconstruct the token content around it (LN(token) - position mean)."""
    idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:N_POS_MEAN].tolist()
    acc = None
    with torch.no_grad():
        for x, _ in DataLoader(Subset(dataset, idx), batch_size=EVAL_BATCH, num_workers=8):
            with torch.autocast("cuda", torch.bfloat16):
                layers = layer_tokens(encoder, x.to(device))
            s = [F.layer_norm(p.float(), p.shape[-1:]).sum(0) for p in layers]
            acc = s if acc is None else [a + b for a, b in zip(acc, s)]
    return [a / len(idx) for a in acc]


def training_loss(model, encoder, x, y, cls_loss, pos_mean, cfg):
    """Total loss of one batch and its logged terms. The order of the additions is kept fixed (bit-exact
    retraining of the released checkpoints)."""
    w, M = cfg["loss"], model.M
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        layers = layer_tokens(encoder, x)
    with torch.autocast("cuda", torch.bfloat16):
        enc, logits, rec = model(layers, decode=True)
        L = len(enc)
        ce = sum(cls_loss(lg, y) for lg in logits) / L                      # per-layer classification, averaged
        if model.G:
            pr = cfg["presence"]
            ce = ce + sum(cls_loss(model.head_logits(t.detach(), l), y) for l, (t, _) in enumerate(enc)) / L
            for l in range(L):
                W = model.class_weights(l)
                ce = ce + pr["class_l1"] * LS.class_weight_l1(W) / L
                if pr["class_entropy"] > 0:
                    ce = ce + pr["class_entropy"] * LS.class_entropy_hinge(W) / L
                if pr["presence_rate"] > 0:
                    lo, hi = pr["presence_rate_range"]
                    ce = ce + pr["presence_rate"] * LS.presence_rate_hinge(model.gates[l], lo, hi) / L
        target = lambda p, l: F.layer_norm(p.float(), p.shape[-1:]) - pos_mean[l]
        rl = sum(F.mse_loss(r, target(p, l)) for l, ((r, _), p) in enumerate(zip(rec, layers))) / L
        dv = [LS.diversity(t, A) for t, A in enc]
        cos2, corr2 = sum(c for c, _ in dv) / L, sum(c for _, c in dv) / L
        masses = [A.float().mean(1) for _, A in enc]
        h_img = sum(LS.image_entropy(m) for m in masses) / math.log(M) / L
        h_use = sum(LS.usage_entropy(m) for m in masses) / math.log(M) / L
        loss = ce + w["reconstruction"] * rl + w["diversity"] * (cos2 + corr2)
        fl = sum(LS.entropy_floor(m, w["entropy_floor_k"]) for m in masses) / math.log(M) / L
        cv = sum(LS.mass_variance_floor(m, w["mass_variance_gamma"]) for m in masses) / L
        loss = loss + w["entropy_floor"] * fl - w["usage"] * h_use + w["mass_variance"] * cv
        fwd, inv = LS.VIEW_OPS[int(torch.randint(3, (1,)))]                  # second view: flip or rot90
        with torch.no_grad():
            layers2 = layer_tokens(encoder, fwd(x))
        enc2 = model.encode(layers2)
        cs = sum(LS.assignment_consistency(A1, A2, inv) for (_, A1), (_, A2) in zip(enc, enc2)) / L
        loss = loss + w["consistency"] * cs
    logs = {"loss": loss, "ce": ce, "rec": rl, "cos2": cos2, "corr2": corr2, "H_img": h_img, "H_use": h_use,
            "floor": fl, "cv": cv, "consist": cs}
    return loss, logs


def train(cfg, device="cuda", on_step=None):
    """Train one bottleneck from a config dict. ``on_step(step, logs)`` is called after every optimiser step
    and may return True to stop early. Returns the model and the encoder."""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = torch.device(device)
    spec, tr_cfg = DATASETS[cfg["dataset"]], cfg["train"]
    K, G = len(spec.classes), cfg["model"]["presences"]
    root = cfg["data_root"]
    train_set = H5Dataset(cfg["dataset"], root, "train", train=True)
    loader = DataLoader(train_set, batch_size=tr_cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=tr_cfg["num_workers"], persistent_workers=True,
                        generator=torch.Generator().manual_seed(cfg["seed"]))
    encoder = load_dinov3(cfg["encoder_weights"], cfg.get("encoder_repo")).to(dev)
    model = ConceptBottleneck(K, cfg["model"]["slots"], cfg["model"]["dim"], G).to(dev)
    if G:                                                      # phase 2 starts from the phase-1 bottleneck
        init = fill(cfg["init_from"], cfg)
        state = torch.load(init, map_location=dev, weights_only=False)["state"]
        res = model.load_state_dict(state, strict=False)
        new = {"presence_weight.", "presence_bias.", "class_weight_raw.", "class_bias."}
        assert not res.unexpected_keys and all(k.startswith(tuple(new)) for k in res.missing_keys), res
        print(f"initialised from {init}", flush=True)

    if spec.multilabel:
        pw = LS.positive_weight(train_set.labels).to(dev) if cfg["loss"]["positive_weight"] else None
        cls_loss = LS.classification_loss(K, True, pos_weight=pw)
    else:
        cls_loss = LS.classification_loss(K, False, class_counts=train_set.class_counts())

    if G:
        named = list(model.named_parameters())
        fast = [p for n, p in named if n.startswith(CLASS_PARAMS)]
        slow = [p for n, p in named if not n.startswith(CLASS_PARAMS)]
        opt = torch.optim.AdamW([{"params": slow}, {"params": fast, "lr": cfg["presence"]["class_lr"],
                                                     "weight_decay": 0.0}],
                                lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"])
    per_epoch = tr_cfg["steps_per_epoch"] or len(loader)
    total = tr_cfg["epochs"] * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(            # one-epoch linear warm-up, cosine decay
        opt, lambda s: min(1.0, (s + 1) / per_epoch) * 0.5 * (1 + math.cos(math.pi * s / total)))

    pos_mean = position_mean(encoder, H5Dataset(cfg["dataset"], root, "train"), dev)
    val_set = H5Dataset(cfg["dataset"], root, "val")
    step = 0
    for ep in range(1, tr_cfg["epochs"] + 1):
        model.train()
        t0, agg, n = time.time(), {}, 0
        for it, (x, y) in enumerate(loader):
            if tr_cfg["steps_per_epoch"] and it >= tr_cfg["steps_per_epoch"]:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss, logs = training_loss(model, encoder, x, y, cls_loss, pos_mean, cfg)
            if not torch.isfinite(loss):
                print(f"WARNING: non-finite loss at epoch {ep} step {it}, skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            logs["gnorm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v.detach().float() * len(y)
            n += len(y)
            if on_step is not None and on_step(step, logs):
                return model, encoder
        print(f"[{ep}/{tr_cfg['epochs']}] " + " ".join(f"{k}={float(v) / n:.3f}" for k, v in agg.items())
              + f" ({time.time() - t0:.0f}s)", flush=True)
        if tr_cfg["val_every"] and ep % tr_cfg["val_every"] == 0:
            lg, yv = predict(model, encoder, val_set, dev)
            print(f"[{ep}/{tr_cfg['epochs']}] " + format_scores("val", scores(lg, yv, spec.multilabel)), flush=True)
    return model, encoder


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--config", required=True)
    pa.add_argument("--seed", type=int)
    pa.add_argument("--data-root", help="dataset directory (default: config)")
    pa.add_argument("--encoder-weights", help="DINOv3 ViT-B/16 weights, .pth or Hugging Face dir (default: config)")
    pa.add_argument("--encoder-repo", help="local clone of facebookresearch/dinov3 (default: installed package)")
    pa.add_argument("--init-from", help="phase 2: phase-1 checkpoint (default: config)")
    pa.add_argument("--out", help="output checkpoint path (default: config)")
    pa.add_argument("--device", default="cuda")
    a = pa.parse_args()
    cfg = load_config(a.config, seed=a.seed, data_root=a.data_root, encoder_weights=a.encoder_weights,
                      encoder_repo=a.encoder_repo, init_from=a.init_from, out=a.out)
    out = fill(cfg["out"], cfg)
    model, encoder = train(cfg, a.device)
    save_bottleneck(out, model, cfg, DATASETS[cfg["dataset"]].classes)
    res = {}
    for split in ("val", "test"):
        lg, y = predict(model, encoder, H5Dataset(cfg["dataset"], cfg["data_root"], split), torch.device(a.device))
        print(format_scores(split, scores(lg, y, DATASETS[cfg["dataset"]].multilabel)), flush=True)
        res[f"logits_{split}"], res[f"targets_{split}"] = lg.half().numpy(), y.numpy()
    np.savez(out.replace(".pt", "_logits.npz"), **res)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
