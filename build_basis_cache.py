#!/usr/bin/env python3
"""Concept features of one trained bottleneck for the concept basis (stage 2).

    python build_basis_cache.py --config configs/skin/basis.yaml --seed 42

Writes to the config's cache_dir (per bottleneck seed):
    val.pt, test.pt                 eval transform
    train_view0.pt                  training images, eval transform
    train_view1.pt .. train_viewV   training images, training transform (augmented views, seeded)
    train_edit_<family>.pt          recorded colour / tone / zoom edits of the training images, with 'theta'
Each file holds tokens [n, 144, 128], presence [n, 144], presence_all [n, 144, G], colour [n, 144, 6],
logit_sum [n, C] (not for edits) and targets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ddxbasis.backbone import load_dinov3
from ddxbasis.basis_data import encode_edits, encode_split, training_subset
from ddxbasis.config import fill, load_bottleneck, load_config
from ddxbasis.data import DATASETS, H5Dataset


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--config", required=True)
    pa.add_argument("--seed", type=int, required=True, help="seed of the bottleneck to encode")
    pa.add_argument("--data-root")
    pa.add_argument("--encoder-weights")
    pa.add_argument("--encoder-repo")
    pa.add_argument("--bottleneck", help="bottleneck checkpoint (default: config)")
    pa.add_argument("--cache-dir", help="output directory (default: config)")
    pa.add_argument("--device", default="cuda")
    a = pa.parse_args()
    cfg = load_config(a.config, seed=a.seed, data_root=a.data_root, encoder_weights=a.encoder_weights,
                      encoder_repo=a.encoder_repo, bottleneck=a.bottleneck, cache_dir=a.cache_dir)
    dev = torch.device(a.device)
    name, cc = cfg["dataset"], cfg["cache"]
    spec = DATASETS[name]
    out = Path(fill(cfg["cache_dir"], cfg))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    model, _ = load_bottleneck(fill(cfg["bottleneck"], cfg), dev)
    encoder = load_dinov3(cfg["encoder_weights"], cfg.get("encoder_repo")).to(dev)
    ms, bs = (spec.mean, spec.std), cc["batch_size"]
    root = cfg["data_root"]

    for split in ("val", "test"):
        torch.save(encode_split(model, encoder, H5Dataset(name, root, split), *ms, dev, bs), out / f"{split}.pt")
        print(f"{split} done", flush=True)
    subset = lambda train: training_subset(H5Dataset(name, root, "train", train=train),
                                           cc["train_per_class"], cc["train_random"])
    for v in range(cc["augmented_views"] + 1):
        torch.save(encode_split(model, encoder, subset(v > 0), *ms, dev, bs, seed=v), out / f"train_view{v}.pt")
        print(f"train view {v} done", flush=True)
    for fam in cfg["basis"]["anchored_edits"]:
        torch.save(encode_edits(model, encoder, subset(False), fam, *ms, dev, bs), out / f"train_edit_{fam}.pt")
        print(f"train edit {fam} done", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
