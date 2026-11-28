#!/usr/bin/env python3
"""Score a concept-bottleneck checkpoint on a dataset split: per-layer scores, the logit sum of the 12 layers (the
prediction) and the mean-probability vote. Balanced accuracy for single-label datasets, macro AUROC over the 14
findings for chest.

    python evaluate.py --checkpoint checkpoints/skin_bottleneck_seed42.pt --data-root data/skin
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ddxbasis.backbone import load_dinov3
from ddxbasis.config import load_bottleneck
from ddxbasis.data import DATASETS, H5Dataset
from ddxbasis.evaluation import format_scores, predict, scores


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--checkpoint", required=True)
    pa.add_argument("--data-root", required=True)
    pa.add_argument("--split", default="test", choices=["val", "test"])
    pa.add_argument("--encoder-weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    pa.add_argument("--encoder-repo", default=None, help="local clone of facebookresearch/dinov3")
    pa.add_argument("--save-logits", default=None, help="optional .npz with the per-layer logits and targets")
    pa.add_argument("--device", default="cuda")
    a = pa.parse_args()
    dev = torch.device(a.device)
    model, ck = load_bottleneck(a.checkpoint, dev)
    name = ck["config"]["dataset"]
    encoder = load_dinov3(a.encoder_weights, a.encoder_repo).to(dev)
    logits, y = predict(model, encoder, H5Dataset(name, a.data_root, a.split), dev)
    s = scores(logits, y, DATASETS[name].multilabel)
    print(format_scores(f"{name} {a.split}", s))
    print(json.dumps({k: v for k, v in s.items()}, indent=None))
    if a.save_logits:
        np.savez(a.save_logits, logits=logits.numpy(), targets=y.numpy())


if __name__ == "__main__":
    main()
