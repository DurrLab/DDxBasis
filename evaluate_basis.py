#!/usr/bin/env python3
"""Evaluate a concept basis on the cached val / test features of each bottleneck seed.

    python evaluate_basis.py --config configs/skin/basis.yaml --checkpoint outputs/skin/basis.pt

Prints per seed and split the task score of the basis logits and of the bottleneck logit sum, the exactness
(max |basis logits - bottleneck logit sum|; the cached presences are fp16, so this is the fp16 rounding of the
presences, not a decomposition error), the token R^2 of the decoder and the median number of axes holding 80% of
the margin. With --save-outputs it writes per image the logits, per-axis class evidence [K, C], axis positions [K]
and content codes to an .npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ddxbasis.basis_eval import evaluate_basis, load_basis
from ddxbasis.config import fill, load_config
from ddxbasis.data import DATASETS


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--config", required=True)
    pa.add_argument("--checkpoint", required=True, help="basis checkpoint (.pt or exported folder)")
    pa.add_argument("--cache-dir", help="cache directory template with {seed} (default: config)")
    pa.add_argument("--save-outputs", help="optional .npz with the per-image outputs")
    pa.add_argument("--device", default="cuda")
    a = pa.parse_args()
    cfg = load_config(a.config, cache_dir=a.cache_dir)
    dev = torch.device(a.device)
    ml = DATASETS[cfg["dataset"]].multilabel
    G = cfg["basis"]["presences"]
    arrays = {}
    _, ck = load_basis(a.checkpoint)
    for s in ck["seeds"]:
        m, _ = load_basis(a.checkpoint, s, dev)
        d = Path(fill(cfg["cache_dir"], {**cfg, "seed": s}))
        for sp in ("val", "test"):
            c = torch.load(d / f"{sp}.pt")
            split = {"tokens": torch.cat([c["tokens"], c["colour"].to(c["tokens"].dtype)], -1),
                     "presence": c["presence_all" if G > 1 else "presence"], "logit_sum": c["logit_sum"],
                     "targets": c["targets"]}
            r = evaluate_basis(m, split, dev, ml, full=True)
            for k, v in r.pop("arrays").items():
                arrays[f"seed{s}_{sp}_{k}"] = v
            print(f"seed {s} {sp}: basis {r['score']:.2f} (bottleneck {r['bottleneck_score']:.2f})  "
                  f"exactness {r['max_abs_logit_diff']:.3f}  token R2 {r['token_r2']:.3f} "
                  f"(codes only {r['token_r2_codes']:.3f})  axes for 80% of the margin {r['axes_for_80pct_margin']:.0f}")
    if a.save_outputs:
        np.savez(a.save_outputs, **arrays)


if __name__ == "__main__":
    main()
