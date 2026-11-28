#!/usr/bin/env python3
"""Export a trained bottleneck or basis checkpoint for release.

    # bottleneck: full (.pt), inference only (no decoders / auxiliary heads), or a Hugging Face style folder
    python export_checkpoint.py --input outputs/skin/bottleneck_seed42.pt --output checkpoints/skin_bottleneck_seed42.pt
    python export_checkpoint.py --input outputs/skin/bottleneck_seed42.pt --output checkpoints/skin_bottleneck_seed42_inference.pt --inference-only
    python export_checkpoint.py --input outputs/skin/bottleneck_seed42.pt --output checkpoints/skin_bottleneck_seed42 --folder --inference-only
    # basis
    python export_checkpoint.py --input outputs/skin/basis.pt --output checkpoints/skin_basis --folder

A folder holds model.safetensors and config.json (dataset, class names, layers, concepts per layer, presences per
concept, axes). Every loader in this repository accepts either form. Training-only fields (local paths, result
summaries) are removed.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from ddxbasis.basis_eval import BASIS_FORMAT
from ddxbasis.config import CHECKPOINT_FORMAT, read_checkpoint, save_folder

LICENSE = Path(__file__).resolve().parent / "MODEL_LICENSE.md"


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--input", required=True)
    pa.add_argument("--output", required=True)
    pa.add_argument("--inference-only", action="store_true", help="bottleneck: drop the decoders (and phase-2 linear heads)")
    pa.add_argument("--folder", action="store_true", help="write a Hugging Face style folder instead of a .pt file")
    a = pa.parse_args()
    ck = read_checkpoint(a.input)
    fmt = ck.get("format")
    if fmt == CHECKPOINT_FORMAT:
        if a.inference_only and not ck["inference_only"]:
            drop = ("decoders.",) + (("linear_heads.",) if ck["config"]["model"]["presences"] else ())
            ck["state"] = {k: v for k, v in ck["state"].items() if not k.startswith(drop)}
            ck["inference_only"] = True
        m = ck["config"]["model"]
        extra = {"dataset": ck["config"]["dataset"], "layers": 12, "concepts_per_layer": m["slots"],
                 "presences_per_concept": max(m["presences"], 1), "concept_dim": m["dim"]}
    elif fmt == BASIS_FORMAT:
        ck.pop("results", None)
        b = ck["config"]["basis"]
        extra = {"dataset": ck["config"]["dataset"], "layers": 12, "concepts_per_layer": 12,
                 "presences_per_concept": b["presences"], "axes": b["axes"]}
    else:
        raise SystemExit(f"{a.input}: unknown checkpoint format {fmt!r}")
    out = Path(a.output)
    if a.folder:
        save_folder(out, ck, extra)
        dst = out
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, out)
        dst = out.parent
    if LICENSE.exists():
        shutil.copy(LICENSE, dst / "MODEL_LICENSE.md")
    print(f"exported {out}")


if __name__ == "__main__":
    main()
