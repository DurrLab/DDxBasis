#!/usr/bin/env python3
"""Predict one image and print its exact decomposition into layers, concepts and (with --basis) axes.

    python predict.py --dataset skin --image path/to/image.jpg --bottleneck checkpoints/skin_bottleneck_seed42.pt \
        --basis checkpoints/skin_basis.pt --save-maps --out outputs/predict

The image gets the dataset's stored-size resize (as in data_prep/) and its eval transform (as in evaluate.py).
With --save-maps the regions of the top concepts (and the margin map of the deciding axis) are saved as PNG
overlays in --out, with a JSON of all printed numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ddxbasis.backbone import load_dinov3
from ddxbasis.basis_eval import load_basis
from ddxbasis.config import load_bottleneck
from ddxbasis.data import DATASETS, load_image
from ddxbasis.inference import explain, margin_map, overlay, summary


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    pa.add_argument("--image", required=True)
    pa.add_argument("--bottleneck", required=True, help="phase-2 bottleneck checkpoint (.pt or exported folder)")
    pa.add_argument("--basis", help="concept basis checkpoint; its basis of the bottleneck's seed is used")
    pa.add_argument("--seed", type=int, help="bottleneck seed inside the basis file (default: from the bottleneck)")
    pa.add_argument("--encoder-weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    pa.add_argument("--encoder-repo", default=None, help="local clone of facebookresearch/dinov3")
    pa.add_argument("--topk", type=int, default=3)
    pa.add_argument("--threshold", type=float, default=0.5, help="multi-label: report findings above this probability")
    pa.add_argument("--concepts", type=int, default=10, help="number of top concepts to print")
    pa.add_argument("--save-maps", action="store_true")
    pa.add_argument("--out", default="outputs/predict")
    pa.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = pa.parse_args()
    dev = torch.device(a.device)
    spec = DATASETS[a.dataset]
    model, ck = load_bottleneck(a.bottleneck, dev)
    assert ck["config"]["dataset"] == a.dataset, f"checkpoint is for {ck['config']['dataset']}"
    assert model.G, "predict.py needs a phase-2 bottleneck (with presences)"
    basis = None
    if a.basis:
        basis, _ = load_basis(a.basis, a.seed if a.seed is not None else ck["config"]["seed"], dev)
    encoder = load_dinov3(a.encoder_weights, a.encoder_repo).to(dev)
    x, stored = load_image(a.dataset, a.image)
    r = explain(model, encoder, x, spec.mean, spec.std, spec.multilabel, basis)
    s = summary(r, spec.classes, spec.multilabel, a.topk, a.threshold, a.concepts)
    p, q = r["pred"], r["runner_up"]

    print(f"prediction: {s['prediction']}   (runner-up {s['runner_up']}, logit margin {s['logit_margin']:.3f})")
    if spec.multilabel:
        print("findings above threshold: " + (", ".join(f"{k} {v:.3f}" for k, v in s["findings_above_threshold"].items()) or "none"))
    print("top probabilities (mean over layers): " + ", ".join(f"{k} {v:.3f}" for k, v in s["top_probabilities"].items()))
    print(f"\nlogits per layer ({spec.classes[p]} vs {spec.classes[q]}); their sums are the logits")
    for l, (u, v) in enumerate(zip(s["per_layer_logit_pred"], s["per_layer_logit_runner_up"])):
        print(f"  layer {l + 1:2d}  {u:8.3f}  {v:8.3f}  margin {u - v:+8.3f}")
    print(f"  check: |sum of concept evidence + bias - logits| = {s['concept_sum_check']:.2e} (bf16 inference)")
    print(f"\ntop concepts by margin contribution")
    print("  layer concept presence evidence(pred)   margin")
    for c in s["top_concepts"]:
        print(f"  {c['layer'] + 1:5d} {c['concept']:7d} {c['presence']:8.3f} {c['evidence']:15.3f} {c['margin']:+8.3f}")
    if basis is not None:
        print(f"\ndifferential on the concept basis ({spec.classes[p]} vs {spec.classes[q]})")
        print("  axis  evidence(pred)  evidence(runner-up)   margin  position")
        for j in range(len(s["axis_margin"])):
            print(f"  {j + 1:4d} {s['axis_evidence_pred'][j]:15.3f} {s['axis_evidence_runner_up'][j]:20.3f} "
                  f"{s['axis_margin'][j]:+8.3f} {s['positions'][j]:+9.3f}")
        print(f"  check: sum of axis margins + bias difference - logit margin = {s['axis_sum_check']:.2e}"
              f" (deciding axis {s['deciding_axis'] + 1})")
    if a.save_maps:
        from PIL import Image
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(a.image).stem
        for c in s["top_concepts"][:5]:
            img = overlay(stored, r["maps"][c["layer"], c["concept"]])
            Image.fromarray((img * 255).astype("uint8")).save(out / f"{stem}_concept_L{c['layer'] + 1}_C{c['concept']}.png")
        if basis is not None:
            j = s["deciding_axis"]
            img = overlay(stored, margin_map(r, j), signed=True)
            Image.fromarray((img * 255).astype("uint8")).save(out / f"{stem}_margin_map_axis{j + 1}.png")
        (out / f"{stem}.json").write_text(json.dumps(s, indent=1))
        print(f"\nsaved maps and numbers to {out}")


if __name__ == "__main__":
    main()
