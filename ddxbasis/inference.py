"""Single-image prediction with its exact decomposition (used by predict.py and the demo notebook).

For an image x the bottleneck predicts the class with the largest logit sum. Its margin over the runner-up splits
exactly into layers, into concepts (layer, slot) and, with a basis, into axes:

    logit_k = sum_l logit_k^(l)               = sum_u e_uk + b_k            e_uk = sum_g g_ug W_ukg
    margin  = logit_pred - logit_runner_up    = sum_j mu_j + (b_pred - b_runner_up)
    mu_j    = s_j,pred - s_j,runner_up        s_jk = sum_u (pi+_uj + pi-_uj) e_uk

For a multi-label model "pred" is the most probable finding and "runner-up" the second one.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from .backbone import layer_tokens
from .basis_data import concept_colour


@torch.no_grad()
def explain(model, encoder, x: torch.Tensor, mean, std, multilabel: bool, basis=None) -> Dict[str, object]:
    """x: one normalised image [3, 224, 224]. Returns numpy arrays / numbers:
        logits_per_layer [L, C], logits [C] (sum over layers, the decision), probs [C] (mean over layers of the
        per-layer softmax / sigmoid, for display), pred and runner_up (largest and second-largest logit sum)
        evidence [L, M, C] (summed over presences), presence [L, M, G], maps [L, M, N] (regions, sum to 1)
        class_bias [C], logits_fp32 [C] (sum of the concept evidence plus bias, in fp32; the model's logits are
        the same sum under bf16 autocast)
        with a basis: axis_evidence [K, C], positions [K], axis_margin [K], concept_poles [L * M, K, 2]"""
    dev = next(model.parameters()).device
    xb = x[None].to(dev)
    with torch.autocast(dev.type, torch.bfloat16):
        enc, logits, _ = model(layer_tokens(encoder, xb))
    lg = torch.stack([l_.float() for l_ in logits], 1)[0]                          # [L, C]
    total = lg.sum(0)
    probs = (lg.sigmoid() if multilabel else lg.softmax(-1)).mean(0)               # mean over layers (calibrated per layer)
    order = total.argsort(descending=True)                                        # the decision: the logit sum
    pred, ru = int(order[0]), int(order[1])
    G = torch.stack([g.float() for g in model.gates], 1)[0]                        # [L, M, G]
    W = torch.stack([model.class_weights(l) for l in range(model.L)])               # [L, C, M, G]
    ev = torch.einsum("lmg,lcmg->lmc", G, W)
    bias = torch.stack([b.float() for b in model.class_bias]).sum(0)
    maps = torch.stack([(A.float() / A.float().sum(1, keepdim=True).clamp_min(1e-8))[0].T for _, A in enc])  # [L, M, N]
    out = {"logits_per_layer": lg, "logits": total, "probs": probs, "pred": pred, "runner_up": ru,
           "evidence": ev, "presence": G, "maps": maps, "class_bias": bias,
           "logits_fp32": ev.sum((0, 1)) + bias}                                       # the same sum in fp32
    if basis is not None:
        tokens = torch.stack([t.float() for t, _ in enc], 1).flatten(1, 2)              # [1, U, 128]
        colour = concept_colour(xb, enc, mean, std)
        pres = G.flatten(0, 1)[None]                                                       # [1, U, G]
        o = basis(torch.cat([tokens, colour], -1), pres if basis.G > 1 else pres[..., 0])
        st = o["evidence"][0]                                                              # [K, C]
        out.update({"axis_evidence": st, "positions": o["positions"][0], "axis_margin": st[:, pred] - st[:, ru],
                    "concept_poles": basis.poles(), "basis_logits": o["logits"][0]})
    return {k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in out.items()}


def top_concepts(r: dict, k: int = 10):
    """Concepts ranked by their share of the margin pred vs runner-up: list of
    (layer, concept, max presence, evidence for pred, margin contribution)."""
    p, q = r["pred"], r["runner_up"]
    contrib = r["evidence"][..., p] - r["evidence"][..., q]                               # [L, M]
    idx = np.argsort(-contrib.ravel())[:k]
    L, M = contrib.shape
    return [(int(i // M), int(i % M), float(r["presence"][i // M, i % M].max()), float(r["evidence"][i // M, i % M, p]),
             float(contrib.ravel()[i])) for i in idx]


def margin_map(r: dict, axis: int) -> np.ndarray:
    """Margin map of one axis [N]: every concept spreads its margin contribution (pred vs runner-up) over its
    region, so the map sums to the axis margin mu_j."""
    p, q = r["pred"], r["runner_up"]
    w = r["concept_poles"][:, axis].sum(-1)                                                # [U]
    contrib = (r["evidence"][..., p] - r["evidence"][..., q]).reshape(-1)                  # [U]
    return ((w * contrib)[:, None] * r["maps"].reshape(-1, r["maps"].shape[-1])).sum(0)


def overlay(image, region: np.ndarray, alpha: float = 0.5, cmap: str = "magma", signed: bool = False):
    """Upsample a 14 x 14 map [N] to the image and blend it in -> RGB uint8 array (matplotlib colour map)."""
    import matplotlib
    from PIL import Image
    s = int(round(len(region) ** 0.5))
    m = region.reshape(s, s)
    if signed:
        lim = max(np.abs(m).max(), 1e-12)
        m = (m / lim + 1) / 2
        cmap = "coolwarm"
    else:
        m = (m - m.min()) / max(m.max() - m.min(), 1e-12)
    img = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    heat = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255
    col = matplotlib.colormaps[cmap](heat)[..., :3]
    return ((1 - alpha) * img + alpha * col).clip(0, 1)


def summary(r: dict, classes, multilabel: bool, topk: int = 3, threshold: float = 0.5,
            n_concepts: int = 10) -> Dict[str, object]:
    """Everything predict.py prints, as plain JSON-ready numbers."""
    p, q = r["pred"], r["runner_up"]
    margin32 = float(r["logits_fp32"][p] - r["logits_fp32"][q])
    s = {"prediction": classes[p], "runner_up": classes[q],
         "logit_margin": float(r["logits"][p] - r["logits"][q]),
         "concept_sum_check": float(np.abs(r["logits_fp32"] - r["logits"]).max()),
         "per_layer_logit_pred": r["logits_per_layer"][:, p].round(4).tolist(),
         "per_layer_logit_runner_up": r["logits_per_layer"][:, q].round(4).tolist(),
         "top_concepts": [dict(layer=l, concept=m, presence=round(g, 4), evidence=round(e, 4), margin=round(c, 4))
                          for l, m, g, e, c in top_concepts(r, n_concepts)]}
    order = np.argsort(-r["probs"])
    if multilabel:
        s["findings_above_threshold"] = {classes[i]: round(float(r["probs"][i]), 4) for i in order if r["probs"][i] >= threshold}
    s["top_probabilities"] = {classes[i]: round(float(r["probs"][i]), 4) for i in order[:topk]}
    if "axis_evidence" in r:
        s["axis_margin"] = r["axis_margin"].round(4).tolist()
        s["axis_evidence_pred"] = r["axis_evidence"][:, p].round(4).tolist()
        s["axis_evidence_runner_up"] = r["axis_evidence"][:, q].round(4).tolist()
        s["positions"] = r["positions"].round(4).tolist()
        s["bias_difference"] = float(r["class_bias"][p] - r["class_bias"][q])
        s["axis_sum_check"] = float(r["axis_margin"].sum() + s["bias_difference"] - margin32)
        s["deciding_axis"] = int(np.argmax(r["axis_margin"]))
    return s
