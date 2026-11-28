"""Inference over a dataset split and the classification scores of the concept bottleneck."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .backbone import layer_tokens

EVAL_BATCH = 128


def balanced_accuracy(pred: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    """Mean recall over the classes present in y, in %."""
    rec = [np.mean(pred[y == k] == k) for k in range(n_classes) if np.any(y == k)]
    return 100 * float(np.mean(rec))


def macro_auroc(scores: np.ndarray, y: np.ndarray) -> float:
    """Mean ROC-AUC over the label columns that have positives and negatives, in %."""
    from sklearn.metrics import roc_auc_score
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(y)
    aucs = [roc_auc_score(y[:, c], s[:, c]) for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)]
    return 100 * float(np.mean(aucs))


@torch.no_grad()
def predict(model, encoder, dataset, device, num_workers: int = 8):
    """-> per-layer logits [n, 12, C] (fp32) and targets, under bf16 autocast as in training."""
    model.eval()
    logits, ys = [], []
    for x, y in DataLoader(dataset, batch_size=EVAL_BATCH, num_workers=num_workers):
        with torch.autocast("cuda", torch.bfloat16):
            _, lg, _ = model(layer_tokens(encoder, x.to(device)))
        logits.append(torch.stack([l_.float() for l_ in lg], 1).cpu())
        ys.append(torch.as_tensor(y))
    return torch.cat(logits), torch.cat(ys)


def scores(logits: torch.Tensor, y: torch.Tensor, multilabel: bool) -> Dict[str, object]:
    """Scores of per-layer logits [n, L, C]:
        per_layer      score of every layer's own logits
        logit_sum      score of the prediction, the sum of the L layer logits
        mean_prob      score of the mean over layers of the softmax (single-label) or sigmoid (multi-label)
    Balanced accuracy (single-label) or macro AUROC over all findings (multi-label), in %."""
    lg, y_ = logits.float(), y.numpy()
    if multilabel:
        f = lambda s: macro_auroc(s.numpy(), y_)
        return {"metric": "macro AUROC", "per_layer": [f(lg[:, l]) for l in range(lg.size(1))],
                "logit_sum": f(lg.sum(1)), "mean_prob": f(lg.sigmoid().mean(1))}
    C = lg.size(-1)
    f = lambda s: balanced_accuracy(s.argmax(-1).numpy(), y_, C)
    return {"metric": "balanced accuracy", "per_layer": [f(lg[:, l]) for l in range(lg.size(1))],
            "logit_sum": f(lg.sum(1)), "mean_prob": f(lg.softmax(-1).mean(1))}


def format_scores(name: str, s: Dict[str, object]) -> str:
    return (f"{name}: {s['metric']}  logit sum {s['logit_sum']:.2f}  mean prob {s['mean_prob']:.2f}  per layer "
            + " ".join(f"{v:.1f}" for v in s["per_layer"]))
