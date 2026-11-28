"""Training losses of the concept bottleneck.

Shapes: t [B, M, d] slot tokens, A [B, N, M] slot assignment (rows sum to 1 over the M slots), masses
m = A.mean(1) [B, M] (each slot's share of the image). The entropy terms are divided by log M by the caller.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


def entropy(p: torch.Tensor, dim: int = -1) -> torch.Tensor:
    p = p.clamp_min(1e-12)
    return -(p * p.log()).sum(dim)


def classification_loss(n_classes: int, multilabel: bool, class_counts: Optional[torch.Tensor] = None,
                        pos_weight: Optional[torch.Tensor] = None):
    """-> loss(logits [B, C], target). Single-label: logit-adjusted cross-entropy (the log class prior of the
    training set is added to the logits during training only). Multi-label: binary cross-entropy with an optional
    per-finding positive weight."""
    if multilabel:
        def loss(logits, y):
            return F.binary_cross_entropy_with_logits(logits.float(), y.float(), pos_weight=pos_weight)
        return loss
    c = class_counts.float().cpu()
    log_prior = torch.log(c / c.sum())                         # computed on the CPU (bit-exact retraining)

    def loss(logits, y):
        return F.cross_entropy(logits.float() + log_prior.to(logits.device), y)
    return loss


def positive_weight(labels: torch.Tensor) -> torch.Tensor:
    """Multi-hot training labels [N, C] -> sqrt(negatives / positives) per finding, clipped to [1, 10]."""
    pos = labels.float().sum(0).clamp_min(1)
    return ((len(labels) - pos) / pos).sqrt().clamp(1, 10)


def diversity(t: torch.Tensor, A: torch.Tensor):
    """(mean squared cosine between different slot tokens of an image,
        mean squared correlation across the batch between the masses of different slots)."""
    M = t.size(1)
    tn = F.normalize(t.float(), dim=-1)
    g2 = (tn @ tn.transpose(1, 2)).pow(2)
    cos2 = (g2.sum((1, 2)) - g2.diagonal(dim1=1, dim2=2).sum(-1)).sum() / (g2.size(0) * M * (M - 1))
    mass = A.float().mean(1)
    mc = mass - mass.mean(0)
    cov = mc.t() @ mc / max(1, mass.size(0) - 1)
    sd = cov.diagonal().clamp_min(1e-8).sqrt()
    r2 = (cov / (sd[:, None] * sd[None])).pow(2)
    corr2 = (r2.sum() - r2.diagonal().sum()) / (M * (M - 1))
    return cos2, corr2


def entropy_floor(m: torch.Tensor, k: float) -> torch.Tensor:
    """Hinge keeping at least ~k slots in use per image: mean over images of max(0, log k - H(m))."""
    return F.relu(math.log(k) - entropy(m)).mean()


def usage_entropy(m: torch.Tensor) -> torch.Tensor:
    """Entropy of the batch-mean masses. Maximised so that every slot is used somewhere."""
    return entropy(m.mean(0))


def image_entropy(m: torch.Tensor) -> torch.Tensor:
    """Mean per-image entropy of the masses (logged only)."""
    return entropy(m).mean()


def mass_variance_floor(m: torch.Tensor, gamma: float) -> torch.Tensor:
    """Hinge on each slot's coefficient of variation of its mass across the batch: max(0, gamma - std / mean)."""
    return F.relu(gamma - m.std(0) / m.mean(0).clamp_min(1e-6)).mean()


# second view for the assignment consistency: (forward op, inverse op) on [..., H, W]
VIEW_OPS = [(lambda g: g.flip(-1), lambda g: g.flip(-1)),
            (lambda g: g.flip(-2), lambda g: g.flip(-2)),
            (lambda g: g.rot90(1, (-2, -1)), lambda g: g.rot90(-1, (-2, -1)))]


def assignment_consistency(A1: torch.Tensor, A2: torch.Tensor, inverse) -> torch.Tensor:
    """Symmetric KL per patch between the assignment A1 [B, N, M] of the image and the assignment A2 of a
    flipped / rotated view, mapped back to the original grid by ``inverse``."""
    B, N, M = A2.shape
    s = int(round(N ** 0.5))
    A2 = inverse(A2.float().transpose(1, 2).reshape(B, M, s, s)).flatten(2).transpose(1, 2)
    p1, p2 = A1.float().clamp_min(1e-8), A2.clamp_min(1e-8)
    return 0.5 * ((p1 * (p1.log() - p2.log())).sum(-1) + (p2 * (p2.log() - p1.log())).sum(-1)).mean()


def class_weight_l1(W: torch.Tensor) -> torch.Tensor:
    """Mean of the non-negative class weights W [C, M, G] (their l1 norm up to a constant)."""
    return W.mean()


def class_entropy_hinge(W: torch.Tensor) -> torch.Tensor:
    """Keeps every slot from serving a single class: max(0, log 2 - H(q_m)), q_m the slot's distribution of
    class weight over the C classes (summed over its presences), averaged over slots."""
    q = W.sum(-1)
    q = q / q.sum(0, keepdim=True).clamp_min(1e-8)
    return F.relu(math.log(2) - entropy(q.T)).mean()


def presence_rate_hinge(g: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Keeps every presence g [B, M, G] on for a fraction of the batch between lo and hi."""
    rate = g.float().mean(0)
    return (F.relu(lo - rate) + F.relu(rate - hi)).mean()
