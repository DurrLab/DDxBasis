"""Gated slot-attention concept bottleneck (stage 1).

Every layer l = 1..12 of the frozen encoder has its own

    SlotPool          M slots compete for the 196 patch tokens (softmax over slots, 3 iterations, GRU + MLP update).
                      The region of slot m is its assignment renormalised over the patches. Its token is the final
                      slot state plus a linear read of the upper triangle of the square root of the region's
                      covariance of 16-d projected patch tokens (second-order descriptor).
    BroadcastDecoder  spatial-broadcast MLP decoder that rebuilds the layer's patch-token content from the slots
                      (training only).
    linear head       Linear(M * d, C) on the flattened slot tokens. It is the classifier of phase 1. In phase 2 it
                      is kept as an auxiliary readout trained on detached tokens (it never reaches the slots).
    presences         phase 2 only. G sigmoid presences per slot, g = sigmoid(P t + beta), and non-negative class
                      weights W = softplus(cw), so layer l scores  logit_k = sum_{m,g} g_mg W_kmg + b_k.

The prediction is the plain sum of the 12 layer logits, so every (slot, presence) unit's share of a logit is exact.

Parameters of layer l:
    slot_pools.{l}.*         slot pool                    decoders.{l}.*        reconstruction decoder
    linear_heads.{l}.*       linear head                  presence_weight.{l}   P [M, d, G]
    presence_bias.{l}        beta [M, G]                  class_weight_raw.{l}  W before softplus [C, M, G]
    class_bias.{l}           b [C]
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SLOT_ITERS = 3       # slot-attention iterations
KEY_DIM = 64         # attention key / query width
COV_DIM = 16         # projection width of the covariance descriptor
DEC_HIDDEN = 512     # decoder MLP width
HEAD_DROPOUT = 0.2   # dropout on the flattened tokens before the linear head


def weighted_cov(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Covariance of z [B, N, d] under every slot's patch weights w [B, N, M] -> [B, M, d, d] (fp32)."""
    w = (w + 1e-8).float()
    w = w / w.sum(1, keepdim=True)
    mu = torch.einsum("bnm,bnd->bmd", w, z)
    zc = z[:, None] - mu[:, :, None]
    return torch.einsum("bmnd,bmne->bmde", w.transpose(1, 2)[..., None] * zc, zc)


def sqrtm_newton_schulz(C: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Square root of SPD matrices [B, d, d] by coupled Newton-Schulz iterations on C / tr(C) (iSQRT-COV)."""
    B, d, _ = C.shape
    I = torch.eye(d, device=C.device, dtype=C.dtype).expand(B, d, d)
    tr = C.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-8)[:, None, None]
    Y, Z = C / tr, I
    for _ in range(iters):
        T = 0.5 * (3 * I - Z @ Y)
        Y, Z = Y @ T, T @ Z
    return Y * tr.sqrt()


class SlotPool(nn.Module):
    """M competing slots on patch tokens [B, N, D] -> tokens [B, M, d], assignment A [B, N, M] (rows sum to 1)."""

    def __init__(self, D: int, M: int, d: int):
        super().__init__()
        self.M = M
        # creation order fixes the random initialisation; keep it
        self.queries = nn.Parameter(torch.randn(M, d) * d ** -0.5)
        self.norm_x = nn.LayerNorm(D)
        self.k = nn.Linear(D, KEY_DIM, bias=False)
        self.v = nn.Linear(D, d, bias=False)
        self.norm_s = nn.LayerNorm(d)
        self.q = nn.Linear(d, KEY_DIM, bias=False)
        self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        n_tri = COV_DIM * (COV_DIM + 1) // 2
        self.cov_proj = nn.Linear(D, COV_DIM)
        self.register_buffer("iu", torch.triu_indices(COV_DIM, COV_DIM), persistent=False)
        self.cov_out = nn.Sequential(nn.LayerNorm(n_tri), nn.Linear(n_tri, d))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        x = self.norm_x(x)
        k, v = self.k(x), self.v(x)
        s = self.queries.expand(B, -1, -1)
        for _ in range(SLOT_ITERS):
            q = self.q(self.norm_s(s))
            logits = k @ q.transpose(1, 2) / KEY_DIM ** 0.5                          # [B, N, M]
            A = logits.float().softmax(-1)                                         # slots compete for each patch
            w = A / A.sum(1, keepdim=True).clamp_min(1e-8)                        # region weights over patches
            upd = w.transpose(1, 2).to(v.dtype) @ v                               # [B, M, d]
            s = self.gru(upd.reshape(-1, upd.size(-1)), s.reshape(-1, s.size(-1))).view(B, self.M, -1)
            s = s + self.mlp(s)
        t = s.float()
        z = self.cov_proj(x).float()
        with torch.autocast("cuda", enabled=False):
            C = weighted_cov(z, w)
            C = C + 1e-4 * torch.eye(C.size(-1), device=C.device, dtype=C.dtype)
            S = sqrtm_newton_schulz(C.flatten(0, 1))
            S = S.view(B, self.M, *S.shape[-2:])[..., self.iu[0], self.iu[1]]       # upper triangle (vech)
        return t + self.cov_out(S), A


class BroadcastDecoder(nn.Module):
    """Spatial-broadcast MLP decoder: slot tokens [B, M, d] -> patch content [B, N, D], alpha masks [B, M, N]."""

    def __init__(self, d: int, D: int, N: int):
        super().__init__()
        self.D = D
        self.pos = nn.Parameter(torch.randn(N, d) * 0.02)
        self.layer_embed = nn.Parameter(torch.zeros(1, d))
        self.mlp = nn.Sequential(nn.Linear(d, DEC_HIDDEN), nn.GELU(), nn.Linear(DEC_HIDDEN, DEC_HIDDEN), nn.GELU(),
                                 nn.Linear(DEC_HIDDEN, D + 1))

    def forward(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        o = self.mlp(t[:, :, None] + self.pos + self.layer_embed[0])                      # [B, M, N, D + 1]
        alpha = o[..., self.D].float().softmax(1)                                 # slots compete per position
        return (alpha[..., None] * o[..., :self.D].float()).sum(1), alpha


class ConceptBottleneck(nn.Module):
    """12 per-layer slot pools with linear heads (phase 1) or presence gates and non-negative heads (phase 2).

    presences   G per slot, 0 = phase 1 (linear heads are the classifier)
    decoders    build the reconstruction decoders (training); False for inference-only checkpoints
    heads       build the linear heads; may be False only for an inference-only phase-2 model
    """

    def __init__(self, n_classes: int, slots: int = 12, dim: int = 128, presences: int = 0,
                 n_layers: int = 12, embed_dim: int = 768, n_patches: int = 196,
                 decoders: bool = True, heads: bool = True):
        super().__init__()
        assert heads or presences, "phase 1 classifies with the linear heads"
        L, M, d, K, G = n_layers, slots, dim, n_classes, presences
        self.L, self.M, self.G = L, M, G
        self.slot_pools = nn.ModuleList([SlotPool(embed_dim, M, d) for _ in range(L)])
        self.decoders = nn.ModuleList([BroadcastDecoder(d, embed_dim, n_patches) for _ in range(L)]) if decoders else None
        self.linear_heads = nn.ModuleList([nn.Linear(M * d, K) for _ in range(L)]) if heads else None
        self.drop = nn.Dropout(HEAD_DROPOUT)
        self.gates: Optional[List[torch.Tensor]] = None
        if G:
            self.presence_weight = nn.ParameterList([nn.Parameter(torch.randn(M, d, G) * d ** -0.5) for _ in range(L)])
            self.presence_bias = nn.ParameterList([nn.Parameter(torch.zeros(M, G)) for _ in range(L)])
            self.class_weight_raw = nn.ParameterList([nn.Parameter(torch.randn(K, M, G) * 0.1 - 2.0) for _ in range(L)])
            self.class_bias = nn.ParameterList([nn.Parameter(torch.zeros(K)) for _ in range(L)])

    def encode(self, layers: List[torch.Tensor]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """per layer (slot tokens [B, M, d], assignment [B, N, M])."""
        return [pool(p) for pool, p in zip(self.slot_pools, layers)]

    def head_logits(self, t: torch.Tensor, l: int) -> torch.Tensor:
        return self.linear_heads[l](self.drop(t.flatten(1)))

    def presence(self, t: torch.Tensor, l: int) -> torch.Tensor:
        """g [B, M, G] of layer l."""
        return torch.sigmoid(torch.einsum("bmd,mdg->bmg", t.float(), self.presence_weight[l].float()) + self.presence_bias[l].float())

    def class_weights(self, l: int) -> torch.Tensor:
        """non-negative W [C, M, G] of layer l."""
        return F.softplus(self.class_weight_raw[l].float())

    def forward(self, layers: List[torch.Tensor], decode: bool = False):
        """layers: 12 patch-token tensors [B, N, D] -> (enc, per-layer logits [B, C] x 12, reconstructions).

        In phase 2 the presences of the last call are kept in ``self.gates`` (12 tensors [B, M, G])."""
        enc = self.encode(layers)
        if self.G:
            if self.training:
                # The linear heads are evaluated here and their outputs discarded. This keeps the dropout random
                # stream identical to the one the released checkpoints were trained with (bit-exact retraining).
                for l, (t, _) in enumerate(enc):
                    self.head_logits(t, l)
            self.gates = [self.presence(t, l) for l, (t, _) in enumerate(enc)]
            logits = [torch.einsum("bmg,kmg->bk", g, self.class_weights(l)) + self.class_bias[l].float()
                      for l, g in enumerate(self.gates)]
        else:
            logits = [self.head_logits(t, l) for l, (t, _) in enumerate(enc)]
        rec = [dec(t) for dec, (t, _) in zip(self.decoders, enc)] if decode else []
        return enc, logits, rec

    @torch.no_grad()
    def evidence(self, layers: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact per-unit evidence of a phase-2 model: e [B, L, M, G, C] = g * W and the summed class bias [C],
        so that  logits = e.sum((1, 2, 3)) + bias  equals the sum of the 12 layer logits."""
        assert self.G, "evidence needs presences (phase 2)"
        enc = self.encode(layers)
        e = torch.stack([self.presence(t, l)[..., None] * self.class_weights(l).permute(1, 2, 0)[None]
                         for l, (t, _) in enumerate(enc)], 1)
        return e, torch.stack([b.float() for b in self.class_bias]).sum(0)
