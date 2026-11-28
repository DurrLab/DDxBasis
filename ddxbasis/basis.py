"""Concept basis (stage 2): the U = 144 concepts of a trained bottleneck are regrouped exactly into K two-pole axes.

Inputs per image (from ``build_basis_cache.py``):
    tokens     [B, U, d_t + 6]  concept tokens (d_t = 128) followed by the concept's pixel CIELAB mean and spread
    presences  [B, U] (G = 1) or [B, U, G]  presences of every concept

Model (U concepts, K axes, D descriptors, code width d):
    pole assignment   pi_u = 1.5-entmax(theta_u / tau) over the 2K poles, pi [U, K, 2] (+ / - pole)
    axis evidence     s_jk = sum_u (pi+_uj + pi-_uj) e_uk with the bottleneck's exact concept evidence e_uk = g_u W_uk,
                      so  sum_j s_jk + sum_l b_lk  equals the bottleneck's logit sum (exactness)
    axis position     p_j = sum_u (pi+_uj - pi-_uj) g_u (presence on the + pole minus presence on the - pole)
    content codes     every concept token is mapped by a per-layer linear map into a shared d-dim space. Axis code
                      z_j = (sum_u pi+_uj g_u y_u - sum_u pi-_uj g_u y_u) / sum_u (pi+_uj + pi-_uj) g_u. Descriptor
                      code z_{K+i} = sum_u m_iu y_u with a sparse membership m (1.5-entmax), anchored to recorded
                      colour / tone / zoom edits. A residual of R tokens and a decoder rebuild all concept tokens from
                      the codes (completeness).
    prototypes        per axis and class (class_prototypes) and per descriptor (code_prototypes), pushed onto training
                      images at the end of training

The presence of a concept with G > 1 presences is its strongest one (max over G); its evidence sums all G presences.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

N_LAYERS, SLOTS = 12, 12


# ---------------------------------------------------------------------------------------------------------------
# 1.5-entmax
# ---------------------------------------------------------------------------------------------------------------

class _Entmax15(torch.autograd.Function):
    """Exact sort-based 1.5-entmax (Peters et al. 2019) with its closed-form backward."""

    @staticmethod
    def forward(ctx, x):
        x = (x - x.max(-1, keepdim=True).values) / 2
        xs = x.sort(-1, descending=True).values
        rho = torch.arange(1, x.size(-1) + 1, device=x.device, dtype=x.dtype)
        mean = xs.cumsum(-1) / rho
        ss = rho * ((xs ** 2).cumsum(-1) / rho - mean ** 2)
        tau = mean - ((1 - ss) / rho).clamp_min(0).sqrt()
        k = (tau <= xs).sum(-1, keepdim=True).clamp_min(1)
        y = (x - tau.gather(-1, k - 1)).clamp_min(0) ** 2
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, gy):
        (y,) = ctx.saved_tensors
        g = y.sqrt()
        dx = gy * g
        return dx - (dx.sum(-1, keepdim=True) / g.sum(-1, keepdim=True).clamp_min(1e-12)) * g


def entmax15(x: torch.Tensor) -> torch.Tensor:
    return _Entmax15.apply(x)


# ---------------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------------

class ConceptBasis(nn.Module):
    """Concept basis of one bottleneck. ``class_weights`` [U, C, G] and ``class_bias`` [C] are the bottleneck's
    non-negative class weights W and summed layer biases (fixed buffers, set by ``set_bottleneck``)."""

    def __init__(self, n_classes: int, axes: int, descriptors: int = 3, code_dim: int = 16, presences: int = 1,
                 residual: int = 4, class_prototypes: int = 2, code_prototypes: int = 6, decoder_hidden: int = 512,
                 n_concepts: int = N_LAYERS * SLOTS, token_dim: int = 128, colour_dim: int = 6):
        super().__init__()
        U, dt, E, D, d, C, G = n_concepts, token_dim, axes, descriptors, code_dim, n_classes, presences
        self.U, self.dt, self.dc, self.E, self.D, self.d, self.C, self.G, self.R = U, dt, colour_dim, E, D, d, C, G, residual
        self.n_codes = E + D
        # creation order fixes the random initialisation; keep it
        self.register_buffer("class_weights", torch.zeros(U, C, G))
        self.pole_logits = nn.Parameter(torch.randn(U, 2 * E) * 0.5)               # theta [U, 2K]
        self.tau = 1.0                                                               # assignment temperature
        self.register_buffer("within_class_corr", torch.zeros(U, U))                # of the training presences
        torch.randn(U, E)                    # discarded draw: keeps the random stream of the released runs
        self.register_buffer("class_bias", torch.zeros(C))
        self.membership_logits = nn.Parameter(torch.randn(E + D, U))               # rows K.. define the descriptors
        self.ln = nn.LayerNorm(dt, elementwise_affine=False)
        self.register_buffer("layer_of", torch.arange(U) // SLOTS)
        L = U // SLOTS
        self.layer_maps = nn.Parameter(torch.randn(L, dt + colour_dim, d) * (dt + colour_dim) ** -0.5)
        self.register_buffer("colour_mean", torch.zeros(max(colour_dim, 1)))
        self.register_buffer("colour_std", torch.ones(max(colour_dim, 1)))
        self.layer_map_bias = nn.Parameter(torch.zeros(L, d))
        self.code_proj = nn.Parameter(torch.eye(d).repeat(E + D, 1, 1) + torch.randn(E + D, d, d) * 0.01)
        self.code_proj_bias = nn.Parameter(torch.zeros(E + D, d))
        self.code_embed = nn.Parameter(torch.randn(E + D + residual, d) * 0.1)
        self.decoder_queries = nn.Parameter(torch.randn(U, 64) * 0.1)
        self.decoder_key, self.decoder_value = nn.Linear(d, 64), nn.Linear(d, decoder_hidden)
        self.decoder_out_w = nn.Parameter(torch.randn(L, decoder_hidden, dt) * decoder_hidden ** -0.5)
        self.decoder_out_b = nn.Parameter(torch.zeros(L, dt))
        self.Pc = class_prototypes
        if class_prototypes:
            self.class_prototypes = nn.Parameter(torch.randn(E, C, class_prototypes, d) * 0.5)
            self.code_prototypes = nn.Parameter(torch.randn(max(D, 1), code_prototypes, d) * 0.5)
        else:
            self.code_prototypes = nn.Parameter(torch.randn(E + D, code_prototypes, d) * 0.5)
        if residual:
            self.residual_queries = nn.Parameter(torch.randn(residual, d) * 0.1)
            self.residual_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    # ---- fixed inputs from the bottleneck and the training data -------------------------------------------------
    @torch.no_grad()
    def set_bottleneck(self, state: dict) -> None:
        """Copy W = softplus(class_weight_raw) [U, C, G] and the summed class biases from a bottleneck state dict."""
        W = torch.stack([F.softplus(state[f"class_weight_raw.{l}"].float()).permute(1, 0, 2) for l in range(N_LAYERS)])
        self.class_weights.copy_(W.reshape(self.U, self.C, self.G))
        self.class_bias.copy_(sum(state[f"class_bias.{l}"].float() for l in range(N_LAYERS)))

    def membership(self) -> torch.Tensor:
        """[K + D, U], rows on the simplex."""
        return entmax15(self.membership_logits)

    def poles(self) -> torch.Tensor:
        """pi [U, K, 2] at the current temperature."""
        return entmax15(self.pole_logits / self.tau).view(-1, self.E, 2)

    def concept_evidence(self, G_all: torch.Tensor) -> torch.Tensor:
        """Exact evidence e [B, U, C] of every concept from all presences [B, U, G]."""
        return torch.einsum("bug,ukg->buk", G_all, self.class_weights)

    def forward(self, T: torch.Tensor, G: torch.Tensor, drop: float = 0.0, res_drop: float = 0.0, res_off: bool = False):
        """T [B, U, d_t + 6], G [B, U] or [B, U, G]. Returns a dict with
            logits [B, C]      sum of the axis evidence plus the class bias (= bottleneck logit sum)
            evidence [B, K, C] per-axis class evidence s
            positions [B, K]   axis positions p
            z [B, K + D, d]    content codes, rec [B, U, d_t] decoded tokens, Tn [B, U, d_t] their targets
            M, Y, w, r         membership, mapped tokens, pole weights [B, U, 2K], residual tokens
        ``drop`` zeroes whole codes before the decoder, ``res_drop`` the whole residual of some images (training)."""
        G_all = None
        if G.dim() == 3:
            G_all = G.float()
            G = G_all.amax(-1)
        else:
            assert self.G == 1, "pass all presences [B, U, G] when G > 1"
            G = G.float()
        E, dt = self.E, self.dt
        M = self.membership()
        Tn = self.ln(T[..., :dt].float())
        X = torch.cat([Tn, (T[..., dt:].float() - self.colour_mean) / self.colour_std], -1)
        Y = torch.einsum("bud,ude->bue", X, self.layer_maps[self.layer_of]) + self.layer_map_bias[self.layer_of]
        z = torch.einsum("cu,bue->bce", M, Y)
        P = self.poles()
        g = G[..., None]
        wp, wn = P[None, :, :, 0] * g, P[None, :, :, 1] * g                      # [B, U, K]
        num = torch.einsum("bue,bud->bed", wp, Y) - torch.einsum("bue,bud->bed", wn, Y)
        z = torch.cat([num / (wp + wn).sum(1)[..., None].clamp_min(1e-4), z[:, E:]], 1)
        positions = wp.sum(1) - wn.sum(1)
        w = torch.cat([wp, wn], -1)
        z = torch.einsum("bcd,cde->bce", z, self.code_proj) + self.code_proj_bias
        zk = z
        if drop > 0:
            zk = z * (torch.rand(z.shape[:2], device=z.device) > drop).float()[..., None]
        if G_all is not None and self.G > 1:
            st = torch.einsum("ue,buk->bek", P.sum(-1), self.concept_evidence(G_all))
        else:
            st = torch.einsum("bue,uk->bek", wp + wn, self.class_weights[..., 0])
        logits = st.sum(1) + self.class_bias
        kv, r = zk, None
        if self.R:
            aw = (self.residual_queries @ Y.transpose(1, 2) / math.sqrt(Y.size(-1))).softmax(-1)   # [B, R, U]
            r = self.residual_mlp(aw @ Y)
            rk = r * 0 if res_off else r
            if res_drop > 0 and not res_off:
                rk = rk * (torch.rand(r.size(0), 1, 1, device=r.device) > res_drop).float()
            kv = torch.cat([zk, rk], 1)
        rec = self.decode_codes(kv)
        return dict(M=M, z=z, evidence=st, logits=logits, positions=positions, rec=rec, Tn=Tn, r=r, Y=Y, w=w)

    def decode_codes(self, kv: torch.Tensor) -> torch.Tensor:
        """codes (+ residual) [B, K + D (+ R), d] -> layer-normalised concept tokens [B, U, d_t]."""
        kv = kv + self.code_embed[: kv.size(1)]
        att = (self.decoder_queries @ self.decoder_key(kv).transpose(1, 2) / 8).softmax(-1)
        return (torch.einsum("buh,uhd->bud", F.gelu(att @ self.decoder_value(kv)), self.decoder_out_w[self.layer_of])
                + self.decoder_out_b[self.layer_of])


# ---------------------------------------------------------------------------------------------------------------
# Within-class statistics
# ---------------------------------------------------------------------------------------------------------------

def within_class(X: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Remove the class means (single-label y [n]) or a ridge fit on the label vector (multi-label y [n, C])."""
    if y.dim() == 2:
        Xf = X.reshape(len(X), -1).float()
        Yd = torch.cat([torch.ones(len(y), 1, device=X.device), y.float().to(X.device)], 1)
        beta = torch.linalg.solve(Yd.T @ Yd + 1e-3 * torch.eye(Yd.size(1), device=X.device), Yd.T @ Xf)
        return (Xf - Yd @ beta).view_as(X).to(X.dtype)
    cm = torch.stack([X[y == k].mean(0) if (y == k).any() else torch.zeros_like(X[0]) for k in range(n_classes)])
    return X - cm[y]


def class_eta2(z: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Share of the batch variance of every code z [B, n, d] explained by the class (mean over dims) -> [n]."""
    if y.dim() == 2:
        r = within_class(z, y, n_classes)
        return (1 - ((r - r.mean(0)) ** 2).sum(0) / ((z - z.mean(0)) ** 2).sum(0).clamp_min(1e-8)).mean(-1)
    m = z.mean(0)
    num = sum(((y == k).sum() * (z[y == k].mean(0) - m) ** 2) for k in range(n_classes) if (y == k).any())
    return (num / ((z - m) ** 2).sum(0).clamp_min(1e-8)).mean(-1)


def standardise(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(0)
    return z / z.std(0).clamp_min(1e-4)


def covariance_redundancy(z, y, n_classes, state, momentum: float = 0.8, eps: float = 1e-2):
    """Mean over codes of the share of a code's within-class variance linearly explained by all other codes, from a
    running (detached) within-class covariance mixed with the batch estimate."""
    n_codes, d = z.size(1), z.size(-1)
    X = within_class(z, y, n_classes).flatten(1)
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-4)
    Sb = X.T @ X / (len(X) - 1)
    S = Sb if state.get("S") is None else momentum * state["S"] + (1 - momentum) * Sb
    state["S"] = S.detach()
    r = []
    for c in range(n_codes):
        ic = torch.arange(c * d, (c + 1) * d, device=z.device)
        ir = torch.cat([torch.arange(0, c * d, device=z.device), torch.arange((c + 1) * d, n_codes * d, device=z.device)])
        Srr, Src = S[ir][:, ir], S[ir][:, ic]
        A = torch.linalg.solve(Srr + eps * torch.eye(len(ir), device=z.device), Src)
        r.append(torch.trace(Src.T @ A) / torch.trace(S[ic][:, ic]))
    return torch.stack(r).mean()


# ---------------------------------------------------------------------------------------------------------------
# Initialisation of the pole assignment (PCA + varimax on within-class presences)
# ---------------------------------------------------------------------------------------------------------------

def varimax(L: np.ndarray, iters: int = 500, tol: float = 1e-9) -> np.ndarray:
    p, k = L.shape
    R, d = np.eye(k), 0
    for _ in range(iters):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        R = u @ vt
        if s.sum() < d * (1 + tol):
            break
        d = s.sum()
    return L @ R


def pca_varimax_poles(G: np.ndarray, y: np.ndarray, axes: int, multilabel: bool) -> np.ndarray:
    """Training presences [n, U] -> hard pole assignment [U, K, 2]: axis 0 is the first within-class principal
    component, axes 1.. a varimax rotation of the next K - 1 components. Each concept goes to its largest loading,
    the sign picks the pole."""
    if multilabel:
        Gw = G - G.mean(0)
    else:
        Gw = G - np.stack([G[y == k].mean(0) if (y == k).any() else G.mean(0) for k in range(int(y.max()) + 1)])[y]
    Gw = Gw - Gw.mean(0)
    _, sv, vt = np.linalg.svd(Gw, full_matrices=False)
    ev = sv ** 2 / (len(Gw) - 1)
    l0 = vt[0][:, None] * np.sqrt(ev[0])
    rest = Gw - np.outer(Gw @ vt[0], vt[0])
    _, sr, vr = np.linalg.svd(rest, full_matrices=False)
    er = sr ** 2 / (len(rest) - 1)
    L = np.c_[l0, varimax(vr[:axes - 1].T * np.sqrt(er[:axes - 1])[None])]
    U = L.shape[0]
    S = np.zeros((U, axes, 2))
    a = np.abs(L).argmax(1)
    S[np.arange(U), a, (L[np.arange(U), a] < 0).astype(int)] = 1
    return S


def align_poles(P0: np.ndarray, P: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Match the axes of assignment S (positions P) to reference positions P0 (Hungarian on |correlation|) and swap
    the poles of axes that correlate negatively."""
    E = S.shape[1]
    Cm = np.nan_to_num(np.corrcoef(P0.T, P.T)[:E, E:])
    ri, ci = linear_sum_assignment(-np.abs(Cm))
    out = S[:, ci].copy()
    for j, (r_, c_) in enumerate(zip(ri, ci)):
        if Cm[r_, c_] < 0:
            out[:, j] = out[:, j, ::-1]
    return out
