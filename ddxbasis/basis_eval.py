"""Evaluation, prototype push and checkpoint files of the concept basis."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .basis import ConceptBasis
from .evaluation import balanced_accuracy, macro_auroc

BASIS_FORMAT = "ddxbasis-concept-basis-1"
CHUNK = 512


def task_score(logits: np.ndarray, y: np.ndarray) -> float:
    """balanced accuracy (single-label) or macro AUROC over all findings (multi-label), in %."""
    if np.ndim(y) == 2:
        return macro_auroc(logits, y)
    return balanced_accuracy(logits.argmax(1), y, logits.shape[1])


@torch.no_grad()
def basis_outputs(model: ConceptBasis, tokens: torch.Tensor, presence: torch.Tensor, device) -> Dict[str, torch.Tensor]:
    """Run a basis over cached features in chunks -> logits [n, C], evidence [n, K, C], positions [n, K], z."""
    model.eval()
    out = {"logits": [], "evidence": [], "positions": [], "z": []}
    for i in range(0, len(tokens), CHUNK):
        o = model(tokens[i:i + CHUNK].to(device), presence[i:i + CHUNK].to(device))
        for k in out:
            out[k].append(o[k].float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def evaluate_basis(model: ConceptBasis, split: dict, device, multilabel: bool, full: bool = False) -> dict:
    """Scores of a basis on a cached split {tokens, presence, logit_sum, targets}:
        score / bottleneck_score   task score of the basis logits and of the bottleneck logit sum
        max_abs_logit_diff         exactness, max |basis logits - bottleneck logit sum|
        token_r2 / token_r2_codes  R^2 of the decoded concept tokens (with / without the residual)
        axes_for_80pct_margin      median number of axes holding 80% of the decision margin (full only)
    With ``full`` the per-image logits, evidence, positions and codes are returned as arrays too."""
    was = model.training
    model.eval()
    T, G, Lt, y = split["tokens"], split["presence"], split["logit_sum"].float(), split["targets"].numpy()
    LG, ST, POS, Z, sse, sse_c, s1, s2 = [], [], [], [], 0.0, 0.0, 0.0, 0.0
    for i in range(0, len(T), CHUNK):
        t_, g_ = T[i:i + CHUNK].to(device), G[i:i + CHUNK].to(device)
        o = model(t_, g_)
        LG.append(o["logits"].float().cpu()), ST.append(o["evidence"].float().cpu())
        POS.append(o["positions"].float().cpu()), Z.append(o["z"].float().cpu())
        tn = o["Tn"].double()
        s1 = s1 + tn.sum(0)
        s2 += float((tn ** 2).sum())
        sse += float(((o["rec"].double() - tn) ** 2).sum())
        if model.R:
            sse_c += float(((model(t_, g_, res_off=True)["rec"].double() - tn) ** 2).sum())
    lg = torch.cat(LG).numpy()
    sst = s2 - float((s1 ** 2).sum()) / len(T)
    r = {"score": task_score(lg, y), "bottleneck_score": task_score(Lt.numpy(), y),
         "max_abs_logit_diff": float(np.abs(lg - Lt.numpy()).max()),
         "token_r2": 1 - sse / sst, "token_r2_codes": 1 - (sse_c if model.R else sse) / sst}
    if not multilabel:
        r["argmax_agreement"] = float((lg.argmax(1) == Lt.numpy().argmax(1)).mean())
    if full:
        st = torch.cat(ST).numpy().transpose(0, 2, 1)                          # [n, C, K]
        if multilabel:
            pk = (lg - lg.mean(0)).argmax(1)
            pos = np.clip(st[np.arange(len(y)), pk] - st.mean(1), 0, None)
        else:
            pk = lg.argmax(1)
            other = np.where(np.arange(lg.shape[1])[None] == pk[:, None], -np.inf, lg).argmax(1)
            pos = np.clip(st[np.arange(len(y)), pk] - st[np.arange(len(y)), other], 0, None)
        srt = -np.sort(-pos, 1)
        cum = np.cumsum(srt, 1) / srt.sum(1, keepdims=True).clip(1e-9)
        r["axes_for_80pct_margin"] = float(np.median((cum < 0.8).sum(1) + 1))
        r["arrays"] = {"logits": lg, "evidence": st.transpose(0, 2, 1), "positions": torch.cat(POS).numpy(),
                       "codes": torch.cat(Z).numpy()}
    model.train(was)
    return r


@torch.no_grad()
def push_prototypes(model: ConceptBasis, data: dict, y: torch.Tensor, device) -> Dict[str, List]:
    """Move every prototype onto the nearest code of a clean training image (view 0) and return the image
    indices: per class for the axis prototypes, then the descriptor prototypes."""
    model.eval()
    T, G = data["T"][0], data["G"][0]
    Z = torch.cat([model(T[i:i + CHUNK].to(device), G[i:i + CHUNK].to(device))["z"] for i in range(0, len(T), CHUNK)])
    E, push = model.E, {}
    if model.Pc:
        for k in range(model.C):
            ik = torch.where(y == k)[0]
            dk = ((Z[ik, :E, None] - model.class_prototypes[None, :, k]) ** 2).sum(-1)       # [n_k, K, Pc]
            j = dk.argmin(0)
            model.class_prototypes[:, k].copy_(Z[ik[j], torch.arange(E, device=device)[:, None]])
            push[f"axis_class{k}"] = ik[j].cpu().numpy().tolist()
        zD = Z[:, E:]
    else:
        zD = Z
    dd = ((zD[:, :, None] - model.code_prototypes[: zD.size(1)][None]) ** 2).sum(-1)
    j = dd.argmin(0)
    model.code_prototypes[: zD.size(1)].copy_(zD[j, torch.arange(zD.size(1), device=device)[:, None]])
    push["descriptors" if model.Pc else "codes"] = j.cpu().numpy().tolist()
    return push


def save_basis(path: str, models, seeds, cfg: dict, classes, push: dict, results: dict) -> None:
    """One file with the bases of all bottleneck seeds (shared prototypes are stored in each)."""
    cfg = copy.deepcopy(cfg)
    for k in ("data_root", "encoder_weights", "encoder_repo", "out", "cache_dir", "bottleneck"):
        cfg.pop(k, None)
    summary = {s: {sp: {k: v for k, v in r.items() if k != "arrays"} for sp, r in res.items()} for s, res in results.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": BASIS_FORMAT, "config": cfg, "classes": list(classes), "seeds": list(seeds),
                "states": {s: {k: v.detach().cpu() for k, v in m.state_dict().items()} for s, m in zip(seeds, models)},
                "push": push, "results": summary}, path)
    arrays = {f"seed{s}_{sp}_{k}": v for s, res in results.items() for sp, r in res.items()
              for k, v in r.get("arrays", {}).items()}
    if arrays:
        np.savez(str(path).replace(".pt", "_outputs.npz"), **arrays)


def build_basis(cfg_basis: dict, n_classes: int) -> ConceptBasis:
    b = cfg_basis
    return ConceptBasis(n_classes, b["axes"], b["descriptors"], b["code_dim"], b["presences"], b["residual_tokens"],
                        b["class_prototypes"], b["code_prototypes"], b["decoder_hidden"])


def load_basis(path: str, seed: int = None, device="cpu"):
    """-> (basis of one bottleneck seed in eval mode, checkpoint). Default: the first seed."""
    from .config import read_checkpoint
    ck = read_checkpoint(path)
    assert ck.get("format") == BASIS_FORMAT, f"{path} is not a concept-basis checkpoint"
    seed = ck["seeds"][0] if seed is None else seed
    m = build_basis(ck["config"]["basis"], len(ck["classes"]))
    m.load_state_dict(ck["states"][seed], strict=True)
    return m.to(device).eval(), ck
