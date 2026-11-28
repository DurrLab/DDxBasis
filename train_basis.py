#!/usr/bin/env python3
"""Train the concept basis (stage 2) jointly over the bottlenecks of several seeds.

    python train_basis.py --config configs/skin/basis.yaml

Reads the feature caches of ``build_basis_cache.py`` (one per bottleneck seed) and the bottleneck checkpoints
(their class weights), trains one basis per seed with shared prototypes and consensus terms, and writes one
checkpoint holding all bases plus their val / test outputs.
"""

from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ddxbasis.basis import (ConceptBasis, align_poles, class_eta2, covariance_redundancy, entmax15,
                            pca_varimax_poles, standardise, within_class)
from ddxbasis.basis_eval import evaluate_basis, push_prototypes, save_basis
from ddxbasis.config import fill, load_config
from ddxbasis.data import DATASETS


def load_cache(cfg, seed, views, edits, hold, dev):
    """Training views stacked [V + 1, n, U, 134], presences, val / test splits and the recorded edits."""
    d = Path(fill(cfg["cache_dir"], {**cfg, "seed": seed}))
    G = cfg["basis"]["presences"]
    pk = "presence_all" if G > 1 else "presence"
    inp = lambda c: torch.cat([c["tokens"], c["colour"].to(c["tokens"].dtype)], -1)
    tr = [torch.load(d / f"train_view{v}.pt") for v in range(views + 1)]
    out = {"T": torch.stack([inp(t) for t in tr]).to(hold), "G": torch.stack([t[pk] for t in tr]).to(hold),
           "y": tr[0]["targets"].to(dev),
           "colour_mean": tr[0]["colour"].float().flatten(0, 1).mean(0),
           "colour_std": tr[0]["colour"].float().flatten(0, 1).std(0).clamp_min(1e-3)}
    for split in ("val", "test"):
        c = torch.load(d / f"{split}.pt")
        out[split] = {"tokens": inp(c), "presence": c[pk], "logit_sum": c["logit_sum"], "targets": c["targets"]}
    out["edits"] = {}
    for f in edits:
        p = torch.load(d / f"train_edit_{f}.pt")
        out["edits"][f] = {"T": inp(p).to(hold), "G": p[pk].to(hold), "theta": p["theta"].to(dev)}
    return out


def basis_terms(m, o, y, w, K, ML, state):
    """Per-basis loss terms (unweighted) of one batch; o = m(...) outputs, w = loss config."""
    E, C, d = m.E, m.n_codes, m.d
    t = {}
    sst = ((o["Tn"] - o["Tn"].mean(0)) ** 2).mean()
    t["rec"] = ((o["rec"] - o["Tn"]) ** 2).mean() / sst                                     # token reconstruction
    M = o["M"]
    t["support"] = F.relu(w["min_support"] - 1 / (M ** 2).sum(1)).mean()                  # effective members per row
    t["overlap"] = (M @ M.T).fill_diagonal_(0).sum() / max(float(C * C - C), 1.0)
    t["proj_norm"] = (m.code_proj.pow(2).sum((1, 2)).sqrt() / math.sqrt(d)).mean() * 0.1
    t["eta"] = F.relu(class_eta2(o["z"][:, E:], y, K) - w["descriptor_eta_cap"]).sum() / max(m.D, 1)
    zs = standardise(o["z"])
    xc = torch.einsum("bcd,bef->cedf", zs, zs) / len(zs)
    t["xcor"] = (xc.pow(2).mean((2, 3)) * (1 - torch.eye(C, device=zs.device))).sum() / max(float(C * C - C), 1.0)
    t["redundancy"] = covariance_redundancy(o["z"].float(), y, K, state)
    st, lg = o["evidence"].float(), o["logits"].float()
    if ML:                                   # most raised finding (vs the batch mean) against the mean over findings
        kc = (lg - lg.mean(0)).argmax(-1)
        mc = st.gather(2, kc[:, None, None].expand(-1, E, 1))[..., 0] - st.mean(-1)
    else:                                    # predicted class against the runner-up
        top2 = lg.topk(2, -1).indices
        mc = (st.gather(2, top2[:, None, :1].expand(-1, E, 1)) - st.gather(2, top2[:, None, 1:].expand(-1, E, 1)))[..., 0]
    pos = F.relu(mc)
    share = pos / pos.sum(1, keepdim=True).clamp_min(1e-6)                                   # rho_j(x), margin shares
    t["compactness"] = -(share * share.clamp_min(1e-8).log()).sum(1).mean() / math.log(E)
    wv, Yv = o["w"].float(), o["Y"].float()
    zE = torch.einsum("bue,bud->bed", wv, Yv) / wv.sum(1)[..., None].clamp_min(1e-4)          # pole means
    dev2 = ((Yv[:, :, None] - zE[:, None]) ** 2).sum(-1)
    t["coherence"] = ((wv * dev2).sum((0, 1)).div(wv.sum((0, 1)).clamp_min(1e-6))).sum() / (2 * E) \
        / ((Yv - Yv.mean((0, 1))) ** 2).sum(-1).mean().clamp_min(1e-6)
    rel = F.relu(st - st.mean(-1, keepdim=True)).mean(0)                                      # class profiles [K, C]
    pn = F.normalize(rel, dim=-1)
    cs = pn @ pn.T
    t["profile_div"] = (cs - torch.diag(cs.diagonal())).pow(2).sum() / max(E * (E - 1), 1)
    rel_ev = (st - st.mean(-1, keepdim=True)) / st.std().clamp_min(1e-6)
    P = entmax15(m.pole_logits / m.tau).view(-1, E, 2)
    sgn, tot = P[:, :, 0] - P[:, :, 1], P.sum(-1)
    num = torch.einsum("ue,uv,ve->e", sgn, m.within_class_corr, sgn)
    den = torch.einsum("ue,uv,ve->e", tot, m.within_class_corr.abs(), tot).clamp_min(1e-6)
    t["pole"] = -(num / den).sum() / E                                                        # L_pole (S1.3)
    bv = o["positions"].float()
    if ML:
        pc = bv - bv.mean(0)
    else:
        cm = torch.zeros(K, E, device=bv.device).index_add_(0, y, bv) / torch.bincount(y, minlength=K).clamp_min(1)[:, None]
        pc = bv - cm[y]
    pz = (pc - pc.mean(0)) / pc.std(0).clamp_min(1e-4)
    t["volume"] = -torch.logdet(pz.T @ pz / len(pz) + 1e-3 * torch.eye(E, device=pz.device)) / E   # L_vol (S1.1)
    lo, hi = w["balance_range"]
    t["balance"] = F.relu(share.mean(0) - hi).sum() + F.relu(lo - share.mean(0)).sum()      # L_bal (S1.2)
    pos_std = (bv - bv.mean(0)) / bv.std(0).clamp_min(1e-4)
    return t, zs, rel_ev, pos_std


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--config", required=True)
    pa.add_argument("--out", help="output checkpoint (default: config)")
    pa.add_argument("--device", default="cuda")
    a = pa.parse_args()
    cfg = load_config(a.config, out=a.out)
    train(cfg, a.device)


def train(cfg, device="cuda", on_step=None):
    """Train the joint bases of a config. ``on_step(step, logs)`` may return True to stop early."""
    bc, tc, w = cfg["basis"], cfg["train"], cfg["loss"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    dev = torch.device(device)
    seeds = cfg["bottleneck_seeds"]
    S, E, D = len(seeds), bc["axes"], bc["descriptors"]
    edits = bc["anchored_edits"]
    hold = torch.device("cpu") if tc["data_on_cpu"] else dev
    data = [load_cache(cfg, s, cfg["cache"]["augmented_views"], edits, hold, dev) for s in seeds]
    ytr = data[0]["y"]
    ML = DATASETS[cfg["dataset"]].multilabel
    K = len(DATASETS[cfg["dataset"]].classes)
    for d_ in data[1:]:
        assert (d_["y"] == ytr).all(), "all caches must hold the same images in the same order"
    nV, n, U, _ = data[0]["T"].shape
    models = [ConceptBasis(K, E, D, bc["code_dim"], bc["presences"], bc["residual_tokens"], bc["class_prototypes"],
                           bc["code_prototypes"], bc["decoder_hidden"], n_concepts=U).to(dev) for _ in seeds]
    for m, d_, s in zip(models, data, seeds):
        m.colour_mean.copy_(d_["colour_mean"])
        m.colour_std.copy_(d_["colour_std"])
        m.set_bottleneck(torch.load(fill(cfg["bottleneck"], {**cfg, "seed": s}), map_location="cpu",
                                    weights_only=False)["state"])
    P0 = None
    for i, (m, d_) in enumerate(zip(models, data)):        # within-class presence correlation + PCA-varimax start
        Gv = d_["G"][0].float().to(dev)
        Gv = Gv.amax(-1) if Gv.dim() == 3 else Gv
        R = torch.corrcoef(within_class(Gv, d_["y"], K).T).nan_to_num(0)
        R.fill_diagonal_(0)
        m.within_class_corr.copy_(R)
        Gn = d_["G"][0].float()
        Gn = (Gn.amax(-1) if Gn.dim() == 3 else Gn).cpu().numpy().astype(np.float64)
        Sp = pca_varimax_poles(Gn, d_["y"].cpu().numpy(), E, ML)
        Pp = Gn @ (Sp[:, :, 0] - Sp[:, :, 1])
        if i == 0:
            P0 = Pp
        else:
            Sp = align_poles(P0, Pp, Sp)
        with torch.no_grad():
            m.pole_logits.copy_(torch.randn_like(m.pole_logits) * 0.1 + bc["init_weight"]
                                * torch.tensor(Sp.reshape(U, -1), dtype=m.pole_logits.dtype, device=dev).view_as(m.pole_logits))
    with torch.no_grad():                                  # exactness on the validation set
        v = data[0]["val"]
        lg = torch.cat([models[0](v["tokens"][i:i + 512].to(dev), v["presence"][i:i + 512].to(dev))["logits"]
                        for i in range(0, len(v["targets"]), 512)]).cpu()
        print(f"exactness (val): max |basis logits - bottleneck logit sum| {float((lg - v['logit_sum'].float()).abs().max()):.3f}",
              flush=True)
    th_sd = {f: data[0]["edits"][f]["theta"].std(0).clamp_min(1e-4) for f in edits}
    anchors = nn.ModuleDict({f: nn.Linear(bc["code_dim"], data[0]["edits"][f]["theta"].size(1)) for f in edits}).to(dev)
    for m in models[1:]:                                   # prototypes are shared by all bases
        m.code_prototypes = models[0].code_prototypes
        if m.Pc:
            m.class_prototypes = models[0].class_prototypes
    net = nn.ModuleList(models + [anchors])
    params = list({id(p): p for p in net.parameters()}.values())
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = tc["epochs"] * (n // tc["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=steps, pct_start=0.1)
    states, step = [{} for _ in models], 0
    bs = tc["batch_size"]
    for ep in range(1, tc["epochs"] + 1):
        tau = bc["temperature_min"] ** min((ep - 1) / max(0.8 * tc["epochs"], 1), 1.0)   # geometric, 1 -> tau_min
        for m in models:
            m.tau = tau
        net.train()
        t0, agg = time.time(), {}
        perm = torch.randperm(n, device=dev)
        for i in range(n // bs):
            idx = perm[i * bs:(i + 1) * bs]
            v = torch.randint(nV, (len(idx),), device=dev)          # one random view per image, same for all bases
            y = ytr[idx]
            loss, terms, zs_all, rel_all, pos_all = 0.0, {}, [], [], []
            vh, ih = v.to(data[0]["T"].device), idx.to(data[0]["T"].device)
            for m, d_, st_ in zip(models, data, states):
                o = m(d_["T"][vh, ih].to(dev), d_["G"][vh, ih].to(dev), drop=tc["code_dropout"],
                      res_drop=tc["residual_dropout"])
                t, zs, rel, pos = basis_terms(m, o, y, w, K, ML, st_)
                zs_all.append(zs), rel_all.append(rel), pos_all.append(pos)
                t["anchor_eq"], t["anchor_inv"] = torch.zeros((), device=dev), torch.zeros((), device=dev)
                i0 = idx.to(d_["T"].device)                         # descriptor j follows its own edit only
                z0 = m(d_["T"][0, i0].to(dev), d_["G"][0, i0].to(dev))["z"]
                zvar = z0[:, E:E + D].var(0).sum(-1).detach().clamp_min(1e-6)
                for j, f in enumerate(edits):
                    pf = d_["edits"][f]
                    dz = m(pf["T"][i0].to(dev), pf["G"][i0].to(dev))["z"][:, E:E + D] - z0[:, E:E + D]
                    t["anchor_eq"] = t["anchor_eq"] + F.mse_loss(anchors[f](dz[:, j]), pf["theta"][idx] / th_sd[f]) / len(edits)
                    oth = [k for k in range(D) if k != j]
                    t["anchor_inv"] = t["anchor_inv"] + (dz[:, oth].pow(2).sum(-1).mean(0) / zvar[oth]).mean() / len(edits)
                if m.Pc:                                            # class prototypes of the axis codes
                    dE = ((o["z"][:, :E, None, None] - m.class_prototypes[None]) ** 2).sum(-1).min(-1).values / m.d
                    own = dE[torch.arange(len(y)), :, y]
                    oth_ = dE.masked_fill(F.one_hot(y, K).bool()[:, None], float("inf")).min(-1).values
                    clu = own.mean() + w["prototype_separation"] * F.relu(own - oth_ + 1.0).mean()
                    zD, pD = o["z"][:, E:], m.code_prototypes[:D]
                else:
                    zD, pD = o["z"], m.code_prototypes
                clu = (clu if m.Pc else 0) + ((zD[:, :, None] - pD[None]) ** 2).sum(-1).min(-1).values.mean() / m.d
                off = ~torch.eye(pD.size(1), dtype=torch.bool, device=dev)
                pdist = (pD[:, :, None] - pD[:, None]).pow(2).sum(-1).add(1e-6).sqrt()
                t["prototype"] = clu + F.relu(1.0 - pdist[:, off]).mean()
                t["residual_eta"] = F.relu(class_eta2(o["r"], y, K) - w["residual_eta_cap"]).mean()
                basis = w["compactness"] * t["compactness"] + w["coherence"] * t["coherence"] \
                    + w["profile_diversity"] * t["profile_div"] + w["pole"] * t["pole"] + w["volume"] * t["volume"] \
                    + w["balance"] * t["balance"]
                loss = loss + (w["reconstruction"] * t["rec"] + w["support"] * t["support"] + w["overlap"] * t["overlap"]
                               + w["projection_sparsity"] * t["proj_norm"] + w["eta"] * (t["eta"] + t["residual_eta"])
                               + w["cross_correlation"] * t["xcor"] + w["prototype"] * t["prototype"]
                               + w["redundancy"] * t["redundancy"]
                               + w["anchor"] * (t["anchor_eq"] + w["anchor_invariance"] * t["anchor_inv"]) + basis) / S
                for k, v_ in t.items():
                    terms[k] = terms.get(k, 0.0) + v_ / S
            npair = S * (S - 1) / 2                                 # consensus across the bases (same images)
            terms["consensus_codes"] = sum(((za - zb) ** 2).mean() for za, zb in itertools.combinations(zs_all, 2)) / npair
            loss = loss + w["consensus_codes"] * terms["consensus_codes"]
            terms["consensus_evidence"] = sum(((ra - rb) ** 2).mean() for ra, rb in itertools.combinations(rel_all, 2)) / npair
            loss = loss + w["consensus_evidence"] * terms["consensus_evidence"]
            terms["consensus_positions"] = sum((1 - (pa_ * pb_).mean(0)).mean()
                                               for pa_, pb_ in itertools.combinations(pos_all, 2)) / npair
            loss = loss + w["consensus_positions"] * terms["consensus_positions"]
            if not torch.isfinite(loss):
                print(f"non-finite loss at epoch {ep} step {i}, skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
                print(f"non-finite gradient at epoch {ep} step {i}, skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            terms["loss"] = loss
            for k, v_ in terms.items():
                agg[k] = agg.get(k, 0.0) + float(v_)
            if on_step is not None and on_step(step, terms):
                return models, data
        if ep % 10 == 0 or ep == tc["epochs"]:
            rs = [evaluate_basis(m, d_["val"], dev, ML) for m, d_ in zip(models, data)]
            print(f"[{ep}/{tc['epochs']}] " + " ".join(f"{k}={v_ / (n // bs):.3f}" for k, v_ in agg.items())
                  + " | val " + "/".join(f"{r['score']:.1f}" for r in rs) + f" ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad():                                  # bake the final temperature into the assignment
        for m in models:
            m.pole_logits.div_(m.tau)
            m.tau = 1.0
    net.eval()
    push = push_prototypes(models[0], data[0], ytr, dev)
    out = fill(cfg["out"], cfg)
    results = {s: {sp: evaluate_basis(m, d_[sp], dev, ML, full=True) for sp in ("val", "test")}
               for s, m, d_ in zip(seeds, models, data)}
    save_basis(out, models, seeds, cfg, DATASETS[cfg["dataset"]].classes, push, results)
    for s in seeds:
        r = results[s]
        print(f"seed {s}: val {r['val']['score']:.2f} (bottleneck {r['val']['bottleneck_score']:.2f}) "
              f"test {r['test']['score']:.2f} (bottleneck {r['test']['bottleneck_score']:.2f}) "
              f"token R2 {r['val']['token_r2']:.3f} exactness {r['test']['max_abs_logit_diff']:.4f}", flush=True)
    print(f"saved {out}")
    return models, data


if __name__ == "__main__":
    main()
