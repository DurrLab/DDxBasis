"""Frozen DINOv3 ViT-B/16 encoder, loaded through the official facebookresearch/dinov3 code.

The DINOv3 weights are distributed by Meta under the DINOv3 License and must be requested from Meta
(https://ai.meta.com/dinov3/ or the gated Hugging Face repository facebook/dinov3-vitb16-pretrain-lvd1689m).
Two weight formats are accepted:

    official .pth     dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth as distributed by Meta
    Hugging Face      a directory with model.safetensors (or the file itself), converted to the official layout here

The model code comes either from a local clone of https://github.com/facebookresearch/dinov3 (``repo``, loaded with
``torch.hub.load(..., source="local")``) or from the installed ``dinov3`` package (``repo=None``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn

N_LAYERS = 12          # ViT-B/16 depth; every layer is read
EMBED_DIM = 768
N_PATCHES = 196        # 224 x 224 input, patch 16


def _hf_to_official(hf: dict) -> dict:
    """Hugging Face DINOv3 ViT state dict -> official dinov3 key names and layout (q / k / v fused into qkv,
    HF omits the key bias that DINOv3 masks to zero)."""
    out, qkv_w, qkv_b = {}, {}, {}
    top = {"embeddings.cls_token": "cls_token", "embeddings.register_tokens": "storage_tokens",
           "embeddings.patch_embeddings.weight": "patch_embed.proj.weight",
           "embeddings.patch_embeddings.bias": "patch_embed.proj.bias",
           "norm.weight": "norm.weight", "norm.bias": "norm.bias"}
    per_block = {"attention.o_proj.weight": "attn.proj.weight", "attention.o_proj.bias": "attn.proj.bias",
                 "layer_scale1.lambda1": "ls1.gamma", "layer_scale2.lambda1": "ls2.gamma",
                 "mlp.up_proj.weight": "mlp.fc1.weight", "mlp.up_proj.bias": "mlp.fc1.bias",
                 "mlp.down_proj.weight": "mlp.fc2.weight", "mlp.down_proj.bias": "mlp.fc2.bias",
                 "norm1.weight": "norm1.weight", "norm1.bias": "norm1.bias",
                 "norm2.weight": "norm2.weight", "norm2.bias": "norm2.bias"}
    for k, v in hf.items():
        if k == "embeddings.mask_token":
            out["mask_token"] = v.view(1, v.shape[-1])
        elif k in top:
            out[top[k]] = v
        else:
            m = re.match(r"layer\.(\d+)\.(.*)$", k)
            if not m:
                continue
            b, rest = int(m.group(1)), m.group(2)
            qkv = re.match(r"attention\.([qkv])_proj\.(weight|bias)$", rest)
            if qkv:
                (qkv_w if qkv.group(2) == "weight" else qkv_b).setdefault(b, {})[qkv.group(1)] = v
            elif rest in per_block:
                out[f"blocks.{b}.{per_block[rest]}"] = v
    for b, p in qkv_w.items():
        out[f"blocks.{b}.attn.qkv.weight"] = torch.cat([p["q"], p["k"], p["v"]], 0)
    for b, p in qkv_b.items():
        out[f"blocks.{b}.attn.qkv.bias"] = torch.cat([p["q"], p.get("k", torch.zeros_like(p["q"])), p["v"]], 0)
    return out


def _read_weights(path: str) -> tuple[dict, bool]:
    """-> (state dict in the official layout, came from Hugging Face)."""
    p = Path(path)
    if p.is_dir():
        p = p / "model.safetensors"
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return _hf_to_official(load_file(str(p))), True
    state = torch.load(p, map_location="cpu", weights_only=True)
    return state.get("model", state), False


def load_dinov3(weights: str, repo: Optional[str] = None) -> nn.Module:
    """Frozen DINOv3 ViT-B/16 in eval mode.

    The model is first built with its random initialisation (``pretrained=False``) and then overwritten by the
    weights. Besides allowing both weight formats, this keeps the global random-number stream identical to the
    runs that produced the released checkpoints (the bottleneck is initialised right after the encoder)."""
    if repo:
        model = torch.hub.load(repo, "dinov3_vitb16", source="local", pretrained=False)
    else:
        from dinov3.hub.backbones import dinov3_vitb16
        model = dinov3_vitb16(pretrained=False)
    state, from_hf = _read_weights(weights)
    res = model.load_state_dict(state, strict=not from_hf)
    if from_hf:   # buffers rebuilt by the constructor, and a norm used only for local crops in SSL training
        allowed = {"rope_embed.periods", "local_cls_norm.weight", "local_cls_norm.bias",
                   *(f"blocks.{i}.attn.qkv.bias_mask" for i in range(model.n_blocks))}
        bad = (set(res.missing_keys) - allowed) | set(res.unexpected_keys)
        if bad:
            raise RuntimeError(f"DINOv3 weights do not match the model: {sorted(bad)}")
    assert model.n_blocks == N_LAYERS and model.embed_dim == EMBED_DIM
    return model.eval().requires_grad_(False)


def layer_tokens(encoder: nn.Module, x: torch.Tensor) -> List[torch.Tensor]:
    """Patch tokens of every layer after the encoder's final LayerNorm: 12 tensors [B, 196, 768]."""
    outs = encoder.get_intermediate_layers(x, n=list(range(N_LAYERS)), return_class_token=True, norm=True)
    return [p for p, _ in outs]
