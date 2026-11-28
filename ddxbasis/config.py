"""YAML configs and checkpoint files."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

CHECKPOINT_FORMAT = "ddxbasis-concept-bottleneck-1"


def load_config(path: str, **overrides) -> Dict[str, Any]:
    """Read a YAML config. ``overrides`` set top-level keys (``None`` values are ignored)."""
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def fill(template: str, cfg: Dict[str, Any]) -> str:
    """'outputs/{dataset}/bottleneck_phase1_seed{seed}.pt' -> the path for this config."""
    return template.format(dataset=cfg["dataset"], seed=cfg["seed"])


def save_bottleneck(path: str, model, cfg: Dict[str, Any], classes, inference_only: bool = False) -> None:
    """Checkpoint = config + class names + state dict. ``inference_only`` drops the reconstruction decoders and,
    for a phase-2 model, the auxiliary linear heads."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if inference_only:
        drop = ("decoders.",) + (("linear_heads.",) if model.G else ())
        state = {k: v for k, v in state.items() if not k.startswith(drop)}
    cfg = copy.deepcopy(cfg)
    for k in ("data_root", "encoder_weights", "encoder_repo", "init_from", "out"):
        cfg.pop(k, None)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": CHECKPOINT_FORMAT, "config": cfg, "classes": list(classes),
                "inference_only": inference_only, "state": state}, path)


def save_folder(folder: str, ck: dict, extra: dict) -> None:
    """Hugging Face style folder: model.safetensors (all tensors, flat keys) + config.json (everything else)."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors = ck["state"] if "state" in ck else {f"seed{s}.{k}": v for s, st in ck["states"].items() for k, v in st.items()}
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / "model.safetensors"))
    meta = {k: v for k, v in ck.items() if k not in ("state", "states")}
    meta.update(extra)
    (folder / "config.json").write_text(json.dumps(meta, indent=1))


def read_checkpoint(path: str) -> dict:
    """A .pt checkpoint or a folder written by ``save_folder`` -> checkpoint dict."""
    p = Path(path)
    if not p.is_dir():
        return torch.load(p, map_location="cpu", weights_only=False)
    from safetensors.torch import load_file
    ck = json.loads((p / "config.json").read_text())
    tensors = load_file(str(p / "model.safetensors"))
    if "seeds" in ck:
        ck["states"] = {s: {k.split(".", 1)[1]: v for k, v in tensors.items() if k.startswith(f"seed{s}.")}
                        for s in ck["seeds"]}
    else:
        ck["state"] = tensors
    return ck


def load_bottleneck(path: str, device="cpu"):
    """-> (ConceptBottleneck in eval mode, checkpoint dict) from a .pt file or an exported folder. Loads strictly."""
    from .model import ConceptBottleneck
    ck = read_checkpoint(path)
    assert ck.get("format") == CHECKPOINT_FORMAT, f"{path} is not a concept-bottleneck checkpoint"
    m = ck["config"]["model"]
    full = not ck["inference_only"]
    model = ConceptBottleneck(len(ck["classes"]), m["slots"], m["dim"], m["presences"],
                              decoders=full, heads=full or not m["presences"])
    model.load_state_dict(ck["state"], strict=True)
    return model.to(device).eval(), ck
