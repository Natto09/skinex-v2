"""Create a timm model and warm-start it from an earlier SKINEX checkpoint."""
from __future__ import annotations

from typing import List, Tuple

import timm
import torch

from skinex.data.taxonomy import CLASSES


def create_model(name: str, pretrained: bool, drop_path: float, img_size: int,
                 grad_checkpointing: bool = False) -> torch.nn.Module:
    kwargs = {"num_classes": len(CLASSES), "drop_path_rate": drop_path}
    if any(k in name for k in ("vit_", "eva", "deit", "beit")):
        kwargs["img_size"] = img_size  # ViTs: resize position embeddings to our size
    model = timm.create_model(name, pretrained=pretrained, **kwargs)
    if grad_checkpointing:
        model.set_grad_checkpointing(True)
    return model


def data_stats(model: torch.nn.Module) -> Tuple[tuple, tuple]:
    cfg = timm.data.resolve_data_config({}, model=model)
    return cfg["mean"], cfg["std"]


def load_checkpoint_weights(model: torch.nn.Module, ckpt_path: str) -> List[str]:
    """Warm-start from a SKINEX checkpoint (prefers its EMA weights).

    The backbone must match exactly. The classifier is matched BY CLASS NAME, so a
    champion trained with an older/smaller class list still transfers: known classes
    keep their learned rows, new classes start from fresh rows. Returns notes.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt.get("ema") or ckpt["model"]
    old_classes = ckpt.get("classes", CLASSES)
    own = model.state_dict()
    head = model.pretrained_cfg.get("classifier", "head")
    notes, new_state = [], {}
    for k, v in state.items():
        if k not in own:
            raise KeyError(f"checkpoint key {k!r} not in model — different architecture?")
        if v.shape == own[k].shape and list(old_classes) == list(CLASSES):
            new_state[k] = v
        elif k.startswith(head):
            t = own[k].clone()
            for i, c in enumerate(CLASSES):
                if c in old_classes:
                    t[i] = v[list(old_classes).index(c)]
            new_state[k] = t
            notes.append(f"{k}: mapped {sum(c in old_classes for c in CLASSES)}/{len(CLASSES)} classes")
        elif v.shape == own[k].shape:
            new_state[k] = v
        else:
            raise ValueError(f"shape mismatch for {k}: {tuple(v.shape)} vs {tuple(own[k].shape)}")
    missing = set(own) - set(new_state)
    if missing:
        raise KeyError(f"checkpoint is missing {len(missing)} keys, e.g. {sorted(missing)[:3]}")
    model.load_state_dict(new_state)
    return notes
