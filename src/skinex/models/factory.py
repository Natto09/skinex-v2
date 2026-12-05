"""SKINEX network: one timm backbone + several heads, and warm-start from a checkpoint.

Heads (all on the same pooled backbone features):
    cls   10-way softmax — the main diagnosis
    ovr   10 one-vs-rest sigmoids — "how much does this look like disease X", per disease.
          Low for every disease = the image fits nothing we know -> "not sure, see a doctor"
    mal   1 sigmoid — malignant vs benign
    attr  5 sigmoids — dermoscopic features (ISIC 2018 Task 2), for the doctor report
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import timm
import torch
from torch import nn

from skinex.data.taxonomy import ATTRIBUTES, CLASSES

CLASS_HEADS = ("cls.", "ovr.")  # rows indexed by class -> remapped by class name on warm-start


class SkinexNet(nn.Module):
    def __init__(self, backbone: nn.Module, head_dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = backbone
        self.pretrained_cfg = backbone.pretrained_cfg
        d = backbone.num_features
        self.drop = nn.Dropout(head_dropout)
        self.cls = nn.Linear(d, len(CLASSES))
        self.ovr = nn.Linear(d, len(CLASSES))
        self.mal = nn.Linear(d, 1)
        self.attr = nn.Linear(d, len(ATTRIBUTES))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.drop(self.backbone(x))
        return {"cls": self.cls(f), "ovr": self.ovr(f), "mal": self.mal(f).squeeze(1),
                "attr": self.attr(f)}


def create_model(name: str, pretrained: bool, drop_path: float, img_size: int,
                 grad_checkpointing: bool = False) -> SkinexNet:
    kwargs = {"num_classes": 0, "drop_path_rate": drop_path}  # 0 -> backbone returns features
    if any(k in name for k in ("vit_", "eva", "deit", "beit")):
        kwargs["img_size"] = img_size  # ViTs: resize position embeddings to our size
    backbone = timm.create_model(name, pretrained=pretrained, **kwargs)
    if grad_checkpointing:
        backbone.set_grad_checkpointing(True)
    return SkinexNet(backbone)


def data_stats(model: nn.Module) -> Tuple[tuple, tuple]:
    cfg = timm.data.resolve_data_config({}, model=getattr(model, "backbone", model))
    return cfg["mean"], cfg["std"]


def load_checkpoint_weights(model: nn.Module, ckpt_path: str) -> List[str]:
    """Warm-start from a SKINEX checkpoint (prefers its EMA weights).

    The backbone must match exactly. Class-indexed heads are matched BY CLASS NAME, so a
    champion trained with an older/smaller class list still transfers: known classes
    keep their learned rows, new classes start from fresh rows. Returns notes.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt.get("ema") or ckpt["model"]
    old_classes = list(ckpt.get("classes", CLASSES))
    own = model.state_dict()
    notes, new_state = [], {}
    for k, v in state.items():
        if k not in own:
            raise KeyError(f"checkpoint key {k!r} not in model — different architecture?")
        if k.startswith(CLASS_HEADS) and old_classes != CLASSES:
            t = own[k].clone()
            for i, c in enumerate(CLASSES):
                if c in old_classes:
                    t[i] = v[old_classes.index(c)]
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
