"""Training configuration: a YAML file + optional `--set key=value` overrides."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class TrainConfig:
    name: str = "run"
    model: str = "convnextv2_base.fcmae_ft_in22k_in1k_384"  # any timm model name
    pretrained: bool = True
    img_size: int = 384
    batch_size: int = 24            # per GPU
    grad_accum: int = 1
    epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    drop_path: float = 0.2
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5  # 0 = no weighting, 1 = full inverse frequency
    ema_decay: float = 0.999
    grad_checkpointing: bool = False
    patience: int = 8                # early stop after N epochs without val improvement
    split: str = "data/splits/split_v1.csv"
    val_fold: int = 0
    num_workers: int = 8
    seed: int = 42
    init_from: Optional[str] = None  # warm-start: checkpoint of the current champion
    max_train_images: int = 0        # >0: subsample (quick screening runs / tests)
    out_dir: str = "outputs/runs"
    tta: List[str] = None            # test-time augmentation views

    def __post_init__(self) -> None:
        if self.tta is None:
            self.tta = ["none", "hflip", "vflip", "hvflip"]

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    def to_dict(self) -> dict:
        return asdict(self)


def _coerce(value: str, current):
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if value.lower() in ("none", "null"):
        return None
    return value


def load_config(path: Optional[str], overrides: Optional[List[str]] = None) -> TrainConfig:
    data = {}
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = TrainConfig(**data)
    for item in overrides or []:
        key, _, value = item.partition("=")
        if key not in known:
            raise ValueError(f"unknown config key in --set: {key}")
        setattr(cfg, key, _coerce(value, getattr(cfg, key)))
    return cfg
