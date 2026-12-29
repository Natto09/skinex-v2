"""Training configuration: a YAML file + optional `--set key=value` overrides."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import yaml

from skinex.data.taxonomy import CLASSES


@dataclass
class TrainConfig:
    name: str = "run"
    model: str = "convnextv2_base.fcmae_ft_in22k_in1k_384"  # any timm model name
    pretrained: bool = True
    img_size: int = 384
    batch_size: int = 24            # per GPU
    grad_accum: int = 1
    accum_scale: int = 1            # x grad_accum: one GPU doing the work of N (same effective batch)
    epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    drop_path: float = 0.2
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5  # 0 = no weighting, 1 = full inverse frequency
    balanced_sampling: float = 0.0   # >0: each epoch re-draws images, class c ∝ n_c^(1-power)
    ema_decay: float = 0.999
    grad_checkpointing: bool = False
    auto_checkpointing: bool = True  # 1 GPU: switch checkpointing off when memory allows (faster)
    channels_last: bool = True       # faster convolutions on the GPU
    patience: int = 8                # early stop after N epochs without val improvement
    split: str = "data/splits/split_v1.csv"
    val_fold: int = 0
    num_workers: int = 8
    seed: int = 42
    init_from: Optional[str] = None  # warm-start: checkpoint of the current champion
    max_train_images: int = 0        # >0: class-balanced subsample (screening runs / tests)
    subsample_keep_skin: List[str] = field(default_factory=lambda: ["dark(V-VI)"])  # never cut
    out_dir: str = "outputs/runs"
    tta: List[str] = None            # test-time augmentation views
    # extra heads (multi-task). 0 switches a head's loss off.
    loss_ovr: float = 0.3            # one-vs-rest "is it disease X?" per disease
    loss_mal: float = 0.3            # malignant vs benign
    loss_attr: float = 0.3           # dermoscopic features (ISIC 2018 Task 2)
    # pair expert: train / select only on these classes, e.g. [MEL, NV]
    train_classes: Optional[List[str]] = None
    weak_labels: bool = True          # also train the malignant head on "Benign"/"Malignant"-only images
    require_gpu: bool = True          # refuse to train on CPU (a silent CPU fallback took 15 h for < 1 epoch)
    log_every: int = 200              # progress line every N training steps (0 = off)

    def __post_init__(self) -> None:
        if self.tta is None:
            self.tta = ["none", "hflip", "vflip", "hvflip"]

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    def to_dict(self) -> dict:
        return asdict(self)


LIST_KEYS = {"tta", "train_classes", "subsample_keep_skin"}


TTA_VIEWS = {"none", "hflip", "vflip", "hvflip"}


def _coerce(value: str, current, key: str = ""):
    if key == "tta":   # "none" is a view name here (no flip), never "no list"
        return [v for v in value.split(",") if v]
    if key in LIST_KEYS:
        return None if value.lower() in ("none", "null", "") else value.split(",")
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
        setattr(cfg, key, _coerce(value, getattr(cfg, key), key))
    if not cfg.tta or set(cfg.tta) - TTA_VIEWS:
        raise ValueError(f"tta must be a list of {sorted(TTA_VIEWS)}, got {cfg.tta}")
    bad = set(cfg.train_classes or []) - set(CLASSES)
    if bad:
        raise ValueError(f"train_classes not in taxonomy: {sorted(bad)}")
    return cfg
