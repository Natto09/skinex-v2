"""PyTorch dataset over the frozen split file, with on-the-fly augmentation."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from skinex.data.taxonomy import CLASSES

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def train_transform(size: int, mean: Sequence[float], std: Sequence[float]) -> T.Compose:
    """Random every epoch -> replaces the old 1M / 6M pre-augmented folders."""
    return T.Compose([
        T.ToImage(),
        T.RandomRotation(180),                      # lesions have no "up"
        T.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.75, 1.33), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.15),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean, std),
    ])


def eval_transform(size: int, mean: Sequence[float], std: Sequence[float]) -> T.Compose:
    return T.Compose([
        T.ToImage(),
        T.Resize(size, antialias=True),
        T.CenterCrop(size),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean, std),
    ])


def load_split(split_csv: str, root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / split_csv, low_memory=False)
    df = df[df.label.isin(CLASSES)].reset_index(drop=True)
    df["y"] = df.label.map(CLASS_TO_IDX).astype(int)
    if "skin_group" not in df:
        df["skin_group"] = "unknown"
    df["skin_group"] = df.skin_group.fillna("unknown")
    return df


def select(df: pd.DataFrame, part: str, val_fold: int) -> pd.DataFrame:
    """part: train | val | test | external_test"""
    if part == "train":
        out = df[(df.split == "train") & (df.fold != val_fold)]
    elif part == "val":
        out = df[(df.split == "train") & (df.fold == val_fold)]
    else:
        out = df[df.split == part]
    return out.reset_index(drop=True)


class SkinDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, transform) -> None:
        self.paths = [str(root / p) for p in df.path]
        self.y = torch.as_tensor(df.y.values, dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.y[i], i


def class_weights(labels: Sequence[int], power: float, n_classes: int = len(CLASSES),
                  device: Optional[torch.device] = None) -> torch.Tensor:
    """w_c ∝ (1 / n_c) ** power, normalised to mean 1. Classes with 0 images get weight 0."""
    counts = torch.bincount(torch.as_tensor(list(labels)), minlength=n_classes).float()
    w = torch.where(counts > 0, counts.clamp(min=1) ** -power, torch.zeros_like(counts))
    w = w / w[counts > 0].mean()
    return w.to(device) if device is not None else w
