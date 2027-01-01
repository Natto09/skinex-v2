"""PyTorch dataset over the frozen split file, with on-the-fly augmentation."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2 as T

from skinex.data.taxonomy import ATTRIBUTES, CLASSES, EVAL_PARTS, WEAK_LABELS, is_malignant_label

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
ATTR_FILE = "data/raw/isic2018_task2/attributes.csv"   # written by scripts/07_isic2018_attributes.py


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


def load_split(split_csv: str, root: Path, weak_labels: bool = True) -> pd.DataFrame:
    """y = class index, or -1 for a weak label ("Benign" / "Malignant" only);
    mal = target for the malignant head."""
    df = pd.read_csv(root / split_csv, low_memory=False)
    keep = set(CLASSES) | (set(WEAK_LABELS) if weak_labels else set())
    df = df[df.label.isin(keep)].reset_index(drop=True)
    df["y"] = df.label.map(CLASS_TO_IDX).fillna(-1).astype(int)
    df["mal"] = df.label.map(is_malignant_label).astype(float)
    if "skin_group" not in df:
        df["skin_group"] = "unknown"
    df["skin_group"] = df.skin_group.fillna("unknown")
    cols = [f"attr_{a}" for a in ATTRIBUTES]
    af = root / ATTR_FILE
    if af.exists() and "source_id" in df:
        att = pd.read_csv(af).rename(columns={a: f"attr_{a}" for a in ATTRIBUTES})
        df = df.drop(columns=[c for c in cols if c in df]).merge(
            att[["isic_id"] + cols], left_on="source_id", right_on="isic_id", how="left"
        ).drop(columns="isic_id")
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


def select(df: pd.DataFrame, part: str, val_fold: int) -> pd.DataFrame:
    """part: train or one of EVAL_PARTS. Weak-label images are only used for
    training; every evaluation part holds 10-class labelled images only."""
    if part == "train":
        return df[(df.split == "train") & (df.fold != val_fold)].reset_index(drop=True)
    df = df[df.y >= 0]
    if part == "val":
        out = df[(df.split == "train") & (df.fold == val_fold)]
    else:
        out = df[df.split == part]
    return out.reset_index(drop=True)


class SkinDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, transform) -> None:
        self.paths = [str(root / p) for p in df.path]
        self.y = torch.tensor(df.y.values, dtype=torch.long)
        self.mal = torch.tensor(df.mal.values, dtype=torch.float32)
        a = df[[f"attr_{x}" for x in ATTRIBUTES]].to_numpy(dtype=np.float32)
        self.attr_mask = torch.as_tensor(~np.isnan(a), dtype=torch.float32)  # 1 = label known
        self.attr = torch.as_tensor(np.nan_to_num(a), dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, ...]:
        """-> image, class index (-1 = weak label), malignant target, attribute labels (5),
        attribute known-mask (5)"""
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.y[i], self.mal[i], self.attr[i], self.attr_mask[i]


def balanced_subsample(df: pd.DataFrame, n: int, seed: int,
                       keep_skin: Sequence[str] = ()) -> pd.DataFrame:
    """About n rows, keeping every image of the rare classes: each class (weak labels,
    y = -1, count as one) is capped at the same number, chosen so the total is <= n.
    A plain random sample would cut DF / VASC / OMAL as hard as NV.
    Rows whose skin_group is in keep_skin are always kept and use up part of n first
    (so their class can end up above the cap)."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    kept = df.skin_group.isin(list(keep_skin)) if keep_skin and "skin_group" in df else \
        pd.Series(False, index=df.index)
    if kept.sum() >= n:
        raise ValueError(f"max_train_images={n} leaves no room: {int(kept.sum())} images are "
                         f"always kept (skin {list(keep_skin)}); raise it or set "
                         "subsample_keep_skin=none")
    rest = df[~kept]
    budget = n - int(kept.sum())
    sizes = rest.y.value_counts()
    lo, hi = 0, int(sizes.max()) if len(sizes) else 0
    while lo < hi:                       # largest cap with sum(min(size, cap)) <= budget
        mid = (lo + hi + 1) // 2
        if int(np.minimum(sizes, mid).sum()) <= budget:
            lo = mid
        else:
            hi = mid - 1
    parts = [g if len(g) <= lo else g.sample(lo, random_state=seed)
             for _, g in rest.groupby("y")]
    return pd.concat([df[kept], *parts]).sample(frac=1, random_state=seed).reset_index(drop=True)


class BalancedSampler(Sampler):
    """Draw each epoch's images with replacement so class c is picked with total weight
    proportional to n_c ** (1 - power): power 0 = as the data is, 1 = every class equally,
    0.5 = in between (rare classes seen much more often, NV much less, little overfitting
    from repeating a few hundred rare images). Weak labels (y = -1) count as one class.
    Works with DDP: every rank draws the same list (same seed + epoch) and takes its share."""

    def __init__(self, y: Sequence[int], power: float, rank: int = 0, world: int = 1,
                 seed: int = 0) -> None:
        y = np.asarray(y)
        _, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
        w = counts[inv].astype(np.float64) ** -power
        self.p = w / w.sum()
        self.rank, self.world, self.seed, self.epoch = rank, world, seed, 0
        self.per_rank = -(-len(y) // world)          # ceil: same epoch length as before

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        idx = rng.choice(len(self.p), size=self.per_rank * self.world, replace=True, p=self.p)
        return iter(idx[self.rank::self.world].tolist())

    def __len__(self) -> int:
        return self.per_rank


def class_weights(labels: Sequence[int], power: float, n_classes: int = len(CLASSES),
                  device: Optional[torch.device] = None) -> torch.Tensor:
    """w_c ∝ (1 / n_c) ** power, normalised to mean 1. Classes with 0 images get weight 0.
    Weak labels (-1) are not counted."""
    y = torch.as_tensor(list(labels), dtype=torch.long)
    counts = torch.bincount(y[y >= 0], minlength=n_classes).float()
    w = torch.where(counts > 0, counts.clamp(min=1) ** -power, torch.zeros_like(counts))
    w = w / w[counts > 0].mean()
    return w.to(device) if device is not None else w
