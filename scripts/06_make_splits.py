#!/usr/bin/env python3
"""Step 6 — split the training pool into train / val / internal-test, by GROUP.

* All images of the same lesion / patient / near-duplicate cluster land in the same
  split (StratifiedGroupKFold), so the test score cannot be inflated by copies.
* The internal test split is frozen: once written it is never regenerated unless
  you pass --force. Every model version is compared on exactly the same images.
* External test sets (role == external_test) are listed separately.

Output  data/splits/split_v1.csv   (path, label, group_id, split, fold)

    python scripts/06_make_splits.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="split_v1")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds inside train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = ROOT / "data/splits" / f"{args.name}.csv"
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists and is frozen. Use a new --name, or --force.")
    df = pd.read_csv(ROOT / "data/processed/manifest.csv", low_memory=False)
    pool = df[df.role == "train"].reset_index(drop=True)

    # 1) internal test: ~test_frac of groups, stratified by label
    k = max(2, round(1 / args.test_frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=args.seed)
    _, test_idx = next(sgkf.split(pool, pool.label, pool.group_id))
    pool["split"] = "train"
    pool.loc[test_idx, "split"] = "test"

    # 2) folds inside the rest (fold 0 is the default validation fold)
    rest = pool[pool.split == "train"]
    pool["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for f, (_, vidx) in enumerate(sgkf.split(rest, rest.label, rest.group_id)):
        pool.loc[rest.index[vidx], "fold"] = f

    ext = df[df.role == "external_test"].assign(split="external_test", fold=-1)
    res = pd.concat([pool, ext], ignore_index=True)

    # sanity: no group in two splits
    g = res[res.split != "external_test"].groupby("group_id").split.nunique()
    assert (g == 1).all(), "group leakage between train and test!"

    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(pd.crosstab(res.label, [res.split]).to_string())
    print(f"\nfold sizes: {np.bincount(pool.fold[pool.fold >= 0])}")
    print(f"-> {out}  (frozen)")


if __name__ == "__main__":
    main()
