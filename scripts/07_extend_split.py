#!/usr/bin/env python3
"""Step 7 — add a new dataset to a frozen split without touching it.

Every row of the base split (e.g. split_v1) is copied unchanged, so old and new models
are still compared on exactly the same val / test images. The new images:

* are dropped if they copy (md5) or nearly copy (pHash <= --max-dist bits) ANY base
  image, so nothing new can leak into or out of the old test;
* are grouped by lesion, patient and near-duplicate (same rule as step 4);
* are split BY GROUP: --test-frac of the groups go to a new frozen test part
  (--test-part, e.g. test_phone), the rest to train with fold -1 (never validation,
  so the validation set and its scores stay comparable).

    python scripts/03_external_datasets.py pad_ufes_20
    python scripts/07_extend_split.py --add data/raw/pad_ufes_20/index.csv \\
        --name split_v2 --test-part test_phone
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from skinex.data.dedup import assign_groups, hash_images, near_duplicate_pairs  # noqa: E402
from skinex.data.taxonomy import CLASSES, EVAL_PARTS  # noqa: E402


def base_hashes(paths, cache_f: Path):
    """(md5, phash int) for every base image: from step 4's cache, hashing any missing."""
    known = {}
    if cache_f.exists():
        c = pd.read_csv(cache_f, dtype=str)
        known = {p: (m, int(h, 16) if isinstance(h, str) else None)
                 for p, m, h in zip(c.path, c.md5, c.phash)}
    missing = [p for p in paths if p not in known]
    if missing:
        print(f"hashing {len(missing):,} base images not in {cache_f.name}")
        known.update(zip(missing, hash_images([str(ROOT / p) for p in missing])))
    return [known[p] for p in paths]


def extend(base: pd.DataFrame, new: pd.DataFrame, base_h, new_h, test_part: str,
           test_frac: float, max_dist: int, seed: int) -> pd.DataFrame:
    usable = (new.label.isin(CLASSES) & ~new.path.isin(set(base.path))).to_numpy()
    new = new[usable].reset_index(drop=True)
    new_h = [h for h, ok in zip(new_h, usable) if ok]   # keep hashes aligned with the rows
    nb = len(base)
    md5s = [h[0] for h in base_h] + [h[0] for h in new_h]
    phs = [h[1] for h in base_h] + [h[1] for h in new_h]
    base_md5 = set(md5s[:nb]) - {None}
    bad = {i for i in range(len(new)) if new_h[i][0] in base_md5}
    for i, j, _ in near_duplicate_pairs(phs, max_dist):
        if (i < nb) != (j < nb):                      # one base, one new
            bad.add(max(i, j) - nb)
    if bad:
        print(f"dropped {len(bad)} new images that copy a base image")
    keep = [i for i in range(len(new)) if i not in bad]
    new = new.iloc[keep].reset_index(drop=True)
    new_h = [new_h[i] for i in keep]

    gid, _ = assign_groups(len(new), [h[0] for h in new_h], [h[1] for h in new_h],
                           new.lesion_id.tolist(), new.patient_id.tolist(), max_dist=1)
    new["group_id"] = [int(base.group_id.max()) + 1 + g for g in gid]
    k = max(2, round(1 / test_frac))
    _, tidx = next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                   .split(new, new.label, new.group_id))
    new["split"] = "train"
    new.loc[tidx, "split"] = test_part
    new["fold"] = -1                                  # train only, never validation
    out = pd.concat([base, new], ignore_index=True)
    g = out[out.split != "external_test"].groupby("group_id").split.nunique()
    assert (g == 1).all(), "group leakage between splits!"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/splits/split_v1.csv")
    ap.add_argument("--add", required=True, help="index.csv from step 3")
    ap.add_argument("--name", required=True, help="new split name, e.g. split_v2")
    ap.add_argument("--test-part", default="test_phone", choices=[
        p for p in EVAL_PARTS if p not in ("val", "test", "external_test")])
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--max-dist", type=int, default=4, help="pHash bits (cross-family rule)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out_f = ROOT / "data/splits" / f"{a.name}.csv"
    if out_f.exists():
        sys.exit(f"{out_f} already exists and is frozen. Use a new --name.")
    base = pd.read_csv(ROOT / a.base, low_memory=False)
    new = pd.read_csv(ROOT / a.add, low_memory=False)
    new = new[new.role == "train"]
    bh = base_hashes(base.path.tolist(), ROOT / "data/processed/hash_cache.csv")
    nh = hash_images([str(ROOT / p) for p in new.path])
    res = extend(base, new.reset_index(drop=True), bh, nh, a.test_part, a.test_frac,
                 a.max_dist, a.seed)
    res.to_csv(out_f, index=False)
    added = res.iloc[len(base):]
    print(pd.crosstab(added.label, added.split, margins=True).to_string())
    print(f"\nbase rows unchanged: {len(base):,}; added {len(added):,}\n-> {out_f}  (frozen)")


if __name__ == "__main__":
    main()
