#!/usr/bin/env python3
"""Step 7 — add a new dataset to a frozen split without touching it.

Every row of the base split (e.g. split_v1) is copied unchanged, so old and new models
are still compared on exactly the same val / test images. The new images:

* are dropped if they copy (md5) or nearly copy (pHash <= --max-dist bits) ANY base
  image, or share a lesion / patient id with one, so nothing can leak into the old test;
  if that is more than --max-drop of them, it explains the matches and writes nothing;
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

import numpy as np  # noqa: E402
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


def find_copies(base: pd.DataFrame, new: pd.DataFrame, base_h, new_h,
                max_dist: int) -> pd.DataFrame:
    """Closest base image of every new image that copies one: columns new, base (row
    numbers) and bits (pHash distance, -1 = identical pixels)."""
    nb = len(base)
    best = {}
    first = {}
    for i, (m, _) in enumerate(base_h):
        if isinstance(m, str):
            first.setdefault(m, i)
    for k, (m, _) in enumerate(new_h):
        if m in first:
            best[k] = (-1, first[m])
    for i, j, d in near_duplicate_pairs([h[1] for h in base_h] + [h[1] for h in new_h], max_dist):
        if i < nb <= j:                               # one base, one new (i < j always)
            best[j - nb] = min(best.get(j - nb, (99, 0)), (d, i))
    return pd.DataFrame([(k, b, d) for k, (d, b) in sorted(best.items())],
                        columns=["new", "base", "bits"])


def describe_copies(base: pd.DataFrame, new: pd.DataFrame, cp: pd.DataFrame) -> str:
    """Real copies sit at 0-1 bits and carry the same label; false matches do not."""
    b = base.iloc[cp.base].reset_index(drop=True)
    t = pd.DataFrame({"bits": cp.bits.replace(-1, "same pixels").astype(str),
                      "same_label": b.label.to_numpy() == new.label.iloc[cp.new].to_numpy(),
                      "split": b.split, "base": cp.base})
    t["source"] = b.source if "source" in b else "?"
    out = [t.groupby("bits").agg(images=("base", "size"), base_images=("base", "nunique"),
                                 same_label=("same_label", "mean")).round(2).to_string(),
           pd.crosstab(t.source, t.split).to_string(), "examples (new -> base):"]
    for _, r in cp.iloc[:: max(1, len(cp) // 6)].head(6).iterrows():
        out.append(f"  {new.path.iloc[r.new]} -> {base.path.iloc[r.base]}  ({r.bits} bits)")
    return "\n\n".join(out[:2]) + "\n\n" + "\n".join(out[2:])


def _shared_id(base: pd.DataFrame, new: pd.DataFrame, col: str) -> pd.Series:
    if col not in base:
        return pd.Series(False, index=new.index)
    return new[col].notna() & new[col].astype(str).isin(set(base[col].dropna().astype(str)))


def extend(base: pd.DataFrame, new: pd.DataFrame, base_h, new_h, test_part: str,
           test_frac: float, max_dist: int, seed: int, max_drop: float = 0.2) -> pd.DataFrame:
    if test_frac > 0 and (base.split == test_part).any():
        sys.exit(f"the base split already has a frozen {test_part} part - use --test-frac 0 "
                 "(new data trains only) or another part name")
    usable = (new.label.isin(CLASSES) & ~new.path.isin(set(base.path))).to_numpy()
    unreadable = np.array([h[0] is None for h in new_h], dtype=bool)
    if (usable & unreadable).any():
        print(f"dropped {int((usable & unreadable).sum())} unreadable new images")
    usable = usable & ~unreadable
    new = new[usable].reset_index(drop=True)
    new_h = [h for h, ok in zip(new_h, usable) if ok]   # keep hashes aligned with the rows

    cp = find_copies(base, new, base_h, new_h, max_dist)
    bad = new.index.isin(cp.new)
    if len(cp):
        print(f"{len(cp):,} of {len(new):,} new images copy a base image:\n"
              + describe_copies(base, new, cp))
    known = (_shared_id(base, new, "lesion_id") | _shared_id(base, new, "patient_id")).to_numpy()
    if (known & ~bad).any():
        print(f"{int((known & ~bad).sum())} more new images belong to a base lesion / patient")
    bad = bad | known
    if bad.mean() > max_drop:
        sys.exit(f"\n!! {int(bad.sum()):,} of {len(new):,} new images would be dropped "
                 f"(> {100 * max_drop:.0f}%) - nothing written. Is the dataset already in the "
                 "base split, or is --max-dist too loose? See the table above.")
    print(f"dropped {int(bad.sum())} new images")
    new_h = [h for h, b in zip(new_h, bad) if not b]
    new = new[~bad].reset_index(drop=True)

    gid, _ = assign_groups(len(new), [h[0] for h in new_h], [h[1] for h in new_h],
                           new.lesion_id.tolist(), new.patient_id.tolist(), max_dist=1)
    new["group_id"] = [int(base.group_id.max()) + 1 + g for g in gid]
    new["split"] = "train"
    if test_frac > 0:
        k = max(2, round(1 / test_frac))
        _, tidx = next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                       .split(new, new.label, new.group_id))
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
    ap.add_argument("--test-frac", type=float, default=0.2,
                    help="share of the new groups for the test part; 0 = train on all of them")
    ap.add_argument("--max-dist", type=int, default=4, help="pHash bits (cross-family rule)")
    ap.add_argument("--max-drop", type=float, default=0.2,
                    help="stop without writing if more than this share would be dropped")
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
                 a.max_dist, a.seed, a.max_drop)
    tmp = out_f.with_suffix(".tmp")
    res.to_csv(tmp, index=False)
    tmp.replace(out_f)                 # a stopped run never leaves half a "frozen" file
    added = res.iloc[len(base):]
    print(pd.crosstab(added.label, added.split, margins=True).to_string())
    print(f"\nbase rows unchanged: {len(base):,}; added {len(added):,}\n-> {out_f}  (frozen)")


if __name__ == "__main__":
    main()
