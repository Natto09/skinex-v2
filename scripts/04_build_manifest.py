#!/usr/bin/env python3
"""Step 4 — merge every dataset into one manifest, remove duplicates, assign groups.

Input   data/raw/isic/isic_metadata.csv + data/raw/isic/images/
        data/raw/<other>/index.csv            (from step 3, any that exist)
Output  data/processed/manifest.csv           one row per kept image
        data/processed/duplicates_removed.csv what was dropped and why
        data/processed/hash_cache.csv         so re-runs are fast

Rules
  1. Exact pixel duplicates -> keep one copy (prefer the one with skin-type info).
  2. If copies of the same image disagree on the label -> drop all copies.
  3. Near-duplicates, same lesion_id, same patient_id -> same group_id, so they
     can never be split between train and test.
  4. If an external-test image shares a group with a training image, the
     training images of that group are removed (the external test stays clean).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from skinex.data.dedup import assign_groups, hash_images  # noqa: E402
from skinex.data.taxonomy import (WEAK_LABELS, fitzpatrick_group, is_malignant_label,  # noqa: E402
                                  map_isic)

RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"


def load_isic() -> pd.DataFrame:
    meta = RAW / "isic/isic_metadata.csv"
    if not meta.exists():
        return pd.DataFrame()
    m = pd.read_csv(meta, low_memory=False)
    # re-map from the raw diagnosis so taxonomy changes apply without re-running step 1
    dcols = [f"diagnosis_{i}" for i in range(1, 6)]
    if "diagnosis_1" in m:
        m["label"] = [map_isic(*r) for r in m.reindex(columns=dcols).itertuples(index=False)]
    m = m[m.label.notna()]
    img = RAW / "isic/images"
    m["file"] = [img / f"{i}.jpg" for i in m.isic_id]
    m = m[[p.exists() for p in m.file]]
    acral = m.get("anatom_site_special", pd.Series(index=m.index, dtype=object)).fillna("")
    return pd.DataFrame({
        "source": m.source, "source_id": m.isic_id,
        "path": [str(p.relative_to(ROOT)) for p in m.file],
        "label": m.label, "label_raw": m.get("diagnosis_3"),
        "fitzpatrick": m.get("fitzpatrick_skin_type"),
        "skin_group": m.get("fitzpatrick_skin_type", pd.Series(index=m.index)).map(fitzpatrick_group),
        "age": m.get("age_approx"), "sex": m.get("sex"), "site": m.get("anatom_site_general"),
        "acral": acral.str.contains("acral", case=False),
        "lesion_id": m.get("lesion_id"), "patient_id": m.get("patient_id"),
        "image_type": m.get("image_type"), "year": pd.to_numeric(m.get("challenge_year"), errors="coerce").astype("Int64"),
        "confirm_type": m.get("diagnosis_confirm_type"), "role": "train",
    })


def families(df: pd.DataFrame) -> list:
    """Dataset family: every ISIC image (any collection) is one family, because ISIC
    lesion / patient ids already link its images; each external dataset is its own."""
    return ["ISIC" if str(s).startswith("ISIC_") else str(src)
            for s, src in zip(df.source_id, df.source)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-dist", type=int, default=1,
                    help="max pHash bit difference for near-duplicates inside one dataset family")
    ap.add_argument("--cross-dist", type=int, default=4,
                    help="max pHash bit difference between different dataset families")
    ap.add_argument("--max-group", type=int, default=2000,
                    help="stop if a group gets bigger than this (chained near-duplicates)")
    args = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)

    parts = [load_isic()]
    for idx in sorted(RAW.glob("*/index.csv")):
        parts.append(pd.read_csv(idx))
        print(f"loaded {idx.parent.name}: {len(parts[-1]):,}")
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df = df[df.label.notna()].reset_index(drop=True)
    print(f"\nTotal labelled images before de-duplication: {len(df):,}")

    # ---- hashes (cached)
    cache_f = PROC / "hash_cache.csv"
    cache = pd.read_csv(cache_f, dtype=str) if cache_f.exists() else pd.DataFrame(columns=["path", "md5", "phash"])
    known = dict(zip(cache.path, zip(cache.md5, cache.phash)))
    todo = [p for p in df.path if p not in known]
    print(f"hashing {len(todo):,} new images ...")
    for p, (md5, ph) in zip(todo, hash_images([str(ROOT / p) for p in todo], args.workers)):
        known[p] = (md5, None if ph is None else format(ph, "016x"))
    pd.DataFrame([(p, a, b) for p, (a, b) in known.items()],
                 columns=["path", "md5", "phash"]).to_csv(cache_f, index=False)
    df["md5"] = [known[p][0] for p in df.path]
    df["phash"] = [known[p][1] for p in df.path]
    bad = df.md5.isna()
    removed = [df[bad].assign(reason="unreadable image")]
    df = df[~bad].reset_index(drop=True)

    def clean(v):
        return None if pd.isna(v) or str(v) in ("", "nan") else str(v)

    groups, exact = assign_groups(
        len(df), list(df.md5),
        [int(h, 16) if isinstance(h, str) else None for h in df.phash],
        [clean(v) for v in df.lesion_id], [clean(v) for v in df.patient_id], args.max_dist,
        families(df), args.cross_dist)
    df["group_id"] = groups
    df["exact_id"] = exact

    # ---- rule 2a: a weak ("Benign" / "Malignant" only) copy of an image that has a
    # specific label elsewhere is dropped, the specific copy is kept
    weak = df.label.isin(WEAK_LABELS)
    has_specific = df[~weak].exact_id.unique()
    drop = weak & df.exact_id.isin(has_specific)
    removed.append(df[drop].assign(reason="weak-label copy of a labelled image"))
    df = df[~drop]

    # ---- rule 2: conflicting labels among exact copies
    nlab = df.groupby("exact_id").label.transform("nunique")
    removed.append(df[nlab > 1].assign(reason="same image, different labels"))
    df = df[nlab == 1]

    # ---- rule 1: keep one copy per exact duplicate. Preference: the external-test copy
    # (so rule 4 can then clean the training side), then known skin type, then non-web source.
    df = df.assign(_pref=(df.role != "external_test").astype(int) * 4
                   + (df.skin_group == "unknown").astype(int) * 2
                   + (df.source == "Fitzpatrick17k").astype(int))
    df = df.sort_values(["exact_id", "_pref"])
    dup = df.duplicated("exact_id", keep="first")
    removed.append(df[dup].assign(reason="exact duplicate"))
    df = df[~dup].drop(columns="_pref")

    # ---- rule 4: keep external test clean
    test_groups = set(df.loc[df.role == "external_test", "group_id"])
    leak = (df.role == "train") & df.group_id.isin(test_groups)
    removed.append(df[leak].assign(reason="overlaps external test set"))
    df = df[~leak]

    df["malignant"] = df.label.map(is_malignant_label)
    df = df.sort_values(["source", "source_id"]).reset_index(drop=True)
    df.to_csv(PROC / "manifest.csv", index=False)
    rem = pd.concat(removed, ignore_index=True)
    rem.to_csv(PROC / "duplicates_removed.csv", index=False)

    gs = df.groupby("group_id").size()
    print(f"\nKept {len(df):,} images in {len(gs):,} groups "
          f"(largest group {gs.max()} images)")
    print(rem.reason.value_counts().to_string())
    print(f"-> {PROC / 'manifest.csv'}")
    if gs.max() > args.max_group:
        sys.exit(f"STOP: largest group has {gs.max():,} images (> --max-group {args.max_group}). "
                 "Near-duplicates are probably chaining; run scripts/diagnose_groups.py "
                 "before making the split.")


if __name__ == "__main__":
    main()
