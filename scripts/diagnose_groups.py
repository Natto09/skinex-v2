#!/usr/bin/env python3
"""Why is one de-duplication group so big? Read-only check of data/processed/manifest.csv.

Rebuilds the groups using one kind of link at a time (exact copy, near-duplicate
pHash at several distances, same lesion id, same patient id) and prints the largest
group each kind produces, so the cause of a giant group is visible.

    python scripts/diagnose_groups.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from skinex.data.dedup import assign_groups  # noqa: E402


def clean(v):
    return None if pd.isna(v) or str(v) in ("", "nan", "None") else str(v)


def largest(groups) -> int:
    return int(pd.Series(groups).value_counts().iloc[0])


def main() -> None:
    df = pd.read_csv(ROOT / "data/processed/manifest.csv", low_memory=False,
                     dtype={"md5": str, "phash": str})
    n = len(df)
    none = [None] * n
    md5 = [clean(v) for v in df.md5]
    ph = [int(h, 16) if isinstance(h, str) else None for h in df.phash]
    les = [clean(v) for v in df.lesion_id]
    pat = [clean(v) for v in df.patient_id]

    big = df.group_id.value_counts()
    g = df[df.group_id == big.index[0]]
    print(f"{n:,} images, {df.group_id.nunique():,} groups; largest group {len(g):,} images")
    print(f"  in the largest group: {g.patient_id.nunique():,} patients, "
          f"{g.lesion_id.nunique():,} lesion ids, {g.phash.nunique():,} distinct pHashes")
    print("  by source:\n" + g.source.value_counts().head(8).to_string())
    print("  by label:\n" + g.label.value_counts().to_string())
    print("  most common pHashes in it:\n" + g.phash.value_counts().head(5).to_string())

    print("\nlargest group when linking ONLY by ...")
    print(f"  exact copies (md5):       {largest(assign_groups(n, md5, none, none, none)[0]):,}")
    print(f"  lesion id:                {largest(assign_groups(n, none, none, les, none)[0]):,}")
    print(f"  patient id:               {largest(assign_groups(n, none, none, none, pat)[0]):,}")
    for d in (4, 2, 1, 0):
        print(f"  pHash distance <= {d}:     {largest(assign_groups(n, none, ph, none, none, d, None, d)[0]):,}")
    print(f"  lesion + patient + md5:   {largest(assign_groups(n, md5, none, les, pat)[0]):,}")
    fam = ["ISIC" if str(s).startswith("ISIC_") else str(src) for s, src in zip(df.source_id, df.source)]
    print(f"  ALL, current rule (pHash <=1 inside a dataset unless the patients differ, <=4 across datasets): "
          f"{largest(assign_groups(n, md5, ph, les, pat, 1, fam, 4)[0]):,}")

    top = df.patient_id.dropna().value_counts().head(5)
    print("\npatients with the most images:\n" + top.to_string())


if __name__ == "__main__":
    main()
