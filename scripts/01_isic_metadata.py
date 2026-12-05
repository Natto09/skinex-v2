#!/usr/bin/env python3
"""Step 1 — fetch ISIC Archive metadata (no images yet) for every public collection.

Output
    data/raw/isic/collections.csv          every collection: id, name, #images, used?
    data/raw/isic/meta/collection_<id>.jsonl  raw records (resumable cache)
    data/raw/isic/isic_metadata.csv        one row per unique ISIC image, with
                                           SKINEX label, year, source, collections

HAM10000, BCN20000, MSK and every ISIC Challenge (2016-2020) live inside the ISIC
Archive as collections, so this one step covers all of them. The same image appears
in several collections (e.g. HAM10000 + Challenge 2018 + Challenge 2019); we keep it
once, keyed by its ISIC id.

Usage
    python scripts/01_isic_metadata.py                 # all public, without SLICE-3D
    python scripts/01_isic_metadata.py --include-tbp   # also ISIC 2024 SLICE-3D (≈400k tiles)
    python scripts/01_isic_metadata.py --list-only     # just print the collections
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from skinex.data.isic_api import IsicClient, dump_collection  # noqa: E402
from skinex.data.taxonomy import fitzpatrick_group, map_isic  # noqa: E402

# Total-body-photography tiles (ISIC 2024 / SLICE-3D, ~400k low-res crops). Step 2 also
# drops them by image_type; excluding here just saves ~1 h of metadata download.
DEFAULT_EXCLUDE = r"(?i)slice[- ]?3d|\btbp\b|total[- ]body|challenge 2024"

SOURCE_PATTERNS = [  # first match wins, checked against collection names
    ("HAM10000", r"(?i)ham ?10000"),
    ("BCN20000", r"(?i)bcn ?20000"),
    ("MSK", r"(?i)\bmsk\b|memorial sloan"),
    ("HIBA", r"(?i)hiba"),
    ("UDA", r"(?i)\buda\b"),
    ("Dermoscopedia", r"(?i)dermoscopedia"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/raw/isic"))
    ap.add_argument("--include-tbp", action="store_true",
                    help="also fetch total-body-photography tiles (ISIC 2024 / SLICE-3D)")
    ap.add_argument("--exclude-regex", default=DEFAULT_EXCLUDE)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    client = IsicClient()

    print("Listing ISIC collections ...")
    cols = client.collections()
    rows = []
    for c in cols:
        excluded = (not args.include_tbp) and re.search(args.exclude_regex, c["name"] or "")
        rows.append({"id": c["id"], "name": c["name"], "public": c.get("public"),
                     "pinned": c.get("pinned"), "doi": (c.get("doi") or {}).get("url")
                     if isinstance(c.get("doi"), dict) else c.get("doi"),
                     "use": bool(c.get("public")) and not excluded})
    cdf = pd.DataFrame(rows)
    print("Counting images per collection ...")
    cdf["n_images"] = [client.count(i) if u else None for i, u in zip(cdf.id, cdf.use)]
    cdf.to_csv(out / "collections.csv", index=False)
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(cdf[["id", "name", "n_images", "use"]].to_string(index=False))
    if args.list_only:
        return

    use = cdf[cdf.use]
    membership = defaultdict(set)
    records = {}  # one row per image, even if it is in several collections
    for _, c in use.iterrows():
        f = out / "meta" / f"collection_{c.id}.jsonl"
        print(f"[{c.id}] {c['name']}  ({c.n_images} images)")
        dump_collection(client, int(c.id), f)
        with f.open() as fh:
            for line in fh:
                r = json.loads(line)
                membership[r["isic_id"]].add(int(c.id))
                records.setdefault(r["isic_id"], r)

    names = dict(zip(cdf.id, cdf.name))
    df = pd.DataFrame.from_records(list(records.values()))

    def years(iid):
        ys = [int(y) for cid in membership[iid] for y in re.findall(r"20[12]\d", names[cid] or "")]
        return min(ys) if ys else None

    def source(iid):
        cn = " | ".join(names[c] or "" for c in membership[iid])
        for s, pat in SOURCE_PATTERNS:
            if re.search(pat, cn):
                return s
        return "ISIC Archive"

    df["collections"] = df.isic_id.map(lambda i: "|".join(str(c) for c in sorted(membership[i])))
    df["challenge_year"] = df.isic_id.map(years)
    df["source"] = df.isic_id.map(source)
    for k in ("diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_5"):
        if k not in df:
            df[k] = None
    df["label"] = [map_isic(*r) for r in df[["diagnosis_1", "diagnosis_2", "diagnosis_3",
                                              "diagnosis_4", "diagnosis_5"]].itertuples(index=False)]
    df["skin_group"] = df.get("fitzpatrick_skin_type", pd.Series(index=df.index)).map(fitzpatrick_group)
    df.to_csv(out / "isic_metadata.csv", index=False)

    print(f"\nUnique ISIC images: {len(df):,}")
    print(f"With a SKINEX label: {df.label.notna().sum():,}")
    print(df.label.value_counts(dropna=False).to_string())
    print(f"\nSaved -> {out / 'isic_metadata.csv'}")


if __name__ == "__main__":
    main()
