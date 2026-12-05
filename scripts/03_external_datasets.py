#!/usr/bin/env python3
"""Step 3 — bring non-ISIC datasets into the same format.

Each dataset ends up as data/raw/<name>/index.csv with the SKINEX columns
(source, source_id, path, label, label_raw, fitzpatrick, skin_group, age, sex, site,
lesion_id, patient_id, image_type, role).

role = "train"          may be used for training / validation
role = "external_test"  NEVER used for training — only for the final, honest test

Datasets
    pad_ufes_20    smartphone photos, Brazil, 6 classes, has Fitzpatrick       (train)
                   manual: download the zip from https://data.mendeley.com/datasets/zr7vgbcyr2/1
                   and unzip into data/raw/pad_ufes_20/
    fitzpatrick17k clinical photos, many dark-skin images (Fitzpatrick V-VI)   (train)
                   automatic: this script downloads the CSV and the images
    ddi            Stanford Diverse Dermatology Images, biopsy-proven,         (external_test)
                   ~50% Fitzpatrick V-VI.  manual: request access at
                   https://ddi-dataset.github.io and unzip into data/raw/ddi/

    python scripts/03_external_datasets.py fitzpatrick17k
    python scripts/03_external_datasets.py pad_ufes_20
    python scripts/03_external_datasets.py ddi
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from skinex.data.isic_api import download_file  # noqa: E402
from skinex.data.taxonomy import (PAD_UFES_MAP, fitzpatrick_group, map_ddi,  # noqa: E402
                                  map_fitz17k)

RAW = ROOT / "data/raw"
COLS = ["source", "source_id", "path", "label", "label_raw", "fitzpatrick", "skin_group",
        "age", "sex", "site", "lesion_id", "patient_id", "image_type", "role"]

FITZ17K_CSV = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"


def _save(df: pd.DataFrame, name: str) -> None:
    for c in COLS:
        if c not in df:
            df[c] = None
    df = df[COLS]
    out = RAW / name / "index.csv"
    df.to_csv(out, index=False)
    print(f"\n{name}: {len(df):,} images ({df.label.notna().sum():,} labelled) -> {out}")
    print(pd.crosstab(df.label, df.skin_group, margins=True).to_string())


def pad_ufes_20() -> None:
    d = RAW / "pad_ufes_20"
    meta = next(iter(d.rglob("metadata.csv")), None)
    if meta is None:
        sys.exit(f"metadata.csv not found under {d} — download and unzip PAD-UFES-20 first "
                 "(https://data.mendeley.com/datasets/zr7vgbcyr2/1)")
    m = pd.read_csv(meta)
    files = {p.name: p for p in d.rglob("*.png")}
    df = pd.DataFrame({
        "source": "PAD-UFES-20",
        "source_id": m.img_id,
        "path": [str(files[i].relative_to(ROOT)) if i in files else None for i in m.img_id],
        "label_raw": m.diagnostic,
        "label": m.diagnostic.map(PAD_UFES_MAP),
        "fitzpatrick": m.get("fitspatrick"),
        "age": m.get("age"), "sex": m.get("gender"), "site": m.get("region"),
        "lesion_id": "pad_" + m.lesion_id.astype(str),
        "patient_id": "pad_" + m.patient_id.astype(str),
        "image_type": "clinical: smartphone", "role": "train",
    })
    df["skin_group"] = df.fitzpatrick.map(fitzpatrick_group)
    missing = df.path.isna().sum()
    if missing:
        print(f"warning: {missing} images listed in metadata.csv were not found on disk")
    _save(df[df.path.notna()].copy(), "pad_ufes_20")


def fitzpatrick17k(workers: int = 16) -> None:
    d = RAW / "fitzpatrick17k"
    (d / "images").mkdir(parents=True, exist_ok=True)
    csv = d / "fitzpatrick17k.csv"
    if not csv.exists():
        print("downloading fitzpatrick17k.csv ...")
        r = requests.get(FITZ17K_CSV, timeout=60)
        r.raise_for_status()
        csv.write_bytes(r.content)
    m = pd.read_csv(csv)
    m = m[m.url.notna()]
    # wrongly-labelled / not-a-skin-image rows flagged by the authors' QC are dropped
    if "qc" in m:
        m = m[~m.qc.fillna("").str.contains("wrongly|not diagnostic|potentially", case=False)]
    dest = {h: d / "images" / f"{h}.jpg" for h in m.md5hash}
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (skinex-dataset-builder)"
    todo = [(h, u) for h, u in zip(m.md5hash, m.url) if not dest[h].exists()]
    print(f"{len(m):,} images listed, {len(todo):,} still to download "
          "(some source websites are gone — failures are expected)")
    fails = 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(download_file, sess, u, dest[h], 1024, 2) for h, u in todo]
        for k, f in enumerate(as_completed(futs), 1):
            fails += f.result().startswith("error")
            if k % 500 == 0 or k == len(futs):
                print(f"  {k:,}/{len(futs):,}  failed={fails}", flush=True)
    m = m[[dest[h].exists() for h in m.md5hash]]
    df = pd.DataFrame({
        "source": "Fitzpatrick17k", "source_id": m.md5hash,
        "path": [str(dest[h].relative_to(ROOT)) for h in m.md5hash],
        "label_raw": m.label,
        "label": [map_fitz17k(a, b) for a, b in zip(m.label, m.three_partition_label)],
        "fitzpatrick": m.fitzpatrick_scale.where(m.fitzpatrick_scale > 0),
        "image_type": "clinical: atlas", "role": "train",
    })
    df["skin_group"] = df.fitzpatrick.map(fitzpatrick_group)
    _save(df, "fitzpatrick17k")


def ddi() -> None:
    d = RAW / "ddi"
    meta = next(iter(d.rglob("ddi_metadata.csv")), None)
    if meta is None:
        sys.exit(f"ddi_metadata.csv not found under {d} — request DDI at https://ddi-dataset.github.io")
    m = pd.read_csv(meta)
    files = {p.name: p for p in d.rglob("*.png")}
    mal = m.malignant.astype(str).str.lower().isin(["true", "1"])
    df = pd.DataFrame({
        "source": "DDI", "source_id": m.DDI_file,
        "path": [str(files[f].relative_to(ROOT)) if f in files else None for f in m.DDI_file],
        "label_raw": m.disease,
        "label": [map_ddi(a, b) for a, b in zip(m.disease, mal)],
        "fitzpatrick": m.skin_tone,
        "image_type": "clinical", "role": "external_test",
    })
    df["skin_group"] = df.fitzpatrick.map(fitzpatrick_group)
    _save(df[df.path.notna()].copy(), "ddi")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["pad_ufes_20", "fitzpatrick17k", "ddi"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.dataset == "fitzpatrick17k":
        fitzpatrick17k(a.workers)
    else:
        (RAW / a.dataset).mkdir(parents=True, exist_ok=True)
        globals()[a.dataset]()
