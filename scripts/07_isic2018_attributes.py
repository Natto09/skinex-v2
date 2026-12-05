#!/usr/bin/env python3
"""Dermoscopic-feature labels from ISIC 2018 Task 2 (2,594 images, 5 features).

For each image and feature we store 1 if the expert-drawn mask marks the feature
anywhere, else 0. The training data loader joins these by ISIC id; images without
labels simply don't train the "characteristics" head.

    python scripts/07_isic2018_attributes.py
    -> data/raw/isic2018_task2/attributes.csv   (isic_id + 5 columns of 0/1)

The zip is only read, never extracted, so file names inside it cannot write
anywhere on disk.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
from PIL import Image  # noqa: E402

from skinex.data.taxonomy import ATTRIBUTES  # noqa: E402

# moved from isic-challenge-data.s3.amazonaws.com/2018/ (the old link now serves an HTML page)
URL = "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task2_Training_GroundTruth_v3.zip"
NAME = re.compile(r"(ISIC_\d{7})_attribute_([a-z_]+)\.png$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    d = ROOT / "data/raw/isic2018_task2"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "task2_groundtruth.zip"
    if z.exists() and not zipfile.is_zipfile(z):
        print(f"{z.name} is not a zip (an earlier download got an error page) — downloading again")
        z.unlink()
    if not z.exists():
        print(f"downloading {a.url} ...")
        with requests.get(a.url, stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = z.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if not zipfile.is_zipfile(tmp):
            tmp.unlink()
            sys.exit(f"{a.url} did not return a zip file — the link may have moved; "
                     "pass the new one with --url")
        tmp.replace(z)

    rows = {}
    with zipfile.ZipFile(z) as zf:
        masks = [(i, m) for i in zf.infolist() if (m := NAME.search(i.filename))
                 and m.group(2) in ATTRIBUTES]
        print(f"reading {len(masks):,} feature masks (full-size images, takes a few minutes)")
        for n, (info, m) in enumerate(masks, 1):
            with Image.open(BytesIO(zf.read(info))) as im:
                present = int(im.convert("L").getbbox() is not None)  # any non-zero pixel
            rows.setdefault(m.group(1), {})[m.group(2)] = present
            if n % 1000 == 0:
                print(f"  {n:,}/{len(masks):,}", flush=True)
    if not rows:
        sys.exit("no attribute masks found in the zip — wrong file?")
    df = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=ATTRIBUTES)
    df.index.name = "isic_id"
    df.reset_index().to_csv(d / "attributes.csv", index=False)
    print(f"{len(df):,} images with feature labels -> {d / 'attributes.csv'}")
    print("share of images showing each feature:")
    print((df.mean() * 100).round(1).astype(str).add(" %").to_string())


if __name__ == "__main__":
    main()
