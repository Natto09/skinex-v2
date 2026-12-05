#!/usr/bin/env python3
"""Step 2 — download the ISIC images chosen in step 1.

Only images that (a) got a SKINEX label, (b) are dermoscopic or clinical close-up
(overview / TBP / RCM images are skipped unless asked), and (c) are not marked
"synthetic" / "altered" are downloaded.

Images are shrunk so the long side is <= --max-side (default 1024 px). Training
uses 384-512 px, and this cuts disk use roughly 10x. Use --max-side 0 to keep originals.

Resumable: re-running skips files that already exist.

    python scripts/02_isic_download.py --workers 16
    python scripts/02_isic_download.py --dry-run      # only show how many / how big
"""
from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from skinex.data.isic_api import IsicClient, download_file  # noqa: E402

KEEP_TYPES = {"dermoscopic", "clinical: close-up"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isic", default=str(ROOT / "data/raw/isic"))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--all-image-types", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = Path(args.isic)
    df = pd.read_csv(base / "isic_metadata.csv", low_memory=False)
    n0 = len(df)
    df = df[df.label.notna() & df.url.notna()]
    if not args.all_image_types and "image_type" in df:
        df = df[df.image_type.isin(KEEP_TYPES) | df.image_type.isna()]
    if "image_manipulation" in df:
        df = df[~df.image_manipulation.isin(["synthetic", "altered"])]
    print(f"{n0:,} images in metadata -> {len(df):,} to download")
    print(df.label.value_counts().to_string())

    img_dir = base / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    todo = df[[not (img_dir / f"{i}.jpg").exists() for i in df.isic_id]]
    orig_gb = todo.file_size.fillna(0).sum() / 1e9
    est_gb = orig_gb if args.max_side == 0 else len(todo) * 0.25e-3  # ~250 KB each at 1024px
    free_gb = shutil.disk_usage(img_dir).free / 1e9
    print(f"\nStill missing: {len(todo):,} images "
          f"(originals {orig_gb:.1f} GB, on disk ≈ {est_gb:.1f} GB, free {free_gb:.1f} GB)")
    if args.dry_run or todo.empty:
        return
    if est_gb > free_gb * 0.9:
        sys.exit("Not enough disk space — free some space or use a smaller --max-side.")

    sess = requests.Session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.workers))
    client = IsicClient()

    def refresher(iid):
        return lambda: client.get(f"images/{iid}/")["files"]["full"]["url"]

    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(download_file, sess, r.url, img_dir / f"{r.isic_id}.jpg",
                            args.max_side or None, 4, refresher(r.isic_id)): r.isic_id for r in todo.itertuples()}
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.startswith("error"):
                errors.append((futs[fut], res))
            if k % 500 == 0 or k == len(futs):
                print(f"  {k:,}/{len(futs):,}  errors={len(errors)}", flush=True)
    if errors:
        pd.DataFrame(errors, columns=["isic_id", "error"]).to_csv(base / "download_errors.csv",
                                                                   index=False)
        print(f"{len(errors)} failed -> download_errors.csv (just re-run to retry)")
    print("done")


if __name__ == "__main__":
    main()
