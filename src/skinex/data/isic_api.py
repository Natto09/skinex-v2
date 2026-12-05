"""Minimal, resumable client for the public ISIC Archive API (v2).

We talk to the API directly with `requests` instead of `isic-cli` because
isic-cli needs Python >= 3.12 and we want this to run on any HPC Python.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import requests

API = "https://api.isic-archive.com/api/v2/"
PAGE = 100


class IsicClient:
    def __init__(self, retries: int = 6, timeout: int = 60):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "skinex-dataset-builder"
        self.retries = retries
        self.timeout = timeout

    def get(self, url: str, **params) -> dict:
        if not url.startswith("http"):
            url = API + url
        delay = 2.0
        for attempt in range(self.retries):
            try:
                r = self.s.get(url, params=params or None, timeout=self.timeout)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                return r.json()
            except (requests.RequestException, ValueError) as e:
                if attempt == self.retries - 1:
                    raise
                print(f"  ! {e} -> retry in {delay:.0f}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
        raise RuntimeError("unreachable")

    def paginate(self, url: str, **params) -> Iterator[dict]:
        data = self.get(url, **params)
        while True:
            yield from data["results"]
            nxt = data.get("next")
            if not nxt:
                return
            data = self.get(nxt)

    def collections(self) -> List[dict]:
        return list(self.paginate("collections/", limit=PAGE))

    def count(self, collection_id: int) -> int:
        return self.get("images/search/", collections=str(collection_id), limit=1)["count"]

    def images(self, collection_id: int) -> Iterator[dict]:
        return self.paginate("images/search/", collections=str(collection_id), limit=PAGE)


def flatten_image(rec: dict) -> Dict[str, object]:
    """Turn one API image record into a flat row (metadata + download url)."""
    md = rec.get("metadata", {})
    row: Dict[str, object] = {
        "isic_id": rec["isic_id"],
        "attribution": rec.get("attribution"),
        "copyright_license": rec.get("copyright_license"),
    }
    row.update(md.get("acquisition", {}))
    row.update(md.get("clinical", {}))
    full = (rec.get("files") or {}).get("full") or {}
    row["url"] = full.get("url")
    row["file_size"] = full.get("size")
    return row


def dump_collection(client: IsicClient, cid: int, out: Path) -> int:
    """Write every image record of a collection to `out` (jsonl). Resumable:
    a finished collection leaves a `.done` marker and is skipped next time."""
    done = out.with_suffix(".done")
    if done.exists():
        return sum(1 for _ in out.open())
    tmp = out.with_suffix(".part")
    n = 0
    with tmp.open("w") as f:
        for rec in client.images(cid):
            f.write(json.dumps(flatten_image(rec)) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"    {n} records")
    tmp.replace(out)
    done.write_text(str(n))
    return n


def download_file(session: requests.Session, url: str, dest: Path, max_side: Optional[int],
                  retries: int = 4, refresh=None) -> str:
    """Download one image (`refresh()` returns a new URL if the old one expired); optionally shrink so the long side <= max_side (saves a lot
    of disk: many ISIC originals are 6000x4000). Returns 'ok' / 'skip' / error text."""
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    from io import BytesIO
    from PIL import Image

    for attempt in range(retries):
        try:
            r = session.get(url, timeout=120)
            if r.status_code in (403, 404) and refresh is not None:
                url = refresh()  # download links can expire -> ask the API for a fresh one
                r = session.get(url, timeout=120)
            r.raise_for_status()
            img = Image.open(BytesIO(r.content))
            img = img.convert("RGB")
            if max_side and max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.LANCZOS)
            tmp = dest.with_suffix(".tmp")
            img.save(tmp, "JPEG", quality=95)
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                return f"error: {e}"
            time.sleep(2 ** attempt)
    return "error"
