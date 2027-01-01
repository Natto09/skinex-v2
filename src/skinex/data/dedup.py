"""Find exact and near-duplicate images across all datasets.

Why this matters: v1 reached high test accuracy partly because copies (or rotated /
re-compressed versions) of the same lesion were in both train and test. Here every
image gets a `group_id`; all images of one group (same lesion, same patient, or
visually near-identical) always go to the SAME split.

Method
  * md5 of decoded pixels  -> exact duplicates
  * 64-bit perceptual hash (pHash) -> near duplicates. Inside one dataset family only
    distance <= max_dist (default 1): within ISIC, lesion / patient ids already link
    images of one lesion, and looser pHash links chain unrelated dermoscopy images
    (similar black vignettes) into one giant group (seen: 74k images at distance 4).
    Across families (ISIC vs Fitzpatrick17k vs DDI ...), where no ids are shared,
    distance <= cross_dist (default 4) is used.
    Inside one family, a pHash match is NOT used when both images have a patient id
    and the ids differ: the metadata says they are different people, and such matches
    are low-detail images (plain skin, lens vignette) that bridged patients into one
    13.7k group. Exact copies (md5) are still linked regardless of patient id.
    Search uses the pigeonhole trick: split the 64 bits into (max_dist+1) chunks;
    two hashes within max_dist bits must agree exactly on at least one chunk,
    so we only compare images that share a chunk (fast even for 100k+ images).
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


MAX_BUCKET = 5000


class UnionFind:
    def __init__(self) -> None:
        self.p: Dict[object, object] = {}

    def find(self, x):
        self.p.setdefault(x, x)
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:  # path compression
            self.p[x], x = root, self.p[x]
        return root

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _hash_one(path: str) -> Tuple[Optional[str], Optional[int]]:
    try:
        import imagehash
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            md5 = hashlib.md5(im.tobytes()).hexdigest()
            ph = int(str(imagehash.phash(im)), 16)
        return md5, ph
    except Exception:  # noqa: BLE001
        return None, None


def hash_images(paths: Sequence[str], workers: int = 8) -> List[Tuple[Optional[str], Optional[int]]]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_hash_one, paths, chunksize=64))


def near_duplicate_pairs(hashes: Sequence[Optional[int]], max_dist: int = 4
                         ) -> Iterable[Tuple[int, int, int]]:
    """Yield (i, j, distance) for hashes that differ in <= max_dist bits."""
    n_chunks = max_dist + 1
    bits = 64 // n_chunks
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        if h is None:
            continue
        for c in range(n_chunks):
            shift = c * bits
            width = 64 - shift if c == n_chunks - 1 else bits
            buckets[(c, (h >> shift) & ((1 << width) - 1))].append(i)
    seen = set()
    big = [len(v) for v in buckets.values() if len(v) > MAX_BUCKET]
    if big:
        print(f"warning: {len(big)} pHash buckets with > {MAX_BUCKET} images were not compared "
              f"({sum(big):,} entries); near-duplicates that only share those buckets are missed")
    for idx in buckets.values():
        if len(idx) < 2 or len(idx) > MAX_BUCKET:  # giant bucket = near-blank images
            continue
        for a in range(len(idx)):
            ha = hashes[idx[a]]
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if (i, j) in seen:
                    continue
                dist = bin(ha ^ hashes[j]).count("1")
                if dist <= max_dist:
                    seen.add((i, j))
                    yield i, j, dist


def _known(v) -> bool:
    return v is not None and not isinstance(v, float) and str(v) not in ("", "nan", "None")


def assign_groups(n: int, md5s: Sequence[Optional[str]], phashes: Sequence[Optional[int]],
                  lesion_ids: Sequence[Optional[str]], patient_ids: Sequence[Optional[str]],
                  max_dist: int = 1, families: Optional[Sequence[str]] = None,
                  cross_dist: int = 4) -> Tuple[List[int], List[int]]:
    """Return (group_id per image, exact-duplicate cluster id per image).
    families: dataset family per image; pairs from different families may be up to
    cross_dist bits apart, pairs from one family up to max_dist, and not at all
    when both have different known patient ids."""
    uf = UnionFind()
    exact = UnionFind()
    for i in range(n):
        uf.find(i)
        exact.find(i)
    first = {}
    for i, m in enumerate(md5s):
        if m is None:
            continue
        if m in first:
            uf.union(first[m], i)
            exact.union(first[m], i)
        else:
            first[m] = i
    search = max(max_dist, cross_dist) if families is not None else max_dist
    for i, j, dist in near_duplicate_pairs(phashes, search):
        if families is not None and families[i] != families[j]:
            uf.union(i, j)
        elif dist <= max_dist and not (_known(patient_ids[i]) and _known(patient_ids[j])
                                       and patient_ids[i] != patient_ids[j]):
            uf.union(i, j)
    for ids in (lesion_ids, patient_ids):
        owner = {}
        for i, v in enumerate(ids):
            if not _known(v):
                continue
            if v in owner:
                uf.union(owner[v], i)
            else:
                owner[v] = i
    roots: Dict[object, int] = {}
    groups = [roots.setdefault(uf.find(i), len(roots)) for i in range(n)]
    eroots: Dict[object, int] = {}
    exacts = [eroots.setdefault(exact.find(i), len(eroots)) for i in range(n)]
    return groups, exacts


def cached_hashes(paths: Sequence[str], root: Path) -> List[Tuple[Optional[str], Optional[int]]]:
    """(md5, phash int) per image path (relative to root): from step 4's cache, hashing any missing."""
    cache_f = root / "data/processed/hash_cache.csv"
    known = {}
    if cache_f.exists():
        c = pd.read_csv(cache_f, dtype=str)
        known = {p: (m, int(h, 16) if isinstance(h, str) else None)
                 for p, m, h in zip(c.path, c.md5, c.phash)}
    missing = [p for p in paths if p not in known]
    if missing:
        print(f"hashing {len(missing):,} images not in {cache_f.name}")
        known.update(zip(missing, hash_images([str(root / p) for p in missing])))
    return [known[p] for p in paths]


def find_copies(base_h: Sequence[tuple], new_h: Sequence[tuple], max_dist: int) -> pd.DataFrame:
    """Closest base image of every new image that copies one: columns new, base (row
    numbers) and bits (pHash distance, -1 = identical pixels)."""
    nb = len(base_h)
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
