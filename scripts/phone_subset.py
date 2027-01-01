#!/usr/bin/env python3
"""Score an ensemble on the smartphone photos that are already inside the frozen test set.

PAD-UFES-20 is part of the ISIC Archive under other ids (found 2027-01-01: 2,272 of 2,298
images), so it cannot be added as new data. But matching the two tells us which test images
are smartphone photos, and PAD's own patient ids show whether a patient sits in both train
and test. Test images of such patients are left out of the score.

    python scripts/03_external_datasets.py pad_ufes_20
    python scripts/choose_threshold.py outputs/ensembles/<name>
    python scripts/phone_subset.py outputs/ensembles/<name>

Writes docs/results/phone_subset.md. Nothing is chosen here: the threshold comes from
operating_point.json (validation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from choose_threshold import is_malignant, pct, rates, scores  # noqa: E402
from skinex.data.dedup import cached_hashes, find_copies, hash_images  # noqa: E402
from skinex.data.taxonomy import CLASSES  # noqa: E402
from skinex.training.metrics import frame_to_probs  # noqa: E402


def wilson(k: int, n: int) -> str:
    """95% confidence interval of k / n."""
    if n == 0:
        return "–"
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return f"{100 * (mid - half) / (1 + z * z / n):.0f}–{100 * (mid + half) / (1 + z * z / n):.0f}%"


def match(split: pd.DataFrame, phone: pd.DataFrame, split_h, phone_h, max_dist: int) -> pd.DataFrame:
    """Split rows that are smartphone photos, with PAD's patient id and `shared` = this
    patient also has an image in another split part."""
    cp = find_copies(split_h, phone_h, max_dist).drop_duplicates("base")
    out = split.iloc[cp.base][["path", "label", "split", "fold"]].reset_index(drop=True)
    out["pad_patient"] = phone.patient_id.iloc[cp.new].to_numpy()
    out["shared"] = out.groupby("pad_patient").split.transform("nunique") > 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble")
    ap.add_argument("--split", default="data/splits/split_v1.csv")
    ap.add_argument("--phone", default="data/raw/pad_ufes_20/index.csv")
    ap.add_argument("--max-dist", type=int, default=4)
    ap.add_argument("--report", default=str(ROOT / "docs/results/phone_subset.md"))
    a = ap.parse_args()
    ens = ROOT / a.ensemble                            # an absolute path replaces ROOT
    op = json.loads((ens / "operating_point.json").read_text())

    split = pd.read_csv(ROOT / a.split, low_memory=False)
    phone = pd.read_csv(ROOT / a.phone, low_memory=False)
    m = match(split, phone, cached_hashes(split.path.tolist(), ROOT),
              hash_images([str(ROOT / p) for p in phone.path]), a.max_dist)
    test = m[m.split == "test"]
    lines = [f"# Smartphone photos inside the frozen test set — {ens.name}\n",
             f"{len(m):,} split images are PAD-UFES-20 photos: "
             + ", ".join(f"{k} {v:,}" for k, v in m.split.value_counts().items()) + ".",
             f"PAD patients with images in both train and test: "
             f"**{m[m.shared].pad_patient.nunique():,}**, which touches "
             f"{int(test.shared.sum()):,} of {len(test):,} smartphone test images.\n"]

    preds = pd.read_csv(ens / "preds_test.csv")
    for title, keep in (("patients never seen in training", test[~test.shared]),
                        ("all smartphone test images (may include seen patients)", test)):
        d = preds[preds.path.isin(set(keep.path))]
        if d.empty:
            continue
        s, mal = scores(d)[op["score"]], is_malignant(d)
        r = rates(s, mal, op["threshold"])
        flag = s >= op["threshold"]
        auc = f"{roc_auc_score(mal, s):.3f}" if 0 < mal.sum() < len(mal) else "–"
        lines += [f"## {title}: {len(d):,} images\n",
                  f"- cancers caught: **{pct(r['sensitivity'])}** "
                  f"({int(flag[mal].sum())}/{int(mal.sum())}, 95% CI {wilson(flag[mal].sum(), mal.sum())})",
                  f"- specificity: **{pct(r['specificity'])}** ({int((~flag[~mal]).sum())}/{int((~mal).sum())}, "
                  f"95% CI {wilson((~flag[~mal]).sum(), (~mal).sum())})",
                  f"- AUC {auc}\n", "| class | n | sensitivity | 95% CI |", "|---|---:|---:|---:|"]
        pred = frame_to_probs(d).argmax(1)
        for i, c in enumerate(CLASSES):
            own = d.y.to_numpy() == i
            if own.any():
                k = int((pred[own] == i).sum())
                lines.append(f"| {c} | {own.sum()} | {pct(k / own.sum())} | {wilson(k, own.sum())} |")
        lines.append("")
    dest = Path(a.report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines) + f"\n-> {dest}")


if __name__ == "__main__":
    main()
