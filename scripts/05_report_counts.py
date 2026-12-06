#!/usr/bin/env python3
"""Step 5 — count images: per class, per dataset, per year, per skin type.

Writes docs/results/dataset_counts.md (committed to git, so the numbers are
visible on GitHub) and prints the same tables.

    python scripts/05_report_counts.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from skinex.data.taxonomy import CLASS_NAMES, CLASSES, MALIGNANT, PRECANCER, WEAK_LABELS  # noqa: E402

MIN_GOOD = 1000  # rough guide: below this a class is hard to learn well


def table(ct: pd.DataFrame) -> str:
    ct = ct.fillna(0)   # some pandas versions leave NaN in crosstab margins / empty cells
    ct.index = ct.index.map(str)
    cols = [str(c) for c in ct.columns]
    lines = ["| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for idx, row in ct.iterrows():
        lines.append(f"| {idx} | " + " | ".join(f"{int(v):,}" for v in row.values) + " |")
    return "\n".join(lines)


def main() -> None:
    m = ROOT / "data/processed/manifest.csv"
    if not m.exists():
        sys.exit("run scripts/04_build_manifest.py first")
    df = pd.read_csv(m, low_memory=False)
    if "year" in df:
        df["year"] = pd.to_numeric(df.year, errors="coerce").astype("Int64")
    weak = df[df.label.isin(WEAK_LABELS) & (df.role == "train")]
    df["label"] = pd.Categorical(df.label.where(df.label.isin(CLASSES)), CLASSES)  # weak -> NaN (section 8)
    tr = df[df.role == "train"]
    ext = df[df.role == "external_test"]

    out = [f"# SKINEX v2 — dataset counts\n\n_Generated {date.today()} by "
           "`scripts/05_report_counts.py` after de-duplication._\n",
           f"**Total images: {len(df):,}** — training pool {len(tr):,} "
           f"(of which {len(weak):,} weak-label, see section 8), "
           f"external test {len(ext):,}, independent groups (lesion/patient) "
           f"{df.group_id.nunique():,}\n"]

    rows = []
    for c in CLASSES:
        n = int((tr.label == c).sum())
        kind = "malignant" if c in MALIGNANT else ("pre-cancer" if c in PRECANCER else "benign")
        rows.append(f"| {c} | {CLASS_NAMES[c][0]} | {CLASS_NAMES[c][1]} | {kind} | {n:,} | "
                    f"{'✅' if n >= MIN_GOOD else '⚠️ few'} |")
    out += ["## 1. Images per class (training pool)\n",
            "| code | disease | โรค | type | images | enough? |", "|---|---|---|---|---:|---|",
            *rows, ""]

    sections = [("2. Class × dataset", "source"), ("3. Class × skin type (Fitzpatrick)", "skin_group"),
                ("4. Class × ISIC challenge year", "year"), ("5. Class × image type", "image_type")]
    known = tr[tr.label.notna()]   # the 10 classes; weak labels are counted in section 8
    for title, col in sections:
        if col not in known or known[col].isna().all():
            continue
        ct = pd.crosstab(known.label, known[col].astype(object).fillna("unknown").astype(str),
                         margins=True, margins_name="total", dropna=False)
        out += [f"## {title}\n", table(ct), ""]

    if "acral" in tr:
        ac = tr[tr.acral.astype(str).str.lower() == "true"]
        out += ["## 6. Acral lesions (palms / soles / nails)\n",
                "Acral melanoma is the most common melanoma in Asian and African patients.\n",
                table(ac.label.value_counts().reindex(CLASSES, fill_value=0).to_frame("images")), ""]

    if len(ext):
        ct = pd.crosstab(ext.label, ext.skin_group, margins=True, margins_name="total", dropna=False)
        out += ["## 7. External test set (never used for training)\n", table(ct), ""]

    if len(weak):
        ct = pd.crosstab(weak.label, weak.source.fillna("unknown"), margins=True, margins_name="total")
        out += ["## 8. Weak-label images (malignant-vs-benign head only)\n",
                "Labelled only \"Benign\" or \"Malignant\" with no disease, so they are not "
                "in the 10 classes above and not in the 10-class metrics.\n", table(ct), ""]

    text = "\n".join(out)
    dest = ROOT / "docs/results/dataset_counts.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n-> {dest}")


if __name__ == "__main__":
    main()
