#!/usr/bin/env python3
"""Choose the screening operating point: the "refer to a doctor" threshold on the
malignant score that catches a target share of cancers (default 95%).

The threshold is chosen on VALIDATION predictions only, then applied unchanged to the
test / external sets. Three malignant scores are compared on validation (AUC) and the
best is kept:
    classes  sum of the 10-way probabilities of the malignant classes
    head     the separate malignant-vs-benign head (also trained on weak labels)
    mix      the mean of the two

    python scripts/choose_threshold.py outputs/ensembles/ensemble_20261207
    python scripts/choose_threshold.py outputs/ensembles/ens_full --target 0.97

Writes <ensemble>/operating_point.json and docs/results/operating_point.md (--report).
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

from skinex.data.taxonomy import CLASSES, EVAL_PARTS, MALIGNANT  # noqa: E402

MAL_COLS = [f"p_{c}" for c in CLASSES if c in MALIGNANT]
TARGETS_TABLE = (0.90, 0.95, 0.97, 0.99)


def scores(df: pd.DataFrame) -> dict:
    out = {"classes": df[MAL_COLS].sum(axis=1).to_numpy()}
    if "m_malignant" in df:
        out["head"] = df.m_malignant.to_numpy()
        out["mix"] = (out["classes"] + out["head"]) / 2
    return out


def is_malignant(df: pd.DataFrame) -> np.ndarray:
    return df.label.isin(MALIGNANT).to_numpy()


def threshold_for(score: np.ndarray, mal: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity on these cases is >= target."""
    s = np.sort(score[mal])[::-1]
    k = int(np.ceil(target * len(s))) - 1          # the k-th highest cancer score must pass
    return float(s[min(max(k, 0), len(s) - 1)])


def rates(score: np.ndarray, mal: np.ndarray, thr: float) -> dict:
    flag = score >= thr
    return {"n": int(len(mal)), "n_malignant": int(mal.sum()),
            "sensitivity": float(flag[mal].mean()) if mal.any() else None,
            "specificity": float((~flag[~mal]).mean()) if (~mal).any() else None,
            "referred_per_1000": float(1000 * flag.mean()) if len(flag) else None}


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble", help="folder with preds_val.csv (and preds_test.csv ...)")
    ap.add_argument("--target", type=float, default=0.95, help="sensitivity to reach on validation")
    ap.add_argument("--report", default=str(ROOT / "docs/results/operating_point.md"))
    a = ap.parse_args()
    ens = Path(a.ensemble)
    if not ens.is_absolute():
        ens = ROOT / ens
    val = pd.read_csv(ens / "preds_val.csv")
    mal_v = is_malignant(val)
    if not 0 < mal_v.sum() < len(val):
        sys.exit("validation needs both malignant and benign cases")

    aucs = {k: float(roc_auc_score(mal_v, s)) for k, s in scores(val).items()}
    kind = max(aucs, key=aucs.get)
    sv = scores(val)[kind]
    thr = threshold_for(sv, mal_v, a.target)

    lines = [f"# Screening operating point — {ens.name}\n",
             f"Threshold chosen on **validation only** to catch {pct(a.target)} of cancers "
             f"(malignant = {', '.join(sorted(MALIGNANT))}), then applied unchanged.\n",
             "Malignant score compared on validation (AUC): "
             + ", ".join(f"{k} {v:.3f}" for k, v in aucs.items()) + f" → using **{kind}**.\n",
             "## Trade-off on validation\n",
             "| target sensitivity | threshold | sensitivity | specificity | referred / 1000 |",
             "|---:|---:|---:|---:|---:|"]
    for t in TARGETS_TABLE:
        th = threshold_for(sv, mal_v, t)
        r = rates(sv, mal_v, th)
        lines.append(f"| {pct(t)} | {th:.4f} | {pct(r['sensitivity'])} | "
                     f"{pct(r['specificity'])} | {r['referred_per_1000']:.0f} |")

    result = {"score": kind, "threshold": thr, "target_sensitivity": a.target,
              "val_auc": aucs, "parts": {"val": rates(sv, mal_v, thr)}}
    for part in EVAL_PARTS[1:]:
        f = ens / f"preds_{part}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        s, mal = scores(df)[kind], is_malignant(df)
        result["parts"][part] = r = rates(s, mal, thr)
        lines += ["", f"## {part} at the chosen threshold ({thr:.4f})\n",
                  f"- sensitivity **{pct(r['sensitivity'])}**, specificity {pct(r['specificity'])}, "
                  f"{r['referred_per_1000']:.0f} of 1000 people referred "
                  f"({r['n_malignant']:,} malignant of {r['n']:,})", "",
                  "| skin type | n | malignant | sensitivity | specificity |",
                  "|---|---:|---:|---:|---:|"]
        by = {}
        for g in sorted(df.skin_group.fillna("unknown").unique()):
            m = (df.skin_group.fillna("unknown") == g).to_numpy()
            by[g] = rg = rates(s[m], mal[m], thr)
            lines.append(f"| {g} | {rg['n']:,} | {rg['n_malignant']:,} | "
                         f"{pct(rg['sensitivity'])} | {pct(rg['specificity'])} |")
        r["by_skin_group"] = by

    (ens / "operating_point.json").write_text(json.dumps(result, indent=1))
    dest = Path(a.report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {ens / 'operating_point.json'}\n-> {dest}")


if __name__ == "__main__":
    main()
