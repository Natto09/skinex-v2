#!/usr/bin/env python3
"""Balance the 10-way decision between classes, without retraining.

The models see far more nevi (NV) than anything else, so when unsure they pick NV.
This learns one additive bias per class on the log-probabilities, chosen on VALIDATION
only to maximise balanced accuracy (the mean of the per-class sensitivities), then
applies it unchanged to test / external. It moves only the 10-way decision: the
malignant screening score (choose_threshold.py) does not use it.

    python scripts/calibrate_classes.py outputs/ensembles/ens_full

Writes <ensemble>/class_bias.json and docs/results/class_balance.md (--report).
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

from skinex.data.taxonomy import CLASSES  # noqa: E402
from skinex.training.metrics import frame_to_probs  # noqa: E402

STEPS = np.round(np.arange(-3.0, 3.01, 0.1), 2)


def per_class_sens(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Sensitivity of every class present in y (NaN for absent classes)."""
    out = np.full(len(CLASSES), np.nan)
    for c in np.unique(y):
        out[c] = (pred[y == c] == c).mean()
    return out


def balanced_acc(y: np.ndarray, logp: np.ndarray, bias: np.ndarray) -> float:
    return float(np.nanmean(per_class_sens(y, (logp + bias).argmax(1))))


def fit_bias(y: np.ndarray, logp: np.ndarray, rounds: int = 4) -> np.ndarray:
    """Coordinate ascent: for each class in turn, the bias that maximises balanced
    accuracy with the others fixed. Ties keep the smaller |bias| (stay close to 0)."""
    bias = np.zeros(logp.shape[1])
    best = balanced_acc(y, logp, bias)
    for _ in range(rounds):
        improved = False
        for c in range(len(bias)):
            for v in sorted(STEPS, key=abs):
                trial = bias.copy()
                trial[c] = v
                s = balanced_acc(y, logp, trial)
                if s > best + 1e-9:
                    best, bias, improved = s, trial, True
        if not improved:
            break
    return bias - bias.mean()          # only differences matter


def load(ens: Path, part: str):
    f = ens / f"preds_{part}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df[df.y >= 0]                 # weak labels have no class
    return df.y.to_numpy(), np.log(np.clip(frame_to_probs(df), 1e-8, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble", help="folder with preds_val.csv (and preds_test.csv ...)")
    ap.add_argument("--report", default=str(ROOT / "docs/results/class_balance.md"))
    a = ap.parse_args()
    ens = Path(a.ensemble)
    if not ens.is_absolute():
        ens = ROOT / ens
    val = load(ens, "val")
    if val is None:
        sys.exit(f"no {ens / 'preds_val.csv'}")
    bias = fit_bias(*val)

    lines = [f"# Class balance — {ens.name}\n",
             "One bias per class, chosen on **validation only** to maximise balanced "
             "accuracy, then applied unchanged. The malignant screening score is not "
             "affected.\n",
             "bias: " + ", ".join(f"{c} {b:+.2f}" for c, b in zip(CLASSES, bias)), ""]
    result = {"classes": CLASSES, "bias": bias.tolist(), "parts": {}}
    for part in ("val", "test", "external_test"):
        d = load(ens, part)
        if d is None:
            continue
        y, logp = d
        before = per_class_sens(y, logp.argmax(1))
        after = per_class_sens(y, (logp + bias).argmax(1))
        result["parts"][part] = {"balanced_accuracy_before": float(np.nanmean(before)),
                                 "balanced_accuracy_after": float(np.nanmean(after)),
                                 "per_class_after": dict(zip(CLASSES, after.tolist()))}
        lines += [f"## {part}: balanced accuracy {100 * np.nanmean(before):.1f}% → "
                  f"**{100 * np.nanmean(after):.1f}%**\n",
                  "| class | n | before | after |", "|---|---:|---:|---:|"]
        for i, c in enumerate(CLASSES):
            if not np.isnan(before[i]):
                lines.append(f"| {c} | {(y == i).sum():,} | {100 * before[i]:.0f}% | "
                             f"{100 * after[i]:.0f}% |")
        lines.append("")

    (ens / "class_bias.json").write_text(json.dumps(result, indent=1))
    dest = Path(a.report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {ens / 'class_bias.json'}\n-> {dest}")


if __name__ == "__main__":
    main()
