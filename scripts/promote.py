#!/usr/bin/env python3
"""Make a run or an ensemble the new champion — only if it beats the current one on the
frozen test set and no skin-type group gets worse.

    python scripts/promote.py outputs/ensembles/ensemble_20261206
    python scripts/promote.py outputs/runs/convnextv2_base_384
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from skinex.training.metrics import compute_metrics, frame_to_probs  # noqa: E402
from skinex.training.registry import compare  # noqa: E402

REG = ROOT / "outputs/registry/champion.json"
HISTORY = ROOT / "docs/results/model_history.md"


def test_metrics(cand: Path) -> dict:
    """Recomputed from the predictions: a stored metrics file may follow an older rule."""
    df = pd.read_csv(cand / "preds_test.csv")
    return compute_metrics(df.y.values, frame_to_probs(df), df.skin_group.values)


def test_fingerprint(cand: Path) -> str:
    paths = pd.read_csv(cand / "preds_test.csv", usecols=["path"]).path
    return hashlib.sha1("\n".join(paths).encode()).hexdigest()[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", help="outputs/runs/<name> or outputs/ensembles/<name>")
    a = ap.parse_args()
    cand = (ROOT / a.candidate).resolve()
    new = test_metrics(cand)
    fp = test_fingerprint(cand)
    champ = json.loads(REG.read_text()) if REG.exists() else None
    if champ and champ["test_fingerprint"] != fp:
        sys.exit("candidate was tested on a different test set than the champion — not comparable")

    old = champ["metrics_test"] if champ else None
    if champ and (ROOT / champ["candidate"] / "preds_test.csv").exists():
        old = test_metrics(ROOT / champ["candidate"])
    elif champ:
        print("!! champion predictions are gone - using its stored metrics")
    ok, reasons = compare(new, old)
    print(("ACCEPTED" if ok else "REJECTED") + ":\n  " + "\n  ".join(reasons))
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    if not HISTORY.exists():
        HISTORY.write_text("# Model history (champion / challenger on the frozen test set)\n\n"
                           "| date | candidate | balanced acc | malignant sens | result |\n"
                           "|---|---|---:|---:|---|\n", encoding="utf-8")
    ms = new["malignant"]["sensitivity"]
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(f"| {date.today()} | {cand.name} | {100 * new['balanced_accuracy']:.1f}% | "
                f"{'–' if ms is None else f'{100 * ms:.1f}%'} | "
                f"{'✅ champion' if ok else '❌ ' + '; '.join(reasons)} |\n")
    if ok:
        REG.parent.mkdir(parents=True, exist_ok=True)
        REG.write_text(json.dumps({"candidate": str(cand.relative_to(ROOT)), "date": str(date.today()),
                                   "test_fingerprint": fp, "metrics_test": new}, indent=1))
        print(f"-> {REG}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
