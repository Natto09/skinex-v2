#!/usr/bin/env python3
"""Compare all trained runs and find the best combination (ensemble).

Selection uses VALIDATION predictions only. The frozen test / external sets are
scored once at the end and written to docs/results/experiments.md.

    python scripts/select_ensemble.py                      # all runs in outputs/runs
    python scripts/select_ensemble.py --runs a b c --name ens_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skinex.data.taxonomy import EVAL_PARTS  # noqa: E402
from skinex.training.ensemble import aligned, combine_frames, greedy_select, load_run_preds  # noqa: E402
from skinex.training.metrics import (compute_metrics, frame_to_probs, selection_score,  # noqa: E402
                                     summary_table)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="run names in outputs/runs (default: all finished)")
    ap.add_argument("--name", default=f"ensemble_{date.today():%Y%m%d}")
    a = ap.parse_args()

    runs_dir = ROOT / "outputs/runs"
    names = a.runs or sorted(p.parent.name for p in runs_dir.glob("*/preds_val.csv")
                             if not is_pair_expert(p.parent))
    if not names:
        sys.exit("no finished runs (need outputs/runs/<name>/preds_val.csv)")
    frames = {n: load_run_preds(runs_dir / n, "val") for n in names}
    y, groups, probs = aligned(frames)

    lines = [f"# Experiments — {date.today()}\n",
             "Model choice and ensemble use **validation** data only; test numbers are "
             "never used to choose (but they have been looked at before).\n",
             "## Single models (validation)\n",
             "| run | score | balanced acc | malignant sens | dark-skin bal. acc (classes with n >= 5) |",
             "|---|---:|---:|---:|---:|"]
    for n in names:
        m = compute_metrics(y, probs[n], groups)
        dark = (m.get("by_skin_group") or {}).get("dark(V-VI)", {}).get("balanced_accuracy")
        lines.append(f"| {n} | {selection_score(m):.4f} | {100 * m['balanced_accuracy']:.1f}% | "
                     f"{_pct(m['malignant']['sensitivity'])} | {_pct(dark)} |")

    weights, trace = greedy_select(y, probs)
    lines += ["", "## Best combination (greedy selection on validation)\n",
              "| step | added | val score |", "|---:|---|---:|"]
    lines += [f"| {i + 1} | {n} | {s:.4f} |" for i, (n, s) in enumerate(trace)]
    lines += ["", "weights: " + ", ".join(f"{n} {w:.2f}" for n, w in weights.items()), ""]
    print("\n".join(lines))

    out = ROOT / "outputs/ensembles" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "weights.json").write_text(json.dumps(weights, indent=1))
    for part in EVAL_PARTS:
        lack = [n for n in weights if not (runs_dir / n / f"preds_{part}.csv").exists()]
        if lack:
            if len(lack) < len(weights):
                print(f"!! no {part} result: {', '.join(lack)} has no preds_{part}.csv "
                      "(trained on an older split?)")
            continue
        fr = {n: load_run_preds(runs_dir / n, part) for n in weights}
        mixed = combine_frames(fr, weights)
        mixed.to_csv(out / f"preds_{part}.csv", index=False)
        m = compute_metrics(mixed.y.values, frame_to_probs(mixed), mixed.skin_group.values)
        (out / f"metrics_{part}.json").write_text(json.dumps(m, indent=1))
        if part != "val":
            lines += [f"## Ensemble on {part} (not used to choose)\n", summary_table(m), ""]

    dest = ROOT / "docs/results/experiments.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {out}\n-> {dest}")


def is_pair_expert(run: Path) -> bool:
    cfg = run / "config.json"
    return cfg.exists() and bool(json.loads(cfg.read_text()).get("train_classes"))


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


if __name__ == "__main__":
    main()
