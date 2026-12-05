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

from skinex.training.ensemble import aligned, combine, greedy_select, load_run_preds  # noqa: E402
from skinex.training.metrics import (compute_metrics, preds_to_frame, selection_score,  # noqa: E402
                                     summary_table)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="run names in outputs/runs (default: all finished)")
    ap.add_argument("--name", default=f"ensemble_{date.today():%Y%m%d}")
    a = ap.parse_args()

    runs_dir = ROOT / "outputs/runs"
    names = a.runs or sorted(p.parent.name for p in runs_dir.glob("*/preds_val.csv"))
    if not names:
        sys.exit("no finished runs (need outputs/runs/<name>/preds_val.csv)")
    frames = {n: load_run_preds(runs_dir / n, "val") for n in names}
    y, groups, probs = aligned(frames)

    lines = [f"# Experiments — {date.today()}\n",
             "Model choice and ensemble use **validation** data only; test numbers are "
             "measured once, afterwards.\n",
             "## Single models (validation)\n",
             "| run | score | balanced acc | malignant sens | dark-skin bal. acc |",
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
    for part in ["val", "test", "external_test"]:
        if not all((runs_dir / n / f"preds_{part}.csv").exists() for n in weights):
            continue
        fr = {n: load_run_preds(runs_dir / n, part) for n in weights}
        yp, gp, pp = aligned(fr)
        mix = combine(pp, weights)
        ref = next(iter(fr.values()))
        preds_to_frame(ref, mix).to_csv(out / f"preds_{part}.csv", index=False)
        m = compute_metrics(yp, mix, gp)
        (out / f"metrics_{part}.json").write_text(json.dumps(m, indent=1))
        if part != "val":
            lines += [f"## Ensemble on {part} (measured once)\n", summary_table(m), ""]

    dest = ROOT / "docs/results/experiments.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {out}\n-> {dest}")


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


if __name__ == "__main__":
    main()
