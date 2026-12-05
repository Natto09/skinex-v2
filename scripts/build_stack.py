#!/usr/bin/env python3
"""Search the best combination of ALL layers (base ensemble -> one-vs-rest head ->
malignant head -> pair experts) on validation, then score the frozen test once.

    python scripts/build_stack.py --base outputs/ensembles/ensemble_20261206

Pair experts are read from outputs/runs/pair_<A>_<B>/ (from run_pair_experts.sh).
Outputs: outputs/stacks/<name>/ (stack.json, preds_*, metrics_*) and
docs/results/stack.md — a table of how much each layer added. The stack dir can be
promoted with scripts/promote.py like any run or ensemble.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from skinex.experts.stack import (apply_stack, components, halves, layer_names, search,  # noqa: E402
                                  to_json)
from skinex.training.metrics import compute_metrics, summary_table  # noqa: E402
from skinex.data.taxonomy import CLASSES  # noqa: E402


def load(base: Path, part: str):
    b = pd.read_csv(base / f"preds_{part}.csv")
    experts = {}
    configured = {c.stem for c in (ROOT / "configs/train/pairs").glob("pair_*.yaml")}
    for d in sorted((ROOT / "outputs/runs").glob("pair_*")):
        f = d / f"preds_{part}.csv"
        if d.name not in configured:  # expert for a pair select_pairs.py no longer picks
            continue
        if f.exists():
            a, c = d.name.split("_")[1:3]
            experts[(a, c)] = pd.read_csv(f)
    return b, experts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ensemble or run dir")
    ap.add_argument("--name", default=f"stack_{date.today():%Y%m%d}")
    a = ap.parse_args()
    base = ROOT / a.base

    val, experts = load(base, "val")
    comp = components(val, experts)
    pairs = sorted(experts)
    print(f"layers available: {', '.join(k for k in comp if k != 'base')}")
    layers, trace = search(val.y.values, comp, pairs, halves(val))

    out = ROOT / "outputs/stacks" / a.name
    out.mkdir(parents=True, exist_ok=True)
    spec = {"base": a.base, "layers": to_json(layers)}
    (out / "stack.json").write_text(json.dumps(spec, indent=1))

    lines = [f"# Layer stack — {date.today()}\n",
             f"Base: `{a.base}`. Each layer was kept only if it improved the validation "
             "score on the whole validation set and on both random halves.\n",
             "| step | layer | settings | val score | gain |", "|---:|---|---|---:|---:|"]
    for i, t in enumerate(trace):
        ps = ", ".join(f"{k}={v}" for k, v in t["params"].items()) or "–"
        lines.append(f"| {i} | {t['layer']} | {ps} | {t['val_score']:.4f} | +{t['gain']:.4f} |")
    kept = {t["layer"] for t in trace}
    skipped = [n for n in layer_names(comp, pairs) if n not in kept]
    if skipped:
        lines.append(f"\nTried but not kept (no reliable gain): {', '.join(skipped)}")

    for part in ["val", "test", "external_test"]:
        if not (base / f"preds_{part}.csv").exists():
            continue
        df, ex = load(base, part)
        need = {tuple(l.pair) for l in layers if l.pair}
        if need - set(ex):
            print(f"skip {part}: no {part} predictions from pair expert(s) {sorted(need - set(ex))}")
            continue
        ex = {k: v for k, v in ex.items() if k in need}
        p = apply_stack(layers, components(df, ex))
        res = df[["path", "label", "y", "skin_group"]].copy()
        for i, c in enumerate(CLASSES):
            res[f"p_{c}"] = p[:, i]
        res.to_csv(out / f"preds_{part}.csv", index=False)
        m = compute_metrics(df.y.values, p, df.skin_group.values)
        (out / f"metrics_{part}.json").write_text(json.dumps(m, indent=1))
        if part != "val":
            before = compute_metrics(df.y.values, components(df, {})["base"], df.skin_group.values)
            lines += [f"\n## {part} (measured once)\n",
                      f"balanced accuracy: base {100 * before['balanced_accuracy']:.1f}% -> "
                      f"stack **{100 * m['balanced_accuracy']:.1f}%**\n", summary_table(m)]
    dest = ROOT / "docs/results/stack.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}\n-> {dest}")


if __name__ == "__main__":
    main()
