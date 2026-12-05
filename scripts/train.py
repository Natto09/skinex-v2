#!/usr/bin/env python3
"""Train one model. Re-running the same command resumes from the last epoch.

    # 2 GPUs
    torchrun --nproc_per_node=2 scripts/train.py --config configs/train/convnextv2_base_384.yaml
    # quick screening run: fewer epochs
    torchrun --nproc_per_node=2 scripts/train.py --config configs/train/eva02_base_448.yaml --set epochs=12
    # warm-start a new version from the champion
    torchrun --nproc_per_node=2 scripts/train.py --config configs/train/convnextv2_base_384.yaml \\
        --set name=convnextv2_v2 --set init_from=outputs/runs/convnextv2_base_384/best.pt

Outputs in outputs/runs/<name>/: last.pt (resume), best.pt (EMA weights), history.jsonl,
preds_{val,test,external_test}.csv, metrics_*.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skinex.training.config import load_config  # noqa: E402
from skinex.training.engine import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--fresh", action="store_true", help="ignore last.pt and start over")
    a = ap.parse_args()
    train(load_config(a.config, a.set), ROOT, fresh=a.fresh)


if __name__ == "__main__":
    main()
