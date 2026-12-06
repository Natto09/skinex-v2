#!/usr/bin/env bash
# After the images are downloaded: rebuild groups -> counts -> frozen split -> train
# every candidate model (screening round) -> best ensemble. Runs on its own:
#
#   nohup bash scripts/run_unattended.sh > outputs/logs/unattended.log 2>&1 &
#   EPOCHS=20 nohup bash scripts/run_unattended.sh > outputs/logs/unattended.log 2>&1 &
#
# Stops BEFORE making the split if step 4 finds a giant group (see diagnose_groups.py).
# Safe to re-run: the hash cache, the frozen split and finished runs are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs
exec 9>outputs/.unattended.lock
flock -n 9 || { echo "already running — not starting a second copy"; exit 1; }

echo "== 4/6 merge + remove duplicates  $(date)"
python scripts/04_build_manifest.py --workers 16
echo "== 5/6 counts  $(date)"
python scripts/05_report_counts.py
echo "== 6/6 frozen split  $(date)"
if [ -f data/splits/split_v1.csv ]; then echo "split exists (frozen) — kept"; else python scripts/06_make_splits.py; fi

echo "== training (EPOCHS=${EPOCHS:-12})  $(date)"
EPOCHS=${EPOCHS:-12} bash scripts/run_experiments.sh
echo "== all done  $(date)"
