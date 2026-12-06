#!/usr/bin/env bash
# After the images are downloaded: rebuild groups -> counts -> frozen split -> train
# every candidate model (screening round) -> best ensemble. Runs on its own:
#
#   nohup bash scripts/run_unattended.sh > outputs/logs/unattended.log 2>&1 &
#   EPOCHS=20 MAX_TRAIN=0 nohup bash scripts/run_unattended.sh > outputs/logs/unattended.log 2>&1 &
# Default = screening round: 8 epochs on a class-balanced 30k subsample (MAX_TRAIN=0 = all).
#
# Stops BEFORE making the split if step 4 finds a giant group; the group diagnosis
# (diagnose_groups.py) is then run automatically and printed in the same log.
# Safe to re-run: the hash cache, the frozen split and finished runs are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs
exec 9>outputs/.unattended.lock
flock -n 9 || { echo "already running — not starting a second copy"; exit 1; }

PY=python; [ -x venv/bin/python ] && PY=venv/bin/python   # the project's venv, even if not activated

echo "== 4/6 merge + remove duplicates  $(date)"
if ! "$PY" scripts/04_build_manifest.py --workers 16; then
    echo "== step 4 stopped — running the group diagnosis so the cause is in this log  $(date)"
    "$PY" scripts/diagnose_groups.py || true
    exit 1
fi
echo "== 5/6 counts  $(date)"
# only a report: if it fails, say so and carry on (the split and training do not need it)
"$PY" scripts/05_report_counts.py || echo "!! step 5 (counts report) failed — continuing; see the error above"
echo "== 6/6 frozen split  $(date)"
if [ -f data/splits/split_v1.csv ]; then echo "split exists (frozen) — kept"; else "$PY" scripts/06_make_splits.py; fi

echo "== training (EPOCHS=${EPOCHS:-8}, MAX_TRAIN=${MAX_TRAIN:-30000})  $(date)"
EPOCHS=${EPOCHS:-8} MAX_TRAIN=${MAX_TRAIN:-30000} bash scripts/run_experiments.sh
echo "== all done  $(date)"
