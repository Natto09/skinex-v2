#!/usr/bin/env bash
# Train every pair expert written by scripts/select_pairs.py, then search the best
# layer stack on top of the base ensemble.
#
#   BASE=outputs/ensembles/ensemble_20261206 nohup bash scripts/run_pair_experts.sh > outputs/logs/pairs.log 2>&1 &
#
# Safe to re-run: finished experts are skipped, interrupted ones resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs
exec 9>outputs/.experiments.lock          # same lock as run_experiments.sh: one GPU job at a time
flock -n 9 || { echo "another training job is running — not starting"; exit 1; }
: "${BASE:?set BASE=outputs/ensembles/<name> (the base ensemble)}"

source scripts/_train_lib.sh   # NGPU, PY, TORCHRUN, train_one (venv launcher + stall watchdog)
shopt -s nullglob
cfgs=(configs/train/pairs/pair_*.yaml)
[ ${#cfgs[@]} -gt 0 ] || { echo "no pair configs — run scripts/select_pairs.py --base $BASE first"; exit 1; }
for cfg in "${cfgs[@]}"; do
  name=$(basename "$cfg" .yaml)
  if [ -f "outputs/runs/$name/preds_val.csv" ]; then echo "== $name already finished — skipped"; continue; fi
  echo "== training $name on $NGPU GPU(s)  $(date)"
  train_one "$name" all "outputs/runs/$name" --config "$cfg" \
    || echo "!! $name FAILED — continuing (see its [$name] lines above)"
done

echo "== searching the best layer stack  $(date)"
"$PY" scripts/build_stack.py --base "$BASE"
