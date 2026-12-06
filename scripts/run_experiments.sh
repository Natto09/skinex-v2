#!/usr/bin/env bash
# Train every candidate model, then find the best combination.
#
#   nohup bash scripts/run_experiments.sh > outputs/logs/experiments.log 2>&1 &
#   EPOCHS=12 bash scripts/run_experiments.sh            # quicker screening round
#   CONFIGS="convnextv2_base_384 eva02_base_448" bash scripts/run_experiments.sh
#
# Safe to re-run: finished runs are skipped, interrupted runs resume from last.pt.
#
# Safety nets (a run once hung for 15 h on CPU without a single epoch):
#   * smoke test first (SMOKE=0 skips it): 2,000 images, 1 epoch on the real GPUs. If it
#     fails, nothing long is started.
#   * stall watchdog: every run touches outputs/runs/<name>/heartbeat while it works; a run
#     silent for STALL_SEC (default 1800 = 30 min) is stopped and the next model starts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs
exec 9>outputs/.experiments.lock
flock -n 9 || { echo "experiments are already running — not starting a second copy"; exit 1; }

[ -f data/splits/split_v1.csv ] || { echo "no data/splits/split_v1.csv — run scripts/run_data_pipeline.sh first"; exit 1; }
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || true); [ "$NGPU" -ge 1 ] || NGPU=1
STALL_SEC=${STALL_SEC:-1800}; POLL_SEC=${POLL_SEC:-60}

# train_one <run dir> <train.py args...>: torchrun in its own process group + stall watchdog
train_one() {
  local run=$1; shift
  mkdir -p "$run"; touch "$run/heartbeat"
  setsid torchrun --standalone --nproc_per_node="$NGPU" scripts/train.py "$@" &
  local pid=$! age
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_SEC"
    age=$(( $(date +%s) - $(stat -c %Y "$run/heartbeat" 2>/dev/null || date +%s) ))
    if [ "$age" -gt "$STALL_SEC" ]; then
      echo "!! $(basename "$run"): no progress for $((age / 60)) min — stopping it (stall watchdog)"
      kill -TERM -- "-$pid" 2>/dev/null || true
      for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -KILL -- "-$pid" 2>/dev/null || true
      break
    fi
  done
  wait "$pid"
}

if [ "${SMOKE:-1}" = 1 ]; then
  first=${CONFIGS:-convnextv2_base_384}; first=${first%% *}
  echo "== smoke test: $first, 2,000 images, 1 epoch on $NGPU GPU(s)  $(date)"
  train_one outputs/smoke/smoke_check --config "configs/train/$first.yaml" --fresh \
      --set name=smoke_check --set out_dir=outputs/smoke --set epochs=1 \
      --set max_train_images=2000 --set tta=none --set log_every=20 \
    || { echo "!! smoke test FAILED — not starting the long runs (see the error above)"; exit 1; }
  echo "== smoke test passed  $(date)"
fi
CONFIGS=${CONFIGS:-"convnextv2_base_384 eva02_base_448 dinov2_vitb_392 effnetv2_m_384 swinv2_base_384"}
for c in $CONFIGS; do
  # a screening run (EPOCHS=n) gets its own name, so it never blocks or resumes a full run
  name=$c; EXTRA=()
  if [ -n "${EPOCHS:-}" ]; then name="${c}_e${EPOCHS}"; EXTRA=(--set "epochs=$EPOCHS"); fi
  if [ -f "outputs/runs/$name/preds_val.csv" ]; then echo "== $name already finished — skipped"; continue; fi
  echo "== training $name on $NGPU GPU(s)  $(date)"
  train_one "outputs/runs/$name" --config "configs/train/$c.yaml" --set "name=$name" "${EXTRA[@]}" \
    || echo "!! $c FAILED — continuing with the next model (see error above)"
done

echo "== choosing the best combination  $(date)"
python scripts/select_ensemble.py
