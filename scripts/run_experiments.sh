#!/usr/bin/env bash
# Train every candidate model, then find the best combination.
#
#   nohup bash scripts/run_experiments.sh > outputs/logs/experiments.log 2>&1 &
#   EPOCHS=12 bash scripts/run_experiments.sh            # quicker screening round
#   EPOCHS=8 MAX_TRAIN=30000 bash scripts/run_experiments.sh   # screening on a class-balanced
#                                         # 30k subsample (all rare-class images kept)
#   CONFIGS="convnextv2_base_384 eva02_base_448" bash scripts/run_experiments.sh
#
# Safe to re-run: finished runs are skipped, interrupted runs resume from last.pt.
#
# GPU use (MODE=auto, the default):
#   * 2+ models waiting and 2+ GPUs -> "parallel": every GPU trains its own model and takes
#     the next one from the queue when it is done (no GPU-to-GPU waiting). Each run uses
#     accum_scale=<number of GPUs>, so its effective batch equals the all-GPU run.
#   * only 1 model waiting -> "ddp": all GPUs train that one model together.
#   MODE=parallel or MODE=ddp forces one. Log lines of a run start with [run name].
#
# Safety nets (a run once hung for 15 h on CPU without a single epoch):
#   * smoke test first (SMOKE=0 skips it): 2,000 images, 1 epoch on every GPU in the mode
#     that will be used. If it fails, nothing long is started.
#   * stall watchdog: every run touches <run dir>/heartbeat while it works; a run silent
#     for STALL_SEC (default 1800 = 30 min) is stopped and the next model starts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs
exec 9>outputs/.experiments.lock
flock -n 9 || { echo "experiments are already running — not starting a second copy"; exit 1; }

[ -f data/splits/split_v1.csv ] || { echo "no data/splits/split_v1.csv — run scripts/run_data_pipeline.sh first"; exit 1; }
# shared: NGPU, PY, TORCHRUN, train_one (venv launcher + stall watchdog)
source scripts/_train_lib.sh
CONFIGS=${CONFIGS:-"convnextv2_base_384 eva02_base_448 dinov2_vitb_392 effnetv2_m_384 swinv2_base_384"}

run_name() {  # a screening run (EPOCHS / MAX_TRAIN) gets its own name, never blocks a full run
  local n=$1
  [ -z "${EPOCHS:-}" ] || n="${n}_e${EPOCHS}"
  [ "${MAX_TRAIN:-0}" = 0 ] || n="${n}_n$((MAX_TRAIN / 1000))k"
  echo "$n"
}
PENDING=()
for c in $CONFIGS; do
  name=$(run_name "$c")
  if [ -f "outputs/runs/$name/preds_val.csv" ]; then echo "== $name already finished — skipped"
  else PENDING+=("$c"); fi
done

MODE=${MODE:-auto}
if [ "$MODE" = auto ]; then
  if [ "$NGPU" -ge 2 ] && [ "${#PENDING[@]}" -ge 2 ]; then MODE=parallel; else MODE=ddp; fi
fi
echo "== ${#PENDING[@]} model(s) to train, $NGPU GPU(s), mode: $MODE"

train_model() {  # <config> <gpu>
  local name extra=()
  name=$(run_name "$1")
  [ -z "${EPOCHS:-}" ] || extra+=(--set "epochs=$EPOCHS")
  [ "${MAX_TRAIN:-0}" = 0 ] || extra+=(--set "max_train_images=$MAX_TRAIN")
  echo "== training $name on GPU(s) $2  $(date)"
  if train_one "$name" "$2" "outputs/runs/$name" --config "configs/train/$1.yaml" \
       --set "name=$name" "${extra[@]}"; then
    echo "== $name finished  $(date)"
  else
    echo "!! $name FAILED — continuing with the next model (see its [$name] lines above)"
  fi
}

smoke() {  # <config> <gpu> <tag>
  train_one "$3" "$2" "outputs/smoke/$3" --config "configs/train/$1.yaml" --fresh \
    --set "name=$3" --set out_dir=outputs/smoke --set epochs=1 \
    --set max_train_images=2000 --set subsample_keep_skin=none --set tta=none --set log_every=20
}

if [ "${#PENDING[@]}" -gt 0 ] && [ "${SMOKE:-1}" = 1 ]; then
  echo "== smoke test: ${PENDING[0]}, 2,000 images, 1 epoch ($MODE)  $(date)"
  ok=1
  if [ "$MODE" = parallel ]; then
    pids=()
    for ((g = 0; g < NGPU; g++)); do smoke "${PENDING[0]}" "$g" "smoke_gpu$g" & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p" || ok=0; done
  else
    smoke "${PENDING[0]}" all smoke_ddp || ok=0
  fi
  [ "$ok" = 1 ] || { echo "!! smoke test FAILED — not starting the long runs (see the error above)"; exit 1; }
  echo "== smoke test passed  $(date)"
fi

if [ "$MODE" = parallel ]; then
  # one worker per GPU; a worker claims the next model with an atomic mkdir
  claims=outputs/.claims; rm -rf "$claims"; mkdir -p "$claims"
  worker() {
    for c in "${PENDING[@]}"; do
      mkdir "$claims/$c" 2>/dev/null || continue
      train_model "$c" "$1"
    done
  }
  pids=()
  for ((g = 0; g < NGPU; g++)); do worker "$g" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || true; done
  rm -rf "$claims"
else
  for c in "${PENDING[@]}"; do train_model "$c" all; done
fi

echo "== choosing the best combination  $(date)"
"$PY" scripts/select_ensemble.py
