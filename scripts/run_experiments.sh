#!/usr/bin/env bash
# Train every candidate model, then find the best combination.
#
#   nohup bash scripts/run_experiments.sh > outputs/logs/experiments.log 2>&1 &
#   EPOCHS=12 bash scripts/run_experiments.sh            # quicker screening round
#   CONFIGS="convnextv2_base_384 eva02_base_448" bash scripts/run_experiments.sh
#
# Safe to re-run: finished runs are skipped, interrupted runs resume from last.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs
exec 9>outputs/.experiments.lock
flock -n 9 || { echo "experiments are already running — not starting a second copy"; exit 1; }

[ -f data/splits/split_v1.csv ] || { echo "no data/splits/split_v1.csv — run scripts/run_data_pipeline.sh first"; exit 1; }
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NGPU" -ge 1 ] || NGPU=1
CONFIGS=${CONFIGS:-"convnextv2_base_384 eva02_base_448 dinov2_vitb_392 effnetv2_m_384 swinv2_base_384"}
for c in $CONFIGS; do
  # a screening run (EPOCHS=n) gets its own name, so it never blocks or resumes a full run
  name=$c; EXTRA=()
  if [ -n "${EPOCHS:-}" ]; then name="${c}_e${EPOCHS}"; EXTRA=(--set "epochs=$EPOCHS"); fi
  if [ -f "outputs/runs/$name/preds_val.csv" ]; then echo "== $name already finished — skipped"; continue; fi
  echo "== training $name on $NGPU GPU(s)  $(date)"
  torchrun --standalone --nproc_per_node="$NGPU" scripts/train.py \
      --config "configs/train/$c.yaml" --set "name=$name" "${EXTRA[@]}" \
    || echo "!! $c FAILED — continuing with the next model (see error above)"
done

echo "== choosing the best combination  $(date)"
python scripts/select_ensemble.py
