# Shared by run_experiments.sh and run_pair_experts.sh (source it after `cd` to the repo).
# Sets NGPU, PY, TORCHRUN and defines train_one: one torchrun job with the stall watchdog.
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || true); [ "$NGPU" -ge 1 ] || NGPU=1
STALL_SEC=${STALL_SEC:-1800}; POLL_SEC=${POLL_SEC:-60}
# always the project's venv: a bare `torchrun` once resolved to /usr/bin/torchrun (system
# torch 2.7, no timm) and every run died at once. TORCHRUN overrides (tests use a fake).
PY=${PY:-python}; [ -x venv/bin/python ] && PY=venv/bin/python
read -r -a TORCHRUN <<< "${TORCHRUN:-$PY -m torch.distributed.run}"
"$PY" -c "import torch; print('== torch', torch.__version__, '| CUDA', torch.version.cuda, '|',
  f'{torch.cuda.device_count()} GPU(s) usable' if torch.cuda.is_available() else 'NO usable GPU')" || true

# train_one <tag> <gpu: "all" or an index> <run dir> <train.py args...>
# torchrun in its own process group, output prefixed with [tag], plus the stall watchdog
train_one() {
  local tag=$1 gpu=$2 run=$3; shift 3
  local pid age
  mkdir -p "$run"; touch "$run/heartbeat"
  if [ "$gpu" = all ]; then
    setsid "${TORCHRUN[@]}" --standalone --nproc_per_node="$NGPU" scripts/train.py "$@" \
      > >(sed -u "s/^/[$tag] /") 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$gpu setsid "${TORCHRUN[@]}" --standalone --nproc_per_node=1 scripts/train.py \
      "$@" --set "accum_scale=$NGPU" > >(sed -u "s/^/[$tag] /") 2>&1 &
  fi
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_SEC"
    age=$(( $(date +%s) - $(stat -c %Y "$run/heartbeat" 2>/dev/null || date +%s) ))
    if [ "$age" -gt "$STALL_SEC" ]; then
      echo "!! $tag: no progress for $((age / 60)) min — stopping it (stall watchdog)"
      kill -TERM -- "-$pid" 2>/dev/null || true
      for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -KILL -- "-$pid" 2>/dev/null || true
      break
    fi
  done
  wait "$pid"
}

