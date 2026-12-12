#!/usr/bin/env bash
# Start a long job OUTSIDE the terminal's service, so it survives the terminal.
#
#   bash scripts/launch.sh <name> [KEY=value ...] -- <command ...>
#   bash scripts/launch.sh full EPOCHS=8 MAX_TRAIN=0 SMOKE=0 -- bash scripts/run_experiments.sh
#
# Why: the HPC terminal is code-server, a system service. Anything started from it, even
# with setsid nohup, is killed when that service restarts (this killed two full runs, see
# CLAUDE.md). Here the job runs as a systemd user unit (user@<uid>.service; Linger=yes
# keeps it alive with nobody logged in). Without a systemd user manager it falls back to
# setsid nohup.
#
# Output is appended to outputs/logs/<name>.log. Then:
#   systemctl --user status <name>      is it running?
#   systemctl --user stop <name>        stop it (and everything it started)
set -euo pipefail
cd "$(dirname "$0")/.."

usage() { echo "usage: bash scripts/launch.sh <name> [KEY=value ...] -- <command ...>" >&2; exit 2; }
[ $# -ge 3 ] || usage
name=$1; shift
[[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "name: letters, digits, _ and - only" >&2; exit 2; }
vars=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  [[ $1 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || usage
  vars+=("$1"); shift
done
[ "${1:-}" = "--" ] && [ $# -ge 2 ] || usage
shift

export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
systemd=0
command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1 && systemd=1
if [ "$systemd" = 1 ] && systemctl --user is-active --quiet "$name"; then
  echo "'$name' is already running (systemctl --user status $name) — not starting it twice" >&2
  exit 1
fi

mkdir -p outputs/logs
log="$PWD/outputs/logs/$name.log"
echo "== launch $name  $(date)" >> "$log"

if [ "$systemd" = 1 ]; then
  setenv=(--setenv="PATH=$PATH")
  for v in ${vars[@]+"${vars[@]}"}; do setenv+=(--setenv="$v"); done
  # --collect: forget the unit when it ends, so the same name can be used again
  systemd-run --user --unit="$name" --collect --same-dir "${setenv[@]}" \
    -p StandardOutput="append:$log" -p StandardError="append:$log" -- "$@"
  echo "started '$name' as a systemd user unit -> $log"
  echo "status: systemctl --user status $name    stop: systemctl --user stop $name"
else
  env ${vars[@]+"${vars[@]}"} setsid nohup "$@" >> "$log" 2>&1 < /dev/null &
  echo "no systemd user manager: started '$name' with setsid nohup (pid $!) -> $log"
  echo "WARNING: this job dies if the terminal's service restarts"
fi
