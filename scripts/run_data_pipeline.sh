#!/usr/bin/env bash
# Build the whole SKINEX v2 dataset, step by step. Safe to re-run: every step resumes.
#
#   bash scripts/run_data_pipeline.sh            # ISIC (all years, incl. HAM10000) + Fitzpatrick17k
#   nohup bash scripts/run_data_pipeline.sh > outputs/logs/data_pipeline.log 2>&1 &   # keep running after logout
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1   # show progress in the log immediately (nohup buffers otherwise)
# refuse to start a second copy: two runs would overwrite each other's files
mkdir -p outputs/logs
exec 9>outputs/.pipeline.lock
flock -n 9 || { echo "pipeline is already running — not starting a second copy"; exit 1; }

echo "== 1/6 ISIC metadata (HAM10000, BCN20000, MSK, Challenges 2016-2020, archive) =="
python scripts/01_isic_metadata.py

echo "== 2/6 ISIC images (dry run first: size check) =="
python scripts/02_isic_download.py --dry-run
python scripts/02_isic_download.py --workers 16

echo "== 3/6 extra datasets =="
python scripts/03_external_datasets.py fitzpatrick17k || echo "fitzpatrick17k failed — continuing"
for ds in pad_ufes_20 ddi; do
  if [ -d "data/raw/$ds" ]; then
    python scripts/03_external_datasets.py "$ds" || echo "!! $ds import FAILED — see the error above"
  else
    echo "$ds not downloaded yet — skipped"
  fi
done

echo "== 4/6 merge + remove duplicates =="
python scripts/04_build_manifest.py --workers 16

echo "== 5/6 counts =="
python scripts/05_report_counts.py

echo "== 6/6 frozen group-aware splits =="
python scripts/06_make_splits.py || echo "split already exists (frozen) — kept as is"
