#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
  if ! command -v "$PYTHON" >/dev/null 2>&1; then
    PYTHON="python"
  fi
fi

"$PYTHON" scripts/run_baseline.py \
  --data-dir data/microscopygpt-c2db-stem/data \
  --output-dir outputs \
  --seed 42 \
  --val-frac 0.1 \
  --n-estimators 300 \
  --n-jobs -1
