#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_bin="${TABLELENS_PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" && -z "${TABLELENS_PYTHON:-}" ]]; then
  python_bin="$HOME/.t3/worktrees/realtime-card-detection/comvision-two-players-de3c8e990a54d08d/.lane-local/venv-modern-tk/bin/python"
fi
if [[ ! -x "$python_bin" ]]; then
  printf 'TableLens needs a Python environment. Set TABLELENS_PYTHON to its Python executable.\n' >&2
  exit 1
fi

exec "$python_bin" app.py --game ygo --auto-scan \
  --ygo-data-dir data/ygo-demo --backbone draw2_hybrid \
  --draw2-dir data/draw2 --model data/draw2/ygo_yolo.pt \
  --detector-size 1920 --detector-confidence .25 --max-card-area-fraction .15 \
  --ygo-min-score .35 --ygo-min-margin .08 --max-frame-width 1280 "$@"
