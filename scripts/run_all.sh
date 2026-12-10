#!/usr/bin/env bash
# The whole study from an empty data_cache: data, detector, inputs, every run, tables, figures, documents.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/Scripts/python.exe}"
[ -x "$PY" ] || PY=python
export PYTHONPATH=src PYTHONIOENCODING=utf-8
[ -f data_cache/meta.parquet ] || "$PY" src/data.py
[ -f data_cache/detections.parquet ] || "$PY" src/detect.py
[ -f results/rulecheck.json ] || "$PY" src/rulecheck.py
RULE=$("$PY" -c "from utils import crop_rule; print(crop_rule())")
[ -f data_cache/arrays/full.npy ] || "$PY" src/views.py --view full
[ -f "data_cache/arrays/crop_${RULE}.npy" ] || "$PY" src/views.py --view crop --rule "$RULE"
[ -f data_cache/arrays/synclock_100k.npy ] || "$PY" src/synth.py --n 100000
bash scripts/run_experiments.sh 1 2 3 4 5
for v in full crop; do [ -f "results/runs/vlm_Qwen2-VL-2B-Instruct_${v}.json" ] || "$PY" src/vlm.py --view "$v"; done
[ -f results/efficiency.json ] || "$PY" src/efficiency.py
"$PY" src/evaluate.py
"$PY" src/figures.py
