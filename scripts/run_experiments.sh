#!/usr/bin/env bash
# Every training and evaluation run of the study, in priority order.
# A run is skipped when results/runs/<name>.json already exists, so the script can be restarted.
# Usage (from the repository root):  bash scripts/run_experiments.sh [phase ...]
set -u
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/Scripts/python.exe}"
[ -x "$PY" ] || PY=python
export PYTHONPATH=src PYTHONIOENCODING=utf-8
mkdir -p results/logs results/runs

run() {
  local name="$1"; shift
  if [ -f "results/runs/${name}.json" ]; then echo "skip ${name}"; return; fi
  echo "$(date +%H:%M:%S) start ${name}"
  "$PY" src/train.py --name "$name" "$@" > "results/logs/${name}.log" 2>&1 \
    && echo "$(date +%H:%M:%S) done  ${name}: $(tail -1 results/logs/${name}.log)" \
    || echo "$(date +%H:%M:%S) FAILED ${name} (see results/logs/${name}.log)"
}

R50="--arch resnet50 --lr 3e-4"
R18="--arch resnet18 --lr 3e-4"
CNX="--arch convnext_tiny --lr 2e-4"
MBV="--arch mobilenet_v3_large --lr 5e-4"
SCN="--arch smallcnn --no-pretrained --lr 1e-3 --steps 6000 --eval-every 200"
IATFT="--arch iat --opt adam --lr 1e-4"
IATIN="--arch iat_imagenet --opt adam --lr 1e-4"

phase1() {  # zero shot specialist, first trained readers, learning rate check on validation
  run iat_released_full --arch iat --view full --steps 0 --no-amp
  run iat_released_crop --arch iat --view crop --steps 0 --no-amp
  run r50_crop_s0 $R50 --view crop --seed 0 --save-ckpt
  run iatft_crop_s0 $IATFT --view crop --seed 0 --save-ckpt
  run lrcheck_r50_1e-4 --arch resnet50 --lr 1e-4 --view crop --seed 0
  run lrcheck_r50_1e-3 --arch resnet50 --lr 1e-3 --view crop --seed 0
  run r18_crop_s0 $R18 --view crop --seed 0
  run cnxt_crop_s0 $CNX --view crop --seed 0
  run mbv3_crop_s0 $MBV --view crop --seed 0
  run smallcnn_crop_s0 $SCN --view crop --seed 0
  run iatin_crop_s0 $IATIN --view crop --seed 0
  run r50_full_s0 $R50 --view full --seed 0
  run iatft_full_s0 $IATFT --view full --seed 0
}

phase2() {  # more seeds for every main configuration
  for s in 1 2; do
    run r50_crop_s$s $R50 --view crop --seed $s
    run iatft_crop_s$s $IATFT --view crop --seed $s
    run iatin_crop_s$s $IATIN --view crop --seed $s
    run r18_crop_s$s $R18 --view crop --seed $s
    run cnxt_crop_s$s $CNX --view crop --seed $s
    run mbv3_crop_s$s $MBV --view crop --seed $s
    run smallcnn_crop_s$s $SCN --view crop --seed $s
    run r50_full_s$s $R50 --view full --seed $s
    run iatft_full_s$s $IATFT --view full --seed $s
  done
}

phase3() {  # how much real data a small reader needs
  for f in 10 25 50; do
    for s in 0 1 2; do
      run r50_crop_f${f}_s$s $R50 --view crop --frac 0.$f --seed $s
      run iatft_crop_f${f}_s$s $IATFT --view crop --frac 0.$f --seed $s
    done
  done
}

phase4() {  # synthetic clocks only, and synthetic pretraining before real photos
  run r50_synthonly_s0 $R50 --view crop --data synth --steps 6000 --eval-every 500 --select last --save-ckpt --seed 0
  for s in 0 1 2; do
    run r50_synth2real_s$s $R50 --view crop --seed $s --init data_cache/ckpt/r50_synthonly_s0.pt
  done
}

phase5() {  # design ablations
  for s in 0 1 2; do
    run r50_crop_joint_s$s $R50 --view crop --head joint --seed $s
  done
  run r50_crop_noaug_s0 $R50 --view crop --aug none --seed 0
  run r50_crop_ls_s0 $R50 --view crop --smoothing 0.1 --seed 0
}

phases="${*:-1 2 3 4 5}"
for p in $phases; do echo "=== phase $p"; "phase$p"; done
echo "$(date +%H:%M:%S) all requested phases finished"
