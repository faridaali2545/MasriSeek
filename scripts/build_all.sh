#!/usr/bin/env bash
# CPU part of the pipeline, in order. GPU steps (04_decode, 09_verify) run on Kaggle/Colab and
# their caches are pulled from the private HF dataset repo before this script.
#   bash scripts/build_all.sh            # everything on EG-dev (Weeks 1-5)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python"

$PY scripts/02_splits.py --corpus casablanca_eg --prefix eg
$PY scripts/03_queries.py --split eg_dev
$PY scripts/05_wer.py --split eg_dev
$PY scripts/06_baselines.py --split eg_dev --tune
$PY scripts/08_stage1.py --split eg_dev --only S1-U
$PY scripts/13_gate.py --split eg_dev

# main error model: EG-train only (chosen on EG-dev, see CHANGES.md)
$PY scripts/07_train_em.py --name edit_eg --train eg_train
$PY scripts/08_stage1.py --split eg_dev --model edit_eg

# training-data ablations: perturbed EG-train copies and MGB-3 train, alone and together
PERT=""
for c in snr10 phone; do [[ -s cache/nbest/casablanca_eg_$c.jsonl ]] && PERT="$PERT $c"; done
if [[ -n "$PERT" ]]; then
  $PY scripts/07_train_em.py --name edit_eg_pert --train eg_train --perturbed $PERT
  $PY scripts/08_stage1.py --split eg_dev --model edit_eg_pert --only S1
fi
if [[ -s cache/nbest/mgb3.jsonl ]]; then
  $PY scripts/07_train_em.py --name edit_eg_mgb3 --train eg_train --extra mgb3
  $PY scripts/08_stage1.py --split eg_dev --model edit_eg_mgb3 --only S1
  if [[ -n "$PERT" ]]; then
    $PY scripts/07_train_em.py --name edit_eg_full --train eg_train --extra mgb3 --perturbed $PERT
    $PY scripts/08_stage1.py --split eg_dev --model edit_eg_full --only S1
  fi
fi

if [[ -s cache/verify/eg_dev.jsonl ]]; then
  $PY scripts/10_fuse.py
fi
$PY scripts/11_evaluate.py --split eg_dev
echo "done: see results/tables/eg_dev.md and results/curves/"
