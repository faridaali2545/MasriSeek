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

EXTRA=""; PERT=""
[[ -s cache/nbest/mgb3.jsonl ]] && EXTRA="--extra mgb3"
for c in snr10 phone; do [[ -s cache/nbest/casablanca_eg_$c.jsonl ]] && PERT="$PERT $c"; done
[[ -n "$PERT" ]] && PERT="--perturbed$PERT"
$PY scripts/07_train_em.py --name edit_eg --train eg_train $EXTRA $PERT
$PY scripts/08_stage1.py --split eg_dev --model edit_eg

if [[ -s cache/verify/eg_dev.jsonl ]]; then
  $PY scripts/10_fuse.py
fi
$PY scripts/11_evaluate.py --split eg_dev
echo "done: see results/tables/eg_dev.md and results/curves/"
