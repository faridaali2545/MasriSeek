#!/usr/bin/env bash
# The v2 single run on the untouched sets, from the commit tagged `spec-v2`. Every value is frozen in
# configs/frozen_v2.yaml before this script runs; nothing is tuned on these sets.
#
#   bash scripts/final_run_v2.sh before   # part 1 (CPU, after the decodes): B2-5b, S1 and S1-U on every
#                                         #   untouched set and absent set, then push runs (Kaggle job F
#                                         #   verifies MGB-3u and ma_test on GPU)
#   bash scripts/final_run_v2.sh after    # part 2 (CPU, after pulling cache/verify): fusion, trust layer,
#                                         #   strata, questions, dialect matrix, scale ladder, audit pack, claims
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python"
MODE="${1:-}"
FLAG="--i-am-running-the-final-test"
DIALECTS="dz jo mr ps ae ye"
UNTOUCHED="mgb3u_test ma_test $(for d in $DIALECTS; do printf '%s_test ' "$d"; done)"
VERIFIED="mgb3u_test ma_test"
ABSENT="mgb3u_absent_test ma_absent_test"

git describe --tags --exact-match 2>/dev/null | grep -qx "spec-v2" \
  || { echo "check out the commit tagged spec-v2 first"; exit 1; }
for f in models/edit_eg.npz models/fusion.json models/calibrator.json models/question_eg.json \
         configs/tuned_baselines.json; do
  [[ -s "$f" ]] || { echo "missing $f"; exit 1; }
done

if [[ "$MODE" == "before" ]]; then
  for s in $UNTOUCHED $ABSENT; do
    $PY scripts/06_baselines.py --split "$s" $FLAG          # every query file's SHA-256 is checked on load
    $PY scripts/08_stage1.py --split "$s" --model edit_eg --only S1 S1-U $FLAG
  done
  echo "now: python scripts/sync_cache.py push --repo <cache repo> --what runs, then gpu_jobs.ipynb job F"
elif [[ "$MODE" == "after" ]]; then
  for s in $VERIFIED $ABSENT; do
    [[ -s cache/verify/$s.jsonl ]] || { echo "missing cache/verify/$s.jsonl (gpu_jobs.ipynb job F)"; exit 1; }
  done
  for s in $VERIFIED; do
    $PY scripts/10_fuse.py --apply "$s" $FLAG                 # the fusion refits on eg_dev exactly as frozen
    $PY scripts/18_detect.py --split "$s" $FLAG               # ATWV, ✓, not in the archive, C-2, D-2, S-5
    $PY scripts/19_covariates.py --split "$s" $FLAG           # D-3
  done
  $PY scripts/20_prosody.py --split eg_test $FLAG && $PY scripts/21_question.py --split eg_test $FLAG    # Q-1..Q-3
  if [[ -s models/question_ma.json ]]; then
    $PY scripts/20_prosody.py --split ma_test $FLAG && $PY scripts/21_question.py --split ma_test $FLAG  # Q-4
  fi
  $PY scripts/22_dialect_matrix.py train
  $PY scripts/22_dialect_matrix.py run $FLAG
  $PY scripts/22_dialect_matrix.py score $FLAG                # S-4
  $PY scripts/23_scale_ladder.py --queries mgb3u_test $FLAG   # D-1 (several CPU hours)
  $PY scripts/25_audit_pack.py --split mgb3u_test $FLAG       # C-4: the raters' page
  $PY scripts/28_claims.py $FLAG
  echo "done: results/v2/claims.md; the audit is scored with 26_audit_score.py once both raters are done"
else
  echo "usage: bash scripts/final_run_v2.sh before|after"; exit 1
fi
