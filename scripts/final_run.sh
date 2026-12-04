#!/usr/bin/env bash
# The single test run, from the commit tagged `final-run` (Person 3). Models, config and fusion are
# frozen before this script runs; nothing is tuned on test.
#
#   bash scripts/final_run.sh dry      # rehearsal: the same steps on eg_dev, no test flag
#   bash scripts/final_run.sh before   # test day, part 1 (CPU): baselines and S1 on the test splits,
#                                      #   then push runs (Kaggle verifies S1's top 20 on GPU)
#   bash scripts/final_run.sh after    # test day, part 2 (CPU, after pulling cache/verify): fusion,
#                                      #   tables, significance, minimal pairs, WER
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python"
MODE="${1:-dry}"

if [[ "$MODE" == "dry" ]]; then
  SPLITS="eg_dev"; FLAG=""
else
  SPLITS="eg_test mgb3_test"; FLAG="--i-am-running-the-final-test"
  [[ -s data/queries/mgb3_test.jsonl ]] || SPLITS="eg_test"
  git describe --tags --exact-match 2>/dev/null | grep -qx "final-run" \
    || { echo "check out the commit tagged final-run first"; exit 1; }
fi
for m in models/edit_eg.npz configs/tuned_baselines.json; do
  [[ -s "$m" ]] || { echo "missing $m"; exit 1; }
done

if [[ "$MODE" == "before" || "$MODE" == "dry" ]]; then
  for s in $SPLITS; do
    $PY scripts/06_baselines.py --split "$s" $FLAG
    $PY scripts/08_stage1.py --split "$s" --model edit_eg $FLAG
    for q3 in q3_eg q3_ma; do
      [[ -s models/$q3.npz && "$s" == eg_* ]] && $PY scripts/08_stage1.py --split "$s" --model $q3 --only S1 $FLAG
    done
  done
  [[ "$MODE" == "before" ]] && echo "now: python scripts/sync_cache.py push --repo <cache repo> --what runs queries models, then verify on Kaggle"
fi

if [[ "$MODE" == "after" || "$MODE" == "dry" ]]; then
  for s in $SPLITS; do
    [[ -s cache/verify/$s.jsonl ]] || { echo "missing cache/verify/$s.jsonl (run 09_verify on Kaggle)"; exit 1; }
    if [[ "$MODE" == "dry" ]]; then $PY scripts/10_fuse.py; else $PY scripts/10_fuse.py --apply "$s" $FLAG; fi
    $PY scripts/11_evaluate.py --split "$s"
    $PY scripts/05_wer.py --split "$s"
  done
  MAIN="${SPLITS%% *}"
  SEC="S1:B2-5b S1-1b:B2-1b S2:S1 S1:S1-U S1:S1-max S1:S1-viterbi"
  [[ -s runs/$MAIN/S1__q3_eg.tsv && -s runs/$MAIN/S1__q3_ma.tsv ]] && SEC="$SEC S1__q3_eg:S1__q3_ma"
  $PY scripts/12_significance.py --split "$MAIN" --primary S2 B2-5b --secondary $SEC
  $PY scripts/14_minimal_pairs.py --split "$MAIN" --model edit_eg $FLAG
  $PY scripts/15_error_analysis.py --split "$MAIN" --system S2 $FLAG
  echo "done: results/tables/$MAIN.md, $MAIN.significance.json, minimal_pairs_$MAIN.json, error_analysis_$MAIN.json"
fi
