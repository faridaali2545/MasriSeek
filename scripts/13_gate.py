"""End of Week 1, Person 3: go/no-go gate on EG-dev (never on test).

Needs: data/queries/eg_dev.jsonl, cache/nbest/casablanca_eg.jsonl for EG-dev clips, and
runs from 06_baselines.py (B2-1b, B2-5b, O1) and 08_stage1.py --only S1-U.
"""
import argparse

from common import CFG, p, qrels

from masriseek.io import read_run
from masriseek.metrics import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eg_dev")
    a = ap.parse_args()
    if a.split.endswith("test"):
        raise SystemExit("the gate never looks at test")
    g = CFG["gate"]
    qr = qrels(a.split)
    res = {n: evaluate(read_run(p("runs", a.split, f"{n}.tsv")), qr) for n in ("B2-1b", "B2-5b", "S1-U", "O1")}
    b2 = max(res["B2-1b"]["mrr@10"], res["B2-5b"]["mrr@10"])
    pool = max(evaluate(read_run(p("runs", a.split, f"{n}.tsv")), qr, metrics=("hit@20",))["hit@20"]
               for n in ("B2-5b", "S1-U"))
    headroom, room = 1 - b2, pool - b2
    print(f"queries {len(qr)} | best B2 MRR@10 {b2:.3f} | O1 {res['O1']['mrr@10']:.3f} | "
          f"S1-U {res['S1-U']['mrr@10']:.3f} | candidate hit@20 {pool:.3f}")
    print(f"headroom 1 - B2 = {headroom:.3f} (need >= {g['min_headroom']}); "
          f"rerank room hit@20 - B2 = {room:.3f} (need >= {g['min_rerank_room']})")
    checks = [len(qr) >= g["min_queries"], headroom >= g["min_headroom"], room >= g["min_rerank_room"]]
    if all(checks):
        print("GO: keep the plan.")
    elif headroom >= g["min_headroom"]:
        print("GO WITH CHANGES: candidates miss too often. Widen the pool (top 50) and check S1-U recall first.")
    else:
        print("NO-GO on the current queries: B2 is near the ceiling. Apply the fallback: harder queries "
              "(2-3 words, df 1-2), then re-run the gate once.")


if __name__ == "__main__":
    main()
