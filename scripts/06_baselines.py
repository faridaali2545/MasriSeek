"""Person 3: B0, B1, B2 (on 1-best and 5-best) and O1. Tunes on dev; reuses dev settings elsewhere.

  python scripts/06_baselines.py --split eg_dev --tune
  python scripts/06_baselines.py --split eg_test --i-am-running-the-final-test
"""
import argparse
import itertools
import json

from common import CFG, corpus_of, guard_test, ids, manifest, p, qrels, queries, split_index

from masriseek.io import write_run
from masriseek.metrics import evaluate
from masriseek.search import BM25Searcher, ExactSearcher, FuzzySearcher, index_from_texts, run_queries

TUNED = p("configs", "tuned_baselines.json")


def tune(idx, qs, qr):
    b = CFG["baselines"]
    best = {}
    for nb in (1, 5):
        grid = list(itertools.product(b["bm25_k1_grid"], b["bm25_b_grid"]))
        sc = {(k1, bb): evaluate(run_queries(BM25Searcher(idx, "word", nb, k1, bb), qs), qr)["mrr@10"] for k1, bb in grid}
        best[f"B1-{nb}b"] = dict(zip(("k1", "b"), max(sc, key=sc.get)))
        sc2 = {}
        for (k1, bb), lam in itertools.product(grid, b["fuzzy_lambda_grid"]):
            sc2[(k1, bb, lam)] = evaluate(run_queries(FuzzySearcher(idx, nb, lam, k1, bb), qs), qr)["mrr@10"]
        best[f"B2-{nb}b"] = dict(zip(("k1", "b", "lam"), max(sc2, key=sc2.get)))
        print(f"tuned n_best={nb}: B1 {best[f'B1-{nb}b']} | B2 {best[f'B2-{nb}b']}")
    TUNED.write_text(json.dumps(best, indent=1))
    return best


def systems(idx, human_idx, t):
    out = {"B0": ExactSearcher(idx, 1)}
    for nb in (1, 5):
        out[f"B1-{nb}b"] = BM25Searcher(idx, "word", nb, t[f"B1-{nb}b"]["k1"], t[f"B1-{nb}b"]["b"])
        g = t[f"B2-{nb}b"]
        out[f"B2-{nb}b"] = FuzzySearcher(idx, nb, g["lam"], g["k1"], g["b"])
    g = t["B2-1b"]
    out["O1"] = FuzzySearcher(human_idx, 1, g["lam"], g["k1"], g["b"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    if a.tune and not a.split.endswith("dev"):
        raise SystemExit("tune on a dev split only")
    idx = split_index(a.split, n_best=5)
    m = manifest(corpus_of(a.split))
    human = index_from_texts((c, m[c]["ref_norm"]) for c in ids(a.split))
    qs, qr = queries(a.split), qrels(a.split)
    tuned = tune(idx, qs, qr) if a.tune else json.loads(TUNED.read_text())
    depth = CFG["stage1"]["depth"]
    print(f"\n{'system':10s} {'MRR@10':>7s} {'R@5':>6s} {'P@5':>6s} {'R@20':>6s}")
    for name, s in systems(idx, human, tuned).items():
        run = run_queries(s, qs, depth)
        write_run(p("runs", a.split, f"{name}.tsv"), run, name, depth)
        e = evaluate(run, qr)
        print(f"{name:10s} {e['mrr@10']:7.3f} {e['recall@5']:6.3f} {e['precision@5']:6.3f} {e['recall@20']:6.3f}")


if __name__ == "__main__":
    main()
