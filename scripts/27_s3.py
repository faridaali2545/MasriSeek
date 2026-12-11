"""v2, workstream E (CPU once verified): is there an S3? The registration rule, fixed before any S3 number.

  python scripts/27_s3.py              # eg_dev, 5-fold CV over query groups

Four set-ups, each the v1 fusion (pairwise logistic) re-ranking S1's top k, scored out of fold:
  C0 = S2 (s1 and delta on the top 20); C1 = C0 plus the BM25 score (B1-5b, tuned in v1);
  C2 = C0 on the top 50; C3 = both. C2 and C3 need cache/verify/eg_dev_top50.jsonl
  (09_verify.py --top-k 50 on a GPU); without it they are skipped.
The best set-up becomes S3 only if its out-of-fold MRR@10 beats C0 by at least s3.register_if_gain
(0.01). Then its weights go to models/fusion_s3.json; otherwise S3 stays exploratory and the retrieval
family drops to four claims. Writes results/v2/s3_eg_dev.json.

  python scripts/27_s3.py --explore    # after the v2 run (12 Dec 2026): eg_dev only, never a test split

--explore is a look at what could come next, made after every test set had been scored, so it registers
nothing and no test set is ever run with it. It adds B2-5b's score (the strongest baseline, tuned in v1) and
the other two verification deltas to the fusion, on the top 20 and the top 50, and repeats the 5-fold CV with
five fold assignments (seeds 13-17) so the spread between assignments shows. Writes results/v2/s3_explore_eg_dev.json.
"""
import argparse
import json

import numpy as np
import yaml
from common import CFG, p, qrels, queries, split_index

from masriseek.fusion import Fusion, grouped_folds, rerank
from masriseek.io import read_jsonl, read_run
from masriseek.metrics import per_query
from masriseek.search import BM25Searcher, FuzzySearcher


def load_rows(name: str) -> list[dict] | None:
    f = p("cache", "verify", f"{name}.jsonl")
    if not f.exists():
        return None
    rows = read_jsonl(f)
    for r in rows:
        r["delta"] = r.get(CFG["verify"]["feature"])
    return rows


def add_bm25(rows: list[dict], split: str) -> None:
    t = json.load(open(p("configs", "tuned_baselines.json")))["B1-5b"]
    idx = split_index(split, 5)
    bm = BM25Searcher(idx, "word", 5, t["k1"], t["b"])
    pos = {c.clip_id: i for i, c in enumerate(idx)}
    text = {q["qid"]: q["text"] for q in queries(split)}
    cache = {}
    for r in rows:
        if r["qid"] not in cache:
            cache[r["qid"]] = bm.raw_scores(text[r["qid"]])
        r["bm25"] = float(cache[r["qid"]][pos[r["clip_id"]]])


def add_b2(rows: list[dict], split: str) -> None:
    """B2-5b's score of each candidate, as the baseline computes it (max-normalized char BM25 + lam * fuzzy)."""
    t = json.load(open(p("configs", "tuned_baselines.json")))["B2-5b"]
    idx = split_index(split, 5)
    fz = FuzzySearcher(idx, 5, t["lam"], t["k1"], t["b"])
    pos = {c.clip_id: i for i, c in enumerate(idx)}
    text = {q["qid"]: q["text"] for q in queries(split)}
    cache = {}
    for r in rows:
        if r["qid"] not in cache:
            s = fz.bm25.raw_scores(text[r["qid"]])
            top = s.max() if len(s) else 0.0
            cache[r["qid"]] = (s / top if top > 0 else s) + t["lam"] * fz.fuzzy.scores(text[r["qid"]])
        r["b2"] = float(cache[r["qid"]][pos[r["clip_id"]]])


def explore(split: str) -> None:
    """Post-hoc, development data only: B2-5b's score and the other deltas in the fusion (see --explore)."""
    k50 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["s3"]["top_k"]
    r20, r50 = load_rows(split), load_rows(f"{split}_top{k50}")
    if r50 is None:
        raise SystemExit(f"cache/verify/{split}_top{k50}.jsonl is needed (09_verify.py --top-k {k50})")
    for rows in (r20, r50):
        add_b2(rows, split)
    deltas = ("delta_q", "delta_tok", "delta_sum")
    base = tuple(CFG["fusion"]["features"])
    setups = {"S2 (s1, delta; top 20)": (r20, base, 20),
              "s1, delta, b2; top 20": (r20, base + ("b2",), 20),
              "b2, delta; top 20": (r20, ("b2", "delta"), 20),
              "s1, delta; top 50": (r50, base, k50),
              "s1, delta, b2; top 50": (r50, base + ("b2",), k50),
              "b2, delta; top 50": (r50, ("b2", "delta"), k50),
              "s1, b2, three deltas; top 50": (r50, ("s1", "b2") + deltas, k50)}
    seeds = [13, 14, 15, 16, 17]
    res = {}
    for name, (rows, feats, k) in setups.items():
        vals = [float(np.mean(list(oof_mrr(rows, feats, k, split, sd).values()))) for sd in seeds]
        res[name] = {"features": list(feats), "top_k": k, "mrr@10_per_seed": vals, "mrr@10_mean": float(np.mean(vals))}
        print(f"  {name:30s} out-of-fold MRR@10 {np.mean(vals):.4f} (fold seeds {min(vals):.4f} to {max(vals):.4f})")
    out = p("results", "v2", f"s3_explore_{split}.json")
    out.write_text(json.dumps({"split": split, "fold_seeds": seeds, "post_hoc": True, "setups": res}, indent=1))
    print(f"wrote {out.relative_to(p())}")


def oof_mrr(rows, feats, k, split, seed):
    fc = CFG["fusion"]
    groups = {q["qid"]: q["group"] for q in queries(split)}
    fused = {}
    for tr, va in grouped_folds(rows, groups, fc["folds"], seed):
        f = Fusion(feats, fc["epochs"], fc["alpha"], fc["eta0"], seed, fc.get("pairwise", True))
        f.fit(tr)
        fused.update({(r["qid"], r["clip_id"]): float(s) for r, s in zip(va, f.score(va))})
    run = rerank(read_run(p("runs", split, "S1.tsv")), fused, k)
    return per_query(run, qrels(split))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eg_dev")
    ap.add_argument("--explore", action="store_true", help="post-hoc, eg_dev only: B2-5b score and deltas in the fusion")
    a = ap.parse_args()
    if a.explore:
        if a.split.endswith("test"):
            raise SystemExit("--explore is for development data only")
        explore(a.split)
        return
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["s3"]
    gain_needed, k50 = v2["register_if_gain"], v2["top_k"]
    base = tuple(CFG["fusion"]["features"])
    r20, r50 = load_rows(a.split), load_rows(f"{a.split}_top{k50}")
    add_bm25(r20, a.split)
    setups = {"C0": (r20, base, 20), "C1": (r20, base + ("bm25",), 20)}
    if r50 is not None:
        add_bm25(r50, a.split)
        setups.update({"C2": (r50, base, k50), "C3": (r50, base + ("bm25",), k50)})
    else:
        print(f"C2 and C3 skipped: cache/verify/{a.split}_top{k50}.jsonl not there yet (09_verify.py --top-k 50)")
    res = {}
    for name, (rows, feats, k) in setups.items():
        pq = oof_mrr(rows, feats, k, a.split, CFG["seed"])
        res[name] = {"features": list(feats), "top_k": k, "mrr@10": float(np.mean(list(pq.values()))), "per_query": pq}
    c0 = res["C0"]["mrr@10"]
    for name, r in res.items():
        print(f"  {name}: top {r['top_k']}, features {r['features']}: out-of-fold MRR@10 {r['mrr@10']:.4f} "
              f"(gain over C0 {r['mrr@10'] - c0:+.4f})")
    best = max((n for n in res if n != "C0"), key=lambda n: res[n]["mrr@10"])
    gain = res[best]["mrr@10"] - c0
    complete = r50 is not None
    registered = bool(complete and gain >= gain_needed)
    decision = (f"S3 = {best} (gain {gain:+.4f} >= {gain_needed})" if registered else
                f"no S3: best gain {gain:+.4f} ({best})" + ("" if complete else ", C2/C3 still to come"))
    print("  " + decision)
    if registered:
        rows, feats, k = setups[best]
        fc = CFG["fusion"]
        f = Fusion(feats, fc["epochs"], fc["alpha"], fc["eta0"], CFG["seed"], fc.get("pairwise", True))
        f.fit(rows)
        p("models", "fusion_s3.json").write_text(json.dumps({
            "setup": best, "top_k": k, "features": list(feats), "weights": f.weights(),
            "intercept": float(f.clf.intercept_[0]), "mean": f.mean_.tolist(), "std": f.std_.tolist(),
            "fill": f.fill_.tolist()}, indent=1))
    out = p("results", "v2", f"s3_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"setups": {n: {k_: v for k_, v in r.items() if k_ != "per_query"} for n, r in res.items()},
                               "best": best, "gain": gain, "complete": complete, "registered": registered,
                               "decision": decision}, indent=1))
    print(f"wrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
