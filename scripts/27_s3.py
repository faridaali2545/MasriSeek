"""v2, workstream E (CPU once verified): is there an S3? The registration rule, fixed before any S3 number.

  python scripts/27_s3.py              # eg_dev, 5-fold CV over query groups

Four set-ups, each the v1 fusion (pairwise logistic) re-ranking S1's top k, scored out of fold:
  C0 = S2 (s1 and delta on the top 20); C1 = C0 plus the BM25 score (B1-5b, tuned in v1);
  C2 = C0 on the top 50; C3 = both. C2 and C3 need cache/verify/eg_dev_top50.jsonl
  (09_verify.py --top-k 50 on GPU, gpu_jobs.ipynb job E); without it they are skipped.
The best set-up becomes S3 only if its out-of-fold MRR@10 beats C0 by at least s3.register_if_gain
(0.01). Then its weights go to models/fusion_s3.json; otherwise S3 stays exploratory and the retrieval
family drops to four claims. Writes results/v2/s3_eg_dev.json.
"""
import argparse
import json

import numpy as np
import yaml
from common import CFG, p, qrels, queries, split_index

from masriseek.fusion import Fusion, grouped_folds, rerank
from masriseek.io import read_jsonl, read_run
from masriseek.metrics import per_query
from masriseek.search import BM25Searcher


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
    a = ap.parse_args()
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
        print(f"C2 and C3 skipped: cache/verify/{a.split}_top{k50}.jsonl not there yet (gpu_jobs.ipynb job E)")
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
