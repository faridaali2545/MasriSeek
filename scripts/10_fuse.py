"""Person 2: train the S2 fusion on EG-dev (grouped CV for curves), then write S2 runs.

  python scripts/10_fuse.py                       # dev: CV curves + S2 run on dev (in-sample, for sanity)
  python scripts/10_fuse.py --apply eg_test --i-am-running-the-final-test
"""
import argparse
import csv
import json

import numpy as np
from common import CFG, guard_test, p, qrels, queries

from masriseek.fusion import Fusion, grouped_folds, rerank
from masriseek.io import read_jsonl, read_run, write_run
from masriseek.metrics import evaluate


def load_rows(split: str, feature_alias: str) -> list[dict]:
    rows = read_jsonl(p("cache", "verify", f"{split}.jsonl"))
    for r in rows:
        r["delta"] = r.get(feature_alias)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="eg_dev")
    ap.add_argument("--apply", default=None)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    if a.apply:
        guard_test(a.apply, a.final)
    fc = CFG["fusion"]
    feats = tuple(fc["features"])
    dev_rows = load_rows(a.dev, CFG["verify"]["feature"])
    groups = {q["qid"]: q["group"] for q in queries(a.dev)}  # snippet of the query's anchor clip
    curves = []
    for fold, (tr, va) in enumerate(grouped_folds(dev_rows, groups, fc["folds"], CFG["seed"])):
        f = Fusion(feats, fc["epochs"], fc["alpha"], fc["eta0"], CFG["seed"], fc.get("pairwise", True))
        for rec in f.fit(tr, va):
            curves.append({"fold": fold, **rec})
    by_ep = {}
    for c in curves:
        by_ep.setdefault(c["epoch"], []).append(c)
    out = p("results", "curves", "fusion_cv.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(curves[0]))
        wr.writeheader()
        wr.writerows(curves)
    for ep in (1, fc["epochs"] // 2, fc["epochs"]):
        cs = by_ep[ep]
        print(f"epoch {ep:2d}: train log-loss {np.mean([c['train_logloss'] for c in cs]):.4f} | "
              f"val log-loss {np.nanmean([c.get('val_logloss', np.nan) for c in cs]):.4f} | "
              f"val MRR@10 {np.mean([c['val_mrr@10'] for c in cs]):.3f}")
    final = Fusion(feats, fc["epochs"], fc["alpha"], fc["eta0"], CFG["seed"], fc.get("pairwise", True))
    final.fit(dev_rows)
    p("models", "fusion.json").write_text(json.dumps({
        "features": feats, "weights": final.weights(), "intercept": float(final.clf.intercept_[0]),
        "mean": final.mean_.tolist(), "std": final.std_.tolist(), "fill": final.fill_.tolist()}, indent=1))
    print("weights:", final.weights())
    for split in [a.dev] + ([a.apply] if a.apply else []):
        rows = dev_rows if split == a.dev else load_rows(split, CFG["verify"]["feature"])
        fused = {(r["qid"], r["clip_id"]): float(s) for r, s in zip(rows, final.score(rows))}
        s2 = rerank(read_run(p("runs", split, "S1.tsv")), fused, CFG["verify"]["top_k"])
        write_run(p("runs", split, "S2.tsv"), s2, "S2", CFG["stage1"]["depth"])
        e = evaluate(s2, qrels(split))
        note = " (in-sample: fusion was trained on these queries)" if split == a.dev else ""
        print(f"S2 on {split}: MRR@10 {e['mrr@10']:.3f}{note}")


if __name__ == "__main__":
    main()
