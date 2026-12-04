"""Person 2: stage-1 runs (S1 variants and S1-U), plus the best-hypothesis map for verification.

  python scripts/08_stage1.py --split eg_dev --model edit_eg
  python scripts/08_stage1.py --split eg_test --model edit_eg --i-am-running-the-final-test
"""
import argparse
import json

from common import CFG, guard_test, p, qrels, queries, split_index

from masriseek.editmodel import EditModel
from masriseek.io import write_run
from masriseek.metrics import evaluate

VARIANTS = {  # name: (n_best, viterbi, combine)
    "S1": (5, False, "lse"),
    "S1-viterbi": (5, True, "max"),
    "S1-max": (5, False, "max"),
    "S1-1b": (1, False, "max"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    from masriseek.search import EditSearcher
    idx = split_index(a.split, 5)
    qs, qr = queries(a.split), qrels(a.split)
    mfile = p("models", f"{a.model}.npz")
    if mfile.exists():
        model = EditModel.load(str(mfile))
        uniform = EditModel.from_costs(model.alphabet)
    elif a.only == ["S1-U"]:  # Week-1 gate: no trained model yet
        model = None
        texts = [(q["text"], "") for q in qs] + [(h, "") for c in idx for h in c.hyps]
        uniform = EditModel.from_costs(EditModel.build_alphabet(texts))
    else:
        raise SystemExit(f"{mfile} not found; train it with 07_train_em.py (or run --only S1-U)")
    depth, tau, k = CFG["stage1"]["depth"], CFG["stage1"]["tau"], CFG["verify"]["top_k"]
    plans = {n: (model,) + v for n, v in VARIANTS.items()}
    plans["S1-U"] = (uniform, 5, True, "max")
    for name, (mdl, nb, vit, comb) in plans.items():
        if a.only and name not in a.only:
            continue
        es = EditSearcher(mdl, idx, nb, vit, comb, tau)
        run, best = {}, {}
        for q in qs:
            items = sorted(es.search(q["text"]), key=lambda t: (-t[1], t[0]))[:depth]
            run[q["qid"]] = items
            for cid, _ in items[:k]:
                best[f"{q['qid']}\t{cid}"] = es.last_best_rank[cid]
        tag = name if a.model == "edit_eg" or name == "S1-U" else f"{name}__{a.model}"
        write_run(p("runs", a.split, f"{tag}.tsv"), run, tag, depth)
        if name == "S1":
            p("runs", a.split, f"{tag}.bestrank.json").write_text(json.dumps(best))
        e = evaluate(run, qr)
        print(f"{tag:22s} MRR@10 {e['mrr@10']:.3f} R@5 {e['recall@5']:.3f} R@20 {e['recall@20']:.3f}")


if __name__ == "__main__":
    main()
