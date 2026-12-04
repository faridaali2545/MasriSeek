"""Person 3: minimal-pairs test (experiment MP). Do the systems confuse words one letter apart?

  python scripts/14_minimal_pairs.py --split eg_dev --model edit_eg
  python scripts/14_minimal_pairs.py --split eg_test --model edit_eg --i-am-running-the-final-test

Pairs are mined from EG-train + EG-dev human transcripts only (never test): content words of
4+ letters seen 3+ times, same length, exactly one letter substituted (e.g. a voiced/unvoiced or
emphatic/plain swap) and not clitic variants of each other. Each pair gives two directed queries
(a, b): search for a, where "relevant" = clips containing a (same rule as the query sets) and
"confusers" = clips containing b but not a. A query is confused when a confuser ranks above
every relevant clip. Per system we report the confusion rate and MRR@10 on these queries;
S1 vs B2-5b is compared with the paired randomization test.
"""
import argparse
import json
from collections import Counter

from common import CFG, corpus_of, guard_test, ids, manifest, p, split_index

from masriseek.editmodel import EditModel
from masriseek.metrics import evaluate
from masriseek.queries import base_forms, phrase_in
from masriseek.search import EditSearcher, FuzzySearcher, run_queries
from masriseek.stats import paired_randomization_test
from masriseek.stopwords import is_content

MINING_SPLITS = ("eg_train", "eg_dev")


def one_substitution(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def mine_pairs(m: dict, min_count: int = 3, min_len: int = 4) -> list[tuple[str, str]]:
    cnt = Counter(w for s in MINING_SPLITS for c in ids(s) for w in m[c]["ref_norm"].split())
    vocab = sorted(w for w, n in cnt.items() if n >= min_count and len(w) >= min_len and is_content(w))
    pairs = []
    for i, a in enumerate(vocab):
        for b in vocab[i + 1:]:
            if one_substitution(a, b) and not (base_forms(a) & base_forms(b)):
                pairs.append((a, b))
    return pairs


def first_rank(ranked: list[str], wanted: set[str]) -> int:
    return next((i for i, c in enumerate(ranked) if c in wanted), len(ranked) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eg_dev")
    ap.add_argument("--model", default="edit_eg")
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    m = manifest(corpus_of(a.split))
    pairs = mine_pairs(m)
    words = {c: m[c]["ref_norm"].split() for c in ids(a.split)}

    queries, qrels, confusers = [], {}, {}
    for x, y in pairs:
        for q, other in ((x, y), (y, x)):
            rel = {c for c, w in words.items() if phrase_in([q], w)}
            conf = {c for c, w in words.items() if phrase_in([other], w)} - rel
            if rel and conf:
                qid = f"mp-{len(queries) + 1:03d}"
                queries.append({"qid": qid, "text": q, "pair": f"{x}|{y}"})
                qrels[qid], confusers[qid] = rel, conf
    n_pairs_used = len({q["pair"] for q in queries})
    print(f"{len(pairs)} minimal pairs mined from {'+'.join(MINING_SPLITS)}; {n_pairs_used} occur on both "
          f"sides in {a.split} -> {len(queries)} directed queries")
    if not queries:
        raise SystemExit("no usable minimal pairs on this split")

    idx = split_index(a.split, 5)
    tuned = json.loads(p("configs", "tuned_baselines.json").read_text())["B2-5b"]
    s1 = CFG["stage1"]
    model = EditModel.load(str(p("models", f"{a.model}.npz")))
    systems = {
        "B2-5b": FuzzySearcher(idx, 5, tuned["lam"], tuned["k1"], tuned["b"]),
        "S1-U": EditSearcher(EditModel.from_costs(model.alphabet), idx, 5, True, "max", s1["tau"]),
        "S1": EditSearcher(model, idx, s1["n_best"], s1["scoring"] == "viterbi", s1["combine"], s1["tau"]),
    }
    confused, summary = {}, {}
    for name, searcher in systems.items():
        run = run_queries(searcher, queries, s1["depth"])
        confused[name] = {}
        for q in queries:
            ranked = [c for c, _ in run[q["qid"]]]
            hit = first_rank(ranked, qrels[q["qid"]])
            bad = first_rank(ranked, confusers[q["qid"]])
            confused[name][q["qid"]] = float(bad < hit)
        e = evaluate(run, qrels)
        rate = sum(confused[name].values()) / len(queries)
        summary[name] = {"confusion_rate": rate, "mrr@10": e["mrr@10"], "recall@5": e["recall@5"]}
        print(f"{name:6s} confusion rate {rate:.3f} | MRR@10 {e['mrr@10']:.3f} | R@5 {e['recall@5']:.3f}")
    test = paired_randomization_test(confused["S1"], confused["B2-5b"], CFG["stats"]["n_perm"], CFG["seed"])
    print(f"S1 - B2-5b confusion rate {test['mean_diff']:+.3f} (paired randomization p = {test['p_value']:.4f})")

    out = p("results", "tables", f"minimal_pairs_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": a.split, "model": a.model, "n_pairs_mined": len(pairs),
                               "n_pairs_used": n_pairs_used, "n_queries": len(queries), "systems": summary,
                               "s1_vs_b2": test, "pairs": [list(x) for x in pairs],
                               "per_query": confused}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
