"""v2, workstream D (CPU): the scale curve (D-1). Search one query set in an index grown with distractors.

  python scripts/23_scale_ladder.py --queries mgb3u_test --i-am-running-the-final-test       # after the tag
  python scripts/23_scale_ladder.py --queries mgb3_test --max-queries 100 --sizes 238 1000 1900 3583       --i-am-running-the-final-test
      # development dry run (mgb3_test is a v2 development set); sizes above the decoded pool are skipped

The index starts as the query set's own clips (MGB-3u: 1,881) and grows by every other decoded clip,
the MGB-3 copy, Casablanca Egypt and Morocco, the six other dialects and MGB-3u, in a random order per
seed; each size is a prefix of that order (nested). Sizes and seeds come from frozen_v2.yaml.

Relevance is recomputed at every size against every clip's human transcript, with the v1 phrase rule;
on MGB-3u clips the spec-v2 primary rule (in at least 2 of the 4 references). A query found in a
distractor clip counts as a hit. Reported per size and seed, for B2-5b and S1: MRR@10, Recall@50, hit@20
(S2's candidate pool) and per-query latency p50 / p95. Writes results/v2/scale_<queries>.json.
"""
import argparse
import json
import time
from collections import Counter

import numpy as np
import yaml
from common import CFG, corpus_of, guard_test, ids, manifest, nbest, p, queries

from masriseek.editmodel import EditModel
from masriseek.metrics import hit_at_k, recall_at_k, rr_at_k
from masriseek.queries import ClipText, PhraseIndex
from masriseek.search import EditSearcher, FuzzySearcher, build_index

POOL = ["mgb3u", "mgb3", "casablanca_eg", "casablanca_ma", "casablanca_dz", "casablanca_jo", "casablanca_mr",
        "casablanca_ps", "casablanca_ae", "casablanca_ye"]


def load_pool() -> tuple[dict[str, dict], dict[str, dict]]:
    """N-best records and manifest records of every decoded clip, keyed by clip id."""
    nb, man = {}, {}
    for corpus in POOL:
        n = nbest(corpus)
        if not n:
            print(f"  {corpus}: not decoded yet, left out")
            continue
        m = manifest(corpus)
        for c, r in n.items():
            if c in m:
                nb[c], man[c] = r, m[c]
    return nb, man


def relevance(qs: list[dict], man: dict[str, dict], rules: dict) -> dict[str, set[str]]:
    """Relevant clips of every query over the whole pool (one reference, or >= 2 of 4 on MGB-3u)."""
    level = CFG["normalizer"]["level"]
    texts = []
    for c, r in man.items():
        for k, raw in enumerate(r.get("refs_raw") or [r["ref_raw"]]):
            texts.append(ClipText.from_raw(f"{c}#{k}", raw, level))
    idx = PhraseIndex(texts, max_n=CFG["queries"]["max_n"])
    need = {c: (rules["mgb3u_primary_min_refs"] if r.get("refs_raw") else 1) for c, r in man.items()}
    out = {}
    for q in qs:
        hits = Counter(x.split("#")[0] for x in idx.relevant(q["text"].split()))
        out[q["qid"]] = {c for c, k in hits.items() if k >= need[c]}
    return out


def evaluate(searcher, qs, rel, members):
    rows, lat = [], []
    for q in qs:
        t0 = time.perf_counter()
        items = searcher.search(q["text"])
        lat.append(time.perf_counter() - t0)
        ranked = [c for c, _ in sorted(items, key=lambda t: (-t[1], t[0]))[:100]]
        g = rel[q["qid"]] & members
        if g:
            rows.append((rr_at_k(ranked, g, 10), recall_at_k(ranked, g, 50), hit_at_k(ranked, g, 20)))
    a = np.array(rows)
    return {"queries_scored": len(rows), "mrr@10": float(a[:, 0].mean()), "recall@50": float(a[:, 1].mean()),
            "hit@20": float(a[:, 2].mean()), "latency_p50_s": float(np.median(lat)),
            "latency_p95_s": float(np.quantile(lat, 0.95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--max-queries", type=int, default=None, help="dry runs only")
    ap.add_argument("--sizes", type=int, nargs="*", default=None, help="dry runs only (the frozen sizes otherwise)")
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.queries, a.final)
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))
    sizes, seeds = a.sizes or v2["scale"]["ladder_sizes"], v2["scale"]["seeds"]
    qs = queries(a.queries)[:a.max_queries] if a.max_queries else queries(a.queries)
    base = [c for c in ids(a.queries)]
    nb, man = load_pool()
    missing = [c for c in base if c not in nb]
    if missing:
        raise SystemExit(f"{len(missing)} clips of {a.queries} are not decoded; decode them first")
    others = sorted(c for c in nb if c not in set(base))
    print(f"{a.queries}: {len(qs)} queries, base index {len(base)} clips, {len(others)} decoded distractors")
    rel = relevance(qs, man, v2["relevance"])
    model = EditModel.load(str(p("models", "edit_eg.npz")))
    b2p = json.load(open(p("configs", "tuned_baselines.json")))["B2-5b"]
    s1c = CFG["stage1"]
    report = {"queries": a.queries, "n_queries": len(qs), "base": len(base), "pool": len(base) + len(others),
              "runs": []}
    for seed in seeds:
        order = list(np.random.default_rng(seed).permutation(others))
        for size in sizes:
            if size - len(base) > len(order):
                print(f"  seed {seed} size {size}: only {len(base) + len(order)} clips decoded, skipped")
                continue
            members = base + order[:max(size - len(base), 0)]
            idx = build_index([nb[c] for c in members], n_best=5)
            mset = set(members)
            for name, s in [("B2-5b", FuzzySearcher(idx, 5, b2p["lam"], b2p["k1"], b2p["b"])),
                            ("S1", EditSearcher(model, idx, s1c["n_best"], s1c["scoring"] == "viterbi",
                                                s1c["combine"], s1c["tau"]))]:
                r = {"seed": seed, "size": len(members), "system": name, **evaluate(s, qs, rel, mset)}
                report["runs"].append(r)
                print(f"  seed {seed} size {len(members):6d} {name:6s} MRR@10 {r['mrr@10']:.3f} R@50 {r['recall@50']:.3f} "
                      f"hit@20 {r['hit@20']:.3f} | latency p50 {r['latency_p50_s'] * 1000:.0f} ms, "
                      f"p95 {r['latency_p95_s'] * 1000:.0f} ms", flush=True)
    out = p("results", "v2", f"scale_{a.queries}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out.relative_to(p())}")


if __name__ == "__main__":
    main()
