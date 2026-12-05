"""Week 1, Person 1: automatic queries + qrels for one split (reads human transcripts only).

  python scripts/03_queries.py --split eg_dev
  python scripts/03_queries.py --split eg_test     # allowed: no system output is involved
  python scripts/03_queries.py --split mgb3u_test  # v2: four references per segment, spec-v2 rules
"""
import argparse
from collections import Counter
from functools import lru_cache

import yaml

from common import CFG, corpus_of, ids, manifest, p

from masriseek.io import write_jsonl, write_qrels
from masriseek.queries import ClipText, PhraseIndex, QueryConfig, generate_queries


V2_TARGETS = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["queries"]["target"]


def multi_reference_queries(split: str, m: dict, cfg: QueryConfig) -> list[dict]:
    """v2, MGB-3u: four references per segment (spec-v2 relevance rules).

    Relevant = the query is in at least ``mgb3u_primary_min_refs`` of a clip's references; a query is
    drawn only from an n-gram in at least ``mgb3u_query_min_refs`` references of its anchor clip. Each
    query also lists its relevant clips at 1, 2 and 3 references, for the label-uncertainty check (D-2).
    """
    rules = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["relevance"]
    level = CFG["normalizer"]["level"]
    # one ClipText per reference, under its own id, so each raw span comes from the reference it is in
    refs = [ClipText.from_raw(f"{c}#{k}", raw, level) for c in ids(split) for k, raw in enumerate(m[c]["refs_raw"])]
    idx = PhraseIndex(refs, max_n=cfg.max_n)

    @lru_cache(maxsize=None)
    def counts(key: tuple) -> dict[str, int]:
        return Counter(r.split("#")[0] for r in idx.key_clips.get(key, ()))

    def at_least(key, n):
        return {c for c, k in counts(key).items() if k >= n}

    qs = generate_queries(refs, split, cfg, group_of=lambda c: m[c]["group"],
                          rel_of=lambda key: at_least(key, rules["mgb3u_primary_min_refs"]),
                          anchors_of=lambda key: at_least(key, rules["mgb3u_query_min_refs"]))
    for q in qs:
        key = tuple(q["text"].split())
        q["relevant_by_min_refs"] = {str(n): sorted(at_least(key, n)) for n in (1, 2, 3, 4)}
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--target", type=int, default=None)
    a = ap.parse_args()
    m = manifest(corpus_of(a.split))
    clips = [ClipText.from_raw(c, m[c]["ref_raw"], CFG["normalizer"]["level"]) for c in ids(a.split)]
    qc = CFG["queries"]
    cfg = QueryConfig(min_n=qc["min_n"], max_n=qc["max_n"], min_df=qc["min_df"], max_df=qc["max_df"],
                      min_content_letters=qc["min_content_letters"], no_stop_edges=qc["no_stop_edges"],
                      max_anchored_per_clip=qc["max_anchored_per_clip"], length_mix=tuple(qc["length_mix"]),
                      target=a.target or qc["target"].get(a.split) or V2_TARGETS.get(a.split, 300), seed=CFG["seed"])
    # Query group = the manifest group of its anchor clip (Casablanca snippet, MGB-3 programme);
    # 10_fuse.py and 12_significance.py resample by it.
    if any(m[c].get("refs_raw") for c in ids(a.split)):
        qs = multi_reference_queries(a.split, m, cfg)
    else:
        qs = generate_queries(clips, a.split, cfg, group_of=lambda c: m[c]["group"])
    write_jsonl(p("data", "queries", f"{a.split}.jsonl"), qs, kind="query")
    write_qrels(p("data", "qrels", f"{a.split}.tsv"), qs)
    lens = Counter(q["n_words"] for q in qs)
    dfs = Counter(q["df"] for q in qs)
    covered = {c for q in qs for c in q["relevant"]}
    print(f"{a.split}: {len(qs)} queries | by length {dict(sorted(lens.items()))} | df {dict(sorted(dfs.items()))} "
          f"| clips with >=1 relevant query: {len(covered)}/{len(clips)}")
    if len(qs) < cfg.target:
        print("NOTE: below target. Options (decide as a team): allow df up to 8, or relax no_stop_edges.")


if __name__ == "__main__":
    main()
