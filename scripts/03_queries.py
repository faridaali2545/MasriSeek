"""Week 1, Person 1: automatic queries + qrels for one split (reads human transcripts only).

  python scripts/03_queries.py --split eg_dev
  python scripts/03_queries.py --split eg_test     # allowed: no system output is involved
"""
import argparse
from collections import Counter

from common import CFG, corpus_of, ids, manifest, p

from masriseek.io import write_jsonl, write_qrels
from masriseek.queries import ClipText, QueryConfig, generate_queries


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
                      target=a.target or qc["target"].get(a.split, 300), seed=CFG["seed"])
    # Query group = the manifest group of its anchor clip (Casablanca snippet, MGB-3 programme);
    # 10_fuse.py and 12_significance.py resample by it.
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
