"""v2, workstream A (CPU): absent queries, phrases that occur in no clip of an index (claim C-3).

  python scripts/16_absent_queries.py --split eg_dev --source eg_train
  python scripts/16_absent_queries.py --split mgb3_test --source mgb3_train
  python scripts/16_absent_queries.py --split mgb3u_test --source mgb3_train   # no system output involved

Candidates are automatic queries built from the human transcripts of a source split with the v1 rules
(1-3 words, df 1-5 in the source, content words, no stop words at the edges), so they look like the real
queries. A candidate is kept only if the v1 relevance rule finds it in no clip of the index; for MGB-3u
every one of the four references is checked. Then ``absent_per_index`` of them are drawn with the v1
length mix. They are written as their own query set "<corpus>_absent_<split>" (no relevant clips), which
the v1 scripts search over the clips of "<corpus>_<split>" (06_baselines, 08_stage1, 09_verify).

Absent queries set tau_abs: the system says "not found" when the calibrated top-1 probability is below
it. 17_calibrate.py chooses it on development data.
"""
import argparse
import random
from collections import Counter

import yaml
from common import CFG, corpus_of, ids, manifest, p

from masriseek.io import write_jsonl, write_qrels
from masriseek.queries import ClipText, PhraseIndex, QueryConfig, generate_queries


def index_texts(split: str, level: str) -> list[ClipText]:
    """Every human transcript of the index: one per clip, or all four for MGB-3u."""
    m = manifest(corpus_of(split))
    out = []
    for c in ids(split):
        for raw in m[c].get("refs_raw") or [m[c]["ref_raw"]]:
            out.append(ClipText.from_raw(c, raw, level))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="the index, e.g. eg_dev")
    ap.add_argument("--source", required=True, help="split whose transcripts supply the phrases, e.g. eg_train")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))
    n = a.n or v2["queries"]["absent_per_index"]
    level, qc = CFG["normalizer"]["level"], CFG["queries"]
    corpus, sp = a.split.split("_", 1)
    name = f"{corpus}_absent_{sp}"

    ms = manifest(corpus_of(a.source))
    src = [ClipText.from_raw(c, ms[c]["ref_raw"], level) for c in ids(a.source)]
    cfg = QueryConfig(min_n=qc["min_n"], max_n=qc["max_n"], min_df=qc["min_df"], max_df=qc["max_df"],
                      min_content_letters=qc["min_content_letters"], no_stop_edges=qc["no_stop_edges"],
                      max_anchored_per_clip=qc["max_anchored_per_clip"], length_mix=tuple(qc["length_mix"]),
                      target=20 * n, seed=CFG["seed"])
    pool = generate_queries(src, a.source, cfg, group_of=lambda c: ms[c]["group"])

    idx = PhraseIndex(index_texts(a.split, level), max_n=qc["max_n"])
    absent = [q for q in pool if not idx.relevant(q["text"].split())]
    print(f"{a.source} -> {a.split}: {len(pool)} candidate phrases, {len(pool) - len(absent)} occur in the "
          f"index, {len(absent)} absent")

    rng = random.Random(CFG["seed"])
    by_len = {k: [q for q in absent if q["n_words"] == k] for k in (1, 2, 3)}
    for k in by_len:
        rng.shuffle(by_len[k])
    want = {k: round(n * f) for k, f in zip((1, 2, 3), cfg.length_mix)}
    chosen = [q for k in (1, 2, 3) for q in by_len[k][:want[k]]]
    rest = [q for k in (1, 2, 3) for q in by_len[k][want[k]:]]
    chosen += rest[:n - len(chosen)]  # top up if a length ran short
    if len(chosen) < n:
        print(f"NOTE: only {len(chosen)} absent phrases, below {n}")

    out = []
    for k, q in enumerate(sorted(chosen, key=lambda q: (q["n_words"], q["text"]))):
        out.append({"qid": f"{name}-{k:04d}", "split": name, "text": q["text"], "text_raw": q["text_raw"],
                    "n_words": q["n_words"], "relevant": [], "df": 0, "df_source": q["df"],
                    "anchor": q["anchor"], "group": f"absent:{q['group']}", "source": f"absent:{a.source}"})
    write_jsonl(p("data", "queries", f"{name}.jsonl"), out, kind="query")
    write_qrels(p("data", "qrels", f"{name}.tsv"), out)
    print(f"{name}: {len(out)} queries | by length {dict(sorted(Counter(q['n_words'] for q in out).items()))}")


if __name__ == "__main__":
    main()
