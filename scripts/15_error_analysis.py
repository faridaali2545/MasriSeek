"""Person 3: error analysis. Why do the worst queries fail?

  python scripts/15_error_analysis.py --split eg_dev                 # S2 if its run exists, else S1
  python scripts/15_error_analysis.py --split eg_test --i-am-running-the-final-test

Takes the N worst queries of a system (lowest reciprocal rank, then the largest loss against the
baseline) and gives each one cause, checked in this order:

  whisper-missed   nothing close to the query in any hypothesis of any relevant clip
                   (best partial character similarity < 60): no text-side search can find it
  not-in-top-20    Whisper wrote something close, but stage 1 ranked every relevant clip below 20
  lookalike-above  the clip ranked first is not relevant but one of its hypotheses contains the
                   query almost exactly (similarity >= 90): a similar word, or a missing label
  reranked-low     a relevant clip is in the top 20 but ends below the first 10 after ranking

The script writes IDs and numbers only (results/tables/error_analysis_<split>.json); reading the
transcripts of the listed queries and confirming each cause by hand is the human step.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from common import corpus_of, guard_test, manifest, nbest, p, qrels, queries
from rapidfuzz import fuzz

from masriseek.io import read_run
from masriseek.metrics import rr_at_k

CAUSES = ("whisper-missed", "not-in-top-20", "lookalike-above", "reranked-low")


def best_sim(query: str, rec: dict | None) -> float:
    if not rec:
        return 0.0
    return max((fuzz.partial_ratio(query, h["text_norm"]) for h in rec["hyps"] if h["text_norm"]), default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eg_dev")
    ap.add_argument("--system", default=None, help="default: S2 if its run exists, else S1")
    ap.add_argument("--baseline", default="B2-5b")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    system = a.system or ("S2" if Path(p("runs", a.split, "S2.tsv")).exists() else "S1")
    stage1 = "S1" if Path(p("runs", a.split, "S1.tsv")).exists() else system  # the candidates S2 re-ranked
    run, base, s1 = (read_run(p("runs", a.split, f"{n}.tsv")) for n in (system, a.baseline, stage1))
    qr, qs = qrels(a.split), {q["qid"]: q for q in queries(a.split)}
    nb, m = nbest(corpus_of(a.split)), manifest(corpus_of(a.split))

    def rr(r, qid):
        return rr_at_k([c for c, _ in r.get(qid, [])], qr[qid], 10)

    order = sorted(qr, key=lambda q: (rr(run, q), rr(run, q) - rr(base, q), q))
    worst = [q for q in order if rr(run, q) < 1.0][:a.n]
    rows = []
    for qid in worst:
        q, rel = qs[qid], qr[qid]
        ranked = [c for c, _ in run.get(qid, [])]
        first = next((i for i, c in enumerate(ranked, 1) if c in rel), None)
        in_s1_top20 = any(c in rel for c, _ in s1.get(qid, [])[:20])
        sim_rel = max(best_sim(q["text"], nb.get(c)) for c in rel)
        top1 = ranked[0] if ranked else None
        sim_top1 = best_sim(q["text"], nb.get(top1)) if top1 and top1 not in rel else 0.0
        if sim_rel < 60:
            cause = "whisper-missed"
        elif not in_s1_top20:
            cause = "not-in-top-20"
        elif sim_top1 >= 90:
            cause = "lookalike-above"
        else:
            cause = "reranked-low"
        rows.append({"qid": qid, "cause": cause, "n_words": q["n_words"], "n_chars": len(q["text"].replace(" ", "")),
                     "n_relevant": len(rel), "rr": rr(run, qid), "rr_baseline": rr(base, qid),
                     "first_relevant_rank": first, "best_sim_relevant": round(sim_rel, 1),
                     "sim_top1": round(sim_top1, 1), "gender": m[q["relevant"][0]]["gender"],
                     "relevant": sorted(rel), "top1": top1})

    counts = Counter(r["cause"] for r in rows)
    print(f"{system} on {a.split}: {len(rows)} worst queries (of {len(qr)}; "
          f"{sum(rr(run, q) == 0 for q in qr)} have no relevant clip in the top 10)")
    for c in CAUSES:
        sub = [r for r in rows if r["cause"] == c]
        lens = Counter(r["n_words"] for r in sub)
        print(f"  {c:16s} {len(sub):3d}  | by length " + " ".join(f"{k}w:{lens[k]}" for k in sorted(lens)))
    print(f"  baseline {a.baseline} did better on {sum(r['rr_baseline'] > r['rr'] for r in rows)} of them")
    out = p("results", "tables", f"error_analysis_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": a.split, "system": system, "baseline": a.baseline,
                               "counts": {c: counts[c] for c in CAUSES}, "queries": rows}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
