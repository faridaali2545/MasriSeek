"""Person 3: one results table for a split from every run file, plus per-query scores and breakdowns.

  python scripts/11_evaluate.py --split eg_dev
"""
import argparse
import json
from pathlib import Path

from common import corpus_of, manifest, p, qrels, queries

from masriseek.io import read_run
from masriseek.metrics import breakdown, evaluate, per_query

ORDER = ["B0", "B1-1b", "B1-5b", "B2-1b", "B2-5b", "S1-U", "S1-1b", "S1-max", "S1-viterbi", "S1", "S2", "O1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    qr = qrels(a.split)
    qs = {q["qid"]: q for q in queries(a.split)}
    m = manifest(corpus_of(a.split))
    by_len = {qid: f"{q['n_words']}w" for qid, q in qs.items()}
    by_gender = {qid: m[q["relevant"][0]]["gender"] for qid, q in qs.items()}
    files = sorted(Path(p("runs", a.split)).glob("*.tsv"))
    names = sorted((f.stem for f in files), key=lambda n: (ORDER.index(n) if n in ORDER else 99, n))
    lines = ["| System | MRR@10 | Recall@5 | Precision@5 | Recall@20 |", "| --- | --- | --- | --- | --- |"]
    per = {}
    for name in names:
        run = read_run(p("runs", a.split, f"{name}.tsv"))
        e = evaluate(run, qr)
        per[name] = per_query(run, qr, "mrr@10")
        lines.append(f"| {name} | {e['mrr@10']:.3f} | {e['recall@5']:.3f} | {e['precision@5']:.3f} | {e['recall@20']:.3f} |")
        bl = breakdown(run, qr, by_len)
        print(f"{name:12s} MRR@10 {e['mrr@10']:.3f} | by length " +
              " ".join(f"{k}:{v[0]:.2f}(n={v[1]})" for k, v in bl.items()) +
              " | by gender " + " ".join(f"{k}:{v[0]:.2f}" for k, v in breakdown(run, qr, by_gender).items()))
    out = p("results", "tables", f"{a.split}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + f"\n\n{len(qr)} queries.\n")
    p("results", "tables", f"{a.split}.per_query.json").write_text(json.dumps(per))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
