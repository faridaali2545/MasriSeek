"""v2, workstream B (L5, CPU): where the match is said. Hand-marked spans, the aligner, and its score.

  python scripts/24_align_spans.py pack  --split eg_dev            # 100 clips for P4 to mark by hand
  python scripts/24_align_spans.py align --split eg_dev            # aligner + proportional baseline
  python scripts/24_align_spans.py score --split eg_dev --marks audit/spans_eg_dev/spans_marked.csv
  python scripts/24_align_spans.py emissions --split eg_test --i-am-running-the-final-test   # for the demo

pack: 100 eg_dev queries (fixed seed), each with its anchor clip, the clip the query was drawn from, so
the words are certainly said. Writes audit/spans_<split>/ (gitignored): the clips as WAV files, a CSV
to fill in (start_s and end_s of the query's words, in seconds, from Praat or Audacity) and the
instructions. Query text stays on the laptop.

align: for each item, the system's span: the hypothesis of the clip's 5-best that matches the query
best (EditModel.best_span) and the matched characters; their seconds from the CTC aligner
(masriseek/timealign.py) and from the proportional baseline. Writes cache/align/spans_<split>.json.

emissions: the aligner's frame posteriors for every clip of a split (float16, cache/align/), so the demo
(demo/app.py --align) only runs the cheap Viterbi step per result. No scoring is involved.

score: NIST-style hit (system midpoint within 0.5 s of the hand-marked span) with a Wilson interval,
and the start and end errors, for the aligner and the baseline. Writes results/v2/align_<split>.json.
"""
import argparse
import csv
import json
import random

import numpy as np
import soundfile as sf
from common import CFG, corpus_of, guard_test, manifest, p, queries, split_index

from masriseek.data_sources import SR, AudioSource
from masriseek.editmodel import EditModel
from masriseek.timealign import Aligner, proportional, span_hit, wilson

INSTRUCTIONS = """Marking query spans (MasriSeek v2, L5)

For each row of spans_template.csv: open a/<item>.wav in Praat or Audacity, find where the words in the
"query" column are said, and write the start and end in seconds (3 decimals) in start_s and end_s.
Mark from the start of the first word to the end of the last word, as you hear it; include the whole
word even if the query is only part of it. If the words are not said, or you cannot tell, leave the
times empty and write a short reason in "note". Save the file as spans_marked.csv in this folder.
Nothing in this folder goes to GitHub or anywhere else (licence).
"""


def cmd_pack(a):
    out = p("audit", f"spans_{a.split}")
    (out / "a").mkdir(parents=True, exist_ok=True)
    qs = queries(a.split)
    pick = random.Random(CFG["seed"]).sample(qs, min(a.n, len(qs)))
    m, src = manifest(corpus_of(a.split)), AudioSource(a.cache_dir)
    rows = []
    for k, q in enumerate(pick, 1):
        item = f"{k:03d}"
        x = src.get(m[q["anchor"]])
        sf.write(out / "a" / f"{item}.wav", x, SR, subtype="PCM_16")
        rows.append({"item": item, "qid": q["qid"], "clip_id": q["anchor"], "query": q.get("text_raw") or q["text"],
                     "duration_s": f"{len(x) / SR:.3f}", "start_s": "", "end_s": "", "note": ""})
    with open(out / "spans_template.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "instructions.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"{a.split}: {len(rows)} clips to mark in {out} (instructions.txt, spans_template.csv)")


def load_pack(split):
    with open(p("audit", f"spans_{split}", "spans_template.csv"), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cmd_align(a):
    items = load_pack(a.split)
    qmap = {q["qid"]: q for q in queries(a.split)}
    idx = {c.clip_id: c for c in split_index(a.split, 5)}
    model = EditModel.load(str(p("models", "edit_eg.npz")))
    m, src = manifest(corpus_of(a.split)), AudioSource(a.cache_dir)
    aligner = Aligner()
    out = []
    for i, it in enumerate(items, 1):
        q, c = qmap[it["qid"]], idx[it["clip_id"]]
        best = max(((model.best_span(q["text"], h), b) for b, h in enumerate(c.hyps)), key=lambda t: t[0][0])
        (score, s, e), b = best
        hyp = c.hyps[b]
        x = src.get(m[it["clip_id"]])
        dur = len(x) / SR
        ct = aligner.align(x, hyp)
        ps, pe = proportional(hyp, dur)
        out.append({"item": it["item"], "hyp_rank": b, "span_chars": [s, e], "hyp_chars": len(hyp),
                    "aligner": list(ct.span(s, e)), "proportional": [float(ps[s]), float(pe[max(e - 1, s)])],
                    "duration": dur})
        if i % 20 == 0:
            print(f"  {i}/{len(items)}")
    f = p("cache", "align", f"spans_{a.split}.json")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"wrote {f.relative_to(p())} ({len(out)} items)")


def cmd_score(a):
    sys_spans = {r["item"]: r for r in json.loads(p("cache", "align", f"spans_{a.split}.json").read_text())}
    with open(a.marks, encoding="utf-8-sig", newline="") as f:
        marks = [r for r in csv.DictReader(f)]
    marked = [r for r in marks if r["start_s"].strip() and r["end_s"].strip()]
    report = {"split": a.split, "items": len(marks), "marked": len(marked),
              "unmarked_notes": [r["note"] for r in marks if r not in marked]}
    print(f"{a.split}: {len(marked)} of {len(marks)} items marked")
    for method in ("aligner", "proportional"):
        hits, ds, de = [], [], []
        for r in marked:
            true = (float(r["start_s"]), float(r["end_s"]))
            sys_ = sys_spans[r["item"]][method]
            hits.append(span_hit(sys_, true))
            ds.append(abs(sys_[0] - true[0]))
            de.append(abs(sys_[1] - true[1]))
        k, n = int(sum(hits)), len(hits)
        report[method] = {"hit_rate": k / n if n else None, "wilson95": wilson(k, n),
                          "start_error_median_s": float(np.median(ds)) if ds else None,
                          "end_error_median_s": float(np.median(de)) if de else None,
                          "start_within_0.25s": float(np.mean(np.array(ds) <= 0.25)) if ds else None}
        r_ = report[method]
        print(f"  {method:12s} hit {r_['hit_rate']:.2f} [{r_['wilson95'][0]:.2f}, {r_['wilson95'][1]:.2f}] | median "
              f"error start {r_['start_error_median_s']:.2f} s, end {r_['end_error_median_s']:.2f} s | start within "
              f"0.25 s {r_['start_within_0.25s']:.2f}")
    out = p("results", "v2", f"align_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out.relative_to(p())}")


def cmd_emissions(a):
    m, src = manifest(corpus_of(a.split)), AudioSource(a.cache_dir)
    aligner = Aligner()
    from common import ids
    clips = ids(a.split)
    out = {}
    for i, c in enumerate(clips, 1):
        out[c] = aligner.log_probs(src.get(m[c])).astype(np.float16)
        if i % 100 == 0:
            print(f"  {i}/{len(clips)}", flush=True)
    f = p("cache", "align", f"emissions_{a.split}.npz")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    print(f"wrote {f.relative_to(p())} ({len(out)} clips)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "align", "score", "emissions"])
    ap.add_argument("--split", default="eg_dev")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--marks", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    {"pack": cmd_pack, "align": cmd_align, "score": cmd_score, "emissions": cmd_emissions}[a.cmd](a)


if __name__ == "__main__":
    main()
