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
transcripts of the listed queries and confirming each cause by hand is the human step:

  python scripts/15_error_analysis.py --split eg_test --pack --i-am-running-the-final-test
  python scripts/15_error_analysis.py --split eg_test --labels audit/errors_eg_test/error_labels.csv --i-am-running-the-final-test

--pack writes audit/errors_<split>/ (gitignored, stays on the laptop): a page that plays, for each of the N
queries, the clip it was drawn from and the clip S2 ranked first, next to the human transcript and Whisper's
5-best, and asks for the language-level cause (LABELS). The causes can be given by ear or, as for eg_test, by
reading the transcript against the 5-best; read that way, "noise" cannot be judged and is not used, and a
label error shows only when the transcript itself gives it away. --labels reads the saved CSV and writes the counts
of each label, also crossed with the cause above, to results/tables/error_labels_<split>.json (numbers only).
"""
import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path

from common import corpus_of, guard_test, manifest, nbest, p, qrels, queries
from rapidfuzz import fuzz

from masriseek.io import read_run
from masriseek.metrics import rr_at_k

CAUSES = ("whisper-missed", "not-in-top-20", "lookalike-above", "reranked-low")

# Language-level causes, given by a person (the proposal's error-analysis categories, plus two the data showed)
LABELS = {
    "asr-deleted": "Whisper left the words out: nothing in its 5 guesses stands for them",
    "asr-substituted": "Whisper wrote different words, too far from the query to match",
    "msa-rewrite": "Whisper rewrote the Egyptian words in Modern Standard Arabic",
    "hallucination": "Whisper wrote something unrelated or repeated (e.g. a 'subscribe' line), not what was said",
    "letter-change": "Whisper wrote the words with one or two letters changed (e.g. \u062b as \u0633)",
    "spelling-variant": "the same word in another spelling (e.g. \u0639\u0627\u064a\u0632 / \u0639\u0627\u0648\u0632)",
    "word-boundary": "words split or joined differently, or a clitic attached to another word",
    "code-switch": "an English or French word",
    "noise": "music, noise, overlap or very fast speech hides the words",
    "label-error": "the words are not said in the clip the label comes from",
    "other": "none of these (write a note)",
}


PAGE = """<!DOCTYPE html>
<html lang="ar"><head><meta charset="utf-8"><title>MasriSeek error labels: __PACK__</title>
<style>
 body{font-family:system-ui,"Segoe UI",Tahoma,sans-serif;max-width:900px;margin:1.5rem auto;padding:0 1rem;color:#1d1d1f}
 h1{font-size:1.15rem} .muted{color:#666;font-size:.9rem} .q{font-size:1.9rem;direction:rtl;text-align:right;margin:.5rem 0}
 .box{border:1px solid #ddd;border-radius:8px;padding:.6rem .8rem;margin:.6rem 0} .ar{direction:rtl;text-align:right;font-size:1.1rem;line-height:1.7}
 ol.ar{padding-right:1.4rem} audio{width:100%} button{font-size:.95rem;padding:.45rem .8rem;margin:.2rem .2rem .2rem 0;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
 button.on{background:#1d1d1f;color:#fff;border-color:#1d1d1f} label.c{display:block;margin:.25rem 0;cursor:pointer} input[type=text]{width:70%;font-size:.95rem;padding:.3rem}
 .bar{height:6px;background:#eee;border-radius:3px;margin:.4rem 0}.bar>div{height:6px;background:#1d1d1f;border-radius:3px}
</style></head><body>
<h1>Why did search miss it? · __PACK__ (__N__ queries)</h1>
<p class="muted">Each item is a query MasriSeek ranked badly. Listen to the clip the query comes from, compare what was
said (human transcript) with what Whisper wrote (its 5 guesses), and pick the <b>main</b> reason the words were hard
to find. The clip MasriSeek put first is there to check look-alikes. Keys: <b>1-9</b> pick a reason, <b>←/→</b> move.
Saved in this browser as you go; at the end press <b>Download error_labels.csv</b> and save it in this folder.</p>
<div id="who"><label for="rater">Your name</label> <input id="rater" type="text" autocomplete="off"> <button id="go" class="on">Start</button></div>
<div id="main" hidden>
 <div class="muted"><span id="pos"></span> · done <span id="done"></span></div><div class="bar"><div id="prog"></div></div>
 <div class="muted">Query</div><div class="q" id="query"></div>
 <div class="box"><b>The clip the query comes from</b><audio id="a1" controls preload="auto"></audio>
  <div class="muted">Human transcript</div><div class="ar" id="ref"></div>
  <div class="muted">Whisper's 5 guesses</div><ol class="ar" id="hyps"></ol></div>
 <div class="box"><b>The clip MasriSeek ranked first</b> <span class="muted" id="t1note"></span><audio id="a2" controls preload="auto"></audio>
  <div class="muted">Whisper's first guess</div><div class="ar" id="hyp2"></div></div>
 <div class="box" id="cats"></div>
 <div><input type="text" id="note" placeholder="note (optional)"></div>
 <div><button id="prev">← Previous</button><button id="next" class="on">Next →</button> <button id="export">Download error_labels.csv</button></div>
</div>
<script>
const ITEMS = __ITEMS__, LABELS = __LABELS__, PACK = "__PACK__";
let rater = "", i = 0, M = {};
const $ = id => document.getElementById(id);
const key = () => `masriseek-errors-${PACK}-${rater}`, save = () => localStorage.setItem(key(), JSON.stringify(M));
const cur = () => (M[ITEMS[i].item] = M[ITEMS[i].item] || {label: "", note: ""});
function show(){
  const it = ITEMS[i], m = cur();
  $("pos").textContent = `query ${i + 1} of ${ITEMS.length}`;
  const n = ITEMS.filter(x => M[x.item] && M[x.item].label).length;
  $("done").textContent = `${n} of ${ITEMS.length}`; $("prog").style.width = `${100 * n / ITEMS.length}%`;
  $("query").textContent = it.query; $("ref").textContent = it.ref; $("a1").src = it.audio;
  $("hyps").innerHTML = ""; it.hyps.forEach(h => { const li = document.createElement("li"); li.textContent = h || "(empty)"; $("hyps").appendChild(li); });
  $("a2").src = it.top1_audio || ""; $("hyp2").textContent = it.top1_hyp || "";
  $("t1note").textContent = it.top1_relevant ? "(this one is also relevant)" : "";
  $("cats").innerHTML = "<b>Main reason</b>";
  Object.entries(LABELS).forEach(([k, d], j) => { const l = document.createElement("label"); l.className = "c";
    l.innerHTML = `<input type="radio" name="c" value="${k}"> ${j + 1}. <b>${k}</b>: ${d}`;
    l.querySelector("input").checked = m.label === k;
    l.querySelector("input").onchange = () => { cur().label = k; save(); show(); }; $("cats").appendChild(l); });
  $("note").value = m.note;
}
function go(k){ if (k >= 0 && k < ITEMS.length) { $("a1").pause(); $("a2").pause(); i = k; show(); } }
$("go").onclick = () => { rater = $("rater").value.trim(); if (!rater) return; M = JSON.parse(localStorage.getItem(key()) || "{}");
  const f = ITEMS.findIndex(x => !(M[x.item] && M[x.item].label)); i = f < 0 ? 0 : f; $("who").hidden = true; $("main").hidden = false; show(); };
$("note").oninput = () => { cur().note = $("note").value; save(); };
$("prev").onclick = () => go(i - 1); $("next").onclick = () => go(i + 1);
document.addEventListener("keydown", e => { if ($("main").hidden || e.target.tagName === "INPUT") return;
  const ks = Object.keys(LABELS), d = parseInt(e.key, 10);
  if (d >= 1 && d <= ks.length) { cur().label = ks[d - 1]; save(); show(); }
  else if (e.key === "ArrowLeft") go(i - 1); else if (e.key === "ArrowRight") go(i + 1); });
$("export").onclick = () => {
  const rows = [["item", "qid", "label", "note"]].concat(ITEMS.map(it => { const m = M[it.item] || {};
    return [it.item, it.qid, m.label || "", (m.note || "") + ` [${rater}]`]; }));
  const csv = rows.map(r => r.map(x => `"${String(x).replace(/"/g, '""')}"`).join(",")).join("\\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\\ufeff" + csv], {type: "text/csv"}));
  a.download = "error_labels.csv"; a.click(); };
</script></body></html>
"""


def pack(split: str, rows: list[dict], qs: dict, nb: dict, m: dict, cache_dir=None) -> None:
    """audit/errors_<split>/: the labelling page and its clips (16 kHz WAV), for the listener only."""
    import soundfile as sf

    from masriseek.data_sources import SR, AudioSource
    out = p("audit", f"errors_{split}")
    (out / "a").mkdir(parents=True, exist_ok=True)
    src, items = AudioSource(cache_dir), []
    for k, r in enumerate(rows, 1):
        q = qs[r["qid"]]
        clip = q["anchor"] if q.get("anchor") in r["relevant"] else r["relevant"][0]
        sf.write(out / "a" / f"{k:03d}.wav", src.get(m[clip]), SR, subtype="PCM_16")
        it = {"item": f"{k:03d}", "qid": r["qid"], "query": q.get("text_raw") or q["text"], "audio": f"a/{k:03d}.wav",
              "ref": m[clip].get("ref_raw", ""), "hyps": [h.get("text_raw") or h["text_norm"] for h in (nb.get(clip) or {}).get("hyps", [])]}
        if r["top1"]:
            sf.write(out / "a" / f"{k:03d}_top1.wav", src.get(m[r["top1"]]), SR, subtype="PCM_16")
            hyps = (nb.get(r["top1"]) or {}).get("hyps", [])
            it.update(top1_audio=f"a/{k:03d}_top1.wav", top1_hyp=(hyps[0].get("text_raw") or hyps[0]["text_norm"]) if hyps else "",
                      top1_relevant=r["top1"] in r["relevant"])
        items.append(it)
    (out / "index.html").write_text(
        PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False)).replace("__PACK__", html.escape(split))
        .replace("__N__", str(len(items))), encoding="utf-8")
    print(f"{split}: {len(items)} queries to label in {out} (open index.html in Chrome or Edge)")


def score_labels(split: str, rows: list[dict], path: str) -> None:
    """Counts of each listener label, and crossed with the automatic cause; numbers only."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        given = {r["qid"]: r["label"].strip() for r in csv.DictReader(fh) if r["label"].strip()}
    auto = {r["qid"]: r["cause"] for r in rows}
    unknown = sorted(set(given.values()) - set(LABELS))
    if unknown:
        raise SystemExit(f"unknown labels in {path}: {unknown}")
    counts = Counter(given.values())
    cross = {lab: {c: sum(1 for q, g in given.items() if g == lab and auto.get(q) == c) for c in CAUSES} for lab in LABELS}
    print(f"{split}: {len(given)} of {len(rows)} queries labelled")
    for lab in LABELS:
        if counts[lab]:
            print(f"  {lab:17s} {counts[lab]:3d}  | " + " ".join(f"{c}:{cross[lab][c]}" for c in CAUSES if cross[lab][c]))
    out = p("results", "tables", f"error_labels_{split}.json")
    out.write_text(json.dumps({"split": split, "labelled": len(given), "of": len(rows),
                               "counts": {lab: counts[lab] for lab in LABELS},
                               "by_cause": cross, "labels": LABELS}, indent=1, ensure_ascii=False))
    print(f"wrote {out}")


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
    ap.add_argument("--pack", action="store_true", help="also write the labelling page to audit/errors_<split>/")
    ap.add_argument("--labels", default=None, help="error_labels.csv from that page: count the labels")
    ap.add_argument("--cache-dir", default=None)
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
    if a.pack:
        pack(a.split, rows, qs, nb, m, a.cache_dir)
    if a.labels:
        score_labels(a.split, rows, a.labels)


if __name__ == "__main__":
    main()
