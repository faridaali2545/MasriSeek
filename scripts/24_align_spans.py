"""v2, workstream B (L5, CPU): where the match is said. Hand-marked spans, the aligner, and its score.

  python scripts/24_align_spans.py pack  --split eg_dev            # 100 clips for P4 to mark by hand
  python scripts/24_align_spans.py align --split eg_dev            # aligner + proportional baseline
  python scripts/24_align_spans.py score --split eg_dev --marks audit/spans_eg_dev/spans_marked.csv
  python scripts/24_align_spans.py emissions --split eg_test --i-am-running-the-final-test   # for the demo

pack: 100 eg_dev queries (fixed seed), each with its anchor clip, the clip the query was drawn from, so
the words are certainly said. Writes audit/spans_<split>/ (gitignored): the clips as WAV files, a CSV
to fill in (start_s and end_s of the query's words, in seconds, from Praat or Audacity) and the
instructions, and index.html, a marking page with the waveform (it downloads spans_marked.csv). Query text
stays on the laptop.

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

Easiest: open index.html in this folder in Chrome or Edge and follow the page; it saves spans_marked.csv.
By hand instead: for each row of spans_template.csv, open a/<item>.wav in Praat or Audacity, find where the words in the
"query" column are said, and write the start and end in seconds (3 decimals) in start_s and end_s.
Mark from the start of the first word to the end of the last word, as you hear it; include the whole
word even if the query is only part of it. If the words are not said, or you cannot tell, leave the
times empty and write a short reason in "note". Save the file as spans_marked.csv in this folder.
Nothing in this folder goes to GitHub or anywhere else (licence).
"""


SPAN_PAGE = """<!DOCTYPE html>
<html lang="ar"><head><meta charset="utf-8"><title>MasriSeek span marking: __PACK__</title>
<style>
 body{font-family:system-ui,"Segoe UI",Tahoma,sans-serif;max-width:860px;margin:1.5rem auto;padding:0 1rem;color:#1d1d1f}
 h1{font-size:1.15rem} .muted{color:#666;font-size:.9rem} .q{font-size:1.9rem;direction:rtl;text-align:right;margin:.6rem 0}
 canvas{width:100%;height:140px;border:1px solid #ccc;border-radius:6px;cursor:crosshair;display:block}
 button{font-size:.95rem;padding:.45rem .8rem;margin:.25rem .25rem .25rem 0;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
 button.main{background:#1d1d1f;color:#fff;border-color:#1d1d1f} button:focus-visible{outline:3px solid #0a66c2;outline-offset:2px}
 .row{display:flex;flex-wrap:wrap;align-items:center;gap:.3rem;margin:.35rem 0} .t{font-variant-numeric:tabular-nums;min-width:5.5rem;display:inline-block}
 .bar{height:6px;background:#eee;border-radius:3px;margin:.4rem 0}.bar>div{height:6px;background:#1d1d1f;border-radius:3px}
 input[type=text]{font-size:.95rem;padding:.3rem;width:60%} label{margin-right:.6rem}
</style></head><body>
<h1>Mark where the query is said · __PACK__ (__N__ clips)</h1>
<p class="muted">Listen, then mark from the <b>start of the first word</b> to the <b>end of the last word</b> of the query
(whole words, even if the query is only part of a word). Click the waveform to jump there.
Keys: <b>Space</b> play/pause · <b>S</b> start here · <b>E</b> end here · <b>P</b> play the marked span ·
<b>←/→</b> previous/next clip. Saved in this browser as you go; at the end press <b>Download spans_marked.csv</b>
and save it in this folder.</p>
<div id="who"><label for="rater">Your name</label><input id="rater" type="text" autocomplete="off"> <button id="go" class="main">Start</button></div>
<div id="main" hidden>
 <div class="muted"><span id="pos"></span> · done <span id="done"></span></div>
 <div class="bar"><div id="prog"></div></div>
 <div class="muted">Query</div><div class="q" id="query"></div>
 <canvas id="wave" width="1600" height="280"></canvas>
 <audio id="audio" preload="auto"></audio>
 <div class="row"><button id="play" class="main">▶ Play / pause</button>
  <label>speed <select id="rate"><option>1</option><option>0.75</option><option>0.5</option></select></label>
  <span class="muted">now <span class="t" id="now">0.000</span> s</span></div>
 <div class="row"><b>Start</b> <span class="t" id="st">–</span><button id="sHere">S · here</button>
  <button data-n="s,-0.05">−0.05</button><button data-n="s,0.05">+0.05</button>
  &nbsp; <b>End</b> <span class="t" id="en">–</span><button id="eHere">E · here</button>
  <button data-n="e,-0.05">−0.05</button><button data-n="e,0.05">+0.05</button>
  <button id="span">P · play span</button></div>
 <div class="row"><label><input type="checkbox" id="absent"> the words are not said / cannot tell</label>
  <input type="text" id="note" placeholder="note (optional)"></div>
 <div class="row"><button id="prev">← Previous</button><button id="next" class="main">Next →</button>
  <button id="export">Download spans_marked.csv</button></div>
</div>
<script>
const ITEMS = __ITEMS__;
const PACK = "__PACK__";
let rater = "", i = 0, M = {}, stopAt = null;
const $ = id => document.getElementById(id), A = $("audio"), C = $("wave"), X = C.getContext("2d");
const key = () => `masriseek-spans-${PACK}-${rater}`;
const save = () => localStorage.setItem(key(), JSON.stringify(M));
const cur = () => (M[ITEMS[i].item] = M[ITEMS[i].item] || {s: null, e: null, absent: false, note: ""});
const fmt = v => v == null ? "–" : v.toFixed(3);
function draw(){
  const it = ITEMS[i], w = C.width, h = C.height, d = it.duration, m = cur();
  X.clearRect(0, 0, w, h);
  if (m.s != null && m.e != null) { X.fillStyle = "rgba(250,204,21,.45)"; X.fillRect(m.s / d * w, 0, (m.e - m.s) / d * w, h); }
  X.fillStyle = "#334155"; const n = it.peaks.length;
  for (let k = 0; k < n; k++) { const v = it.peaks[k] * (h / 2 - 4); X.fillRect(k / n * w, h / 2 - v, Math.max(w / n - 1, 1), 2 * v + 1); }
  X.fillStyle = "#94a3b8"; X.font = "20px system-ui";
  for (let t = 0; t <= d; t += 0.5) { const x = t / d * w; X.fillRect(x, h - 12, 2, 12); if (Math.abs(t - Math.round(t)) < 1e-6) X.fillText(t.toFixed(0) + "s", x + 4, h - 14); }
  for (const [v, c] of [[m.s, "#16a34a"], [m.e, "#dc2626"]]) if (v != null) { X.fillStyle = c; X.fillRect(v / d * w - 2, 0, 4, h); }
  X.fillStyle = "#0a66c2"; X.fillRect(A.currentTime / d * w - 1, 0, 3, h);
  $("now").textContent = A.currentTime.toFixed(3); $("st").textContent = fmt(m.s); $("en").textContent = fmt(m.e);
}
function done(it){ const m = M[it.item]; return m && (m.absent || (m.s != null && m.e != null && m.e > m.s)); }
function show(){
  const it = ITEMS[i], m = cur();
  $("pos").textContent = `clip ${i + 1} of ${ITEMS.length}`; $("query").textContent = it.query;
  A.src = it.audio; A.playbackRate = +$("rate").value; $("absent").checked = m.absent; $("note").value = m.note;
  const n = ITEMS.filter(done).length; $("done").textContent = `${n} of ${ITEMS.length}`; $("prog").style.width = `${100 * n / ITEMS.length}%`;
  A.onloadedmetadata = draw; draw();
}
function setEdge(which, v){ const m = cur(), d = ITEMS[i].duration; v = Math.min(Math.max(v, 0), d);
  if (which === "s") m.s = v; else m.e = v; if (m.s != null && m.e != null && m.e < m.s) [m.s, m.e] = [m.e, m.s]; save(); show(); }
function go(k){ if (k >= 0 && k < ITEMS.length) { A.pause(); i = k; show(); } }
$("go").onclick = () => { rater = $("rater").value.trim(); if (!rater) { $("rater").focus(); return; }
  M = JSON.parse(localStorage.getItem(key()) || "{}"); const f = ITEMS.findIndex(it => !done(it)); i = f < 0 ? 0 : f;
  $("who").hidden = true; $("main").hidden = false; show(); };
$("play").onclick = () => { stopAt = null; A.paused ? A.play() : A.pause(); };
$("rate").onchange = () => { A.playbackRate = +$("rate").value; };
$("sHere").onclick = () => setEdge("s", A.currentTime); $("eHere").onclick = () => setEdge("e", A.currentTime);
document.querySelectorAll("button[data-n]").forEach(b => b.onclick = () => { const [w, dv] = b.dataset.n.split(","); const m = cur();
  const base = w === "s" ? m.s : m.e; setEdge(w, (base == null ? A.currentTime : base) + +dv); });
$("span").onclick = () => { const m = cur(); if (m.s == null || m.e == null) return; A.currentTime = m.s; stopAt = m.e; A.play(); };
$("absent").onchange = () => { cur().absent = $("absent").checked; save(); show(); };
$("note").oninput = () => { cur().note = $("note").value; save(); };
$("prev").onclick = () => go(i - 1); $("next").onclick = () => go(i + 1);
C.onclick = e => { const r = C.getBoundingClientRect(); A.currentTime = (e.clientX - r.left) / r.width * ITEMS[i].duration; draw(); };
A.ontimeupdate = () => { if (stopAt != null && A.currentTime >= stopAt) { A.pause(); stopAt = null; } draw(); };
(function tick(){ if (!A.paused) draw(); requestAnimationFrame(tick); })();
$("export").onclick = () => {
  const cols = ["item", "qid", "clip_id", "query", "duration_s", "start_s", "end_s", "note"];
  const rows = [cols].concat(ITEMS.map(it => { const m = M[it.item] || {};
    const ok = !m.absent && m.s != null && m.e != null;
    return [it.item, it.qid, it.clip_id, it.query, it.duration.toFixed(3), ok ? m.s.toFixed(3) : "", ok ? m.e.toFixed(3) : "",
            (m.absent ? "not said / cannot tell. " : "") + (m.note || "") + ` [${rater}]`]; }));
  const csv = rows.map(r => r.map(x => `"${String(x).replace(/"/g, '""')}"`).join(",")).join("\\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\\ufeff" + csv], {type: "text/csv"}));
  a.download = "spans_marked.csv"; a.click(); };
document.addEventListener("keydown", e => { if ($("main").hidden || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === " ") { e.preventDefault(); $("play").click(); } else if (k === "s") $("sHere").click(); else if (k === "e") $("eHere").click();
  else if (k === "p") $("span").click(); else if (k === "arrowleft") go(i - 1); else if (k === "arrowright") go(i + 1); });
</script></body></html>
"""


def peaks(x: np.ndarray, n: int = 400) -> list[float]:
    """Waveform outline for the page: the peak of |x| in n equal slices, scaled to 0..1."""
    edges = np.linspace(0, len(x), n + 1).astype(int)
    pk = np.array([np.abs(x[a:b]).max() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    return [round(float(v), 3) for v in pk / (pk.max() + 1e-9)]


def cmd_pack(a):
    out = p("audit", f"spans_{a.split}")
    (out / "a").mkdir(parents=True, exist_ok=True)
    qs = queries(a.split)
    pick = random.Random(CFG["seed"]).sample(qs, min(a.n, len(qs)))
    m, src = manifest(corpus_of(a.split)), AudioSource(a.cache_dir)
    rows, page_items = [], []
    for k, q in enumerate(pick, 1):
        item = f"{k:03d}"
        x = src.get(m[q["anchor"]])
        sf.write(out / "a" / f"{item}.wav", x, SR, subtype="PCM_16")
        rows.append({"item": item, "qid": q["qid"], "clip_id": q["anchor"], "query": q.get("text_raw") or q["text"],
                     "duration_s": f"{len(x) / SR:.3f}", "start_s": "", "end_s": "", "note": ""})
        page_items.append({"item": item, "qid": q["qid"], "clip_id": q["anchor"], "query": rows[-1]["query"],
                           "duration": len(x) / SR, "audio": f"a/{item}.wav", "peaks": peaks(x)})
    import html as html_mod
    (out / "index.html").write_text(
        SPAN_PAGE.replace("__ITEMS__", json.dumps(page_items, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__PACK__", html_mod.escape(a.split)).replace("__N__", str(len(page_items))), encoding="utf-8")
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
