"""v2, workstream A: build the blind listening audit, a local page that never leaves the laptop.

  python scripts/25_audit_pack.py --split eg_dev --n-badge 20 --n-control 10      # 30-item trial (Mon 7 Dec)
  python scripts/25_audit_pack.py --split mgb3u_test --i-am-running-the-final-test   # 100 + 50, after the run

Each item is one query and the clip S2 ranks first for it. ``n_badge`` items are drawn from the top results
that got ✓ and ``n_control`` from those that did not, then shuffled together (fixed seed). Raters hear the
clip, read the query and answer "is the query said in this clip?" (yes / no / unsure); they never see the
score, the ✓ or the rank.

Writes audit/<split>/ (gitignored): index.html, the clips as 16 kHz WAV files, and key.json (which items
had ✓, their probabilities and the transcript labels). The page never reads key.json. Each rater opens
index.html in a browser, types a name, answers, and downloads a CSV for 26_audit_score.py. Audio and query
text stay on the laptop: Casablanca is CC BY-NC-ND, and MGB-3 is treated the same way.
"""
import argparse
import html
import json
import random

import numpy as np
import soundfile as sf
import yaml
from common import CFG, corpus_of, guard_test, manifest, p, qrels, queries
from trust import probabilities, s2_candidates, top1

from masriseek.data_sources import SR, AudioSource

PAGE = """<!DOCTYPE html>
<html lang="ar"><head><meta charset="utf-8"><title>MasriSeek listening audit: __PACK__</title>
<style>
 body{font-family:system-ui,"Segoe UI",Tahoma,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;color:#1d1d1f}
 h1{font-size:1.2rem} .muted{color:#666;font-size:.9rem}
 .q{font-size:2rem;margin:1.2rem 0;direction:rtl;text-align:right;line-height:1.6}
 button{font-size:1rem;padding:.6rem 1.2rem;margin:.3rem .3rem .3rem 0;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
 button.on{background:#1d1d1f;color:#fff;border-color:#1d1d1f} button:focus-visible{outline:3px solid #0a66c2;outline-offset:2px}
 audio{width:100%;margin:.5rem 0} .bar{height:6px;background:#eee;border-radius:3px;margin:.5rem 0}
 .bar>div{height:6px;background:#1d1d1f;border-radius:3px} #done{display:none} label{display:block;margin:1rem 0 .3rem}
 input{font-size:1rem;padding:.4rem}
</style></head><body>
<h1>Listening audit · __PACK__ (__N__ clips)</h1>
<p class="muted">For each clip: listen, then answer <b>is the query said in this clip?</b> Answer from what you hear,
not from what you would expect. Use <b>unsure</b> only when the audio really does not let you decide.
Keys: <b>Y</b> yes, <b>N</b> no, <b>U</b> unsure, <b>Space</b> play again, <b>←/→</b> previous / next.
Answers are saved in this browser as you go.</p>
<div id="who"><label for="rater">Your name (each rater uses their own)</label>
 <input id="rater" autocomplete="off"> <button id="start">Start</button></div>
<div id="main" hidden>
 <div class="muted"><span id="pos"></span> · answered <span id="count"></span></div>
 <div class="bar"><div id="prog"></div></div>
 <div class="muted">Query</div><div class="q" id="query"></div>
 <audio id="audio" controls preload="auto"></audio>
 <div><button data-a="yes">Yes · نعم</button><button data-a="no">No · لا</button><button data-a="unsure">Unsure · مش متأكد</button></div>
 <div><button id="prev">← Previous</button><button id="next">Next →</button></div>
 <p><button id="export">Download answers (CSV)</button> <span class="muted" id="left"></span></p>
</div>
<script>
const ITEMS = __ITEMS__;
const PACK = "__PACK__";
let rater = "", i = 0, ans = {};
const $ = id => document.getElementById(id);
const key = () => `masriseek-audit-${PACK}-${rater}`;
function save(){ localStorage.setItem(key(), JSON.stringify(ans)); }
function show(){
  const it = ITEMS[i];
  $("pos").textContent = `clip ${i + 1} of ${ITEMS.length}`;
  $("query").textContent = it.query;
  $("audio").src = it.audio; $("audio").play().catch(() => {});
  document.querySelectorAll("button[data-a]").forEach(b => b.classList.toggle("on", ans[it.item] && ans[it.item].a === b.dataset.a));
  const n = Object.keys(ans).length;
  $("count").textContent = `${n} of ${ITEMS.length}`;
  $("prog").style.width = `${100 * n / ITEMS.length}%`;
  $("left").textContent = n < ITEMS.length ? `${ITEMS.length - n} still to answer` : "all answered: download the CSV";
}
function answer(a){
  ans[ITEMS[i].item] = {a, t: new Date().toISOString()}; save();
  if (i < ITEMS.length - 1) i++; show();
}
$("start").onclick = () => {
  rater = $("rater").value.trim(); if (!rater) { $("rater").focus(); return; }
  ans = JSON.parse(localStorage.getItem(key()) || "{}");
  const first = ITEMS.findIndex(it => !ans[it.item]); i = first < 0 ? 0 : first;
  $("who").hidden = true; $("main").hidden = false; show();
};
document.querySelectorAll("button[data-a]").forEach(b => b.onclick = () => answer(b.dataset.a));
$("prev").onclick = () => { if (i > 0) { i--; show(); } };
$("next").onclick = () => { if (i < ITEMS.length - 1) { i++; show(); } };
$("export").onclick = () => {
  const rows = [["pack", "rater", "item", "answer", "time"]].concat(
    ITEMS.map(it => [PACK, rater, it.item, ans[it.item] ? ans[it.item].a : "", ans[it.item] ? ans[it.item].t : ""]));
  const csv = rows.map(r => r.map(x => `"${String(x).replace(/"/g, '""')}"`).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + csv], {type: "text/csv"}));
  a.download = `audit_${PACK}_${rater}.csv`; a.click();
};
document.addEventListener("keydown", e => {
  if ($("main").hidden || e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "y") answer("yes"); else if (k === "n") answer("no"); else if (k === "u") answer("unsure");
  else if (k === " ") { e.preventDefault(); $("audio").currentTime = 0; $("audio").play(); }
  else if (k === "arrowleft") $("prev").click(); else if (k === "arrowright") $("next").click();
});
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--n-badge", type=int, default=None)
    ap.add_argument("--n-control", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
    a = ap.parse_args()
    guard_test(a.split, a.final)
    v2 = yaml.safe_load(open(p("configs", "frozen_v2.yaml"), encoding="utf-8"))["trust"]
    n_badge = a.n_badge or v2["audit"]["n_badge"]
    n_control = a.n_control or v2["audit"]["n_control"]
    cal = json.loads(p("models", "calibrator.json").read_text())["S2"]
    tau = (v2.get("tau") or {}).get("S2")
    provisional = tau is None
    tau = cal["tau"] if tau is None else tau

    qs, rel = queries(a.split), qrels(a.split)
    qmap = {q["qid"]: q for q in qs}
    cq = probabilities(s2_candidates(a.split, oof=(a.split == "eg_dev")), rel, {q: v["text"] for q, v in qmap.items()}, cal)
    qids = [q for q in qmap if q in cq]
    p1, ok = top1(cq, qids, rel)
    badged = [k for k, q in enumerate(qids) if p1[k] >= tau]
    control = [k for k, q in enumerate(qids) if p1[k] < tau]
    rng = random.Random(CFG["seed"])
    if len(badged) < n_badge or len(control) < n_control:
        raise SystemExit(f"only {len(badged)} ✓ and {len(control)} other top results; asked for {n_badge} + {n_control}")
    pick = rng.sample(badged, n_badge) + rng.sample(control, n_control)
    rng.shuffle(pick)

    out = p("audit", a.split)
    (out / "a").mkdir(parents=True, exist_ok=True)
    m, src = manifest(corpus_of(a.split)), AudioSource(a.cache_dir)
    items, key = [], []
    for n, k in enumerate(pick, 1):
        qid, clip = qids[k], cq[qids[k]][0][0]
        item = f"{n:03d}"
        sf.write(out / "a" / f"{item}.wav", src.get(m[clip]), SR, subtype="PCM_16")
        q = qmap[qid]
        items.append({"item": item, "query": q.get("text_raw") or q["text"], "audio": f"a/{item}.wav"})
        key.append({"item": item, "qid": qid, "clip_id": clip, "p_top1": float(p1[k]), "badge": bool(p1[k] >= tau),
                    "relevant_by_transcript": bool(ok[k])})
    page = (PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__PACK__", html.escape(a.split)).replace("__N__", str(len(items))))
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "key.json").write_text(json.dumps({"split": a.split, "system": "S2", "tau": tau, "provisional": provisional,
                                              "items": key}, indent=1))
    b = np.array([x["badge"] for x in key])
    r = np.array([x["relevant_by_transcript"] for x in key])
    print(f"{a.split}: {len(key)} items ({b.sum()} with ✓, {(~b).sum()} without; tau {tau:.3f}"
          f"{', provisional' if provisional else ''}) | transcript says relevant: ✓ {r[b].mean():.2f}, "
          f"others {r[~b].mean():.2f}")
    print(f"open {out / 'index.html'} in a browser (one rater at a time); answers go to 26_audit_score.py")


if __name__ == "__main__":
    main()
