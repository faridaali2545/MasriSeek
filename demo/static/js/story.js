// Story: one search told in seven chapters. The local site tells it on a real clip (the first showcase phrase, one
// keyword search misses); the public copy tells it on the team's illustration and says so. Each chapter enters once,
// scrubbed by scroll in CSS; its one demonstration (the fan, the swaps, the fill, the stamps) plays when it is in view.
import { PUBLIC, api, esc, header } from "./nav.js";
import { ILLUSTRATION } from "./illustration.js";
import { LETTER } from "./letter.js";
import { DUR, SPRING, pressable, reduced, spring } from "./motion.js";
import { guilloche, press, sealMark, stamp } from "./stamp.js";
import { morph, playMorphs } from "./morph.js";
import { icon } from "./icons.js";

header();
pressable();
document.querySelectorAll(PUBLIC ? "[data-local]" : "[data-public]").forEach(el => el.remove());
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f3 = v => v.toFixed(3);

// ---------- the grand letter: ث loses its top dot and becomes ت; a click turns it back, mid-flight or not ----------
function letter() {
  const svg = $("letter");
  svg.innerHTML = `<path class="body" d="${LETTER.body}"/><path class="dot" d="${LETTER.left}"/><path class="dot" d="${LETTER.right}"/>
    <circle class="ring" cx="472.5" cy="100" r="92"/><path class="dot top" d="${LETTER.top}"/>`;
  $("band").innerHTML = guilloche(900, 260, { lines: 18, seed: 5 });
  const top = svg.querySelector(".top"), ring = svg.querySelector(".ring");
  let gone = false;
  const go = (leave, delay = 0) => {
    gone = leave;
    spring(top, leave ? { transform: "translateY(-150px)", opacity: 0 } : { transform: "none", opacity: 1 }, { delay });
    spring(ring, { opacity: leave ? 1 : 0 }, { delay: leave ? delay + 120 : 0, duration: DUR.ui });
  };
  if (reduced()) { top.style.opacity = "0"; ring.style.opacity = "1"; gone = true; }
  else go(true, 700);                                    // after the letter and the words have arrived
  svg.closest(".grand").addEventListener("click", () => go(!gone));
}

// ---------- the data for the story ----------
async function load() {
  const [config, res, dia, det, qe] = await Promise.all([
    api("/api/config"), api("/api/results"), api("/api/dialects").catch(() => null),
    api("/api/results/detect_eg_dev").catch(() => null), api("/api/results/question_eg_qdev").catch(() => null),
  ]);
  const base = { config, res, dia, det, qe, tau: config.tau.S2, floor: config.tau_abs.S2 };
  if (PUBLIC) {
    const I = ILLUSTRATION;
    return { ...base, q: I.q, clip: I.clip, tr: I.trace, kw: I.kw, ms: I.ms, wave: I.wave, qclip: null };
  }
  const ix = config.indexes[0], q = ix.showcase?.[0]?.text || config.examples[0];
  const out = await api("/api/search", { query: q, index: ix.name, only_questions: false });
  const ms = out.sides.masriseek, kw = out.sides.b2;
  const clip = ms.results.find(r => r.relevant) || ms.results[0];
  const cid = encodeURIComponent(clip.clip_id);
  const [tr, w, qex] = await Promise.all([
    api(`/api/trace/${ix.name}/${cid}?q=${encodeURIComponent(q)}`), api(`/api/peaks/${ix.name}/${cid}?n=400`),
    api(`/api/question_examples/${ix.name}`).catch(() => []),
  ]);
  const top = Math.max(...w.peaks, 1e-6);
  let qclip = null;
  const qx = qex.find(e => e.kind === "question");
  if (qx) {
    const qid = encodeURIComponent(qx.clip_id);
    const [f0, qw] = await Promise.all([api(`/api/f0/${ix.name}/${qid}`), api(`/api/peaks/${ix.name}/${qid}?n=50`)]);
    qclip = { ...qx, f0, duration: qw.duration };
  }
  return { ...base, ix, q, clip, tr, kw, ms, wave: { duration: w.duration, peaks: w.peaks.map(p => p / top) }, qclip };
}

// the letters of the copy that differ from what you typed: a small LCS over characters
function smudge(heard, said) {
  const a = [...heard], b = [...said], n = a.length, m = b.length;
  const L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  let i = 0, j = 0, out = "";
  while (i < n) {
    if (j < m && a[i] === b[j]) { out += esc(a[i]); i++; j++; }
    else if (j < m && L[i][j + 1] >= L[i + 1][j]) j++;
    else { out += a[i] === " " ? " " : `<span class="smudge">${esc(a[i])}</span>`; i++; }
  }
  return out;
}
// the server's line html is already escaped; parse it, keep it, and only re-mark the letters inside <mark>
function copyLine(html, q) {
  const box = document.createElement("div");
  box.innerHTML = html;
  const m = box.querySelector("mark");
  if (m) m.innerHTML = smudge(m.textContent, q);
  return box.innerHTML;
}
function noMark(html) {
  const box = document.createElement("div");
  box.innerHTML = html;
  box.querySelectorAll("mark").forEach(m => m.replaceWith(...m.childNodes));
  return box.innerHTML;
}

// ---------- 1. the copy ----------
let player = null;
function drawWave(s) {
  const cv = $("c1-wave");
  if (!cv?.clientWidth) return;
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const { duration, peaks } = s.wave, span = s.clip.span_s, now = player && player.currentTime > 0 ? player.currentTime : -1;
  if (span) { g.fillStyle = css("--stamp-tint"); g.fillRect(span[0] / duration * w, 0, (span[1] - span[0]) / duration * w, h); }
  const n = Math.floor(w / 4);
  for (let i = 0; i < n; i++) {
    const sec = (i / n) * duration, p = peaks[Math.floor((i / n) * peaks.length)], bh = Math.max(2, p * (h - 8));
    const inSpan = span && sec >= span[0] && sec <= span[1];
    g.fillStyle = now >= 0 && sec <= now ? css("--ink") : inSpan ? css("--stamp") : css("--graphite");
    g.fillRect(i * 4, (h - bh) / 2, 2, bh);
  }
}
function chapterCopy(s) {
  const hyp = s.tr.hyps[s.tr.hyp_rank - 1]?.html || s.clip.html;
  $("c1-said").textContent = s.q;
  $("c1-heard").innerHTML = copyLine(hyp, s.q);
  $("c1-cap").textContent = PUBLIC
    ? "An illustration the team wrote: the public copy of the site has no recordings or transcripts. The waveform is drawn."
    : `A real clip from the Egyptian development set, ${s.wave.duration.toFixed(1)} seconds. The violet stretch is where the phrase is said.`;
  $("c1-note").textContent = PUBLIC ? "" : `This phrase was picked because keyword search misses it. The Evidence page has the averages over every phrase.`;
  const btn = $("c1-play");
  if (btn) {
    btn.innerHTML = icon("play");
    btn.addEventListener("click", () => {
      if (!player) {
        player = new Audio(`/api/audio/${s.ix.name}/${encodeURIComponent(s.clip.clip_id)}`);
        const tick = () => { drawWave(s); if (!player.paused) requestAnimationFrame(tick); };
        player.addEventListener("play", () => { btn.innerHTML = icon("pause"); btn.setAttribute("aria-label", "Pause"); tick(); });
        player.addEventListener("pause", () => { btn.innerHTML = icon("play"); btn.setAttribute("aria-label", "Play the clip"); });
        player.addEventListener("loadedmetadata", () => { player.currentTime = Math.max(0, (s.clip.start_s ?? 0) - 0.3); player.play(); }, { once: true });
      } else if (player.paused) player.play(); else player.pause();
    });
  }
  drawWave(s);
  addEventListener("resize", () => drawWave(s));
  new MutationObserver(() => drawWave(s)).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}

// ---------- 2. five copies, fanned from under copy 1 ----------
function chapterCopies(s) {
  const { tr } = s, fan = $("fan");
  fan.innerHTML = tr.hyps.map((h, k) => {
    const hit = k + 1 === tr.hyp_rank, tag = hit ? "MasriSeek matched here" : k === 0 ? "Keyword search reads only this" : h.exact ? "Exact letters" : "";
    return `<li style="--k:${k}" class="${k === 0 ? "kw" : ""} ${hit ? "hit" : ""}"><span class="rk">Copy ${k + 1}</span>
      <div class="ln" lang="ar" dir="rtl">${hit ? h.html : noMark(h.html)}</div><span class="tag">${tag}</span></li>`;
  }).join("");
  const exact = tr.hyps.some(h => h.exact);
  $("c2-note").innerHTML = exact
    ? `One copy spells «<bdi lang="ar">${esc(s.q)}</bdi>» exactly, so keyword search can find this clip too.`
    : `None of the ${tr.n_hyps} copies spells «<bdi lang="ar">${esc(s.q)}</bdi>» letter for letter. Keyword search ${s.kw.first_correct ? `reaches a correct clip only at #${s.kw.first_correct}` : "finds no correct clip in its top 20"}; MasriSeek ${s.ms.first_correct ? `ranks one #${s.ms.first_correct}` : "misses it too"}.`;
  if (PUBLIC) $("c2-note").insertAdjacentText("afterbegin", "In this illustration: ");
  if (!reduced()) fan.classList.add("stacked");
}
function fanOut() {
  const fan = $("fan");
  if (!fan.classList.contains("stacked")) return;
  const lis = [...fan.children];
  const from = lis.map(li => getComputedStyle(li).transform);
  fan.classList.remove("stacked");
  lis.forEach((li, k) => k && spring(li, { transform: "none" }, { from: { transform: from[k] }, delay: 30 + k * 40 }));
}

// ---------- 3. moved dots ----------
function chapterDots(s) {
  const { tr } = s;
  $("c3-matched").innerHTML = `<span class="cs-k">Copy ${tr.hyp_rank}, the one that matched</span><div class="ln" lang="ar" dir="rtl">${tr.hyps[tr.hyp_rank - 1]?.html || s.clip.html}</div>`;
  $("c3-morphs").innerHTML = tr.edits.length ? tr.edits.slice(0, 8).map(morph).join("") : "";
  $("c3-note").textContent = tr.edits.length
    ? `${tr.edits.length === 1 ? "One swap" : `${tr.edits.length} swaps`} turn what you typed into what Whisper wrote. Each costs what the engine learned it should.`
    : "This copy spells the phrase exactly; no swaps were needed.";
}

// ---------- 4. the check ----------
function chapterCheck(s) {
  const { clip, tr, tau, floor } = s;
  if (clip.prob === null || clip.prob === undefined) { $("c4-score").innerHTML = `<p class="empty">This search ran without the check.</p>`; return; }
  const d = tr.delta;
  $("c4-score").innerHTML = `<div class="score-big"><b class="num" id="c4-num">${f3(clip.prob)}</b><span>calibrated score for this clip</span></div>
    <div><div class="bar" role="img" aria-label="Score ${f3(clip.prob)} on a scale from 0 to 1; the stamp starts at ${tau}, under ${floor} the phrase is called absent">
      <div class="bar-track"><span class="bar-floor" style="width:${floor * 100}%"></span><span class="bar-fill" style="width:${clip.prob * 100}%"></span></div>
      <span class="bar-tick" style="left:calc(${tau * 100}% - 1px)"></span></div>
    <div class="bar-labels"><span style="left:${floor * 100}%"><b>τabs ${floor}</b>not there</span>
      <span style="left:${tau * 100}%"><b>τ ${tau}</b>stamped</span><span style="left:100%"><b>1</b></span></div></div>
    ${d !== null && d !== undefined ? `<div class="listen-line"><b>${d >= 0 ? "Whisper finds your words more likely than its own copy." : "Whisper still prefers its own copy here."}</b>
      <span class="meta"><span class="num">${d >= 0 ? "+" : ""}${d.toFixed(2)}</span> per token, one of the four signals in the score.</span></div>` : ""}`;
  const where = PUBLIC ? "The score here is made up, to show the scale." : clip.prob >= tau ? "This clip clears the bar, so it gets the stamp."
    : clip.prob >= floor ? `This clip lands just under the bar, so it gets the dotted ring: check it. It is still ranked #${clip.rank}.` : "This clip is under the floor.";
  $("c4-note").textContent = `In calibration, answers scoring ${tau} or more were right at least 90% of the time; that is where the stamp starts. ${where}`;
}
function fill() {
  const f = document.querySelector("#c4-score .bar-fill");
  if (f) spring(f, { transform: "scaleX(1)" }, { duration: 700 });
}

// ---------- 5. three verdicts ----------
function chapterVerdicts(s) {
  const b = s.det && !s.det.missing ? s.det.S2?.badge : null;
  $("c5-verdicts").innerHTML = `
    <li class="certified">${stamp("certified", { tau: s.tau })}<b>Certified</b><span class="rule">Score <span class="num">${s.tau}</span> or more.
      ${b ? `On Egyptian development clips, <span class="num">${b.correct}</span> of <span class="num">${b.n}</span> stamped answers were right.` : "Right at least 90% of the time in calibration."}</span></li>
    <li>${stamp("check")}<b>Check it</b><span class="rule">Between <span class="num">${s.floor}</span> and <span class="num">${s.tau}</span>. Listen before you rely on it.</span></li>
    <li>${stamp("absent")}<b>Not in these recordings</b><span class="rule">Best match under <span class="num">${s.floor}</span>. MasriSeek says so instead of guessing.</span></li>`;
}
function pressAll() { document.querySelectorAll("#c5-verdicts .stamp-svg").forEach((svg, k) => setTimeout(() => press(svg), k * 140)); }

// ---------- 6. the sealed envelope ----------
function chapterSealed(s) {
  const eg = s.res.eg_test, mg = s.res.mgb3_test;
  if (!eg?.primary) { $("c6-envelope").innerHTML = `<p class="empty">The held-out results are not in this copy yet.</p>`; return; }
  const p = eg.primary, egd = s.dia?.dialects?.find(d => d.code === "eg");
  $("c6-envelope").innerHTML = `<svg class="flap" viewBox="0 0 100 72" preserveAspectRatio="none" aria-hidden="true"><path d="M0 0H100L50 64Z"/></svg>
    <span class="wax">${sealMark("").replace('<span class="seal-mark">', "").replace("</span>", "")}</span>
    <div class="env-head"><span>Rules frozen at tag <code>spec-v1</code>, <span class="num">4 Dec 2026</span></span>${sealMark("Opened once")}</div>
    <ul class="env-sets">
      <li><span>Egyptian test clips (Casablanca)</span><span>${egd ? `${egd.clips.test} clips, ` : ""}${eg.n} phrases</span></li>
      ${mg ? `<li><span>Egyptian broadcast (MGB-3 test)</span><span>${mg.n} phrases</span></li>` : ""}
    </ul>
    <div class="env-result"><div class="big"><b>${f3(eg.mrr.S2)}</b><span>MRR@10 on the Egyptian test set, against <span class="num">${f3(eg.mrr["B2-5b"])}</span> for keyword search over the same five copies</span></div>
      <p>A gain of <span class="num">+${f3(p.mean_diff)}</span> (95% interval <span class="num">${f3(p.ci_low)}</span> to <span class="num">${f3(p.ci_high)}</span>), p = <span class="num">${f3(p.p_value)}</span> over ${p.n_queries} phrases. Small, and real.</p></div>
    ${s.res.mgb3u_test?.primary ? (() => {
      const u = s.res.mgb3u_test, q = u.primary;
      return `<p class="env-next">A second envelope, sealed at tag <code>spec-v2</code> on <span class="num">9 Dec 2026</span>, held the official MGB-3 test, Moroccan and six more dialects.
        On the official MGB-3, MasriSeek scored <span class="num">${f3(u.mrr.S2)}</span> against <span class="num">${f3(u.mrr["B2-5b"])}</span>: a gain of <span class="num">+${f3(q.mean_diff)}</span>, p = <span class="num">${f3(q.p_value)}</span>.
        Too small to count, so the second envelope did not confirm the first. Its other findings are on the Evidence page.</p>`;
    })() : `<p class="env-next">The six-dialect test is sealed the same way, at tag <code>spec-v2</code>.</p>`}`;
}

// ---------- 7. questions by ear ----------
function contourPath(t, hz, dur) {
  const v = hz.filter(Boolean);
  const lo = Math.min(...v), sp = Math.max(Math.max(...v) - lo, 1);
  const runs = [];
  let run = [];
  t.forEach((x, i) => { if (hz[i]) run.push([x, hz[i]]); else { if (run.length >= 4) runs.push(run); run = []; } });
  if (run.length >= 4) runs.push(run);
  const X = x => (x / dur * 1000).toFixed(1), Y = h => (92 - (h - lo) / sp * 84).toFixed(1);
  const path = pts => pts.map(([x, h], i) => `${i ? "L" : "M"}${X(x)} ${Y(h)}`).join("");
  const last = runs.at(-1), t1 = last.at(-1)[0];
  const tail = runs.map(r => r.filter(([x]) => x >= t1 - 0.5)).filter(r => r.length > 1);
  return { all: runs.map(path).join(""), rise: tail.map(path).join(""), end: [last.at(-1)[0] / dur, (92 - (last.at(-1)[1] - lo) / sp * 84) / 100] };
}
function drawnContour() {         // public copy: a drawn statement-like fall, then the rise that makes it a question
  const t = [], hz = [];
  for (let i = 0; i <= 120; i++) {
    const x = i / 120 * 2.4; t.push(x);
    hz.push(x > 1.05 && x < 1.2 ? 0 : 190 - 30 * x + 8 * Math.sin(x * 11) + (x > 1.9 ? 260 * (x - 1.9) ** 2 : 0));
  }
  return { t, hz, dur: 2.4 };
}
function chapterQuestions(s) {
  const c = s.qclip, src = c ? { t: c.f0.t, hz: c.f0.hz, dur: c.duration } : drawnContour();
  if (src.hz.filter(Boolean).length >= 4) {
    const p = contourPath(src.t, src.hz, src.dur);
    $("c7-contour").innerHTML = `<span class="cs-k">${c ? "Pitch of a real question with no question word" : "A drawn pitch line, for illustration"}</span>
      <div style="position:relative"><svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true"><path class="f0" d="${p.all}"/><path class="f0 f0-rise" d="${p.rise}"/></svg>
      <span class="qmark" lang="ar" style="left:${Math.min(p.end[0] * 100, 97)}%;top:${p.end[1] * 100}%">؟</span></div>
      ${c ? `<div class="line-ar" lang="ar" dir="rtl">${esc(c.line)}</div>` : ""}`;
  }
  const t = s.qe && !s.qe.missing ? s.qe.threshold : null;
  if (t) {
    const pc = v => `${Math.round(v * 100)}%`;
    $("c7-catch").innerHTML = `<h3>Questions with no question word, found on Egyptian development clips</h3>
      <div class="catch-row"><span>Words only</span><span class="tr"><i style="--w:${pc(t.recall_unmarked_text_only)}"></i></span><b>${pc(t.recall_unmarked_text_only)}</b></div>
      <div class="catch-row ms"><span>Words and pitch</span><span class="tr"><i style="--w:${pc(t.recall_unmarked)}"></i></span><b>${pc(t.recall_unmarked)}</b></div>
      <p>Pitch finds questions the words can't, at a cost: ${pc(t.false_positive_rate)} of statements are flagged by mistake.</p>`;
  } else $("c7-catch").remove();
  $("c7-note").textContent = c ? "The violet stretch is the last half second, where an Egyptian question usually rises." : "";
}
function drawLine() {
  const p = document.querySelector("#c7-contour .f0:not(.f0-rise)"), r = document.querySelector("#c7-contour .f0-rise"), q = document.querySelector("#c7-contour .qmark");
  if (!p || reduced()) return;
  for (const [el, delay] of [[p, 0], [r, 520]]) {
    const len = el.getTotalLength();
    el.style.strokeDasharray = `${len} ${len}`;
    el.animate([{ strokeDashoffset: len }, { strokeDashoffset: 0 }], { duration: delay ? 300 : 600, delay, easing: SPRING, fill: "backwards" });
  }
  q?.animate([{ opacity: 0, transform: "translate(-30%, -40%) scale(0.85)" }, { opacity: 1 }], { duration: DUR.ui, delay: 760, easing: SPRING, fill: "backwards" });
}

// ---------- each chapter's demonstration plays once, when it is well in view ----------
function onView(id, fn) {
  const el = $(id);
  if (!el) return;
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); } }, { threshold: 0.4 });
  io.observe(el.querySelector(".stage") || el);
}

async function init() {
  letter();
  const s = await load();
  chapterCopy(s); chapterCopies(s); chapterDots(s); chapterCheck(s); chapterVerdicts(s); chapterSealed(s); chapterQuestions(s);
  if (reduced()) { document.querySelectorAll(".bar-fill").forEach(f => f.style.transform = "scaleX(1)"); playMorphs($("c3-morphs")); return; }
  onView("copies", fanOut);
  onView("dots", () => playMorphs($("c3-morphs"), 120));
  onView("check", fill);
  onView("verdicts", pressAll);
  onView("questions", drawLine);
}

init().catch(err => {
  console.error(err);
  document.querySelector(".chapters").insertAdjacentHTML("afterbegin", `<p class="wrap empty">The story needs its data: ${esc(err.message)}. Start demo/site.py and reload.</p>`);
});
