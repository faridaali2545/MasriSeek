// Search (Operate): one phrase, keyword search and MasriSeek on the same recordings.
// Rows are text with a verdict mark; one player dock at the bottom holds the waveform, the found span, the pitch
// line and the karaoke words. The why drawer enters from the end side. P turns the page into the stage.
import { api, esc, header, isTyping } from "./nav.js";
import { icon } from "./icons.js";
import { morph, playMorphs } from "./morph.js";
import { stamp, verdict, press } from "./stamp.js";
import { DUR, SPRING, reduced, spring } from "./motion.js";

header();
const $ = id => document.getElementById(id);
const player = new Audio();
const hits = new Map();            // row element -> {side, index, r}
const clipCache = new Map();       // "index/cid" -> {peaks, duration, f0}
let config = null, tau = 0.748, floor = 0.111, query = "", lastOut = null;
let sel = null, loaded = null, dock = null;   // selected row, row in the dock, dock clip data

function css(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
const sideName = { b2: "Keyword search", masriseek: "MasriSeek" };

// ---------- rows ----------
function meter(r) {
  if (r.prob === null || r.prob === undefined) return "";
  return `<span class="meter" title="Calibrated probability that the clip contains the phrase, against the bar"><span class="meter-track" aria-hidden="true">
    <i style="width:${(r.prob * 100).toFixed(1)}%"></i><b style="left:${(tau * 100).toFixed(1)}%"></b></span>
    <span><span class="num">${r.prob.toFixed(2)}</span> against τ <span class="num">${tau}</span></span></span>`;
}

function hitRow(side, r) {
  const ms = side === "masriseek";
  const cls = ["hit", r.relevant ? "relevant" : "", ms && r.check ? "certified" : ""].filter(Boolean).join(" ");
  const span = r.span_s ? `<span class="num">${r.span_s[0].toFixed(2)}–${r.span_s[1].toFixed(2)} s</span>` : "";
  const truth = r.relevant ? `<span class="truth">${icon("check")}Contains the phrase</span>` : "";
  const q = r.question ? `<span class="qmark">${icon("question")}Said as a question</span>` : "";
  return `<article class="${cls}" role="listitem" tabindex="-1" data-cid="${esc(r.clip_id)}">
    <span class="rank num">${r.rank}</span>
    <div class="hit-text" lang="ar" dir="rtl">${r.html}</div>
    <div class="hit-side">${ms ? verdict(r, tau) : ""}<div class="hit-actions">
      <button class="play" type="button" aria-label="Play from the match">${icon("play")}</button>
      ${ms ? `<button class="why-btn" type="button" aria-label="Why this result">${icon("why")}Why</button>` : ""}</div></div>
    <p class="hit-meta">${span}${ms ? meter(r) : ""}${truth}${q}</p>
  </article>`;
}

// ---------- outcome: what happened, in words, then the race on labelled phrases ----------
function raceRow(cls, name, rank) {
  return `<div class="race-row ${cls}"><span>${name}</span><div class="race-line">
    ${[20, 10, 5, 1].map(t => `<span class="race-tick num" style="left:${racePos(t)}%">${t}</span>`).join("")}
    <span class="race-dot" data-to="${racePos(rank)}"></span></div>
    <span class="race-rank">${rank ? `<span class="num">#${rank}</span>` : "Not in top 20"}</span></div>`;
}
function racePos(rank) { return rank ? 96 - ((rank - 1) / 19) * 84 : 4; }

function runRace(root = document) {
  root.querySelectorAll(".race-dot").forEach(d => {
    const w = d.parentElement.clientWidth, x0 = (racePos(null) / 100) * w, x = (Number(d.dataset.to) / 100) * w;
    spring(d, { transform: `translateX(${x}px)` }, { from: { transform: `translateX(${x0}px)` }, duration: DUR.ui * 1.6, delay: d.closest(".ms") ? 120 : 0 });
  });
}

function outcome(out) {
  const ms = out.sides.masriseek, kw = out.sides.b2, top = ms.results[0];
  let say;
  if (ms.abstain) say = "";
  else if (!ms.results.length) say = "No match in these recordings. Try the spelling you'd text a friend.";
  else if (top?.check) say = "MasriSeek certified its top match: its score cleared the bar.";
  else if (top && top.prob !== null && top.prob !== undefined) say = "Not sure. MasriSeek's top match is under the bar, so listen to check.";
  else say = "This search ran on the letter match only, so there is no certificate.";
  if (out.labelled) say += ` This phrase is labelled: ${out.n_relevant} recording${out.n_relevant === 1 ? "" : "s"} here contain${out.n_relevant === 1 ? "s" : ""} it.`;
  const notes = (ms.abstain ? out.notes.filter(n => !n.startsWith("MasriSeek:")) : out.notes).map(n => `<p class="notice">${esc(n)}</p>`).join("");
  const absent = ms.abstain ? `<div class="absent-card">${stamp("absent")}<div><strong>MasriSeek is confident this phrase isn't in these recordings.</strong>
    <span class="meta">Its best match scores <span class="num">${ms.top_p.toFixed(2)}</span>, under the floor of τ<sub>abs</sub> <span class="num">${floor}</span>, so it says so instead of guessing.</span></div></div>` : "";
  const race = out.labelled ? `<div class="race" aria-label="Where each system ranks the first recording that contains the phrase">
    ${raceRow("kw", "Keyword search", kw.first_correct)}${raceRow("ms", "MasriSeek", ms.first_correct)}</div>` : "";
  $("outcome").innerHTML = `${absent}${say ? `<p class="say">${esc(say)}<span class="meta">Keyword search <span class="num">${out.ms.b2}</span> ms, MasriSeek <span class="num">${out.ms.masriseek}</span> ms. ${out.verified ? "Checked against the audio." : "Text match only."}</span></p>` : ""}${notes}${race}`;
}

// ---------- search ----------
function skeleton() {
  $("lanes").hidden = false;
  for (const side of ["b2", "masriseek"]) {
    const lane = $(`lane-${side}`);
    lane.querySelector(".hits").innerHTML = Array(4).fill('<div class="skel-hit"></div>').join("");
    lane.querySelector(".lane-count").textContent = "";
  }
}

async function run(e) {
  e?.preventDefault();
  const q = $("q").value.trim(), index = $("index").value;
  if (!q) { $("outcome").innerHTML = `<p class="say">Type a phrase, or pick one of the examples.</p>`; $("q").focus(); return; }
  query = q;
  history.replaceState(null, "", `?q=${encodeURIComponent(q)}&index=${index}`);
  player.pause(); closeWhy(); hits.clear(); sel = null;
  $("form").classList.add("busy");
  $("outcome").innerHTML = `<p class="say">Reading Whisper's guesses…</p>`;
  skeleton();
  let out;
  try { out = await api("/api/search", { query: q, index, only_questions: $("only-q").checked }); }
  catch (err) {
    $("form").classList.remove("busy"); $("lanes").hidden = true;
    $("outcome").innerHTML = `<p class="say">${err instanceof TypeError
      ? "The search server isn't running. Start it with <code>python demo/site.py --offline</code>, then search again."
      : `The search did not run: ${esc(err.message)}`}</p>`;
    return;
  }
  lastOut = out;
  $("form").classList.remove("busy");
  outcome(out);
  for (const side of ["b2", "masriseek"]) {
    const s = out.sides[side], lane = $(`lane-${side}`), list = lane.querySelector(".hits");
    lane.classList.toggle("dim", !!s.abstain);
    lane.querySelector(".lane-count").textContent = s.results.length ? `${s.results.length} match${s.results.length === 1 ? "" : "es"}` : "";
    list.innerHTML = s.results.length ? s.results.map(r => hitRow(side, r)).join("")
      : `<p class="lane-empty">No match in these recordings.</p>`;
    [...list.querySelectorAll(".hit")].forEach((el, k) => hits.set(el, { side, index, r: s.results[k] }));
  }
  // arrival: the sheet crossfades in, then the top verdict lands
  spring($("lanes"), { opacity: 1 }, { from: { opacity: 0 }, duration: 200 });
  runRace();
  const first = $("lane-masriseek").querySelector(".hit");
  if (first) {
    select(first, false);
    load(first);
    if (first.classList.contains("certified")) {
      first.classList.add("just");
      setTimeout(() => press(first.querySelector(".stamp-svg")), 240);
    }
  }
}

// ---------- selection and keys ----------
function select(el, scroll = true) {
  if (!el) return;
  sel?.classList.remove("sel");
  sel = el; el.classList.add("sel");
  el.focus({ preventScroll: true });
  if (scroll) el.scrollIntoView({ block: "nearest", behavior: reduced() ? "auto" : "smooth" });
}

function move(d) {
  const lane = sel?.closest(".lane") || $("lane-masriseek");
  const rows = [...lane.querySelectorAll(".hit")];
  if (!rows.length) return;
  const i = sel ? rows.indexOf(sel) : -1;
  select(rows[Math.max(0, Math.min(rows.length - 1, i + d))]);
}

function switchLane() {
  const other = sel?.closest(".lane")?.id === "lane-masriseek" ? $("lane-b2") : $("lane-masriseek");
  const k = sel ? [...sel.parentElement.children].indexOf(sel) : 0;
  const rows = other.querySelectorAll(".hit");
  if (rows.length) select(rows[Math.min(k, rows.length - 1)]);
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape") { if (!$("why").hidden) { e.preventDefault(); closeWhy(); } return; }
  if (isTyping(e) || e.metaKey || e.ctrlKey || e.altKey || presenting) return;
  if (e.key === "/") { e.preventDefault(); $("q").focus(); $("q").select(); }
  else if (e.key === "j" || e.key === "J" || e.key === "ArrowDown") { if (hits.size) { e.preventDefault(); move(1); } }
  else if (e.key === "k" || e.key === "K" || e.key === "ArrowUp") { if (hits.size) { e.preventDefault(); move(-1); } }
  else if (e.key === "ArrowLeft" || e.key === "ArrowRight") { if (hits.size) { e.preventDefault(); switchLane(); } }
  else if (e.key === " " && sel) { e.preventDefault(); play(sel); }
  else if (e.key === "Enter" && sel && hits.get(sel)?.side === "masriseek") { e.preventDefault(); openWhy(sel); }
  else if (/^[1-5]$/.test(e.key)) { const el = $("lane-masriseek").querySelectorAll(".hit")[Number(e.key) - 1]; if (el) { select(el); play(el); } }
  else if (e.key === "?") { e.preventDefault(); $("keys").scrollIntoView({ block: "center" }); }
});

document.addEventListener("click", e => {
  const el = e.target.closest(".hit");
  if (!el || !hits.has(el)) return;
  if (e.target.closest(".play")) { select(el, false); play(el); }
  else if (e.target.closest(".why-btn")) { select(el, false); openWhy(el); }
  else { select(el, false); load(el); }
});

// ---------- the dock: one player for the page ----------
async function clip(index, cid, withF0) {
  const key = `${index}/${cid}`;
  let c = clipCache.get(key);
  if (!c) {
    const w = await api(`/api/peaks/${index}/${encodeURIComponent(cid)}?n=400`);
    const top = Math.max(...w.peaks, 1e-6);
    c = { peaks: w.peaks.map(p => p / top), duration: w.duration, f0: null };
    clipCache.set(key, c);
  }
  if (withF0 && !c.f0) { try { c.f0 = await api(`/api/f0/${index}/${encodeURIComponent(cid)}`); } catch { c.f0 = { t: [], hz: [] }; } }
  return c;
}

function reserveKaraoke() {      // each found word gets the width it will have at HEXP 60, so no line reflows
  $("karaoke").querySelectorAll("mark").forEach(m => {
    m.style.minWidth = ""; m.style.transition = "none"; m.classList.add("live");
    const w = m.getBoundingClientRect().width;
    m.classList.remove("live"); m.style.minWidth = `${Math.ceil(w)}px`;
    void m.offsetWidth; m.style.transition = "";
  });
}

async function load(el) {
  const h = hits.get(el);
  if (!h) return;
  if (loaded === el && dock) return;
  if (loaded && loaded !== el) { player.pause(); loaded.classList.remove("playing"); }
  loaded = el;
  const r = h.r;
  $("dock").hidden = false;
  $("karaoke").innerHTML = r.html;
  $("dock-what").textContent = `${sideName[h.side]}, result ${r.rank}${r.span_s ? `, match at ${r.span_s[0].toFixed(1)} s` : ""}`;
  $("dock-play").innerHTML = icon("play");
  $("dock-play").setAttribute("aria-label", "Play from the match");
  document.fonts.ready.then(reserveKaraoke);
  const c = await clip(h.index, r.clip_id, h.side === "masriseek");
  if (loaded !== el) return;
  dock = { ...c, span: r.span_s, start: r.start_s ?? 0, question: r.question, index: h.index, cid: r.clip_id, rise: null };
  drawF0();
  drawWave();
  $("dock-time").textContent = `${(dock.start).toFixed(1)} of ${dock.duration.toFixed(1)} s`;
}

async function play(el, at) {
  if (loaded !== el || !dock) await load(el);
  if (!dock) return;
  if (!player.paused && at === undefined) { player.pause(); return; }
  const src = `/api/audio/${dock.index}/${encodeURIComponent(dock.cid)}`;
  const start = at ?? (player.src.endsWith(src) && player.currentTime > 0 && player.currentTime < dock.duration - 0.2 ? player.currentTime : dock.start);
  const go = () => { player.currentTime = start; player.play().catch(() => {}); };
  if (!player.src.endsWith(src)) { player.src = src; player.addEventListener("loadedmetadata", go, { once: true }); }
  else go();
}

function drawWave() {
  const cv = $("dock-wave").querySelector("canvas");
  if (!dock || !cv.clientWidth) return;
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const now = player.paused && player.currentTime === 0 ? -1 : player.currentTime;
  if (dock.span) {                          // the found span sits on stamp-tint
    g.fillStyle = css("--stamp-tint");
    g.fillRect((dock.span[0] / dock.duration) * w, 0, ((dock.span[1] - dock.span[0]) / dock.duration) * w, h);
  }
  const step = 3, n = Math.floor(w / step), ink = css("--ink"), quiet = css("--graphite"), st = css("--stamp");
  for (let i = 0; i < n; i++) {
    const sec = (i / n) * dock.duration, p = dock.peaks[Math.floor((i / n) * dock.peaks.length)] || 0, bh = Math.max(2, p * h * 0.86);
    const inSpan = dock.span && sec >= dock.span[0] && sec <= dock.span[1];
    g.fillStyle = inSpan ? st : now >= 0 && sec <= now ? ink : quiet;
    g.globalAlpha = inSpan || (now >= 0 && sec <= now) ? 1 : 0.55;
    g.fillRect(i * step, (h - bh) / 2, 2, bh);
  }
  g.globalAlpha = 1;
  if (now >= 0) { g.fillStyle = ink; g.fillRect(Math.min((now / dock.duration) * w, w - 2), 0, 2, h); }
}

// the pitch line: voiced runs of 4+ frames, smoothed over 3; the last 500 ms is where the question detector reads the slope
function drawF0() {
  const svg = $("dock-wave").querySelector("svg"), mark = $("dock-wave").querySelector(".rise");
  svg.innerHTML = ""; mark.hidden = true; mark.classList.remove("show");
  const f0 = dock?.f0;
  if (!f0 || !f0.hz?.length) return;
  const vals = f0.hz.filter(Boolean);
  if (vals.length < 3) return;
  const lo = Math.min(...vals), sp = Math.max(Math.max(...vals) - lo, 1), runs = [];
  let run = [];
  f0.t.forEach((t, i) => { if (f0.hz[i]) run.push([t, f0.hz[i]]); else { if (run.length >= 4) runs.push(run); run = []; } });
  if (run.length >= 4) runs.push(run);
  if (!runs.length) return;
  const pts = runs.map(r => r.map(([t], i) => { const w = r.slice(Math.max(0, i - 1), i + 2); return [t, (t / dock.duration) * 1000, 90 - ((w.reduce((a, b) => a + b[1], 0) / w.length - lo) / sp) * 80]; }));
  const path = ps => ps.map(([, x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
  const t1 = pts.at(-1).at(-1)[0], t0 = t1 - 0.5;
  const tail = pts.map(r => r.filter(([t]) => t >= t0)).filter(r => r.length > 1);
  const d = pts.map(path).join("");
  svg.innerHTML = `<defs><clipPath id="f0clip"><rect id="f0reveal" x="0" y="-10" width="0" height="120"/></clipPath></defs>
    <path class="f0-ghost" d="${d}" vector-effect="non-scaling-stroke"/>
    <path d="${d}" clip-path="url(#f0clip)" vector-effect="non-scaling-stroke"/>
    ${dock.question && tail.length ? `<path class="f0-rise" d="${tail.map(path).join("")}" clip-path="url(#f0clip)" vector-effect="non-scaling-stroke"/>` : ""}`;
  if (dock.question && tail.length) {
    dock.rise = { t0, t1 };
    mark.style.left = `${Math.min((t1 / dock.duration) * 100, 97)}%`;
    mark.hidden = false;
  }
}

function tick() {
  if (!dock || player.paused) return;
  const t = player.currentTime;
  drawWave();
  $("f0reveal")?.setAttribute("width", String(Math.min(1, t / dock.duration) * 1000));
  const live = dock.span && t >= dock.span[0] - 0.05 && t <= dock.span[1] + 0.1;
  $("karaoke").querySelectorAll("mark").forEach(m => m.classList.toggle("live", !!live));
  if (dock.rise) $("dock-wave").querySelector(".rise").classList.toggle("show", t >= dock.rise.t0);
  $("dock-time").textContent = `${t.toFixed(1)} of ${dock.duration.toFixed(1)} s`;
  requestAnimationFrame(tick);
}

player.addEventListener("play", () => {
  loaded?.classList.add("playing");
  $("dock-play").innerHTML = icon("pause"); $("dock-play").setAttribute("aria-label", "Pause");
  requestAnimationFrame(tick);
});
player.addEventListener("pause", () => {
  loaded?.classList.remove("playing");
  $("dock-play").innerHTML = icon("play"); $("dock-play").setAttribute("aria-label", "Play from the match");
  $("karaoke").querySelectorAll("mark").forEach(m => m.classList.remove("live"));
  drawWave();
});
player.addEventListener("ended", () => $("f0reveal")?.setAttribute("width", "1000"));

// ---------- why drawer: which copy matched, which swaps, the second listen, the score against the bar ----------
let whyFor = null, whyReturn = null;
const narrow = () => matchMedia("(max-width: 860px)").matches;
// the one bouncing motion: damping 0.8, response 0.3 s (settles in 405 ms), only after a flick carried momentum
const SHEET = "linear(0, 0.105, 0.316, 0.532, 0.712, 0.842, 0.927, 0.977, 1.002, 1.013, 1.015, 1.013, 1.01, 1.007, 1.004, 1.002, 1)";
const hiddenAt = () => narrow() ? "translateY(100%)" : "translateX(100%)";

async function openWhy(el) {
  const h = hits.get(el);
  if (!h) return;
  whyFor = el; whyReturn = document.activeElement;
  const why = $("why");
  if (why.hidden) {
    why.hidden = false;
    spring(why, { transform: "none" }, { from: { transform: hiddenAt() } });
  }
  $("why-body").innerHTML = `<div class="skel" style="height:140px"></div>`;
  $("why-close").focus();
  let t;
  try { t = await api(`/api/trace/${h.index}/${encodeURIComponent(h.r.clip_id)}?q=${encodeURIComponent(query)}`); }
  catch (err) { $("why-body").innerHTML = `<p class="empty">Could not load the explanation: ${esc(err.message)}</p>`; return; }
  if (whyFor !== el) return;
  const r = h.r, n = t.n_hyps;
  const copies = t.hyps.slice(0, 5).map((hy, k) => `<div class="copy${k + 1 === t.hyp_rank ? " hit-copy" : ""}" style="top:${k * 12}px;z-index:${k + 1 === t.hyp_rank ? 6 : 5 - k}" lang="ar">${hy.html}<small>copy ${k + 1}</small></div>`).join("");
  const swaps = t.edits.length ? `<div class="morphs">${t.edits.slice(0, 10).map(morph).join("")}</div>`
    : `<p>Whisper wrote the phrase letter for letter in this copy, so no swaps were needed.</p>`;
  let listen = `<p>This search was not checked against the audio, so the letter match alone ranks it.</p>`;
  if (t.delta !== null && t.delta !== undefined) {
    const v = Math.max(-1, Math.min(1, t.delta / 3));
    listen = `<p>${t.delta >= 0 ? "Asked to listen again, Whisper finds your words more likely than what it first wrote."
      : "Asked to listen again, Whisper still prefers what it first wrote; the letter match carries this result."}</p>
      <div class="listen-bar"><i style="${v >= 0 ? "left:50%" : `left:${50 + v * 50}%`};width:${Math.abs(v) * 50}%;background:${v >= 0 ? "var(--stamp)" : "var(--graphite)"};transform-origin:${v >= 0 ? "left" : "right"}"></i></div>
      <div class="listen-scale"><span>Prefers its first guess</span><span class="num">${t.delta >= 0 ? "+" : ""}${t.delta.toFixed(2)} per token</span><span>Prefers your words</span></div>`;
  }
  const score = r.prob === null || r.prob === undefined ? `<p>No calibrated score for this search.</p>`
    : `<div class="why-verdict">${verdict(r, tau)}</div><p class="meta">${meter(r)}</p>`;
  $("why-body").innerHTML = `
    <section class="why-step"><h3>${icon("layers")}Found in copy ${t.hyp_rank} of ${n}</h3>
      <p>Whisper writes ${n} guesses for every clip. Keyword search reads the exact letters; MasriSeek reads all ${n} through the swaps it learned.</p>
      <div class="copies">${copies}</div></section>
    <section class="why-step"><h3>${icon("tiles")}Letters Whisper swapped</h3><p>Read from the error model's edit list for this match.</p>${swaps}</section>
    <section class="why-step"><h3>${icon("ear")}It asked Whisper to listen again</h3>${listen}</section>
    <section class="why-step"><h3>${icon("verified")}The score against the bar</h3>${score}
      <p><button class="btn secondary" type="button" id="why-listen">${icon("play")}Listen from the match</button></p></section>`;
  $("why-listen").addEventListener("click", () => play(el, h.r.start_s ?? 0));
  playMorphs($("why-body"), 200);
  const bar = $("why-body").querySelector(".listen-bar i");
  if (bar) spring(bar, { transform: "scaleX(1)" }, { from: { transform: "scaleX(0)" }, delay: 120 });
  press($("why-body").querySelector(".why-verdict .stamp-svg.certified"));
}

function closeWhy() {
  const why = $("why");
  if (why.hidden) return;
  whyFor = null;
  const a = spring(why, { transform: hiddenAt() });
  const done = () => { why.hidden = true; why.getAnimations().forEach(x => x.cancel()); why.style.transform = ""; };
  if (a) a.finished.then(() => { if (!whyFor) done(); }).catch(() => {}); else done();
  if (whyReturn && document.contains(whyReturn)) whyReturn.focus({ preventScroll: true });
}

// phones: the drawer is a sheet that follows the finger; on release it projects the flick and snaps
(function sheetGesture() {
  const why = $("why"), head = why.querySelector(".why-head");
  let y0 = 0, dy = 0, hist = [], dragging = false;
  head.addEventListener("pointerdown", e => {
    if (!narrow() || e.target.closest("button")) return;
    dragging = true; y0 = e.clientY; dy = 0; hist = [[e.timeStamp, 0]];
    head.setPointerCapture(e.pointerId);
    why.getAnimations().forEach(a => { try { a.commitStyles(); } catch {} a.cancel(); });
  });
  head.addEventListener("pointermove", e => {
    if (!dragging) return;
    dy = e.clientY - y0;
    const shown = dy < 0 ? -Math.sqrt(-dy) * 3 : dy;            // rubber-band upward, 1:1 downward
    why.style.transform = `translateY(${shown}px)`;
    hist.push([e.timeStamp, dy]); if (hist.length > 5) hist.shift();
  });
  const end = () => {
    if (!dragging) return;
    dragging = false;
    const [t0, d0] = hist[0], [t1, d1] = hist.at(-1), v = t1 > t0 ? ((d1 - d0) / (t1 - t0)) * 1000 : 0;  // px/s
    const projected = dy + (v / 1000) * 0.998 / (1 - 0.998);
    if (projected > why.offsetHeight * 0.4) closeWhy();
    else why.animate([{ transform: why.style.transform }, { transform: "none" }],
      { duration: 405, easing: SHEET, fill: "none" })
      .finished.then(() => { why.style.transform = ""; }).catch(() => {});
  };
  head.addEventListener("pointerup", end);
  head.addEventListener("pointercancel", end);
})();

// ---------- examples, start ----------
function examples() {
  const ix = config.indexes.find(i => i.name === $("index").value) || config.indexes[0];
  const stubs = xs => `<div class="stubs">${xs.map(x => `<button type="button" class="stub" lang="ar" dir="rtl">${esc(x)}</button>`).join("")}</div>`;
  const misses = (ix?.showcase || []).slice(0, 5).map(s => s.text);
  $("examples").innerHTML = (misses.length ? `<p class="meta">Phrases keyword search misses here</p>${stubs(misses)}` : "")
    + (config.examples.length ? `<p class="meta" style="margin-top:var(--s-4)">More to try</p>${stubs(config.examples.slice(0, 5))}` : "");
}

async function init() {
  $("go").innerHTML = `${icon("search")}Search`;
  $("dock-play").innerHTML = icon("play");
  $("why-close").innerHTML = icon("close");
  $("why-close").addEventListener("click", closeWhy);
  $("dock-play").addEventListener("click", () => loaded && play(loaded));
  $("dock-wave").addEventListener("click", e => {
    if (!loaded || !dock) return;
    const b = e.currentTarget.getBoundingClientRect();
    play(loaded, ((e.clientX - b.left) / b.width) * dock.duration);
  });
  $("keys").innerHTML = `<span><kbd>/</kbd> type</span><span><kbd>J</kbd> <kbd>K</kbd> move</span><span><kbd>←</kbd> <kbd>→</kbd> switch lane</span>
    <span><kbd>Space</kbd> play</span><span><kbd>Enter</kbd> explain</span><span><kbd>Esc</kbd> close</span><span><kbd>P</kbd> presenter mode</span><span><kbd>T</kbd> theme</span><span><kbd>Ctrl K</kbd> jump to</span>`;
  addEventListener("resize", drawWave);
  new MutationObserver(drawWave).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  try { config = await api("/api/config"); }
  catch { $("outcome").innerHTML = `<p class="say">The search server isn't running. Start it with <code>python demo/site.py --offline</code>, then reload.</p>`; return; }
  tau = config.tau?.S2 ?? tau; floor = config.tau_abs?.S2 ?? floor;
  $("index").innerHTML = config.indexes.map(i => `<option value="${i.name}">${i.name === "eg_dev" ? "Casablanca Egypt dev" : i.name}, ${i.clips.toLocaleString()}</option>`).join("");
  const params = new URLSearchParams(location.search);
  if (params.get("index")) $("index").value = params.get("index");
  examples();
  $("examples").addEventListener("click", ev => { const s = ev.target.closest(".stub"); if (s) { $("q").value = s.textContent; run(); } });
  $("index").addEventListener("change", () => { examples(); if ($("q").value.trim()) run(); });
  $("form").addEventListener("submit", run);
  $("only-q").addEventListener("change", () => $("q").value.trim() && run());
  if (params.get("q")) { $("q").value = params.get("q"); await run(); }
  if (params.get("present")) present(true);
}

// ---------- presenter mode: the talk as keyboard scenes (works with a clicker: PageDown / PageUp) ----------
const wait = ms => new Promise(r => setTimeout(r, ms));
let scenes = [], scene = -1, presenting = false;

async function typeIn(text) {
  closeWhy();
  const q = $("q");
  q.value = ""; q.focus();
  for (const ch of text) { q.value += ch; await wait(70); }
  await wait(250);
  await run();
  q.blur();
}

function centre(el) { el?.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "center" }); }

// everything except the answer drops to 35% ink, after the scene settles
function spotlight(el) {
  document.querySelectorAll(".spot-dim").forEach(x => x.classList.remove("spot-dim"));
  if (!presenting || !el) return;
  setTimeout(() => {
    document.querySelectorAll(".hit, .race, .examples, .say, .lane-head").forEach(x => { if (x !== el && !x.contains(el) && !el.contains(x)) x.classList.add("spot-dim"); });
  }, DUR.ui);
}

function buildScenes() {
  const ix = config.indexes.find(i => i.name === $("index").value) || config.indexes[0];
  const show = ix.showcase?.[0]?.text, sc = ix.scenes || {};
  const first = () => $("lane-masriseek").querySelector(".hit");
  scenes = [
    show && { title: "A phrase Whisper mishears", run: async () => { $("only-q").checked = false; scrollTo({ top: 0 }); await typeIn(show); spotlight(null); } },
    show && { title: "Where each system finds the first correct recording", run: async () => { const r = document.querySelector(".race"); centre(r); await wait(400); runRace(); spotlight(r); } },
    show && { title: "MasriSeek plays the recording from the match", run: async () => { const f = first(); centre(f); spotlight(f); await wait(500); if (f) { select(f, false); play(f, hits.get(f).r.start_s ?? 0); } } },
    show && { title: "Why MasriSeek found it", run: async () => { player.pause(); spotlight(null); if (first()) openWhy(first()); } },
    sc.sealed && { title: "When MasriSeek is sure, it stamps it", run: async () => {
      player.pause(); closeWhy(); $("only-q").checked = false; scrollTo({ top: 0 }); await typeIn(sc.sealed);
      const c = $("lane-masriseek").querySelector(".hit.certified") || first(); centre(c); spotlight(c);
    } },
    sc.question && { title: "Said as a question: watch the pitch rise", run: async () => {
      player.pause(); $("only-q").checked = true; await typeIn(sc.question);
      const el = [...$("lane-masriseek").querySelectorAll(".hit")].find(x => hits.get(x)?.r.question);
      if (!el) return;
      select(el); centre(el); spotlight(el); await load(el); await wait(700);
      play(el, Math.max(0, (dock?.rise?.t0 ?? 1.5) - 1.5));
    } },
    sc.absent && { title: "A phrase that is not in the recordings", run: async () => {
      player.pause(); $("only-q").checked = false; scrollTo({ top: 0 }); await typeIn(sc.absent);
      const a = document.querySelector(".absent-card"); centre(a); spotlight(a);
      if (a) press(a.querySelector(".stamp-svg"));
    } },
  ].filter(Boolean);
}

function hud() {
  let el = $("hud");
  if (!el) {
    el = document.createElement("div");
    el.id = "hud"; el.className = "hud"; el.setAttribute("role", "region"); el.setAttribute("aria-label", "Presenter controls");
    el.innerHTML = `<span class="hud-n"></span><span class="hud-title" aria-live="polite"></span>
      <button type="button" data-d="-1" aria-label="Previous scene"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><path d="m15 6-6 6 6 6"/></svg></button>
      <button type="button" data-d="1" aria-label="Next scene"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><path d="m9 6 6 6-6 6"/></svg></button>
      <button type="button" data-x aria-label="Leave presenter mode">${icon("close")}</button>`;
    document.body.append(el);
    el.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.x !== undefined) present(false); else step(Number(b.dataset.d)); });
  }
  el.querySelector(".hud-n").textContent = scene < 0 ? "Ready" : `${scene + 1} of ${scenes.length}`;
  el.querySelector(".hud-title").textContent = scene < 0 ? "Press the right arrow to start" : scenes[scene].title;
  el.classList.toggle("open", presenting);
}

async function step(d) {
  const next = Math.max(0, Math.min(scenes.length - 1, scene + d));
  if (next === scene && scene >= 0) return;
  scene = next; hud();
  await scenes[scene].run();
}

function present(on) {
  presenting = on;
  document.body.classList.toggle("presenting", on);
  if (on && config) { buildScenes(); scene = -1; }
  if (!on) spotlight(null);
  hud();
}

document.addEventListener("keydown", e => {
  if (!presenting) {
    if ((e.key === "p" || e.key === "P") && !isTyping(e) && !e.ctrlKey && !e.metaKey && config) present(true);
    return;
  }
  if (["ArrowRight", "PageDown"].includes(e.key) || (e.key === "Enter" && !isTyping(e))) { e.preventDefault(); step(1); }
  else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); step(-1); }
  else if (e.key === "Escape" && $("why").hidden) present(false);
}, true);

init();
