// Search page: one query, keyword search and MasriSeek on the same recordings.
// Each MasriSeek result is an audio track: waveform with the matched span, the pitch line, a confidence ring.
import { api, esc, header } from "./nav.js";
import { icon } from "./icons.js";
import { morph } from "./morph.js";

header();
const $ = id => document.getElementById(id);
const player = new Audio();
const tracks = new Map();          // element -> {index, cid, peaks, duration, span, start, f0}
let config = null, current = null, lastQuery = "";

// ---------- colours from the active theme ----------
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
let C = {};
function readColours() { C = { wave: css("--wave"), played: css("--egypt"), span: css("--faience") }; }

// ---------- waveform ----------
function draw(el) {
  const t = tracks.get(el);
  const cv = el.querySelector("canvas");
  if (!t?.peaks || !cv) return;
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (!w) return;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const step = 3, n = Math.floor(w / step), now = el === current ? player.currentTime : -1;
  for (let i = 0; i < n; i++) {
    const sec = (i / n) * t.duration;
    const p = t.peaks[Math.floor((i / n) * t.peaks.length)] || 0;
    const bh = Math.max(2, p * h);
    const inSpan = t.span && sec >= t.span[0] && sec <= t.span[1];
    const played = now >= 0 && sec <= now;
    g.globalAlpha = inSpan ? (played || now < 0 ? 1 : 0.55) : 1;
    g.fillStyle = inSpan ? C.span : played ? C.played : C.wave;
    g.beginPath();
    g.roundRect(i * step, (h - bh) / 2, 2, bh, 1);
    g.fill();
  }
  if (now >= 0) {      // playhead
    g.globalAlpha = 1; g.fillStyle = C.span;
    g.fillRect(Math.min((now / t.duration) * w, w - 2), 0, 2, h);
  }
}

// ---------- pitch line (F0), revealed as the clip plays ----------
function f0Path(f0, duration) {
  // voiced runs of at least 4 frames, each smoothed with a 3-frame mean; short blips are pitch-tracker noise.
  // rise: the last 500 ms of voiced speech, where the question detector reads the pitch slope (st_slope_500)
  const vals = f0.hz.filter(v => v);
  if (vals.length < 3) return { d: "", rise: null };
  const lo = Math.min(...vals), hi = Math.max(...vals), span = Math.max(hi - lo, 1);
  const runs = [];
  let run = [];
  f0.t.forEach((t, i) => {
    if (f0.hz[i]) run.push([t, f0.hz[i]]);
    else { if (run.length >= 4) runs.push(run); run = []; }
  });
  if (run.length >= 4) runs.push(run);
  if (!runs.length) return { d: "", rise: null };
  const pts = runs.map(r => r.map(([t], i) => {
    const w = r.slice(Math.max(0, i - 1), i + 2), v = w.reduce((a, b) => a + b[1], 0) / w.length;
    return [t, (t / duration) * 1000, 90 - ((v - lo) / span) * 80];
  }));
  const path = ps => ps.map(([, x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
  const t1 = pts.at(-1).at(-1)[0], t0 = t1 - 0.5;
  const tail = pts.map(r => r.filter(([t]) => t >= t0)).filter(r => r.length > 1);
  return { d: pts.map(path).join(""), rise: tail.length ? { d: tail.map(path).join(""), t0, t1 } : null };
}

function drawF0(el) {
  const t = tracks.get(el), svg = el.querySelector(".wave svg");
  if (!t?.f0 || !svg) return;
  const { d, rise } = f0Path(t.f0, t.duration);
  const id = `clip-${Math.random().toString(36).slice(2)}`;
  svg.innerHTML = d ? `<defs><clipPath id="${id}"><rect class="reveal-rect" x="0" y="-10" width="0" height="120"/></clipPath></defs>
    <path d="${d}" style="opacity:.22" vector-effect="non-scaling-stroke"/>
    <path d="${d}" clip-path="url(#${id})" vector-effect="non-scaling-stroke"/>
    ${t.question && rise ? `<path class="rise-path" d="${rise.d}" clip-path="url(#${id})" vector-effect="non-scaling-stroke"/>` : ""}` : "";
  const mark = el.querySelector(".rise");
  if (t.question && rise && mark) {
    t.rise = rise;
    mark.style.left = `${Math.min((rise.t1 / t.duration) * 100, 97)}%`;
    mark.hidden = false;
  }
}

function revealF0(el, frac) {
  const r = el.querySelector(".reveal-rect");
  if (r) r.setAttribute("width", String(Math.max(0, Math.min(1, frac)) * 1000));
}

// ---------- one player for the page ----------
function tick() {
  if (!current || player.paused) return;
  const t = tracks.get(current);
  draw(current);
  revealF0(current, player.currentTime / t.duration);
  const live = t.span && player.currentTime >= t.span[0] - 0.05 && player.currentTime <= t.span[1] + 0.1;
  current.querySelectorAll("mark").forEach(m => m.classList.toggle("live", live));
  if (t.rise) current.querySelector(".rise")?.classList.toggle("show", player.currentTime >= t.rise.t0);
  requestAnimationFrame(tick);
}

function setPlaying(el, on) {
  el.classList.toggle("playing", on);
  const b = el.querySelector(".play");
  if (b) { b.innerHTML = icon(on ? "pause" : "play"); b.setAttribute("aria-label", on ? "Pause" : "Play from the match"); }
  if (!on) el.querySelectorAll("mark").forEach(m => m.classList.remove("live"));
}

function play(el, at) {
  const t = tracks.get(el);
  if (el === current && !player.paused && at === undefined) { player.pause(); return; }
  if (current && current !== el) { setPlaying(current, false); const old = current; current = null; draw(old); }
  const src = `/api/audio/${t.index}/${encodeURIComponent(t.cid)}`;
  const start = at ?? (el === current && player.currentTime < t.duration - 0.2 ? player.currentTime : t.start);
  current = el;
  const go = () => { player.currentTime = start; player.play(); };
  if (!player.src.endsWith(src)) { player.src = src; player.addEventListener("loadedmetadata", go, { once: true }); }
  else go();
}

player.addEventListener("play", () => { if (current) { setPlaying(current, true); requestAnimationFrame(tick); } });
player.addEventListener("pause", () => { if (current) { setPlaying(current, false); draw(current); } });
player.addEventListener("ended", () => { if (current) { revealF0(current, 1); } });

async function loadWave(el) {
  const t = tracks.get(el);
  const w = await api(`/api/peaks/${t.index}/${encodeURIComponent(t.cid)}?n=400`);
  const top = Math.max(...w.peaks, 1e-6);
  t.peaks = w.peaks.map(p => p / top); t.duration = w.duration;
  draw(el);
  if (el.classList.contains("trk")) {
    t.f0 = await api(`/api/f0/${t.index}/${encodeURIComponent(t.cid)}`);
    drawF0(el);
  }
}

// ---------- result markup ----------
function gauge(p) {
  const C = 2 * Math.PI * 24, pct = Math.round(p * 100);
  return `<svg class="gauge" viewBox="0 0 56 56" role="img" aria-label="${pct}% likely to contain the phrase">
    <circle class="bg" cx="28" cy="28" r="24"/><circle class="fg" cx="28" cy="28" r="24" stroke-dasharray="${C}" stroke-dashoffset="${C}" data-to="${C * (1 - p)}"/>
    <text x="28" y="28">${pct}%</text></svg>`;
}

function track(index, r, k) {
  const seal = r.check ? `<span class="seal pop" title="Results marked like this were correct at least 90% of the time in calibration">${icon("seal")}Safe to trust</span>` : "";
  const conf = r.prob === null ? "" : `<div class="conf">${gauge(r.prob)}${seal}</div>`;
  const truth = r.relevant ? `<span class="truth">${icon("check")}Contains the phrase</span>` : "";
  const q = r.question ? `<span class="pill q">${icon("question")}Said as a question</span>` : "";
  const from = r.span_s ? `<span>Plays from ${r.span_s[0].toFixed(1)} s</span>` : "";
  return `<article class="trk reveal${r.relevant ? " relevant" : ""}" style="animation-delay:${120 + k * 70}ms" data-cid="${esc(r.clip_id)}">
    <span class="num">${r.rank}</span>
    <div class="line" lang="ar">${r.html}</div>${conf}
    <div class="player"><button class="play" type="button" aria-label="Play from the match">${icon("play")}</button>
      <div class="wave" title="Click to play from here"><canvas></canvas><svg viewBox="0 0 1000 100" preserveAspectRatio="none"></svg>${r.question ? '<span class="rise" lang="ar" hidden title="The pitch rises here: the detector reads this as a question">؟</span>' : ""}</div></div>
    <div class="foot">${truth}${q}${from}<button class="why-btn" type="button">${icon("why")}Why this result</button></div>
  </article>`;
}

function row(index, r, k) {
  const prob = r.prob === null ? "" :
    `<span class="prob-mini" title="Probability it contains the phrase"><b><i style="width:${Math.round(r.prob * 100)}%"></i></b>${Math.round(r.prob * 100)}%</span>`;
  const truth = r.relevant ? `<span class="truth">${icon("check")}Contains the phrase</span>` : "";
  return `<article class="row reveal${r.relevant ? " relevant" : ""}" style="animation-delay:${80 + k * 50}ms" data-cid="${esc(r.clip_id)}">
    <span class="num">${r.rank}</span>
    <div class="line" lang="ar">${r.html}</div>
    <div class="meta">${prob}${truth}${r.check ? `<span class="seal">${icon("seal")}Safe to trust</span>` : ""}</div>
    <div class="player"><button class="play small" type="button" aria-label="Play from the match">${icon("play")}</button>
      <div class="wave"><canvas></canvas></div></div>
  </article>`;
}

// ---------- outcome: ground truth race and the abstain state ----------
function lanePos(rank) { return rank ? 96 - ((rank - 1) / 19) * 84 : 4; }

function race(out) {
  if (!out.labelled) return "";
  const kw = out.sides.b2.first_correct, ms = out.sides.masriseek.first_correct;
  const say = r => r ? `#${r}` : "Not in top 20";
  const lane = (cls, name, r) => `<div class="lane ${cls}"><span class="lane-name">${name}</span>
    <div class="track-line">${[20, 10, 5, 1].map(t => `<span class="tick" style="left:${lanePos(t)}%">${t}</span>`).join("")}
      <span class="dot" style="left:${lanePos(null)}%" data-to="${lanePos(r)}"></span></div>
    <span class="lane-rank">${say(r)}</span></div>`;
  const n = out.n_relevant;
  return `<div class="race reveal"><p class="race-title">First recording that really contains the phrase</p>
    <p class="status">This phrase is labelled: ${n} recording${n === 1 ? "" : "s"} in this set contain${n === 1 ? "s" : ""} it.</p>
    ${lane("kw", "Keyword search", kw)}${lane("ms", "MasriSeek", ms)}</div>`;
}

function abstain(out) {
  const s = out.sides.masriseek;
  if (!s.abstain) return "";
  const floor = config.tau_abs?.S2;
  return `<div class="abstain reveal"><span class="sonar" aria-hidden="true"><i></i><i></i><i></i><b></b></span>
    <div><strong>Probably not in these recordings</strong>
    <span>MasriSeek's best match is ${Math.round(s.top_p * 100)}% likely${floor ? `, under the ${Math.round(floor * 100)}% floor` : ""}, so it says so instead of guessing.</span></div></div>`;
}

// ---------- search ----------
function skeleton() {
  $("results").hidden = false;
  $("col-b2").querySelector(".list").innerHTML = Array(5).fill('<div class="row skel-row"></div>').join("");
  $("col-masriseek").querySelector(".list").innerHTML = Array(3).fill('<div class="skel"></div>').join("");
}

async function run(e) {
  e?.preventDefault();
  const query = $("q").value.trim(), index = $("index").value;
  if (!query) { $("status").textContent = "Type a phrase, or pick one of the examples."; $("q").focus(); return; }
  lastQuery = query;
  history.replaceState(null, "", `?q=${encodeURIComponent(query)}&index=${index}`);
  player.pause(); current = null; tracks.clear();
  $("form").classList.add("searching");
  $("status").textContent = "Searching";
  $("notices").innerHTML = ""; $("race").innerHTML = "";
  skeleton();
  let out;
  try {
    out = await api("/api/search", { query, index, only_questions: $("only-q").checked });
  } catch (err) {
    $("form").classList.remove("searching");
    $("results").hidden = true;
    $("status").textContent = `The search did not run: ${err.message}. Check that demo/site.py is still running, then search again.`;
    return;
  }
  $("form").classList.remove("searching");
  const mode = $("mode");
  mode.hidden = false;
  mode.className = `mode${out.verified ? " verified" : ""}`;
  mode.innerHTML = out.verified ? `${icon("verified")}Checked against the audio` : `${icon("layers")}Text match only`;
  mode.title = `System ${out.mode}`;
  $("status").textContent = `Keyword search took ${out.ms.b2} ms, MasriSeek ${out.ms.masriseek} ms.`;
  const notes = out.sides.masriseek.abstain ? out.notes.filter(n => !n.startsWith("MasriSeek:")) : out.notes;  // the sonar card says it
  $("notices").innerHTML = abstain(out) + notes.map(n => `<p class="notice">${esc(n)}</p>`).join("");
  $("race").innerHTML = race(out);
  for (const side of ["b2", "masriseek"]) {
    const s = out.sides[side], col = $(`col-${side}`), list = col.querySelector(".list");
    col.classList.toggle("dim", s.abstain);
    list.innerHTML = s.results.length
      ? s.results.map((r, k) => (side === "masriseek" ? track : row)(index, r, k)).join("")
      : `<p class="empty">No recording matches. Try fewer words.</p>`;
    [...list.children].forEach((el, k) => {
      const r = s.results[k];
      if (!r) return;
      tracks.set(el, { index, cid: r.clip_id, span: r.span_s, start: r.start_s, duration: 1, question: r.question });
      loadWave(el).catch(() => {});
    });
  }
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.querySelectorAll(".gauge .fg").forEach(c => c.style.strokeDashoffset = c.dataset.to);
    document.querySelectorAll(".dot[data-to]").forEach(d => d.style.left = `${d.dataset.to}%`);
  }));
}

// ---------- why drawer ----------

async function why(el) {
  const t = tracks.get(el);
  $("why-body").innerHTML = `<div class="skel" style="height:120px;margin-top:20px"></div>`;
  openDrawer(true);
  let w;
  try { w = await api(`/api/why/${t.index}/${encodeURIComponent(t.cid)}?q=${encodeURIComponent(lastQuery)}`); }
  catch (err) { $("why-body").innerHTML = `<p class="empty">Could not load the explanation: ${esc(err.message)}</p>`; return; }
  const hyps = Array.from({ length: Math.min(w.n_hyps, 10) }, (_, i) => `<i class="${i + 1 === w.hyp_rank ? "hit" : ""}">${i + 1}</i>`).join("");
  const edits = w.edits.length ? `<div class="morphs">${w.edits.slice(0, 12).map((e, k) => morph(e, k)).join("")}</div>`
    : `<p>Whisper wrote this phrase letter for letter, so no rewrites were needed.</p>`;
  let check = `<p>This search was not checked against the audio, so the text match alone ranks it.</p>`;
  if (w.delta !== null && w.delta !== undefined) {
    const v = Math.max(-1, Math.min(1, w.delta / 3)), left = v >= 0 ? 50 : 50 + v * 50, width = Math.abs(v) * 50;
    const colour = v >= 0 ? "var(--faience)" : "var(--keyword)";
    check = `<p>${w.delta >= 0
      ? "Asked to read the clip again, Whisper finds the typed words more likely than what it first wrote."
      : "Asked to read the clip again, Whisper still prefers what it first wrote; the letter match carries this result."}</p>
      <div class="delta"><i style="left:50%;width:0;background:${colour}" data-left="${left}" data-width="${width}"></i></div>
      <div class="delta-scale"><span>Prefers its first guess</span><span>${w.delta >= 0 ? "+" : ""}${w.delta.toFixed(2)} per token</span><span>Prefers your words</span></div>`;
  }
  $("why-body").innerHTML = `
    <div class="step"><h3>${icon("layers")}Found in Whisper's guess ${w.hyp_rank} of ${w.n_hyps}</h3>
      <p>Whisper writes several guesses for every clip. MasriSeek searches all of them, not only the first.</p><div class="hyps">${hyps}</div></div>
    <div class="step"><h3>${icon("tiles")}Letters Whisper swapped</h3>
      <p>Rewrites MasriSeek learned from how Whisper mishears Egyptian Arabic, used on this match.</p>${edits}</div>
    <div class="step"><h3>${icon("ear")}Checked against the audio</h3>${check}</div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const bar = document.querySelector(".delta i");
    if (bar) { bar.style.left = `${bar.dataset.left}%`; bar.style.width = `${bar.dataset.width}%`; }
  }));
}

function openDrawer(on) {
  $("drawer").classList.toggle("open", on);
  $("scrim").classList.toggle("open", on);
  $("drawer").setAttribute("aria-hidden", String(!on));
  if (on) $("why-close").focus();
}

// ---------- examples, keyboard, start ----------
function examples() {
  const ix = config.indexes.find(i => i.name === $("index").value);
  const chips = xs => xs.map(x => `<button type="button" class="chip${x.misheard ? " misheard" : ""}" lang="ar">${esc(x.text)}</button>`).join("");
  const show = (ix?.showcase || []).map(s => ({ text: s.text, misheard: true }));
  $("examples").innerHTML = (show.length ? `<h2>Phrases keyword search misses here</h2><div class="chips">${chips(show)}</div>` : "")
    + `<h2>More to try</h2><div class="chips">${chips(config.examples.map(text => ({ text })))}</div>`;
}

function typing(e) { return ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName); }

document.addEventListener("keydown", e => {
  if (e.key === "Escape") { openDrawer(false); return; }
  if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "/") { e.preventDefault(); $("q").focus(); $("q").select(); }
  else if (/^[1-5]$/.test(e.key)) { const el = $("col-masriseek").querySelectorAll(".trk")[Number(e.key) - 1]; if (el) play(el); }
  else if (e.key === " " && current) { e.preventDefault(); play(current); }
});

document.addEventListener("click", e => {
  const el = e.target.closest(".trk, .row");
  if (!el || !tracks.has(el)) return;
  if (e.target.closest(".play")) play(el);
  else if (e.target.closest(".why-btn")) why(el);
  else if (e.target.closest(".wave")) {
    const w = e.target.closest(".wave").getBoundingClientRect(), t = tracks.get(el);
    play(el, ((e.clientX - w.left) / w.width) * t.duration);
  }
});

async function init() {
  readColours();
  new MutationObserver(() => { readColours(); tracks.forEach((_, el) => draw(el)); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  window.addEventListener("resize", () => tracks.forEach((_, el) => draw(el)));
  $("go").innerHTML = `${icon("search")}Search`;
  $("why-close").innerHTML = icon("close");
  $("scrim").addEventListener("click", () => openDrawer(false));
  $("why-close").addEventListener("click", () => openDrawer(false));
  $("hint").innerHTML = `${icon("keyboard")}<span><kbd>/</kbd> search</span><span><kbd>1</kbd>–<kbd>5</kbd> play a MasriSeek result</span>
    <span><kbd>Space</kbd> pause</span><span><kbd>T</kbd> stage theme</span><span><kbd>P</kbd> presenter mode</span><span><kbd>Ctrl K</kbd> jump to</span><span><kbd>Esc</kbd> close</span>`;
  config = await api("/api/config");
  $("index").innerHTML = config.indexes.map(i => `<option value="${i.name}">${i.name}, ${i.clips.toLocaleString()} recordings</option>`).join("");
  const params = new URLSearchParams(location.search);
  if (params.get("index")) $("index").value = params.get("index");
  examples();
  $("examples").addEventListener("click", ev => {
    const c = ev.target.closest(".chip");
    if (c) { $("q").value = c.textContent; run(); }
  });
  $("index").addEventListener("change", () => { examples(); if ($("q").value.trim()) run(); });
  $("form").addEventListener("submit", run);
  $("only-q").addEventListener("change", () => $("q").value.trim() && run());
  if (params.get("q")) { $("q").value = params.get("q"); run(); }
  if (params.get("present")) present(true);
}

// ---------- presenter mode: the talk as keyboard scenes (works with a slide clicker: PageDown / PageUp) ----------
const wait = ms => new Promise(r => setTimeout(r, ms));
let scenes = [], scene = -1, presenting = false;

async function typeIn(text) {
  openDrawer(false);
  const q = $("q");
  q.value = ""; q.focus();
  for (const ch of text) { q.value += ch; await wait(70); }
  await wait(250);
  await run();
}

function centre(el) { el?.scrollIntoView({ behavior: "smooth", block: "center" }); }

function buildScenes() {
  const ix = config.indexes.find(i => i.name === $("index").value) || config.indexes[0];
  const show = ix.showcase?.[0]?.text, sc = ix.scenes || {};
  const first = () => $("col-masriseek").querySelector(".trk");
  scenes = [
    show && { title: "A phrase Whisper mishears", run: async () => { $("only-q").checked = false; window.scrollTo({ top: 0, behavior: "smooth" }); await typeIn(show); } },
    show && { title: "Where each system finds the first correct recording", run: async () => {
      const r = document.querySelector(".race");
      centre(r);
      r?.querySelectorAll(".dot").forEach(d => { d.style.transition = "none"; d.style.left = `${lanePos(null)}%`; });
      await wait(500);
      r?.querySelectorAll(".dot").forEach(d => { d.style.transition = ""; d.style.left = `${d.dataset.to}%`; });
    } },
    show && { title: "MasriSeek plays the recording from the match", run: async () => { centre(first()); await wait(500); if (first()) play(first(), tracks.get(first()).start); } },
    show && { title: "Why MasriSeek found it", run: async () => { player.pause(); if (first()) why(first()); } },
    sc.sealed && { title: "When MasriSeek is sure, it says so", run: async () => {
      player.pause(); openDrawer(false); $("only-q").checked = false; window.scrollTo({ top: 0, behavior: "smooth" }); await typeIn(sc.sealed);
      const seal = $("col-masriseek").querySelector(".seal");
      centre(seal?.closest(".trk") || first());
    } },
    sc.question && { title: "Said as a question: watch the pitch rise", run: async () => {
      player.pause(); $("only-q").checked = true; await typeIn(sc.question);
      const el = [...$("col-masriseek").querySelectorAll(".trk")].find(t => tracks.get(t)?.question);
      if (!el) return;
      centre(el); await wait(1200);       // the pitch line loads after the waveform
      play(el, Math.max(0, (tracks.get(el).rise?.t0 ?? 1.5) - 1.5));
    } },
    sc.absent && { title: "A phrase that is not in the recordings", run: async () => { player.pause(); $("only-q").checked = false; window.scrollTo({ top: 0, behavior: "smooth" }); await typeIn(sc.absent); centre(document.querySelector(".abstain")); } },
  ].filter(Boolean);
}

function hud() {
  let el = $("hud");
  if (!el) {
    el = document.createElement("div");
    el.id = "hud"; el.className = "hud";
    el.innerHTML = `<button type="button" data-d="-1" aria-label="Previous scene"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m15 6-6 6 6 6"/></svg></button>
      <span class="hud-n"></span><span class="hud-title"></span>
      <button type="button" data-d="1" aria-label="Next scene"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m9 6 6 6-6 6"/></svg></button>
      <button type="button" data-x aria-label="Leave presenter mode">${icon("close")}</button>`;
    document.body.append(el);
    el.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.x !== undefined) present(false); else step(Number(b.dataset.d));
    });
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
  if (on) { buildScenes(); scene = -1; }
  hud();
}

document.addEventListener("keydown", e => {
  if (!presenting) {
    if ((e.key === "p" || e.key === "P") && !typing(e) && !e.ctrlKey && !e.metaKey) present(true);
    return;
  }
  if (["ArrowRight", "PageDown"].includes(e.key) || (e.key === "Enter" && !typing(e))) { e.preventDefault(); step(1); }
  else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); step(e.key === "PageUp" || e.key === "ArrowLeft" ? -1 : 0); }
  else if (e.key === "Escape" && !$("drawer").classList.contains("open")) present(false);
}, true);

init();
