// Questions: the pitch detector's development numbers and three clips to listen to.
import { PUBLIC, api, esc, header } from "./nav.js";
import { icon } from "./icons.js";
import { lineChart, reveal } from "./charts.js";

header();
const $ = id => document.getElementById(id);
const player = new Audio();
const clips = new Map();     // card -> {cid, peaks, duration, f0, rise}
let current = null, index = null;

function css(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function pct(v) { return `${Math.round(v * 100)}%`; }

// ---------- numbers ----------
function catchCard(name, q) {
  const t = q.threshold;
  return `<div class="catch-card"><h3>${name}</h3>
    <div class="catch-row"><span>Words only</span><span class="catch-bar"><i style="--w:${pct(t.recall_unmarked_text_only)}"></i></span><b>${pct(t.recall_unmarked_text_only)}</b></div>
    <div class="catch-row ms"><span>Words and pitch</span><span class="catch-bar"><i style="--w:${pct(t.recall_unmarked)}"></i></span><b>${pct(t.recall_unmarked)}</b></div>
    <p>${q.questions} questions among ${q.used} labelled clips; ${pct(t.false_positive_rate)} of statements are flagged by mistake.</p></div>`;
}

function auc(eg, ma) {
  const rows = [["eg", "Egypt", eg], ["ma", "Morocco", ma]].filter(r => r[2] && !r[2].missing).map(([, name, q]) => {
    const u = q.unit, a = q.oof_auc, g = q.text_pitch_minus_text;
    const bar = (label, v, cls) => `<div class="bar-row ${cls}"><span class="bar-label">${label}</span>
      <span class="bar-track"><i style="--w:${((v - 0.5) / 0.3 * 100).toFixed(1)}%"></i></span><span class="bar-val">${v.toFixed(3)}</span></div>`;
    return `<div class="auc-group"><h3>${name}</h3>${bar("Words only", a.text, "kw")}${bar("Pitch only", a[`pitch[${u}]`], "ms-soft")}${bar("Words and pitch", a[`text+pitch[${u}]`], "ms")}
      <p class="chart-note">Pitch adds +${g.diff.toFixed(3)} (95% interval ${g.ci_low.toFixed(3)} to ${g.ci_high.toFixed(3)}).</p></div>`;
  }).join("");
  $("auc").innerHTML = `<figure class="chart"><figcaption>Words and pitch together beat either alone, in both dialects</figcaption>${rows}
    <p class="chart-note">Bars start at 0.5, chance level.</p></figure>`;
}

function slopes(eg) {
  const h = eg.hypotheses_dev, wins = [200, 300, 500].filter(w => h[`st_slope_${w}`]);
  const pick = (w, test, i) => h[`st_slope_${w}`][test].median[i];
  const series = [
    { name: "Questions with no question word", cls: "s-gold", dots: true, pts: wins.map(w => [w, pick(w, "H1_unmarked_vs_S", 0)]) },
    { name: "Statements", cls: "s-kw", dots: true, pts: wins.map(w => [w, pick(w, "H1_unmarked_vs_S", 1)]) },
    { name: "Questions with a question word", cls: "s-ms", dots: true, pts: wins.map(w => [w, pick(w, "H2_lexical_vs_unmarked", 0)]) },
  ];
  const all = series.flatMap(s => s.pts.map(p => p[1]));
  const lo = Math.floor(Math.min(...all) / 2) * 2, hi = Math.ceil(Math.max(...all, 1) / 2) * 2;
  const last = wins.at(-1), u = pick(last, "H1_unmarked_vs_S", 0), st = pick(last, "H1_unmarked_vs_S", 1);
  $("slopes").innerHTML = lineChart({
    title: `Over the last ${last} ms, questions with no question word ${u > 0 ? "rise" : "fall less"}: ${u.toFixed(1)} against ${st.toFixed(1)} for statements (Egypt)`,
    series, x: { label: "Last part of the clip, ms", min: 180, max: 520, ticks: wins },
    y: { label: "Median slope, semitones per second", min: lo, max: hi, ticks: [lo, (lo + hi) / 2, hi].map(v => Math.round(v)) },
  });
}

// ---------- listening cards ----------
function draw(card) {
  const c = clips.get(card), cv = card.querySelector("canvas");
  if (!c?.peaks || !cv.clientWidth) return;
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const n = Math.floor(w / 3), now = card === current ? player.currentTime : -1;
  for (let i = 0; i < n; i++) {
    const sec = (i / n) * c.duration, p = c.peaks[Math.floor((i / n) * c.peaks.length)], bh = Math.max(2, p * h);
    const inRise = c.rise && sec >= c.rise[0];
    g.fillStyle = now >= 0 && sec <= now ? (inRise ? css("--saffron") : css("--egypt")) : css("--wave");
    g.beginPath(); g.roundRect(i * 3, (h - bh) / 2, 2, bh, 1); g.fill();
  }
}

function f0svg(c) {
  const v = c.f0.hz.filter(Boolean);
  if (v.length < 4) return "";
  const lo = Math.min(...v), hi = Math.max(...v), sp = Math.max(hi - lo, 1);
  const runs = [];
  let run = [];
  c.f0.t.forEach((t, i) => { if (c.f0.hz[i]) run.push([t, c.f0.hz[i]]); else { if (run.length >= 4) runs.push(run); run = []; } });
  if (run.length >= 4) runs.push(run);
  if (!runs.length) return "";
  const t1 = runs.at(-1).at(-1)[0];
  c.rise = c.kind === "question" ? [t1 - 0.5, t1] : null;
  const path = pts => pts.map(([t, hz], i) => `${i ? "L" : "M"}${(t / c.duration * 1000).toFixed(1)} ${(92 - (hz - lo) / sp * 84).toFixed(1)}`).join("");
  const main = runs.map(path).join("");
  const tail = c.rise ? runs.map(r => r.filter(([t]) => t >= c.rise[0])).filter(r => r.length > 1).map(path).join("") : "";
  return `<path class="f0-all" d="${main}" vector-effect="non-scaling-stroke"/>${tail ? `<path class="f0-rise" d="${tail}" vector-effect="non-scaling-stroke"/>` : ""}`;
}

function tick() {
  if (!current || player.paused) return;
  const c = clips.get(current);
  draw(current);
  current.querySelector(".q-mark")?.classList.toggle("show", !!c.rise && player.currentTime >= c.rise[0]);
  requestAnimationFrame(tick);
}

function play(card) {
  const c = clips.get(card);
  if (card === current && !player.paused) { player.pause(); return; }
  if (current && current !== card) { current.classList.remove("playing"); current.querySelector(".play").innerHTML = icon("play"); const o = current; current = null; draw(o); }
  current = card;
  player.src = `/api/audio/${index}/${encodeURIComponent(c.cid)}`;
  player.addEventListener("loadedmetadata", () => { player.currentTime = 0; player.play(); }, { once: true });
}
player.addEventListener("play", () => { if (!current) return; current.classList.add("playing"); current.querySelector(".play").innerHTML = icon("pause"); requestAnimationFrame(tick); });
player.addEventListener("pause", () => { if (!current) return; current.classList.remove("playing"); current.querySelector(".play").innerHTML = icon("play"); draw(current); });

async function listen() {
  const ex = await api(`/api/question_examples/${index}`);
  if (!ex.length) { $("listen").innerHTML = `<p class="empty">No labelled question clips in this index.</p>`; return; }
  $("listen").innerHTML = ex.map((e, k) => `<article class="q-card ${e.kind}" data-k="${k}">
    <span class="q-kind">${e.kind === "question" ? `${icon("question")}Question, no question word` : "Statement"}</span>
    <div class="q-line" lang="ar" dir="rtl">${esc(e.line)}</div>
    <div class="q-wave"><button class="play" type="button" aria-label="Play">${icon("play")}</button>
      <div class="q-plot"><canvas></canvas><svg viewBox="0 0 1000 100" preserveAspectRatio="none"></svg>${e.kind === "question" ? '<span class="q-mark" lang="ar">؟</span>' : ""}</div></div>
    <p class="q-foot">Detector: ${pct(e.prob)} likely a question${e.slope_500 !== null && e.slope_500 !== undefined ? `; last 500 ms slope ${e.slope_500 > 0 ? "+" : ""}${e.slope_500.toFixed(1)} st/s` : ""}</p>
  </article>`).join("");
  const cards = [...$("listen").children];
  await Promise.all(cards.map(async (card, k) => {
    const e = ex[k];
    const [w, f0] = await Promise.all([api(`/api/peaks/${index}/${encodeURIComponent(e.clip_id)}?n=300`), api(`/api/f0/${index}/${encodeURIComponent(e.clip_id)}`)]);
    const top = Math.max(...w.peaks, 1e-6);
    const c = { cid: e.clip_id, kind: e.kind, duration: w.duration, peaks: w.peaks.map(p => p / top), f0 };
    clips.set(card, c);
    card.querySelector("svg").innerHTML = f0svg(c);
    if (c.rise) card.querySelector(".q-mark").style.left = `${Math.min(c.rise[1] / c.duration * 100, 96)}%`;
    draw(card);
    card.querySelector(".play").addEventListener("click", () => play(card));
  }));
}

async function init() {
  if (PUBLIC) $("listen").closest("section").remove();      // clips and transcripts stay on the laptop
  else index = (await api("/api/config")).indexes[0].name;
  const [eg, ma] = await Promise.all([api("/api/results/question_eg_qdev"), api("/api/results/question_ma_qdev")]);
  $("catch").innerHTML = [["Egypt", eg], ["Morocco", ma]].filter(r => r[1] && !r[1].missing).map(([n, q]) => catchCard(n, q)).join("");
  auc(eg, ma);
  if (eg && !eg.missing) slopes(eg);
  reveal();
  addEventListener("resize", () => clips.forEach((_, c) => draw(c)));
  new MutationObserver(() => clips.forEach((_, c) => draw(c))).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  if (!PUBLIC) await listen();
}

init().catch(err => document.querySelector("main").insertAdjacentHTML("beforeend", `<p class="empty">Could not load the page data: ${esc(err.message)}</p>`));
