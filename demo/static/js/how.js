// How it works: one real search told as a scroll story. The text scrolls; the stage on the side changes per step.
import { PUBLIC, api, esc, header } from "./nav.js";
import { ILLUSTRATION } from "./illustration.js";
import { icon } from "./icons.js";
import { morph } from "./morph.js";

header();
const $ = id => document.getElementById(id);
const player = new Audio();
let wave = null, clip = null;

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function drawWave() {
  const cv = $("how-wave");
  if (!wave || !cv.clientWidth) return;
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const n = Math.floor(w / 4), now = player.paused && !player.currentTime ? -1 : player.currentTime;
  for (let i = 0; i < n; i++) {
    const sec = (i / n) * wave.duration, p = wave.peaks[Math.floor((i / n) * wave.peaks.length)];
    const inSpan = clip.span_s && sec >= clip.span_s[0] && sec <= clip.span_s[1];
    g.fillStyle = inSpan ? css("--faience") : now >= 0 && sec <= now ? css("--egypt") : css("--wave");
    const bh = Math.max(3, p * h);
    g.beginPath(); g.roundRect(i * 4, (h - bh) / 2, 3, bh, 1.5); g.fill();
  }
}

function loop() { drawWave(); if (!player.paused) requestAnimationFrame(loop); }


function lanePos(rank) { return rank ? 96 - ((rank - 1) / 19) * 84 : 4; }
function lane(cls, name, r) {
  return `<div class="lane ${cls}"><span class="lane-name">${name}</span>
    <div class="track-line">${[20, 10, 5, 1].map(t => `<span class="tick" style="left:${lanePos(t)}%">${t}</span>`).join("")}
    <span class="dot" style="left:${lanePos(null)}%" data-to="${lanePos(r)}"></span></div>
    <span class="lane-rank">${r ? `#${r}` : "Not in top 20"}</span></div>`;
}

// the active step: replays its panel's animation every time it comes into view
function activate(n) {
  document.querySelectorAll(".step-text").forEach(s => s.classList.toggle("active", Number(s.dataset.n) === n));
  document.querySelectorAll(".panel").forEach(p => {
    const on = Number(p.dataset.n) === n;
    if (on && !p.classList.contains("active")) {           // restart CSS animations inside the panel
      p.querySelectorAll(".flip > div, .tile-l, .guesses li, .seal").forEach(el => { el.style.animation = "none"; void el.offsetWidth; el.style.animation = ""; });
      requestAnimationFrame(() => requestAnimationFrame(() => {
        p.querySelectorAll(".dot[data-to]").forEach(d => d.style.left = `${d.dataset.to}%`);
        p.querySelectorAll(".gauge .fg").forEach(c => c.style.strokeDashoffset = c.dataset.to);
        p.querySelectorAll(".delta i").forEach(b => { b.style.left = `${b.dataset.left}%`; b.style.width = `${b.dataset.width}%`; });
      }));
    }
    if (!on) {
      p.querySelectorAll(".dot[data-to]").forEach(d => d.style.left = `${lanePos(null)}%`);
      p.querySelectorAll(".gauge .fg").forEach(c => c.style.strokeDashoffset = c.getAttribute("stroke-dasharray"));
      p.querySelectorAll(".delta i").forEach(b => { b.style.left = "50%"; b.style.width = "0"; });
    }
    p.classList.toggle("active", on);
  });
}

// the local site tells the story on the first showcase phrase of the index; the public copy on the illustration
async function story(config) {
  if (PUBLIC) return { ...ILLUSTRATION, tr: ILLUSTRATION.trace, w: ILLUSTRATION.wave };
  const ix = config.indexes[0];
  const q = ix.showcase?.[0]?.text || config.examples[0];
  const out = await api("/api/search", { query: q, index: ix.name, only_questions: false });
  const ms = out.sides.masriseek, kw = out.sides.b2;
  const clip = ms.results.find(r => r.relevant) || ms.results[0];
  const [tr, w] = await Promise.all([
    api(`/api/trace/${ix.name}/${encodeURIComponent(clip.clip_id)}?q=${encodeURIComponent(q)}`),
    api(`/api/peaks/${ix.name}/${encodeURIComponent(clip.clip_id)}?n=600`),
  ]);
  return { q, ix, ms, kw, clip, tr, w };
}

async function init() {
  const config = await api("/api/config");
  const s = await story(config);
  const { q, ix, ms, kw, tr, w } = s;
  clip = s.clip;
  $("query").textContent = q;
  const top = Math.max(...w.peaks, 1e-6);
  wave = { duration: w.duration, peaks: w.peaks.map(p => p / top) };

  // 0: the recording
  if (PUBLIC) {
    document.querySelector(".how-lead").textContent = "An illustration, step by step: the phrase was written by the team, the waveform is drawn and the scores are made up to show each step. The local demo tells the same story on a real recording.";
    $("n-clips").parentElement.textContent = "MasriSeek searches the sound, not a written transcript. Each recording is cut into short clips.";
    $("how-play").remove();
    $("try").parentElement.remove();
    $("clip-cap").textContent = "A drawn waveform: this copy of the site has no recordings. The turquoise part is where the phrase would be said.";
  } else {
    $("try").href = `search.html?q=${encodeURIComponent(q)}&index=${ix.name}`;
    $("n-clips").textContent = ix.clips.toLocaleString();
    $("how-play").innerHTML = icon("play");
    $("clip-cap").textContent = `${w.duration.toFixed(1)} seconds. The turquoise part is where the phrase is said.`;
    $("how-play").addEventListener("click", () => {
      if (!player.paused) { player.pause(); return; }
      player.src = `/api/audio/${ix.name}/${encodeURIComponent(clip.clip_id)}`;
      player.addEventListener("loadedmetadata", () => { player.currentTime = clip.start_s; player.play(); }, { once: true });
    });
    player.addEventListener("play", () => { $("how-play").innerHTML = icon("pause"); loop(); });
    player.addEventListener("pause", () => { $("how-play").innerHTML = icon("play"); });
  }

  // 1: the guesses, plain; 2: the same guesses checked for the exact letters
  $("n-hyps").textContent = tr.n_hyps;
  const plain = h => h.html.replace(/<\/?mark>/g, "");
  $("guesses").innerHTML = tr.hyps.map((h, k) => `<li style="animation-delay:${k * 140}ms"><span class="g-n">${k + 1}</span><div class="g-line" lang="ar">${plain(h)}</div></li>`).join("");
  $("exact").innerHTML = tr.hyps.map((h, k) => `<li style="animation-delay:${k * 140}ms" class="${h.exact ? "yes" : "no"}">
    <span class="g-n">${h.exact ? icon("check") : icon("close")}</span><div class="g-line" lang="ar">${plain(h)}</div></li>`).join("");
  const anyExact = tr.hyps.some(h => h.exact);
  $("kw-text").innerHTML = anyExact
    ? `One of the guesses spells «<bdi lang="ar">${esc(q)}</bdi>» exactly, so keyword search can find this clip too.`
    : `None of the ${tr.n_hyps} guesses spells «<bdi lang="ar">${esc(q)}</bdi>» letter for letter. Keyword search ${kw.first_correct ? `only reaches a correct recording at #${kw.first_correct}` : "finds no correct recording in its top 20"}.`;

  // 3: the matched guess and the swaps
  $("matched").innerHTML = `<span class="g-n">Guess ${tr.hyp_rank}</span><div>${tr.hyps[tr.hyp_rank - 1]?.html || clip.html}</div>`;
  $("swaps").innerHTML = tr.edits.length ? tr.edits.slice(0, 10).map((e, k) => morph(e, k)).join("")
    : `<p class="panel-cap">This guess spells the phrase exactly; no swaps were needed.</p>`;

  // 4: the audio check
  if (tr.delta !== null && tr.delta !== undefined) {
    const v = Math.max(-1, Math.min(1, tr.delta / 3)), left = v >= 0 ? 50 : 50 + v * 50, width = Math.abs(v) * 50;
    $("listen").innerHTML = `<p class="panel-big">${tr.delta >= 0 ? "Whisper finds your words more likely than its own guess." : "Whisper still prefers its own guess here."}</p>
      <div class="delta big"><i style="left:50%;width:0;background:${v >= 0 ? "var(--faience)" : "var(--keyword)"}" data-left="${left}" data-width="${width}"></i></div>
      <div class="delta-scale"><span>Prefers its guess</span><span>${tr.delta >= 0 ? "+" : ""}${tr.delta.toFixed(2)} per token</span><span>Prefers your words</span></div>
      <p class="panel-cap">This score joins the letter match in the final ranking. A weak score here does not remove a clip; it only lowers it.</p>`;
  } else {
    $("listen").innerHTML = `<p class="panel-big">This search ran without the audio check.</p>`;
  }

  // 5: trust
  const tau = config.tau?.S2, floor = config.tau_abs?.S2;
  if (clip.prob !== null && clip.prob !== undefined) {
    const C = 2 * Math.PI * 24, pct = Math.round(clip.prob * 100);
    $("trust").innerHTML = `<svg class="gauge huge" viewBox="0 0 56 56"><circle class="bg" cx="28" cy="28" r="24"/>
      <circle class="fg" cx="28" cy="28" r="24" stroke-dasharray="${C}" stroke-dashoffset="${C}" data-to="${C * (1 - clip.prob)}"/><text x="28" y="28">${pct}%</text></svg>
      ${clip.check ? `<span class="seal pop">${icon("seal")}Safe to trust</span>` : ""}
      <div class="scale-row"><span class="tick-dusk">${Math.round(floor * 100)}%<small>under this: not in the recordings</small></span><span class="tick-gold">${Math.round(tau * 100)}%<small>over this: the seal</small></span></div>`;
  } else {
    $("trust").innerHTML = `<p class="panel-big">This search ran without probabilities.</p>`;
  }
  if (tau) $("trust-text").textContent = `Every result gets a calibrated probability. Over ${Math.round(tau * 100)}% it gets the seal: in calibration, results like that were right at least 90% of the time. When even the best match is under ${Math.round(floor * 100)}%, MasriSeek says the phrase is probably not in the recordings instead of guessing.`;

  // 6: outcome
  $("how-race").innerHTML = `<p class="race-title">First recording that really contains the phrase</p>${lane("kw", "Keyword search", kw.first_correct)}${lane("ms", "MasriSeek", ms.first_correct)}`;
  $("end-text").textContent = PUBLIC
    ? "In this illustration MasriSeek ranks the right recording first and keyword search does not find it. The Evidence page has the real averages over every test phrase."
    : ms.first_correct === 1
    ? `MasriSeek ranks a correct recording first. Keyword search ${kw.first_correct ? `gets there at #${kw.first_correct}` : "does not find one in its top 20"}. This phrase was picked because keyword search misses it; the Evidence page has the averages over every phrase.`
    : `MasriSeek's first correct recording is at #${ms.first_correct ?? "20+"}; keyword search ${kw.first_correct ? `#${kw.first_correct}` : "has none in its top 20"}.`;

  const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting && activate(Number(e.target.dataset.n))),
    { rootMargin: "-45% 0px -45% 0px" });
  document.querySelectorAll(".step-text").forEach(s => io.observe(s));
  activate(0);
  drawWave();
  addEventListener("resize", drawWave);
  new MutationObserver(drawWave).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}

init().catch(err => { $("query").textContent = ""; document.querySelector(".story").innerHTML = `<p class="empty">The story needs the local server: ${esc(err.message)}. Start demo/site.py and reload.</p>`; });
