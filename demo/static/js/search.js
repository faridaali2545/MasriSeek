// Search page: one query, keyword search and MasriSeek side by side.
import { api, header } from "/js/nav.js";

header();
const $ = id => document.getElementById(id);
let config = null;

function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function card(index, r) {
  const prob = r.prob === null ? "" :
    `<span class="prob"><span class="bar"><i style="width:${Math.round(r.prob * 100)}%"></i></span>${Math.round(r.prob * 100)}%</span>`;
  const check = r.check ? `<span class="check" title="calibrated precision floor 0.90">✓</span>` : "";
  const q = r.question ? `<span class="qchip">؟ said as a question</span>` : "";
  const from = r.span_s ? `<span class="from">plays from ${r.span_s[0].toFixed(1)} s</span>` : "";
  return `<article class="card">
    <div class="card-head"><span class="rank">#${r.rank}</span><span class="clip mono">${esc(r.clip_id)}</span>${from}${q}${prob}${check}</div>
    <div class="transcript">${r.html}</div>
    <audio controls preload="none" data-start="${r.start_s}" src="/api/audio/${index}/${encodeURIComponent(r.clip_id)}"></audio>
  </article>`;
}

async function run(e) {
  e?.preventDefault();
  const query = $("q").value.trim(), index = $("index").value;
  if (!query) { $("status").textContent = "Type a phrase to search."; return; }
  $("status").textContent = "Searching…";
  let out;
  try {
    out = await api("/api/search", { query, index, only_questions: $("only-q").checked });
  } catch (err) {
    $("status").textContent = `The server could not run this search (${err.message}).`;
    return;
  }
  $("status").textContent = `${out.mode} · keyword search ${out.ms.b2} ms, MasriSeek ${out.ms.masriseek} ms`;
  $("notices").innerHTML = out.notes.map(n => `<div class="notice warn">${esc(n)}</div>`).join("");
  for (const side of ["b2", "masriseek"]) {
    const s = out.sides[side], col = $(`col-${side}`);
    col.classList.toggle("dim", s.abstain);
    col.querySelector(".list").innerHTML = s.results.length
      ? s.results.map(r => card(index, r)).join("") : `<p class="empty">No results.</p>`;
  }
  for (const a of document.querySelectorAll("audio[data-start]")) {
    a.addEventListener("loadedmetadata", () => { a.currentTime = Number(a.dataset.start); }, { once: true });
  }
}

async function init() {
  config = await api("/api/config");
  $("index").innerHTML = config.indexes.map(i => `<option value="${i.name}">${i.name} (${i.clips} clips)</option>`).join("");
  $("chips").innerHTML = config.examples.map(x => `<button type="button" class="chip" lang="ar">${esc(x)}</button>`).join("");
  $("chips").addEventListener("click", ev => {
    if (ev.target.classList.contains("chip")) { $("q").value = ev.target.textContent; run(); }
  });
  $("form").addEventListener("submit", run);
  $("only-q").addEventListener("change", () => $("q").value.trim() && run());
}

init();
