// Evidence: the frozen v1 test numbers as bars, and the eight Casablanca dialects as a tile map.
import { api, esc, header } from "/js/nav.js";

header();
const $ = id => document.getElementById(id);

const SYSTEMS = [
  ["B0", "Exact text on Whisper's first guess", "kw"],
  ["B2-5b", "Keyword search on five guesses", "kw"],
  ["S1", "MasriSeek, letter swaps only", "ms-soft"],
  ["S2", "MasriSeek", "ms"],
  ["O1", "Keyword search on human transcripts (ceiling)", "ceil"],
];
const SETS = { eg_test: "Casablanca Egypt test", mgb3_test: "MGB-3 test, a different corpus" };

function bars(res) {
  const groups = Object.entries(SETS).filter(([k]) => res[k]).map(([k, name]) => {
    const r = res[k];
    const rows = SYSTEMS.filter(([s]) => r.mrr[s] !== undefined).map(([s, label, cls], i) =>
      `<div class="bar-row ${cls}"><span class="bar-label">${label}</span>
        <span class="bar-track"><i style="--w:${(r.mrr[s] * 100).toFixed(1)}%;animation-delay:${i * 90}ms"></i></span>
        <span class="bar-val">${r.mrr[s].toFixed(3)}</span></div>`).join("");
    return `<div class="bar-group"><h3>${name}<small>${r.n} phrases</small></h3>${rows}</div>`;
  }).join("");
  $("bars").innerHTML = groups;
  const p = res.eg_test?.primary;
  if (p) $("primary").innerHTML = `The registered test, MasriSeek against keyword search on the Egypt test set: <b>+${p.mean_diff.toFixed(3)}</b> MRR@10,
    p = ${p.p_value.toFixed(3)} (paired randomization over ${p.n_queries} phrases)${p.ci_low !== null && p.ci_low !== undefined ? `, 95% interval ${p.ci_low.toFixed(3)} to ${p.ci_high.toFixed(3)}` : ""}.`;
}

// a tile cartogram of the Arab world: column, row. Only the eight Casablanca dialects are live tiles.
const GRID = {
  tn: [3, 0, "Tunisia"], lb: [7, 0, "Lebanon"], sy: [8, 0, "Syria"], iq: [9, 0, "Iraq"],
  ma: [1, 1], dz: [2, 1], ly: [4, 1, "Libya"], eg: [5, 1], ps: [6, 1], jo: [7, 1], kw: [9, 1, "Kuwait"],
  mr: [1, 2], sd: [5, 2, "Sudan"], sa: [8, 2, "Saudi Arabia"], qa: [10, 2, "Qatar"], ae: [11, 2],
  ye: [9, 3], om: [11, 3, "Oman"],
};

let D = null, chosen = "eg";

function cell(d) {
  const m = D.matrix?.["mrr@10"];
  if (m && m[`${d.code}->${d.code}`] !== undefined) return { value: m[`${d.code}->${d.code}`], state: "scored" };
  if (d.decoded) return { state: "ready" };
  return { state: "pending" };
}

function map() {
  const live = Object.fromEntries(D.dialects.map(d => [d.code, d]));
  $("tilemap").innerHTML = Object.entries(GRID).map(([code, [c, r, name]]) => {
    const d = live[code];
    if (!d) return `<span class="tile ghost" style="grid-column:${c + 1};grid-row:${r + 1}" title="${name}">${code.toUpperCase()}</span>`;
    const st = cell(d), heat = st.value !== undefined ? `--heat:${Math.round(st.value * 100)}%` : "";
    return `<button type="button" role="listitem" class="tile live ${st.state}${code === chosen ? " chosen" : ""}" data-code="${code}"
      style="grid-column:${c + 1};grid-row:${r + 1};${heat}" aria-pressed="${code === chosen}">
      <b>${code.toUpperCase()}</b><span lang="ar">${d.ar}</span>${st.value !== undefined ? `<em>${st.value.toFixed(2)}</em>` : ""}</button>`;
  }).join("");
}

function fmt(n) { return n === null || n === undefined ? "not yet" : n.toLocaleString(); }

function card() {
  const d = D.dialects.find(x => x.code === chosen), st = cell(d), m = D.matrix?.["mrr@10"];
  const own = m?.[`${d.code}->${d.code}`], egm = m?.[`eg->${d.code}`];
  let result;
  if (own !== undefined) {
    const model = d.code === "eg" ? "" : `<div class="mc-row"><span>With the Egyptian model</span><b>${egm?.toFixed(3) ?? "not run"}</b></div>`;
    result = `<div class="mc-row big"><span>MRR@10 with its own model</span><b>${own.toFixed(3)}</b></div>${model}`;
  } else if (d.code === "eg" && D.v1?.["eg->eg"] !== undefined) {
    result = `<div class="mc-row big"><span>MRR@10 with its own model</span><b>${D.v1["eg->eg"].toFixed(3)}</b></div>
      <div class="mc-row"><span>With the Moroccan model</span><b>${D.v1["ma->eg"]?.toFixed(3) ?? "not run"}</b></div>
      <p class="mc-wait">Casablanca Egypt test, frozen v1 run. The other dialects are scored in the final run.</p>`;
  } else if (st.state === "ready") {
    result = `<p class="mc-wait">Whisper has transcribed this dialect. Its scores come from the final test run.</p>`;
  } else {
    result = `<p class="mc-wait"><span class="pulse"></span>Whisper is transcribing this dialect now.</p>`;
  }
  $("map-card").innerHTML = `<p class="mc-ar" lang="ar">${d.ar}</p><h3>${esc(d.name)}</h3>
    <div class="mc-row"><span>Training clips</span><b>${fmt(d.clips.train)}</b></div>
    <div class="mc-row"><span>Test clips</span><b>${fmt(d.clips.test)}</b></div>
    <div class="mc-row"><span>Test phrases</span><b>${fmt(d.test_queries)}</b></div>
    <div class="mc-row"><span>Transcribed by Whisper</span><b>${d.decoded ? `${fmt(d.decoded)} clips` : "in progress"}</b></div>
    <div class="mc-result">${result}</div>`;
}

function matrix() {
  const m = D.matrix?.["mrr@10"];
  if (!m) { $("matrix").innerHTML = `<p class="ev-note">The full eight by eight matrix (every model on every dialect) appears here after the final run.</p>`; return; }
  const codes = D.dialects.map(d => d.code);
  const head = `<tr><th>Model \\ test set</th>${codes.map(c => `<th>${c.toUpperCase()}</th>`).join("")}</tr>`;
  const rows = codes.map(r => `<tr><th>${r.toUpperCase()}</th>${codes.map(c => {
    const v = m[`${r}->${c}`];
    return v === undefined ? "<td>-</td>" : `<td class="${r === c ? "diag" : ""}" style="--heat:${Math.round(v * 100)}%">${v.toFixed(2)}</td>`;
  }).join("")}</tr>`).join("");
  const s4 = D.matrix["S-4"];
  $("matrix").innerHTML = `<table class="heat">${head}${rows}</table>${s4 ? `<p class="ev-note">In-dialect model against the Egyptian model, mean over the six new dialects:
    <b>${s4.mean_of_dialect_diffs >= 0 ? "+" : ""}${s4.mean_of_dialect_diffs.toFixed(3)}</b>, p = ${s4.p_two_sided.toFixed(3)}.</p>` : ""}`;
}

async function init() {
  const [res, dia] = await Promise.all([api("/api/results"), api("/api/dialects")]);
  bars(res);
  D = dia;
  map(); card(); matrix();
  $("tilemap").addEventListener("click", e => {
    const t = e.target.closest(".tile.live");
    if (!t) return;
    chosen = t.dataset.code; map(); card();
  });
}

init().catch(err => { document.querySelector("main").insertAdjacentHTML("beforeend", `<p class="empty">Could not load the numbers: ${esc(err.message)}</p>`); });
