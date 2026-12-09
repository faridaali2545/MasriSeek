// Evidence: the frozen v1 test numbers as bars, and the eight Casablanca dialects as a tile map.
import { api, esc, header } from "/js/nav.js";
import { forest, lineChart, reveal } from "/js/charts.js";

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
    p = ${p.p_value.toFixed(3)} (paired randomization over ${p.n_queries} phrases)${p.ci_low !== null && p.ci_low !== undefined ? `, 95% interval ${p.ci_low.toFixed(3)} to ${p.ci_high.toFixed(3)}` : ""}.
    Significant, but under the +0.05 registered as the v1 target, so that target was not met.`;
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

// ---------- registered claims ----------
const CLAIMS = [
  ["P1", "MasriSeek finds the phrase earlier than keyword search", "MGB-3u test", "primary"],
  ["S-1", "Checking the audio adds to the letter swaps", "MGB-3u test", "retrieval"],
  ["S-2", "A third re-ranking stage adds more", "MGB-3u test", "retrieval"],
  ["S-3", "A Moroccan error model beats the Egyptian one on Moroccan speech", "Morocco test", "retrieval"],
  ["S-4", "A model per dialect beats the Egyptian model, over six dialects", "six dialect tests", "retrieval"],
  ["S-5", "MasriSeek finds more of every mention (ATWV, β 40)", "MGB-3u test", "retrieval"],
  ["Q-1", "Pitch adds to the words for spotting questions", "Egypt test", "prosody"],
  ["Q-2", "Questions with no question word end higher than statements", "Egypt test", "prosody"],
  ["Q-3", "Questions with a question word end lower than those without", "Egypt test", "prosody"],
  ["Q-4", "The rise-fall shape helps in Moroccan", "Morocco test", "prosody"],
  ["C-1", "The seal is right at least 90% of the time", "MGB-3u test", "criterion"],
  ["C-3", "It says \"not in the recordings\" for absent phrases", "MGB-3u test", "criterion"],
  ["C-4", "The seal holds when checked by ear", "MGB-3u test", "criterion"],
];

function claims(cl) {
  const have = cl && !cl.missing;
  const fmt = v => v === null || v === undefined ? "" : Math.abs(v) < 0.001 ? v.toExponential(1) : v.toFixed(3);
  const rows = CLAIMS.map(([id, what, set, fam]) => {
    const r = have ? cl[id] : null;
    let est, p, holm, state;
    if (id === "S-2") { est = "Dropped: the stage missed its bar on development"; p = holm = ""; state = "dropped"; }
    else if (!r) { est = have ? "Not run" : "After the final run"; p = holm = ""; state = "wait"; }
    else {
      est = r.estimate !== undefined ? `${r.estimate >= 0 && id !== "C-1" ? "+" : ""}${fmt(r.estimate)}` : (r.met !== undefined ? (r.met ? "Met" : "Not met") : "Reported");
      p = fmt(r.p); holm = fmt(r.p_holm);
      const pp = r.p_holm ?? r.p;
      state = r.met === true || (pp !== undefined && pp < 0.05) ? "hold" : r.met === false || pp !== undefined ? "fail" : "info";
    }
    return `<tr class="${state}"><td class="c-id">${id}</td><td>${esc(what)}<small>${esc(set)}</small></td>
      <td class="c-est">${esc(est)}</td><td>${p}</td><td>${holm}</td></tr>`;
  }).join("");
  $("claims").innerHTML = `<table class="claims"><thead><tr><th></th><th>Claim</th><th>Estimate</th><th>p</th><th>p, Holm</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ---------- development charts ----------
let DEV = {};

function mapName(k) {
  const [kind, feats] = k.replace("]", "").split("[");
  const n = feats.split(",");
  const name = { logreg: "Logistic", gmm_bic: "Mixture", platt: "Platt" }[kind] || kind;
  return n.length > 1 ? `${name}, ${n.length} features` : `${name}, ${n[0]}`;
}

function pct(v) { return `${Math.round(v * 100)}%`; }

function trust(split) {
  const det = DEV[`detect_${split}`];
  if (!det || det.missing) { $("trust-stats").innerHTML = ""; return; }
  const b = det.S2.badge, a = det.S2.abstain, rc = det.S2.risk_coverage;
  $("trust-stats").innerHTML = `
    <div class="stat gold"><b>${pct(b.precision)}</b><span>of seals were right (${b.correct} of ${b.n}); the lower 95% bound is ${pct(b.one_sided_lower_95)}, over the 90% target</span></div>
    <div class="stat"><b>${pct(b.coverage)}</b><span>of phrases got a seal on their top result</span></div>
    <div class="stat dusk"><b>${pct(a.absent_rate)}</b><span>of absent phrases got "not in the recordings", against ${pct(a.present_rate)} of phrases that are there</span></div>`;
  const curve = side => {
    const c = det[side].risk_coverage.curve;
    return c.coverage.map((x, i) => [x, c.risk[i]]).filter((_, i) => i % 2 === 0 || i === c.coverage.length - 1);
  };
  $("risk").innerHTML = lineChart({
    title: `Answer fewer, be wrong less: at 5% risk MasriSeek still answers ${pct(rc.coverage_at_5pct_risk)}`,
    series: [{ name: "Keyword search", cls: "s-kw", pts: curve("B2-5b") }, { name: "MasriSeek", cls: "s-ms", pts: curve("S2") }],
    x: { label: "Share of phrases answered, most confident first", min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: pct },
    y: { label: "Share of wrong top results", min: 0, max: Math.max(0.3, det["B2-5b"].risk_coverage.error_all + 0.02), ticks: [0, 0.1, 0.2, 0.3], fmt: pct },
  });
  const cal = DEV.calibration_dev?.S2;
  if (cal) {
    const maps = Object.entries(cal.maps).sort((x, y) => x[1].cllr - y[1].cllr);
    const top = Math.max(...maps.map(([, m]) => m.cllr));
    $("cllr").innerHTML = `<figure class="chart"><figcaption>Six ways to turn scores into probabilities; the chosen one has the lowest cost</figcaption>
      <div class="hbars">${maps.map(([k, m], i) => `<div class="bar-row ${k === cal.chosen ? "ms" : "kw"}"><span class="bar-label">${esc(mapName(k))}</span>
      <span class="bar-track"><i style="--w:${(m.cllr / top * 100).toFixed(1)}%;animation-delay:${i * 70}ms"></i></span><span class="bar-val">${m.cllr.toFixed(3)}</span></div>`).join("")}</div>
      <p class="chart-note">C<sub>llr</sub>, both development sets, lower is better.</p></figure>`;
  }
}

function atwv() {
  const betas = [10, 25, 40, 100, 999.9];
  const s = [];
  for (const [split, name] of [["eg_dev", "Egypt dev"], ["mgb3_test", "MGB-3"]]) {
    const det = DEV[`detect_${split}`];
    if (!det || det.missing) continue;
    for (const [side, label, cls] of [["B2-5b", "keyword search", "s-kw"], ["S2", "MasriSeek", "s-ms"]]) {
      s.push({ name: `${label}, ${name}`, cls: `${cls}${split === "mgb3_test" ? " dashed" : ""}`, dots: true,
               pts: betas.map(b => [b, det[side].atwv_qst[b.toFixed(1)]]).filter(p => p[1] !== undefined) });
    }
  }
  const d5 = DEV.detect_eg_dev?.["S-5"];
  $("atwv").innerHTML = lineChart({
    title: d5 ? `MasriSeek leads at every β; at β 40 on Egypt dev by +${d5.mean_diff.toFixed(3)} (p ${d5.p_value < 0.001 ? "< 0.001" : d5.p_value.toFixed(3)})` : "ATWV by β",
    series: s, x: { label: "β, cost of a false alarm", min: 10, max: 999.9, log: true, ticks: [10, 25, 40, 100, 999.9], fmt: v => v > 900 ? "1000" : v },
    y: { label: "ATWV", min: 0.3, max: 1, ticks: [0.4, 0.6, 0.8, 1] },
  });
}

function strata(split) {
  const c = DEV[`covariates_${split}`];
  if (!c || c.missing) { $("forest").innerHTML = ""; return; }
  const names = { snr: "Recording noise", duration: "Clip length", rate: "Speaking rate", gender: "Speaker", code_switch: "Language" };
  const lab = { low: "noisy / short / slow", mid: "middle", high: "clean / long / fast" };
  const label = (g, k) => g === "gender" ? (k === "F" ? "women" : "men") : g === "code_switch" ? k.replace("_", " ") :
    ({ snr: { low: "noisy", mid: "middle", high: "clean" }, duration: { low: "short", mid: "middle", high: "long" }, rate: { low: "slow", mid: "middle", high: "fast" } }[g]?.[k] || lab[k] || k);
  const rows = [];
  for (const [g, groups] of Object.entries(c.strata)) {
    for (const [k, v] of Object.entries(groups)) {
      if (v.mean_diff === undefined) continue;
      rows.push({ group: names[g] || g, label: label(g, k), est: v.mean_diff, lo: v.ci_low ?? v.mean_diff, hi: v.ci_high ?? v.mean_diff,
                  n: v.queries, noci: v.ci_low === undefined });
    }
  }
  const up = rows.filter(r => !r.noci && r.lo > 0).map(r => r.label), down = rows.filter(r => !r.noci && r.hi < 0).map(r => r.label);
  const title = `${up.length ? `Clear gains for ${up.join(", ")}` : "No group with a clear gain"}; ${down.length ? `clearly worse for ${down.join(", ")}` : "no group where it is clearly worse"}`;
  $("forest").innerHTML = forest({ rows, min: -0.2, max: 0.2, label: "MRR@10, MasriSeek minus keyword search", title });
}

function scaleChart() {
  const sc = DEV.scale_mgb3_test;
  if (!sc || sc.missing) return;
  const by = {};
  for (const r of sc.runs) ((by[r.system] ??= {})[r.size] ??= []).push(r["mrr@10"]);
  const series = Object.entries(by).map(([sys, m]) => ({
    name: sys === "S1" ? "MasriSeek, letter swaps only" : "Keyword search", cls: sys === "S1" ? "s-soft" : "s-kw", dots: true,
    pts: Object.entries(m).map(([size, v]) => [Number(size), v.reduce((a, b) => a + b, 0) / v.length]).sort((a, b) => a[0] - b[0]),
  }));
  $("scale").innerHTML = lineChart({ title: "Both lose accuracy as the archive grows; this run measures the letter-swap stage, without the audio check",
    series, x: { label: "Recordings in the archive", min: 200, max: 4000, log: true, ticks: [238, 1000, 1900, 3583] },
    y: { label: "MRR@10", min: 0.7, max: 0.95, ticks: [0.7, 0.8, 0.9] } });
}

function s3() {
  const d = DEV.s3_eg_dev;
  if (!d || d.missing) return;
  const base = d.setups.C0["mrr@10"];
  const desc = { C0: "MasriSeek as is, top 20", C1: "+ keyword score, top 20", C2: "top 50", C3: "+ keyword score, top 50" };
  $("s3").innerHTML = `<figure class="chart"><figcaption>Best gain +${d.gain.toFixed(4)}, under the +0.01 bar: not registered</figcaption>
    <div class="s3">${Object.entries(d.setups).map(([k, v], i) => {
      const g = v["mrr@10"] - base;
      return `<div class="s3-row"><span class="bar-label">${desc[k] || k}</span><span class="s3-track"><i style="--w:${Math.max(g, 0) / 0.012 * 100}%;animation-delay:${i * 90}ms"></i><b style="left:${0.01 / 0.012 * 100}%"></b></span><span class="bar-val">${g >= 0 ? "+" : ""}${g.toFixed(4)}</span></div>`;
    }).join("")}</div><p class="chart-note">Gain over the current system, MRR@10 on Egypt dev. The gold line is the bar set beforehand.</p></figure>`;
}

function dev(split) {
  document.querySelectorAll(".dev-switch button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.split === split)));
  trust(split); strata(split);
  reveal();
}

async function init() {
  const names = ["claims", "calibration_dev", "detect_eg_dev", "detect_mgb3_test", "covariates_eg_dev", "covariates_mgb3_test",
                 "scale_mgb3_test", "s3_eg_dev"];
  const [res, dia, ...files] = await Promise.all([api("/api/results"), api("/api/dialects"), ...names.map(n => api(`/api/results/${n}`))]);
  names.forEach((n, i) => DEV[n] = files[i]);
  bars(res);
  claims(DEV.claims);
  atwv(); scaleChart(); s3();
  dev("eg_dev");
  document.querySelector(".dev-switch").addEventListener("click", e => { const b = e.target.closest("button"); if (b) dev(b.dataset.split); });
  D = dia;
  map(); card(); matrix();
  $("tilemap").addEventListener("click", e => {
    const t = e.target.closest(".tile.live");
    if (!t) return;
    chosen = t.dataset.code; map(); card();
  });
}

init().catch(err => { document.querySelector("main").insertAdjacentHTML("beforeend", `<p class="empty">Could not load the numbers: ${esc(err.message)}</p>`); });
