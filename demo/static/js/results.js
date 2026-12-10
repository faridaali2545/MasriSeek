// Evidence (Read): the sealed envelope, the registered claims, the held-out Egyptian results as a dumbbell,
// the development figures, and the dialect matrix on the violet ramp. Red only marks held-out figures.
import { api, esc, header } from "./nav.js";
import { dumbbell, forest, lineChart, reveal, tableView } from "./charts.js";
import { sealMark } from "./stamp.js";

header();
const $ = id => document.getElementById(id);
const f3 = v => v.toFixed(3);
const pct = v => `${Math.round(v * 100)}%`;
const sgn = v => `${v >= 0 ? "+" : "−"}${f3(Math.abs(v))}`;
const fmtN = n => n.toLocaleString("en");

// ---------- the sealed envelopes ----------
function envelope(res, dia) {
  const code = c => dia?.dialects?.find(d => d.code === c);
  const egd = code("eg"), mad = code("ma");
  const six = (dia?.dialects ?? []).filter(d => !["eg", "ma"].includes(d.code));
  const v1 = [
    res.eg_test && ["Casablanca Egypt test", `${egd ? `${fmtN(egd.clips.test)} clips, ` : ""}${res.eg_test.n} phrases`],
    res.mgb3_test && ["MGB-3 test, a different corpus", `${res.mgb3_test.n} phrases`],
  ].filter(Boolean);
  const v2 = [
    res.mgb3u_test && ["The official MGB-3 test, never used before", `${res.mgb3u_test.n} phrases`],
    res.ma_test && ["Casablanca Morocco test", `${mad ? `${fmtN(mad.clips.test)} clips, ` : ""}${res.ma_test.n} phrases`],
    res.mgb3u_test && six.length && ["Six more dialects' tests", `${fmtN(six.reduce((a, d) => a + (d.test_queries || 0), 0))} phrases`],
  ].filter(Boolean);
  const block = (tag, date, sets) => `<div class="env-block"><div class="env-tag">${sealMark("Sealed")}<span>Tag <code>${tag}</code>, frozen <span class="num">${date}</span>, opened once</span></div>
    <ul class="env-list">${sets.map(([a, b]) => `<li><span>${a}</span><span class="num">${b}</span></li>`).join("")}</ul></div>`;
  $("envelope").innerHTML = block("spec-v1", "4 Dec 2026", v1) + (v2.length ? block("spec-v2", "9 Dec 2026", v2)
    : `<p class="env-next">The six-dialect test is sealed the same way, at tag <code>spec-v2</code>, and its numbers replace the waiting rows below.</p>`);
}

// ---------- held-out results ----------
const HELD = [["eg_test", "Casablanca Egypt test", "v1"], ["mgb3_test", "MGB-3 test", "v1"],
  ["mgb3u_test", "Official MGB-3 test", "v2"], ["ma_test", "Casablanca Morocco test", "v2"]];
function heldOut(res) {
  const rows = HELD.filter(([k]) => res[k]).map(([k, name, v]) => ({
    name, note: `${res[k].n} phrases, ${v} run`, kw: res[k].mrr["B2-5b"], ms: res[k].mrr.S2,
  }));
  if (!rows.length) { $("dumbbell").innerHTML = `<p class="empty">The held-out results are not in this copy.</p>`; return; }
  const lo = Math.floor(Math.min(...rows.map(r => r.kw)) * 10 - 1) / 10, hi = Math.min(1, Math.ceil(Math.max(...rows.map(r => r.ms)) * 10 + 0.5) / 10);
  const u = res.mgb3u_test;
  const title = u ? `Ahead on all ${rows.length} held-out sets, but on the official MGB-3 by only ${sgn(u.mrr.S2 - u.mrr["B2-5b"])}`
    : `MasriSeek is ahead on both: +${f3(rows[0].ms - rows[0].kw)} on Casablanca Egypt${rows[1] ? `, +${f3(rows[1].ms - rows[1].kw)} on MGB-3` : ""}`;
  $("dumbbell").innerHTML = dumbbell({ rows, min: lo, max: hi, sealed: true, label: "MRR@10", title });
  const p2 = u?.primary, p = res.eg_test?.primary;
  const v2 = p2 ? `<p class="note">${sealMark("Held-out")} The v2 primary claim, MasriSeek against keyword search on the official MGB-3 test:
    <b class="num">${sgn(p2.mean_diff)}</b> MRR@10, p = <span class="num">${f3(p2.p_value)}</span> (paired randomization over ${p2.n_queries} phrases),
    95% interval <span class="num">${sgn(p2.ci_low)}</span> to <span class="num">${sgn(p2.ci_high)}</span>. The interval includes zero, so the claim does not hold.
    Keyword search is already at <span class="num">${f3(u.mrr["B2-5b"])}</span> there, which leaves little room.</p>` : "";
  const v1 = p ? `<p class="note">${sealMark("Held-out")} The v1 registered test, on the Egypt test set:
    <b class="num">+${f3(p.mean_diff)}</b> MRR@10, p = <span class="num">${f3(p.p_value)}</span> (paired randomization over ${p.n_queries} phrases),
    95% interval <span class="num">${f3(p.ci_low)}</span> to <span class="num">${f3(p.ci_high)}</span>. Significant, but under the +0.05 registered as the v1 target, so that target was not met.</p>` : "";
  $("primary").innerHTML = v2 + v1;
}

// ---------- registered claims ----------
const CLAIMS = [
  ["P1", "MasriSeek finds the phrase earlier than keyword search", "MGB-3u test", "Primary"],
  ["S-1", "Checking the audio adds to the letter swaps", "MGB-3u test", "Retrieval"],
  ["S-2", "A third re-ranking stage adds more", "MGB-3u test", "Retrieval"],
  ["S-3", "A Moroccan error model beats the Egyptian one on Moroccan speech", "Morocco test", "Retrieval"],
  ["S-4", "A model per dialect beats the Egyptian model, over six dialects", "Six dialect tests", "Retrieval"],
  ["S-5", "MasriSeek finds more of every mention (ATWV, β 40)", "MGB-3u test", "Retrieval"],
  ["Q-1", "Pitch adds to the words for spotting questions", "Egypt test", "Questions"],
  ["Q-2", "Questions with no question word end higher than statements", "Egypt test", "Questions"],
  ["Q-3", "Questions with a question word end lower than those without", "Egypt test", "Questions"],
  ["Q-4", "The rise-fall shape helps in Moroccan", "Morocco test", "Questions"],
  ["C-1", "The stamp is right at least 90% of the time", "MGB-3u test", "Criteria"],
  ["C-3", "It says “not in the recordings” for absent phrases", "MGB-3u test", "Criteria"],
  ["C-4", "The stamp holds when checked by ear", "MGB-3u test", "Criteria"],
];
const MARK = {
  hold: `<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="currentColor"/><path d="m6 10.4 2.7 2.6L14 7.6" fill="none" stroke="var(--sheet)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  fail: `<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="m7 7 6 6M13 7l-6 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`,
  wait: `<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="0.1 4" stroke-linecap="round"/></svg>`,
  dropped: `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 10h10" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`,
};
const WORD = { hold: "Holds", fail: "Does not hold", wait: "Waiting for the sealed run", dropped: "Dropped before the test", info: "Reported" };

function claims(cl) {
  const have = cl && !cl.missing;
  const num = v => v === null || v === undefined ? "" : Math.abs(v) < 0.001 ? v.toExponential(1) : f3(v);
  let fam = null;
  const rows = CLAIMS.map(([id, what, set, family]) => {
    const r = have ? cl[id] : null;
    let est = "", p = "", holm = "", state, word;
    if (id === "S-2") { state = "dropped"; est = "Missed its bar on development"; }
    else if (!r) { state = "wait"; }
    else if (id === "C-4" && r.bound !== undefined) { state = "info"; word = "Checked by one listener"; est = `${f3(r.estimate)} said by ear, lower bound ${f3(r.bound)}`; }
    else if (id === "C-3" && r.S2) { state = "info"; est = `${pct(r.S2.absent_rate)} of absent phrases, ${pct(r.S2.present_rate)} of present ones`; }
    else {
      est = id === "C-1" && r.bound !== undefined ? `${f3(r.estimate)}, lower bound ${f3(r.bound)}`
        : r.estimate !== undefined ? `${r.estimate >= 0 ? "+" : "−"}${num(Math.abs(r.estimate))}` : "";
      p = num(r.p); holm = num(r.p_holm);
      const pp = r.p_holm ?? r.p;
      state = r.met === true || (pp !== undefined && pp < 0.05) ? "hold" : r.met === false || pp !== undefined ? "fail" : "info";
    }
    const group = family !== fam ? `<tr class="fam"><th colspan="5" scope="rowgroup">${family}</th></tr>` : "";
    fam = family;
    return `${group}<tr class="${state}"><td class="c-id num">${id}</td><td>${esc(what)}<small>${esc(set)}</small></td>
      <td class="c-v"><span class="cv">${MARK[state] || ""}${word || WORD[state]}</span>${est ? `<small class="num">${esc(est)}</small>` : ""}</td><td class="num">${p}</td><td class="num">${holm}</td></tr>`;
  }).join("");
  $("claims").innerHTML = `<div class="table-wrap"><table class="claims"><thead><tr><th scope="col"><span class="sr-only">ID</span></th><th scope="col">Claim</th><th scope="col">Verdict</th><th scope="col">p</th><th scope="col">p, Holm</th></tr></thead>
    <tbody>${rows}</tbody></table></div>${have ? `<p class="note">Tested once, from tag <code>spec-v2</code>, on 9 and 10 Dec 2026. Q-3 predicts a lower ending, so its negative effect is the predicted direction. The listening check, C-4, had one listener instead of the two registered, so it has no agreement score.</p>`
      : `<p class="note">These claims are tested once, from tag <code>spec-v2</code>. Their verdicts appear here after that run.</p>`}`;
}

// ---------- development ----------
const DEV = {};

function mapName(k) {
  const [kind, feats] = k.replace("]", "").split("[");
  const n = feats.split(",");
  const name = { logreg: "Logistic", gmm_bic: "Mixture", platt: "Platt" }[kind] || kind;
  return n.length > 1 ? `${name}, ${n.length} features` : `${name}, ${n[0]}`;
}

const SPLITS = {
  mgb3u_test: { held: true, name: "the official MGB-3 test" }, ma_test: { held: true, name: "Moroccan speech" },
  eg_dev: { held: false, name: "Egypt dev" }, mgb3_test: { held: false, name: "MGB-3 dev" },
};
function trust(split) {
  const det = DEV[`detect_${split}`], S = SPLITS[split];
  if (!det || det.missing) { $("trust-stats").innerHTML = ""; $("risk").innerHTML = ""; return; }
  const b = det.S2.badge, a = det.S2.abstain, rc = det.S2.risk_coverage;
  const clears = b.one_sided_lower_95 >= 0.9;
  $("trust-title").textContent = !S.held ? "Can you trust the stamp? On development clips, yes"
    : clears ? `Can you trust the stamp? On ${S.name}, never seen before, yes` : `Can you trust the stamp? On ${S.name}, less`;
  $("trust-sub").innerHTML = !S.held ? "The probability model was fitted on these sets, so these numbers are in-sample."
    : `${sealMark("Held-out")} The probability model and the stamp threshold were fitted on development sets and frozen before these clips were scored.${split === "ma_test" ? " Moroccan is a different dialect from the one it was fitted on, so this is an off-domain check, not a registered claim." : ""}`;
  $("trust-stats").innerHTML = `
    <div class="stat"><b class="num">${pct(b.precision)}</b><span>of stamped answers were right, <span class="num">${b.correct}</span> of <span class="num">${b.n}</span>. The lower 95% bound, <span class="num">${pct(b.one_sided_lower_95)}</span>, ${clears ? "clears" : "falls short of"} the 90% target.</span></div>
    <div class="stat"><b class="num">${pct(b.coverage)}</b><span>of phrases got the stamp on their top result.</span></div>
    ${a ? `<div class="stat"><b class="num">${pct(a.absent_rate)}</b><span>of absent phrases got “not in these recordings”, against <span class="num">${pct(a.present_rate)}</span> of phrases that are there.</span></div>` : ""}`;
  const curve = side => {
    const c = det[side].risk_coverage.curve;
    return c.coverage.map((x, i) => [x, c.risk[i]]).filter((_, i) => i % 2 === 0 || i === c.coverage.length - 1);
  };
  const at = (side, cov) => { const c = det[side].risk_coverage.curve; let k = c.coverage.findIndex(x => x >= cov); if (k < 0) k = c.coverage.length - 1; return c.risk[k]; };
  const ymax = Math.max(0.3, Math.ceil((Math.max(det["B2-5b"].risk_coverage.error_all, rc.error_all) + 0.02) * 10) / 10);
  $("risk").innerHTML = lineChart({
    title: rc.coverage_at_5pct_risk > 0 ? `Answer fewer, be wrong less: at 5% risk MasriSeek still answers ${pct(rc.coverage_at_5pct_risk)} of phrases`
      : `Answer fewer, be wrong less: answering half the phrases, MasriSeek is wrong on ${pct(at("S2", 0.5))}`,
    series: [{ name: "Keyword search", cls: "s-kw", pts: curve("B2-5b") }, { name: "MasriSeek", cls: "s-ms", pts: curve("S2") }],
    x: { label: "Share of phrases answered, most confident first", min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: pct },
    y: { label: "Share of wrong top results", min: 0, max: ymax, ticks: Array.from({ length: Math.round(ymax * 10) + 1 }, (_, i) => +(i / 10).toFixed(1)).filter((t, i, arr) => arr.length <= 6 || i % 2 === 0), fmt: pct },
    table: { head: ["Answered", "Keyword search wrong", "MasriSeek wrong"], rows: [0.25, 0.5, 0.75, 1].map(c => [pct(c), pct(at("B2-5b", c)), pct(at("S2", c))]) },
  });
  const cal = DEV.calibration_dev?.S2;
  if (cal) {
    const maps = Object.entries(cal.maps).sort((x, y) => x[1].cllr - y[1].cllr);
    const top = Math.max(...maps.map(([, m]) => m.cllr));
    $("cllr").innerHTML = `<figure class="chart"><figcaption>Six ways to turn scores into probabilities; the chosen one costs least</figcaption>
      <div class="hbars">${maps.map(([k, m]) => `<div class="hb ${k === cal.chosen ? "on" : ""}"><span class="hb-l">${esc(mapName(k))}${k === cal.chosen ? " (chosen)" : ""}</span>
      <span class="hb-t"><i style="width:${(m.cllr / top * 100).toFixed(1)}%"></i></span><span class="hb-v num">${f3(m.cllr)}</span></div>`).join("")}</div>
      <p class="chart-note">C<sub>llr</sub> on both development sets, lower is better.</p>
      ${tableView(["Calibrator", "Cllr"], maps.map(([k, m]) => [mapName(k), f3(m.cllr)]))}</figure>`;
  }
}

function atwv() {
  const betas = [10, 25, 40, 100, 999.9], s = [];
  const held = DEV.detect_mgb3u_test && !DEV.detect_mgb3u_test.missing;
  const second = held ? ["mgb3u_test", "official MGB-3 test"] : ["mgb3_test", "MGB-3"];
  for (const [split, name] of [["eg_dev", "Egypt dev"], second]) {
    const det = DEV[`detect_${split}`];
    if (!det || det.missing) continue;
    for (const [side, label, cls] of [["B2-5b", "Keyword search", "s-kw"], ["S2", "MasriSeek", "s-ms"]])
      s.push({ name: `${label}, ${name}`, cls: `${cls}${split === second[0] ? " dashed" : ""}`, dots: true,
        pts: betas.map(b => [b, det[side].atwv_qst[b.toFixed(1)]]).filter(p => p[1] !== undefined) });
  }
  const d5 = DEV.detect_eg_dev?.["S-5"], h5 = held ? DEV.detect_mgb3u_test["S-5"] : null, hc = DEV.claims?.["S-5"];
  const pv = v => v < 0.001 ? "< 0.001" : f3(v);
  $("atwv").innerHTML = lineChart({
    title: h5 ? `On the held-out MGB-3 MasriSeek leads at every β, but at β 40 by only +${f3(h5.mean_diff)} (p ${pv(h5.p_value)}${hc?.p_holm !== undefined ? `, ${f3(hc.p_holm)} after Holm` : ""}): not significant`
      : d5 ? `MasriSeek leads at every β; at β 40 on Egypt dev by +${f3(d5.mean_diff)} (p ${pv(d5.p_value)})` : "ATWV by β",
    series: s, x: { label: "β, the cost of a false alarm", min: 10, max: 999.9, log: true, ticks: [10, 25, 40, 100, 999.9], fmt: v => v > 900 ? "1000" : v },
    y: { label: "ATWV", min: 0.3, max: 1, ticks: [0.4, 0.6, 0.8, 1] },
    table: { head: ["Series", ...betas.map(b => `β ${b > 900 ? 1000 : b}`)], rows: s.map(x => [x.name, ...x.pts.map(p => f3(p[1]))]) },
  });
}

function strata(split) {
  const c = DEV[`covariates_${split}`];
  if (!c || c.missing) { $("forest").innerHTML = ""; return; }
  const names = { snr: "Recording noise", duration: "Clip length", rate: "Speaking rate", gender: "Speaker", code_switch: "Language", genre: "Programme" };
  const label = (g, k) => g === "gender" ? ({ F: "women", M: "men" }[k] || "not recorded") : g === "code_switch" ? k.replace("_", " ") :
    g === "genre" ? k.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase() :
    ({ snr: { low: "noisy", mid: "middle", high: "clean" }, duration: { low: "short", mid: "middle", high: "long" }, rate: { low: "slow", mid: "middle", high: "fast" } }[g]?.[k] || k);
  const rows = [];
  for (const [g, groups] of Object.entries(c.strata))
    for (const [k, v] of Object.entries(groups)) {
      if (v.mean_diff === undefined) continue;
      rows.push({ group: names[g] || g, label: label(g, k), est: v.mean_diff, lo: v.ci_low ?? v.mean_diff, hi: v.ci_high ?? v.mean_diff, n: v.queries, noci: v.ci_low === undefined });
    }
  const up = rows.filter(r => !r.noci && r.lo > 0).map(r => r.label), down = rows.filter(r => !r.noci && r.hi < 0).map(r => r.label);
  const title = `${up.length ? `Clear gains for ${up.join(", ")}` : "No group with a clear gain"}; ${down.length ? `clearly worse for ${down.join(", ")}` : "no group where it is clearly worse"}`;
  const ext = Math.max(0.2, Math.ceil(Math.max(...rows.map(r => Math.max(Math.abs(r.lo), Math.abs(r.hi)))) * 10) / 10);
  $("forest").innerHTML = forest({ rows, min: -ext, max: ext, label: "MRR@10, MasriSeek minus keyword search", title });
}

function scaleChart() {
  const held = DEV.scale_mgb3u_test && !DEV.scale_mgb3u_test.missing;
  const sc = held ? DEV.scale_mgb3u_test : DEV.scale_mgb3_test;
  if (!sc || sc.missing) return;
  const by = {};
  for (const r of sc.runs) ((by[r.system] ??= {})[r.size] ??= []).push(r["mrr@10"]);
  const series = Object.entries(by).map(([sys, m]) => ({
    name: sys === "S1" ? "MasriSeek, letter swaps only" : "Keyword search", cls: sys === "S1" ? "s-soft" : "s-kw", dots: true,
    pts: Object.entries(m).map(([size, v]) => [Number(size), v.reduce((a, b) => a + b, 0) / v.length]).sort((a, b) => a[0] - b[0]),
  }));
  const sizes = series[0].pts.map(p => p[0]);
  const drop = s => sgn(s.pts.at(-1)[1] - s.pts[0][1]);
  const title = held ? `From ${fmtN(sizes[0])} to ${fmtN(sizes.at(-1))} recordings both lose a little: ${series.map(s => `${s.name.toLowerCase().startsWith("masriseek") ? "MasriSeek's letter swaps" : "keyword search"} ${drop(s)}`).join(", ")}`
    : "Both lose a little as the archive grows; this run measures the letter-swap stage, without the audio check";
  $("scale").innerHTML = lineChart({ title,
    series, x: { label: "Recordings in the archive", min: held ? sizes[0] : 200, max: held ? sizes.at(-1) : 4000, log: true, ticks: sizes },
    y: { label: "MRR@10", min: 0.7, max: 0.95, ticks: [0.7, 0.8, 0.9] },
    table: { head: ["Recordings", ...series.map(s => s.name)], rows: sizes.map((z, i) => [z, ...series.map(s => f3(s.pts[i][1]))]) } });
}

function s3() {
  const d = DEV.s3_eg_dev;
  if (!d || d.missing) return;
  const base = d.setups.C0["mrr@10"];
  const desc = { C0: "MasriSeek as is, top 20", C1: "+ keyword score, top 20", C2: "Top 50", C3: "+ keyword score, top 50" };
  const top = 0.012;
  $("s3").innerHTML = `<figure class="chart"><figcaption>Best gain +${d.gain.toFixed(4)}, under the +0.01 bar: not registered</figcaption>
    <div class="hbars bar-line" style="--bar:${(0.01 / top * 100).toFixed(1)}%">${Object.entries(d.setups).map(([k, v]) => {
      const g = v["mrr@10"] - base;
      return `<div class="hb"><span class="hb-l">${desc[k] || k}</span><span class="hb-t"><i style="width:${(Math.max(g, 0) / top * 100).toFixed(1)}%"></i><b></b></span><span class="hb-v num">${g >= 0 ? "+" : ""}${g.toFixed(4)}</span></div>`;
    }).join("")}</div><p class="chart-note">Gain over the current system, MRR@10 on Egypt dev. The upright line is the +0.01 bar set beforehand.</p>
    ${tableView(["Setup", "Gain"], Object.entries(d.setups).map(([k, v]) => [desc[k] || k, (v["mrr@10"] - base).toFixed(4)]))}</figure>`;
}

function dev(split) {
  document.querySelectorAll(".segmented button").forEach(b => b.setAttribute("aria-checked", String(b.dataset.split === split)));
  trust(split); strata(split);
  reveal();
}

// ---------- dialects: the matrix on the violet ramp once the sealed run is in; the data table always ----------
function heat(v, lo, hi) {
  const k = Math.max(1, Math.min(5, 1 + Math.floor((v - lo) / Math.max(hi - lo, 1e-6) * 4.999)));
  return `background:var(--heat-${k});color:var(${k >= 4 ? "--heat-ink-dark" : "--heat-ink-light"})`;
}
function dialects(D) {
  const m = D.matrix?.["mrr@10"], codes = D.dialects.map(d => d.code), name = Object.fromEntries(D.dialects.map(d => [d.code, d.name]));
  if (m) {
    const vals = Object.values(m), lo = Math.min(...vals), hi = Math.max(...vals);
    const head = `<tr><th scope="col">Model ↓ / test set →</th>${codes.map(c => `<th scope="col" title="${name[c]}">${name[c]}</th>`).join("")}</tr>`;
    const rows = codes.map(r => `<tr><th scope="row">${name[r]}</th>${codes.map(c => {
      const v = m[`${r}->${c}`];
      return v === undefined ? `<td class="na">–</td>` : `<td class="${r === c ? "diag" : ""}" style="${heat(v, lo, hi)}">${v.toFixed(2)}</td>`;
    }).join("")}</tr>`).join("");
    const s4 = D.matrix["S-4"];
    $("matrix").innerHTML = `<figure class="chart sealed"><figcaption>${s4 ? `A model per dialect against the Egyptian model: ${sgn(s4.mean_of_dialect_diffs)} MRR@10 on average over six dialects (p = ${f3(s4.p_two_sided)})` : "Every model on every dialect, MRR@10"}</figcaption>
      <div class="table-wrap"><table class="heat">${head}${rows}</table></div><p class="chart-note">${sealMark("Held-out")} Outlined cells: each dialect's own model. Darker violet is higher.</p>
      ${s4?.per_dialect_diff ? (() => {
        const d = Object.entries(s4.per_dialect_diff), up = d.filter(([, v]) => v > 0), worst = d.reduce((a, b) => b[1] < a[1] ? b : a);
        return `<p class="chart-note">${up.length} of ${d.length} dialects' own models beat the Egyptian model, by ${f3(Math.min(...up.map(x => x[1])))} to ${f3(Math.max(...up.map(x => x[1])))};
          ${esc(name[worst[0]])}'s model, which training made worse on development clips, is ${f3(Math.abs(worst[1]))} behind and pulls the average below zero.</p>`;
      })() : ""}</figure>`;
  } else {
    $("matrix").innerHTML = `<p class="note">The eight-by-eight matrix, every model on every dialect, appears here after the sealed run at <code>spec-v2</code>.
      For now, on the Casablanca Egypt test set (v1, letter swaps only), the Egyptian model scores <span class="num">${D.v1?.["eg->eg"] !== undefined ? f3(D.v1["eg->eg"]) : "–"}</span>
      and the Moroccan model <span class="num">${D.v1?.["ma->eg"] !== undefined ? f3(D.v1["ma->eg"]) : "–"}</span> MRR@10.</p>`;
  }
  const fmt = n => n === null || n === undefined ? "–" : n.toLocaleString("en");
  $("dialects").innerHTML = `<div class="table-wrap"><table class="data"><caption>The eight Casablanca dialects</caption>
    <thead><tr><th scope="col">Dialect</th><th scope="col"></th><th scope="col">Training clips</th><th scope="col">Test clips</th><th scope="col">Test phrases</th><th scope="col">Transcribed by Whisper</th></tr></thead>
    <tbody>${D.dialects.map(d => `<tr><th scope="row">${esc(d.name)}</th><td lang="ar">${d.ar}</td><td class="num">${fmt(d.clips.train)}</td><td class="num">${fmt(d.clips.test)}</td>
      <td class="num">${fmt(d.test_queries)}</td><td class="num">${d.decoded ? fmt(d.decoded) : "In progress"}</td></tr>`).join("")}</tbody></table></div>`;
}

async function init() {
  const names = ["claims", "calibration_dev", "detect_eg_dev", "detect_mgb3_test", "covariates_eg_dev", "covariates_mgb3_test", "scale_mgb3_test", "s3_eg_dev",
    "detect_mgb3u_test", "detect_ma_test", "covariates_mgb3u_test", "covariates_ma_test", "scale_mgb3u_test"];
  const [res, dia, ...files] = await Promise.all([api("/api/results"), api("/api/dialects"), ...names.map(n => api(`/api/results/${n}`).catch(() => null))]);
  names.forEach((n, i) => DEV[n] = files[i]);
  envelope(res, dia);
  claims(DEV.claims);
  heldOut(res);
  atwv(); scaleChart(); s3();
  const have = s => DEV[`detect_${s}`] && !DEV[`detect_${s}`].missing;
  document.querySelectorAll(".segmented button").forEach(b => { if (SPLITS[b.dataset.split]?.held && !have(b.dataset.split)) b.remove(); });
  dev(have("mgb3u_test") ? "mgb3u_test" : "eg_dev");
  document.querySelector(".segmented").addEventListener("click", e => { const b = e.target.closest("button"); if (b) dev(b.dataset.split); });
  dialects(dia);
  reveal();
  addEventListener("beforeprint", () => document.querySelectorAll("details.tview").forEach(d => d.open = true));
}

init().catch(err => document.querySelector("main").insertAdjacentHTML("beforeend", `<p class="empty">Could not load the numbers: ${esc(err.message)}</p>`));
