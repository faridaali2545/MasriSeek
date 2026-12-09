// Home: the problem on one real phrase, and three numbers that back the claims, each linked to its page.
import { PUBLIC, api, esc, header } from "./nav.js";
import { icon } from "./icons.js";
import { morph } from "./morph.js";

header();
const $ = id => document.getElementById(id);
if (!PUBLIC) $("home-go").innerHTML = `${icon("search")}Search`;

async function mishear(config) {
  const ix = config.indexes[0], q = ix.showcase?.[0]?.text;
  if (!q) return;
  const out = await api("/api/search", { query: q, index: ix.name, only_questions: false });
  const ms = out.sides.masriseek, kw = out.sides.b2;
  const hit = ms.results.find(r => r.relevant) || ms.results[0];
  const tr = await api(`/api/trace/${ix.name}/${encodeURIComponent(hit.clip_id)}?q=${encodeURIComponent(q)}`);
  $("mh-typed").textContent = q;
  $("mh-heard").innerHTML = tr.hyps[tr.hyp_rank - 1]?.html || hit.html;
  $("mh-swaps").innerHTML = tr.edits.slice(0, 6).map((e, k) => morph(e, k, 600)).join("");
  $("mh-outcome").innerHTML = `<div><span>Keyword search</span><b class="kw">${kw.first_correct ? `#${kw.first_correct}` : "Not in top 20"}</b></div>
    <div><span>MasriSeek</span><b class="ms">${ms.first_correct ? `#${ms.first_correct}` : "Not in top 20"}</b></div>`;
  $("mishear").hidden = false;
}

async function proof() {
  const [res, det, qe] = await Promise.all([api("/api/results"), api("/api/results/detect_eg_dev"), api("/api/results/question_eg_qdev")]);
  const rows = [];
  const p = res.eg_test?.primary;
  if (p) rows.push(["results.html", `+${p.mean_diff.toFixed(3)}`, "MRR@10 over keyword search on the held-out Egyptian test set",
    `p = ${p.p_value.toFixed(3)} over ${p.n_queries} phrases. Test set, frozen v1 run.`]);
  if (det && !det.missing) {
    const b = det.S2.badge;
    rows.push(["results.html", `${Math.round(b.precision * 100)}%`, "of results with the seal were right",
      `${b.correct} of ${b.n} on Egypt dev; the lower 95% bound, ${Math.round(b.one_sided_lower_95 * 100)}%, clears the 90% target. Development, in-sample.`]);
  }
  if (qe && !qe.missing) {
    const t = qe.threshold;
    rows.push(["questions.html", `${Math.round(t.recall_unmarked * 100)}%`, "of questions with no question word found by adding pitch",
      `Words alone find ${Math.round(t.recall_unmarked_text_only * 100)}%. Labelled Egypt clips, development.`]);
  }
  $("proof").innerHTML = rows.map(([href, num, what, note], k) => `<a class="proof-row" href="${href}" style="animation-delay:${200 + k * 120}ms">
    <b>${num}</b><span><strong>${what}</strong><small>${note}</small></span></a>`).join("");
}

if (PUBLIC) {                // no search here: the hero points to the story and the evidence instead
  $("home-form").outerHTML = `<p class="home-links"><a class="button" href="how.html">See how it works</a><a class="button ghost" href="results.html">See the evidence</a></p>`;
  proof().catch(e => console.error("proof", e));
} else api("/api/config").then(c => Promise.all([mishear(c).catch(e => console.error("mishear", e)), proof().catch(e => console.error("proof", e))]));
