// Small SVG charts for Evidence, drawn by hand so the site needs no chart library. Colours come from CSS classes
// (.s-ms MasriSeek violet, .s-kw keyword search graphite, .s-soft the letter-swap stage), so both themes work.
// Every figure has a title that states its finding and a table view of the same numbers.
import { esc } from "./nav.js";

// phones get a narrower drawing, so SVG text stays near its CSS size instead of shrinking with the viewBox
const NARROW = matchMedia("(max-width: 600px)").matches;
const W = NARROW ? 380 : 640, H = NARROW ? 280 : 300, M = { l: 56, r: 18, t: 16, b: 46 };

function scale(d0, d1, r0, r1, log = false) {
  const f = log ? Math.log10 : (v => v);
  return v => r0 + ((f(v) - f(d0)) / (f(d1) - f(d0))) * (r1 - r0);
}

// the same numbers as a table, folded under the figure
export function tableView(head, rows, caption = "The numbers") {
  return `<details class="tview"><summary>${esc(caption)}</summary><div class="tview-in"><table>
    <thead><tr>${head.map(h => `<th scope="col">${esc(h)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(r => `<tr>${r.map((c, i) => i ? `<td>${esc(String(c))}</td>` : `<th scope="row">${esc(String(c))}</th>`).join("")}</tr>`).join("")}</tbody>
  </table></div></details>`;
}

function axes(x, y, xs, ys) {
  const gx = x.ticks.map(t => `<g class="ctick" transform="translate(${xs(t)},${H - M.b})"><line y2="5"/><text y="19" text-anchor="middle">${x.fmt ? x.fmt(t) : t}</text></g>`).join("");
  const gy = y.ticks.map(t => `<g class="ctick" transform="translate(${M.l},${ys(t)})"><line x2="${W - M.l - M.r}" class="grid"/><text x="-8" dy="0.32em" text-anchor="end">${y.fmt ? y.fmt(t) : t}</text></g>`).join("");
  return `${gy}${gx}<text class="axis-label" x="${(M.l + W - M.r) / 2}" y="${H - 6}" text-anchor="middle">${esc(x.label)}</text>
    <text class="axis-label" transform="translate(14,${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle">${esc(y.label)}</text>`;
}

// series: [{name, cls, pts: [[x, y]], dots}]; table: {head, rows} or null
export function lineChart({ series, x, y, title, table = null }) {
  const xs = scale(x.min, x.max, M.l, W - M.r, x.log), ys = scale(y.min, y.max, H - M.b, M.t);
  const lines = series.map(s => {
    const d = s.pts.map(([a, b], i) => `${i ? "L" : "M"}${xs(a).toFixed(1)} ${ys(b).toFixed(1)}`).join("");
    const dots = s.dots ? s.pts.map(([a, b]) => `<circle class="dot-pt" cx="${xs(a).toFixed(1)}" cy="${ys(b).toFixed(1)}" r="4.5"/>`).join("") : "";
    return `<g class="series ${s.cls}"><path d="${d}" pathLength="1"/>${dots}</g>`;
  }).join("");
  const legend = series.length > 1 ? `<div class="legend">${series.map(s => `<span class="lg ${s.cls}"><i></i>${esc(s.name)}</span>`).join("")}</div>` : "";
  return `<figure class="chart">${title ? `<figcaption>${esc(title)}</figcaption>` : ""}${legend}
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title || "chart")}">${axes(x, y, xs, ys)}${lines}</svg>
    ${table ? tableView(table.head, table.rows) : ""}</figure>`;
}

// one row per test set: keyword search (graphite) to MasriSeek (violet) on one axis, both labelled directly
export function dumbbell({ rows, min, max, title, label, sealed = false }) {
  const w = W, l = NARROW ? 112 : 200, r = 30, rh = 64, h = rows.length * rh + 50;
  const xs = scale(min, max, l, w - r);
  const ticks = [];
  for (let t = Math.ceil(min * 10) / 10; t <= max + 1e-9; t += 0.1) ticks.push(+t.toFixed(1));
  const grid = ticks.map(t => `<g class="ctick" transform="translate(${xs(t)},0)"><line class="grid" y1="8" y2="${h - 34}"/><text y="${h - 18}" text-anchor="middle">${t.toFixed(1)}</text></g>`).join("");
  const body = rows.map((d, i) => {
    const y = 34 + i * rh, a = xs(d.kw), b = xs(d.ms);
    return `<text class="db-name" x="0" y="${y}" dy="0.32em">${esc(d.name)}</text><text class="db-n" x="0" y="${y + 18}" dy="0.32em">${esc(d.note)}</text>
      <line class="db-link" x1="${a}" x2="${b}" y1="${y}" y2="${y}"/>
      <circle class="db-kw" cx="${a}" cy="${y}" r="7"/><circle class="db-ms" cx="${b}" cy="${y}" r="7"/>
      <text class="db-v kw" x="${a - 12}" y="${y - 14}" text-anchor="end">${d.kw.toFixed(3)}</text>
      <text class="db-v ms" x="${b + 12}" y="${y - 14}">${d.ms.toFixed(3)}</text>`;
  }).join("");
  return `<figure class="chart${sealed ? " sealed" : ""}">${title ? `<figcaption>${esc(title)}</figcaption>` : ""}
    <div class="legend"><span class="lg s-kw"><i class="dot"></i>Keyword search on five copies</span><span class="lg s-ms"><i class="dot"></i>MasriSeek</span></div>
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title || "chart")}">${grid}${body}
    <text class="axis-label" x="${(l + w - r) / 2}" y="${h - 2}" text-anchor="middle">${esc(label)}</text></svg>
    ${tableView(["Test set", "Keyword search", "MasriSeek", "Difference"], rows.map(d => [d.name, d.kw.toFixed(3), d.ms.toFixed(3), `${d.ms >= d.kw ? "+" : ""}${(d.ms - d.kw).toFixed(3)}`]))}</figure>`;
}

// rows: [{label, group, est, lo, hi, n}] drawn as estimates with 95% intervals around a zero line
export function forest({ rows, min, max, label, title }) {
  const rh = 30, h = rows.length * rh + 54, l = NARROW ? 150 : 170, r = NARROW ? 12 : 84, w = W;
  const xs = scale(min, max, l, w - r);
  const ticks = [min, min / 2, 0, max / 2, max];
  let gprev = null;
  const body = rows.map((d, i) => {
    const yy = 20 + i * rh + rh / 2;
    const head = d.group !== gprev && !NARROW ? `<text class="f-group" x="0" y="${yy}" dy="0.32em">${esc(d.group)}</text>` : "";
    gprev = d.group;
    const cls = d.lo > 0 ? "pos" : d.hi < 0 ? "neg" : "flat";
    return `${head}<text class="f-label" x="${l - 12}" y="${yy}" dy="0.32em" text-anchor="end">${esc(NARROW ? `${d.group}: ${d.label}` : d.label)}</text>
      <g class="f-row ${cls}"><line x1="${xs(Math.max(d.lo, min))}" x2="${xs(Math.min(d.hi, max))}" y1="${yy}" y2="${yy}"/>
      <circle cx="${xs(Math.max(min, Math.min(max, d.est)))}" cy="${yy}" r="5.5"/></g>
      ${NARROW ? "" : `<text class="f-n" x="${w - r + 12}" y="${yy}" dy="0.32em">${d.n} ${d.n === 1 ? "phrase" : "phrases"}</text>`}`;
  }).join("");
  const axis = ticks.map(t => `<g class="ctick" transform="translate(${xs(t)},${h - 30})"><text y="14" text-anchor="middle">${t > 0 ? "+" : ""}${t.toFixed(2)}</text></g>`).join("");
  return `<figure class="chart">${title ? `<figcaption>${esc(title)}</figcaption>` : ""}
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title || "chart")}">
    <line class="zero" x1="${xs(0)}" x2="${xs(0)}" y1="10" y2="${h - 34}"/>${body}${axis}
    <text class="axis-label" x="${(l + w - r) / 2}" y="${h - 2}" text-anchor="middle">${esc(label)}</text></svg>
    ${tableView(["Group", "Estimate", "95% interval", "Phrases"], rows.map(d => [`${d.group}: ${d.label}`, `${d.est >= 0 ? "+" : ""}${d.est.toFixed(3)}`,
      d.noci ? "not computed" : `${d.lo.toFixed(3)} to ${d.hi.toFixed(3)}`, d.n]))}</figure>`;
}

// draw each line once when its chart scrolls into view; data then sits still
export function reveal(root = document) {
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("drawn"); io.unobserve(e.target); }
  }), { threshold: 0.3 });
  root.querySelectorAll(".chart:not(.drawn)").forEach(c => io.observe(c));
}
