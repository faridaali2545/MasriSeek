// Small SVG charts for the story pages, drawn by hand so the site needs no chart library.
// Colours come from CSS classes (.s-ms MasriSeek, .s-kw keyword search, .s-soft, .s-gold), so both themes work.
import { esc } from "/js/nav.js";

const W = 640, H = 300, M = { l: 52, r: 18, t: 16, b: 44 };

function scale(d0, d1, r0, r1, log = false) {
  const f = log ? Math.log10 : (v => v);
  return v => r0 + ((f(v) - f(d0)) / (f(d1) - f(d0))) * (r1 - r0);
}

function axes(x, y, xs, ys) {
  const gx = x.ticks.map(t => `<g class="ctick" transform="translate(${xs(t)},${H - M.b})"><line y2="5"/><text y="18">${x.fmt ? x.fmt(t) : t}</text></g>`).join("");
  const gy = y.ticks.map(t => `<g class="ctick" transform="translate(${M.l},${ys(t)})"><line x2="${W - M.l - M.r}" class="grid"/><text x="-8" dy="0.32em" text-anchor="end">${y.fmt ? y.fmt(t) : t}</text></g>`).join("");
  return `${gy}${gx}<text class="axis-label" x="${(M.l + W - M.r) / 2}" y="${H - 6}" text-anchor="middle">${esc(x.label)}</text>
    <text class="axis-label" transform="translate(14,${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle">${esc(y.label)}</text>`;
}

// series: [{name, cls, pts: [[x, y]], dots}], marks: [{x, y, cls, label}]
export function lineChart({ series, x, y, marks = [], title }) {
  const xs = scale(x.min, x.max, M.l, W - M.r, x.log), ys = scale(y.min, y.max, H - M.b, M.t);
  const lines = series.map(s => {
    const d = s.pts.map(([a, b], i) => `${i ? "L" : "M"}${xs(a).toFixed(1)} ${ys(b).toFixed(1)}`).join("");
    const dots = s.dots ? s.pts.map(([a, b]) => `<circle class="dot-pt" cx="${xs(a)}" cy="${ys(b)}" r="4"/>`).join("") : "";
    return `<g class="series ${s.cls}"><path d="${d}" pathLength="1"/>${dots}</g>`;
  }).join("");
  const mk = marks.map(m => `<g class="mark ${m.cls || ""}" transform="translate(${xs(m.x)},${ys(m.y)})"><circle r="6"/><text x="10" dy="-8">${esc(m.label)}</text></g>`).join("");
  const legend = series.map(s => `<span class="lg ${s.cls}"><i></i>${esc(s.name)}</span>`).join("");
  return `<figure class="chart">${title ? `<figcaption>${esc(title)}</figcaption>` : ""}<div class="legend">${legend}</div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title || "chart")}">${axes(x, y, xs, ys)}${lines}${mk}</svg></figure>`;
}

// rows: [{label, group, est, lo, hi, n}] drawn as estimates with 95% intervals around a zero line
export function forest({ rows, min, max, label, title }) {
  const rh = 30, h = rows.length * rh + 54, l = 170, r = 70, w = W;
  const xs = scale(min, max, l, w - r);
  const ticks = [min, (min + max) / 2, 0, max].filter((v, i, a) => a.indexOf(v) === i).sort((a, b) => a - b);
  let gprev = null;
  const body = rows.map((d, i) => {
    const yy = 20 + i * rh + rh / 2;
    const head = d.group !== gprev ? `<text class="f-group" x="0" y="${yy - 2}">${esc(d.group)}</text>` : "";
    gprev = d.group;
    const cls = d.lo > 0 ? "pos" : d.hi < 0 ? "neg" : "flat";
    return `${head}<text class="f-label" x="${l - 12}" y="${yy}" dy="0.32em" text-anchor="end">${esc(d.label)}</text>
      <g class="f-row ${cls}"><line x1="${xs(Math.max(d.lo, min))}" x2="${xs(Math.min(d.hi, max))}" y1="${yy}" y2="${yy}"/>
      <circle cx="${xs(d.est)}" cy="${yy}" r="5.5"/></g>
      <text class="f-n" x="${w - r + 10}" y="${yy}" dy="0.32em">${d.n} phrases</text>`;
  }).join("");
  const axis = ticks.map(t => `<g class="ctick" transform="translate(${xs(t)},${h - 30})"><text y="14">${t > 0 ? "+" : ""}${t.toFixed(2)}</text></g>`).join("");
  return `<figure class="chart">${title ? `<figcaption>${esc(title)}</figcaption>` : ""}
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title || "chart")}">
    <line class="zero" x1="${xs(0)}" x2="${xs(0)}" y1="10" y2="${h - 34}"/>${body}${axis}
    <text class="axis-label" x="${(l + w - r) / 2}" y="${h - 2}" text-anchor="middle">${esc(label)}</text></svg></figure>`;
}

// draw each line once when its chart scrolls into view
export function reveal(root = document) {
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("drawn"); io.unobserve(e.target); }
  }), { threshold: 0.3 });
  root.querySelectorAll(".chart:not(.drawn)").forEach(c => io.observe(c));
}
