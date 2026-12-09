// The verdict marks of صورة طبق الأصل. Shape first, then word, then colour:
//   certified: a violet double-ring stamp, "طبق الأصل", ring text with the bar it cleared (score >= tau)
//   check:     a dotted ring that says "راجِع" (check it): MasriSeek is not sure
//   absent:    an outline ring that says "لا يوجد": confident the phrase is not in these recordings
// The ink texture is a fixed speckle mask drawn once per stamp, never an animated filter.
import { DUR, SPRING, reduced } from "./motion.js";

let uid = 0;
function rng(seed) { return () => (seed = (seed * 16807) % 2147483647) / 2147483647; }

function speckles(seed) {
  const r = rng(seed), out = [];
  for (let i = 0; i < 70; i++) {
    const a = r() * Math.PI * 2, d = Math.sqrt(r()) * 50;
    out.push(`<circle cx="${(50 + Math.cos(a) * d).toFixed(1)}" cy="${(50 + Math.sin(a) * d).toFixed(1)}" r="${(0.4 + r() * 1.3).toFixed(2)}" fill="#000" fill-opacity="${(0.35 + r() * 0.5).toFixed(2)}"/>`);
  }
  return out.join("");
}

const LABEL = { certified: "طبق الأصل", check: "راجِع", absent: "لا يوجد" };
const SAY = { certified: "Certified: score over the bar", check: "Not sure: listen to check", absent: "Absent from these recordings" };

// kind: certified | check | absent. tau: shown on the certified ring. rot: degrees, -6 to +4.
export function stamp(kind, { tau = null, rot = kind === "certified" ? -4 : kind === "check" ? 3 : -2, label = LABEL[kind], title = SAY[kind] } = {}) {
  const id = `st${++uid}`, ink = kind === "certified" ? "var(--stamp)" : "var(--ink-2)";
  const ring = kind === "certified"
    ? `<circle cx="50" cy="50" r="47" fill="none" stroke="${ink}" stroke-width="2.4"/>
       <circle cx="50" cy="50" r="33" fill="none" stroke="${ink}" stroke-width="1.1"/>
       <path id="${id}p" d="M50 50 m-40 0 a40 40 0 1 1 80 0 a40 40 0 1 1 -80 0" fill="none"/>
       <text class="ring-text" fill="${ink}" font-size="9.5"><textPath href="#${id}p" startOffset="25%" text-anchor="middle">MASRISEEK${tau ? ` · τ ${tau}` : ""} · MASRISEEK</textPath></text>
       <text class="label-ar" x="50" y="55" text-anchor="middle" font-size="14" fill="${ink}" direction="rtl">${label}</text>`
    : `<circle cx="50" cy="50" r="46" fill="none" stroke="${ink}" stroke-width="${kind === "check" ? 2.6 : 1.6}" ${kind === "check" ? 'stroke-dasharray="1 6.2" stroke-linecap="round"' : ""}/>
       <text class="label-ar" x="50" y="58" text-anchor="middle" font-size="23" fill="${ink}" direction="rtl">${label}</text>`;
  return `<svg class="stamp-svg ${kind}" viewBox="0 0 100 100" role="img" aria-label="${title}" style="transform:rotate(${rot}deg)">
    <defs><mask id="${id}m" maskUnits="userSpaceOnUse" x="0" y="0" width="100" height="100"><rect width="100" height="100" fill="#fff"/>${speckles(uid * 977 + 13)}</mask></defs>
    <g class="ink" mask="url(#${id}m)">${ring}</g></svg>`;
}

// One verdict for a result row: the mark plus its word.
export function verdict(r, tau) {
  if (r.check) return `<span class="verdict certified">${stamp("certified", { tau })}<b>Certified</b></span>`;
  if (r.prob !== null && r.prob !== undefined) return `<span class="verdict check">${stamp("check")}<b>Check it</b></span>`;
  return `<span class="verdict dash"><svg viewBox="0 0 44 44" aria-hidden="true"><path d="M14 22h16" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>Text match only</span>`;
}

// The press: ring scales 1.08 -> 1 and turns to its angle (no overshoot), the ink spreads from the centre.
export function press(svg) {
  if (!svg || reduced()) return;
  const rot = parseFloat(svg.style.transform.replace(/[^-\d.]/g, "")) || -4;
  svg.animate([{ transform: `rotate(${rot + 5}deg) scale(1.08)`, opacity: 0 }, { opacity: 1, offset: 0.25 }, { transform: `rotate(${rot}deg) scale(1)`, opacity: 1 }],
    { duration: DUR.press, easing: SPRING, fill: "backwards" });
  svg.querySelector(".ink")?.animate([{ clipPath: "circle(0% at 50% 50%)" }, { clipPath: "circle(75% at 50% 50%)" }],
    { duration: 220, delay: 60, easing: SPRING, fill: "backwards" });
}

// The sealed badge: a wax-red square with 6 px corners and a pressed mark. Held-out figures only.
export function sealMark(text = "Sealed") {
  return `<span class="seal-mark"><svg viewBox="0 0 22 22" aria-hidden="true"><rect x="1" y="1" width="20" height="20" rx="6" fill="currentColor"/>
    <circle cx="11" cy="11" r="5.2" fill="none" stroke="var(--sheet)" stroke-width="1.3"/><circle cx="11" cy="11" r="1.8" fill="var(--sheet)"/></svg>${text}</span>`;
}

// A guilloche band: wrapped sine waves. Pass peaks (0..1) to draw it from a clip's own sound.
export function guilloche(w = 600, h = 220, { lines = 24, peaks = null, seed = 3 } = {}) {
  const r = rng(seed + 11), ph0 = r() * 6;
  const amp = x => peaks ? 10 + 34 * (peaks[Math.min(peaks.length - 1, Math.floor(x / w * peaks.length))] || 0) : 26;
  let d = "";
  for (let i = 0; i < lines; i++) {
    const ph = ph0 + i * 0.42, a0 = 1 + 0.35 * Math.sin(i * 0.7);
    let p = "";
    for (let x = 0; x <= w; x += 4) {
      const y = h / 2 + amp(x) * a0 * Math.sin(x / 23 + ph) * Math.cos(x / 97 - ph / 3) + (i - lines / 2) * (h / lines / 2.2);
      p += `${x ? "L" : "M"}${x} ${y.toFixed(1)}`;
    }
    d += `<path d="${p}"/>`;
  }
  return `<svg class="guilloche" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true"><g fill="none" stroke="var(--guilloche)" stroke-width="0.8" vector-effect="non-scaling-stroke">${d}</g></svg>`;
}
