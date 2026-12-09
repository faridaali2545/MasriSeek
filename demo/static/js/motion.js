// Motion: one critically damped spring for everything (damping 1.0), precomputed into CSS linear(), so the site
// needs no animation library. Every animation starts from the element's current on-screen value, so a second
// Enter, Escape or scroll re-targets mid-flight instead of waiting. Reduced motion collapses to a 150 ms crossfade.

export const SPRING = "linear(0, 0.181, 0.456, 0.672, 0.813, 0.897, 0.945, 0.971, 0.985, 0.992, 0.996, 0.998, 1)";
export const DUR = { ui: 515, press: 294, tap: 100, fade: 150 };

const rm = matchMedia("(prefers-reduced-motion: reduce)");
export const reduced = () => rm.matches;

// Freeze whatever is running on el at its current value, so the next animation starts from there.
export function settle(el) {
  for (const a of el.getAnimations()) {
    if (a.effect?.target !== el) continue;
    try { a.commitStyles(); } catch { /* element not rendered */ }
    a.cancel();
  }
}

// to: the end keyframe only (the start is the current value). Returns the Animation, or null when skipped.
export function spring(el, to, { duration = DUR.ui, delay = 0, easing = SPRING, from } = {}) {
  if (!el) return null;
  settle(el);
  if (reduced()) {                              // keep what aids comprehension (opacity), drop the movement
    const keep = {};
    if ("opacity" in to) keep.opacity = to.opacity;
    Object.assign(el.style, Object.fromEntries(Object.entries(to).filter(([k]) => k !== "opacity")));
    if (!Object.keys(keep).length) return null;
    return el.animate(from && "opacity" in from ? [{ opacity: from.opacity }, keep] : [keep], { duration: DUR.fade, fill: "both" });
  }
  return el.animate(from ? [from, to] : [to], { duration, delay, easing, fill: "both" });
}

// Press feedback on pointer-down, before the click lands.
export function pressable(root = document) {
  root.addEventListener("pointerdown", e => {
    const b = e.target.closest("[data-press]");
    if (b && !reduced()) b.animate([{ transform: "scale(0.97)" }], { duration: DUR.tap, fill: "forwards", easing: "ease-out" });
  });
  const up = e => {
    const b = e.target.closest?.("[data-press]");
    if (b) b.animate([{ transform: "scale(1)" }], { duration: DUR.tap * 2, easing: SPRING, fill: "forwards" });
  };
  root.addEventListener("pointerup", up);
  root.addEventListener("pointercancel", up);
}
