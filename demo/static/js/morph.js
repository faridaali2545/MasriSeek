// One learned rewrite as a tile: a swapped letter flips from what was said to what Whisper wrote,
// a dropped letter fades and is struck through, an added letter appears with a plus.
import { esc } from "/js/nav.js";

export function morph(edit, k, base = 300) {
  const [said, heard] = edit.split("→");
  const delay = `animation-delay:${base + k * 170}ms`;
  if (heard === "∅") return `<div class="morph"><div class="tile-l drop" style="${delay}" lang="ar">${esc(said)}</div><small dir="ltr"><bdi>${esc(said)}</bdi> dropped</small></div>`;
  if (said === "∅") return `<div class="morph"><div class="tile-l add" style="${delay}" lang="ar">${esc(heard)}</div><small dir="ltr"><bdi>${esc(heard)}</bdi> added</small></div>`;
  return `<div class="morph"><div class="flip"><div style="${delay}">
    <span class="said" lang="ar">${esc(said)}</span><span class="heard" lang="ar">${esc(heard)}</span></div></div>
    <small dir="ltr"><bdi>${esc(said)}</bdi> written as <bdi>${esc(heard)}</bdi></small></div>`;
}
