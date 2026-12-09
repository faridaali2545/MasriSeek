// One learned rewrite as a tile, read from the engine's edit list ("typed→written"):
// a swapped letter crossfades from what you typed to what Whisper wrote, a dropped letter fades to a strike,
// an added letter arrives with a plus. One entrance per tile group; reduced motion shows the end state.
import { esc } from "./nav.js";
import { DUR, SPRING, reduced } from "./motion.js";

export function morph(edit) {
  const [said, heard] = edit.split("→");
  if (heard === "∅") return `<div class="morph drop"><div class="tile"><span class="said" lang="ar">${esc(said)}</span></div><small><bdi lang="ar">${esc(said)}</bdi> dropped</small></div>`;
  if (said === "∅") return `<div class="morph add"><div class="tile"><span class="heard" lang="ar">${esc(heard)}</span></div><small><bdi lang="ar">${esc(heard)}</bdi> added</small></div>`;
  return `<div class="morph swap"><div class="tile"><span class="said" lang="ar">${esc(said)}</span><span class="heard" lang="ar">${esc(heard)}</span></div>
    <small><bdi lang="ar">${esc(said)}</bdi> written as <bdi lang="ar">${esc(heard)}</bdi></small></div>`;
}

// Play the tiles once: the typed letter lifts away and Whisper's letter settles in its place.
export function playMorphs(root, start = 0) {
  root.querySelectorAll(".morph").forEach((m, k) => {
    const said = m.querySelector(".said"), heard = m.querySelector(".heard");
    if (reduced()) { if (said && heard) { said.style.opacity = "0"; heard.style.opacity = "1"; } return; }
    const delay = start + k * 60;
    if (m.classList.contains("swap")) {
      said.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateY(-10px)" }], { duration: DUR.ui, delay, easing: SPRING, fill: "both" });
      heard.animate([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], { duration: DUR.ui, delay: delay + 90, easing: SPRING, fill: "both" });
    } else if (m.classList.contains("drop")) {
      said.animate([{ opacity: 1 }, { opacity: 0.3 }], { duration: DUR.ui, delay, easing: SPRING, fill: "both" });
    } else {
      heard.animate([{ opacity: 0, transform: "scale(0.8)" }, { opacity: 1, transform: "none" }], { duration: DUR.ui, delay, easing: SPRING, fill: "both" });
    }
  });
}
