// Shared by every page: the masthead (static in each page, so a page change can hold it still), the theme,
// the command palette (Ctrl K), and the API helper that reads data/*.json in the public build.
import { icon } from "./icons.js";

// public build (demo/site.py --export): numbers only, read from data/*.json, no Search page, no presenter mode
export const PUBLIC = !!document.querySelector('meta[name="masriseek-build"][content="public"]');

const PAGES = [
  { href: "index.html", label: "Story" },
  { href: "search.html", label: "Search", local: true },
  { href: "results.html", label: "Evidence" },
  { href: "about.html", label: "About" },
];

// ---------- theme: Paper (default, for projection) and Carbon (a dark hall) ----------
export function setTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("theme", t);
  const b = document.querySelector(".theme-btn");
  if (b) {
    b.innerHTML = `${icon(t === "carbon" ? "sun" : "stage")}<span class="t-label">${t === "carbon" ? "Paper" : "Carbon"}</span>`;
    b.setAttribute("aria-label", t === "carbon" ? "Switch to the Paper theme" : "Switch to the Carbon theme");
  }
}
export function toggleTheme() { setTheme(document.documentElement.dataset.theme === "carbon" ? "paper" : "carbon"); }

function typing(e) { return ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.target.isContentEditable; }
export const isTyping = typing;

export function header() {
  if (PUBLIC) document.querySelectorAll("[data-local]").forEach(el => el.remove());
  const here = location.pathname.split("/").pop() || "index.html";
  document.querySelectorAll(".nav a").forEach(a => { if (a.getAttribute("href") === here) a.setAttribute("aria-current", "page"); });
  const pal = document.querySelector(".palette-btn"), th = document.querySelector(".theme-btn");
  if (pal) { pal.innerHTML = `${icon("search")}<kbd>Ctrl K</kbd>`; pal.addEventListener("click", () => palette(true)); }
  th?.addEventListener("click", toggleTheme);
  setTheme(document.documentElement.dataset.theme === "carbon" ? "carbon" : "paper");
  document.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); palette(!document.querySelector(".palette.open")); }
    else if ((e.key === "t" || e.key === "T") && !e.ctrlKey && !e.metaKey && !e.altKey && !typing(e)) toggleTheme();
  });
}

export async function api(path, body) {
  if (PUBLIC) {                      // the export wrote each allowed endpoint as one file; anything else is not public
    if (body !== undefined) throw new Error("not available in the public build");
    const r = await fetch(`data/${path.split("?")[0].replace(/^\/api\//, "").replaceAll("/", "_")}.json`);
    if (!r.ok) throw new Error("not available in the public build");
    return r.json();
  }
  const r = await fetch(path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

// ---------- command palette (Ctrl K): pages, example phrases, actions. Keyboard-triggered, so it never animates ----------
let paletteItems = null, paletteSel = 0, shown = [];

async function items() {
  if (paletteItems) return paletteItems;
  const out = PAGES.filter(p => !(PUBLIC && p.local)).map(p => ({ kind: "Page", label: p.label, icon: "layers", run: () => location.href = p.href }));
  out.push({ kind: "Action", label: "Switch between the Paper and Carbon themes", icon: "stage", run: toggleTheme });
  if (PUBLIC) return (paletteItems = out);
  out.push({ kind: "Action", label: "Start presenter mode", icon: "play", run: () => location.href = "search.html?present=1" });
  try {
    const c = await api("/api/config");
    for (const s of c.indexes[0].showcase) out.push({ kind: "Keyword search misses", label: s.text, ar: true, icon: "search", run: () => go(s.text) });
    for (const x of c.examples) out.push({ kind: "Example", label: x, ar: true, icon: "search", run: () => go(x) });
  } catch { /* server down: pages and actions still work */ }
  return (paletteItems = out);
}

function go(q) { location.href = `search.html?q=${encodeURIComponent(q)}`; }

function paletteEl() {
  let el = document.querySelector(".palette");
  if (el) return el;
  el = document.createElement("div");
  el.className = "palette";
  el.innerHTML = `<div class="palette-box" role="dialog" aria-modal="true" aria-label="Jump to">
    <div class="palette-in">${icon("search")}<input type="text" placeholder="${PUBLIC ? "Jump to a page" : "Pages and phrases, or type a phrase"}" aria-label="Jump to" autocomplete="off" role="combobox" aria-expanded="true" aria-controls="palette-list"></div>
    <ul class="palette-list" id="palette-list" role="listbox"></ul>
    <p class="palette-foot"><span><kbd>↑</kbd> <kbd>↓</kbd> choose</span><span><kbd>Enter</kbd> open</span><span><kbd>Esc</kbd> close</span></p></div>`;
  document.body.append(el);
  const input = el.querySelector("input");
  el.addEventListener("click", e => { if (e.target === el) palette(false); });
  input.addEventListener("input", () => { paletteSel = 0; renderPalette(); });
  input.addEventListener("keydown", e => {
    const n = el.querySelectorAll("li[data-n]").length || 1;
    if (e.key === "ArrowDown") { e.preventDefault(); paletteSel = (paletteSel + 1) % n; renderPalette(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); paletteSel = (paletteSel - 1 + n) % n; renderPalette(); }
    else if (e.key === "Enter") { e.preventDefault(); el.querySelectorAll("li[data-n]")[paletteSel]?.click(); }
    else if (e.key === "Escape") { e.stopPropagation(); palette(false); }
    else if (e.key === "Tab") e.preventDefault();             // focus stays in the dialog
  });
  return el;
}

async function renderPalette() {
  const el = paletteEl(), q = el.querySelector("input").value.trim(), k = q.toLowerCase();
  const all = await items();
  shown = all.filter(i => !k || i.label.toLowerCase().includes(k) || i.kind.toLowerCase().includes(k)).slice(0, 9);
  if (q && !PUBLIC && /[؀-ۿ]/.test(q)) shown.unshift({ kind: "Search", label: q, ar: true, icon: "search", run: () => go(q) });
  paletteSel = Math.min(paletteSel, Math.max(shown.length - 1, 0));
  const list = el.querySelector(".palette-list");
  list.innerHTML = shown.length ? shown.map((i, n) => `<li role="option" id="pl-${n}" aria-selected="${n === paletteSel}" data-n="${n}">
    ${icon(i.icon)}<span class="pl-label"${i.ar ? ' lang="ar" dir="rtl"' : ""}>${esc(i.label)}</span><span class="pl-kind">${esc(i.kind)}</span></li>`).join("")
    : `<li class="pl-empty">Nothing matches. Type an Arabic phrase to search for it.</li>`;
  el.querySelector("input").setAttribute("aria-activedescendant", shown.length ? `pl-${paletteSel}` : "");
  list.querySelectorAll("li[data-n]").forEach(li => li.addEventListener("click", () => { palette(false); shown[li.dataset.n].run(); }));
  list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
}

let returnFocus = null;
export function palette(on) {
  const el = paletteEl();
  el.classList.toggle("open", on);
  if (on) { returnFocus = document.activeElement; const i = el.querySelector("input"); i.value = ""; paletteSel = 0; renderPalette(); i.focus(); }
  else returnFocus?.focus?.();
}
