// Site header shared by every page. A page that is not built yet shows as a grey label, not a link.
import { icon } from "./icons.js";

// public build (demo/site.py --export): numbers only, read from data/*.json, no Search page
export const PUBLIC = !!document.querySelector('meta[name="masriseek-build"][content="public"]');

const PAGES = [
  { href: "index.html", label: "Home", ready: true },
  { href: "search.html", label: "Search", ready: true },
  { href: "how.html", label: "How it works", ready: true },
  { href: "results.html", label: "Evidence", ready: true },
  { href: "questions.html", label: "Questions", ready: true },
  { href: "about.html", label: "About", ready: true },
];

// the mark: five bars of a waveform, the middle one is the moment MasriSeek finds
const MARK = `<svg class="brand-mark" viewBox="0 0 28 28" aria-hidden="true">
  <rect x="2" y="10" width="3.2" height="8" rx="1.6"/><rect x="7.6" y="5" width="3.2" height="18" rx="1.6"/>
  <rect class="hot" x="13.2" y="2" width="3.2" height="24" rx="1.6"/><rect x="18.8" y="7" width="3.2" height="14" rx="1.6"/>
  <rect x="24.4" y="11" width="3.2" height="6" rx="1.6"/></svg>`;

export function setTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("theme", t);
  const b = document.querySelector(".theme-toggle");
  if (b) b.innerHTML = t === "stage" ? `${icon("sun")}Light` : `${icon("stage")}Stage`;
}

export function toggleTheme() {
  setTheme(document.documentElement.dataset.theme === "stage" ? "light" : "stage");
}

function pages() {
  return PUBLIC ? PAGES.filter(p => p.href !== "search.html") : PAGES;
}

export function header() {
  const here = location.pathname.split("/").pop() || "index.html";
  const items = pages().map(p => p.ready
    ? `<li><a href="${p.href}"${p.href === here ? ' aria-current="page"' : ""}>${p.label}</a></li>`
    : `<li><span class="soon" title="Coming in the next build">${p.label}</span></li>`).join("");
  const el = document.createElement("header");
  el.className = "site-header";
  el.innerHTML = `<div class="inner"><a class="brand" href="index.html">${MARK}MasriSeek</a>
    <nav aria-label="Site"><ul class="nav">${items}</ul></nav>
    <button class="palette-btn" type="button" title="Jump to a page, an example or an action">${icon("search")}<kbd>Ctrl K</kbd></button>
    <button class="theme-toggle" type="button" title="Switch theme (T)"></button></div>`;
  document.body.prepend(el);
  el.querySelector(".theme-toggle").addEventListener("click", toggleTheme);
  el.querySelector(".palette-btn").addEventListener("click", () => palette(true));
  document.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); palette(!document.querySelector(".palette.open")); }
    else if ((e.key === "t" || e.key === "T") && !e.ctrlKey && !e.metaKey && !e.altKey
             && !["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) toggleTheme();
  });
  setTheme(document.documentElement.dataset.theme || "light");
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

// ---------- command palette (Ctrl K): pages, example phrases, actions ----------
let paletteItems = null, paletteSel = 0;

async function items() {
  if (paletteItems) return paletteItems;
  const out = pages().filter(p => p.ready).map(p => ({ kind: "Page", label: p.label, icon: "layers", run: () => location.href = p.href }));
  out.push({ kind: "Action", label: "Switch light and stage theme", icon: "stage", run: toggleTheme });
  if (PUBLIC) return (paletteItems = out);
  out.push({ kind: "Action", label: "Start presenter mode", icon: "play", run: () => location.href = "search.html?present=1" });
  try {
    const c = await api("/api/config");
    const ix = c.indexes[0];
    for (const s of ix.showcase) out.push({ kind: "Keyword search misses", label: s.text, ar: true, icon: "search", run: () => go(s.text) });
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
  el.innerHTML = `<div class="palette-box" role="dialog" aria-label="Jump to">
    <div class="palette-in">${icon("search")}<input type="text" placeholder="${PUBLIC ? "Jump to a page" : "Search pages and phrases, or type a phrase"}" aria-label="Jump to" autocomplete="off"></div>
    <ul class="palette-list" role="listbox"></ul>
    <p class="palette-foot"><span><kbd>↑</kbd><kbd>↓</kbd> choose</span><span><kbd>Enter</kbd> open</span><span><kbd>Esc</kbd> close</span></p></div>`;
  document.body.append(el);
  const input = el.querySelector("input");
  el.addEventListener("click", e => { if (e.target === el) palette(false); });
  input.addEventListener("input", () => { paletteSel = 0; renderPalette(); });
  input.addEventListener("keydown", e => {
    const n = el.querySelectorAll("li").length;
    if (e.key === "ArrowDown") { e.preventDefault(); paletteSel = (paletteSel + 1) % Math.max(n, 1); renderPalette(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); paletteSel = (paletteSel - 1 + n) % Math.max(n, 1); renderPalette(); }
    else if (e.key === "Enter") { e.preventDefault(); el.querySelectorAll("li")[paletteSel]?.click(); }
    else if (e.key === "Escape") { e.stopPropagation(); palette(false); }
  });
  return el;
}

let shown = [];
async function renderPalette() {
  const el = paletteEl(), q = el.querySelector("input").value.trim();
  const all = await items();
  const k = q.toLowerCase();
  shown = all.filter(i => !k || i.label.toLowerCase().includes(k) || i.kind.toLowerCase().includes(k)).slice(0, 9);
  if (q && !PUBLIC && /[؀-ۿ]/.test(q)) shown.unshift({ kind: "Search", label: q, ar: true, icon: "search", run: () => go(q) });
  paletteSel = Math.min(paletteSel, Math.max(shown.length - 1, 0));
  const list = el.querySelector(".palette-list");
  list.innerHTML = shown.length ? shown.map((i, n) => `<li role="option" aria-selected="${n === paletteSel}" data-n="${n}">
    ${icon(i.icon)}<span class="pl-label"${i.ar ? ' lang="ar" dir="rtl"' : ""}>${esc(i.label)}</span><span class="pl-kind">${esc(i.kind)}</span></li>`).join("")
    : `<li class="pl-empty">Nothing matches. Type an Arabic phrase to search for it.</li>`;
  list.querySelectorAll("li[data-n]").forEach(li => li.addEventListener("click", () => { palette(false); shown[li.dataset.n].run(); }));
  list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
}

export function palette(on) {
  const el = paletteEl();
  el.classList.toggle("open", on);
  if (on) { const i = el.querySelector("input"); i.value = ""; paletteSel = 0; renderPalette(); setTimeout(() => i.focus(), 30); }
}
