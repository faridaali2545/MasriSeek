// Site header shared by every page. A page that is not built yet shows as a grey label, not a link.
import { icon } from "/js/icons.js";

const PAGES = [
  { href: "/", label: "Home", ready: true },
  { href: "/search.html", label: "Search", ready: true },
  { href: "/how.html", label: "How it works", ready: false },
  { href: "/results.html", label: "Evidence", ready: false },
  { href: "/questions.html", label: "Questions", ready: false },
  { href: "/about.html", label: "About", ready: false },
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

export function header() {
  const here = location.pathname === "/index.html" ? "/" : location.pathname;
  const items = PAGES.map(p => p.ready
    ? `<li><a href="${p.href}"${p.href === here ? ' aria-current="page"' : ""}>${p.label}</a></li>`
    : `<li><span class="soon" title="Coming in the next build">${p.label}</span></li>`).join("");
  const el = document.createElement("header");
  el.className = "site-header";
  el.innerHTML = `<div class="inner"><a class="brand" href="/">${MARK}MasriSeek</a>
    <nav aria-label="Site"><ul class="nav">${items}</ul></nav>
    <button class="theme-toggle" type="button" title="Switch theme (T)"></button></div>`;
  document.body.prepend(el);
  el.querySelector(".theme-toggle").addEventListener("click", toggleTheme);
  setTheme(document.documentElement.dataset.theme || "light");
}

export async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}
