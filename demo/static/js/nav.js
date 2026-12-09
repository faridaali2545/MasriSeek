// Site header shared by every page. A page that is not built yet shows as a grey label, not a link.
const PAGES = [
  { href: "/", label: "Home", ready: true },
  { href: "/search.html", label: "Search", ready: true },
  { href: "/how.html", label: "How it works", ready: false },
  { href: "/results.html", label: "Evidence", ready: false },
  { href: "/questions.html", label: "Questions", ready: false },
  { href: "/about.html", label: "About", ready: false },
];

export function header() {
  const here = location.pathname === "/index.html" ? "/" : location.pathname;
  const items = PAGES.map(p => p.ready
    ? `<li><a href="${p.href}"${p.href === here ? ' aria-current="page"' : ""}>${p.label}</a></li>`
    : `<li><span class="soon" title="not built yet">${p.label}</span></li>`).join("");
  const el = document.createElement("header");
  el.className = "site-header";
  el.innerHTML = `<div class="inner"><a class="brand" href="/">Masri<span>Seek</span></a><nav aria-label="Site"><ul class="nav">${items}</ul></nav></div>`;
  document.body.prepend(el);
}

export async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
