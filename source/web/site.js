(() => {
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
};
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

/* theme: follows the device unless the reader picks one */
const root = document.documentElement, tbtn = $("#theme");
const applyTheme = t => { if (t) root.dataset.theme = t; else delete root.dataset.theme; };
applyTheme(store.get("mlfg-theme"));
if (tbtn) tbtn.addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const t = dark ? "light" : "dark"; applyTheme(t); store.set("mlfg-theme", t);
});

/* maths */
const renderMath = () => {
  if (!window.renderMathInElement) return;
  renderMathInElement(document.body, {
    delimiters: [{left: "\\[", right: "\\]", display: true}, {left: "\\(", right: "\\)", display: false}],
    throwOnError: false, ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
    macros: {"\\R": "\\mathbb{R}", "\\E": "\\mathbb{E}", "\\argmin": "\\operatorname*{arg\\,min}", "\\argmax": "\\operatorname*{arg\\,max}"}
  });
};
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", renderMath); else renderMath();

/* chapter extras */
const chap = $(".chap");
if (chap) {
  $$(".hl", chap).forEach(b => { const c = document.createElement("button"); c.className = "copy"; c.type = "button"; c.textContent = "Copy"; b.appendChild(c); });
  $$("table", chap).forEach(t => { if (!t.parentElement.classList.contains("tbl")) { const w = document.createElement("div"); w.className = "tbl"; t.before(w); w.appendChild(t); } });
  const links = $$(".side a", chap);
  const obs = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => {
      const on = a.getAttribute("href") === "#" + e.target.id; a.classList.toggle("on", on);
      if (on && innerWidth <= 900) a.scrollIntoView({block: "nearest", inline: "nearest"});
    });
  }), {rootMargin: "-90px 0px -70% 0px"});
  $$(".prose h2[id]", chap).forEach(h => obs.observe(h));
  const bar = $(".prog");
  const onScroll = () => { const h = document.documentElement; const p = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight); bar.style.width = (p * 100).toFixed(1) + "%"; };
  addEventListener("scroll", onScroll, {passive: true}); onScroll();
  const db = $("#done"), key = "mlfg-done-" + chap.dataset.id;
  const paint = () => { const d = store.get(key) === "1"; db.setAttribute("aria-pressed", d); db.textContent = d ? "✓ Done! (tap to undo)" : "Mark this chapter as done"; };
  if (db) { paint(); db.addEventListener("click", () => { store.set(key, store.get(key) === "1" ? "0" : "1"); paint(); }); }
  store.set("mlfg-last", chap.dataset.id + "|" + location.pathname.split("/").pop() + "|" + chap.dataset.title);
}

/* home: progress ticks + continue reading */
const parts = $("#parts");
if (parts) {
  let n = 0;
  $$("[data-done]", parts).forEach(t => { if (store.get("mlfg-done-" + t.dataset.done) === "1") { t.hidden = false; n++; } });
  const note = $("#prog-note"); if (note && n) { note.textContent = `You've finished ${n} of ${$$("[data-done]", parts).length} chapters. Keep going!`; note.hidden = false; }
  const last = (store.get("mlfg-last") || "").split("|"), cont = $("#continue");
  if (cont && last[1]) { cont.href = last[1]; cont.querySelector("small").textContent = last[2] || ""; cont.hidden = false; }
}

/* clicks: answers, copy, figure zoom */
document.addEventListener("click", e => {
  const b = e.target.closest(".ans-btn");
  if (b) { const a = b.nextElementSibling; a.hidden = !a.hidden; b.textContent = a.hidden ? "Show answer" : "Hide answer"; return; }
  const c = e.target.closest(".copy");
  if (c) {
    const code = c.parentElement.querySelector("pre").innerText;
    Promise.resolve().then(() => navigator.clipboard.writeText(code)).then(() => c.textContent = "Copied!", () => c.textContent = "Select & copy");
    setTimeout(() => c.textContent = "Copy", 1600); return;
  }
  const im = e.target.closest(".fig img");
  if (im) { const z = document.createElement("div"); z.className = "zoom"; z.innerHTML = `<img src="${im.getAttribute("src")}" alt="${esc(im.alt)}">`; z.addEventListener("click", () => z.remove()); document.body.appendChild(z); return; }
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { $$(".zoom").forEach(z => z.remove()); const r = $("#res"); if (r) r.hidden = true; }
  if (e.key === "/" && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); $("#q").focus(); }
});

/* search */
const q = $("#q"), res = $("#res");
let IDX = null, loading = null;
const load = () => loading || (loading = fetch("assets/search.json").then(r => r.json()).then(d => IDX = d).catch(() => IDX = []));
q.addEventListener("focus", load, {once: true});
const hi = (s, v) => esc(s).replace(new RegExp(v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/&/g, "&amp;"), "ig"), m => `<mark>${m}</mark>`);
let timer;
q.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(run, 120); });
async function run() {
  const v = q.value.trim().toLowerCase();
  if (v.length < 2) { res.hidden = true; return; }
  await load();
  const secs = [], text = [];
  for (const x of IDX.s) if (x.t.toLowerCase().includes(v)) secs.push(`<a href="${x.u}">${hi(x.t, v)}<small>${esc(x.c)}</small></a>`);
  for (const x of IDX.p) {
    const low = x.b.toLowerCase(); let k = low.indexOf(v), hits = 0;
    while (k >= 0 && hits < 2) {
      const sn = x.b.slice(Math.max(0, k - 50), k + 80);
      text.push(`<a href="${x.u}">…${hi(sn, v)}…<small>${esc(x.c)}</small></a>`);
      hits++; k = low.indexOf(v, k + 200);
    }
    if (text.length > 40) break;
  }
  res.innerHTML = (secs.length ? `<h4>Sections</h4>${secs.slice(0, 10).join("")}` : "") +
                  (text.length ? `<h4>In the text</h4>${text.slice(0, 15).join("")}` : "") ||
                  `<div class="no">Nothing found for “${esc(q.value)}”. Try a shorter word.</div>`;
  res.hidden = false;
}
document.addEventListener("click", e => { if (!e.target.closest(".sbox")) res.hidden = true; });
})();
