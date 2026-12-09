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
}

/* ---------- progress (saved in this browser) ---------- */
const M = window.MLFG || {pages: [], parts: [], v1: {}};
const PK = k => "mlfg-p-" + k;
const getP = k => { try { return JSON.parse(store.get(PK(k)) || "{}") || {}; } catch (e) { return {}; } };
const setP = (k, v) => store.set(PK(k), JSON.stringify(v));
const byKey = Object.fromEntries(M.pages.map(p => [p.k, p]));
const frac = pg => { const p = getP(pg.k); if (p.d) return 1; return pg.n ? Math.min(1, (p.s || []).length / pg.n) : 0; };
const overall = () => { let W = 0, A = 0; M.pages.forEach(pg => { W += pg.w; A += pg.w * frac(pg); }); return W ? A / W : 0; };
const pct = x => Math.round(x * 100);

/* one-time move from the old numbered storage (before Chapter 27, BERT, was added) */
if (store.get("mlfg-v") !== "2") {
  Object.entries(M.v1 || {}).forEach(([old, k]) => {
    if (store.get("mlfg-done-" + old) === "1" && byKey[k]) { const p = getP(k); p.d = 1; setP(k, p); }
  });
  const last = (store.get("mlfg-last") || "").split("|");
  if (last.length > 1 && M.v1[last[0]]) store.set("mlfg-last", M.v1[last[0]]);
  store.set("mlfg-v", "2");
}

function paintBadges() {
  const o = pct(overall());
  $$(".pbadge").forEach(b => { b.querySelector("i").style.width = o + "%"; b.querySelector("b").textContent = o + "%"; b.title = `You've covered ${o}% of the guide`; });
}

if (chap) {
  const k = chap.dataset.k, pg = byKey[k], db = $("#done");
  const heads = $$(".prose h2[id]", chap), links = $$(".side a", chap), endBox = $(".donebox", chap);
  const paintChap = () => {
    const p = getP(k), f = pg ? frac(pg) : 0, done = !!p.d;
    const cp = $(".chprog", chap); if (cp) { cp.querySelector("i").style.width = pct(f) + "%"; cp.querySelector("b").textContent = pct(f) + "%"; }
    db.setAttribute("aria-pressed", done); db.textContent = done ? "✓ Done! (tap to undo)" : "Mark this chapter as done";
    const read = new Set(p.s || []);
    links.forEach((a, i) => a.classList.toggle("read", done || read.has(i)));
    paintBadges();
  };
  /* a section counts as read when its end scrolls up past the reading line during normal scrolling.
     Big jumps (links, search results) only count sections that were actually on screen. */
  const seen = new Set(); let lastY = null;
  const check = () => {
    if (!pg) return;
    const p = getP(k), read = new Set(p.s || []); let changed = false;
    const y = scrollY, line = innerHeight * 0.55;
    const box = heads.map((h, i) => { const end = heads[i + 1] || endBox; return [h.getBoundingClientRect().top, end ? end.getBoundingClientRect().top : Infinity]; });
    box.forEach(([top, bot], i) => { if (top < innerHeight && bot > 0) seen.add(i); });
    if (lastY === null) { lastY = y; return; }
    const smooth = Math.abs(y - lastY) <= innerHeight * 1.5;
    const atBottom = y + innerHeight >= document.documentElement.scrollHeight - 4;
    box.forEach(([top, bot], i) => {
      const crossed = (bot < line && bot + (y - lastY) >= line) || (atBottom && bot < innerHeight && seen.has(i));
      if (!read.has(i) && crossed && (smooth || seen.has(i))) { read.add(i); changed = true; }
    });
    lastY = y;
    if (changed) { p.s = [...read].sort((a, b) => a - b); setP(k, p); paintChap(); }
  };
  let ticking = false;
  addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(() => { ticking = false; check(); }); } }, {passive: true});
  db.addEventListener("click", () => { const p = getP(k); p.d = p.d ? 0 : 1; setP(k, p); paintChap(); });
  store.set("mlfg-last", k);
  paintChap(); setTimeout(check, 400);
} else {
  paintBadges();
}

/* home: overall + per-part bars, chapter tags, continue reading, progress codes */
const parts = $("#parts");
if (parts) {
  const paintHome = () => {
    $$(".ctag", parts).forEach(t => {
      const pg = byKey[t.dataset.k]; if (!pg) return;
      const f = frac(pg); t.hidden = f === 0;
      t.textContent = f >= 1 ? "✓ done" : pct(f) + "%"; t.classList.toggle("full", f >= 1);
    });
    M.parts.forEach(pt => {
      const el = $(`.part[data-part="${pt.r}"] .pprog`, parts); if (!el) return;
      const pgs = pt.k.map(k => byKey[k]).filter(Boolean);
      let W = 0, A = 0, d = 0; pgs.forEach(pg => { const f = frac(pg); W += pg.w; A += pg.w * f; if (f >= 1) d++; });
      el.querySelector("i").style.width = (W ? pct(A / W) : 0) + "%";
      el.querySelector("b").textContent = `${d} / ${pgs.length} done · ${W ? pct(A / W) : 0}%`;
    });
    const o = overall(), done = M.pages.filter(pg => frac(pg) >= 1).length, started = M.pages.filter(pg => frac(pg) > 0).length;
    const box = $("#progress");
    if (box) {
      box.querySelector(".pb.big i").style.width = pct(o) + "%";
      $("#ppct").textContent = pct(o) + "%";
      const msgs = [[0, "Nothing read yet. Every expert started at 0%."], [0.01, "Warming up. The loss is already going down."],
        [0.25, "A quarter of the way. Gradi is mildly impressed."], [0.5, "Past halfway! You're over the hump of the loss curve."],
        [0.75, "Three quarters done. The global minimum is in sight (allegedly)."], [0.999, "100%. You've converged. Go build something."]];
      let m = msgs[0][1]; msgs.forEach(([t, s]) => { if (o >= t) m = s; });
      $("#pmsg").textContent = o > 0 ? `${m} ${done} of ${M.pages.length} finished, ${started - done} in progress.` : m;
    }
    paintBadges();
  };
  paintHome();
  const last = store.get("mlfg-last"), cont = $("#continue");
  if (cont && last && byKey[last]) { cont.href = byKey[last].f; cont.querySelector("small").textContent = byKey[last].l; cont.hidden = false; }

  const codeBox = $("#pcodebox"), ta = $("#pcode"), st = $("#pstatus");
  const encode = () => {
    const data = {}; M.pages.forEach(pg => { const p = getP(pg.k); if (p.d || (p.s && p.s.length)) data[pg.k] = p; });
    return "MLFG1." + btoa(unescape(encodeURIComponent(JSON.stringify(data))));
  };
  $("#pcopy").addEventListener("click", e => {
    const code = encode(), b = e.currentTarget;
    codeBox.hidden = false; ta.value = code; ta.select();
    Promise.resolve().then(() => navigator.clipboard.writeText(code)).then(() => { b.textContent = "Copied! Paste it on your other device"; }, () => { b.textContent = "Select the code below and copy it"; });
    setTimeout(() => b.textContent = "Copy my progress code", 3000);
  });
  $("#pload").addEventListener("click", () => { codeBox.hidden = false; ta.value = ""; ta.focus(); st.textContent = ""; });
  $("#papply").addEventListener("click", () => {
    try {
      const raw = ta.value.trim(); if (!raw.startsWith("MLFG1.")) throw 0;
      const data = JSON.parse(decodeURIComponent(escape(atob(raw.slice(6)))));
      let n = 0;
      Object.entries(data).forEach(([k, v]) => { if (!byKey[k]) return; const p = getP(k);
        p.d = (p.d || v.d) ? 1 : 0; p.s = [...new Set([...(p.s || []), ...(v.s || [])])].sort((a, b) => a - b); setP(k, p); n++; });
      st.textContent = `Loaded progress for ${n} chapters. Welcome back!`; paintHome();
    } catch (e) { st.textContent = "That code didn't work. Check you copied all of it (it starts with MLFG1.)"; }
  });
  const rb = $("#preset"); let armed = false;
  rb.addEventListener("click", () => {
    if (!armed) { armed = true; rb.textContent = "Tap again to erase everything"; setTimeout(() => { armed = false; rb.textContent = "Reset"; }, 3000); return; }
    M.pages.forEach(pg => store.set(PK(pg.k), "{}")); store.set("mlfg-last", ""); armed = false; rb.textContent = "Reset"; paintHome();
    if (cont) cont.hidden = true;
  });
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
