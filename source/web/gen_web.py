"""Build the full static website (GitHub Pages) from the book sources.
Usage: python3 web/gen_web.py OUTPUT_DIR
"""
import os, re, sys, json, html, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build
from build import render_chapter, parse_front, CH, ROOT, icon_uri, ICONS, DEFAULT_TITLES
from mascot import gradi
from structure import PARTS, APPENDICES
from pygments.formatters import HtmlFormatter

OUT = os.path.abspath(sys.argv[1])
WEB = os.path.join(ROOT, "web")
NM = os.path.join(ROOT, "assets", "node_modules")
PDF_SRC = "/home/claude/outputs/Machine Learning Zero to Transformers Field Guide.pdf"
# The PDF lives on its own "pdf" branch (one commit, replaced on every update) so that
# the main branch never accumulates old 50 MB copies in its history.
PDF = "https://raw.githubusercontent.com/SaiSwaroopIITBHU/ML-Study-guide/pdf/ML-Field-Guide.pdf"
ACC = build.ACCENTS
ON = {"#FFB703": "#1D3557", "#2EC4B6": "#1D3557"}
SITE = "ML Field Guide"

for d in ["assets", "figs", "downloads"]:
    shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)
for f in os.listdir(OUT) if os.path.isdir(OUT) else []:
    if f.endswith(".html"):
        os.remove(os.path.join(OUT, f))
for d in ["assets/fonts", "assets/katex/contrib", "figs"]:
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def accstyle(a):
    return f"--acc:{a}" + (f";--on:{ON[a]}" if a in ON else "")


# ---------- static assets ----------
RANGES = {"latin": "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD",
          "latin-ext": "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+1E00-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF",
          "greek": "U+0370-0377,U+037A-037F,U+0384-038A,U+038C,U+038E-03A1,U+03A3-03FF"}
faces = []
for fam, name, wts, ital in [("fredoka", "Fredoka", [500, 600, 700], False), ("nunito", "Nunito", [400, 600, 700, 800], True),
                             ("patrick-hand", "Patrick Hand", [400], False), ("bangers", "Bangers", [400], False),
                             ("jetbrains-mono", "JetBrains Mono", [400, 600], False)]:
    for w in wts:
        for style in (["normal", "italic"] if ital and w == 400 else ["normal"]):
            for sub, rng in RANGES.items():
                fn = f"{fam}-{sub}-{w}-{style}.woff2"
                src = os.path.join(NM, "@fontsource", fam, "files", fn)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(OUT, "assets/fonts", fn))
                    faces.append(f'@font-face{{font-family:"{name}";font-style:{style};font-weight:{w};font-display:swap;src:url(fonts/{fn}) format("woff2");unicode-range:{rng}}}')
kd = os.path.join(NM, "katex", "dist")
shutil.copy(os.path.join(kd, "katex.min.css"), os.path.join(OUT, "assets/katex"))
shutil.copy(os.path.join(kd, "katex.min.js"), os.path.join(OUT, "assets/katex"))
shutil.copy(os.path.join(kd, "contrib", "auto-render.min.js"), os.path.join(OUT, "assets/katex/contrib"))
shutil.copytree(os.path.join(kd, "fonts"), os.path.join(OUT, "assets/katex/fonts"))
icons_css = "\n".join(f'.admonition.{k}{{--ac:{c}}}.admonition.{k}>.admonition-title::before{{background-image:url("{icon_uri(k)}")}}' for k, (c, _) in ICONS.items())
css = open(os.path.join(WEB, "site.css"), encoding="utf-8").read().replace("/*FONTS*/", "\n".join(faces))
css += "\n" + icons_css + "\n" + HtmlFormatter(style="friendly").get_style_defs(".hl")
open(os.path.join(OUT, "assets/site.css"), "w", encoding="utf-8").write(css)
shutil.copy(os.path.join(WEB, "site.js"), os.path.join(OUT, "assets/site.js"))
open(os.path.join(OUT, "assets/favicon.svg"), "w").write(gradi("happy", size=64))
pdf_mb = os.path.getsize(PDF_SRC) / 1e6
import fitz
PDF_PAGES = len(fitz.open(PDF_SRC))
open(os.path.join(OUT, ".nojekyll"), "w").write("")

# ---------- page list ----------
pages = []  # dicts: id, file, kind, label, key, part
n = 0
for roman, ptitle, blurb, keys in PARTS:
    for k in keys:
        n += 1
        pages.append(dict(id=f"ch-{n:02d}", file=f"ch-{n:02d}.html", kind="Chapter", label=str(n), num=n, key=k, part=f"Part {roman} · {ptitle}"))
for i, k in enumerate(APPENDICES):
    L = "ABCD"[i]
    pages.append(dict(id=f"app-{L.lower()}", file=f"appendix-{L.lower()}.html", kind="Appendix", label=L, num=L, key=k, part="Appendices"))
ADDED_LATER = {"ch27_bert", "ch16_xgboost", "ch27_gpt", "ch29_search"}   # not in the v1 (first-release) numbering
OLD_ORDER = [k for _, _, _, keys in PARTS for k in keys if k not in ADDED_LATER]
V1 = {f"ch-{i+1:02d}": k for i, k in enumerate(OLD_ORDER)}
V1.update({f"app-{'abcd'[i]}": k for i, k in enumerate(APPENDICES)})
NEW = {"ch27_bert": "Dec 2026", "ch16_xgboost": "Dec 2026", "ch27_gpt": "Dec 2026", "ch29_search": "Dec 2026"}   # chapters that get a "fresh" tag
for p in pages:
    p["meta"], _ = parse_front(open(os.path.join(CH, p["key"] + ".md"), encoding="utf-8").read())
    p["title"] = p["meta"]["title"]

LOGO = gradi("happy", size=34)
MOON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>'


def shell(title, desc, body, chapter=False):
    return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<meta property="og:title" content="{html.escape(title)}"><meta property="og:description" content="{html.escape(desc)}"><meta property="og:type" content="website">
<link rel="icon" href="assets/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="assets/katex/katex.min.css">
<link rel="stylesheet" href="assets/site.css">
<script>try{{var t=localStorage.getItem("mlfg-theme");if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
</head><body>
<a class="skip" href="#main">Skip to content</a>
{'<div class="prog" aria-hidden="true"></div>' if chapter else ''}
<header class="bar">
  <a class="brand" href="index.html" aria-label="{SITE} home">{LOGO}<span>{SITE}</span></a>
  <nav class="navl" aria-label="Main"><a href="index.html#contents">Contents</a><a href="sources.html">Sources</a><a href="{PDF}" download>PDF</a>
  <a class="pbadge" href="index.html#progress" title="Your progress through the guide" aria-label="Your progress"><span class="pb"><i></i></span><b>0%</b></a>
  <button class="icon-btn" id="theme" type="button" aria-label="Switch light or dark mode">{MOON}</button></nav>
  <div class="sbox"><input id="q" type="search" placeholder="Search the guide…  ( / )" autocomplete="off" aria-label="Search the guide"><div class="res" id="res" hidden></div></div>
</header>
<main id="main">
{body}
</main>
<footer class="foot">
  <p><b>{SITE}</b> · The Zero-to-Transformers study guide. Distilled and re-explained from Géron's <i>Hands-On Machine Learning</i>, Alammar &amp; Grootendorst's <i>Hands-On Large Language Models</i>, CampusX's 100 Days of ML and Deep Learning, Stanford CS229 (2018) and 3Blue1Brown's deep learning series. Every explanation and diagram is written fresh; sources are credited in each chapter's "Where this comes from" box.</p>
  <p><a href="{PDF}" download>Download the whole guide as a PDF</a> ({pdf_mb:.0f} MB, {PDF_PAGES} pages) · <a href="index.html#contents">All chapters</a> · <a href="sources.html">Where Gradi learned all this</a></p>
</footer>
<script defer src="assets/katex/katex.min.js"></script>
<script defer src="assets/katex/contrib/auto-render.min.js"></script>
<script defer src="assets/meta.js"></script>
<script defer src="assets/site.js"></script>
</body></html>
'''


# ---------- chapters ----------
search_s, search_p, total_figs = [], [], 0
META_PAGES = []
for i, p in enumerate(pages):
    meta, h, secs, nf = render_chapter(p["num"], p["key"], label=p["label"])
    total_figs += nf
    acc = ACC[(i if p["kind"] == "Chapter" else i + 3) % len(ACC)]

    def figsrc(m):
        name = os.path.basename(m.group(1))
        shutil.copy(os.path.join(ROOT, "figs", name), os.path.join(OUT, "figs", name))
        return f'src="figs/{name}" loading="lazy" decoding="async"'
    h = re.sub(r'src="file://([^"]+)"', figsrc, h)
    # alt text from caption
    h = re.sub(r'(<img [^>]*?)/?>(<figcaption><b>[^<]*</b> (.*?)</figcaption>)',
               lambda m: f'{m.group(1)} alt="{html.escape(re.sub(r"<[^>]+>", "", m.group(3)))}">{m.group(2)}', h, flags=re.S)
    h = h.replace('<span class="ans">', '<button class="ans-btn" type="button">Show answer</button><span class="ans" hidden>')
    words = len(re.sub(r"<[^>]+>", " ", h).split())
    META_PAGES.append({"k": p["key"], "f": p["file"], "t": re.sub("<[^>]+>", "", p["title"]), "l": f'{p["kind"]} {p["label"]}', "w": words, "n": len(secs)})
    learn = "".join(f"<li>{build.markdown.markdown(x.strip())[3:-4]}</li>" for x in meta.get("learn", "").split("|") if x.strip())
    side = "".join(f'<a href="#{sid}">{a} {html.escape(t)}</a>' for a, t, sid in secs)
    prev, nxt = (pages[i - 1] if i else None), (pages[i + 1] if i + 1 < len(pages) else None)
    cell = lambda q, cls, lab: f'<a class="{cls}" href="{q["file"]}"><small>{lab}</small><b>{q["kind"]} {q["label"]}: {html.escape(q["title"])}</b></a>' if q else f'<span class="{cls}"></span>'
    learn_block = f'<div class="learn"><h2 class="lh">By the end of this {p["kind"].lower()} you will be able to…</h2><ul>{learn}</ul></div>' if learn else ""
    body = f'''<article class="chap" style="{accstyle(acc)}" data-id="{p["id"]}" data-k="{p["key"]}" data-title="{html.escape(p["kind"] + " " + p["label"] + ": " + p["title"])}">
<p class="crumb"><a href="index.html#contents">Contents</a> › {html.escape(p["part"])}</p>
<header class="ophead"><div class="blob"><span>{p["kind"]}</span><b>{p["label"]}</b></div>
<div class="opmain"><h1>{meta["title"]}</h1><p class="opsub">{meta.get("subtitle", "")}</p>
{f'<div class="bubrow">{gradi(meta.get("mood", "happy"), body=acc, size=70)}<p class="bub">{meta.get("quip", "")}</p></div>' if meta.get("quip") else ""}</div></header>
{learn_block}
<div class="chgrid"><nav class="side" aria-label="Sections in this {p["kind"].lower()}"><p>On this page</p>{side}</nav>
<div class="prose">{h}
<div class="donebox"><div class="dtext"><p><b>Finished?</b> Sections tick themselves off as you scroll past them; this button marks the whole chapter in one go.</p><p class="chprog"><span class="pb"><i></i></span><b>0%</b> of this chapter read</p></div><button class="btn" id="done" type="button" aria-pressed="false">Mark this chapter as done</button></div>
<nav class="pn" aria-label="Chapter navigation">{cell(prev, "pv", "← Previous")}{cell(nxt, "nx", "Next →")}</nav>
</div></div></article>'''
    desc = re.sub(r"<[^>]+>", "", f'{p["kind"]} {p["label"]} of the ML Field Guide: {meta["title"]}. {meta.get("subtitle", "")}')
    open(os.path.join(OUT, p["file"]), "w", encoding="utf-8").write(
        shell(f'{p["kind"]} {p["label"]}: {re.sub("<[^>]+>", "", meta["title"])} · {SITE}', desc, body, chapter=True))
    # search index
    cname = f'{p["kind"]} {p["label"]} · {re.sub("<[^>]+>", "", meta["title"])}'
    search_s.append({"u": p["file"], "t": re.sub("<[^>]+>", "", meta["title"]), "c": f'{p["kind"]} {p["label"]}'})
    chunks = re.split(r'(?=<h2 id=")', h)
    for ch in chunks:
        m = re.match(r'<h2 id="([^"]+)">(.*?)</h2>', ch, flags=re.S)
        u = p["file"] + (f"#{m.group(1)}" if m else "")
        txt = re.sub(r"\\\[.*?\\\]", " ", ch, flags=re.S)
        txt = html.unescape(re.sub(r"<[^>]+>", " ", txt))
        txt = re.sub(r"\s+", " ", txt).strip()
        if m:
            search_s.append({"u": u, "t": html.unescape(re.sub("<[^>]+>", "", m.group(2))).strip(), "c": cname})
        if txt:
            search_p.append({"u": u, "c": cname, "b": txt})
PARTS_META = [{"r": r, "t": t, "k": list(keys)} for r, t, _, keys in PARTS] + [{"r": "VII", "t": "Appendices", "k": list(APPENDICES)}]
open(os.path.join(OUT, "assets/meta.js"), "w", encoding="utf-8").write(
    "window.MLFG=" + json.dumps({"pages": META_PAGES, "parts": PARTS_META, "v1": V1}, ensure_ascii=False, separators=(",", ":")) + ";")
json.dump({"s": search_s, "p": search_p}, open(os.path.join(OUT, "assets/search.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

# ---------- home ----------
cover = open(os.path.join(ROOT, "cover.html"), encoding="utf-8").read()
svg = cover[cover.index('<svg class="cover"'):cover.index("</svg></body>") + 6]
inner = re.sub(r"^<svg[^>]*>|</svg>$", "", gradi("wow").strip())
svg = (svg.replace("{{MASCOT_INNER}}", inner).replace("{{PAGES}}", "600").replace("{{FIGS}}", "400")
       .replace('<svg class="cover" viewBox="0 0 680 960"', '<svg class="hero-svg" viewBox="0 120 680 840" role="img" aria-label="Cartoon robot sledding down a loss curve past a local minimum"'))
svg = re.sub(r'<!-- top ribbon -->.*?<!-- floating doodles -->', '<!-- floating doodles -->', svg, flags=re.S)

LEG = {"intuition": "The plain-English idea before any symbols. Read these even if you skip the maths.",
       "math": "Derivations and proofs. Optional on a first pass, gold on a second one.",
       "example": "Small numbers you can check with a pen and paper.",
       "code": "Short Python with scikit-learn, PyTorch, Keras or Hugging Face.",
       "pitfall": "The mistakes that quietly ruin models, exams and interviews.",
       "fun": "A joke, an analogy or a story, because smiling brains learn better.",
       "check": "Questions to test yourself. Tap “Show answer” when you're ready.",
       "interview": "Questions that really get asked in data science and ML interviews."}
legend = "".join(f'<div class="admonition {k}"><p class="admonition-title">{DEFAULT_TITLES[k]}</p><p>{v}</p></div>' for k, v in LEG.items())
shutil.copy(os.path.join(ROOT, "figs", "f00_roadmap.svg"), os.path.join(OUT, "figs", "f00_roadmap.svg"))

parts_html, ci = [], 0
pbar = '<div class="pprog"><span class="pb"><i></i></span><b>0 / 0</b></div>'


def li(p):
    fresh = f'<em class="fresh">fresh</em>' if p["key"] in NEW else ""
    return f'<li><a href="{p["file"]}"><i>{p["label"]}</i><span class="lt">{html.escape(re.sub("<[^>]+>", "", p["title"]))}</span>{fresh}<em class="ctag" data-k="{p["key"]}" hidden></em></a></li>'

for pi, (roman, ptitle, blurb, keys) in enumerate(PARTS):
    pc = ACC[pi % len(ACC)]
    lis = ""
    for _ in keys:
        p = pages[ci]; ci += 1
        lis += li(p)
    st = f"--pc:{pc}" + (f";--on:{ON[pc]}" if pc in ON else "")
    parts_html.append(f'<div class="part" style="{st}" data-part="{roman}"><h3><small>Part {roman}</small>{html.escape(ptitle)}</h3><p>{html.escape(blurb)}</p>{pbar}<ol>{lis}</ol></div>')
lis = "".join(li(p) for p in pages if p["kind"] == "Appendix")
parts_html.append(f'<div class="part" style="--pc:#8D99AE" data-part="VII"><h3><small>Part VII</small>Appendices</h3><p>A Python crash course, one-page cheat sheets, an interview drill and a glossary.</p>{pbar}<ol>{lis}</ol></div>')

nchap = sum(p["kind"] == "Chapter" for p in pages)
BY_KEY = {pp["key"]: pp for pp in pages}
BERT_FILE = BY_KEY["ch27_bert"]["file"]
def chref(k): return f'<a href="{BY_KEY[k]["file"]}">Chapter {BY_KEY[k]["label"]}, {html.escape(re.sub("<[^>]+>", "", BY_KEY[k]["title"]))}</a>'
PART_FIRST = {roman: BY_KEY[keys[0]]["file"] for roman, _, _, keys in PARTS}
home = f'''<section class="hero">
  <div>
    <span class="kicker">The zero-to-transformers field guide</span>
    <h1>Machine <span>Learning</span></h1>
    <p class="tape">a gradient descent into madness (with snacks)</p>
    <p class="lede">A self-contained, illustrated study guide for complete beginners: from cleaning a CSV to how large language models are built, explained in plain words, pictures, maths and Python.</p>
    <div class="ctas"><a class="btn main" href="ch-01.html">Start Chapter 1</a><a class="btn" id="continue" href="ch-01.html" hidden>Continue reading <small></small></a><a class="btn" href="{PDF}" download>Download PDF <small>{pdf_mb:.0f} MB</small></a></div>
    <div class="stats"><span><b>{nchap}</b>chapters</span><span><b>{total_figs}</b>diagrams</span><span><b>4</b>appendices</span><span><b>0</b>prerequisites*</span></div>
  </div>
  <div class="hero-art">{svg}</div>
</section>
<section class="band training" aria-labelledby="still">
  <div class="tgrid">
    <div class="tnote">{gradi("smirk", size=96)}<div class="bub big"><h2 id="still">This guide is still training.</h2><p>Like any good model, it hasn't converged yet. New chapters get added as the author learns, studies and gets suitably obsessed with them. Think of it as online learning: one mini-batch at a time, with the occasional learning-rate spike when something gets exciting. Check back often. Gradi certainly will.</p></div></div>
    <div class="whatsnew"><h3>Latest weight updates</h3><ul>
      <li><b>16 Dec</b> Three new chapters from the author's notes: {chref("ch16_xgboost")} (every derivation, plus a from-scratch version that matches the real library), {chref("ch27_gpt")} and {chref("ch29_search")}</li>
      <li><b>16 Dec</b> Deeper maths in {chref("ch16_ensembles")} (why more trees stop helping), {chref("ch27_llm_inside")} (softmax, the cross-entropy gradient, decoding by hand, why models hallucinate), {chref("ch29_rag")} (agentic RAG with LangGraph and evaluation) and {chref("ch30_finetuning")} (LoRA and QLoRA, number by number)</li>
      <li><b>9 Dec</b> {chref("ch27_bert")} (now with 100% more masking)</li>
      <li><b>9 Dec</b> Progress bars that remember where you are, and a <a href="sources.html">sources page</a> with all the books and playlists</li>
    </ul></div>
  </div>
</section>
<section class="band" aria-labelledby="how">
  <h2 id="how">How to use this guide</h2>
  <p class="sub">Every idea comes four ways: plain words, a picture, the maths, and a few lines of Python. If one view clicks, the others follow. Gradi, the little robot, is always descending some gradient, usually too fast and towards the wrong minimum. Gradi's mistakes are your shortcuts.</p>
  <div class="legend">{legend}</div>
  <div class="paths">
    <div class="path" style="--pc:var(--teal)"><h3>Complete beginner</h3><p>About 10–12 weeks. New to Python? Start with <a href="appendix-a.html">Appendix A</a>, then read straight through. Do every Quick check; skip "Under the hood" on the first pass.</p></div>
    <div class="path" style="--pc:var(--coral)"><h3>Exam or interview soon</h3><p>Read each chapter's opener, the Intuition boxes, the figures and the TL;DR, then work through the <a href="appendix-c.html">Interview Drill</a>.</p></div>
    <div class="path" style="--pc:var(--violet)"><h3>Know classic ML already</h3><p>Skim Parts I–IV for the CS229-style derivations, then go deep on <a href="{PART_FIRST['V']}">Parts V</a> and <a href="{PART_FIRST['VI']}">VI</a>.</p></div>
  </div>
  <figure class="roadmap"><img src="figs/f00_roadmap.svg" alt="Roadmap: how the six parts of the guide build on one another" loading="lazy"></figure>
</section>
<section class="band" id="contents" aria-labelledby="ct">
  <h2 id="ct">Contents</h2>
  <p class="sub">Six parts that build on each other, plus four appendices.</p>
  <p class="wip">🚧 <i>Still in training: new chapters drop as the author covers them. Current loss: decreasing (we think).</i></p>
  <div class="progress" id="progress">
    <div class="ptop"><div><h3>Your progress</h3><p id="pmsg">Nothing read yet. Every expert started at 0%.</p></div><b id="ppct">0%</b></div>
    <div class="pb big"><i></i></div>
    <p class="pnote">Weighted by chapter length. Sections tick themselves off as you scroll past them. Saved in this browser only, so a different phone or laptop starts at zero; carry it over with a progress code.</p>
    <div class="pbtns"><button class="btn" type="button" id="pcopy">Copy my progress code</button><button class="btn" type="button" id="pload">Load a progress code</button><button class="btn ghost" type="button" id="preset">Reset</button></div>
    <div class="pcode" id="pcodebox" hidden><label for="pcode">Progress code</label><textarea id="pcode" rows="3" spellcheck="false" placeholder="Paste a code that starts with MLFG1."></textarea><div class="pbtns"><button class="btn main" type="button" id="papply">Load it</button><span id="pstatus" role="status"></span></div></div>
  </div>
  <div class="parts" id="parts">{"".join(parts_html)}</div>
</section>'''
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(
    shell(f"{SITE}: Machine Learning from Zero to Transformers",
          "A free, illustrated, beginner-friendly study guide to machine learning: data preprocessing, classic ML, deep learning, transformers and LLMs, with 400+ diagrams.", home))


# ---------- sources page ----------
SRC_COLS = [("geron", "Géron", r"Géron"), ("alammar", "Alammar & Grootendorst", r"Alammar"), ("cxml", "CampusX ML", r"100 Days of (ML|Machine)"),
            ("cxdl", "CampusX DL", r"100 Days of Deep"), ("cs229", "CS229", r"CS229"), ("b3", "3Blue1Brown", r"3Blue1Brown"), ("notes", "Author's notes", r"handwritten|author's (own )?(typed |handwritten )?notes")]
used = {c: [] for c, _, _ in SRC_COLS}
rows = []
for pp in pages:
    raw = open(os.path.join(CH, pp["key"] + ".md"), encoding="utf-8").read()
    m = re.search(r"\n!!! source[^\n]*\n((?:    [^\n]*\n?|\n)*)", raw)
    box = m.group(1) if m else ""
    hits = [bool(re.search(rx, box)) for _, _, rx in SRC_COLS]
    for (c, _, _), h_ in zip(SRC_COLS, hits):
        if h_:
            used[c].append(pp)
    if any(hits):
        cells = "".join(f'<td class="{c}">{"●" if h_ else ""}</td>' for (c, _, _), h_ in zip(SRC_COLS, hits))
        rows.append(f'<tr><th scope="row"><a href="{pp["file"]}">{pp["label"]}. {html.escape(re.sub("<[^>]+>", "", pp["title"]))}</a></th>{cells}</tr>')


def chips(c):
    return " ".join(f'<a class="chip" href="{q["file"]}">{q["label"]}</a>' for q in used[c])


BOOKS = [
    ("geron", "Hands-On Machine Learning with Scikit-Learn, Keras &amp; TensorFlow", "Aurélien Géron", "3rd edition · O'Reilly · 2022", "#4EA8DE",
     "The practical backbone of Parts I–V.",
     "Géron's book is the reason Gradi can say \"pipeline\" without blushing. Dense, practical, and stuffed with notebooks. If this guide is the trailer, this is the full movie (with deleted scenes).",
     "https://www.amazon.in/Hands-Machine-Learning-Scikit-Learn-TensorFlow/dp/9355421982", "Indian full-colour print",
     "Heads-up: Géron has since written a PyTorch edition (2025). Our deep-learning chapters follow the Keras / TensorFlow editions."),
    ("alammar", "Hands-On Large Language Models", "Jay Alammar &amp; Maarten Grootendorst", "O'Reilly · 2024", "#7B61FF",
     "Where most of Part VI comes from.",
     "Jay Alammar draws transformers so well that Gradi briefly considered a career in illustration. This book is why Part VI has pictures instead of panic.",
     "https://www.amazon.in/Hands-Large-Language-Models-Understanding/dp/935542552X", "Indian full-colour edition", ""),
]
VIDEOS = [
    ("cxml", "100 Days of Machine Learning", "CampusX", "134 videos · in Hindi", "#FF6B6B", "Start here, from zero.",
     "Explains things like a patient senior the night before your exam: thorough, friendly, and slightly disappointed that you skipped the EDA.",
     "https://www.youtube.com/playlist?list=PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH"),
    ("cxdl", "100 Days of Deep Learning", "CampusX", "84 videos · in Hindi", "#2EC4B6", "Perceptrons to transformers, one day at a time.",
     "Picks up exactly where the ML series leaves off. The \"days\" are aspirational; Gradi took about forty extra.",
     "https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn"),
    ("cs229", "CS229: Machine Learning (Autumn 2018)", "Stanford Online · Andrew Ng", "21 lectures", "#1D3557", "When you want the maths. All of it.",
     "The deep end of the pool. Bring a towel and a pen. Gradi brought a calculator and a small emotional-support cookie.",
     "https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU"),
    ("b3", "Neural Networks", "3Blue1Brown", "10 videos", "#43AA8B", "For the moment it finally clicks.",
     "Gorgeous animations that make backprop look like ballet. Gradi watched the backprop video four times and cried a little at the gradient.",
     "https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi"),
]


def book_card(c, t, a, ed, col, best, quip, url, edn, note):
    nt = f'<p class="note">{note}</p>' if note else ""
    return (f'<article class="src book" style="--bc:{col}">'
            f'<div class="cover" aria-hidden="true"><span class="spine"></span><b>{t}</b><small>{a}</small><em>Gradi\'s copy</em></div>'
            f'<div class="sbody"><h3>{t}</h3><p class="meta">{a} · {ed}</p><p class="best"><b>Best for:</b> {best}</p><p class="quip">{quip}</p>{nt}'
            f'<p class="used"><b>Feeds into:</b> {chips(c)}</p>'
            f'<a class="btn main" href="{url}" target="_blank" rel="noopener">Find it on Amazon <small>{edn}</small></a></div></article>')


def vid_card(c, t, ch, n, col, best, quip, url):
    return (f'<article class="src vid" style="--bc:{col}">'
            f'<div class="thumb" aria-hidden="true"><span class="play">▶</span><small>{ch}</small></div>'
            f'<div class="sbody"><h3>{t}</h3><p class="meta">{ch} · {n}</p><p class="best"><b>Best for:</b> {best}</p><p class="quip">{quip}</p>'
            f'<p class="used"><b>Feeds into:</b> {chips(c)}</p>'
            f'<a class="btn main" href="{url}" target="_blank" rel="noopener">Open the playlist</a></div></article>')


books_html = "".join(book_card(*b) for b in BOOKS)
vids_html = "".join(vid_card(*v) for v in VIDEOS)
head_cells = "".join(f'<th scope="col">{n}</th>' for _, n, _ in SRC_COLS)
sources = (
    f'<article class="sources">'
    f'<section class="band shero"><div class="tnote">{gradi("happy", size=110)}<div class="bub big">'
    f'<h1>Where Gradi learned all this</h1>'
    f"<p>I didn't learn this from scratch. Nobody does. Here are the giants whose shoulders I'm standing on: slightly wobbly, holding snacks. "
    f"If a chapter clicks for you, these are the people to thank. If it doesn't, that's on me.</p></div></div></section>"
    f'<section class="band" aria-labelledby="books"><h2 id="books">📚 The bookshelf</h2>'
    f'<p class="sub">Two books did the heavy lifting. Buy them, borrow them from the library, or sweet-talk a senior. They go deeper than this guide ever will.</p>'
    f'<div class="shelf">{books_html}</div></section>'
    f'<section class="band" aria-labelledby="videos"><h2 id="videos">🎬 The video shelf</h2>'
    f'<p class="sub">Four playlists, about 250 videos, and an unreasonable amount of chai.</p>'
    f'<div class="shelf vids">{vids_html}</div></section>'
    f'<section class="band" aria-labelledby="notes"><h2 id="notes">✍️ The author\'s own notes</h2>'
    f'<div class="src mynotes"><div class="sbody"><p class="quip">Behind every chapter sits a pile of the author\'s handwritten notes: '
    f"equations derived by hand, diagrams drawn three times until they made sense, and margins full of \"wait, WHY?\". "
    f"The books and videos taught it; the notebook is where it actually stuck. "
    f"Gradi photocopied every page. Twice. As the notebook keeps filling up, so will this guide.</p></div></div></section>"
    f'<section class="band" aria-labelledby="map"><h2 id="map">🗺️ Which source for which chapter?</h2>'
    f'<p class="sub">Want the original lecture or book section behind a chapter? Find the row, follow the dot. Each chapter\'s "Where this comes from" box names the exact lectures and book chapters.</p>'
    f'<div class="tbl srcmap"><table><thead><tr><th scope="col">Chapter</th>{head_cells}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>'
    f'<section class="band" aria-labelledby="papers"><div class="src papers"><div class="sbody">'
    f'<h2 id="papers">"Wait, what about the research papers?"</h2>'
    f"<p class=\"quip\">Oh, we read those too. Lots of them. Somewhere around paper number twelve, Gradi lost count, spilled chai on the list, and gave up keeping track. "
    f"They're in here, woven into the chapters. If you want to find them, go digging: get your hands dirty like we did. "
    f"Fair warning: they have more Greek letters than a fraternity party.</p></div></div></section>"
    f"</article>")
open(os.path.join(OUT, "sources.html"), "w", encoding="utf-8").write(
    shell(f"Where Gradi learned all this · {SITE}", "The books, YouTube playlists and notes behind the ML Field Guide, and which chapter each one feeds into.", sources))
search_s.append({"u": "sources.html", "t": "Sources: books, playlists and notes", "c": "Where Gradi learned all this"})
json.dump({"s": search_s, "p": search_p}, open(os.path.join(OUT, "assets/search.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

# ---------- 404 ----------
open(os.path.join(OUT, "404.html"), "w", encoding="utf-8").write(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Lost in a local minimum · {SITE}</title>
<style>body{{margin:0;min-height:100vh;display:grid;place-content:center;text-align:center;background:#FFFDF7;color:#22223B;font:18px/1.6 system-ui,sans-serif;padding:20px}}h1{{color:#1D3557;font-size:34px;margin:10px 0}}a{{color:#fff;background:#FF6B6B;padding:12px 20px;border-radius:12px;text-decoration:none;font-weight:700;display:inline-block;margin-top:10px}}</style></head>
<body><div>{gradi("worried", size=120)}<h1>This page is stuck in a local minimum</h1><p>Gradi couldn't find it. Let's restart from the top.</p><a id="home" href="./">Back to the guide</a></div>
<script>var s=location.pathname.split("/").filter(Boolean);if(location.hostname.endsWith("github.io")&&s.length)document.getElementById("home").href="/"+s[0]+"/";</script></body></html>''')
print("pages", len(pages) + 1, "figs", len(os.listdir(os.path.join(OUT, "figs"))), "search KB", os.path.getsize(os.path.join(OUT, "assets/search.json")) // 1024)
