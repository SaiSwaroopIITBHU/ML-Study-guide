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
PDF = "downloads/ML-Field-Guide.pdf"
ACC = build.ACCENTS
ON = {"#FFB703": "#1D3557", "#2EC4B6": "#1D3557"}
SITE = "ML Field Guide"

for d in ["assets", "figs", "downloads"]:
    shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)
for f in os.listdir(OUT) if os.path.isdir(OUT) else []:
    if f.endswith(".html"):
        os.remove(os.path.join(OUT, f))
for d in ["assets/fonts", "assets/katex/contrib", "figs", "downloads"]:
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
shutil.copy(PDF_SRC, os.path.join(OUT, PDF))
pdf_mb = os.path.getsize(PDF_SRC) / 1e6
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
  <nav class="navl" aria-label="Main"><a href="index.html#contents">Contents</a><a href="{PDF}" download>PDF</a>
  <button class="icon-btn" id="theme" type="button" aria-label="Switch light or dark mode">{MOON}</button></nav>
  <div class="sbox"><input id="q" type="search" placeholder="Search the guide…  ( / )" autocomplete="off" aria-label="Search the guide"><div class="res" id="res" hidden></div></div>
</header>
<main id="main">
{body}
</main>
<footer class="foot">
  <p><b>{SITE}</b> · The Zero-to-Transformers study guide. Distilled and re-explained from Géron's <i>Hands-On Machine Learning</i>, Alammar &amp; Grootendorst's <i>Hands-On Large Language Models</i>, CampusX's 100 Days of ML and Deep Learning, Stanford CS229 (2018) and 3Blue1Brown's deep learning series. Every explanation and diagram is written fresh; sources are credited in each chapter's "Where this comes from" box.</p>
  <p><a href="{PDF}" download>Download the whole guide as a PDF</a> ({pdf_mb:.0f} MB, {604} pages) · <a href="index.html#contents">All chapters</a></p>
</footer>
<script defer src="assets/katex/katex.min.js"></script>
<script defer src="assets/katex/contrib/auto-render.min.js"></script>
<script defer src="assets/site.js"></script>
</body></html>
'''


# ---------- chapters ----------
search_s, search_p, total_figs = [], [], 0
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
    learn = "".join(f"<li>{build.markdown.markdown(x.strip())[3:-4]}</li>" for x in meta.get("learn", "").split("|") if x.strip())
    side = "".join(f'<a href="#{sid}">{a} {html.escape(t)}</a>' for a, t, sid in secs)
    prev, nxt = (pages[i - 1] if i else None), (pages[i + 1] if i + 1 < len(pages) else None)
    cell = lambda q, cls, lab: f'<a class="{cls}" href="{q["file"]}"><small>{lab}</small><b>{q["kind"]} {q["label"]}: {html.escape(q["title"])}</b></a>' if q else f'<span class="{cls}"></span>'
    learn_block = f'<div class="learn"><h2 class="lh">By the end of this {p["kind"].lower()} you will be able to…</h2><ul>{learn}</ul></div>' if learn else ""
    body = f'''<article class="chap" style="{accstyle(acc)}" data-id="{p["id"]}" data-title="{html.escape(p["kind"] + " " + p["label"] + ": " + p["title"])}">
<p class="crumb"><a href="index.html#contents">Contents</a> › {html.escape(p["part"])}</p>
<header class="ophead"><div class="blob"><span>{p["kind"]}</span><b>{p["label"]}</b></div>
<div class="opmain"><h1>{meta["title"]}</h1><p class="opsub">{meta.get("subtitle", "")}</p>
{f'<div class="bubrow">{gradi(meta.get("mood", "happy"), body=acc, size=70)}<p class="bub">{meta.get("quip", "")}</p></div>' if meta.get("quip") else ""}</div></header>
{learn_block}
<div class="chgrid"><nav class="side" aria-label="Sections in this {p["kind"].lower()}"><p>On this page</p>{side}</nav>
<div class="prose">{h}
<div class="donebox"><p><b>Finished?</b> Tick it off. Your progress is saved in this browser and shows on the contents page.</p><button class="btn" id="done" type="button" aria-pressed="false">Mark this chapter as done</button></div>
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
for pi, (roman, ptitle, blurb, keys) in enumerate(PARTS):
    pc = ACC[pi % len(ACC)]
    lis = ""
    for _ in keys:
        p = pages[ci]; ci += 1
        lis += f'<li><a href="{p["file"]}"><i>{p["label"]}</i>{html.escape(re.sub("<[^>]+>", "", p["title"]))}<em class="done-tag" data-done="{p["id"]}" hidden>✓ done</em></a></li>'
    st = f"--pc:{pc}" + (f";--on:{ON[pc]}" if pc in ON else "")
    parts_html.append(f'<div class="part" style="{st}"><h3><small>Part {roman}</small>{html.escape(ptitle)}</h3><p>{html.escape(blurb)}</p><ol>{lis}</ol></div>')
lis = "".join(f'<li><a href="{p["file"]}"><i>{p["label"]}</i>{html.escape(p["title"])}<em class="done-tag" data-done="{p["id"]}" hidden>✓ done</em></a></li>' for p in pages if p["kind"] == "Appendix")
parts_html.append(f'<div class="part" style="--pc:#8D99AE"><h3><small>Part VII</small>Appendices</h3><p>A Python crash course, one-page cheat sheets, an interview drill and a glossary.</p><ol>{lis}</ol></div>')

nchap = sum(p["kind"] == "Chapter" for p in pages)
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
<section class="band" aria-labelledby="how">
  <h2 id="how">How to use this guide</h2>
  <p class="sub">Every idea comes four ways: plain words, a picture, the maths, and a few lines of Python. If one view clicks, the others follow. Gradi, the little robot, is always descending some gradient, usually too fast and towards the wrong minimum. Gradi's mistakes are your shortcuts.</p>
  <div class="legend">{legend}</div>
  <div class="paths">
    <div class="path" style="--pc:var(--teal)"><h3>Complete beginner</h3><p>About 10–12 weeks. New to Python? Start with <a href="appendix-a.html">Appendix A</a>, then read straight through. Do every Quick check; skip "Under the hood" on the first pass.</p></div>
    <div class="path" style="--pc:var(--coral)"><h3>Exam or interview soon</h3><p>Read each chapter's opener, the Intuition boxes, the figures and the TL;DR, then work through the <a href="appendix-c.html">Interview Drill</a>.</p></div>
    <div class="path" style="--pc:var(--violet)"><h3>Know classic ML already</h3><p>Skim Parts I–IV for the CS229-style derivations, then go deep on <a href="ch-20.html">Parts V</a> and <a href="ch-26.html">VI</a>.</p></div>
  </div>
  <figure class="roadmap"><img src="figs/f00_roadmap.svg" alt="Roadmap: how the six parts of the guide build on one another" loading="lazy"></figure>
</section>
<section class="band" id="contents" aria-labelledby="ct">
  <h2 id="ct">Contents</h2>
  <p class="sub">Six parts that build on each other, plus four appendices. <span class="progress-note" id="prog-note" hidden></span></p>
  <div class="parts" id="parts">{"".join(parts_html)}</div>
</section>'''
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(
    shell(f"{SITE}: Machine Learning from Zero to Transformers",
          "A free, illustrated, beginner-friendly study guide to machine learning: data preprocessing, classic ML, deep learning, transformers and LLMs, with 400+ diagrams.", home))

# ---------- 404 ----------
open(os.path.join(OUT, "404.html"), "w", encoding="utf-8").write(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Lost in a local minimum · {SITE}</title>
<style>body{{margin:0;min-height:100vh;display:grid;place-content:center;text-align:center;background:#FFFDF7;color:#22223B;font:18px/1.6 system-ui,sans-serif;padding:20px}}h1{{color:#1D3557;font-size:34px;margin:10px 0}}a{{color:#fff;background:#FF6B6B;padding:12px 20px;border-radius:12px;text-decoration:none;font-weight:700;display:inline-block;margin-top:10px}}</style></head>
<body><div>{gradi("worried", size=120)}<h1>This page is stuck in a local minimum</h1><p>Gradi couldn't find it. Let's restart from the top.</p><a id="home" href="./">Back to the guide</a></div>
<script>var s=location.pathname.split("/").filter(Boolean);if(location.hostname.endsWith("github.io")&&s.length)document.getElementById("home").href="/"+s[0]+"/";</script></body></html>''')
print("pages", len(pages) + 1, "figs", len(os.listdir(os.path.join(OUT, "figs"))), "search KB", os.path.getsize(os.path.join(OUT, "assets/search.json")) // 1024)
