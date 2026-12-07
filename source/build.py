"""Build the study guide: Markdown chapters -> HTML -> PDF (Chromium), with TOC page numbers & running footers."""
import re, os, sys, json, html, importlib, glob
import markdown
import fitz  # PyMuPDF
from playwright.sync_api import sync_playwright
from mascot import gradi, icon_uri, ICONS
from structure import PARTS, APPENDICES

ROOT = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(ROOT, "chapters")
OUTDIR = os.path.join(ROOT, "out")
os.makedirs(OUTDIR, exist_ok=True)

MD_EXT = ["tables", "fenced_code", "codehilite", "admonition", "attr_list", "md_in_html",
          "footnotes", "sane_lists", "def_list", "pymdownx.arithmatex", "pymdownx.tilde", "pymdownx.caret"]
MD_CFG = {"codehilite": {"guess_lang": False, "css_class": "hl"},
          "pymdownx.arithmatex": {"generic": True}}

TOTAL_FIGS = [0]
ACCENTS = ["#4EA8DE", "#FF6B6B", "#2EC4B6", "#7B61FF", "#FFB703", "#43AA8B", "#F72585"]
DEFAULT_TITLES = {"intuition": "Intuition", "math": "Under the hood", "pitfall": "Watch out!",
                  "example": "Worked example", "fun": "Fun break", "check": "Quick check",
                  "code": "In code", "source": "Where this comes from", "summary": "TL;DR",
                  "interview": "Interview corner"}


def parse_front(text):
    meta = {}
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        for line in fm.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        return meta, body
    return meta, text


FIG_RE = re.compile(r"^@fig\s+([\w\-]+)\s*\|\s*(.+?)(?:\s*\|\s*w=(\d+))?\s*$", re.M)


def render_chapter(num, key, label=None):
    path = os.path.join(CH, key + ".md")
    meta, body = parse_front(open(path, encoding="utf-8").read())
    label = label or str(num)
    figs = []

    def figrep(m):
        name, cap, w = m.group(1), m.group(2), m.group(3)
        figs.append(name)
        fn = f"{label}.{len(figs)}"
        style = f' style="width:{w}%"' if w else ""
        src = os.path.join(ROOT, "figs", name + ".svg")
        if not os.path.exists(src):
            print("  MISSING FIG", name)
        return (f'\n<figure class="fig" id="fig-{name}"><img src="file://{src}"{style}/>'
                f'<figcaption><b>Figure {fn}</b> {cap}</figcaption></figure>\n')

    body = FIG_RE.sub(figrep, body)
    # admonitions without explicit title get default
    body = re.sub(r'^!!! (\w+)\s*$', lambda m: f'!!! {m.group(1)} "{DEFAULT_TITLES.get(m.group(1), m.group(1).title())}"', body, flags=re.M)
    # make sure single-line display math ($$...$$) is its own block, also inside indented boxes
    out_lines = []
    for line in body.split("\n"):
        s = line.strip()
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            ind = line[: len(line) - len(line.lstrip())]
            out_lines += [ind.rstrip() if ind else "", line, ind.rstrip() if ind else ""]
        else:
            out_lines.append(line)
    body = "\n".join(out_lines)
    h = markdown.markdown(body, extensions=MD_EXT, extension_configs=MD_CFG)
    secs = []
    cnt = [0]

    def h2rep(m):
        cnt[0] += 1
        title = m.group(1)
        sid = f"c{label}-s{cnt[0]}"
        secs.append((f"{label}.{cnt[0]}", re.sub("<[^>]+>", "", title), sid))
        return f'<h2 id="{sid}"><span class="secnum">{label}.{cnt[0]}</span> {title}</h2>'
    h = re.sub(r"<h2[^>]*>(.*?)</h2>", h2rep, h)
    return meta, h, secs, len(figs)


def opener(label, meta, accent, kind="Chapter"):
    learn = [x.strip() for x in meta.get("learn", "").split("|") if x.strip()]
    lis = "".join(f"<li>{markdown.markdown(x)[3:-4]}</li>" for x in learn)
    mood = meta.get("mood", "happy")
    return f'''
<section class="opener" style="--accent:{accent}">
  <div class="op-top">
    <div class="op-num"><span class="op-kind">{kind}</span><span class="op-n">{label}</span></div>
  </div>
  <h1 class="chapter-title" id="ch-{label}">{meta.get("title","")}</h1>
  <div class="op-sub">{meta.get("subtitle","")}</div>
  <div class="op-bubble-row">
    <div class="op-mascot">{gradi(mood, body=accent, size=92)}</div>
    <div class="op-bubble">{meta.get("quip","")}</div>
  </div>
  <div class="op-learn"><div class="op-learn-h">By the end of this chapter you will be able to…</div><ul>{lis}</ul></div>
</section>'''


def part_page(roman, title, blurb, accent, mood):
    return f'''
<section class="partpage" style="--accent:{accent}">
  <div class="pp-label">Part {roman}</div>
  <h1 class="part-title" id="part-{roman}">{title}</h1>
  <div class="pp-blurb">{blurb}</div>
  <div class="pp-mascot">{gradi(mood, body="#FFF8E7", accent=accent, size=150)}</div>
</section>'''


def css_icons():
    out = []
    for k, (color, _) in ICONS.items():
        out.append(f'.admonition.{k}{{--ac:{color}}} .admonition.{k}>.admonition-title::before{{background-image:url("{icon_uri(k)}")}}')
    return "\n".join(out).replace("} .admonition", "}\n.admonition")


def assemble(pages=None):
    """Return full HTML. pages: dict id->page number (None on pass 1)."""
    toc_entries, bodies = [], []
    chap_meta = []
    n = 0
    total_figs = 0
    for pi, (roman, ptitle, blurb, plist) in enumerate(PARTS):
        accent = ACCENTS[pi % len(ACCENTS)]
        bodies.append(part_page(roman, ptitle, blurb, accent, ["happy", "wow", "smirk", "worried", "happy", "wow", "smirk"][pi % 7]))
        toc_entries.append(("part", f"Part {roman} · {ptitle}", f"part-{roman}"))
        for key in plist:
            n += 1
            if not os.path.exists(os.path.join(CH, key + ".md")):
                continue
            meta, h, secs, nf = render_chapter(n, key)
            total_figs += nf
            acc = ACCENTS[(n - 1) % len(ACCENTS)]
            chap_meta.append((f"ch-{n}", n, meta.get("short", meta.get("title", ""))))
            bodies.append(f'<div class="chapter" style="--accent:{acc}">' + opener(n, meta, acc) + h + "</div>")
            toc_entries.append(("ch", f"{n}. {meta.get('title','')}", f"ch-{n}"))
            toc_entries += [("sec", f"{a} {t}", sid) for a, t, sid in secs]
    bodies.append(part_page("VII", "Appendices", "A Python crash course, cheat sheets, an interview drill and a glossary.", "#8D99AE", "smirk"))
    toc_entries.append(("part", "Appendices", "part-VII"))
    for i, key in enumerate(APPENDICES):
        L = "ABCDEFG"[i]
        if not os.path.exists(os.path.join(CH, key + ".md")):
            continue
        meta, h, secs, nf = render_chapter(L, key, label=L)
        total_figs += nf
        chap_meta.append((f"ch-{L}", L, meta.get("short", meta.get("title", ""))))
        bodies.append('<div class="chapter" style="--accent:#8D99AE">' + opener(L, meta, "#8D99AE", "Appendix") + h + "</div>")
        toc_entries.append(("ch", f"{L}. {meta.get('title','')}", f"ch-{L}"))
        toc_entries += [("sec", f"{a} {t}", sid) for a, t, sid in secs]

    rows = []
    for kind, t, tid in toc_entries:
        pg = (pages or {}).get(tid, "000")
        rows.append(f'<div class="toc-{kind}"><a href="#{tid}"><span class="tt">{t}</span>'
                    f'<span class="dots"></span><span class="pg">{pg}</span></a></div>')
    TOTAL_FIGS[0] = total_figs
    front = open(os.path.join(ROOT, "frontmatter.html"), encoding="utf-8").read()
    front = front.replace("{{FIGCOUNT}}", str(total_figs)).replace("{{MASCOT}}", gradi("happy", size=110)).replace("ROOTFIGS", os.path.join(ROOT, "figs"))
    toc = '<section class="toc"><h1 class="toc-h" id="toc">Contents</h1>' + "".join(rows) + "</section>"
    css = open(os.path.join(ROOT, "style.css"), encoding="utf-8").read() + css_icons()
    from pygments.formatters import HtmlFormatter
    css += HtmlFormatter(style="friendly").get_style_defs(".hl")
    A = os.path.join(ROOT, "assets", "node_modules")
    head = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<link rel="stylesheet" href="file://{A}/katex/dist/katex.min.css">
<script src="file://{A}/katex/dist/katex.min.js"></script>
<script src="file://{A}/katex/dist/contrib/auto-render.min.js"></script>
<style>{fontfaces()}{css}</style></head><body>'''
    tail = '''<script>
document.addEventListener("DOMContentLoaded",()=>{renderMathInElement(document.body,{delimiters:[
{left:"\\\\[",right:"\\\\]",display:true},{left:"\\\\(",right:"\\\\)",display:false}],throwOnError:false,
macros:{"\\\\R":"\\\\mathbb{R}","\\\\E":"\\\\mathbb{E}","\\\\argmin":"\\\\operatorname*{arg\\\\,min}","\\\\argmax":"\\\\operatorname*{arg\\\\,max}"}});
document.fonts.ready.then(()=>{window.__done=true;});});</script></body></html>'''
    return head + front + toc + "".join(bodies) + tail, toc_entries, chap_meta


def fontfaces():
    A = os.path.join(ROOT, "assets", "node_modules", "@fontsource")
    out = []
    for fam, name, wts in [("fredoka", "Fredoka", [400, 500, 600, 700]), ("nunito", "Nunito", [400, 600, 700, 800]),
                           ("patrick-hand", "Patrick Hand", [400]), ("bangers", "Bangers", [400]),
                           ("jetbrains-mono", "JetBrains Mono", [400, 700])]:
        for w in wts:
            for sub in ["latin", "latin-ext", "greek"]:
                f = f"{A}/{fam}/files/{fam}-{sub}-{w}-normal.woff2"
                if os.path.exists(f):
                    out.append(f'@font-face{{font-family:"{name}";font-weight:{w};src:url("file://{f}") format("woff2");}}')
            f = f"{A}/{fam}/files/{fam}-latin-{w}-italic.woff2"
            if os.path.exists(f):
                out.append(f'@font-face{{font-family:"{name}";font-style:italic;font-weight:{w};src:url("file://{f}") format("woff2");}}')
    return "\n".join(out)


def render_pdf(html_str, out_pdf, page):
    hp = out_pdf.replace(".pdf", ".html")
    open(hp, "w", encoding="utf-8").write(html_str)
    page.goto("file://" + hp, wait_until="load", timeout=600000)
    page.wait_for_function("window.__done===true", timeout=600000)
    page.pdf(path=out_pdf, prefer_css_page_size=True, print_background=True, outline=True, tagged=True)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(s))).strip().lower()


def page_map(pdf, toc_entries):
    doc = fitz.open(pdf)
    pages = {}
    for pg in doc:
        for l in pg.get_links():
            nd = l.get("nameddest")
            if nd and l.get("page") is not None and nd not in pages:
                pages[nd] = l["page"] + 1
    for kind, t, tid in toc_entries:
        if tid not in pages:
            print("  TOC no link:", t)
    return pages, doc.page_count


def stamp(pdf_in, pdf_out, pages, chap_meta, part_pages):
    doc = fitz.open(pdf_in)
    fr = os.path.expanduser("~/.fonts/fredoka-500.ttf")
    nu = os.path.expanduser("~/.fonts/nunito-600.ttf")
    global NUFONT
    NUFONT = fitz.Font(fontfile=nu)
    starts = sorted((pages[cid], n, t) for cid, n, t in chap_meta if cid in pages)
    first_body = min(pages.values()) if pages else 1
    for i, pg in enumerate(doc):
        pno = i + 1
        if pno in part_pages:
            continue
        W, H = pg.rect.width, pg.rect.height
        cur = None
        for s, n, t in starts:
            if s <= pno:
                cur = (n, t)
        y = H - 26
        odd = pno % 2 == 1
        num = str(pno)
        # page-number pill
        wpill = 14 + 6.2 * len(num)
        x = W - 46 - wpill if odd else 46
        r = fitz.Rect(x, y - 11, x + wpill, y + 5)
        pg.draw_rect(r, color=None, fill=(0.114, 0.208, 0.341), radius=0.5, overlay=True)
        pg.insert_textbox(fitz.Rect(r.x0, r.y0 + 2.2, r.x1, r.y1), num, fontsize=9, fontfile=fr, fontname="fred",
                          color=(1, 1, 1), align=1)
        if cur and pno >= first_body and pno not in [s for s, _, _ in starts]:
            lab = f"{'Chapter' if isinstance(cur[0], int) else 'Appendix'} {cur[0]}  ·  {cur[1]}"
            tw = NUFONT.text_length(lab, fontsize=8)
            tx = 46 if odd else W - 46 - tw
            pg.insert_text((tx, y + 0.5), lab, fontsize=8, fontfile=nu, fontname="nun", color=(0.36, 0.40, 0.49))
            pg.draw_line((46, y - 16), (W - 46, y - 16), color=(0.86, 0.89, 0.93), width=0.6)
    doc.save(pdf_out, garbage=3, deflate=True)


def main():
    figs_only = "--nofigs" not in sys.argv
    if figs_only:
        import figkit
        for f in sorted(glob.glob(os.path.join(ROOT, "figscripts", "*.py"))):
            importlib.import_module("figscripts." + os.path.basename(f)[:-3])
        figkit.build_all()
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        html1, toc_entries, chap_meta = assemble()
        p1 = os.path.join(OUTDIR, "pass1.pdf")
        render_pdf(html1, p1, page)
        pages, npages = page_map(p1, toc_entries)
        print("pass1 pages:", npages)
        html2, _, _ = assemble(pages)
        p2 = os.path.join(OUTDIR, "pass2.pdf")
        render_pdf(html2, p2, page)
        pages2, npages2 = page_map(p2, toc_entries)
        if pages2 != pages:
            print("  page drift; third pass")
            html2, _, _ = assemble(pages2); render_pdf(html2, p2, page); pages = pages2
        # cover
        cover = open(os.path.join(ROOT, "cover.html"), encoding="utf-8").read()
        inner = re.sub(r"^<svg[^>]*>|</svg>$", "", gradi("wow").strip())
        nfig = len(glob.glob(os.path.join(ROOT, "figs", "*.svg")))
        cover = (cover.replace("{{FONTS}}", fontfaces()).replace("{{MASCOT_INNER}}", inner)
                 .replace("{{PAGES}}", str((npages2 + 1) // 50 * 50)).replace("{{FIGS}}", str(TOTAL_FIGS[0] // 50 * 50)))
        pc = os.path.join(OUTDIR, "cover.pdf")
        open(pc.replace(".pdf", ".html"), "w").write(cover)
        page.goto("file://" + pc.replace(".pdf", ".html")); page.wait_for_timeout(800)
        page.pdf(path=pc, prefer_css_page_size=True, print_background=True)
        b.close()
    part_pages = {v for k, v in pages.items() if k.startswith("part-")}
    p3 = os.path.join(OUTDIR, "stamped.pdf")
    stamp(p2, p3, pages, chap_meta, part_pages)
    final = fitz.open(pc)
    body = fitz.open(p3)
    final.insert_pdf(body)
    # bookmarks
    toc = [[1, "Cover", 1]]
    for kind, t, tid in toc_entries:
        if tid in pages:
            lvl = {"part": 1, "ch": 2, "sec": 3}[kind]
            toc.append([lvl, html.unescape(re.sub("<[^>]+>", "", t)), pages[tid] + 1])
    # fix level jumps
    fixed, prev = [], 1
    for l, t, pgn in toc:
        l = min(l, prev + 1); fixed.append([l, t, pgn]); prev = l
    final.set_toc(fixed)
    final.set_metadata({"title": "Machine Learning: The Zero-to-Transformers Field Guide", "author": "Study guide compiled with Claude"})
    out = os.path.join(OUTDIR, "ML_Zero_to_Transformers_Field_Guide.pdf")
    final.save(out, garbage=3, deflate=True)
    print("FINAL pages:", final.page_count, "->", out)


if __name__ == "__main__":
    main()
