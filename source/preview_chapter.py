"""Render one chapter alone, in book style, to a PDF.  python3 preview_chapter.py KEY NUM OUT.pdf"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build
from build import render_chapter, opener, ACCENTS, ROOT, css_icons, fontfaces, render_pdf, stamp
from playwright.sync_api import sync_playwright

key, num, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
meta, h, secs, nf = render_chapter(num, key)
acc = ACCENTS[(num - 1) % len(ACCENTS)]
body = f'<div class="chapter" style="--accent:{acc}">' + opener(num, meta, acc) + h + "</div>"
full, _, _ = build.assemble()            # reuse the exact head/tail of the real book
head = full[:full.index("<body>") + len("<body>")]
tail = full[full.rindex("<script>\ndocument.addEventListener"):]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
raw = out.replace(".pdf", "_raw.pdf")
with sync_playwright() as p:
    b = p.chromium.launch(); page = b.new_page()
    render_pdf(head + body + tail, raw, page)
    b.close()
stamp(raw, out, {f"ch-{num}": 1}, [(f"ch-{num}", num, meta.get("short", meta["title"]))], set())
import fitz
print("pages", len(fitz.open(out)), "figures", nf)
