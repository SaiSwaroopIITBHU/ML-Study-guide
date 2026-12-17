# ML Field Guide: Machine Learning from Zero to Transformers

A free, illustrated, beginner-friendly study guide to machine learning: from data preprocessing and classic ML through deep learning, transformers and large language models.

**Read it online:** https://saiswaroopiitbhu.github.io/ML-Study-guide/

- 36 chapters in six parts, plus 4 appendices (Python crash course, cheat sheets, interview drill, glossary)
- Still training: new chapters are added as the author covers them (latest: Chapter 17, XGBoost from Scratch; Chapter 29, GPT from Scratch; Chapter 32, Search from Scratch)
- 400+ diagrams, worked examples, Python snippets, quick checks with hidden answers and interview questions
- Full-text search, light and dark mode, and works on phones
- Progress bars (overall, per part and per chapter) saved in your browser, with a progress code to carry them to another device
- The whole guide as a 757-page PDF: [download it here](https://raw.githubusercontent.com/SaiSwaroopIITBHU/ML-Study-guide/pdf/ML-Field-Guide.pdf) (kept on its own `pdf` branch, so old copies never pile up in this repo)

Distilled and re-explained from Géron's *Hands-On Machine Learning*, Alammar & Grootendorst's *Hands-On Large Language Models*, CampusX's 100 Days of ML and 100 Days of Deep Learning, Stanford CS229 (2018) and 3Blue1Brown's deep learning series. Every explanation and diagram is written fresh; each chapter credits its sources in a "Where this comes from" box, and the [sources page](https://saiswaroopiitbhu.github.io/ML-Study-guide/sources.html) links all the books and playlists.

## What's in this repository

| Path | What it is |
|---|---|
| `index.html`, `sources.html`, `ch-01.html` … `ch-36.html`, `appendix-a.html` … `appendix-d.html` | The website (plain static HTML, served by GitHub Pages) |
| `assets/` | Styles, script, search index, fonts and KaTeX (all self-hosted, no outside services) |
| `figs/` | Every diagram as SVG |
| `source/` | The sources everything is built from: chapter Markdown (`source/chapters`), figure scripts, and the PDF and website build scripts |

## Editing a chapter

Each chapter is a Markdown file in `source/chapters/`. To rebuild the website after editing, from the `source/` folder (Python 3 with `markdown`, `pymdown-extensions`, `pygments`; the fonts and KaTeX come from the npm packages `katex` and `@fontsource/*` under `source/assets/node_modules`):

```bash
python3 web/gen_web.py ..
```

GitHub Pages republishes automatically a minute or two after each push.
