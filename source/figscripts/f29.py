from figkit import *


@fig("f29_overview")
def _():
    f, ax = canvas(8.8, 3.0, (0, 17.6), (0, 6))
    for i, (t, d, c) in enumerate([("Dense retrieval", "embed query + documents;\nreturn nearest neighbours", SKY), ("Reranking", "re-score the top results\nwith a stronger model", PURPLE), ("RAG", "feed retrieved text to an LLM\nto write a grounded answer", CORAL)]):
        x = 0.3 + i * 5.8; box(ax, x, 3.3, 5.2, 1.3, t, c, fs=12, weight="bold"); box(ax, x, 0.8, 5.2, 2.2, d, c, fc="white", fs=10.5)
        if i < 2: arrow(ax, (x + 5.2, 3.95), (x + 5.8, 3.95), lw=2)
    return f


@fig("f29_dense")
def _():
    rng = np.random.default_rng(3)
    f, ax = plt.subplots(figsize=(5.8, 4.0))
    docs = {"Interstellar was released in 2014": (2.2, 1.8), "Nolan directed Interstellar": (2.6, 2.4), "The film's visual effects won an Oscar": (1.4, 2.9),
            "Bananas are rich in potassium": (-2.2, -1.5), "The stock market fell": (-1.8, 1.8), "How to bake sourdough": (0.5, -2.4)}
    q = np.array([2.3, 2.1])
    for t, p in docs.items():
        near = np.linalg.norm(np.array(p) - q) < 1.0
        ax.scatter(*p, s=60, color=TEAL if near else GREY, ec=NAVY, zorder=3); ax.text(p[0] + 0.12, p[1] - 0.32, t, fontsize=8.2)
    ax.scatter(*q, marker="*", s=300, color=CORAL, ec=NAVY, zorder=4); ax.text(q[0] - 0.3, q[1] + 1.25, "query: 'When did Interstellar come out?'", fontsize=9, color=CORAL, ha="right")
    ax.add_patch(Circle(q, 1.0, fill=False, ec=CORAL, ls="--")); ax.set_xlim(-3.2, 5.2); ax.set_ylim(-3.2, 3.8); ax.set_aspect("equal")
    axes_clean(ax, title="Dense retrieval: nearest documents in embedding space", ticks=False)
    return f


@fig("f29_chunking")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    rows = [("one vector per document", [16.6], SKY), ("fixed-size chunks", [4.0, 4.0, 4.0, 4.0], PURPLE), ("overlapping chunks", [5.0, 5.0, 5.0, 5.0], TEAL), ("by sentence / paragraph", [3.1, 5.6, 2.2, 4.8], CORAL)]
    for i, (n, ws, c) in enumerate(rows):
        y = 5.4 - i * 1.5; label(ax, 0.3, y + 0.95, n, fs=10, ha="left", weight="bold", color=NAVY); x = 0.5
        for j, w in enumerate(ws):
            if "overlapping" in n: x0 = 0.5 + j * 3.9; box(ax, x0, y - 0.05 * j, w, 0.6, "", c, alpha=0.75, r=0.06)
            else: box(ax, x, y, w - 0.1, 0.6, "", c, r=0.06); x += w
    hand(ax, 13.2, 0.3, "chunk size and overlap are hyperparameters", fs=12, color=GREY)
    return f


@fig("f29_bi_cross")
def _():
    f, ax = canvas(8.8, 3.6, (0, 17.6), (0, 7.2))
    box(ax, 0.3, 0.5, 2.6, 0.9, "query", SKY, fs=10); box(ax, 4.6, 0.5, 2.6, 0.9, "document", TEAL, fs=10)
    box(ax, 0.3, 2.0, 2.6, 1.2, "encoder", PURPLE, fs=10); box(ax, 4.6, 2.0, 2.6, 1.2, "encoder", PURPLE, fs=10)
    box(ax, 0.3, 3.8, 2.6, 0.8, "vector", SKY, fs=9.5); box(ax, 4.6, 3.8, 2.6, 0.8, "vector", TEAL, fs=9.5)
    box(ax, 2.2, 5.3, 3.2, 0.9, "cosine similarity", SUN, fs=10)
    for a, b in [((1.6, 1.4), (1.6, 2.0)), ((5.9, 1.4), (5.9, 2.0)), ((1.6, 3.2), (1.6, 3.8)), ((5.9, 3.2), (5.9, 3.8)), ((1.6, 4.6), (3.0, 5.3)), ((5.9, 4.6), (4.6, 5.3))]: arrow(ax, a, b, lw=1.3)
    label(ax, 3.75, 6.8, "Bi-encoder (embedding model)", fs=11.5, weight="bold", color=NAVY)
    box(ax, 9.6, 0.5, 7.4, 0.9, "[CLS] query [SEP] document [SEP]", CORAL, fs=10)
    box(ax, 11.3, 2.0, 4.0, 1.6, "cross-encoder\n(full attention between\nquery and document)", PURPLE, fs=9.5)
    box(ax, 11.8, 4.4, 3.0, 0.9, "relevance score", SUN, fs=10)
    arrow(ax, (13.3, 1.4), (13.3, 2.0)); arrow(ax, (13.3, 3.6), (13.3, 4.4))
    label(ax, 13.3, 6.8, "Cross-encoder (reranker)", fs=11.5, weight="bold", color=NAVY)
    hand(ax, 3.75, 6.15 - 5.8 + 5.4 - 5.2, "", fs=1)
    return f


@fig("f29_rerank_pipeline")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.2;
    q [label="query" fillcolor="#FFF8E7"]; s [label="first stage:\\nBM25 and/or dense\\nretrieval over millions" fillcolor="#DCEEFB"];
    t [label="top 100\\ncandidates" shape=note fillcolor="white"]; r [label="reranker\\n(cross-encoder)" fillcolor="#E8E3FF"]; f [label="top 3–10,\\nbest first" fillcolor="#DDF2EA" style="rounded,filled,bold"];
    q->s->t->r->f; }'''


@fig("f29_bm25")
def _():
    tf = np.linspace(0, 20, 200)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 2.9))
    for k1, c in [(0.5, SKY), (1.2, PURPLE), (2.0, CORAL)]:
        axs[0].plot(tf, tf * (k1 + 1) / (tf + k1), color=c, label=f"k₁ = {k1}")
    axs[0].plot(tf, tf, color=GREY, ls=":", label="raw count"); axs[0].set_ylim(0, 6); axs[0].legend(fontsize=8.5, loc="lower right")
    axes_clean(axs[0], "term frequency in document", "BM25 term score", "Repeating a word has diminishing returns")
    n = np.logspace(0, 6, 100); N = 1e6; axs[1].semilogx(n, np.log((N - n + 0.5) / (n + 0.5) + 1), color=TEAL)
    axes_clean(axs[1], "documents containing the term", "IDF", "Rare terms count more")
    f.tight_layout(); return f


@fig("f29_rrf")
def _():
    f, ax = canvas(8.8, 3.0, (0, 17.6), (0, 6))
    bm = ["doc C", "doc A", "doc F", "doc B"]; de = ["doc A", "doc B", "doc C", "doc E"]
    label(ax, 2.0, 5.5, "BM25 ranking", fs=11, weight="bold"); label(ax, 6.4, 5.5, "dense ranking", fs=11, weight="bold")
    for i, (a, b) in enumerate(zip(bm, de)):
        box(ax, 0.8, 4.3 - i * 1.0, 2.4, 0.8, f"{i+1}. {a}", SKY, fs=10); box(ax, 5.2, 4.3 - i * 1.0, 2.4, 0.8, f"{i+1}. {b}", PURPLE, fs=10)
    scores = {}
    for lst in [bm, de]:
        for r, d in enumerate(lst): scores[d] = scores.get(d, 0) + 1 / (60 + r + 1)
    fused = sorted(scores.items(), key=lambda x: -x[1])[:4]
    label(ax, 12.6, 5.5, "fused: Σ 1 / (60 + rank)", fs=11, weight="bold")
    for i, (d, s) in enumerate(fused): box(ax, 10.6, 4.3 - i * 1.0, 4.4, 0.8, f"{i+1}. {d}   ({s:.4f})", CORAL, fs=10)
    arrow(ax, (7.8, 3.0), (10.4, 3.0), lw=2)
    return f


@fig("f29_metrics")
def _():
    f, ax = canvas(8.8, 3.2, (0, 17.6), (0, 6.4))
    res = [1, 0, 1, 0, 0, 1]
    label(ax, 0.3, 5.7, "query results (✓ = relevant):", fs=10.5, ha="left", weight="bold")
    for i, r in enumerate(res):
        box(ax, 0.5 + i * 1.6, 4.3, 1.4, 0.9, f"#{i+1} {'✓' if r else '✗'}", TEAL if r else CORAL, fs=10.5)
    lines = ["precision@3 = 2/3", "recall@6 = 3/3 (if 3 relevant docs exist)", "reciprocal rank = 1/1 (first hit at #1)",
             "average precision = (1/1 + 2/3 + 3/6) / 3 = 0.72", "MAP = mean of AP over all queries;  nDCG also rewards graded relevance"]
    for i, l in enumerate(lines): label(ax, 0.5, 3.4 - i * 0.68, l, fs=10.5, ha="left", color=NAVY)
    return f


@fig("f29_rag")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.4; ranksep=0.4; node [fontsize=14];
    { rank=same; q; kb; } { rank=same; p; l; a; }
    q [label="user question" fillcolor="#FFF8E7"];
    r [label="retriever\\n(dense / hybrid\\n+ reranker)" fillcolor="#DCEEFB"]; kb [label="knowledge base\\n(chunked, embedded,\\nvector index)" shape=cylinder fillcolor="#D7F5F2"];
    p [label="prompt = instructions\\n+ retrieved chunks\\n+ question" fillcolor="#FFF1CC"]; l [label="LLM" fillcolor="#E8E3FF" style="rounded,filled,bold"];
    a [label="grounded answer\\nwith citations" fillcolor="#DDF2EA"];
    q->r; kb->r; r->p; p->l->a; }'''


@fig("f29_advanced")
def _():
    f, ax = canvas(8.8, 3.9, (0, 17.6), (0, 7.8))
    items = [("query rewriting", "'how bout that 2014 space film?'\n→ 'Interstellar release date'", SKY), ("multi-query", "split 'Compare Nvidia's 2020\nand 2023 results' into 2 searches", PURPLE),
             ("multi-hop", "search → read → search again\nwith what you learned", TEAL), ("query routing", "send HR questions to the HR index,\nfinance ones to the finance DB", SUN),
             ("agentic RAG", "an agent decides when and\nwhere to search", CORAL), ("HyDE", "generate a hypothetical answer,\nembed it, search with that", GREEN)]
    for i, (t, d, c) in enumerate(items):
        x = 0.3 + (i % 3) * 5.8; y = 4.6 - (i // 3) * 3.9
        box(ax, x, y + 2.1, 5.2, 0.9, t, c, fs=11, weight="bold"); box(ax, x, y, 5.2, 2.0, d, c, fc="white", fs=9.5)
    return f


@fig("f29_rag_eval")
def _():
    f, ax = canvas(7.4, 3.8, (0, 14.8), (0, 7.6))
    P = {"question": (7.4, 6.8), "retrieved context": (2.0, 1.2), "answer": (12.8, 1.2)}
    for k, (x, y) in P.items(): box(ax, x - 1.9, y - 0.5, 3.8, 1.0, k, NAVY if k == "question" else SKY if "context" in k else CORAL, fs=10.5, weight="bold")
    arrow(ax, (6.0, 6.3), (2.8, 1.7), color=PURPLE, text="context relevance /\nprecision", fs=9.5, toff=(-1.3, 0.3))
    arrow(ax, (3.9, 1.2), (10.9, 1.2), color=TEAL, text="faithfulness (grounded?)", fs=9.5, toff=(0, -0.55))
    arrow(ax, (8.8, 6.3), (12.0, 1.7), color=CORAL, text="answer relevance", fs=9.5, toff=(1.2, 0.3))
    return f
