from figkit import *
from matplotlib.patches import Circle, FancyBboxPatch, Polygon


# ---------------------------------------------------------------- cosine vs L2
@fig("fsearch_cosine_l2")
def _():
    f, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ax = axs[0]
    for v, c, lab, off in [((2, 4), GREEN, "d₁ = 2q", (0.12, 0.05)), ((1, 2), SKY, "q = (1, 2)", (-1.25, 0.1)), ((2.6, 0.6), CORAL, "d₂", (0.12, 0.05))]:
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.4 if c != GREEN else 4.5, alpha=0.9))
        ax.text(v[0] + off[0], v[1] + off[1], lab, color=c, fontsize=11, weight="bold")
    th1 = np.degrees(np.arctan2(2, 1)); th2 = np.degrees(np.arctan2(0.6, 2.6))
    from matplotlib.patches import Arc
    ax.add_patch(Arc((0, 0), 1.6, 1.6, theta1=th2, theta2=th1, color=PURPLE, lw=1.8))
    ax.text(0.95, 0.62, "θ", color=PURPLE, fontsize=13)
    ax.text(0.1, 4.55, "cos(q, d₁) = 1  (same direction, twice as long)", fontsize=9.8, color=GREEN)
    ax.set_xlim(-0.3, 3.6); ax.set_ylim(-0.3, 4.9); ax.set_aspect("equal")
    axes_clean(ax, None, None, "Cosine ignores length")
    ax = axs[1]
    t = np.linspace(0, 2 * np.pi, 300); ax.plot(np.cos(t), np.sin(t), color=GREY, lw=1.2)
    q = np.array([np.cos(1.1), np.sin(1.1)])
    for ang, c, lab in [(0.55, GREEN, "near"), (-0.5, CORAL, "far")]:
        d = np.array([np.cos(ang), np.sin(ang)])
        ax.annotate("", d, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.plot([q[0], d[0]], [q[1], d[1]], color=c, ls="--", lw=1.6)
        ax.text(d[0] + 0.06, d[1] - 0.04, lab, color=c, fontsize=11, weight="bold")
    ax.annotate("", q, (0, 0), arrowprops=dict(arrowstyle="-|>", color=SKY, lw=2.4))
    ax.text(q[0] - 0.05, q[1] + 0.08, "q", color=SKY, fontsize=12, weight="bold")
    ax.text(0, -1.35, "‖q − d‖² = 2(1 − cos θ)  for unit vectors", ha="center", fontsize=10.5, color=NAVY)
    ax.set_xlim(-1.35, 1.6); ax.set_ylim(-1.55, 1.35); ax.set_aspect("equal")
    axes_clean(ax, None, None, "Unit vectors: smaller angle = shorter chord")
    for a in axs:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values(): s.set_visible(False)
    f.tight_layout(); return f


# ---------------------------------------------------------------- IVF
@fig("fsearch_ivf")
def _():
    rng = np.random.default_rng(2)
    cents = np.array([[1, 1], [4, 1.5], [2.5, 4], [5.5, 4.2], [0.8, 3.6], [4.2, 6.2], [1.6, 6.3]])
    pts = np.concatenate([c + rng.normal(0, 0.45, (25, 2)) for c in cents])
    from scipy.spatial import Voronoi, voronoi_plot_2d
    f, ax = plt.subplots(figsize=(8.6, 5.0))
    vor = Voronoi(np.concatenate([cents, [[-10, -10], [20, -10], [-10, 20], [20, 20]]]))
    voronoi_plot_2d(vor, ax=ax, show_points=False, show_vertices=False, line_colors=GREY, line_width=1.2, line_alpha=0.8)
    q = np.array([3.3, 3.0])
    d = np.linalg.norm(cents - q, axis=1); probe = np.argsort(d)[:2]
    lab = np.argmin(np.linalg.norm(pts[:, None] - cents[None], axis=2), axis=1)
    for k in range(len(cents)):
        m = lab == k
        ax.scatter(pts[m, 0], pts[m, 1], s=14, color=CORAL if k in probe else "#C5CCD8", zorder=2)
    ax.scatter(cents[:, 0], cents[:, 1], marker="X", s=120, color=NAVY, zorder=4, label="centroids")
    ax.scatter([q[0]], [q[1]], marker="*", s=380, color=SUN, edgecolor=NAVY, zorder=5, label="query")
    ax.scatter([], [], s=14, color=CORAL, label="searched (nprobe = 2)")
    ax.scatter([], [], s=14, color="#C5CCD8", label="skipped")
    ax.set_xlim(-0.6, 6.8); ax.set_ylim(-0.4, 7.4); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("IVF: only the nearest cells are searched")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=10)
    return f


# ---------------------------------------------------------------- HNSW
@fig("fsearch_hnsw")
def _():
    f, ax = canvas(10, 5.4, (0, 20), (0, 10.8))
    rng = np.random.default_rng(5)
    base = np.column_stack([rng.uniform(1, 15, 28), rng.uniform(0, 1.6, 28)])
    layers = [(base, 0.6, "layer 0: every vector, short local links"), (base[::4], 4.0, "layer 1: fewer vectors, longer links"), (base[::12], 7.4, "layer 2: a few 'highway' nodes")]
    q = np.array([12.6, 0.9])
    for pts, y0, name in layers:
        P = pts + np.array([0, y0])
        ax.add_patch(Polygon([[0.4, y0 - 0.3], [15.6, y0 - 0.3], [16.4, y0 + 1.9], [1.2, y0 + 1.9]], closed=True, fc="#F4F6FA", ec=GREY, lw=1, zorder=0))
        for i in range(len(P)):
            dd = np.linalg.norm(P - P[i], axis=1); nn = np.argsort(dd)[1:3]
            for j in nn:
                ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color="#AEB8C8", lw=0.9, zorder=1)
        ax.scatter(P[:, 0], P[:, 1], s=26, color=SKY, edgecolor=NAVY, lw=0.6, zorder=2)
        label(ax, 16.9, y0 + 0.8, name.replace(": ", ":\n"), fs=11, ha="left", color=NAVY)
    path = [(base[::12][0] + [0, 7.4]), (base[::12][1] + [0, 7.4])]
    # greedy path illustration
    hop = [np.array([2.5, 8.2]), np.array([8.0, 8.4]), np.array([8.0, 4.9]), np.array([11.4, 4.6]), np.array([11.4, 1.2]), np.array([12.5, 1.4])]
    for a, b in zip(hop[:-1], hop[1:]):
        arrow(ax, tuple(a), tuple(b), color=CORAL, lw=2.2, ms=12)
    ax.scatter([q[0]], [q[1] + 0.6], marker="*", s=300, color=SUN, edgecolor=NAVY, zorder=5)
    hand(ax, 5.0, 10.1, "enter at the top, jump greedily, descend", fs=12.5, color=CORAL)
    return f


# ---------------------------------------------------------------- BM25 parts
@fig("fsearch_bm25_parts")
def _():
    f, ax = plt.subplots(figsize=(8.4, 3.2))
    terms = ["neural", "network"]; idf = [3.208, 2.298]; tfp = [1.650, 1.231]
    contrib = [a * b for a, b in zip(idf, tfp)]
    left = 0
    for t, c, col, i_, t_ in zip(terms, contrib, [CORAL, SKY], idf, tfp):
        ax.barh([0], [c], left=left, color=col, edgecolor=NAVY, lw=0.8)
        ax.text(left + c / 2, 0, f"'{t}'\n{i_:.3f} × {t_:.3f} = {c:.3f}", ha="center", va="center", fontsize=10.5, color="white", weight="bold")
        left += c
    ax.text(left + 0.15, 0, f"BM25 = {left:.3f}", va="center", fontsize=12, weight="bold", color=NAVY)
    ax.set_xlim(0, 10.2); ax.set_yticks([]); ax.set_ylim(-0.7, 0.7)
    axes_clean(ax, "score contribution  (IDF × saturated, length-normalised TF)", None, None)
    ax.grid(False)
    return f


# ---------------------------------------------------------------- RRF curve
@fig("fsearch_rrf_curve")
def _():
    r = np.arange(1, 51)
    f, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for ax, k, c in [(axs[0], 0, CORAL), (axs[1], 60, SKY)]:
        v = 1 / (k + r)
        ax.plot(r, v, color=c, marker="o", ms=3)
        ax.set_ylim(0, v.max() * 1.15)
        axes_clean(ax, "rank in one list", "contribution 1/(k + rank)" if k == 0 else None, f"k = {k}")
        if k == 0:
            ax.annotate("rank 1 is worth 2× rank 2", (1, 1.0), (12, 0.8), fontsize=10, color=c, arrowprops=dict(arrowstyle="-|>", color=c))
        else:
            ax.annotate("ranks 1 and 2 differ by < 2%;\nranks 48–50 hardly differ", (2, 1 / 62), (14, 0.0045), fontsize=10, color=c, arrowprops=dict(arrowstyle="-|>", color=c))
    f.tight_layout(); return f


# ---------------------------------------------------------------- cost
@fig("fsearch_cost")
def _():
    f, ax = plt.subplots(figsize=(7.6, 3.0))
    names = ["cross-encoder over\nthe whole corpus (N = 10⁷)", "retrieve, then rerank\na pool of M = 100"]
    vals = [1e7, 100]
    bars = ax.barh(names, vals, color=[CORAL, GREEN], edgecolor=NAVY, lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(1, 3e8)
    for b, v in zip(bars, vals):
        ax.text(v * 1.6, b.get_y() + b.get_height() / 2, f"{v:,.0f} passes", va="center", fontsize=10.5)
    ax.invert_yaxis()
    axes_clean(ax, "transformer forward passes per query (log scale)", None, "10⁵× less expensive work")
    ax.grid(axis="y", visible=False)
    return f


# ---------------------------------------------------------------- precision / recall @k
@fig("fsearch_pr_k")
def _():
    ret = ["d2", "d1", "d7", "d9", "d3"]; rel = {"d2", "d5", "d9"}
    ks = np.arange(1, 6)
    hits = np.cumsum([r in rel for r in ret])
    prec = hits / ks; rec = hits / len(rel)
    f, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(ks, rec, color=GREEN, marker="o", label="recall@k")
    ax.plot(ks, prec, color=CORAL, marker="s", label="precision@k")
    for k, p, r in zip(ks, prec, rec):
        hi, lo = (0.05, -0.1)
        ax.text(k + 0.08, (p + hi) if p >= r else (p + lo), f"{p:.2f}", ha="left", fontsize=9.5, color=CORAL)
        ax.text(k + 0.08, (r + lo) if p >= r else (r + hi), f"{r:.2f}", ha="left", fontsize=9.5, color=GREEN)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}\n{ret[k-1]}{' ✓' if ret[k-1] in rel else ''}" for k in ks])
    ax.set_ylim(0, 1.15)
    axes_clean(ax, "k  (document at rank k)", None, "Rel = {d2, d5, d9}")
    ax.legend(loc="upper right")
    return f


# ---------------------------------------------------------------- NDCG
@fig("fsearch_ndcg")
def _():
    f, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, rels, title in [(axs[0], [3, 0, 1, 2], "actual order: DCG = 8.792"), (axs[1], [3, 2, 1, 0], "ideal order: IDCG = 9.393")]:
        i = np.arange(1, 5)
        gain = 2 ** np.array(rels) - 1; disc = np.log2(i + 1); val = gain / disc
        ax.bar(i - 0.18, gain, width=0.36, color=SOFT[PURPLE], edgecolor=PURPLE, label="gain 2^rel − 1")
        ax.bar(i + 0.18, val, width=0.36, color=PURPLE, edgecolor=NAVY, label="gain / log₂(i + 1)")
        for x, g, v, r in zip(i, gain, val, rels):
            ax.text(x + 0.18, v + 0.15, f"{v:.2f}", ha="center", fontsize=9.5)
            ax.text(x - 0.18, -0.75, f"rel {r}", ha="center", fontsize=9, color=GREY)
        ax.set_xticks(i); ax.set_ylim(-1.0, 8.2)
        axes_clean(ax, "rank i", "value" if ax is axs[0] else None, title)
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="upper right", fontsize=9.5)
    f.suptitle("NDCG@4 = 8.792 / 9.393 = 0.936", fontsize=12, color=NAVY, weight="bold", y=1.02)
    f.tight_layout(); return f


# ---------------------------------------------------------------- RAG: two pipelines
@fig("frag_two_pipelines")
def _():
    f, ax = canvas(10.4, 4.4, (0, 20.8), (0, 8.8))
    box(ax, 0.2, 4.7, 15.0, 3.9, "", SUN, fc="#FFFDF5", ls="--", lw=1.2, z=0)
    label(ax, 7.7, 8.15, "offline: ingestion (once, batched)", fs=11.5, weight="bold", color=NAVY)
    xs = [0.6, 4.3, 8.0, 11.7]
    for x, t in zip(xs, ["raw documents\n(PDF, HTML, DB)", "parse + clean\n(+ metadata)", "chunk\n(size, overlap)", "embed\nfφ(cᵢ)"]):
        box(ax, x, 5.4, 3.2, 1.9, t, SUN, fs=10.5)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, (x0 + 3.2, 6.35), (x1, 6.35))
    box(ax, 16.2, 5.2, 4.3, 2.3, "vector index\n(+ BM25 index)", TEAL, fs=11, weight="bold")
    arrow(ax, (14.9, 6.35), (16.2, 6.35))
    box(ax, 0.2, 0.2, 20.4, 3.9, "", SKY, fc="#F7FBFF", ls="--", lw=1.2, z=0)
    label(ax, 10.4, 3.6, "online: every query (fast)", fs=11.5, weight="bold", color=NAVY)
    xs2 = [0.6, 3.9, 7.2, 10.5, 13.8, 17.1]
    for x, t, c in zip(xs2, ["user query", "embed\nquery", "retrieve\ntop-k + rerank", "build\ncontext", "LLM\ngenerates", "answer +\ncitations"], [SKY, SKY, SKY, SKY, PURPLE, CORAL]):
        box(ax, x, 0.8, 3.0, 2.0, t, c, fs=10.5, weight="bold" if c == CORAL else "normal")
    for x0, x1 in zip(xs2[:-1], xs2[1:]):
        arrow(ax, (x0 + 3.0, 1.8), (x1, 1.8))
    arrow(ax, (18.3, 5.2), (8.7, 2.8), color=TEAL, ls="--", lw=1.6, rad=-0.15)
    return f


# ---------------------------------------------------------------- chunk size
@fig("frag_chunk_size")
def _():
    f, ax = plt.subplots(figsize=(7.6, 3.5))
    s = np.linspace(50, 2000, 300)
    prec = 1 / (1 + (s / 500) ** 1.3); ctx = 1 - np.exp(-s / 350)
    quality = prec * ctx; quality /= quality.max()
    ax.plot(s, prec / prec.max(), color=SKY, label="embedding sharpness / precision")
    ax.plot(s, ctx, color=GREEN, label="context kept together")
    ax.plot(s, quality, color=CORAL, lw=3, label="answer quality (schematic)")
    ax.axvspan(s[np.argmax(quality)] - 120, s[np.argmax(quality)] + 160, color=SOFT[SUN], alpha=0.8, zorder=0, lw=0)
    ax.text(s[np.argmax(quality)] + 200, 0.06, "← tune here, on your own data", fontsize=10, color="#B7791F", ha="left")
    ax.set_ylim(0, 1.12)
    axes_clean(ax, "chunk size (tokens)", None, "Chunk size is a trade-off")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=9.5)
    return f


# ---------------------------------------------------------------- diagnose
@fig("frag_diagnose")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.35; ranksep=0.4;
    w [label="wrong answer" fillcolor="#FFE3E3" style="rounded,filled,bold"];
    q [label="was the needed evidence\\nin the top-k chunks?" shape=diamond style="filled" fillcolor="#FFF1CC" fontsize=14];
    r [label="RETRIEVAL failure\\nfix: parsing, chunking, embeddings,\\nhybrid search, k, reranking, query rewriting" fillcolor="#DCEEFB"];
    g [label="GENERATION failure\\nfix: grounding prompt, citations,\\ncontext order, a stronger generator" fillcolor="#E8E3FF"];
    m1 [label="measure: recall@k, MRR, NDCG" fillcolor="#EEF0F4"];
    m2 [label="measure: faithfulness,\\ncitation correctness" fillcolor="#EEF0F4"];
    w->q; q->r [label="no"]; q->g [label="yes"]; r->m1 [style=dashed]; g->m2 [style=dashed]; }'''


# ---------------------------------------------------------------- agent graph
@fig("frag_agent_graph")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.45; ranksep=0.42;
    s [label="question" fillcolor="#FFF1CC"];
    rw [label="rewrite query" fillcolor="#DCEEFB"];
    rt [label="retrieve\\n(attempts += 1)" fillcolor="#DCEEFB"];
    gr [label="grade evidence" fillcolor="#E8E3FF"];
    ok [label="enough?" shape=diamond style=filled fillcolor="#FFF1CC"];
    lim [label="attempts\\n< max?" shape=diamond style=filled fillcolor="#FFF1CC"];
    gen [label="generate answer\\nwith citations" fillcolor="#D7F5F2" style="rounded,filled,bold"];
    fb [label="fallback: 'not enough\\nevidence to answer'" fillcolor="#FFE3E3"];
    s->rw->rt->gr->ok;
    ok->gen [label="yes"]; ok->lim [label="no"];
    lim->rw [label="yes: loop", color="#7B61FF", fontcolor="#7B61FF"];
    lim->fb [label="no", style=dashed]; }'''


# ---------------------------------------------------------------- faithfulness
@fig("frag_faithfulness")
def _():
    f, ax = canvas(10.4, 4.6, (0, 20.8), (0, 9.2))
    label(ax, 3.2, 8.75, "retrieved context", fs=11.5, weight="bold", color=NAVY)
    for k, t in enumerate(["[1] The plant opened in 2019.", "[2] It employs 1,200 people.", "[3] It makes EV batteries in Pune."]):
        box(ax, 0.3, 7.3 - k * 1.25, 5.9, 1.0, t, SKY, fs=10, ha="left")
    label(ax, 13.4, 8.75, "answer, split into claims", fs=11.5, weight="bold", color=NAVY)
    claims = [("opened in 2019 [1]", True, True), ("employs 1,200 people [1]", True, False), ("makes EV batteries [3]", True, True),
              ("supplies Tata Motors [3]", False, None), ("is in Pune [3]", True, True)]
    for k, (t, sup, cit) in enumerate(claims):
        y = 7.6 - k * 1.3
        c = GREEN if sup else CORAL
        box(ax, 7.0, y - 0.45, 8.4, 0.95, t, c, fs=10.5)
        box(ax, 15.7, y - 0.45, 2.3, 0.95, "supported" if sup else "unsupported", c, fs=9.5, weight="bold")
        if cit is not None:
            box(ax, 18.2, y - 0.45, 2.3, 0.95, "cite ✓" if cit else "cite ✗", GREEN if cit else SUN, fs=9.5, weight="bold")
    box(ax, 0.3, 0.3, 5.9, 2.4, "faithfulness = 4/5 = 0.8\nhallucination = 0.2\ncitation correct = 3/4", PURPLE, fs=10.5, weight="bold")
    return f
