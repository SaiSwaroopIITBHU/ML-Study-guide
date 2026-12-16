from figkit import *
from matplotlib.patches import FancyBboxPatch, Circle


def tokrow(ax, y, toks, x0, w, h=0.8, color=SKY, fs=10, gap=0.12, fcs=None, family=None):
    xs = []
    for i, t in enumerate(toks):
        x = x0 + i * (w + gap)
        c = fcs[i] if fcs else color
        box(ax, x, y, w, h, t, c, fs=fs, r=0.08, family=family); xs.append(x + w / 2)
    return xs


def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis, keepdims=True)); return e / e.sum(axis, keepdims=True)


# ---------------------------------------------------------------- BERT vs GPT
@fig("fgpt_bert_vs_gpt")
def _():
    f, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    N = 4
    for ax, (name, causal, col) in zip(axs, [("BERT (encoder)", False, SKY), ("GPT (decoder)", True, CORAL)]):
        ax.set_xlim(-0.8, N - 0.2); ax.set_ylim(-1.9, 4.6); ax.axis("off")
        ax.set_title(name, fontsize=13, color=NAVY, weight="bold")
        xs = np.arange(N)
        for i in xs:
            ax.add_patch(FancyBboxPatch((i - 0.34, -0.3), 0.68, 0.55, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[SUN], ec=SUN, lw=1.4))
            ax.text(i, -0.03, f"x{i+1}", ha="center", va="center", fontsize=10)
            ax.add_patch(FancyBboxPatch((i - 0.34, 3.6), 0.68, 0.55, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[PURPLE], ec=PURPLE, lw=1.4))
            ax.text(i, 3.87, f"h{i+1}", ha="center", va="center", fontsize=10)
        for lvl, y in enumerate([1.3, 2.6]):
            for i in xs:
                ax.add_patch(Circle((i, y), 0.3, fc=SOFT[col], ec=col, lw=1.4, zorder=3)); ax.text(i, y, "Trm", ha="center", va="center", fontsize=8, zorder=4)
            ylo = 0.25 if lvl == 0 else 1.6
            for i in xs:
                for j in xs:
                    if causal and j > i:
                        continue
                    ax.plot([j, i], [ylo, y - 0.3], color=col, lw=0.9, alpha=0.75, zorder=1)
        for i in xs:
            ax.plot([i, i], [2.9, 3.6], color=col, lw=0.9)
        lines = (["token + position + segment emb.", "every token sees both sides", "post-LN · [CLS] task heads"] if not causal else
                 ["token + position emb. (no segment)", "each token sees only its left (mask)", "pre-LN (GPT-2) · next-token head"])
        for k, t in enumerate(lines):
            ax.text((N - 1) / 2, -0.75 - k * 0.45, t, ha="center", va="center", fontsize=11, color=NAVY)
    f.tight_layout(); return f


# ---------------------------------------------------------------- pipeline
@fig("fgpt_pipeline")
def _():
    f, ax = canvas(10.4, 6.6, (0, 20.8), (0, 13.2))
    steps = [
        ("\"I love NLP\"", "raw text", SUN),
        ("byte-level BPE  →  [40, 1842, 399, 19930]", "n token IDs", SUN),
        ("E_tok + E_pos   (look up rows of W_tok, W_pos)", "n × 768", SKY),
        ("12 × pre-LN decoder block\n(causal multi-head attention + GELU FFN, residuals)", "n × 768", CORAL),
        ("final LayerNorm", "n × 768", PURPLE),
        ("logits = X_final · W_tokᵀ   (tied weights)", "n × 50,257", GREEN),
        ("softmax at the last position → P(next token)", "50,257", GREEN),
    ]
    y = 12.2
    hs = [0.95, 0.95, 0.95, 1.6, 0.95, 0.95, 0.95]
    for k, ((t, shp, c), h) in enumerate(zip(steps, hs)):
        box(ax, 0.4, y - h, 14.6, h, t, c, fs=10.8)
        box(ax, 15.6, y - h / 2 - 0.355, 4.8, 0.71, shp, GREY, fs=10.5, weight="bold")
        if k < len(steps) - 1:
            arrow(ax, (7.7, y - h), (7.7, y - h - 0.45), lw=1.4, ms=11)
        y -= h + 0.45
    label(ax, 18.0, 12.75, "shape", fs=10.5, color=GREY, weight="bold")
    return f


# ---------------------------------------------------------------- tokens
@fig("fgpt_tokens")
def _():
    f, ax = canvas(10.4, 4.9, (0, 20.8), (0, 9.8))
    rows = [
        ("I love NLP", ["I", "␣love", "␣N", "LP"], [40, 1842, 399, 19930], SKY),
        ("unbelievable", ["un", "bel", "iev", "able"], [403, 6667, 11203, 540], CORAL),
        ("␣unbelievable", ["␣unbelievable"], [24479], GREEN),
    ]
    y = 8.6
    for text, toks, ids, c in rows:
        label(ax, 2.0, y + 0.1, text, fs=11.5, weight="bold", color=NAVY)
        x = 4.4
        for t, i in zip(toks, ids):
            w = max(1.7, 0.33 * len(t) + 0.9)
            box(ax, x, y - 0.3, w, 0.8, t, c, fs=10.5, family=["DejaVu Sans Mono"])
            label(ax, x + w / 2, y - 0.75, str(i), fs=9, color=GREY)
            x += w + 0.2
        y -= 2.0
    label(ax, 2.0, y + 0.1, "Hindi 'namaste'\n(18 UTF-8 bytes)", fs=10.5, weight="bold", color=NAVY)
    x = 4.4
    for k in range(12):
        box(ax, x, y - 0.3, 1.1, 0.8, str(k + 1), PURPLE, fs=9.5)
        x += 1.2
    label(ax, 12.0, y - 0.85, "12 byte-level pieces in GPT-2  (5 in GPT-4o's o200k vocabulary)", fs=10, color=PURPLE)
    hand(ax, 18.6, 8.4, "common word:\none token", fs=12, color=SKY)
    hand(ax, 18.6, 4.8, "leading space\nchanges the token", fs=12, color=GREEN)
    return f


# ---------------------------------------------------------------- input
@fig("fgpt_input")
def _():
    f, ax = canvas(10.4, 4.4, (0, 20.8), (0, 8.8))
    toks = ["I", "␣love", "␣N", "LP"]
    x0, w = 4.6, 3.4
    for k, (lab, prefix, c) in enumerate([("tokens", None, SUN), ("token emb.", "E", SKY), ("position emb.", "P", CORAL)]):
        y = 7.3 - k * 1.7
        label(ax, 2.2, y + 0.4, lab, fs=11, weight="bold", color=NAVY)
        for i, t in enumerate(toks):
            txt = t if prefix is None else (f"E[{t}]" if prefix == "E" else f"P[{i}]")
            box(ax, x0 + i * (w + 0.3), y, w, 0.8, txt, c, fs=10.5, family=["DejaVu Sans Mono"] if prefix is None else None)
    for i in range(4):
        cx = x0 + i * (w + 0.3) + w / 2
        arrow(ax, (cx, 3.85), (cx, 3.25), lw=1.2, ms=10)
        box(ax, x0 + i * (w + 0.3), 2.3, w, 0.85, f"x{i+1} ∈ ℝ⁷⁶⁸", GREEN, fs=10.5, weight="bold")
    label(ax, 2.2, 2.72, "input X", fs=11, weight="bold", color=NAVY)
    label(ax, 10.4, 1.25, "X = E_tok + E_pos ∈ ℝ^(4 × 768)      (no segment embeddings)", fs=11.5, color=NAVY)
    return f


# ---------------------------------------------------------------- mask
@fig("fgpt_mask")
def _():
    S = np.array([[1.0, 0.2, -0.5, 0.3], [0.4, 1.2, 0.1, -0.2], [0.3, 0.9, 0.8, 0.0], [-0.1, 0.6, 1.1, 0.7]])
    M = np.triu(np.full((4, 4), -np.inf), 1)
    A = softmax(S + M)
    f, axs = plt.subplots(1, 3, figsize=(10.4, 3.6))
    import matplotlib.colors as mc
    for ax, (mat, title, kind) in zip(axs, [(S, "scores S = QKᵀ/√d_k", "s"), (M, "causal mask M", "m"), (A, "A = softmax(S + M)", "a")]):
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(3.5, -0.5); ax.set_aspect("equal")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels([f"k{j+1}" for j in range(4)]); ax.set_yticklabels([f"q{i+1}" for i in range(4)])
        ax.grid(False); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
        for i in range(4):
            for j in range(4):
                v = mat[i, j]
                if kind == "m":
                    fc = "#FFE3E3" if np.isinf(v) else "#DDF2EA"; txt = "−∞" if np.isinf(v) else "0"
                elif kind == "s":
                    fc = mc.to_hex(plt.cm.Blues(0.15 + 0.45 * (v + 0.5) / 1.7)); txt = f"{v:.1f}"
                else:
                    fc = mc.to_hex(plt.cm.Purples(0.08 + 0.7 * v)) if v > 0 else "#F4F4F6"; txt = f"{v:.2f}" if v > 0 else "0"
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fc=fc, ec="white", lw=1.5))
                ax.text(j, i, txt, ha="center", va="center", fontsize=10.5, color=INK if not (kind == "a" and v > 0.55) else "white")
        ax.set_title(title, fontsize=11.5)
    f.tight_layout(); return f


# ---------------------------------------------------------------- why mask
@fig("fgpt_why_mask")
def _():
    f, ax = canvas(10.4, 4.2, (0, 20.8), (0, 8.4))
    for x0, title, col, masked in [(0.2, "No mask: the answer is visible", CORAL, False), (10.6, "Causal mask: only the past", GREEN, True)]:
        box(ax, x0, 0.2, 10.0, 8.0, "", col, fc="#FBFCFE", ls="--", lw=1.2, z=0)
        label(ax, x0 + 5.0, 7.7, title, fs=12, weight="bold", color=NAVY)
        toks = ["The", "cat", "sat", "on"]
        xs = tokrow(ax, 5.6, toks, x0 + 0.8, 1.9, color=SUN, fs=10.5, gap=0.35)
        label(ax, x0 + 5.0, 6.95, "position 2 must predict token 3", fs=10.5, color=NAVY)
        box(ax, xs[1] - 0.95, 3.3, 1.9, 0.8, "pos 2", PURPLE, fs=10)
        for j in range(4):
            if masked and j > 1:
                continue
            arrow(ax, (xs[j], 5.6), (xs[1], 4.1), color=CORAL if (j == 2 and not masked) else NAVY,
                  lw=2.4 if (j == 2 and not masked) else 1.1, ms=11)
        if not masked:
            box(ax, x0 + 0.8, 0.8, 8.4, 1.8, "reads 'sat' and copies it\ntraining loss ≈ 0, generation fails", CORAL, fs=10.5)
        else:
            box(ax, x0 + 0.8, 0.8, 8.4, 1.8, "must actually predict 'sat' from 'The cat'\ntraining = generation", GREEN, fs=10.5)
    return f


# ---------------------------------------------------------------- post vs pre LN
@fig("fgpt_post_pre")
def _():
    f, ax = canvas(10.4, 5.4, (0, 20.8), (0, 10.8))
    for x0, title, pre in [(0.2, "Post-LN  (BERT, GPT-1)", False), (10.6, "Pre-LN  (GPT-2, GPT-3, …)", True)]:
        box(ax, x0, 0.2, 10.0, 10.3, "", PURPLE if pre else SKY, fc="#FBFCFE", ls="--", lw=1.2, z=0)
        label(ax, x0 + 5.0, 10.0, title, fs=12.5, weight="bold", color=NAVY)
        cx = x0 + 3.6
        label(ax, cx, 0.75, "x", fs=12, weight="bold")
        if not pre:
            box(ax, cx - 1.9, 2.6, 3.8, 1.1, "Sublayer", CORAL, fs=11)
            box(ax, cx - 0.45, 4.7, 0.9, 0.9, "+", NAVY, fs=14, weight="bold")
            box(ax, cx - 1.6, 6.4, 3.2, 1.0, "LayerNorm", SUN, fs=11, weight="bold")
            arrow(ax, (cx, 1.0), (cx, 2.6)); arrow(ax, (cx, 3.7), (cx, 4.7)); arrow(ax, (cx, 5.6), (cx, 6.4)); arrow(ax, (cx, 7.4), (cx, 8.6))
            ax.plot([cx, cx + 3.2, cx + 3.2], [1.8, 1.8, 5.15], color=NAVY, lw=1.6)
            arrow(ax, (cx + 3.2, 5.15), (cx + 0.45, 5.15))
            label(ax, cx, 9.0, "LN(x + F(x))", fs=11.5, weight="bold", color=NAVY)
            hand(ax, x0 + 8.0, 6.9, "the stream\nitself is\nrenormalised", fs=11.5, color=SKY)
        else:
            box(ax, cx - 1.6, 2.5, 3.2, 1.0, "LayerNorm", SUN, fs=11, weight="bold")
            box(ax, cx - 1.9, 4.2, 3.8, 1.1, "Sublayer", CORAL, fs=11)
            box(ax, cx + 2.75, 6.4, 0.9, 0.9, "+", NAVY, fs=14, weight="bold")
            arrow(ax, (cx, 1.0), (cx, 2.5)); arrow(ax, (cx, 3.5), (cx, 4.2))
            ax.plot([cx, cx], [5.3, 6.85], color=NAVY, lw=1.6); arrow(ax, (cx, 6.85), (cx + 2.75, 6.85))
            ax.plot([cx, cx + 3.2], [1.8, 1.8], color=PURPLE, lw=3)
            arrow(ax, (cx + 3.2, 1.8), (cx + 3.2, 6.4), color=PURPLE, lw=3)
            arrow(ax, (cx + 3.2, 7.3), (cx + 3.2, 8.6), color=PURPLE, lw=3)
            label(ax, cx + 3.2, 9.0, "x + F(LN(x))", fs=11.5, weight="bold", color=NAVY)
            hand(ax, x0 + 8.7, 3.9, "identity\nhighway", fs=12, color=PURPLE)
    return f


# ---------------------------------------------------------------- gradient highway
@fig("fgpt_highway")
def _():
    f, ax = canvas(10.4, 4.6, (0, 20.8), (0, 9.2))
    for x0, title, pre in [(0.2, "Pre-LN: ∂L/∂x₁ = ∂L/∂x_L · Π (I + ∂F/∂x)", True), (10.6, "Post-LN: every path crosses an LN", False)]:
        box(ax, x0, 0.2, 10.0, 8.8, "", PURPLE if pre else SKY, fc="#FBFCFE", ls="--", lw=1.2, z=0)
        label(ax, x0 + 5.0, 8.45, title, fs=11, weight="bold", color=NAVY)
        ys = [1.3, 3.2, 5.1, 7.0]
        for k, y in enumerate(ys):
            label(ax, x0 + 1.0, y, f"x{['₁', '₂', '₃', '_L'][k]}", fs=12, weight="bold")
        for k in range(3):
            y0, y1 = ys[k], ys[k + 1]
            box(ax, x0 + 5.4, (y0 + y1) / 2 - 0.4, 2.6, 0.8, f"F{k+1}", CORAL, fs=10.5)
            arrow(ax, (x0 + 6.7, y1 - 0.15), (x0 + 6.7, (y0 + y1) / 2 + 0.4), color=CORAL, lw=1.3, ms=10)
            arrow(ax, (x0 + 6.7, (y0 + y1) / 2 - 0.4), (x0 + 2.4, y0 + 0.15), color=CORAL, lw=1.3, ms=10, rad=-0.15)
            if pre:
                arrow(ax, (x0 + 2.0, y1 - 0.25), (x0 + 2.0, y0 + 0.25), color=PURPLE, lw=3.2, ms=14)
            else:
                box(ax, x0 + 1.3, (y0 + y1) / 2 - 0.35, 1.5, 0.7, "LN", SUN, fs=10, weight="bold")
                arrow(ax, (x0 + 2.05, y1 - 0.25), (x0 + 2.05, (y0 + y1) / 2 + 0.35), color=NAVY, lw=1.6, ms=11)
                arrow(ax, (x0 + 2.05, (y0 + y1) / 2 - 0.35), (x0 + 2.05, y0 + 0.25), color=NAVY, lw=1.6, ms=11)
        hand(ax, x0 + 8.8, 4.2, "gradient\nflows\ndown", fs=11.5, color=GREY)
        if pre:
            hand(ax, x0 + 3.6, 0.65, "I · I · I = I : always a clean path", fs=11.5, color=PURPLE)
        else:
            hand(ax, x0 + 4.4, 0.65, "rescaled at every layer", fs=11.5, color="#B7791F")
    return f


# ---------------------------------------------------------------- residual growth (toy sim)
@fig("fgpt_residual_growth")
def _():
    def ln(x):
        m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / np.sqrt(v + 1e-5)
    def gelu(x): return 0.5 * x * (1 + np.tanh(0.79788456 * (x + 0.044715 * x ** 3)))
    L, d, B = 24, 64, 64
    res = {"post": np.zeros(L), "pre": np.zeros(L)}
    for seed in range(5):
        r = np.random.default_rng(seed)
        Ws = [(r.normal(0, np.sqrt(2 / (5 * d)), (d, 4 * d)), r.normal(0, np.sqrt(2 / (5 * d)), (4 * d, d))) for _ in range(L)]
        x0 = r.normal(0, 1, (B, d))
        for kind in res:
            x = x0
            for l, (W1, W2) in enumerate(Ws):
                x = ln(x + gelu(x @ W1) @ W2) if kind == "post" else x + gelu(ln(x) @ W1) @ W2
                res[kind][l] += np.sqrt((x ** 2).sum(-1)).mean() / 5
    f, ax = plt.subplots(figsize=(7.4, 3.6))
    ls = np.arange(1, L + 1)
    ax.plot(ls, res["post"], color=SKY, marker="o", ms=4, label="post-LN: reset every layer")
    ax.plot(ls, res["pre"], color=PURPLE, marker="o", ms=4, label="pre-LN: keeps accumulating")
    ax.set_ylim(0, res["pre"].max() * 1.15)
    axes_clean(ax, "layer", "‖residual stream‖ (mean)", "Size of the residual stream with depth (toy simulation)")
    ax.legend(loc="lower right")
    return f


# ---------------------------------------------------------------- layers
@fig("fgpt_layers")
def _():
    f, ax = canvas(9.6, 4.4, (0, 19.2), (0, 8.8))
    bands = [("early layers", "short, local windows · surface structure\n(the token, its neighbours, spelling, punctuation)", SKY),
             ("middle layers", "syntactic structure · relations between\nwords further apart (agreement, clauses)", PURPLE),
             ("later layers", "task-relevant, semantic, somewhat abstract features\n→ what should the next token be?", CORAL)]
    for k, (t, d, c) in enumerate(bands):
        y = 0.4 + k * 2.75
        box(ax, 0.4, y, 4.6, 2.3, t, c, fs=12, weight="bold")
        box(ax, 5.4, y, 13.4, 2.3, d, c, fs=11)
    arrow(ax, (0.15, 0.5), (0.15, 8.4), color=NAVY, lw=2.2)
    return f


# ---------------------------------------------------------------- tying
@fig("fgpt_tying")
def _():
    f, ax = canvas(10.4, 4.6, (0, 20.8), (0, 9.2))
    # the matrix
    box(ax, 7.6, 1.2, 5.6, 6.8, "", GREEN, fc=SOFT[GREEN], z=0)
    for k in range(9):
        ax.plot([7.8, 13.0], [1.6 + k * 0.72, 1.6 + k * 0.72], color=GREEN, lw=0.6, alpha=0.6)
    label(ax, 10.4, 8.45, "W_tok   (50,257 × 768)", fs=12, weight="bold", color=NAVY)
    box(ax, 7.8, 4.45, 5.2, 0.5, "row 1842  =  '␣love'", SUN, fs=9.5)
    # input side
    box(ax, 0.3, 3.95, 4.2, 1.5, "input:\ntoken 1842", SKY, fs=11)
    arrow(ax, (4.5, 4.7), (7.6, 4.7), text="look up a row", fs=10, toff=(0, 0.5))
    # output side
    box(ax, 15.6, 6.0, 4.9, 1.3, "final vector h\n(1 × 768)", PURPLE, fs=11)
    arrow(ax, (15.6, 6.3), (13.2, 5.6), color=PURPLE)
    label(ax, 14.6, 5.25, "h · W_tokᵀ", fs=10.5, color=PURPLE)
    box(ax, 15.6, 2.2, 4.9, 1.5, "logits: one score\nper vocabulary row", CORAL, fs=11)
    arrow(ax, (13.2, 3.5), (15.6, 2.9), color=CORAL)
    hand(ax, 10.4, 0.55, "one matrix, used twice: saves 38.6 M parameters in GPT-2 small", fs=12, color=GREEN)
    return f


# ---------------------------------------------------------------- params
@fig("fgpt_params")
def _():
    parts = [("token embeddings\n(tied with output)", 38_597_376, GREEN), ("position embeddings", 786_432, TEAL),
             ("attention (12 layers)", 12 * (1_771_776 + 590_592), CORAL), ("feed-forward (12 layers)", 12 * 4_722_432, SKY),
             ("LayerNorms", 12 * 3_072 + 1_536, SUN)]
    f, ax = plt.subplots(figsize=(8.6, 3.5))
    total = sum(p[1] for p in parts)
    for k, (n, v, c) in enumerate(parts):
        ax.barh(k, v / 1e6, color=c, edgecolor=NAVY, lw=0.8)
        ax.text(v / 1e6 + 0.8, k, f"{v/1e6:.1f} M  ({100*v/total:.1f}%)" if v > 1e5 else f"{v/1e3:.0f} k", va="center", fontsize=10)
    ax.set_yticks(range(len(parts))); ax.set_yticklabels([p[0] for p in parts]); ax.invert_yaxis()
    ax.set_xlim(0, 75); ax.grid(axis="y", visible=False)
    axes_clean(ax, "millions of parameters", None, f"GPT-2 small: {total:,} parameters")
    return f


# ---------------------------------------------------------------- coverage
@fig("fgpt_coverage")
def _():
    f, ax = canvas(10.4, 3.6, (0, 20.8), (0, 7.2))
    toks = ["the", "river", "bank", "was", "flooded", "after", "heavy", "rain"]
    bert_mask = [False, False, True, False, False, False, True, False]
    label(ax, 1.4, 5.6, "BERT", fs=12, weight="bold", color=SKY)
    label(ax, 1.4, 2.4, "GPT", fs=12, weight="bold", color=CORAL)
    for i, t in enumerate(toks):
        x = 2.9 + i * 2.2
        box(ax, x, 5.2, 2.0, 0.8, "[MASK]" if bert_mask[i] else t, SUN if bert_mask[i] else GREY, fs=9.5)
        if bert_mask[i]:
            hand(ax, x + 1.0, 6.5, "loss", fs=11.5, color=SKY)
        box(ax, x, 2.0, 2.0, 0.8, t, CORAL, fs=9.5)
        if i < len(toks) - 1:
            hand(ax, x + 1.0, 1.25, f"→ {toks[i+1]}", fs=10.5, color=CORAL)
    label(ax, 10.4, 4.3, "2 of 8 positions give a training signal (~15% in BERT)", fs=10.5, color=SKY)
    label(ax, 10.4, 0.4, "every position predicts the next token", fs=10.5, color=CORAL)
    return f


# ---------------------------------------------------------------- shift by one
@fig("fgpt_shift")
def _():
    f, ax = canvas(10.4, 4.0, (0, 20.8), (0, 8.0))
    toks = ["x₁ The", "x₂ cat", "x₃ sat", "x₄ on", "x₅ the", "x₆ mat"]
    label(ax, 1.6, 6.6, "input", fs=11.5, weight="bold", color=NAVY)
    label(ax, 1.6, 1.4, "target", fs=11.5, weight="bold", color=NAVY)
    for i in range(5):
        x = 3.2 + i * 3.4
        box(ax, x, 6.2, 3.0, 0.85, toks[i], SKY, fs=10.5)
        box(ax, x, 3.7, 3.0, 0.9, f"logits at {i+1}", PURPLE, fs=10)
        box(ax, x, 1.0, 3.0, 0.85, toks[i + 1], CORAL, fs=10.5)
        arrow(ax, (x + 1.5, 6.2), (x + 1.5, 4.6), lw=1.3, ms=10)
        arrow(ax, (x + 1.5, 3.7), (x + 1.5, 1.85), color=CORAL, lw=1.3, ms=10, text="CE", fs=9.5)
    hand(ax, 11.7, 0.35, "inputs x₁…x₅, targets x₂…x₆: the same sequence shifted by one", fs=12, color=GREY)
    return f


# ---------------------------------------------------------------- paradigms
@fig("fgpt_paradigms")
def _():
    f, ax = canvas(10.4, 4.4, (0, 20.8), (0, 8.8))
    cols = [("GPT-1 (2018)\nfine-tuning", SKY,
             "Premise $ Hypothesis\n→ linear layer\n\nweights updated\non labelled data"),
            ("GPT-2 (2019)\nzero-shot", PURPLE,
             "<article> TL;DR:\n→ model continues\nwith a summary\n\nweights frozen"),
            ("GPT-3 (2020)\nfew-shot", CORAL,
             "sea otter => loutre\ncheese => fromage\nplush giraffe =>\n\nweights frozen")]
    for k, (t, c, body) in enumerate(cols):
        x = 0.4 + k * 6.9
        box(ax, x, 6.6, 6.3, 1.8, t, c, fs=12, weight="bold")
        box(ax, x, 0.5, 6.3, 5.7, body, c, fs=10.5, fc="#FBFCFE")
    arrow(ax, (6.7, 7.5), (7.3, 7.5), lw=2); arrow(ax, (13.6, 7.5), (14.2, 7.5), lw=2)
    return f
