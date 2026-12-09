from figkit import *
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch


def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis, keepdims=True)); return e / e.sum(axis, keepdims=True)


def tokrow(ax, y, toks, x0, w, h=0.8, color=SKY, fs=10, gap=0.12, fcs=None):
    xs = []
    for i, t in enumerate(toks):
        x = x0 + i * (w + gap)
        c = fcs[i] if fcs else color
        box(ax, x, y, w, h, t, c, fs=fs, r=0.08); xs.append(x + w / 2)
    return xs


# ---------------------------------------------------------------- why BERT
@fig("fbert_three_models")
def _():
    f, axs = plt.subplots(1, 3, figsize=(9.6, 3.6))
    N = 4
    for ax, (name, kind, col) in zip(axs, [("BERT", "bi", SKY), ("OpenAI GPT", "ltr", CORAL), ("ELMo", "elmo", GREEN)]):
        ax.set_xlim(-0.6, N - 0.4); ax.set_ylim(-0.6, 4.4); ax.axis("off")
        ax.set_title(name, fontsize=13, color=NAVY, weight="bold")
        xs = np.arange(N)
        for i in xs:
            ax.add_patch(FancyBboxPatch((i - 0.32, -0.3), 0.64, 0.5, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[SUN], ec=SUN, lw=1.4))
            ax.text(i, -0.05, f"E{i+1}" if i < N - 1 else "EN", ha="center", va="center", fontsize=9.5)
            ax.add_patch(FancyBboxPatch((i - 0.32, 3.55), 0.64, 0.5, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[PURPLE], ec=PURPLE, lw=1.4))
            ax.text(i, 3.8, f"T{i+1}" if i < N - 1 else "TN", ha="center", va="center", fontsize=9.5)
        if kind in ("bi", "ltr"):
            for lvl, y in enumerate([1.25, 2.55]):
                for i in xs:
                    ax.add_patch(Circle((i, y), 0.3, fc=SOFT[col], ec=col, lw=1.4, zorder=3)); ax.text(i, y, "Trm", ha="center", va="center", fontsize=8, zorder=4)
                ylo = 0.2 if lvl == 0 else 1.55
                for i in xs:
                    for j in xs:
                        if kind == "ltr" and j > i:
                            continue
                        ax.plot([j, i], [ylo, y - 0.3], color=col, lw=0.9, alpha=0.75, zorder=1)
            for i in xs:
                ax.plot([i, i], [2.85, 3.55], color=col, lw=0.9)
        else:
            for row, y, d in [(0, 1.15, 1), (1, 2.45, -1)]:
                c = GREEN if row == 0 else TEAL
                for i in xs:
                    ax.add_patch(FancyBboxPatch((i - 0.32, y - 0.22), 0.64, 0.44, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT.get(c, "white"), ec=c, lw=1.3, zorder=3))
                    ax.text(i, y, "Lstm", ha="center", va="center", fontsize=7.5, zorder=4)
                    ax.plot([i, i], [0.2, y - 0.22], color=GREY, lw=0.8, zorder=1)
                for i in xs[:-1]:
                    a, b = (i + 0.32, i + 0.68) if d == 1 else (i + 0.68, i + 0.32)
                    ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1))
                ax.text(N - 0.45, y + 0.45, "left→right" if d == 1 else "right→left", fontsize=8, color=c, ha="right")
            for i in xs:
                ax.plot([i, i], [2.67, 3.55], color=GREY, lw=0.8)
        ax.text((N - 1) / 2, -0.55, {"bi": "every layer sees both sides", "ltr": "each position sees only its left", "elmo": "two one-way LSTMs, glued at the end"}[kind],
                ha="center", va="top", fontsize=9.5, color=NAVY)
    f.tight_layout(); return f


@fig("fbert_pretrain_finetune")
def _():
    f, ax = canvas(9.6, 4.8, (0, 19.2), (0, 9.6))
    for x0, title, sub, inp, body, heads in [
            (0.2, "Pre-training", "unlabelled text: books + Wikipedia", "[CLS]  A … [MASK] …  [SEP]  B … [MASK] …  [SEP]", "BERT\n(12 encoder layers)",
             [("NSP", CORAL, 2.0), ("Masked LM", PURPLE, 5.2)]),
            (10.4, "Fine-tuning", "one small new layer per task", "[CLS]  question …  [SEP]  paragraph …  [SEP]", "BERT\n(same pretrained weights)",
             [("MNLI", TEAL, 2.0), ("NER", GREEN, 4.4), ("SQuAD\nstart/end", CORAL, 6.8)])]:
        box(ax, x0, 0.2, 8.6, 9.2, "", NAVY, fc="#F7F9FC", lw=1.2, ls="--", z=0)
        label(ax, x0 + 4.3, 8.95, title, fs=13, weight="bold", color=NAVY)
        label(ax, x0 + 4.3, 8.35, sub, fs=9.5, color=GREY)
        box(ax, x0 + 0.4, 0.9, 7.8, 1.0, inp, SUN, fs=9.2)
        box(ax, x0 + 0.4, 2.6, 7.8, 2.6, body, SKY, fs=12.5, weight="bold")
        arrow(ax, (x0 + 4.3, 1.9), (x0 + 4.3, 2.6))
        for t, c, cx in heads:
            w = 2.1 if len(heads) == 3 else 2.8
            box(ax, x0 + cx - w / 2 + 0.3, 6.1, w, 1.4, t, c, fs=10, weight="bold")
            arrow(ax, (x0 + cx + 0.3, 5.2), (x0 + cx + 0.3, 6.1))
    arrow(ax, (8.85, 3.9), (10.35, 3.9), color=CORAL, lw=2.4)
    label(ax, 9.6, 4.75, "copy\nweights", fs=9, color=CORAL)
    return f


# ---------------------------------------------------------------- architecture
@fig("fbert_pipeline")
def _():
    f, ax = canvas(8.8, 4.6, (0, 17.6), (0, 9.2))
    steps = [("Input text", '"I love NLP"', CREAM, SUN), ("WordPiece tokeniser", "[CLS] i love nl ##p [SEP]", None, SUN),
             ("Token IDs", "101  1045  2293  17953  2361  102", None, PURPLE),
             ("Embeddings: token + position + segment", "X : n × 768", None, TEAL),
             ("12 × Transformer encoder layer", "n × 768  →  n × 768", None, SKY), ("Contextual embeddings", "one 768-d vector per token", None, CORAL)]
    for i, (t, sh, fc, c) in enumerate(steps):
        y = 8.0 - i * 1.5
        box(ax, 0.6, y, 7.4, 1.05, t, c, fs=10.5, weight="bold")
        label(ax, 8.2, y + 0.52, sh, fs=10.5, ha="left", color=NAVY, family=["DejaVu Sans Mono"])
        if i < len(steps) - 1:
            arrow(ax, (4.3, y), (4.3, y - 0.45))
    return f


@fig("fbert_params")
def _():
    parts = [("token embeddings", 30522 * 768, SUN), ("position + segment + LN", 512 * 768 + 2 * 768 + 2 * 768, GREY),
             ("attention (12 layers)", 12 * 2362368, SKY), ("feed-forward (12 layers)", 12 * 4722432, CORAL),
             ("LayerNorms (12 layers)", 12 * 3072, GREEN), ("pooler", 590592, PURPLE)]
    f, ax = plt.subplots(figsize=(8.6, 2.5))
    left = 0
    for n, v, c in parts:
        ax.barh(0, v / 1e6, left=left, color=c, ec="white", lw=1.5, height=0.55)
        if v > 5e6:
            ax.text(left + v / 2e6, 0, f"{v/1e6:.1f} M", ha="center", va="center", fontsize=10.5, color="white" if c not in (SUN,) else NAVY, weight="bold")
        left += v / 1e6
    ax.set_xlim(0, 112); ax.set_yticks([]); ax.set_ylim(-0.6, 1.25)
    for spine in ("left", "right", "top"): ax.spines[spine].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    ax.legend(handles, [n for n, _, _ in parts], ncol=3, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    axes_clean(ax, "millions of parameters (BERT-base total 109.5 M)")
    f.tight_layout(); return f


# ---------------------------------------------------------------- input
@fig("fbert_wordpiece")
def _():
    f, ax = canvas(8.8, 3.0, (0, 17.6), (0, 6.0))
    box(ax, 6.3, 4.8, 5.0, 0.9, '"I love NLP"', SUN, fc=CREAM, fs=12)
    arrow(ax, (8.8, 4.8), (8.8, 4.15), text="lowercase, split into WordPieces, add [CLS] and [SEP]", fs=9.5, toff=(0, 0))
    toks = ["[CLS]", "i", "love", "nl", "##p", "[SEP]"]; ids = ["101", "1045", "2293", "17953", "2361", "102"]
    cols = [PURPLE, SKY, SKY, SKY, CORAL, PURPLE]
    xs = tokrow(ax, 2.7, toks, 1.5, 2.3, h=0.9, fs=11, fcs=cols)
    for x, i in zip(xs, ids):
        arrow(ax, (x, 2.7), (x, 1.75), lw=1.1)
        box(ax, x - 1.0, 0.85, 2.0, 0.85, i, GREY, fc="white", fs=11, family=["DejaVu Sans Mono"])
    label(ax, 0.75, 3.15, "tokens", fs=10, color=NAVY, rotation=90); label(ax, 0.75, 1.28, "IDs", fs=10, color=NAVY, rotation=90)
    hand(ax, 9.2, 0.3, "## = continues the previous piece (no space before it)", fs=11.5, color=CORAL)
    return f


@fig("fbert_lookup")
def _():
    f, ax = canvas(8.8, 3.8, (0, 17.6), (0, 7.6))
    rows = [("0", "[PAD]"), ("…", ""), ("101", "[CLS]"), ("102", "[SEP]"), ("…", ""), ("1045", "i"), ("…", ""), ("2293", "love"), ("…", ""), ("17953", "nl"), ("…", ""), ("30521", "")]
    hl = {"101": PURPLE, "1045": SKY, "2293": SKY, "17953": SKY}
    y0 = 6.7
    label(ax, 3.4, 7.25, "E_tok : 30,522 × 768", fs=11.5, weight="bold", color=NAVY)
    rowy = {}
    for k, (i, t) in enumerate(rows):
        y = y0 - k * 0.5
        c = hl.get(i)
        ax.add_patch(Rectangle((1.2, y - 0.45), 4.6, 0.45, fc=SOFT[c] if c else "#F3F5F9", ec="#B8C2D3", lw=0.8))
        if i == "…":
            label(ax, 3.5, y - 0.22, "⋮", fs=10, color=GREY)
        else:
            label(ax, 1.35, y - 0.22, f"{i}  {t}", fs=8.8, ha="left", color=NAVY if c else GREY)
        rowy[i] = y - 0.22
    toks = [("[CLS]", "101"), ("i", "1045"), ("love", "2293"), ("nl", "17953"), ("##p", None), ("[SEP]", None)]
    label(ax, 13.6, 7.25, "T : 6 × 768", fs=11.5, weight="bold", color=NAVY)
    for k, (t, i) in enumerate(toks):
        y = 6.6 - k * 0.85
        c = PURPLE if t.startswith("[") else (CORAL if t.startswith("##") else SKY)
        box(ax, 11.4, y - 0.62, 4.4, 0.62, f"e_{t}", c, fs=9.5, r=0.04)
        if i:
            ax.annotate("", (11.35, y - 0.31), (5.85, rowy[i]), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1))
    hand(ax, 8.6, 0.35, "token ID t  →  row t of the table (##p and [SEP] come from rows not shown)", fs=11.5, color=NAVY)
    return f


@fig("fbert_permutation")
def _():
    f, ax = canvas(8.6, 2.8, (0, 17.2), (0, 5.6))
    for r, (sent, col) in enumerate([(["dog", "bites", "man"], SKY), (["man", "bites", "dog"], CORAL)]):
        y = 4.1 - r * 2.3
        tokrow(ax, y, sent, 0.4, 1.5, h=0.8, color=col, fs=11)
        arrow(ax, (5.3, y + 0.4), (6.5, y + 0.4))
        box(ax, 6.6, y - 0.3, 3.6, 1.4, "self-attention\n(no positions)", GREY, fc="white", fs=10)
        arrow(ax, (10.3, y + 0.4), (11.4, y + 0.4))
        outs = {"dog": "z_dog", "bites": "z_bites", "man": "z_man"}
        tokrow(ax, y, [outs[w] for w in sent], 11.5, 1.7, h=0.8, color=col, fs=10)
    hand(ax, 8.6, 0.35, "same words → same set of vectors, just in a different order", fs=12, color=CORAL)
    return f


@fig("fbert_input_repr")
def _():
    toks = ["[CLS]", "my", "dog", "is", "cute", "[SEP]", "he", "likes", "play", "##ing", "[SEP]"]
    n = len(toks); w = 1.42; g = 0.12
    f, ax = canvas(9.8, 4.4, (-3.0, n * (w + g) + 0.1), (0, 8.8))
    rows = [("Input", lambda i, t: t, CREAM, SUN, 7.4), ("Token\nembeddings", lambda i, t: f"E_{t}", None, SUN, 5.6),
            ("Segment\nembeddings", lambda i, t: "E_A" if i <= 5 else "E_B", None, GREEN, 3.4), ("Position\nembeddings", lambda i, t: f"E_{i}", None, PURPLE, 1.2)]
    for name, fn, fc, c, y in rows:
        label(ax, -1.55, y + 0.45, name, fs=9.5, color=NAVY, weight="bold")
        for i, t in enumerate(toks):
            x = i * (w + g)
            cc = c if name != "Segment\nembeddings" else (GREEN if i <= 5 else TEAL)
            box(ax, x, y, w, 0.9, fn(i, t), cc, fc=fc, fs=8.6 if name != "Input" else 9.5, r=0.08)
    for i in range(n):
        x = i * (w + g) + w / 2
        label(ax, x, 5.0, "+", fs=14, color=NAVY, weight="bold"); label(ax, x, 2.75, "+", fs=14, color=NAVY, weight="bold")
    return f


# ---------------------------------------------------------------- encoder layer
@fig("fbert_encoder_layer")
def _():
    f, ax = canvas(8.8, 6.4, (0, 17.6), (0, 12.8))
    mono = ["DejaVu Sans Mono"]
    steps = [("input X", "n × 768", CREAM, SUN, 0.5),
             ("Q, K, V projections (12 heads)", "12 × (n × 64) each", None, PURPLE, 1.95),
             ("scores QKᵀ / √64  + padding mask", "12 × (n × n)", None, PURPLE, 3.4),
             ("row-wise softmax → A", "12 × (n × n)", None, PURPLE, 4.85),
             ("Z = AV, concat heads, × W_O", "n × 768", None, PURPLE, 6.3),
             ("Add (residual)  &  LayerNorm", "n × 768", None, SUN, 7.75),
             ("FFN: 768 → 3072 (GELU) → 768", "n × 3072 → n × 768", None, CORAL, 9.2),
             ("Add (residual)  &  LayerNorm", "n × 768  (to next layer)", None, SUN, 10.65)]
    for t, sh, fc, c, y in steps:
        box(ax, 2.6, y, 8.0, 1.0, t, c, fc=fc, fs=10.5)
        label(ax, 11.0, y + 0.5, sh, fs=10, ha="left", color=NAVY, family=mono)
    for i in range(len(steps) - 1):
        y = steps[i][4] + 1.0
        arrow(ax, (6.6, y), (6.6, steps[i + 1][4]), lw=1.4)
    # residual arcs
    for ya, yb, xr in [(1.0, 8.25, 1.2), (8.75, 11.15, 1.9)]:
        ax.plot([2.6, xr, xr], [ya - 0.5, ya - 0.5, yb], color=GREEN, lw=1.8)
        ax.annotate("", (2.6, yb), (xr, yb), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.8))
    label(ax, 0.7, 4.6, "residual", fs=9.5, color=GREEN, rotation=90)
    label(ax, 1.45, 9.95, "residual", fs=9, color=GREEN, rotation=90)
    hand(ax, 6.6, 12.25, "one encoder layer  (BERT-base stacks 12)", fs=13, color=NAVY)
    return f


@fig("fbert_scaling")
def _():
    rng = np.random.default_rng(0); dk = 64
    q = rng.normal(size=(20000, dk)); k = rng.normal(size=(20000, dk))
    raw = (q * k).sum(1); sc = raw / np.sqrt(dk)
    f, axs = plt.subplots(1, 2, figsize=(8.8, 3.1))
    bins = np.linspace(-32, 32, 120)
    axs[0].hist(raw, bins=bins, color=CORAL, alpha=0.75, density=True, label=f"raw q·k  (std {raw.std():.1f})")
    axs[0].hist(sc, bins=bins, color=SKY, alpha=0.75, density=True, label=f"q·k / √64  (std {sc.std():.2f})")
    axs[0].set_ylim(0, 0.55); axs[0].legend(fontsize=8.5, loc="upper left"); axes_clean(axs[0], "score", "density", "Score spread, d_k = 64")
    s = (q[:8] * k[0]).sum(1)
    x = np.arange(8); wdt = 0.38
    axs[1].bar(x - wdt / 2, softmax(s), wdt, color=CORAL, label="softmax(raw)")
    axs[1].bar(x + wdt / 2, softmax(s / np.sqrt(dk)), wdt, color=SKY, label="softmax(scaled)")
    axs[1].set_xticks(x); axs[1].set_xticklabels([f"t{i+1}" for i in x]); axs[1].set_ylim(0, 1.15)
    axs[1].legend(fontsize=8.5, loc="upper right", ncol=2); axes_clean(axs[1], "key token", "attention weight", "Same 8 scores through softmax")
    f.tight_layout(); return f


@fig("fbert_mask")
def _():
    toks = ["[CLS]", "i", "love", "nl", "##p", "[SEP]", "[PAD]", "[PAD]"]
    n = len(toks); real = 6
    rng = np.random.default_rng(4)
    S = rng.normal(0, 1.0, (n, n)) + 1.2 * np.eye(n)
    S[:, 2] += 0.4; S[2, 3] += 1.0; S[3, 4] += 1.6; S[4, 3] += 1.6; S[:, 5] += 0.5
    Sb = S.copy(); Sb[:, real:] = -np.inf; A = softmax(Sb)
    Sc = S.copy(); Sc[np.triu_indices(n, 1)] = -np.inf; Sc[:, real:] = -np.inf; Ac = softmax(Sc)
    f, axs = plt.subplots(1, 2, figsize=(9.0, 4.0))
    for ax, M, t in [(axs[0], A, "BERT: bidirectional + padding mask"), (axs[1], Ac, "GPT-style: causal mask")]:
        disp = np.ma.masked_where(M < 1e-9, M)
        ax.imshow(np.zeros_like(M), cmap="Greys", vmin=0, vmax=8)
        ax.imshow(disp, cmap="Blues", vmin=0, vmax=0.7)
        for i in range(n):
            for j in range(n):
                if M[i, j] < 1e-9:
                    ax.text(j, i, "0", ha="center", va="center", fontsize=8, color="#9AA5B8")
                else:
                    ax.text(j, i, f"{M[i,j]:.2f}"[1:] if M[i, j] < 1 else "1", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.4 else INK)
        ax.set_xticks(range(n)); ax.set_xticklabels(toks, rotation=60, fontsize=8.5); ax.set_yticks(range(n)); ax.set_yticklabels(toks, fontsize=8.5)
        ax.set_xlabel("key (attended to)"); ax.set_ylabel("query (attending)"); ax.set_title(t, fontsize=10.5); ax.grid(False)
    f.tight_layout(); return f


@fig("fbert_multihead")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    cols = [SKY, CORAL, TEAL, PURPLE, SUN, GREEN]
    for h in range(6):
        x = 0.3 + h * 1.0 + (0.7 if h == 5 else 0)
        box(ax, x, 3.7, 0.85, 2.2, "", cols[h % 6], r=0.06)
        label(ax, x + 0.42, 4.8, f"Z{h+1 if h < 5 else 12}", fs=9, rotation=90)
    label(ax, 5.62, 4.8, "…", fs=14, color=NAVY)
    label(ax, 3.2, 6.3, "12 heads, each n × 64", fs=10.5, color=NAVY, weight="bold")
    arrow(ax, (7.0, 4.8), (7.5, 4.8)); label(ax, 7.25, 3.2, "concat", fs=9.5, color=NAVY)
    for h in range(12):
        ax.add_patch(Rectangle((7.6 + h * 0.3, 3.7), 0.3, 2.2, fc=SOFT[cols[h % 6]], ec=cols[h % 6], lw=0.8))
    label(ax, 9.4, 6.3, "n × 768", fs=10.5, color=NAVY, weight="bold")
    label(ax, 11.8, 4.8, "×", fs=18, color=NAVY)
    box(ax, 12.4, 3.6, 2.4, 2.4, "W_O\n768 × 768", NAVY, fc="#E9EEF6", fs=10)
    arrow(ax, (14.9, 4.8), (15.6, 4.8))
    box(ax, 15.7, 3.7, 1.8, 2.2, "n ×\n768", SKY, fs=10)
    hand(ax, 8.8, 1.6, "concat only places heads side by side;\nW_O lets every output dimension blend all 12 heads", fs=12, color=CORAL)
    return f


@fig("fbert_residual")
def _():
    rng = np.random.default_rng(1); d = 64; L = 12; trials = 40
    plain = np.zeros((trials, L + 1)); res = np.zeros((trials, L + 1))
    for t in range(trials):
        g1 = rng.normal(size=d); g1 /= np.linalg.norm(g1); g2 = g1.copy()
        plain[t, 0] = res[t, 0] = 1
        for l in range(L):
            J = rng.normal(0, 0.55 / np.sqrt(d), (d, d))
            g1 = J.T @ g1; g2 = (np.eye(d) + J).T @ g2
            plain[t, l + 1] = np.linalg.norm(g1); res[t, l + 1] = np.linalg.norm(g2)
    f, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(L + 1)
    ax.semilogy(x, np.median(plain, 0), "o-", color=CORAL, lw=2, label="no residual: g ← Jᵀg")
    ax.semilogy(x, np.median(res, 0), "o-", color=TEAL, lw=2, label="residual: g ← (I + J)ᵀg")
    ax.set_xticks(x); ax.set_xticklabels(["loss"] + [str(L - i) for i in range(L)])
    ax.legend(fontsize=9, loc="lower left"); ax.set_ylim(1e-4, 10)
    axes_clean(ax, "layer the gradient has reached (going backwards)", "gradient size (log)", "Gradient flowing back through 12 layers")
    f.tight_layout(); return f


@fig("fbert_layernorm")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    rng = np.random.default_rng(2)
    for p, (x0, title, mode, c) in enumerate([(1.0, "LayerNorm (BERT)", "row", SKY), (10.0, "BatchNorm", "col", CORAL)]):
        R, C = 5, 8; cell = 0.8
        for i in range(R):
            for j in range(C):
                hi = (mode == "row" and i == 1) or (mode == "col" and j == 2)
                ax.add_patch(Rectangle((x0 + j * cell, 1.0 + (R - 1 - i) * cell), cell, cell, fc=SOFT[c] if hi else "#F3F5F9", ec="#B8C2D3", lw=0.8))
        label(ax, x0 + C * cell / 2, 5.55, title, fs=12, weight="bold", color=NAVY)
        label(ax, x0 + C * cell / 2, 0.55, "features (768) →", fs=9.5, color=GREY)
        label(ax, x0 - 0.35, 1.0 + R * cell / 2, "tokens / examples →", fs=9.5, color=GREY, rotation=90)
    hand(ax, 4.2, 6.3, "μ, σ² over one token's 768 features", fs=11.5, color=SKY)
    hand(ax, 13.2, 6.3, "μ, σ² over one feature across the batch", fs=11.5, color=CORAL)
    return f


@fig("fbert_gelu")
def _():
    from math import erf
    x = np.linspace(-4, 4, 400)
    Phi = 0.5 * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    phi = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    gelu = x * Phi; dgelu = Phi + x * phi
    relu = np.maximum(0, x); drelu = (x > 0).astype(float)
    f, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    axs[0].plot(x, relu, color=GREY, lw=2, ls="--", label="ReLU"); axs[0].plot(x, gelu, color=CORAL, lw=2.4, label="GELU = x·Φ(x)")
    axs[0].legend(fontsize=9, loc="upper left"); axs[0].set_ylim(-0.6, 4); axes_clean(axs[0], "x", None, "Activation")
    axs[0].annotate("dips slightly below 0\n(min ≈ −0.17 at x ≈ −0.75)", (-0.75, -0.17), (-3.9, 1.5), fontsize=9, arrowprops=dict(arrowstyle="->", color=NAVY))
    axs[1].plot(x, drelu, color=GREY, lw=2, ls="--", label="ReLU′ (jumps at 0)"); axs[1].plot(x, dgelu, color=CORAL, lw=2.4, label="GELU′ (smooth)")
    axs[1].legend(fontsize=9, loc="upper left"); axs[1].set_ylim(-0.25, 1.45); axes_clean(axs[1], "x", None, "Derivative")
    f.tight_layout(); return f


@fig("fbert_layers")
def _():
    f, ax = canvas(8.8, 3.7, (0, 17.6), (0, 7.4))
    bands = [(1, 4, "surface", "word pieces, position, length,\npart of speech", SUN), (5, 8, "syntax", "phrases, agreement,\ndependency relations", TEAL),
             (9, 12, "semantics", "coreference, semantic roles,\nmeaning in context, task cues", PURPLE)]
    for k in range(12):
        y = 0.4 + k * 0.5
        c = SUN if k < 4 else (TEAL if k < 8 else PURPLE)
        box(ax, 1.0, y, 4.0, 0.42, f"layer {k+1}", c, fs=8.5, r=0.05)
    for lo, hi, t, d, c in bands:
        y0 = 0.4 + (lo - 1) * 0.5; y1 = 0.4 + hi * 0.5 - 0.08
        ax.plot([5.4, 5.6, 5.6, 5.4], [y0, y0, y1, y1], color=c, lw=2)
        box(ax, 6.1, y0 + 0.02, 3.0, y1 - y0 - 0.04, t, c, fs=11.5, weight="bold")
        label(ax, 9.5, (y0 + y1) / 2, d, fs=10, ha="left", color=NAVY)
    hand(ax, 13.6, 6.95, "tendencies from probing studies, not hard walls", fs=11, color=GREY)
    return f


# ---------------------------------------------------------------- pretraining
@fig("fbert_mlm")
def _():
    f, ax = canvas(9.2, 4.6, (0, 18.4), (0, 9.2))
    orig = ["[CLS]", "my", "dog", "is", "hairy", "and", "loves", "long", "walks", "[SEP]"]
    corr = ["[CLS]", "my", "dog", "is", "[MASK]", "and", "loves", "apple", "walks", "[SEP]"]
    sel = {4: ("[MASK]", "80%: replace with [MASK]", CORAL), 7: ("apple", "10%: random token", PURPLE), 1: ("my", "10%: keep unchanged", TEAL)}
    w = 1.6; g = 0.15; x0 = 0.6
    label(ax, x0 - 0.1, 8.5, "original", fs=10, ha="left", color=GREY)
    tokrow(ax, 7.4, orig, x0, w, h=0.8, color=GREY, fs=9.5)
    label(ax, x0 - 0.1, 6.55, "corrupted input (15% of positions selected; 3 here)", fs=10, ha="left", color=GREY)
    fcs = [sel[i][2] if i in sel else SKY for i in range(len(orig))]
    xs = tokrow(ax, 5.45, corr, x0, w, h=0.8, fs=9.5, fcs=fcs)
    box(ax, x0, 3.3, len(orig) * (w + g) - g, 1.3, "BERT  (bidirectional encoder)", SKY, fs=12, weight="bold")
    for i, x in enumerate(xs):
        arrow(ax, (x, 5.45), (x, 4.6), lw=0.9, color=GREY)
    for i, (t, desc, c) in sel.items():
        x = xs[i]
        arrow(ax, (x, 3.3), (x, 2.45), color=c, lw=1.6)
        box(ax, x - 0.85, 1.6, 1.7, 0.8, f"→ {orig[i]}", c, fs=10, weight="bold")
        label(ax, x, 1.15, desc, fs=9, color=c)
    hand(ax, 9.2, 0.35, "loss only at selected positions; the model can't tell which of its inputs are genuine", fs=11.5, color=NAVY)
    return f


@fig("fbert_mlm_head")
def _():
    f, ax = canvas(9.2, 2.6, (0, 18.4), (0, 5.2))
    items = [("x_i⁽¹²⁾\n(768)", SKY), ("dense + GELU\n+ LayerNorm", PURPLE), ("× E_tokᵀ + b\n(tied weights)", SUN), ("30,522\nlogits", CORAL), ("softmax,\n−log P(w*)", TEAL)]
    x = 0.3
    for i, (t, c) in enumerate(items):
        wd = 3.2
        box(ax, x, 2.0, wd, 1.5, t, c, fs=10, fc="#E9EEF6" if c == NAVY else None)
        if i < len(items) - 1:
            arrow(ax, (x + wd, 2.75), (x + wd + 0.45, 2.75))
        x += wd + 0.5
    hand(ax, 9.2, 0.8, "the same E_tok that turned IDs into vectors now turns a vector back into word scores", fs=11.5, color=CORAL)
    return f


@fig("fbert_nsp")
def _():
    f, ax = canvas(9.2, 4.4, (0, 18.4), (0, 8.8))
    ex = [("IsNext", "[CLS] the man went to [MASK] store [SEP] he bought a gallon of milk [SEP]", TEAL),
          ("NotNext", "[CLS] the man went to the store [SEP] penguins are flightless birds [SEP]", CORAL)]
    for i, (lab, s, c) in enumerate(ex):
        y = 7.4 - i * 1.25
        box(ax, 0.3, y, 13.6, 0.95, s, c, fc="white", fs=9.5)
        box(ax, 14.2, y, 3.9, 0.95, f"label: {lab}", c, fs=10, weight="bold")
    label(ax, 9.2, 5.55, "50% real next sentence, 50% random sentence from the corpus", fs=10, color=GREY)
    steps = [("BERT", SKY), ("final [CLS]\nvector", PURPLE), ("pooler\n(dense + tanh)", SUN), ("linear 768 → 2\n+ softmax", CORAL), ("P(IsNext)\nP(NotNext)", TEAL)]
    x = 0.3
    for k, (t, c) in enumerate(steps):
        box(ax, x, 2.2, 3.2, 1.6, t, c, fs=10.5, weight="bold" if k == 0 else "normal")
        if k < len(steps) - 1:
            arrow(ax, (x + 3.2, 3.0), (x + 3.6, 3.0))
        x += 3.6
    hand(ax, 9.2, 1.0, "total pretraining loss  L = L_MLM + L_NSP", fs=13, color=NAVY)
    return f


# ---------------------------------------------------------------- fine-tuning
@fig("fbert_tasks")
def _():
    f, axs = plt.subplots(2, 2, figsize=(9.4, 6.0))
    specs = [("(a) Sentence-pair classification\nMNLI, QQP, QNLI, MRPC, RTE", ["[CLS]", "A₁", "…", "[SEP]", "B₁", "…"], "cls", TEAL),
             ("(b) Single-sentence classification\nSST-2, CoLA", ["[CLS]", "w₁", "w₂", "…", "wₙ"], "cls", SKY),
             ("(c) Question answering\nSQuAD", ["[CLS]", "q₁", "…", "[SEP]", "p₁", "p₂", "…"], "span", CORAL),
             ("(d) Token tagging\nNER (CoNLL-2003)", ["[CLS]", "w₁", "w₂", "…", "wₙ"], "tag", PURPLE)]
    for ax, (t, toks, kind, c) in zip(axs.flat, specs):
        n = len(toks); ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(-0.4, 4.3); ax.axis("off")
        ax.set_title(t, fontsize=10, color=NAVY)
        for i, tk in enumerate(toks):
            ax.add_patch(FancyBboxPatch((i - 0.4, 0), 0.8, 0.55, boxstyle="round,pad=0,rounding_size=0.06", fc=SOFT[SUN] if tk not in ("[CLS]", "[SEP]") else SOFT[PURPLE], ec=SUN if tk not in ("[CLS]", "[SEP]") else PURPLE, lw=1.2))
            ax.text(i, 0.27, tk, ha="center", va="center", fontsize=8.5)
        ax.add_patch(FancyBboxPatch((-0.45, 1.0), n - 0.1, 1.0, boxstyle="round,pad=0,rounding_size=0.1", fc=SOFT[SKY], ec=SKY, lw=1.4))
        ax.text((n - 1) / 2, 1.5, "BERT", ha="center", va="center", fontsize=11, weight="bold")
        for i in range(n):
            ax.plot([i, i], [0.55, 1.0], color=GREY, lw=0.8); ax.plot([i, i], [2.0, 2.4], color=GREY, lw=0.8)
            ax.text(i, 2.6, "C" if i == 0 else f"T{i}", ha="center", va="center", fontsize=8.5, color=NAVY)
        if kind == "cls":
            ax.annotate("", (0, 3.55), (0, 2.85), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
            ax.add_patch(FancyBboxPatch((-0.45, 3.6), 2.4, 0.55, boxstyle="round,pad=0,rounding_size=0.06", fc=SOFT[c], ec=c, lw=1.4))
            ax.text(0.75, 3.87, "class label", ha="center", va="center", fontsize=9)
        elif kind == "span":
            p0 = toks.index("[SEP]") + 1
            for i in range(p0, n):
                ax.annotate("", (i, 3.4), (i, 2.85), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))
            ax.add_patch(FancyBboxPatch((p0 - 0.45, 3.45), n - p0 - 0.1, 0.65, boxstyle="round,pad=0,rounding_size=0.06", fc=SOFT[c], ec=c, lw=1.4))
            ax.text((p0 + n - 1) / 2, 3.77, "start / end span", ha="center", va="center", fontsize=9)
        else:
            for i in range(1, n):
                if toks[i] == "…":
                    continue
                ax.annotate("", (i, 3.4), (i, 2.85), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))
                ax.add_patch(FancyBboxPatch((i - 0.4, 3.45), 0.8, 0.6, boxstyle="round,pad=0,rounding_size=0.06", fc=SOFT[c], ec=c, lw=1.2))
                ax.text(i, 3.75, ["", "O", "B-PER", "", "O"][i] if i < 5 else "", ha="center", va="center", fontsize=8)
    f.tight_layout(h_pad=1.5); return f


@fig("fbert_squad")
def _():
    toks = ["The", "BERT", "paper", "was", "released", "by", "Google", "in", "October", "2018", "."]
    st = np.array([-2, -1, -2, -3, -2, -2, 0.5, -1, 3.2, 1.0, -3]); en = np.array([-3, -2, -1, -3, -2, -3, 0.0, -2, 1.0, 3.4, -1])
    ps, pe = softmax(st), softmax(en)
    best = max(((i, j) for i in range(len(toks)) for j in range(i, min(i + 6, len(toks)))), key=lambda ij: st[ij[0]] + en[ij[1]])
    f, ax = plt.subplots(figsize=(9.0, 3.2))
    x = np.arange(len(toks)); w = 0.38
    ax.bar(x - w / 2, ps, w, color=SKY, label="P(start)  ∝ exp(S·Tᵢ)"); ax.bar(x + w / 2, pe, w, color=CORAL, label="P(end)  ∝ exp(E·Tⱼ)")
    ax.axvspan(best[0] - 0.5, best[1] + 0.5, color=SOFT[SUN], zorder=0)
    ax.text(best[0] - 0.7, 0.9, f'answer: "{" ".join(toks[best[0]:best[1]+1])}"', ha="right", fontsize=10.5, color=NAVY, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(toks, fontsize=9.5); ax.set_ylim(0, 1.18)
    ax.legend(fontsize=9, loc="upper left")
    axes_clean(ax, None, "probability", "Q: When was BERT released?")
    f.tight_layout(); return f


@fig("fbert_features")
def _():
    names = ["embeddings\nonly", "weighted sum\nall 12 layers", "last hidden\nlayer", "second-to-\nlast layer", "weighted sum\nlast 4", "concat\nlast 4", "fine-tune\nall of BERT"]
    vals = [91.0, 95.5, 94.9, 95.6, 95.9, 96.1, 96.4]
    f, ax = plt.subplots(figsize=(8.8, 3.2))
    cols = [GREY] * 5 + [TEAL, CORAL]
    b = ax.bar(range(len(vals)), vals, color=cols)
    for i, v in enumerate(vals): ax.text(i, v + 0.12, f"{v}", ha="center", fontsize=10)
    ax.set_ylim(90, 97.3); ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=8.8)
    axes_clean(ax, None, "dev F1", "CoNLL-2003 NER with BERT-base (Table 7)")
    f.tight_layout(); return f


@fig("fbert_glue")
def _():
    tasks = ["MNLI-m", "QQP", "QNLI", "SST-2", "CoLA", "STS-B", "MRPC", "RTE", "Average"]
    gpt = [82.1, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0, 75.1]
    base = [84.6, 71.2, 90.5, 93.5, 52.1, 85.8, 88.9, 66.4, 79.6]
    large = [86.7, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3, 70.1, 82.1]
    f, ax = plt.subplots(figsize=(9.2, 3.4))
    x = np.arange(len(tasks)); w = 0.27
    ax.bar(x - w, gpt, w, color=GREY, label="OpenAI GPT"); ax.bar(x, base, w, color=SKY, label="BERT-base"); ax.bar(x + w, large, w, color=CORAL, label="BERT-large")
    for i in range(len(tasks)):
        ax.text(x[i] + w, large[i] + 1, f"{large[i]:g}", ha="center", fontsize=8, color=CORAL)
    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=9.5); ax.set_ylim(40, 118)
    ax.legend(fontsize=9, ncol=3, loc="upper left")
    axes_clean(ax, None, "test score", "GLUE test results (Table 1 of the paper)")
    f.tight_layout(); return f


@fig("fbert_ablation")
def _():
    tasks = ["MNLI-m", "QNLI", "MRPC", "SST-2", "SQuAD F1"]
    rows = [("BERT-base", [84.4, 88.4, 86.7, 92.7, 88.5], CORAL), ("no NSP", [83.9, 84.9, 86.5, 92.6, 87.9], SUN),
            ("left-to-right, no NSP", [82.1, 84.3, 77.5, 92.1, 77.8], GREY), ("LTR + BiLSTM", [82.1, 84.1, 75.7, 91.6, 84.9], PURPLE)]
    f, ax = plt.subplots(figsize=(9.0, 3.3))
    x = np.arange(len(tasks)); w = 0.2
    for k, (n, v, c) in enumerate(rows):
        ax.bar(x + (k - 1.5) * w, v, w, color=c, label=n)
    ax.set_xticks(x); ax.set_xticklabels(tasks); ax.set_ylim(70, 104)
    ax.legend(fontsize=9, ncol=4, loc="upper center")
    axes_clean(ax, None, "dev score", "What each ingredient is worth (Table 5)")
    f.tight_layout(); return f


@fig("fbert_size")
def _():
    cfg = ["3 / 768 / 12", "6 / 768 / 3", "6 / 768 / 12", "12 / 768 / 12\n(base)", "12 / 1024 / 16", "24 / 1024 / 16\n(large)"]
    ppl = [5.84, 5.24, 4.68, 3.99, 3.54, 3.23]; mnli = [77.9, 80.6, 81.9, 84.4, 85.7, 86.6]; mrpc = [79.8, 82.2, 84.8, 86.7, 86.9, 87.8]; sst = [88.4, 90.7, 91.3, 92.9, 93.3, 93.7]
    f, axs = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw=dict(width_ratios=[1, 1.5]))
    x = np.arange(len(cfg))
    axs[0].plot(x, ppl, "o-", color=PURPLE, lw=2); axs[0].set_xticks(x); axs[0].set_xticklabels([c.split("\n")[0] for c in cfg], rotation=35, fontsize=8)
    axes_clean(axs[0], "layers / hidden / heads", "masked-LM perplexity", "Pretraining fit (lower = better)")
    for v, c, n in [(mnli, SKY, "MNLI-m"), (mrpc, CORAL, "MRPC (3.6k examples)"), (sst, TEAL, "SST-2")]:
        axs[1].plot(x, v, "o-", color=c, lw=2, label=n)
    axs[1].set_xticks(x); axs[1].set_xticklabels([c.split("\n")[0] for c in cfg], rotation=35, fontsize=8); axs[1].set_ylim(76, 99)
    axs[1].annotate("base", (3, 84.4), (3, 80), fontsize=8.5, ha="center", arrowprops=dict(arrowstyle="->", color=GREY))
    axs[1].annotate("large", (5, 86.6), (5, 81), fontsize=8.5, ha="center", arrowprops=dict(arrowstyle="->", color=GREY))
    axs[1].legend(fontsize=8.5, loc="upper left", ncol=3)
    axes_clean(axs[1], None, "dev accuracy", "Downstream accuracy (Table 6)")
    f.tight_layout(); return f


@fig("fbert_family")
def _():
    f, ax = canvas(9.2, 3.8, (0, 18.4), (0, 7.6))
    ax.plot([0.6, 17.8], [3.8, 3.8], color=NAVY, lw=3)
    items = [(1.4, "2018", "BERT", "MLM + NSP", SKY, 1), (4.2, "2019", "RoBERTa", "more data,\nno NSP", CORAL, -1), (6.4, "2019", "ALBERT", "shared\nlayers", TEAL, 1),
             (8.6, "2019", "DistilBERT", "distilled,\nsmaller", SUN, -1), (11.0, "2020", "ELECTRA", "replaced-\ntoken check", PURPLE, 1),
             (13.4, "2020", "DeBERTa", "disentangled\nattention", GREEN, -1), (16.2, "2024", "ModernBERT", "8k context,\nRoPE", PINK, 1)]
    for x, yr, n, d, c, s in items:
        ax.add_patch(Circle((x, 3.8), 0.18, fc=c, ec=NAVY, zorder=3))
        y = 4.4 if s > 0 else 0.4
        ax.plot([x, x], [3.98 if s > 0 else 3.62, y if s > 0 else y + 2.75], color=c, lw=1.4)
        box(ax, x - 1.2, y, 2.4, 2.75, "", c, r=0.1)
        label(ax, x, y + 2.25, n, fs=10.5 if len(n) < 10 else 9.5, weight="bold", color=NAVY)
        label(ax, x, y + 1.6, yr, fs=9, color=GREY)
        label(ax, x, y + 0.75, d, fs=8.8)
    return f
