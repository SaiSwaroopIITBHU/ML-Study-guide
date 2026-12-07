from figkit import *


def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis, keepdims=True)); return e / e.sum(axis, keepdims=True)


@fig("f25_bahdanau")
def _():
    f, ax = canvas(8.8, 3.8, (0, 17.6), (0, 7.6))
    src = ["I", "drink", "milk"]; w = [0.08, 0.80, 0.12]
    for i, (s, a) in enumerate(zip(src, w)):
        x = 1.5 + i * 2.6; box(ax, x - 0.75, 1.6, 1.5, 0.9, f"h{i+1}", SKY, fs=10.5); label(ax, x, 0.9, s, fs=11)
        if i < 2: arrow(ax, (x + 0.75, 2.05), (x + 1.85, 2.05), color=SKY)
        ax.plot([x, 9.6], [2.5, 4.7], color=CORAL, lw=0.8 + 6 * a, alpha=0.75)
        label(ax, x + (9.6 - x) * 0.3 - 0.35, 2.5 + 2.2 * 0.3 + 0.1, f"α={a}", fs=9.5, color=CORAL, ha="right")
    ax.add_patch(Circle((9.6, 4.9), 0.42, fc=SOFT[SUN], ec=SUN, lw=2)); label(ax, 9.6, 4.9, "Σ", fs=13)
    label(ax, 9.6, 5.75, "context for this step", fs=9.5, color=NAVY)
    box(ax, 11.4, 4.4, 1.6, 1.0, "dec", CORAL, fs=10.5); arrow(ax, (10.02, 4.9), (11.4, 4.9))
    arrow(ax, (12.2, 5.4), (12.2, 6.5)); label(ax, 12.2, 6.85, "bois", fs=11, weight="bold")
    box(ax, 13.8, 4.4, 1.6, 1.0, "dec", CORAL, fs=10.5, alpha=0.5); arrow(ax, (13.0, 4.9), (13.8, 4.9), color=CORAL)
    hand(ax, 14.8, 2.4, "at each output step the\ndecoder re-weights ALL\nencoder states", fs=12, color=NAVY)
    return f


@fig("f25_alignment")
def _():
    src = ["The", "agreement", "on", "the", "European", "Economic", "Area", "was", "signed"]
    tgt = ["L'", "accord", "sur", "la", "zone", "économique", "européenne", "a", "été", "signé"]
    A = np.full((len(tgt), len(src)), 0.02)
    for t, s in [(0, 0), (1, 1), (2, 2), (3, 3), (4, 6), (5, 5), (6, 4), (7, 7), (8, 7), (9, 8)]: A[t, s] = 0.85
    A[8, 8] = 0.2; A = A / A.sum(1, keepdims=True)
    f, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(A, cmap="Greys"); ax.set_xticks(range(len(src))); ax.set_xticklabels(src, rotation=50, ha="right", fontsize=9)
    ax.set_yticks(range(len(tgt))); ax.set_yticklabels(tgt, fontsize=9); ax.grid(False)
    ax.set_title("Attention weights learned for translation\n(note the reversed 'European Economic Area')", fontsize=11)
    return f


@fig("f25_self_attn_it")
def _():
    words = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "tired"]
    w = np.array([0.03, 0.55, 0.02, 0.04, 0.02, 0.12, 0.03, 0.12, 0.03, 0.04])
    f, ax = canvas(9, 2.8, (0, 18), (0, 5.6))
    xs = np.linspace(0.9, 17.1, 10)
    for x, t in zip(xs, words):
        box(ax, x - 0.78, 0.6, 1.56, 0.8, t, SKY, fs=9.5); box(ax, x - 0.78, 4.2, 1.56, 0.8, t, PURPLE if t == "it" else GREY, fc=SOFT[PURPLE] if t == "it" else "white", fs=9.5)
    for x, a in zip(xs, w):
        ax.plot([xs[7], x], [4.2, 1.4], color=CORAL, lw=0.4 + 9 * a, alpha=0.35 + a)
    hand(ax, 9, 2.9, "", fs=1)
    hand(ax, 3.0, 2.9, "'it' attends mostly to 'animal'", fs=12.5, color=CORAL)
    return f


@fig("f25_qkv")
def _():
    f, ax = canvas(8.6, 3.4, (0, 17.2), (0, 6.8))
    box(ax, 0.3, 2.8, 2.6, 1.2, "embedding xᵢ\n(+ position)", SKY, fs=10)
    for i, (n, c, d) in enumerate([("query  qᵢ = xᵢ W_Q\n'what am I looking for?'", CORAL, 5.2), ("key  kᵢ = xᵢ W_K\n'what do I contain?'", TEAL, 2.85), ("value  vᵢ = xᵢ W_V\n'what will I pass on?'", PURPLE, 0.5)]):
        box(ax, 5.0, d, 6.0, 1.3, n, c, fs=10); arrow(ax, (2.9, 3.4), (5.0, d + 0.65), lw=1.3)
    hand(ax, 14.3, 5.3, "score(i, j) = qᵢ · kⱼ\nhow relevant is j to i?", fs=12.5, color=NAVY)
    hand(ax, 14.3, 2.6, "output i = Σⱼ softmax(score)·vⱼ\nmix of the values", fs=12.5, color=PURPLE)
    hand(ax, 14.3, 0.8, "like a soft dictionary lookup", fs=12, color=GREY)
    return f


@fig("f25_attn_numeric")
def _():
    rng = np.random.default_rng(3)
    words = ["I", "love", "ML"]
    Q = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
    K = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]])
    S = Q @ K.T / 2; A = softmax(S)
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, M, t, cm, fmt in [(axs[0], S, "scores  QKᵀ / √d  (d = 4)", "Purples", "{:.1f}"), (axs[1], A, "weights = softmax(row by row)", "Oranges", "{:.2f}")]:
        ax.imshow(M, cmap=cm); ax.set_xticks(range(3)); ax.set_xticklabels(words); ax.set_yticks(range(3)); ax.set_yticklabels(words); ax.grid(False)
        for i in range(3):
            for j in range(3): ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=11)
        ax.set_xlabel("key (attended to)"); ax.set_ylabel("query (attending)"); ax.set_title(t, fontsize=10.5)
    f.tight_layout(); return f


@fig("f25_scaling")
def _():
    rng = np.random.default_rng(0); d = 512
    q = rng.normal(size=d); K = rng.normal(size=(8, d)); s = K @ q
    f, axs = plt.subplots(1, 2, figsize=(7.8, 2.7), sharey=True)
    for ax, v, t in [(axs[0], s, "softmax(q·k): one weight ≈ 1"), (axs[1], s / np.sqrt(d), "softmax(q·k / √d): spread out")]:
        ax.bar(range(8), softmax(v), color=CORAL if ax is axs[0] else TEAL, ec=NAVY); axes_clean(ax, "key", "attention weight" if ax is axs[0] else None, t)
    f.tight_layout(); return f


@fig("f25_mask")
def _():
    words = ["The", "cat", "sat", "on", "the", "mat"]; n = 6
    M = np.tril(np.ones((n, n)))
    f, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(M, cmap=matplotlib.colors.ListedColormap(["#F3F4F7", SOFT[TEAL]]))
    for i in range(n):
        for j in range(n): ax.text(j, i, "✓" if M[i, j] else "−∞", ha="center", va="center", fontsize=9.5, color=TEAL if M[i, j] else CORAL)
    ax.set_xticks(range(n)); ax.set_xticklabels(words); ax.set_yticks(range(n)); ax.set_yticklabels(words); ax.grid(False)
    ax.set_title("Causal mask: no peeking at future tokens", fontsize=11)
    return f


@fig("f25_multihead")
def _():
    return '''digraph G { rankdir=BT; nodesep=0.15; ranksep=0.35;
    x [label="input sequence (n × d_model)" fillcolor="#FFF8E7"];
    h1 [label="head 1\\nQ₁K₁V₁\\n(e.g. syntax)" fillcolor="#DCEEFB"]; h2 [label="head 2\\nQ₂K₂V₂\\n(e.g. coreference)" fillcolor="#FFE3E3"];
    h3 [label="head 3\\n…" fillcolor="#D7F5F2"]; hh [label="head h\\n(d_model / h dims each)" fillcolor="#E8E3FF"];
    c [label="concatenate" fillcolor="#FFF1CC"]; o [label="linear W_O" fillcolor="#FFF1CC"]; y [label="output (n × d_model)" fillcolor="#FFF8E7"];
    x->{h1 h2 h3 hh}; {h1 h2 h3 hh}->c->o->y; }'''


@fig("f25_posenc")
def _():
    n, d = 64, 128; pos = np.arange(n)[:, None]; i = np.arange(d // 2)[None]
    ang = pos / 10000 ** (2 * i / d); P = np.zeros((n, d)); P[:, 0::2] = np.sin(ang); P[:, 1::2] = np.cos(ang)
    f, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    axs[0].imshow(P, cmap="RdBu", aspect="auto"); axs[0].grid(False); axes_clean(axs[0], "embedding dimension", "position", "Sinusoidal positional encodings")
    for k, c in zip([0, 10, 40], [CORAL, PURPLE, TEAL]): axs[1].plot(P[:, 2 * k], color=c, label=f"dim {2*k}")
    axs[1].set_ylim(-1.2, 2.1); axs[1].legend(fontsize=8.5, loc="upper center", ncol=3); axes_clean(axs[1], "position", "value", "Each dimension: a different frequency")
    f.tight_layout(); return f


@fig("f25_transformer")
def _():
    return '''digraph G { rankdir=BT; nodesep=0.35; ranksep=0.22; newrank=true;
    node [fontsize=12 margin="0.14,0.05"];
    subgraph cluster_e { label="Encoder  (× N)" fontname="Fredoka" fontsize=14 style="rounded,dashed" color="#4EA8DE";
      ei [label="input embeddings\\n+ positional encoding" fillcolor="#FFF8E7"]; e1 [label="multi-head\\nself-attention" fillcolor="#DCEEFB"]; e2 [label="add & norm" fillcolor="#F1F4F9"];
      e3 [label="feed-forward\\n(position-wise MLP)" fillcolor="#D7F5F2"]; e4 [label="add & norm" fillcolor="#F1F4F9"]; ei->e1->e2->e3->e4; }
    subgraph cluster_d { label="Decoder  (× N)" fontname="Fredoka" fontsize=14 style="rounded,dashed" color="#FF6B6B";
      di [label="output embeddings (shifted right)\\n+ positional encoding" fillcolor="#FFF8E7"]; d1 [label="MASKED multi-head\\nself-attention" fillcolor="#FFE3E3"]; d2 [label="add & norm" fillcolor="#F1F4F9"];
      d3 [label="multi-head CROSS-attention\\n(queries: decoder, keys/values: encoder)" fillcolor="#E8E3FF"]; d4 [label="add & norm" fillcolor="#F1F4F9"];
      d5 [label="feed-forward" fillcolor="#D7F5F2"]; d6 [label="add & norm" fillcolor="#F1F4F9"]; di->d1->d2->d3->d4->d5->d6; }
    l [label="linear + softmax\\n→ next-token probabilities" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    e4->d3 [label=" K, V" color="#7B61FF" fontcolor="#7B61FF" penwidth=2]; d6->l; }'''


@fig("f25_block")
def _():
    f, ax = canvas(7.6, 4.0, (0, 15.2), (0, 8))
    box(ax, 4.0, 0.3, 5.0, 0.9, "x (n tokens × d)", SKY, fs=10.5)
    box(ax, 4.0, 1.9, 5.0, 0.9, "LayerNorm", GREY, fs=10); box(ax, 4.0, 3.1, 5.0, 1.0, "multi-head self-attention", PURPLE, fs=10.5)
    ax.add_patch(Circle((6.5, 4.75), 0.3, fc="white", ec=NAVY)); label(ax, 6.5, 4.75, "+", fs=13)
    box(ax, 4.0, 5.4, 5.0, 0.8, "LayerNorm", GREY, fs=10); box(ax, 4.0, 6.4, 5.0, 0.9, "MLP: d → 4d → d (GELU)", TEAL, fs=10.5)
    ax.add_patch(Circle((6.5, 7.75), 0.3, fc="white", ec=NAVY)); label(ax, 6.5, 7.75, "+", fs=13)
    for a, b in [((6.5, 1.2), (6.5, 1.9)), ((6.5, 2.8), (6.5, 3.1)), ((6.5, 4.1), (6.5, 4.45)), ((6.5, 5.05), (6.5, 5.4)), ((6.5, 6.2), (6.5, 6.4)), ((6.5, 7.3), (6.5, 7.45))]: arrow(ax, a, b, lw=1.3)
    ax.annotate("", (6.2, 4.75), (3.6, 1.6), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2, connectionstyle="angle,angleA=90,angleB=0,rad=0")); ax.plot([6.5, 3.6], [1.5, 1.5], color=CORAL, lw=2)
    ax.annotate("", (6.2, 7.75), (3.6, 5.05), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2, connectionstyle="angle,angleA=90,angleB=0,rad=0")); ax.plot([6.5, 3.6], [5.0, 5.0], color=CORAL, lw=2)
    hand(ax, 12.0, 6.6, "MLP: each token\nthinks on its own\n(stores 'facts')", fs=12, color=TEAL)
    hand(ax, 12.0, 3.6, "attention: tokens\nshare information", fs=12, color=PURPLE)
    hand(ax, 1.6, 7.0, "residual\nstream", fs=13, color=CORAL)
    return f


@fig("f25_mole")
def _():
    f, ax = plt.subplots(figsize=(6.0, 4.0))
    base = np.array([0.0, 0.0]); dirs = {"animal": np.array([-2.2, 1.6]), "chemistry": np.array([2.4, 1.2]), "skin": np.array([0.2, -2.2])}
    ax.scatter(*base, s=80, color=GREY, ec=NAVY, zorder=3); ax.text(0.15, 0.15, "'mole'\n(context-free)", fontsize=10)
    for (k, v), c, ctx in zip(dirs.items(), [GREEN, PURPLE, CORAL], ["American shrew mole", "one mole of CO₂", "take a biopsy of the mole"]):
        ax.annotate("", base + v, base, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2)); ax.text(*(base + v * 1.05), f"'{ctx}'", color=c, fontsize=9.5, ha="center")
    ax.set_xlim(-3.6, 3.8); ax.set_ylim(-3, 2.6); ax.set_aspect("equal"); axes_clean(ax, title="Attention moves an embedding according to context", ticks=False)
    return f


@fig("f25_complexity")
def _():
    n = np.array([128, 512, 1024, 2048, 4096, 8192, 32768])
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.loglog(n, n ** 2, "-o", color=CORAL, label="attention: O(n²) pairs"); ax.loglog(n, n * 64, "-o", color=SKY, label="RNN: O(n) steps (but sequential)")
    ax.legend(); axes_clean(ax, "sequence length n", "operations (relative)", "Attention cost grows quadratically")
    return f


@fig("f25_families")
def _():
    f, ax = canvas(8.6, 3.0, (0, 17.2), (0, 6))
    for i, (t, d, ex, c) in enumerate([("Encoder-only", "bidirectional attention\nmasked-word pretraining", "BERT, RoBERTa,\nDeBERTa", SKY), ("Decoder-only", "causal attention\nnext-token pretraining", "GPT family, Llama,\nMistral, Claude…", CORAL), ("Encoder–decoder", "encoder + cross-attending\ndecoder", "original Transformer,\nT5, BART, Whisper", PURPLE)]):
        x = 0.3 + i * 5.7; box(ax, x, 4.1, 5.2, 1.3, t, c, fs=12, weight="bold"); box(ax, x, 2.2, 5.2, 1.6, d, c, fc="white", fs=10); box(ax, x, 0.3, 5.2, 1.6, ex, c, fc="white", fs=10, ls="--")
    return f
