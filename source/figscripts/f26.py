from figkit import *


def chips(ax, y, toks, x0=0.3, fs=10, h=0.75, gap=0.08, title=None, cw=0.17):
    x = x0; cols = [SKY, CORAL, TEAL, PURPLE, SUN, GREEN]
    if title: label(ax, x0, y + h + 0.32, title, fs=10, ha="left", weight="bold", color=NAVY)
    for i, t in enumerate(toks):
        w = max(0.45, cw * len(t) + 0.3); c = cols[i % len(cols)]
        box(ax, x, y, w, h, t, c, fs=fs, r=0.08); x += w + gap
    return x


@fig("f26_tokenizers")
def _():
    f, ax = canvas(9.2, 4.4, (0, 18.4), (0, 8.8))
    rows = [("word-level", ["The", "unbelievable", "chatbots", "answered", "[UNK]"]),
            ("subword (BPE, GPT-style)", ["The", "␣un", "believ", "able", "␣chat", "bots", "␣answered", "␣:)"]),
            ("subword (WordPiece, BERT)", ["[CLS]", "the", "un", "##bel", "##ie", "##vable", "chat", "##bots", "answered", "[UNK]", "[SEP]"]),
            ("character-level", list("The unbeliev") + ["…"])]
    for i, (n, t) in enumerate(rows):
        chips(ax, 7.0 - i * 2.0, t, title=n, fs=9.5, cw=0.22)
    hand(ax, 9.2, 0.25, "input: \"The unbelievable chatbots answered :)\"", fs=12, color=GREY)
    return f


@fig("f26_bpe")
def _():
    f, ax = canvas(9, 3.8, (0, 18), (0, 7.6))
    steps = [("start: characters", ["l", "o", "w", "e", "r", "␣", "l", "o", "w", "e", "s", "t"]),
             ("merge most frequent pair (l, o) → lo", ["lo", "w", "e", "r", "␣", "lo", "w", "e", "s", "t"]),
             ("merge (lo, w) → low", ["low", "e", "r", "␣", "low", "e", "s", "t"]),
             ("merge (e, r) → er …", ["low", "er", "␣", "low", "e", "s", "t"])]
    for i, (n, t) in enumerate(steps):
        chips(ax, 6.0 - i * 1.85, t, title=n, fs=10, cw=0.21)
    hand(ax, 14.5, 3.0, "repeat until the\nvocabulary reaches\nits target size\n(e.g. 50,000)", fs=12.5, color=NAVY)
    return f


@fig("f26_vocab_tradeoff")
def _():
    v = np.array([256, 1000, 5000, 30000, 50000, 100000, 250000])
    seq = 1000 * (1 + 3.2 / np.log10(v) ** 1.6); emb = v * 4096 / 1e6
    f, ax = plt.subplots(figsize=(6.2, 3.0)); ax2 = ax.twinx()
    ax.semilogx(v, seq, "-o", color=CORAL, label="tokens needed for a text"); ax2.semilogx(v, emb, "-s", color=PURPLE, label="embedding params (M, d=4096)")
    ax.set_ylabel("sequence length", color=CORAL); ax2.set_ylabel("embedding parameters (M)", color=PURPLE); ax2.grid(False)
    ax.set_xlabel("vocabulary size"); ax.set_title("Vocabulary size trade-off")
    return f


@fig("f26_lang_tokens")
def _():
    f, ax = plt.subplots(figsize=(6.2, 2.9))
    langs = ["English", "Spanish", "German", "Hindi", "Telugu", "Code (Python)"]
    old = [1.3, 1.6, 1.8, 5.5, 8.0, 2.6]; new = [1.25, 1.4, 1.5, 2.6, 3.8, 1.5]
    x = np.arange(6); ax.bar(x - 0.2, old, 0.4, color=GREY, ec=NAVY, label="older English-centric tokenizer"); ax.bar(x + 0.2, new, 0.4, color=TEAL, ec=NAVY, label="newer multilingual tokenizer")
    ax.set_xticks(x); ax.set_xticklabels(langs, fontsize=9); ax.legend(fontsize=8.5)
    axes_clean(ax, ylabel="tokens per word (approx.)", title="Tokenizers treat languages unequally (illustrative)")
    return f


@fig("f26_embedding_matrix")
def _():
    f, ax = canvas(8.4, 3.2, (0, 16.8), (0, 6.4))
    words = ["<pad>", "the", "cat", "sat", "…", "zebra"]
    rng = np.random.default_rng(1); M = np.round(rng.normal(0, 0.5, (6, 6)), 1)
    for i, w in enumerate(words): label(ax, 1.6, 5.3 - i * 0.8, f"{i if w != '…' else '⋮'}  {w}", fs=10, ha="right")
    grid(ax, M, 1.9, 0.9, cell=0.8, fs=8.5, hi={(2, j) for j in range(6)}, hicolor=CORAL)
    label(ax, 4.3, 0.4, "embedding matrix (vocab × d)", fs=10, weight="bold")
    box(ax, 8.2, 2.9, 2.6, 0.9, "token id 2", SKY, fs=10.5); arrow(ax, (8.2, 3.35), (6.9, 3.75), color=CORAL, lw=2)
    grid(ax, M[2:3], 11.4, 3.0, cell=0.8, fs=8.5, color=CORAL); label(ax, 13.8, 2.5, "vector for 'cat'", fs=10, weight="bold")
    hand(ax, 13.8, 5.3, "a lookup = one-hot × matrix;\nrows are learned in training", fs=12, color=NAVY)
    return f


@fig("f26_skipgram")
def _():
    f, ax = canvas(8.8, 3.2, (0, 17.6), (0, 6.4))
    ws = ["Thou", "shalt", "not", "make", "a", "machine", "in", "the", "likeness"]
    for i, w in enumerate(ws):
        c = PURPLE if i == 4 else (TEAL if 2 <= i <= 6 else GREY)
        box(ax, 0.3 + i * 1.9, 4.4, 1.7, 0.85, w, c, fs=10, fc=SOFT.get(c) if c != GREY else "white")
    hand(ax, 8.9, 5.9, "window of ±2 around the centre word 'a'", fs=12, color=TEAL)
    pairs = [("a", "not", 1), ("a", "make", 1), ("a", "machine", 1), ("a", "in", 1), ("a", "zebra", 0), ("a", "galaxy", 0)]
    for i, (a, b, l) in enumerate(pairs):
        x = 0.4 + i * 2.85
        box(ax, x, 1.4, 2.6, 1.6, f"({a}, {b})\nlabel {l}", TEAL if l else CORAL, fs=10)
    hand(ax, 5.0, 0.6, "positive pairs from the window", fs=11.5, color=TEAL); hand(ax, 14.6, 0.6, "negative samples (random words)", fs=11.5, color=CORAL)
    return f


@fig("f26_analogy")
def _():
    f, ax = plt.subplots(figsize=(5.8, 4.0))
    P = {"man": (1, 1), "woman": (1.4, 3.0), "king": (4, 1.5), "queen": (4.4, 3.5), "Paris": (7.0, 0.8), "France": (8.3, 2.6), "Rome": (6.5, 3.4), "Italy": (7.8, 5.2)}
    for k, (x, y) in P.items(): ax.scatter(x, y, s=60, color=PURPLE, ec=NAVY, zorder=3); ax.text(x + 0.15, y - 0.32, k, fontsize=10.5)
    for a, b, c in [("man", "woman", CORAL), ("king", "queen", CORAL), ("Paris", "France", TEAL), ("Rome", "Italy", TEAL)]:
        ax.annotate("", P[b], P[a], arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
    ax.text(0.2, 5.4, "king − man + woman ≈ queen\nParis − France + Italy ≈ Rome", fontsize=10.5, color=NAVY)
    ax.set_xlim(0, 9.5); ax.set_ylim(0, 6.2); axes_clean(ax, title="Directions in embedding space carry meaning", ticks=False)
    return f


@fig("f26_static_vs_context")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.3))
    rng = np.random.default_rng(2)
    axs[0].scatter([0], [0], s=150, color=GREY, ec=NAVY); axs[0].text(0, -0.2, "'bank'\n(one vector for all meanings)", fontsize=10, ha="center", va="top")
    for w, p in [("river", (-1.5, 1.2)), ("money", (1.5, 1.1)), ("loan", (1.8, 0.4)), ("shore", (-1.7, 0.5))]:
        axs[0].scatter(*p, s=50, color=SKY); axs[0].text(p[0] + 0.1, p[1] + 0.1, w, fontsize=9.5)
    axs[0].set_xlim(-2.5, 2.8); axs[0].set_ylim(-1, 2); axes_clean(axs[0], title="Static (word2vec, GloVe)", ticks=False)
    A = rng.normal([-1.4, 1.0], 0.15, (6, 2)); B = rng.normal([1.5, 0.8], 0.15, (6, 2))
    axs[1].scatter(*A.T, s=50, color=TEAL, ec=NAVY, label="'bank' in 'sat on the river bank'"); axs[1].scatter(*B.T, s=50, color=CORAL, ec=NAVY, label="'bank' in 'bank approved the loan'")
    axs[1].legend(fontsize=8.5, loc="lower center"); axs[1].set_xlim(-2.5, 2.8); axs[1].set_ylim(-1, 2); axes_clean(axs[1], title="Contextual (BERT, LLMs)", ticks=False)
    f.tight_layout(); return f


@fig("f26_pooling")
def _():
    f, ax = canvas(8.6, 3.0, (0, 17.2), (0, 6))
    toks = ["[CLS]", "I", "love", "this", "phone", "[SEP]"]
    for i, t in enumerate(toks):
        x = 0.5 + i * 2.0; box(ax, x, 0.4, 1.7, 0.8, t, SKY, fs=10); box(ax, x, 2.2, 1.7, 0.9, "vector", PURPLE, fs=9.5); arrow(ax, (x + 0.85, 1.2), (x + 0.85, 2.2))
        arrow(ax, (x + 0.85, 3.1), (13.6, 4.4), color=GREY, lw=0.8)
    box(ax, 13.6, 3.6, 3.4, 1.7, "mean pooling\n→ one sentence\nvector", CORAL, fs=10.5)
    hand(ax, 6.0, 5.4, "transformer produces one contextual vector per token", fs=12, color=NAVY)
    return f


@fig("f26_cosine_heatmap")
def _():
    sents = ["The cat sits on the mat", "A kitten rests on a rug", "Stock prices fell sharply", "Markets dropped today", "I love pizza"]
    S = np.array([[1, .82, .05, .07, .12], [.82, 1, .04, .06, .15], [.05, .04, 1, .78, .03], [.07, .06, .78, 1, .05], [.12, .15, .03, .05, 1]])
    f, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.imshow(S, cmap="Purples", vmin=0, vmax=1); ax.grid(False)
    for i in range(5):
        for j in range(5): ax.text(j, i, f"{S[i,j]:.2f}", ha="center", va="center", fontsize=9.5, color="white" if S[i, j] > 0.6 else INK)
    ax.set_xticks(range(5)); ax.set_xticklabels([s[:16] + "…" for s in sents], rotation=35, ha="right", fontsize=8.5); ax.set_yticks(range(5)); ax.set_yticklabels(sents, fontsize=8.5)
    ax.set_title("Cosine similarity of sentence embeddings (illustrative)", fontsize=10.5)
    return f


@fig("f26_songs")
def _():
    f, ax = canvas(8.6, 3.0, (0, 17.2), (0, 6))
    pls = [["Song A", "Song B", "Song C", "Song D"], ["Song B", "Song E", "Song C"], ["Song F", "Song G", "Song H"]]
    for i, p in enumerate(pls):
        label(ax, 0.3, 5.0 - i * 1.25, f"playlist {i+1}:", fs=10, ha="left", weight="bold"); chips(ax, 4.6 - i * 1.25, p, x0=2.6, fs=9.5, h=0.7, cw=0.22)
    arrow(ax, (9.5, 3.4), (11.6, 3.4), lw=2, text="word2vec", fs=10, toff=(-0.15, 0.5))
    box(ax, 11.7, 1.9, 5.4, 3.0, "songs that appear in the\nsame playlists get similar\nvectors → recommend\nnearest neighbours", TEAL, fs=10)
    hand(ax, 6.0, 0.4, "treat each playlist as a 'sentence' and each song as a 'word'", fs=12, color=NAVY)
    return f
