from figkit import *
from scipy.stats import norm


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


# ---------------------------------------------------------------- temperature
@fig("fllm_temperature")
def _():
    z = np.array([2.0, 1.0, 0.1, -1.0]); toks = ["cat", "dog", "car", "cup"]
    f, axs = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    for ax, (tau, c) in zip(axs, [(0.5, CORAL), (1.0, SKY), (2.0, PURPLE)]):
        p = softmax(z / tau)
        bars = ax.bar(toks, p, color=c, edgecolor=NAVY, lw=0.8)
        for b, v in zip(bars, p):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
        ax.set_ylim(0, 1.0)
        axes_clean(ax, None, "probability" if tau == 0.5 else None, f"τ = {tau}" + ("  (sharper)" if tau < 1 else "  (flatter)" if tau > 1 else "  (raw)"))
        ax.grid(axis="x", visible=False)
    f.tight_layout(); return f


# ---------------------------------------------------------------- CE gradient
@fig("fllm_ce_grad")
def _():
    toks = ["cat", "dog", "car", "cup"]; p = np.array([0.638, 0.235, 0.095, 0.032]); e = np.array([0, 1, 0, 0.0])
    f, axs = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, (vals, title, cols) in zip(axs, [(p, "predicted p", [SKY] * 4), (e, "one-hot target e_y (dog)", [GREEN if v else GREY for v in e]),
                                             (p - e, "gradient p − e_y (red ↓, green ↑)", [CORAL if v > 0 else GREEN for v in p - e])]):
        bars = ax.bar(toks, vals, color=cols, edgecolor=NAVY, lw=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.03), f"{v:+.3f}" if title.startswith("grad") else f"{v:.3f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9.5)
        ax.axhline(0, color=NAVY, lw=0.8); ax.set_ylim(-1.0, 1.3)
        axes_clean(ax, None, None, title); ax.grid(axis="x", visible=False)
    f.tight_layout(); return f


# ---------------------------------------------------------------- beam
@fig("fllm_beam")
def _():
    f, ax = canvas(9.6, 4.2, (0, 19.2), (0, 8.4))
    def node(x, y, t, s, keep, w=3.2):
        c = GREEN if keep else CORAL
        box(ax, x - w / 2, y - 0.55, w, 1.1, f"{t}   {s}", c, fs=11, ls="-" if keep else "--", weight="bold" if keep else "normal")
    box(ax, 0.3, 3.6, 1.8, 1.2, "start", NAVY, fs=10.5)
    node(5.2, 6.1, "A", "−0.511", True); node(5.2, 2.3, "B", "−0.916", True)
    arrow(ax, (2.1, 4.4), (3.6, 6.0), text="0.6", fs=9.5); arrow(ax, (2.1, 4.0), (3.6, 2.4), text="0.4", fs=9.5)
    for (y0, kids) in [(6.1, [("AA", "−1.715", False, 7.5, "0.3"), ("AB", "−0.868", True, 5.2, "0.7")]),
                       (2.3, [("BA", "−1.021", True, 3.1, "0.9"), ("BB", "−3.219", False, 0.9, "0.1")])]:
        for t, s, keep, y, pr in kids:
            node(12.0, y, t, s, keep)
            arrow(ax, (6.8, y0), (10.4, y), text=pr, fs=9.5, color=GREEN if keep else CORAL)
    hand(ax, 16.6, 5.2, "keep the top 2\nof all 4 candidates:\nAB and BA", fs=12, color=GREEN)
    hand(ax, 16.6, 1.6, "AA is pruned even\nthough A beat B", fs=12, color=CORAL)
    return f


# ---------------------------------------------------------------- sampling pipeline
@fig("fllm_sampling_pipeline")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.25; ranksep=0.35;
    z [label="logits z" fillcolor="#E8E3FF"];
    t [label="÷ temperature τ" fillcolor="#FFE3E3"];
    k [label="keep top k" fillcolor="#DCEEFB"];
    p [label="keep nucleus\\n(cumulative ≥ p)" fillcolor="#DCEEFB"];
    s [label="softmax +\\nrenormalise" fillcolor="#D7F5F2"];
    x [label="sample x_t" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    z->t->k->p->s->x; }'''


# ---------------------------------------------------------------- hallucination
@fig("fllm_hallucination")
def _():
    f, ax = canvas(10.4, 5.0, (0, 20.8), (0, 10.0))
    items = [("1  Plausibility ≠ truth", "cross-entropy rewards likely text,\nnot verified facts", "ground it:\nretrieval (RAG)", CORAL),
             ("2  Exposure bias", "trained on true prefixes, generates\nfrom its own (possibly wrong) ones", "verify,\nself-check, re-rank", PURPLE),
             ("3  Sampling noise", "15% mass on a wrong token gets\nsampled 15% of the time", "lower τ,\ntop-p for facts", SKY),
             ("4  Softmax commits", "no built-in 'abstain' option;\na flat distribution still emits a token", "train calibrated\n'I don't know'", SUN)]
    for k, (t, d, m, c) in enumerate(items):
        y = 7.4 - k * 2.3
        box(ax, 0.3, y, 6.0, 1.8, t, c, fs=11.5, weight="bold")
        box(ax, 6.6, y, 8.0, 1.8, d, c, fs=10.5, fc="#FBFCFE")
        arrow(ax, (14.6, y + 0.9), (15.2, y + 0.9), color=GREEN, lw=1.8)
        box(ax, 15.2, y, 5.3, 1.8, m, GREEN, fs=10.5)
    label(ax, 17.85, 9.65, "mitigation", fs=10.5, color=GREEN, weight="bold")
    label(ax, 10.6, 9.65, "why it happens", fs=10.5, color=GREY, weight="bold")
    return f


# ---------------------------------------------------------------- ICL as Bayesian inference
@fig("fllm_icl_bayes")
def _():
    tasks = ["translate", "sentiment", "capitals", "SQL", "summarise"]
    posts = [np.array([0.22, 0.2, 0.18, 0.2, 0.2]), np.array([0.12, 0.55, 0.1, 0.08, 0.15]), np.array([0.04, 0.86, 0.03, 0.02, 0.05])]
    titles = ["0 examples (zero-shot)", "1 example", "3 examples (few-shot)"]
    f, axs = plt.subplots(1, 3, figsize=(10.2, 3.1), sharey=True)
    for ax, p, t in zip(axs, posts, titles):
        cols = [CORAL if v == p.max() and p.max() > 0.3 else SKY for v in p]
        ax.barh(range(5), p, color=cols, edgecolor=NAVY, lw=0.8)
        ax.set_yticks(range(5)); ax.set_yticklabels(tasks); ax.invert_yaxis() if ax is axs[0] else None
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1])
        axes_clean(ax, "p(task | prompt)", None, t)
        ax.grid(axis="y", visible=False)
    f.tight_layout(); return f


# ---------------------------------------------------------------- PEFT memory
@fig("fpeft_memory")
def _():
    f, axs = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax = axs[0]
    parts = [("bf16 weights", 2, SKY), ("bf16 gradients", 2, TEAL), ("fp32 master", 4, PURPLE), ("Adam m", 4, CORAL), ("Adam v", 4, SUN)]
    bottom = 0
    for n, v, c in parts:
        ax.bar([0], [v], bottom=bottom, color=c, edgecolor=NAVY, lw=0.8, width=0.6)
        ax.text(0.42, bottom + v / 2, f"{n}: {v} B", va="center", fontsize=10)
        bottom += v
    ax.set_xlim(-0.5, 2.0); ax.set_ylim(0, 17.5); ax.set_xticks([])
    axes_clean(ax, None, "bytes per parameter", "Full fine-tuning: 16 bytes / param")
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    names = ["full FT\n16N", "LoRA\n2N + 16n", "QLoRA\n≈0.55N + 16n"]
    frozen = [0, 130, 35.75]; train = [1040, 8, 8]
    ax.bar(names, frozen, color=GREY, edgecolor=NAVY, lw=0.8, label="frozen base weights")
    ax.bar(names, train, bottom=frozen, color=CORAL, edgecolor=NAVY, lw=0.8, label="trainable: weights, grads, Adam")
    for i, tot in enumerate([1040, 138, 43.75]):
        ax.text(i, tot * 1.12, f"{tot:,.0f} GB", ha="center", fontsize=10.5, weight="bold")
    ax.axhline(48, color=GREEN, ls="--", lw=1.4, label="one 48 GB GPU")
    ax.set_yscale("log"); ax.set_ylim(5, 6000)
    axes_clean(ax, None, "GB, log scale (65B model)", "Training memory, 65B model")
    ax.legend(loc="upper right", fontsize=9.5); ax.grid(axis="x", visible=False)
    f.tight_layout(); return f


# ---------------------------------------------------------------- low rank
@fig("fpeft_lowrank")
def _():
    f, ax = canvas(10.4, 3.9, (0, 20.8), (0, 7.8))
    box(ax, 0.4, 0.6, 6.4, 6.4, "ΔW\nd × k\n\n4096 × 4096\n= 16.8 M numbers", GREY, fs=11.5)
    label(ax, 7.7, 3.8, "=", fs=26, weight="bold", color=NAVY)
    box(ax, 8.8, 0.6, 1.3, 6.4, "B\n\nd × r", CORAL, fs=11.5, weight="bold")
    label(ax, 10.75, 3.8, "×", fs=22, weight="bold", color=NAVY)
    box(ax, 11.4, 5.7, 6.4, 1.3, "A     r × k", SKY, fs=11.5, weight="bold")
    hand(ax, 14.6, 3.6, "r = 8:\n8 × (4096 + 4096)\n= 65,536 numbers\n(256× fewer)", fs=13, color=PURPLE)
    return f


# ---------------------------------------------------------------- absmax
@fig("fpeft_absmax")
def _():
    X = np.array([0.9, -0.3, 0.05, -0.8, 0.2]); c = 7 / 0.9
    Q = np.round(c * X) / c
    f, ax = plt.subplots(figsize=(9.6, 2.9))
    levels = np.arange(-7, 8) / c
    for l in levels:
        ax.axvline(l, color="#C9D3E3", lw=1, zorder=0)
    ax.scatter(X, np.full(5, 0.6), s=80, color=SKY, edgecolor=NAVY, zorder=3, label="original")
    ax.scatter(Q, np.full(5, 0.0), s=80, color=CORAL, edgecolor=NAVY, zorder=3, marker="s", label="after 4-bit absmax")
    for x, q in zip(X, Q):
        ax.annotate("", (q, 0.08), (x, 0.52), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.1))
        ax.text(x, 0.78, f"{x:g}", ha="center", fontsize=9.5, color=SKY)
        ax.text(q, -0.25, f"{q:.3f}", ha="center", fontsize=9.5, color=CORAL)
    ax.text(0.05, 1.05, "0.05 → 0.000: small values collapse", ha="center", fontsize=10, color=CORAL)
    ax.set_ylim(-0.45, 1.25); ax.set_yticks([]); ax.set_xlim(-1.0, 1.0)
    axes_clean(ax, "value  (grey lines: the 15 symmetric levels, step 1/c = 0.129)", None, None)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9.5)
    ax.grid(False)
    return f


# ---------------------------------------------------------------- NF4
@fig("fpeft_nf4")
def _():
    f, ax = plt.subplots(figsize=(9.2, 3.4))
    x = np.linspace(-3.2, 3.2, 400); ax.plot(x, norm.pdf(x), color=NAVY, lw=2.4)
    ax.fill_between(x, norm.pdf(x), color=SOFT[NAVY], alpha=0.6)
    # NF4-style: quantiles (normalised to [-1,1] then scaled back for display on N(0,1))
    off = 0.9677
    pos = norm.ppf(np.linspace(off, 0.5, 9))[:-1]; neg = -norm.ppf(np.linspace(off, 0.5, 8))[:-1]
    nf = np.sort(np.concatenate([neg, [0], pos]))
    nf = nf / np.abs(nf).max() * 2.6
    uni = np.linspace(-2.6, 2.6, 16)
    for v in nf:
        ax.plot([v, v], [0.0, 0.43], color=CORAL, lw=1.8)
    for v in uni:
        ax.plot([v, v], [-0.13, -0.03], color=SKY, lw=1.8)
    ax.text(2.8, 0.36, "NF4 levels\n(equal mass\nper bin)", color=CORAL, fontsize=10, ha="left", va="center")
    ax.text(2.8, -0.08, "uniform\n4-bit levels", color=SKY, fontsize=10, ha="left", va="center")
    ax.set_ylim(-0.17, 0.46); ax.set_yticks([]); ax.set_xlim(-3.3, 4.3)
    axes_clean(ax, "weight value (standardised)", None, "Where 16 levels go")
    ax.grid(False)
    return f


# ---------------------------------------------------------------- blockwise
@fig("fpeft_blockwise")
def _():
    rng = np.random.default_rng(4)
    w = rng.normal(0, 0.1, 128); w[90] = 2.4
    def q(x):
        c = 7 / np.abs(x).max(); return np.round(c * x) / c
    glob = q(w); blk = np.concatenate([q(w[:64]), q(w[64:])])
    f, axs = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, wq, t in [(axs[0], glob, "one scale for the whole tensor"), (axs[1], blk, "one scale per block of 64")]:
        ax.scatter(range(128), w, s=10, color=GREY, label="original", zorder=2)
        ax.scatter(range(128), wq, s=12, color=CORAL, label="quantised", zorder=3, marker="s")
        if t.startswith("one scale per"):
            ax.axvspan(-1, 63.5, color=SOFT[GREEN], alpha=0.6, zorder=0, lw=0); ax.axvspan(63.5, 128, color=SOFT[SUN], alpha=0.6, zorder=0, lw=0)
            ax.text(31, 0.75, "block 1: fine", ha="center", fontsize=10, color=GREEN)
            ax.text(96, 0.75, "block 2: hurt by outlier", ha="center", fontsize=10, color="#B7791F")
        else:
            ax.text(64, 0.75, "almost every value snaps to 0", ha="center", fontsize=10, color=CORAL)
        ax.set_ylim(-0.5, 2.6)
        axes_clean(ax, "weight index", "value" if t.startswith("one scale for") else None, t)
        ax.legend(loc="upper left", fontsize=9.5)
    f.tight_layout(); return f
