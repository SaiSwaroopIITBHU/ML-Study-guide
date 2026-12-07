from figkit import *


@fig("f27_pipeline")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.35; ranksep=0.45;
    node [fontsize=14];
    { rank=same; p; t; e; s; } { rank=same; d; o; h; }
    p [label="prompt text\\n'The capital of\\nFrance is'" fillcolor="#FFF8E7"]; t [label="tokenizer\\n→ token IDs" fillcolor="#DCEEFB"];
    e [label="token embeddings\\n(+ positions)" fillcolor="#DCEEFB"]; s [label="stack of N\\ntransformer blocks" fillcolor="#E8E3FF" style="rounded,filled,bold"];
    h [label="LM head\\n(unembedding)" fillcolor="#FFE3E3"]; o [label="probabilities over\\nthe whole vocabulary" fillcolor="#FFF1CC"]; d [label="decoding\\nstrategy picks\\n' Paris'" fillcolor="#D7F5F2"];
    p->t->e->s; s->h; o->h [dir=back]; d->o [dir=back]; d->p [label=" append & repeat" style=dashed]; }'''


@fig("f27_probs")
def _():
    toks = [" Paris", " the", " a", " located", " Lyon", " not", " France", " known"]
    p = np.array([0.62, 0.09, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02])
    f, ax = plt.subplots(figsize=(6.4, 2.8)); ax.bar(toks, p, color=[CORAL] + [SKY] * 7, ec=NAVY)
    for i, v in enumerate(p): ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(8)); ax.set_xticklabels(toks, fontsize=9); axes_clean(ax, ylabel="P(next token)", title="Next-token distribution after 'The capital of France is'")
    return f


@fig("f27_decoding")
def _():
    toks = ["blue", "clear", "dark", "grey", "falling", "purple", "loud", "salty"]
    p = np.array([0.38, 0.22, 0.14, 0.11, 0.06, 0.04, 0.03, 0.02])
    f, axs = plt.subplots(1, 3, figsize=(9.2, 2.8), sharey=True)
    for ax, (t, keep) in zip(axs, [("greedy:\nalways the top token", [0]), ("top-k (k = 3):\nsample among the top 3", [0, 1, 2]), ("top-p (p = 0.85):\nsmallest set with ≥ 85%", [0, 1, 2, 3])]):
        ax.bar(range(8), p, color=[CORAL if i in keep else "#D5DAE3" for i in range(8)], ec=NAVY)
        ax.set_xticks(range(8)); ax.set_xticklabels(toks, rotation=45, fontsize=8.5); axes_clean(ax, title=t)
    axs[0].set_ylabel("probability"); f.suptitle("Next word after 'The sky is …'", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(rect=(0, 0, 1, 0.92)); return f


@fig("f27_parallel")
def _():
    f, ax = canvas(8.6, 3.2, (0, 17.2), (0, 6.4))
    toks = ["The", "capital", "of", "France", "is"]
    for i, t in enumerate(toks):
        x = 0.6 + i * 3.2; box(ax, x, 0.4, 2.4, 0.8, t, SKY, fs=10)
        for l in range(3): box(ax, x + 0.3, 1.7 + l * 1.1, 1.8, 0.75, "", PURPLE, r=0.06); arrow(ax, (x + 1.2, 1.2 + l * 1.1), (x + 1.2, 1.7 + l * 1.1), lw=1)
        if i == 4: box(ax, x, 5.2, 2.4, 0.8, "→ ' Paris'", CORAL, fs=10, weight="bold"); arrow(ax, (x + 1.2, 4.75), (x + 1.2, 5.2))
    hand(ax, 7.0, 5.65, "every position is processed in parallel (its own 'stream');\nonly the LAST position's output is used to pick the next token", fs=11.5, color=NAVY)
    return f


@fig("f27_kvcache")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    for i in range(6):
        c = SOFT[TEAL] if i < 5 else SOFT[CORAL]
        ax.add_patch(Rectangle((0.5 + i * 1.3, 3.2), 1.1, 0.9, fc=c, ec=NAVY)); ax.text(1.05 + i * 1.3, 3.65, f"K{i+1}", ha="center", fontsize=9.5)
        ax.add_patch(Rectangle((0.5 + i * 1.3, 1.9), 1.1, 0.9, fc=c, ec=NAVY)); ax.text(1.05 + i * 1.3, 2.35, f"V{i+1}", ha="center", fontsize=9.5)
    ax.text(3.2, 4.35, "cached from earlier steps", fontsize=10, color=TEAL, ha="center", va="bottom"); ax.text(7.6, 4.35, "new token:\ncompute only this", fontsize=9.5, color=CORAL, ha="center", va="bottom")
    ax.text(5, 0.9, "the new token's query attends to all cached keys/values", fontsize=9.5, ha="center", color=NAVY); ax.set_title("KV cache", fontsize=11)
    n = np.arange(1, 101); axs[1].plot(n, n * (n + 1) / 2, color=CORAL, label="no cache: recompute all"); axs[1].plot(n, n, color=TEAL, label="with KV cache")
    axs[1].legend(fontsize=8.5); axes_clean(axs[1], "tokens generated", "token computations", "Total work")
    f.tight_layout(); return f


@fig("f27_mha_gqa")
def _():
    f, axs = plt.subplots(1, 3, figsize=(9.2, 2.7))
    for ax, (t, nkv) in zip(axs, [("multi-head (MHA)", 8), ("grouped-query (GQA)", 2), ("multi-query (MQA)", 1)]):
        ax.axis("off"); ax.set_xlim(-0.5, 8); ax.set_ylim(-0.3, 3.2)
        for q in range(8): ax.add_patch(Rectangle((q, 2.2), 0.8, 0.6, fc=SOFT[CORAL], ec=CORAL)); ax.text(q + 0.4, 2.5, "Q", ha="center", va="center", fontsize=8.5)
        g = 8 // nkv
        for k in range(nkv):
            x = k * g + (g - 1) / 2; ax.add_patch(Rectangle((x, 0.4), 0.8, 0.6, fc=SOFT[TEAL], ec=TEAL)); ax.text(x + 0.4, 0.7, "KV", ha="center", va="center", fontsize=8.5)
            for q in range(k * g, (k + 1) * g): ax.plot([q + 0.4, x + 0.4], [2.2, 1.0], color=GREY, lw=0.8)
        ax.set_title(f"{t}\n{nkv} key/value head{'s' if nkv > 1 else ''}", fontsize=10)
    f.tight_layout(); return f


@fig("f27_sparse_attn")
def _():
    n = 16; f, axs = plt.subplots(1, 3, figsize=(8.6, 2.9))
    full = np.tril(np.ones((n, n))); local = np.array([[1 if 0 <= i - j < 4 else 0 for j in range(n)] for i in range(n)])
    strided = np.array([[1 if (0 <= i - j < 3) or (j <= i and j % 4 == 0) else 0 for j in range(n)] for i in range(n)])
    for ax, M, t in zip(axs, [full, local, strided], ["full causal attention", "local / sliding window", "local + strided (sparse)"]):
        ax.imshow(M, cmap=matplotlib.colors.ListedColormap(["#F3F4F7", PURPLE])); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=10.5); ax.grid(False)
    f.tight_layout(); return f


@fig("f27_rope")
def _():
    f, ax = plt.subplots(figsize=(5.2, 4.0))
    v = np.array([1.0, 0.25])
    for p, c in zip(range(0, 6), CYCLE):
        th = 0.45 * p; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); w = R @ v
        ax.annotate("", w, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2)); ax.text(*(w * 1.12), f"pos {p}", fontsize=9, color=c, ha="center")
    ax.set_xlim(-1.3, 1.4); ax.set_ylim(-0.6, 1.4); ax.set_aspect("equal")
    axes_clean(ax, title="RoPE: rotate each pair of query/key\ndimensions by an angle ∝ position", ticks=False)
    ax.text(-1.25, -0.5, "q·k then depends only on the\nRELATIVE distance between tokens", fontsize=9.5, color=NAVY)
    return f


@fig("f27_moe")
def _():
    return '''digraph G { rankdir=BT; nodesep=0.2; ranksep=0.35;
    x [label="token vector" fillcolor="#FFF8E7"]; r [label="router\\n(softmax over experts)" fillcolor="#FFF1CC"];
    e1 [label="expert 1\\n(FFN)" fillcolor="#DCEEFB"]; e2 [label="expert 2" fillcolor="#D7F5F2" style="rounded,filled,bold"]; e3 [label="expert 3" fillcolor="#DCEEFB"];
    e4 [label="…" fillcolor="#DCEEFB"]; e5 [label="expert 7" fillcolor="#D7F5F2" style="rounded,filled,bold"]; e6 [label="expert 8" fillcolor="#DCEEFB"];
    s [label="weighted sum of the\\ntop-2 experts' outputs" fillcolor="#E8E3FF"];
    x->r; r->e2 [label="0.6" color="#43AA8B" penwidth=2]; r->e5 [label="0.4" color="#43AA8B" penwidth=2]; r->{e1 e3 e4 e6} [style=dotted color="#C9D1DC"]; {e2 e5}->s; }'''


@fig("f27_scaling")
def _():
    C = np.logspace(17, 25, 50)
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for s, c in [(1e8, SKY), (1e9, PURPLE), (1e10, CORAL), (1e11, TEAL)]:
        L = 1.7 + 400 / (s ** 0.34) + 1e3 / (C / (6 * s)) ** 0.28; axs[0].loglog(C, L, color=c, label=f"{s:.0e} params")
    env = np.min(np.array([1.7 + 400 / (s ** 0.34) + 1e3 / (C / (6 * s)) ** 0.28 for s in np.logspace(7, 12, 60)]), 0)
    axs[0].loglog(C, env, color=NAVY, ls="--", lw=2, label="compute-optimal frontier"); axs[0].set_ylim(1.6, 12); axs[0].legend(fontsize=7.5, loc="upper right")
    axes_clean(axs[0], "training compute (FLOPs)", "loss", "Loss falls as a power law (schematic)")
    N = np.logspace(9, 12, 20); axs[1].loglog(N, 20 * N, color=CORAL, label="Chinchilla rule: ≈ 20 tokens / parameter")
    for n_, t_, lab in [(1.75e11, 3e11, "GPT-3"), (7e10, 1.4e12, "Chinchilla"), (7e9, 2e12, "Llama 2 7B"), (8e9, 1.5e13, "Llama 3 8B")]:
        axs[1].scatter(n_, t_, s=50, color=PURPLE, ec=NAVY, zorder=3); axs[1].text(n_ * 1.15, t_, lab, fontsize=8.5)
    axs[1].legend(fontsize=8); axes_clean(axs[1], "parameters", "training tokens", "How much data per parameter?")
    f.tight_layout(); return f


@fig("f27_stages")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.25;
    a [label="1. Pretraining\\nnext-token prediction on\\ntrillions of web/book/code tokens\\n→ base model ('autocomplete')" fillcolor="#DCEEFB"];
    b [label="2. Supervised fine-tuning\\n(instruction tuning)\\non curated prompt → answer pairs\\n→ follows instructions" fillcolor="#E8E3FF"];
    c [label="3. Preference tuning\\n(RLHF / DPO)\\non human or AI preferences\\n→ helpful, harmless chat model" fillcolor="#FFE3E3"];
    a->b->c; }'''


@fig("f27_context")
def _():
    f, ax = plt.subplots(figsize=(6.2, 2.9))
    m = ["GPT-2\n2019", "GPT-3\n2020", "GPT-3.5\n2022", "GPT-4\n2023", "Claude 2\n2023", "Gemini 1.5\n2024"]
    c = [1024, 2048, 4096, 8192, 100000, 1000000]
    ax.bar(m, c, color=CYCLE[:6], ec=NAVY); ax.set_yscale("log"); ax.set_xticks(range(6)); ax.set_xticklabels(m, fontsize=8.5)
    axes_clean(ax, ylabel="context window (tokens, log)", title="Context windows grew by ~1000× in five years (launch versions)")
    return f
