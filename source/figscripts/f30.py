from figkit import *


@fig("f30_contrastive")
def _():
    f, ax = plt.subplots(figsize=(6.0, 3.8))
    a = np.array([0, 0]); p = np.array([1.0, 0.6]); n1 = np.array([-1.8, 1.2]); n2 = np.array([0.6, -2.0])
    ax.scatter(*a, s=160, color=PURPLE, ec=NAVY, zorder=3); ax.text(0.25, -0.35, "anchor:\n'A man plays guitar'", fontsize=9, va="top")
    ax.scatter(*p, s=120, color=TEAL, ec=NAVY, zorder=3); ax.text(1.3, 0.6, "positive:\n'Someone is playing\nan instrument'", fontsize=9, va="center")
    for n, t in [(n1, "negative:\n'A chef cooks pasta'"), (n2, "negative:\n'The stock fell 3%'")]:
        ax.scatter(*n, s=120, color=CORAL, ec=NAVY, zorder=3); ax.text(n[0] + 0.1, n[1] + 0.25, t, fontsize=9)
        ax.annotate("", n * 1.35, n * 1.02, arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2))
    ax.annotate("", p * 0.55, p * 0.95, arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2))
    ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 2.6); ax.set_aspect("equal"); axes_clean(ax, title="Contrastive learning: pull positives in,\npush negatives away", ticks=False)
    return f


@fig("f30_sbert")
def _():
    return '''digraph G { rankdir=BT; nodesep=0.5; ranksep=0.3;
    s1 [label="sentence A" fillcolor="#FFF8E7"]; s2 [label="sentence B" fillcolor="#FFF8E7"];
    b1 [label="BERT\\n(shared weights)" fillcolor="#DCEEFB"]; b2 [label="BERT\\n(shared weights)" fillcolor="#DCEEFB"];
    p1 [label="mean pooling → u" fillcolor="#E8E3FF"]; p2 [label="mean pooling → v" fillcolor="#E8E3FF"];
    l [label="loss on (u, v):\\ncosine similarity vs label,\\nor softmax on [u; v; |u−v|],\\nor in-batch ranking" fillcolor="#FFF1CC"];
    s1->b1->p1->l; s2->b2->p2->l; b1->b2 [style=dashed dir=none label="  same model" constraint=false]; }'''


@fig("f30_mnr")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.8, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    S = np.array([[0.82, 0.10, 0.05, 0.12], [0.08, 0.77, 0.15, 0.02], [0.11, 0.06, 0.71, 0.18], [0.04, 0.20, 0.09, 0.85]])
    axs[0].imshow(S, cmap="Purples"); axs[0].grid(False)
    for i in range(4):
        for j in range(4): axs[0].text(j, i, f"{S[i,j]:.2f}", ha="center", va="center", fontsize=10, color="white" if i == j else INK)
    axs[0].set_xticks(range(4)); axs[0].set_xticklabels([f"pos {j+1}" for j in range(4)]); axs[0].set_yticks(range(4)); axs[0].set_yticklabels([f"anchor {i+1}" for i in range(4)])
    axs[0].set_title("In-batch negatives: the diagonal\nshould win each row (softmax)", fontsize=10.5)
    axs[1].bar(["softmax\nloss", "cosine\nsimilarity\nloss", "multiple-\nnegatives\nranking loss", "fine-tuned\npretrained\nSBERT"], [0.60, 0.72, 0.81, 0.85], color=[GREY, SKY, PURPLE, TEAL], ec=NAVY)
    for i, v in enumerate([0.60, 0.72, 0.81, 0.85]): axs[1].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
    axs[1].set_ylim(0.4, 0.92); axes_clean(axs[1], ylabel="STS-B Pearson (cosine)", title="Loss matters (results reported in the book)")
    axs[1].tick_params(axis="x", labelsize=8.5)
    f.tight_layout(); return f


@fig("f30_bert_ft")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axs[0]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    for k, (t, fr) in enumerate([("embeddings", True), ("encoder blocks 1–10", True), ("encoder blocks 11–12", False), ("classification head", False)]):
        c = GREY if fr else CORAL
        ax.add_patch(FancyBboxPatch((1, 0.5 + k * 1.35), 6, 1.0, boxstyle="round,pad=0,rounding_size=0.12", fc=SOFT.get(c, "#EEF0F4"), ec=c, lw=1.8))
        ax.text(4, 1.0 + k * 1.35, t + ("  (frozen)" if fr else "  (trained)"), ha="center", va="center", fontsize=10)
    ax.set_title("Partial freezing", fontsize=11)
    axs[1].bar(["full fine-\ntuning", "only head\ntrained", "top blocks +\nhead trained", "SetFit,\n32 labels"], [0.85, 0.63, 0.80, 0.85], color=[TEAL, GREY, PURPLE, SUN], ec=NAVY)
    for i, v in enumerate([0.85, 0.63, 0.80, 0.85]): axs[1].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
    axs[1].set_ylim(0.5, 0.92); axes_clean(axs[1], ylabel="F1 (Rotten Tomatoes)", title="As reported in the book"); axs[1].tick_params(axis="x", labelsize=8.5)
    f.tight_layout(); return f


@fig("f30_setfit")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.4; ranksep=0.45; node [fontsize=14];
    { rank=same; a; b; } { rank=same; d; c; }
    a [label="few labelled examples\\n(e.g. 16 per class)" fillcolor="#FFF8E7"];
    b [label="1. generate pairs:\\nsame class = positive,\\ndifferent class = negative" fillcolor="#DCEEFB"];
    c [label="2. contrastively fine-tune\\na sentence-transformer\\non the pairs" fillcolor="#E8E3FF"];
    d [label="3. train a classifier\\n(e.g. logistic regression)\\non the new embeddings" fillcolor="#D7F5F2"];
    a->b; b->c; d->c [dir=back]; }'''


@fig("f30_mlm")
def _():
    f, ax = canvas(8.8, 2.6, (0, 17.6), (0, 5.2))
    toks = ["The", "film", "was", "[MASK]", "and", "the", "[MASK]", "was", "superb"]
    for i, t in enumerate(toks):
        c = CORAL if t == "[MASK]" else SKY; box(ax, 0.3 + i * 1.9, 1.0, 1.75, 0.9, t, c, fs=9.5)
    hand(ax, 6.95, 3.2, "predict: 'gripping'", fs=12, color=CORAL); hand(ax, 12.65, 3.2, "predict: 'acting'", fs=12, color=CORAL)
    hand(ax, 8.8, 4.6, "continued pretraining on in-domain text before fine-tuning", fs=12.5, color=NAVY)
    return f


@fig("f30_ner")
def _():
    f, ax = canvas(8.8, 2.6, (0, 17.6), (0, 5.2))
    toks = [("Sundar", "B-PER", CORAL), ("Pichai", "I-PER", CORAL), ("visited", "O", GREY), ("IIT", "B-ORG", PURPLE), ("Kharagpur", "I-ORG", PURPLE), ("in", "O", GREY), ("Bengal", "B-LOC", TEAL)]
    for i, (w, t, c) in enumerate(toks):
        x = 0.4 + i * 2.45; box(ax, x, 2.6, 2.2, 0.9, w, c, fs=10, fc=SOFT.get(c, "white")); box(ax, x, 1.0, 2.2, 0.8, t, c, fs=10, weight="bold"); arrow(ax, (x + 1.1, 2.6), (x + 1.1, 1.8), lw=1)
    hand(ax, 8.8, 4.4, "token classification with BIO tags (B = beginning, I = inside, O = outside)", fs=12, color=NAVY)
    return f


@fig("f30_peft")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    titles = [("Full fine-tuning", "update ALL weights\n(7B params ≈ 112 GB of\noptimizer state etc.)", CORAL), ("Adapters", "insert small trainable\nmodules between frozen\nlayers", PURPLE), ("LoRA", "learn a low-rank update\nΔW = B·A beside each frozen\nweight matrix", TEAL)]
    for i, (t, d, c) in enumerate(titles):
        x = 0.3 + i * 5.8; box(ax, x, 5.2, 5.2, 1.0, t, c, fs=12, weight="bold"); box(ax, x, 2.2, 5.2, 2.7, d, c, fc="white", fs=10)
    hand(ax, 8.8, 1.0, "parameter-efficient fine-tuning (PEFT): train well under 1% of the parameters", fs=12.5, color=NAVY)
    return f


@fig("f30_lora")
def _():
    f, ax = canvas(8.4, 3.6, (0, 16.8), (0, 7.2))
    box(ax, 0.5, 1.0, 4.4, 4.4, "W\n(d × d)\nfrozen", GREY, fs=12)
    label(ax, 5.6, 3.2, "+", fs=22)
    box(ax, 6.3, 1.0, 1.4, 4.4, "B\nd×r", CORAL, fs=10); label(ax, 8.2, 3.2, "×", fs=18); box(ax, 8.7, 2.7, 4.2, 1.0, "A   (r × d)", CORAL, fs=10)
    hand(ax, 11.4, 1.4, "r = 8:  2·d·r = 65,536 trainable\nvs d² = 16.8 M for d = 4096", fs=12, color=TEAL)
    hand(ax, 14.7, 5.4, "h = W x + (α/r)·B A x", fs=13.5, color=NAVY)
    hand(ax, 14.7, 4.3, "after training, merge:\nW′ = W + (α/r)·B A", fs=12, color=PURPLE)
    return f


@fig("f30_quant")
def _():
    rng = np.random.default_rng(0); w = rng.normal(0, 1, 4000)
    f, axs = plt.subplots(1, 2, figsize=(8.4, 2.9))
    axs[0].hist(w, bins=80, color=SKY, ec="white"); lv = np.linspace(-2.6, 2.6, 16)
    for v in lv: axs[0].axvline(v, color=CORAL, lw=0.8)
    axes_clean(axs[0], "weight value", title="4-bit: only 16 allowed values (red)")
    axs[1].bar(["FP32", "FP16 / BF16", "INT8", "4-bit (NF4)"], [28, 14, 7, 3.5], color=[GREY, SKY, PURPLE, TEAL], ec=NAVY)
    for i, v in enumerate([28, 14, 7, 3.5]): axs[1].text(i, v + 0.4, f"{v:g} GB", ha="center", fontsize=10)
    axes_clean(axs[1], ylabel="memory for weights", title="A 7B-parameter model's weights")
    f.tight_layout(); return f


@fig("f30_template")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    rows = [[("<|user|>", PURPLE), ("Explain LoRA in one sentence.", SKY), ("<|end|>", PURPLE)],
            [("<|assistant|>", PURPLE), ("LoRA fine-tunes a model by learning small low-rank updates.", TEAL), ("<|end|>", PURPLE)]]
    for r, parts in enumerate(rows):
        x = 0.3; y = 4.0 - r * 1.5
        for t, c in parts:
            w = 0.19 * len(t) + 0.5; box(ax, x, y, w, 1.0, t, c, fs=10); x += w + 0.12
    hand(ax, 8.8, 6.0, "instruction data formatted with the model's chat template", fs=12.5, color=NAVY)
    hand(ax, 8.8, 0.9, "loss usually computed only on the assistant's tokens (second row)", fs=12, color=TEAL)
    return f


@fig("f30_rlhf")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.4; ranksep=0.45;
    { rank=same; p; m; h; } { rank=same; ppo; r; }
    p [label="prompt" fillcolor="#FFF8E7"]; m [label="SFT model\\ngenerates 2+ answers" fillcolor="#E8E3FF"];
    h [label="humans (or an AI)\\nrank: A > B" fillcolor="#FFF1CC"]; r [label="reward model\\nlearns to score answers" fillcolor="#DCEEFB"];
    ppo [label="PPO: tune the LLM to maximise reward\\n− β·KL(policy ‖ SFT model)" fillcolor="#FFE3E3" style="rounded,filled,bold"];
    p->m->h; h->r; ppo->r [dir=back]; ppo->m [label=" updated policy" style=dashed]; }'''


@fig("f30_dpo")
def _():
    f, ax = canvas(8.8, 2.9, (0, 17.6), (0, 5.8))
    box(ax, 0.3, 3.4, 5.0, 1.6, "preference data:\nprompt, chosen answer,\nrejected answer", SUN, fs=10)
    box(ax, 6.3, 3.4, 5.0, 1.6, "policy model (trainable)\n+ frozen reference model", PURPLE, fs=10)
    box(ax, 12.3, 3.4, 5.0, 1.6, "raise P(chosen) and lower\nP(rejected), relative to\nthe reference model", TEAL, fs=10)
    arrow(ax, (5.3, 4.2), (6.3, 4.2)); arrow(ax, (11.3, 4.2), (12.3, 4.2))
    hand(ax, 8.8, 1.6, "DPO: no reward model, no reinforcement learning loop — just a classification-style loss", fs=12, color=NAVY)
    return f


@fig("f30_eval")
def _():
    f, ax = canvas(8.8, 4.4, (0, 17.6), (0, 8.8))
    items = [("word-level metrics", "perplexity, BLEU, ROUGE, BERTScore", SKY), ("benchmarks", "MMLU, GSM8k, HumanEval, HellaSwag, TruthfulQA", PURPLE),
             ("leaderboards", "many benchmarks combined (watch for contamination)", TEAL),
             ("automated judges", "LLM-as-a-judge with rubrics or pairwise comparison", SUN), ("human evaluation", "Chatbot Arena: pairwise votes → Elo ratings", CORAL)]
    for i, (t, d, c) in enumerate(items):
        y = 7.0 - i * 1.4
        box(ax, 1.3, y, 4.4, 1.05, t, c, fs=10.5, weight="bold"); box(ax, 5.9, y, 11.4, 1.05, d, c, fc="white", fs=10)
    arrow(ax, (0.6, 7.9), (0.6, 1.5), color=NAVY, lw=2)
    hand(ax, 1.3, 8.45, "cheap & automatic", fs=12, color=NAVY, ha="left")
    hand(ax, 1.3, 0.75, "expensive & closest to what users want", fs=12, color=NAVY, ha="left")
    return f
