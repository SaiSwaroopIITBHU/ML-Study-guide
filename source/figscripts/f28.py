from figkit import *


@fig("f28_cls_routes")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.18; ranksep=0.35;
    t [label="Classify text with LLMs" fillcolor="#1D3557" fontcolor="white"];
    r [label="Representation models\\n(encoders)" fillcolor="#DCEEFB"]; g [label="Generative models\\n(decoders / enc–dec)" fillcolor="#FFE3E3"];
    r1 [label="task-specific model\\n(already fine-tuned)" fillcolor="#F2F8FE"]; r2 [label="embeddings +\\nclassic classifier" fillcolor="#F2F8FE"]; r3 [label="zero-shot: compare to\\nlabel-description embeddings" fillcolor="#F2F8FE"];
    g1 [label="Flan-T5: prompt\\n'Is this review positive\\nor negative?'" fillcolor="#FFF5F5"]; g2 [label="ChatGPT-style API\\nwith an instruction prompt" fillcolor="#FFF5F5"];
    t->{r g}; r->{r1 r2 r3}; g->{g1 g2}; }'''


@fig("f28_cls_scores")
def _():
    f, ax = plt.subplots(figsize=(6.6, 3.0))
    names = ["task-specific\n(Twitter RoBERTa)", "embeddings +\nlogistic reg.", "zero-shot\nembeddings", "Flan-T5\n(prompted)", "GPT-3.5\n(prompted)"]
    s = [0.80, 0.85, 0.78, 0.84, 0.91]
    ax.bar(names, s, color=[SKY, SKY, SKY, CORAL, CORAL], ec=NAVY)
    for i, v in enumerate(s): ax.text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylim(0.6, 0.97); ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=8.5)
    axes_clean(ax, ylabel="weighted F1", title="Movie-review sentiment (Rotten Tomatoes), as reported\nby Alammar & Grootendorst")
    return f


@fig("f28_zeroshot")
def _():
    f, ax = plt.subplots(figsize=(5.6, 3.8))
    lp = np.array([2.0, 1.6]); ln = np.array([-1.8, 1.4])
    ax.annotate("", lp, (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.5)); ax.text(lp[0] + 0.15, lp[1] - 0.1, "'A positive\nmovie review'", color=TEAL, fontsize=9.5, ha="left", va="center")
    ax.annotate("", ln, (0, 0), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2.5)); ax.text(ln[0] - 0.15, ln[1] + 0.2, "'A negative\nmovie review'", color=CORAL, fontsize=9.5, ha="right", va="bottom")
    d = np.array([1.4, 1.9]); ax.annotate("", d, (0, 0), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2, ls="--")); ax.text(d[0] - 0.1, d[1] + 0.15, "review: 'a joyous,\nwarm-hearted film'", color=PURPLE, fontsize=9)
    ax.set_xlim(-3.6, 3.6); ax.set_ylim(-0.3, 2.9); ax.set_aspect("equal"); axes_clean(ax, title="Zero-shot classification: pick the label whose\ndescription embedding is most similar", ticks=False)
    return f


@fig("f28_cluster_pipeline")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.2; ranksep=0.3;
    d [label="documents\\n(44k arXiv\\nabstracts)" fillcolor="#FFF8E7"]; e [label="1. embed\\n(sentence-\\ntransformer)" fillcolor="#DCEEFB"];
    r [label="2. reduce\\ndimensions\\n(UMAP → 5-D)" fillcolor="#E8E3FF"]; c [label="3. cluster\\n(HDBSCAN)" fillcolor="#D7F5F2"]; i [label="4. inspect\\nclusters" fillcolor="#FFF1CC"];
    d->e->r->c->i; }'''


@fig("f28_clusters_2d")
def _():
    rng = np.random.default_rng(4)
    cents = [(-4, 2), (3, 3.5), (0, -3), (5, -2), (-3, -3.5), (-0.5, 4.8)]
    names = ["speech & audio", "machine translation", "sentiment & emotion", "question answering", "LLM evaluation", "biomedical NLP"]
    f, ax = plt.subplots(figsize=(6.4, 4.2))
    for (cx, cy), n, c in zip(cents, names, CYCLE):
        P = rng.normal([cx, cy], [0.9, 0.7], (120, 2)); ax.scatter(*P.T, s=5, color=c, alpha=0.7); below = n == "LLM evaluation"; ax.text(cx, cy - 1.45 if below else cy + 1.45, n, ha="center", va="top" if below else "baseline", fontsize=9.5, weight="bold", color=NAVY, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    ax.scatter(*rng.uniform([-7, -6], [8, 7], (150, 2)).T, s=3, color="#C9D1DC", label="outliers (HDBSCAN noise)")
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.01)); axes_clean(ax, title="Document clusters in 2-D (illustrative)", ticks=False)
    return f


@fig("f28_bertopic")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.2; ranksep=0.25;
    subgraph cluster_a { label="clustering" fontname="Fredoka" fontsize=13 style="rounded,dashed" color="#4EA8DE";
      a1 [label="SBERT embeddings" fillcolor="#DCEEFB"]; a2 [label="UMAP" fillcolor="#DCEEFB"]; a3 [label="HDBSCAN" fillcolor="#DCEEFB"]; a1->a2->a3; }
    subgraph cluster_b { label="topic representation" fontname="Fredoka" fontsize=13 style="rounded,dashed" color="#FF6B6B";
      b1 [label="bag-of-words per cluster\\n(CountVectorizer)" fillcolor="#FFE3E3"]; b2 [label="c-TF-IDF weighting" fillcolor="#FFE3E3"]; b1->b2; }
    c [label="optional 'Lego blocks': KeyBERTInspired, MMR,\\nPOS filters, or an LLM that writes a topic label" fillcolor="#FFF1CC"];
    a3->b1; b2->c; }'''


@fig("f28_ctfidf")
def _():
    f, ax = plt.subplots(figsize=(6.6, 2.8))
    words = ["speech", "audio", "asr", "the", "model", "recognition"]; tf = [0.09, 0.07, 0.05, 0.12, 0.08, 0.05]; w = [0.95, 0.80, 0.70, 0.02, 0.10, 0.55]
    x = np.arange(6); ax.bar(x - 0.2, tf, 0.4, color=GREY, ec=NAVY, label="term frequency in cluster"); ax2 = ax.twinx(); ax2.bar(x + 0.2, w, 0.4, color=CORAL, ec=NAVY, label="c-TF-IDF weight"); ax2.grid(False)
    ax.set_xticks(x); ax.set_xticklabels(words); ax.set_ylabel("frequency"); ax2.set_ylabel("c-TF-IDF", color=CORAL)
    ax.set_title("c-TF-IDF down-weights words common to ALL clusters ('the', 'model')", fontsize=10.5)
    return f


@fig("f28_prompt_anatomy")
def _():
    f, ax = canvas(8.6, 4.0, (0, 17.2), (0, 8))
    parts = [("Persona", "You are an expert in astrophysics.", SKY), ("Instruction", "Summarise the paper below for a high-school student.", CORAL),
             ("Context", "The student is preparing for a science fair.", TEAL), ("Format", "Use 3 bullet points, then a one-line takeaway.", PURPLE),
             ("Audience / tone", "Friendly, no jargon.", SUN), ("Data", "<paper text>", GREEN)]
    for i, (a, b, c) in enumerate(parts):
        y = 7.0 - i * 1.18; box(ax, 0.3, y, 3.4, 0.95, a, c, fs=10.5, weight="bold"); box(ax, 3.9, y, 13.0, 0.95, b, c, fc="white", fs=10, ha="left")
    return f


@fig("f28_icl")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    cols = [("zero-shot", ["Classify: 'great acting!' →"], SKY), ("one-shot", ["'boring plot' → negative", "Classify: 'great acting!' →"], PURPLE), ("few-shot", ["'boring plot' → negative", "'loved it' → positive", "'meh, too long' → negative", "Classify: 'great acting!' →"], CORAL)]
    for i, (t, lines, c) in enumerate(cols):
        x = 0.3 + i * 5.8; box(ax, x, 5.4, 5.2, 0.9, t, c, fs=12, weight="bold")
        for j, l in enumerate(lines):
            box(ax, x, 4.2 - j * 1.0, 5.2, 0.8, l, c if j < len(lines) - 1 else NAVY, fc="white" if j < len(lines) - 1 else SOFT[NAVY], fs=9.5)
    return f


@fig("f28_chain")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.35; ranksep=0.45;
    { rank=same; p1; o1; p2; } { rank=same; o3; p3; o2; }
    p1 [label="Prompt 1:\\ncreate a product name\\n+ slogan for <features>" fillcolor="#DCEEFB"]; o1 [label="name, slogan" shape=note fillcolor="white"];
    p2 [label="Prompt 2:\\nwrite a sales pitch using\\nname + slogan" fillcolor="#E8E3FF"]; o2 [label="pitch" shape=note fillcolor="white"];
    p3 [label="Prompt 3:\\ncheck the pitch for\\nclaims we can't support" fillcolor="#FFE3E3"]; o3 [label="final copy" shape=note fillcolor="#DDF2EA"];
    p1->o1->p2; p2->o2; p3->o2 [dir=back]; o3->p3 [dir=back]; }'''


@fig("f28_cot")
def _():
    f, ax = canvas(8.8, 3.6, (0, 17.6), (0, 7.2))
    q = "Q: The cafeteria had 23 apples. They used 20 for lunch and bought 6 more. How many apples now?"
    box(ax, 0.3, 5.7, 17.0, 1.0, q, NAVY, fc=SOFT[NAVY], fs=10)
    box(ax, 0.3, 2.6, 7.8, 2.6, "Direct answer:\n\nA: 27  ✗", CORAL, fs=11)
    box(ax, 9.0, 1.2, 8.3, 4.0, "Chain-of-thought ('Let's think step by step'):\n\n23 − 20 = 3 apples left.\n3 + 6 = 9.\nA: 9  ✓", TEAL, fs=11)
    hand(ax, 4.2, 1.25, "no room to 'think':\nthe answer is the first\ntoken it writes", fs=12, color=CORAL)
    return f


@fig("f28_selfconsistency")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.15; ranksep=0.4;
    q [label="question\\n+ CoT prompt" fillcolor="#FFF8E7"];
    a [label="reasoning path 1 → 9" fillcolor="#D7F5F2"]; b [label="reasoning path 2 → 9" fillcolor="#D7F5F2"]; c [label="reasoning path 3 → 27" fillcolor="#FFE3E3"]; d [label="reasoning path 4 → 9" fillcolor="#D7F5F2"]; e [label="reasoning path 5 → 3" fillcolor="#FFE3E3"];
    v [label="majority vote\\n→ 9" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    q->{a b c d e} [label="sample\\n(T > 0)" fontsize=10]; {a b c d e}->v; }'''


@fig("f28_tot")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.25; ranksep=0.3;
    node [fontsize=12];
    r [label="problem" fillcolor="#FFF8E7"];
    a [label="thought A\\n(score 0.8)" fillcolor="#D7F5F2"]; b [label="thought B\\n(score 0.3)" fillcolor="#F1F4F9" fontcolor="#8D99AE"]; c [label="thought C\\n(score 0.6)" fillcolor="#D7F5F2"];
    a1 [label="A1 (0.9)" fillcolor="#D7F5F2"]; a2 [label="A2 (0.4)" fillcolor="#F1F4F9" fontcolor="#8D99AE"]; c1 [label="C1 (0.5)" fillcolor="#D7F5F2"];
    s [label="solution" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    r->{a b c}; a->{a1 a2}; c->c1; a1->s; }'''


@fig("f28_react")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.5; ranksep=0.4;
    q [label="user question:\\n'What's the price of a MacBook Pro\\nin INR at today's rate?'" fillcolor="#FFF8E7"];
    t [label="Thought: I need the USD\\nprice, then the exchange rate" fillcolor="#E8E3FF"];
    a [label="Action: web_search(...)\\n/ calculator(...)" fillcolor="#FFE3E3"];
    o [label="Observation:\\ntool result" fillcolor="#DCEEFB"];
    f [label="Final answer" fillcolor="#DDF2EA" style="rounded,filled,bold"];
    q->t->a->o; o->t [label=" loop" style=dashed]; t->f [label=" enough info"]; }'''


@fig("f28_memory")
def _():
    f, ax = canvas(8.8, 3.0, (0, 17.6), (0, 6))
    for i, (t, d, c) in enumerate([("Conversation buffer", "paste the full history\ninto every prompt\n(simple; grows without limit)", SKY),
                                    ("Windowed buffer", "keep only the last k\nexchanges\n(cheap; forgets old facts)", PURPLE),
                                    ("Conversation summary", "an LLM keeps a running\nsummary of the chat\n(compact; extra LLM calls)", TEAL)]):
        x = 0.3 + i * 5.8; box(ax, x, 3.9, 5.2, 1.1, t, c, fs=11.5, weight="bold"); box(ax, x, 0.6, 5.2, 3.0, d, c, fc="white", fs=10)
    return f


@fig("f28_constrained")
def _():
    f, ax = canvas(8.6, 3.0, (0, 17.2), (0, 6))
    box(ax, 0.3, 3.4, 7.6, 2.2, 'unconstrained output:\n"Sure! Here\'s the character:\nname: Aria, class: ranger…"', CORAL, fs=10)
    box(ax, 9.2, 3.4, 7.7, 2.2, 'grammar-constrained (JSON):\n{"name": "Aria", "class": "ranger",\n "level": 7}', TEAL, fs=10)
    hand(ax, 8.6, 1.6, "at each step, tokens that would break the grammar get probability 0", fs=12.5, color=NAVY)
    hand(ax, 8.6, 0.6, "→ output is always valid JSON / matches a schema", fs=12, color=TEAL)
    return f
