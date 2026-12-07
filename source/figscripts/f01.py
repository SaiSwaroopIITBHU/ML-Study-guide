from figkit import *


@fig("f00_roadmap")
def _():
    f, ax = canvas(9, 4.6, (0, 18), (0, 9))
    parts = [("I  Foundations", 1, 6.6, SKY), ("II  Data", 5.2, 6.6, CORAL), ("III  Supervised", 9.4, 6.6, TEAL),
             ("IV  Unsupervised\n& Practical", 13.6, 6.6, PURPLE), ("V  Deep Learning", 7.3, 2.0, SUN), ("VI  LLMs & Beyond", 12.6, 2.0, GREEN)]
    for t, x, y, c in parts:
        box(ax, x, y, 3.6, 1.6, t, color=c, fs=10, weight="bold")
    arrow(ax, (4.6, 7.4), (5.2, 7.4)); arrow(ax, (8.8, 7.4), (9.4, 7.4)); arrow(ax, (13.0, 7.4), (13.6, 7.4))
    arrow(ax, (11.2, 6.6), (9.6, 3.6), rad=-0.1); arrow(ax, (10.9, 2.8), (12.6, 2.8))
    arrow(ax, (15.4, 6.6), (14.6, 3.6), rad=0.1, ls="--", color=GREY)
    hand(ax, 3.2, 1.6, "start here!", fs=16, color=CORAL)
    arrow(ax, (3.2, 2.1), (2.6, 6.4), color=CORAL, rad=-0.2)
    hand(ax, 16.6, 1.2, "the shiny\nstuff", fs=14, color=GREEN)
    return f


@fig("f01_trad_vs_ml")
def _():
    f, ax = canvas(9, 4.2, (0, 18), (0, 8.4))
    label(ax, 4.5, 8.0, "Traditional programming", fs=13, weight="bold", color=NAVY)
    label(ax, 13.5, 8.0, "Machine learning", fs=13, weight="bold", color=NAVY)
    box(ax, 0.3, 5.4, 3.2, 1.4, "Data", SKY); box(ax, 0.3, 3.2, 3.2, 1.4, "Rules\n(written by you)", CORAL)
    box(ax, 5.0, 4.2, 3.2, 1.6, "Computer", NAVY, weight="bold"); box(ax, 5.0, 1.2, 3.2, 1.4, "Answers", TEAL)
    arrow(ax, (3.5, 6.1), (5.0, 5.3)); arrow(ax, (3.5, 3.9), (5.0, 4.6)); arrow(ax, (6.6, 4.2), (6.6, 2.6))
    box(ax, 9.6, 5.4, 3.2, 1.4, "Data", SKY); box(ax, 9.6, 3.2, 3.2, 1.4, "Answers\n(labels)", TEAL)
    box(ax, 14.3, 4.2, 3.2, 1.6, "Learning\nalgorithm", NAVY, weight="bold"); box(ax, 14.3, 1.2, 3.2, 1.4, "Rules\n(the model!)", CORAL, weight="bold")
    arrow(ax, (12.8, 6.1), (14.3, 5.3)); arrow(ax, (12.8, 3.9), (14.3, 4.6)); arrow(ax, (15.9, 4.2), (15.9, 2.6))
    ax.plot([9.0, 9.0], [0.6, 8.0], color=GREY, ls=":", lw=1.5)
    hand(ax, 11.2, 1.6, "the computer writes\nthe rules for you", fs=13, color=PURPLE)
    return f


@fig("f01_spam_flow")
def _():
    return '''digraph G { rankdir=LR;
    a [label="Emails\\n(spam / ham)" fillcolor="#DCEEFB"]; b [label="Study the\\nproblem" fillcolor="#FFF1CC"];
    c [label="Train ML\\nalgorithm" fillcolor="#E8E3FF"]; d [label="Evaluate" fillcolor="#D7F5F2"];
    e [label="Launch!" fillcolor="#DDF2EA" shape=box style="rounded,filled,bold"]; g [label="Analyse\\nerrors" fillcolor="#FFE3E3"];
    a->b->c->d->e; d->g [label=" not good\\n enough"]; g->b [constraint=false];
    h [label="New data\\n(new spam tricks)" fillcolor="#FDDDEB"]; h->c [label=" retrain\\n automatically" style=dashed];}'''


@fig("f01_ai_nested")
def _():
    f, ax = plt.subplots(figsize=(6.4, 4.4)); ax.axis("off"); ax.set_aspect("equal")
    ax.set_xlim(-5.4, 5.4); ax.set_ylim(-3.8, 3.8)
    for r, c, t, y in [(3.7, SKY, "Artificial Intelligence", 3.05), (2.7, PURPLE, "Machine Learning", 2.05),
                       (1.75, CORAL, "Deep Learning", 1.1), (0.85, SUN, "LLMs &\nGenAI", 0)]:
        ax.add_patch(Ellipse((0, -3.7 + r), 2.6 * r, 2 * r, fc=SOFT[c], ec=c, lw=2.2))
        ax.text(0, -3.7 + 2 * r - 0.35, t, ha="center", va="top", fontsize=11.5, weight="bold", color=NAVY)
    ax.add_patch(Ellipse((3.3, 0.2), 4.0, 3.2, fc=SOFT[TEAL], ec=TEAL, lw=2.2, alpha=0.55, ls="--"))
    ax.text(4.3, 0.2, "Data\nScience", ha="center", va="center", fontsize=11.5, weight="bold", color=NAVY)
    return f


@fig("f01_taxonomy")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.12; ranksep=0.4;
    ml [label="Machine Learning" fillcolor="#1D3557" fontcolor="white" style="rounded,filled,bold"];
    s [label="Supervised\\n(labels given)" fillcolor="#DCEEFB"]; u [label="Unsupervised\\n(no labels)" fillcolor="#FFE3E3"];
    ss [label="Semi / Self-\\nsupervised" fillcolor="#E8E3FF"]; r [label="Reinforcement\\n(rewards)" fillcolor="#FFF1CC"];
    ml->{s u ss r};
    s1 [label="Regression\\n(predict a number)" fillcolor="#F2F8FE"]; s2 [label="Classification\\n(predict a category)" fillcolor="#F2F8FE"];
    u1 [label="Clustering" fillcolor="#FFF5F5"]; u2 [label="Dimensionality\\nreduction" fillcolor="#FFF5F5"]; u3 [label="Anomaly\\ndetection" fillcolor="#FFF5F5"]; u4 [label="Association\\nrules" fillcolor="#FFF5F5"];
    ss1 [label="Few labels +\\nmany unlabelled" fillcolor="#F5F2FF"]; ss2 [label="Labels made\\nfrom the data itself\\n(e.g. LLM pretraining)" fillcolor="#F5F2FF"];
    r1 [label="Games, robots,\\nRLHF for LLMs" fillcolor="#FFF9E6"];
    s->{s1 s2}; u->{u1 u2 u3 u4}; ss->{ss1 ss2}; r->r1; }'''


@fig("f01_supervised")
def _():
    rng = np.random.default_rng(1)
    f, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    x = rng.uniform(500, 2500, 40); y = 0.12 * x + rng.normal(0, 25, 40) + 40
    axs[0].scatter(x, y, s=28, color=SKY, ec=NAVY, lw=0.6, zorder=3)
    xx = np.linspace(500, 2500, 10); axs[0].plot(xx, 0.12 * xx + 40, color=CORAL)
    axs[0].scatter([1800], [0.12 * 1800 + 40], s=120, marker="*", color=SUN, ec=NAVY, zorder=4)
    axs[0].annotate("new flat: predict\n≈ ₹256 lakh", (1800, 256), (850, 300), fontsize=10, arrowprops=dict(arrowstyle="->", color=NAVY))
    axes_clean(axs[0], "area (sq ft)", "price (₹ lakh)", "Regression: output is a number")
    X, lab = scatter_blobs(40, ((1, 1), (3.5, 3.2)), 0.7, seed=3)
    for k, c, m in [(0, TEAL, "o"), (1, CORAL, "s")]:
        axs[1].scatter(*X[lab == k].T, s=30, color=c, ec=NAVY, lw=0.6, marker=m, label=["ham", "spam"][k], zorder=3)
    t = np.linspace(-1, 6, 10); axs[1].plot(t, 4.4 - t, color=NAVY, ls="--", label="decision boundary")
    axs[1].set_xlim(-1, 5.8); axs[1].set_ylim(-1, 5.5); axs[1].legend(loc="upper left")
    axes_clean(axs[1], "# of words like 'FREE!!!'", "# of links", "Classification: output is a category")
    f.tight_layout(); return f


@fig("f01_unsupervised")
def _():
    X, lab = scatter_blobs(45, ((0, 0), (4, 1), (1.5, 4)), 0.75, seed=5)
    f, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    axs[0].scatter(*X.T, s=26, color=GREY, ec=NAVY, lw=0.5); axes_clean(axs[0], "time on site", "money spent", "What we get: unlabelled points", ticks=False)
    for k, c in enumerate([SKY, CORAL, TEAL]):
        axs[1].scatter(*X[lab == k].T, s=26, color=c, ec=NAVY, lw=0.5)
    for (cx, cy), t in zip(((0, 0), (4, 1), (1.5, 4)), ["window\nshoppers", "big\nspenders", "loyal\nregulars"]):
        axs[1].text(cx, cy - 2.0 if cy < 2 else cy + 1.6, t, ha="center", fontsize=10, weight="bold", color=NAVY)
    axs[1].set_ylim(-3.3, 7.3); axs[0].set_ylim(-3.3, 7.3)
    axes_clean(axs[1], "time on site", "money spent", "What clustering finds: groups", ticks=False)
    f.tight_layout(); return f


@fig("f01_semi")
def _():
    X, lab = scatter_blobs(50, ((0, 0), (3.4, 2.6)), 0.8, seed=8)
    f, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.scatter(*X.T, s=22, color="#C9D1DC", ec="#8D99AE", lw=0.5, label="unlabelled (cheap)")
    ax.scatter(*X[[3, 12]].T, s=140, marker="^", color=SKY, ec=NAVY, label="labelled: cat", zorder=3)
    ax.scatter(*X[[60, 77]].T, s=140, marker="s", color=CORAL, ec=NAVY, label="labelled: dog", zorder=3)
    ax.legend(loc="upper left", fontsize=9); axes_clean(ax, "feature 1", "feature 2", "4 labels + 96 unlabelled points", ticks=False)
    return f


@fig("f01_rl")
def _():
    f, ax = canvas(8, 3.8, (0, 16), (-0.4, 7.2))
    box(ax, 0.8, 2.4, 4.4, 2.4, "Agent\n(the learner)", PURPLE, fs=13, weight="bold")
    box(ax, 10.8, 2.4, 4.4, 2.4, "Environment\n(game, robot world,\nmarket…)", TEAL, fs=12, weight="bold")
    arrow(ax, (5.2, 4.3), (10.8, 4.3), text="action  aₜ", fs=11, rad=-0.25, toff=(0, 0.95))
    arrow(ax, (10.8, 3.2), (5.2, 3.2), text="new state sₜ₊₁ + reward rₜ", fs=11, rad=-0.25, toff=(0, -1.25))
    hand(ax, 8, 6.6, "goal: pick actions that maximise total reward over time", fs=14, color=NAVY)
    return f


@fig("f01_batch_online")
def _():
    f, ax = canvas(9, 4.2, (0, 18), (0, 8.4))
    label(ax, 4.3, 8.0, "Batch (offline) learning", fs=12.5, weight="bold", color=NAVY)
    label(ax, 13.6, 8.0, "Online (incremental) learning", fs=12.5, weight="bold", color=NAVY)
    box(ax, 0.2, 5.2, 3.4, 1.6, "ALL the data\n(at once)", SKY); box(ax, 4.9, 5.2, 3.4, 1.6, "Train\n(hours/days)", PURPLE)
    box(ax, 2.6, 2.0, 3.4, 1.6, "Deploy;\nmodel is frozen", TEAL)
    arrow(ax, (3.6, 6.0), (4.9, 6.0)); arrow(ax, (6.6, 5.2), (5.0, 3.6))
    hand(ax, 4.3, 0.9, "new data? retrain from scratch", fs=13, color=CORAL)
    for i, x in enumerate([9.8, 11.4, 13.0, 14.6, 16.2]):
        box(ax, x, 5.6, 1.2, 1.0, f"b{i+1}", SKY, fs=10)
    hand(ax, 13.6, 7.1, "data arrives in a stream of mini-batches", fs=12, color=NAVY)
    box(ax, 11.6, 2.4, 4.2, 1.6, "Model keeps\nupdating", PURPLE)
    for x in [10.4, 12.0, 13.6, 15.2, 16.8]:
        arrow(ax, (x, 5.6), (13.7, 4.0), lw=1.1, color=GREY)
    hand(ax, 13.7, 1.1, "learning rate = how fast it\nforgets the old stuff", fs=12.5, color=CORAL)
    ax.plot([9.1, 9.1], [0.5, 8.0], color=GREY, ls=":")
    return f


@fig("f01_instance_model")
def _():
    X, lab = scatter_blobs(18, ((1, 1), (3.3, 3.0)), 0.7, seed=11)
    f, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax in axs:
        for k, c, m in [(0, TEAL, "o"), (1, CORAL, "s")]:
            ax.scatter(*X[lab == k].T, s=34, color=c, ec=NAVY, lw=0.6, marker=m, zorder=3)
        ax.set_xlim(-0.8, 5.6); ax.set_ylim(-0.8, 5.6)
    q = np.array([2.35, 2.2])
    d = np.linalg.norm(X - q, axis=1); nn_ = np.argsort(d)[:3]
    for i in nn_:
        axs[0].plot([q[0], X[i, 0]], [q[1], X[i, 1]], color=NAVY, lw=1, ls="--")
    axs[0].scatter(*q, s=180, marker="*", color=SUN, ec=NAVY, zorder=4)
    axs[0].add_patch(Circle(q, d[nn_[-1]] + 0.05, fill=False, ec=PURPLE, lw=1.5, ls=":"))
    axes_clean(axs[0], title="Instance-based: compare to stored\nexamples (3 nearest neighbours vote)", ticks=False)
    t = np.linspace(-1, 6, 5); axs[1].plot(t, 4.3 - t, color=PURPLE, lw=2.5)
    axs[1].scatter(*q, s=180, marker="*", color=SUN, ec=NAVY, zorder=4)
    axs[1].text(4.0, 4.45, "learned rule:\nx₁ + x₂ > 4.3 → square", fontsize=10, color=PURPLE, ha="center", va="bottom")
    axes_clean(axs[1], title="Model-based: learn a rule, throw\nthe examples away, apply the rule", ticks=False)
    f.tight_layout(); return f


@fig("f01_fitting")
def _():
    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(0, 1, 16)); y = np.sin(2 * np.pi * x) + rng.normal(0, 0.22, 16)
    xx = np.linspace(0, 1, 300)
    f, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, deg, t, c in zip(axs, [1, 4, 15], ["Underfitting (too simple)", "Just right", "Overfitting (memorised noise)"], [SKY, GREEN, CORAL]):
        p = np.polyfit(x, y, deg)
        ax.scatter(x, y, s=24, color=GREY, ec=NAVY, lw=0.5, zorder=3)
        ax.plot(xx, np.clip(np.polyval(p, xx), -2, 2), color=c)
        ax.plot(xx, np.sin(2 * np.pi * xx), color=NAVY, ls=":", lw=1.3)
        ax.set_ylim(-1.8, 1.8); axes_clean(ax, title=t, ticks=False)
    axs[0].text(0.02, -1.65, "dotted = the true pattern", fontsize=9, color=NAVY)
    f.tight_layout(); return f


@fig("f01_split")
def _():
    f, ax = canvas(10, 2.5, (0, 20), (-0.2, 4.6))
    box(ax, 0.2, 1.6, 12.6, 1.6, "Training set (≈70–80%)\nthe model learns from this", SKY, fs=11)
    box(ax, 13.0, 1.6, 3.3, 1.6, "Validation\n(≈10–15%)", SUN, fs=10.5)
    box(ax, 16.5, 1.6, 3.3, 1.6, "Test\n(≈10–15%)", CORAL, fs=10.5)
    hand(ax, 14.65, 0.7, "pick models &\nhyperparameters", fs=11, color=NAVY)
    hand(ax, 18.15, 0.7, "touch ONCE,\nat the very end", fs=11, color=CORAL)
    hand(ax, 6.5, 3.9, "whole labelled dataset, shuffled", fs=13, color=NAVY)
    return f


@fig("f01_lifecycle")
def _():
    f, ax = plt.subplots(figsize=(6.6, 5.2)); ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-4.1, 4.1)
    steps = ["Frame the\nproblem", "Get the\ndata", "Explore &\nvisualise", "Prepare\n(clean, features)", "Train & compare\nmodels", "Fine-tune", "Present &\nlaunch", "Monitor &\nmaintain"]
    cols = [SKY, CORAL, TEAL, PURPLE, SUN, GREEN, PINK, NAVY]
    n = len(steps); R = 3.1
    ang = [np.pi / 2 - 2 * np.pi * i / n for i in range(n)]
    for i, (s, a) in enumerate(zip(steps, ang)):
        x, y = R * np.cos(a), R * np.sin(a)
        box(ax, x - 1.15, y - 0.55, 2.3, 1.1, s, cols[i], fs=9.5)
        a2 = ang[(i + 1) % n]
        p1 = (R * np.cos(a - 0.2), R * np.sin(a - 0.2)); p2 = (R * np.cos(a2 + 0.2), R * np.sin(a2 + 0.2))
        arrow(ax, p1, p2, rad=-0.25, color=GREY)
    hand(ax, 0, 0.2, "It's a loop,\nnot a line!", fs=17, color=CORAL)
    return f


@fig("f01_timeline")
def _():
    ev = [(1950, "Turing\ntest"), (1957, "Perceptron"), (1959, "'machine\nlearning'\ncoined"),
          (1969, "Perceptron\nwinter"), (1986, "Backprop"), (1995, "SVMs,\nboosting"),
          (2001, "Random\nforests"), (2006, "Deep\nlearning\nrevival"), (2012, "AlexNet"),
          (2014, "GANs,\nseq2seq"), (2017, "Transformer"), (2018, "BERT,\nGPT"),
          (2020, "GPT-3"), (2022, "ChatGPT"), (2024, "Multimodal\nLLMs,\nagents")]
    n = len(ev)
    f, ax = canvas(10, 4.4, (-0.8, n - 0.2), (-0.3, 8.6))
    ax.plot([-0.5, n - 0.5], [4, 4], color=NAVY, lw=3)
    tracks = [1.0, -1.0, 2.3, -2.3]
    for i, (yr, t) in enumerate(ev):
        c = CYCLE[i % len(CYCLE)]
        h = tracks[i % 4]
        ax.plot([i, i], [4, 4 + h * 0.82], color=c, lw=1.5)
        ax.scatter([i], [4], s=46, color=c, ec=NAVY, zorder=3)
        if h > 0:
            ax.text(i, 4 + h * 0.85, f"{yr}\n{t}", ha="center", va="bottom", fontsize=7.6, color=NAVY, linespacing=1.12)
        else:
            ax.text(i, 4 + h * 0.85, f"{t}\n{yr}", ha="center", va="top", fontsize=7.6, color=NAVY, linespacing=1.12)
    hand(ax, n - 0.3, 0.0, "(evenly spaced, not to scale)", fs=10, color=GREY, ha="right")
    return f
