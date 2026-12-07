from figkit import *
from scipy import stats


@fig("f19_gap")
def _():
    m = np.logspace(1, 4, 100)
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    tr = 0.08 + 0.12 * (1 - np.exp(-m / 600)); te = 0.08 + 0.12 + 1.8 / np.sqrt(m)
    ax.plot(m, tr, color=SKY, label="training error  ε̂(h)"); ax.plot(m, te, color=CORAL, label="generalisation error  ε(h)")
    ax.fill_between(m, tr, te, color=SOFT[PURPLE], alpha=0.8); ax.text(40, 0.33, "generalisation gap\n≈ O(√(complexity / m))", fontsize=10, color=PURPLE)
    ax.set_xscale("log"); ax.legend(); axes_clean(ax, "training set size m (log)", "error", "Training error converges to true error as m grows")
    return f


@fig("f19_hoeffding")
def _():
    rng = np.random.default_rng(0); phi = 0.3; m = np.arange(1, 501)
    f, ax = plt.subplots(figsize=(6.2, 2.9))
    for k in range(12):
        x = rng.uniform(size=500) < phi; ax.plot(m, np.cumsum(x) / m, lw=0.9, alpha=0.7)
    g = np.sqrt(np.log(2 / 0.05) / (2 * m)); ax.plot(m, phi + g, color=NAVY, ls="--", lw=1.6, label="Hoeffding 95% band"); ax.plot(m, phi - g, color=NAVY, ls="--", lw=1.6)
    ax.set_ylim(0, 0.7); ax.legend(); axes_clean(ax, "number of samples m", "estimated error rate", "Averages concentrate around the truth (φ = 0.3)")
    return f


@fig("f19_shatter")
def _():
    pts = np.array([[0, 0], [2, 0.3], [0.8, 1.8]])
    f, axs = plt.subplots(2, 4, figsize=(8.6, 3.8))
    for k, ax in enumerate(axs.ravel()):
        lab = [(k >> j) & 1 for j in range(3)]
        ax.scatter(*pts.T, s=90, c=[CORAL if l else SKY for l in lab], ec=NAVY, zorder=3)
        pos = pts[np.array(lab) == 1]; neg = pts[np.array(lab) == 0]
        if 0 < len(pos) < 3:
            from sklearn.svm import SVC
            clf = SVC(kernel="linear", C=1e4).fit(pts, lab); w = clf.coef_[0]; b = clf.intercept_[0]
            t = np.linspace(-0.8, 2.8, 2); ax.plot(t, -(w[0] * t + b) / w[1], color=PURPLE, lw=1.6)
        ax.set_xlim(-0.8, 2.8); ax.set_ylim(-0.8, 2.6); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    f.suptitle("All 8 labellings of 3 points can be separated by a line: lines in 2-D have VC dimension 3", fontsize=11, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f19_avoidable")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8, 3.0), sharey=True)
    for ax, vals, t in [(axs[0], [1, 8, 10], "Focus on BIAS"), (axs[1], [7.5, 8, 10], "Focus on VARIANCE")]:
        ax.bar(["human-level\n(≈ Bayes)", "training\nerror", "dev\nerror"], vals, color=[GREEN, SKY, CORAL], ec=NAVY)
        ax.annotate("", (1, vals[1]), (1, vals[0]), arrowprops=dict(arrowstyle="<->", color=NAVY)); ax.text(1.08, (vals[0] + vals[1]) / 2, f"avoidable\nbias {vals[1]-vals[0]:g}%", fontsize=9, va="center", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.annotate("", (2, vals[2]), (2, vals[1]), arrowprops=dict(arrowstyle="<->", color=NAVY)); ax.text(2.08, vals[2] + 0.35, f"variance {vals[2]-vals[1]:g}%", fontsize=9, ha="center", va="bottom")
        ax.set_ylim(0, 12.5); axes_clean(ax, ylabel="error %" if ax is axs[0] else None, title=t)
    f.tight_layout(); return f


@fig("f19_recipe")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.3; ranksep=0.3;
    a [label="High training error?\\n(vs human level)" shape=diamond style=filled fillcolor="#FFF1CC"];
    b [label="bigger model · train longer · better optimiser\\nmore/better features · less regularisation" fillcolor="#DCEEFB"];
    c [label="High dev error?\\n(vs training)" shape=diamond style=filled fillcolor="#FFF1CC"];
    d [label="more data · augmentation · regularisation\\nfewer features · simpler model · early stopping" fillcolor="#FFE3E3"];
    e [label="High test error?\\n(vs dev)" shape=diamond style=filled fillcolor="#FFF1CC"];
    g [label="overfit the dev set:\\nget a bigger / fresh dev set" fillcolor="#E8E3FF"];
    h [label="Done!  (monitor in production)" fillcolor="#DDF2EA" style="rounded,filled,bold"];
    a->b [label=" yes"]; b->a [style=dashed]; a->c [label=" no"]; c->d [label=" yes"]; d->c [style=dashed]; c->e [label=" no"]; e->g [label=" yes"]; e->h [label=" no"]; }'''


@fig("f19_error_analysis")
def _():
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    cats = ["blurry photo", "dog mislabelled\nas cat", "great cats\n(lion, tiger)", "wrong label\nin data", "Instagram\nfilters"]
    v = [61, 8, 43, 6, 12]
    ax.barh(cats, v, color=[CORAL, GREY, SUN, PURPLE, SKY], ec=NAVY); ax.invert_yaxis()
    for i, x in enumerate(v): ax.text(x + 1, i, f"{x}%", va="center", fontsize=9.5)
    axes_clean(ax, "% of 100 misclassified dev examples (can overlap)", title="Error analysis: where should effort go?")
    return f


@fig("f19_ceiling")
def _():
    f, ax = canvas(8, 3.2, (0, 16), (0, 6.4))
    comps = [("camera\nimage", None), ("background\nremoval", 85.1), ("face\ndetection", 91.0), ("eye / nose /\nmouth seg.", 95.0), ("logistic\nregression", 96.0)]
    for i, (n, acc) in enumerate(comps):
        box(ax, 0.2 + i * 3.2, 3.9, 2.6, 1.6, n, CYCLE[i], fs=10)
        if i: arrow(ax, (i * 3.2 - 0.4, 4.7), (0.2 + i * 3.2, 4.7))
    vals = [85, 85.1, 91.0, 95.0, 96.0]; labs = ["overall\nsystem", "+ perfect\nbackground", "+ perfect\nface det.", "+ perfect\nsegmentation", "+ perfect\neverything"]
    for i, (v, l) in enumerate(zip(vals, labs)):
        h = (v - 80) / 18 * 2.6; box(ax, 0.6 + i * 3.2, 0.5, 1.8, h, "", CORAL if i == 2 else SKY, r=0.05); label(ax, 1.5 + i * 3.2, 0.6 + h + 0.25, f"{v}%", fs=10)
        label(ax, 1.5 + i * 3.2, 0.2, l, fs=8.5, color=GREY, va="top")
    hand(ax, 8.0, 6.2, "ceiling analysis: plug in ground truth one stage at a time", fs=13, color=NAVY)
    return f


@fig("f19_mismatch")
def _():
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    labs = ["human", "train", "train-dev", "dev", "test"]; v = [1, 2, 2.5, 9, 9.4]
    ax.bar(labs, v, color=[GREEN, SKY, PURPLE, CORAL, SUN], ec=NAVY)
    for a, b, t in [(0, 1, "avoidable bias"), (1, 2, "variance"), (2, 3, "DATA MISMATCH"), (3, 4, "dev overfit")]:
        ax.annotate("", (b, v[b] + 0.4), (a, v[a] + 0.4), arrowprops=dict(arrowstyle="->", color=NAVY, connectionstyle="arc3,rad=-0.3"))
        ax.text((a + b) / 2, max(v[a], v[b]) + 1.3, t, ha="center", fontsize=9, color=CORAL if "MISMATCH" in t else NAVY)
    ax.set_ylim(0, 12.5); axes_clean(ax, ylabel="error %", title="Train-dev set separates variance from mismatch")
    return f


@fig("f19_drift")
def _():
    x = np.linspace(-4, 7, 300)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 2.9))
    axs[0].fill_between(x, stats.norm.pdf(x, 0, 1), color=SOFT[SKY], ec=SKY, lw=2, label="training data")
    axs[0].fill_between(x, stats.norm.pdf(x, 1.6, 1.3), color=SOFT[CORAL], ec=CORAL, lw=2, alpha=0.7, label="live data (month 6)")
    axs[0].legend(fontsize=8.5); axes_clean(axs[0], "feature value (e.g. transaction amount)", title="Data drift: P(x) changes")
    bins = ["<0", "0-1", "1-2", "2-3", ">3"]; e = np.array([0.5, 0.34, 0.135, 0.02, 0.005]); a = np.array([0.15, 0.3, 0.3, 0.17, 0.08])
    psi = ((a - e) * np.log(a / e)).sum()
    xx = np.arange(5); axs[1].bar(xx - 0.2, e, 0.4, color=SKY, ec=NAVY, label="expected"); axs[1].bar(xx + 0.2, a, 0.4, color=CORAL, ec=NAVY, label="actual")
    axs[1].set_xticks(xx); axs[1].set_xticklabels(bins); axs[1].legend(fontsize=8.5)
    axes_clean(axs[1], "bin", "share", f"PSI = Σ(a−e)·ln(a/e) = {psi:.2f}  (> 0.25: act!)")
    f.tight_layout(); return f


@fig("f19_ab")
def _():
    rng = np.random.default_rng(4)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 2.9))
    d = np.arange(1, 29); a = 0.050 + rng.normal(0, 0.003, 28); b = 0.054 + rng.normal(0, 0.003, 28)
    axs[0].plot(d, np.cumsum(a) / d, color=SKY, label="A: current model"); axs[0].plot(d, np.cumsum(b) / d, color=CORAL, label="B: new model")
    axs[0].legend(fontsize=9, loc="lower right"); axes_clean(axs[0], "day", "conversion rate", "Online A/B test")
    x = np.linspace(-0.01, 0.015, 300); se = 0.0015
    axs[1].plot(x, stats.norm.pdf(x, 0, se), color=GREY, label="if no real difference"); axs[1].axvline(0.004, color=CORAL, lw=2, label="observed lift")
    axs[1].fill_between(x[x > 0.004], stats.norm.pdf(x[x > 0.004], 0, se), color=SOFT[CORAL]); axs[1].legend(fontsize=8.5)
    axes_clean(axs[1], "difference in rate (B − A)", title=f"p ≈ {2*(1-stats.norm.cdf(0.004/se)):.3f}: significant", ticks=True)
    f.tight_layout(); return f


@fig("f19_mlops")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.3; ranksep=0.45;
    { rank=same; d; fs; t; r; } { rank=same; m; s; e; }
    d [label="data ingestion\\n& validation" fillcolor="#DCEEFB"]; fs [label="feature\\nstore" fillcolor="#DCEEFB" shape=cylinder];
    t [label="training pipeline\\n(versioned code,\\ndata, params)" fillcolor="#E8E3FF"]; r [label="model\\nregistry" fillcolor="#E8E3FF" shape=cylinder];
    e [label="evaluation gate\\n(offline metrics,\\nfairness, tests)" fillcolor="#FFF1CC"]; s [label="serving\\n(batch / API /\\nedge)" fillcolor="#D7F5F2"];
    m [label="monitoring\\n(drift, latency,\\nbusiness KPIs)" fillcolor="#FFE3E3"];
    d->fs->t->r; r->e; s->e [dir=back]; m->s [dir=back]; m->d [label=" trigger retraining" style=dashed]; }'''


@fig("f19_fairness")
def _():
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    metrics = ["approval rate", "true positive rate\n(equal opportunity)", "false positive rate"]
    g1 = [0.42, 0.81, 0.12]; g2 = [0.28, 0.63, 0.07]; x = np.arange(3)
    ax.bar(x - 0.2, g1, 0.4, color=SKY, ec=NAVY, label="group A"); ax.bar(x + 0.2, g2, 0.4, color=PURPLE, ec=NAVY, label="group B")
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9.5); ax.legend()
    axes_clean(ax, title="Audit: compare error rates across groups")
    return f
