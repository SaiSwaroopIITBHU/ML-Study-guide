from figkit import *
from sklearn.metrics import precision_recall_curve, roc_curve, auc


def scores(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(size=n) < 0.3
    s = np.where(y, rng.normal(1.2, 1, n), rng.normal(-0.8, 1, n))
    return y.astype(int), s


@fig("f11_confusion")
def _():
    f, ax = canvas(6.8, 4.0, (0, 13.6), (0, 8))
    label(ax, 7.6, 7.5, "PREDICTED", fs=12, weight="bold", color=NAVY); label(ax, 0.6, 3.5, "ACTUAL", fs=12, weight="bold", color=NAVY, rotation=90)
    label(ax, 5.2, 6.8, "negative", fs=11); label(ax, 10.0, 6.8, "positive", fs=11)
    label(ax, 1.8, 5.0, "negative", fs=11); label(ax, 1.8, 2.2, "positive", fs=11)
    box(ax, 3.0, 3.8, 4.4, 2.6, "True Negative\n(TN)\ncorrectly ignored", TEAL, fs=11)
    box(ax, 7.8, 3.8, 4.4, 2.6, "False Positive\n(FP) Type I error\nfalse alarm", CORAL, fs=11)
    box(ax, 3.0, 0.9, 4.4, 2.6, "False Negative\n(FN) Type II error\nmissed it!", CORAL, fs=11)
    box(ax, 7.8, 0.9, 4.4, 2.6, "True Positive\n(TP)\ncorrectly caught", TEAL, fs=11)
    return f


@fig("f11_prec_recall_visual")
def _():
    rng = np.random.default_rng(3)
    f, ax = plt.subplots(figsize=(6.4, 3.6))
    pos = rng.uniform([0, 0], [10, 6], (40, 2)); y = (pos[:, 0] + 0.4 * pos[:, 1] > 7).astype(int)
    pred = (pos[:, 0] + 0.4 * pos[:, 1] + rng.normal(0, 1.2, 40) > 7.6).astype(int)
    for yy, pp, m in [(0, 0, "o"), (0, 1, "o"), (1, 0, "s"), (1, 1, "s")]:
        k = (y == yy) & (pred == pp)
        ax.scatter(*pos[k].T, s=70, marker=m, color=[SKY, CORAL][yy], ec=NAVY if pp else "none", lw=2.2 if pp else 0)
    ax.add_patch(Ellipse((8.6, 3.0), 3.6, 6.6, fill=False, ec=PURPLE, lw=2, ls="--"))
    tp = ((y == 1) & (pred == 1)).sum(); fp = ((y == 0) & (pred == 1)).sum(); fn = ((y == 1) & (pred == 0)).sum()
    ax.text(0.2, 6.55, f"squares = actually positive, outlined = predicted positive\nprecision = TP/(TP+FP) = {tp}/{tp+fp}   recall = TP/(TP+FN) = {tp}/{tp+fn}", fontsize=9.5, color=NAVY)
    ax.set_ylim(-0.5, 7.8); axes_clean(ax, title="Precision vs recall", ticks=False); ax.grid(False)
    return f


@fig("f11_threshold")
def _():
    rng = np.random.default_rng(5)
    f, ax = canvas(8, 2.8, (-4, 4.5), (0, 5.6))
    neg = rng.normal(-1, 0.9, 14); pos = rng.normal(1.2, 0.9, 10)
    for v in neg: ax.scatter(v, 2.6, s=70, color=SKY, ec=NAVY, zorder=3)
    for v in pos: ax.scatter(v, 3.4, s=70, color=CORAL, ec=NAVY, marker="s", zorder=3)
    ax.annotate("", (4.3, 1.8), (-3.9, 1.8), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.5)); ax.text(4.3, 1.35, "decision score", ha="right", fontsize=10)
    for t, c, n in [(-0.95, GREEN, "low threshold:\nhigh recall,\nlow precision"), (0.4, SUN, "default"), (1.6, PURPLE, "high threshold:\nhigh precision,\nlow recall")]:
        ax.plot([t, t], [1.9, 4.2], color=c, lw=2.4); ax.text(t, 4.35, n, ha="center", va="bottom", fontsize=9, color=c)
    ax.text(-3.9, 0.6, "everything right of a threshold is predicted positive", fontsize=10, color=GREY)
    return f


@fig("f11_pr_threshold")
def _():
    y, s = scores()
    p, r, t = precision_recall_curve(y, s)
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(t, p[:-1], color=CORAL, label="precision"); ax.plot(t, r[:-1], color=SKY, label="recall")
    i = np.argmax(p[:-1] >= 0.9); ax.axvline(t[i], color=GREY, ls=":"); ax.scatter([t[i]], [p[i]], color=CORAL, ec=NAVY, zorder=3); ax.scatter([t[i]], [r[i]], color=SKY, ec=NAVY, zorder=3)
    ax.text(t[i] + 0.1, 0.55, f"for 90% precision,\nrecall drops to {r[i]:.0%}", fontsize=9.5)
    ax.legend(loc="center left"); axes_clean(ax, "threshold", None, "Precision and recall vs threshold")
    return f


@fig("f11_pr_roc")
def _():
    y, s = scores(); y2, s2 = scores(seed=1); s2 = s2 * 0.6
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for (yy, ss), c, n in [((y, s), PURPLE, "model A"), ((y2, s2 + np.random.default_rng(2).normal(0, 0.8, len(s2))), SUN, "model B")]:
        fpr, tpr, _ = roc_curve(yy, ss); axs[0].plot(fpr, tpr, color=c, label=f"{n} (AUC = {auc(fpr, tpr):.2f})")
        p, r, _ = precision_recall_curve(yy, ss); axs[1].plot(r, p, color=c, label=n)
    axs[0].plot([0, 1], [0, 1], color=GREY, ls="--", label="random (0.50)"); axs[0].legend(fontsize=8.5, loc="lower right")
    axs[0].fill_between(*roc_curve(y, s)[:2], color=SOFT[PURPLE], alpha=0.6)
    axes_clean(axs[0], "false positive rate (1 − specificity)", "true positive rate (recall)", "ROC curve")
    axs[1].axhline(y.mean(), color=GREY, ls="--", label="random = positive rate"); axs[1].legend(fontsize=8.5)
    axes_clean(axs[1], "recall", "precision", "Precision–recall curve")
    f.tight_layout(); return f


@fig("f11_multiclass_cm")
def _():
    rng = np.random.default_rng(0)
    M = np.diag(rng.integers(520, 600, 10)).astype(float)
    for i, j, v in [(5, 3, 40), (3, 5, 28), (8, 3, 22), (9, 4, 35), (4, 9, 30), (7, 9, 26), (2, 8, 18), (8, 5, 20)]:
        M[i, j] = v
    M += rng.integers(0, 6, (10, 10)) * (1 - np.eye(10))
    R = M / M.sum(1, keepdims=True); np.fill_diagonal(R, 0)
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.7))
    axs[0].imshow(M, cmap="Blues"); axs[0].set_title("Counts (diagonal dominates)")
    im = axs[1].imshow(R * 100, cmap="Reds"); axs[1].set_title("Error rates, diagonal zeroed")
    for ax in axs:
        ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("predicted digit"); ax.set_ylabel("true digit"); ax.grid(False)
    for (i, j) in [(5, 3), (9, 4), (4, 9)]:
        axs[1].add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=NAVY, lw=2))
    f.tight_layout(); return f


@fig("f11_calibration")
def _():
    rng = np.random.default_rng(1)
    f, ax = plt.subplots(figsize=(4.8, 4.0))
    p = np.linspace(0.05, 0.95, 10)
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="perfectly calibrated")
    ax.plot(p, p + 0.15 * np.sin(np.pi * p) * np.sign(p - 0.5) * -1 + rng.normal(0, 0.015, 10), "-o", color=CORAL, ms=5, label="over-confident model")
    ax.plot(p, np.clip(p + rng.normal(0, 0.025, 10), 0, 1), "-o", color=TEAL, ms=5, label="well calibrated")
    ax.legend(fontsize=8.5); ax.set_aspect("equal")
    axes_clean(ax, "mean predicted probability", "fraction actually positive", "Reliability diagram")
    return f


@fig("f11_kfold")
def _():
    f, ax = canvas(7.6, 3.4, (0, 15.2), (0, 6.9))
    for k in range(5):
        y = 5.0 - k * 1.05
        label(ax, 0.9, y + 0.4, f"split {k+1}", fs=10)
        for j in range(5):
            c = CORAL if j == k else SKY
            box(ax, 2.0 + j * 2.1, y, 2.0, 0.8, "valid" if j == k else "train", c, fs=9.5, r=0.06)
        label(ax, 13.6, y + 0.4, f"score {k+1}", fs=10, color=CORAL)
    hand(ax, 7.4, 6.4, "5-fold cross-validation", fs=14, color=NAVY)
    hand(ax, 13.6, 0.35, "average ± std", fs=13, color=NAVY)
    return f


@fig("f11_cv_variants")
def _():
    f, ax = canvas(8, 3.3, (0, 16), (0, 6.6))
    hand(ax, 3.9, 6.2, "TimeSeriesSplit", fs=14, color=NAVY)
    for k in range(4):
        y = 5.0 - k * 1.1
        for j in range(6):
            c = SKY if j <= k else (CORAL if j == k + 1 else "#EEF2F7")
            box(ax, 0.3 + j * 1.25, y, 1.18, 0.8, "", c if c != "#EEF2F7" else GREY, fc=SOFT.get(c, "#F6F7F9"), r=0.05)
    hand(ax, 3.9, 0.3, "time →  (train on past, validate on next block)", fs=11, color=GREY)
    hand(ax, 12.2, 6.2, "GroupKFold", fs=14, color=NAVY)
    groups = [PURPLE, PURPLE, TEAL, TEAL, TEAL, SUN, SUN, GREEN]
    for k in range(4):
        y = 5.0 - k * 1.1
        for j, g in enumerate(groups):
            val = g == [PURPLE, TEAL, SUN, GREEN][k]
            box(ax, 8.6 + j * 0.92, y, 0.85, 0.8, "", CORAL if val else g, fc=SOFT[CORAL] if val else SOFT[g], r=0.05)
    hand(ax, 12.2, 0.3, "all rows of a patient/user stay in the same fold", fs=11, color=GREY)
    return f


@fig("f11_nested")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.25; ranksep=0.35;
    o [label="Outer loop (k=5): estimate generalisation\\nfor each outer fold" fillcolor="#FFE3E3"];
    i [label="Inner loop (k=3) on the outer-training part:\\ngrid / random search picks hyperparameters" fillcolor="#DCEEFB"];
    t [label="Refit best config on outer-training part,\\nscore on the outer-validation fold" fillcolor="#D7F5F2"];
    r [label="Average of 5 outer scores =\\nunbiased estimate of the tuning procedure" fillcolor="#FFF1CC"];
    o->i->t->r; t->o [label=" next outer fold" style=dashed constraint=false]; }'''


@fig("f11_grid_vs_random")
def _():
    rng = np.random.default_rng(2)
    f, axs = plt.subplots(1, 2, figsize=(7.8, 3.6))
    imp = lambda x: np.exp(-((x - 0.62) ** 2) / 0.008)
    for ax, (xs, ys), t in [(axs[0], np.meshgrid(np.linspace(0.1, 0.9, 3), np.linspace(0.1, 0.9, 3)), "Grid search (9 trials)"), (axs[1], (rng.uniform(0, 1, 9), rng.uniform(0, 1, 9)), "Random search (9 trials)")]:
        xs, ys = np.ravel(xs), np.ravel(ys)
        ax.scatter(xs, ys, s=60, color=PURPLE, ec=NAVY, zorder=3)
        xx = np.linspace(0, 1, 200); ax.fill_between(xx, -0.25, -0.25 + 0.2 * imp(xx), color=SOFT[CORAL], ec=CORAL)
        for x in xs: ax.plot([x, x], [-0.25, -0.05], color=PURPLE, lw=0.8)
        ax.text(0.02, -0.33, "important hyperparameter →", fontsize=9, color=CORAL)
        ax.set_xlim(0, 1); ax.set_ylim(-0.38, 1.02); axes_clean(ax, title=t, ticks=False); ax.set_ylabel("unimportant hyperparameter", fontsize=9)
    f.tight_layout(); return f


@fig("f11_fbeta")
def _():
    r = np.linspace(0.01, 1, 200); p = 0.6
    f, ax = plt.subplots(figsize=(5.8, 2.9))
    for b, c in [(0.5, CORAL), (1, PURPLE), (2, SKY)]:
        ax.plot(r, (1 + b ** 2) * p * r / (b ** 2 * p + r), color=c, label=f"F{b:g}")
    ax.axhline(p, color=GREY, ls=":"); ax.text(0.02, p + 0.02, "precision fixed at 0.6", fontsize=9)
    ax.legend(); axes_clean(ax, "recall", "score", "F-scores: β > 1 weighs recall more")
    return f
