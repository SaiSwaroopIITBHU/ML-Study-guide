from figkit import *


@fig("fd_axes")
def _():
    f, ax = canvas(7.4, 3.0, (0, 14.8), (0, 6))
    M = np.arange(1, 13).reshape(3, 4)
    grid(ax, M, 1.0, 1.0, cell=0.9, fs=11)
    ax.annotate("", (1.0 + 3.6 + 0.2, 3.9), (1.0 + 3.6 + 0.2, 1.0), arrowprops=dict(arrowstyle="<|-", color=CORAL, lw=2)); label(ax, 6.3, 2.4, "axis 0\n(down rows)", fs=10, color=CORAL)
    ax.annotate("", (1.0 + 3.6, 4.2), (1.0, 4.2), arrowprops=dict(arrowstyle="-|>", color=SKY, lw=2)); label(ax, 2.8, 4.7, "axis 1 (across columns)", fs=10, color=SKY)
    hand(ax, 11.2, 4.0, "a.sum(axis=0) → [15, 18, 21, 24]", fs=13, color=CORAL)
    hand(ax, 11.2, 2.6, "a.sum(axis=1) → [10, 26, 42]", fs=13, color=SKY)
    hand(ax, 11.2, 1.2, "a.shape → (3, 4)", fs=13, color=NAVY)
    return f


@fig("fd_loc_iloc")
def _():
    f, ax = canvas(8.4, 3.2, (0, 16.8), (0, 6.4))
    cols = ["name", "city", "score"]; idx = ["a", "b", "c", "d"]
    data = [["Asha", "Pune", "88"], ["Ben", "Delhi", "72"], ["Chen", "Pune", "95"], ["Dev", "Agra", "64"]]
    for j, c in enumerate(cols): box(ax, 1.2 + j * 2.2, 4.9, 2.1, 0.75, c, NAVY, fs=10)
    for i, (k, row) in enumerate(zip(idx, data)):
        label(ax, 0.7, 4.4 - i * 0.85, f"'{k}'  {i}", fs=9.5, color=GREY)
        for j, v in enumerate(row):
            hi = (i in (1, 2) and j in (0, 2))
            box(ax, 1.2 + j * 2.2, 4.0 - i * 0.85, 2.1, 0.75, v, CORAL if hi else GREY, fc=SOFT[CORAL] if hi else "white", fs=10)
    hand(ax, 12.4, 4.4, "df.loc[['b','c'], ['name','score']]\n(by LABEL)", fs=12, color=CORAL)
    hand(ax, 12.4, 2.6, "df.iloc[1:3, [0, 2]]\n(by POSITION, end excluded)", fs=12, color=PURPLE)
    hand(ax, 12.4, 1.0, "same cells!", fs=13, color=NAVY)
    return f


@fig("fd_groupby")
def _():
    f, ax = canvas(8.6, 3.2, (0, 17.2), (0, 6.4))
    rows = [("Pune", 88), ("Delhi", 72), ("Pune", 95), ("Agra", 64), ("Delhi", 80)]
    cmap = {"Pune": SKY, "Delhi": CORAL, "Agra": TEAL}
    for i, (c, v) in enumerate(rows): box(ax, 0.3, 4.9 - i * 0.95, 1.9, 0.8, c, cmap[c], fs=9.5); box(ax, 2.3, 4.9 - i * 0.95, 1.3, 0.8, str(v), cmap[c], fc="white", fs=9.5)
    label(ax, 2.0, 5.95, "split", fs=12, weight="bold")
    groups = {"Pune": [88, 95], "Delhi": [72, 80], "Agra": [64]}
    for i, (c, vs) in enumerate(groups.items()):
        y = 4.6 - i * 1.6
        box(ax, 5.6, y, 1.9, 0.8, c, cmap[c], fs=9.5); box(ax, 7.6, y, 2.0, 0.8, ", ".join(map(str, vs)), cmap[c], fc="white", fs=9.5)
        box(ax, 11.6, y, 1.9, 0.8, c, cmap[c], fs=9.5); box(ax, 13.6, y, 1.6, 0.8, f"{np.mean(vs):g}", cmap[c], fc="white", fs=10, weight="bold")
        arrow(ax, (9.6, y + 0.4), (11.6, y + 0.4), color=GREY, text="mean", fs=9, toff=(0, 0.3))
    label(ax, 7.6, 5.95, "apply", fs=12, weight="bold"); label(ax, 13.4, 5.95, "combine", fs=12, weight="bold")
    hand(ax, 8.6, 0.25, "df.groupby('city')['score'].mean()", fs=13, color=NAVY)
    return f


@fig("fd_joins")
def _():
    f, axs = plt.subplots(1, 4, figsize=(9.0, 2.3))
    for ax, (t, fl, fm, fr) in zip(axs, [("inner", 0, 1, 0), ("left", 1, 1, 0), ("right", 0, 1, 1), ("outer", 1, 1, 1)]):
        for cx, c in [(-0.45, SKY), (0.45, CORAL)]: ax.add_patch(Circle((cx, 0), 0.75, fill=False, ec=c, lw=2))
        xx, yy = np.meshgrid(np.linspace(-1.3, 1.3, 300), np.linspace(-0.9, 0.9, 300))
        inl = (xx + 0.45) ** 2 + yy ** 2 < 0.5625; inr = (xx - 0.45) ** 2 + yy ** 2 < 0.5625
        M = (inl & ~inr) * fl + (inl & inr) * fm + (inr & ~inl) * fr
        ax.imshow(np.ma.masked_where(M == 0, M), extent=(-1.3, 1.3, -0.9, 0.9), cmap=matplotlib.colors.ListedColormap([SOFT[PURPLE]]), origin="lower")
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"how='{t}'", fontsize=10.5)
    f.suptitle("pd.merge(left, right, on='id', how=…)", fontsize=11, color=NAVY)
    f.tight_layout(); return f


@fig("fd_plot_anatomy")
def _():
    f, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.linspace(0, 10, 100); ax.plot(x, np.sin(x), color=SKY, label="sin(x)"); ax.plot(x, np.cos(x), color=CORAL, ls="--", label="cos(x)")
    ax.set_title("Title  (ax.set_title)"); ax.set_xlabel("x label  (ax.set_xlabel)"); ax.set_ylabel("y label"); ax.legend(loc="upper right")
    ax.annotate("line  (ax.plot)", (2.5, np.sin(2.5)), (3.3, 0.95), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    ax.annotate("legend", (8.6, 0.95), (6.4, 0.55), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    ax.annotate("tick labels", (0, -1.0), (0.6, -0.6), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    ax.text(9.8, -1.25, "the whole box = Axes; the canvas = Figure", fontsize=9, ha="right", color=GREY)
    return f
