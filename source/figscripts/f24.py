from figkit import *


def cell(ax, x, y, t="h", c=PURPLE, w=1.3, h=1.0, fs=11):
    box(ax, x - w / 2, y - h / 2, w, h, t, c, fs=fs)


@fig("f24_unroll")
def _():
    f, ax = canvas(8.6, 3.2, (0, 17.2), (0, 6.4))
    cell(ax, 1.6, 3.2, "RNN"); arrow(ax, (1.6, 1.3), (1.6, 2.7)); arrow(ax, (1.6, 3.7), (1.6, 5.1))
    label(ax, 1.6, 1.0, "xₜ", fs=12); label(ax, 1.6, 5.5, "yₜ", fs=12)
    ax.add_patch(FancyArrowPatch((2.25, 3.4), (2.25, 2.95), connectionstyle="arc3,rad=-2.2", arrowstyle="-|>", mutation_scale=12, color=CORAL, lw=1.6))
    label(ax, 3.4, 3.2, "=", fs=20)
    for t in range(4):
        x = 5.4 + t * 3.0; cell(ax, x, 3.2, "RNN")
        arrow(ax, (x, 1.3), (x, 2.7)); arrow(ax, (x, 3.7), (x, 5.1))
        label(ax, x, 5.5, ["y₍ₜ₋₁₎", "yₜ", "y₍ₜ₊₁₎", "y₍ₜ₊₂₎"][t], fs=11)
        if t < 3: arrow(ax, (x + 0.65, 3.2), (x + 2.35, 3.2), color=CORAL, text="h", fs=10, toff=(0, 0.3))
    for t, s in enumerate(["x₍ₜ₋₁₎", "xₜ", "x₍ₜ₊₁₎", "x₍ₜ₊₂₎"]): label(ax, 5.4 + t * 3.0, 1.0, s, fs=11)
    hand(ax, 10, 0.25, "same weights at every time step (unrolled through time)", fs=12, color=NAVY)
    return f


@fig("f24_io_types")
def _():
    f, axs = plt.subplots(1, 4, figsize=(9.6, 2.9))
    cfg = [("seq → seq\n(forecasting)", [1, 1, 1, 1], [1, 1, 1, 1]), ("seq → vector\n(sentiment)", [1, 1, 1, 1], [0, 0, 0, 1]), ("vector → seq\n(captioning)", [1, 0, 0, 0], [1, 1, 1, 1]), ("encoder → decoder\n(translation)", [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1])]
    for ax, (t, ins, outs) in zip(axs, cfg):
        ax.axis("off"); n = len(ins); ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.6, 2.8)
        for i in range(n):
            c = PURPLE if (len(ins) < 6 or i < 3) else CORAL
            ax.add_patch(FancyBboxPatch((i - 0.3, 0.9), 0.6, 0.6, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[c], ec=c, lw=1.4))
            if ins[i]: ax.annotate("", (i, 0.9), (i, 0.2), arrowprops=dict(arrowstyle="-|>", color=SKY)); ax.scatter([i], [0.1], s=25, color=SKY)
            if outs[i]: ax.annotate("", (i, 2.2), (i, 1.5), arrowprops=dict(arrowstyle="-|>", color=TEAL)); ax.scatter([i], [2.3], s=25, color=TEAL)
            if i < n - 1: ax.annotate("", (i + 0.7, 1.2), (i + 0.3, 1.2), arrowprops=dict(arrowstyle="-|>", color=GREY))
        ax.set_title(t, fontsize=10)
    f.tight_layout(); return f


def series(n=1000, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(n)
    return 10 + 0.01 * t + 3 * np.sin(2 * np.pi * t / 7) + 2 * np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.8, n)


@fig("f24_forecast")
def _():
    y = series(); t = np.arange(len(y))
    f, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(t[850:950], y[850:950], color=GREY, label="history")
    ax.plot(t[950:970], y[950:970], color=NAVY, lw=2, label="truth")
    ax.plot(t[950:970], y[943:963], color=SUN, ls="--", lw=2, label="naive: same as last week")
    ax.plot(t[950:970], y[950:970] + np.random.default_rng(2).normal(0, 0.6, 20), color=CORAL, lw=2, label="RNN forecast (illustrative)")
    ax.axvline(949.5, color=GREY, ls=":"); ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    axes_clean(ax, "day", "riders (thousands)", "Forecasting a series with weekly seasonality")
    return f


@fig("f24_bptt")
def _():
    f, ax = canvas(8.6, 3.0, (0, 17.2), (0, 6))
    for t in range(5):
        x = 1.6 + t * 3.3; cell(ax, x, 3.0)
        arrow(ax, (x, 1.1), (x, 2.5), color=GREEN); label(ax, x, 0.8, f"x{t+1}", fs=10)
        if t < 4: arrow(ax, (x + 0.65, 3.25), (x + 2.65, 3.25), color=GREEN); arrow(ax, (x + 2.65, 2.75), (x + 0.65, 2.75), color=CORAL)
        if t >= 2:
            box(ax, x - 0.5, 4.6, 1.0, 0.7, f"L{t+1}", NAVY, fs=9.5); arrow(ax, (x, 3.5), (x, 4.6), color=GREEN); arrow(ax, (x + 0.25, 4.6), (x + 0.25, 3.5), color=CORAL)
    hand(ax, 8.6, 5.75, "forward through time (green), gradients flow back through time (red)", fs=12, color=NAVY)
    return f


@fig("f24_vanishing_time")
def _():
    f, ax = plt.subplots(figsize=(6.0, 2.9)); k = np.arange(0, 60)
    for w, c, l in [(0.9, CORAL, "|w·φ′| = 0.9: vanishes"), (1.0, GREY, "= 1.0"), (1.1, PURPLE, "= 1.1: explodes")]:
        ax.plot(k, w ** k, color=c, label=l)
    ax.plot(k, np.ones_like(k) * 0.97 ** (k * 0.05), color=TEAL, lw=2.6, label="LSTM cell state (forget gate ≈ 1)")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1e3); ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); axes_clean(ax, "time steps back", "gradient factor", "Why plain RNNs forget the distant past")
    return f


@fig("f24_lstm")
def _():
    f, ax = canvas(8.8, 4.2, (0, 17.6), (0, 8.4))
    ax.add_patch(FancyBboxPatch((2.0, 0.9), 13.2, 6.2, boxstyle="round,pad=0,rounding_size=0.4", fc="#F7F9FC", ec=NAVY, lw=1.6))
    ax.plot([0.5, 17.0], [6.3, 6.3], color=SUN, lw=4, zorder=1); label(ax, 0.9, 6.75, "c₍ₜ₋₁₎", fs=11); label(ax, 16.6, 6.75, "cₜ", fs=11)
    ax.plot([0.5, 3.0], [1.6, 1.6], color=PURPLE, lw=2.2); label(ax, 0.9, 1.15, "h₍ₜ₋₁₎", fs=11)
    ax.plot([3.0, 3.0], [0.0, 1.6], color=SKY, lw=2.2); label(ax, 3.0, -0.25 + 0.4, "xₜ", fs=11)
    ax.plot([3.0, 12.0], [1.6, 1.6], color=PURPLE, lw=2.2)
    gates = [(4.2, "σ", "forget\ngate f", CORAL), (6.8, "σ", "input\ngate i", TEAL), (9.0, "tanh", "candidate\ng", SKY), (11.6, "σ", "output\ngate o", PURPLE)]
    for x, fn, n, c in gates:
        box(ax, x - 0.7, 2.6, 1.4, 0.9, fn, c, fs=11, weight="bold"); ax.plot([x, x], [1.6, 2.6], color=GREY, lw=1.5); label(ax, x + 0.8, 2.2, n, fs=9, color=c, ha="left")
    for x, y, t in [(4.2, 6.3, "×"), (7.9, 4.7, "×"), (7.9, 6.3, "+"), (13.6, 3.3, "×")]:
        ax.add_patch(Circle((x, y), 0.38, fc="white", ec=NAVY, lw=1.5, zorder=3)); label(ax, x, y, t, fs=13, zorder=4)
    ax.plot([4.2, 4.2], [3.5, 5.92], color=CORAL, lw=2); ax.plot([6.8, 6.8, 7.52], [3.5, 4.7, 4.7], color=TEAL, lw=2); ax.plot([9.0, 9.0, 8.28], [3.5, 4.7, 4.7], color=SKY, lw=2)
    ax.plot([7.9, 7.9], [5.08, 5.92], color=NAVY, lw=2)
    box(ax, 13.0, 4.6, 1.2, 0.8, "tanh", SUN, fs=10); ax.plot([13.6, 13.6], [6.3, 5.4], color=SUN, lw=2); ax.plot([13.6, 13.6], [4.6, 3.68], color=SUN, lw=2)
    ax.plot([11.6, 11.6, 13.22], [3.5, 3.3, 3.3], color=PURPLE, lw=2); ax.plot([13.98, 17.0], [3.3, 3.3], color=PURPLE, lw=2.2); label(ax, 16.6, 2.85, "hₜ", fs=11)
    ax.plot([15.6, 15.6], [3.3, 7.9], color=PURPLE, lw=2.2); label(ax, 15.95, 8.0, "yₜ", fs=11)
    hand(ax, 9.0, 7.75, "cell state: the long-term memory 'conveyor belt'", fs=12.5, color=SUN)
    return f


@fig("f24_gru")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.25; ranksep=0.4;
    hp [label="h(t−1)" shape=ellipse fillcolor="#E8E3FF"]; x [label="x(t)" shape=ellipse fillcolor="#DCEEFB"];
    z [label="update gate z\\nσ(…)" fillcolor="#D7F5F2"]; r [label="reset gate r\\nσ(…)" fillcolor="#FFE3E3"];
    g [label="candidate g\\ntanh(W x + U (r ⊙ h))" fillcolor="#FFF1CC"];
    h [label="h(t) = z ⊙ h(t−1)\\n+ (1 − z) ⊙ g" fillcolor="#E8E3FF" style="rounded,filled,bold"];
    {hp x}->z; {hp x}->r; r->g; x->g; hp->g; z->h; g->h; hp->h [style=dashed]; }'''


@fig("f24_bidir_stack")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    ax = axs[0]; ax.axis("off"); ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.6, 4)
    for t in range(5):
        for y, c in [(1.2, SKY), (2.4, CORAL)]: ax.add_patch(FancyBboxPatch((t - 0.3, y - 0.3), 0.6, 0.6, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[c], ec=c))
        ax.annotate("", (t, 0.9), (t, 0.2), arrowprops=dict(arrowstyle="-|>", color=GREY)); ax.text(t, -0.1, ["I", "love", "this", "film", "!"][t], ha="center", fontsize=9.5)
        ax.annotate("", (t, 3.5), (t, 2.7), arrowprops=dict(arrowstyle="-|>", color=TEAL))
        if t < 4:
            ax.annotate("", (t + 0.7, 1.2), (t + 0.3, 1.2), arrowprops=dict(arrowstyle="-|>", color=SKY)); ax.annotate("", (t + 0.3, 2.4), (t + 0.7, 2.4), arrowprops=dict(arrowstyle="-|>", color=CORAL))
    ax.set_title("Bidirectional: forward (blue) + backward (red)", fontsize=10.5)
    ax = axs[1]; ax.axis("off"); ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.6, 4)
    for t in range(5):
        for l, c in enumerate([SKY, PURPLE, CORAL]):
            y = 0.8 + l * 1.0; ax.add_patch(FancyBboxPatch((t - 0.3, y - 0.3), 0.6, 0.6, boxstyle="round,pad=0,rounding_size=0.08", fc=SOFT[c], ec=c))
            if t < 4: ax.annotate("", (t + 0.7, y), (t + 0.3, y), arrowprops=dict(arrowstyle="-|>", color=c))
            if l < 2: ax.annotate("", (t, y + 0.7), (t, y + 0.3), arrowprops=dict(arrowstyle="-|>", color=GREY))
    ax.set_title("Deep (stacked) RNN: 3 recurrent layers", fontsize=10.5)
    f.tight_layout(); return f


@fig("f24_seq2seq")
def _():
    f, ax = canvas(9.0, 3.6, (0, 18), (0, 7.2))
    src = ["I", "drink", "milk"]; tgt = ["<sos>", "Je", "bois", "du", "lait"]; out = ["Je", "bois", "du", "lait", "<eos>"]
    for i, w in enumerate(src):
        x = 1.2 + i * 2.2; cell(ax, x, 3.4, "enc", SKY); arrow(ax, (x, 1.6), (x, 2.9)); label(ax, x, 1.2, w, fs=11)
        if i < 2: arrow(ax, (x + 0.65, 3.4), (x + 1.55, 3.4), color=SKY)
    arrow(ax, (6.25, 3.4), (7.6, 3.4), color=NAVY, lw=2.2, text="context\nvector", fs=9.5, toff=(0, 0.7))
    for i, (w, o) in enumerate(zip(tgt, out)):
        x = 8.3 + i * 2.1; cell(ax, x, 3.4, "dec", CORAL); arrow(ax, (x, 1.6), (x, 2.9)); label(ax, x, 1.2, w, fs=10.5, color=GREY)
        arrow(ax, (x, 3.9), (x, 5.2)); label(ax, x, 5.6, o, fs=11, weight="bold")
        if i < 4: arrow(ax, (x + 0.65, 3.4), (x + 1.45, 3.4), color=CORAL)
    hand(ax, 3.4, 6.5, "encoder reads the whole sentence", fs=12, color=SKY)
    hand(ax, 12.5, 0.4, "teacher forcing: during training the decoder gets the TRUE previous word", fs=11.5, color=GREY)
    return f


@fig("f24_beam")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.12; ranksep=0.5;
    node [fontsize=12];
    s [label="<sos>" fillcolor="#FFF8E7"];
    a [label="Je  0.6" fillcolor="#D7F5F2"]; b [label="Moi  0.3" fillcolor="#D7F5F2"]; c [label="J'  0.1" fillcolor="#F1F4F9" fontcolor="#8D99AE"];
    a1 [label="bois  0.42" fillcolor="#D7F5F2"]; a2 [label="suis  0.12" fillcolor="#F1F4F9" fontcolor="#8D99AE"]; b1 [label="je  0.21" fillcolor="#D7F5F2"]; b2 [label="aime  0.06" fillcolor="#F1F4F9" fontcolor="#8D99AE"];
    s->a; s->b; s->c [color="#C9D1DC"]; a->a1; a->a2 [color="#C9D1DC"]; b->b1; b->b2 [color="#C9D1DC"];
    n [label="beam width k = 2:\\nkeep the 2 best partial\\nsentences at each step\\n(scores = product of probs)" shape=note fillcolor="white"]; a1->n [style=invis]; }'''


@fig("f24_wavenet")
def _():
    f, ax = canvas(8.4, 3.2, (0, 16.8), (0, 6.4))
    n = 16; xs = np.linspace(0.6, 16.2, n)
    for l, d in enumerate([1, 2, 4, 8]):
        y = 0.8 + l * 1.3
        for i, x in enumerate(xs): ax.add_patch(Circle((x, y), 0.18, fc=SOFT[[SKY, PURPLE, TEAL, CORAL][l]], ec=[SKY, PURPLE, TEAL, CORAL][l], lw=1.2))
        label(ax, 0.1, y + 0.65, ["input", "dilation 1", "dilation 2", "dilation 4"][l], fs=9, ha="left", color=GREY)
    def link(i, l, d):
        ax.plot([xs[i], xs[i]], [0.8 + l * 1.3 + 0.18, 0.8 + (l + 1) * 1.3 - 0.18], color=NAVY, lw=1.4); ax.plot([xs[i - d], xs[i]], [0.8 + l * 1.3 + 0.18, 0.8 + (l + 1) * 1.3 - 0.18], color=NAVY, lw=1.4)
    edges = []
    def rec(i, l):
        if l == 0: return
        d = [1, 2, 4, 8][l - 1]; edges.append((i, l - 1, d)); rec(i, l - 1); rec(i - d, l - 1)
    rec(15, 3)
    for i, l, d in set(edges):
        if i - d >= 0: link(i, l, d)
    hand(ax, 8.4, 6.1, "dilated causal convolutions: receptive field doubles each layer", fs=12, color=NAVY)
    return f


@fig("f24_temperature")
def _():
    f, axs = plt.subplots(1, 3, figsize=(8.8, 2.6), sharey=True)
    logits = np.array([2.0, 1.4, 0.8, 0.2, -0.5]); words = ["the", "a", "my", "one", "zebra"]
    for ax, T in zip(axs, [0.3, 1.0, 2.5]):
        p = np.exp(logits / T); p /= p.sum(); ax.bar(words, p, color=[CORAL, SKY, TEAL, PURPLE, SUN], ec=NAVY); axes_clean(ax, title=f"temperature T = {T}")
    axs[0].set_ylabel("probability")
    f.tight_layout(); return f
