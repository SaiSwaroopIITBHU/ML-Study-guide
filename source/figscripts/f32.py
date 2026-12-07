from figkit import *

# CS229 style 4x3 grid world
W, H = 4, 3
WALL = (1, 1); TERM = {(3, 2): 1.0, (3, 1): -1.0}
ACTS = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
PERP = {"N": "EW", "S": "EW", "E": "NS", "W": "NS"}


def states():
    return [(x, y) for x in range(W) for y in range(H) if (x, y) != WALL]


def move(s, a):
    nx, ny = s[0] + ACTS[a][0], s[1] + ACTS[a][1]
    if not (0 <= nx < W and 0 <= ny < H) or (nx, ny) == WALL: return s
    return (nx, ny)


def trans(s, a):
    out = [(0.8, move(s, a))] + [(0.1, move(s, p)) for p in PERP[a]]
    return out


def value_iteration(gamma=0.99, r=-0.02, iters=60, keep=None):
    V = {s: 0.0 for s in states()}; hist = []
    for k in range(iters):
        V2 = {}
        for s in states():
            if s in TERM: V2[s] = TERM[s]; continue
            V2[s] = r + gamma * max(sum(p * V[s2] for p, s2 in trans(s, a)) for a in ACTS)
        V = V2; hist.append(dict(V))
    pol = {s: max(ACTS, key=lambda a: sum(p * V[s2] for p, s2 in trans(s, a))) for s in states() if s not in TERM}
    return V, pol, hist


def draw_grid(ax, V=None, pol=None, title=""):
    for s in [(x, y) for x in range(W) for y in range(H)]:
        x, y = s
        if s == WALL: fc = "#5C677D"
        elif s in TERM: fc = SOFT[GREEN] if TERM[s] > 0 else SOFT[CORAL]
        else:
            v = 0 if V is None else V[s]; fc = plt.cm.RdYlGn(0.5 + 0.5 * v)
        ax.add_patch(Rectangle((x, y), 1, 1, fc=fc, ec="white", lw=3))
        if s in TERM: ax.text(x + 0.5, y + 0.5, f"{TERM[s]:+g}", ha="center", va="center", fontsize=13, weight="bold")
        elif s != WALL:
            if V is not None: ax.text(x + 0.5, y + 0.25, f"{V[s]:.2f}", ha="center", va="center", fontsize=9.5)
            if pol is not None:
                dx, dy = ACTS[pol[s]]; ax.annotate("", (x + 0.5 + 0.28 * dx, y + 0.6 + 0.28 * dy), (x + 0.5 - 0.15 * dx, y + 0.6 - 0.15 * dy), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10.5)


@fig("f32_loop")
def _():
    f, ax = canvas(8.2, 3.4, (0, 16.4), (0, 6.8))
    box(ax, 0.5, 2.3, 4.4, 2.4, "Agent\npolicy π(a | s)", PURPLE, fs=13, weight="bold")
    box(ax, 11.4, 2.3, 4.6, 2.4, "Environment\nP(s′ | s, a), R", TEAL, fs=13, weight="bold")
    arrow(ax, (4.9, 4.2), (11.4, 4.2), text="action aₜ", fs=11, rad=-0.25, toff=(0, 0.95))
    arrow(ax, (11.4, 2.8), (4.9, 2.8), text="state sₜ₊₁, reward rₜ₊₁", fs=11, rad=-0.25, toff=(0, -0.95))
    hand(ax, 8.2, 6.5, "maximise expected discounted return  r₀ + γ r₁ + γ² r₂ + …", fs=13, color=NAVY)
    return f


@fig("f32_grid")
def _():
    f, ax = plt.subplots(figsize=(5.2, 3.9))
    draw_grid(ax, title="CS229's 4×3 grid world")
    ax.text(0.5, 0.5, "start", ha="center", va="center", fontsize=10, weight="bold")
    ax.annotate("", (0.5, 1.95), (0.5, 0.75), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2)); ax.text(0.62, 1.35, "0.8", fontsize=9, color=PURPLE)
    ax.annotate("", (1.0, 0.5), (0.7, 0.5), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4)); ax.text(0.78, 0.6, "0.1", fontsize=8.5, color=GREY)
    ax.text(1.5, 1.5, "wall", ha="center", va="center", color="white", fontsize=10)
    ax.text(2.0, -0.35, "try to go N: 80% go N, 10% slip E, 10% slip W; each step costs 0.02", ha="center", fontsize=9, color=NAVY)
    ax.set_ylim(-0.6, 3)
    return f


@fig("f32_value_iter")
def _():
    V, pol, hist = value_iteration()
    f, axs = plt.subplots(1, 4, figsize=(9.6, 2.6))
    for ax, k in zip(axs, [0, 2, 6, 59]): draw_grid(ax, hist[k], None, f"after {k+1} iteration{'s' if k else ''}")
    f.tight_layout(); return f


@fig("f32_policy")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))
    V, pol, _ = value_iteration(r=-0.02); draw_grid(axs[0], V, pol, "living cost −0.02: careful route\n(avoids the −1 square)")
    V, pol, _ = value_iteration(r=-0.6); draw_grid(axs[1], V, pol, "living cost −0.6: rushes to finish,\neven risking −1")
    f.tight_layout(); return f


@fig("f32_bellman")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.25; ranksep=0.4;
    s [label="state s\\nV(s) = ?" shape=circle fillcolor="#E8E3FF" style="filled,bold"];
    a1 [label="action a₁" shape=point width=0.15]; a2 [label="action a₂" shape=point width=0.15];
    s1 [label="s′₁\\nV(s′₁)" shape=circle fillcolor="#D7F5F2"]; s2 [label="s′₂\\nV(s′₂)" shape=circle fillcolor="#D7F5F2"]; s3 [label="s′₃\\nV(s′₃)" shape=circle fillcolor="#D7F5F2"]; s4 [label="s′₄" shape=circle fillcolor="#D7F5F2"];
    s->a1 [label=" max over actions"]; s->a2; a1->s1 [label="0.8 "]; a1->s2 [label=" 0.2"]; a2->s3 [label="0.5"]; a2->s4 [label="0.5"];
    n [label="V*(s) = R(s) + γ · max_a Σ P(s′|s,a) V*(s′)" shape=note fillcolor="#FFF1CC" fontsize=15]; s4->n [style=invis]; }'''


@fig("f32_discount")
def _():
    t = np.arange(0, 40)
    f, ax = plt.subplots(figsize=(6.0, 2.8))
    for g, c in [(0.5, CORAL), (0.9, PURPLE), (0.99, TEAL)]: ax.plot(t, g ** t, "-o", ms=3, color=c, label=f"γ = {g}")
    ax.legend(); axes_clean(ax, "steps into the future", "weight of a reward", "Discounting: rewards now beat rewards later")
    return f


@fig("f32_bandit")
def _():
    rng = np.random.default_rng(0); true = np.array([0.2, 0.5, 0.35, 0.65, 0.3]); T = 2000
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    for eps, c in [(0.0, GREY), (0.01, SKY), (0.1, CORAL)]:
        avg = np.zeros(T)
        for run in range(80):
            Q = np.zeros(5); N = np.zeros(5); rs = []
            for t in range(T):
                a = rng.integers(5) if rng.uniform() < eps else int(np.argmax(Q + rng.uniform(0, 1e-6, 5)))
                r = float(rng.uniform() < true[a]); N[a] += 1; Q[a] += (r - Q[a]) / N[a]; rs.append(r)
            avg += np.cumsum(rs) / np.arange(1, T + 1)
        ax.plot(avg / 80, color=c, label=f"ε = {eps}")
    ax.axhline(0.65, color=GREEN, ls="--"); ax.text(1200, 0.62, "best arm", color=GREEN, fontsize=9.5)
    ax.legend(); axes_clean(ax, "pulls", "average reward", "Explore vs exploit on a 5-armed bandit")
    return f


@fig("f32_qlearning")
def _():
    rng = np.random.default_rng(1)
    Q = {(s, a): 0.0 for s in states() for a in ACTS}; rets = []
    for ep in range(1500):
        s = (0, 0); G = 0; disc = 1
        for t in range(60):
            if s in TERM: G += disc * TERM[s]; break
            a = rng.choice(list(ACTS)) if rng.uniform() < 0.15 else max(ACTS, key=lambda a: Q[(s, a)])
            ps, nxt = zip(*trans(s, a)); s2 = nxt[rng.choice(3, p=ps)]
            target = -0.02 + 0.99 * (TERM[s2] if s2 in TERM else max(Q[(s2, b)] for b in ACTS))
            Q[(s, a)] += 0.1 * (target - Q[(s, a)]); G += disc * -0.02; disc *= 0.99; s = s2
        rets.append(G)
    f, ax = plt.subplots(figsize=(6.0, 2.8)); r = np.convolve(rets, np.ones(50) / 50, "valid")
    ax.plot(r, color=PURPLE); axes_clean(ax, "episode", "return (moving avg)", "Q-learning on the grid world: learning by trial and error")
    return f


@fig("f32_dqn")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.5; ranksep=0.5; node [fontsize=14];
    { rank=same; s; n; tn; } { rank=same; rb; a; q; }
    s [label="state\\n(e.g. last 4\\ngame frames)" fillcolor="#FFF8E7"]; n [label="Q-network\\n(CNN)" fillcolor="#DCEEFB" style="rounded,filled,bold"];
    q [label="Q(s, left)\\nQ(s, right)\\nQ(s, fire)" fillcolor="#E8E3FF"]; a [label="ε-greedy\\naction" fillcolor="#FFF1CC"];
    rb [label="replay buffer\\n(s, a, r, s′)" shape=cylinder fillcolor="#D7F5F2"]; tn [label="target network\\n(old copy, for\\nstable targets)" fillcolor="#FFE3E3"];
    s->n->q->a; a->rb [label=" store"]; rb->n [label=" sample\\n minibatches" style=dashed]; tn->n [label=" r + γ max Q_target(s′)" style=dashed]; }'''


@fig("f32_pg")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
    acts = ["left", "stay", "right"]
    axs[0].bar(acts, [0.33, 0.34, 0.33], color=SKY, ec=NAVY); axes_clean(axs[0], title="policy before")
    axs[1].bar(acts, [0.15, 0.25, 0.60], color=[SKY, SKY, CORAL], ec=NAVY); axes_clean(axs[1], title="after: 'right' led to high return")
    axs[0].set_ylabel("π(a | s)")
    f.suptitle("Policy gradient: make actions that led to high returns more likely", fontsize=11, color=NAVY)
    f.tight_layout(); return f


@fig("f32_taxonomy")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.2; ranksep=0.35;
    rl [label="Reinforcement learning" fillcolor="#1D3557" fontcolor="white"];
    mb [label="model-based\\n(know or learn P, R)" fillcolor="#DCEEFB"]; mf [label="model-free" fillcolor="#FFE3E3"];
    vi [label="value / policy iteration,\\nplanning (MCTS), LQR" fillcolor="#F2F8FE"];
    val [label="value-based\\nQ-learning, SARSA, DQN" fillcolor="#FFF5F5"]; pg [label="policy-based\\nREINFORCE" fillcolor="#FFF5F5"]; ac [label="actor–critic\\nA2C, PPO, SAC" fillcolor="#FFF5F5"];
    rl->{mb mf}; mb->vi; mf->{val pg ac}; }'''
