from figkit import *


def img():
    from sklearn.datasets import load_sample_image
    return load_sample_image("china.jpg")[40:360, 160:480] / 255.0


@fig("f31_vit")
def _():
    im = img(); P = 80
    f = plt.figure(figsize=(8.8, 3.2))
    ax = f.add_axes([0.0, 0.08, 0.28, 0.84]); ax.imshow(im); ax.axis("off")
    for k in range(1, 4): ax.axhline(k * P, color="white", lw=2); ax.axvline(k * P, color="white", lw=2)
    ax.set_title("image → 16 patches", fontsize=10.5)
    ax2 = f.add_axes([0.3, 0.3, 0.7, 0.4]); ax2.axis("off"); ax2.set_xlim(0, 17.5); ax2.set_ylim(0, 2)
    ax2.add_patch(FancyBboxPatch((0.05, 0.4), 0.85, 1.2, boxstyle="round,pad=0,rounding_size=0.1", fc=SOFT[CORAL], ec=CORAL)); ax2.text(0.47, 1.0, "CLS", ha="center", va="center", fontsize=8)
    for i in range(16):
        r, c = divmod(i, 4); ax2.imshow(im[r * P:(r + 1) * P, c * P:(c + 1) * P], extent=(1.0 + i * 1.03, 1.95 + i * 1.03, 0.45, 1.55))
    ax2.set_title("flatten + linear projection + position embeddings → standard transformer encoder", fontsize=10.5)
    return f


@fig("f31_clip_train")
def _():
    f, ax = canvas(8.4, 4.0, (0, 16.8), (0, 8))
    caps = ["a dog on grass", "a red car", "a bowl of ramen", "a sunset beach"]
    for i, c in enumerate(caps):
        box(ax, 4.2 + i * 3.0, 6.5, 2.8, 1.2, f"T{i+1}:\n{c}", SKY, fs=9.5)
        box(ax, 0.3, 5.2 - i * 1.3, 3.6, 1.0, f"image {i+1}: {c.split()[-1]}", PURPLE, fs=9.5)
        for j in range(4):
            box(ax, 4.2 + j * 3.0, 5.2 - i * 1.3, 2.8, 1.0, f"I{i+1}·T{j+1}", TEAL if i == j else GREY, fc=SOFT[TEAL] if i == j else "white", fs=9.5, weight="bold" if i == j else "normal")
    hand(ax, 10.2, 0.35, "maximise matching pairs (diagonal), minimise the rest — in both directions", fs=12, color=NAVY)
    return f


@fig("f31_clip_zeroshot")
def _():
    f, ax = plt.subplots(figsize=(6.4, 2.9))
    labels = ["a photo of a pagoda", "a photo of a cat", "a photo of a pizza", "a photo of a car", "a photo of a beach"]
    p = np.array([0.86, 0.02, 0.01, 0.03, 0.08])
    ax.barh(labels, p, color=[TEAL] + [GREY] * 4, ec=NAVY); ax.invert_yaxis()
    for i, v in enumerate(p): ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9.5)
    axes_clean(ax, "softmax over cosine similarities", title="CLIP zero-shot classification of a temple photo (illustrative)")
    return f


@fig("f31_blip2")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.4; ranksep=0.45; node [fontsize=14];
    { rank=same; i; v; q; } { rank=same; o; l; p; }
    i [label="image" fillcolor="#FFF8E7"]; v [label="frozen vision\\nencoder (ViT)" fillcolor="#DCEEFB"];
    q [label="Q-Former\\n(learned queries bridge\\nimage → text space)" fillcolor="#FFE3E3" style="rounded,filled,bold"];
    p [label="linear projection\\n→ 'soft visual prompts'" fillcolor="#FFF1CC"]; l [label="frozen LLM" fillcolor="#E8E3FF"];
    t [label="text prompt:\\n'Question: what is this?'" fillcolor="#FFF8E7"]; o [label="caption / answer" fillcolor="#DDF2EA"];
    i->v->q; q->p; l->p [dir=back]; t->l; o->l [dir=back]; }'''


@fig("f31_autoencoder")
def _():
    f, ax = canvas(8.4, 3.2, (0, 16.8), (0, 6.4))
    nn(ax, [7, 4, 2, 4, 7], x0=1.0, x1=15.8, y0=0.6, y1=5.6, r=0.22, colors=[SKY, PURPLE, CORAL, PURPLE, TEAL],
       layer_names=["input x", "encoder", "codings z\n(bottleneck)", "decoder", "reconstruction x̂"])
    hand(ax, 8.4, 6.15, "loss = ‖x − x̂‖²   (no labels needed)", fs=13, color=NAVY)
    return f


@fig("f31_ae_digits")
def _():
    from sklearn.datasets import load_digits
    from sklearn.neural_network import MLPRegressor
    X = load_digits().data / 16.0
    ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", max_iter=600, random_state=0).fit(X[:1500], X[:1500])
    rng = np.random.default_rng(0); Xn = np.clip(X[1500:1508] + rng.normal(0, 0.35, (8, 64)), 0, 1)
    dae = MLPRegressor(hidden_layer_sizes=(32, 16, 32), activation="relu", max_iter=600, random_state=0).fit(np.clip(X[:1500] + rng.normal(0, 0.35, (1500, 64)), 0, 1), X[:1500])
    rows = [("original", X[1500:1508]), ("autoencoder\n(8-D codes)", ae.predict(X[1500:1508])), ("noisy input", Xn), ("denoising\nAE output", dae.predict(Xn))]
    f, axs = plt.subplots(4, 8, figsize=(7.6, 4.0))
    for r, (n, D) in enumerate(rows):
        for j in range(8): axs[r, j].imshow(np.clip(D[j], 0, 1).reshape(8, 8), cmap="Greys"); axs[r, j].axis("off")
        axs[r, 0].text(-0.12, 0.5, n, fontsize=9.5, va="center", ha="right", transform=axs[r, 0].transAxes)
    f.tight_layout(); f.subplots_adjust(left=0.17); return f


@fig("f31_vae")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.4; ranksep=0.4; node [fontsize=14];
    { rank=same; x; e; } { rank=same; d; o; l; }
    x [label="input x" fillcolor="#FFF8E7"]; e [label="encoder" fillcolor="#DCEEFB"];
    mu [label="μ" shape=circle fillcolor="#E8E3FF"]; sg [label="σ" shape=circle fillcolor="#E8E3FF"]; eps [label="ε ~ N(0, I)" shape=ellipse fillcolor="#FFF1CC"];
    z [label="z = μ + σ ⊙ ε\\n(reparameterisation)" fillcolor="#FFE3E3" style="rounded,filled,bold"]; d [label="decoder" fillcolor="#DCEEFB"]; o [label="x̂" fillcolor="#DDF2EA"];
    x->e; e->mu; e->sg; mu->z; sg->z; eps->z; z->d->o;
    l [label="loss = reconstruction error\\n+ KL( N(μ, σ²) ‖ N(0, I) )" shape=note fillcolor="white"]; o->l [style=invis]; }'''


@fig("f31_latent")
def _():
    rng = np.random.default_rng(2)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for k, c in enumerate(CYCLE[:6]):
        ang = 2 * np.pi * k / 6
        axs[0].scatter(*(rng.normal([3 * np.cos(ang), 3 * np.sin(ang)], 0.25, (40, 2))).T, s=6, color=c)
        axs[1].scatter(*(rng.normal([1.0 * np.cos(ang), 1.0 * np.sin(ang)], 0.45, (40, 2))).T, s=6, color=c)
    axs[0].scatter([0], [0], marker="x", s=80, color=NAVY); axs[0].annotate("decode here → garbage", (0, -0.15), (0, -3.85), fontsize=9, ha="center", va="bottom", arrowprops=dict(arrowstyle="->", color=NAVY))
    axs[1].add_patch(Circle((0, 0), 2, fill=False, ec=GREY, ls="--")); axs[1].text(-1.9, 2.2, "≈ N(0, I)", fontsize=9.5, color=GREY)
    for ax, t in zip(axs, ["plain autoencoder: gaps in latent space", "VAE: smooth, continuous latent space"]):
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect("equal"); axes_clean(ax, "z₁", "z₂", t, ticks=False)
    f.tight_layout(); return f


@fig("f31_gan")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.45; ranksep=0.5; node [fontsize=14];
    { rank=same; n; g; fk; } { rank=same; o; d; r; }
    n [label="random noise z" fillcolor="#FFF1CC"]; g [label="Generator G\\n(forger)" fillcolor="#FFE3E3" style="rounded,filled,bold"];
    fk [label="fake images" fillcolor="#FFF5F5"]; r [label="real images" fillcolor="#DDF2EA"];
    d [label="Discriminator D\\n(detective)" fillcolor="#DCEEFB" style="rounded,filled,bold"]; o [label="real or fake?" fillcolor="#E8E3FF"];
    n->g->fk; fk->d; d->r [dir=back]; o->d [dir=back]; o->g [label=" G learns to fool D" style=dashed]; }'''


@fig("f31_gan_dynamics")
def _():
    rng = np.random.default_rng(3); it = np.arange(300)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 2.9))
    axs[0].plot(it, 0.69 + 0.15 * np.sin(it / 12) * np.exp(-it / 250) + rng.normal(0, 0.03, 300), color=SKY, label="discriminator loss")
    axs[0].plot(it, 0.75 + 0.25 * np.cos(it / 12) * np.exp(-it / 250) + rng.normal(0, 0.05, 300), color=CORAL, label="generator loss")
    axs[0].set_ylim(0.35, 1.35); axs[0].legend(fontsize=8.5, loc="upper center", ncol=2); axes_clean(axs[0], "iteration", "loss", "Losses oscillate: a two-player game")
    rng2 = np.random.default_rng(1); modes = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]) * 2
    real = np.vstack([rng2.normal(m, 0.15, (40, 2)) for m in modes]); fake = rng2.normal(modes[2], 0.12, (200, 2))
    axs[1].scatter(*real.T, s=5, color=GREY, label="real data (8 modes)"); axs[1].scatter(*fake.T, s=5, color=CORAL, label="generator output")
    axs[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2); axs[1].set_aspect("equal"); axes_clean(axs[1], title="Mode collapse", ticks=False)
    f.tight_layout(); return f


@fig("f31_diffusion")
def _():
    im = img()[::2, ::2]; rng = np.random.default_rng(0)
    ts = [0, 0.15, 0.35, 0.6, 0.85, 1.0]
    f, axs = plt.subplots(1, 6, figsize=(9.4, 2.0))
    for ax, t in zip(axs, ts):
        a = np.cos(t * np.pi / 2) ** 2; x = np.sqrt(a) * im + np.sqrt(1 - a) * rng.normal(0.5, 0.35, im.shape)
        ax.imshow(np.clip(x, 0, 1)); ax.axis("off"); ax.set_title(f"t = {int(t*1000)}", fontsize=9.5)
    f.suptitle("forward process: add noise step by step  →     ← reverse process: a network learns to remove it", fontsize=10.5, color=NAVY, y=1.02)
    f.tight_layout(); return f


@fig("f31_latent_diffusion")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.2; ranksep=0.3;
    p [label="prompt:\\n'a robot sledding\\ndown a loss curve'" fillcolor="#FFF8E7"]; te [label="text encoder\\n(CLIP / T5)" fillcolor="#DCEEFB"];
    n [label="random latent\\nnoise (64×64×4)" fillcolor="#FFF1CC"]; u [label="denoising U-Net or\\ndiffusion transformer\\n× ~20–50 steps\\n(cross-attends to text)" fillcolor="#FFE3E3" style="rounded,filled,bold"];
    d [label="VAE decoder\\n→ 512×512 image" fillcolor="#D7F5F2"];
    p->te->u; n->u->d; }'''


@fig("f31_gen_compare")
def _():
    f, ax = canvas(8.8, 3.4, (0, 17.6), (0, 6.8))
    cols = [("VAE", "fast sampling, smooth latent space;\nimages often blurry", SKY), ("GAN", "sharp images, fast sampling;\nunstable training, mode collapse", CORAL),
            ("Diffusion", "best quality & diversity, stable\ntraining; many steps to sample", PURPLE), ("Autoregressive\n(transformer)", "text, code, audio tokens; also\nimage tokens; sequential", TEAL)]
    for i, (t, d, c) in enumerate(cols):
        x = 0.2 + i * 4.4; box(ax, x, 4.6, 4.1, 1.4, t, c, fs=11, weight="bold"); box(ax, x, 0.5, 4.1, 3.8, d, c, fc="white", fs=9.5)
    return f
