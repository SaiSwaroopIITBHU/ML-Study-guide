from figkit import *
from scipy.signal import convolve2d


def gray_img():
    from sklearn.datasets import load_sample_image
    im = load_sample_image("china.jpg").mean(2)[::2, ::2]; return im / 255.0


@fig("f23_mlp_vs_cnn")
def _():
    f, ax = canvas(8, 3.0, (0, 16), (0, 6))
    box(ax, 0.3, 2.6, 7.2, 2.6, "MLP on a 1000×1000 colour photo:\n3 million inputs × 1,000 neurons\n= 3 BILLION weights in layer 1\nand no idea that pixels are neighbours", CORAL, fs=10)
    box(ax, 8.5, 2.6, 7.2, 2.6, "CNN layer: 64 filters of 3×3×3\n= 1,792 weights,\nreused at every position\n(local connections + weight sharing)", TEAL, fs=10)
    hand(ax, 8, 1.4, "images have local, repeating structure: exploit it", fs=13, color=NAVY)
    return f


@fig("f23_conv_numeric")
def _():
    f, ax = canvas(8.4, 3.6, (0, 17), (0, 7.4))
    I = np.array([[3, 0, 1, 2, 7, 4], [1, 5, 8, 9, 3, 1], [2, 7, 2, 5, 1, 3], [0, 1, 3, 1, 7, 8], [4, 2, 1, 6, 2, 8], [2, 4, 5, 2, 3, 9]])
    K = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
    O = np.array([[sum(I[i:i + 3, j:j + 3].ravel() * K.ravel()) for j in range(4)] for i in range(4)])
    grid(ax, I, 0.3, 1.2, cell=0.8, fs=10, hi={(i, j) for i in range(3) for j in range(3)}, hicolor=SUN)
    label(ax, 2.7, 0.6, "input 6×6", fs=10.5, weight="bold"); label(ax, 5.6, 3.6, "∗", fs=22)
    grid(ax, K, 6.3, 2.4, cell=0.8, fs=10, color=PURPLE); label(ax, 7.5, 1.8, "filter 3×3\n(vertical edges)", fs=10)
    label(ax, 9.6, 3.6, "=", fs=22)
    grid(ax, O, 10.4, 2.0, cell=0.8, fs=10, color=TEAL, hi={(0, 0)}, hicolor=SUN); label(ax, 12.0, 1.4, "feature map 4×4", fs=10.5, weight="bold")
    hand(ax, 15.3, 6.4, "3·1+1·1+2·1\n+0+0+0\n−1−8−2 = −5", fs=12.5, color=CORAL)
    return f


@fig("f23_edge_maps")
def _():
    im = gray_img()
    ks = [("vertical edges", np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])), ("horizontal edges", np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])), ("blur", np.ones((5, 5)) / 25), ("sharpen", np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))]
    f, axs = plt.subplots(1, 5, figsize=(9.6, 2.0))
    axs[0].imshow(im, cmap="gray"); axs[0].set_title("input", fontsize=10); axs[0].axis("off")
    for ax, (n, k) in zip(axs[1:], ks):
        o = convolve2d(im, k, mode="same", boundary="symm"); ax.imshow(np.abs(o) if "edges" in n else o, cmap="gray"); ax.set_title(n, fontsize=10); ax.axis("off")
    f.tight_layout(); return f


@fig("f23_padding_stride")
def _():
    f, axs = plt.subplots(1, 3, figsize=(9.2, 3.0))
    for ax, (n, pad, stride, t) in zip(axs, [(5, 0, 1, "valid (no padding), stride 1\n5×5 → 3×3"), (5, 1, 1, "same (zero padding), stride 1\n5×5 → 5×5"), (7, 0, 2, "stride 2\n7×7 → 3×3")]):
        N = n + 2 * pad
        for i in range(N):
            for j in range(N):
                isp = i < pad or j < pad or i >= N - pad or j >= N - pad
                ax.add_patch(Rectangle((j, N - 1 - i), 1, 1, fc="#F1F4F9" if isp else SOFT[SKY], ec=GREY, lw=0.8))
        for k, c in enumerate([CORAL, PURPLE]):
            o = k * stride; ax.add_patch(Rectangle((o, N - 3), 3, 3, fill=False, ec=c, lw=2.6, ls="-" if k == 0 else "--"))
        ax.set_xlim(-0.3, N + 0.3); ax.set_ylim(-0.3, N + 0.3); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, fontsize=10)
    f.tight_layout(); return f


@fig("f23_volume")
def _():
    f, ax = canvas(8.6, 3.4, (0, 17), (0, 7))
    def cube(x, y, w, h, d, c, t):
        ax.add_patch(Polygon([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], fc=SOFT[c], ec=c, lw=1.6))
        ax.add_patch(Polygon([[x, y + h], [x + d, y + h + d * 0.6], [x + w + d, y + h + d * 0.6], [x + w, y + h]], fc=c, ec=c, alpha=0.35))
        ax.add_patch(Polygon([[x + w, y], [x + w + d, y + d * 0.6], [x + w + d, y + h + d * 0.6], [x + w, y + h]], fc=c, ec=c, alpha=0.5))
        label(ax, x + w / 2, y - 0.5, t, fs=10)
    cube(0.4, 1.5, 3.2, 3.2, 0.8, SKY, "input 32×32×3")
    for i, c in enumerate([CORAL, SUN, GREEN]):
        cube(5.4 + i * 0.25, 3.6 - i * 0.9, 0.8, 0.8, 0.6, c, "")
    label(ax, 6.2, 0.9, "64 filters,\neach 3×3×3", fs=10)
    cube(10.0, 1.5, 3.2, 3.2, 3.0, PURPLE, "output 32×32×64")
    arrow(ax, (4.6, 3.1), (5.3, 3.1)); arrow(ax, (7.2, 3.1), (9.9, 3.1))
    hand(ax, 4.6, 6.25, "each filter spans ALL input\nchannels and makes ONE\noutput channel", fs=12, color=NAVY)
    return f


@fig("f23_pooling")
def _():
    f, ax = canvas(7.4, 2.8, (0, 15), (0, 5.6))
    M = np.array([[1, 3, 2, 1], [4, 6, 5, 0], [3, 1, 1, 2], [0, 2, 8, 4]])
    hi = {(0, 0), (0, 1), (1, 0), (1, 1)}
    grid(ax, M, 0.4, 1.2, cell=0.85, fs=11, hi=hi, hicolor=CORAL)
    for (r0, c0), col in [((0, 2), SKY), ((2, 0), TEAL), ((2, 2), PURPLE)]:
        ax.add_patch(Rectangle((0.4 + c0 * 0.85, 1.2 + (2 - r0) * 0.85), 1.7, 1.7, fill=False, ec=col, lw=2.2))
    label(ax, 2.1, 0.6, "4×4 feature map", fs=10.5)
    arrow(ax, (4.2, 2.9), (5.6, 2.9), text="2×2 max,\nstride 2", fs=9.5, toff=(0, 0.6))
    grid(ax, np.array([[6, 5], [3, 8]]), 5.9, 2.0, cell=0.85, fs=11, color=CORAL); label(ax, 6.75, 1.4, "max pool", fs=10.5)
    grid(ax, np.array([[3.5, 2.0], [1.5, 3.75]]), 8.6, 2.0, cell=0.85, fs=10, color=SKY, fmt="{:.2g}"); label(ax, 9.45, 1.4, "avg pool", fs=10.5)
    hand(ax, 12.8, 3.6, "smaller, cheaper,\na little translation-\ninvariant", fs=12, color=NAVY)
    return f


@fig("f23_arch")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.3; ranksep=0.4;
    node [fontsize=14 margin="0.14,0.07"];
    { rank=same; i; c1; p1; c2; p2; } { rank=same; s; d; p3; c3; }
    i [label="image\\n224×224×3" fillcolor="#FFF8E7"];
    c1 [label="conv + ReLU\\n×2" fillcolor="#DCEEFB"]; p1 [label="pool" fillcolor="#E8E3FF"];
    c2 [label="conv + ReLU\\n×2" fillcolor="#DCEEFB"]; p2 [label="pool" fillcolor="#E8E3FF"];
    c3 [label="conv + ReLU\\n×3" fillcolor="#DCEEFB"]; p3 [label="global\\navg pool" fillcolor="#E8E3FF"];
    d [label="dense\\n+ dropout" fillcolor="#D7F5F2"]; s [label="softmax\\n1000 classes" fillcolor="#FFE3E3"];
    i->c1->p1->c2->p2; p2->c3; p3->c3 [dir=back]; d->p3 [dir=back]; s->d [dir=back]; }'''


@fig("f23_receptive")
def _():
    f, ax = canvas(7.6, 3.0, (0, 15), (0, 6))
    for k, (x, n, c, t) in enumerate([(0.5, 7, SKY, "layer 0 (pixels)"), (5.6, 5, PURPLE, "layer 1"), (10.2, 3, CORAL, "layer 2")]):
        s = 0.55
        for i in range(n):
            for j in range(n):
                ax.add_patch(Rectangle((x + j * s, 0.9 + i * s), s, s, fc="white", ec=GREY, lw=0.6))
        label(ax, x + n * s / 2, 0.45, t, fs=10)
    ax.add_patch(Rectangle((0.5, 0.9), 7 * 0.55, 7 * 0.55, fc=SOFT[SKY], ec=SKY, lw=2, alpha=0.6))
    ax.add_patch(Rectangle((5.6 + 0.55, 0.9 + 0.55), 3 * 0.55, 3 * 0.55, fc=SOFT[PURPLE], ec=PURPLE, lw=2, alpha=0.7))
    ax.add_patch(Rectangle((10.2 + 0.55, 0.9 + 0.55), 0.55, 0.55, fc=CORAL, ec=CORAL))
    hand(ax, 13.2, 4.9, "one neuron here 'sees'\na 5×5 patch of pixels", fs=12, color=CORAL)
    return f


@fig("f23_resblock")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.3; ranksep=0.28;
    x [label="x" shape=circle fillcolor="#FFF8E7"]; a [label="conv 3×3 → BN → ReLU" fillcolor="#DCEEFB"]; b [label="conv 3×3 → BN" fillcolor="#DCEEFB"];
    p [label="+" shape=circle fillcolor="#FFF1CC"]; r [label="ReLU" fillcolor="#FFE3E3"]; o [label="output = F(x) + x" shape=plaintext style="" fontcolor="#1D3557"];
    x->a->b->p->r->o; x->p [label="  identity\\n  shortcut" color="#FF6B6B" fontcolor="#FF6B6B" penwidth=2]; }'''


@fig("f23_resnet_curve")
def _():
    e = np.linspace(0, 60, 200)
    f, axs = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    axs[0].plot(e, 0.25 + 0.6 * np.exp(-e / 12), color=SKY, label="20-layer"); axs[0].plot(e, 0.32 + 0.6 * np.exp(-e / 14), color=CORAL, label="56-layer")
    axs[0].legend(); axes_clean(axs[0], "epoch", "training error", "Plain networks: deeper is WORSE")
    axs[1].plot(e, 0.22 + 0.6 * np.exp(-e / 12), color=SKY, label="ResNet-20"); axs[1].plot(e, 0.15 + 0.6 * np.exp(-e / 12), color=CORAL, label="ResNet-56")
    axs[1].legend(); axes_clean(axs[1], "epoch", None, "Residual networks: deeper is better")
    f.tight_layout(); return f


@fig("f23_timeline")
def _():
    f, ax = plt.subplots(figsize=(8.0, 3.2))
    names = ["AlexNet\n2012", "ZFNet\n2013", "VGG\n2014", "GoogLeNet\n2014", "ResNet\n2015", "SENet\n2017", "EfficientNet\n2019", "ViT,\nConvNeXt\n2020–22"]
    err = [16.4, 11.7, 7.3, 6.7, 3.6, 2.3, 2.0, 1.4]
    ax.bar(range(8), err, color=CYCLE, ec=NAVY); ax.set_xticks(range(8)); ax.set_xticklabels(names, fontsize=8.6)
    ax.axhline(5.1, color=CORAL, ls="--"); ax.text(6.6, 5.6, "≈ human", color=CORAL, fontsize=9.5)
    axes_clean(ax, ylabel="ImageNet top-5 error %", title="A decade of ImageNet progress (approximate)")
    return f


@fig("f23_inception")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.2; ranksep=0.3;
    i [label="previous layer" fillcolor="#FFF8E7"];
    a [label="1×1 conv" fillcolor="#DCEEFB"]; b1 [label="1×1 conv" fillcolor="#DCEEFB"]; b2 [label="3×3 conv" fillcolor="#E8E3FF"];
    c1 [label="1×1 conv" fillcolor="#DCEEFB"]; c2 [label="5×5 conv" fillcolor="#FFE3E3"]; d1 [label="3×3 max pool" fillcolor="#FFF1CC"]; d2 [label="1×1 conv" fillcolor="#DCEEFB"];
    o [label="depth concatenation" fillcolor="#D7F5F2"];
    i->{a b1 c1 d1}; b1->b2; c1->c2; d1->d2; {a b2 c2 d2}->o; }'''


@fig("f23_depthwise")
def _():
    f, ax = canvas(8, 2.8, (0, 16), (0, 5.6))
    box(ax, 0.2, 1.6, 4.4, 2.6, "regular conv\nk×k×Cin×Cout weights\nspatial + channel\nmixing at once", CORAL, fs=10)
    box(ax, 6.0, 1.6, 4.4, 2.6, "depthwise conv\none k×k filter\nper input channel\n(spatial only)", SKY, fs=10)
    box(ax, 11.4, 1.6, 4.4, 2.6, "pointwise 1×1 conv\nmixes channels\n(Cin×Cout)", TEAL, fs=10)
    arrow(ax, (10.4, 2.9), (11.4, 2.9)); label(ax, 5.3, 2.9, "≈", fs=20)
    hand(ax, 10.7, 0.6, "MobileNet / Xception: ~8–9× fewer operations for 3×3 kernels", fs=12, color=NAVY)
    return f


@fig("f23_transfer")
def _():
    f, ax = canvas(8.4, 3.2, (0, 17), (0, 6.4))
    for i, (t, c) in enumerate([("conv block 1\n(edges)", SKY), ("conv block 2\n(textures)", SKY), ("conv block 3\n(parts)", SKY), ("conv block 4\n(objects)", PURPLE)]):
        box(ax, 0.3 + i * 3.0, 2.6, 2.6, 1.6, t, c, fs=9.5)
    box(ax, 12.4, 2.6, 2.0, 1.6, "old head\n1000 cls", GREY, fs=9.5, ls="--"); box(ax, 14.7, 2.6, 2.0, 1.6, "NEW head\n5 classes", CORAL, fs=9.5, weight="bold")
    ax.plot([12.4, 14.4], [2.6, 4.2], color=CORAL, lw=2); ax.plot([12.4, 14.4], [4.2, 2.6], color=CORAL, lw=2)
    hand(ax, 4.7, 5.4, "pretrained on ImageNet: FREEZE first", fs=13, color=SKY)
    hand(ax, 10.2, 1.4, "later: unfreeze top blocks,\nfine-tune with a small LR", fs=12, color=PURPLE)
    hand(ax, 15.6, 5.2, "train this", fs=13, color=CORAL)
    return f


@fig("f23_iou")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    ax = axs[0]; ax.add_patch(Rectangle((1, 1), 4, 3, fc=SOFT[TEAL], ec=TEAL, lw=2, label="ground truth")); ax.add_patch(Rectangle((2.5, 2), 4, 3, fc=SOFT[CORAL], ec=CORAL, lw=2, alpha=0.7, label="prediction"))
    ax.add_patch(Rectangle((2.5, 2), 2.5, 2, fc=PURPLE, alpha=0.5, label="intersection")); ax.set_xlim(0, 7.5); ax.set_ylim(0, 7.6); ax.set_aspect("equal"); ax.legend(fontsize=8, loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2)
    i = 2.5 * 2; u = 12 + 12 - i; axes_clean(ax, title=f"IoU = intersection / union = {i}/{u} = {i/u:.2f}", ticks=False)
    ax = axs[1]; rng = np.random.default_rng(0)
    for k, s in enumerate([0.92, 0.81, 0.66]):
        o = rng.uniform(-0.4, 0.4, 2); ax.add_patch(Rectangle((1.5 + o[0], 1 + o[1]), 3.5, 3.5, fill=False, ec=[TEAL, CORAL, CORAL][k], lw=2.2, ls="-" if k == 0 else "--")); ax.text(1.5 + 1.2 * k, 5.15, f"{s}", fontsize=9.5, color=[TEAL, CORAL, CORAL][k], weight="bold")
    ax.set_xlim(0, 6.5); ax.set_ylim(0, 6); ax.set_aspect("equal"); axes_clean(ax, title="Non-max suppression: keep the most\nconfident box, drop overlapping ones", ticks=False)
    f.tight_layout(); return f


@fig("f23_yolo")
def _():
    f, ax = plt.subplots(figsize=(4.8, 4.2))
    for i in range(8):
        ax.axhline(i, color=GREY, lw=0.8); ax.axvline(i, color=GREY, lw=0.8)
    ax.add_patch(Rectangle((1.3, 1.6), 3.0, 4.2, fill=False, ec=CORAL, lw=2.5)); ax.scatter([2.8], [3.7], s=60, color=CORAL, zorder=3); ax.add_patch(Rectangle((2, 3), 1, 1, fc=SOFT[CORAL], alpha=0.8))
    ax.add_patch(Rectangle((4.6, 0.8), 2.6, 1.8, fill=False, ec=SKY, lw=2.5)); ax.scatter([5.9], [1.7], s=60, color=SKY, zorder=3); ax.add_patch(Rectangle((5, 1), 1, 1, fc=SOFT[SKY], alpha=0.8))
    ax.text(0.1, 7.3, "each grid cell predicts boxes for objects\nwhose CENTRE falls in it:\n(x, y, w, h, objectness, class probs)", fontsize=9, va="top", bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0, 7.5); ax.set_ylim(0, 7.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("YOLO: detection in one pass", fontsize=11.5)
    return f


@fig("f23_unet")
def _():
    f, ax = canvas(8, 3.7, (0, 16), (0, 7.4))
    lv = [(0.4, 5.0, 1.2, SKY), (1.9, 3.8, 1.0, SKY), (3.3, 2.6, 0.8, SKY), (5.4, 1.2, 0.6, PURPLE)]
    for x, y, w, c in lv: box(ax, x, y, w, 6.6 - y - 0.2 if y > 2 else 1.2, "", c, r=0.05)
    rv = [(7.4, 2.6, 0.8), (9.3, 3.8, 1.0), (11.2, 5.0, 1.2)]
    for x, y, w in rv: box(ax, x, y, w, 6.6 - y - 0.2, "", CORAL, r=0.05)
    for (x1, y1, w1, _), (x2, y2, w2) in zip(lv[:3][::-1], rv): arrow(ax, (x1 + w1, y1 + 0.5), (x2, y2 + 0.5), color=GREEN, ls="--", lw=1.4)
    box(ax, 13.6, 5.0, 2.0, 1.4, "pixel-wise\nmask", TEAL, fs=10)
    hand(ax, 2.5, 0.6, "encoder:\ndownsample", fs=12, color=SKY); hand(ax, 10.0, 0.9, "decoder: upsample\n(transposed conv)", fs=12, color=CORAL)
    hand(ax, 8.2, 7.0, "skip connections copy fine detail across", fs=12, color=GREEN)
    return f


@fig("f23_gradcam")
def _():
    im = gray_img()
    h, w = im.shape; yy, xx = np.mgrid[0:h, 0:w]
    heat = np.exp(-(((xx - w * 0.62) / (w * 0.15)) ** 2 + ((yy - h * 0.45) / (h * 0.2)) ** 2))
    f, axs = plt.subplots(1, 2, figsize=(7.4, 2.6))
    axs[0].imshow(im, cmap="gray"); axs[0].set_title("input"); axs[0].axis("off")
    axs[1].imshow(im, cmap="gray"); axs[1].imshow(heat, cmap="jet", alpha=0.45); axs[1].set_title("Grad-CAM style heatmap (illustrative)"); axs[1].axis("off")
    f.tight_layout(); return f
