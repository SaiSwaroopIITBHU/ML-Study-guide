---
title: GPT, from Scratch
short: GPT
subtitle: The decoder that only ever looks back
quip: "BERT reads the whole exam paper before answering. I answer one word at a time, I'm not allowed to look ahead, and somehow I still wrote this subtitle."
learn: Explain what a decoder-only transformer is and why "BERT minus segments, minus bidirectionality, plus a mask" is a fair summary | Turn text into GPT's input matrix with byte-level BPE, token embeddings and learned positions, and see why GPT-2 never meets an unknown token | Walk through one decoder layer with exact shapes, including the causal mask and why training without it would be cheating | Compare post-LN and pre-LN, derive why pre-LN's gradients flow through deep stacks, and know its trade-off | Explain the final LayerNorm, weight tying and how logits become next-token probabilities | Derive the pretraining loss, the shift-by-one trick and why GPT learns from every position | Trace the move from fine-tuning (GPT-1) to zero-shot (GPT-2) to few-shot in-context learning (GPT-3)
mood: wow
---

## What GPT is

**GPT** (Generative Pre-trained Transformer) is a **decoder-only transformer trained to predict the next token**. It reads text left to right, and it is *mathematically forbidden* from looking at future tokens: its prediction at position $i$ is a function of $x_1, x_2, \dots, x_i$ only. To generate text it predicts one token, appends it to the input, and repeats.

Chapter 28 built BERT, the encoder. Architecturally, GPT is surprisingly close to it. A one-line summary from the author's notes:

> **GPT = BERT − segment embeddings − bidirectionality + a mask.**

- **No segment embeddings.** GPT reads one stream of text, so it doesn't need to label "sentence A" and "sentence B".
- **No bidirectionality.** BERT lets every token attend to every other token. GPT lets each token attend only to itself and the tokens before it.
- **Plus a mask.** That restriction is implemented by adding a **causal mask** to the attention scores before the softmax.

Everything else (token and learned position embeddings, multi-head attention, a GELU feed-forward block, residual connections, LayerNorm) carries over, with a few changes in where the LayerNorms sit.

@fig fgpt_bert_vs_gpt | BERT and GPT side by side. Same building blocks; BERT's attention connects every pair of positions, GPT's only connects each position to those on its left, and GPT drops the segment embeddings.

The family in one table (the sizes from the three papers):

| Model | Year | Layers | $d_{\text{model}}$ | Heads | Context | Parameters | Trained on |
|---|---|---|---|---|---|---|---|
| **GPT-1** | 2018 | 12 | 768 | 12 | 512 | 117 M | BooksCorpus (about 7,000 books) |
| **GPT-2** (small) | 2019 | 12 | 768 | 12 | 1,024 | 124 M | WebText (40 GB) |
| **GPT-2** (XL) | 2019 | 48 | 1,600 | 25 | 1,024 | 1.5 B | WebText (40 GB) |
| **GPT-3** | 2020 | 96 | 12,288 | 96 | 2,048 | 175 B | 300 B tokens of filtered web, books, Wikipedia |

This chapter follows GPT-2, the model whose code and weights are public and whose design (pre-LN, a final LayerNorm, byte-level BPE) every later GPT kept. We go in the order the data flows: input, one decoder layer, output, then training.

@fig fgpt_pipeline | From text to next-token probabilities in GPT-2 small, with the shape of the data at every step (n tokens, d = 768, V = 50,257).

## Part 1: the input

### Step 1: byte-level BPE tokenisation

GPT uses **Byte-Pair Encoding** (BPE; Chapter 27). It splits words into frequent sub-word units so the vocabulary stays finite while still covering arbitrary text. GPT-2's vocabulary has **50,257** tokens: 256 byte tokens, 50,000 learned merges, and one special `<|endoftext|>` token (ID 50256).

BPE builds its vocabulary by **repeatedly merging the most frequent adjacent pair of symbols**, greedily, with no likelihood involved. That's the difference from BERT's WordPiece, which merges the pair that most increases the likelihood of the training data (Chapter 27 shows both).

GPT-2's twist is **byte-level** BPE: it runs on the raw UTF-8 **bytes** of the text (256 possible base symbols) rather than on Unicode characters. Any string, in any language, with emoji or typos, is a sequence of bytes, and every byte is in the vocabulary. So GPT-2 **never needs an "unknown" token**. (BERT has `[UNK]`; GPT-2 doesn't.)

Real GPT-2 tokenisations (from its `r50k_base` encoding):

| Text | Tokens | IDs |
|---|---|---|
| `I love NLP` | `I` · `␣love` · `␣N` · `LP` | 40, 1842, 399, 19930 |
| `unbelievable` | `un` · `bel` · `iev` · `able` | 403, 6667, 11203, 540 |
| `␣unbelievable` | `␣unbelievable` | 24479 |
| `Hello world!` | `Hello` · `␣world` · `!` | 15496, 995, 0 |

(`␣` marks a leading space. GPT-2's tokens carry the space in front of a word with them, which is why the same word gets a different token at the start of a text than after a space.)

@fig fgpt_tokens | Byte-level BPE in action. Common English words are one token; a rare form splits into pieces; Hindi, whose characters take three bytes each in UTF-8, falls back to many byte-level pieces in GPT-2's English-heavy vocabulary.

!!! pitfall "Byte-level means no [UNK], not fair to every language"
    Because GPT-2's merges were learned on mostly English web text, other scripts get few merges. "नमस्ते" (18 bytes) becomes **12** GPT-2 tokens; the Odia word "ଓଡ଼ିଆ" (15 bytes) becomes **14**. The newer `o200k_base` vocabulary (GPT-4o) needs 5 and 7. More tokens per word means more compute per sentence and less text in the context window, which is one reason multilingual models build larger, more balanced vocabularies.

Each token is then replaced by its integer ID from a lookup table.

### Step 2: token embeddings

A learnable table maps each ID to a vector:

$$\mathbf{W}_{\text{tok}} \in \mathbb{R}^{V\times d},\qquad V = 50{,}257;\quad d = 768\ (\text{GPT-2 small}),\ 1{,}600\ (\text{GPT-2 XL}),\ 12{,}288\ (\text{GPT-3 175B}).$$

Token $t_i$ becomes row $t_i$ of the table; stacking the rows gives $\mathbf{E}_{\text{tok}}\in\mathbb{R}^{n\times d}$. This is the same row lookup as in BERT (Chapter 28).

### Step 3: learned absolute position embeddings

Attention by itself ignores order (it is permutation-equivariant; Chapter 28 shows why). GPT-1, GPT-2 and GPT-3 add **learned absolute position embeddings**, a second table

$$\mathbf{W}_{\text{pos}} \in \mathbb{R}^{n_{\max}\times d},\qquad \mathbf{E}_{\text{pos}} = \mathbf{W}_{\text{pos}}[0, 1, \dots, n-1],$$

with $n_{\max} = 1{,}024$ for GPT-2 and $2{,}048$ for GPT-3. As with BERT, a learned table caps the context length: there is no row 1,025. Later models (Llama and most of today's open models) moved to **relative** schemes such as rotary embeddings (RoPE, Chapter 30) that are applied inside attention instead.

There are **no segment embeddings** here.

### Step 4: the input matrix

$$\boxed{\;\mathbf{X} = \mathbf{E}_{\text{tok}} + \mathbf{E}_{\text{pos}} \in \mathbb{R}^{n\times d}\;}$$

(GPT-2 then applies dropout; there's no LayerNorm here, unlike BERT, because pre-LN puts one at the start of every block instead.)

@fig fgpt_input | GPT's input for "I love NLP": token embedding + position embedding, element-wise, for each of the four tokens. Compare BERT's three-way sum: there is no segment row.

## Part 2: one decoder layer

GPT-2 small stacks 12 identical decoder layers. Here is one, with exact shapes for one head first.

**1. Input.** $\mathbf{X}\in\mathbb{R}^{n\times d}$.

**2. Queries, keys and values.** Three learned projections:
$$\mathbf{Q} = \mathbf{X}\mathbf{W}_Q,\quad \mathbf{K} = \mathbf{X}\mathbf{W}_K,\quad \mathbf{V} = \mathbf{X}\mathbf{W}_V,\qquad \mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V\in\mathbb{R}^{d\times d_k}.$$

**3. Scores.** Every query against every key:
$$\mathbf{S} = \mathbf{Q}\mathbf{K}^\top \in \mathbb{R}^{n\times n}.$$

**4. Scaling.** Divide by $\sqrt{d_k}$ so the scores have variance about 1 and the softmax doesn't saturate (Chapter 28 derives this):
$$\mathbf{S} = \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}.$$

**5. The causal mask.** This is the one step that makes GPT a GPT. Add

$$\mathbf{M}_{ij} = \begin{cases}0 & j\le i\\ -\infty & j>i\end{cases},\qquad \mathbf{M} = \begin{pmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{pmatrix}\ (n=4),$$

$$\mathbf{S}' = \mathbf{S} + \mathbf{M} = \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}.$$

**6. Softmax, row by row.** $\mathbf{A} = \operatorname{softmax}(\mathbf{S}')$. Since $e^{-\infty} = 0$, every weight above the diagonal is exactly zero: position $i$ puts all of its attention on positions $1,\dots,i$.

**7. Weighted sum of values.**
$$\mathbf{Z} = \mathbf{A}\mathbf{V}\in\mathbb{R}^{n\times d_k}.$$

!!! example "The mask, with numbers"
    Take four tokens and these scaled scores $\mathbf{S}$:

    $$\mathbf{S} = \begin{pmatrix}1.0&0.2&-0.5&0.3\\0.4&1.2&0.1&-0.2\\0.3&0.9&0.8&0.0\\-0.1&0.6&1.1&0.7\end{pmatrix}$$

    Without the mask, a row-wise softmax gives row 1 = (0.46, 0.21, 0.10, 0.23): token 1 would draw on tokens 2, 3 and 4, which it hasn't "seen" yet. With the mask:

    $$\mathbf{A} = \begin{pmatrix}1&0&0&0\\0.31&0.69&0&0\\0.22&0.41&0.37&0\\0.12&0.24&0.39&0.26\end{pmatrix}$$

    Row 1 can only attend to itself. Row 2 renormalises over tokens 1 and 2: $\operatorname{softmax}(0.4, 1.2) = (0.31, 0.69)$. The last row is unchanged by the mask: the last token is allowed to see everything.

@fig fgpt_mask | Scores, the causal mask and the attention weights for the example above. The mask zeroes out everything above the diagonal; each row renormalises over the positions it is allowed to see.

### Why the mask is not optional

GPT's training task (Part 4) is: at every position $i$, predict token $i+1$ from tokens $1,\dots,i$. Suppose we dropped the mask. Then position $i$ could attend to position $i+1$, read off the very token it's supposed to predict, and copy it. The training loss would fall to almost nothing, and the model would have learned nothing useful.

Then, at generation time, the future token **doesn't exist yet**. The model would be asked to do something it never practised (predict without peeking) and would fail. The mask makes training match generation exactly: at every position, during training and during use, the model sees only the past.

@fig fgpt_why_mask | Without the mask, training is an open-book exam where the answer is printed next to the question: near-zero loss, useless model. The mask makes training look exactly like generation.

!!! intuition "One forward pass, n prediction problems"
    The mask is also what makes GPT's training efficient. Because no position can see its future, the network can process all $n$ positions of a sequence **in parallel** and still produce $n$ honest predictions: position 1 predicting token 2, position 2 predicting token 3, and so on. An RNN had to step through them one at a time (Chapter 25).

### Multi-head attention

As in BERT, GPT runs $H$ attention heads in parallel, each with its own $\mathbf{W}_Q^{(h)},\mathbf{W}_K^{(h)},\mathbf{W}_V^{(h)}$ of width $d_k = d/H$, and every head uses the same causal mask:

$$\text{head}_h = \operatorname{Attention}\big(\mathbf{Q}_h,\mathbf{K}_h,\mathbf{V}_h\big),\qquad \operatorname{MultiHead}(\mathbf{X}) = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_H)\,\mathbf{W}_O.$$

GPT-2 small uses $H = 12$ heads of $d_k = 64$. GPT-3 175B uses $H = 96$ heads at $d = 12{,}288$, so $d_k = 128$. (GPT-3 also alternated dense attention with locally banded sparse attention in its layers; Chapter 30 covers sparse patterns.)

#### Code: causal self-attention from scratch

```python
import torch, torch.nn as nn, torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d=768, n_heads=12, n_ctx=1024):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)            # W_Q, W_K, W_V in one matrix
        self.proj = nn.Linear(d, d)               # W_O
        mask = torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool))
        self.register_buffer("mask", mask)        # True on and below the diagonal

    def forward(self, x):                         # x: (B, n, d)
        B, n, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, n, self.h, self.dk).transpose(1, 2) for t in (q, k, v))
        s = q @ k.transpose(-2, -1) / self.dk ** 0.5            # (B, h, n, n)
        s = s.masked_fill(~self.mask[:n, :n], float("-inf"))     # S + M
        a = F.softmax(s, dim=-1)
        z = (a @ v).transpose(1, 2).reshape(B, n, d)             # concat heads
        return self.proj(z)
```

(In practice, `F.scaled_dot_product_attention(q, k, v, is_causal=True)` does the same with a fused, memory-efficient kernel.)

### Residual connections and LayerNorm: post-LN vs pre-LN

BERT (and the original 2017 Transformer) put LayerNorm **after** the residual addition. This is **post-LN**:

$$\mathbf{X}_{\text{out}} = \operatorname{LN}\big(\mathbf{X} + \operatorname{Sublayer}(\mathbf{X})\big).$$

GPT-1 did the same. GPT-2 moved it **in front of** each sub-layer. This is **pre-LN**:

$$\mathbf{X}_{\text{out}} = \mathbf{X} + \operatorname{Sublayer}\big(\operatorname{LN}(\mathbf{X})\big).$$

@fig fgpt_post_pre | Post-LN (BERT, GPT-1) normalises the residual stream itself after every sub-layer. Pre-LN (GPT-2 onwards) normalises only the copy that goes into the sub-layer, leaving the residual path an untouched "highway".

**What goes wrong with post-LN.** In post-LN, the residual stream $\mathbf{X} + \operatorname{Sublayer}(\mathbf{X})$ is passed through a LayerNorm in **every** layer, which rescales it back to unit variance. So the clean identity path that a residual connection is supposed to provide doesn't exist: on the way back, the gradient is renormalised and distorted by each LayerNorm's Jacobian, and these distortions compound across depth. Xiong et al. (2020) showed that at initialisation a post-LN Transformer has very large gradients for the parameters near its output, which is exactly why BERT's post-LN training needs a careful **learning-rate warm-up** to avoid diverging early.

**Why pre-LN fixes it.** Write layer $\ell$ of a pre-LN stack as

$$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + F_\ell\big(\operatorname{LN}(\mathbf{x}_\ell)\big).$$

Differentiate with respect to $\mathbf{x}_\ell$:

$$\frac{\partial\mathbf{x}_{\ell+1}}{\partial\mathbf{x}_\ell} = \mathbf{I} + \frac{\partial F_\ell}{\partial\mathbf{x}_\ell}.$$

Chain this through $L$ layers with the chain rule:

$$\frac{\partial\mathcal{L}}{\partial\mathbf{x}_1} = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_L}\prod_{\ell=1}^{L-1}\Big(\mathbf{I} + \frac{\partial F_\ell}{\partial\mathbf{x}_\ell}\Big).$$

Expand the product and one of the terms is $\mathbf{I}\cdot\mathbf{I}\cdots\mathbf{I} = \mathbf{I}$: there is always a **direct, unscaled path** from the loss back to the first layer, however deep the stack, and however small or badly behaved the $\partial F_\ell/\partial\mathbf{x}_\ell$ terms are. No LayerNorm sits on that path.

@fig fgpt_highway | In pre-LN, the gradient always has an identity "highway" straight down the residual stream, plus extra paths through the sub-layers. In post-LN, every route passes through a LayerNorm in every layer.

Two practical consequences:

- **Depth scaling.** GPT-3 175B has 96 layers. At that depth a post-LN stack is very hard to train without diverging early; pre-LN trains reliably.
- **Warm-up sensitivity.** Pre-LN models are much less sensitive to the learning-rate warm-up schedule. The problem warm-up was compensating for has been fixed by the architecture instead (Xiong et al. even trained pre-LN models without warm-up).

**The trade-off.** In pre-LN, each layer *adds* its unnormalised output to the residual stream, and nothing ever scales the stream back down. So its magnitude keeps growing with depth: at initialisation its variance adds up layer by layer, and in trained models it often grows faster. Later layers' contributions become small relative to the growing stream, which shifts where the "effective" representation lives numerically. This is why fixes such as **sandwich LayerNorm** (normalising sub-layer outputs too) and **scaled residual initialisation** exist. GPT-2 itself scales the initial weights of each residual projection by $1/\sqrt{N}$, where $N$ is the number of residual layers, to slow this growth.

@fig fgpt_residual_growth | The size of the residual stream across depth for a stack of random blocks at initialisation (a toy simulation, d = 64, 24 layers). Post-LN resets it in every layer; pre-LN lets it accumulate.

### The feed-forward network

Each layer's second sub-layer is the same position-wise feed-forward network as in BERT:

$$\operatorname{FFN}(\mathbf{x}) = \mathbf{W}_2\,\operatorname{GELU}(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2,\qquad 768\to3{,}072\to768\ \text{(GPT-2 small)}.$$

Putting the pieces together, one GPT-2 layer is

$$\mathbf{X}' = \mathbf{X} + \operatorname{MultiHead}\big(\operatorname{LN}_1(\mathbf{X})\big),\qquad \mathbf{X}_{\text{out}} = \mathbf{X}' + \operatorname{FFN}\big(\operatorname{LN}_2(\mathbf{X}')\big).$$

#### Code: one pre-LN GPT block

```python
class Block(nn.Module):
    def __init__(self, d=768, n_heads=12):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-LN: normalise the copy, not the stream
        x = x + self.mlp(self.ln2(x))
        return x
```

### What changes with depth

Probing studies of GPT-style models find a progression similar to BERT's (Chapter 28):

- **Early layers** look at short, local windows and encode surface-level structure: the token itself, its neighbours, punctuation, spelling.
- **Middle layers** capture syntactic structure, including relations between words further apart (which noun a verb agrees with, where a clause ends).
- **Later layers** encode increasingly task-relevant, semantic and even somewhat abstract features, and in the last few layers, increasingly, "what should the next token be?".

@fig fgpt_layers | Roughly what the stack of decoder layers learns, from local surface patterns at the bottom to abstract, prediction-ready features at the top.

## Part 3: the output

### The final LayerNorm

After the last block, GPT-2 adds one more LayerNorm:

$$\mathbf{X}_{\text{final}} = \operatorname{LN}(\mathbf{X}_L).$$

Why? In a pre-LN stack, nothing normalises the residual stream itself, so the output of the last block has an **uncontrolled scale** (see the trade-off above). One final LayerNorm brings it back before it's turned into logits. Post-LN models don't need this, because their last operation is already a LayerNorm.

### Weight tying: the same matrix in and out

To turn the final vectors into scores over the vocabulary, GPT-2 reuses the **token embedding matrix**, transposed:

$$\boxed{\;\text{logits} = \mathbf{X}_{\text{final}}\,\mathbf{W}_{\text{tok}}^\top \in \mathbb{R}^{n\times V}\;}$$

This is **weight tying**. The intuition: "the representation that should activate token $t$'s output slot" and "the representation you get when you look up token $t$'s embedding" ought to live in a related space. Tying them also saves a lot of parameters: $50{,}257\times768 \approx 38.6$ million for GPT-2 small, nearly a third of the model.

@fig fgpt_tying | Weight tying. One V × d matrix is used twice: as a lookup table at the bottom (pick a row) and, transposed, as the output layer at the top (score every row against the final vector).

!!! example "Where do GPT-2 small's 124 million parameters live?"
    With $V = 50{,}257$, $n_{\max} = 1{,}024$, $d = 768$, 12 layers:

    - **Token embeddings:** $50{,}257\times768 = 38{,}597{,}376$.
    - **Position embeddings:** $1{,}024\times768 = 786{,}432$.
    - **One layer:** QKV $768\times2{,}304 + 2{,}304 = 1{,}771{,}776$; output projection $768^2 + 768 = 590{,}592$; FFN $768\times3{,}072 + 3{,}072 + 3{,}072\times768 + 768 = 4{,}722{,}432$; two LayerNorms $3{,}072$. Total $7{,}087{,}872$ (exactly the same as a BERT-base layer). Twelve layers: $85{,}054{,}464$.
    - **Final LayerNorm:** $1{,}536$.
    - **Output layer:** $0$ extra, because it's tied to the token embeddings.

    Total: **124,439,808**. BERT-base has 110 M only because its vocabulary is smaller (30,522) and its context shorter (512); it also adds segment embeddings and a pooler.

@fig fgpt_params | Where GPT-2 small's 124 M parameters live. The tied embedding table is almost a third of the model.

## Part 4: pretraining

### The autoregressive objective

GPT models text with the chain rule of probability, which is exact for any distribution:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P\big(x_t \mid x_1, x_2, \dots, x_{t-1}\big).$$

After the stack of layers, the probability of the next token comes straight from the logits at the **previous** position:

$$P(x_t \mid x_{<t}) = \operatorname{softmax}\big(\mathbf{X}_{\text{final}}[t-1]\;\mathbf{W}_{\text{tok}}^\top\big)\in\mathbb{R}^{V}.$$

That this depends only on $x_{<t}$ is guaranteed by the causal mask.

### The loss

Maximising the likelihood is minimising the negative log-likelihood, i.e. the cross-entropy summed over positions:

$$\mathcal{L} = -\sum_{t}\log P(x_t\mid x_{<t}) = -\sum_{t=1}^{T}\sum_{v=1}^{V} y_{t,v}\log\hat{p}_{t,v},$$

where $y_{t,v}$ is 1 for the true token and 0 otherwise. This is the same formula as BERT's masked-LM loss, except that BERT conditions each prediction on the **whole unmasked sequence**, left and right.

**Coverage.** BERT masks only about **15%** of tokens per sequence, so only those positions produce a loss. GPT computes a loss term at **every single position**. From the same sequence, GPT gets roughly six to seven times as many training signals.

@fig fgpt_coverage | Which positions produce a training signal. BERT predicts only the ~15% of tokens it masked; GPT predicts every next token.

### The shift-by-one trick

How do you train all those predictions in one pass? Feed the sequence in and compare each output with the **next** token:

- **Input:** $x_1, x_2, \dots, x_{T-1}$
- **Target:** $x_2, x_3, \dots, x_T$

Position $t$'s output logits are trained to predict $x_{t+1}$. This single shifted copy is how the chain-rule factorisation gets trained in **one forward and one backward pass per sequence**, with no input masking required (the causal mask inside attention does all the work).

@fig fgpt_shift | The shift-by-one trick: the targets are the inputs moved one place to the left, and every position contributes one cross-entropy term.

#### Code: the training step

```python
def lm_loss(model, ids):                  # ids: (B, T) token IDs
    inputs, targets = ids[:, :-1], ids[:, 1:]    # shift by one
    logits = model(inputs)                        # (B, T-1, V)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1))   # mean over every position
```

Documents in the training stream are separated by `<|endoftext|>` (ID 50256), so the model also learns where a text ends.

#### Code: GPT-2 with Hugging Face

```python
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
print(model.lm_head.weight is model.transformer.wte.weight)  # True: weights are tied

ids = tok("Machine learning is", return_tensors="pt").input_ids
out = model(ids, labels=ids)          # HF shifts the labels by one internally
print(out.loss)                       # mean cross-entropy over positions
gen = model.generate(ids, max_new_tokens=20, do_sample=True, top_p=0.9)
print(tok.decode(gen[0]))
```

## Part 5: from fine-tuning to prompting

How you *use* a pretrained GPT changed completely over three papers, and this is where GPT and BERT diverge most.

- **BERT** always adds a **task-specific head** (a small output layer on `[CLS]` or on each token) and fine-tunes.
- **GPT-1 (2018)** also fine-tuned, but kept the architecture unchanged: each task's input was turned into one token sequence with special delimiters (for entailment, premise `$` hypothesis; for multiple choice, one sequence per answer), a linear layer read the last position, and the language-modelling loss was kept as an auxiliary loss during fine-tuning.
- **GPT-2 (2019)**: **zero-shot task transfer**. Its paper ("Language Models are Unsupervised Multitask Learners") showed that a big enough language model trained on diverse web text can do tasks with **no fine-tuning at all**, just by phrasing the task as text to continue. Appending "TL;DR:" to an article makes it summarise; "english sentence = french sentence" pairs make it translate. It worked well enough to make the point.
- **GPT-3 (2020)**: **in-context (few-shot) learning**. Its paper ("Language Models are Few-Shot Learners") conditioned the model on a handful of input/output examples **in the prompt itself**, with no gradient updates, and showed this improves steadily with model size, sometimes matching fine-tuned systems.

@fig fgpt_paradigms | Three ways to use a pretrained GPT. GPT-1 fine-tuned the weights; GPT-2 showed zero-shot transfer from a prompt; GPT-3 learned tasks from a few examples in the prompt, with the weights frozen.

The weights never change in zero- and few-shot use: all the "learning" happens by conditioning. Chapter 31 looks at *why* that works and how to prompt well, and Chapter 34 at the instruction tuning and preference tuning that turned GPT-3 into ChatGPT.

!!! fun "GPT's exam technique"
    BERT reads the whole question paper, then fills in the blanks. GPT gets the paper one word at a time, under a strict invigilator (the causal mask) who covers everything it hasn't written yet. It's never allowed to go back and fix anything. Remarkably, if you train it on enough of the internet, it learns to answer questions nobody ever set, and occasionally to cite papers nobody ever wrote (Chapter 30 explains why).

!!! summary
    - **GPT** is a **decoder-only** transformer trained to predict the next token; position $i$ sees only $x_1,\dots,x_i$. GPT = BERT − segment embeddings − bidirectionality + a causal mask.
    - **Input:** **byte-level BPE** (GPT-2: 50,257 tokens, never an unknown token, but many tokens for non-English scripts); $\mathbf{X} = \mathbf{E}_{\text{tok}} + \mathbf{E}_{\text{pos}}$ with **learned absolute positions** ($n_{\max}$ = 1,024 for GPT-2, 2,048 for GPT-3); no segment embeddings.
    - **Attention:** $\operatorname{softmax}\big(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k} + \mathbf{M}\big)\mathbf{V}$ with $\mathbf{M}_{ij} = -\infty$ for $j>i$. Without the mask, training would let each position copy its target: near-zero loss, failure at generation.
    - **Pre-LN** (GPT-2 onwards): $\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + F(\operatorname{LN}(\mathbf{x}_\ell))$ gives $\partial\mathcal{L}/\partial\mathbf{x}_1 = \partial\mathcal{L}/\partial\mathbf{x}_L\prod(\mathbf{I}+\partial F_\ell/\partial\mathbf{x}_\ell)$, an identity gradient path; trains deep stacks (GPT-3: 96 layers) with little warm-up sensitivity. Trade-off: the residual stream grows with depth (hence scaled init, sandwich LN).
    - **FFN** with GELU as in BERT; a **final LayerNorm**; **weight-tied** output: logits $= \mathbf{X}_{\text{final}}\mathbf{W}_{\text{tok}}^\top$. GPT-2 small: 124,439,808 parameters.
    - **Pretraining:** $P(x_1..x_T) = \prod_t P(x_t\mid x_{<t})$; cross-entropy at **every** position (vs BERT's ~15%), trained with the **shift-by-one** trick in one pass.
    - **Use:** GPT-1 fine-tuned; GPT-2 showed zero-shot transfer; GPT-3 showed few-shot in-context learning with frozen weights.

!!! check
    1. What three changes turn BERT's architecture into GPT's? <span class="ans">Answer: drop segment embeddings, drop bidirectional attention, add a causal mask (GPT-2 also moves to pre-LN and adds a final LayerNorm).</span>
    2. Why does GPT-2 never produce an unknown token? <span class="ans">Answer: byte-level BPE starts from all 256 byte values, so any UTF-8 string can be written with vocabulary entries.</span>
    3. In the mask example, why is the last row of A the same with and without the mask? <span class="ans">Answer: the last position may attend to every position, so no entries in its row are masked.</span>
    4. What would happen if you trained GPT without the causal mask? <span class="ans">Answer: each position could read the token it must predict, so training loss would collapse while the model learned nothing usable at generation time, when the future isn't available.</span>
    5. Write ∂x_{ℓ+1}/∂x_ℓ for a pre-LN layer and explain what the I buys you. <span class="ans">Answer: I + ∂F/∂x_ℓ; the identity gives an unscaled gradient path from the loss to every layer.</span>
    6. Why does GPT-2 need a final LayerNorm when BERT doesn't? <span class="ans">Answer: pre-LN never normalises the residual stream itself, so its scale after the last block is uncontrolled; BERT's post-LN already ends each layer with a LayerNorm.</span>
    7. How many parameters does weight tying save in GPT-2 small? <span class="ans">Answer: 50,257 × 768 ≈ 38.6 million.</span>
    8. A 1,000-token sequence: about how many loss terms does BERT get, and how many does GPT get? <span class="ans">Answer: BERT about 150 (15%); GPT 999 (every position except the first has a target).</span>

!!! interview
    - *"Walk me through a GPT forward pass."* BPE → token + learned position embeddings → N pre-LN blocks (causal multi-head attention, GELU FFN, residuals) → final LN → logits via the tied embedding matrix → softmax → sample → append → repeat.
    - *"Why the causal mask, and how is it implemented?"* Train/inference consistency and no target leakage; add −∞ above the diagonal before the softmax; enables parallel training over all positions.
    - *"Pre-LN vs post-LN?"* Where LN sits; pre-LN keeps an identity gradient path ($\prod(\mathbf{I}+\partial F/\partial\mathbf{x})$), trains deep models with less warm-up; post-LN can have slightly better final quality but is unstable at depth; pre-LN's residual stream grows, so add a final LN and scale residual init.
    - *"BERT vs GPT?"* Encoder vs decoder; bidirectional vs causal; MLM (15%) vs next-token (100% of positions); segment embeddings vs none; post-LN vs pre-LN; task heads vs prompting.
    - *"What is weight tying and why use it?"* Output layer = embedding matrixᵀ; shared input/output token space; saves V × d parameters.
    - *"Zero-shot vs few-shot vs fine-tuning?"* Instruction only vs examples in the prompt (weights frozen) vs gradient updates on task data.

!!! source
    Based on the author's handwritten GPT notes (decoder-only definition; "BERT minus segment embeddings, minus bidirectionality, plus a mask"; byte-level BPE and the GPT-2/GPT-3 sizes; the input matrix; the decoder layer step by step and the reason for the causal mask; post-LN vs pre-LN with the gradient-product argument, depth scaling, warm-up sensitivity and the residual-growth trade-off; the FFN; what layers learn; final LayerNorm; weight tying; the autoregressive objective and cross-entropy; coverage vs BERT; the shift-by-one trick; zero-shot and few-shot use). Also Radford et al., *Improving Language Understanding by Generative Pre-Training* (2018: GPT-1 architecture, task-specific input transformations, auxiliary LM loss); Radford et al., *Language Models are Unsupervised Multitask Learners* (2019: GPT-2 sizes, byte-level BPE, pre-LN, final LayerNorm, 1/√N residual initialisation, zero-shot results); Brown et al., *Language Models are Few-Shot Learners* (2020: GPT-3 sizes, alternating sparse attention, in-context learning); Xiong et al., *On Layer Normalization in the Transformer Architecture* (ICML 2020: gradients of post-LN vs pre-LN, warm-up); Press and Wolf (2017) on tying input and output embeddings; Alammar & Grootendorst Chapters 2 and 3 (tokenisers, the forward pass of a generative LLM). Token IDs are from GPT-2's `r50k_base` encoding.
