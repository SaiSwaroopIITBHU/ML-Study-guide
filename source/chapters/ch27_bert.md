---
title: BERT, from Scratch
short: BERT
subtitle: The encoder that reads in both directions
quip: "GPT reads a sentence like a novel, one word at a time, no peeking ahead. I read it like an exam paper: everything at once, then I fill in the blanks."
learn: Explain why BERT reads in both directions and how that differs from GPT and ELMo | Turn raw text into BERT's input matrix X = T + P + S, with WordPiece, special tokens and the three embeddings | Walk through one encoder layer with exact shapes, and derive why attention divides by √d_k | Explain residual connections, layer normalisation and GELU, and what each of the 12 layers tends to learn | Describe both pretraining tasks, masked language modelling (15%, 80/10/10) and next-sentence prediction, with their losses | Fine-tune BERT for classification, sentence pairs, tagging and question answering, and read the paper's results and ablations
mood: wow
---

## Why BERT?

By 2018, NLP had a recipe that clearly worked: **pretrain** a model on a mountain of unlabelled text, then **reuse** what it learned on a small labelled task. There were two ways to reuse it:

- **Feature-based** (ELMo, Peters et al. 2018): run the pretrained network, take its hidden vectors as extra input features, and train your own task-specific model on top.
- **Fine-tuning** (OpenAI GPT, Radford et al. 2018): add a small output layer and train the *whole* pretrained network a little more on your task.

Both used **language modelling** to pretrain: predict the next word from the words before it. That objective has a built-in blind spot. A left-to-right model reading "The **bank** of the river" has to build its representation of "bank" before it sees "river". ELMo patched this by training one LSTM left-to-right, another right-to-left, and gluing their outputs together; but each half still saw only one side, and they never interacted inside the network.

In October 2018, Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova at Google published **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**. The name says what it is:

> **B**idirectional **E**ncoder **R**epresentations from **T**ransformers.

- **Encoder only.** BERT keeps the encoder half of the Transformer from Chapter 26 and throws the decoder away. It is built to *understand* text, not to generate it.
- **Bidirectional.** Every token attends to every other token, left *and* right, in every layer. There is no causal mask.
- **Pretrain once, fine-tune everywhere.** The same network, plus one small output layer, set new state-of-the-art results on eleven NLP tasks.

@fig fbert_three_models | BERT, GPT and ELMo side by side (redrawn from Figure 3 of the BERT paper). In BERT every layer connects every position to every other position. GPT only connects each position to those on its left. ELMo concatenates two separately trained one-directional LSTMs.

!!! intuition "Why not just train a bidirectional language model?"
    If you try to predict word $i$ while letting the network see all words, including word $i$ itself, the task is trivial: copy the input. Even if you hide word $i$ from its own position, after two bidirectional layers the information leaks back in through its neighbours ("each word could indirectly see itself", as the paper puts it). BERT's trick is to **hide some words in the input itself** and ask the model to recover them. That is the masked language model, and it is the whole reason bidirectional pretraining became possible.

@fig fbert_pretrain_finetune | The BERT workflow (redrawn from Figure 1 of the paper). Pretraining: unlabelled sentence pairs, two objectives. Fine-tuning: the same weights, a new tiny head per task.

## The architecture at a glance

BERT is a stack of identical Transformer encoder layers sitting on top of an embedding layer:

@fig fbert_pipeline | From raw text to contextual embeddings, with the shape of the data at every step (BERT-base, a sentence of n tokens).

The paper released two sizes. $L$ is the number of layers, $H$ the hidden size (every token is a vector of $H$ numbers all the way up the stack) and $A$ the number of attention heads.

| | Layers $L$ | Hidden size $H$ | Heads $A$ | Head size $H/A$ | Feed-forward size | Parameters |
|---|---|---|---|---|---|---|
| **BERT-base** | 12 | 768 | 12 | 64 | 3,072 | 110 M |
| **BERT-large** | 24 | 1,024 | 16 | 64 | 4,096 | 340 M |

BERT-base was deliberately made the same size as OpenAI GPT so the two could be compared fairly. The only big architectural difference is the attention mask.

!!! example "Where do 110 million parameters live?"
    Count them yourself for BERT-base (vocabulary $V = 30{,}522$, $H = 768$, feed-forward size $4H = 3{,}072$):

    - **Embeddings:** token $30{,}522\times768$ + position $512\times768$ + segment $2\times768$ + a LayerNorm ($2\times768$) $= 23{,}837{,}184$.
    - **One attention block:** four $768\times768$ matrices ($W_Q, W_K, W_V, W_O$) plus biases $= 4\times(768^2+768) = 2{,}362{,}368$.
    - **One feed-forward block:** $768\times3{,}072 + 3{,}072 + 3{,}072\times768 + 768 = 4{,}722{,}432$.
    - **Two LayerNorms per layer:** $4\times768 = 3{,}072$. One layer in total: $7{,}087{,}872$. Twelve layers: $85{,}054{,}464$.
    - **Pooler** (a $768\times768$ layer on [CLS], used for next-sentence prediction): $590{,}592$.

    Total: **109,482,240 ≈ 110 M**. Two thirds of the weights are in the feed-forward blocks, and more than a fifth are in the token embedding table alone.

@fig fbert_params | Where BERT-base's 110 million parameters are. The feed-forward layers dominate.

## From raw text to the input matrix X

Before any attention happens, a sentence has to become a matrix of numbers. BERT builds it from three ingredients:

$$\mathbf{X} = \mathbf{T} + \mathbf{P} + \mathbf{S} \in \mathbb{R}^{n\times d}$$

where $\mathbf{T}$ says **what** each token is, $\mathbf{P}$ says **where** it is, and $\mathbf{S}$ says **which sentence** it belongs to. Let's build each one for the sentence "I love NLP", with $d = 768$.

### Step 1: WordPiece tokenisation

BERT doesn't use whole words. A whole-word vocabulary would need to be enormous to cover every word form ("play", "plays", "played", "playing", "replay"…) and would still choke on rare or new words, which all collapse into one useless `[UNK]` token.

BERT uses **WordPiece**, a subword tokeniser (Chapter 27 compares it with BPE). Common words stay whole; rarer words are split into known pieces. A piece that continues the previous one, with no space before it, is marked with **`##`**:

- "playing" → `play`, `##ing`
- "NLP" (after lowercasing) → `nl`, `##p`
- "tokenization" → `token`, `##ization`

Any word can be spelled from pieces, so almost nothing is ever unknown, and the vocabulary stays a manageable size: the paper describes "a 30,000 token vocabulary"; the released uncased model has exactly **30,522** entries.

Then BERT adds **special tokens**:

- **`[CLS]`** ("classification") is put at the start of *every* input. It's not a word, so it has no meaning of its own; through attention it collects information from the whole sequence, and its final vector is used as the summary of the input for classification tasks.
- **`[SEP]`** ("separator") marks the end of a sentence, and separates sentence A from sentence B when the input is a pair.
- **`[MASK]`** stands in for hidden words during pretraining.
- **`[PAD]`** fills shorter sequences up to the batch length; the model is told to ignore it.

So "I love NLP" becomes `[CLS] i love nl ##p [SEP]`, six tokens. Each token is then replaced by its row number in the vocabulary:

@fig fbert_wordpiece | "I love NLP" through BERT's tokeniser (bert-base-uncased): six tokens and their vocabulary IDs.

### Step 2: token embeddings

BERT owns one big learnable matrix, the **token embedding table**

$$\mathbf{E}_{\text{tok}} \in \mathbb{R}^{V\times d} = \mathbb{R}^{30{,}522\times768}.$$

Turning a token ID into a vector is just **looking up a row**: token ID $t_i$ gives the vector $\mathbf{e}_i = \mathbf{E}_{\text{tok}}[t_i,:] \in \mathbb{R}^{768}$. For example $\mathbf{e}_{\texttt{[CLS]}} = \mathbf{E}_{\text{tok}}[101,:]$. Stacking the six looked-up rows gives

$$\mathbf{T} = \begin{bmatrix}\mathbf{e}_{\texttt{[CLS]}}\\ \mathbf{e}_{\texttt{i}}\\ \mathbf{e}_{\texttt{love}}\\ \mathbf{e}_{\texttt{nl}}\\ \mathbf{e}_{\texttt{\#\#p}}\\ \mathbf{e}_{\texttt{[SEP]}}\end{bmatrix} \in \mathbb{R}^{n\times d} = \mathbb{R}^{6\times768}.$$

@fig fbert_lookup | An embedding lookup is row selection: each token ID picks one row of the 30,522 × 768 table, and the rows are stacked into T.

!!! math "A lookup is a matrix product in disguise"
    If $\mathbf{o}_i\in\{0,1\}^V$ is the one-hot vector for token $t_i$, then $\mathbf{e}_i = \mathbf{o}_i\mathbf{E}_{\text{tok}}$. Libraries skip the multiplication and index the row directly, but this view explains why the table is learned by ordinary backpropagation: only the rows of tokens that appeared in the batch receive a gradient.

### Step 3: position embeddings

Self-attention, on its own, has no idea of order. It treats its input as a **set**: shuffle the tokens and every token's output is the same, just shuffled (the operation is *permutation-equivariant*). Without extra help, "dog bites man" and "man bites dog" would produce exactly the same token vectors, though they mean very different things.

@fig fbert_permutation | Without position information, attention sees a bag of tokens: both sentences give each word exactly the same output vector.

The original Transformer added fixed sinusoidal position codes (Chapter 26). BERT instead **learns** them: a second table

$$\mathbf{E}_{\text{pos}} \in \mathbb{R}^{n_{\max}\times d},\qquad n_{\max} = 512,$$

where position $i$ looks up row $i$ to get $\mathbf{p}_i\in\mathbb{R}^{d}$. Stacking rows $0$ to $n-1$ gives $\mathbf{P}\in\mathbb{R}^{n\times d}$. Learned positions are simple and work well when the maximum length is fixed, but they are also why BERT cannot read past 512 tokens: there is simply no row 513.

### Step 4: segment embeddings

For tasks that take a **pair** of sentences (next-sentence prediction, question answering, natural-language inference), BERT must know which sentence each token belongs to. A third table has just two rows:

$$\mathbf{E}_{\text{seg}} \in \mathbb{R}^{2\times d}\qquad\text{(row 0 = sentence A, row 1 = sentence B)}.$$

Every token is tagged 0 or 1, looks up its row, and these stack into $\mathbf{S}\in\mathbb{R}^{n\times d}$. For a single sentence, everything is segment 0. (Hugging Face calls these tags `token_type_ids`.)

### Step 5: add them up

$$\boxed{\;\mathbf{X} = \mathbf{T} + \mathbf{P} + \mathbf{S}\;}\qquad \mathbf{X}_0 = \operatorname{Dropout}\big(\operatorname{LayerNorm}(\mathbf{X})\big)$$

A LayerNorm and dropout (rate 0.1) are applied before the sum enters the first encoder layer.

@fig fbert_input_repr | BERT's input representation (redrawn from Figure 2 of the paper): for every token, token + segment + position embeddings are added element-wise.

!!! intuition "Why add, not concatenate?"
    Adding lets all three signals live in the same $d$-dimensional space without making the vectors three times longer, and the network learns, through training, to pull "what token" apart from "where" and "which sentence". It also loses less than it seems. Concatenate the three one-hot vectors $[\mathbf{o}^{\text{tok}};\mathbf{o}^{\text{pos}};\mathbf{o}^{\text{seg}}]$ and multiply by one big stacked matrix $[\mathbf{E}_{\text{tok}};\mathbf{E}_{\text{pos}};\mathbf{E}_{\text{seg}}]$: the result is *exactly* $\mathbf{e}+\mathbf{p}+\mathbf{s}$. So summing is the same as concatenating the one-hot inputs and applying one linear layer. In 768 dimensions there is plenty of room for the three signals to occupy nearly separate directions.

#### Code: Look inside BERT's embedding layer

```python
from transformers import AutoTokenizer, AutoModel
import torch

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased")

enc = tok("I love NLP", return_tensors="pt")
print(tok.convert_ids_to_tokens(enc["input_ids"][0]))
# ['[CLS]', 'i', 'love', 'nl', '##p', '[SEP]']
print(enc["input_ids"])       # tensor([[101, 1045, 2293, 17953, 2361, 102]])
print(enc["token_type_ids"])  # all zeros: one sentence = segment A

emb = bert.embeddings
n = enc["input_ids"].shape[1]
T = emb.word_embeddings(enc["input_ids"])             # (1, 6, 768)
P = emb.position_embeddings(torch.arange(n))[None]    # (1, 6, 768)
S = emb.token_type_embeddings(enc["token_type_ids"])  # (1, 6, 768)
X0 = emb.LayerNorm(T + P + S)   # enters layer 1 (dropout is off in eval mode)
```

## Inside one encoder layer

The encoder layer is where the model starts relating tokens to each other. BERT-base stacks 12 identical copies (each with its own weights). One layer does two things, each wrapped in a residual connection and a LayerNorm:

$$\mathbf{H} = \operatorname{LayerNorm}\big(\mathbf{X} + \operatorname{MultiHead}(\mathbf{X})\big),\qquad \mathbf{X}_{\text{out}} = \operatorname{LayerNorm}\big(\mathbf{H} + \operatorname{FFN}(\mathbf{H})\big).$$

@fig fbert_encoder_layer | One BERT encoder layer with the shape of the data at every step (BERT-base, n tokens, 12 heads of size 64).

We'll walk through it in order, following "[CLS] i love nl ##p [SEP]".

### Queries, keys and values

Each token needs to ask the others a question, advertise what it has to offer, and hand over content. So each token vector is projected three ways (Chapter 26 has the full story):

- **Query** $\mathbf{q}_i$: the current token's *question* to the rest of the sequence.
- **Key** $\mathbf{k}_j$: what token $j$ *offers*, the thing queries are matched against.
- **Value** $\mathbf{v}_j$: the *content* that gets passed along once a match is found.

$$\mathbf{Q} = \mathbf{X}\mathbf{W}_Q,\qquad \mathbf{K} = \mathbf{X}\mathbf{W}_K,\qquad \mathbf{V} = \mathbf{X}\mathbf{W}_V,\qquad \mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V\in\mathbb{R}^{d\times d_k}$$

so $\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{n\times d_k}$. In BERT-base each head has $d_k = 64$.

### Scores: why QKᵀ and not KQᵀ?

The raw attention scores are $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top\in\mathbb{R}^{n\times n}$, with entry $(i,j) = \mathbf{q}_i\cdot\mathbf{k}_j$.

- With $\mathbf{Q}\mathbf{K}^\top$, **row $i$** answers "how does token $i$'s *question* match every token's *offer*?"
- With $\mathbf{K}\mathbf{Q}^\top$ (the transpose), row $i$ would answer "how relevant is token $i$'s offer to everyone else's question?"

Both contain the same numbers. The convention $\mathbf{Q}\mathbf{K}^\top$ is chosen so that, after a **row-wise** softmax, each row is one query token's own probability distribution over what to attend to.

### Why divide by √d_k? (the derivation)

Assume each component of $\mathbf{q}$ and $\mathbf{k}$ is independent with mean 0 and variance 1 (roughly what a well-initialised network produces). The score is

$$\mathbf{q}\cdot\mathbf{k} = \sum_{i=1}^{d_k} q_i k_i.$$

Each term has mean $\mathbb{E}[q_ik_i] = \mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0$ and variance

$$\operatorname{Var}(q_ik_i) = \mathbb{E}[q_i^2k_i^2] - \big(\mathbb{E}[q_ik_i]\big)^2 = \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] - 0 = 1\cdot1 = 1.$$

The terms are independent, so their variances add:

$$\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = \sum_{i=1}^{d_k}\operatorname{Var}(q_ik_i) = d_k.$$

The **standard deviation of a raw score grows like $\sqrt{d_k}$**: about 8 for $d_k = 64$. That is a problem because these scores go into a softmax. With inputs spread over ±16 or so, the softmax becomes extremely peaked: the largest score takes almost all the weight (close to 1) and the rest get almost 0. In that saturated regime the softmax's gradient is tiny nearly everywhere, so learning stalls: a vanishing-gradient problem caused by the size of the scores, not by depth.

The fix is to divide by $\sqrt{d_k}$:

$$\operatorname{Var}\!\left(\frac{\mathbf{q}\cdot\mathbf{k}}{\sqrt{d_k}}\right) = \frac{1}{d_k}\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = \frac{d_k}{d_k} = 1.$$

@fig fbert_scaling | A simulation with d_k = 64. Left: raw dot products have standard deviation ≈ 8; scaled ones ≈ 1. Right: the same eight scores through a softmax: unscaled, one token grabs almost all the attention; scaled, the weights stay soft and trainable.

### Softmax, row by row, and the padding mask

Next, each row of scores becomes a probability distribution:

$$\mathbf{A} = \operatorname{softmax}_{\text{row}}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\in\mathbb{R}^{n\times n},\qquad \sum_j A_{ij} = 1.$$

Why rows? A row is **one coherent decision**: token $i$ deciding how to spend its 100% attention budget across the sequence. Normalising a *column* would instead mix together the unrelated questions of different tokens that happen to be asking about token $j$.

$\mathbf{M}$ is the **attention mask**. In a batch, short sentences are padded with `[PAD]` up to the longest one. Padding must not receive attention, so every score in a **`[PAD]` column** (a pad *key*) gets $-\infty$ added before the softmax (in practice a large negative number such as $-10{,}000$). Since $e^{-\infty} = 0$, those weights become exactly 0. There is **no causal mask**: unlike GPT, row $i$ may attend to positions after $i$.

@fig fbert_mask | Left: BERT's attention weights for a padded input. Every token sees every real token in both directions; [PAD] columns are masked to zero. Right: a GPT-style causal mask for comparison, where each token sees only itself and the past.

### The weighted sum

$$\mathbf{Z} = \mathbf{A}\mathbf{V}\in\mathbb{R}^{n\times d_k},\qquad \mathbf{z}_i = \sum_{j=1}^{n} A_{ij}\,\mathbf{v}_j.$$

This is where **contextual embeddings** are born. Before this step, the vector for "love" was the same in every sentence. Afterwards, $\mathbf{z}_{\texttt{love}}$ is a blend of the value vectors of all tokens, weighted by how relevant each was to "love", so it carries information from "i" and from "nl ##p" too. Put "love" in a different sentence and you get a different vector.

### Multi-head attention

One attention pattern can't capture everything at once: syntax, coreference, nearby words and topic all want different weights. BERT-base runs **12 heads in parallel**, each with its own $\mathbf{W}_Q^{(h)},\mathbf{W}_K^{(h)},\mathbf{W}_V^{(h)}\in\mathbb{R}^{768\times64}$, giving 12 outputs $\mathbf{Z}^{(h)}\in\mathbb{R}^{n\times64}$. They are concatenated side by side (column-wise) and mixed by an output matrix:

$$\operatorname{MultiHead}(\mathbf{X}) = \operatorname{Concat}\big(\mathbf{Z}^{(1)},\ldots,\mathbf{Z}^{(12)}\big)\,\mathbf{W}_O,\qquad \underbrace{\operatorname{Concat}}_{n\times(12\cdot64)\,=\,n\times768},\quad \mathbf{W}_O\in\mathbb{R}^{768\times768}.$$

Why $\mathbf{W}_O$? Concatenation only places the heads' findings next to each other; they don't interact. $\mathbf{W}_O$ lets every output dimension draw on all 12 heads, blending them into one richer representation. Note the cost: 12 heads of size 64 cost about the same as one head of size 768.

@fig fbert_multihead | Twelve heads, each producing n × 64, are concatenated to n × 768 and mixed by W_O.

### Residual connections

After attention, BERT adds the layer's input back: $\mathbf{X}' = \mathbf{X} + \operatorname{MultiHead}(\mathbf{X})$. Why?

The network's output is a composition of many layers, $f_{12}(f_{11}(\cdots f_1(\mathbf{x})))$, and backpropagation multiplies one Jacobian per layer:

$$\frac{\partial L}{\partial\mathbf{x}} = \frac{\partial L}{\partial\,\text{output}}\;\mathbf{J}_{12}\,\mathbf{J}_{11}\cdots\mathbf{J}_1.$$

A product of many matrices is fragile. If the Jacobians tend to shrink vectors, the gradient fades exponentially with depth (vanishing gradients); if they tend to stretch them, it blows up. With a residual connection, each layer computes $\mathbf{x}' = \mathbf{x} + F(\mathbf{x})$, so

$$\frac{\partial\mathbf{x}'}{\partial\mathbf{x}} = \mathbf{I} + \frac{\partial F}{\partial\mathbf{x}}.$$

The identity term gives the gradient a **direct path** through every layer: even if $\partial F/\partial\mathbf{x}$ is small, a gradient of useful size always gets through. It also means each layer only has to learn a *correction* to its input, which is easier than learning a whole new representation.

@fig fbert_residual | Simulated gradient size as it flows back through 12 layers of random weights. Without residuals it decays geometrically; with them it stays usable.

### Layer normalisation

Residual additions keep piling new values onto the same vector, so the scale of activations can drift from layer to layer, and later layers would waste effort adapting to that drift instead of learning patterns. (This drifting is often called *internal covariate shift*, the name from the BatchNorm paper; today the simpler explanation is that normalising keeps every layer's inputs at a stable scale, which makes optimisation smoother.) So BERT normalises right after each residual addition:

$$\operatorname{LayerNorm}(\mathbf{x}) = \boldsymbol{\gamma}\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\varepsilon}} + \boldsymbol{\beta},\qquad \mu = \frac{1}{d}\sum_{j=1}^{d}x_j,\quad \sigma^2 = \frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2.$$

- The statistics are computed **per token**, across that token's 768 features. Each token is normalised on its own, independent of the batch and of the other tokens (unlike BatchNorm, which normalises each feature across the batch).
- $\boldsymbol{\gamma},\boldsymbol{\beta}\in\mathbb{R}^{768}$ are **learned** and **shared by all tokens**. Why undo the normalisation we just did? Forcing every vector to mean 0 and variance 1 can be too restrictive; some features are more useful shifted or rescaled downstream, and $\boldsymbol{\gamma},\boldsymbol{\beta}$ let the model choose. $\varepsilon$ (about $10^{-12}$ in BERT) avoids division by zero.

@fig fbert_layernorm | LayerNorm normalises each token's 768 features (one row); BatchNorm normalises each feature across a batch (one column).

!!! pitfall "Post-LN versus pre-LN"
    BERT, like the original Transformer, is **post-LN**: LayerNorm comes *after* each residual addition, $\operatorname{LayerNorm}(\mathbf{x}+F(\mathbf{x}))$, and there are **two** per layer, one after attention and one after the feed-forward block. Most modern LLMs (GPT-2 onward, Chapter 30) are **pre-LN**: $\mathbf{x}+F(\operatorname{LayerNorm}(\mathbf{x}))$, which is more stable to train when very deep and needs less learning-rate warm-up. If you read code, check which one you're looking at.

### The feed-forward network and GELU

Attention moves information *between* tokens. The feed-forward network then processes each token **on its own** (the same weights applied at every position), expanding to 4× the width and back:

$$\operatorname{FFN}(\mathbf{x}) = \operatorname{GELU}(\mathbf{x}\mathbf{W}_1+\mathbf{b}_1)\,\mathbf{W}_2+\mathbf{b}_2,\qquad \mathbf{W}_1\in\mathbb{R}^{768\times3072},\ \mathbf{W}_2\in\mathbb{R}^{3072\times768}.$$

BERT uses **GELU**, the Gaussian Error Linear Unit (Hendrycks and Gimpel, 2016):

$$\operatorname{GELU}(x) = x\,\Phi(x) \approx 0.5\,x\left(1+\tanh\!\left[\sqrt{2/\pi}\,\big(x+0.044715\,x^3\big)\right]\right),$$

where $\Phi$ is the standard normal CDF. Read it as "keep $x$ with probability $\Phi(x)$": large positive inputs pass almost unchanged, large negative ones are nearly zeroed, and in between the gate is soft.

Why GELU rather than ReLU?

1. **No hard zero.** Slightly negative inputs still give a small output and a non-zero gradient, so neurons are less likely to "die".
2. **Smooth.** It's differentiable everywhere (ReLU has a kink at 0), which tends to make optimisation a little smoother.

@fig fbert_gelu | GELU versus ReLU (left) and their derivatives (right). GELU is smooth and lets small negative values through.

Then the second residual connection and LayerNorm: $\mathbf{X}_{\text{out}} = \operatorname{LayerNorm}(\mathbf{H}+\operatorname{FFN}(\mathbf{H}))$. That is one complete encoder layer. Its output has the same shape as its input, $n\times768$, so twelve of them stack neatly.

#### Code: A BERT encoder layer from scratch

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class BertLayer(nn.Module):
    def __init__(self, d=768, heads=12, d_ff=3072, p=0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d, d) for _ in range(4))
        self.ln1 = nn.LayerNorm(d, eps=1e-12)
        self.ln2 = nn.LayerNorm(d, eps=1e-12)
        self.ffn = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(),
                                 nn.Linear(d_ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, pad_mask):
        # x: (B, n, d); pad_mask: (B, n), True for real tokens
        B, n, d = x.shape
        def split(t):                                     # (B, h, n, dk)
            return t.view(B, n, self.h, self.dk).transpose(1, 2)
        q, k, v = split(self.Wq(x)), split(self.Wk(x)), split(self.Wv(x))
        s = q @ k.transpose(-2, -1) / math.sqrt(self.dk)  # (B, h, n, n)
        s = s.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        a = self.drop(F.softmax(s, dim=-1))               # row-wise softmax
        z = (a @ v).transpose(1, 2).reshape(B, n, d)      # concat the heads
        x = self.ln1(x + self.drop(self.Wo(z)))           # residual + post-LN
        return self.ln2(x + self.drop(self.ffn(x)))       # residual + post-LN
```

## What the twelve layers learn

Stacking twelve layers isn't just "more of the same". Researchers probed BERT's layers by training small classifiers on each layer's vectors (Tenney, Das and Pavlick, 2019, *BERT Rediscovers the Classical NLP Pipeline*; Jawahar, Sagot and Seddah, 2019, *What Does BERT Learn about the Structure of Language?*). The broad picture:

- **Lower layers** (roughly 1–4) capture **surface** features: word pieces, word position, sentence length, part of speech.
- **Middle layers** capture **syntax**: phrase structure, subject–verb agreement, dependency relations.
- **Upper layers** shift toward **semantics and the pretraining task**: coreference, semantic roles, meanings that depend on the whole sentence.

These are tendencies, not hard boundaries, and information is spread across layers. It's also why the *last* layer isn't always the best one to take features from (see the feature-based results later).

@fig fbert_layers | A rough map of what BERT-base's layers tend to encode, from probing studies.

Individual attention heads also specialise. Clark et al. (2019, *What Does BERT Look At?*) found heads that attend to the next or previous token, heads that link verbs to their objects or nouns to their determiners, heads that resolve coreference, and many heads that attend heavily to `[SEP]` or to punctuation, apparently as a "no-op" when they have nothing useful to do.

## Pretraining task 1: masked language modelling

BERT is pretrained on **two objectives at the same time**. The first is the **masked language model (MLM)**, inspired by the *Cloze* test (fill in the blanks) from 1953.

Take the input, choose **15% of the WordPiece tokens** at random, and ask the model to predict the original token at those positions. Of the chosen tokens:

- **80%** are replaced by `[MASK]`: "my dog is hairy" → "my dog is `[MASK]`"
- **10%** are replaced by a **random** token: "my dog is apple"
- **10%** are left **unchanged**: "my dog is hairy"

In all three cases the model must output "hairy" at that position. The other 85% of tokens are not predicted at all.

@fig fbert_mlm | Masked language modelling on one sequence. 15% of positions are selected; each selected token is masked, randomised or kept, and the model predicts the original token at all selected positions.

!!! intuition "Why not always use [MASK]?"
    `[MASK]` never appears when BERT is fine-tuned or used. If every selected token were `[MASK]`, the model could learn a lazy rule: "only build careful predictions where I see `[MASK]`; elsewhere just trust the input token". That creates a mismatch between pretraining and real use. Mixing in random and unchanged tokens means the model **can't tell which tokens it will be asked about, or whether the token it sees is genuine**, so it has to build a good contextual representation of *every* token. The random replacements happen to only 1.5% of all tokens (10% of 15%), which is too little to hurt its language understanding.

The paper tested other mixes (Table 8). Pure `[MASK]` was slightly worse, especially when BERT's vectors were used as fixed features, and using only random replacement was clearly worse:

| Masking mix (MASK / same / random) | MNLI dev | NER dev (fine-tuned) | NER dev (feature-based) |
|---|---|---|---|
| **80 / 10 / 10 (BERT)** | 84.2 | **95.4** | **94.9** |
| 100 / 0 / 0 | 84.3 | 94.9 | 94.0 |
| 80 / 0 / 20 | 84.1 | 95.2 | 94.6 |
| 80 / 20 / 0 | 84.4 | 95.2 | 94.7 |
| 0 / 20 / 80 | 83.7 | 94.8 | 94.6 |
| 0 / 0 / 100 | 83.6 | 94.9 | 94.6 |

### The MLM head and its loss

Let $\mathbf{x}_i^{(12)}\in\mathbb{R}^{768}$ be the final-layer vector at a selected position $i$. The **MLM head** first applies a small transform, then scores every vocabulary word using the **token embedding matrix itself**:

$$\mathbf{h}_i = \operatorname{LayerNorm}\big(\operatorname{GELU}(\mathbf{x}_i^{(12)}\mathbf{W}_t+\mathbf{b}_t)\big),\qquad \text{logits}_i = \mathbf{h}_i\,\mathbf{E}_{\text{tok}}^\top + \mathbf{b}_{\text{out}}\in\mathbb{R}^{30{,}522}.$$

Reusing $\mathbf{E}_{\text{tok}}$ as the output layer is called **weight tying**: the vector used to *read* a word and the vector used to *predict* it are the same, which saves 23 million parameters and tends to help. The probability of each vocabulary word $w$ is $P(w) = \operatorname{softmax}(\text{logits}_i)_w$, and the loss is the average cross-entropy over the set $\mathcal{M}$ of selected positions, where $w_i^\*$ is the original token:

$$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\log P\big(w_i^\* \mid \tilde{\mathbf{x}}\big),$$

with $\tilde{\mathbf{x}}$ the corrupted input.

@fig fbert_mlm_head | The MLM head: transform, multiply by the tied embedding matrix, softmax over 30,522 tokens, cross-entropy against the original token.

!!! pitfall "The price of 15%"
    A left-to-right language model gets a training signal at every position; BERT gets one at only 15% of positions. Mask more and each prediction has less context to work with; mask less and training gets even slower. The paper found MLM does converge a little more slowly than a left-to-right model, but it beats it in accuracy almost from the start, so the trade is worth it. (Later, ELECTRA found a way to learn from every token; see the end of this chapter.)

#### Code: Masking a batch, the 80/10/10 way

```python
import torch

def mask_tokens(ids, mask_id=103, vocab=30522, special=(0, 101, 102), p=0.15):
    labels = ids.clone()
    prob = torch.full(ids.shape, p)
    for s in special:                   # never mask [PAD], [CLS], [SEP]
        prob[ids == s] = 0.0
    chosen = torch.bernoulli(prob).bool()
    labels[~chosen] = -100              # -100 is ignored by cross-entropy
    ids = ids.clone()
    coin = lambda q: torch.bernoulli(torch.full(ids.shape, q)).bool()
    to_mask = coin(0.8) & chosen
    ids[to_mask] = mask_id                                   # 80%: [MASK]
    to_rand = coin(0.5) & chosen & ~to_mask
    ids[to_rand] = torch.randint(vocab, ids.shape)[to_rand]  # 10%: random
    return ids, labels                           # last 10%: left unchanged
```

(Half of the remaining 20% is randomised, giving 10% random and 10% unchanged.)

## Pretraining task 2: next-sentence prediction

Many tasks, such as question answering and natural-language inference, depend on the **relationship between two sentences**, which word-level prediction doesn't directly teach. So BERT also learns **next-sentence prediction (NSP)**. Each pretraining example is a pair `[CLS] A [SEP] B [SEP]` where:

- **50% of the time**, B is the sentence that actually follows A in the corpus (label **IsNext**);
- **50% of the time**, B is a random sentence from the corpus (label **NotNext**).

@fig fbert_nsp | Next-sentence prediction: the [CLS] vector goes through the pooler and a two-way classifier.

The classifier reads the final `[CLS]` vector. In the released model it first passes through a **pooler**, a dense layer with tanh, $\mathbf{c} = \tanh(\mathbf{x}_{\texttt{[CLS]}}^{(12)}\mathbf{W}_p+\mathbf{b}_p)$, and then a simple binary classifier:

$$\text{logits} = \mathbf{c}\,\mathbf{W}_{\text{NSP}}+\mathbf{b}_{\text{NSP}}\in\mathbb{R}^{2},\qquad \mathbf{W}_{\text{NSP}}\in\mathbb{R}^{768\times2},$$

$$P(\text{IsNext}\mid\mathbf{c}) = \operatorname{softmax}(\text{logits})_{\text{IsNext}},\qquad \mathcal{L}_{\text{NSP}} = -\log P(y\mid\mathbf{c}).$$

The final pretrained model reaches 97–98% accuracy on NSP. The **total pretraining loss** is simply the sum:

$$\boxed{\;\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}\;}$$

!!! pitfall "NSP turned out to be the weaker idea"
    In the paper's own ablation, removing NSP hurt some tasks, most clearly QNLI (88.4 → 84.9) and MNLI. But RoBERTa (Liu et al., 2019) later showed that with better training (more data, longer full-length sequences) dropping NSP matches or slightly improves results. ALBERT's authors (Lan et al., 2019) offered a reason: a random "NotNext" sentence usually comes from a different document and topic, so NSP largely becomes topic detection, which MLM already teaches, rather than a test of coherence. ALBERT replaced it with *sentence-order prediction* (are these two consecutive sentences in the right order?). MLM is the part of BERT that lasted.

## The pretraining recipe

| | BERT's choice |
|---|---|
| Data | BooksCorpus (800 M words) + English Wikipedia (2,500 M words, text passages only) |
| Why documents, not shuffled sentences? | Long contiguous text is needed to sample real "next sentences" |
| Sequence | Up to 512 tokens; sentence A + sentence B can each be longer than a real sentence |
| Batch | 256 sequences × 512 tokens = 128,000 tokens |
| Steps | 1,000,000 (about 40 passes over the 3.3 B-word corpus) |
| Optimiser | Adam, learning rate $10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, weight decay 0.01 |
| Schedule | Warm up over the first 10,000 steps, then linear decay |
| Regularisation | Dropout 0.1 on all layers; GELU activations |
| Length trick | 128-token sequences for 90% of steps, 512 for the last 10% (attention costs grow with n²) |
| Hardware | 4 Cloud TPUs (16 TPU chips) for base, 16 Cloud TPUs (64 chips) for large; about 4 days each |

## Fine-tuning: one model, many tasks

Fine-tuning is where BERT pays off. The pretrained network stays the same; you add a tiny task-specific layer and train **everything** end to end for a few epochs on labelled data. Because self-attention already handles pairs (thanks to `[SEP]` and segment embeddings), the same input format covers single sentences and sentence pairs.

@fig fbert_tasks | The four ways to attach BERT to a task (redrawn from Figure 4 of the paper).

### Sequence classification (single sentence or pair)

Take the final `[CLS]` vector $\mathbf{C}\in\mathbb{R}^{H}$ and add one weight matrix $\mathbf{W}\in\mathbb{R}^{K\times H}$ for $K$ classes:

$$P(\text{class}) = \operatorname{softmax}(\mathbf{C}\mathbf{W}^\top).$$

That's all the new parameters there are. Examples: sentiment (SST-2), grammatical acceptability (CoLA), and, with sentence pairs, entailment (MNLI, RTE), paraphrase (MRPC, QQP) and question–sentence matching (QNLI).

### Token tagging

For named-entity recognition (and part-of-speech tagging), feed *every* token's final vector $\mathbf{T}_i$ to a shared classifier over the tag set. When a word is split into several WordPieces, BERT predicts its tag from the **first piece** only (for "playing" = `play ##ing`, the tag is read at `play`).

### Span extraction: question answering

For SQuAD, the input is `[CLS] question [SEP] passage [SEP]`, and the answer is a span of the passage. Fine-tuning adds just **two vectors**, a start vector $\mathbf{S}\in\mathbb{R}^{H}$ and an end vector $\mathbf{E}\in\mathbb{R}^{H}$. The probability that word $i$ starts the answer is a softmax over the passage of the dot products:

$$P_i^{\text{start}} = \frac{e^{\mathbf{S}\cdot\mathbf{T}_i}}{\sum_j e^{\mathbf{S}\cdot\mathbf{T}_j}},\qquad P_j^{\text{end}}\ \text{likewise with}\ \mathbf{E}.$$

The score of the span from $i$ to $j$ is $\mathbf{S}\cdot\mathbf{T}_i + \mathbf{E}\cdot\mathbf{T}_j$, maximised over $j\ge i$. Training maximises the log-likelihood of the correct start and end. For SQuAD 2.0, where some questions have no answer, the no-answer score is the "span" at `[CLS]`, $s_{\text{null}} = \mathbf{S}\cdot\mathbf{C}+\mathbf{E}\cdot\mathbf{C}$; BERT answers only if the best real span beats $s_{\text{null}}+\tau$, with the threshold $\tau$ tuned on the dev set.

@fig fbert_squad | Answer extraction on a toy passage: start and end probabilities for each token, and the highest-scoring valid span.

### Fine-tuning settings

The paper found a small grid works for almost every task: **batch size** 16 or 32, **learning rate** $5\times10^{-5}$, $3\times10^{-5}$ or $2\times10^{-5}$ (Adam), **2–4 epochs**, dropout 0.1. Fine-tuning a whole BERT-base takes at most about an hour on a single Cloud TPU, or a few hours on a GPU. Small datasets are sensitive to the random seed, so try several runs.

#### Code: Using and fine-tuning BERT with Hugging Face

```python
from transformers import (pipeline, AutoTokenizer,
                          AutoModelForSequenceClassification)

fill = pipeline("fill-mask", model="bert-base-uncased")  # the MLM head
for r in fill("The river overflowed its [MASK] after the storm.")[:3]:
    print(r["token_str"], round(r["score"], 3))   # top guesses + probability

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2)            # [CLS] -> new 2-way layer
pair = tok("A man is playing a guitar.", "Someone is making music.",
           return_tensors="pt", truncation=True, max_length=128)
print(pair["token_type_ids"])    # 0s for sentence A, 1s for sentence B
logits = model(**pair).logits    # then train: lr 2e-5, 3 epochs, batch 32
```

Chapter 34 walks through a full fine-tuning run, freezing layers and SetFit.

### Feature-based use

You can also freeze BERT and use its vectors as features, ELMo-style, which is cheaper when you train many models on the same data. On named-entity recognition (CoNLL-2003, Table 7 of the paper), fine-tuning BERT-base scored 96.4 dev F1. Freezing it and feeding a BiLSTM with the **concatenation of the last four layers** scored 96.1, only 0.3 behind. Using just the input embeddings gave 91.0.

@fig fbert_features | Feature-based BERT on CoNLL-2003 NER (dev F1). Which layers you take matters; the last four together work best, close to full fine-tuning.

## Results and what mattered

**GLUE** is a suite of nine language-understanding tasks. On its test sets, BERT jumped well past the previous best system, OpenAI GPT, whose size matched BERT-base:

@fig fbert_glue | GLUE test results from Table 1 of the paper. The biggest gains are on small tasks (RTE, CoLA, MRPC).

On **SQuAD 1.1** an ensemble of BERT-large models (with extra TriviaQA training data) reached 93.2 test F1, above the human score of 91.2. On **SQuAD 2.0** a single BERT-large reached 83.1 F1, 5.1 points above the previous best. On **SWAG** (choosing the most plausible continuation of a sentence), BERT-large scored 86.3, against 78.0 for GPT and 85.0 for a human expert.

**What made the difference?** The paper's ablations (Table 5) trained BERT-base variants identically except for one change:

@fig fbert_ablation | Pretraining ablations (dev sets). Removing NSP hurts a little; training left-to-right instead of masked bidirectional hurts a lot, and adding a BiLSTM on top doesn't recover it.

The headline: **bidirectionality is what matters most**. A left-to-right model with no NSP (essentially GPT's setup, with BERT's data) lost 10.7 F1 on SQuAD and 9.2 points on MRPC.

**Does size help?** Table 6 trained models from 3 to 24 layers. Bigger was better on every task, **even on MRPC with only 3,600 training examples**. That was a surprise at the time: it suggested that, with enough pretraining, scaling up the model helps even tiny downstream tasks.

@fig fbert_size | Model size versus accuracy (Table 6). Larger BERTs have lower masked-LM perplexity and better downstream accuracy, even on the 3.6k-example MRPC.

## After BERT: limits and descendants

BERT's design has some built-in limits:

- **512 tokens maximum**, because of the learned position table and the $O(n^2)$ attention cost. Long documents must be chunked.
- **It doesn't generate text.** There's no natural way to write left to right with a bidirectional encoder. For generation, use decoder-only models (Chapter 29).
- **Masked tokens are predicted independently.** In "New `[MASK]` `[MASK]`", BERT may guess "York" and "Francisco" separately, even though they don't go together. (XLNet, 2019, attacked this with permutation language modelling.)
- **The `[MASK]` mismatch** between pretraining and use, which the 80/10/10 recipe softens but doesn't remove.

It also spawned a large family. The main branches:

@fig fbert_family | BERT's descendants and what each changed.

| Model | Year | Key change |
|---|---|---|
| **RoBERTa** | 2019 | Same architecture, trained better: 10× more data (160 GB), bigger batches, longer training, dynamic masking, **no NSP** |
| **ALBERT** | 2019 | Factorised embeddings and **cross-layer weight sharing** (far fewer parameters); sentence-order prediction instead of NSP |
| **DistilBERT** | 2019 | **Knowledge distillation**: 40% smaller, 60% faster, keeps about 97% of BERT's language understanding |
| **ELECTRA** | 2020 | **Replaced-token detection**: a small generator swaps tokens and the model judges *every* token as original or replaced, so it learns from 100% of positions |
| **DeBERTa** | 2020 | **Disentangled attention** (content and relative position handled separately) and an enhanced mask decoder |
| **ModernBERT** | 2024 | Modern recipe: rotary positions, 8,192-token context, trained on 2 trillion tokens, faster attention |

There are also domain and language variants: **BioBERT** and **SciBERT** (science and medicine), **FinBERT** (finance), **multilingual BERT** (104 languages), and **MuRIL** and **IndicBERT** for Indian languages. And **Sentence-BERT** (Chapter 34) turned BERT into the embedding models that power semantic search and RAG (Chapters 32 and 33).

!!! fun "BERT's exam technique"
    GPT is the student who writes the essay one word at a time and never goes back. BERT is the student who reads the whole question paper first, then fills in the blanks: 15% of them, cleverly chosen so it can't tell which blanks the examiner actually cares about. It also spent a while answering "does sentence B follow sentence A?", which, it turns out, was mostly a test of whether the two sentences were about the same thing. Every family has an embarrassing early photo.

!!! summary
    - **BERT** = a stack of Transformer **encoder** layers with **bidirectional** self-attention (no causal mask). Base: 12 layers, 768 hidden, 12 heads, 110 M parameters; large: 24, 1,024, 16, 340 M.
    - **Input:** WordPiece tokens with `[CLS]` at the start and `[SEP]` after each sentence; $\mathbf{X} = \mathbf{T}+\mathbf{P}+\mathbf{S}$ from token, **learned** position (max 512) and segment embeddings, then LayerNorm and dropout.
    - **Encoder layer:** $\mathbf{Q},\mathbf{K},\mathbf{V}$ projections; $\operatorname{softmax}_{\text{row}}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}+\mathbf{M})\mathbf{V}$, where $\sqrt{d_k}$ keeps score variance at 1 and $\mathbf{M}$ hides `[PAD]`; 12 heads concatenated and mixed by $\mathbf{W}_O$; residual + LayerNorm; position-wise FFN (768 → 3,072 → 768) with **GELU**; residual + LayerNorm (**post-LN**).
    - **Layers** move from surface features (low) through syntax (middle) to semantics (high).
    - **MLM:** select 15% of tokens; 80% `[MASK]`, 10% random, 10% unchanged; predict originals with a weight-tied head; cross-entropy on selected positions only.
    - **NSP:** 50% real next sentence, 50% random; classify from the pooled `[CLS]`. Total loss $\mathcal{L}_{\text{MLM}}+\mathcal{L}_{\text{NSP}}$. Later work dropped NSP.
    - **Fine-tuning:** `[CLS]` + one layer for classification; per-token layer for tagging; start/end vectors for QA. Batch 16–32, lr 2–5e-5, 2–4 epochs.
    - **Results:** big gains on GLUE, SQuAD and SWAG; ablations show **bidirectionality** matters most and bigger models help even small tasks.

!!! check
    1. What are the shapes of $\mathbf{T}$, $\mathbf{P}$ and $\mathbf{S}$ for a 20-token input to BERT-base? <span class="ans">Answer: each is 20 × 768; they are added element-wise to give X, also 20 × 768.</span>
    2. Why can't BERT simply be trained as a bidirectional next-word predictor? <span class="ans">Answer: with attention over all positions, each word could see itself (directly or through its neighbours after a few layers), so predicting it would be trivial; masking hides the word in the input instead.</span>
    3. If $d_k = 256$ and q, k have unit-variance independent components, what is the standard deviation of q·k before scaling? <span class="ans">Answer: √256 = 16; after dividing by √d_k it is 1.</span>
    4. In a 100-token sequence, about how many tokens are replaced by [MASK], by a random token, and left unchanged-but-predicted? <span class="ans">Answer: 15 are selected: about 12 [MASK], 1.5 random, 1.5 unchanged.</span>
    5. Where are −∞ values placed in the attention mask for padding: rows or columns? <span class="ans">Answer: in the columns of [PAD] keys, so no token attends to padding (pad rows' outputs are simply ignored).</span>
    6. How many new parameters does fine-tuning add for SQuAD with BERT-base? <span class="ans">Answer: just the start and end vectors, 2 × 768 = 1,536 (plus biases in some implementations).</span>
    7. What does the identity term in ∂x′/∂x = I + ∂F/∂x buy you? <span class="ans">Answer: a direct gradient path through every layer, so gradients don't vanish even when ∂F/∂x is small.</span>
    8. Which ablation hurt BERT the most, and what does that tell you? <span class="ans">Answer: left-to-right training without NSP (e.g. −10.7 F1 on SQuAD); bidirectional context is the key ingredient.</span>

!!! interview
    - *"Explain BERT's pretraining objectives."* MLM with the 15% / 80-10-10 recipe and why; NSP with 50/50 pairs on the pooled [CLS]; total loss is the sum; later models dropped NSP.
    - *"BERT vs GPT?"* Encoder vs decoder; bidirectional vs causal attention; MLM vs next-token prediction; understanding tasks vs generation; [CLS]-based heads vs prompting.
    - *"Why divide attention scores by √d_k?"* The variance of a dot product of unit-variance components is d_k; scaling restores variance 1 and keeps the softmax out of saturation.
    - *"What are segment and position embeddings, and why are they added?"* Which sentence and where; learned tables; addition keeps dimension fixed and equals a linear layer on concatenated one-hots.
    - *"How would you use BERT for NER / QA / sentence-pair classification?"* Per-token head on first sub-tokens; start/end vectors with span scoring and a no-answer threshold; [CLS] + linear layer over a pair with segment IDs.
    - *"What's the [CLS] token? Is it a good sentence embedding?"* An aggregate position trained via NSP and fine-tuning; raw [CLS] (or mean pooling) from un-fine-tuned BERT gives poor similarity scores, which is why Sentence-BERT exists.
    - *"Limitations of BERT and how successors fixed them?"* 512 tokens, no generation, independent masked predictions, pretrain–finetune mismatch; RoBERTa, ALBERT, DistilBERT, ELECTRA, DeBERTa, ModernBERT.

!!! source
    Based on Devlin, Chang, Lee and Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (NAACL 2019; arXiv:1810.04805): architecture and sizes (Section 3), input representation (Figure 2), MLM and NSP (Section 3.1, Appendix A.1), pretraining and fine-tuning procedures and hyperparameters (Appendix A.2–A.3), BERT vs GPT vs ELMo (Figure 3, Appendix A.4), task heads (Figure 4), GLUE, SQuAD and SWAG results (Tables 1–4), ablations (Tables 5–8). Figures 1–4 are redrawn in this guide's style; Tables 1, 5, 6 and 7 are re-plotted from the paper's numbers. Also builds on the reader's own handwritten BERT notes (tokenisation, the three embeddings, the encoder layer and its maths, MLM and NSP); Vaswani et al. (2017) for the encoder layer; Hendrycks and Gimpel (2016) for GELU; Ba, Kiros and Hinton (2016) for layer normalisation; Tenney et al. (2019), Jawahar et al. (2019) and Clark et al. (2019) for what layers and heads learn; Liu et al. (2019, RoBERTa) on NSP; and Alammar & Grootendorst Chapters 2, 4 and 11 (tokenisers, representation models, fine-tuning BERT).
