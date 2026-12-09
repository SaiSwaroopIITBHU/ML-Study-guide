---
title: Attention and Transformers
short: Transformers
subtitle: Attention is (almost) all you need
quip: "In 2017 someone looked at RNNs and said: what if every word could just look at every other word, all at once? I've been paying attention ever since."
learn: Explain attention in encoder–decoder models (Bahdanau and Luong) and read alignment maps | Derive scaled dot-product self-attention with queries, keys and values, and compute it by hand | Explain causal masking, multi-head attention and positional encodings | Draw the full Transformer: encoder blocks, decoder blocks, residual connections, layer norm and feed-forward layers | Follow 3Blue1Brown's picture of embeddings moving through attention and MLP layers | Implement attention and a transformer block in PyTorch, and know the encoder-only, decoder-only and encoder–decoder families
mood: wow
---

## Attention in encoder–decoder models

Recall the bottleneck from Chapter 24: an RNN encoder squashes a whole sentence into one vector, and translation quality collapses for long sentences. In 2014, Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio proposed letting the decoder, **at every output step, look at all the encoder's hidden states** and decide which ones matter right now.

At decoder step $t$, for each encoder state $\mathbf{h}_i$:

1. Compute an **alignment score** $e_{t,i}$ measuring how relevant source word $i$ is for producing output word $t$, using the decoder's previous state $\mathbf{s}_{t-1}$.
2. Normalise the scores with a softmax into **attention weights** $\alpha_{t,i}$ (positive, summing to 1).
3. Build a **context vector** as the weighted sum $\mathbf{c}_t = \sum_i\alpha_{t,i}\mathbf{h}_i$ and feed it to the decoder.

@fig f25_bahdanau | Attention in a translator. When producing "bois", the decoder puts most of its weight on the encoder state for "drink".

Bahdanau's **additive (concat) attention** scores with a small network, $e_{t,i} = \mathbf{v}^\top\tanh(\mathbf{W}[\mathbf{s}_{t-1};\mathbf{h}_i])$. Luong et al. (2015) proposed simpler **multiplicative (dot-product) attention**, $e_{t,i} = \mathbf{s}_t^\top\mathbf{h}_i$ (or $\mathbf{s}_t^\top\mathbf{W}\mathbf{h}_i$), which is faster and works as well. The whole thing is differentiable, so the alignment is learned end to end from translation pairs alone.

A bonus: attention weights are interpretable. Plotting them as a matrix shows which source words each output word relied on.

@fig f25_alignment | Learned alignments for English → French. The model even learned to reverse adjective order ("European Economic Area" → "zone économique européenne").

## Self-attention

Attention let the decoder look at the encoder. **Self-attention** lets every word in a sequence look at every other word *in the same sequence* to build a better representation of itself. Consider:

> The animal didn't cross the street because **it** was tired.

What does "it" refer to? To represent "it" well, the model should pull in information from "animal". Change "tired" to "wide" and "it" should attend to "street" instead. Self-attention computes, for every word, a **context-dependent** representation by mixing in information from the words most relevant to it.

@fig f25_self_attn_it | Self-attention weights for the word "it": most attention goes to "animal".

### Queries, keys and values

Each token's input vector $\mathbf{x}_i$ (its embedding plus position information) is projected into three vectors by three learned matrices:

- a **query** $\mathbf{q}_i = \mathbf{x}_i\mathbf{W}_Q$: *what am I looking for?*
- a **key** $\mathbf{k}_i = \mathbf{x}_i\mathbf{W}_K$: *what do I offer / what kind of thing am I?*
- a **value** $\mathbf{v}_i = \mathbf{x}_i\mathbf{W}_V$: *what information do I pass along if selected?*

The relevance of token $j$ to token $i$ is the dot product $\mathbf{q}_i\cdot\mathbf{k}_j$. A softmax over $j$ turns these scores into weights, and token $i$'s output is the weighted average of all value vectors. It's a **soft dictionary lookup**: the query is compared with every key, and instead of returning the single matching value, it returns a blend weighted by match quality.

@fig f25_qkv | Each token is projected into a query, a key and a value.

### Scaled dot-product attention

With all tokens stacked as rows of matrices $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ (sequence length $n$, key dimension $d_k$), the whole operation is one formula from Vaswani et al.'s 2017 paper *Attention Is All You Need*:

$$\boxed{\;\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}\;}$$

- $\mathbf{Q}\mathbf{K}^\top$ is an $n\times n$ matrix of scores: row $i$ holds token $i$'s scores against every token.
- The softmax is applied **row by row**, so each row of weights sums to 1.
- Multiplying by $\mathbf{V}$ gives each token a weighted mix of value vectors.

Why divide by $\sqrt{d_k}$? If the components of $\mathbf{q}$ and $\mathbf{k}$ are roughly independent with unit variance, their dot product has variance $d_k$. With $d_k = 64$ or more, scores become large, the softmax saturates into a near one-hot distribution, and its gradients vanish. Scaling keeps the variance around 1.

@fig f25_scaling | Without scaling, dot products of 512-dimensional vectors make the softmax almost one-hot. Dividing by √d keeps the weights soft and trainable.

!!! example "Attention by hand"
    Three tokens, $d_k = 4$, with queries and keys already computed. Token "love" has $\mathbf{q} = [0,2,0,1]$; the keys are $\mathbf{k}_{\text{I}} = [1,0,1,0]$, $\mathbf{k}_{\text{love}} = [0,1,0,1]$, $\mathbf{k}_{\text{ML}} = [1,1,1,0]$. Dot products: 0, 3, 2. Divide by $\sqrt4 = 2$: 0, 1.5, 1.0. Softmax: $e^0, e^{1.5}, e^{1} = 1, 4.48, 2.72$, which normalise to 0.12, 0.55, 0.33. So "love"'s new representation is $0.12\,\mathbf{v}_{\text{I}} + 0.55\,\mathbf{v}_{\text{love}} + 0.33\,\mathbf{v}_{\text{ML}}$.

@fig f25_attn_numeric | The full score matrix and the attention weights for the three-token example.

```python
import torch, math
def attention(Q, K, V, mask=None):
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))   # (..., n, n)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ V, weights
```

### Causal masking

When a model generates text left to right, token $i$ must not see tokens after it (that would be cheating: the answer is in the future). A **causal (look-ahead) mask** sets the scores for $j>i$ to $-\infty$ before the softmax, so their weights become exactly 0. Decoders and GPT-style models use causal self-attention; encoders and BERT-style models let every token see everything (**bidirectional**). Padding masks similarly hide padding tokens.

@fig f25_mask | The causal mask: each row (query) may only attend to columns (keys) at or before its own position.

### Multi-head attention

One attention operation computes one kind of relevance. But a word relates to others in many ways at once: its syntactic head, the entity it refers to, nearby modifiers, the topic. **Multi-head attention** runs $h$ attention operations in parallel, each with its own $\mathbf{W}_Q^{(j)}$, $\mathbf{W}_K^{(j)}$, $\mathbf{W}_V^{(j)}$ projecting to a smaller dimension $d_{\text{model}}/h$, then concatenates the heads' outputs and mixes them with an output matrix $\mathbf{W}_O$:

$$\text{MultiHead}(\mathbf{X}) = \text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,\mathbf{W}_O, \qquad \text{head}_j = \text{Attention}(\mathbf{X}\mathbf{W}_Q^{(j)},\mathbf{X}\mathbf{W}_K^{(j)},\mathbf{X}\mathbf{W}_V^{(j)}).$$

The original Transformer used $d_{\text{model}} = 512$ and $h = 8$ heads of 64 dimensions each, so the cost is similar to a single full-size head. Analyses of trained models find heads specialising: some track the previous token, some link pronouns to their referents, some follow syntactic relations.

@fig f25_multihead | Multi-head attention: several attention heads in parallel, concatenated and projected.

## Positional encodings

Self-attention treats its input as a **set**: shuffle the tokens and each output is the same (just shuffled). Word order obviously matters, so position information must be injected. The original Transformer adds a **positional encoding** to each embedding, built from sines and cosines of different frequencies:

$$PE_{(p,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right),\qquad PE_{(p,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right).$$

Each dimension oscillates at a different wavelength, giving every position a unique pattern, much like the hands of a clock at different speeds. A fixed offset corresponds to a linear transformation of these features, which makes relative positions easy to learn, and the formula extends to any length. Alternatives: **learned** positional embeddings (BERT, GPT-2), relative position biases (T5), and **rotary position embeddings (RoPE)**, which rotate queries and keys by position-dependent angles and are used in most modern LLMs (Chapter 28).

@fig f25_posenc | Sinusoidal positional encodings. Low dimensions change quickly with position; high dimensions change slowly.

## The Transformer architecture

The original Transformer is an encoder–decoder model for translation built **without any recurrence or convolution**.

@fig f25_transformer | The Transformer. N = 6 encoder and 6 decoder layers in the original paper.

**Encoder layer** (repeated N times):

1. Multi-head **self-attention** over the input sentence.
2. **Add & norm:** a residual connection (add the layer's input to its output) followed by layer normalisation.
3. A position-wise **feed-forward network**: the same two-layer MLP applied to every token independently, typically expanding to $4\times d_{\text{model}}$ with a ReLU/GELU in between, then back.
4. Add & norm again.

**Decoder layer** (repeated N times):

1. **Masked** multi-head self-attention over the output generated so far (causal mask).
2. Add & norm.
3. Multi-head **cross-attention**: queries come from the decoder; keys and values come from the encoder's final outputs. This is exactly Bahdanau's encoder–decoder attention, in matrix form.
4. Add & norm, feed-forward, add & norm.

A final linear layer and softmax turn each decoder output into next-token probabilities. Training uses teacher forcing (the target sentence shifted right) and cross-entropy; because of the causal mask, **all positions are trained in parallel** in one pass. At inference the decoder generates one token at a time.

### Why the building blocks matter

- **Residual connections** around every sub-layer let gradients flow through dozens of layers (as in ResNets) and let each layer make small *additive* refinements. Modern descriptions call the vector flowing through these shortcuts the **residual stream**.
- **Layer normalisation** stabilises training. The original paper applied it after the residual addition (*post-LN*); most modern models apply it before each sub-layer (*pre-LN*), which trains more stably without careful warm-up, often using RMSNorm.
- The **feed-forward layers** hold most of the parameters and act per token; attention is the only place tokens exchange information.

@fig f25_block | A modern (pre-LN) transformer block: attention lets tokens share information; the MLP processes each token; both add their results to the residual stream.

## How a GPT-style transformer thinks (3Blue1Brown's picture)

3Blue1Brown's visual series on GPT gives a memorable mental model of a decoder-only transformer, the architecture behind ChatGPT:

1. **Tokens become vectors.** Text is split into tokens, and each token is looked up in an **embedding matrix** (GPT-3: vocabulary of about 50,000 tokens, 12,288 dimensions). Directions in this high-dimensional space carry meaning: famously, the difference between "woman" and "man" is similar to the difference between "queen" and "king".
2. **Attention lets vectors talk.** Initially the vector for "mole" is the same whether the text is about a burrowing animal, chemistry or skin. Attention blocks let the surrounding tokens move it in the right direction: "one mole of carbon dioxide" pushes it towards the chemistry meaning. Queries ask questions ("are there adjectives before me?"), keys answer them, and values are the *changes* to add to the embeddings that ask.
3. **MLPs store facts.** Between attention blocks, each vector passes independently through an MLP. 3Blue1Brown's toy example shows how one row of the first MLP matrix could detect "Michael Jordan" (a combination of "first name Michael" and "last name Jordan" directions) and a column of the second matrix could add a "basketball" direction to the vector. Roughly two-thirds of a GPT's parameters live in these MLPs.
4. **Repeat** for many layers (GPT-3 has 96), refining every vector with ever richer context.
5. **Predict.** The last vector of the sequence is multiplied by an **unembedding matrix** to produce one score (logit) per vocabulary token, and a softmax (with a temperature) turns the scores into a probability distribution over the next token.

@fig f25_mole | In 3Blue1Brown's framing, attention nudges a word's embedding towards its meaning in context.

Generation is just this, in a loop: sample a token, append it, run again. Chapter 28 opens up that loop.

## Implementing a transformer block

```python
import torch, torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x, causal=True):
        n = x.size(1)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1) if causal else None
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)   # self-attention
        x = x + a                                                        # residual
        x = x + self.mlp(self.ln2(x))                                    # residual
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab=50257, d=512, layers=6, ctx=1024):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(TransformerBlock(d) for _ in range(layers))
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)
    def forward(self, ids):                                  # ids: (batch, n)
        x = self.tok(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))
        for b in self.blocks: x = b(x)
        return self.head(self.ln(x))                         # logits for every position
```

Trained with cross-entropy on next-token prediction (targets = input shifted left by one), this is a complete, if tiny, GPT. PyTorch also offers `nn.TransformerEncoderLayer` and `nn.Transformer`, and Keras offers `layers.MultiHeadAttention`.

## Why transformers won, and their cost

- **Parallelism:** an RNN must process tokens one after another; a transformer processes all positions of a training sequence at once, so it uses GPUs efficiently and scales to enormous datasets.
- **Short paths:** any two tokens interact directly in one attention step, instead of through dozens of recurrent steps, so long-range dependencies are easy to learn.
- **Generality:** the same architecture works for text, images (Vision Transformers), audio, proteins, code and their combinations.

The main cost: attention compares every token with every other, so compute and memory grow as $O(n^2)$ with sequence length. Much research targets this (sparse and local attention, FlashAttention's memory-efficient exact computation, sliding windows, grouped-query attention; Chapter 28).

@fig f25_complexity | Self-attention's quadratic cost in sequence length.

## Three families

The encoder and decoder halves turned out to be useful separately, giving three families that Part VI explores:

@fig f25_families | Encoder-only, decoder-only and encoder–decoder transformers.

- **Encoder-only (BERT and friends):** bidirectional attention, pretrained by predicting masked words. Produce rich contextual embeddings; excellent for classification, named-entity recognition, search and embeddings (Chapter 27 is all about BERT; also Chapters 26 and 29–31).
- **Decoder-only (GPT and friends):** causal attention, pretrained to predict the next token. Generate text; with enough scale and instruction tuning they become general-purpose assistants (Chapters 28–31).
- **Encoder–decoder (T5, BART, the original Transformer):** for tasks mapping one text to another, such as translation and summarisation.

!!! fun "A transformer at a party"
    An RNN at a party listens to each guest in order and tries to remember them all; by guest 40 it has forgotten guest 3. A transformer gives every guest a name tag (query), a sign saying what they're about (key) and a bag of gossip (value), then everyone simultaneously grabs gossip from the people whose signs best match their tags. Then they do it again, 96 times. The party is extremely loud and costs n² in snacks.

!!! summary
    - **Attention** lets a decoder weight all encoder states at each step (Bahdanau additive; Luong dot-product), removing the fixed-vector bottleneck and giving interpretable alignments.
    - **Self-attention:** each token forms a **query, key and value**; $\text{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$; scaling prevents softmax saturation.
    - **Causal masks** block future tokens; **multi-head** attention captures several relations at once; **positional encodings** (sinusoidal, learned, RoPE) inject order.
    - **Transformer layers:** (masked) self-attention, cross-attention (decoder), position-wise MLP, **residual connections** and **layer norm**; trained in parallel with teacher forcing.
    - 3Blue1Brown's view: embeddings flow along a **residual stream**; attention moves them using context; MLPs add stored knowledge; unembedding + softmax predicts the next token.
    - Transformers win on parallelism and long-range modelling; cost is **O(n²)** in sequence length. Families: **encoder-only (BERT)**, **decoder-only (GPT)**, **encoder–decoder (T5)**.

!!! check
    1. What is the shape of the attention weight matrix for a sequence of 10 tokens? <span class="ans">Answer: 10 × 10 (per head).</span>
    2. Why divide by √d_k? <span class="ans">Answer: dot products grow with dimension; scaling keeps the softmax from saturating and gradients from vanishing.</span>
    3. What would happen without positional encodings? <span class="ans">Answer: the model would be permutation-invariant: it couldn't tell "dog bites man" from "man bites dog".</span>
    4. In cross-attention, where do the queries and keys/values come from? <span class="ans">Answer: queries from the decoder, keys and values from the encoder's outputs.</span>
    5. Why can a transformer decoder be trained in parallel but must generate sequentially? <span class="ans">Answer: with teacher forcing and a causal mask all positions are computed at once in training; at inference each new token depends on the previously generated ones.</span>

!!! interview
    - *"Explain self-attention / the attention formula."* Q, K, V projections; scores; scaling; softmax; weighted sum of values.
    - *"Why multi-head attention?"* Different heads capture different relations in different subspaces at similar cost.
    - *"Why did transformers replace RNNs?"* Parallel training, direct long-range connections, better scaling.
    - *"What's the complexity of self-attention and how is it reduced?"* O(n²·d); sparse/local attention, FlashAttention, linear-attention variants, sliding windows.

!!! source
    Based on Géron's published 2nd edition, Chapter 16 (attention mechanisms, Bahdanau and Luong attention, visual attention, *Attention Is All You Need*: positional encodings, multi-head attention, the Transformer architecture); 3Blue1Brown *Deep Learning* chapters 5–7 (transformers explained visually; attention in transformers; how might LLMs store facts); CampusX *100 Days of Deep Learning* (attention mechanism, Bahdanau vs Luong attention, self-attention, scaled dot-product, multi-head attention, positional encoding, layer normalisation, transformer encoder and decoder architecture, masked self-attention, cross-attention); and Alammar & Grootendorst Chapters 1 and 3 (attention, the transformer block, the forward pass).
