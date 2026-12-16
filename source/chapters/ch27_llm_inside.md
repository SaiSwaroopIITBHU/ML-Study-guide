---
title: Inside Large Language Models
short: Inside LLMs
subtitle: Pretraining, next-token prediction and the machinery that makes it fast
quip: "An LLM is, at heart, a very, very good autocomplete. The surprising part is how much you need to understand about the world to autocomplete it well."
learn: Trace an LLM's forward pass from prompt to next-token probabilities | Compute logits, a numerically stable softmax and the effect of temperature by hand | Derive the cross-entropy loss from maximum likelihood, its gradient p − e_y and perplexity | Compare decoding strategies: greedy, beam, temperature, top-k and top-p sampling, with worked examples | Explain the four structural reasons LLMs hallucinate | Explain parallel token processing, context windows and the KV cache | Describe modern transformer improvements: pre-norm/RMSNorm, SwiGLU, RoPE, multi-query and grouped-query attention, sparse/local and Flash attention, mixture of experts | Explain pretraining, scaling laws and the compute-optimal (Chinchilla) recipe | Know the three training stages and the main limitations of LLMs
mood: wow
---

## What is a large language model?

A **language model** assigns probabilities to sequences of tokens. A **causal (autoregressive)** language model does so one token at a time: given everything so far, it predicts a probability distribution for the next token. A **large** language model (LLM) is such a model, usually a decoder-only transformer, with billions of parameters, pretrained on trillions of tokens.

What counts as "large" keeps moving: GPT-2 (2019, 1.5 billion parameters) was considered dangerously large; today much smaller models outperform it. Alammar and Grootendorst use "LLM" broadly for generative decoder models *and* representation (encoder) models such as BERT; this chapter focuses on the generative ones.

### Inputs and outputs

At the highest level: text in, text out. Under the hood:

@fig f27_pipeline | The generation loop. The model outputs a distribution; a decoding strategy picks a token; it's appended and the loop repeats.

1. The **tokenizer** turns the prompt into token IDs (Chapter 27).
2. The **embedding layer** turns IDs into vectors (positions are added or applied inside attention).
3. A **stack of transformer blocks** (32 in Llama-2-7B, 96 in GPT-3) refines each token's vector with attention and MLPs (Chapter 26).
4. The **language-modelling head** (an "unembedding" matrix, $d\times|V|$) maps the final vector at the **last position** to one logit per vocabulary token; a softmax gives probabilities.
5. A **decoding strategy** chooses the next token. It is appended to the input and the whole process repeats until an end-of-sequence token or a length limit.

@fig f27_probs | The model's output: a probability for every token in the vocabulary.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "microsoft/Phi-3-mini-4k-instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", torch_dtype="auto")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to(model.device)
logits = model(ids).logits                    # (1, seq_len, vocab_size)
next_id = logits[0, -1].argmax()              # greedy choice at the last position
tok.decode(next_id)                           # ' Paris'
```

### The one equation behind everything

A language model assigns a probability to every sequence of tokens, $p_\theta(x_1,\dots,x_T)$. No model could store that as a table: with a vocabulary of $V$ tokens there are $V^T$ possible sequences. The **chain rule of probability**, which is exact for any distribution, factorises it into next-token predictions:

$$p_\theta(x_1,\dots,x_T) = \prod_{t=1}^{T} p_\theta\big(x_t \mid x_1,\dots,x_{t-1}\big),\qquad \log p_\theta(x_{1:T}) = \sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).$$

So "model all of language" reduces to "model the next token given a prefix", and maximising the likelihood of a corpus *is* maximising next-token accuracy at every position simultaneously. A sequence of length $T$ gives $T$ prediction problems for free, with no human labels. Everything in this chapter (logits, softmax, the loss, decoding, hallucination) is a statement about that one conditional distribution $p_\theta(x_t\mid x_{<t})$. Chapter 29 shows how GPT computes it with a causal mask.

### From hidden state to probabilities: logits and softmax

Let $\mathbf{h}_t\in\mathbb{R}^d$ be the final hidden vector at position $t$ (after the last block and final LayerNorm). The **logits** are

$$\mathbf{z}_t = \mathbf{W}_U\mathbf{h}_t + \mathbf{b}_U\in\mathbb{R}^V,$$

where $\mathbf{W}_U\in\mathbb{R}^{V\times d}$ is the **unembedding** matrix (often tied to the token embeddings, Chapter 29). Logits are unbounded real numbers, one per vocabulary token; they are not probabilities. The **softmax** turns them into a distribution:

$$\operatorname{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}.$$

Every output is positive and they sum to 1. Softmax is also **shift-invariant**: adding the same constant $c$ to every logit changes nothing, because $e^{c}$ cancels top and bottom. That's not a curiosity, it's how every library computes it safely. $e^{1000}$ overflows to infinity in floating point, so implementations subtract the largest logit first:

$$\operatorname{softmax}(\mathbf{z})_i = \frac{e^{z_i - z_{\max}}}{\sum_j e^{z_j - z_{\max}}}.$$

Now every exponent is $\le 0$, every term lies in $(0,1]$, and overflow is impossible.

### Temperature

**Temperature** $\tau>0$ divides the logits before the softmax:

$$p_i(\tau) = \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.$$

As $\tau\to0^+$ the largest logit dominates exponentially and the distribution collapses onto the argmax (greedy decoding). As $\tau\to\infty$ every $z_i/\tau\to0$, every $e^0=1$, and the distribution becomes uniform. $\tau<1$ sharpens, $\tau>1$ flattens, $\tau = 1$ is the model's raw distribution.

!!! example "Temperature on a four-token vocabulary"
    Logits over {cat, dog, car, cup}: $\mathbf{z} = (2.0,\ 1.0,\ 0.1,\ -1.0)$.

    | $\tau$ | scaled logits | probabilities (cat, dog, car, cup) |
    |---|---|---|
    | 1.0 | 2.0, 1.0, 0.1, −1.0 | **0.638**, 0.235, 0.095, 0.032 |
    | 0.5 | 4.0, 2.0, 0.2, −2.0 | **0.862**, 0.117, 0.019, 0.002 |
    | 2.0 | 1.0, 0.5, 0.05, −0.5 | **0.451**, 0.274, 0.174, 0.101 |

    (At $\tau=1$: $e^{2}=7.389$, $e^{1}=2.718$, $e^{0.1}=1.105$, $e^{-1}=0.368$, sum 11.580.) "cat" goes from 0.638 to 0.862 when sharpened and to 0.451 when flattened, but the **ranking never changes**: dividing every logit by the same positive number preserves their order. Temperature can't fix a model that ranks the wrong token first; it only changes how confidently it commits to its own ranking.

@fig fllm_temperature | The same logits at three temperatures. Low temperature piles probability onto the top token; high temperature spreads it out. The order of the bars never changes.

### The loss: cross-entropy, from maximum likelihood

For one prediction with true next token $y$ and predicted distribution $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, the **cross-entropy loss** is

$$\mathcal{L}_{\text{CE}} = -\log p_y = -z_y + \log\sum_j e^{z_j}.$$

This isn't an arbitrary choice. Treat the training data as $N$ independent (prefix, next-token) pairs. Maximising their likelihood $\prod_n p_\theta(y^{(n)}\mid x^{(n)})$ is the same as maximising its log, which is the same as minimising $-\frac1N\sum_n\log p_\theta(y^{(n)}\mid x^{(n)})$: the average cross-entropy. **Training with cross-entropy is maximum-likelihood estimation.**

Two related quantities:

- With a one-hot target, cross-entropy equals the **KL divergence** $D_{\text{KL}}(\mathbf{e}_y\,\Vert\,\mathbf{p})$ (the target's own entropy is 0), so minimising it pushes $\mathbf{p}$ towards putting all its mass on $y$.
- **Perplexity** is the exponentiated average loss, $\text{PPL} = \exp\big(\frac1T\sum_t\mathcal{L}^{(t)}_{\text{CE}}\big)$: the effective number of equally likely choices the model is torn between at each step. A perplexity of 20 means "as uncertain as picking uniformly from 20 tokens".

### The gradient that trains the whole network

Differentiate $\mathcal{L}_{\text{CE}} = -z_y + \log\sum_j e^{z_j}$ with respect to each logit:

- for the true token, $\dfrac{\partial\mathcal{L}}{\partial z_y} = -1 + \dfrac{e^{z_y}}{\sum_j e^{z_j}} = p_y - 1$;
- for any other token $k$, $\dfrac{\partial\mathcal{L}}{\partial z_k} = \dfrac{e^{z_k}}{\sum_j e^{z_j}} = p_k$.

Together:

$$\boxed{\;\nabla_{\mathbf{z}}\mathcal{L}_{\text{CE}} = \mathbf{p} - \mathbf{e}_y\;}$$

**Predicted probabilities minus the one-hot truth.** Wherever the model over-predicts, the gradient pushes that logit down; where it under-predicts, up; and the size of the push is the model's own probability, so confident mistakes produce the biggest corrections.

!!! example "Loss and gradient, continuing the example"
    With $\mathbf{p} = (0.638, 0.235, 0.095, 0.032)$ over {cat, dog, car, cup} and true token **dog**:

    - loss $= -\log 0.235 = 1.448$ nats;
    - gradient $= \mathbf{p}-\mathbf{e}_{\text{dog}} = (0.638,\ -0.765,\ 0.095,\ 0.032)$.

    Gradient descent moves *against* the gradient: "cat" (+0.638) is pushed down hard, "dog" (−0.765) is pushed up, and "car" and "cup" are nudged down a little, since any mass not on "dog" is misplaced.

    The signal then flows backwards. With $\mathbf{g} = \mathbf{p}-\mathbf{e}_y$ and $\mathbf{z} = \mathbf{W}_U\mathbf{h}+\mathbf{b}_U$: $\partial\mathcal{L}/\partial\mathbf{W}_U = \mathbf{g}\mathbf{h}^\top$, $\partial\mathcal{L}/\partial\mathbf{b}_U = \mathbf{g}$, and $\partial\mathcal{L}/\partial\mathbf{h} = \mathbf{W}_U^\top\mathbf{g}$, which continues into the last block as an ordinary backpropagated gradient (Chapter 22). For $\mathbf{h} = (0.5, -0.2)$, row "dog" of $\partial\mathcal{L}/\partial\mathbf{W}_U$ is $-0.765\times(0.5, -0.2) = (-0.383, 0.153)$, the largest update of any row.

@fig fllm_ce_grad | The cross-entropy gradient for the example: predicted probabilities minus the one-hot target. Over-predicted tokens get positive gradients (pushed down), the true token a negative one (pushed up).

## Choosing the next token: decoding

The model outputs probabilities; how we turn them into text matters a lot.

- **Greedy decoding:** always pick the most probable token. Deterministic, good for short factual answers, but tends to be dull and can loop ("I think that I think that…").
- **Beam search:** keep the $k$ most probable partial sequences (Chapter 25). Good for translation and summarisation; tends to produce generic text in open-ended generation.
- **Sampling:** draw the next token at random according to the probabilities. Diverse, but occasionally picks very unlikely tokens and derails.
- **Temperature** $T$ rescales logits before the softmax, $p_i\propto\exp(z_i/T)$: $T<1$ sharpens (more predictable), $T>1$ flattens (more creative, more errors), $T\to0$ approaches greedy.
- **Top-k sampling:** sample only from the $k$ most probable tokens.
- **Top-p (nucleus) sampling:** sample from the smallest set of tokens whose cumulative probability exceeds $p$ (e.g. 0.9). The set adapts: small when the model is confident, large when many continuations are plausible.

@fig f27_decoding | Greedy, top-k and top-p decoding on the same distribution.

### Beam search, worked

Greedy decoding maximises each step locally, which doesn't maximise the probability of the whole sequence: an early, locally best choice can rule out a much better continuation. **Beam search** keeps the $k$ best partial sequences (the beam width) at every step, expands each by every possible next token, and keeps the $k$ best of all $kV$ candidates. Scores are summed **log**-probabilities (multiplying many probabilities underflows), usually divided by a length penalty $t^\alpha$ so long sequences aren't unfairly punished.

!!! example "Beam search with k = 2"
    Vocabulary {A, B}. Step 1: $p(A) = 0.6$, $p(B)=0.4$, so the beams are A (log-prob −0.511) and B (−0.916). Step 2: $p(A\mid A)=0.3$, $p(B\mid A)=0.7$, $p(A\mid B)=0.9$, $p(B\mid B)=0.1$. The four candidates score

    | AA | AB | BA | BB |
    |---|---|---|---|
    | −0.511 − 1.204 = −1.715 | −0.511 − 0.357 = **−0.868** | −0.916 − 0.105 = **−1.021** | −0.916 − 2.303 = −3.219 |

    The top two, **AB** and **BA**, survive. BA beats AA even though A beat B at step 1. Greedy decoding ($k=1$) would have kept only A and could never have found BA.

@fig fllm_beam | Beam search with k = 2. Both children of the better first beam are not automatically kept: pruning compares all k·V candidates together, so BA survives and AA doesn't.

### Top-k vs top-p on one distribution

!!! example "Same distribution, three strategies"
    Sorted next-token probabilities $\mathbf{p} = (0.40, 0.25, 0.15, 0.10, 0.06, 0.04)$ for tokens $t_1,\dots,t_6$.

    - **Greedy:** always $t_1$.
    - **Top-k, k = 3:** keep $\{t_1,t_2,t_3\}$ (mass 0.80), renormalise: $(0.500, 0.3125, 0.1875)$.
    - **Top-p, p = 0.9:** cumulative mass 0.40, 0.65, 0.80, **0.90**: keep $\{t_1,\dots,t_4\}$, renormalise by 0.90: $(0.444, 0.278, 0.167, 0.111)$.

    Top-p kept one more token than top-k here because it responds to how much mass is still missing, not to a fixed count. Had $p_1$ been 0.85, top-p would keep just two tokens, while top-k would still keep three.

### Combining them in practice

Inference APIs expose temperature, `top_k` and `top_p` as three independent knobs, applied to the logits in this order:

@fig fllm_sampling_pipeline | The usual decoding pipeline. Temperature reshapes the distribution first, because that changes which tokens survive the filters; top-k is a cheap first cut; top-p then adapts how many of those to keep.

Temperature comes first because it changes the relative sharpness and therefore which tokens the filters keep; applying it after filtering would only rescale a fixed candidate set. And because all three work on rescaled or truncated versions of the same ranking, **none of them can rescue a token the model gave negligible probability, or fix a systematically wrong ranking**. They only decide how much of the model's own uncertainty shows up as variety.

```python
out = model.generate(ids, max_new_tokens=100, do_sample=True,
                     temperature=0.7, top_p=0.9, repetition_penalty=1.1)
```

Rules of thumb: low temperature (0–0.3) for extraction, classification, code and factual Q&A; around 0.7–1.0 with top-p for creative writing and brainstorming. Chapter 31 adds **constrained decoding** (forcing outputs to follow a grammar such as JSON).

## Processing tokens in parallel

Each input token flows through the stack in its own "stream", and all streams are computed **in parallel**, interacting only through attention. The number of tokens a model can handle at once is its **context window** (or context length): 2,048 for GPT-3, 4,096 for the model above, and hundreds of thousands to millions for some recent models. During generation only the **last** stream's output is used to choose the next token, but the other streams' intermediate results are needed for attention.

@fig f27_parallel | Tokens are processed in parallel streams; the last stream predicts the next token.

@fig f27_context | Context windows of a few landmark models at launch.

### The KV cache

When generating token 101, the keys and values of tokens 1–100 are exactly the same as when generating token 100 (causal attention means earlier tokens never see later ones). Recomputing them would waste effort. The **KV cache** stores every layer's keys and values for previous tokens, so each new step only computes the new token's query, key and value and attends over the cache. This makes generation dramatically faster, and it's on by default (`use_cache=True`). The cost is memory: the cache grows with layers × heads × head dimension × sequence length × batch size, and for long contexts it can exceed the model weights themselves.

!!! example "How big is a KV cache?"
    Storing a key and a value vector of size $d_{\text{model}}$ per token per layer costs $2\times n_{\text{layers}}\times T\times d_{\text{model}}\times\text{bytes}$. For 32 layers, $d_{\text{model}} = 4{,}096$, an 8,192-token context and 16-bit numbers: $2\times32\times8{,}192\times4{,}096\times2 = 4{,}294{,}967{,}296$ bytes $= 4$ GiB, **per sequence**, on top of the weights. That's why serving long contexts to many users is limited by memory, not arithmetic, and why grouped-query attention and paged KV caches (below) matter so much.

@fig f27_kvcache | With a KV cache, each generation step processes one token instead of the whole sequence.

Generation therefore has two phases: **prefill** (process the whole prompt in parallel, filling the cache; compute-bound) and **decode** (one token at a time; memory-bandwidth-bound). That's why long prompts and long outputs have different costs and latencies.

## Inside the transformer block, revisited

Each block has two parts (Chapter 26):

- **Attention** gathers information from other positions. Alammar and Grootendorst describe two steps: *relevance scoring* (how much each previous token matters to the current one, via queries and keys) and *combining information* (summing their value vectors weighted by those scores).
- The **feed-forward network (MLP)** processes each position independently and holds most of the parameters; it's where much of the model's memorised knowledge appears to live. A model that completes "The Shawshank…" with "Redemption" is drawing on patterns stored there.

### Recent improvements to the architecture

The 2017 Transformer has been refined in many small ways. A typical modern block (Llama-style) uses:

- **Pre-normalisation with RMSNorm** instead of post-LayerNorm: normalising *before* each sub-layer trains more stably, and RMSNorm (no mean subtraction) is cheaper.
- **SwiGLU** feed-forward layers: a gated variant, $\text{FFN}(\mathbf{x}) = (\text{SiLU}(\mathbf{x}\mathbf{W}_1)\odot\mathbf{x}\mathbf{W}_3)\mathbf{W}_2$, that consistently improves quality.
- **Rotary positional embeddings (RoPE):** instead of adding a position vector at the input, rotate each pair of dimensions of the queries and keys by an angle proportional to the token's position. The dot product between a query and a key then depends only on their **relative** distance. RoPE handles long contexts well and can be extended beyond the training length with scaling tricks.

@fig f27_rope | RoPE rotates query and key vectors by position-dependent angles.

### More efficient attention

Attention's memory and compute grow quadratically with sequence length, and the KV cache grows linearly. Ways to cut the cost:

- **Local / sliding-window attention:** each token attends only to the last $w$ tokens; stacking layers still propagates information further. **Sparse attention** combines local windows with strided or global tokens (GPT-3 alternated dense and sparse layers).
- **Multi-query attention (MQA):** all heads share a single key and value projection, shrinking the KV cache by the number of heads.
- **Grouped-query attention (GQA):** a middle ground: groups of query heads share key/value heads (Llama 2 70B and Llama 3 use it). Most of MQA's savings with almost no quality loss.
- **FlashAttention:** computes *exact* attention but reorganises the computation into tiles that stay in the GPU's fast on-chip memory, avoiding writing the $n\times n$ matrix to slow memory. Big speedups and memory savings for free; now standard.
- **PagedAttention** (vLLM) manages the KV cache like virtual memory pages, serving many requests efficiently.

@fig f27_mha_gqa | Multi-head, grouped-query and multi-query attention differ in how many key/value heads the query heads share.

@fig f27_sparse_attn | Attention patterns. Purple cells are allowed query–key pairs.

### Mixture of experts

A **mixture-of-experts (MoE)** layer replaces the single feed-forward network with many "expert" FFNs and a small **router** that sends each token to only the top few experts (often 2 of 8, or 8 of 64+). The model has a huge total parameter count but uses only a fraction per token, so it gets the knowledge capacity of a big model at the compute cost of a smaller one. Mixtral 8×7B and several frontier models use MoE. Challenges: balancing load across experts and the memory needed to hold all of them.

@fig f27_moe | A mixture-of-experts layer: the router activates only a few experts per token.

## Pretraining

### The objective

Pretraining is **self-supervised** next-token prediction: take a huge text corpus, and at every position train the model to predict the following token with cross-entropy loss (Chapter 2). Because of causal masking, one sequence of $n$ tokens provides $n$ training examples at once. No labels are required, so the data can be trillions of tokens of web pages, books, Wikipedia, scientific papers, code and more, carefully filtered (quality classifiers, deduplication, removing personal data and toxic content) and mixed.

To predict the next token well across that much text, the model must implicitly learn grammar, facts, reasoning patterns, coding conventions, styles and much else. Pretraining produces a **base model** (or *foundation model*): a powerful text continuer that doesn't yet follow instructions. Ask it "What is the capital of France?" and it might continue with "What is the capital of Germany?", because that's a plausible continuation of a quiz.

### Scaling laws

In 2020, Kaplan et al. at OpenAI found that an LLM's loss falls smoothly as a **power law** in three quantities: parameters $N$, training tokens $D$ and compute $C$ (roughly $C\approx6ND$ FLOPs), across many orders of magnitude. Bigger, longer-trained models are predictably better, which justified the enormous scale-up.

In 2022, DeepMind's **Chinchilla** paper refined the recipe: for a fixed compute budget, parameters and training tokens should be scaled **equally**, at roughly **20 tokens per parameter**. Many earlier models (GPT-3: 175B parameters, 300B tokens) were undertrained; Chinchilla (70B parameters, 1.4T tokens) beat much larger models. Since then, models meant to be deployed widely are often trained far *beyond* compute-optimal (Llama 3 8B on about 15T tokens), because a smaller model that's been trained longer is cheaper to run for millions of users.

@fig f27_scaling | Left: schematic scaling curves; each model size eventually plateaus, and the best size grows with compute. Right: tokens per parameter for some well-known models.

### Emergent abilities and in-context learning

As models scaled, they became able to perform tasks they were never explicitly trained for, simply from instructions or examples in the prompt: **in-context learning** (GPT-3, 2020). Some abilities (multi-step arithmetic, following complex instructions) appear to improve sharply at certain scales; whether these are truly sudden "emergent" jumps or artefacts of how they're measured is debated. In any case, scale plus good data plus the later training stages produced general-purpose models.

## The three training stages

@fig f27_stages | From base model to assistant: pretraining, supervised fine-tuning, preference tuning.

1. **Pretraining:** next-token prediction on massive unlabelled text (this chapter). By far the most compute.
2. **Supervised fine-tuning (SFT) / instruction tuning:** continue training on curated (instruction, response) pairs so the model learns to follow instructions and adopt a conversational format (Chapter 34).
3. **Preference tuning / alignment:** further tune with human (or AI) preference judgments, via **RLHF** or **DPO**, to make answers more helpful, honest and harmless (Chapter 34).

## Open and closed models

- **Proprietary models** (OpenAI's GPT-4 family, Anthropic's Claude, Google's Gemini) are accessed through APIs: very capable, no GPU needed, but you send data to a provider, pay per token, and can't inspect or fully control the model.
- **Open-weight models** (Llama, Mistral/Mixtral, Phi, Gemma, Qwen, DeepSeek, Falcon…) can be downloaded and run locally or fine-tuned, giving control and privacy at the cost of hardware and engineering. **Quantisation** (storing weights in 8, 4 or fewer bits; Chapter 34) makes billion-parameter models fit on consumer GPUs and even laptops (llama.cpp, GGUF files, Ollama).
- **Libraries:** Hugging Face `transformers` for most models; vLLM and TGI for fast serving; LangChain and LlamaIndex for building applications (Chapter 31).

## Limitations to keep in mind

- **Hallucinations:** fluent, confident, wrong (next section).
- **Knowledge cut-off:** a model knows nothing after its training data was collected unless given tools or retrieved documents.
- **Context limits and "lost in the middle":** information in very long prompts may be used less reliably, especially in the middle.
- **Bias and safety:** models absorb biases and harmful content from training data; alignment reduces but doesn't remove risks.
- **Cost and latency:** large models are expensive to run; smaller, specialised or quantised models are often the practical choice.

## Why LLMs hallucinate

A **hallucination** is content that is fluent and well-formed but factually wrong or unsupported by any source, produced by exactly the same process, and often with the same apparent confidence, as correct content. It isn't a bug that only bad models have; it follows from what training optimises. Four compounding reasons:

1. **The objective rewards plausibility, not truth.** Cross-entropy pushes $p_\theta(x_t\mid x_{<t})$ towards the distribution of text in the corpus. Nothing in $-\log p_\theta(y\mid x)$ distinguishes "this is true" from "this is a likely thing to say here". When the data under-determines a fact (a rare date, an obscure citation), the model must still output *some* distribution, and a confident-sounding wrong completion can be more likely than "I don't know", simply because confident assertions are far more common in text than admissions of ignorance.
2. **Exposure bias compounds errors.** In training, the model always conditions on the true prefix (teacher forcing); it never sees its own mistakes as input. At generation time it conditions on its own outputs. One subtly wrong token puts every later step on an out-of-distribution prefix, and nothing tells the model it has gone wrong: locally, continuing the error still looks like normal text, so it elaborates fluently.
3. **Sampling injects randomness.** Any decoding other than greedy samples from a distribution with some mass on wrong tokens. A well-calibrated model that gives a fact 85% probability will, over enough generations, sample the other 15%. That's the price of the variety sampling exists to provide.
4. **Softmax always sums to 1.** The model can't express "I have no information" except as a flatter distribution, and even a flat distribution yields a definite, fluent token once sampled or arg-maxed. There's no built-in "abstain" option unless training explicitly taught the model when and how to say it doesn't know.

@fig fllm_hallucination | Four reasons hallucination is structural rather than accidental, and the mitigation that targets each.

!!! intuition "The takeaway"
    The model is doing exactly what it was trained to do (produce high-likelihood continuations) in a regime where "likely text" and "true statement" have come apart: rare facts, its own off-track prefixes, or sampling noise. So the fixes attack that gap directly: **ground** the context in retrieved facts (Chapters 32–33), **reward calibrated abstention** through instruction and preference tuning (Chapter 34), and **constrain or verify** outputs at decoding time (Chapter 31).

!!! fun "Ask a base model a question…"
    User: "What's the best way to learn machine learning?" Base model: "What's the best way to learn deep learning? What's the best way to learn Python? What's the best way to learn…" It's not being evasive; it's continuing what looks like a list of forum questions. That's why stage two exists.

!!! summary
    - An LLM tokenises the prompt, embeds tokens, passes them through a stack of transformer blocks, and maps the last position's vector to **next-token probabilities** with the LM head; generation repeats this **autoregressively**.
    - The chain rule $p(x_{1:T}) = \prod_t p(x_t\mid x_{<t})$ reduces language modelling to next-token prediction. Logits $\mathbf{z} = \mathbf{W}_U\mathbf{h}$; softmax (computed stably by subtracting $z_{\max}$); **temperature** $e^{z_i/\tau}$ sharpens ($\tau<1$) or flattens ($\tau>1$) without changing the ranking.
    - **Cross-entropy** $-\log p_y$ is maximum likelihood; its gradient is $\mathbf{p}-\mathbf{e}_y$; **perplexity** $= e^{\text{mean CE}}$.
    - **Decoding:** greedy, beam (log-prob sums, length penalty), temperature, **top-k**, **top-p**, applied in the order temperature → top-k → top-p → sample; low temperature for precise tasks, higher for creative ones. None can fix a wrong ranking.
    - Tokens are processed in **parallel streams** up to the **context window**; the **KV cache** avoids recomputation (prefill vs decode phases).
    - Modern blocks: **pre-RMSNorm**, **SwiGLU**, **RoPE**; efficient attention via **local/sparse**, **MQA/GQA**, **FlashAttention**, PagedAttention; **mixture of experts** for capacity at lower compute.
    - **Pretraining** = self-supervised next-token prediction on trillions of filtered tokens → base model. **Scaling laws**: loss falls as a power law; **Chinchilla**: ~20 tokens per parameter for compute-optimal training.
    - Three stages: pretraining → **SFT** → **preference tuning**. Open vs proprietary trade-offs; limitations include hallucination, cut-offs, context issues, bias and cost.
    - **Hallucination is structural:** plausibility ≠ truth in the objective, exposure bias, sampling noise, and a softmax that always commits. Mitigate with retrieval, calibrated abstention in post-training, and constrained or verified decoding.

!!! check
    1. Which position's output is used to predict the next token? <span class="ans">Answer: the last position's.</span>
    2. What does a temperature of 0.2 do compared with 1.0? <span class="ans">Answer: it sharpens the distribution, making outputs more deterministic and conservative.</span>
    3. What does the KV cache store, and why is it valid to reuse? <span class="ans">Answer: keys and values of previous tokens at every layer; with causal attention they never change when new tokens are appended.</span>
    4. How does grouped-query attention save memory? <span class="ans">Answer: several query heads share one key/value head, shrinking the KV cache.</span>
    5. Under the Chinchilla rule, roughly how many tokens should a 10B-parameter model be trained on for compute-optimal training? <span class="ans">Answer: about 200 billion.</span>
    6. Logits (3, 1, 0), true token is the second. What is the gradient of the cross-entropy with respect to the logits? <span class="ans">Answer: p = softmax = (0.844, 0.114, 0.042), so p − e_y = (0.844, −0.886, 0.042).</span>
    7. Sorted probabilities (0.5, 0.2, 0.15, 0.1, 0.05). Which tokens does top-p with p = 0.8 keep, and what are their renormalised probabilities? <span class="ans">Answer: the first three (0.5, 0.7, 0.85 ≥ 0.8): 0.588, 0.235, 0.176.</span>
    8. Can raising the temperature make the model's second-ranked token more likely than its first? <span class="ans">Answer: no; dividing all logits by the same positive τ preserves their order, so the ranking never changes (τ → ∞ only makes them equal).</span>

!!! interview
    - *"Walk me through how an LLM generates text."* Tokenise → embed → N blocks → LM head → softmax → decode → append → repeat with a KV cache.
    - *"Top-k vs top-p?"* Fixed count vs adaptive probability mass.
    - *"Why do LLMs hallucinate?"* Cross-entropy rewards plausible continuations, not verified facts; exposure bias from teacher forcing; sampling noise; softmax has no abstain option; plus knowledge cut-offs. Mitigations: RAG, abstention training, verification, constrained decoding.
    - *"Derive the gradient of softmax cross-entropy."* $-z_y+\log\sum e^{z_j}$ → $p_k - [k=y]$, i.e. $\mathbf{p}-\mathbf{e}_y$.
    - *"Why subtract the max logit in softmax?"* Shift-invariance makes it exact; it prevents overflow.
    - *"What are scaling laws?"* Power-law relationships between loss and parameters/data/compute; Chinchilla's compute-optimal ratio.

!!! source
    Based on Alammar & Grootendorst Chapter 1 (the moving definition of an LLM, the training paradigm, proprietary vs open models, generating your first text) and Chapter 3 (inputs and outputs of a trained transformer LLM, components of the forward pass, sampling/decoding, parallel token processing and context size, caching keys and values, inside the transformer block, recent improvements: efficient attention, the modern transformer block, RoPE, other experiments) and Chapter 12 (the three training steps); 3Blue1Brown *Deep Learning* chapters 5–7 (GPT structure, unembedding, temperature, MLPs storing facts); and Géron's published 2nd edition, Chapter 16 (an avalanche of transformer models). The sections on the chain-rule factorisation, logits, softmax and temperature, cross-entropy and its gradient, worked decoding examples, KV-cache memory and the causes of hallucination follow the author's own typed notes on LLM fundamentals.
