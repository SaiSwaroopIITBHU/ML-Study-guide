---
title: Inside Large Language Models
short: Inside LLMs
subtitle: Pretraining, next-token prediction and the machinery that makes it fast
quip: "An LLM is, at heart, a very, very good autocomplete. The surprising part is how much you need to understand about the world to autocomplete it well."
learn: Trace an LLM's forward pass from prompt to next-token probabilities | Compare decoding strategies: greedy, beam, temperature, top-k and top-p sampling | Explain parallel token processing, context windows and the KV cache | Describe modern transformer improvements: pre-norm/RMSNorm, SwiGLU, RoPE, multi-query and grouped-query attention, sparse/local and Flash attention, mixture of experts | Explain pretraining, scaling laws and the compute-optimal (Chinchilla) recipe | Know the three training stages and the main limitations of LLMs
mood: wow
---

## What is a large language model?

A **language model** assigns probabilities to sequences of tokens. A **causal (autoregressive)** language model does so one token at a time: given everything so far, it predicts a probability distribution for the next token. A **large** language model (LLM) is such a model, usually a decoder-only transformer, with billions of parameters, pretrained on trillions of tokens.

What counts as "large" keeps moving: GPT-2 (2019, 1.5 billion parameters) was considered dangerously large; today much smaller models outperform it. Alammar and Grootendorst use "LLM" broadly for generative decoder models *and* representation (encoder) models such as BERT; this chapter focuses on the generative ones.

### Inputs and outputs

At the highest level: text in, text out. Under the hood:

@fig f27_pipeline | The generation loop. The model outputs a distribution; a decoding strategy picks a token; it's appended and the loop repeats.

1. The **tokenizer** turns the prompt into token IDs (Chapter 26).
2. The **embedding layer** turns IDs into vectors (positions are added or applied inside attention).
3. A **stack of transformer blocks** (32 in Llama-2-7B, 96 in GPT-3) refines each token's vector with attention and MLPs (Chapter 25).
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

## Choosing the next token: decoding

The model outputs probabilities; how we turn them into text matters a lot.

- **Greedy decoding:** always pick the most probable token. Deterministic, good for short factual answers, but tends to be dull and can loop ("I think that I think that…").
- **Beam search:** keep the $k$ most probable partial sequences (Chapter 24). Good for translation and summarisation; tends to produce generic text in open-ended generation.
- **Sampling:** draw the next token at random according to the probabilities. Diverse, but occasionally picks very unlikely tokens and derails.
- **Temperature** $T$ rescales logits before the softmax, $p_i\propto\exp(z_i/T)$: $T<1$ sharpens (more predictable), $T>1$ flattens (more creative, more errors), $T\to0$ approaches greedy.
- **Top-k sampling:** sample only from the $k$ most probable tokens.
- **Top-p (nucleus) sampling:** sample from the smallest set of tokens whose cumulative probability exceeds $p$ (e.g. 0.9). The set adapts: small when the model is confident, large when many continuations are plausible.

@fig f27_decoding | Greedy, top-k and top-p decoding on the same distribution.

```python
out = model.generate(ids, max_new_tokens=100, do_sample=True,
                     temperature=0.7, top_p=0.9, repetition_penalty=1.1)
```

Rules of thumb: low temperature (0–0.3) for extraction, classification, code and factual Q&A; around 0.7–1.0 with top-p for creative writing and brainstorming. Chapter 29 adds **constrained decoding** (forcing outputs to follow a grammar such as JSON).

## Processing tokens in parallel

Each input token flows through the stack in its own "stream", and all streams are computed **in parallel**, interacting only through attention. The number of tokens a model can handle at once is its **context window** (or context length): 2,048 for GPT-3, 4,096 for the model above, and hundreds of thousands to millions for some recent models. During generation only the **last** stream's output is used to choose the next token, but the other streams' intermediate results are needed for attention.

@fig f27_parallel | Tokens are processed in parallel streams; the last stream predicts the next token.

@fig f27_context | Context windows of a few landmark models at launch.

### The KV cache

When generating token 101, the keys and values of tokens 1–100 are exactly the same as when generating token 100 (causal attention means earlier tokens never see later ones). Recomputing them would waste effort. The **KV cache** stores every layer's keys and values for previous tokens, so each new step only computes the new token's query, key and value and attends over the cache. This makes generation dramatically faster, and it's on by default (`use_cache=True`). The cost is memory: the cache grows with layers × heads × head dimension × sequence length × batch size, and for long contexts it can exceed the model weights themselves.

@fig f27_kvcache | With a KV cache, each generation step processes one token instead of the whole sequence.

Generation therefore has two phases: **prefill** (process the whole prompt in parallel, filling the cache; compute-bound) and **decode** (one token at a time; memory-bandwidth-bound). That's why long prompts and long outputs have different costs and latencies.

## Inside the transformer block, revisited

Each block has two parts (Chapter 25):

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
2. **Supervised fine-tuning (SFT) / instruction tuning:** continue training on curated (instruction, response) pairs so the model learns to follow instructions and adopt a conversational format (Chapter 31).
3. **Preference tuning / alignment:** further tune with human (or AI) preference judgments, via **RLHF** or **DPO**, to make answers more helpful, honest and harmless (Chapter 31).

## Open and closed models

- **Proprietary models** (OpenAI's GPT-4 family, Anthropic's Claude, Google's Gemini) are accessed through APIs: very capable, no GPU needed, but you send data to a provider, pay per token, and can't inspect or fully control the model.
- **Open-weight models** (Llama, Mistral/Mixtral, Phi, Gemma, Qwen, DeepSeek, Falcon…) can be downloaded and run locally or fine-tuned, giving control and privacy at the cost of hardware and engineering. **Quantisation** (storing weights in 8, 4 or fewer bits; Chapter 31) makes billion-parameter models fit on consumer GPUs and even laptops (llama.cpp, GGUF files, Ollama).
- **Libraries:** Hugging Face `transformers` for most models; vLLM and TGI for fast serving; LangChain and LlamaIndex for building applications (Chapter 29).

## Limitations to keep in mind

- **Hallucinations:** LLMs generate fluent text that can be confidently wrong, including invented citations and facts. They predict plausible text, not verified truth. Retrieval (Chapter 30), verification and careful prompting reduce but don't eliminate this.
- **Knowledge cut-off:** a model knows nothing after its training data was collected unless given tools or retrieved documents.
- **Context limits and "lost in the middle":** information in very long prompts may be used less reliably, especially in the middle.
- **Bias and safety:** models absorb biases and harmful content from training data; alignment reduces but doesn't remove risks.
- **Cost and latency:** large models are expensive to run; smaller, specialised or quantised models are often the practical choice.

!!! fun "Ask a base model a question…"
    User: "What's the best way to learn machine learning?" Base model: "What's the best way to learn deep learning? What's the best way to learn Python? What's the best way to learn…" It's not being evasive; it's continuing what looks like a list of forum questions. That's why stage two exists.

!!! summary
    - An LLM tokenises the prompt, embeds tokens, passes them through a stack of transformer blocks, and maps the last position's vector to **next-token probabilities** with the LM head; generation repeats this **autoregressively**.
    - **Decoding:** greedy, beam, temperature, **top-k**, **top-p**; low temperature for precise tasks, higher for creative ones.
    - Tokens are processed in **parallel streams** up to the **context window**; the **KV cache** avoids recomputation (prefill vs decode phases).
    - Modern blocks: **pre-RMSNorm**, **SwiGLU**, **RoPE**; efficient attention via **local/sparse**, **MQA/GQA**, **FlashAttention**, PagedAttention; **mixture of experts** for capacity at lower compute.
    - **Pretraining** = self-supervised next-token prediction on trillions of filtered tokens → base model. **Scaling laws**: loss falls as a power law; **Chinchilla**: ~20 tokens per parameter for compute-optimal training.
    - Three stages: pretraining → **SFT** → **preference tuning**. Open vs proprietary trade-offs; limitations include hallucination, cut-offs, context issues, bias and cost.

!!! check
    1. Which position's output is used to predict the next token? <span class="ans">Answer: the last position's.</span>
    2. What does a temperature of 0.2 do compared with 1.0? <span class="ans">Answer: it sharpens the distribution, making outputs more deterministic and conservative.</span>
    3. What does the KV cache store, and why is it valid to reuse? <span class="ans">Answer: keys and values of previous tokens at every layer; with causal attention they never change when new tokens are appended.</span>
    4. How does grouped-query attention save memory? <span class="ans">Answer: several query heads share one key/value head, shrinking the KV cache.</span>
    5. Under the Chinchilla rule, roughly how many tokens should a 10B-parameter model be trained on for compute-optimal training? <span class="ans">Answer: about 200 billion.</span>

!!! interview
    - *"Walk me through how an LLM generates text."* Tokenise → embed → N blocks → LM head → softmax → decode → append → repeat with a KV cache.
    - *"Top-k vs top-p?"* Fixed count vs adaptive probability mass.
    - *"Why are LLM outputs sometimes wrong?"* Trained to produce plausible continuations, not verified facts; knowledge cut-off; ambiguity; sampling randomness.
    - *"What are scaling laws?"* Power-law relationships between loss and parameters/data/compute; Chinchilla's compute-optimal ratio.

!!! source
    Based on Alammar & Grootendorst Chapter 1 (the moving definition of an LLM, the training paradigm, proprietary vs open models, generating your first text) and Chapter 3 (inputs and outputs of a trained transformer LLM, components of the forward pass, sampling/decoding, parallel token processing and context size, caching keys and values, inside the transformer block, recent improvements: efficient attention, the modern transformer block, RoPE, other experiments) and Chapter 12 (the three training steps); 3Blue1Brown *Deep Learning* chapters 5–7 (GPT structure, unembedding, temperature, MLPs storing facts); and Géron's published 2nd edition, Chapter 16 (an avalanche of transformer models).
