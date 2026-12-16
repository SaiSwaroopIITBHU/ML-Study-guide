---
title: Search, from Scratch
short: Search
subtitle: Dense vectors, sparse counts, fusion, reranking, and how to tell if any of it works
quip: "Ask a librarian for 'that space film from 2014' and she says Interstellar. Ask a keyword index and it says 'no documents contain the word that'. This chapter teaches the computer to be the librarian, and when to still trust the index."
learn: Explain why retrieval matters for LLMs and the three building blocks: dense retrieval, reranking and generation | Compute cosine similarity and Euclidean distance by hand and prove they rank normalised vectors identically | Explain exact and approximate nearest-neighbour search: flat, IVF, HNSW and product quantisation in FAISS | Compute IDF and a full BM25 score by hand, and explain what k₁ and b do at their limits | Fuse rankings with reciprocal rank fusion and explain why it uses ranks, not scores | Contrast bi-encoders and cross-encoders and do the cost arithmetic behind retrieve-then-rerank | Compute recall@k, precision@k, MRR, AP and NDCG for a ranked list
mood: happy
---

## Why search matters for LLMs

Shortly after BERT appeared, Google and Bing added it to their search engines and called it one of the biggest improvements to search in years. Search is also the main remedy for two LLM weaknesses (Chapter 30): **hallucination** and **outdated or missing knowledge**. Instead of relying on what the model memorised in pretraining, you **retrieve** relevant text and let the model read it.

This chapter is about the retrieval half: finding the right passages, fast, out of millions. Chapter 33 builds full RAG systems on top of it. Alammar and Grootendorst describe three building blocks:

@fig f29_overview | Dense retrieval, reranking and retrieval-augmented generation.

There are two families of retrievers. **Dense retrieval** compares learned embedding vectors and matches **meaning**. **Sparse retrieval** compares the literal words of query and document, weighted by statistics such as BM25, and matches **terms**. Both produce a ranked list of candidates; they differ in what "similar" means. Real systems usually run both and fuse the results, then rerank the best candidates with a slower, more accurate model. We take them in that order, then measure them.

## Dense retrieval

### Embeddings, and how they're trained

An embedding model $f_\phi$ maps a piece of text to a dense vector $\mathbf{d} = f_\phi(x)\in\mathbb{R}^d$ (typically 384–1,536 dimensions) such that geometric closeness means semantic relatedness (Chapter 27). Every chunk of the corpus is embedded **once**, offline; each query is embedded at query time; retrieval becomes "find the stored vectors nearest to $\mathbf{q}$".

"When did Interstellar come out?" finds "Interstellar was released in 2014" even though they share only one word. Two texts with **no** words in common ("car", "automobile") can still land close together.

@fig f29_dense | The query lands near documents about the same topic, regardless of exact wording.

How does a model learn that geometry? With a **contrastive** objective: pairs known to match (a question and its answer passage) are pulled together and non-matching pairs pushed apart. The standard loss, **InfoNCE**, for a query $\mathbf{q}$, its positive passage $\mathbf{d}^+$ and $M$ negatives $\mathbf{d}^-_j$:

$$\mathcal{L}_{\text{InfoNCE}} = -\log\frac{\exp\big(\operatorname{sim}(\mathbf{q},\mathbf{d}^+)/\tau\big)}{\exp\big(\operatorname{sim}(\mathbf{q},\mathbf{d}^+)/\tau\big) + \sum_{j=1}^{M}\exp\big(\operatorname{sim}(\mathbf{q},\mathbf{d}^-_j)/\tau\big)}.$$

This is exactly softmax cross-entropy (Chapter 30) over $M+1$ candidates, with similarities playing the role of logits and the true passage as the correct class. So an embedding model is only as good as its positive and negative pairs, not just its size. (Chapter 34 trains one with in-batch negatives.)

### Cosine similarity

$$\operatorname{cos\_sim}(\mathbf{q},\mathbf{d}) = \frac{\mathbf{q}\cdot\mathbf{d}}{\lVert\mathbf{q}\rVert\,\lVert\mathbf{d}\rVert} = \frac{\sum_i q_id_i}{\sqrt{\sum_i q_i^2}\sqrt{\sum_i d_i^2}}\in[-1,1].$$

It's the cosine of the angle between the vectors: it measures **direction** and ignores **length** ($\operatorname{cos\_sim}(c\mathbf{q},\mathbf{d}) = \operatorname{cos\_sim}(\mathbf{q},\mathbf{d})$ for any $c>0$). That's deliberate: a longer passage may produce a longer raw vector without being more relevant.

!!! example "Cosine similarity by hand"
    $\mathbf{q} = (1, 2, 0)$, $\mathbf{d}_1 = (2, 4, 0)$, $\mathbf{d}_2 = (0, 1, 3)$.

    - $\mathbf{q}\cdot\mathbf{d}_1 = 2 + 8 + 0 = 10$; $\lVert\mathbf{q}\rVert = \sqrt5 = 2.236$, $\lVert\mathbf{d}_1\rVert = \sqrt{20} = 4.472$; cosine $= 10/10 = 1.000$. Exactly 1, because $\mathbf{d}_1 = 2\mathbf{q}$: same direction, twice the length.
    - $\mathbf{q}\cdot\mathbf{d}_2 = 0 + 2 + 0 = 2$; $\lVert\mathbf{d}_2\rVert = \sqrt{10} = 3.162$; cosine $= 2/7.071 = 0.283$.

    $\mathbf{d}_1$ ranks far above $\mathbf{d}_2$.

### Euclidean distance, and why it gives the same ranking

$$\lVert\mathbf{q}-\mathbf{d}\rVert_2 = \sqrt{\textstyle\sum_i (q_i-d_i)^2}$$

is a **distance** (lower = more similar) and is sensitive to length as well as direction. But for **unit-length** vectors ($\lVert\mathbf{q}\rVert = \lVert\mathbf{d}\rVert = 1$):

$$\lVert\mathbf{q}-\mathbf{d}\rVert^2 = \lVert\mathbf{q}\rVert^2 + \lVert\mathbf{d}\rVert^2 - 2\,\mathbf{q}\cdot\mathbf{d} = 2\big(1-\operatorname{cos\_sim}(\mathbf{q},\mathbf{d})\big).$$

Squared distance is a strictly decreasing function of cosine similarity, so **ranking by smallest L2 distance and by largest cosine gives identical orderings**. That's why many indexes only implement L2 or inner product and expect you to normalise embeddings first.

!!! example "Checking the identity"
    Normalise: $\hat{\mathbf{q}} = (0.447, 0.894, 0)$, $\hat{\mathbf{d}}_2 = (0, 0.316, 0.949)$. Their dot product is $0.894\times0.316 = 0.283$ (the same cosine as before, since cosine ignores length). Squared distance: $0.447^2 + (0.894-0.316)^2 + 0.949^2 = 0.200 + 0.334 + 0.901 = 1.435$. And $2(1-0.283) = 1.434$. ✓ (up to rounding)

@fig fsearch_cosine_l2 | Left: cosine looks only at the angle, so a vector and its double score 1. Right: on the unit circle, a smaller angle always means a shorter chord, so L2 distance and cosine rank neighbours identically.

### Top-k retrieval

Given a similarity $\operatorname{sim}$ and indexed vectors $\mathbf{d}_1,\dots,\mathbf{d}_N$, top-k retrieval returns the indices of the $k$ highest scores:

$$\operatorname{TopK}(\mathbf{q},k) = \operatorname*{arg\,max}^{(k)}_{i\in\{1..N\}}\operatorname{sim}(\mathbf{q},\mathbf{d}_i).$$

!!! example "Top-2 out of four"
    $\mathbf{q} = (1, 0, 1)$ and $\mathbf{d}_1 = (1,0,1)$, $\mathbf{d}_2 = (0,1,0)$, $\mathbf{d}_3 = (1,1,1)$, $\mathbf{d}_4 = (-1,0,-1)$. Cosines: $1.000$, $0.000$, $2/(\sqrt2\sqrt3) = 0.816$, $-1.000$. Ranking $\mathbf{d}_1 > \mathbf{d}_3 > \mathbf{d}_2 > \mathbf{d}_4$, so $\operatorname{TopK}(\mathbf{q},2) = \{\mathbf{d}_1,\mathbf{d}_3\}$. Note $\mathbf{d}_4$: the same pattern as $\mathbf{d}_1$ with flipped sign scores the **minimum**, −1. Opposite direction is penalised as strongly as identical direction is rewarded.

### Exact search

**Exact (flat, brute-force) search** compares $\mathbf{q}$ with every stored vector: $O(N\cdot d)$ per query (FAISS's `IndexFlatL2` / `IndexFlatIP`). It always finds the true top-k, and with batched matrix multiplication on a GPU it's fast enough up to a few hundred thousand vectors. But its cost is linear in $N$: double the corpus, double the latency. At millions or billions of vectors you need something cleverer.

```python
from sentence_transformers import SentenceTransformer
import faiss, numpy as np
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
chunk_emb = model.encode(chunks, normalize_embeddings=True)          # (n_chunks, 384)
index = faiss.IndexFlatIP(chunk_emb.shape[1]); index.add(chunk_emb)   # inner product = cosine
q = model.encode(["When did Interstellar come out?"], normalize_embeddings=True)
scores, ids = index.search(q, k=5)
[chunks[i] for i in ids[0]]
```

### Approximate nearest-neighbour search

**ANN search** trades a small, controllable amount of accuracy (occasionally missing a true neighbour) for a big speed-up, by searching only a well-chosen subset of the vectors. **FAISS** (Facebook AI Similarity Search) is the library that implements the main index types, exact and approximate, on CPU and GPU, from thousands to billions of vectors. It isn't a similarity measure; it's the engine that makes searching under one fast.

**IVF (inverted file index).** Cluster the vectors with k-means into $n_{\text{list}}$ cells, each with a centroid, and file every vector under its nearest centroid (an *inverted list*, like a book index). At query time compare $\mathbf{q}$ with the centroids (cheap, $O(n_{\text{list}}\cdot d)$), then search exhaustively only inside the $n_{\text{probe}}$ nearest cells. The cost drops from $O(N d)$ to roughly

$$O\Big(n_{\text{list}}\,d + \frac{n_{\text{probe}}}{n_{\text{list}}}\,N\,d\Big).$$

$n_{\text{probe}}$ is the accuracy/speed knob: search more cells, find more true neighbours, take longer.

@fig fsearch_ivf | IVF: the space is split into cells around k-means centroids. A query visits only its nprobe nearest cells (here 2), so a neighbour just over a cell boundary can be missed.

**HNSW (hierarchical navigable small-world graph).** Link every vector to a few of its near neighbours, in several layers: the top layers are sparse "highways" with long jumps, the bottom layer is dense and local. A query enters at the top, greedily walks to whichever neighbour is closest to $\mathbf{q}$ until no neighbour is closer, drops a layer, and repeats. Expected cost is close to $O(d\log N)$, far better scaling than IVF, at the price of more memory (all those edges) and slower index building. Its knob is the search breadth (`efSearch`).

@fig fsearch_hnsw | HNSW: start at the sparse top layer, make big greedy jumps towards the query, then descend and refine in denser layers.

| | IVF | HNSW |
|---|---|---|
| Structure | flat clusters (inverted lists) | multi-layer proximity graph |
| Query cost | $\approx O(n_{\text{list}} + \frac{n_{\text{probe}}}{n_{\text{list}}}N)$ | $\approx O(\log N)$ |
| Knob | `nprobe` | `efSearch` |
| Memory overhead | low (centroids + assignments) | higher (graph edges) |
| Updates | easy incremental inserts | harder to insert and delete |

**Product quantisation (PQ)** compresses the stored vectors themselves: split each vector into sub-vectors and replace each sub-vector by the ID of its nearest entry in a small learned codebook. Memory drops dramatically (often combined as **IVF-PQ**) at some further cost in accuracy. It's the same idea as 4-bit weight quantisation in QLoRA (Chapter 34), applied to embeddings instead of weights.

**Choosing an index:** flat for small corpora where exactness matters; IVF for a good balance at moderate to large scale; HNSW when latency is what binds and memory is affordable; add PQ when raw vector storage is the bottleneck (hundreds of millions of vectors). **Vector databases** (Weaviate, Pinecone, Qdrant, Milvus, Chroma, pgvector) wrap an ANN index with persistence, metadata filtering ("only documents tagged `department=legal`"), updates and horizontal scaling.

### Caveats of dense retrieval

- It **always returns something**, even when nothing relevant exists; use a similarity threshold or let the LLM say "I don't know".
- It can miss **exact matches**: product codes, names, rare jargon, numbers. Keyword search excels at these.
- A general embedding model may do poorly in a specialised domain (legal, medical, internal jargon); fine-tune it (Chapter 34).
- Questions and answers are different kinds of text; models trained on question–passage pairs (with "query:"/"passage:" prefixes in some families) work better than generic similarity models.

## Sparse retrieval: BM25 from scratch

Sparse retrieval represents texts as huge, mostly-zero vectors of term counts and scores lexical overlap. **BM25** ("best matching", Okapi BM25) is the classic ranking function behind Elasticsearch, OpenSearch and Lucene. Build it in three pieces.

### Term frequency

$$\operatorname{tf}(t,d) = \text{number of times term } t \text{ occurs in document } d.$$

A document that mentions a query term more often is more likely to be about it. But raw counts are a poor signal on their own: they don't **saturate** (100 mentions isn't 100 times "more about" the term than one), and they ignore **length** (a long document racks up counts of almost any word).

### Inverse document frequency

In a corpus of $N$ documents where $n_t$ contain term $t$, BM25 uses

$$\operatorname{idf}(t) = \ln\!\Big(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\Big).$$

Matching a **rare** term is strong evidence; matching a common one is almost none. As $n_t\to N$, $\operatorname{idf}\to\ln1 = 0$. (It's the same intuition as surprisal in information theory: a rare event carries more information when observed.)

!!! example "IDF of a common and a rare word"
    $N = 1{,}000$. "the" appears in 950 documents, "photosynthesis" in 12.

    - $\operatorname{idf}(\text{the}) = \ln\big(\frac{50.5}{950.5} + 1\big) = \ln 1.0531 = 0.052$
    - $\operatorname{idf}(\text{photosynthesis}) = \ln\big(\frac{988.5}{12.5} + 1\big) = \ln 80.08 = 4.383$

    Matching "photosynthesis" is worth about 85 times as much as matching "the".

### Saturation and length normalisation

BM25 replaces the raw count by

$$\frac{\operatorname{tf}(t,d)\,(k_1+1)}{\operatorname{tf}(t,d) + k_1\Big(1-b+b\,\frac{|d|}{\text{avgdl}}\Big)},$$

where $|d|$ is the document's length and avgdl the corpus average. Two effects in one expression:

- **Saturation:** as $\operatorname{tf}\to\infty$ the fraction approaches $k_1+1$, a ceiling, like a sigmoid flattening out. Extra repetitions add less and less.
- **Length normalisation:** a document longer than average inflates the denominator and so shrinks the score; a shorter one gets a boost.

### The BM25 formula

$$\boxed{\;\operatorname{BM25}(Q,d) = \sum_{t\in Q}\operatorname{idf}(t)\cdot\frac{\operatorname{tf}(t,d)\,(k_1+1)}{\operatorname{tf}(t,d) + k_1\Big(1-b+b\,\frac{|d|}{\text{avgdl}}\Big)}\;}$$

For each query term in the document: its global rarity (IDF) times a saturating, length-corrected measure of how strongly it appears here; summed over terms. A document scores highest when it contains many of the query's **rare** terms, each reasonably often relative to its own length.

**The two knobs, at their limits:**

- **$k_1$** (typically 1.2–2.0) controls how fast saturation kicks in. At $k_1 = 0$ the term part becomes $\operatorname{tf}/\operatorname{tf} = 1$ for any $\operatorname{tf}>0$: pure presence or absence. As $k_1\to\infty$ it approaches raw, unsaturated term frequency.
- **$b$** (typically 0.75) sets the strength of length normalisation. At $b = 0$ the length term is exactly 1: length is ignored. At $b = 1$ it's exactly $|d|/\text{avgdl}$: a document twice the average length has the length part of its denominator doubled.

@fig f29_bm25 | BM25's two key ideas: saturating term frequency and inverse document frequency.

!!! example "A full BM25 score by hand"
    Corpus: $N = 1{,}000$, avgdl $= 100$. Query {"neural", "network"}. Document $d$: $|d| = 150$, $\operatorname{tf}(\text{neural}) = 4$, $\operatorname{tf}(\text{network}) = 2$. "neural" occurs in 40 documents, "network" in 100. Use $k_1 = 1.5$, $b = 0.75$.

    1. **IDF:** $\operatorname{idf}(\text{neural}) = \ln\big(\frac{960.5}{40.5}+1\big) = \ln 24.716 = 3.208$; $\operatorname{idf}(\text{network}) = \ln\big(\frac{900.5}{100.5}+1\big) = \ln 9.960 = 2.298$.
    2. **Length factor:** $1 - 0.75 + 0.75\times\frac{150}{100} = 1.375$, so $k_1\times1.375 = 2.0625$.
    3. **"neural":** $\frac{4\times2.5}{4+2.0625} = \frac{10}{6.0625} = 1.650$.
    4. **"network":** $\frac{2\times2.5}{2+2.0625} = \frac{5}{4.0625} = 1.231$.
    5. **Total:** $3.208\times1.650 + 2.298\times1.231 = 5.293 + 2.829 = \mathbf{8.122}$.

    That one number is compared with every other document's BM25 score for the same query to produce the sparse ranking.

@fig fsearch_bm25_parts | Where the 8.122 comes from: each query term contributes IDF × saturated, length-normalised TF.

### Sparse vs dense

| | Sparse (BM25) | Dense (embeddings) |
|---|---|---|
| Representation | high-dimensional, mostly-zero term vectors | low-dimensional (384–1,536), dense |
| Matches on | exact lexical overlap | learned semantic similarity |
| Training needed | none (a formula) | yes (a trained encoder) |
| Synonyms, paraphrase | poorly | well |
| Rare terms, IDs, codes | well | often poorly (out of distribution) |
| Interpretability | high (per-term contributions) | low (opaque geometry) |
| New domains | robust | can degrade if unlike the training data |

**BM25 wins** on exact terminology: proper nouns, product codes, legal citations, error messages, rare jargon. It needs no training, so it's robust when a dense model trained on web text meets legal or biomedical text, and it's easy to debug because the score is a transparent sum.

**Dense retrieval wins** when query and answer share few words but mean the same thing: paraphrases, synonyms, and the classic mismatch of a *question* ("How do I reset my password?") against a *statement* ("To change your password, navigate to…"). With multilingual models it even works across languages, which BM25 can't do at all.

Their failures are largely **complementary**, which is the case for running both.

## Fusion and reranking

### Hybrid retrieval

**Hybrid retrieval** runs a dense and a sparse retriever on the same query and combines the two ranked lists. One way is score interpolation, $\lambda\,s_{\text{dense}} + (1-\lambda)\,s_{\text{sparse}}$, after normalising both. It works, but it's fiddly: BM25 scores are unbounded and depend on corpus statistics, cosine similarities live in $[-1,1]$, and a normalisation that suits one query may not suit the next.

### Reciprocal rank fusion

**RRF** sidesteps scores entirely and fuses **ranks**:

$$\boxed{\;\operatorname{RRF}(d) = \sum_{\text{lists }\ell}\frac{1}{k + \operatorname{rank}_\ell(d)}\;}$$

where $\operatorname{rank}_\ell(d)$ is $d$'s 1-based position in list $\ell$ (a list where $d$ doesn't appear contributes nothing) and $k$ is a smoothing constant, conventionally **60**. Ranks are always comparable integers, whichever method or score scale produced them, so RRF can fuse any number of lists with no calibration.

**What $k$ does.** Without it, rank 1 contributes $1/1$ and rank 2 contributes $1/2$: a 2× gap, so one method's top slot would dominate. With $k = 60$, ranks 1 and 2 contribute $1/61 = 0.0164$ and $1/62 = 0.0161$, a gap of under 2%. And since $\frac{d}{d\,\text{rank}}\frac{1}{k+\text{rank}} = -\frac{1}{(k+\text{rank})^2}$, the difference between neighbouring ranks shrinks quadratically: RRF cares whether a document is 1st or 3rd, and barely whether it's 50th or 52nd.

!!! example "Fusing two rankings by hand"
    Dense ranks four chunks [C, A, D, B]; BM25 ranks them [A, B, C, D]. With $k = 60$:

    | Chunk | dense rank | BM25 rank | RRF |
    |---|---|---|---|
    | A | 2 | 1 | $\frac1{62}+\frac1{61} = 0.03252$ |
    | B | 4 | 2 | $\frac1{64}+\frac1{62} = 0.03176$ |
    | C | 1 | 3 | $\frac1{61}+\frac1{63} = 0.03226$ |
    | D | 3 | 4 | $\frac1{63}+\frac1{64} = 0.03150$ |

    Fused: **A > C > B > D**. A (2nd and 1st) beats C (1st and 3rd): RRF rewards being consistently good across methods over being top in one and mediocre in the other.

@fig f29_rrf | Reciprocal rank fusion rewards documents ranked well by either method, and best by both.

@fig fsearch_rrf_curve | How much a single list contributes at each rank, with and without the smoothing constant. With k = 60 the top ranks no longer dominate, and deep ranks barely differ.

### Bi-encoders and cross-encoders

Every dense retriever above is a **bi-encoder**: query and document are encoded **independently** and compared afterwards,

$$\operatorname{sim}_{\text{bi}}(q,d) = f_\phi(q)\cdot f_\phi(d).$$

Because $f_\phi(d)$ doesn't depend on the query, every document can be embedded once, offline, and indexed. At query time only $f_\phi(q)$ is new. That's what makes bi-encoders scale.

A **cross-encoder** concatenates query and candidate, `[CLS] query [SEP] document [SEP]`, and runs them **together** through one transformer with full bidirectional attention (Chapter 28), outputting one relevance score:

$$\operatorname{sim}_{\text{cross}}(q,d) = g_\psi\big(\operatorname{encode}(q\oplus d)\big)\in\mathbb{R}.$$

Every query token can attend to every document token, so it can catch fine-grained interactions, such as a word in the document negating a word in the query, that a bi-encoder structurally can't, because the bi-encoder has squeezed each side into one vector before comparing.

@fig f29_bi_cross | Bi-encoders embed separately and compare; cross-encoders read query and document together.

### Retrieve, then rerank

A cross-encoder can't precompute anything about a document, so scoring a corpus means one full transformer pass **per document, per query**. The fix is two stages: a cheap first stage (BM25, dense or hybrid) retrieves a candidate pool of, say, 50–100; a **reranker** (cross-encoder) rescores just those; the best few go on to the LLM.

@fig f29_rerank_pipeline | Retrieve broadly and cheaply, then rerank precisely.

| | First-stage retrieval | Reranking |
|---|---|---|
| Model | bi-encoder and/or BM25 | cross-encoder |
| Searches | the whole corpus ($N$, maybe millions) | a small pool (~50–100) |
| Cost per query | $O(N)$, or $O(\log N)$ with ANN | $O(\text{pool})$ joint forward passes |
| Precomputable | yes: index built offline | no: query and document encoded together |
| Optimises | **recall** over a huge space | **precision** at the top |

**The cost arithmetic.** With corpus size $N$, pool size $M\ll N$ and $T_{\text{enc}}$ the cost of one transformer pass:

$$\text{cross-encoder only: } N\cdot T_{\text{enc}},\qquad \text{retrieve + rerank: } \underbrace{O(\log N)\text{ or }O(N/n_{\text{list}})}_{\text{cheap ANN}} + M\cdot T_{\text{enc}}.$$

For $N = 10^7$ and $M = 100$: ten million transformer passes per query versus one hundred, a $10^5$-fold cut in the expensive work, at the small, well-tolerated risk that the true best document wasn't in the pool. That's why essentially every production retrieval system is multi-stage. Adding a reranker is often the cheapest big improvement to an existing search system.

@fig fsearch_cost | Expensive transformer passes per query, log scale: running a cross-encoder over the whole corpus versus reranking a pool of 100.

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
pairs = [(query, chunks[i]) for i in ids[0]]
order = np.argsort(-reranker.predict(pairs))
best = [pairs[i][1] for i in order[:3]]
```

## Evaluating retrieval

You need a **test set** of queries with known relevant documents (human-labelled, or generated synthetically with an LLM and checked). Let $\text{Rel}$ be the truly relevant set for a query and $\text{Ret}_{1:k}$ the top $k$ retrieved.

**Recall@k:** of everything relevant, how much did we find?
$$\text{Recall@}k = \frac{|\text{Rel}\cap\text{Ret}_{1:k}|}{|\text{Rel}|}.$$
It puts a hard **ceiling** on the whole system: a generator can't use a passage it never received.

**Precision@k:** of what we returned, how much was relevant?
$$\text{Precision@}k = \frac{|\text{Rel}\cap\text{Ret}_{1:k}|}{k}.$$

They pull in opposite directions as $k$ grows: recall@k can only stay the same or rise (a bigger set can't lose hits), while precision@k usually falls, because later slots fill with weaker candidates.

!!! example "Recall and precision"
    $\text{Rel} = \{d_2, d_5, d_9\}$; the top 5 are $[d_2, d_1, d_7, d_9, d_3]$. Hits: $\{d_2, d_9\}$.

    - Recall@5 $= 2/3 = 0.667$. $d_5$ was never retrieved, so no generator can ever use it.
    - Precision@5 $= 2/5 = 0.400$.
    - At $k = 2$ ($[d_2, d_1]$): precision $1/2 = 0.500$ (higher), recall $1/3 = 0.333$ (lower).

@fig fsearch_pr_k | Precision@k and recall@k for the example as k grows: recall can only climb, precision tends to fall.

**Mean reciprocal rank (MRR):** for each query, $1/\text{rank}$ of the **first** relevant result (0 if none), averaged over queries:
$$\text{MRR} = \frac1{|Q|}\sum_{q\in Q}\frac1{\operatorname{rank}_1(q)}.$$
Right for factoid questions with one best source; blind to everything after the first hit. Example: first hits at ranks 1, 4 and none: $\text{MRR} = (1 + 0.25 + 0)/3 = 0.417$.

**Average precision (AP)** averages the precision at each rank where a relevant document appears; **MAP** averages AP over queries. It rewards ranking *all* the relevant documents high.

@fig f29_metrics | Retrieval metrics computed for one query's results.

**NDCG (normalised discounted cumulative gain)** handles **graded** relevance (very relevant > somewhat relevant) and cares about position:
$$\text{DCG@}k = \sum_{i=1}^{k}\frac{2^{\text{rel}_i}-1}{\log_2(i+1)},\qquad \text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}\in[0,1],$$
where IDCG is the DCG of the ideal ordering. The **gain** $2^{\text{rel}}-1$ grows exponentially (grade 3 is worth 7, grade 1 is worth 1); the **discount** $\log_2(i+1)$ grows slowly with rank (1 at rank 1, 3.46 at rank 10); and dividing by the ideal makes queries with different numbers of relevant documents comparable.

!!! example "NDCG@4 by hand"
    Retrieved relevance grades at ranks 1–4: $(3, 0, 1, 2)$.

    - DCG $= \frac{7}{1} + \frac{0}{1.585} + \frac{1}{2} + \frac{3}{2.322} = 7 + 0 + 0.5 + 1.292 = 8.792$.
    - Ideal order $(3, 2, 1, 0)$: IDCG $= 7 + \frac{3}{1.585} + 0.5 + 0 = 9.393$.
    - NDCG@4 $= 8.792/9.393 = \mathbf{0.936}$.

    The ranking scores 93.6% of the best possible. The whole gap comes from the grade-2 document sitting at rank 4 instead of rank 2, a small displacement the discount penalises mildly.

@fig fsearch_ndcg | NDCG for the example: each document's gain divided by its position discount, actual order versus the ideal order.

!!! fun "The two librarians"
    Librarian BM25 has read nothing but remembers every word on every page. Ask for "ISO-27001 clause 5.3" and she's there in a second; ask for "that thing about who's in charge of security" and she shrugs. Librarian Dense has read everything once and remembers the gist; she nails the vague question and hands you clause 5.2 for the precise one. The cross-encoder is the senior librarian who reads every candidate carefully. She's brilliant, so you only ever give her the top fifty.

!!! summary
    - Retrieval grounds LLMs; the stack is **retrieve → (fuse) → rerank → generate** (Chapter 33).
    - **Dense:** contrastively trained embeddings (InfoNCE = softmax cross-entropy over candidates); **cosine** ignores length; for unit vectors $\lVert\mathbf{q}-\mathbf{d}\rVert^2 = 2(1-\cos)$, so L2 and cosine rank identically.
    - **Search:** exact flat search is $O(Nd)$; **IVF** ($n_{\text{list}}$ cells, search $n_{\text{probe}}$), **HNSW** (layered graph, ~$O(\log N)$), **PQ** (compressed vectors); FAISS implements them; vector DBs add persistence and filters.
    - **BM25** $= \sum_t \operatorname{idf}(t)\cdot\frac{\operatorname{tf}(k_1+1)}{\operatorname{tf}+k_1(1-b+b|d|/\text{avgdl})}$; $k_1$ = saturation speed (0 → binary), $b$ = length normalisation (0 → none). Strong on rare terms and IDs; dense is strong on paraphrase.
    - **RRF** $=\sum_\ell 1/(k+\operatorname{rank}_\ell)$ with $k = 60$: fuses ranks, no score calibration, rewards consistency.
    - **Bi-encoders** precompute document vectors (scalable); **cross-encoders** encode pairs jointly (accurate, $N\cdot T_{\text{enc}}$); retrieve-then-rerank cuts expensive passes from $N$ to $M$.
    - **Metrics:** recall@k (a ceiling for RAG), precision@k, MRR (first hit), AP/MAP, NDCG (graded, position-discounted, normalised).

!!! check
    1. For unit vectors with cosine similarity 0.8, what is the squared Euclidean distance? <span class="ans">Answer: 2(1 − 0.8) = 0.4.</span>
    2. What happens to BM25's term part when k₁ = 0, and when b = 0? <span class="ans">Answer: k₁ = 0 makes it 1 for any tf > 0 (pure presence); b = 0 removes document length from the formula.</span>
    3. A user searches for an exact part number and dense retrieval fails. What would you add? <span class="ans">Answer: keyword search (BM25) in a hybrid setup, fused with RRF.</span>
    4. Why does RRF use ranks instead of the retrievers' scores? <span class="ans">Answer: BM25 scores and cosine similarities are on incomparable scales; ranks are always comparable, so no calibration is needed.</span>
    5. Document X is ranked 3rd by one retriever and absent from the other. Document Y is 10th in both. Which wins under RRF (k = 60)? <span class="ans">Answer: X: 1/63 = 0.0159; Y: 2/70 = 0.0286. Y wins.</span>
    6. Why not use a cross-encoder for the first retrieval stage? <span class="ans">Answer: it needs a forward pass per (query, document) pair and can't precompute anything, far too slow over millions of documents.</span>
    7. Results for a query: relevant at ranks 2 and 4 (2 relevant docs total). Compute MRR and AP. <span class="ans">Answer: RR = 1/2; AP = (1/2 + 2/4)/2 = 0.5.</span>
    8. Grades at ranks 1–3 are (0, 2, 1). Compute NDCG@3. <span class="ans">Answer: DCG = 0 + 3/1.585 + 1/2 = 2.393; IDCG (2, 1, 0) = 3 + 1/1.585 = 3.631; NDCG = 0.659.</span>

!!! interview
    - *"Cosine or dot product or L2?"* Cosine ignores length; on normalised vectors all three give the same ranking ($\lVert\mathbf{q}-\mathbf{d}\rVert^2 = 2 - 2\cos$); use what the embedding model was trained with.
    - *"How does FAISS search a billion vectors?"* ANN indexes: IVF with nprobe, HNSW graphs, PQ compression (IVF-PQ); trade recall for speed and memory; GPUs.
    - *"Explain BM25."* IDF × saturating, length-normalised TF; k₁ and b and their limits; why it beats embeddings on rare terms.
    - *"How would you combine keyword and vector search?"* Hybrid retrieval with RRF (k = 60) or normalised score interpolation; why rank fusion avoids calibration.
    - *"Bi-encoder vs cross-encoder?"* Separate vs joint encoding; precomputable vs not; recall vs precision; two-stage pipelines and the N vs M cost arithmetic.
    - *"Which retrieval metrics would you report?"* Recall@k (ceiling for RAG), precision@k, MRR for single-answer queries, NDCG for graded relevance.

!!! source
    Based on the author's typed notes on retrieval (dense retrieval and InfoNCE, cosine similarity and Euclidean distance with the normalisation identity, FAISS, exact and approximate search with IVF, HNSW and PQ, top-k retrieval, BM25 with TF, IDF, saturation, length normalisation and a worked score, k₁ and b, sparse vs dense, RRF with a worked fusion, bi-encoders, cross-encoders, retrieve-then-rerank and its cost arithmetic, recall@k, precision@k, MRR and NDCG with worked examples); Alammar & Grootendorst Chapter 8 (dense retrieval, nearest-neighbour search and vector databases, reranking with cross-encoders, retrieval evaluation including MAP) and Chapter 2 (embeddings); Robertson and Zaragoza (2009) on BM25; Cormack, Clarke and Büttcher (2009) on reciprocal rank fusion; Malkov and Yashunin (2018) on HNSW; Jégou, Douze and Schmid (2011) on product quantisation; Johnson, Douze and Jégou (2019) on FAISS; Järvelin and Kekäläinen (2002) on NDCG.
