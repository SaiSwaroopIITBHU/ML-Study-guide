---
title: Semantic Search and Retrieval-Augmented Generation
short: Search and RAG
subtitle: Give the model the right page before it answers
quip: "An LLM without retrieval is like a brilliant student taking a closed-book exam on a book they skimmed two years ago. RAG lets them bring the book."
learn: Build dense retrieval: chunking, embedding, vector indexes and nearest-neighbour search | Combine keyword (BM25) and dense search with rank fusion | Explain bi-encoders vs cross-encoders and use rerankers | Evaluate retrieval with precision@k, recall@k, MRR, MAP and nDCG | Build a RAG pipeline with grounded, cited answers using API or local models | Apply advanced RAG patterns and evaluate RAG systems for faithfulness and relevance
mood: happy
---

## Why search matters for LLMs

Shortly after BERT appeared, Google and Bing added it to their search engines and called it among the biggest improvements in search in years. Search is also the main remedy for two LLM weaknesses: **hallucination** and **outdated or missing knowledge**. Instead of relying on what the model memorised during pretraining, you retrieve relevant documents and let the model answer from them.

Alammar and Grootendorst describe three building blocks:

@fig f29_overview | Dense retrieval, reranking and retrieval-augmented generation.

## Dense retrieval

**Dense retrieval** embeds the query and every document into the same vector space (with a sentence-embedding model; Chapter 26), and returns the documents closest to the query. Unlike keyword search, it matches **meaning**: "When did Interstellar come out?" finds "Interstellar was released in 2014" even though they share only one word.

@fig f29_dense | The query lands near documents about the same topic, regardless of exact wording.

### The pipeline

1. **Chunk** the documents.
2. **Embed** each chunk.
3. **Index** the vectors in a nearest-neighbour index (a vector database).
4. At query time, **embed the query** and **search** for the top-k nearest chunks.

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

### Chunking long documents

Embedding models have input limits (often 512 tokens) and one vector can't faithfully summarise a whole book. So documents are split into **chunks**:

- one vector per document (fine for short texts like tweets or product titles);
- **fixed-size** chunks (e.g. 256–512 tokens);
- **overlapping** chunks, so a sentence near a boundary appears with its context;
- **semantic** chunks along sentence, paragraph or section boundaries;
- adding context to each chunk (the document title, section heading or a short summary) often helps a lot.

@fig f29_chunking | Chunking strategies. Chunk size and overlap are hyperparameters worth tuning.

### Nearest-neighbour search at scale

For thousands of vectors, exact search (compare the query with everything) is fine. For millions, use **approximate nearest neighbour** (ANN) indexes (Chapter 13): HNSW graphs, inverted-file (IVF) indexes with product quantisation (PQ) in FAISS, ScaNN, Annoy. **Vector databases** (Weaviate, Pinecone, Qdrant, Milvus, Chroma, pgvector in PostgreSQL) add persistence, metadata filtering (e.g. only documents from 2024, or only this user's files), updates and scaling.

### Caveats of dense retrieval

- It **always returns something**, even when nothing relevant exists; use a similarity threshold or let the LLM say "I don't know".
- It can miss **exact matches**: product codes, names, rare jargon, numbers. Keyword search excels at these.
- A general embedding model may do poorly in a specialised domain (legal, medical, internal jargon); fine-tune it (Chapter 30).
- Questions and answers are different kinds of text; models trained on question–passage pairs (with "query:"/"passage:" prefixes in some families) work better than generic similarity models.

## Keyword search and hybrid retrieval

**BM25** is the classic keyword ranking function behind search engines such as Elasticsearch and Lucene. For a query with terms $q_i$, a document $D$ of length $|D|$ (average length avgdl) scores

$$\text{BM25}(D,Q) = \sum_i\text{IDF}(q_i)\cdot\frac{f(q_i,D)\,(k_1+1)}{f(q_i,D)+k_1\left(1-b+b\frac{|D|}{\text{avgdl}}\right)},$$

where $f(q_i,D)$ is the term's frequency in the document, $k_1\approx1.2$–2 controls how quickly repeated terms saturate, and $b\approx0.75$ normalises for document length. Rare terms (high IDF) matter more; repeating a word gives diminishing returns.

@fig f29_bm25 | BM25's two key ideas: saturating term frequency and inverse document frequency.

**Hybrid search** runs keyword and dense retrieval and merges the results, getting exact-match precision and semantic recall together. A simple, robust way to merge rankings is **reciprocal rank fusion (RRF)**: each document's score is $\sum_{\text{lists}}\frac{1}{k+\text{rank}}$ (with $k\approx60$).

@fig f29_rrf | Reciprocal rank fusion rewards documents ranked well by either method, and best by both.

## Reranking

Embedding models are **bi-encoders**: query and document are encoded *separately*, so document vectors can be precomputed and searched fast. But the query and document never "see" each other. A **cross-encoder** feeds the query and a candidate document *together* into a transformer, which outputs a relevance score using full attention between them. It's much more accurate and much slower (one forward pass per pair, nothing precomputed).

@fig f29_bi_cross | Bi-encoders embed separately and compare; cross-encoders read query and document together.

So systems use two stages: a fast first stage retrieves the top 50–100 candidates (BM25, dense, or hybrid), then a **reranker** (cross-encoder, e.g. Cohere Rerank, bge-reranker, ms-marco MiniLM cross-encoders) reorders them and the best few are kept. Adding a reranker is often the single cheapest big improvement to an existing search system.

@fig f29_rerank_pipeline | Retrieve broadly and cheaply, then rerank precisely.

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
pairs = [(query, chunks[i]) for i in ids[0]]
order = np.argsort(-reranker.predict(pairs))
best = [pairs[i][1] for i in order[:3]]
```

## Evaluating retrieval

You need a **test set** of queries with known relevant documents (human-labelled, or generated synthetically with an LLM and checked). Metrics:

- **Precision@k:** fraction of the top k results that are relevant.
- **Recall@k:** fraction of all relevant documents found in the top k.
- **Mean Reciprocal Rank (MRR):** average of $1/\text{rank}$ of the first relevant result; rewards putting a good answer first.
- **Average Precision (AP):** for one query, average the precision at each position where a relevant document appears. **Mean Average Precision (MAP)** averages AP over queries. It rewards ranking *all* relevant documents high.
- **nDCG (normalised discounted cumulative gain):** handles graded relevance (very relevant > somewhat relevant) and discounts gains logarithmically by rank, normalised by the ideal ranking.

@fig f29_metrics | Retrieval metrics computed for one query's results.

## Retrieval-Augmented Generation (RAG)

**RAG** (Lewis et al., 2020) combines a retriever with a generator: retrieve relevant chunks for the user's question, put them in the prompt, and ask the LLM to answer **using only that context**, ideally citing its sources. This is **grounded generation**.

@fig f29_rag | A RAG pipeline.

Benefits: answers can use private, up-to-date or domain-specific knowledge without retraining; hallucinations drop; answers can cite sources the user can check; and updating knowledge means updating the index, not the model. It's the most common architecture for enterprise chatbots, document Q&A and support assistants.

```python
context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(best))
prompt = f"""Answer the question using ONLY the sources below. Cite sources like [1].
If the answer is not in the sources, say you don't know.

Sources:
{context}

Question: {query}
Answer:"""
answer = llm.invoke(prompt)
```

The book shows RAG both with an LLM API that supports grounded generation natively (passing documents alongside the message and getting citations back) and fully locally: a quantised Phi-3 model via llama.cpp, a local embedding model, a FAISS vector store and a LangChain `RetrievalQA` chain.

```python
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
db = FAISS.from_texts(chunks, HuggingFaceEmbeddings(model_name="thenlper/gte-small"))
rag = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff",
                                  retriever=db.as_retriever(search_kwargs={"k": 3}),
                                  chain_type_kwargs={"prompt": rag_prompt})
rag.invoke("Income generated")
```

### Advanced RAG techniques

Naive RAG fails in predictable ways: vague or conversational queries retrieve poorly, comparative questions need several searches, and some questions require reasoning across documents. Improvements:

@fig f29_advanced | Advanced RAG patterns.

- **Query rewriting:** have an LLM turn a chatty or context-dependent message ("what about the sequel?") into a standalone search query.
- **Multi-query RAG:** generate several queries (e.g. one per entity or time period in a comparison) and retrieve for each.
- **Multi-hop RAG:** retrieve, read, then issue follow-up searches based on what was learned ("Who founded the company that makes X? Where did that person study?").
- **Query routing:** send questions to the right source (HR wiki vs CRM vs SQL database).
- **Agentic RAG:** let an agent (Chapter 28) decide when to search, which tool to use, and when it has enough information.
- **HyDE (hypothetical document embeddings):** have the LLM write a hypothetical answer and search with *its* embedding, which looks more like the target passages than a short question does.
- **Better indexing:** parent–child chunks (retrieve small chunks, give the LLM their larger parent section), metadata filters, summaries per document, knowledge graphs (GraphRAG).

### Evaluating RAG

A RAG system can fail at retrieval or at generation, so evaluate both. Useful dimensions (popularised by frameworks such as **Ragas**):

- **Context relevance / precision:** are the retrieved chunks relevant to the question?
- **Faithfulness (groundedness):** is every claim in the answer supported by the retrieved context?
- **Answer relevance:** does the answer actually address the question?
- **Fluency, citation accuracy** and, where reference answers exist, **correctness**.

@fig f29_rag_eval | The RAG evaluation triangle.

Human evaluation is the gold standard; **LLM-as-a-judge** (asking a strong model to grade answers against a rubric) scales it, though judges have biases (preferring longer answers, their own style) and should be spot-checked against humans.

!!! pitfall "RAG doesn't fix everything"
    Garbage in, garbage out: if the right chunk isn't retrieved, or the documents are outdated or contradictory, the LLM will confidently answer from what it has. Most RAG quality problems are **retrieval** problems; measure retrieval first.

!!! fun "The open-book exam"
    Without RAG: "Who won the 2031 cricket world cup?" LLM: "India, by 12 runs, with a spectacular century from…" (it's 2026 and it's making things up). With RAG and no relevant documents: "I couldn't find that in the provided sources." Less exciting. Much better.

!!! summary
    - **Dense retrieval:** chunk → embed → index (exact or **ANN**: HNSW, IVF-PQ; vector databases) → embed query → nearest neighbours. Matches meaning; may miss exact terms; always returns something.
    - **BM25** keyword search (saturating TF, IDF, length normalisation); **hybrid search** merges both, e.g. with **reciprocal rank fusion**.
    - **Bi-encoders** are fast (precomputed vectors); **cross-encoder rerankers** are accurate; use retrieve-then-rerank.
    - Evaluate retrieval with **precision@k, recall@k, MRR, MAP, nDCG**.
    - **RAG** puts retrieved chunks into the prompt for grounded, cited answers; works with APIs or local models.
    - Advanced RAG: **query rewriting, multi-query, multi-hop, routing, agentic RAG, HyDE**, better chunking/indexing. Evaluate **context relevance, faithfulness, answer relevance**; LLM-as-judge with care.

!!! check
    1. Why chunk documents before embedding them? <span class="ans">Answer: embedding models have length limits, and one vector can't capture all of a long document's content precisely.</span>
    2. A user searches for an exact part number and dense retrieval fails. What would you add? <span class="ans">Answer: keyword search (BM25) in a hybrid setup.</span>
    3. Why not use a cross-encoder for the first retrieval stage? <span class="ans">Answer: it needs a forward pass per (query, document) pair, far too slow over millions of documents.</span>
    4. Results for a query: relevant at ranks 2 and 4 (2 relevant docs total). Compute MRR and AP. <span class="ans">Answer: RR = 1/2; AP = (1/2 + 2/4)/2 = 0.5.</span>
    5. What does "faithfulness" measure in RAG evaluation? <span class="ans">Answer: whether the answer's claims are supported by the retrieved context.</span>

!!! interview
    - *"Design a chatbot over our company's internal documents."* Ingestion and chunking, embedding model choice, vector DB with metadata, hybrid retrieval + reranker, prompt with citations, access control, evaluation set, monitoring.
    - *"Bi-encoder vs cross-encoder?"* Separate vs joint encoding; speed vs accuracy; two-stage pipelines.
    - *"How do you reduce hallucinations?"* RAG with grounding instructions, citations, retrieval quality, "I don't know" handling, verification steps, lower temperature.

!!! source
    Based on Alammar & Grootendorst Chapter 8 (overview of semantic search and RAG, dense retrieval with an example, chunking long texts, nearest-neighbour search vs vector databases, fine-tuning embedding models for retrieval, reranking with cross-encoders, retrieval evaluation metrics including MAP, grounded generation with an LLM API, RAG with local models, advanced RAG techniques and RAG evaluation); and Chapter 2 (embeddings).
