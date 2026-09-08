# Ticket 05 — Local RAG over the user's documents (16 GB RAM / 8 GB VRAM)

Primary-source research for the "answer over local docs" capability on the 2019 16" MacBook Pro
(Radeon Pro 5600M, 8 GB VRAM, 16 GB RAM, Vulkan/MoltenVK llama.cpp path). The generator is assumed
to be a ~4–8B Q4_K_M chat model per ticket 01; this ticket covers the retrieval half (embed + store +
chunk + feed). Every claim is traced to the source that owns it.

---

## 1. Memory envelope (from CONTEXT.md / MBP2019_5600M_OPTIMIZATION.md)

- The 5600M has **8 GB VRAM, non-UMA**, connected to 16 GB system RAM over a narrow PCIe link. The
  fast path is Vulkan/MoltenVK; the chat model (8B Q4_K_M ≈ 4.58 GiB) fully offloads to VRAM with
  headroom for KV/compute. [MBP2019_5600M_OPTIMIZATION.md §1, §3 P7; README model table]
- Recommended generator context is **2048 → 4096**; KV at 2048 ≈ 256 MiB F16, so 4096 ≈ 512 MiB.
  A 4096 context keeps the 8B model ~5.1 GiB resident, inside 8 GB. [MBP2019_5600M_OPTIMIZATION.md §3 P5]
- Embedding model and vector store **must not** evict the generator from VRAM or push the box into swap.
  Strategy: run the embedding model on **CPU** (it is tiny — 81–328 MiB) and keep the chat model on the
  dGPU; keep the vector index on **disk-backed SQLite**, not RAM-resident HNSW.

---

## 2. Embedding model — run locally via llama.cpp embedding mode

### 2.1 llama.cpp embedding mode (the runtime we already have)

- llama.cpp exposes embeddings three ways: the `llama-embedding` CLI, and server endpoints
  `/embeddings` (native) and `/v1/embeddings` (OpenAI-compatible). Enable with `--embeddings`
  (server) or `-e` (CLI). [llama.cpp server README:
  https://github.com/ggml-org/llama.cpp/blob/master/examples/server/README.md ;
  embedding README: https://github.com/ggml-org/llama.cpp/blob/master/examples/embedding/README.md ;
  embeddings API: https://ggml-org-llama-cpp.mintlify.app/api/rest/embeddings]
- Pooling is selected with `--pooling {none,mean,cls,last,rank}`; Nomic needs `mean` (or the model
  default). [llama.cpp embeddings docs, "Setting Up Embedding Models" → `llama-server -hf nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0 --pooling mean`]
- The server enforces **`n_batch == n_ubatch`** for embeddings (coherent single-batch vectors) and
  returns HTTP 400 if input exceeds ctx. [instagit walkthrough of server.cpp:
  https://instagit.com/ggml-org/llama.cpp/how-to-serve-embedding-models-and-use-the-embedding-endpoint/]
- Works on CPU (`-ngl 0`) or GPU (`-ngl 99`); embedding models are small enough that **CPU is fine and
  keeps VRAM free for the generator.** [llama.cpp embedding tutorial uses `-ngl 99` for GPU and
  `-ngl 0` for CPU: https://software.land/working-with-llama-cpp-embeddings/]

### 2.2 Candidate embedding models (size / quality / speed)

**Primary recommendation: `nomic-embed-text-v1.5` (GGUF, Q4_K_M or Q8_0).**

- 768 dimensions; MTEB 62.28 (768-dim). Apache-2.0, open weights. [Nomic docs table:
  https://docs.nomic.ai/atlas/embeddings-and-retrieval/text-embedding ;
  v1.5 GGUF README: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/blob/main/README.md]
- GGUF sizes: **Q4_K_M = 81 MiB**, Q8_0 = 140 MiB, F16 = 262 MiB (Q8 MSE vs reference 5.79e-06,
  essentially lossless). [v1.5 GGUF README quant table]
- Trained/validated at **8192 ctx**, but llama.cpp **defaults to 2048** and Dynamic NTK RoPE scaling
  (needed for full 8192) is **not available in llama.cpp** — so plan chunks ≤ 2048 tokens. 512-token
  chunks sit well inside that. [v1.5 GGUF README: "llama.cpp will default to 2048 tokens… Dynamic
  NTK-Aware RoPE scaling… is not currently available in llama.cpp"]
- 137M params → trivial CPU inference; negligible RAM. [nomic technical report: 137M param encoder,
  arXiv:2402.01613; Nomic Embed v1.5 model card]

**Multilingual alternative: `nomic-embed-text-v2-moe` (GGUF).**

- SoTA multilingual MoE: ~100 languages, BEIR 52.86 / MIRACL 65.80, 768-dim Matryoshka (can drop to
  256-dim), total 475M / **active 305M**. [v2-moe GGUF README:
  https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe-GGUF]
- GGUF sizes: **Q4_K_M = 328 MiB**, Q8_0 = 488 MiB. [v2-moe GGUF README quant table]
- **Hard limit: max input 512 tokens** — so chunks MUST be ≤ 512 tokens (aligns with our chunk plan).
  Uses task prefixes `search_query:` / `search_document:`. [v2-moe GGUF README]
- Heavier (328 MiB vs 81 MiB) and English BEIR (52.86) is below v1.5's MTEB (62.28, not directly
  comparable benchmarks) — pick v2 only if you need non-English docs.

**Other llama.cpp-compatible encoders** (BGE, MiniLM, Gemma Embeddings) also work via the same
`--embeddings` path; Nomic is preferred here because it is English-strong, Apache-2.0, and ships
ready-made GGUFs. [llama.cpp embeddings docs: "BERT variants (BGE, MiniLM), Nomic Embed, Gemma"]

---

## 3. Vector store — must fit 16 GB RAM

### 3.1 Option A (RECOMMENDED): `sqlite-vec`

- Pure-C SQLite extension, **no dependencies, runs anywhere** (incl. macOS, WASM, Raspberry Pi).
  Stores float/int8/binary vectors in a `vec0` virtual table. [repo: https://github.com/asg017/sqlite-vec ;
  intro blog: https://alexgarcia.xyz/blog/2024/building-new-vector-search-sqlite/index.html]
- **Memory-control advantage:** vectors are stored in fixed-size "chunks" on disk and read chunk-by-chunk
  during KNN; "you don't need to store everything in RAM," and you can `PRAGMA mmap_size` for speed.
  Brute-force exact KNN (no RAM-hungry ANN graph). [sqlite-vec blog: "sqlite-vec has more control over
  memory usage… read chunk-by-chunk… don't need to store everything in RAM"]
- KNN query requires a `LIMIT k`; supports L2 / cosine / hamming over float32/int8/bit. [API ref:
  https://alexgarcia.xyz/sqlite-vec/api-reference.html]
- Python: `pip install sqlite-vec`, load via `sqlite_vec.load(db)`; **macOS caveat** — the system
  Python's SQLite blocks extensions, so use Homebrew Python (`brew install python`). [sqlite-vec Python
  guide: https://github.com/asg017/sqlite-vec/blob/main/site/using/python.md]

**Why it fits the budget:** at 768-dim float32, one vector = 768×4 = 3072 B ≈ 3 KB.
- 10k chunks ≈ 30 MB · 100k ≈ 300 MB · 1M ≈ 3 GB. All comfortably inside 16 GB, and sqlite-vec
  doesn't even require them RAM-resident. It avoids both Chroma's and FAISS's "whole index in RAM"
  requirement.

### 3.2 Option B: Chroma (PersistentClient)

- Lightweight, embeddable, **persists to disk** (SQLite metadata + HNSW vector files). [Chroma docs:
  https://docs.trychroma.com/ ; deployment overview: https://mintlify.wiki/chroma-core/chroma/deployment/overview]
- **RAM problem for this box:** Chroma's HNSW index **must reside in system RAM** to query; if a
  collection exceeds RAM, "insert and query latency spike rapidly as the OS begins swapping… the system
  quickly becomes unusable." Rule of thumb: `N(millions) = R(GB RAM) × 0.245` for 1024-dim (more for
  768-dim + overhead). [Chroma single-node perf:
  https://docs.trychroma.com/guides/performance/single-node ; cookbook estimator:
  https://cookbook.chromadb.dev/core/resources/]
- For 768-dim vectors on 16 GB RAM, that formula implies a ceiling around ~50M vectors before swap risk
  — far more than a personal doc set needs — but the index is **always RAM-resident**, competing with
  the chat model's CPU-side buffers and the OS. Heavier than sqlite-vec for our scale.

### 3.3 Option C: FAISS (CPU)

- `IndexFlatIP` (exact inner-product / cosine after L2-normalization) stores full vectors: **4·d bytes
  per vector, exhaustive search, whole index in RAM.** [FAISS wiki:
  https://github.com/facebookresearch/faiss/wiki/Faiss-indexes ; `IndexFlatIP` doc:
  https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexFlatIP.html]
- `IndexHNSWFlat` (ANN graph) is faster but **even more RAM** (4·d + ~M·8 bytes/vector) and still
  RAM-resident. FAISS has no native on-disk index for Flat (only IVF supports `OndiskInvertedList`).
  [FAISS "Indexes that do not fit in RAM": https://github.com/facebookresearch/faiss/wiki/Indexes-that-do-not-fit-in-RAM]
- CPU `IndexFlatIP` was measured ~18× slower than a torch `mm`+`topk` on 2M×768 in one report
  (install-dependent). [FAISS issue #2499: https://github.com/facebookresearch/faiss/issues/2499]
- Viable for a few-hundred-k chunks, but adds a native dependency and is RAM-resident; no clear win over
  sqlite-vec for this use case.

**Decision:** use **sqlite-vec** (Option A). It is the only option that does not force the whole index
into RAM, needs no extra service, and is pure-C/SQLite — matching the "fits 16 GB, stays on-disk" goal.
Reserve Chroma/FAISS for if the corpus ever grows to millions of chunks.

---

## 4. Chunking + context-window strategy (feed retrieved chunks without blowing the ctx)

- **Chunk size 512 tokens, overlap 10–15% (~51–64 tokens)** is the converged, benchmark-backed default.
  Four independent benchmarks put recursive 512-token splitting first (69% end-to-end accuracy, beating
  semantic chunking). [flaviocopes.com/rag-chunking-explained (512 + 10–15%, k-fit math);
  folarin.dev/blog/chunking-strategies-for-rag (recursive 512, Feb-2026 50-paper benchmark 69%);
  cesarayala.dev/blog/rag-chunking-strategies-contextual-retrieval (recursive 512, 10–20% overlap);
  markaicode.com/rag-context-window-chunk-strategy (512 default);
  ianas.fr/en/blog/2026/04/15/chunking-optimal-rag (512 won at 69%);
  dev.to/horatius/rag-chunking-strategy-that-beats-smarter-alternatives (recursive 512 = 69%)]
- **Use `RecursiveCharacterTextSplitter`** (paragraph → sentence → word separators) with a **token-accurate**
  length function, not character count (embedding/ctx budgets are in tokens; char counts drift).
  [cesarayala.dev, markaicode.com: `length_function=token_len`]
- **Overlap rule:** 10–20% of chunk size (≈51 tokens at 512). 50% overlap was measured as the *worst*
  precision in a Chroma benchmark (1.4%). Overlap is duplicated text you embed + store twice, so keep it
  small. [ianas.fr (Chroma benchmark: 50% overlap = 1.4% precision, worst); zenn.dev (10–20% guideline)]
- **Fit-to-context math** (from flaviocopes): `retrieval_tokens = k × chunk_size` must satisfy
  `k × chunk_size ≤ ctx − system_prompt − question`. With generator ctx = **4096**, system ~200,
  question ~100: `available ≈ 3796`. At 512-token chunks → **k ≈ 5–6** comfortably fits; even k=7
  (3584) leaves room for the answer. With the stricter 2048 default, k=3 (1536) fits. → **raise generator
  context to 4096 when doing RAG** (still fits 8 GB per §1) and retrieve **k=4–5**.
  [flaviocopes.com/rag-chunking-explained "Does the retrieval fit?"; MBP2019_5600M_OPTIMIZATION.md P5]
- **Embedding-model limit is the other hard cap:** chunks must be ≤ the embedder's max input. Nomic v1.5
  is bounded by llama.cpp's 2048 default (and 512 is far under it); Nomic v2-moe hard-limits at **512
  tokens** — so 512-token chunks are safe for either. [v1.5 & v2-moe GGUF READMEs, §2.2]
- **Optional quality lift (not required):** Anthropic's *Contextual Retrieval* (prepend a 50–100-token
  LLM-generated context blurb to each chunk before embedding; +BM25 and reranking cut retrieval failures
  up to 67%) and rerankers (cross-encoder on CPU over top-20 → top-5). These add an indexing/inferencing
  cost; defer until a recall eval shows a need. [cesarayala.dev/blog/rag-chunking-strategies-contextual-retrieval
  (Contextual Retrieval numbers); markaicode.com (MMR/rerank)]

---

## 5. Recommended concrete stack (fits the budget)

| Layer | Choice | Why it fits 16 GB / 8 GB |
|---|---|---|
| **Embedder** | `nomic-embed-text-v1.5` GGUF **Q4_K_M (81 MiB)** or Q8_0 (140 MiB), run **CPU** (`-ngl 0`) via `llama-embedding`/server `--embeddings --pooling mean` | 137M params, negligible RAM/CPU cost; keeps all 8 GB VRAM for the chat model. [§2] |
| **Store** | **sqlite-vec** `vec0` table, float32[768], on-disk SQLite (optionally `PRAGMA mmap_size`) | Whole index not RAM-resident; ~3 KB/vector; 1M chunks ≈ 3 GB on disk. [§3.1] |
| **Chunking** | Recursive 512 tokens, overlap 51–64 (~12%), token-accurate splitter | Benchmark default; ≤ embedder limit; fits generator ctx. [§4] |
| **Retrieval** | exact cosine KNN (`LIMIT k=4–5`) via sqlite-vec; optional CPU reranker later | Brute force is fast at personal-doc scale; no ANN RAM overhead. [§3.1, §4] |
| **Generator** | 4–8B Q4_K_M on **Vulkan/5600M**, **ctx=4096** (KV ~512 MiB) | Fits 8 GB with headroom; allows k=4–5 chunks of 512. [§1] |

**Memory accounting at runtime:** VRAM ≈ 4.58 GiB (chat weights) + ~0.5 GiB (KV@4096) + compute ≈ 5.1 GiB
(< 8 GB). RAM ≈ OS + chat CPU buffers (mmap) + sqlite-vec (disk-backed, < a few hundred MB working set) +
embedder 81–140 MiB (only while indexing/querying) — comfortably < 16 GB.

**Trade-offs / risks**
- sqlite-vec is **exact brute-force**, not ANN — query latency grows linearly with chunk count. At
  tens-to-hundreds of thousands of chunks this is milliseconds on CPU; if the corpus reaches millions,
  migrate to Chroma/FAISS-HNSW (accepting RAM residency). [§3]
- llama.cpp **cannot** extend Nomic v1.5 to its native 8192 ctx (no Dynamic NTK) — 2048 is the practical
  ceiling, so chunk ≤ 512 is doubly safe. For non-English docs, prefer v2-moe (still ≤512 ctx). [§2.2]
- Running embedder and generator as **separate processes** avoids VRAM contention and lets you offload the
  chat model fully (`-ngl 99`) while the embedder stays CPU. No shared memory needed. [§1, §2.1]
- Skip reranking/Contextual Retrieval initially; add only after measuring retrieval recall on real queries. [§4]

---

## 6. References (primary)

- llama.cpp server README (embedding endpoints, `--embeddings`): https://github.com/ggml-org/llama.cpp/blob/master/examples/server/README.md
- llama.cpp embedding README (`llama-embedding`, pooling, normalize): https://github.com/ggml-org/llama.cpp/blob/master/examples/embedding/README.md
- llama.cpp embeddings API docs (`--pooling mean`, nomic example): https://ggml-org-llama-cpp.mintlify.app/api/rest/embeddings
- llama.cpp embedding server internals (n_batch==n_ubatch, 400 on overflow): https://instagit.com/ggml-org/llama.cpp/how-to-serve-embedding-models-and-use-the-embedding-endpoint/
- Working with llama.cpp embeddings (CPU/GPU `-ngl`): https://software.land/working-with-llama-cpp-embeddings/
- nomic-embed-text-v1.5 GGUF README (sizes, 2048 ctx caveat, MTEB): https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/blob/main/README.md
- nomic-embed-text-v1 GGUF README (quant sizes): https://huggingface.co/nomic-ai/nomic-embed-text-v1-GGUF/blob/main/README.md
- nomic-embed-text-v2-moe GGUF README (multilingual, 512-token limit, sizes): https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe-GGUF
- Nomic embedding docs (dims/MTEB table): https://docs.nomic.ai/atlas/embeddings-and-retrieval/text-embedding
- Nomic Embed technical report (137M params, 8192 ctx, open): https://arxiv.org/abs/2402.01613 (PDF: https://static.nomic.ai/reports/2024_Nomic_Embed_Text_Technical_Report.pdf)
- sqlite-vec repo: https://github.com/asg017/sqlite-vec
- sqlite-vec intro blog (memory/chunked on-disk KNN): https://alexgarcia.xyz/blog/2024/building-new-vector-search-sqlite/index.html
- sqlite-vec API reference: https://alexgarcia.xyz/sqlite-vec/api-reference.html
- sqlite-vec Python guide (macOS extension caveat): https://github.com/asg017/sqlite-vec/blob/main/site/using/python.md
- Chroma single-node performance (HNSW must be in RAM): https://docs.trychroma.com/guides/performance/single-node
- Chroma cookbook resource estimator: https://cookbook.chromadb.dev/core/resources/
- Chroma deployment overview: https://mintlify.wiki/chroma-core/chroma/deployment/overview
- FAISS wiki (IndexFlatIP 4·d bytes, RAM-resident): https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
- FAISS IndexFlatIP doc: https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexFlatIP.html
- FAISS "Indexes that do not fit in RAM": https://github.com/facebookresearch/faiss/wiki/Indexes-that-do-not-fit-in-RAM
- FAISS CPU slowness report (issue #2499): https://github.com/facebookresearch/faiss/issues/2499
- RAG chunking (512 default, overlap, fit-to-context math): https://flaviocopes.com/rag-chunking-explained/
- Recursive 512 benchmark (folarin.dev): https://folarin.dev/blog/chunking-strategies-for-rag
- Contextual Retrieval / recursive 512 (cesarayala.dev): https://cesarayala.dev/blog/rag-chunking-strategies-contextual-retrieval/
- Context-window chunk strategy (markaicode.com): https://markaicode.com/rag-context-window-chunk-strategy/
- Optimal RAG chunking benchmarks (ianas.fr): https://ianas.fr/en/blog/2026/04/15/chunking-optimal-rag/
- Chunking beats semantic (dev.to): https://dev.to/horatius/rag-chunking-strategy-that-beats-smarter-alternatives-2ab9
- Local envelope (this repo): MBP2019_5600M_OPTIMIZATION.md, CONTEXT.md
