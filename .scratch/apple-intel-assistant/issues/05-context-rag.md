Type: research
Status: resolved
Blocked by: 01

## Resolution

Local RAG that fits 16 GB: **`nomic-embed-text-v1.5` Q4_K_M (81 MiB, CPU via llama.cpp `--embeddings --pooling mean`)** for embeddings, **`sqlite-vec`** (on-disk store, not RAM-resident) for 768-dim vectors, recursive **512-token chunks** at ~12% overlap, retrieve **k=4–5** with exact cosine KNN, feed to the 4–8B Q4_K_M generator at ctx 4096. Defer reranking/Contextual Retrieval. Full detail + sources: [research/context-rag.md](../research/context-rag.md).

## Question

How to do local retrieval-augmented generation (RAG) over the user's documents within the 16 GB RAM / 8 GB VRAM budget, for the assistant's "answer over local docs" capability? Research: embedding models that run locally on CPU or the 5600M (size, quality, speed), vector stores that fit the memory budget, chunking/context-window strategy, and how retrieval results are fed to the chosen chat model without blowing the context limit. Cite primary sources (embedding model cards, llama.cpp embedding mode, vector-store docs). Build on the model budget from `01-model-selection`.
