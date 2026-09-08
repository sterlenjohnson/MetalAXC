Type: research
Status: resolved
Blocked by: (none)

## Resolution

**Per user input (2026-08-26), Bonsai 8B (Prism ML) is the preferred MVP model.** It is newer (2026) than the 2024 8B candidates and lighter / far higher intelligence density: at `Q4_K_M` ~4.7 GiB it fits 8 GB VRAM with large context headroom, the 1-bit `Q1_0` is ~1.16 GiB, and it supports up to 65,536 context tokens (sources: `prism-ml/Bonsai-8B-gguf`, `docs.prismml.com/models/bonsai-8b`).

Alternatives kept as fallbacks: **Llama 3.1 8B Instruct Q4_K_M** (measured ~20 tok/s on this machine) and **Qwen2.5-7B Instruct Q4_K_M** (GQA → more RAG/context headroom); **Qwen2.5-14B Q4_K_M** (9 GiB) only as a quality-up (PCIe-bound partial offload).

Full detail + sources: [research/model-selection.md](../research/model-selection.md).

## Question

Which instruction-tuned GGUF chat model(s) fit a conversational assistant on the Radeon Pro 5600M (8 GB dGPU VRAM) with 16 GB system RAM, running llama.cpp over Vulkan/MoltenVK? Building on `MBP2019_5600M_OPTIMIZATION.md` (Q4_K_M sweet spot, F16 KV, context window vs VRAM, decode-bound, thermal throttling). Recommend 2–3 candidate models with concrete size / context-budget / expected-quality trade-offs, citing primary sources (model cards, llama.cpp quant + context docs, vendor benchmarks).
