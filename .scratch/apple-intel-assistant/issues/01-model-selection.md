Type: research
Status: resolved
Blocked by: (none)

## Override (2026-10-15)

**Per user instruction, the app's default chat model is now Ornith 1.0 9B Q4_K_M with its output tensor requantized to Q5_K** (`app/models/ornith-1.0-9b-Q4_K_M-outq5_K.gguf`, built by `app/scripts/fetch-models.sh`), replacing Bonsai 8B as the MVP model. Reasons recorded in `engine/RESULTS.md`: the app's previous model file (`Ternary-Bonsai-8B-Q2_0_g64.gguf`) does not load in any available llama.cpp build, and this model measures about 31 tok/s decode, 55 tok/s prompt (512-token batches) and fits 8K context in 6.3 GiB of VRAM. Bonsai 8B remains a documented alternative.

**Correction (2026-10-16): the load-failure premise above is now known to be too broad.** Prism ships
two ternary packs that are not interchangeable. `Q2_0` (g128, 17 B/64-block, one f16 scale per 128) is
readable only by the PrismML fork. `Q2_g64` (g64, 18 B/64-block, `QK2_0 = 64`) is exactly upstream
llama.cpp's `block_q2_0` — it *fails on the Prism builds*, which is what
`app/models/Ternary-Bonsai-8B-Q2_0_g64.gguf` was, but it should load on an **upstream** build. Proven
with the sibling `Ternary-Bonsai-27B-Q2_g64.gguf`, which now runs upstream Vulkan at 118.3 pp512 /
18.32 tg128 (`engine/RESULTS.md`, `engine/linux/README.md`). The Ornith switch still stands on its own
merits, but "does not load in any available llama.cpp build" was a Prism-fork artifact, not a property
of the file.

## Resolution

**Per user input (2026-08-26), Bonsai 8B (Prism ML) is the preferred MVP model.** It is newer (2026) than the 2024 8B candidates and lighter / far higher intelligence density: at `Q4_K_M` ~4.7 GiB it fits 8 GB VRAM with large context headroom, the 1-bit `Q1_0` is ~1.16 GiB, and it supports up to 65,536 context tokens (sources: `prism-ml/Bonsai-8B-gguf`, `docs.prismml.com/models/bonsai-8b`).

Alternatives kept as fallbacks: **Llama 3.1 8B Instruct Q4_K_M** (measured ~20 tok/s on this machine) and **Qwen2.5-7B Instruct Q4_K_M** (GQA → more RAG/context headroom); **Qwen2.5-14B Q4_K_M** (9 GiB) only as a quality-up (PCIe-bound partial offload).

Full detail + sources: [research/model-selection.md](../research/model-selection.md).

## Question

Which instruction-tuned GGUF chat model(s) fit a conversational assistant on the Radeon Pro 5600M (8 GB dGPU VRAM) with 16 GB system RAM, running llama.cpp over Vulkan/MoltenVK? Building on `MBP2019_5600M_OPTIMIZATION.md` (Q4_K_M sweet spot, F16 KV, context window vs VRAM, decode-bound, thermal throttling). Recommend 2–3 candidate models with concrete size / context-budget / expected-quality trade-offs, citing primary sources (model cards, llama.cpp quant + context docs, vendor benchmarks).
