# CONTEXT

Domain glossary for the Intel-Mac llama.cpp benchmark harness. Terms here name the seams that architecture work should deepen; skills (e.g. `/improve-codebase-architecture`) use these names rather than function names.

## Glossary

- **backend**: a compute target the harness drives llama.cpp against. Identity is `{device, ngl, flags, env}` and is resolved from a name; callers pass only the name, never the resolved fields. Variants:
  - **cpu** — device `none`, `ngl 0`.
  - **vulkan** — device from `VULKAN_DEVICE` (default `Vulkan0`), `ngl 99`; requires a Vulkan ICD (`VK_ICD_FILENAMES`), auto-detected from Homebrew MoltenVK. Also disables MoltenVK's Metal **argument buffers** (`MVK_ARG_BUFFERS`, default `0`) — see below.
  - **metal** — device from `METAL_DEVICE` (default `MTL0`), `ngl 99`; gated by `ALLOW_METAL` and subject to the discrete-AMD concurrency workaround (`GGML_METAL_CONCURRENCY_DISABLE` when `METAL_SAFE=1`).
  - **all** — iterates `cpu`, then `vulkan` (only if a Vulkan device is present), then `metal`; applies a cooldown between backends.
- **model**: the GGUF under test; discovered from `LLAMA_MODEL`, the first CLI arg, or `~/Library/Caches/llama.cpp/*.gguf`.
- **smoke test**: a short deterministic completion that asserts sentence-like text appears after the prompt, catching backend correctness regressions (notably the discrete-AMD Metal path).
- **thermal snapshot**: a point-in-time capture of CPU/GPU/IO thermal levels, battery, and throttling, taken before and after a run.
- **argument buffers**: MoltenVK's default-on (since 1.2.11) way of binding Metal resources. On this discrete AMD GPU it is a measured regression in llama.cpp's batch-GEMM prompt path, so the vulkan backend disables it (`MVK_ARG_BUFFERS=0`, exported as `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0`): +63-80% prompt processing across three models, generation unchanged-to-better, and byte-identical deterministic output — a binding-path change, not a numerics change. Its one cost is a single slower sample per process, which does not recur, so a long-lived `llama-server` absorbs it at warm-up. The win comes from the batch GEMM, so it shrinks at `-ub 32` (the ternary microbatch peak) where the gain becomes decode-side instead.
- **redaction**: the rule that strips `$HOME`/username from any saved or displayed output so logs stay portable and private.

## Assistant glossary (Apple-Intel assistant effort)

Vocabulary for the local "Apple Intelligence"-style conversational assistant targeted at Intel Macs (2019 16" / Radeon Pro 5600M, 16 GB RAM). See `.scratch/apple-intel-assistant/map.md`.

- **assistant**: the on-device conversational product built on this repo's llama.cpp + Vulkan fast path. Starts conversational (chat, summarise, rewrite, answer over local docs); agentic/system-aware behaviour is later growth.
- **inference foundation**: this repo's `run_benchmark.sh` harness plus `MBP2019_5600M_OPTIMIZATION.md` — the proven, benchmarked way to run llama.cpp on the 5600M.
- **runtime**: **llama-server** (llama.cpp server mode), confirmed over Ollama/LM Studio/llama-cpp-python/MLC LLM — the only option pairing the Vulkan/MoltenVK 5600M path with SSE streaming + a tool-use path. See `issues/03-runtime-choice.md`.
- **app shell**: **native Swift + AppKit**, chosen over Tauri (tried and removed) and Electron for the lightest footprint and direct macOS API access (global hotkeys, Services, login items); a thin Rust sidecar (`app/rust-core/`) still spawns and manages the llama-server process. See `issues/04-app-shell.md` for the original Tauri-vs-Electron-vs-SwiftUI decision record (superseded on the shell choice, not the sidecar pattern).
- **VRAM envelope**: the hard invariant that model weights + KV cache + activations must stay inside the 5600M's 8 GB VRAM with ≥1.5 GB headroom and never spill to system RAM (which would throttle the PCIe-bound GPU and slow the whole machine). Achieved via full GPU offload (`-ngl 99`) and a bounded context (`-c 8192` for Bonsai 8B Q4_K_M + Q8_0 KV). See `issues/06-context-strategy.md`.
- **local-docs context** (RAG): retrieval over the user's documents within the 16 GB RAM / 8 GB VRAM budget, feeding the chat model without exceeding its context limit; `nomic-embed-text-v1.5` (CPU) + `sqlite-vec` store + 512-token chunks, k=4–5. See `issues/05-context-rag.md`.
- **first slice (MVP)**: the smallest buildable assistant that is genuinely "Apple Intelligence"-like on the 5600M; the destination of the wayfinder map.

