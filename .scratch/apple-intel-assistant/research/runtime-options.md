# Runtime options — 02-runtime-options

**Ticket:** How should an app drive llama.cpp inference programmatically on macOS Intel + Vulkan (Apple‑Intelligence‑like assistant: streaming chat now, tool use later)?
**Hardware anchor:** 2019 16" MacBook Pro, Radeon Pro 5600M (8 GB HBM2, discrete, non‑UMA), 16 GB RAM. Per `MBP2019_5600M_OPTIMIZATION.md`, the *only* correct fast GPU path is **Vulkan/MoltenVK** (`GGML_VULKAN=ON GGML_METAL=OFF`); native Metal is corrupt/slow on this discrete AMD, ROCm is unavailable on macOS.
**Scope:** primary sources only (llama.cpp server README, llama.cpp function‑calling doc, llama‑cpp‑python README, Ollama README + GPU doc + macOS issues, libllama C API). Every claim is cited to the source that owns it.

---

## TL;DR recommendation

**Use `llama-server` (llama.cpp server mode) as the runtime**, reusing the exact Vulkan build and tuned flags from `MBP2019_5600M_OPTIMIZATION.md`. The app shell (Swift or Rust) is a thin HTTP client against the OpenAI‑compatible `/v1/chat/completions` SSE stream.

- It shares the *same* Vulkan/MoltenVK backend and flag set the harness already proved correct on the 5600M.
- Streaming (SSE), memory control under 8 GB VRAM, and tool calling are all built in — no Python, no embedded C.
- **Fallback / stricter‑integration option:** raw libllama C API (`llama.h`) if the app must run inference strictly in‑process (no external process).
- **Rejected for this hardware:** Ollama (no usable GPU on Intel Mac — CPU‑only or broken Metal; macOS Vulkan not in official builds) and llama‑cpp‑python (Vulkan must be source‑built on macOS, and embedding a Python runtime in a native app is heavy).

---

## Comparison table

| Dimension | `llama-server` (server mode) | Raw libllama C API (`llama.h`) | llama‑cpp‑python | Ollama |
|---|---|---|---|---|
| **Integration from Swift/Rust/native shell** | HTTP client (URLSession / reqwest) to localhost; app stays native | Link libllama; Swift via C module‑map, Rust via bindgen to `llama.h` | Requires Python runtime embedded in the app (ctypes) | HTTP client, but irrelevant — no GPU here |
| **Vulkan/MoltenVK on 5600M** | ✅ Same backend as harness: build `GGML_VULKAN=ON`; pass `-ngl 99 --device Vulkan0 -sm none -mg 0` | ✅ Link the same `GGML_VULKAN` libllama; device via `GGML_VK_VISIBLE_DEVICES`/env | ⚠️ Build from source: `CMAKE_ARGS="-DGGML_VULKAN=on" pip install` — **no prebuilt Vulkan wheel for macOS** (wheels only Linux/Windows) | ❌ Official macOS build = CPU‑only (arm64→Metal; others→CPU). macOS Vulkan "currently focused on Linux and Windows"; `OLLAMA_VULKAN=1` did **not** detect AMD 5500M/5300M |
| **Streaming support** | ✅ SSE on `/completion` and `/v1/chat/completions` (`stream:true`); `sse_ping_interval` keeps idle stream alive | ✅ Manual: emit a token each `llama_decode` iteration (you own the loop) | ✅ `create_completion(..., stream=True)` generator; server component also streams | ✅ API supports `stream` — but CPU‑only here |
| **Memory control under 8 GB VRAM** | ✅ Full flag set: `-ngl 99`, `-c 2048`, `-ctk/-ctv f16`, `--no-host -ot token_embd.weight=Vulkan0`, `--n-cpu-moe`, and **`--fit`** auto‑fits args to device memory with a margin | ✅ Full control via `llama_context_params` (n_ctx, KV types), model offload, and the same env flags | ✅ `n_gpu_layers`, `n_ctx`, `rpc`, `n_batch` exposed via `Llama(...)` | ❌ No GPU to control; RAM‑bound |
| **Upgrade path to tool use** | ✅ Built‑in: `--jinja` enables function calling; native + generic handlers; `tools`/`tool_calls` on `/v1/chat/completions`; `parallel_tool_calls`; plus `--mcp-servers-config` (MCP) and `--tools` built‑ins | ⚠️ Must parse tool calls yourself; `common/chat.h` (C++) provides the tool‑aware parsing the server uses | ✅ `chatml-function-calling` / `functionary` chat formats; `tools=` in `create_chat_completion` | ✅ API supports tools — but CPU‑only |
| **Maturity / effort** | Low effort; battle‑tested server, continuous batching, slots | High effort; you reimplement streaming, batching, tool parsing | Medium; Python glue + source build | N/A here |

---

## Option detail + sources

### 1. `llama-server` (llama.cpp server mode) — RECOMMENDED
Source: `https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md` (llama.cpp HTTP server) and `https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md`.

- **What it is:** "Fast, lightweight, pure C/C++ HTTP server … LLM REST APIs and a web UI." OpenAI‑compatible chat/completions **and** Anthropic Messages‑compatible routes, embeddings, reranking, continuous batching, parallel decoding. It is the same llama.cpp binary family as the harness — same backend, same flags.
- **Vulkan/MoltenVK compatibility:** All backend flags are server params: `-ngl/--gpu-layers`, `--device`, `-sm/--split-mode none`, `-mg/--main-gpu 0`, `-ctk/-ctv` KV cache types, `--n-cpu-moe`, `--no-host`, and `-ot/--override-tensor`. So the harness profile (`BACKEND=vulkan`, `VULKAN_DEVICE=Vulkan0`, `-ngl 99 -sm none -mg 0`, FA off) ports directly. Set the MoltenVK ICD env (`VK_ICD_FILENAMES`) and `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` only if/when enabling Flash Attention.
- **Streaming:** `/completion` and `/v1/chat/completions` accept `stream: true` and return **Server‑Sent Events** ("Responses are sent using the Server‑sent events standard"); SSE ping interval (`--sse-ping-interval`, default 30 s; per‑request `sse_ping_interval`) keeps the connection observable during long prompt processing. `return_progress` adds prompt‑processing progress in stream mode.
- **Memory control under 8 GB:** `--fit [on|off]` "adjust unset arguments to fit in device memory" with `--fit-target MiB` margin (default 1024 MiB) and `--fit-ctx` floor — directly useful on the 8 GB 5600M. Plus explicit `-ngl 99`, `-c 2048`, `-ctk/-ctv f16/f16`, `--no-host -ot token_embd.weight=Vulkan0`, `--n-cpu-moe N` for partial MoE offload (matches `MBP2019_5600M_OPTIMIZATION.md` P1/P5/P7).
- **Tool use upgrade:** `docs/function-calling.md` — function calling "supported for all models" via native handlers (Llama 3.1/3.2/3.3, Qwen 2.5, Hermes 2/3, Mistral Nemo, Command R7B, DeepSeek R1, Functionary v3.x) and a **Generic** handler when the template isn't recognized. Enabled on the server with `--jinja`; the client sends `tools` to `/v1/chat/completions` and receives `tool_calls` (`finish_reason:"tool"`). `parallel_tool_calls:true` enables multiple/parallel calls. The server also offers built‑in `--tools` (file read/write/exec) and `--mcp-servers-config` for MCP servers (stdio transport).
- **Trade‑offs:** A separate process to manage (the app must launch `llama-server` with the correct Vulkan env/flags and supervise it). This is standard and far cheaper than embedding a runtime. The server's Anthropic/OpenAI compatibility means the app can later swap to a cloud model with minimal change.

### 2. Raw libllama C API (`llama.h`) — FALLBACK for strict in‑process
Sources: libllama public API `https://github.com/ggml-org/llama.cpp/issues/9289` (lib llama API) and the C‑API surface in `include/llama.h` (`llama_model_load_from_file`, `llama_init_from_model`, `llama_decode`, `llama_sampler_sample`, `llama_batch`, `llama_chat_apply_template`).
- **Integration:** Link libllama directly — Swift via a C module map, Rust via bindgen to `llama.h`. Fully in‑process, no network, no extra runtime.
- **Vulkan:** Link the `GGML_VULKAN=ON` build; select the AMD device with `GGML_VK_VISIBLE_DEVICES` and the same offload flags at load time.
- **Streaming:** You own the decode loop — call `llama_decode` once per token and emit the piece; trivially streamed to the UI.
- **Memory control:** Full, via `llama_context_params` (n_ctx, KV cache types), model offload params, and the same env flags as the server.
- **Tool use:** Not provided by the raw C API — you must parse tool calls yourself. The server's parsing lives in `common/chat.h` (C++); reusing it means pulling in the C++ common layer, not just `llama.h`. Higher effort than option 1.
- **Trade‑offs:** Maximum control and the smallest dependency surface, but you reimplement streaming orchestration, KV/batching, slot management, and tool‑call parsing. Choose only if the app architecture forbids an external server process.

### 3. llama‑cpp‑python — only if Python is already in the stack
Source: `https://github.com/abetlen/llama-cpp-python` (README).
- **Vulkan on macOS:** "To install with Vulkan support, set `GGML_VULKAN=on`" then `pip install`. Prebuilt Vulkan wheels exist only for **Linux or Windows** — on macOS you **must build from source**. Feasible but adds a toolchain requirement.
- **Streaming:** `Llama.create_completion(..., stream=True)` returns a generator; the `llama-cpp-python` server (FastAPI) is OpenAI‑compatible with streaming.
- **Tool use:** via `chatml-function-calling` / `functionary` chat formats; `tools=[...]` in `create_chat_completion`. JSON/JSON‑schema mode built in.
- **Trade‑offs:** Pulling a Python interpreter + pip‑built native extension into a Swift/Rust native app is heavy and complicates packaging/signing on macOS. Reasonable only if the app already embeds Python (e.g., for RAG/ML tooling).

### 4. Ollama — REJECTED for this hardware
Sources: Ollama README `https://github.com/ollama/ollama/blob/main/README.md`; Ollama GPU doc `https://docs.ollama.com/gpu`; development doc `https://github.com/ollama/ollama/blob/main/docs/development.md`; issue `https://github.com/ollama/ollama/issues/13127`; issue `https://github.com/ollama/ollama/issues/13591`; PR `https://github.com/ollama/ollama/pull/15000`.
- **GPU on this machine:** Ollama's own development doc states the macOS build path is "On macOS arm64, this builds Metal inference. On all other platforms this builds CPU‑only inference." So on an Intel Mac, the official binary is **CPU‑only**. The GPU doc says Vulkan support is "currently focused on Linux and Windows"; in issue #13127 a maintainer confirmed `OLLAMA_VULKAN=1` did **not** detect an AMD 5500M on Intel macOS (whereas llama.cpp Vulkan/MoltenVK worked). Issue #13591 shows an AMD Radeon Pro 5300M falling back to 100% CPU on macOS 15. PR #15000 ("add MoltenVK support for Intel macs") is a community fork not in official releases and requires building from source.
- **Why it fails the requirement:** The whole point of `MBP2019_5600M_OPTIMIZATION.md` is that the *only* fast path is Vulkan/MoltenVK; Ollama gives no usable GPU on this Intel Mac (CPU‑only, or broken Metal on discrete AMD). Even though Ollama has streaming and tool‑calling APIs, they would run on CPU at a fraction of the harness's measured 20.45 gen tok/s.
- **Trade‑offs:** Only reconsider if Apple ships/merges official macOS MoltenVK support (PR #15000) **and** you accept building Ollama from source.

---

## Decision input for the runtime‑choice ticket

- **Non‑negotiable:** runtime must use the Vulkan/MoltenVK backend (`GGML_VULKAN`, `Vulkan0`) — eliminates Ollama and (for a native shell) makes llama‑cpp‑python unattractive.
- **Streaming now:** both `llama-server` (SSE) and raw libllama (decode loop) satisfy this; `llama-server` needs less app code.
- **Tool use later:** `llama-server` already has it (`--jinja` + OpenAI `tools`/`tool_calls` + MCP); raw libllama requires custom parsing.
- **8 GB VRAM budget:** both `llama-server` and libllama expose the full flag/env set validated in `MBP2019_5600M_OPTIMIZATION.md`; `--fit` is a bonus safety net on the server.
- **Recommended path:** ship `llama-server` with a launcher that sets the MoltenVK ICD + Vulkan device + the harness's tuned flags (`-ngl 99 -sm none -mg 0 -t 8 -tb 8 -b 128 -ub 128 -fa 0 -c 2048 --mmap`), and a Swift/Rust HTTP client consuming the SSE stream. Keep raw libllama as the documented fallback if an in‑process design is later required.

---

## Primary sources cited

- llama.cpp server README (REST/SSE/streaming, GPU params, tool/MCP): `https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md`
- llama.cpp function‑calling doc (native/generic tool handlers, `--jinja`, OpenAI tools): `https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md`
- libllama public C API: `https://github.com/ggml-org/llama.cpp/issues/9289` (and `include/llama.h`: `llama_model_load_from_file`, `llama_init_from_model`, `llama_decode`, `llama_sampler_sample`, `llama_batch`, `llama_chat_apply_template`)
- llama‑cpp‑python README (Vulkan build, streaming, tool calling): `https://github.com/abetlen/llama-cpp-python`
- Ollama README: `https://github.com/ollama/ollama/blob/main/README.md`
- Ollama GPU support doc (Metal/Vulkan scope): `https://docs.ollama.com/gpu`
- Ollama development doc (macOS build = Metal on arm64, CPU‑only elsewhere): `https://github.com/ollama/ollama/blob/main/docs/development.md`
- Ollama issue #13127 (macOS AMD Vulkan not detected): `https://github.com/ollama/ollama/issues/13127`
- Ollama issue #13591 (AMD 5300M → CPU only on macOS): `https://github.com/ollama/ollama/issues/13591`
- Ollama PR #15000 (community MoltenVK for Intel Macs, not in official releases): `https://github.com/ollama/ollama/pull/15000`
- Hardware/backend context (this repo): `MBP2019_5600M_OPTIMIZATION.md`, `CONTEXT.md`
