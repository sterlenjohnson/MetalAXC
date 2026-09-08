Type: grilling
Status: resolved
Blocked by: 03, 04, 06
Claimed by: opencode (2026-08-26)

## Resolution

**MVP = a Tauri (Rust + WebView) local assistant app on the 5600M**, comprising:

- **Streaming chat UI** (SSE) talking to a `llama-server` sidecar (confirmed in `03`) serving **Bonsai 8B Q4_K_M** (chosen in `01`), launched with the VRAM-envelope flags from `06` (`-ngl 99 -c 8192 -ctk q8_0 -cva q8_0`, Vulkan/MoltenVK), managed by the Rust sidecar.
- **Local-docs Q&A** via RAG (`05`): `nomic-embed-text-v1.5` (CPU) embeddings + `sqlite-vec` store + 512-token chunks, k=4–5, injected into the prompt within the context budget.
- **Context compliance** via `06`: client token cap + sliding-window summarise; the model never exceeds the VRAM envelope.
- **Config** for model / context / embedder paths.

Explicitly **out** of the first slice (the fog): agentic tool-use/automation; system-aware features (menubar live context, Clipboard, Shortcuts); multi-model routing; fine-tuning/LoRA; telemetry/privacy posture beyond local-only.

**Acceptance criteria:**
1. App builds and launches on the 2019 16" / 5600M / 16 GB target.
2. Sidecar starts `llama-server` with the correct Vulkan/MoltenVK env; the model loads fully into VRAM (no spill) within ≤6.5 GiB.
3. A user message returns a streamed response.
4. Local-doc Q&A answers are grounded in ingested documents.
5. Long chats stay within the context budget (summarise engages) and VRAM never exceeds the envelope (verified via harness logging).
6. Everything is local/on-device; no network calls except model download at setup.

## Question

Define the **first buildable slice (MVP)** for the assistant: the smallest thing that is genuinely an "Apple Intelligence"-like local conversational assistant on the 5600M. Specify the MVP's scope (chat UI + one model + local inference + basic local-doc Q&A?), what is explicitly *out* of the first slice, and the acceptance criteria. This is the destination of the map — when its decisions are locked, the way is clear.
