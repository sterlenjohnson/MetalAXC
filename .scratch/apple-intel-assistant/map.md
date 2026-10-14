# Apple-Intel Assistant — Wayfinder Map

Label: `wayfinder:map`

## Destination

A local, on-device "Apple Intelligence"-style **conversational assistant** for Intel Macs (2019 16" / Radeon Pro 5600M, 16 GB RAM), shipped as its own app with a UI. Built on top of this repo's proven llama.cpp + Vulkan/MoltenVK fast path. The map is done when we have a **locked architecture and a defined first buildable slice (MVP)** — every decision made, nothing left to decide before someone builds it.

## Notes

- **Inference foundation**: this repo's `run_benchmark.sh` harness + `MBP2019_5600M_OPTIMIZATION.md`. Vulkan/MoltenVK is the only correct fast GPU path on the discrete AMD; 8 GB dGPU VRAM + 16 GB RAM; PCIe and thermal constraints dominate.
- **Start conversational** (chat, summarise, rewrite, answer over local docs). Agentic / system-aware features are later growth, **not** in the first slice.
- **New project**: this repo stays the lean benchmark/inference foundation; the product is a separate project that builds on it.
- Consult `CONTEXT.md` (backend, model, smoke test, redaction, and the Assistant glossary added for this effort).
- Model research for the 5600M (dense/low-bit shortlist, VRAM budget, speculative-decoding lever): [engine/MODEL_RESEARCH_5600M.md](../../engine/MODEL_RESEARCH_5600M.md). Does **not** reopen ticket 01 — the MVP model stays Bonsai 8B; the 27B-class dense candidates there are post-MVP quality upgrades.
- Skills every session should consult: `grilling`, `domain-modeling`, `research`, `prototype`.

## Decisions so far

<!-- index: one line per closed ticket, gist + link. -->

- [Model selection](issues/01-model-selection.md): **Bonsai 8B (Prism ML) preferred** — newer (2026) + lighter than 2024 8B candidates; Q4_K_M ~4.7 GiB (1-bit Q1_0 ~1.16 GiB), up to 65K context. Fallbacks: Llama 3.1 8B / Qwen2.5-7B Q4_K_M; 14B as quality-up. Detail in [research/model-selection.md](../research/model-selection.md).
- [Runtime options](issues/02-runtime-options.md): `llama-server` (llama.cpp server mode) recommended — streaming, 8 GB control, tool-use path; Ollama rejected (CPU-only on Intel Mac). Detail in [research/runtime-options.md](../research/runtime-options.md).
- [Local-docs context / RAG](issues/05-context-rag.md): `nomic-embed-text-v1.5` (CPU) + `sqlite-vec` store + 512-token chunks, k=4–5; fits 16 GB. Detail in [research/context-rag.md](../research/context-rag.md).
- [Runtime choice](issues/03-runtime-choice.md): **llama-server confirmed** — only option pairing Vulkan/MoltenVK 5600M path with SSE streaming + tool-use path.
- [App shell](issues/04-app-shell.md): **Tauri (Rust + system WebView) chosen** — lightweight footprint, Rust sidecar manages llama-server. Electron rejected.
- [Context strategy](issues/06-context-strategy.md): **VRAM-envelope invariant** — full offload (`-ngl 99`) + bounded `-c 8192` (Bonsai 8B Q4_K_M + Q8_0 KV ≈5.6 GiB of 8 GiB, ≥2 GiB headroom); never spill to RAM. Client token cap + sliding-window summarise; RAG k=4–5×512-tok fits.
- [First slice (MVP)](issues/07-first-slice.md): Tauri app — streaming chat over a llama-server sidecar (Bonsai 8B Q4_K_M, 06 flags) + local-docs RAG; agentic/system-aware/multi-model/LoRA explicitly out. 6 acceptance criteria defined.
- [Project scaffold](issues/08-project-scaffold.md): created at `/Users/sterlenjohnson/Projects/apple-intel-assistant` (sibling to this repo) — Tauri v2 Rust app + WebView UI + `scripts/fetch-models.sh`; consumes this repo's llama.cpp + Vulkan harness as the inference foundation.

## Frontier (open, ready)

<!-- all decision tickets resolved: the map is complete -->

- **Map complete.** All eight tickets resolved (01–08). Architecture + first buildable slice (MVP) are locked; the only remaining work is building the scaffold into the working MVP and the post-MVP fog (agentic tool-use, system-aware features, multi-model routing, fine-tuning, privacy posture).

## Not yet specified

<!-- fog toward the destination: in scope, not yet sharp enough to ticket -->

- **Agentic tool use / automation** — post-MVP growth once the conversational core is proven.
- **System-aware features** — menubar live context, Clipboard, Shortcuts/Automator actions.
- **Multi-model routing** — small fast model for triage + large for depth.
- **Fine-tuning / LoRA** on the 5600M.
- **Privacy / telemetry posture** for a local assistant.

## Out of scope

<!-- work ruled beyond the destination; closed tickets land here, never graduate -->

- Training a model from scratch.
- Cloud / remote inference (the point is local, on-device).
- Apple Silicon path (different GPU/Unified-Memory topology; separate effort).
- Windows / Linux clients.
