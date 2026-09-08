Type: task
Status: resolved
Blocked by: 03, 04, 07
Claimed by: opencode (2026-08-26)

## Resolution

Scaffold created at `/Users/sterlenjohnson/Projects/apple-intel-assistant` (sibling to this repo, per the "separate project" note). Structure:

- `src-tauri/` — Tauri v2 Rust app: `main.rs` (entry + state), `config.rs` (model/ctx/embedder), `runtime.rs` (llama-server sidecar spawn + health), `context.rs` (token budget + sliding-window assemble), `rag.rs` (sqlite-vec store + embeddings), `commands.rs` (Tauri IPC: start/chat/ingest/query/stop).
- `src/` — minimal WebView chat UI (`index.html`, `main.js`).
- `scripts/fetch-models.sh` — downloads Bonsai 8B Q4_K_M + nomic-embed-text v1.5.
- `README.md` — decisions recap, prerequisites, build/run, acceptance checklist.

It consumes this repo's inference foundation by reusing the proven Vulkan/MoltenVK env and the same `llama-server` binary path; the 5600M tuning lives in `MBP2019_5600M_OPTIMIZATION.md` and the `run_benchmark.sh` harness in this repo.

## Question

Scaffold the new project: language/toolchain (e.g. Swift + Tauri/Rust, or Python), repo layout, build tooling, and how it consumes this repo's llama.cpp + Vulkan harness as its inference foundation. A mechanical setup task that unblocks building the MVP — nothing to decide here beyond executing the structure the prior tickets fixed.
