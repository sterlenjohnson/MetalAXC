# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An on-device "Apple Intelligence"-style assistant for a specific machine: a 2019 16"
Intel MacBook Pro with a Radeon Pro 5600M (8 GB VRAM, 16 GB system RAM). It drives
`llama-server` (llama.cpp) over **Vulkan/MoltenVK**, not Metal — Metal is broken on
this discrete AMD GPU (see "Metal correctness bug" below). The repo is deliberately
split into two independently-verifiable halves:

- **`engine/`** — llama.cpp build notes, backend research, and a bash benchmark/smoke-test
  harness. Proves the model server works correctly with no GUI at all. Always verify
  changes here before touching `app/`.
- **`app/`** — a native Swift/AppKit menubar assistant (`app/swift/`) backed by a thin
  Rust engine (`app/rust-core/`) that spawns `llama-server` as a sidecar. Exposes global
  hotkeys, macOS Services, and a chat UI — no WebView. An earlier Tauri (Rust + WebView)
  prototype was removed in favor of this native track for tighter macOS integration.

Read [`CONTEXT.md`](CONTEXT.md) before making architectural changes — it's the domain
glossary (backend, VRAM envelope, smoke test, etc.) and skills like
`/improve-codebase-architecture` expect you to use those exact terms rather than
inventing synonyms.

## Commands

### Engine (bash harness, `engine/`)

```bash
cd engine

# Unit tests for the harness itself (zero-dependency, stub binaries on PATH)
bash test_config.sh       # load_config env-contract tests
bash test_backend.sh      # backend registry / metal-skip / vulkan-presence gate
bash test_logging.sh
bash test_completion.sh
bash test_power.sh        # power governor seam: thermal gate, bounded calls, profile hold

# Actual benchmark/smoke test against a real model (requires a Vulkan llama.cpp build)
./run_benchmark.sh "$MODEL"                              # CPU only (safe default)
BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"    # recommended GPU path
BACKEND=all RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"       # CPU + Vulkan (Metal skipped)
BACKEND=metal ALLOW_METAL=1 METAL_SAFE=1 RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"  # experimental Metal, workaround on

# Standalone completion smoke test against a running server
./test_completion.sh <model.gguf>
```

There is no test framework — each `test_*.sh` sources `run_benchmark.sh` for its function
definitions (without invoking `main`), stubs `llama-bench`/`llama-cli` on `PATH` (and, for
`test_power.sh`, a `PowerGovernor` that fakes temperatures, hangs, and stale builds), and
asserts behavior with a local `assert()` helper. When changing `run_benchmark.sh`, run all
five `test_*.sh` scripts.

The engine expects the llama.cpp binary at
`/Users/sterlenjohnson/Projects/llama.cpp/build/bin/llama-server` (see build flags in
[`engine/README.md`](engine/README.md), including the required
[`ORNITH_VULKAN_FIX.patch`](engine/ORNITH_VULKAN_FIX.patch)).

### App (native Swift + Rust engine, `app/`)

```bash
cd app
./scripts/fetch-models.sh      # downloads Ornith 1.5 9B Q4_K_M, requantizes its output tensor to Q5_K, + nomic-embed-text v1.5
cd swift
./scripts/create-dev-cert.sh   # one-time, run by the user: stable local codesign
                                # identity so Accessibility grants survive rebuilds
./package.sh                   # builds Swift + rust-core, produces dist/*.app
open "../dist/Apple Intel Assistant.app"
```

For iteration without repackaging: `cd app/swift && swift build` (Swift UI) and
`cd app/rust-core && cargo build --release` (engine — spawns `llama-server` and proxies
chat as SSE on `:7878`). Standard Rust tooling applies for checks: `cargo check`,
`cargo clippy`, `cargo test` from `app/rust-core/`.

The `llama-server` binary and model paths are hardcoded in `app/rust-core/src/main.rs`
(`LLAMA_BIN`, `MODEL`) rather than read from env vars. `LLAMA_BIN` points at
`~/llama.cpp/build-intdot-vulkan/bin/llama-server` (the `bonsai2-vulkan-5600m` branch, which carries the
MoltenVK/RDNA1 patches recorded in `engine/RESULTS.md`).

## Architecture

### Engine: `run_benchmark.sh`

Single bash file organized into `load_config` (resolves and validates the entire env
contract in one place — this is the single writer of config, see `engine/test_config.sh`),
a `backend` registry (`cpu` / `vulkan` / `metal` / `all`, each resolving to
`{device, ngl, flags, env}` from just a name — callers never touch the resolved fields
directly), `run_bench`, and `main`. Key invariants encoded here and in `CONTEXT.md`:

- **VRAM envelope**: full GPU offload (`-ngl 99`, `--device Vulkan0`), never spill to
  system RAM — RAM spill throttles the PCIe-bound GPU. 8K context ≈ 7.9 GB.
- **Metal correctness bug**: the discrete 5600M produces silently corrupt output under
  default Metal (see [llama.cpp #19601](https://github.com/ggml-org/llama.cpp/issues/19601)).
  `METAL_SAFE=1` applies `GGML_METAL_CONCURRENCY_DISABLE=1` + flash-attention-off as a
  workaround; `METAL_SAFE=0` intentionally reproduces the broken path. Vulkan is the
  default/preferred backend precisely because of this bug — always run the smoke test
  (`RUN_SMOKE=1`) before trusting Metal output, and prefer Vulkan for anything real.
- **Redaction**: saved/displayed output strips `$HOME`/username so logs in
  `engine/results/` (gitignored) stay portable and shareable.
- **Thermal awareness**: `BACKEND=all` pauses (`COOLDOWN_SECONDS`) between backends
  because sustained laptop thermals measurably skew results. Where the **power governor**
  (the separate PowerGovernor/`ChargeGuard` app) is installed, that pause is followed by a
  **thermal gate** — waiting until the CPU is actually at or below `COOLDOWN_TEMP_C` — and
  snapshots record fans/temps/watts. All of it is read-only unless `POWER_PROFILE` is set,
  and every call to PowerGovernor is time-bounded: a build older than its control surface
  launches the menu-bar app instead of rejecting an unknown verb. See `CONTEXT.md` and
  `engine/README.md` "Thermal control with PowerGovernor".

### App: native Swift + Rust-engine architecture

`app/swift/Sources/Assistant/`:
- `PowerGovernor.swift` — the assistant's half of the **power governor** integration: reads
  fans/temps for the status menu (on menu open, not on a timer) and, when "Keep Cool While
  Engine Runs" is on, holds the `cool` profile for as long as the model is loaded and hands
  the previous one back in `stopEngine`. Same two rules as the harness: read-only unless the
  user opts in, and every call time-bounded.
- `main.swift` / `AppDelegate.swift` — entry point, status-bar menu, engine process
  lifecycle, macOS Services (Summarize/Rewrite/Complete/Ask via `NSServices` in
  `Info.plist`), and the "Start at Login" toggle (`SMAppService`).
- `HotkeyManager.swift` — global hotkeys via Carbon's `RegisterEventHotKey`, deliberately
  **not** `NSEvent` global monitors — the Carbon path never requires Accessibility
  permission, so `⌥Space`/`⌘⇧Space`/`⌥⇧C` work on every launch without a grant that
  ad-hoc rebuilds would otherwise invalidate.
- `PaletteController.swift` — floating single-shot "Quick Ask" panel.
- `ChatController.swift` — full chat window; keeps conversation history client-side and
  resends it every turn (see below).
- `EngineClient.swift` — talks to the Rust engine over `http://127.0.0.1:7878`; also
  does native web search (local SearXNG → public instance → DuckDuckGo HTML) and
  Open-Meteo weather lookups, injecting results into the prompt before streaming.

`app/rust-core/src/main.rs` (binary `assistant-core`) is a small `axum` server that
spawns **one** `llama-server` sidecar (`:8080`, GPU/Vulkan) and exposes `/start`,
`/stop`, `/ready`, and `/chat` (SSE proxy to `llama-server`'s `/v1/chat/completions`).
`/chat` accepts a `history` array from the Swift client and forwards the full turn
sequence with `cache_prompt: true`, so `llama-server` reuses the shared-prefix KV cache
across turns instead of reprocessing the whole conversation every request — this is
also the only thing giving the assistant real conversational memory, so don't drop
`history` when touching this path.

The app is a menubar/tray app — `LSUIElement` hides the dock icon; the status-bar menu
(sparkles icon) toggles the palette/chat and shows engine/login-item state.

Model weights (`app/models/`), build artifacts (`app/rust-core/target`, `app/swift/.build`,
`app/dist`, `.app` bundles), and `docs.sqlite` are all gitignored — never expect them to
be present in a fresh clone; `fetch-models.sh` and `app/swift/package.sh` regenerate them.

There is no local-docs RAG in this app yet (it existed in the removed Tauri prototype's
`rag.rs`/`commands.rs` — `nomic-embed-text-v1.5` + `sqlite-vec`, 512-token chunks,
k=4–5 — and would need porting if that feature comes back).

## Project conventions (from `AGENTS.md`)

- **Issue tracker**: local markdown under `.scratch/<feature-slug>/`, one file per ticket
  in `.scratch/<feature-slug>/issues/<NN>-<slug>.md` (never one combined file). Triage
  state is a `Status:` line near the top; see [`docs/agents/issue-tracker.md`](docs/agents/issue-tracker.md)
  and [`docs/agents/triage-labels.md`](docs/agents/triage-labels.md) for the label vocabulary
  (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`).
- **Domain docs**: single `CONTEXT.md` at the repo root plus `docs/adr/` for architecture
  decisions — see [`docs/agents/domain.md`](docs/agents/domain.md). If your change
  contradicts an existing ADR, surface that explicitly rather than silently overriding it.
- `.scratch/apple-intel-assistant/map.md` is the wayfinder map for the assistant effort
  (research tickets, decisions-so-far) referenced from `CONTEXT.md`'s assistant glossary.
