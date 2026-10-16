  # Apple Intel Assistant (monorepo)

On-device "Apple Intelligence"-style assistant for an Intel Mac (2019 16" / Radeon
Pro 5600M, 8 GB VRAM) using llama.cpp over **Vulkan/MoltenVK** (Metal is broken on
the discrete AMD GPU).

This repository is split into two parts so each can be verified on its own:

- **`engine/`** — the llama.cpp build, backend research, and benchmark/smoke tests.
  This is the part that proves the model server works **with no GUI at all**. Run its
  tests to confirm the engine before touching the app.
- **`app/`** — a native Swift/AppKit menubar assistant (tray menu, global hotkeys
  ⌥Space/⌘⇧Space/⌥⇧C via Carbon (no Accessibility needed), macOS Services, clipboard-based
  Summarize / Rewrite / Complete), backed by a thin Rust engine that spawns `llama-server`.

## Layout

```
Intel-Mac-llama/                 (this repo)
├── engine/                      # llama.cpp build + testing (the "engine")
│   ├── README.md                # backend research, build flags, benchmark results
│   ├── run_benchmark.sh         # backend benchmark + smoke test -> engine/results/
│   ├── test_completion.sh       # standalone completion smoke test
│   ├── ORNITH_VULKAN_FIX.patch  # required correctness fix
│   └── results/                 # logs (gitignored)
├── app/                         # the native Swift assistant
│   ├── swift/                   # AppKit UI (status bar, palette, chat, hotkeys, Services)
│   ├── rust-core/                # thin Rust engine: spawns llama-server, proxies chat SSE
│   ├── models/                  # GGUF weights (gitignored, ~2.2 GB)
│   └── README.md
├── AGENTS.md, CONTEXT.md        # project memory / domain docs
└── docs/
```

## Engine: build & test (no GUI needed)

The engine is verified independently of the app — this is the "is it even doing
anything?" check.

```bash
cd engine
# 1) Build llama.cpp with Vulkan, Metal OFF. See engine/README.md for the full
#    cmake invocation and the ORNITH_VULKAN_FIX patch. The binary is expected at:
#       /Users/sterlenjohnson/Projects/llama.cpp/build/bin/llama-server
# 2) Smoke-test a completion against the server:
./test_completion.sh <model.gguf>
# 3) Full backend benchmark:
BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh <model.gguf>
```

`engine/results/` holds the redacted logs.

## App: run

```bash
cd app
./scripts/fetch-models.sh
cd swift
./scripts/create-dev-cert.sh   # one-time, run yourself (stable codesign identity)
./package.sh                   # builds Swift + rust-core -> ../dist/*.app
open "../dist/Apple Intel Assistant.app"
```

The app auto-starts the engine at launch (which spawns `llama-server`), registers
`⌥Space`/`⌘⇧Space` (Quick Ask) and `⌥⇧C` (Quick Ask from clipboard) as true global
hotkeys that don't require Accessibility permission, and wires up macOS Services
(Summarize / Rewrite / Complete / Ask) from the system Services menu. See
[`app/README.md`](app/README.md) for the full layout.

The `llama-server` binary path is currently hardcoded in `app/rust-core/src/main.rs`;
update it there if your engine build lives somewhere other than
`/Users/sterlenjohnson/Projects/llama.cpp/build/bin/llama-server`.

## VRAM invariant

Full GPU offload (`-ngl 99`, `--device Vulkan0`), never spill to RAM.
8K context ≈ 7.9 GB (fits); 16K/32K risk RAM spill. See `engine/README.md`
for the full memory budget.
