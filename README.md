# Intel-Mac-llama (monorepo)

On-device assistant for an Intel Mac (2019 16" / Radeon Pro 5600M, 8 GB VRAM)
using llama.cpp over **Vulkan/MoltenVK** (Metal is broken on the discrete AMD
GPU). The **`engine/` is the primary, cross-OS work**; `app/` is a macOS-only
Swift menubar client.

- **`engine/`** — the llama.cpp build, backend research, and benchmark/smoke tests.
  This is the part that proves the model server works **with no GUI at all**. Run its
  tests to confirm the engine before touching the app.
- **`engine/linux/`** — Fedora (T2) benchmark kit: setup, model fetch, perplexity
  gate, bench, and power-cap sweep. Mirrors the macOS protocol in
  `engine/RESULTS.md` so numbers are comparable.
- **`app/`** — macOS-only native Swift/AppKit menubar assistant (tray menu, global
  hotkeys ⌥Space/⌘⇧Space/⌥⇧C via Carbon (no Accessibility needed), macOS Services,
  clipboard-based Summarize / Rewrite / Complete), backed by a thin Rust engine
  that spawns `llama-server`. Not used on Fedora.

## Layout

```
Intel-Mac-llama/                 (this repo)
├── engine/                      # llama.cpp build + testing (the "engine")
│   ├── README.md                # backend research, build flags, benchmark results
│   ├── RESULTS.md               # dated measurements (latest: long-context, Oct 15)
│   ├── run_benchmark.sh         # backend benchmark + smoke test -> engine/results/
│   ├── test_completion.sh       # standalone completion smoke test
│   ├── ctx_sweep.sh             # prefill/TTFT/decode-at-depth vs context -> ctx_sweep/
│   ├── fit_finder.sh            # largest healthy VRAM-resident context -> fit_finder/
│   ├── depth_check.sh           # one long prompt at depth -> depth_check/
│   ├── linux/                   # Fedora T2 kit (setup, ppl gate, bench, power sweep)
│   ├── ORNITH_VULKAN_FIX.patch  # required correctness fix
│   └── results/                 # logs (gitignored)
├── app/                         # the native Swift assistant (macOS only)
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

`engine/results/` holds the redacted logs. Dated findings live in
[`engine/RESULTS.md`](engine/RESULTS.md); Fedora steps in
[`engine/linux/README.md`](engine/linux/README.md).

## Engine: long context (Oct 15, LFM2.5-8B-A1B Q5_K_M)

Working mode is `-fa off -ub 128` (flash attention is unusable on this stack:
~13 tok/s decode at depth, and quantized cache needs FA). Patched attention
kernels are worth +27% decode at 25K depth vs unpatched.

| Cache setting | 16K | 32K | 64K | 128K |
|---|---|---|---|---|
| `-fa off -ub 128` | ~91 tok/s, 6.5 GiB | ~92 tok/s, 6.9 GiB | ~91 tok/s, 7.8 GiB | collapse (spill) |
| `-fa on` f16 / q8_0 / q4_0 | ~64-66 tok/s | ~65 tok/s | ~65 tok/s | ~65 tok/s, fits but slow |

Comfortable: 32K (~7.0 GiB, ~65 tok/s at depth, ~3.7 min to first token).
Limit: 64K (7.89 of 7.98 GiB, ~57 tok/s, ~9.1 min to first token). Prefill from
an empty context dominates; cached follow-ups avoid it. Full method and depth
rows: `engine/RESULTS.md` ("Long context without spilling").

## Engine: Fedora (engine/linux)

```bash
cd engine/linux
./setup_fedora.sh          # deps, upstream llama.cpp (Vulkan), kernel/Mesa/amdgpu report
./fetch_models_linux.sh    # ~24 GB into ~/models + wikitext
./ppl_check.sh             # correctness gate: perplexity must match macOS within 1.5%
./bench_linux.sh           # prefill + decode per model, with watts/temps/clocks
./power_cap_sweep.sh       # decode vs amdgpu power cap (sudo; restores cap on exit)
```

macOS baseline for comparison (`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2`):
OLMoE-1B-7B Q4_K_M 244/121, LFM2.5-8B-A1B Q5_K_M 183/97, LFM2.5-24B-A2B IQ2_XXS
165/~37, Ornith 9B Q4_K_M 55/~30 (prefill/decode tok/s). Upstream llama.cpp on
Linux lacks the macOS MoltenVK patches (int-dot default, MoE tile selection);
judge 24B prefill against 60, not 165. See `engine/linux/README.md` for caveats.

## App: run (macOS only)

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
LFM2.5-8B-A1B Q5_K_M with `-fa off -ub 128`: 32K comfortable (~7.0 GiB),
64K at the limit (7.89 of 7.98 GiB). The old `-ub 512` default collapses at
32K. See `engine/RESULTS.md` for the full memory budget.

## Branches

- `main` — engine work (this file). Fedora starts here.
- `claude/strata-qwen-35b-3a-48ad1a` — tracks `main`.
- `claude/llama-cpp-intel-mac-optimize-d12e94` — separate 5600M-focused branch
  (`autotune.sh`, `prism-vulkan-local.patch`).
- `engine/moltenvk-argument-buffers` — separate macOS app + MoltenVK work.
