# Intel-Mac-llama

Local AI on a 2019 16-inch Intel MacBook Pro (Radeon Pro 5600M, 8 GB of VRAM, 16 GB of RAM).

- **[`sengine/`](sengine/README.md): MetalAXC**, an inference engine written from scratch in
  C and Metal. On all 17 models compared it is faster here than llama.cpp. **Start here.**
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
├── sengine/                     # MetalAXC, the C and Metal engine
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
#       ~/Projects/llama.cpp/build/bin/llama-server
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

macOS baseline (`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2`) against the measured
Fedora/RADV run, same flags (prefill / decode tok/s):

| Model | Linux / RADV | macOS / MoltenVK |
|---|---:|---:|
| OLMoE-1B-7B Q4_K_M | **1715 / 171** | 244 / ~121 |
| LFM2.5-8B-A1B Q5_K_M | **1124 / 127** | 183 / 97 |
| LFM2.5-24B-A2B IQ2_XXS | **609 / 100.6** | 165 / ~37 |
| Ornith 1.0 9B Q4_K_M | **386 / 37** | 55 / ~30 |

Linux is **3.7-7x on prefill** and **1.2-2.7x on decode** at these flags. The 24B first read 411 / 38.5;
cooled with the fans fixed it reads 609 / 100.6 (the first pass probably spilled while the desktop held
~1.4 GB of VRAM). The 30x prefill of the ternary 27B, and the new RDNA1 decode kernels, are in
[`engine/linux/README.md`](engine/linux/README.md).

> **Required first step:** `export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. Without it RADV resolves
> the backend's preferred memory type to GTT (system RAM), streams every weight over PCIe, and decode
> collapses (OLMoE 171 -> 8 tok/s). The kit's scripts set it for you.

![Linux/RADV vs macOS/MoltenVK, same flags](engine/linux/linux-vs-macos-speed.svg)

Long context was limited by two things: **decode collapsing as depth grows** (the "context speed crash"
— the same non-FA attention defect the macOS branch fixed) and the **desktop holding ~1.4 GB of the 8 GB
VRAM** (the panel is wired to the dGPU; there is no usable mux switch). The desktop's share is now down
to **91 MiB** after a GPU-mode switch and further releases, so those fit limits are being re-measured.
The crash is **now fixed on
Linux too**: the dispatch-order half of the macOS fix is ported as
[`engine/linux/patches/p021-heads-first.patch`](engine/linux/patches/p021-heads-first.patch), taking
OLMoE decode at 16k from **17.8 to 54.2 tok/s (3.0x)** with byte-identical output and identical
perplexity. Both are quantified, with depth curves, the fix, and the iGPU / expert-placement results,
in [`engine/linux/README.md`](engine/linux/README.md).

Two more findings that invert the macOS results, both in the same write-up:

- **Flash attention works on RADV, and wins at depth** — the opposite of macOS, where FA was "unusable".
  Crossover at ~2k; at 8192 `-fa 1 -ctk q8_0 -ctv q8_0` is **+27%** over the patched non-FA path.
- **MTP/NextN speculative decode pays when the model is VRAM-resident: +28% decode** (77.9 vs 61.0),
  where macOS saw a 9× loss on the 35B. The draft pass costs ~21% of prefill, so it is a decode win,
  not a TTFT one. **A separate draft model inverts nothing**: with the only tokenizer-compatible draft
  on this machine (Qwen3.5-4B), the 35B loses **21–41%** in interleaved A/B at a 73% acceptance
  rate, and a verify pass measures **~3.5× a plain single-token pass regardless of how many
  positions it verifies** — which is why break-even is never reached. macOS's verdict holds;
  only its *mechanism* is now measured instead of inferred.

## Why this matters: macOS is ending, and Linux is the faster path

**macOS 26 "Tahoe" (Sept 2025) is the final major release for Intel Macs.** The 16-inch MacBook Pro
(2019) is on that list; macOS 27 (2026) is Apple-silicon-only. After Tahoe the machine gets security
patches and then nothing — and the macOS stack it *does* have (Metal-on-AMD, MoltenVK) is already the
slow path and has stopped moving.

So this is not "macOS vs Linux" as a preference. It is: does the hardware keep working — and keep being
*supported* — after the last OS, or does it become e-waste? On this exact machine the answer is that
Linux is not a fallback, it is **faster**:

- **Prefill 3.7–31× faster** (OLMoE 244 → 1715 tok/s; Ornith 9B 55 → 386; the 24B 165 → 609; the ternary 27B 4.0 → 124).
- **Decode 1.2–2.7× faster** (OLMoE ~121 → 171; the 24B ~37 → 100.6; the ternary 27B 10.6 → 28.8 and
  Bonsai 8B 39 → 106 with the new RDNA1 Q2_0 / Q1_0 decode kernels).
- **Thermals were a Linux-side own goal, now fixed**: the distro's `t2fanrd` reads the GPU temperature
  from the wrong card, so the fans followed the CPU alone and the Radeon soaked at 95–98 °C. A
  GPU-aware replacement takes the 27B from 18.3 to ~21 tok/s (+15%) and lifts 16k OLMoE decode from ~60 to 84–94; the rest of the 27B's gain is the new Q2_0 kernel.
- **The long-context decode crash fixed** (16k: 17.8 → 54.2 tok/s) — ported in this repo.
- **MTP draft heads actually pay** (+28% decode) when the model is VRAM-resident, where macOS lost 9×.
- **The drivers keep moving**: Mesa/RADV and the kernel are actively developed for this GPU, so the
  stack improves instead of freezing.

The hardware is fine. The OS is the part going out of support.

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
`~/Projects/llama.cpp/build/bin/llama-server`.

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
