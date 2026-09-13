# MBP 2019 (Radeon Pro 5600M, 16 GB RAM) — Full llama.cpp Optimization Guide

Scope: a 2019 16-inch MacBook Pro (`MacBookPro16,4`) with the discrete **AMD Radeon Pro 5600M** (8 GB HBM2) and **16 GB** system RAM, running local GGUF models through **llama.cpp** on the **Vulkan/MoltenVK** backend. This is the realistic GPU path on this machine: the native Metal backend is broken for discrete AMD here, and ROCm is not available on macOS. Every setting below is backed by a primary source (llama.cpp repo/docs/issues, MoltenVK, Apple, AMD) or by this repo's own controlled A/B logs (which are cited as local primary evidence).

Target harness: `run_benchmark.sh` (knobs: `BACKEND`, `VULKAN_DEVICE`, `THREADS`, `THREADS_BATCH`, `BATCH`, `UBATCH`, `FLASH_ATTN`, `CONTEXT`, `REPS`, `COOLDOWN_SECONDS`).

---

## 1. Hardware reality (primary specs)

| Fact | Value | Primary source |
|---|---|---|
| Model / chassis | MacBookPro16,4, 2019 16-inch, 8-core i9-9880H (16 logical threads), 16 GB 2666 MHz DDR4 | Apple tech specs: <https://support.apple.com/en-us/111932>; EveryMac: <https://everymac.com/systems/apple/macbook_pro/specs/macbook-pro-core-i9-2.3-eight-core-16-2019-5600m-16-4-scissor-specs.html> |
| Discrete GPU | AMD Radeon Pro 5600M, **8 GB HBM2**, Navi 12 (RDNA1), 40 CU / 2560 SPs, up to 5.3 TFLOPS FP32 | Apple tech specs (8 GB HBM2); AMD press release: <https://ir.amd.com/news-events/press-releases/detail/954> |
| On-package GPU memory bandwidth | **394 GB/s** (2048-bit HBM2 interface) | AMD press release (above) |
| Link to system RAM | The dGPU is connected to the host over a **PCIe link** (commonly reported as x8 on this 2019 chassis; Apple's published specs confirm the 8 GB HBM2 but do not publish the lane count). The 2019 chassis is PCIe 3.0, so the host↔GPU link is orders of magnitude narrower than the 394 GB/s HBM2 interface. | Apple tech specs (GPU); see §7 for the bottleneck implication |
| VRAM is separate from system RAM | Non-UMA: `has_unified_memory = false` on this dGPU (confirmed by Metal init logs in issue #19431 and Vulkan `uma: 0` in #15846/#13450) | llama.cpp issues #19431, #13446-class logs |

Key consequence: this is a **discrete, non-UMA** GPU with only **8 GB** of its own fast memory and a relatively slow hop to the 16 GB system pool. All tuning below is about keeping the working set on the HBM2 and minimizing PCIe traffic.

---

## 2. Backend decision — use Vulkan/MoltenVK, not Metal, not ROCm

**Why not Metal (native).** On this discrete AMD GPU, the default Metal path produces corrupt output. Issue #19601 ("Metal: correctness fixes for AMD discrete (non-UMA) GPUs") documents two discrete-AMD Metal bugs: (a) `MTLDispatchTypeConcurrent` + barriers do not sync properly on non-UMA GPUs, and (b) `simd_max(half)` returns wrong results with `-INF` on RDNA, breaking the Flash-Attention causal-mask path. This repo's own logs show Metal default = garbage (`A:* the/. -, is/h from-s C c.ant`) and `GGML_METAL_CONCURRENCY_DISABLE=1` only makes it *correct but slow* (~0.98 gen tok/s) — see `RESULTS.md` and `README.md`. Therefore Metal is disabled by default in the harness (`METAL_SAFE=1` gate).

**Why Vulkan/MoltenVK is the realistic GPU path.** The Vulkan backend runs through **MoltenVK**, which Khronos describes as "a layered implementation of Vulkan 1.4 ... built on Apple's Metal framework" that translates SPIR-V to Metal Shading Language — <https://github.com/KhronosGroup/MoltenVK>. It avoids the problematic native Metal compute paths and, on this Mac, produced correct *and* substantially faster output than Metal (Vulkan 20.45 vs Metal 0.98 gen tok/s on the 8B Q4_K_M in `RESULTS.md`).

**Why not ROCm/HIP.** AMD's ROCm requirements target supported Linux/Windows systems and GPUs; the Radeon Pro 5600M is not on the supported list, and a CMake HIP probe here fails (no HIP root). See `BACKEND_RESEARCH.md` and AMD ROCm docs: <https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html>.

Caveat — Vulkan/MoltenVK on RDNA1 has its own correctness history:
- Issue #15846: RDNA1 cards (5700XT/5500XT) produced **gibberish on Vulkan/MoltenVK** starting at b6264, and the reporter notes it "did not appear under Windows 11 ... so it seems MoltenVK specific." The 5600M is the same RDNA1 family (Navi 12).
- This repo's 2026-08-10 recheck with **MoltenVK 1.4.2** "fixes/avoids the AMD subgroup correctness failure" and produced no garbage across models (`OPTIMIZATION_RESEARCH.md`, `RESULTS.md`). Keep MoltenVK current and **always run the smoke test** (`RUN_SMOKE=1`).
- One model (Ornith / Qwen3.5-family Gated Delta Net) still needed a local shader patch (`ORNITH_VULKAN_FIX.patch`) — a MoltenVK/AMD subgroup addressing workaround; keep it paired with correctness smokes.

**Primary takeaway:** build with `GGML_VULKAN=ON GGML_METAL=OFF` (llama.cpp `docs/build.md` → "Vulkan" → "For Mac users"), select `Vulkan0` (the AMD device), and treat every GPU run as needing a correctness smoke.

---

## 3. Prioritized tuning settings

Each item lists the **recommended value**, the **evidence**, and the **trade-off**.

### P0 — Backend + device selection
- **Set:** `BACKEND=vulkan`, `VULKAN_DEVICE=Vulkan0` (default in `run_benchmark.sh`). Explicitly select the AMD GPU and *not* `Vulkan1` (Intel UHD 630, shared memory).
- **Evidence:** llama.cpp `docs/build.md` describes building with `-DGGML_VULKAN=1 -DGGML_METAL=OFF` and selecting devices via `--device`; the Mac Vulkan section notes MoltenVK is the default driver. Repo `RESULTS.md` enumerates `Vulkan0: AMD Radeon Pro 5600M (8176 MiB)` and `Vulkan1: Intel ... (shared)`.
- **Trade-off:** none — this is the only correct, fast GPU path.

### P1 — Layer offload: `-ngl 99 -sm none -mg 0` (+ pure-placement override)
- **Set:** `-ngl 99` (offload all layers that fit), `-sm none` (no split mode — single GPU), `-mg 0` (main GPU index 0). For a strict pure-GPU placement test also pass `--no-host -ot token_embd.weight=Vulkan0`.
- **Evidence:** llama.cpp `docs/build.md` states "`-ngl 99` should offload all of the layers to GPU for most (if not all) models," and `docs/development/token_generation_performance_tips.md` says setting N very large offloads the maximum possible. The repo's `OPTIMIZATION_RESEARCH.md` notes `src/llama-model.cpp` deliberately keeps `token_embd.weight` on the CPU by default ("there is very little benefit to offloading the input layer"), so `-ot token_embd.weight=Vulkan0` is required to get a *true* pure-Vulkan placement (verified by `CPU compute buffer size = 0.00 MiB` in `RESULTS.md`).
- **Trade-off:** `-ngl 99` on an oversized model (e.g. 20B+) will overflow 8 GB VRAM; llama.cpp offloads as many layers as fit and leaves the rest on CPU, which then becomes PCIe-bound (see §7). For MoE/large models use partial offload (`--n-cpu-moe N`, per `RESULTS.md` GPT-OSS matrix) rather than forcing all layers. `--no-host` is a *placement* flag, not a speed flag — omit it when raw speed is the priority and the model fits (`OPTIMIZATION_RESEARCH.md`: omitting `--no-host` was faster in recent A/B).

### P2 — Threads: `THREADS=8`, `THREADS_BATCH=8`
- **Set:** 8 generation threads, 8 batch/prompt threads (the harness defaults).
- **Evidence:** llama.cpp `token_generation_performance_tips.md`: "`-t N` ... is extremely important that this parameter is not too large ... set this parameter to the number of the physical CPU cores." This machine has **8 physical cores** (16 threads). The repo's Vulkan tuning pass (`README.md`, `RESULTS.md`) measured 8 threads as the best generation point (≈30.3 gen tok/s) vs 4 (30.27) and **16 (25.78, slower + hotter)**.
- **Trade-off:** more threads add heat and did not improve generation; 16 threads measurably *reduced* generation speed. Keep both at 8. (`THREADS_BATCH` drives prompt processing; BLAS can help there, but 8 matches the physical core count and the repo's validated profile.)

### P3 — Batch / ubatch: `BATCH=128`, `UBATCH=128` (raise batch only for prompt throughput)
- **Set:** 128 / 128 for interactive single-sequence use.
- **Evidence:** llama.cpp `docs/build.md` BLAS note: BLAS "may lead to some performance improvements in prompt processing using batch sizes higher than 32 (the default is 512)" — i.e. batch affects *prompt* processing, not generation. The repo's Vulkan pass (`README.md`) found batch 128 best for interactive use (28.21 gen tok/s) with 256/512 no better or slower for prompt. However, for **prompt throughput** on bigger models the repo measured gains from larger batches: GPT-OSS 20B (`RESULTS.md`) went 20.77→34.95 pp tok/s as batch/ubatch rose 64→512, with generation essentially flat (~13–14). A microbatch sweep also showed `ub96` briefly fastest (70.80) but not thermally stable.
- **Trade-off:** larger batch improves prompt processing but increases memory and heat; `n_ubatch` must not exceed `n_batch`. Keep **128/128 as the safe default**; raise batch toward 256–512 only for prompt-heavy workloads and after cooldown.

**Ternary/TQ2_0 exception — this does not apply to `app/`'s Bonsai model.** `ggml-vulkan.cpp` dispatches `GGML_OP_MUL_MAT` to a fast per-row kernel (`ggml_vk_mul_mat_vec_q_f16`, backed by `mul_mat_vec_tq2_0.comp`) when a batch has ≤ `mul_mat_vec_max_cols` (8, `ggml-vulkan.cpp:389`) rows, else to the general GEMM path (`ggml_vk_mul_mat_q_f16`, `matmul_tq2_0_f32`/`f16`). For `Ternary-Bonsai-8B-Q2_0_g64.gguf` on the 5600M, a direct `-ub` sweep (2026-09-07, `/completion`, 1104-token synthetic prompt, `cache_prompt: true`, cold) found the GEMM path is *not* uniformly slow above 8 — it falls off a cliff specifically past 32, likely a tile-size alignment effect in the TQ2_0 shader rather than the mat-vec/mat-mat split itself:

| `-ub` | Prompt tok/s |
|---:|---:|
| 4 | 51.7 |
| 8 | 56.4 |
| 16 | 58.6 |
| **32** | **112.7–115.1 (reproduced)** |
| 64 | 16.1 |
| 128 | 13.0 |
| 256 | 10.4 |
| 512 (default) | 7.3–12.6 (run-to-run variance, still the slow regime) |

Net effect at the chosen setting: **~9x** faster cold prompt processing (12.3 → ~115 tok/s; 1104 tokens: 89.4s → 9.6s), generation unaffected (~19–35 tok/s throughout), output correctness unaffected. `app/rust-core/src/main.rs` hardcodes `-b 512 -ub 32` for this reason. **Do not generalize this number** — it's specific to this quant type/shader/GPU combination; a standard-quant model (Q4_K_M etc.) should keep following the 128/128 guidance above, and any other ternary/TQ-family model should get its own sweep before assuming 32 holds.

### P4 — Flash Attention: `FLASH_ATTN=0` (off) for the default single-request profile
- **Set:** off by default.
- **Evidence (three independent primary sources):**
  1. This repo's A/B (`RESULTS.md`, `OPTIMIZATION_RESEARCH.md`): on Llama 3 8B, FA off = 18.37 gen tok/s vs FA on = 15.71; Gemma 4 12B FA off = 19.25 vs FA on = 9.41 — FA **halves** generation here. Even at depth 4096/8192/16384 on Bonsai 1.7B, FA-off was 12–100% faster (`RESULTS.md` "Flash Attention at real context depth").
  2. Issue #13450: Flash Attention literally **fails to build** on macOS/Vulkan — "Compute pipeline creation failed for flash_attn_f32_f16_D128_aligned_f32accf16 ... ErrorInitializationFailed" on an AMD GPU via MoltenVK. So FA on Vulkan/AMD is both slower *and* historically broken.
  3. Issue #19431: on macOS Metal/Intel-AMD, enabling FA collapses token generation (tg128 43.76→11.53 tok/s) while prompt is unaffected — confirming FA's decode penalty on this class of machine.
- **Trade-off / when FA is acceptable:** FA is **model/shape dependent** — the 2026-08-10 recheck (`RESULTS.md`) found FA-on ~22% *faster* for Ternary Bonsai 27B Q2_0 and ~60% *slower* for Bonsai 8B Q1_0. Also, **quantized V-cache (Q8 K/V) requires `-fa on`** in this Prism build (`q8_0/q8_0 -fa off` aborts). Use FA only when (a) you need KV-memory reduction via Q8 cache, or (b) a specific model's A/B shows a gain — and always smoke-test. The real Vulkan FA path also needs the opt-in `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` (see P10); without it the graph silently falls back and FA rows are meaningless (`OPTIMIZATION_RESEARCH.md`).

### P5 — Context size vs VRAM; KV cache format
- **Set:** start at `CONTEXT=2048` (or 4096), **F16/F16 KV cache** by default.
- **Evidence:** KV memory grows linearly with context. The repo measured the 8B Q4_K_M at 2048 context needing ~256 MiB F16 KV + ~258 MiB compute buffers (`README.md`). Quantizing KV to `q8_0` cut KV allocation ~47% (30.00→15.94 MiB at a given context in the GPT-OSS check, `RESULTS.md`) but **reduced generation substantially** (F16/F16 KV 39.60 vs Q8/F16 19.97 vs F16/Q8 15.87 gen tok/s on Bonsai 1.7B). So Q8 KV is a *capacity* lever, not a speed lever.
- **Trade-off:** larger context eats into the 8 GB VRAM and the 16 GB RAM and slows nothing directly but raises the chance of OOM / PCIe spillover. Keep context modest (2048–4096) unless the task needs more; if context must grow and VRAM is tight, switch KV to `q8_0` **and** enable FA (required), accepting the generation hit. With only 8 GB VRAM and 16 GB RAM, avoid 8192+ contexts on mid/large models.

### P6 — mmap vs mlock: keep `--mmap` (default), avoid `--mlock`
- **Set:** leave mmap enabled (harness default); do **not** use `--mlock` on 16 GB RAM.
- **Evidence:** The repo's controlled GPT-OSS N=12 recheck (`RESULTS.md`) ran `--no-mmap --mlock` and found decode **effectively unchanged** (6.51 → 6.66 tok/s) versus the mmap default — so disabling mmap gives no generation benefit. `OPTIMIZATION_RESEARCH.md` states: "Keep `--mmap` enabled. Disabling it makes loading slower and is not a generation optimization. `--mlock` can reduce page faults but is risky with 16 GB RAM." For a discrete dGPU the weights live in VRAM; mmap page faults concern the CPU-side fallback buffers, not the steady-state GPU kernels.
- **Trade-off:** `--mlock` pins RAM and can help if you see page-fault stalls on a partially-offloaded (CPU-heavy) model, but on 16 GB it risks memory pressure/swap. Default to mmap; only try `--mlock` for a fully CPU or heavily CPU-offloaded run, and watch for swap.

### P7 — Quantization choice given ~8 GB VRAM / 16 GB RAM
- **Set (sweet spot):** **Q4_K_M** for 7–8B models (~4.5–5 GB) — fits fully on the 5600M with headroom for KV/compute. Prefer Q4_K_M over Q6/Q8 unless quality demands it.
- **Evidence:** The repo's model-guidance table (`README.md`) sizes budgets against this exact hardware: 7–8B Q4_K_M "sweet spot; fits system RAM and the 5600M at modest context"; 12–14B Q4_K_M (~8–9 GB) "can run in 16 GB RAM with a modest context; expect slower CPU or partial offload"; ~20B Q4 (~12–14 GB) "marginal on 16 GB ... avoid as a default"; 30B+/70B "not a practical/feasible fit." The 8B Q4_K_M (4.58 GiB) fully offloaded and ran at 20.45 gen tok/s on Vulkan (`RESULTS.md`). The GPT-OSS 20B Q4_K_M required `--n-cpu-moe 12` partial offload to stay usable (`RESULTS.md`).
- **Trade-off:** higher quantization (Q6/Q8) improves quality but pushes 7–8B toward the 8 GB ceiling once KV/compute are added; 12B+ Q4 only fits via partial CPU offload, which is PCIe-bound (§7). Choose the smallest quant that meets quality needs; reserve Q8 for 7B-or-smaller where it still fits.

### P8 — Thermal: cooldown, AC power, moderate settings
- **Set:** `COOLDOWN_SECONDS=15` between backends (already in harness for `BACKEND=all`); run on **AC power**, hard surface, consider a cooling pad; do not loop large models.
- **Evidence:** This repo's thermal logs (`RESULTS.md`, `README.md`): during an aggressive sweep `CPU_Speed_Limit` reached 29 and `gpu_thermal_level` reached 96, recovering to normal after ~60 s idle; an Ornith run saw `gpu_thermal_level` climb 50→100 with only modest within-request slowdown (22.91→22.37 tok/s). External thermal refs in `README.md`: Notebookcheck measured CPU cores briefly ~99 °C settling ~77 °C and ~82 °C GPU on this chassis; AppleInsider measured ~96 °C sustained CPU; Bare Feats found the 5600M config "ran hottest and loudest" in its comparison (<https://barefeats.com/16-inch-macbook-pro-5600M-heat-noise-test.html>). The cross-model sweep (`RESULTS.md`, 2026-08-19) ended with `CPU_Speed_Limit=20` and was declared invalid due to throttling.
- **Trade-off:** sustained GPU load throttles; repeated back-to-back runs invalidate comparisons. Always cool down, snapshot thermals (`run_benchmark.sh` already records `pmset`/`ioreg`), and discard throttled runs.

### P9 — MoltenVK argument buffers: `MVK_ARG_BUFFERS=0` (default, ON by measurement)
- MoltenVK enables Metal **argument buffers** by default (since MoltenVK 1.2.11). On this discrete AMD GPU they are a measured regression for llama.cpp's batch-GEMM prompt path.
- Disabling them (`MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0`) measured **+63-80% prompt processing** across Bonsai 8B Q2_0, Llama 3 8B Q4_K_M and Gemma 4 12B QAT at `-ub 128`, with generation unchanged to +13% and **byte-identical** deterministic output in both arms (`RESULTS.md`, 2026-09-12).
- The cost is **one slower sample per process** (Metal builds its binding tables differently on first use), not per request — irrelevant for a long-lived `llama-server`, and visible only as a cold first repetition in `llama-bench`.
- The harness applies this automatically on the vulkan leg. `MVK_ARG_BUFFERS=1` restores MoltenVK's default if you need to reproduce the slower path.
- **Caveat:** the win comes from the batch GEMM, so it mostly vanishes at `-ub 32` (the ternary microbatch peak in P3), where the gain instead shows up as ~+6% generation. Both directions are net-positive, so the default stands either way.

### P10 — Experimental Vulkan env toggles (opt-in only)
- `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` — **leave unset**; the repo measured it *slower* (10.64→9.42 pp, 17.76→15.07 gen on Gemma, `RESULTS.md`). Default host-visible video memory is beneficial here.
- `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` — enables the *real* Vulkan FA kernels on this AMD/MoltenVK device (otherwise FA silently falls back). Opt-in; keep FA off in the default profile regardless. (`OPTIMIZATION_RESEARCH.md`, `RESULTS.md`)
- `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1` — opt-in single-submit decode; ~+2.4% generation in a 5-repeat A/B on Bonsai 1.7B (`RESULTS.md`). Not a default.
- `GGML_VK_FA_DECODE_SPLIT_K`, `GGML_VK_FA_SPLIT_K_NARROW_BARRIER`, `GGML_VK_FA_DISABLE_SUBGROUPS` — no repeatable gain in repo tests; leave default.
- Do **not** disable graph optimization / fusion / F16 / async, and do not force MMVQ or a graphics queue without a model-specific benchmark (`OPTIMIZATION_RESEARCH.md`).
- `GGML_VK_SHADER_CORE_COUNT` / `GGML_VK_FORCE_ARCHITECTURE` (local patch, [`VULKAN_DEVICE_OVERRIDES.patch`](VULKAN_DEVICE_OVERRIDES.patch)) — **tested, no benefit; leave unset.** MoltenVK reports no CU count and a subgroup range that makes this GPU detect as `OTHER` rather than RDNA1, but correcting either changes nothing measurable here (2026-09-12).
- `GGML_VK_MAX_NODES_PER_SUBMIT` (upstream tree only) — the maintained replacement for the lost `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT` patch. No measured gain on Bonsai 8B; available without patching.

### P11 — Diagnostics: `GGML_VK_PERF_LOGGER=1`

Per-op GPU timings, invocation counts and GFLOPS for the whole graph — the replacement for the lost `GGML_VK_FA_TIMING` patch, and the right first tool for any Vulkan performance question on this machine:

```bash
GGML_VK_PERF_LOGGER=1 llama-bench -m "$MODEL" -p 32 -n 4 -r 1 \
  --device Vulkan0 -ngl 99 -sm none -mg 0 -fa off --no-warmup
```

It is how the `m=256` f16 batched-attention matmul cliff (~22-25% of the prompt graph on Bonsai 8B and Gemma 12B) was found; see `OPTIMIZATION_RESEARCH.md`. Requires the upstream build (`~/Projects/llama.cpp`), not the prism tree.

---

## 4. The PCIe bottleneck (why weight/KV placement matters)

- The 5600M's on-package HBM2 delivers **394 GB/s** (AMD, 2048-bit interface) — extremely fast for compute *once weights are resident*.
- But the GPU is **discrete and non-UMA**: it talks to the 16 GB system RAM across a PCIe link (reported x8 on this 2019 chassis; Apple's specs confirm 8 GB HBM2 but not the lane count). A PCIe 3.0 x8 link is on the order of ~7–8 GB/s per direction — roughly **50× slower** than HBM2.
- Consequence for tuning:
  - **Fully offload** what fits in 8 GB (`-ngl 99`) so weights stay in HBM2 and decode is not stalled by PCIe fetches.
  - **Partial CPU offload** (`--n-cpu-moe`, leftover layers) makes every token cross the PCIe link for those layers — this is why GPT-OSS 20B with more CPU-offloaded experts got *slower* (`RESULTS.md`: N=12 ≈ 6.51 tok/s, N=24 ≈ 0.94 tok/s).
  - **mmap page faults** and **CPU-side KV** also traverse PCIe; keep KV on the GPU (default) and prefer mmap (P6).
  - Issue #19781 shows Vulkan/MoltenVK **prompt-processing** can regress severely across builds (pp512 dropped 438→18.7 tok/s, −95.7%, while decode stayed stable) — prompt kernels are the most sensitive to backend/version and to any PCIe/dispatch effect, reinforcing P3 (tune batch deliberately) and P8 (re-benchmark after build changes).

---

## 5. Recommended `run_benchmark.sh` profile (copy-paste)

```bash
# Safe, fast, correct default for this Mac
export BACKEND=vulkan
export VULKAN_DEVICE=Vulkan0          # AMD Radeon Pro 5600M (MoltenVK)
export THREADS=8
export THREADS_BATCH=8
export BATCH=128
export UBATCH=128
export FLASH_ATTN=0                   # FA off: faster decode; FA needs opt-in + Q8-KV to be useful
export CONTEXT=2048                   # raise to 4096 only if needed; mind 8 GB VRAM
export COOLDOWN_SECONDS=15
export MVK_ARG_BUFFERS=0              # default; disables MoltenVK Metal argument buffers (+63-80% pp)
export RUN_SMOKE=1                    # REQUIRED: catches Metal-style/AMD corruption
# Select the Homebrew MoltenVK ICD (harness auto-detects if present)
# export VULKAN_ICD=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json

./run_benchmark.sh "$MODEL"
```

For a strict *pure-Vulkan placement* measurement (not a speed optimization), append to the bench command: `--no-host -ot token_embd.weight=Vulkan0` (see P1).

---

## 6. Quick flag reference (primary-backed)

| Flag / env | Recommended | Source |
|---|---|---|
| `BACKEND=vulkan`, `VULKAN_DEVICE=Vulkan0` | yes | build.md (Vulkan/Mac); `RESULTS.md` device list |
| `-ngl 99` | offload all that fit | build.md; perf-tips.md |
| `-sm none -mg 0` | single-GPU | build.md (multi-GPU concept); repo validated config |
| `--no-host -ot token_embd.weight=Vulkan0` | placement test only | `OPTIMIZATION_RESEARCH.md` (src/llama-model.cpp default); `RESULTS.md` |
| `-t 8 -tb 8` | physical cores | perf-tips.md; repo 8/16-thread A/B |
| `-b 128 -ub 128` | interactive default | build.md BLAS note; repo batch A/B |
| `-fa 0` | default; FA on only for Q8-KV / model-specific gain | `RESULTS.md`; issues #13450, #19431 |
| `-c 2048` (→4096) | modest context | `README.md` KV sizing |
| `--mmap` (default), no `--mlock` | default | `RESULTS.md` N=12 recheck; `OPTIMIZATION_RESEARCH.md` |
| quant Q4_K_M for 7–8B | sweet spot | `README.md` model table; `RESULTS.md` |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | **unset** (slower) | `RESULTS.md` |
| `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` | opt-in FA only | `OPTIMIZATION_RESEARCH.md` |
| `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1` | opt-in (+2.4% gen) | `RESULTS.md` |

---

## 7. References (primary)

- Apple — MacBook Pro (16-inch, 2019) technical specifications (8 GB HBM2, 16 GB DDR4, i9): <https://support.apple.com/en-us/111932>
- AMD — Radeon Pro 5600M press release (40 CU, 8 GB HBM2, 394 GB/s, 5.3 TFLOPS): <https://ir.amd.com/news-events/press-releases/detail/954>
- EveryMac — MacBookPro16,4 5600M specs (dedicated 8 GB HBM2, non-UMA): <https://everymac.com/systems/apple/macbook_pro/specs/macbook-pro-core-i9-2.3-eight-core-16-2019-5600m-16-4-scissor-specs.html>
- llama.cpp `docs/build.md` (Vulkan build for Mac, `-ngl 99`, BLAS/batch note, multi-backend): <https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md>
- llama.cpp `docs/development/token_generation_performance_tips.md` (`-t` not too large; `-ngl` huge): <https://github.com/ggml-org/llama.cpp/blob/master/docs/development/token_generation_performance_tips.md>
- llama.cpp issue #19601 — Metal correctness fixes for AMD discrete (non-UMA) GPUs: <https://github.com/ggml-org/llama.cpp/issues/19601>
- llama.cpp issue #13450 — Flash Attention compute-pipeline failure on macOS/Vulkan (AMD/MoltenVK): <https://github.com/ggml-org/llama.cpp/issues/13450>
- llama.cpp issue #15846 — RDNA1 (5700XT/5500XT) gibberish on Vulkan/MoltenVK (MoltenVK-specific): <https://github.com/ggml-org/llama.cpp/issues/15846>
- llama.cpp issue #19431 — FA performance on macOS Metal (Intel/AMD); Metal faster than Vulkan w/o FA, FA collapses decode: <https://github.com/ggml-org/llama.cpp/issues/19431>
- llama.cpp discussion #19781 — Vulkan/MoltenVK prompt-processing regression (pp −95.7%, decode stable): <https://github.com/ggml-org/llama.cpp/discussions/19781>
- MoltenVK README — Vulkan 1.4 subset implemented on Apple's Metal (SPIR-V→MSL translation): <https://github.com/KhronosGroup/MoltenVK>
- ROCm system requirements (macOS not supported; 5600M not listed): <https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html>
- Local primary evidence (this repo): `OPTIMIZATION_RESEARCH.md`, `RESULTS.md`, `README.md`, `BACKEND_RESEARCH.md`, `CONTEXT.md`, `run_benchmark.sh`, `ORNITH_VULKAN_FIX.patch`.
