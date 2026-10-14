# Model Research for the 2019 Intel MBP + Radeon Pro 5600M

Date: 2026-10-14
Target: dense, new, low-bit GGUF models that fit the 8 GB VRAM envelope on Vulkan/MoltenVK.

## 1. Why dense wins on this machine

Two asymmetric limits:

- **VRAM bandwidth**: 8 GB HBM2, **394 GB/s** peak (2048-bit; AMD spec, see `MBP2019_5600M_OPTIMIZATION.md`).
- **Host RAM → dGPU over PCIe**: ~16 GB/s effective.

Ratio: **~25×**. A byte read from system RAM costs the equivalent of ~25 bytes read from VRAM. Any weight byte that leaves VRAM is therefore a throughput cliff, not a mild penalty.

Measured anchors (decode, tokens/s):

| Model | Quant | File | tok/s | Effective weight bytes/s |
|---|---|---|---|---|
| Gemma 4 e4b QAT | Q3-equivalent | 3.9 GiB | 31.15 | ~122 GB/s |
| Gemma 4 12B QAT | Q4_K_M | 7.1 GiB | 18.45 | ~131 GB/s |
| Meta-Llama-3-8B | Q4_K_M | 4.9 GiB | 20.45 | ~92 GB/s |
| Ornith 1.0 9B | Q4_K_M | 5.4 GiB | 23–27 | ~120 GB/s |
| Prism Bonsai 8B | Q1_0 | 1.9 GiB | 40 | ~76 GB/s |
| Ternary-Bonsai-2-27B | PTQ1_0 | 5.54 GiB | 6.4–7.9 | ~35–44 GB/s |
| GPT-OSS 20B (`--n-cpu-moe 12`) | Q4_K_M | 12.2 GiB | 8.18 | PCIe-bound |
| Qwen3.6-35B-A3B (`--n-cpu-moe 20`) | Q4_K_M | 12.2 GiB | 3.38 | PCIe-bound |

Interpretation:

1. **Decode runs at only ~20–35% of the 394 GB/s ceiling.** The best dense runs reach ~120–130 GB/s of quantized-weight bytes. The gap is kernel/dispatch/sync overhead and the missing DP4a/coopmat on RDNA1 (every matmul goes through a dequant-to-f16 shader path), not HBM. There is real headroom (~2x) in the Vulkan `mul_mat_vec` path, but it is bounded by 394 GB/s, not 2 TB/s. (An earlier revision of this file wrongly cited 2.8 TB/s and called decode compute-bound.)
2. **Dequant cost varies by quant type.** PTQ1_0 (ternary) reaches only ~35–44 GB/s, while Q4_K_M reaches ~92–131 GB/s. A 1-bit model is not automatically fast: it is 4× smaller than Q4_K_M but its dequant is ~5× more expensive per byte on RDNA1.
3. **QAT models are the fastest measured.** Gemma 4 QAT hits the top effective bytes/s. QAT bakes quantization into training, so activation scales are stable and the dequant path stays simple.
4. **MoE is penalized only when experts spill.** Offloading experts to RAM costs PCIe bandwidth; `--moe-cache-mib` regressed (3.38 → 2.94 tok/s) because cache management overhead exceeds reuse benefit at 16 GB/s.

Design rule: **maximize (params × bits-per-param) per forward pass subject to weights + KV + compute buffers fitting in ~8 GB, and prefer quant types with cheap dequant (Q4_K, Q3_K, IQ4, QAT).**

## 2. The 8 GB VRAM budget

Measured overhead: Qwen3.6-35B-A3B Q4_K_M allocated 22.4 GiB for 19.6 GiB of weights at ctx 128 → **~2.8 GiB of non-weight overhead** (layers + compute buffers + KV).

Budget:

```
weights + KV cache + compute buffers + layers ≤ 8 GiB (leaving ~0.5 GiB headroom)
```

Practical targets:

| Class | Weight size | KV at ctx 4096 | Verdict |
|---|---|---|---|
| 8–9B at Q4_K_M/Q5_K_M | 4.9–6.3 GiB | ~1.0–1.3 GiB | fits, comfortable |
| 12B at Q4_K_M | 6.6 GiB | ~1.5 GiB | tight; ctx 2048 |
| 12B at Q3_K_M / UD-Q2_K_XL | 5.3 / 4.3 GiB | ~1.5 GiB | fits |
| 27B at IQ1_S / IQ1_M / IQ2_XXS | 5.8–6.8 GiB | ~3.4 GiB (Qwen3.5 full-head KV) | weights fit, KV must be capped to ctx 2048 |
| 27B at IQ2_S | 7.8 GiB | — | no room; not viable at `-ngl 99` |
| 27B at Q2_K_XL and above | 9.2 GiB+ | — | does not fit |
| 27B at Q4_K_M | 15.3 GiB | — | does not fit |

Qwen3.5/3.6/3.8 KV is heavy: 48 heads × 128 dims × 64 layers. At ctx 4096 that is ~3.4 GiB. Cap context to 2048 for 27B candidates, and consider `--cache-type-k q8_0` only after measuring.

## 3. Candidate shortlist

### Tier 1 — 27B-class dense at 1–2 bits (headline opportunity)

| Model | Repo | Date | Quant | Size | llama.cpp arch | Notes |
|---|---|---|---|---|---|---|
| **Bonsai-27B** | `prism-ml/Bonsai-27B-gguf` | 2026-07-04 | Q1_0 | 3.54 GiB | qwen35 | Base = Qwen3.6-27B. Ships `Bonsai-27B-dspark-Q4_1.gguf` (1.66 GiB) and `Bonsai-27B-dspark-bf16.gguf` (6.79 GiB). Untested. Needs the Prism fork. |
| **Ternary-Bonsai-2-27B** | `prism-ml/Ternary-Bonsai-2-27B-gguf` | 2026-09-16 | PTQ1_0 / PQ2_0 | 5.54 / 6.71 GiB | qwen35 | Tested: 6.4–7.9 tok/s. Base = Qwen3.8-27B. F16 = 50 GiB. |
| **Qwen3.8-27B** | `unsloth/Qwen3.8-27B-GGUF` | 2026-08-13 | UD-IQ1_S / UD-IQ1_M / UD-IQ2_XXS / UD-IQ2_S | 5.77 / 6.26 / 6.77 / 7.80 GiB | qwen35 | Mainline. Ships `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (1.28 GiB). Next rung up is UD-Q2_K_XL at 9.15 GiB — does not fit. |
| **Qwen3.6-27B** | `unsloth/Qwen3.6-27B-GGUF` | 2026-06 | same ladder | ~5.7–7.8 GiB | qwen35 | Mainline. |
| **Qwen3.5-27B** | `unsloth/Qwen3.5-27B-GGUF` | 2026-02-26 | same ladder | ~5.7–7.8 GiB | qwen35 | Mainline. |

**Excluded from Tier 1: Gemma 4 31B.** `unsloth/gemma-4-31B-it-GGUF` (2026-04-01, 30.7 B params) has no quant below **UD-IQ2_XXS at 7.95 GiB** — weights alone consume the whole envelope with no room for KV. It ships `mtp-gemma-4-31B-it.gguf` (491 MiB) and `RedHatAI/gemma-4-31B-it-speculator.dspark` exists, but the model cannot be loaded at `-ngl 99` on 8 GB. Skip.

IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_0, Q2_K, PTQ1_0, TQ1_0 all have Vulkan dequant shaders in this checkout (`ggml/src/ggml-vulkan/vulkan-shaders/dequant_*.comp`). IQ1_S/IQ1_M additionally have dedicated Vulkan `mul_mat_vec` kernels (`pipeline_dequant_mul_mat_vec_f32_f32`, `_f16_f32`, `_q8_1_f32`, `_id_f32`) — the decode-critical path. This is why IQ1_S/IQ1_M are the most promising low-bit formats on this hardware: they get a real decode kernel, not just a dequant fallback.

### Tier 1b — MTP-bundled Bonsai forks (new, untested)

Third-party repacks bundle an MTP drafter beside the ternary target, so `--spec-type draft-mtp` is available in one file:

| Repo | Date | Quant | Notes |
|---|---|---|---|
| `sudoingx/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF` | 2026-09-20 | PTQ1_0 | Tagged `amd`, `radeon`, `vulkan` — explicitly aimed at this hardware class. |
| `BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-v2-PQ2_0-MTP-GGUF` | 2026-09-26 | PQ2_0 | Abliterated; PQ2_0 needs the fixed `prism` branch for GPU execution. |
| `CaryPalmer/Ternary-Bonsai-2-27B-262k-GGUF` | 2026-10-07 | PTQ1_0 | 262K context, MTP. |

### Tier 2 — 12–13B dense at Q3–Q5 (best quality per GB)

| Model | Repo | Date | Quant | Size | Notes |
|---|---|---|---|---|---|
| **Gemma 4 12B** | `unsloth/gemma-4-12B-it-GGUF` | 2026-05-29 | Q4_K_M 6.63 / IQ4_XS 5.94 / Q3_K_M 5.30 / UD-Q2_K_XL 4.34 / UD-IQ2_M 3.92 GiB | gemma4 | QAT variant already measured at 18.45 tok/s. MTP draft `mtp-gemma-4-12b-it.gguf` (444 MiB). |
| **Qwen3.5-9B** | `unsloth/Qwen3.5-9B-GGUF` | 2026-02-28 | Q4_K_M ~5.2 GiB | qwen35 | `unsloth/Qwen3.5-9B-MTP-GGUF` (2026-05-13) ships MTP. |
| **Ornith-1.5-9B** | `ornith-ai/Ornith-1.5-9B-GGUF` | 2026-08-19 | Q4_K_M 5.38 / Q5_K_M 6.18 / Q6_K 7.04 GiB | qwen35 | Successor to Ornith 1.0 9B (23–27 tok/s). **No IQ quants published** — ladder jumps Q4_K_M → Q5_K_M → Q6_K → Q8_0. Needs the `gated_delta_net` Vulkan patch. |

### Tier 3 — new dense families worth one slot each

| Model | Repo | Date | Arch | Why |
|---|---|---|---|---|
| **PLaMo-3 NICT 2604-31B** | `nori-sdc/PLaMo-3-NICT-2604-31B-Base-GGUF` | 2026-10-03 | plamo3 | Brand-new dense 31B. Japanese-focused base. |
| **PLaMo-3 NICT 8B** | `mmnga-o/plamo-3-nict-8b-base-gguf` | 2025-12-29 | plamo3 | Dense 8B. |
| **Nemotron-H 8B Reasoning 128K** | `bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF` | 2025-08-29 | nemotron_h | Dense hybrid Mamba-2 → tiny KV cache. Q4_K_M 4.98 / Q5_K_M 5.79 / Q6_K 6.66 GiB. Best KV efficiency of any dense candidate. |
| **MiniCPM5-2B** | `openbmb/MiniCPM5-2B-GGUF` | 2026-09-05 | minicpm | New, popular, dense. |
| **Exaone 4** | `LGAI-EXAONE` | 2026 | exaone4 | Dense; GGUF coverage is thin. |
| **Step35 / Hy-V4 / DOTS3NOTE / XVERSE / Ernie 4.5 dense** | various | 2026 | step35, hy_v4, dots3note, xverse, ernie45 | Archs present in llama.cpp; dense (no `f_eoe` markers). |
| **Apertus / HRM-Text / BitNet** | various | 2025–2026 | apertus, hrm_text, gpt2 | Niche dense; BitNet is ternary (i2_s). |

### Tier 4 — MoE (low priority; PCIe-bound)

`LFM2.5-24B-A2B` (`LiquidAI/`, 2026-10-09, brand new), `Gemma 4 26B-A4B`, `Qwen3.6-35B-A3B`, `MiniCPM-V-4.7-35B-A3B` (2026-10-06), `GLM-4-32B-A3B`, `Nemotron-H MoE`, `BailingMoE3`, `Seed-OSS-2B-A16B`, `Kimi K3`, `GLM5-Next`, `MiniMax M3`, `DeepSeek4`, `Qwen4Exp`. All are arch-supported. Expect them to land in the 3–10 tok/s band, matching the existing GPT-OSS and Qwen3.6-35B-A3B results.

## 3b. Fully VRAM-resident small-active MoE: the biggest untested decode lever

Decode reads only the *active* parameters per token. A MoE whose **entire** expert set fits in 8 GiB never touches PCIe, so the PCIe-bound results above (GPT-OSS 20B, Qwen3.6-35B-A3B) do not apply. Per-token bytes are ~active-params x bits, so a ~2B-active model at ~2.5 bpw reads ~0.6 GB/token, versus ~5.4 GB for a 9B Q4_K_M dense. At the same effective 120 GB/s that is a ceiling in the high tens to ~100+ tok/s (routing/gather overhead will cut this; measure).

Candidates that can plausibly fit at `-ngl 99` with ctx 2048:

| Model | Active | Quant to try | Est. weights |
|---|---|---|---|
| LFM2.5-24B-A2B (`LiquidAI/`, 2026-10-09) | ~2B | IQ2_XXS / IQ2_XS / Q2_K | ~6–7.5 GiB |
| Qwen3-30B-A3B class | ~3B | IQ1_S / IQ1_M | ~6.5–7.5 GiB (quality risk) |
| OLMoE-1B-7B, other <=14B-total MoE | ~1B | Q4_K_M / Q5_K_M | ~4–5 GiB |

Run order: smallest total-params MoE at Q4 first (proves the thesis with no quality caveat), then LFM2.5-24B-A2B at IQ2. Verify with `CPU model buffer size` absent from the log and a Vulkan0 buffer under ~7.5 GiB. Expert-id gather (`mul_mat_vec_id`) kernels are the thing to watch; `pipeline_dequant_mul_mat_vec_id_*` exist in this checkout.

## 4. Speculative decoding: the untested lever

llama.cpp now supports `--spec-type draft-dflash`, `draft-dspark`, `draft-mtp`, `draft-eagle3`.

DSpark = DFlash block-diffusion draft + a low-rank Markov head chained in-graph. One draft forward per block. Correction backend is CUDA, Metal, or **Host** (CPU) — so Vulkan targets get the host path.

Why it is worth testing here:

- Verification of k drafted tokens costs **one** forward pass over the dense weights. Weights are VRAM-resident, so no PCIe cost. k tokens per ~1.2 passes is a plausible 1.2–2× throughput gain.
- Drafts are small: Bonsai-27B DSpark 1.66 GiB, Gemma 4 12B MTP 444 MiB, Qwen3.8-27B MTP 1.28 GiB.
- The repo's earlier rejection of speculative decoding was MoE-specific (union-of-experts cost) plus a Qwen3.5 draft M-RoPE decode bug. Neither applies to a dense target with a DFlash/DSpark drafter.

Requirements and caveats:

- `-fa on` is required. On this machine FA is gated behind `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` (RDNA1 has no `VK_KHR_shader_subgroup_extended_types`). FA-on was **slower** for single-row decode (19.42 vs 20.45 tok/s), but multi-row verify is a different op shape — measure it.
- `--spec-draft-n-max` has an interior optimum; sweep 4–7, do not assume max.
- `--spec-draft-conf-min P` truncates blocks at low-confidence positions.
- Only Qwen3-backbone drafts are supported today; Gemma4 drafts are planned.

## 5. PrismML known issues that matter here

From `prism-ml/Ternary-Bonsai-2-27B-gguf/KNOWN_ISSUES.md` (checked 2026-09-23). Directly relevant to the 5600M:

- **PTQ1_0 Vulkan decode is slow on non-Xe2 GPUs.** "Fixed in source for Intel GPUs that llama.cpp's Vulkan backend classes as Xe2 … Other GPUs are unchanged so far; further speedups in review (#252)." The 5600M is RDNA1, so it is in the *unchanged* bucket. This is the most likely explanation for the measured 6.4–7.9 tok/s.
- **PQ2_0 on Vulkan silently runs on the CPU** in the released Prism binaries, at under 2 tok/s, while the log claims all layers are offloaded. Tell: `CPU model buffer size` of several GB. Fixed in source (`prism` branch, PR #238).
- **MTP is refused for these files** — fixed in source (PR #205, merged 2026-09-21).
- **`--spec-type ngram-*` has no effect on this model** — the flag is accepted, no speculation runs.
- **`q5_0` KV cache is several times slower** than other types at all depths. Use `f16`, `q8_0`, `q4_0` for `-ctk`/`-ctv`.
- **AMD GPUs on HIP decode slower than expected** — fix in review (PR #116). Irrelevant here (Metal off, Vulkan on), but confirms AMD paths are under-optimized upstream.
- **PQ2_0/PTQ1_0 are not in mainline llama.cpp.** Stock llama.cpp, Ollama, LM Studio cannot load them. The F16 file loads but produces garbled output (needs `prism.hadamard.*` metadata).
- **Quantizing your own model to PQ2_0/PTQ1_0 produces garbage** — only Prism's Hadamard-rotated checkpoints work.
- **Empty/truncated answers** are the most common report: the model reasons before answering and the reasoning counts against `-n`. Use `-n 16384`+ with `-c 65536`; `reasoning_effort: "medium"` for shorter thinking. A `-n 256` cap ends generation mid-thought — **this invalidates short-output benchmark prompts for this model family**.
- **Single-user server:** `-np 1 --cache-ram 24576`.

The local branch `bonsai2-vulkan-5600m` (in `~/llama.cpp`) already carries the full PTQ1_0/PQ2_0 Vulkan `mul_mat_vec` pipeline set (`f32_f32`, `f16_f32`, `q8_1_f32`, `id_f32`, `id_q8_1_f32`) plus the MoltenVK subgroup workaround and the MoltenVK EMH version gate. That branch is the base for the super build.

## 6. The "super llama.cpp" build

Consolidate the working patches into one branch, as separate commits:

1. Upstream `master`.
2. `qwen35-vulkan-5600m` — `gated_delta_net` Vulkan support (unblocks Ornith 1.0/1.5 9B).
3. `moe-cache-vulkan-5600m` — `--moe-cache-mib` Vulkan plumbing. Keep for MoE experiments; expect it to stay a net negative.
4. `bonsai2-vulkan-5600m` (in `~/llama.cpp`) — PTQ1_0/TQ1_0 dequant for ternary models. Required for Ternary-Bonsai-2.
5. Verify DSpark/DFlash/MTP work on Vulkan; add a Vulkan Markov correction path if the host path is the bottleneck.

Build:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_METAL=OFF
cmake --build build --config Release -j
```

`GGML_METAL=OFF` is deliberate: Metal is broken on this AMD discrete GPU (the repo disables it by default).

## 7. Benchmark protocol

Standard smoke (per model):

```bash
./bin/llama-batched-bench -m MODEL.gguf -ngl 99 -t 8 -b 128 -ub 128 -n 512 -r 2 -fa 0
```

Throughput probe:

```bash
./bin/llama-cli -m MODEL.gguf -p "Explain PCIe bandwidth bottlenecks in 300 words." \
  -ngl 99 -t 8 -b 128 -ub 128 -c 2048 --temp 0 -fa 0 -n 256
```

Record: tok/s, peak RSS, `ggml_metal`/Vulkan allocation lines, and any `GGML_VK_*` env requirement.

Speculative probe (dense targets only):

```bash
GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1 ./bin/llama-server \
  -m TARGET.gguf -md DRAFT.gguf \
  --spec-type draft-dspark --spec-draft-n-max 6 -fa on -ngl 99 -c 2048
```

Sweep `--spec-draft-n-max` 4, 5, 6, 7.

## 8. Recommended run order

1. **Bonsai-27B-Q1_0** — smallest 27B, ships a DSpark draft, untested.
2. **Qwen3.8-27B UD-IQ1_S** and **UD-IQ2_XXS** — mainline, no fork needed.
3. **Qwen3.6-27B UD-IQ1_S** — same ladder, one generation older.
4. **Gemma 4 12B UD-Q2_K_XL** and **Q3_K_M** — QAT is already the speed champion; test non-QAT low-bit for the quality/speed tradeoff.
5. **Ornith-1.5-9B Q4_K_M** — needs the GDN patch; expected to match Ornith 1.0.
6. **Nemotron-H 8B Q5_K_M** — dense hybrid, tiny KV, best long-context fit.
7. **Qwen3.8-27B + DFlash2 draft** and **Bonsai-27B + DSpark draft** — the speculative-decoding bet.
8. **PLaMo-3 NICT 31B** at IQ2/IQ1 — newest dense family.

## 9. Open questions

- Is PTQ1_0/TQ1_0 dequant on RDNA1 fundamentally expensive, or is the shader unoptimized? Prism's own notes say the Vulkan PTQ1_0 decode path is unfixed for non-Xe2 GPUs, and PR #252 has further speedups in review. Porting #252 onto `bonsai2-vulkan-5600m` is the single highest-value code change available for this machine.
- Does Q1_0 (Bonsai-27B, 3.54 GiB) use the same dequant path as PTQ1_0, and is it cheaper? A direct A/B on the same base model family (Qwen3.6-27B → Bonsai-27B Q1_0 vs Qwen3.8-27B → Ternary-Bonsai-2 PTQ1_0) isolates format cost from model cost.
- Can a 27B dense model at IQ1_S with ctx 2048 stay under 8 GiB total allocation?
- Does DSpark's host Markov correction cost more than it saves on an 8-core CPU with a dense 27B target?
