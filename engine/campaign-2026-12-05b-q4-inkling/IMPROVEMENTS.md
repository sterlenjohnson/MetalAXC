# Qwen4-35B-A3B vs Inkling-2-Mini on the 5600M: Vulkan vs ROCm/HIP, RDNA1 patches, hardware (2026-12-05 21:12 to 2026-12-06 07:12)

Machine and engine facts: `STATE.md`. Research: `research_r1.md`. Analysis: `analysis_r1.md`. Ideas: `ideas_r1.md`.
The harness, `results.csv` and logs are shared with `../campaign-2026-12-05-qwen4/harness`.

## 1. Summary

All numbers in tok/s, ranges over repeats in this session. Decode is 64-token runs at 2k unless noted.

| model | decode at start | decode now | prefill now (2k) | what changed it | quality cost |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ2_XS | 17-19 (q4f, auto perf level) | **24.9-26.5** plain at perf level high; **28-33** on edits with DFlash2; **40-65** on code edits with the suffix drafter | 219-394 (first request 394-424) | perf level `high` (LACT, no root); DFlash2 PR #33695 or suffix PR #33352 | none: drafters are lossless; perf level is hardware only |
| Qwen4 on HIP gfx1012 native dot | 22-24 (gfx1010 override, prefill 136-166) | 23-26 | 339-429 first request, then 90-140 under heat pauses | build for gfx1012 + override 10.1.2 + dp4a/dot2 patch for gfx1011/1012 (2.6x prefill) | none (ppl 4.957 / 4.822 vs Vulkan 5.011 / 4.826) |
| Inkling-2-Mini UD-IQ2_XXS | 18-21 (Vulkan upm n4) | 17.5-24.3 (`-ot` layers 5,18,19 on CPU); 20.7-23.7 with 6 experts | 132-177 | layer choice by size (OTL); optional `expert_used_count=6` | OTL none; 6 experts +1-3 % ppl, code 6/6 |

- Sustained throughput (incl. heat pauses), Qwen4: Vulkan + perf high 176.5 tok/s vs HIP gfx1012 147 vs Vulkan auto 92.
- Head-to-head at 2k: Qwen4 decodes ~25 vs Inkling ~19-24 and prefills 2-2.5x faster; at 64k+ Inkling keeps decode flatter (12.4 at 64k) while Qwen4 falls.

## 2. Performance over context

Stage BEST, perf level `high`, Vulkan, single 64-token decode per depth (pauses = seconds the heat governor stopped the server during that request).

**Qwen4 (upd = q4-dflash worktree):**

| depth | prefill | decode | VRAM | settings | note |
|---|---|---|---|---|---|
| 2k | 219-394 | 24.9-26.5 | 8.02-8.03 GB | n24, ub 2048, ctx 73728, q8_0 KV | |
| 8k | 235 | 24.7 | 8.05 GB | same | paused 16 s |
| 16k | 248 | 12.9 | 8.08 GB | same | paused 30 s |
| 32k | 266-275 | 9.8-10.0 | 7.64 GB | n24, **ub 1024**, ctx 73728, q8_0 KV (stage BEST2, 2 runs) | paused 17-21 s; ub 2048 lost the device here |
| 64k | 211-212 | 9.6-9.7 | 7.70 GB | same | paused 83-84 s |
| 100k | 164 | 6.7 | 7.98 GB | n24, ub 1024, ctx 131072, q4_0 KV | paused 179 s |
| 124k | 158 | 8.2 | 8.03 GB | same | paused 216 s; 131072 is the max context |

- ub 2048 lost the device (`ErrorDeviceLost`) at 32k under perf level high, as in the earlier campaign at 128k. Use ub 1024 beyond 16k.
- BEST2's 2k row (pp 240-241, decode 7.7-7.9 at 17 W, 70 °C) is the first request after load with no warmup, so it measures cold start, not steady decode; it repeated in both runs.
- Decode halves between 8k and 16k (24.7 -> 12.9), then holds near 10 to 64k.

**Inkling (upm = q4-moe worktree):**

| depth | prefill | decode | VRAM | settings | note |
|---|---|---|---|---|---|
| 2k | 160 (first 87-220) | 13.5-15.8 | 8.08 GB | n6, ub 1024, ctx 73728, q4_0 KV | n4 at 16k ctx gives 18-21 decode |
| 8k | 159 | 13.5 | 8.08 GB | same | |
| 16k | 145 | 13.1 | 8.08 GB | same | |
| 32k | 130 | 13.0 | 8.08 GB | same | paused 111 s |
| 64k | 106 | 12.4 | 8.08 GB | same | paused 279 s |
| 100k | 40 | 7.5 | 7.82 GB | n8, ub 1024, ctx 131072, q4_0 KV | |
| 124k | 38 | 7.4 | 7.82 GB | same | 131072 max tested |

- n4 does not fit at 73k context (prefill 41-48, spill). Decode stays flat to 64k thanks to Inkling's small KV, but the extra CPU expert layers cost ~5 tok/s at every depth.
- One run per depth (time-boxed); 2k/8k numbers repeat earlier stages within their ranges.

## 3. Best flags

Harness server flags (all rows): `-ngl 99 -fa 1 -t 8 -b <ub> -ub <ub> -np 1 --load-mode none`. Set the GPU perf level to high first, and set it back to auto afterwards (stage helper `lact()`):
`echo '{"command":"set_performance_level","args":{"id":"1002:7360-106B:021E-0000:03:00.0","performance_level":"high"}}' | ncat -U /run/lactd.sock`, then `{"command":"confirm_pending_config","args":{"command":"confirm"}}`.

```bash
# Qwen4, plain, up to 16k (decode 24.9-26.5, prefill 219-424); the harness used -c 73728
~/llama.cpp-q4d/build/bin/llama-server -m ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --load-mode none \
  -ngl 99 -t 8 --n-cpu-moe 24 -b 2048 -ub 2048 -c 16384 -ctk q8_0 -ctv q8_0 -fa 1 -np 1
# Qwen4 chat with DFlash2 (edits 28-33, summary 17-19, prose 14.3), as measured: 32k ctx, q4_0 KV, the draft needs 2 more CPU layers
~/llama.cpp-q4d/build/bin/llama-server -m ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --load-mode none --jinja \
  -ngl 99 -t 8 --n-cpu-moe 26 -b 1024 -ub 1024 -c 32768 -ctk q4_0 -ctv q4_0 -fa 1 -np 1 \
  -md ~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 5 --spec-draft-p-min 0.6
# Qwen4 code editing with the suffix drafter (edits 40-65 tok/s; prose unchanged):
#   --n-cpu-moe 24 -b 1024 -ub 1024 -c 32768 -ctk q4_0 -ctv q4_0 --jinja --spec-type ngram-suffix
# Qwen4, long context to 128k (prefill 158-164, decode 6.7-8.2 at 100-124k): same, but
#   --n-cpu-moe 24 -b 1024 -ub 1024 -c 131072 -ctk q4_0 -ctv q4_0

# Inkling-2-Mini, up to 32k (decode 17.5-24.3, prefill 132-174)
~/llama.cpp-q4m/build/bin/llama-server -m ~/models/inkling2/Inkling-2-Mini-UD-IQ2_XXS.gguf --load-mode none \
  -ngl 99 -t 8 --n-cpu-moe 0 -ot 'blk\.(5|18|19)\.ffn_(gate_up|down)_exps=CPU' \
  -b 1024 -ub 1024 -c 32768 -ctk q4_0 -ctv q4_0 -fa 1 -np 1
#   optional +13 % decode for ~2 % ppl:  --override-kv inkling2_loop.expert_used_count=int:6
# Inkling 64k: --n-cpu-moe 6 -c 73728 (decode 12.4-13.5); 128k: --n-cpu-moe 8 -c 131072 (decode 7.4-7.5)
```

HIP alternative (faster per token, but loses on sustained throughput until the fans work):
`HSA_OVERRIDE_GFX_VERSION=10.1.2 ~/llama.cpp-q4h2/build/bin/llama-server ... --n-cpu-moe 24 -ub 2048` (Qwen4 first prefill 429, decode 25-26).

## 4. Vulkan vs HIP

**Builds:**
- `uph`: HIP for gfx1010, run with `HSA_OVERRIDE_GFX_VERSION=10.1.0`, which turns off the chip's dot instructions.
- `uph12`: HIP for gfx1012, run with override 10.1.2.
  - Native `v_dot4`/`v_dot2`: the ggml dp4a and dot2 paths are patched to cover gfx1011/1012, and gfx1011 is added to RDNA1.
  - Plus PRs #33207 (IQ2/IQ3 sign unpack), #33707 (Qwen4 hc_post fusion) and #33726.
- Navi 12 is gfx1011, which LLVM gives the same dot features as gfx1012. Fedora rocBLAS ships gfx1010 and gfx1012 kernels, but not gfx1011.

**Qwen4, 32k context, q8_0 KV:**

| engine | CPU expert layers / ub | first-request prefill | decode (64-token runs) | VRAM | share of wall time paused | throughput incl. pauses |
|---|---|---|---|---|---|---|
| Vulkan upm | n24 / 2048 | 382-384 | 16.9-19.2 | 7.24 GB | 15-33 % | 94-156 tok/s |
| HIP gfx1010 | n24 / 2048 | 166 | 24.2-24.3 | 8.03 GB, growing | 70 % | 47 |
| HIP gfx1010 | n26 / 1024 | 136 | 22.4-24.0 | 6.87 GB | 72 % | 47 |
| **HIP gfx1012 native dot** | n24 / 2048 | **429** | **25.0-25.8** | 7.67 GB, growing to 7.92 | 68 % | 97 |
| HIP gfx1012 | n25 / 2048 | 426 | 22.0-23.7 | 7.44 GB, growing to 7.69 | 68 % | 92 |
| HIP gfx1012 | n26 / 2048 | 423 | 22.8-25.2 | 7.18 GB, growing to 7.43 | 68 % | 90 |
| HIP gfx1012 | n26 / 1024 | 339 | 23.3-25.0 | 6.76 GB | 67 % | 82 |

- **Native dot is the RDNA1 patch that matters on HIP:** first-request prefill 166 -> 429 (2.6x).
- **Decode:** HIP runs 24-26 tok/s against Vulkan's 17-19 (+35-40 %).
- **Heat cancels it.** HIP keeps the shader clock at 1145 MHz (Vulkan at auto mostly sits near 500 MHz), so the junction reaches the governor's 93 °C at once.
  - HIP spends ~68 % of wall time paused, against 15-36 % for Vulkan.
  - The pauses fall inside the server's prefill timings, so later prefills read 90-140. That is heat, not VRAM: it happens at 6.76 GB too.
- **Efficiency:** at similar average power (26-28 W vs 24 W), HIP produces more tokens per joule. It would win with working fans, since the heat can't leave fast enough now.
- **Pool growth:** HIP VRAM grows per request because the legacy pool never frees buffers (`GGML_HIP_NO_VMM`). Inkling at n4 aborts at load with `CUBLAS_STATUS_ALLOC_FAILED`, and runs at n6-n8.
- **Fix added:** opt-in `GGML_CUDA_POOL_MAX_MIB` in q4h2 (stage HIPK).

**Quality of HIP gfx1012 native dot (stage HIPQ):** Qwen4 perplexity at chunk 8, the same point as the Vulkan FUQ runs.

| corpus | HIP | Vulkan |
|---|---|---|
| prose | 4.957 | 5.011 |
| docs | 4.822 | 4.826 |

- Code check 6/6 on both models.
- Inkling perplexity on HIP over 16 chunks: prose 7.148, docs 4.703, code 1.740.
- Note: the code-corpus ppl log was overwritten by the code check's server log. The two share a tag, a harness naming clash.

**Inkling, HIP gfx1012:**
- n6: first prefill 253, then heat pauses.
- n8: first prefill 291; decode 19.5-19.7 on 2k runs, matching Vulkan n4.
- HIP paused 68-72 % of the time here too.

**GPU perf level (stage PLV), Qwen4, sustained throughput including heat pauses:**

| perf level | Vulkan upm n24 | HIP gfx1012 n26 |
|---|---|---|
| **high** | **176.5 tok/s**, paused 29 % | 147.1, paused 31 % |
| auto | 92.4 (only 3 of 8 requests completed) | 123.2, paused 49 % |
| low / profile_standard | 101.7-103.2 | 89.1-90.9 |

- `low` and `profile_standard` both pin the shader clock at 300 MHz.
- The power cap is fixed at 50 W (min = max = 50), and overdrive exposes no clock or voltage ranges, so undervolting or a lower cap is not possible.
- **Perf level high plus Vulkan is the best sustained setup** until the fans are fixed.

**HIP knobs (stage HIPK, gfx1012, n26 ub2048, q8_0 KV):**
- **Sustained throughput:**
  - baseline: 115-116 tok/s
  - `GGML_CUDA_POOL_MAX_MIB=1024`: 144
  - `GGML_CUDA_DISABLE_GRAPHS=1`: 149
  - f16 KV: 150
- **These differences sit inside the heat noise.** Pauses ran 28-43 %, and 2k decode swings 11-25 tok/s depending on when the pauses land.
- **The pool cap does not stop VRAM growth** (7.18 -> 7.43 GB), so the growth is not the ggml pool (probably rocBLAS/runtime).
- **Inkling on HIP:**
  - With the cap and `ROCBLAS_DEVICE_MEMORY_SIZE=64M`, n4 still fails to load.
  - n5 runs: first prefill 307 (Vulkan n4: 145-177), decode 15.4-16.2.

## 5. Experiments

**Inkling drafters (Vulkan upm, n4, chat prompts as in the Qwen4 campaign):**

| drafter | edit | summary | prose |
|---|---|---|---|
| none | 18.8-18.9 | 19.2-21.5 | 18.2 |
| DSpark n3 | 7.9-9.3 | 7.6-8.0 | 6.0 |
| DSpark n5, p-min 0.6 | 18.4-18.5 | 18.7-19.0 | 18.8-19.3 (0 drafts survive the cutoff) |
| suffix | 20.5-29.2 | 15.7-18.3 | 18.1-19.5 |

- **DSpark loses on RDNA1 Vulkan.** About 65 % of drafts are accepted, but each draft step is expensive: the Markov head spans a 200k vocabulary, and the drafter taps the looped layers.
- **Inkling has no win like Qwen4's MTP/DFlash2 here.**

**Inkling quality (Vulkan n4, 16 chunks):**
- prose 7.274, docs 4.782, code 1.746; code check 6/6.
- HIP gives 7.148 / 4.703 / 1.740.
- Perplexity is not comparable with Qwen4's, since the tokenizers differ.

**Inkling at 73k context with n4 (stage INKCX):** prefill falls to 41-48 at every depth, the VRAM-overflow signature. Long context needs more CPU expert layers (n6 for 64k, n8 for 128k in stage BEST).

**CPU expert layers chosen by size (stage OTL, idea 4):**

| config | prefill | decode | VRAM |
|---|---|---|---|
| Inkling layers 5, 18, 19 (`-ot`) | 132-174 | **17.5-24.3** | 7.88 GB |
| Inkling layers 18, 19 (16k context) | 132-176 | 17.9-23.6 | 8.05 GB |
| Inkling n4 reference | 145-165 | 18.2-20.8 | 7.97 GB |
| Qwen4 layers 18-39 | 255-362 | 18.1 (2 of 3 requests; the 103 °C watchdog fired) | 7.84 GB |
| Qwen4 n24 reference | 193-377 | 11.0-18.6 | 7.87 GB |

- The Inkling layer choice raises the top of the decode range by ~15 % (one fewer CPU/GPU hand-off per token), with prefill unchanged.
- One session each, so this is promising but not yet proven.

**Quality-gated experiments (16-chunk perplexity prose / docs / code, plus the code check):**

| experiment | prefill | decode | perplexity | code | verdict |
|---|---|---|---|---|---|
| Inkling, 2 loop passes (`--override-kv inkling2_loop.loop.count=int:2`), n4 | 179-216 | 24.3-29.0 | 14.24 / 9.06 / 3.08 (vs 7.27 / 4.78 / 1.75) | 1/6 | **reject**: perplexity doubles |
| Inkling, 2 loop passes, n2 | 63-70 (spills) | 20.9-23.4 | | | |
| Qwen4, 6 experts (`qwen4exp.expert_used_count=int:6`) | 240-405 | 15.6-20.8 (ref 16.7-19.5) | 6.12 / 5.91 / 1.81 (vs 5.72 / 5.66 / 1.79) | 6/6 | **reject**: +4-7 % perplexity for no clear gain |
| Inkling, 6 experts (`inkling2_loop.expert_used_count=int:6`) | 146-182 | **20.7-23.7** (ref 18.2-20.8) | 7.47 / 4.85 / 1.76 (+2.7 / +1.4 / +1.0 %) | 6/6 | optional: ~+13 % decode for ~2 % perplexity |

Qwen4's reference is the HIP 16-chunk run, which matched Vulkan at chunk 8.

**Vulkan tiles (stage VTILE; upv = #33784 + #30738, upvL adds `GGML_VK_RDNA1_LARGE_TILE=1`):**
- Inkling prefill 150-181 vs 152-164; Qwen4 247-431 vs 276-431.
- Decode unchanged. **No gain.**

## 6. Negative results

| tried | result | why |
|---|---|---|
| #33745, #33170 MoE fusion PRs (q4m) | within noise | decode is hand-off/dispatch bound, not the fused ops |
| `GGML_VK_MMVID_DENSITY` gate (ours) | no gain | the mat-vec-id switch point is not the bottleneck |
| #33784 + #30738 + RDNA1 large tile (VTILE) | no gain | prefill is shared with CPU experts and heat pauses |
| cswave32 / subgroup variants | no gain | |
| `GGML_OP_OFFLOAD_MIN_BATCH` 128 vs 32 (OMB), suffix drafter | 2k pp 384-424 both; edits 39-59 vs 40-65 | keeping verify batches on CPU makes suffix slightly worse |
| HIP knobs: pool cap, graphs off, f16 KV | within heat noise | pool cap does not stop VRAM growth (rocBLAS/runtime) |
| HIP gfx1010 override | prefill 136-166 | throws away native dot; build gfx1012 instead |
| DSpark drafter on Inkling | 6-9 tok/s vs 18-21 | 200k-vocab Markov head and looped-layer taps too costly |
| Inkling 2 loop passes | ppl doubles, code 1/6 | quality loss |
| Qwen4 6 experts | +4-7 % ppl, no clear speed gain | |
| Inkling n4 at 73k ctx | prefill 41-48 | VRAM spill |
| Qwen4 ub 2048 at 32k+ under perf high | device lost | use ub 1024 |
| MTP with an external `-md` | "failed to create MTP context" | needs draft PR #27897 |
| undervolt / lower power cap | not possible | overdrive table exposes no ranges; cap fixed at 50 W |

## 7. Open items (need the user)
- **Fans: done 2026-12-07** (t2smc 0.1 via DKMS, loads at boot; see 8.12).
- Power cap range: still 50-50 W; re-check after a reboot with t2smc loaded at boot.
  - Junction reached 98-103 °C in this session, and the harness paused decode.
- `sudo dnf install perf rocprofiler-sdk` for CPU and HIP profiling.

## 8. Follow-up (2026-12-06 08:00 to 2026-12-07 06:55): KV types, expert cache, Strata, speed rounds

New worktree `~/llama.cpp-q4s2` (branch q4-speed) = q4k (per-layer KV types, patch `patches/llama-per-layer-kv-types.patch`)
+ PR #32946 (CPU MUL_MAT_ID rows over all threads) + PR #33327 (Vulkan MoE cache split groups). Harness engine `ups2`.
All runs at perf level high with the default fan curve (fans not under control, see section 7).

### 8.1 Best settings after the same-session checks (H2H, ISO)

Stages H2H and ISO put old and new settings side by side with a 2-minute rest before each, 2 rounds, on the same workload
(3 chat replies of 256 tokens, plus 2k and 8k). The expert cache that looked best in earlier stages costs ~1 tok/s at short context.
The heat-pause order made it look better before.

| model | settings | cold decode | prefill | tok/s overall (incl. pauses) | VRAM |
|---|---|---|---|---|---|
| **Qwen4, to 32k** | q4s2 n24 ub2048, **adaptive q4 KV, no cache** | 25.8-27.3 | 238-458 | 9.1-10.0 | 7.11 GB |
| Qwen4 | same, q8 KV, no cache | 25.7-26.8 | 228-458 | 9.2-9.9 | 7.27 GB |
| Qwen4 | adaptive q4 + 512 MiB cache | 23.9-25.6 | 239-457 | 9.3-9.6 | 7.62 GB |
| Qwen4 | q8 KV + 512 MiB cache | 23.0-26.7 | 241-463 | 9.7-9.9 | 7.78 GB |
| Qwen4 (H2H) | old best: q4d n24 ub2048 q8 KV 16k ctx | 25.5-27.4 | 222-456 | 9.7-10.2 | 7.04 GB |
| **Inkling, to 32k** | `-ot` layers 5,18,19 on CPU, ub1024, q4_0 or adaptive q4 KV | 24.0-24.8 | 133-240 | 6.2-6.3 | 7.88-7.98 GB |
| Inkling (H2H) | n8 + 256 MiB cache, adaptive q4 | 14.0-20.1 | 111-175 | 5.2 (one 103 °C watchdog kill) | 7.69 GB |
| Qwen4 chat | n24, cache 512, ub 1024, suffix + DFlash2 (p-min 0.6) | edits 48-72, summary 9.5-23, prose 9-12.5 | | | |

- Short context: the KV type does not matter for speed (q4 = q8) and q4 saves 160 MiB, so adaptive q4 is free headroom. Skip the expert cache.
- Prefill: ub 2048 is +25-30 % over ub 1024 (stage UB2) at 32k; the older q4d best already used ub 2048 at 16k.
- Net: at short context this session did not beat the previous best (decode equal, within noise). The gains are 32k context at the same speed,
  q4 KV with no quality cost, and the long-context results in 8.3.

Adaptive q4 KV = `-ctk q4_0 -ctv q4_0` with `LLAMA_KV_EDGE=1:q8_0/q8_0` (first and last layer q8_0; opt-in env from the per-layer patch).

### 8.2 KV cache quality (8 chunks; code check = 6 generated programs)

| model | KV | prose | docs | code | code check |
|---|---|---|---|---|---|
| Qwen4 | f16 | 5.669 | 3.281 | 1.543 | |
| Qwen4 | q8/q8 | 5.654 | 3.285 | 1.542 | |
| Qwen4 | K q8 / V q4 | 5.655 | 3.288 | 1.543 | 6/6 |
| Qwen4 | q4/q4 | 5.663 | 3.286 | 1.543 | 6/6 |
| Qwen4 | adaptive q4 | 5.676 | 3.284 | 1.544 | 6/6 |
| Inkling | f16 | 6.281 | 3.237 | 1.408 | |
| Inkling | q8/q8 | 6.305 | 3.243 | 1.409 | |
| Inkling | K q8 / V q4 | 6.311 | 3.241 | 1.409 | 6/6 |
| Inkling | q4/q4 | 6.328 | 3.260 | 1.410 | 6/6 |
| Inkling | adaptive q4 | 6.305 | 3.251 | 1.410 | 6/6 |

All within the ±0.07-0.17 error of f16. q4 KV costs nothing measurable.

### 8.3 Performance over context (stage R2L / R2X / LONG / LONGR, one fresh server per ladder)

**Qwen4** (n24 ub2048 c512 adaptive q4 to 32k; 64k: n24 no cache; 124k: n25 adaptive q4 ub1024):

| depth | prefill | decode | VRAM | paused s |
|---|---|---|---|---|
| 2k | 363-440 | 10.2-21.6 | 7.60 GB | 0-1 |
| 8k | 311-342 | 10.1-10.2 | 7.62 GB | 4-7 |
| 16k | 276 | 9.8 | 7.66 GB | 18 |
| 32k | 244 | 9.6 | 7.72 GB | 43 |
| 64k (ub 2048, c0) | 213 | 9.7 | 7.90 GB | 100 |
| 64k (ub 1024, c0) | 202 | 9.5 | 7.41 GB | 75 |
| 124k | 170 | 9.0 | 7.92 GB | 185 |

With a 256-token decode (LC64) 64k decodes 17.9-19.1 (n24 k4v4 no cache, prefill 182-192); the 64-token rows above catch more pause time.
Other 64k/128k points: q8 KV n24 64k 211 / 9.5 (7.77 GB); GPU-as-cache n28 + c1250 64k 187 / 21.3; n28 + c650 128k 158 / 18.5 (7.62 GB);
K q8 / V q4 n24 124k 70 / 5.6. Device lost above ~8.05 GB (ak4v4 + c768 at 64k, q8 n26 128k, base n27 128k).

**Inkling** (n8 c256 ub1024 adaptive q4; measured before ISO showed the `-ot` 5,18,19 setup decodes ~24 at 2k-8k, so these short rows are not its best):

| depth | prefill | decode | VRAM | paused s |
|---|---|---|---|---|
| 2k | 182-216 | 19.1-19.6 | 7.69 GB | 0 |
| 8k | 150-162 | 9.6-19.2 | 7.71 GB | 20-23 |
| 16k | 143 | 9.6 | 7.75 GB | 50 |
| 32k | 111 | 18.8 | 7.94 GB | 104 |
| 64k (k4v4 n6) | 108 | 12.7 | | |
| 64k (base n8) | 42 | 8.1 | 7.83 GB | 0 |
| 128k (k4v4 n10) | 43 | | | |

### 8.4 Why "hot" decode is ~10: heat-governor pauses, not slower kernels

Every config decodes 21-27 tok/s on its first request and ~10 after. The drop is exactly the pause time:
8k at 26 tok/s = 2.5 s for 64 tokens; plus 4 s paused = 6.5 s = 9.9 tok/s, as measured. The GPU clock stays at 1145 MHz (293 of 297 busy samples).
The harness governor stops the server at 93 °C junction and resumes at 83 °C; GOVLO tests a nearer resume point (8.5).
Consequence: split, ub and flag differences only show on the first request; interactive use with idle gaps gets the cold numbers.

### 8.5 Speed round results

| experiment | result | verdict |
|---|---|---|
| split n22/c512, n23/c768, n24/c1024, n25/c1280 (SPLIT, 2 rounds) | cold 25.5-27.8 all; hot 10-17 by run order | no difference |
| ub 2048 vs 1024 at 32k (UB2) | prefill 394/356/326 vs 306/300/275 (cold/2k/8k); decode same; 7.60 GB | **+25-30 % prefill, new default** |
| Qwen4 drafters (DRAFT, 2 rounds) | none: edits 12-26, summary 12, prose 12-14; suffix: edits 51-75; DFlash2 p0.6: edits 35-45, summary 13-23; suffix+DFlash2: edits 48-72, summary 12-22; MTP 2: 12-36 | suffix+DFlash2 for chat |
| suffix+DFlash2 with ub 2048 c256 (R2D) | device lost at load | keep ub 1024 with a drafter |
| Inkling suffix (INKD) | edits 11-17 vs 10-18, prose 8.6-10 vs 10.7 | off |
| 64k GPU-as-cache n28 + 1250 MiB vs static n24 no cache (LC64, 256-token decode, 2 rounds) | cache: prefill 193-195, decode 16.6-16.7; static: 182-192, **17.9-19.1** | static split; the earlier 21.3 was a lucky 64-token run |
| Qwen4 KV type and cache, isolated (ISO) | see 8.1: q4 = q8; cache -1 tok/s at short context | no cache below 32k |
| Inkling ub 2048 (R2I) | prefill 48-228 erratic vs 171-195; VRAM 7.90-8.00 GB | keep ub 1024 |
| governor resume 83 / 88 / 91 °C (GOVLO, 2 rounds, same 896-token workload) | 9.3-9.6 tok/s wall clock for all (first run 8.2); junction overshoots to 100-103 °C anyway, one 103 °C watchdog kill | no difference: the cooling rate sets throughput |
| perf level auto vs high (PLV, 2 rounds, same workload) | auto 8.3-8.5 tok/s wall clock, decode 15-20, 25 W; high 9.2-9.6, decode 19-25.6, 28 W | high stays |
| CPU repack PR #32946 (SPEED) | no change | IQ2 weights are not repacked |
| all 40 expert layers on CPU + 3.5-5.6 GB expert cache (MOE40/EVICT) | decode 8-21 vs 29 static split; needs `--no-host` (pinned 10 GB host buffer exceeds GTT) | static split wins |
| GPU-only cache at short ctx (GCACHE): n28 c1950 vs n24 c1024 | 28.7-29.6 both; Inkling n12 c1400 12.8 | no gain at short ctx; helps 64k/128k |
| FLAGS: poll 0/100, pinning, 16 batch threads, prio 2, MTP 2 | none beyond noise; prio 2 -3 tok/s | |
| MTP in llama.cpp | off by default: nextn tensors "unused ... ignoring" | no wasted compute |

### 8.6 Strata (`~/strata-q4`, HIP gfx1012 build `build-gfx1012-hip`)

- Default: decode 6.4-6.7. Cause: with no MTP drafter loaded, the CLI still verified `--spec` rows of stale drafts every round.
  Patch `patches/strata-nodraft-t1-cli-profile.patch`: `STRATA_NODRAFT_T1=1` uses one-token windows (as the serve path does), plus
  `STRATA_VERIFY_PROFILE` stage timing. With the patch + suffix drafter: 9.6-13.2 (peak 16.5).
- GPU work ~35 ms/token, about the same as llama.cpp; the remaining "waitA" is heat-governor freeze time.
  Prefill 122-150 (rocBLAS FP16 generic kernels, host-side grouping) heats the GPU and pauses decode.
- `STRATA_EXPERT_I8`, `--pcie-frac 0`, `--pool-workers 6`: no gain. `HC_PERSIST`: memory fault. Perf level low: no pauses but 108 ms/token.
- Basalt (`jesdga95/basalt`, a Strata fork) requires NVIDIA Blackwell; not runnable here. **Parked.**

### 8.7 The n-gram/PLE table stays on the SSD

llama.cpp `--lazy-mode` auto (default; harness `--load-mode none`) maps shard 2 lazily; Strata reads it from shard 2 directly. Neither copies it to VRAM or RAM.

### 8.8 PRs looked at

Merged into q4s2: #32946, #33327. Not applicable: #24720 (unrelated history), #30594/#27861 (conflict), #30971 (CUDA/HIP single-graph offload),
stew675/llama-cpp-rdna-boosts (RDNA2-4 HIP only), Basalt (Blackwell).

### 8.9 Best flags (replaces section 3 where they differ)

```bash
# Qwen4 to 32k (decode 25.8-27.3 cold, prefill 238-458, 7.11 GB). LLAMA_KV_EDGE needs the q4k/q4s2 per-layer KV patch;
# without it, plain q4_0 KV measured the same perplexity.
LLAMA_KV_EDGE=1:q8_0/q8_0 GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 ~/llama.cpp-q4s2/build/bin/llama-server \
  -m ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --load-mode none \
  -ngl 99 -fa 1 -t 8 --n-cpu-moe 24 -b 2048 -ub 2048 -c 32768 -ctk q4_0 -ctv q4_0 -np 1
# Qwen4 chat: add a drafter, drop to ub 1024 (ub 2048 + drafter loses the device):
#   -b 1024 -ub 1024 --moe-cache-mib 512 --moe-cache-cpu-share 1.0 --jinja --spec-type ngram-suffix,draft-dflash2 \
#   -md ~/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-draft-n-max 5 --spec-draft-p-min 0.6   (edits 48-72)
# Qwen4 64k: --n-cpu-moe 24 -b 1024 -ub 1024 -c 73728 (q4 KV, no cache): prefill 182-192, decode 17.9-19.1 (256 tokens)
# Qwen4 128k: --n-cpu-moe 25 -b 1024 -ub 1024 -c 131072 + adaptive q4: prefill 170, decode 9.0 at 124k (7.92 GB)

# Inkling to 32k: unchanged from section 3 (-ot layers 5,18,19 on CPU, ub 1024, q4_0 KV): decode 24.0-24.8, prefill 133-240
```

Keep perf level high (PLV: auto is 10-13 % slower overall). Expect cold numbers only for requests after an idle gap; under continuous load
every config falls to ~9-10 tok/s overall because the GPU is paused for heat (8.4). Fixing the fans (section 7) is the remaining lever.

### 8.10 ISTA-DASLab GSQ-RCO IQ2_S with the Q8_0 n-gram table (stage GSQ, 2026-12-07)

[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): IQ2_S file (2.75 bpw) in `~/models/qwen4gsq`, file 2 = `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`.
The Unsloth IQ2_XS shard 2 was deleted for disk space; its file 2 is now a symlink to the same Q8_0 table.
q4s2, ub2048, 32k, adaptive q4 KV, no cache, perf high, 2 rounds with a 2-minute rest; ppl 8 chunks, adaptive q4 KV.

| model | CPU expert layers | cold decode | prefill | tok/s overall | VRAM | ppl prose / docs / code | code check |
|---|---|---|---|---|---|---|---|
| Unsloth UD-IQ2_XS + Q8_0 table | 24 | 23.3-27.5 | 197-391 (one 52 outlier) | 7.2-8.5 | 7.11 GB | 5.651 / 3.280 / 1.543 | 6/6 |
| GSQ-RCO IQ2_S + Q8_0 table | 25 | 22.6-25.6 | 244-478 | 9.1-9.6 | 6.83 GB | 6.069 / 3.510 / 1.595 | 6/6 |
| GSQ-RCO IQ2_S + Q8_0 table | 26 | 23.0-25.2 (one run 13-14) | 177-471 | 7.5-9.1 | 6.57 GB | (ppl run at n26) | |

- The Q8_0 table does not change the IQ2_XS quality: 5.651 / 3.280 / 1.543 vs 5.676 / 3.284 / 1.544 with the old table.
- GSQ IQ2_S is **worse** on perplexity on all three domains: +7 % prose, +7 % docs (outside the ±0.08 error), +3 % code. Its card reports task scores only for the 3-bit builds.
- It is smaller on the GPU than its card's 11.88 GB suggests relative to IQ2_XS: n25 uses 0.28 GB less than IQ2_XS n24, so n23 would fit. Speed per token is the same within noise.
- Verdict: keep Unsloth UD-IQ2_XS. GSQ IQ2_S has no speed gain and loses quality.

**Matched split, cooler limits (stage GSQ3).** The GSQ IQ2_S GPU part is 12.32 GB vs 12.63 GB for UD-IQ2_XS; its file is bigger only from the BF16 token embedding
(1.02 vs 0.29 GB, kept in RAM). Its first layers are the small low-bit ones (0.17-0.35 GB vs a flat 0.24), so n24 matches UD n24 in VRAM (7.08 vs 7.11 GB).
The 25/26 split above came from a wrong size estimate. GSQ3 waits until the junction is <= 62 °C before each run and uses the new harness limits
(pause 85 °C, resume 78 °C, kill 97 °C, 0.5 s polling; peaks 94 °C instead of 104-105 °C). 2 rounds each:

| model, split | first reply decode | tok/s overall | VRAM |
|---|---|---|---|
| UD-IQ2_XS n24 | 23.7-24.4 | 5.5-6.6 | 7.11 GB |
| GSQ IQ2_S n24 | 24.0-24.4 | 6.5-6.6 | 7.08 GB |
| GSQ IQ2_S n23 | 24.0-24.1 | 5.7-6.6 | 7.29 GB |
| UD-IQ2_XS n23 | 23.5-25.5 | 6.4-6.6 | 7.34 GB |

Same speed at every split; GSQ keeps its +3-7 % perplexity. The earlier "GSQ runs hotter" reading was run order:
with a fixed 2-minute rest, later runs started at 79-81 °C and collapsed whichever model they were (UD n23 too).
Same-session comparisons before this point used the fixed rest, so gaps of ~1 tok/s in them may carry this bias.

### 8.11 Lowering GPU watts (stage WATT, governor 85/78 °C, cool-down rest)

The 50 W cap is fixed (power1_cap min = max = default = 50 W; overdrive exposes no ranges), so only clock levers remain.
Qwen4 UD-IQ2_XS n24 ub2048 q4 KV no cache; busy W = GPU power while the server runs and the GPU is >30 % busy.

| setting | busy W | tok/s overall | paused s | peak °C | decode range | prefill first |
|---|---|---|---|---|---|---|
| perf high (2 runs) | 31.5-32.9 | **5.6-7.1** | 60-95 | 94 | 8.5-25.7 | 387-389 |
| perf auto | 27.3 | 4.5 | 119 | 94 | 6.6-14.7 | 380 |
| auto + POWER_SAVING profile | 24.7 | 4.7 | 99 | 93 | 7.4-15.2 | 343 |
| HBM capped at 680 MHz | 27.8 | 5.4 | 84 | 94 | 8.2-17.9 | 378 |
| perf low, 300 MHz shader (2 runs) | **19.5-19.6** | 4.3-4.6 | 21-33 | **85-86** | 7.3-12.3 | 146 |

- Every lower-power setting is slower overall; perf high stays the fastest even counting its pauses.
- Perf low is the coolest (peak 85-86 °C, 19.5 W), but still pauses 21-33 s at 19.5 W GPU power. The CPU, which runs 24 expert
  layers per token and shares the heatpipe, keeps adding heat. Further cuts need CPU-side limits (root: intel_pstate max_perf_pct / no_turbo) or the fans.

### 8.12 Fans working (t2smc via DKMS, t2fan-gpu mode=full, stage FANS, 2026-12-07)

`t2smc` 0.1 is installed through DKMS (`dkms status`: installed for 7.2.15; rebuilds on kernel updates) and loads at boot
(`/etc/modules-load.d/t2smc.conf`). `t2fan-gpu` reports `backend=t2smc`, fans 5450 / 5050 rpm in mode full.
Same workload, governor 85/78 °C and cool-down rest as WATT/GSQ3.

| run | tok/s overall | decode, all 5 replies | prefill | paused s | peak °C | GPU W busy |
|---|---|---|---|---|---|---|
| Qwen4 perf high, fans off (WATT, 2 runs) | 5.6-7.1 | 25.7 first, then 8.5-13.7 | 134-389 | 60-95 | 94 | 31.5-32.9 |
| **Qwen4 perf high, fans on (2 runs)** | **10.8-10.9** | **23.0-27.0** | 255-457 | 15-18 | 88-90 | 30.9 |
| Qwen4 perf auto, fans on | 8.5 | 17.4-18.1 | 224-379 | 25 | 91 | 26.4 |
| Inkling `-ot` 5,18,19 perf high, fans on (2 runs) | 5.2-6.4 | 13.1-24.7 | 107-209 | 51-81 | 89-93 | 34.4-36.1 |

- With the fans on, Qwen4 holds 26-27 tok/s decode through every reply, and sustained throughput nearly doubles.
- Inkling keeps only 3 expert layers on the CPU, so its GPU runs hotter (34-36 W), and it still pauses.
- The GPU power cap still reads 50-50 W with t2smc loaded after boot. In October (kernel 7.2.8, t2smc loaded at boot) LACT showed 20-50 W.
  Re-check after a reboot; if the range is back, `engine/linux/smc_cap_follow.py` or LACT `set_power_cap` set it without root.
