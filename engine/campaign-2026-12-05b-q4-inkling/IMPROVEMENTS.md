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
- `sudo modprobe applesmc && sudo systemctl restart t2fan-gpu` to make the fans follow the GPU.
  - Junction reached 98-103 °C in this session, and the harness paused decode.
- Persist it: `echo applesmc | sudo tee /etc/modules-load.d/applesmc.conf`.
- 50 W cap: build `t2smc` for kernel 7.2.15-310.t2.
- `sudo dnf install perf rocprofiler-sdk` for CPU and HIP profiling.
