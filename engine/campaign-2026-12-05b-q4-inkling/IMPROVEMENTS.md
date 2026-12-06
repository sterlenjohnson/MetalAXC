# Qwen4-35B-A3B vs Inkling-2-Mini on the 5600M: Vulkan vs ROCm/HIP, RDNA1 patches, hardware (2026-12-05 21:12 to 2026-12-06 07:12)

Machine and engine facts: `STATE.md`. Research: `research_r1.md`. Analysis: `analysis_r1.md`. Ideas: `ideas_r1.md`.
The harness, `results.csv` and logs are shared with `../campaign-2026-12-05-qwen4/harness`.

## 1. Summary
(filled at the end)

## 2. Performance over context

## 3. Best flags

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

## 6. Negative results

## 7. Open items (need the user)
- `sudo modprobe applesmc && sudo systemctl restart t2fan-gpu` to make the fans follow the GPU.
  - Junction reached 98-103 °C in this session, and the harness paused decode.
- Persist it: `echo applesmc | sudo tee /etc/modules-load.d/applesmc.conf`.
- 50 W cap: build `t2smc` for kernel 7.2.15-310.t2.
- `sudo dnf install perf rocprofiler-sdk` for CPU and HIP profiling.
