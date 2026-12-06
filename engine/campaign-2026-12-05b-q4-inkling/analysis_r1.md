# Hardware analysis, round 1 (analyst; CPU-only analysis of the existing logs)

Analysis scripts: `/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/d7832ae3-85fc-4012-b3cc-dcfbe96ff996/scratchpad/{agg,bw,pp,tel,gg}.py`.

**GPU:** 40 CUs (rocminfo, gfx1011). At 1145 MHz: 5.86 TFLOPS FP32, 11.7 FP16, 23.4 TOPS int8.

**Reading the PROF log:** `GGML_VK_PERF_LOGGER_FREQUENCY=10` aggregates 10 graph splits per block, and Qwen4 at n24 makes 25 splits per token.

## Qwen4 decode (n24, ~57 ms/token)
- **GPU busy ~33 ms** (57-61 % in telemetry).
- **GPU idle ~24 ms:** about 12 ms of CPU expert work (181 MB/token at ~15 GB/s) plus 10-12 ms across 25 CPU/GPU hand-offs (~0.4 ms each).
- **Shader clock:** about 500 MHz in 65-75 % of decode samples at auto (21-23 W). Perf level high holds 1145 MHz and cuts GPU time to ~21-25 ms, which explains the +10-40 % in section 10.
- **Per-op GPU time:** 2,198 dispatches per token, 38.3 ms.
  - Mat-vecs: 19.1 ms. Biggest: q6_K 6.3, q8_0 3.5, q5_K GDN in-proj 3.5, experts 2.7, lm_head 1.3.
  - About 1,630 tiny ops at 7-13 µs each. Largest: RMS_NORM 2.8 ms, SCALE 2.0, SIGMOID 1.25.
- **Bandwidth:** ~2.12 GB of GPU-resident weights is read per token.
  - Over the mat-vecs alone: 111 GB/s.
  - Over GPU-busy time: 64 GB/s at auto clocks, 85-100 at perf level high.
  - Over the whole token: 37 GB/s.
  - The 147 GB/s the user saw is one q5_K 12288x2048 kernel (17.3 MB in 117 µs). lm_head reaches 328 GB/s, 83 % of peak.
- **Gap to 394 GB/s, per token:**
  - GPU idle: 24 ms.
  - Tiny dispatches: 16 ms.
  - Mat-vec inefficiency, about 10 ms:
    - ~6-8 µs fixed cost on each of 563 mat-vecs;
    - k=256 hc_up runs at 41 GB/s;
    - 8-expert mat-vec runs at 52 GB/s;
    - the 500 MHz clock.

## Qwen4 prefill (ub 1024)
- GPU ops take 3.81 s per ubatch, plus about 1.77 s of PCIe upload (5.8 GB of CPU-layer experts per ubatch, on the compute queue).
- IQ2 expert matmuls (no integer-dot path on RDNA1 Vulkan) take 39 % at 2.5-2.7 TFLOPS.
- Dense q5_K/q6_K/q8_0 take 37 % at 4-5.4 TOPS. Attention takes 4.5 %.
- The model predicts ~425 tok/s at ub 2048; measured best is 423.

## Inkling-2-Mini
- The ~50 tok/s prefill is the n2 run with VRAM overcommitted. n4 gives 134-177.
- 48 layer visits per token: ~10.3 GFLOP and 2.6-2.7 GB read per token.
- **gate_up experts:** IQ2_XXS/XS/S and IQ1_S, with no integer-dot path on RDNA1 Vulkan (40 % of FLOPs).
- **down experts:** Q2_0 (fast path) and NVFP4 (slow fallback, no native FP4). Prefill reaches 1.45-1.8 TFLOPS, likely bound by gate_up.
- **Decode** is GPU dispatch-bound (5 splits per token). Each CPU expert layer costs ~3.5 ms.

## Proposed profiling runs
- **P1.** Qwen4 decode perf logger, high vs auto clock.
- **P2.** CPU split with `perf` (not installed) or `test-backend-ops`.
- **P3.** Inkling n4 perf logger plus memory logger.
- **P4.** `test-backend-ops perf` microbenchmarks per quant type.
- **P5.** RGP trace (`MESA_VK_TRACE=rgp`).
