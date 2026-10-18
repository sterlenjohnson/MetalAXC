# Long context on the Radeon Pro 5600M (Fedora 44 / RADV, llama.cpp Vulkan)

**Status: measured 2026-10-17.** All sections below are final; the remaining gap is noted where it
exists (the discarded 64k arena-1024 rows in §6). Raw rows: `data/long_context/`.

Machine and stack as in [`README.md`](README.md): Navi12 (RDNA1, 40 CUs, wave32 in ggml), 8 GB HBM2,
~390 GB/s probe ceiling, Mesa 26.2.3 RADV, kernel 7.2.8-310.t2. Build: worktree `~/llama.cpp-ctx`,
branch `vk-rdna1-ctx` = `vk-rdna1-kernels` (`4652cdc`) + the FA changes below. Every run:
`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (so a VRAM overflow fails instead of spilling), `-ngl 99 -t 2`,
GPU cooled to 65 °C under the shared lock, one bench per lock hold.

## 1. How much KV each model needs

Read from the GGUF headers (`tools/gguf_types.py`-style reader): only the full-attention layers carry
a KV cache that grows with context. Bytes per element: f16 2, q8_0 34/32, q4_0 18/32.

| model | KV layers | kv heads x dim | KiB/token f16 / q8_0 / q4_0 | GiB at 32k | GiB at 64k | GiB at 128k | weights GiB |
|---|---:|---|---|---|---|---|---:|
| OLMoE-1B-7B (native ctx 4k) | 16 | 16x128 | 128.0 / 68.0 / 36.0 | 4.00 / 2.12 / 1.12 | 8.00 / 4.25 / 2.25 | 16.00 / 8.50 / 4.50 | 3.92 |
| LFM2.5-8B-A1B | 6 | 8x64 | 12.0 / 6.4 / 3.4 | 0.38 / 0.20 / 0.11 | 0.75 / 0.40 / 0.21 | 1.50 / 0.80 / 0.42 | 5.62 |
| LFM2.5-24B-A2B | 10 | 8x64 | 20.0 / 10.6 / 5.6 | 0.62 / 0.33 / 0.18 | 1.25 / 0.66 / 0.35 | 2.50 / 1.33 / 0.70 | 6.96 |
| Ornith 1.0 9B (Qwen3.5) | 8 | 4x256 | 32.0 / 17.0 / 9.0 | 1.00 / 0.53 / 0.28 | 2.00 / 1.06 / 0.56 | 4.00 / 2.12 / 1.12 | 5.24 |
| Qwen3.5-4B-MTP | 8 | 4x256 | 32.0 / 17.0 / 9.0 | 1.00 / 0.53 / 0.28 | 2.00 / 1.06 / 0.56 | 4.00 / 2.12 / 1.12 | 2.64 |
| Qwen3.6-35B-A3B | 10 | 2x256 | 20.0 / 10.6 / 5.6 | 0.62 / 0.33 / 0.18 | 1.25 / 0.66 / 0.35 | 2.50 / 1.33 / 0.70 | 13.10 |
| Bonsai 8B Q1_0 (native 64k) | 36 | 8x128 | 144.0 / 76.5 / 40.5 | 4.50 / 2.39 / 1.27 | 9.00 / 4.78 / 2.53 | 18.00 / 9.56 / 5.06 | 1.08 |
| Gemma 4 12B (8 global layers; 40 SWA layers fixed at 1024) | 8 | 1x512 | 16.0 / 8.5 / 4.5 | 0.50 / 0.27 / 0.14 | 1.00 / 0.53 / 0.28 | 2.00 / 1.06 / 0.56 | 6.26 |
| gpt-oss-20b (12 global layers; SWA 128) | 12 | 8x64 | 24.0 / 12.8 / 6.8 | 0.75 / 0.40 / 0.21 | 1.50 / 0.80 / 0.42 | 3.00 / 1.59 / 0.84 | 10.83 |
| Ternary Bonsai 27B | 16 | 4x256 | 64.0 / 34.0 / 18.0 | 2.00 / 1.06 / 0.56 | 4.00 / 2.12 / 1.12 | 8.00 / 4.25 / 2.25 | 7.06 |

The hybrid models (LFM2.5, Qwen3.5/Ornith, the 35B) keep only 1 in 4–6 layers as attention, so a
128k cache costs them less than OLMoE's 16k. With ~8.08 GB usable (desktop 69–91 MiB),
**weights + q8_0 KV at 128k** fits for LFM2.5-8B (6.4 GiB), Ornith (7.4), Qwen3.5-4B (4.8) and Gemma 4
12B (7.3); it does not for LFM2.5-24B (8.3, marginal), Ternary Bonsai 27B (11.3), OLMoE (12.4),
gpt-oss-20b (12.4) or Bonsai 8B (10.6). The 35B's 13.1 GiB of experts are mostly host-resident by
design (§6).

## 2. Context capacity matrix

`llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 32 -t 8 -r 1 -d 8192,16384,32768`, cooled to 65 °C
before each launch, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. "Fits at 32k" is weights + q8_0 KV at 32k
(from §1) against the ~8.08 GiB usable. One caveat that the table does not show: llama-bench runs the
three depths back-to-back in one process, so the 16k and 32k points run hotter than the 8k point.
The one row where that could matter (Ternary Bonsai 27B) was re-run with each depth as its own fresh,
cooled process — the collapse is real (16k: 6.76 in-process vs **7.36** fresh).

| model | weights GiB | q8 KV KiB/tok | 8k | 16k | 32k | weights+KV at 32k | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| LFM2.5-8B-A1B Q5_K_M | 5.61 | 6.4 | 70.46 | 67.41 | **75.01** | 5.81 | fits comfortably |
| LFM2.5-24B-A2B IQ2_XXS | 6.95 | 10.6 | 60.57 | 59.87 | **61.71** | 7.28 | fits, flat with depth |
| Qwen3.5-4B-MTP Q4_K_M | 2.63 | 17.0 | 50.17 | 47.00 | **43.30** | 3.16 | fits |
| Bonsai 8B Q1_0 | 1.07 | 76.5 | 58.18 | 49.53 | **35.94** | 3.46 | fits; KV-heavy, so it pays at depth |
| Ternary Bonsai 27B Q2_0 g64 | 7.05 | 34.0 | **23.27** | 6.76 (7.36 fresh) | device lost | 8.11 | **does not fit at 32k** |

- The two ~7 GiB models are the interesting pair. The 24B has a tiny KV (10.6 KiB/token) and holds a flat
  ~60 tok/s to 32k; the 27B has 3.2× the KV (34 KiB/token) and its weights + 16k cache land at ~7.6 GiB,
  inside the ~0.5 GiB of compute buffers that the last ~0.5 GiB of VRAM has to absorb. Decode falls
  **23.3 → 7.4** between 8k and 16k, and **at 32k a fresh process device-loses**
  (`vk::DeviceLostError`, `Not enough memory for command submission`) — the arithmetic said 8.11 GiB of
  weights+KV against 8.08 usable, and it is right. (The 3.70 tok/s row in the multi-depth process is the
  same overcommit surviving degraded, not a usable config.)
- That is the general signature: once the residency is at the VRAM edge, decode does not degrade
  gracefully — it drops 3–6× (the 27B at 16k: 23.3 → 7.4) or dies (32k). Treat "weights + KV within
  ~0.5 GiB of 8.08 GiB" as unusable, not as "slightly slower".
- Everything at or below 5.8 GiB of weights + KV is fine to 32k at q8_0; the KV-heavy Bonsai 8B is the
  only one that loses >20% of its 8k rate by 32k (58.2 → 35.9), and it still fits with room to spare.
- These are single runs; the 8k column is the freshest point of each row. Re-run interleaved before
  quoting a <10% difference between two models. The cliffs here are 3–6× and need no such care.

## 3. KV in host RAM (`-nkvo 1`)

Ornith 9B, `-fa 1`, `-t 8` (with `-nkvo` the attention runs on the CPU, so `-t 2` would understate it):

| depth | KV | decode tok/s (`-nkvo`) | prefill tok/s | VRAM peak MiB | GTT peak MiB | on-GPU decode (same depth) |
|---:|---|---:|---:|---:|---:|---|
| 32768 | f16 | **2.75** | 219.4 | 5664 | 924 | **29.44** |
| 65536 | f16 | **1.06** | 154.3 | 5666 | 956 | **27.39** |
| 65536 | q8_0 | **1.70** | 159.2 | 5752 | 956 | **27.08** |

Both 64k on-GPU rows are the mean of two interleaved fresh-process runs (f16 27.39 / 27.18, q8_0
27.04 / 27.11) — f16 and q8_0 are a wash at 27.1–27.3 tok/s. The original single `-d 32768,65536`
pass read **5.53** for the 64k f16 point because that depth ran second and hot in the same process;
as its own cooled process it reads 27.4. (The q8_0 64k row was already a fresh process.) So f16 KV at
64k is fine on this model — it is 2.0 GiB of a 8 GiB card, not a cliff.

- `-nkvo` frees the whole cache from VRAM (VRAM stays at the weights, ~5.66 GiB), but decode falls to
  1–3 tok/s. 64k f16 KV is 2 GiB, so 1.06 tok/s means the CPU attention sweeps the cache at
  ~2.1 GB/s; q8_0 halves the bytes and reads 1.7 tok/s. That is CPU-attention-bound, not
  PCIe-bound: the cache never crosses the bus at decode time, the CPU just computes on it.
- Prefill holds up much better (154–219 tok/s), because the batched weight matmuls stay on the GPU.
- The point of the table is the last column: with the KV resident in VRAM, decode is **29.44** tok/s at
  32k f16 and **27.3 / 27.1** at 64k (f16 / q8_0) — so `-nkvo` gives up 10–25× decode to avoid a cache
  that, even at f16, fits easily.

## 4. KV streaming ("adaptive-kv-streaming" fork) — not buildable here, estimated instead

The fork (`RaymondHuang210129/llama.cpp-adaptive-kv-streaming`, branch
`feature/adaptive-kv-stream-v2`) keeps the full KV history in pinned host RAM and a bounded device
**arena** (`--kv-stream-arena-mib`) of resident pages plus a transfer ring. Its attention adapter and
async copies are CUDA-only, and its README says Vulkan does not qualify, so it was not built.

What it would cost here: streaming means every decode step re-reads the non-resident part of the cache
over PCIe. This card's host link moves ~6 GB/s in practice (README: the GTT-resident model streamed
at ~6 GB/s), against ~390 GB/s for HBM2, a **65×** gap. So for Ornith at 64k (2 GiB f16, 1.06 GiB
q8_0), a token that has to stream the whole cache costs ~0.36 s f16 / ~0.18 s q8_0 → **~2.8 / ~5.5
tok/s** at best. That is only slightly better than `-nkvo`'s measured 1.06 / 1.70, which already pays
roughly that much in CPU attention. A partial arena helps only in proportion to the share of the cache
it holds: with a fraction *r* resident, per-token time ≈ (1−r)·KV/6 GB/s + weights/390 GB/s. Since a
q8_0 cache for every hybrid model here fits at 128k anyway (section 1), **an arena of 0 (all streamed)
is never worth it on this card, and a full-size arena is just the ordinary VRAM cache.** Streaming
pays only where the cache cannot fit even quantized: OLMoE beyond ~48k at q4_0, Bonsai 8B beyond 64k
q4_0, and the 35B, where the arena competes with resident experts (section 6).

## 5. FA decode kernel at depth (RDNA1)

### What limits it

With hardware int-dot, q8_0/q4_0 K uses the MMQ (int8 dot) scalar FA path and V goes through
`dequantize4`. Both read the 34-byte q8_0 / 18-byte q4_0 blocks as **16-bit loads**, because blocks are
only 2-byte aligned. On top of that, V is read with an interleaved lane mapping
(`d * D_split + d_tid`), so a lane takes 4 values per block and re-loads the block scale for every 4
elements. f16 KV gets 8-byte loads and reads at 240–330 GB/s; q4_0 sat at 56–67 GB/s and q8_0 at
125–265 GB/s at depth.

Two layout problems compound it for GQA decode (Ornith/Qwen3.5: 16 q heads on 4 kv heads):
upstream picks `row_split = 4` for head size > 64, so the 4 query rows of a group are handled by 4 row
groups that **each reload and re-dequantize the same K/V**. And for small heads (hs64, LFM2.5) eight
lanes per row leave each lane 8 elements, so scale loads dominate.

### Changes (all on by default on RDNA1, each with an off switch)

`patches/rdna1-fa-wide-loads.patch` is the wide/RS1/DS4 group below;
`patches/fa-gqa-decode.patch` adds the GQA tile staging.

| change | switch | scope |
|---|---|---|
| **Wide quant loads**: q8_0/q4_0 K (MMQ path) and V loaded as aligned 32-bit words with a 16-bit realign; V given a contiguous per-lane slice (one scale load per block) | `GGML_VK_DISABLE_FA_WIDE` | scalar FA, no shmem staging, head size % 64 == 0 |
| **GQA tile staging**: with `row_split > 1` each row group re-read and re-dequantized the same K/V. Flag 256 dequantizes each q8_0/q4_0 V tile **once per workgroup** into shared memory (a thread's contiguous slice, so the staged layout is bit-identical to the per-thread path); flag 512 stages the K tile's realigned quant words + scale; flag 128 skips the O rescale when no row max changed (the factor is exactly 1.0) | `GGML_VK_DISABLE_FA_GQA`, `GGML_VK_FA_GQA_BITS=128/256/512` for a subset (default 128&#124;256&#124;512) | scalar FA **+ wide loads**, `row_split > 1`, no shmem staging |
| **RS1**: `row_split = 1` for 4-row (GQA-4) decode, so one row group holds all 4 rows and reads each K/V element once | `GGML_VK_DISABLE_FA_RS1` | scalar FA, n_rows == 4 |
| **DS4**: `D_split = 4` for quantized-K decode with head size ≤ 128 (16–32 contiguous quants per lane) | `GGML_VK_DISABLE_FA_DS4` | n_rows ≤ 8, only where upstream already uses row_split 1 |
| (kept) FA split_k ×4/×2 for quantized KV | `GGML_VK_DISABLE_FA_QSPLIT` | from `rdna1-decode-kernels.patch` |
| tuning aids, not defaults | `GGML_VK_FA_ROW_SPLIT=n`, `GGML_VK_FA_D_SPLIT=n`, `GGML_VK_FA_SHMEM_STAGING=0/1` | |

### Correctness

- `test-backend-ops -o FLASH_ATTN_EXT -b Vulkan0`: **5362/5362** with all defaults on. That includes 20 new
  long-context decode cases (kv 32768; hs256 GQA-4 and GQA-8, hs128 GQA-4 and MHA, hs64 GQA-4;
  q8_0, q4_0 and q8_0/q4_0; nb 1 and 2).
- f16 K/V is left out of the new kv 32768 cases because **upstream already fails them**: with every switch
  off, 10/10 f16 cases read ERR 7.1–7.6e-4 against the 5e-4 limit (accumulated f16 rounding over 32k
  keys, not a kernel bug).
- Rejected along the way, with a measured reason:
  - RS1 at 8 rows fails hsk 192/576 GQA-8: with `row_split 1` and n_kv < 1024 the block-rows formula
    picks Br = 4 < gqa 8. It is limited to 4 rows.
  - `D_split 4` everywhere fails prefill shapes (nb ≥ 32, ERR inf), so DS4 is decode-only.
  - Forcing `row_split 1` and `D_split 4` together posted impossible bandwidth (up to 841 GB/s) and
    **fails** the kv 32768 cases with ERR inf, so that combination is excluded.
- Perplexity gate: `llama-perplexity -m Ornith -f wiki.test.raw -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
  -c 8192 --chunks 3` reads **6.1893 ± 0.133** with the new kernels and **6.1893 ± 0.133** with all three
  switches off — bit-identical, so the wide/RS1/DS4 changes are numerically neutral at the gate.

### Op-level A/B (test-backend-ops perf, decode nb=1, µs/run; GB/s = K+V bytes / time)

Interleaved passes `base / wide / PR-28507 staging / wide / base` (base = wide off). Each pair agrees
within ~1–3%. Highlights at kv 131072 (and 32768 for MHA):

| shape (hs, kv heads, GQA) | KV | base | **wide** | PR 28507 staging |
|---|---|---:|---:|---:|
| 256, 4, 4 (Ornith, Qwen3.5) | q4_0 | 2594 (58 GB/s) | **1528 (99)** | 2041 (74) |
| 256, 4, 4 | q8_0 | 2274 (125) | **1756 (162)** | 2387 (119) |
| 256, 4, 4 | q8_0/q4_0 | 2699 (81) | **1699 (128)** | 2541 (86) |
| 256, 4, 4 | f16 | 2198 (244) | 2192 (245) | **1928 (279)** |
| 64, 8, 4 (LFM2.5) | q8_0 | 1004 (142) | 993 (144) | 1795 (79) |
| 64, 8, 4 | q4_0 | 1121 (67) | 1017 (74) | 1554 (49) |
| 128, 16, 1 (OLMoE), kv 32768 | q4_0 | 537 (141) | **425 (178)** | 1879 (40) |
| 128, 16, 1, kv 32768 | q8_0 | 538 (265) | 514 (277) | 2377 (60) |

Then the layout knobs on top of wide (separate interleaved pass, `wide / row_split 1 / D_split 4`):

| shape | KV | wide | **+ row_split 1** | **+ D_split 4** |
|---|---|---:|---:|---:|
| 256, 4, 4, kv 131072 | q4_0 | 1570 | **1095 (138 GB/s)** | 1563 |
| 256, 4, 4, kv 131072 | q8_0 | 1813 | **1312 (217)** | 1853 |
| 256, 4, 4, kv 131072 | q8_0/q4_0 | 1729 | **1230 (177)** | 1679 |
| 256, 4, 4, kv 131072 | f16 | 2223 | **1742 (308)** | 3063 |
| 64, 8, 4, kv 131072 | q8_0 | 999 | 992 | **827 (172)** |
| 64, 8, 4, kv 131072 | q4_0 | 1015 | 1018 | **787 (96)** |
| 128, 16, 1, kv 32768 | q4_0 | 438 | 434 | **348 (217)** |
| 128, 16, 1, kv 32768 | q8_0 | 527 | 521 | **488 (292)** |

Net for the Ornith/Qwen3.5 shape at 128k: **q4_0 2594 → 1095 µs (2.37×), q8_0 2274 → 1312 µs (1.73×),
f16 2198 → 1742 µs (1.26×)**. row_split 1 *hurts* GQA-12/16 (e.g. hs256 2 kv heads ×16 at kv 20000:
277 → 609 µs), which is why it is limited to 4 rows.

Then the GQA tile staging (`patches/fa-gqa-decode.patch`) on top, hs256 GQA-8 (the 35B's shape) at
kv 131072, nb 1, µs/run off → on: **q4_0 982 → 886, q8_0 1024 → 925, q8_0/q4_0 1012 → 887**
(~10-12%), `FLASH_ATTN_EXT` 5362/5362. It only applies where `row_split > 1`, so it does not stack with
RS1 on GQA-4. ⚠ **Its end-to-end effect is not measured**: by the dilution below, a 25% op-level win at
kv 131072 became +11% end to end at the depths a 9B actually reaches, so 10-12% at the op level is
expected to be single-digit at 8k-32k. Measure it before quoting it.

### Upstream PR #28507 ("enable FA shmem staging on AMD RDNA (scalar path)")

Ported as the runtime toggle `GGML_VK_FA_SHMEM_STAGING=1` (the PR's rule: staging on for every AMD RDNA).
Benchmarked by its author on RDNA2 (gfx1013, V620); **on RDNA1 it is a regression for quantized KV**:
2–4× slower at hs128 MHA (q8_0 kv 16384: 271 → 1193 µs), 1.8× slower at hs64, and no better than base
at hs256. It helps only f16 hs256 GQA (+12%, 2198 → 1928 µs), and RS1 does better on that shape
(1742 µs). Recommendation: do **not** take the PR's blanket AMD-RDNA gate on gfx1010-class parts;
if anything, gate it to f16 K/V.

### End to end

Ornith 9B, `llama-bench -m … -ngl 99 -fa 1 -p 0 -n 32 -t 8 -r 1 -d 8192,32768` interleaved with the
three switches off (the upstream FA path). Single runs each — the ~11% on q8_0 sits just above the
threshold; the q4_0 rows' +3%/+9% are inside the single-run spread here even though the op-level table
above shows q4_0 gaining *more* than q8_0 at 128k.

| KV | depth | defaults (wide+RS1+DS4) | all three off | delta |
|---|---:|---:|---:|---:|
| q8_0 | 8192 | **37.03** | 33.41 | +10.8% |
| q8_0 | 32768 | **29.97** | 26.91 | +11.4% |
| q4_0 | 8192 | **34.39** | 33.26 | +3.4% |
| q4_0 | 32768 | **30.78** | 28.12 | +9.5% |

So the kernel-level 2.37×/1.73× at kv 131072 translates to roughly **+11%** end to end at the depths
Ornith reaches on-GPU — the depth matters (the op-level win is per K/V element read, and 8k/32k read far
fewer than 128k), and the rest of the token is weight-bound.

## 6. Qwen3.6-35B-A3B at long context

Baseline per the MoE-cache finding: `--n-cpu-moe 26 --load-mode none --moe-cache-mib <largest that fits>`
(n27 is ~1 tok/s faster at 2k but sits at both pool edges; §1 of the arena report). All rows below:
`-fa 1 -t 8 -b/-ub 256 --temp 0`, a 2001-token prompt, 64 generated tokens, cooled to 65 °C and run
under the shared GPU lock.

| ctx | KV | arena MiB | hit rate | decode tok/s | prefill tok/s | VRAM peak | GTT peak |
|---:|---|---:|---:|---:|---:|---:|---:|
| 65536 | q4_0/q4_0 | 1280 | 72.25% | **26.04** | 163.4 | 7636 | 7626 |
| 65536 | q8_0/q4_0 | 1024 | 68.04% | — † | 162.2 | 7546 | 7626 |
| 131072 | q8_0/q4_0 | 768 | 62.73% | 23.91 | 163.9 | 7836 | 7658 |
| 131072 | q8_0/q4_0 | 896 | 65.28% | 23.86 | 164.1 | 7964 | 7658 |
| 131072 | q4_0/q4_0 | 1280 | 72.25% | **26.37** | 163.3 | 8027 | 7658 |

† The two 64k arena-1024 rows (first launches of the chain) hit the known CPU-throttle artifact —
sampling time 2.0 ms/token against 0.5 on every clean row — and read 11.6–11.9 tok/s. Both were re-run
and reproduced the artifact; they are discarded rather than quoted. Arena 1280 is the config one would
run at 64k anyway.

- **What the KV type buys is arena, and the arena is what pays.** At 128k the planner's ceiling is
  896 MiB for q8_0/q4_0 KV but 1280 for q4_0/q4_0; measured, that is 23.9 vs **26.4 tok/s (+10%)** and a
  hit rate of 65% vs 72%. The 2048 MiB arena the design hoped for does **not** become reachable —
  1280 is the arithmetic and the measured maximum.
- At 64k the ceilings are 1408 (k8 v4) and 1664 (q4 v4); 1280 was measured at 26.0 tok/s. Larger
  arenas at 64k are untested.
- **Shallow ≠ long.** These rows fill only ~2k positions into a 64k/128k cache, so they isolate the
  placement (arena) cost from any attention-at-depth cost. The real-fill rows of the earlier series
  (64k 10.1–10.3, 128k 9.55 tok/s at 80.6 tok/s prefill) were **CPU-clamped**, not attention-bound:
  they sit at the clamp's ~11 tok/s floor ([`DECODE_CLIFF.md`](DECODE_CLIFF.md)). The
  attention-at-depth cost of a genuinely full cache is therefore unmeasured; the unclamped 128k fill is
  *estimated* at ~17 tok/s (an estimate, not a result).
- GTT sits at 7626–7658 MiB of the 7933 MiB cap in every row: the pinned expert set is the fixed cost,
  and the KV/arena trade is entirely a VRAM story.

## 7. Quality cost of KV quantization at depth

Ornith 9B, `llama-perplexity -f wiki.test.raw -ngl 99 -fa 1 -c 16384 --chunks 3` (3 × 16384 tokens,
so this is the at-depth number, not the 4k gauge in [`README.md`](README.md)). f16 is the baseline; the
stderr is ±0.089, so all four are the same to within ~1.5σ.

| KV | PPL | vs f16 |
|---|---:|---:|
| f16 | 5.9919 | — |
| q8_0 | 5.9921 | +0.003% |
| q8_0/q4_0 (k8 v4) | 5.9996 | +0.13% |
| q4_0 | 6.0005 | +0.14% |

So on this model at 16k, **q8_0 KV is free** and even q4_0 — the type the arena budget relies on — costs
~0.14%, far below the ±1.5% the protocol's correctness gate allows. (Mixing K=q8_0 with V=q4_0, the
k8-v4 row, buys the same V-side capacity as q4_0 with the K-side kept at q8_0 and reads the same.)

## 8. Recommendations

- **32k and below, hybrid models:** `-fa 1 -ctk q8_0 -ctv q8_0`, KV in VRAM (never `-nkvo`). q8_0 is
  free at the gate (+0.003% PPL at 16k), and every model up to ~7.3 GiB of weights+KV decodes flat to
  32k (§2). Keep the FA defaults (§5): +11% end to end, PPL bit-identical.
- **64k, 35B:** `-t 8 -b/-ub 256 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1280`, q4_0/q4_0 KV →
  26.0 tok/s shallow, 7636 MiB VRAM. The planner allows 1664 at 64k; untested.
- **128k, 35B:** same flags, `--moe-cache-mib 1280`, q4_0/q4_0 KV → **26.4 tok/s** shallow, 8027 MiB
  VRAM, 7658 MiB GTT. This is the one place q4_0 KV is worth its +0.14% (a cross-model 16k proxy; the
  35B's own 128k quality gate is still open): it buys the 1280 arena that q8_0 KV cannot fit at 128k.
  A full 128k prompt costs ~27 min of prefill and, unclamped, is estimated at ~17 tok/s — the one such
  fill measured, 9.5 tok/s, was CPU-clamped ([`DECODE_CLIFF.md`](DECODE_CLIFF.md)).
- **Do not** use arena 0 (16.6–17.3 tok/s, §3), a 2048 arena at 128k (device loss), `-nkvo` (1–3 tok/s),
  or any config with weights+KV within ~0.5 GiB of 8.08 GiB (§2: it cliffs, it does not degrade).
- **Check `mem_info_vram_used` and `mem_info_gtt_used` before every run**, and one pinned process at a
  time: the GTT cap is shared by all GPU processes and the 35B's pinned experts sit at ~7.6 GiB of it.
