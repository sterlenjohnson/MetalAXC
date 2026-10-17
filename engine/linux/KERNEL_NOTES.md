# RDNA1 (Radeon Pro 5600M, RADV) Vulkan kernel notes (2026-10-16)

Machine: 2019 MBP 16", Fedora 44, kernel 7.2.8-310.t2, Mesa 26.2.3 RADV (`NAVI12`, wave32 in ggml,
hardware dot4 i8 `integerDotProduct4x8BitPackedSignedAccelerated = true`, 40 CUs).
llama.cpp upstream `2a667032dc` + `p021-heads-first.patch`, branch `vk-rdna1-kernels` in `~/llama.cpp`:

| commit | content | exported as |
|---|---|---|
| `a3c6787` | p021 heads-first (unchanged, now committed) | `patches/p021-heads-first.patch` |
| `90dde58` | Q1_0 int-dot mat-vec, Q2_0/Q4_0 lane-per-block MMVQ, FA split_k for quantized KV | `patches/rdna1-decode-kernels.patch` |
| `4652cdc` | test-backend-ops perf shapes (decode mat-vec, FA decode) | `patches/rdna1-test-backend-ops-perf-shapes.patch` |

Apply on upstream in that order. Verified: all three apply cleanly to a clean `2a66703` worktree and reproduce the branch tip (`4652cdc`) byte-for-byte.
All runs: `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, `-ngl 99 -t 2`. Every end-to-end A/B table and
perplexity below was measured **after 15:19** (GPU-aware fan control), with the same binary and the
env switch as the only change. The per-op profiles, the rows-per-workgroup sweeps and the roofline
table are single `-n 16` perf-logger runs, mostly from before 15:19: use them for ratios and op
shares, not absolute speed.

## Switches (all new paths default ON)

| env | reverts |
|---|---|
| `GGML_VK_DISABLE_Q1_0_MMVQ` | Q1_0 back to the upstream float DMMV |
| `GGML_VK_DISABLE_Q2_0_MMVQ_T` | Q2_0 back to the upstream `mul_mat_vecq` Q2_0 path |
| `GGML_VK_DISABLE_Q4_0_MMVQ_T` | Q4_0 back to the upstream `mul_mat_vecq` Q4_0 path |
| `GGML_VK_DISABLE_FA_QSPLIT` | FA split_k back to the upstream occupancy target |
| `GGML_VK_FA_SPLIT_K_MULT=<n>` | (tuning aid) force the FA split_k multiplier |

## Scope: the FA change is gated, the three mat-vec kernels are not

The flash-attention change only fires where it was tuned: `vendor_id == AMD &&
architecture == AMD_RDNA1 && quantized K && N <= 8`. **The three mat-vec kernels have no such gate.**
`ggml_vk_get_dequantize_mul_mat_vec(_id)` returns `pipeline_mmvq_q2_0t_f32` / `pipeline_mmvq_q4_0t_f32`
for any device that reaches the `b_type == Q8_1` branch with `a_type` Q2_0 / Q4_0, and
`ggml_vk_should_use_mmvq` now returns true for Q1_0 for every vendor. So an NVIDIA, Intel or
RDNA2/3/4 build that applies this patch silently replaces upstream's MMVQ (well tested on those
targets) with the RDNA1-tuned lane-per-block variants.

They should be correct there — the q8_1 order a kernel needs is selected from the same `src0->type`
that selects the kernel, and the preallocated `y` reuse is keyed on the pipeline
(`prealloc_y_last_pipeline_used`), which is why those lines change — but they are only *tuned* on
RDNA1. Gate them on AMD (or `AMD_RDNA1`) before offering the patch outside this machine.

## 1. Roofline

- **Streaming read ceiling** (`engine/bandwidth-probe/vk_bw.cpp` rebuilt for Linux, 1 GiB, one
  dispatch, GPU timestamps): **390-392 GB/s** for wg 32/64 (384-388 for 128/256), host-timed
  submit-to-fence ~367 GB/s. Spec is ~394 GB/s, so RADV reaches ~99% of it in a single burst.
- Dispatch cost: 1000 trivial dispatches with a barrier 3.2 us each, 0.04 us without.
- Best simple ggml kernels (test-backend-ops perf, 4096x14336): f32 mat-vec 323 GB/s, f16 296 GB/s.
- Best in-graph mat-vec seen: **373 GB/s** (Q2_0 lm_head 248320x5120 with the new kernel).

Decode efficiency before this work (per-op perf logger, `-p 0 -n 16`, weight bytes of all
mat-vec / mat-vec-id ops per token; logger inserts a drain per op so small ops are inflated):

| model | tg (tok/s) | mat-vec bytes/token | mat-vec time | kernel GB/s | weakest type |
|---|---:|---:|---:|---:|---|
| Bonsai 8B Q1_0 | 42 | 1064 MB | 18.7 ms | **57** | q1_0 57 (ALU-bound float DMMV) |
| Ternary Bonsai 27B Q2_0 | 18 | 7206 MB | 35.8 ms | **202** | q2_0 202 |
| LFM2.5-24B IQ2_XXS | 83 | 895 MB | 7.4 ms | 121 | iq2_xxs 89, iq3_xxs 122 |
| Gemma 4 12B QAT (Q4_0) | 26 | 6697 MB | 26.7-28.8 ms | 233-251 | q4_0 |
| OLMoE Q4_K_M | 146 | 740 MB | 3.5 ms | 214 | q4_K 200 (small 2048x2048 tensors) |
| LFM2.5-8B Q5_K_M | 95 | 1222 MB | 5.1 ms | 240 | q5_K 230 |
| Ornith 9B Q4_K_M | 35 | 5042 MB | 18.8 ms | **268** | q4_K 258, q6_K 286 |

So Q4_K/Q5_K/Q6_K are already at 65-75% of the ceiling in-graph (the macOS "Q4_K is
dequant-bound at ~190" does not hold on RADV: 12288x4096 Q4_K runs at 276 GB/s in-graph), and the
big gaps were Q1_0 (15%), IQ2_XXS (23%), Q2_0 (52%) and Q4_0 (60%). Of those only IQ2_XXS is still
open; section 8.1 re-measures it (and the rest of its family) per op.

Note: test-backend-ops `perf` numbers run 15-30% *below* the same shape in-graph on this card, and
some shapes are pathologically slow there on random runs (e.g. q2_0/q1_0 m=1024 k=5120 at 330-400 us
every run, m=6144 k=5120 at 640 us on some runs; in-graph the same shapes take 8-30 us). GTT usage did
not move during those runs. Use perf mode for relative A/B only and confirm in-graph.

## 2. Ranked opportunities (as measured, before coding)

1. **Q1_0 mat-vec** (Bonsai 8B): 57 GB/s, 87% of GPU time. Potential ~2x+ decode. Done.
2. **Q2_0 mat-vec** (27B): 202 GB/s, 78% of GPU time. Potential ~+40%. Done.
3. **Q4_0 mat-vec** (Gemma QAT): ~240 GB/s, 81% of GPU time. Potential ~+25%. Done.
4. **FA decode with q8_0 KV at depth**: OLMoE 16k, FLASH_ATTN_EXT 409 us/layer for 72.4 MB =
   177 GB/s, 48% of GPU time. Done (isolated win, end-to-end marginal).
5. IQ2/IQ3 family (LFM2.5-24B, Qwen3.6-35B): 71-124 GB/s, **60.7% of the 24B's GPU time**, no
   int8 path for these types. Not started (time). Re-measured as section 8.1, which also corrects
   the type list - the 35B runs mostly on IQ2_S and IQ3_S, not IQ3_XXS.
6. Q4_K/Q5_K/Q6_K: 230-290 GB/s; <=20% left on the kernels. Not worth it now.
7. Non-FA p021_mr/nc_mr port: deprioritised; FA + q8 KV is the depth path on RADV and the
   heads-first half already removed the collapse.

## 3. Changes

### 3.1 Q1_0 integer-dot mat-vec (`mul_mat_vecq_q1_0.comp`)

Upstream has no Q1_0 MMVQ; the float DMMV does byte loads and a select per weight (ALU-bound,
~840 GFLOPS). New path: B quantized to q8_1 in **bit-plane order** (`quantize_q8_1` `Q1T`: word j of
each 32-block holds activations j, j+8, j+16, j+24; amax/sum are order-free), so a 32-bit word of
Q1_0 bits dots as `dot4((bits >> j) & 0x01010101, qs[j])`, j=0..7, with
`w*b = d_a * (2*d_b*isum - s_b)`. One lane per q8_1 block, 4 rows per workgroup reuse B registers.
Routed for every k (`ggml_vk_should_use_mmvq` returns true for Q1_0).

- In-graph (per-op logger) 12288x4096: 119.6 -> 37.2 us; lm_head 151669x4096: 1444 -> 373 us;
  all Q1_0 mat-vec 18.7 -> 6.1 ms/token (57 -> 174 GB/s).
- test-backend-ops perf 12288x4096: 136.9 -> 43.6-53 us (51.7 -> 133-162 GB/s).
- End-to-end, `-fa 0 -p 512 -n 128 -ub 512 -r 3`, order base/new/new/base, cooled to 65 C:

| run | pp512 reps | tg128 reps | temp |
|---|---|---|---|
| base | 359.25 358.67 354.44 | 43.80 43.20 42.67 | 65->87 C |
| new | 363.30 357.22 356.47 | **102.50 104.40 104.67** | 65->82 C |
| new | 363.29 357.93 357.02 | **102.08 104.04 105.55** | 65->81 C |
| base | 363.66 358.53 357.77 | 42.96 40.10 40.15 | 65->86 C |

  **Decode 42.2 -> 103.9 tok/s (2.46x).** Prefill unchanged (uses MMQ, not this kernel).
- Correctness: test-backend-ops `MUL_MAT`/`MUL_MAT_ID` q1_0 140/140; full `MUL_MAT,MUL_MAT_ID`
  3214/3214. PPL (wikitext, `-c 512 --chunks 20 -ub 1`): base 15.0784, new **15.0730** (-0.036%).
  Greedy `--temp 0 -n 48` text identical on a short prompt (not byte-identical in general: B is now
  quantized to int8 where upstream used f32).

### 3.2 Q2_0 lane-per-block MMVQ (`mul_mat_vecq_q2_0t.comp`)

Upstream Q2_0 already uses an int-dot MMVQ on AMD (k >= 2048; **the README's "Q2_0 has no
integer-dot kernel on RADV" is wrong**; it is 1.67x faster than the DMMV in isolation), but it
unpacks 2-bit pairs into bytes (~5 ops per 4 weights), reloads B per 16 weights and does 2 rows per
workgroup. New: B in **stride-4 order** (`Q2T`: word 4g+t holds activations 16g+t+4i), so each
4 weights is `dot4((bits >> 2t) & 0x03030303, qs[4g+t])`; one lane per q8_1 block (so k = 5120
splits evenly over 32 lanes; a lane-per-64-weight-block version lost on k=5120), 2 rows per
workgroup (in-graph sweep: rows 1 21.9, 2 24.5, 4 23.0 tok/s).

- In-graph: 17408x5120 118.5 -> 75.3 us (212 -> 333 GB/s); lm_head 1706 -> 959 us (373 GB/s);
  all Q2_0 mat-vec 35.8 -> 23.5 ms/token (202 -> 306 GB/s).
- test-backend-ops perf (same run): 17408x5120 145.6 -> 105.7 us, 12288x4096 87.4 -> 62.6 us.
- End-to-end, `-fa 0 -p 512 -n 128 -ub 256 -r 3`:

| run | pp512 reps | tg128 reps | temp |
|---|---|---|---|
| base | 125.10 124.32 124.42 | 19.79 19.28 18.94 | 65->90 C |
| new | 119.58 113.23 122.87 | **26.35 25.17 25.30** | 65->92 C |
| new | 121.58 126.37 125.76 | **27.18 26.56 26.05** | 65->90 C |
| base | 125.09 124.99 124.10 | 19.60 18.94 18.90 | 65->92 C |

  **Decode 19.25 -> 26.1 tok/s (+36%).** Prefill unchanged within noise.
- Correctness: q2_0 MUL_MAT/MUL_MAT_ID 140/140 (n = 1..8 and MUL_MAT_ID covered). PPL
  (`--chunks 10 -ub 1`): base 12.2231, new **12.2218** (-0.011%).

### 3.3 Q4_0 lane-per-block MMVQ (`mul_mat_vecq_q4_0t.comp`)

Upstream Q4_0 MMVQ: 8 weights per lane per iteration and `rm_stdq_int = 1` row per workgroup on RDNA
(only GCN gets 4), so every 8 weights pay a fresh B load, an f16 scale load and the scale math. New:
one lane per 32-weight block (natural q8_1 order: low nibbles of word w vs B word w, high nibbles vs
B word 4+w), 2 rows per workgroup (in-graph: rows 1 30.3, 2 31.4, 4 27.7 tok/s).

- In-graph: 15360x3840 127.1 -> 96.5 us (261 -> 344 GB/s); lm_head 262144x3840 2304 -> 1529 us
  (370 GB/s); all Q4_0 mat-vec 26.7 -> 20.8 ms/token (251 -> 322 GB/s).
- End-to-end, Gemma 4 12B QAT UD-Q4_K_XL, `-fa 0 -p 512 -n 128 -ub 512 -r 3`:

| run | pp512 reps | tg128 reps | temp |
|---|---|---|---|
| base | 318.51 316.58 311.10 | 26.29 25.56 25.15 | 65->86 C |
| new | 319.73 315.92 311.62 | **34.74 34.75 34.38** | 65->85 C |
| new | 321.64 313.66 312.56 | **35.23 34.72 34.68** | 65->85 C |
| base | 319.36 315.36 310.98 | 26.41 25.77 25.09 | 65->87 C |

  **Decode 25.7 -> 34.75 tok/s (+35%).**
- Correctness: q4_0 MUL_MAT/MUL_MAT_ID 176/176; full suite above. **Perplexity is not a usable gate
  on this model**: Gemma 4 12B IT on raw wikitext sits at PPL ~285 (`-ub 1`, 20 chunks) and is
  numerically chaotic: float DMMV (`GGML_VK_DISABLE_MMVQ=1`) **284.83**, upstream int-dot MMVQ
  **287.14** (+0.81%), new **280.90** (-1.38%); per-chunk values swing +-5% between paths. Against
  the float-path logits (`--kl-divergence`, 4 chunks): upstream MMVQ mean KLD 0.156, same-top 89.5%;
  new mean KLD **0.101**, same-top **90.9%**. So the new kernel is *closer* to the float reference
  than upstream's int-dot path, but neither int-dot path meets a 0.1% PPL gate on this model. (The
  KLD base file reproduces a different base PPL than the base run printed, 163.8 vs 186.7, so treat
  the absolute KLD as approximate; both runs used the same base file.)
  This is a pre-existing int-dot (q8_1 activation) sensitivity on Gemma, not introduced here.

### 3.4 FA decode split_k for quantized KV (RDNA1)

OLMoE `-fa 1 -ctk q8_0 -ctv q8_0`, 16k, cooled single run with the per-op logger:
FLASH_ATTN_EXT 16 x 408.8 us = 6.54 ms/token for 72.4 MB/layer = **177 GB/s** (floor at 390 GB/s:
2.97 ms). Upstream targets 2 workgroups per CU; with 16 heads and no GQA that is 80 workgroups of
4 waves, ~4 waves/SIMD, and the q8_0 dequant path is latency-bound there (f16 KV at 16k already reads
at ~310 GB/s). New: on AMD RDNA1, quantized K and N <= 8, the split target is x4 (no GQA) or x2 (GQA).

- test-backend-ops perf (multiplier sweep 1/2/4/8, then interleaved off/on/off/on):
  hs128 nh16 q8_0 kv16384: 382.2 / 368.8 -> **277.7 / 270.2 us** (-27%); kv8192 194.4 -> 162.6/154.4;
  GQA-4 (nh4 x4) kv16384 225.8 / 216.6 -> 192.5 / 188.1 (-14%); GQA-4 kv8192 flat.
  f16 KV is excluded: more split hurts it (GQA-4 kv16384 139 -> 147/155/192 us at x2/x4/x8).
- End-to-end, `-p 0 -n 64 -d 8192,16384 -r 3`:

| run | d8192 reps | d16384 reps | temp |
|---|---|---|---|
| base | 120.31 118.55 126.02 | 90.65 93.95 91.87 | 65->85 C |
| new | 117.18 115.67 117.04 | 96.01 96.00 95.59 | 66->86 C |
| new | 104.39 112.25 116.79 | 95.95 95.41 94.52 | 65->87 C |
| base | 118.95 111.00 105.11 | 80.95 92.01 79.60 | 65->88 C |

  d16384: 88.2 -> 95.6 (+4% vs the first base, +13% vs the second); d8192: no gain. **Below the 8%
  bar end-to-end; counts only as the isolated -27% op win.** It is also tighter run to run.
- Correctness: FLASH_ATTN_EXT 5332/5332. PPL OLMoE `-fa 1 -ctk q8_0 -ctv q8_0 -ub 1`: 11.3707 ->
  11.3761 (+0.047%, split order only).
- Answer to "60 vs ~100 tok/s at 16k": with the GPU-aware fans and a cooled start, upstream reads
  84-94 tok/s, not 60; the old 60 was heat. What remains is the FA kernel at ~180 GB/s on q8_0
  (6.5 ms of ~13.6 ms GPU time), of which this change recovers about a quarter.

## 4. Rejected / not done

- Q1_0 first version (generic `mul_mat_vecq` + per-lane B byte transpose): 2.6x over DMMV in perf
  mode but the 48-op transpose per B block cost ~25%; moving the transpose into the quantize shader
  and dropping it was +10% in perf mode, 0 in-graph beyond that. A lane-per-128-weight variant was
  equal to lane-per-32 in-graph; kept the simpler one.
- Q2_0 lane-per-64-weight block: +40% on k=4096/12288/17408 but -15% on k=5120 (80 blocks over 32
  lanes = 3 uneven iterations). Replaced by lane-per-q8_1-block.
- Larger workgroups (`DMMV_WG_SIZE_LARGE`, 128 lanes) for q1_0/q2_0/q4_K MMVQ on RDNA1: worse or flat.
- Rows per workgroup 8: worse than 2-4 for all three new kernels.
- IQ2_XXS/IQ3_XXS MMVQ, Q4_K restructure, p021_mr/nc_mr: not started (see ranking).

## 5. Contradictions with README / RESULTS

- README: "Q2_0's RADV decode uses no integer-dot kernel". Upstream does route Q2_0 decode to
  `mul_mat_vec_q2_0_q8_1` on AMD for k >= 2048 (it was ~200 GB/s, not ALU-starved floats).
- README LFM2.5-24B IQ2_XXS 411 / 38.5 tok/s. Today, same flags, cooled, `-r 3`: pp512 613.1 604.4
  604.5, tg128 **100.6 100.9 101.0** (this branch does not touch any type that model uses).
  Likely the old run spilled to GTT with the desktop on the dGPU (6.95 GiB model).
- Idle VRAM is now 91 MiB, not ~1.05-1.4 GB (desktop off the dGPU).
- The coordinator's "27B 18.3 -> 28.6 from the fans alone" was measured on build `66ee501`, which
  already has the Q2_0 kernel on by default; with it switched off the 27B decodes 18.9-19.8 here
  after 15:19.
- RESULTS.md's "Q4_K is dequant-bound at ~190 GB/s": on RADV in-graph Q4_K is 258-276 GB/s.
- IQ2_XXS perplexity gap (14.45 vs 14.21 with int dot off): none of these changes touch IQ2_XXS or
  the generic q8_1 quantizer (the Q1T/Q2T variants are only selected for Q1_0/Q2_0 mat-vec).

## 6. Reproduce

```bash
cd ~/llama.cpp && git checkout vk-rdna1-kernels
cmake -S . -B build-vulkan -DLLAMA_BUILD_TESTS=ON && cmake --build build-vulkan -j12
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
./build-vulkan/bin/test-backend-ops -o MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT -b Vulkan0
./build-vulkan/bin/test-backend-ops perf -o MUL_MAT -b Vulkan0 -p 'type_a=q2_0,type_b=f32,m=17408,n=1,k=5120,bs=\[1,1\]'
GGML_VK_DISABLE_Q2_0_MMVQ_T=1 ./build-vulkan/bin/test-backend-ops perf ...   # baseline
llama-bench -m ~/models/Ternary-Bonsai-27B-Q2_g64.gguf -ngl 99 -fa 0 -t 2 -p 512 -n 128 -ub 256 -r 3
```

## 7. Independent re-check (2026-10-16, later the same evening)

A second pass on the same RDNA1 build (`66ee501`), protocol flags
`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2 -r 3 -dev Vulkan0`, cooled to <= 60 C before each
run, one run per arm, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`:

| arm | kernel off | kernel on | this document |
|---|---:|---:|---|
| Bonsai 8B Q1_0 (`GGML_VK_DISABLE_Q1_0_MMVQ`) | 44.99 +- 0.23 | 105.19 +- 1.08 | 42.2 -> 103.9 (2.46x) |
| Ternary Bonsai 27B Q2_0 (`GGML_VK_DISABLE_Q2_0_MMVQ_T`) | 20.05 +- 0.57 | 27.75 +- 0.54 | 19.25 -> 26.1 (+36%) |
| Gemma 4 12B QAT (`GGML_VK_DISABLE_Q4_0_MMVQ_T`) | 26.50 +- 0.50 | 36.15 +- 0.31 | 25.7 -> 34.75 (+35%) |
| LFM2.5-24B IQ2_XXS (no kernel here touches it) | - | 619.5 / 101.0 | 613.1 604.4 604.5 / 100.6 100.9 101.0 |

Every claim reproduces inside this machine's noise. The 27B's *off* arm reading ~20 rather than 18.3
also confirms the fan/kernel split in section 3.2: with the fans fixed and the kernel disabled the 27B
is already at ~20, so the fans are worth ~18.3 -> ~20 and the kernel the rest. The `+-` figures are
llama-bench's within-process values and do not cover run-to-run drift.

## 8. What is left, measured (2026-10-16, later still)

A fresh hunt for kernel headroom after sections 3-4, on the same `66ee501` build. Two per-op
profiles with `GGML_VK_PERF_LOGGER=1`, reduced per token by [`../profile_ops.py`](../profile_ops.py)
into `data/profile_ops_24b.csv` and `data/profile_ops_35b.csv`:

```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 GGML_VK_PERF_LOGGER=1 \
  llama-bench -m <model> -ngl 99 -fa 0 -p 0 -n 128 -b 512 -ub 512 -t 2 -r 1 [--ncmoe 20]
```

The logger drains the queue after every op to read its timestamps, so a logged run is far slower
than an unlogged one (24B 81.0 vs 101.0 tok/s; 35B 4.31 vs ~10.1, because the drain destroys the
CPU/GPU overlap) and the GB/s below are floors, not throughput. Use them to rank ops, not to quote.

### 8.1 The IQ2/IQ3 family is the last type family with no int8 mat-vec - and the 35B is full of it

Section 2's item 5 named IQ2_XXS and IQ3_XXS. Read out of the GGUFs, the gap is the whole IQ2/IQ3
family, and the 35B - the model that matters most here - is dominated by two members it did not name:

| model | biggest types (share of file) | gets the int8 mat-vec path? |
|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_XXS | IQ2_S 47.7%, IQ3_S 32.0%, Q6_K 14.1%, IQ4_XS 3.0% | IQ2_S/IQ3_S **no**; Q6_K/IQ4_XS yes |
| LFM2.5-24B-A2B UD-IQ2_XXS | IQ2_XXS 51.8%, IQ3_XXS 37.2%, IQ2_S 3.5%, IQ4_XS 2.9% | IQ2_XXS/IQ3_XXS/IQ2_S **no** |
| every other model here | Q4_K/Q5_K/Q6_K, Q4_0, Q2_0, Q1_0, MXFP4, f16 | yes |

The `b_type == Q8_1` switch in `ggml_vk_get_dequantize_mul_mat_vec` admits exactly Q2_0, Q4_0,
Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M and IQ4_XS; every other
type falls through to `return nullptr` and runs the *float* `mul_mat_vec_<type>` shader instead.
The five IQ2/IQ3 types are the only ones holding a float mat-vec shader that are absent from that
list, and `mul_mat_vecq_funcs.glsl` has no `mmvq_dot_product` for them (IQ1_S/IQ1_M/IQ4_XS do have
one). Nothing vendor-gated about it - the omission is the same everywhere.

Those ops are **60.7% of the 24B's GPU time**, at a third to a half of what the int8 types reach:

| op (24B, per token) | us | share | GB/s |
|---|---:|---:|---:|
| MUL_MAT_ID_VEC iq2_xxs m=1536 n=4 k=2048 n_expert=64 | 2503 | 26.2% | 93.3 |
| MUL_MAT_ID_VEC iq3_xxs m=2048 n=4 k=1536 n_expert=64 | 1422 | 14.9% | 122.0 |
| MUL_MAT_VEC iq2_xxs m=6144 n=1 k=2048 | 1052 | 11.0% | 92.5 |
| MUL_MAT_VEC iq2_xxs m=2048 n=1 k=2048 | 454 | 4.7% | 71.5 |
| MUL_MAT_ID_VEC iq2_s m=1536 n=4 k=2048 n_expert=64 | 158 | 1.7% | 101.9 |
| *same run, same file, int8 path:* | | | |
| MUL_MAT_VEC q4_K m=128000 n=1 k=2048 (lm_head) | 489 | 5.1% | **301.8** |
| MUL_MAT_VEC q5_K m=11776 n=1 k=2048 | 318 | 3.3% | **208.4** |
| MUL_MAT_VEC q5_K m=2048 n=1 k=2048 | 175 | 1.8% | **164.4** |
| MUL_MAT_ADD MUL_MAT_VEC q6_K m=2048 n=1 k=11776 | 154 | 1.6% | **257.6** |
| MUL_MAT_ID_VEC iq4_xs m=2048 n=4 k=1536 (has a kernel, but k<2048 gates it off) | 88 | 0.9% | 152.2 |

At the one shape where a float IQ type and an int8 type can be compared directly (m=2048 n=1
k=2048) the float path runs at **71.5 GB/s** and the int8 path at **164.4 GB/s**. IQ2_XXS reads
0.258 B/weight against Q5_K's 0.688, so pulling IQ2/IQ3 up to the int8 rate would take the 24B's
5.59 ms of IQ2/IQ3 down to ~2.4 ms - about **+45% decode** (101 -> ~145 tok/s).

Caveat, stated because the estimate rests on it: these ops run at 640-735 GFLOPS, ~10% of this
card's fp32 peak (2560 SP at ~1.3 GHz), so neither FMA throughput nor float issue is the wall -
the cost is the dequant itself (2 KiB codebook gather plus sign/parity/sub-scale unpacking). An
int8 formulation drops the float math and lets `dotPacked4x8EXT` fold 4 MACs into one instruction,
but it still performs the same gather, so if the gather is the wall the win is under 2.3x. One
prototype type settles it; the 24B is the model to settle it on.

Effort: high but mechanical, and both idioms are already in-tree - IQ1_S shows how to feed a
GPU-side codebook into `dotPacked4x8EXT` (`repack8` + `iq1s_grid_gpu` + a delta that cancels the
grid's bias), IQ4_XS the signed-int8 path (`iq4nl_to_i8x8`), and ggml-cuda's `vec_dot_iq2_xxs_q8_1`
and friends are the reference for the sign/parity and sub-scale bit layouts. Five types x ~4 shader
sites each.

For the 35B this is *not* the prize. At the protocol's `-t 2` the whole GPU holds 36.2 ms of a
~232 ms logged step, the rest being the CPU's offloaded experts; the IQ2_S/IQ3_S ops are 5.65 ms of
that 36.2 ms, so even doubled they are worth ~3% of the step, and nothing at all while the CPU stays
the critical path. Raising the thread count changes that balance and would want its own measurement.

### 8.2 Elementwise/norm glue: 18.8% (24B) and 29.9% (35B) of GPU time, at the barrier floor

Not a mat-vec problem and not one kernel's fault. On the 24B, 1727 us of 9206 us is ADD/MUL/GLU/
CONCAT/CONT/CPY/GET_ROWS/RMS_NORM/SET_ROWS/SOFT_MAX/SSM_CONV/TOPK_MOE across ~490 dispatches of
3-5 us - i.e. at the 3.2 us dispatch+barrier floor of section 1. The 35B is worse (10831 us of
36177 us) with GET_ROWS 1782 us (7.9%), GATED_DELTA_NET 1392, CPY 1142 and
TOPK_MOE_EARLY_SOFTMAX_NORM 1039 the big four. Reaching it needs more operator fusion (the backend
already fuses MULTI_ADD / MUL_MAT_ADD / RMS_NORM_MUL_ROPE / RMS_NORM_MUL_ROPE_VIEW_SET_ROWS /
TOPK_MOE_*), not a faster kernel for one op. Recorded so it is not mistaken for kernel headroom.

### 8.3 The rest is tuned

Q4_K/Q5_K/Q6_K read 164-302 GB/s at the shapes the 24B uses and 268-303 in-graph on Ornith; Q4_0,
Q2_0, Q1_0, MXFP4 and f16 have the kernels from sections 3.1-3.3. What is left there is per-shape and
worth a few percent end to end. The one outlier is the 35B's f32 `MUL_MAT_VEC`s (m=1/32/256, k=2048:
530/785/868 us at 0.6-97 GB/s) - those are latency-bound, not bandwidth-bound (m=1 k=2048 is 8 KiB of
weights per call), so no kernel reaches them.

### 8.4 Checked and empty

- All 43 `GGML_VK_*` knobs in this build were listed and compared against section 4 plus group E of
  `../post_switch_queue.sh`. Nothing untested with a plausible win: `DISABLE_MULTI_ADD`,
  `DISABLE_DESCRIPTOR_REUSE`, `DISABLE_ASYNC`, `SERIALIZE_SUBMISSIONS`, `MAX_NODES_PER_SUBMIT`,
  `ASYNC_USE_TRANSFER_QUEUE`, `ALLOW_GRAPHICS_QUEUE`, `SUBALLOCATION_BLOCK_SIZE`,
  `PREFER_HOST_MEMORY`, `DISABLE_DOT2`, `FORCE_MAX_ALLOCATION_SIZE` are allocation or queueing
  knobs, and group E already took the two that paid (`ENABLE_MEMORY_PRIORITY`, `FORCE_MMVQ`).
- The backend never sets `robustBufferAccess`, so there is no bounds-check work in the shaders to
  remove.
- coopmat/coopmat2 are unreachable here: RDNA1 reports `matrix cores: none`, so the `KHR_coopmat`
  paths are not the explanation for any remaining gap.
- `test-backend-ops -o MUL_MAT,MUL_MAT_ID -b Vulkan0` on `66ee501` reports **3214/3214 tests
  passed** (0 failures, 596 "not supported" type/op combinations skipped), which re-checks the four
  new kernels against the CPU reference rather than against their own output.

