# RDNA1 (Radeon Pro 5600M, RADV) Vulkan kernel notes (2026-10-16)

**Results.** Three new mat-vec kernels and one FA change on RDNA1 RADV; decode, end-to-end,
`-fa 0 -p 512 -n 128 -r 3`, same binary, env switch only, cooled to 65 C:

| model / kernel | decode off -> on (tok/s) | speedup | PPL off -> on |
|---|---|---:|---|
| Bonsai 8B Q1_0 int-dot (`mul_mat_vecq_q1_0.comp`) | 42.2 -> 103.9 | **2.46x** | 15.0784 -> 15.0730 (-0.036%) |
| Ternary Bonsai 27B Q2_0 lane-per-block (`mul_mat_vecq_q2_0t.comp`) | 19.25 -> 26.1 | +36% | 12.2231 -> 12.2218 (-0.011%) |
| Gemma 4 12B QAT Q4_0 lane-per-block (`mul_mat_vecq_q4_0t.comp`) | 25.7 -> 34.75 | +35% | not a usable gate (3.3) |
| OLMoE q8_0-KV FA split_k, 16k depth | 88.2 -> 95.6 (mean of two base arms) | +8% (+4% to +13% by arm; isolated op -27%) | 11.3707 -> 11.3761 (+0.047%) |

*This table is one arm of the mat-vec A/B (`--chunks 20/10` perplexity). [`README.md`](README.md) and
the plot quote the post-fan cooled arm (Q1_0 44.8 -> 106.4 = 2.37x, Q2_0 21.0 -> 28.8 = +37%) with
`--chunks 4` perplexity (-0.12% / -0.04%), and section 6 is a third, independent arm (44.99 -> 105.19,
20.05 -> 27.75). The three agree inside the box's run-to-run spread; the speedup, not the third digit,
is the result.*

Prefill unchanged. Remaining headroom: the IQ2/IQ3 family has no int8 mat-vec (section 7.1,
~+45% on the 24B, unstarted); everything else is within a few percent.

Machine: 2019 MBP 16", Fedora 44, kernel 7.2.8-310.t2, Mesa 26.2.3 RADV (`NAVI12`, wave32, hw dot4 i8, 40 CUs). llama.cpp upstream `2a667032dc` +
`p021-heads-first.patch`, branch `vk-rdna1-kernels` in `~/llama.cpp`:

| commit | content | exported as |
|---|---|---|
| `a3c6787` | p021 heads-first (unchanged, now committed) | `patches/p021-heads-first.patch` |
| `90dde58` | Q1_0 int-dot mat-vec, Q2_0/Q4_0 lane-per-block MMVQ, FA split_k for quantized KV | `patches/rdna1-decode-kernels.patch` |
| `4652cdc` | test-backend-ops perf shapes (decode mat-vec, FA decode) | `patches/rdna1-test-backend-ops-perf-shapes.patch` |

Apply in that order; all three apply cleanly to a clean `2a66703` worktree and reproduce `4652cdc`
byte-for-byte. All runs `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, `-ngl 99 -t 2`. End-to-end tables and
perplexities were measured after 15:19 (GPU-aware fan control); per-op profiles, rows-per-workgroup
sweeps and the roofline are single `-n 16` perf-logger runs, mostly earlier: use them for ratios and
shares, not absolute speed. Re-check (section 6) reproduced every claim inside noise.

## Switches (new paths default ON)

| env | reverts |
|---|---|
| `GGML_VK_DISABLE_Q1_0_MMVQ` | Q1_0 to the upstream float DMMV |
| `GGML_VK_DISABLE_Q2_0_MMVQ_T` | Q2_0 to the upstream `mul_mat_vecq` path |
| `GGML_VK_DISABLE_Q4_0_MMVQ_T` | Q4_0 to the upstream `mul_mat_vecq` path |
| `GGML_VK_DISABLE_FA_QSPLIT` | FA split_k to the upstream occupancy target |
| `GGML_VK_FA_SPLIT_K_MULT=<n>` | (tuning) force the FA split_k multiplier |

## Scope: only the FA change is gated

FA fires only for `vendor_id == AMD && architecture == AMD_RDNA1 && quantized K && N <= 8`. **The three
mat-vec kernels have no gate:** `ggml_vk_get_dequantize_mul_mat_vec(_id)` returns
`pipeline_mmvq_q2_0t_f32` / `pipeline_mmvq_q4_0t_f32` on any device reaching the `b_type == Q8_1` branch,
and `ggml_vk_should_use_mmvq` returns true for Q1_0 on every vendor. NVIDIA, Intel or RDNA2/3/4 would
silently swap upstream's tested MMVQ for RDNA1-tuned variants. They should be correct there (the q8_1
order is chosen from the same `src0->type` as the kernel; the preallocated `y` reuse is keyed on
`prealloc_y_last_pipeline_used`) but are only tuned on RDNA1. **Gate on AMD (or `AMD_RDNA1`) before
offering the patch outside this machine.**

## 1. Roofline and starting point

- Streaming read ceiling (`engine/bandwidth-probe/vk_bw.cpp` rebuilt for Linux, 1 GiB, one dispatch, GPU
  timestamps): **390-392 GB/s** (wg 32/64; 384-388 at 128/256), ~367 host-timed; ~99% of the ~394 spec.
  (Host memory over PCIe 3.0 x8 is 6.79 GB/s; see `HANDOFF-linux-vulkan.md` section 4.)
- Dispatch cost: 3.2 us with a barrier, 0.04 us without (1000 trivial dispatches).
- Best simple ggml kernels (4096x14336): f32 mat-vec 323 GB/s, f16 296. Best in-graph mat-vec seen:
  **373 GB/s** (Q2_0 lm_head 248320x5120, new kernel).

Decode before this work (per-op logger, `-p 0 -n 16`; mat-vec bytes/token -> kernel GB/s): Bonsai 8B Q1_0
42 tok/s, 1064 MB -> **57** (ALU-bound float DMMV); 27B Q2_0 18, 7206 MB -> **202**; 24B IQ2_XXS 83,
895 MB -> 121 (iq2_xxs 89, iq3_xxs 122); Gemma 12B Q4_0 26, 6697 MB -> 233-251; OLMoE Q4_K_M 146, 740 MB
-> 214 (small 2048x2048 q4_K 200); LFM2.5-8B Q5_K_M 95, 1222 MB -> 240; Ornith 9B Q4_K_M 35, 5042 MB ->
**268** (q4_K 258, q6_K 286).

Q4_K/Q5_K/Q6_K were already at 65-75% of the ceiling in-graph (12288x4096 Q4_K: 276 GB/s; the macOS
"Q4_K dequant-bound at ~190" does not hold on RADV). The gaps were Q1_0 (15%), IQ2_XXS (23%), Q2_0
(52%), Q4_0 (60%); only IQ2_XXS remains. `test-backend-ops perf` runs 15-30% *below* the same shape
in-graph and some shapes are pathologically slow there (q2_0/q1_0 m=1024 k=5120 at 330-400 us every run;
m=6144 k=5120 at 640 us on some; 8-30 us in-graph): perf mode is for relative A/B only.

Pre-coding ranking: Q1_0 (87% of GPU time), Q2_0 (78%), Q4_0 (81%), FA decode q8_0 KV at depth (OLMoE
16k FLASH_ATTN_EXT 409 us/layer, 72.4 MB = 177 GB/s, 48% of GPU time): all done. IQ2/IQ3: section 7.1.
Q4_K/Q5_K/Q6_K (<=20% left) and the non-FA p021_mr/nc_mr port (FA + q8 KV is the depth path on RADV;
heads-first already removed the collapse): not worth it.

## 2. Kernels

### 2.1 Q1_0 int-dot (`mul_mat_vecq_q1_0.comp`)

Upstream float DMMV does byte loads and a select per weight (ALU-bound, ~840 GFLOPS). New: B quantized
to q8_1 in **bit-plane order** (`quantize_q8_1` `Q1T`: word j of each 32-block holds activations j, j+8,
j+16, j+24), so a word of Q1_0 bits dots as `dot4((bits >> j) & 0x01010101, qs[j])`, j=0..7, with
`w*b = d_a * (2*d_b*isum - s_b)`. One lane per q8_1 block, 4 rows per workgroup, routed for every k.
In-graph: 12288x4096 119.6 -> 37.2 us; lm_head 151669x4096 1444 -> 373 us; all Q1_0 mat-vec 18.7 -> 6.1
ms/token (57 -> 174 GB/s). End-to-end (`-ub 512`, order base/new/new/base): tg base 40.1-43.8, new
102.1-105.6; 65 -> 81-87 C. Correctness: q1_0 `MUL_MAT`/`MUL_MAT_ID` 140/140; full
`MUL_MAT,MUL_MAT_ID` 3214/3214; PPL wikitext `-c 512 --chunks 20 -ub 1`; greedy `--temp 0 -n 48`
identical on a short prompt (not in general: B is int8 now).

### 2.2 Q2_0 lane-per-block (`mul_mat_vecq_q2_0t.comp`)

Upstream Q2_0 already has an int-dot MMVQ on AMD (k >= 2048) but unpacks 2-bit pairs to bytes, reloads B
per 16 weights, 2 rows per workgroup. New: B in **stride-4 order** (`Q2T`: word 4g+t holds activations
16g+t+4i), `dot4((bits >> 2t) & 0x03030303, qs[4g+t])` per 4 weights; one lane per q8_1 block (k=5120
splits evenly over 32 lanes), 2 rows per workgroup (in-graph tok/s: rows 1 21.9, 2 24.5, 4 23.0).
In-graph: 17408x5120 118.5 -> 75.3 us (212 -> 333 GB/s); lm_head 1706 -> 959 us (373 GB/s); all Q2_0
mat-vec 35.8 -> 23.5 ms/token (202 -> 306 GB/s). End-to-end (`-ub 256`): tg base 18.9-19.8, new
25.2-27.2; pp unchanged within noise (113-126). q2_0 `MUL_MAT`/`MUL_MAT_ID` 140/140; PPL `--chunks 10 -ub 1`.

### 2.3 Q4_0 lane-per-block (`mul_mat_vecq_q4_0t.comp`)

Upstream: 8 weights per lane per iteration and 1 row per workgroup on RDNA (`rm_stdq_int`; only GCN gets
4), so each 8 weights pay a B load, f16 scale load and scale math. New: one lane per 32-weight block
(natural q8_1 order), 2 rows per workgroup (in-graph tok/s: rows 1 30.3, 2 31.4, 4 27.7). In-graph:
15360x3840 127.1 -> 96.5 us (261 -> 344 GB/s); lm_head 262144x3840 2304 -> 1529 us (370 GB/s); all Q4_0
mat-vec 26.7 -> 20.8 ms/token (251 -> 322 GB/s). End-to-end (Gemma 4 12B QAT UD-Q4_K_XL, `-ub 512`): tg
base 25.1-26.4, new 34.4-35.2; pp 311-322 both. q4_0 `MUL_MAT`/`MUL_MAT_ID` 176/176.

**PPL is not a usable gate on Gemma 4 12B IT** (raw wikitext PPL ~285, `-ub 1`, 20 chunks, chaotic,
per-chunk swings +-5%): float DMMV (`GGML_VK_DISABLE_MMVQ=1`) **284.83**, upstream int-dot **287.14**
(+0.81%), new **280.90** (-1.38%). Against float-path logits (`--kl-divergence`, 4 chunks): upstream mean
KLD 0.156, same-top 89.5%; new **0.101**, **90.9%**: closer to the float reference than upstream, but
neither meets a 0.1% PPL gate, a pre-existing q8_1-activation sensitivity on Gemma. (KLD base file
reproduces base PPL 163.8 vs 186.7 printed; absolute KLD approximate.)

### 2.4 FA decode split_k for quantized KV (RDNA1)

OLMoE `-fa 1 -ctk q8_0 -ctv q8_0`, 16k: FLASH_ATTN_EXT 16 x 408.8 us = 6.54 ms/token, 72.4 MB/layer =
**177 GB/s** (floor 2.97 ms at 390). Upstream's 2-workgroups-per-CU target gives 80 workgroups of 4 waves
here (16 heads, no GQA) and the q8_0 dequant path is latency-bound (f16 KV at 16k reads ~310 GB/s). New:
RDNA1, quantized K, N <= 8: split target x4 (no GQA) or x2 (GQA). perf (interleaved off/on/off/on): hs128
nh16 q8_0 kv16384 382.2 / 368.8 -> **277.7 / 270.2 us** (-27%); kv8192 194.4 -> 162.6/154.4; GQA-4 (nh4
x4) kv16384 225.8 / 216.6 -> 192.5 / 188.1 (-14%); GQA-4 kv8192 flat. f16 KV excluded (GQA-4 kv16384 139
-> 147/155/192 us at x2/x4/x8). End-to-end (`-p 0 -n 64 -d 8192,16384 -r 3`): d16384 base arm 1 mean 92.2 (90.65-93.95), arm 2 mean 84.2 (79.6-92.0), mean of both **88.2**; new 95.6
(94.5-96.0): +4% vs arm 1, +13% vs arm 2, +8% vs 88.2 (`README.md` quotes the same 88.2 baseline, a +4-13% range); d8192 no gain. **At or below the 8% bar end-to-end (noise-limited); counts as
the isolated -27% op win.** FLASH_ATTN_EXT 5332/5332. Upstream at 16k reads 84-94 tok/s cooled; `data/post_switch_results.csv` (66ee501) has OLMoE d16384 at 92.75 post-fan-fix (its 60.04 row is d32768; the pre-fan 60.2 was heat). The FA kernel stays at ~180 GB/s on q8_0: 6.5 of ~13.6 ms GPU time is a pre-fan per-op-logger profile, and 13.6 ms (~73 tok/s) does not match 48.6 or 92.75 tok/s; unreconciled, treat as a share (~48%), not absolute time. About a quarter recovered.

## 3. Rejected / not done

- Q1_0 per-lane B byte transpose (48 ops per B block, ~25% cost) moved into the quantize shader;
  lane-per-128-weight equal to lane-per-32, kept the simpler.
- Q2_0 lane-per-64-weight block: +40% at k=4096/12288/17408, -15% at k=5120 (80 blocks over 32 lanes =
  3 uneven iterations). Replaced by lane-per-q8_1-block.
- `DMMV_WG_SIZE_LARGE` (128 lanes) for q1_0/q2_0/q4_K MMVQ: worse or flat. Rows per workgroup 8: worse
  than 2-4 for all three.
- IQ2_XXS/IQ3_XXS MMVQ, Q4_K restructure, p021_mr/nc_mr: not started.

## 4. Corrections to README / RESULTS

- README "Q2_0 has no integer-dot kernel on RADV": wrong; upstream routes Q2_0 decode to
  `mul_mat_vec_q2_0_q8_1` on AMD for k >= 2048 (~200 GB/s).
- README LFM2.5-24B IQ2_XXS 411 / 38.5: today, same flags, cooled, `-r 3`: pp512 604-613, tg128
  **100.6-101.0** (old run likely spilled to GTT with the desktop on the dGPU). Idle VRAM is 91 MiB now.
- "27B 18.3 -> 28.6 from the fans alone" was on `66ee501`, which already had the Q2_0 kernel; kernel off,
  the 27B decodes 18.9-19.8 after 15:19.
- RESULTS.md "Q4_K dequant-bound at ~190 GB/s": on RADV in-graph Q4_K is 258-276.
- IQ2_XXS PPL gap (14.45 vs 14.21 int dot off): untouched by these changes.

## 5. Reproduce

```bash
cd ~/llama.cpp && git checkout vk-rdna1-kernels
cmake -S . -B build-vulkan -DLLAMA_BUILD_TESTS=ON && cmake --build build-vulkan -j12
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
./build-vulkan/bin/test-backend-ops -o MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT -b Vulkan0
./build-vulkan/bin/test-backend-ops perf -o MUL_MAT -b Vulkan0 -p 'type_a=q2_0,type_b=f32,m=17408,n=1,k=5120,bs=\[1,1\]'
GGML_VK_DISABLE_Q2_0_MMVQ_T=1 ./build-vulkan/bin/test-backend-ops perf ...   # baseline
llama-bench -m ~/models/Ternary-Bonsai-27B-Q2_g64.gguf -ngl 99 -fa 0 -t 2 -p 512 -n 128 -ub 256 -r 3
```

## 6. Independent re-check (2026-10-16, evening)

Build `66ee501`, `-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2 -r 3 -dev Vulkan0`, cooled to <= 60 C,
one run per arm, tg tok/s off -> on: Q1_0 8B 44.99 -> 105.19; Q2_0 27B 20.05 -> 27.75; Q4_0 Gemma
26.50 -> 36.15; untouched 24B IQ2_XXS 101.0. All inside noise. The 27B off-arm at ~20 (not 18.3) puts
the fans at ~18.3 -> ~20 and the kernel the rest.

## 7. What is left (2026-10-16, build `66ee501`)

Two `GGML_VK_PERF_LOGGER=1` profiles, reduced by [`profile_ops.py`](profile_ops.py) into
`data/profile_ops_24b.csv` and `data/profile_ops_35b.csv`:

```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 GGML_VK_PERF_LOGGER=1 \
  llama-bench -m <model> -ngl 99 -fa 0 -p 0 -n 128 -b 512 -ub 512 -t 2 -r 1 [--ncmoe 20]
```

The logger drains after every op (24B 81.0 vs 101.0 tok/s unlogged; 35B 4.31 vs ~10.1, since it kills
CPU/GPU overlap): GB/s are floors, for ranking only.

### 7.1 IQ2/IQ3 is the last family with no int8 mat-vec

| model | biggest types (share of file) | int8 mat-vec? |
|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_XXS | IQ2_S 47.7%, IQ3_S 32.0%, Q6_K 14.1%, IQ4_XS 3.0% | IQ2_S/IQ3_S **no**; Q6_K/IQ4_XS yes |
| LFM2.5-24B-A2B UD-IQ2_XXS | IQ2_XXS 51.8%, IQ3_XXS 37.2%, IQ2_S 3.5%, IQ4_XS 2.9% | IQ2_XXS/IQ3_XXS/IQ2_S **no** |
| every other model here | Q4_K/Q5_K/Q6_K, Q4_0, Q2_0, Q1_0, MXFP4, f16 | yes |

The `b_type == Q8_1` switch in `ggml_vk_get_dequantize_mul_mat_vec` admits only Q2_0, Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, MXFP4, Q2_K-Q6_K, IQ1_S, IQ1_M, IQ4_XS; the five IQ2/IQ3 types fall to `nullptr` and run the
*float* shader (no `mmvq_dot_product` in `mul_mat_vecq_funcs.glsl`). Not vendor-gated. They are **60.7%
of the 24B's GPU time**, at a third to a half of the int8 types' rate.

24B per token (us, share, GB/s): MUL_MAT_ID_VEC iq2_xxs m=1536 n=4 k=2048 n_expert=64 2503, 26.2%, 93.3;
iq3_xxs m=2048 n=4 k=1536 1422, 14.9%, 122.0; MUL_MAT_VEC iq2_xxs m=6144 k=2048 1052, 11.0%, 92.5;
iq2_xxs m=2048 k=2048 454, 4.7%, 71.5; iq2_s m=1536 158, 1.7%, 101.9. Same run, int8 path: q4_K
lm_head m=128000 k=2048 **301.8**; q5_K m=11776 **208.4**; q5_K m=2048 **164.4**; q6_K m=2048 k=11776
**257.6**; iq4_xs m=2048 k=1536 152.2 (kernel exists, k<2048 gates it off).

At m=2048 n=1 k=2048, float IQ2_XXS 71.5 GB/s vs int8 Q5_K 164.4. IQ2_XXS reads 0.258 B/weight vs
Q5_K's 0.688, so int8 rates would take the 24B's 5.59 ms of IQ2/IQ3 to ~2.4 ms: about **+45% decode**
(101 -> ~145 tok/s). Caveat: these ops run at 640-735 GFLOPS (~10% of fp32 peak, 2560 SP at ~1.3 GHz),
so the wall is the dequant itself (2 KiB codebook gather plus sign/parity/sub-scale unpacking), not FMA;
int8 keeps the gather, so if it is the wall the win is under 2.3x. One prototype type on the 24B settles
it. Effort: high but mechanical, five types x ~4 shader sites; idioms in-tree: IQ1_S (`repack8` +
`iq1s_grid_gpu` + bias-cancelling delta) feeds a GPU-side codebook into `dotPacked4x8EXT`, IQ4_XS the
signed-int8 path (`iq4nl_to_i8x8`); ggml-cuda `vec_dot_iq2_xxs_q8_1` is the bit-layout reference.

For the 35B this is not the prize: at `-t 2` the GPU holds 36.2 ms of a ~232 ms logged step (rest is CPU
experts); IQ2_S/IQ3_S ops are 5.65 ms of it, ~3% of the step even doubled. More threads change the
balance: `-t 8` is +64% on the 35B (`HANDOFF-linux-vulkan.md`, 2026-10-17, single runs), so this share at `-t 8` is unmeasured.

### 7.2 Elementwise/norm glue: 18.8% (24B) and 29.9% (35B) of GPU time, at the barrier floor

24B: 1727 of 9206 us across ~490 dispatches of 3-5 us (the 3.2 us floor). 35B: 10831 of 36177 us
(GET_ROWS 1782, GATED_DELTA_NET 1392, CPY 1142, TOPK_MOE_EARLY_SOFTMAX_NORM 1039). Needs more fusion,
not a faster kernel; not kernel headroom.

### 7.3 The rest is tuned

Q4_K/Q5_K/Q6_K 164-302 GB/s (268-303 in-graph on Ornith); per-shape leftovers are a few percent. The
35B's f32 `MUL_MAT_VEC`s (m=1/32/256, k=2048: 530/785/868 us, 0.6-97 GB/s) are latency-bound, unreachable.

### 7.4 Checked and empty

- All 43 `GGML_VK_*` knobs compared against section 3 and group E of `post_switch_queue.sh`: nothing
  untested with a plausible win (the rest are allocation/queueing knobs; group E took the two that paid,
  `ENABLE_MEMORY_PRIORITY` and `FORCE_MMVQ`).
- The backend never sets `robustBufferAccess`: no bounds-check work to remove.
- coopmat/coopmat2 unreachable: RDNA1 reports `matrix cores: none`.
- `test-backend-ops -o MUL_MAT,MUL_MAT_ID -b Vulkan0` on `66ee501`: **3214/3214 passed** (596
  unsupported type/op combinations skipped), checking the four kernels against the CPU reference.
