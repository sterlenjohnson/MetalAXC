# Qwen4 decode on the 5600M: test ideas from the RDNA guides (2026-12-07)

Where the time goes (IMPROVEMENTS.md section 4): ~2,270 Vulkan dispatches per token, most of them tiny and costing 6-10 us each,
plus large mat-vecs that reach ~37% of HBM bandwidth (147 of 394 GB/s). Telemetry with the fans on: sclk 1145 MHz in ~85% of
busy samples, mclk 770, 40-42 W of 50, so the hardware is not throttling.

| # | guide fact | idea | test | cost |
|---|---|---|---|---|
| 1 | Barriers drain the GPU; each dispatch needs >=128 threads per WGP x 20 WGPs to fill it | Fuse the tiny ops (SIGMOID+MUL gates, SCALE chains, hc_pre + RMS_NORM_MUL, CONCAT/CPY) so one dispatch and one barrier replace 3-5 | perf logger before/after, `test-backend-ops`, ppl + code check | shader work, biggest lever |
| 2 | Wave32 has lower latency and ramps up faster after barriers; RDNA runs wave64 as 2x wave32 | ggml-vulkan forces `mul_mat_vec` to **wave64** on RDNA1 (`rdna1_pipelines`). Env-gated wave32 override | `test-backend-ops perf` on Qwen4 shapes + decode A/B | small patch |
| 3 | 128-byte cache lines; more requests in flight are needed to hide memory latency | Rows per mat-vec workgroup: RDNA1 uses `rm_kq=2`, `rm_stdq=1` (GCN uses 4/2). Sweep 1/2/4 via env | same as 2 | small patch |
| 4 | RADV reports 4x8-bit int dot as **accelerated** on Navi 12 (gfx1011 has the dot instructions; the RDNA1 ISA guide, written for Navi 10, does not list them) | Check which mat-vec path decode uses: MMVQ (q8_1 + int dot) vs dequant | `GGML_VK_FORCE_MMVQ` / `DISABLE_MMVQ` / `DISABLE_INTEGER_DOT_PRODUCT` (stage RENV) | no code |
| 5 | Fusion's value on this chip is unmeasured end-to-end | `GGML_VK_DISABLE_FUSION=1` shows what the existing fusions buy, and so what more fusion could buy | stage RENV | no code |
| 6 | Graph reordering lets independent ops skip barriers | `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` as a check that it helps here | stage RENV | no code |
| 7 | Transcendentals run at quarter rate | Not the limit: the ~260 SIGMOID/SILU ops per token are dispatch-bound, not ALU-bound. Skip | - | - |
| 8 | The copy engine is an L2 client on RDNA; one submit per frame is ideal | Already tested: transfer queue and nodes-per-submit gave nothing. Skip | - | - |
| 9 | LDS has 32 banks; struct-of-arrays avoids conflicts | Only matters for shared-memory reductions; mat-vec uses subgroup ops here. Check with RGP-style pipeline stats only if 2-3 point at LDS | `GGML_VK_PIPELINE_STATS` | no code |
| 10 | 128-byte lines vs IQ2_XS 74-byte blocks | Blocks straddle cache lines; a 128-byte-aligned repack of the GPU expert/attention weights. Big change, only if 2-3 show the mat-vecs are latency-bound | microbench first | large |

Order: RENV (4-6, no code, queued) -> wave32 + rows sweep (2-3, env-gated patch in a new worktree) -> fusion (1).

## Results 2026-12-08 (q4r branch `q4-rdna1-tune`, all env-gated, default off)

Decode token anatomy (IQ2_XS, n24, pinned 8 threads): Vulkan recording 5.5-6.0 ms/token over 25 split graphs (fusion matching ~1.4, record+submit ~4.5);
GPU->CPU split inputs read one blocking round trip each (13 ms "input copies" incl. GPU execution).

| option | effect | decode chat / 2k-8k | quality |
|---|---|---|---|
| `GGML_VK_GRAPH_REPLAY=1` | Vulkan host time 5.8 -> 1.3 ms/token | 26.6 -> 28.8 / 26.2 -> 28.1 (+8%); drafters +3-5% | bit-exact (greedy identical, ppl identical, code 6/6) |
| `GGML_SCHED_ASYNC_GET=1` (with replay) | input wait 13.2 -> 11.3 ms/token | 28.7 -> 30.0 / 28.7 -> 30.0 (+4.5%) | bit-exact |
| `GGML_VK_MMV_SMALLK=1` | q6_K hc up 23.5 -> 18.1 us | ~1% | bit-exact |
| `GGML_VK_FIRST_SUBMIT_NODES` | none | within noise, prefill slightly lower | - |
| UD-Q2_K_XL model | CPU experts still IQ3 types | 15-20% slower | same ppl |

True CPU/GPU overlap within a layer is limited to the shared expert (~0.6 ms/token): attention -> router -> CPU experts -> next layer is a strict chain.

## Results 2026-12-08 evening - the nine-item round (campaign IMPROVEMENTS.md section 12)

Histogram on the best config (`ALLPROF`): 1,522 dispatches/token, GPU 18.31 ms/token under the logger. Dense GEMVs at
62-88% of HBM peak (lm_head 345 GB/s, GDN q5_K in-proj 263 GB/s); GPU trellis expert mat-vec-ids at 45-96 GB/s are
lookup-bound, 8% of GPU time - idea 10 (128B repack) fenced by that arithmetic. Idea 1 (more fusion): epilogue chains
are saturated; `GGML_VK_HC_POST_GATE_FIRST` with replay on measured a wash (RD decode 30.2 off vs 29.7 on). Idea 3
(replay padding for drafters) unnecessary: steady recording 0.043 ms/graph plain, ~0.054 MTP-2, ~0.050 DFlash2, all
replayed. New fences found: ub>=1024 at depth dies by amdgpu ring timeout on kernel 7.3.4 (64k prompt: ub2048 at 26%,
ub1024 at 88%, replay-off also dies; ub256 finishes at 134 tok/s prefill) and the power cap range is still pinned
min=max=50 W despite t2smc (fans work, cap does not). Adopted from the round: ub256 for >32k prompts, and
slot-cache persistence (`--slot-save-path`, save/restore ~0.1 s, 17.7 s -> 0.55 s TTFT on an 8k prefix).
