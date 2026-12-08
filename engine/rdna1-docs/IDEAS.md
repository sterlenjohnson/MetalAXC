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
