# 04 - KV reserve as wall relief for a bigger ubatch

Status: resolved (no - the reserve is too small and the shallow ctx taxes decode)
Type: measurement
Feature: 35b-prefill-pcie
Depends on: Event 57 (wall mapped 1002-1812 MiB), ticket 03 (ub 1024 ceiling)

## Context

Event 57 mapped the ubatch wall at 32k with ctx 131072. The ladder reserves 128k of
KV at every depth, so the open question: does cutting the reserve (ctx 32768 for a
31k prompt) free enough VRAM to seat ub 2048 (compute buffer 2896 MiB at 131072)?

## Protocol

`engine/linux/ub_prefill_35b.sh` with the new CTX/AR knobs: ctx 32768, arena 640,
ub {1024, 2048, 3072, 4096}, two interleaved reps, 32k protocol prompt.

## Result

`data/ub_ctx32k_32k.csv`:

| ub | rc | Vulkan0 compute buffer | prefill | decode |
|---|---|---|---|---|
| 1024 | 0 | 1002 MiB | 224.54/225.13 (-9.3% vs ctx 131072) | 8.09/8.42 (-60%) |
| 2048 | 134 | 2512.02 MiB | start-fail | - |
| 3072 | 134 | 3658.02 MiB | start-fail | - |
| 4096 | 134 | (bigger) | start-fail | - |

The KV reserve is 180.00 MiB at 32768 cells (10 attention layers q4_0; MoE layers
carry no KV) vs ~720 MiB at 131072 - an order of magnitude below the compute-buffer
gap. And running 31k tokens at 95 percent KV usage brings defrag stalls: decode
collapses 2.4x (the Event 22 self-clamp family in a new costume).

**Conclusion:** ub 1024 at ctx 131072 is optimal on both axes. The wall is the radv
command-submission pool; only upload-side software reaches past it.
