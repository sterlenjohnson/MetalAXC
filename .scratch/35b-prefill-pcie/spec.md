# 01 — The 35B's prefill is PCIe-bound, and the decode is GPU-bound

Status: ready-for-agent
Type: research
Feature: 35b-prefill-pcie

## Why this ticket exists

The record says the 35B's prefill is "CPU-side-expert bound" (`arena/RESULTS.md` §4) and quotes
~160-165 tok/s shallow and ~80 tok/s on a real 126k fill. The plan for this session assumed the
CPU's trellis kernel was the prefill's bottleneck, because `MOE_CACHE_REVIEW.md` §1 measures the
35B's CPU expert compute at 4.4 GB/s — seven times below the CPU's own DRAM read rate.

Both readings are wrong in the same way, and the host profiler settles it.

## The measurement

The consolidated branch, the 35B at 16k context, `-b/-ub 1024`, arena 640, `--n-cpu-moe 26
--load-mode none`, q4_0 KV, FA on, 40 W cap, 2008-token prompt, `GGML_HOST_PROF=1`:

```
prompt phase (n=1 batches), inclusive ms and calls/batch
ggml_hp: decode                 3084.345 ms/batch      1.0 calls/batch
ggml_hp: process_ubatch         6346.181 ms/batch      2.0 calls/batch
ggml_hp: sched_copy_input       4750.262 ms/batch    180.0 calls/batch
ggml_hp: moe_copy_cb            4560.927 ms/batch    156.0 calls/batch
ggml_hp: vk_graph_compute       1555.508 ms/batch    158.0 calls/batch
ggml_hp: vk_fence_wait          4755.884 ms/batch    216.0 calls/batch
ggml_hp: vk_build_graph          922.081 ms/batch   6110.0 calls/batch
ggml_hp: cpu_graph_compute         9.250 ms/batch      2.0 calls/batch
```

- **The CPU's own compute is 9 ms of a 6346 ms prefill** (0.1 %). The CPU expert path is not on the
  prefill's critical path at all.
- **`moe_copy_cb` is 4561 ms (72 %)**: the MoE cache's copy callback, which uploads the experts the
  batch touches. A 1024-token ubatch routes to essentially all 256 experts of each of the 26
  CPU-resident layers, so every ubatch moves 26 x 274 MiB = 7.1 GiB over PCIe — 14.2 GiB for a
  2008-token prompt, at an effective 3.2 GB/s.
- The GPU's own time is 1479 ms (23 %), and the host's graph building 922 ms (15 %).

So the prefill is **PCIe-bound**, and the decode is **GPU-bound**: the decode's 64.9 ms/token is
58.5 ms of `vk_graph_compute`, with the IQ2_S/IQ3_S expert matmuls running at 38-45 GB/s.

The CPU trellis kernel is not on the critical path in the cached configuration. It is still worth
knowing what it does, because it is the decode's bottleneck *without* the cache, and because a
future that computes the experts on the CPU would land on it: `engine/linux/iq_trellis_bench.c`
measures the shipped x86 kernels at **IQ2_S 3.60 GB/s, IQ3_S 2.61 GB/s, IQ2_XXS 2.80 GB/s**
single-threaded (the scalar path is 6.7x / 4.0x / 6.8x slower). Six to ten times below the CPU's
own DRAM read rate: the kernel is compute-bound, not memory-bound.

## The levers, in the order they are worth trying

1. **The upload rate.** 3.2 GB/s measured against a 6.9 GB/s pinned ceiling. The expert weights
   are already in the pinned `Vulkan_Host` buffer (the load log says so), so the question is what
   the copy path does with them. The kit's `moe-no-pcie-decode.patch` carries the instrument for
   exactly this (`LLAMA_PCIE_STATS=1` counts every host<->device byte by source) and the
   no-upload mode, which reads the misses over PCIe instead of copying them. It does not apply
   cleanly to the consolidated branch (conflicts in `ggml-backend.cpp` and `llama-moe-cache.cpp`).
2. **Fewer bytes.** The IQ2_XXS requant (1.39x) is the record's open item and it is the only lever
   that moves the bytes themselves.
3. **A bigger ubatch** would mean fewer uploads per token (the distinct experts per layer saturate
   at 256), but the VRAM wall closes it: at 16k context `ub 1536` with the arena at 640 already
   fails with "Not enough memory for command submission", and 1536 with the arena at 384 runs but
   is slower (307 vs 316 tok/s).

## Constraints

- The prefill's numbers are for a 2008-token prompt at 16k context with the arena at 640 MiB. The
  record's ladder is at 128k context; the VRAM wall is the same either way, but the rows are not
  the same rows.
- Effects under 10% need interleaved cooled repeats. The decode on this box swings 19.9-24.3
  tok/s between runs of the *same* binary.

## Comments

**The microbench's first version measured zero.** The CPU backend fills its half-to-float table in
`ggml_cpu_init()`; a harness that calls the vec_dot directly without it gets 0 for every input.
`engine/linux/iq_trellis_bench.c` calls it, and says so in a comment, because the failure is
silent.
