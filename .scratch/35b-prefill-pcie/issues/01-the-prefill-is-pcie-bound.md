# 01 — The prefill is PCIe-bound: the measurement, and the two upload rates

Status: ready-for-agent
Type: research
Feature: 35b-prefill-pcie

## The measurement

The consolidated branch, the 35B at 16k context, `-b/-ub 1024`, arena 640, `--n-cpu-moe 26
--load-mode none`, q4_0 KV, FA on, 40 W cap, a 2008-token prompt, `GGML_HOST_PROF=1`:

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

- **The CPU's own compute is 9 ms of a 6346 ms prefill** (0.1 %). The CPU expert path is not on
  the prefill's critical path at all.
- **`moe_copy_cb` is 4561 ms (72 %)**: the MoE cache's copy callback, which uploads the experts the
  batch touches. A 1024-token ubatch routes to essentially all 256 experts of each of the 26
  CPU-resident layers, so every ubatch moves 26 x 274 MiB = 7.1 GiB over PCIe — 14.2 GiB for a
  2008-token prompt, at an effective **3.2 GB/s**.
- The GPU's own time is 1479 ms (23 %), and the host's graph building 922 ms (15 %).

So the prefill is **PCIe-bound**, and the decode is **GPU-bound**: the decode's 64.9 ms/token is
58.5 ms of `vk_graph_compute`, with the IQ2_S/IQ3_S expert matmuls running at 38-45 GB/s.

The CPU trellis kernel is not on the critical path in the cached configuration. It is still worth
knowing what it does, because it is the decode's bottleneck *without* the cache, and because a
future that computes the experts on the CPU would land on it: `engine/linux/iq_trellis_bench.c`
measures the shipped x86 kernels at **IQ2_S 3.60 GB/s, IQ3_S 2.61 GB/s, IQ2_XXS 2.80 GB/s**
single-threaded (the scalar path is 6.7x / 4.0x / 6.8x slower). Six to ten times below the CPU's
own DRAM read rate: the kernel is compute-bound, not memory-bound.

## The clue in the two upload rates

The *decode*'s uploads and the *prefill*'s uploads are not the same path, and the record's own
numbers show it: the decode moves ~34 MiB/token through the cache's copy callback in 4.4 ms, which
is **7.7 GB/s** — the pinned path's rate — while the prefill's whole-tensor copies run at
**3.2 GB/s**. The prefill's copies are 274 MiB per layer; the decode's are 336-450 KiB per expert.

So the fast rate is reachable on this box and the prefill is not getting it. The candidates:

- the whole-tensor copy is split into chunks with a fence each, and the per-chunk overhead
  dominates at 3.2 GB/s;
- the copy path differs — the cache's `ggml_backend_tensor_set_async` against the scheduler's copy
  of a host weight;
- the staging fallback is being taken for the big copies. `ggml_vk_host_get` looks the pointer up
  in the Vulkan backend's own host-allocation registry, and a pointer that is *not* there falls
  back to the staging buffer (a CPU memcpy plus a synchronize). The experts are in a
  `Vulkan_Host` buffer, so they should be in the registry — but the registry is per-allocation, and
  a 7.1 GiB host-visible allocation is well past the 1 GiB BAR, which is where the driver may stop
  treating it as device-addressable.

The PCIe byte accounting (`LLAMA_PCIE_STATS=1`) answers this in one run: it counts the bytes by
source, so a doubled or staged transfer shows up as a number that does not match the routing.

**Answered, 2026-10-22 (Event 37).**  The instrument is ported onto the consolidated branch and the
three candidates above are all *wrong*:

- the bytes are right: **11.6 GiB of experts per 2001-token prompt** (5.9 MiB/token), in 2964 and
  2451 transfers of ~2 MiB each - and *less* than the 14.2 GiB the routing implies, because a
  1024-token ubatch does not touch every one of the 256 experts of every layer.  So the copy is not
  split badly and it is not doubled.
- the staging fallback is not being taken (the source is the pinned `Vulkan_Host` buffer, and the
  transfers are ~2 MiB each, which is the granularity the record's probe measured at 6.9 GB/s).
- **the rate is the finding**: the copy callback takes 4.50 s for those 11.6 GiB, an effective
  **2.63 GB/s**, while the GPU's own compute is 1.48 s.  The DMA is 1.76 s, so **2.74 s of the copy
  phase is stall** - and the stall is `llama_context::sched_copy_experts`: *"without pipeline
  parallelism the scheduler calls back before it synchronizes the backend, do it here as it did"*,
  a full `ggml_backend_synchronize` per layer.  **The uploads and the compute are serialized.**

So the lever is not the copy's shape but the *scheduling*: **upstream's pipeline-parallel copy
path**, which the context enables only when `cparams.moe_cache_size == 0` (*"not supported by the
MoE cache"*) - and the 35B needs the cache.  With the uploads overlapped with the compute, the
prefill's floor is the DMA (1.76 s) against the 6.31 s it takes now: **1138 tok/s against 317**.

## The other levers, in the order they are worth trying

1. **The upload rate** (above).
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

**2026-10-24 — the lever is built, and it is not the pipeline-parallel path.** Two commits in
`~/llama.cpp-shortrow` (Event 41): the `iq2_s` q8_1 kernel registered into the subgroup
`matmul_id` branch (+2.8% prefill), and `LLAMA_MOE_DBUF=N` private expert-upload buffers that
skip the per-split synchronize (+11.3% alone, +13% combined, 319 → 360 tok/s prefill at the
record's 16k config, three interleaved reps; PPL 6.0728 against 6.0984; +302 MiB VRAM).
`data/prefill_levers_35b.csv`. Open on this ticket: the buffers at 32k/128k depth, one agreed
harness, and the decode whose short-row op win lands nowhere.
