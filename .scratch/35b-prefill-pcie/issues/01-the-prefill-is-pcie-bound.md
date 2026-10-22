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

The PCIe byte accounting (`LLAMA_PCIE_STATS=1`, in the kit's
`moe-no-pcie-decode.patch`) answers this in one run: it counts the bytes by source, so a doubled
or staged transfer shows up as a number that does not match the 7.1 GiB the routing implies.
**That is the next measurement, and it needs the instrument ported onto the consolidated branch.**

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
