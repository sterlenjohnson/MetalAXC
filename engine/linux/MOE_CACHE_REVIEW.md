# MoE expert cache (`--moe-cache-mib`) on the 5600M: review, cost model, measurements

**Verdict:** the expert cache does not lose on this bus. It loses with **pageable (mmap'd)
expert weights**, which is llama.cpp's default. With the host experts in pinned memory
(`--load-mode none`), the unmodified upstream binary decodes the 35B at **29–31 tok/s**
(`--n-cpu-moe 27 --moe-cache-mib 2048`). The best `--n-cpu-moe`-only config gives **12–13 tok/s**,
so the cache is 2.4× faster. The coordinator reproduced this independently (30.38 / 29.82, greedy
output byte-identical with and without the cache). On GPT-OSS 20B the cache still loses, and the
cost model below predicts that from measured bandwidths.

Host: 2019 MBP 16", Radeon Pro 5600M (8176 MiB HBM2), i9-9880H, 16 GB RAM, Fedora 44, RADV.
Binary: `~/llama.cpp/build-vulkan` (branch `vk-rdna1-kernels`, 4652cdc), `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`.
Every run went through `gpu.sh` (lock, cooled to 65 °C). Other settings: `llama-completion`,
`--temp 0 --seed 1`, a fixed 58-token prompt, `-n 64 --ignore-eos`,
`-fa 1 -ctk q8_0 -ctv q8_0 -t 2 -b 512 -ub 512`, and `-c 2048` unless stated.
Raw logs: `/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-9f76-45d0-9c2f-139c477b720c/scratchpad/moe/{m1,m2,m3,m4,g1}.txt` and `logs/`.

## 1. Measured bandwidths and fixed costs

| Quantity | Measured | How |
|---|---:|---|
| PCIe link | **Gen3 x8**: 8 GT/s, x8 at root port 00:01.0 and bridge 01:00.0 (x16 only GPU-side) | sysfs `current_link_*` |
| Upload, **pinned** source (`Vulkan_Host`), ≥ 64 MiB | **6.9 GB/s** (87% of 7.88) | ggml `set_tensor_async` + sync, `moe/pcie.cpp` |
| Upload, pinned, 336 KiB chunks, no sync between | 5.9 GB/s, 58 µs/chunk | same |
| Upload, **pageable** source (malloc/mmap), ≥ 64 MiB | 4.4–4.6 GB/s | same (falls back to the staging buffer) |
| Upload, pageable, 336 KiB (one 35B expert's gate tensor) | **1.75 GB/s, 197 µs/call** | each call: memcpy to staging + full fence wait |
| Upload, pageable, 1.07 MiB (one whole 35B expert) | 2.7 GB/s, 409 µs/call | same |
| GPU→host 32 B readback + sync, idle GPU | 48–58 µs | `get_tensor_async` + sync |
| CPU RAM read, AVX2, 1 GiB | 22 GB/s (1 thread), **31 GB/s (2)**, 34 GB/s (4–8) | `moe/stream.c` |
| CPU memcpy | 11–13 GB/s | same |
| **35B CPU expert compute** | **2.05 ms per CPU expert layer per token**, i.e. 8.56 MiB in 2.05 ms = **4.4 GB/s effective** | decode slope, `--n-cpu-moe` 20→24→26, pinned, interleaved (§4) |
| **GPT-OSS 20B CPU expert compute** | **2.45 ms per layer**, i.e. 50.4 MiB = **21.6 GB/s effective** | slope, `--n-cpu-moe` 10→12 |
| Transfer queue | RADV/RDNA1 dGPU defaults to `async_use_transfer_queue` (dedicated transfer queue, timeline semaphore) | `ggml-vulkan.cpp:4931–4939` |

Expert sizes come from the GGUF tensor offsets:
- **35B:** 274 MiB per layer = **1.07 MiB per expert** (gate/up IQ2_S 336 KiB each, down IQ3_S
  450 KiB). Layers 34/38/39 are 300/300/356 MiB. 8 of 256 experts are used, so **8.56 MiB per
  layer per token**.
- **GPT-OSS:** 403 MiB per layer = **12.6 MiB per expert** (MXFP4). 4 of 32 are used, so
  50.4 MiB per layer per token.

At `--n-cpu-moe 20`, the 35B's 20 CPU layers cost about **41 ms of an 80 ms token**.

The two models' CPU paths differ completely:
- **35B (IQ2_S/IQ3_S):** the CPU path is **dequant-compute-bound at 4.4 GB/s**. That is 7×
  below what DRAM delivers to two threads, and *slower than pinned PCIe*.
- **GPT-OSS (MXFP4):** the CPU path runs at 21.6 GB/s, 3× faster than PCIe.

The rest of this document follows from that difference.

## 2. Mechanism (code review: `src/llama-moe-cache.cpp/.h`, `llama-graph.cpp`, `llama-context.cpp`)

- **Scope.** The cache only covers layers whose expert tensors *all* live in a host weight buffer
  (`llama_moe_cache_is_host_weight`), i.e. the `--n-cpu-moe` / `--cpu-moe` layers. It composes
  with `--n-cpu-moe`. GPU-resident layers are untouched, and the arena is extra VRAM on top of
  them.
- **Granularity.** Per expert, per layer. A slot holds one expert's gate+up+down slices, one
  "bank" tensor per expert tensor. Layers with the same tensor types share one LRU group. The
  budget is split across groups by host bytes. So the 35B's IQ3_S/IQ4_XS/Q3_K layer mixes form
  separate groups, each caching the same fraction of its experts.
- **Eviction.** Exact LRU (doubly linked list). Hits are touched first, then misses take slots
  from the LRU head. Misses are sorted, so consecutive experts landing in consecutive slots are
  uploaded as one copy.
- **Graph integration.** `build_moe_cache_slots()` inserts `GET_ROWS(slot_map, selected_experts)`.
  The slot map is a 1 KiB I32 *host weight*, so the scheduler starts a new split there and
  copies it with the copy callback. `MUL_MAT_ID` then reads the bank view with slot ids instead
  of the host tensor with expert ids. **All expert compute for a cached layer moves to the GPU,
  hits and misses alike.** The CPU computes nothing for that layer.
- **The copy callback (`copy()`) is synchronous per layer:**
  1. `get_tensor_async(selected ids)` + `ggml_backend_synchronize`. The router's choice must
     reach the CPU, and the GPU drains. **Measured 101–142 µs per cached layer**, every decode
     token, hit or miss.
  2. LRU plan.
  3. `set_tensor_async` per contiguous run of missing experts per expert tensor (gate, up, down),
     straight from the host weight's `data` pointer.
  4. `set_tensor_async` of the slot map (also pageable host memory upstream).
- **What `set_tensor_async` does in ggml-vulkan depends on whether the source is pinned**
  (`ggml_vk_host_get` finds it in `vk_instance.host_allocations`):
  - *Pinned* (a `Vulkan_Host` buffer): `copyBuffer` from the host allocation, recorded on the
    **transfer queue**, signalled with a timeline semaphore that the next compute submission
    waits on. No CPU wait. Measured enqueue cost in `copy()` is **6.7–6.8 µs per layer**.
  - *Pageable* (mmap'd `CPU_Mapped`, the default): `ggml_vk_buffer_write_2d_async` returns
    false. `ggml_backend_vk_set_tensor_2d_async` then uses the single `sync_staging` buffer, a
    deferred memcpy into it, and **`ggml_vk_synchronize(ctx)`**, which submits and waits on the
    fence. **Every miss run is a blocking round trip at 1.75–2.7 GB/s.** Measured
    1.46 ms/layer (`--cpu-moe`, 3 GiB arena, 80% hits) to 3.3 ms/layer (`--n-cpu-moe 20`,
    512 MiB, 57% hits) spent inside `copy()` on uploads. The 1 KiB slot-map upload pays the same
    sync.
  - Which one you get is decided at load time. `llama_model_loader` replaces the GPU host buffer
    type with the plain CPU buffer **whenever mmap is on** (`llama-model-loader.cpp:1271–1278`).
    So the default `--load-mode auto` always produces the slow path, and `--load-mode none`
    always produces the fast one.
- **Large batches (> 32 tokens, `max_batch`) bypass the LRU** so prefill cannot evict the decode
  working set. `sched_copy_experts` (op offload) uploads the used experts per ubatch and copies
  the ones already in the arena device-to-device (`copy_experts`). The prompt therefore does not
  warm the arena, the first decode tokens start cold, and the hit rates below slightly
  understate steady state.
- **Arena buffer** is `ggml_backend_alloc_ctx_tensors_from_buft(device default buft)`, ordinary
  device-local VRAM.
- `GGML_VK_DISABLE_ASYNC` would turn every upload into the synchronous path. It was not needed,
  because async is on by default here.

## 3. Cost model

Moving one expert layer from "CPU computes it" to "cached" swaps:

```
CPU path:    t_cpu   = B_layer / BW_cpu                                 (nothing crosses PCIe but activations)
cache path:  t_cache = t_sync + (1 - h) * B_layer / BW_pcie + B_layer / BW_vram
```

Here B_layer is the bytes the routed experts touch per token (35B 8.56 MiB, GPT-OSS 50.4 MiB),
t_sync is about 0.11 ms, and BW_vram is ≥ 200 GB/s, which is negligible. The cache wins when

```
(1 - h) < BW_pcie / BW_cpu  -  t_sync * BW_pcie / B_layer
```

| Model, upload path | BW_pcie / BW_cpu | t_sync term | Cache wins if hit rate h > |
|---|---:|---:|---:|
| 35B, **pinned** (6.4–6.9 GB/s) | 1.5–1.6 | 0.09 | **any h ≥ 0** (even streaming every expert beats the CPU) |
| 35B, pageable (1.75–2.7 GB/s, per-call fence) | 0.40–0.61 | ~0.03 | 40–60%, *before* the extra fence per miss run |
| GPT-OSS, pinned | 0.32 | 0.02 | **~70%** |
| GPT-OSS, pageable | 0.20 | — | ~80% |

The model against the measurements:

- **35B pinned:** the measured per-token time fits `t ≈ 26 ms + miss_MiB / 6.6 GB/s` across
  arena sizes (§4).
- **35B pageable:** 80% hits still means 71 MiB/token over 4.5 GB/s staging in ~5 fenced calls
  per layer. `copy()` measured 58.5 ms of upload stall out of a 97 ms token.
- **GPT-OSS pinned:** 44% hits and 342 MiB/token come to 50 ms of uploads. The CPU would have
  done those layers in ~29 ms. Predicted loss, measured loss.

**Why "a bigger arena is worse" on macOS** (GPT-OSS 1024 → 3.40 tok/s, 2048 → 0.29), and why
`--n-cpu-moe 20 --moe-cache-mib 512` collapsed there:

1. The arena comes *on top of* the resident layers. `--n-cpu-moe 12` on GPT-OSS already holds
   12 × 403 MiB + ~1.1 GB dense. Adding 2 GiB passes the usable VRAM, so weights or arena spill
   to system memory and are read over PCIe on every use. That is a two-orders-of-magnitude
   collapse, not a hit-rate effect.
2. Every macOS run used mmap, so all uploads took the pageable fenced path, 29 GiB of it on
   GPT-OSS.

Linux shows the same edge. `--n-cpu-moe 20` + 512 MiB peaked at 7940/8176 MiB and decoded
7.5 tok/s against 12.5 without the arena.

## 4. Measurements: Qwen3.6-35B-A3B UD-IQ3_XXS (`-MTP-` GGUF)

### 4a. Upstream binary, `--load-mode none` (pinned), two interleaved reps

| Placement | Arena MiB | Hit rate (decode) | Uploaded / token | Decode tok/s r1, r2 | Prefill tok/s | VRAM peak MiB |
|---|---:|---:|---:|---|---:|---:|
| `--n-cpu-moe 20`, no arena | — | — | — | 11.98, 12.48 (12.80, 12.58 in m2) | 78–80 | 7903–7923 |
| `--n-cpu-moe 24`, no arena | — | — | — | 11.16, 11.45 | 72–73 | 6823 |
| `--n-cpu-moe 26`, no arena | — | — | — | 10.81, 10.78 | 69 | 6273 |
| `--n-cpu-moe 24` | 512 | 55.23% | 93.4 MiB | 24.77, 24.00 | 74 | 7315 |
| `--n-cpu-moe 24` | 1024 | 69.43% | 63.8 MiB | 27.14, 27.33 | 74–75 | 7831 |
| `--n-cpu-moe 26` | 512 | 53.85% | 104.3 MiB | 23.57, 21.96 | 71 | 6769 |
| `--n-cpu-moe 26` | 1024 | 68.10% | 72.1 MiB | 25.74, 26.25 | 71 | 7282 |
| `--n-cpu-moe 26` | 1536 | 76.75% | 52.5 MiB | 28.08, 29.23 | 71–72 | 7791 |
| `--n-cpu-moe 27` | 2048 | 79.28% | 48.6 MiB | **30.64, 29.23** | 70 | 8027–8031 |

(The study build of `libllama`, §6, gave the same numbers in m2: n24/1024 26.32 / 24.37,
n26/1536 26.23 / 28.43.)

- **CPU expert time:** from the no-arena rows, 80.3 → 88.5 → 92.6 ms per token at n = 20/24/26,
  i.e. **2.05 ms per CPU layer**.
- **Prefill:** the cache costs ~10% (79 → 70 tok/s) because more layers are host-side and op
  offload uploads them per ubatch. The old "−61% prefill" was the pageable path.
- **Correctness:** the cache runs agree with each other byte for byte. They diverge from the
  no-cache runs around token 50, as `--n-cpu-moe` 20 vs 24 do too (CPU vs GPU expert
  arithmetic), and the text stays coherent. The coordinator's build-vulkan check found the
  greedy output byte-identical with and without the cache at a fixed placement.

### 4b. Arena-size curve at longer context (`--n-cpu-moe 27`, q8_0 KV, one rep)

The KV cost here is small because qwen35moe is a hybrid model: only 10 full-attention layers plus
a 63 MiB recurrent state. q8_0 KV measured **21.25 MiB at 2k, 85 MiB at 8k, 340 MiB at 32k**
(≈ 10.6 KiB/token).

| `-c` | Arena 512 | 1024 | 1536 | 2048 |
|---:|---|---|---|---|
| 2048 | (n26: 23.6 / 22.0) | (n26: 25.7 / 26.3) | (n26: 28.1 / 29.2) | 30.64 / 29.23, 79.3% hits, 48.6 MiB/tok, peak 8027 |
| 8192 | **21.83**, 53.5% hits, 109 MiB/tok, peak 6553 | **24.96**, 67.9%, 75.4 MiB/tok, 7064 | **29.64**, 76.6%, 54.9 MiB/tok, 7576 | **29.33**, 79.3%, 48.6 MiB/tok, **8094** |
| 32768 | — | **25.54**, 67.9%, 7323 | **27.34**, 76.6%, 7812 | **device lost** (needs ~8250 MiB) |
| 32768, `--n-cpu-moe 20` no arena | | | | 8.15 (pushed into GTT; 12.5 at 2k–8k) |

**Hit rate vs arena MiB (decode, 64 tokens, LRU).** The hit rate depends on the arena and
barely on placement (n24 / n26 / n27 agree within 1.7 points), and it does not depend on context:

| Arena MiB | 512 | 1024 | 1536 | 2048 |
|---|---:|---:|---:|---:|
| Share of the n27 host experts (7398 MiB) | 6.9% | 13.8% | 20.8% | 27.7% |
| Hit rate | 53.5–55.2% | 67.9–69.4% | 76.6–76.8% | 79.3% |
| Miss traffic per token (n27) | ~109 MiB | ~75 MiB | ~55 MiB | ~49 MiB |
| Decode tok/s (n27, 8k) | 21.8 | 25.0 | 29.6 | 29.3 |

For the planner:
- **Per-token time ≈ 26 ms + miss_MiB / 6.6 GB/s** (± 2 ms).
- **Returns flatten past ~1.5 GiB of arena:** +3.1 tok/s for 512 → 1024, +4.7 for 1024 → 1536,
  and ≈ 0 for 1536 → 2048.
- **At this model, KV growth is cheap.** 2k → 32k costs 320 MiB of arena, about the 2048 → 1536
  step, so −1 to −3 tok/s.
- **The VRAM budget at n27 is**
  `5300 (weights) + 501 (compute) + 63 (RS) + KV + arena ≤ 8176 − desktop − margin`.
  The run that peaked at 8094 MiB worked. A total of ~8250 MiB lost the device (§5).

### 4c. mmap (default `--load-mode`): why the cache "lost" before

| Config | Decode tok/s | Hit / uploaded | Note |
|---|---|---|---|
| `--cpu-moe` | 7.42 warm; 5.13 cold (538k major faults) | — | 11.1 GiB of mmap experts in 16 GB of RAM |
| `--cpu-moe --moe-cache-mib 3072` | 10.29 / 10.66 warm; 5.20 / 4.51 cold | 79.9%, 70.8 MiB/tok | upload stall 1.46 ms/layer (pageable path) |
| `--n-cpu-moe 20` | 6.79 / 6.14 cold | — | 472k–520k major faults |
| `--n-cpu-moe 20 --moe-cache-mib 512` | 7.46 / 7.55 | 56.95%, 74.8 MiB/tok | upload stall 3.3 ms/layer, VRAM at wall |

Two effects compound:
1. The pageable upload path (§2).
2. **Page-cache thrash.** The 13 GB mmap does not stay resident next to the other agents'
   processes, so runs fault 1.8–2 GiB back from disk. Load time goes 14 s → 47–54 s and decode
   halves.

Neither effect exists with `--load-mode none`, where weights are anonymous, read once at load,
and majflt stays below 300. On a 16 GB box, `--load-mode none` is the more reproducible
instrument even without the cache. The interleaved mmap `--n-cpu-moe 20` rows elsewhere in the
repo (9.9–11.75) were luckier with the page cache.

## 5. The GTT limit: the failure mode and a safe rule

`--load-mode none` places every CPU-side weight (expert layers plus ~398 MiB of token embedding
and friends) in one `Vulkan_Host` allocation. On RADV that is GTT memory, capped by TTM:
`mem_info_gtt_total` = 8318869504 B = **7933 MiB** (`/sys/module/ttm/parameters/pages_limit`
2030974 pages). This budget is shared by every process on the GPU.

| `--n-cpu-moe` | `Vulkan_Host` model buffer | Result |
|---:|---:|---|
| 20 | 5878 MiB | fine |
| 26 | ~7520 MiB | fine |
| **27** | **7796 MiB** | fine (all §4 runs) |
| 28 | 8070 MiB | **device lost at load**: `radv/amdgpu: Not enough memory for command submission`, kernel `amdgpu_vm_validate() failed` |
| 40 (`--cpu-moe`) | 11492 MiB | device lost at load (the allocation itself succeeds) |

The second failure is VRAM overflow while GTT is full. Normally RADV spills VRAM overflow into
GTT and just gets slower (`-c 32768 --n-cpu-moe 20`: 8.15 tok/s). With GTT already full of
pinned weights there is nowhere to spill. Command submission fails and the context is lost
(`-c 32768 --n-cpu-moe 27 --moe-cache-mib 2048`, ~8250 MiB wanted). In both cases only the
llama process dies, and the GPU recovers by itself.

**Safe rule** (35B: 277 MiB per expert layer, ~398 MiB of non-expert host weights):

```
pinned_host_MiB = 398 + n_cpu_moe * 277          (read it from "Vulkan_Host model buffer size")
require  pinned_host_MiB + 64  <=  gtt_total_MiB - gtt_used_by_others_MiB - 256
require  vram_weights + compute + RS + KV + arena  <=  8176 - desktop_MiB - 128
```

- With an idle GPU (`mem_info_gtt_used` ≈ 200 MiB), the largest safe value is
  **`--n-cpu-moe 26`**, and 27 works with ~130 MiB to spare.
- Another process holding GTT moves the ceiling down. During this session a concurrent
  llama-completion pushed `gtt_used` to 0.97 GB and then 9.4 GB. So read
  `mem_info_gtt_used` right before launch, and never run two pinned-weight processes at once.
- Because VRAM overflow is fatal in this mode, the arena planner must leave a real margin and
  must not count on spill.
- Pinned memory is also locked RAM: 7.8 GiB of the 16 GB cannot be swapped.

## 6. Can it win more? Fixes evaluated

1. **Pin the host experts (`--load-mode none`). Done, configuration only, ×2.4.** This is the
   fix: it turns the miss path from fenced staging copies into async transfer-queue DMA.
   Upstream llama.cpp has no code to change.
2. **Pinned staging for mmap'd experts.** Study branch `moe-cache-study` in `~/llama.cpp-moe`,
   `src/llama-moe-cache.cpp` only. It memcpys a layer's misses into a 64 MiB pinned buffer, then
   issues one async upload per run, and also pins the slot maps; `LLAMA_MOE_CACHE_PINNED=0`
   restores upstream. It also adds timing counters, which produced the `copy()` numbers above.
   - The per-layer upload cost went from 1463 to 915 µs.
   - Decode went from 10.29 to 10.66 tok/s on `--cpu-moe` + 3 GiB, i.e. noise-level. With mmap,
     the memcpy itself page-faults on the mapped file and the page cache thrashes.
   - It would matter only where `--load-mode none` cannot be used. That is the case for
     `--cpu-moe` on this box (GTT is too small), which is not a useful config here anyway.
   - Not proposed upstream. Kept on the local branch, not pushed.
3. **Async overlap / prefetch.** Uploads are already async with pinned memory. What remains
   serial per layer is the router readback (below) and the GPU waiting for that layer's misses
   (≈ 48.6 MiB/token / 6.9 GB/s ≈ 7 ms at 2 GiB). Prefetching layer L+1's experts from layer
   L's hidden state (a predictor, or the next router applied speculatively) could hide part of
   those 7 ms behind layer L's compute. It needs a predictor with a high hit rate and costs
   PCIe bytes on wrong guesses. Upper bound ≈ 7 ms of ~33 ms (+25%).
4. **Removing the synchronous router readback (the coordinator's item 4).** Measured 101–142 µs
   per cached layer, so **2.7–3.8 ms per token at n27, 8–11% of a 33 ms token.**
   - About 50 µs of it is the bare readback-plus-fence (microbenchmark on an idle GPU). The rest
     is the GPU finishing that layer's attention and router, which has to happen anyway.
   - So removing the CPU round trip saves at most ~1.4 ms/token from fence latency, plus
     whatever pipeline bubble the stop-and-go creates. Optimistically 2–3 ms (≈ +7–10%).
   - Removing it needs a GPU-side slot lookup: a device-resident LRU, or "read misses directly
     from the pinned host buffer". The second is possible here because the `Vulkan_Host`
     experts are GPU-addressable GTT, so a `MUL_MAT_ID` variant could read miss slots over PCIe
     at ~6.9 GB/s without a CPU decision, with LRU refills done lazily on the transfer queue.
   - Worth it after arena sizing and prefetch, not before: this is the third-largest term
     (≈ 26 ms GPU, ≈ 7 ms misses, ≈ 3 ms readback).
5. **Frequency-pinned static placement** (hottest experts per layer, from routing telemetry,
   instead of the first N layers). For decode it is dominated by the LRU, which already reaches
   68–79% hits from 14–28% of the experts, more than the 30–50% top-5-of-32 skew measured on
   GPT-OSS. A static hot set could help as the *seed* of the arena (the prompt never warms it;
   §2), or for the prefill path. Low priority.
6. **Prefill.** Large batches skip the LRU by design, and pp only drops ~10%. Nothing to fix.

Per-op GPU timing (`GGML_VK_PERF_LOGGER`) only printed the warmup graph's splits in these runs,
so it is approximate. A cached layer's split costs ~0.95 ms of GPU time:
- the three cached `MUL_MAT_ID`s, ~0.29 ms (iq2_s 2 × 86 µs, iq3_s 117 µs);
- the attention / shared-expert q6_K mat-vecs, ~0.3 ms;
- about twenty small ops at 3–20 µs each.

The remaining ~26 ms per token is mostly GPU kernel time, not the bus.

## 7. GPT-OSS 20B Q4_K_M (MXFP4 experts), one rep

| Config | Decode tok/s | Hit rate | Uploaded / token |
|---|---:|---:|---:|
| `--n-cpu-moe 10 --load-mode none` | **15.58** | — | — |
| `--n-cpu-moe 12 --load-mode none` | 14.47 | — | — |
| `--n-cpu-moe 12 --moe-cache-mib 1024 --load-mode none` | 11.89 | 43.99% | 342 MiB |
| `--n-cpu-moe 14 --moe-cache-mib 1024 --load-mode none` | 10.11 | 41.37% | 418 MiB |
| `--n-cpu-moe 16 --moe-cache-mib 1536 --load-mode none` | 10.13 | 49.19% | 414 MiB |
| `--n-cpu-moe 12` (mmap) | 14.09 | — | — |
| `--n-cpu-moe 12 --moe-cache-mib 1024` (mmap) | 7.16 | 43.99% | 342 MiB |

This matches the cost model.
- MXFP4 runs at 21.6 GB/s on the CPU, so the cache needs h > ~70%.
- 12.6 MiB experts and only 32 per layer give the arena ~7 slots per layer at 1 GiB. Measured
  hit rates are 41–49%.
- Pinning shrinks the loss (7.16 → 11.89), but it stays a loss.
- Use `--n-cpu-moe 10 --load-mode none` (15.6 tok/s, vs 8.18 on macOS) and no arena.

## 8. When a cache wins: conditions

The expert cache beats `--n-cpu-moe` on this machine when:
1. the host experts are **pinned** (`--load-mode none`, within the GTT rule, §5);
2. the CPU path is slower per byte than PCIe. On the CPU, IQ2/IQ3 run at 4.4 GB/s and MXFP4 at
   21.6 GB/s, against PCIe at 6.9 GB/s;
3. experts are small and numerous (35B: 1.07 MiB × 256), so a 1–2 GiB arena holds 14–28% of
   them and LRU hits reach 68–79%;
4. the arena is VRAM that resident layers did not need. Resident layers beyond what the arena
   steals are worth less than arena slots: n24/n26/n27 + arena all beat n20.

The rule for any other model: compute `BW_pcie / BW_cpu` (CPU rate from the `--n-cpu-moe`
slope) and the hit rate at the intended arena size. The cache wins when
`(1 − h) < BW_pcie / BW_cpu − 0.11 ms × BW_pcie / B_layer`.

**Recommended 35B config:** `--load-mode none --n-cpu-moe 26 --moe-cache-mib 1536`.
- At 2k: 28–29 tok/s. At 8k it is the 1536-MiB point of §4b, measured at n27: 29.6 tok/s.
- At 32k: 27.3 tok/s (n27 + 1536 measured).
- It leaves GTT and VRAM margin, and costs ~1 tok/s against n27 + 2048, which sits at the edge
  of both limits.
