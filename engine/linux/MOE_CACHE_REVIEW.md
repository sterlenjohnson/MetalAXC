# MoE expert cache (`--moe-cache-mib`) on the 5600M: review, cost model, measurements

**Verdict (2026-10-16).** The cache does not lose on this bus; it loses with **pageable (mmap'd) expert
weights**, llama.cpp's default. With host experts pinned (`--load-mode none`) the unmodified upstream
binary decodes the 35B at **29-31 tok/s** (`--n-cpu-moe 27 --moe-cache-mib 2048`) vs **12-13** for the
best `--n-cpu-moe`-only config: 2.4x. Reproduced independently (30.38 / 29.82; greedy output
byte-identical with and without the cache). On GPT-OSS 20B the cache still loses, as the cost model
predicts from measured bandwidths.

**Recommended 35B config (`-t 2`):** `--load-mode none --n-cpu-moe 26 --moe-cache-mib 1536`: 28-29 tok/s
at 2k, 29.6 at 8k and 27.3 at 32k (both measured at n27 + 1536); leaves GTT and VRAM margin, ~1 tok/s
below n27 + 2048, which sits at the edge of both limits. These are shallow (2k-8k) numbers; for 128k see the
2026-10-17 update below and [`DECODE_CLIFF.md`](DECODE_CLIFF.md).

> **Update 2026-10-17 (newer, mostly single runs; this box swings 1.5-1.7x, so only effects >10% count).**
> Sources: `HANDOFF-linux-vulkan.md`, `arena/RESULTS.md`, `LONG_CONTEXT.md`.
> - **128k cache question — resolved (2026-10-17, [`DECODE_CLIFF.md`](DECODE_CLIFF.md)).** At 128k q4 n26 the
>   cache wins **+58%** (27.2 vs 17.2 tok/s, medians of 3, unclamped). The bimodal speeds (~11 vs ~23-27 tok/s)
>   were the platform CPU clamp at 800 MHz, not context or cache size. Recommended arena **1152-1280** at q4_0,
>   or **1024** with `-ub 512`. The one-sync patch is neutral unclamped.
> - **Host-memory bandwidth** measured with a standalone Vulkan probe (1 GiB streaming kernel): GPU
>   shader read of GTT **6.79 GB/s** vs VRAM 389.7 GB/s; consistent with the 6.9 GB/s pinned upload
>   below. Hardware ceiling (PCIe 3.0 x8: 7.88 x 86%). At 128k the off-device expert traffic is
>   ~232 MiB/token, ~34 ms irreducible for any experts-in-GTT design, so the handoff concludes a
>   `Vulkan_Host` buffer-type lever (and section 6 item 4's "read misses over PCIe") is not worth
>   building; the levers are fewer bytes (hit rate, smaller expert type, q4_0 KV).
> - **128k arena conflict — resolved (3 repeats each, `results4.csv`).** An earlier single pass had
>   arena 0 at **15.64** vs arena 1024 at **11.43** (a 37% apparent win for no cache); the 1024 row was
>   CPU-throttled (`samp_ms_per_tok` 2.09 vs 0.61). On fixed configs the arena wins monotonically at
>   128k: q4_0/n26 arena 0 **17.2** → 512 **22.9** → 1024 **26.1** → 1152 **26.8** → 1280 **27.2** tok/s;
>   q8_0/n27 arena 0 **16.6** vs 768 **24.5**. So the recommendation below holds at 128k too — the "cost
>   tracks allocated context, not fill depth" observation stands, it just is not an arena loss.
> - **Thread count.** Everything below is at `-t 2`. The +64% at `-t 8` (handoff) was measured
>   against a clamped run. With the cache, `-t 2` ≈ `-t 8` (26.71 vs 27.20 at 128k q4_0, n26, arena 1152), so
>   the CPU expert rate in section 1 and the win conditions in section 3 stay `-t 2` values.
> - **GTT budget.** Handoff `plan.py` uses 274 MiB/layer + 520 MiB other (n27 headroom +15 MiB, policy
>   max n26); section 5 measured 277 + 398 (n27 had ~130 MiB spare, all section 4 runs completed).
>   `arena/RESULTS.md`: GTT 7900-7955 of 7933 at n27 at every context. Unreconciled; prefer n26.
> - **VRAM is the binding wall at long context.** q4_0 KV frees 640 MiB at 128k; handoff 128k config
>   `-ctk/-ctv q4_0 --n-cpu-moe 26` + arena <= 1280. Max arena @ n26 (q8_0 KV): 2k 2007, 32k 1687, 64k
>   1346, 96k 1006, 128k 665, 192k does not fit. Measured at n27: 2048/2048 -> VRAM 8040; 32k/1792 -> 8137;
>   64k/1536 -> 8055; 128k/768 -> 8133 (`arena/RESULTS.md`).
> - **Decode path measured (§9).** The one-sync patch is a wash at 128k (26.11 vs 26.05 tok/s); the router
>   prefetch predictor is not precise enough to pay for itself (covers 70% of misses at 41% precision);
>   the no-upload decode mode is slower (39.8-44.5 vs 38.3-39.4 ms/token). **The upload path stays the
>   default.**

Host: 2019 MBP 16", 5600M (8176 MiB), i9-9880H, 16 GB, Fedora 44, RADV; `~/llama.cpp/build-vulkan`
(`vk-rdna1-kernels`, 4652cdc), `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, via `gpu.sh` (lock, cooled to 65 C).
`llama-completion --temp 0 --seed 1`, 58-token prompt, `-n 64 --ignore-eos`, `-fa 1 -ctk q8_0 -ctv q8_0
-t 2 -b 512 -ub 512`, `-c 2048` unless stated. Raw logs:
`…/scratchpad/moe/{m1,m2,m3,m4,g1}.txt` (ephemeral, not in the repo) and `logs/`.

## 1. Measured bandwidths and fixed costs

| Quantity | Measured | How |
|---|---:|---|
| PCIe link | **Gen3 x8** (8 GT/s; x8 at root port 00:01.0 and bridge 01:00.0, x16 only GPU-side) | sysfs `current_link_*` |
| Upload, **pinned** source (`Vulkan_Host`), >= 64 MiB | **6.9 GB/s** (87% of 7.88) | `set_tensor_async` + sync, `moe/pcie.cpp` |
| pinned, 336 KiB chunks, no sync between | 5.9 GB/s, 58 us/chunk | same |
| Upload, **pageable** (malloc/mmap), >= 64 MiB | 4.4-4.6 GB/s | same (staging-buffer fallback) |
| pageable, 336 KiB (one 35B expert gate tensor) | **1.75 GB/s, 197 us/call** | memcpy to staging + full fence wait |
| pageable, 1.07 MiB (whole 35B expert) | 2.7 GB/s, 409 us/call | same |
| GPU->host 32 B readback + sync, idle GPU | 48-58 us | `get_tensor_async` + sync |
| CPU RAM read, AVX2, 1 GiB | 22 GB/s (1 thread), **31 (2)**, 34 (4-8) | `moe/stream.c` |
| CPU memcpy | 11-13 GB/s | same |
| **35B CPU expert compute** | **2.05 ms per CPU layer per token** = 8.56 MiB in 2.05 ms = **4.4 GB/s** | `--n-cpu-moe` 20->24->26 slope, pinned, `-t 2` |
| **GPT-OSS 20B CPU expert compute** | **2.45 ms per layer** = 50.4 MiB = **21.6 GB/s** | slope, `--n-cpu-moe` 10->12 |
| Transfer queue | RADV/RDNA1 dGPU defaults to `async_use_transfer_queue` (timeline semaphore) | `ggml-vulkan.cpp:4931-4939` |

Expert sizes: **35B** 274 MiB/layer = **1.07 MiB/expert** (gate/up IQ2_S 336 KiB, down IQ3_S 450 KiB;
layers 34/38/39 are 300/300/356), 8 of 256 used = **8.56 MiB/layer/token**; **GPT-OSS** 403 MiB/layer =
**12.6 MiB/expert** (MXFP4), 4 of 32 = 50.4 MiB/layer/token. At `--n-cpu-moe 20` the 35B's CPU layers
cost ~**41 ms of an 80 ms token**. The CPU paths differ: 35B IQ2_S/IQ3_S is dequant-bound at 4.4 GB/s
(7x below DRAM, slower than pinned PCIe); GPT-OSS MXFP4 runs 21.6 GB/s (3x faster than PCIe). The rest
follows from that.

## 2. Mechanism (`src/llama-moe-cache.cpp/.h`, `llama-graph.cpp`, `llama-context.cpp`)

- **Scope/granularity.** Only layers whose expert tensors all sit in a host weight buffer
  (`--n-cpu-moe` / `--cpu-moe` layers); the arena is extra VRAM on top. One slot = one expert's
  gate+up+down; layers with the same tensor types share an exact-LRU group, budget split by host bytes.
  Consecutive missing experts landing in consecutive slots upload as one copy.
- **Graph.** `build_moe_cache_slots()` inserts `GET_ROWS(slot_map, selected_experts)`; `MUL_MAT_ID` reads
  the bank with slot ids. **All expert compute for a cached layer moves to the GPU, hits and misses.**
- **`copy()` is synchronous per layer:** `get_tensor_async(selected ids)` + synchronize (**101-142 us per
  cached layer, every decode token**), LRU plan, `set_tensor_async` per contiguous miss run per tensor,
  `set_tensor_async` of the 1 KiB slot map.
- **Pinned vs pageable** source (`ggml_vk_host_get`): *pinned* (`Vulkan_Host`) = `copyBuffer` on the
  transfer queue behind a timeline semaphore, no CPU wait, **6.7-6.8 us/layer**. *Pageable* (mmap'd
  `CPU_Mapped`, default) = the single `sync_staging` buffer plus **`ggml_vk_synchronize(ctx)`**: every
  miss run is a blocking round trip at 1.75-2.7 GB/s (1.46 ms/layer for `--cpu-moe` 3 GiB, 80% hits; 3.3
  ms/layer for `--n-cpu-moe 20` 512 MiB, 57%). Decided at load: `llama_model_loader` swaps the GPU host
  buffer type for the plain CPU one **whenever mmap is on** (`llama-model-loader.cpp:1271-1278`), so
  `--load-mode auto` is always slow and `--load-mode none` always fast.
- **Batches > 32 tokens bypass the LRU** (prefill cannot evict the decode set), so the prompt does not
  warm the arena and hit rates slightly understate steady state.
- Arena = ordinary device-local VRAM, genuinely read from HBM (a 2048 MiB arena at 2k decodes 27-30
  tok/s across n26/n27; PCIe reads would cap near 5; section 4b, `arena/RESULTS.md`).

## 3. Cost model

```
CPU path:    t_cpu   = B_layer / BW_cpu
cache path:  t_cache = t_sync + (1 - h) * B_layer / BW_pcie + B_layer / BW_vram     (BW_vram >= 200 GB/s: negligible)
cache wins:  (1 - h) < BW_pcie / BW_cpu  -  t_sync * BW_pcie / B_layer              (t_sync ~ 0.11 ms)
```

| Model, upload path | BW_pcie / BW_cpu | t_sync term | Cache wins if h > |
|---|---:|---:|---:|
| 35B **pinned** (6.4-6.9 GB/s) | 1.5-1.6 | 0.09 | **any h >= 0** |
| 35B pageable (1.75-2.7 GB/s, per-call fence) | 0.40-0.61 | ~0.03 | 40-60%, before the extra fence per miss run |
| GPT-OSS pinned | 0.32 | 0.02 | **~70%** |
| GPT-OSS pageable | 0.20 | - | ~80% |

Fits: 35B pinned `t ~ 26 ms + miss_MiB / 6.6 GB/s` (+-2 ms) across arena sizes; 35B pageable at 80% hits
still moves 71 MiB/token over 4.5 GB/s staging in ~5 fenced calls per layer (58.5 ms of upload stall in a
97 ms token); GPT-OSS pinned 44% hits and 342 MiB/token = 50 ms of uploads vs ~29 ms on the CPU:
predicted loss, measured loss.

**macOS "bigger arena is worse"** (GPT-OSS 1024 -> 3.40 tok/s, 2048 -> 0.29): the arena sits on top of
resident layers and spilled to system memory over PCIe, and every macOS run used the pageable path (29
GiB on GPT-OSS). Linux shows the same edge: `--n-cpu-moe 20` + 512 MiB peaked at 7940/8176 MiB, 7.5 tok/s
vs 12.5 without.

## 4. Qwen3.6-35B-A3B UD-IQ3_XXS (`-MTP-` GGUF), `-t 2`

### 4a. Pinned (`--load-mode none`), two interleaved reps, decode tok/s

No arena: n20 11.98, 12.48 (12.80, 12.58 in m2; pp 78-80; VRAM 7903-7923); n24 11.16, 11.45 (pp 72-73;
6823); n26 10.81, 10.78 (pp 69; 6273). With arena (hit rate, upload/token, pp, VRAM MiB):

| Placement | Arena | Hit | Upload/tok | Decode | pp | VRAM |
|---|---:|---:|---:|---|---:|---:|
| n24 | 512 | 55.23% | 93.4 MiB | 24.77, 24.00 | 74 | 7315 |
| n24 | 1024 | 69.43% | 63.8 | 27.14, 27.33 | 74-75 | 7831 |
| n26 | 512 | 53.85% | 104.3 | 23.57, 21.96 | 71 | 6769 |
| n26 | 1024 | 68.10% | 72.1 | 25.74, 26.25 | 71 | 7282 |
| n26 | 1536 | 76.75% | 52.5 | 28.08, 29.23 | 71-72 | 7791 |
| n27 | 2048 | 79.28% | 48.6 | **30.64, 29.23** | 70 | 8027-8031 |

The study `libllama` build gave the same in m2 (n24/1024 26.32 / 24.37; n26/1536 26.23 / 28.43). CPU
expert time from the no-arena rows: 80.3 -> 88.5 -> 92.6 ms/token at n = 20/24/26 = **2.05 ms per CPU
layer**. The cache costs ~10% prefill (79 -> 70: more host layers, per-ubatch op offload); the old "-61%"
was the pageable path. Cache runs agree byte for byte and diverge from no-cache runs around token 50 (as
`--n-cpu-moe` 20 vs 24 do: CPU vs GPU arithmetic); text stays coherent.

### 4b. Arena-size curve at longer context (n27, q8_0 KV, one rep)

qwen35moe is hybrid (10 full-attention layers + 63 MiB recurrent state): q8_0 KV is **21.25 MiB at 2k,
85 MiB at 8k, 340 MiB at 32k** (~10.6 KiB/token).

| `-c` | Arena 512 | 1024 | 1536 | 2048 |
|---:|---|---|---|---|
| 2048 | (n26: 23.6 / 22.0) | (n26: 25.7 / 26.3) | (n26: 28.1 / 29.2) | 30.64 / 29.23, 79.3%, 48.6 MiB/tok, peak 8027 |
| 8192 | **21.83**, 53.5%, 109 MiB/tok, 6553 | **24.96**, 67.9%, 75.4, 7064 | **29.64**, 76.6%, 54.9, 7576 | **29.33**, 79.3%, 48.6, **8094** |
| 32768 | - | **25.54**, 67.9%, 7323 | **27.34**, 76.6%, 7812 | **device lost** (needs ~8250 MiB) |
| 32768, n20 no arena | | | | 8.15 (pushed into GTT; 12.5 at 2k-8k) |

Hit rate depends on arena size, barely on placement (n24/n26/n27 within 1.7 points), not on context
(decode, 64 tokens, LRU). Arena 512 / 1024 / 1536 / 2048 MiB = 6.9 / 13.8 / 20.8 / 27.7% of the n27 host
experts (7398 MiB): hits 53.5-55.2 / 67.9-69.4 / 76.6-76.8 / 79.3%; miss traffic ~109 / 75 / 55 / 49
MiB/token; decode (n27, 8k) 21.8 / 25.0 / 29.6 / 29.3.

For the planner: per-token time ~ 26 ms + miss_MiB / 6.6 GB/s (+-2 ms); returns flatten past ~1.5 GiB
(+3.1 tok/s 512 -> 1024, +4.7 for 1024 -> 1536, ~0 for 1536 -> 2048); 2k -> 32k KV costs 320 MiB of arena
(about the 2048 -> 1536 step: -1 to -3 tok/s). VRAM at n27:
`5300 (weights) + 501 (compute) + 63 (RS) + KV + arena <= 8176 - desktop - margin` (8094 MiB worked;
~8250 lost the device).

### 4c. mmap (default `--load-mode`): why the cache "lost" before

`--cpu-moe` 7.42 warm / 5.13 cold (538k major faults, 11.1 GiB mmap in 16 GB RAM); `--cpu-moe
--moe-cache-mib 3072` 10.29 / 10.66 warm, 5.20 / 4.51 cold (79.9% hits, 70.8 MiB/tok, stall 1.46
ms/layer); `--n-cpu-moe 20` 6.79 / 6.14 cold (472k-520k faults); `--n-cpu-moe 20 --moe-cache-mib 512`
7.46 / 7.55 (56.95%, 74.8 MiB/tok, stall 3.3 ms/layer, VRAM at wall). Two compounding effects: the
pageable upload path (section 2) and **page-cache thrash** (the 13 GB mmap refaults 1.8-2 GiB from disk
beside other processes: load 14 s -> 47-54 s, decode halves). Neither exists with `--load-mode none`
(anonymous weights, majflt < 300), the more reproducible instrument on a 16 GB box even without the
cache. Interleaved mmap `--n-cpu-moe 20` rows elsewhere (9.9-11.75) were luckier with the page cache.

## 5. The GTT limit: failure mode and safe rule

`--load-mode none` puts every CPU-side weight (experts plus ~398 MiB of embedding etc.) in one
`Vulkan_Host` allocation: GTT, capped by TTM at `mem_info_gtt_total` = 8318869504 B = **7933 MiB**
(`/sys/module/ttm/parameters/pages_limit` 2030974), shared by every process on the GPU.

`Vulkan_Host` buffer by `--n-cpu-moe`: 20 = 5878 MiB fine; 26 ~7520 fine; **27 = 7796 fine** (all section 4
runs); 28 = 8070 **device lost at load** (`radv/amdgpu: Not enough memory for command submission`,
`amdgpu_vm_validate() failed`); 40 (`--cpu-moe`) = 11492 device lost at load (the allocation succeeds).

VRAM overflow with GTT full is the second failure: normally RADV spills into GTT and slows (`-c 32768
--n-cpu-moe 20`: 8.15 tok/s), but with GTT full of pinned weights submission fails (`-c 32768
--n-cpu-moe 27 --moe-cache-mib 2048`, ~8250 MiB wanted). Only the llama process dies; the GPU recovers.

```
pinned_host_MiB = 398 + n_cpu_moe * 277          (read it from "Vulkan_Host model buffer size")
require  pinned_host_MiB + 64  <=  gtt_total_MiB - gtt_used_by_others_MiB - 256
require  vram_weights + compute + RS + KV + arena  <=  8176 - desktop_MiB - 128
```

Idle GPU (`mem_info_gtt_used` ~200 MiB): largest safe `--n-cpu-moe 26`; 27 works with ~130 MiB spare (but
see the 2026-10-17 note). Another process holding GTT lowers the ceiling (a concurrent llama-completion
pushed `gtt_used` to 0.97 then 9.4 GB): read `mem_info_gtt_used` before launch, never run two
pinned-weight processes. VRAM overflow is fatal in this mode, so the planner needs a real margin and no
spill. Pinned memory is locked RAM: 7.8 GiB of 16 GB cannot swap.

## 6. Fixes evaluated

1. **Pin the host experts (`--load-mode none`): done, configuration only, 2.4x.** Turns fenced staging
   copies into async transfer-queue DMA. No upstream code change.
2. **Pinned staging for mmap'd experts** (branch `moe-cache-study`, `~/llama.cpp-moe`,
   `src/llama-moe-cache.cpp`; `LLAMA_MOE_CACHE_PINNED=0` restores upstream): per-layer upload 1463 -> 915
   us, decode 10.29 -> 10.66 (noise; the memcpy page-faults). Only for `--cpu-moe`, where GTT is too
   small. Local branch, not proposed upstream.
3. **Prefetch** layer L+1's experts from L's hidden state: hides part of the ~7 ms of miss wait (48.6
   MiB / 6.9 GB/s at 2 GiB) but needs a high-hit predictor and wastes PCIe on wrong guesses. Upper bound
   +25%. **(2026-10-17: measured, §9b — the router predictor's best trade covers 70% of misses at 41%
   precision, i.e. 1.7x the miss traffic; prefetch 24.77 vs base 24.83 tok/s. Not built.)**
4. **Remove the synchronous router readback**: 2.7-3.8 ms/token at n27 (8-11% of 33 ms), of which ~50 us
   per layer is bare readback + fence; realistic saving 2-3 ms (+7-10%). Needs a GPU-side slot lookup
   (device LRU, or reading miss slots from the pinned buffer at ~6.9 GB/s). Do after sizing and prefetch.
   (2026-10-17: the handoff notes direct host reads gain no bandwidth; the saving is latency only. **Partly
   done: [`moe-cache-one-sync.patch`](patches/moe-cache-one-sync.patch) merges the three per-layer waits into
   one, but it is a wash at 128k (§9a); the readback itself is 378.7 us/layer there, §9e.**)
5. Frequency-pinned static placement: LRU already gets 68-79% hits from 14-28% of experts; only a seed
   for the arena or prefill. Low priority.
6. Prefill: large batches skip the LRU; pp drops ~10%; nothing to fix.

Per-op timing (`GGML_VK_PERF_LOGGER`, warmup graph only, approximate): a cached layer's split is ~0.95 ms
GPU (three cached `MUL_MAT_ID`s ~0.29 ms; attention/shared-expert q6_K ~0.3 ms; ~20 small ops). The
remaining ~26 ms/token is mostly GPU kernel time, not the bus.

## 7. GPT-OSS 20B Q4_K_M (MXFP4 experts), one rep, decode tok/s

`--load-mode none`: `--n-cpu-moe 10` **15.58**; n12 14.47; n12 + 1024 MiB 11.89 (43.99% hits, 342
MiB/tok); n14 + 1024 10.11 (41.37%, 418); n16 + 1536 10.13 (49.19%, 414). mmap: n12 14.09; n12 + 1024
7.16. Matches the model: MXFP4 at 21.6 GB/s on CPU needs h > ~70%, but 12.6 MiB experts x 32 per layer
give ~7 slots/layer at 1 GiB (hits 41-49%). Pinning shrinks the loss (7.16 -> 11.89), still a loss. Use
`--n-cpu-moe 10 --load-mode none` (15.6 vs 8.18 on macOS), no arena.

## 8. When a cache wins (at `-t 2`)

Needs: (1) pinned host experts within the section 5 GTT rule; (2) CPU path slower per byte than PCIe
(IQ2/IQ3 4.4 GB/s, MXFP4 21.6, PCIe 6.9); (3) small numerous experts (35B 1.07 MiB x 256: 1-2 GiB holds
14-28%, hits 68-79%); (4) arena VRAM that resident layers did not need (n24/n26/n27 + arena all beat n20).
For another model: compute `BW_pcie / BW_cpu` (CPU rate from the `--n-cpu-moe` slope) and the hit rate at
the intended arena; the cache wins when `(1 - h) < BW_pcie / BW_cpu - 0.11 ms x BW_pcie / B_layer`.

## 9. The decode path: one-sync, prefetch and no-upload (2026-10-17)

Three changes were tried against the upload path, all on the 35B at 128k, `-ctk/-ctv q4_0` (or q8_0), n26
(or 27), `--load-mode none -t 8 -b/-ub 256`, cooled under the shared GPU lock. Where a number is quoted it is
the median of 3 interleaved repeats with the arm order alternating (`results4.csv`, `sy.*`), because single
runs on this box swing 1.5-1.7x.

Sources: [`patches/moe-cache-one-sync.patch`](patches/moe-cache-one-sync.patch) (commit `b942988`, kept) and
[`patches/moe-no-pcie-decode.patch`](patches/moe-no-pcie-decode.patch) (commit `24b49923`, branch
`no-pcie-decode`; experimental). The prefetch, prefill-fill and timing diagnostics are in `~/llama.cpp-hyb`
(branch `async-upload`, uncommitted on top of `b942988`) and are not exported as a patch.

### 9a. One blocking wait per cached layer instead of three — kept, but a wash

`copy()` used to synchronize the device three times per cached layer per token: a scheduler-style wait before
the first copy, the ids readback, and the slot-map copy (Vulkan stages and synchronizes a pageable source).
The patch puts the slot maps and the ids readback buffer in the GPU's pinned host buffer (`Vulkan_Host`), so
both are plain async copies and the ids readback is the only blocking wait.
`LLAMA_MOE_CACHE_SYNC_LEGACY=1` restores the old path for A/B (same binary):

| 128k config, decode tok/s | new | legacy |
|---|---:|---:|
| q4_0, n26, arena 1024 | 26.11 | 26.05 |
| q8_0, n27, arena 768 | 24.31 | 23.88 |
| q4_0, n26, arena 1024 (hot pair, no CPU cooldown) | 26.14 | 26.39 |

Inside ±2%: no measurable decode win. The two removed waits were mostly absorbed by the scheduler's own
synchronize and by the GPU work that follows; at 128k attention dominates the token. It is kept because it
removes two redundant points where the CPU can stall when the device is busy, not for a speedup here. Greedy
output is byte-identical new vs legacy (checked at 2k and 32k) and against the base build.

### 9b. Prefetch: the router predictor is not precise enough — not built

§6 item 3. The experts of layer L+1 were predicted from L's FFN input with L+1's own router
(`LLAMA_MOE_CACHE_PREDICT=16 LLAMA_MOE_CACHE_LOG_IDS=<file>`) and scored offline (`pred_acc.py`, 128 tokens,
3200 layer pairs; base misses 57.9 experts/token). Candidates are the router's ranked experts, minus the ones
already cached; "covers" is the share of the next layer's misses they hit.

| prefetch | covers | issues | precision |
|---|---:|---:|---:|
| router top-1 | 30.2% | 25.0 experts/token | 70.0% |
| router top-4 | 70.1% | 98.1 | 41.4% |
| router top-8 | 83.8% | 160.9 | 30.2% |
| transition (online co-occurrence) top-4 | 8.6% | — | 5.1% |

The router's top-8 contains 78% of the 8 experts layer L+1 actually selects, but the misses are the *other*
part of the selection, and covering 70% of them needs 98 experts/token — 1.7x the miss traffic it hides,
~105 MiB/token and ~15 ms/token of extra PCIe at 6.9 GB/s, against the ~10-16 ms of upload cost it could
overlap (§9d/§9e). Measured: prefetch (`m1.pred`) **24.77 tok/s** vs base **24.83**, a wash. The online
co-occurrence predictor is useless (~5% precision). Prefetch stays unbuilt.

### 9c. No-upload decode mode — slower, the upload path stays the default

`LLAMA_MOE_CACHE_NO_UPLOAD=1` (`moe-no-pcie-decode.patch`): for small batches (`ubatch <= 32`) a cached
layer's experts that are in VRAM slots run on the GPU from their slots, the rest run on the CPU from pinned
host memory (the CPU `MUL_MAT_ID` skips negative ids and zeroes their rows), and the two weighted partial sums
are added. Nothing is uploaded on the decode path. The slots are split evenly among the layers of a group and
filled device-to-device from the experts that large (prompt) batches upload anyway, by decayed frequency
(`LLAMA_MOE_CACHE_HORIZON`, default 1024 tokens); `LLAMA_MOE_CACHE_DECODE_UPLOAD_MIB` promotes experts before
each small ubatch within a byte budget; `LLAMA_MOE_CACHE_OVERLAP=0` serializes the CPU split with the device.

Measured (128k q4_0, n26, arena 1024, unclamped): decode **39.8-44.5 ms/token vs 38.3-39.4** for the upload
path, at hit rate **58%** (even split, no LRU) vs **69%**, **93 MiB/token** of experts on the CPU, and **106
vs 28 splits**. It was never faster in any pair (1–16% slower, overlapping at the low end). A 3-repeat
interleaved confirmation was queued but never got the shared GPU lock (other sessions held it), so these
are single runs — the mechanism below, not a few percent, is the load-bearing part. Slower, so the upload
path stays the default.

Why: the upload path's 66 MiB/token of expert traffic (§9d) is DMA on the transfer queue; with
`LLAMA_MOE_CACHE_SKIP_UPLOADS=1` (an upper bound that skips the uploads, output wrong) decode is 23.90 vs
40.27 ms/token, i.e. ~16 ms/token is the uploads plus their syncs. No-upload replaces that with CPU expert
compute: 93 MiB/token at the 35B's 4.4 GB/s IQ2/IQ3 rate is ~21 ms/token, CPU-bound. The cache itself is
still worth having (128k arena 0 → 1024 is 17.2 → 26.1 tok/s); moving the misses to the CPU just moves them
to the slower path.

### 9d. PCIe traffic by source (`LLAMA_PCIE_STATS=1`)

`ggml_backend_pcie_add` counts every host↔device byte by tag (128k q4_0, n26, arena 1024):

| phase | tokens | h2d | d2h |
|---|---:|---:|---:|
| prompt | 2003 (9 calls) | 17.81 MiB/token | 0.03 MiB/token |
| generation | 127 (127 calls) | 66.16 MiB/token | 0.95 MiB/token |

Generation breakdown: experts (MoE cache) **67.4 MiB/token in 184 transfers/token**, slot maps 26 KiB in 26
transfers/token, expert-ids readback 0.8 KiB in 26 transfers/token. So the miss traffic is ~66 MiB/token ≈
9.5 ms at 6.9 GB/s, and the ids readback is a transfer-*count* cost (184+26), not a byte cost — which is why
§6 item 4's GPU-side lookup targets latency, not bandwidth.

### 9e. Prefill fill and the per-layer timing split

`LLAMA_MOE_CACHE_PREFILL_FILL=1`: after a large batch uploads its experts, each cached layer keeps its most
used ones (decayed counts), copied device to device from that upload. Prompt 2001 tokens: 1651 experts,
1767 MiB copied; decode 25.79 vs base 24.83 tok/s (+3.9%, inside the noise). It only matters in no-upload
mode, where the decode path cannot warm the cache itself; left off by default.

`LLAMA_MOE_CACHE_TIMING=1` (adds a synchronize after each layer's uploads — debug only, it serializes them)
reported, over 3328 small-batch layers (26 cached layers/token): **ids wait 378.7 us** (including the wait for
the split that selects the experts), plan 5.7 us, uploads 524.1 us per layer. The ids readback is therefore
the ~10 ms/token lever §6 item 4 points at.
