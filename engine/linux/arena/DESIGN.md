# One VRAM arena for the 5600M: experts + adaptive KV (Vulkan)

Target: llama.cpp Vulkan backend on a Radeon Pro 5600M (8 GB HBM2, ~390 GB/s), 16 GB host RAM,
PCIe to the host at roughly 6 GB/s, i9-9880H. Base branch: `vk-rdna1-kernels` in `~/llama.cpp`.

## What the measurements say (revised 2026-10-17)

The first draft of this design said "never stream over PCIe here". **That was wrong for experts.**
`MOE_CACHE_REVIEW.md` found, and I re-checked on the unmodified build, that the expert cache *wins*
once the host-side experts are pinned:

| 35B, `-fa 1 -ctk/-ctv q8_0 -t 2 -c 2048`, 64 tokens | Decode tok/s |
|---|---:|
| `--n-cpu-moe 20`, default mmap (the old best) | 9.83, 5.59 |
| `--n-cpu-moe 27 --load-mode none --moe-cache-mib 2048` | **30.38, 29.82** |

Greedy output is byte-identical with and without the cache. Why it flips:

- **Pinned vs pageable.** With mmap'd experts each miss goes through ggml-vulkan's staging fallback
  (memcpy + a full fence wait per call: 1.75 GB/s for a 336 KiB tensor). With `--load-mode none` the
  host experts live in `Vulkan_Host` (pinned), and uploads are true async copies on the transfer queue
  (6.9 GB/s, ~7 µs to enqueue per layer).
- **The CPU expert path is compute-bound**, at ~3.7 GB/s of weights (`-t 2`): slower than pinned PCIe.
  So for experts, shipping is cheaper than computing in place.
- **Locality.** A 2 GiB arena hits 77–80%, leaving ~50 MiB/token to upload (~8 ms).
- **Limit:** pinned memory comes out of GTT (7933 MiB here, shared by every process on the GPU).
  `--n-cpu-moe 27` pins 7796 MiB and works; 28 and `--cpu-moe` lose the device at load. Worse, once GTT
  is full of pinned weights a VRAM overflow has nowhere to spill, so it is a device loss, not a
  slowdown (seen at 32k context with a 2048 MiB arena). The planner must enforce
  `398 + 277·n + 64 ≤ gtt_total − gtt_used_by_others − 256` (MiB; 35B numbers) and keep ≥128 MiB of
  VRAM free, reading `mem_info_gtt_used` at load.
- **It is model-dependent.** GPT-OSS's MXFP4 experts compute on the CPU at 21.6 GB/s, faster than
  PCIe, and hit only 41–49%, so there the cache loses even pinned (`--n-cpu-moe 10 --load-mode none`,
  no arena, 15.6 tok/s is best). The planner must cost each model's CPU expert path, not assume one.

**KV is the opposite case.** Every decode token reads the *entire* KV cache, so there is no reuse to
cache: a KV page outside VRAM would be uploaded every token, all of it. KV that does not fit is better
computed where it lives (CPU attention over host RAM, ~22–31 GB/s), which is Phase 1.

So the arena is **one VRAM budget split between resident KV and an expert-cache arena**, with pinned
host experts behind it, and KV overflow computed on the CPU.

## What exists today (and the gap)

| Knob | Granularity | Problem |
|---|---|---|
| `--n-cpu-moe N` | whole expert layers, first N | manual; ignores the KV budget |
| `-nkvo` | all KV layers at once | all-or-nothing; puts every layer's attention on the CPU |
| `-ctk` / `-ctv` | one type for all layers | can't spend precision where it is cheap |
| `--moe-cache-mib` | on-demand expert cache | wins only with `--load-mode none`; budget is separate from KV and hand-tuned |

## Phase 1: per-layer KV placement (`--n-cpu-kv N`)

The KV cache and attention of the first `N` attention layers live in host RAM and run on the CPU.
Weights stay where `-ngl` / `--n-cpu-moe` put them. Only activations cross PCIe (a few KiB per layer
per token).

- Generalise the existing `offload_kqv` (`-nkvo`) path to be per layer: in `llama-kv-cache.cpp`, the
  buffer type for layer `il`'s K/V is the CPU buft when `il < n_cpu_kv` (count attention layers only,
  so hybrid models with recurrent layers count correctly), else the layer's device buft.
- In graph build (`llama-graph.cpp`, where `-nkvo` forces the KQ / softmax / KQV / FA ops of a layer to
  the CPU via the backend callback), apply the same rule per layer.
- CLI: `--n-cpu-kv N` in `common/arg.cpp`, plumbed through `llama_context_params` (new field
  `n_cpu_kv`, default 0 = current behaviour). Also accept it in `llama-bench` (`-nckv`).
- `-nkvo` must keep working and equal `--n-cpu-kv <all>`.

Acceptance: with `N = 0`, output is byte-identical to the base branch (greedy, `--temp 0`, md5).
With `N > 0`, perplexity matches `-nkvo` / base within 0.05% at the same chunks.

## Phase 2: per-layer KV types (adaptive KV)

Different K/V types per layer, so resident layers can stay q8_0 while host layers (where capacity is
cheap but bandwidth is CPU-bound) can be f16 or q4_0, and so the planner can trade precision for fit.

- `--kv-type-gpu K,V` and `--kv-type-cpu K,V` (defaults: the global `-ctk` / `-ctv`). Internally a
  per-layer `type_k[il]`, `type_v[il]` in the KV cache. Quantized V still requires FA on that layer's
  backend; refuse the combination with a clear error otherwise.
- Acceptance: with both lists equal to the global types, byte-identical to base.

## Phase 3: the planner (`--vram-arena auto|<MiB>`)

At load, after the model's tensor sizes, `n_ctx`, layer kinds and KV head shapes are known, compute
one placement for a VRAM budget `B` (auto = free VRAM minus a margin, `--vram-arena-margin-mib`,
default 384). Every option is one of:

- an expert layer resident on GPU (cost: its expert bytes) or on CPU;
- an attention layer's KV resident on GPU (cost: `n_ctx * kv_bytes_per_token(il, type)`) or on CPU;
- the expert-cache arena: everything left after resident KV and the fixed weights, with the host
  experts pinned (`--load-mode none` semantics) and `--n-cpu-moe` chosen so the pinned set fits GTT.

Choose the placement that minimises an estimated per-token decode time:

```
t = sum over resident bytes / BW_gpu  +  sum over host bytes / BW_cpu  +  per-layer PCIe hop cost
```

plus, for the expert arena, `miss_bytes(arena_size) / BW_pcie_pinned` from a hit-rate curve
(measured: 512 MiB 54–57%, 1024 69%, 1536 77%, 2048 79%), with `BW_gpu`, `BW_cpu`, `BW_pcie` and the
hop latency from env (`LLAMA_ARENA_BW_GPU_GBS=350`,
`..._CPU_GBS`, `..._PCIE_GBS`, `..._HOP_US`) so they can be set from measurements. A greedy
"bytes saved per byte of VRAM" ranking is enough to start; experts and KV compete in one ranking.
Print the chosen plan (each layer: experts GPU/CPU, KV GPU/CPU and types, total VRAM) at load.
Explicit flags (`--n-cpu-moe`, `--n-cpu-kv`, KV types) override the planner.

Expected behaviour: at short context almost all KV is resident and the expert arena gets the rest. As
`n_ctx` grows, each extra KV MiB is weighed against the hit rate it costs the arena; past a point the
earliest KV layers move to the CPU (Phase 1) rather than shrinking the arena further. That trade is
the "adaptive" part, and it is decided by measured curves, not fixed rules.

## Phase 4: make the expert arena cheaper

- Default pinned host experts when an expert cache is in use, and fail early with a clear message if
  the pinned set exceeds the GTT limit instead of losing the device.
- Remove the per-layer synchronous router readback (`get_tensor_async` + synchronize, ~100–140 µs per
  layer per token) by overlapping it or predicting the next layer's experts.
- KV streaming (the CUDA fork's approach) stays out: no reuse, so it cannot beat CPU attention here.

## Rules for every phase

- Each phase is its own commit on branch `vram-arena`, default behaviour unchanged unless the new
  flags are used, and `test-backend-ops` unaffected.
- No new hard dependency; CPU + Vulkan builds both compile.
- Measured on this machine through the shared GPU lock; numbers go in `engine/linux/arena/RESULTS.md`.
