# MetalAXC design

A from-scratch C inference engine for one machine: the 2019 16-inch MacBook Pro
(`MacBookPro16,4`) with the Radeon Pro 5600M (8 GB HBM2), 16 GB DDR4 and the
i9-9880H. First model: Qwen4-35B-A3B (GGUF, arch `qwen4exp`, UD-IQ2_XS).

The design is derived from measurements already taken on this exact machine
(recorded in `engine/linux/ORDER_OF_EVENTS.md` and `engine/linux/README.md`),
not from assumptions carried over from Apple Silicon engines.

## 1. Thesis

The model is 23 GB. RAM is 16 GB. VRAM is 8 GB. Nothing fits, so the engine is
built around a three-tier memory hierarchy (SSD -> pinned host -> VRAM) and
around one number: how many expert bytes must cross PCIe per token. Every
other decision is subordinate to keeping that number low and keeping the
transfer overlapped with compute.

## 2. What this machine is - and is not

| Fact | This machine | M-series Mac |
|---|---|---|
| Memory model | discrete VRAM + system RAM | unified memory |
| GPU->host link | PCIe 3.0 x8 (~6.9 GB/s pinned measured) | on-package, hundreds of GB/s |
| HBM bandwidth | ~390 GB/s (Metal probe ~381-385) | 100-546 GB/s |
| Matrix cores | none (RDNA1 vector ALUs) | none in Metal, AMX/ANE elsewhere |
| ANE | none on Intel Macs | present |
| Heat | CPU and GPU share one heat pipe and one power budget | shared too, but far more headroom |
| VRAM/page migration | explicit blits, no residency magic | zero-copy shared buffers |

Probed on this machine (`metalaxc metal-probe`):

- 2 Metal devices: `AMD Radeon Pro 5600M` (discrete, no unified memory, not low power) and `Intel(R) UHD Graphics 630` (low power, unified). The system default currently resolves to the 5600M, but selection by `!isLowPower` is part of the backend because battery mode can switch it.
- `maxBufferLength` on the 5600M: **3.5 GiB** - a single 8 GB slab is impossible, so the backend uses a slab allocator with byte offsets from day one.
- `recommendedMaxWorkingSetSize`: 7.98 GiB; `maxThreadgroupMemoryLength`: **64 KiB**; `maxThreadsPerThreadgroup`: 1024^3.
- Private VRAM, shared host and `mlock`-wired allocations all succeeded past an 8 GiB probe cap; `newBufferWithBytesNoCopy` over wired memory works (the pinned-host path is viable).

Consequences the design must encode:

- **Host facts**: 16 GB DDR4-2667 dual channel (~42.7 GB/s theoretical); Apple SSD AP1024N, 1 TB NVMe x4, measured **3.3 GB/s** cold with 4 or more threads of aligned `F_NOCACHE` reads (`stream.c`), 0.6-2.2 GB/s through page faults in a mapping. The bandwidth ladder is SSD 3.3 < PCIe 6.9 < HBM ~385 GB/s < DDR4 ~30 (practical). A full pass over the 23 GB model from SSD costs ~7 s, so the host cache is what keeps the SSD off the per-token path.
- **Metal here is "Metal on RDNA1 over PCIe"**, not "Metal on Apple Silicon".
  Every buffer that is not `StorageModeShared` costs an explicit blit. There is
  no zero-copy unified memory shortcut, and no ANE to hand work to.
- **No matrix cores anywhere.** CPU prefill math is AVX2, GPU math is RDNA1
  VALU. `simdgroup_matrix` may exist on Mac2 GPUs but has no matrix hardware
  behind it - measure before using it.
- **Ideas may be borrowed from M-series engines (Splash), assumptions may not.**
  Splash's memory planner, kernel specialization and MTP/speculative pipeline
  are good ideas; its unified-memory and ANE assumptions are not portable.

## 3. Measured laws this engine inherits

From `engine/linux/ORDER_OF_EVENTS.md` (all on this laptop, AC power):

| Law | Value |
|---|---|
| VRAM stream bandwidth | ~390 GB/s; Metal probe 381-385 GB/s; Vulkan/MoltenVK 366-368 GB/s |
| Pinned host->device | ~6.9 GB/s |
| Pageable host->device | ~4.4 GB/s |
| Small pageable reads | ~1.75 GB/s (why mmap streaming loses) |
| CPU expert compute (35B) | ~4.4 GB/s equivalent |
| Expert cache, pinned host | wins: 9.8 -> 30 tok/s decode on the 35B |
| Decode clamp | platform CPU clamp at 800 MHz (SMC PROCHOT), not context size |
| Unclamped decode | 23-27 tok/s from 64k to 192k context |
| ubatch wall | VRAM; prefill scales with ubatch; `-ub 1024` is the 8 GB sweet spot |
| Single-run noise | 1.5-1.7x - only effects above ~10% are real |

Also inherited: RADV on Linux beat MoltenVK on prefill by 3.7-31x at identical
flags. That gap is an implementation gap, not a hardware gap - native Metal
streams at full HBM bandwidth - which is exactly the opening this engine
exists to exploit.

## 4. Model

Qwen4-35B-A3B, GGUF arch `qwen4exp`, 41 blocks total (40 trunk + 1 MTP).

- 2048 embedding, vocab 248320, 41 layers.
- MoE in every layer: 256 experts, 8 used, expert FF 512; shared expert FF 512
  with its own sigmoid gate. Expert gate/up/down are 2048x512.
- 16 Q heads / 2 KV heads, head dim 256, iMRoPE with sections (11,11,10,0),
  rope dim 64.
- Hybrid attention: 30 GDN-style SSM layers (d_inner 4096, state 128,
  dt rank 32, 16 key groups / 32 value heads, conv kernel 4) and 10 full
  attention layers with a QSA indexer (4 indexer heads, 128 key dim,
  top-k 2048, pooled keys by compress ratio), plus 1 full-attention MTP layer.
- Hyper-connections: 4 residual streams of 2048 (8192 wide), low-rank 256
  mixers before attention and FFN, each with a sigmoid-injected combine.
- PLE n-gram hash embeddings at layer 1: ngram 3, 8 heads/ngram, 16 heads,
  head dim 128, causal depthwise conv kernel 4, dilation 3.
- Quant mix in the test file: IQ2_XS, IQ2_S, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0,
  BF16, F32, IQ4_NL - ~10 ggml types.

Per-token active compute is ~3B parameters; the rest is routing.

Measured size breakdown of the UD-IQ2_XS file (22.78 GiB, 912 tensors):

| group | GiB | note |
|---|---:|---|
| PLE n-gram table | 10.77 | IQ4_NL, [128, 160003584] rows - a sparse gather table, 16 rows/token |
| routed experts | 9.91 | 40 trunk layers + MTP; ~0.97 MB per (layer, expert) instance |
| attention (QSA) | 0.73 | |
| embeddings / output | 0.65 | |
| hyper-connections | 0.30 | |
| SSM | 0.20 | |
| shared experts | 0.13 | |
| MTP head | 0.01 | |

The PLE table is half the file but is read at ~1 KiB/token: it must be cached by row,
never streamed. `ple_cache.c` does this: an LRU ring of 4 KiB file pages in pageable
RAM, filled on a background thread from its own `F_NOCACHE` descriptor, with the
16 rows/token gathered through a hash map and consecutive missing pages coalesced
into one `preadv`. The expert set, at 9.9 GiB, can be fully resident across the host
cache plus the VRAM arena.

## 5. The PCIe budget (the central constraint)

Per expert instance (gate+up+down at this quant mix), measured: ~0.97 MB
average, in three real size classes 0.898 / 1.023 / 1.688 MB.
Per token, all-miss: 8 used x 40 layers x 0.97 MB = ~310 MB.
At 6.9 GB/s pinned: ~45 ms -> **~22 tok/s ceiling** from expert traffic alone.
(The earlier ~11 tok/s field figure comes from a configuration that also ran
CPU-MoE layers and hit the CPU clamp; it is not the PCIe ceiling.)

| Effective hit rate | Expert bytes/token | Decode ceiling (PCIe only) |
|---:|---:|---:|
| 0 % | 310 MB | ~22 tok/s |
| 50 % | 155 MB | ~44 tok/s |
| 80 % | 62 MB | ~110 tok/s |
| 100 % | 0 MB | HBM/compute bound |

So the engine's job is to make the hit rate high and the misses overlap. In
priority order:

1. **Cache hit rate.** VRAM arena (~2-3 GB of hot experts) + pinned host
   cache (~9-10 GB) against a 23 GB model.
2. **Grouped prefill.** Sort tokens by expert; each expert crosses PCIe once
   per ubatch, not once per token.
3. **Overlap.** Blit queue uploads layer n+1 experts while the compute queue
   runs layer n, with double-buffered slots. A synchronous copy is the loss.
4. **Speculation.** The MTP layer drafts; one weight pass verifies several
   tokens.
5. **CPU-expert fallback** only when the GPU is otherwise busy: CPU expert
   compute (~4.4 GB/s equivalent) is slower than a pinned copy (~6.9 GB/s),
   so it wins only if the copy would stall the pipeline.
6. **Never touch the SSD synchronously.** Async readahead from the host cache
   miss list, big sequential reads, no page-cache pollution.

SSD adds a second budget: the AP1024N measures 2.26 GB/s sequential read.
At a 60 % host hit rate, SSD traffic is ~124 MB/token -> ~55 ms/token, worse
than PCIe. The host cache must therefore hold the working set, not just a
sample of it - which is why the engine treats all of RAM as one budget and
why lower-bit internal formats are an option (the IQ2_XXS requant recorded as
an open item is 1.39x fewer bytes).

## 6. Memory plan

One process, one budget, all capacities computed at startup from a target
total:

| Tier | Budget | Contents |
|---|---|---|
| VRAM (8 GB) | **6.5 GiB measured** (6.7 aborts in the driver) | all non-expert weights (2.15 GiB), KV + SSM state, expert arena (~3.35 GiB), scratch |
| Pinned host | **up to 7 GiB measured wired** | the experts outside the arena, and no more than that (5.8 GiB at 30k context, 6.5 at 128k); the MTP block's 0.42 GiB only when MTP, SG_SPEC or the self-test needs them |
| SSD | 23 GB | the full model, read with `F_NOCACHE` big sequential reads |

Notes:

- Measured on metal-bw/metal-slabs (this laptop, AC): the full M6 footprint
  holds simultaneously - 6.5 GiB private VRAM across 3 slabs + 7.0 GiB wired
  no-copy host - with the tail of the last slab reading at 285.6 GB/s and zero
  pageout/swapout delta. Expert records come in three size classes, not one:
  0.898 MiB (blk 0-23), 1.023 MiB (blk 24-39), 1.688 MiB (MTP blk 40); the
  arena is carved into matching size-class pools.

- GPU clock state follows the display: with the display on the iGPU the
  5600M idles at ~200 MHz (sampled 48-272 MHz) under our bursty submission and
  every kernel runs ~5-10x slower than when the display keeps the card awake.
  One long kernel does ramp it to 1135 MHz, but a keepalive kernel on a second
  queue starves the main queue (measured 6.7 s/position with 1 s spins,
  0.20 s/position with 20k spins - no net win), since the GPU does not
  usefully overlap queues. If the card must be fully dedicated to compute,
  expect low clocks unless a display drives it.

- Decode is GPU-bound: over 11 steady-state positions (SG_VRAM_GIB=7.2) the
  GPU is executing ~78-90% of the wall (0.17 s/position). The GPU's average
  effective bandwidth is only ~14 GB/s, and the sum of the per-matrix measured
  rates (~50 ms) is far below the measured GPU time (~170 ms), so most of the
  GPU time is per-dispatch drain/occupancy on short dependent kernels, not
  weight bandwidth. Fewer, larger dispatches is the lever (a 60-dispatch
  command buffer on this driver can stall for tens of seconds once the process
  holds the full model, while 20 dispatches run in milliseconds).
  Single-threaded memcpy on this machine is ~7.7 GB/s to any destination
  (measured malloc, driver Shared and no-copy alike - no write-combining
  penalty), so CPU staging is bandwidth-limited by the CPU, not the mapping.

- Decode matvec is dequant-ALU bound, not occupancy- or x-bound (measured
  2026-12-18, `SG_MV_BENCH=1 metalaxc metal-test`, Private VRAM, one 32-lane
  threadgroup per row): every format lands near 100-130 G elements/s, which is
  40 GB/s for IQ2 experts and 85-97 GB/s for Q6_K, against ~380 GB/s of HBM.
  The output head alone is 4.9 ms/token (398 MiB at 85 GB/s). Packing 2-16
  rows per threadgroup (one simdgroup each) was 2-10 % slower everywhere;
  also staging x in threadgroup memory made it 0-90 % slower (the load is not
  amortized at small R and buys nothing at large R). The lever is cheaper
  per-element decode (fewer byte loads and shifts per weight, e.g. a
  prepacked Metal-friendly layout), not the dispatch shape.
- Blits that read a multi-GiB host buffer cost ~0.7 ms per GiB of that buffer
  per submission on this driver, even though the GPU copy itself runs at
  6 GB/s (a 0.9 MB copy from the 7 GiB pool: 0.16 ms of GPU time, 5-6 ms of
  wall). Reading from a small buffer is cheap (~0.3 ms). So expert staging
  copies records on the CPU into a ~14 MiB Shared buffer and blits from
  there; doing this took decode from 0.50 to 0.21 s/position.

- The display shares the dGPU unless it is switched away: with the default
  "Discrete only" setting WindowServer and other GPU clients hold ~4 GB of the
  8 GB VRAM, so the 6.5 GiB budget is oversubscribed and the driver migrates
  pages mid-run (2 GiB of "orphaned reusable" VRAM was observable, and
  command-buffer waits of 20-38 ms surrounded milliseconds of GPU work).
  `sudo pmset -a gpuswitch 0` moves the display to the Intel iGPU and gives the
  5600M to compute (effective at logout). The budget table assumes that setting;
  `SG_VRAM_GIB=7.2` raises the budget when the card is dedicated (measured:
  expert hit rate 60.6% -> 66%, prefill 2.74 -> 2.42 s, decode unchanged).

- The PLE table (10.8 GiB) is not part of the working set: 16 rows/token, a row
  cache of a few hundred MB per context. It never needs to be pinned.
- Every dense weight tensor must live in a Private (VRAM) buffer. On this
  discrete-GPU machine a Shared `MTLBuffer` is host RAM, so a shared weight is
  pulled across PCIe on every matvec: with all dense weights shared, M7 ran at
  3.8 s/token, and moving them into per-tensor Private buffers (uploaded once
  through a staging blit) brought decode to 0.22 s/token (mixer 0.094, ffn
  0.127), a 17x drop. Buffer storage mode is a correctness-class decision here,
  not an allocation detail.
- The expert set fits across host pinned + VRAM arena at 128k context; the
  cache policy then only has to decide *which tier* holds each expert, not
  which experts to give up on.
- macOS and other apps take ~3 GB; the engine sizes to 16 GB total and
  refuses to overcommit (no swap death, unlike the llama.cpp runs that died).
- KV: full-attention layers only. 10 trunk layers x 2 KV heads x 256 dim x 2
  (K,V) x 2 bytes = ~20 KiB/token -> 2.5 GiB at 128k in f16, ~1.25 GiB at
  q8_0. The indexer keeps pooled keys (compress ratio), so it is small next to
  the raw KV. SSM state: ~2 MB per layer (128x128x32 f32) x 30 = ~60 MB plus
  conv history, fixed.
- Context starts at 8k, then 32k, then 128k as KV types are tuned.
- Pinned memory on macOS is wired memory; wired limit is raised if permitted,
  otherwise the engine sizes down. Measured at startup, not assumed.

## 7. Runtime architecture

```
main thread            scheduler, GPU command encoding, sampling
io threads (2-4)       SSD -> pinned staging, async, F_NOCACHE, 2-8 MB reads;
                       the PLE row-cache thread serves the n-gram table
blit queue             pinned -> VRAM expert uploads, overlapped
compute queue          Metal kernels
cpu workers (0-8)      optional expert fallback, never during GPU-bound phases
smc thread             temperatures/fans at 1 Hz -> governor
```

Per-layer decode order:

1. HC mix (attn) -> attention or SSM using VRAM-resident weights.
2. Routing: gate logits, top-8, weights.
3. Expert cache lookup (layer, expert) -> slot or miss.
4. Misses: enqueue pinned->VRAM blits for layer n while layer n runs on hits;
   SSD readahead enqueues host-cache fills from the predicted next-token set.
5. Grouped MoE over the 8 experts (five dispatches: grouped gate, grouped up,
   silu*mul, grouped down, weighted accumulate); shared expert resident.
6. HC combine -> HC mix (ffn) -> MoE -> HC combine.

Decode is pipelined one layer deep: the expert FFN command buffer is committed
but not waited, and the next layer's mixer is queued behind it, so a single
wait covers both and the GPU never idles between layers. The cache plan for a
layer is committed on the host only after that wait, before the next plan is
built.

Prefill, as built for M8 so far: a ubatch of T tokens runs layer-major (layers
outer, tokens inner). Token mixers stay sequential one token at a time (the
SSM recurrence and QSA selection are per-position); the FFN is grouped over the
whole ubatch: a per-layer CSR over (token, expert) builds each expert's token
list, VRAM-resident experts run directly from their arena slot, and the rest
stream from the wired host pool in 2 x 16-expert ping/pong staging batches on a
second queue with zero writeback and no eviction of the decode cache. The
grouped projections call `matvec_multi` on gathered rows (`moe_gather`),
accumulate through `moe_accum`. The repeated-expert win is bounded by the
per-token mixer, which is also why the next M8 step is moving the dense
projections onto `matvec_multi` as well.

Expert cache policy: per-layer SLRU with a frequency counter, seeded by the
routing history of the current context; prefetch is routing-based, not
sequential. The record's MoE cache review is the prior art.

## 8. Backends

- **metal/** - the only compute backend initially. Host code is a thin
  Objective-C shim (`.m`, ARC); kernels are `.metal` source embedded at build
  time and compiled at runtime by the driver with `fastMathEnabled = NO` (the
  offline `xcrun metal` toolchain is optional, see `make metallib`). Buffers:
  private storage for VRAM, shared/no-copy for pinned host, one command-buffer
  ring of depth 3, separate blit queue. Kernels are templated per quant type
  with a shared dequant core (`mv_acc` feeds `matvec`, `matvec_sw` and
  `matvec_group`).
- **cpu/** - scalar C reference implementation, NEON-friendly, used as the
  test oracle and as the expert fallback. Never allowed to drift from Metal:
  every kernel is unit-tested against it.
- **vulkan/** - not now. The Linux numbers say it is faster, but the user's
  daily OS is macOS and one backend done well beats two done badly. The C core
  stays backend-clean so it can be added later.

### Tile-prefill and KV knobs

- `SG_TILE` sets the most prompt tokens per tile, 1 to 4096. By default the
  prompt is cut into the fewest equal tiles of at most 2048.
  Larger tiles unpack each weight for more tokens and give every expert more
  of them. The layer stages share their tile buffers.
- From 1024 tokens on, a large dense product unpacks its matrix once per prompt
  tile (`mm_unp`, 32 MiB of fp16 scratch, larger matrices in slices of rows)
  and multiplies from there (`mm_fp`, 64 x 64 tiles, 8 x 8 outputs a thread)
  instead of unpacking again for every 64 tokens. Same additions in the same
  order: the tokens do not change. 3k prompt 7.3 -> 6.7 s; the qkv product 3.6 ->
  4.6 TFLOP/s. `SG_MM_UNP=0` turns it off, `SG_MM_UNP=N` sets the minimum.
  How the kernel is written decides its speed: with conditional zeros, 2D
  staging arrays and loops left to the compiler the same algorithm ran at 2.8
  instead of 6.2 TFLOP/s. `mm_qp` uses the reshaped tile too (`mm_tile_d`, 3.5 ->
  4.1); the experts were 6% slower in it and keep `mm_tile_p`.
- On top of that the same products run in int8 (`SG_MM_DOT=0`: off). gfx1011 has
  an 8-bit dot instruction that Metal never emits, so `mm_dot` is written with
  `fma` on the raw bits of its operands, exported as a Metal binary archive,
  and `sg_dot_patch` turns its 512 multiply-adds into dot products (only the
  opcode differs). Weights and activations are rounded to int8 with one scale
  per 32 values (`dot_w`, `dot_x`). The result is checked against the CPU on
  every start, beside the model's loading (0.4 s); if the archive, the
  code or the results are not as expected the engine says so and uses fp16. The
  patch is only ever made to the engine's own temporary file.
  Experts with more than 16 tokens in a tile take the same way (`dot_wg`,
  `mm_dotg`; `SG_MMQG_DOT=0`: off): as many as fit the scratch are unpacked,
  then multiplied, longest token lists first. In the fp16 kernel 27.6 of 33 ps
  per weight were unpacking and staging. 3k prompt 5.8 -> 5.4 s. How it is written
  matters again: the first version of `mm_dotg`, the same steps with separate
  variables for a thread's two rows, ran at 4.3 instead of 6.0 TFLOP/s. A larger
  scratch gained nothing. 43% of the expert groups of a 3k prompt have at most
  16 tokens (5% of the tokens) and stay in fp16.
  3k prompt 6.6 -> 5.7 s. Loss on 1120 real tokens after a 2400-token prompt:
  fp32 1.8403, fp16 1.8449, int8 1.8441 (+-0.005); on 1023 after 11264 tokens:
  1.2241, 1.2238, 1.2190 (+-0.004). The top token matches fp32 on 97% (fp16 97%).
- Writing uses the same instruction for the routed experts (`mv_xdot`,
  `SG_XDOT=0`: off). The IQ grids are small integers, so those weights stay
  exact; only the activations are rounded, with one scale per 8 values
  (`xd_pack`). A step of one token multiplies 16 to 32 % faster, which is 4.8 % of
  the whole step on identical text (200 tokens: 5.04 s against 5.29 s, two runs
  each). Loss over 1120 real tokens written after 2400: 1.8468, float kernel
  1.8475 (+-0.003). Each of the three types is checked against the CPU at
  the start; a type that fails goes through `matvec_group_xr`.
- Large dense products (at least 256 input columns and 512 output rows) and the experts run on packed-fp16 tiles (`mm_qp`, `mm_qgp32`,
  `mm_qgp16`): fp16 staging and products, sums moved to fp32 every 32 columns.
  Threadgroup rows carry one spare half4 to avoid bank conflicts.
  Short products split over k use `mm_qskp`, and the last few rows of one
  (hc down: 260) go to `mm_qpt`. Rows of the hc down input are 8192 + 32
  floats apart: a stride of exactly 32 KB made it a third slower.
  The indexer's block scores are an fp32 matrix product (`t_idx_score_mm`). The best
  512 blocks are picked by `t_idx_select_few`: a 2048-score sample gives a
  cutoff, the ~1000 blocks above it are sorted out in threadgroup memory. It
  reads each score about once, `t_idx_select` (`SG_SEL_OLD=1`) 32 times: 0.43
  against 65 ms for 256 tokens at 129k (`make bench-select`, checked against a
  CPU sort), and a 2048-token tile there 5.7 against 10.7 s, same tokens. Many
  equal scores at the cutoff fall back to reading every score. `SG_MM_HP=0`, `SG_MMQG_HP=0` and
  `SG_MM_SKP=0` go back to fp32. Against llama.cpp one-token logits
  (2400-token prompt, 1121 forced positions) fp32 agrees on 1073 top tokens
  and fp16 on 1079; mean KL is 0.0078 for both.
- KV rows live in VRAM only. `SG_KV_TYPE=f32|q4|q8` picks the row format:
  q8 by default (36 bytes per 32 values, mean logit cos 0.9997 against f32),
  q4 past 64k positions (0.9967 with the plain rule; since 2026-12-27 it stores closer, see 10o). `SG_KV_HOST=1` keeps the older f32 copy in
  host memory, which the grouped path needs. `SG_KV_GIB` overrides the
  computed KV/SSM VRAM reserve.
- Decode does not need the prompt tile's buffers (0.73 GiB at 2048 tokens, plus
  0.35 GiB of expert staging). When the prompt is done `ml_tile_lend` gives that
  VRAM to the most used 256 MiB host chunks and frees their RAM. The records keep
  their offsets, only the buffer behind the chunk changes. This matters past
  ~5.8 GiB of host memory mapped by a token: the driver then remaps it on every
  token (100 tokens: 3.1 s at 5.76 GiB, 6.1 at 5.94, 8.7 at 6.05). 120 tokens
  after 129k: 23.8 -> 5.7 s. `SG_LEND=0` turns it off; drafts, MTP and the
  self-test do not use it.
- RAM for other apps: below 28% free memory (as macOS reports it) whole host
  chunks are given back, as many as it takes to get to 32%; they return above
  36%. With enough free memory every expert stays in RAM or VRAM.
  - Prompt (`ml_ram_adapt`, checked at every layer): the missing records come from
    the model file into the staging buffers, a layer ahead of the GPU. 30k prompt
    with another program taking 4 GiB midway: swap +0 instead of +822 MB, 59.1
    instead of 56.8 s, same text.
  - Decode (`ml_ram_decode`, every 0.5 s, at most 3 GiB): the GPU picks experts
    itself and cannot wait for the SSD. The missing chunks hold the least used
    records of each size class, their addresses point at a resident. A token that
    used one has the record read into the place of another little used one and runs
    again from that layer, whose input and recurrent state the first run kept.
    300 tokens after 3k: 9.3 s with everything, 11.2 / 13.8 / 18.4 s without
    1 / 2 / 3 GiB (65 / 166 / 317 second runs), same text. 900 tokens with
    another program taking 4 GiB: swap +0 instead of +631 MB, 32.5 instead of 27.3 s.
  - Drafts, MTP and the self-test keep every record in decode.
  - At most 25 chunks (6.25 GiB, `ML_MAP_CHUNKS`) stay in decode however much memory
    is free. With 26 or more in use the driver maps them anew for every token: Qwen4
    GSQ-RCO IQ3_XXS (28 chunks) took 336 ms a token with all of them, 190 without 2,
    61 without 3, SSD reads and second runs included. Same text each time.
  - The chunk to give back is the one that leaves every size class the largest part of
    its records, and at least a fifth of them in RAM: a small class can sit in one chunk.
  - Experts larger than VRAM and RAM together (`g_ram.base`; Qwen4 UD-IQ4_XS, 16.25 GiB): the
    same mechanism from the start. 25 chunks are loaded, the rest never: each layer's least
    used experts (93 of 256) are placed in those. Prompts read them from the file into the
    staging buffers, short tiles too (`ml_t_from_file`); decode reads and runs again. At first 6.5 tok/s:
    1.8 second runs and 13 experts a token, 93 of its 153 ms; 12 to 14 since plan 3.7 (10n), on other texts. A size class that would need
    more than one submission can map is cut in two. No drafts, MTP or self-test.
    KL 0.0073 against the file's own CPU reference (66 rows, same top token in all).
    With 1.5 GiB of UD-IQ2_XS's experts left out: same text, every record checked.
  - `SG_RAM_KEEP=1` turns it off (but for the 25), `SG_RAM_DROP=n` always gives back n chunks (tests).
- Files with many expert sizes (Qwen4 GSQ-RCO IQ3_XXS: 14 classes, IQ1_M to IQ3_S):
  - A class is one record size in one set of formats. By size alone, layers 26 and 28
    shared a class; a missing record's address then pointed at one in another format,
    which read as NaN, and the router picked expert 4294967295.
  - One submission per class change would be 30 a token. Layers share a submission until
    their host chunks exceed 20 (`ml_sub_plan`).
  - IQ2_XXS, IQ3_S and IQ1_M have 8-bit kernels, checked at start like the others. Dense
    IQ4_XS is turned into IQ4_NL at load: the same codes, a fp16 scale per 32 weights.
  - Against the CPU (66 rows): KL 0.0089 plain, 0.0086 drafted.
  - 120 tokens: 17 tok/s, UD-IQ2_XS 36 in the same conditions. About 40 ms a token and 18
    for second runs. Drafted 7.2: its steps need all 28 chunks.
  - Loss on given text, GSQ and UD-IQ2_XS: 1.917 / 1.880 (868 tokens, prose and C) and
    2.109 / 2.044 (568 tokens of a manual page; paired difference 0.066 +- 0.032). Both
    with unsloth's IQ4_NL n-gram table.
- `SG_CTX` sets the context (default: prompt + output rounded up to 512, at
  most 262144). Every reserved position takes VRAM from the expert arena.
- `SG_SESSION=file` saves the conversation state and resumes from the longest
  checkpoint that is a prefix of the new prompt.
- The arena is capped at 4 GiB when any path binds it by offset (no tile
  prefill, no onecb decode, or a run long enough for the indexer to select
  keys), and at 4.5 GiB otherwise, the largest private buffer the driver
  allocates. Uncapped at 4.13 GiB, decode after a 2100-token prompt failed at
  layer 26.
- Tile attention uses `t_attn_pair`: fp16, one thread per (query head, key)
  pair, so scores need no sum across lanes. `SG_PAIR_ATTN=0` goes back to the
  fp32 `t_attn_flash` (2.4x slower), `SG_FLASH_ATTN=0` to the first core;
  `make bench-attn` compares the three without a model.
- Host experts are always copied to VRAM before a tile uses them. Tiles of 64
  tokens or more (`SG_TILE_STAGE_MIN`) copy a layer's whole host part ahead,
  about 0.9 s per tile over all layers. Shorter ones copy only the experts
  they use, once routed (`SG_TILE_DEMAND=0` reads them in place, as before:
  a 32-token prompt then takes 6.7 s instead of 0.7).
- Recurrent layers update their state in `gdn_seq_rows`, 8 rows a simdgroup and 4
  columns a lane (`SG_GDN_ROW=0` for the oldest kernel). What counts is how many
  registers a thread needs: 2048 tokens take 5.1 ms, 7.7 with a whole row in each
  thread. Slower still: k and q as constants (15), blocks of 16 tokens as in arXiv
  2406.06484 (11.7), k and q broadcast between lanes (8.9). 4096-token prompt:
  6.70 s, before 6.80-6.84.
- While one prompt tile runs, the next tile's PLE rows are read from
  the SSD. `SG_PLE_SYNC=1` turns that off; the logits are identical.

### genx: the general graph backend (`metalaxc run`)

`src/genx.{m,metal}` runs other GGUF models with shared kernels; an
architecture only fills a layer table. Families: qwen3, qwen35, qwen35moe,
gemma4 (dense), olmoe, lfm2/lfm2moe, nemotron_h_moe, nemochonk (10p) and those of 10h.

- Rows are repacked at load (`gx_format.c`) into aligned arrays: main bits,
  extra bits, small scales, fp16 scales. Prompt tiles run fp16 matrix kernels
  with one spare half4 per threadgroup row, which avoids bank conflicts.
- Experts are placed last, into what the VRAM limit leaves (`GX_VRAM_GIB`,
  default 7.4). `--hot FILE` records expert uses and places the most used
  ones in VRAM next time. The split never changes logits (byte-identical).
  Decode reads host experts in place; a prompt tile first copies the ones it
  needs into a VRAM stage. Keep the host part under 5.75 GiB, the most the driver keeps resident per submission.
- Attention for heads of 64 to 512 runs one thread per (query head, key)
  pair in fp16. A decode step with more than 64 keys is cut into up to 16 key
  ranges that `gx_attn_merge` combines, so one token fills the GPU too.
  In a prompt tile, consecutive tokens share one threadgroup and the keys it
  stages, up to 16 query rows (`GX_BATCH` caps the tokens; 1 = one per group).
  With one query head per key head (OLMoE) this is 4x faster than without.
  `GX_PAIR=0` goes back to the older kernel.
- Prompt tiles of 8 tokens and more use `gx_block_*`: scores and values as two
  block matrix products per 128 keys, a group being one query head and 32
  tokens (section 10k). `GX_BLOCK=0` goes back, `=n` sets the shortest tile. Tried without gain:
  8-token blocks, packed value weights, scoring without operand reordering.
- K/V rows are fp16 or 8-bit (`GX_KV=f16|q8`): blocks of 32 values with one
  fp16 scale, 36 bytes instead of 64. 8-bit is the default for nemotron_h_moe
  and Dory 2 with contexts over 32k tokens, else fp16 is faster (439 words of real text: nll 2.320 against 2.321 in fp16); Qwen3-4B
  loses a little (90 against 93 of 99 top tokens) and stays on fp16.
- A command buffer holds at most 64M token-key pairs of attention, so long
  prompts stay far from the GPU watchdog. `GX_PROGRESS=N` prints the time
  every N prompt tokens, `--dump-from POS` limits logits to the tail.
- A sliding-window layer keeps a ring of its window plus one tile of K/V rows,
  not the whole context.
- Rows of tile activations are 32 floats apart from a power of two (`GX_PAD`).
- Rotated weights (`prism.hadamard`, Ternary Bonsai 2 and 2.5): a product's
  input goes through signs and a blockwise Walsh-Hadamard transform
  (`gx_hadamard`, blocks of 128 to 4096), the embedding row through the
  inverse. q/k/v and gate/up share one transform. It takes about 1 % of a step.
- Steps of 3 to 12 tokens use `gx_mvp` (`GX_MVC` = longest such step, 2 tokens:
  `gx_mv2`). A weight is unpacked once for 4 tokens, whose inputs `gx_packx`
  first puts side by side in fp16; 12 rows share each input read. Reading
  inputs, not arithmetic, was the limit: fp16 alone gained nothing. Sums stay in
  fp32, because with fp16 sums LFM2.5 went from KL 0.005 to 0.033. Loops over
  register arrays there must be fully unrolled.
- Cost of a step against one token (Ornith 1.5 9B, 26 ms, cool): 2 tokens 1.3x,
  4 tokens 1.6x (2.1x with the older `gx_mv4`), 8 tokens about 2.9x (3.8x).
  Measure this from a cool start: throttling slows one token more than four.
- Its MTP head (measured in llama.cpp, 480 tokens): 1.80 tokens per step with
  one draft, 2.53 with two, 2.98 with three. Not built yet. Draft blocks
  (`nextn_predict_layers`) are skipped at load.
- Storing same-input matrices back to back and running them as one product
  gained nothing (Qwen3-4B, Ornith; identical output), so it is not done.
- Encoders are serial. Concurrent encoders give wrong output on this GPU even
  with a barrier after every dispatch.
- Correctness is measured against llama.cpp fed one token at a time. Its
  batched Vulkan prompt path deviates from its own one-token path.
- `GX_PROF=1` prints GPU time per operation, `GX_DEBUG=1` buffer digests.

## 9. iGPU

The UHD 630 does no compute. It shares DDR4 with the CPU, and the CPU is a real
compute participant (expert fallback, tokenizer, sampling); giving the iGPU
work would steal bandwidth from both with no compute advantage.

On this machine the internal display is driven by the *dGPU* unless the
graphics switch is set to integrated-only (`gpuswitch 0`, a macOS setting that
takes effect at logout/restart). With the display on the 5600M, WindowServer
and other GPU clients hold several GB of the 8 GB VRAM, the 6.5 GiB budget is
oversubscribed, and sustained runs stall for seconds at a time as the driver
migrates pages. The engine reports the setting when it can read it.

## 10. Thermal governor

Built (`src/pace.c`, both backends): macOS cuts the clocks of both chips by its
own thermal levels, not by die temperature. Under a long prompt
`machdep.xcpm.cpu_thermal_level` passes 100 after about a minute, then the GPU
falls from 50 W to 25-29 W at 80 C. Idling a quarter of the time from there
keeps it at 38 W while busy: Qwen4, 75k tokens, 400 s against 486-487 s
(two unpaced runs), pauses included. `SG_PACE=auto` was the default until 2026-12-27
(see "No more pauses" in 10n). Low power mode does not replace it: switched on after 90 s, with
pacing off from then on, the level stayed at 143, the GPU at 28-32 W, and the
prompt took 412 s; with pacing kept on it took 392 s (38 W while busy). Low
power mode for 80% of an earlier run gave 373 s.
Decode is not paced.
macOS 26.7 reports 100 seconds into any GPU load and stays there, so `auto` now
waits for more than 100. Heavy CPU load does go past it: after half an hour of
llama.cpp with experts on the CPU it read 136-168, the CPU stayed at 20% speed for
minutes at 64 C, and `auto` paused (12k prompt 72 s; 21.7 s once cooled). With the int8
kernels, one run each, pauses against none: 30k tokens 72.3 -> 53.4 s, 75k 196.3 ->
177.6 s (GPU at most 103 and 101 C, on average 90 and 94 C). The clocks still fall
after about 80 s of load; pausing then only ties. `SG_PACE=0.75` brings the pauses back.
The rest of this section is the original plan.


CPU and GPU share one heat pipe and one power budget; the SMC arbitrates and
has already demonstrated it will clamp the CPU to 800 MHz. The governor reads
SMC temperatures, fan RPM and power at 1 Hz (IOKit AppleSMC, user space) and
controls only what the engine owns: CPU worker count, ubatch size, and a
token-rate brake. Target: keep the package under the clamp, accept a smooth
20 % slowdown over a 3x cliff.

PowerGovernor, a separate menu bar app for heat and fans, runs on this machine and turns on low
power mode when the hottest sensor passes its threshold (70 C as configured),
releasing it 8 C lower. A 2100-token prefill crosses that within seconds. Run
timings through `tools/govbench.py -- <command>`: it waits for the release and
reports whether low power mode was on while the GPU was busy. It does not
change the governor's settings.

## 10a. One-command-buffer decode (SG_ONECB=1), measured 2026-12-18

Decode used to wait on ~90 command buffers per token: one per layer (the
router's top-k came back to the host to plan expert copies) plus two per
attention layer (host QSA selection and KV append). Each waited buffer costs
~155 us of dead GPU time on this driver, and a MTLSharedEvent handshake inside
one buffer ~87 us, so the fix is structural: resolve experts on the GPU.

- **Expert address table** (`xtab`, n_layer x 256 GPU addresses): an expert
  lives either in a VRAM arena slot or in its wired host record; the expert
  kernels (`matvec_group_xr`, 4 rows per simdgroup) read `xtab[topk[g]]` and
  run in place from either. Host records are read over PCIe at 6.5-6.9 GB/s.
- **Residency**: one submission can make at most ~23 x 256 MiB host chunks
  resident (24 fail with e00002bd). Buffers are split at expert size-class
  boundaries and each makes only its own class's chunks resident; with
  `SG_KV_GIB=0.3` both sets total 22 chunks and stay mapped (switching costs
  0.35 ms instead of 15-18 ms per submission).
- **Attention on the GPU**: KV moves to Private VRAM (`SG_ONECB_KVDEV`), the
  token's K/V row is appended with a copy kernel, and the harness context (80)
  selects every key, so attention needs no host step. The LM head is appended
  to the last buffer (`SG_ONECB_HEAD`).
- **Promotions** (`SG_ONECB_PROMOTE`): after the token, the host plans
  swaps from the read-back routing; the copies run at the start of the next
  token's buffer in three phases (fill temp, write victim to host hole, temp to
  slot). Every routed resident and every filled slot is pinned for the whole
  plan; without that an earlier layer's victim could be a later layer's routed
  expert, which then copied stale bytes (logits drifted from position 2).
- **Capture** (`SG_ONECB_CAPTURE`): the expert kernel copies each cold record
  into the VRAM temp as it reads it, so promotion skips the PCIe re-read.
  `cap_alloc` assigns temp offsets by simd prefix sum.
- Dense matvec: 4 rows per simdgroup for Q6_K/IQ2/IQ3 (`matvec_r`), and a
  Q5_K decoder with one aligned qs/qh dword per lane and branchless scale
  unpack (Q5_K qkvz 200 -> 138 us).

Driver facts found on the way: kernel stores through a pointer built from a
raw `gpuAddress` are silently dropped (write through a bound buffer); a
threadgroup reading back its own fresh device stores saw stale data; a buffer
offset past ~4 GiB is unreachable by binding (pointer access works), which
broke the old path at a 4.35 GiB arena.

| 59 decoded tokens, Qwen4-35B-A3B UD-IQ2_XS | decode wall | ms/token |
|---|---|---|
| old path (per-layer sync), 90.5% hit | 4.21 s | 71.4 |
| onecb + promotions + pinning | 3.04 s | 51.5 |
| + capture, Q5_K decoder, ssm_out 4-row | 2.91 s | 49.3 |

Free-run tokens are identical across all three (md5). Teacher-forced logits
against the old path: cos 1.0000000 at all 60 positions, argmax 60/60.
`SG_COLD=1` frequency admission made no difference on top (3.03 vs 3.04 s).

Remaining per-position GPU time (dispatch profiler, 12 tokens): expert
matvecs ~16 ms (cold records read over PCIe), promotion copies (victim
writeback still crosses PCIe), Q5_K qkvz, ssm_out, the GDN step, router.
Open: the victim writeback must stay while the cache is exclusive (host
records plus arena hold the model once, so an evicted expert has no other
copy); contexts past 80 need QSA selection on the GPU; encode cost (~8-10 ms
of CPU per token) is overlapped only by the split buffers.

## 10b. What other MoE engines do, checked against this machine (2026-12-19)

Read: PolyStrata/Strata docs (README, HOW_IT_WORKS, first fifth of
BACKENDS.md), Flash-MoE (Anemll fork) README, Splash README, Project Maya
CHANGELOG/README. Strata's paper and the rest of BACKENDS.md are unread (two
helper runs through a local model stalled without output).

| Idea | Who | Verdict here |
|---|---|---|
| CPU computes misses in place while the GPU runs cached experts | Strata, Maya ("whichever side measures faster") | Built (SG_CPU_PAR). The handshake hides behind GPU work (2.88 s vs 2.96 s), but the i9 does an expert in ~150 us, the same rate the GPU reads one over PCIe, and with promote-on-miss each CPU-run miss is re-read over PCIe for its swap, so CPU shares lose (3.05-3.24 s). Only worth it for misses that are not promoted, or with async promotions (below). |
| Copy experts ahead / off the critical path | Strata (copy-ahead in prefill), Maya | Built (SG_PROMO_ASYNC): writebacks as blits on the I/O queue during the next token, promoted experts run from their temp copy, slot fills two tokens later. 2.79 vs 3.05 s teacher-forced, logits cos 1.0, 0 bad records after decode. |
| MTP speculative decoding | Maya (94.6 -> 124.1 tok/s), Strata (1.2-1.8x) | Not built; the best open lever. Flash-MoE's break-even is for SSD-streamed experts, ours are 92% in VRAM. |
| Seed the expert cache from a saved usage profile | Strata, Maya | Built: from the prompt's own routing (`SG_SEED`), and from a saved profile (`SG_USAGE=file`). See 10d. |
| Pre-multiply scale and min by x in the dequant loop | Flash-MoE (+12%) | Not built; applies to Q5_K/Q6_K. |
| Custom caches, mmap'd experts, routing predictors | Flash-MoE: all lost | Not applicable (unified-memory, SSD case); our cache is the VRAM arena. |

The llamahub box on this network serves "Qwen4 35B A3B Strata" variants,
a working Strata reference for this model on CUDA hardware.

## 10c. MTP speculative decoding (SG_MTP=1, SG_SPEC=1), measured 2026-12-19

**Rechecked 2026-12-22, still a loss.** 300-token prompt, 128 tokens written:
plain 3.94 and 3.79 s, SG_SPEC=1 5.85 s, with SG_MTP_VOCAB=65536 5.61 s. A pass
costs 70 ms against 31 ms for one token (2.26x), so two tokens a pass cannot
win at any acceptance (52% on this prompt). MTP runs keep K/V in f32 and plain
ones in q8, so a near tie can change the text.
**DFlash 2** (gufo-org/Qwen4-35B-A3B-DFlash2-GGUF, blocks of 8): built, off by
default, wins only on predictable text so far. `SG_DFLASH=<drafter.gguf>` with
`SG_DFLASH_SPEC=1 SG_FREE_RUN=1 SG_ONECB=1 SG_PREFILL_TILE=1`.

- **Draft** (`src/dflash.*`): 5 layers over the attention inputs of trunk layers
  20, 24, 28, 32 and 36, with the trunk's embeddings and output matrix. 5.1 ms
  GPU for 3 drafts, 178 MiB of VRAM. Without `SG_DFLASH_SPEC` it only runs
  beside plain decode and counts hits.
- **Check** (`ml_few_step`): up to 4 tokens through every layer in one
  submission. `few_plan` lists a layer's distinct experts, `few_x` decodes each
  expert row once for all the tokens that chose it, `mm_few` does the other
  matrices. 4 consecutive tokens use 2.5x the experts of one.
- **Undo** (`ml_few_keep`): the recurrent states are restored and stepped again
  over the kept rows; K/V rows past them are overwritten later.
- **How many drafts to check:** while the product of the drafter's
  probabilities is at least `SG_DFLASH_P` (0.35).
- **Expert cache:** rejected drafts' routes count too. Counting only the kept
  ones raised cold reads from 144 to 182 a step.
- `SG_REPACK_ALL=2` is on with it: a 4-token step's matrix work goes from 42 to
  26.5 ms, but a prompt reads 10% slower.

At bf4fcbb, 127 tokens, two runs each, 7.0 GiB:

| Prompt | plain | drafted | speed | tokens a step |
|---|---|---|---|---|
| Python function | 3.79, 3.83 s | 4.30, 4.23 s | 0.89x | 2.39 |
| why the sky is blue | 3.85, 3.89 s | 4.05, 3.98 s | 0.96x | 2.76 |
| train problem | 3.91, 3.87 s | 3.27, 3.24 s | 1.20x | 3.43 |

A step costs 8-10 ms for the draft and 70-80 ms for the check, and reads
133-173 of 645-782 experts from host memory. Texts can leave plain decode's at
near ties: 10g has the cause. `SG_DFLASH_GAP=1` prints the gaps, which are a few tenths
off themselves.

The nextn block (blk.40) drafts the token after next, as llama.cpp's qwen4exp
graph_mtp does:
1. `eh_proj` takes `[rmsnorm(emb(t))*enorm ; rmsnorm(h_s)*hnorm_s]` for each of
   the 4 hyper-connection streams. h is the trunk's hc-wide residual before
   the output mixer.
2. One attention and MoE layer runs with its own KV.
3. `nextn.hc_head_*` then the shared `output.weight` produce the draft.

Its experts are class 2, which has only its bounce slots, so every MTP expert
runs from host memory: a class with only bounce slots never caches. KV rows
the block has not written (the prompt, and positions skipped by an accepted
pair) are masked out of its attention (`kv_valid`).

- **Acceptance** (60-token free run, prompt not run through the block): 52 of
  59 drafts (88%). In the speculative loop, 28 of 32 (87.5%), 1.84 tokens per
  pass.
- **Exactness:** the speculative loop writes the same 60 tokens as plain onecb
  decode (`SG_TOKENS_OUT`, md5 e708485b).
- **Rollback:** before the second token, every recurrent layer's conv, SSM and
  PLE state is copied to backups. A rejected draft swaps the backups back in
  and restores the PLE token history.
- **Speed: slower so far.** Plain onecb decodes in 2.73 s. The speculative loop
  takes 3.51 s with the second token as a full repeat of every kernel, and
  3.33 s with one expert dispatch for both tokens (`matvec_group_xr2`, which
  reads an expert routed for both tokens once). Per pass the GPU spends 85 ms,
  against 41 ms for one token (2.1x). The host-path draft step adds about
  13 ms.
- **Why the experts don't share:** `matvec_group_xr2` costs 352 us a call,
  against 158 for the one-token kernel. Decoding each 8-weight chunk once for
  both tokens changed nothing, so these kernels are bound by the number of
  distinct experts read, not by decode math. Consecutive tokens share few
  experts.
- **Dispatch overhead is small:** a dependent dispatch costs about 2 us
  (SG_GPU_PROBE2: 1.9 us at 1 threadgroup, 8.3 us at 1024). The decode is
  bound by work inside kernels. Note that the per-dispatch profiler samples
  about 1 dispatch in 6, so its us/pos column is about a sixth of the real
  time.
- **What could still pay:** the non-expert half of a pass (dense projections,
  mixers, head) also costs 2.1x, and there both tokens read the same weights.
  2-column dense matvecs need each mixer split into batched input
  projections, a sequential per-token state update, and batched output
  projections. With the draft step moved into the command buffer, the
  estimate is about 36 ms per token against 46 ms now. Experts stay at about
  2x a pass.
- **Mixer split (2026-12-19, later):** the pair path now runs each SSM layer
  (not the PLE layer) with its projections in pairs (`ml_ssm_pair`):
  - hc mixers, qkv, ba, ssm_out, the FFN mixer, the router, the shared expert
    and the output head go through `ml_mv2` (`matvec2`, `matvec_sw2` and
    `matvec_r2`, one dispatch per matrix for both tokens).
  - The conv and GDN steps run in order, with the backup copy between them.
  - Attention layers still run their mixers one token after the other.

  Still exact (md5 e708485b). The pass is 79 ms of GPU time (was 85) and the
  run takes 3.12 s (was 3.33), still behind plain decode at 2.73 s. A
  2-column call costs 1.4-1.7x a single one: Q5_K qkv 259 vs 150 us, Q6_K
  4096x2048 52 vs 31, hc up 24 vs 16, Q8_0 8192x256 28 vs 20. So the dense
  kernels are bound by decode math. The next step there is to decode each
  8-weight chunk once and apply it to both x vectors, which did nothing for
  the experts but should help where the weights are shared. The draft step
  (about 13 ms, host path, MTP experts copied through `stage`) belongs in the
  command buffer. With experts fixed at about 2x a pass, the ceiling is
  roughly 20% over plain decode.
- **Decode-once dense kernels and the draft in one buffer (later still):**
  - The 2-column kernels unpack each weight chunk once for both x vectors:
    `mv_acc2` for Q8_0, F32, aligned Q5_K, Q6_K and IQ2, and `matvec_r2` for
    Q6_K and IQ.
  - The draft step is one command buffer (`ml_mtp_step_gpu`): eh_proj, GPU
    attention over the rows the block has written, then the router.
  - The block's experts are read in place from host memory: xtab and the
    route buffers now cover layer n_layer, and capture is off for that layer.
  - That buffer first sat 8-13 ms between commit and start. Hazard tracking
    held it behind the I/O-queue writebacks into the same host chunks
    (0.25 ms with SG_PROMO_ASYNC=0). With `io_defer`, the plan's I/O buffer
    is committed only after the draft's, and the draft starts in 0.2-0.4 ms.
    Its GPU time is 8-12 ms, because it reads 13.5 MB of experts over PCIe
    alongside those copies.
  - Result: still exact (md5 e708485b), SG_ONECB_VERIFY 0 bad records. The
    spec loop takes 2.98-3.00 s against plain onecb at 2.81-3.04 s in the
    same session (thermal drift), so the two are at parity. A pass costs
    74 ms of GPU time, 1.73x a token.
  - Left to do: pair the attention and PLE layers, which still run their
    mixers one token after the other. Promote the second token's misses, which
    planning ignores. Keep the hot MTP experts in VRAM, which takes arena
    slots away from the trunk.
- **Attention pairs and second-token promotions:** the 10 attention layers now
  run as pairs as well (`ml_attn_pair`):
  - the q/k/v, indexer and output projections in pairs
  - both K/V rows appended before either token's attention core
  - the FFN mixer in pairs

  The planner also promotes the second token's misses: they are uncaptured,
  so they become host->temp fills in the list's free entries. Still exact
  (md5 e708485b), 0 bad records. Interleaved runs, plain vs spec:

  | Pair | Plain | Spec | Spec with SG_PROMO_T2=0 |
  |---|---|---|---|
  | First | 2.87 s (GPU 2.55) | 3.02 s (GPU 2.39) | 3.02 s (GPU 2.40) |
  | Second | 2.73 s (GPU 2.43) | 2.88 s (GPU 2.23) | |

  The passes now take about 8% less GPU time than plain decode in total.
  The draft step (33 x ~10 ms) eats that, and more: spec stays about 0.15 s
  behind. Second-token promotions change nothing measurable. A pass is about
  70 ms against 41 for a token (1.7x): experts at about 2x, the rest at
  about 1.5x. For spec to win, the draft has to drop to a few ms. Two ways:
  - keep the hot MTP experts in VRAM; at 6.5 GB/s, 13.5 MB of host reads is
    2+ ms
  - restrict the draft's lm_head to frequent tokens; a draft only has to be
    likely, not exact
- **Draft step breakdown** (SG_MTP_TRACE; SG_MTP_NOEXP and SG_MTP_NOHEAD are
  timing switches that make the drafts wrong). The draft is 6-7 ms of GPU
  time:

  | Part | GPU time |
  |---|---|
  | the block's FFN: 8 Q4_K experts, 13.5 MB read from host memory | ~3.5-4 ms |
  | head, SG_MTP_VOCAB=65536 | ~0.8 ms |
  | eh_proj, hc mixers, attention | ~2 ms |

  - SG_MTP_VOCAB=n scores only token ids below n. Acceptance on this prompt
    was the same at 32768, 65536 and the full vocabulary. It saves about
    1 ms a draft.
  - A perfect VRAM cache for the MTP experts would save at most 3.5 ms a
    draft, about 0.11 s per 60 tokens (4%), and it costs trunk slots.
  - Ceiling on this machine: a pair pass is about 1.7x a token because
    consecutive tokens share few experts. With a ~3 ms draft, 1.84 tokens a
    pass gives about (1.7 x 41 + 3) / 1.84 = 39.5 ms a token against 41 for
    plain decode: a few percent. Speculative decoding stays off by default.
    It pays only where a second token's experts are nearly free, which takes
    much higher expert overlap or a dense model.
- **Check correction:** the md5 used for free-run token checks earlier in this
  session hashed the line "gen: N positions" and not the tokens.
  `SG_TOKENS_OUT=file` replaces it. Teacher-forced checks (logits cos and
  argmax against lgOld.f32) were not affected.

## 10d. Qwen4 decode after the 2026-12-22 work

64 tokens after a 1k / 3k / 8k prompt: 2.90 / 3.06 / 3.10 -> 1.93 / 2.10 /
2.19 s. 600 tokens of real text: 33 tok/s. Against llama.cpp over 1121
positions: 1076 same top tokens, KL 0.0081 (before: 1077, 0.0080).

- **Next token prepared early** (`SG_PREBUILD=0`: off). Its command buffers are
  encoded while the current token runs. The larger part of the idle time was
  hazard tracking on the host chunks, which held each token 2-10 ms: they are
  untracked now and ordered by the shared event (`SG_HOST_TRACK=1`: tracked).
  Idle GPU time per token 11.8 -> about 2.5 ms.
- **Expert residency from the prompt** (`SG_SEED=0`: off). During the last tile
  (64 tokens or more) the prompt's most used experts are swapped into VRAM.
  Hit rate over the next 64 tokens 87-90 -> 96-97%. `SG_USAGE=file` picks the
  residents at load from earlier runs and updates the file afterwards.
- **Kernels.** Q8_0, Q5_K and Q6_K matrices are repacked at load
  (`SG_REPACK=0`: off, `SG_REPACK_ALL=0`: Q8_0 and the head only). Q5_K and Q6_K
  rows keep the parts of each 256 weights together: with whole-row arrays a
  prompt tile touched more cache lines than the L0 holds and read 10% slower.
  Also a parallel-rank top-k, q and
  k normalized in one dispatch, a float4 GDN step and F32 rows padded off the
  8 KB stride (`SG_SMALL_FAST=0`: off).
- **Expert prompt kernels compiled per type** (`SG_MM_SPEC=0`: off): the
  decoder's type tests cost 16-20% of the expert products. The dense prompt
  kernels and the one-token expert kernel gained nothing from it.
- **Short inputs** (`SG_TAIL=n`, default 8): up to n new prompt tokens run
  through decode. A 2 / 5 / 8-token follow-up: 0.41 / 0.46 / 0.52 -> 0.24 /
  0.37 / 0.50 s.
- **Self-tests** at start-up run only with `SG_SELFTEST=1`.

Measured and not built or left off:

- **Drafts verified in pairs** (MTP, or n-grams looked up in the context). A
  pair takes 46 ms of GPU time against 26.4 for a token (1.74x), so certain
  drafts would gain at most 15%. MTP: 68% accepted, 100 tokens in 3.63 s
  against 2.81 s. The pair path also stops at position 2048. Lookup drafts were
  only simulated, on two texts: 1-13% of the tokens found by a 3-token match.
- **Tiles of 4096**: half the expert copies, 3% less time at 8k tokens. Allowed
  (`SG_TILE=4096`), not the default, as sessions resume at tile starts.
- **A smaller file**: about 12 MB of experts per token still cross PCIe, some
  2 ms of 28, and prompt copies overlap the GPU's work. Estimated, not tested.

## 10e. Drafting in the general backend (2026-12-25)

`metalaxc run MODEL --draft FILE`, or `SG_DRAFT=FILE` for the server, with a DFlash 2
drafter. A step runs the last token and up to 7 drafts as one tile.

- **Taking drafts back.** Attention rows of refused tokens are overwritten by the next
  step. Recurrent layers (gated DeltaNet) cannot be rewound, so their state stays one
  step behind: a step keeps its inputs, and the next one first replays the accepted
  ones into the state, then runs its own tokens without storing them. Nothing is
  copied per token. `spec_flush` catches up before anything but another step.
- **What a step costs**, next to one of 4 tokens: 2 tokens 0.77, 6 tokens 1.28, 8 tokens
  1.62. On Qwen3.5 4B: 16.7, 21.5, 28.9 and 35.6 ms for 2, 4, 6 and 8.
- **How many drafts.** The number with the most expected tokens a second, from the
  drafter's own odds, corrected by how often it was right lately, and measured times.
- **What made it pay** (Qwen3.5 4B, one prompt, 160 tokens; plain 73 tok/s): first
  version 92; the drafter's matrices in 8 bits and its output cut to the first 98,304
  token ids 110 (each alone is worth about 7); kernels for 6 tokens and the corrected
  odds 113.
- **Blocks of 8** also for drafters made for 16: Ornith 1.5 72 against 68 tok/s,
  Bonsai 2 9B 97 against 89.
- **Same text?** Greedy: identical for Qwen3.5 4B and Bonsai 2 9B on the prompts
  tried. Ornith left the plain text after 58 tokens, at a tie (22.41 against 22.36);
  float kernels without drafts leave it at the same place. Sampled with a fixed seed:
  steps of 1 and of up to 8 tokens gave the same text for 8 of 8 seeds, but 7 of 8
  differ from plain sooner or later, as do 8 of 8 with float kernels and no drafts.

| Switch | |
|---|---|
| `GX_SPEC_T=n` | always n tokens a step |
| `GX_SPEC_TRACE=1` | one line per step: drafts, odds, times |
| `GX_DRAFT_B=n` | rows of a drafter block (8) |
| `GX_DRAFT_V=n` | token ids the drafter can choose from (98304) |
| `GX_DRAFT8=0` | the drafter's matrices in float |

Works for attention, gated DeltaNet with heads of 128, and Inkling 2 with its short
convolutions and repeated blocks. Not for Mamba-2, the short convolutions of LFM2 and the
looped layers of Dory 2 yet.

## 10f. 8-bit writing in the general backend (2026-12-25)

One token through a matrix (`gx_mvd`), up to 8 tokens of a drafted step (`gx_mvd2` to
`gx_mvd8`) and the experts (`gx_mvxd`) run in the native 8-bit dot, for 14 weight types.
The token's values are rounded to int8; the weights already are small whole numbers and
stay exact. Every kernel is compared with the CPU at start (0.2 s) and left out if a
result is wrong. `GX_MVD=0`: the float kernels.

Written tokens per second after a 2,048-token prompt, float to 8-bit: Qwen3.5 4B 60.8
to 69.3, Ornith 1.5 9B 37.6 to 45.8, Bonsai 2 9B 44.3 to 63.2, Bonsai 2.5 27B (PTQ1_0)
13.5 to 21.3, Gemma 4 12B 22.1 to 24.8, LFM2.5 24B 66.5 to 72.8, Dory 2 4B 42.4 to 46.7.
LFM2.5 8B and OLMoE: 1 % or less.

A warning from this comparison: the build used as "before" did not know Bonsai 2 yet
and wrote noise at full speed. A speed counts only after the text has been read.

### Models that barely fit

Bonsai 2.5 27B as Q2_0 wrote 4.1 tok/s where llama.cpp wrote 7.4. The engine had 7.94 GiB
in private buffers on the 8 GB card. Two changes, both in the loader:

- **The word table goes to RAM** when the weights take more than 6.5 GiB and the file has
  a separate head (`embd_host`; `GX_EMBD_HOST=0/1`). It is read one row per token.
- **Repeated scales are stored once.** Q2_0 has a scale for every 64 weights, the ternary
  models have one for 128, so all 401 matrices of the file hold each scale twice. The
  loader checks every pair and turns such a matrix into PQ2_0 (`pair_scales`;
  `GX_PAIR=0`): the same values in 34 bytes instead of 36.

Short test (512 tokens read, 48 written, one run each): 3.3 tok/s before, 21.3 with the
table in RAM, 24.1 with both. The written text is the same with and without the pairing,
and the same as from the PTQ1_0 file. Full length (2,048 read, 128 written, two cool
runs): 123 read and 23.4 written, against 56 and 7.4 in llama.cpp; the PTQ1_0 file 123
and 23.3.

## 10g. Drafted steps for Qwen4, and in the server (2026-12-25)

`ml_draft_step` runs a token and up to 3 DFlash 2 drafts (`SG_DFLASH=FILE
SG_DFLASH_SPEC=1`, or `--draft` for the server).

- **Its own small tile.** Drafted steps need a tile's buffers, so the prompt's could not
  be lent to host chunks as in plain decode. The server then mapped 5.8 GiB (32k
  context) or 6.5 GiB (131k) of host memory, past what the driver keeps mapped, and a
  step took 94 or 200 ms at 47 ms of GPU time: 22 and 10 tok/s against 37 and 36
  without drafts. With a tile of 4 rows (`ml_drafts.B`) the prompt's VRAM is lent again:
  44.9 and 42.5 tok/s.
- **Short turns.** Up to 24 new prompt tokens go through the same steps, nothing
  drafted (`ml_draft_feed`); no buffers change hands.
- **Same text?** Steps of 1 and of up to 4 tokens: identical text in 12 of 12 turns with
  one slot, and identical logit gaps at 254 of 254 positions. With two slots 1 of 12
  sampled turns differs, always the same one: the batched attention changes kernels at
  `pos0 >= 256`, so a step that crosses position 256 rounds differently there. State
  hashes at every checkpoint before that point are equal. Two chats taking turns and one
  after the other: identical. Against plain decode the text can differ, see next.
- **Why it differs from plain decode** (2026-12-26, before drafted steps had 8-bit
  experts too, 10m). Plain decode runs the experts in
  `mv_xdot`, which rounds the activations to int8; a drafted step runs them in `few_x`,
  in float. One prompt, 81 positions up to where the texts split: steps of 1 and of up
  to 4 tokens give the same logits to the byte, so batching, undo and rejected drafts
  play no part. Plain decode is 0.146 rms away from them, and at the split it leads with
  the other token by 0.16 where the drafted step leads with its own by 0.44. With
  `SG_XDOT=0` plain decode picks the drafted token too (by 0.41), 0.090 rms away; the
  rest was not traced, the other matrices use different kernels as well. The CPU in
  fp32 picks the drafted token by only 0.07, so it was a near tie, though neither gap on
  the GPU showed it: at that position they are off by 0.23 (plain) and 0.37 (drafted).
  Against the CPU over the 81 positions: plain 0.161 rms, KL 0.0043, 80 same top tokens;
  drafted 0.132, 0.0027, 81. Over 1120 tokens the 8-bit experts made no measurable
  difference to the loss (`mv_xdot` in section 8).
- **What it gains.** Command line, three prompts: 37.6 to 57.2 tok/s. A chat in the
  server gains less: stories are hard to guess (1.6 tokens a step, about even), lists and
  rewrites give 2.5 to 3 tokens a step.

## 10h. Inkling 2 Mini, gpt-oss 20B and Gemma 4 26B (2026-12-25)

All three run in `genx`, with the experts that do not fit in VRAM read from RAM.

- **Formats.** IQ1_S, MXFP4, NVFP4 and Q5_0 are new. The CPU decoders match llama.cpp
  exactly on real tensors, the GPU ones are checked by `make bench-genx`.
- **Inkling 2 Mini** (`inkling2_loop`): its middle layers run several times with the same
  weights. The weights are placed once (`gx_layer.own`), the K/V rows and the short
  convolutions exist once a pass. Attention has learned relative positions instead of RoPE.
- **gpt-oss**: biases on every projection and expert, an attention sink a head, windows on
  the even layers, the SwiGLU of its reference code (`gx_xact`).
- **Gemma 4 26B**: a dense layer and experts side by side on the same input, each with its
  own norms (`ffn_beside`); the router reads the layer's input scaled by a vector.
- **Joined `gate_up` experts** stay one matrix, the activation splits its output.
- **Same as llama.cpp?** Next-token logits, one token at a time with the 8-bit kernels:

  | Model | text | same top token | KL |
  |---|---|---:|---:|
  | Inkling 2 Mini | 58 positions | 57 | 0.002 |
  | gpt-oss 20B | 39 | 39 | 0.001 |
  | Gemma 4 26B | 109, a chat | 108 | 0.007 |

  On plain text without a chat around it Gemma is unsure and small rounding shows: KL 0.087,
  and 0.037 between two llama.cpp runs with other layers on the CPU.
- **Tokenizers.** Added the splitting rules of gpt-4o and Inkling. Gemma 4's was wrong
  before (it wrote spaces as "\u0120"): `metalaxc tok` is fixed, and its accuracy numbers from
  before this date were measured on garbled text. All four agree with llama.cpp on edge
  cases and on files of up to 58,910 tokens.
- **8-bit kernels for experts** were never used in `genx`: they were set up before the
  experts were placed and skipped for having no buffer yet. Fixed.
- **Context in the server.** The K/V rows are allocated after the weights now, and get
  shorter when they would not fit (`kv_open`). Before, Bonsai 2.5 27B with 65,536 tokens
  took 11.1 GiB on the 8 GB card and slowed to a crawl.
- `tools/serve.py` has no chat format for these three yet.

## 10i. Experts follow the text in every MoE model (2026-12-25)

What `metal-slabs` does for Qwen4, `genx` now does for all of them, in two parts.

- **Moving (`follow`).** After the prompt, and every 16 written tokens, the RAM experts the
  text uses most trade places with the VRAM experts it uses least, within a layer. Use fades
  by 0.8 each time, a trade must gain 2.0 uses, 64 trades at most. They go through two 64 MiB
  shared buffers, so the GPU never maps the big RAM pools for it. The weights only change
  places: the text of a run is the same with `GX_FOLLOW=0`.
- **Small buffers (`bounce`).** One submission can map about 5.75 GiB of host memory. When the
  RAM experts are bigger than that (Gemma 4 26B), two submissions a token would each throw out
  what the other had mapped, and that cost far more than the reading itself. So some layers do
  not map their RAM experts while writing: the GPU signals after routing, the CPU copies the few
  experts the token needs into a small buffer, the GPU goes on. A token stays one submission.
  `GX_BOUNCE=n` forces n layers.
- **The policy was chosen with a simulator**, `tools/expert_sim.c`: record a run once with
  `GX_TRACE=file`, replay any policy in a moment. Experts read from RAM per written token,
  swaps included, 256 tokens after a 1,536-token prompt:

  | Model | in VRAM | fixed places | moved after the prompt | and every 16 tokens |
  |---|---:|---:|---:|---:|
  | Gemma 4 26B | 44% | 125 | 48 | 26 |
  | Qwen3.6 35B | 51% | 157 | 56 | 35 |
  | gpt-oss 20B | 64% | 35 | 20 | 2.5 |

## 10j. Longer blocks, spare room, fewer small steps (2026-12-26)

Everything here is in `genx`. Speeds are an A B B A series from the same heat, 2,048 tokens read
and 96 or 128 written.

- **Blocks of 2,048 tokens for experts.** The RAM experts cross PCIe once a block, whatever its
  length, so four times longer blocks cost a quarter of the traffic. A long block needs wide
  working memory, which would push experts out of VRAM, so only the experts see all of it:
  attention, convolution, gated delta net and Mamba-2 take it in slices of 512 (`GX_SLICE`).
  Dory 2 too: it unpacks the weights of its loops once a loop and block (+5%). Inkling stays at
  1,024: with 2,048 it reads 22% faster and writes 6% slower. Dense models gain nothing and stay
  at 512. `--tile N` overrides the choice.
- **RAM experts are loaded while the GPU computes.** They took 13 to 24% of the reading time, and
  nothing else ran meanwhile. Now a second queue copies the next layer's into the stage while the
  main queue does that layer's attention and the rest. All of a layer's, for the block's choice
  is not known yet, but a long block uses most. The stage is refilled in two parts, gate and up
  as soon as they are done, then down, so every matrix kind has a fixed place in it. Shared
  events order the two queues. A wait inside a command buffer holds the whole GPU, the copies
  too, until the watchdog ends it: it has to be the first command of a new buffer. Blocks under
  1,024 tokens fetch what they use, as before. `GX_EARLY=0` turns it off. The text is the same.

  | Model, 2,048 tokens | reading before | after |
  |---|---:|---:|
  | Gemma 4 26B | 525 | 737 |
  | Qwen3.6 35B | 606 | 772 |
  | gpt-oss 20B | 649 | 780 |
  | Cascade 3 30B | 690 | 796 |
  | LFM2.5 24B | 1,050 | 1,059 |
  | Inkling 2 Mini, blocks 512 -> 1,024 | 226 | 355 |
  | Qwen3.6 35B, 16,384 tokens | 393 | 462 |

- **Spare room.** The working memory of a long block and the stage for RAM experts lie idle while
  one token at a time is written. Then they hold copies of the RAM experts the text uses most
  (bit 30 in the slot table), and one-token steps work in small buffers of their own. The next
  block of a prompt takes the memory back; the originals never left RAM, so nothing is copied
  out. A copy costs half a trade, so `follow` prefers it. Gemma 4 26B writes 14.8% faster with
  it and the text is the same to the token. Off with a drafter, whose steps need the stage.
  `GX_ROOM=0` turns it off.
- **8-bit prompt experts (`gx_dotx`).** The experts of a prompt block use the same patched dot
  product as the dense layers when a block sends at least 16 tokens to an expert (`GX_DOTX_MIN`).
- **Trades in both directions at once.** While one batch of experts leaves VRAM, the batch before
  it enters, on two queues.
- **Fewer small steps.** On this card each dispatch of a one-token step costs about 3.5 us
  whatever it does, and a 32-layer hybrid had over 700 of them. So the norm writes its result in
  int8 too, the three rotations and norms of attention are one dispatch, so is everything before
  the delta net's state update and everything after it, and matrices that read the same input lie next to each
  other in VRAM and are one product (`joins`). Packing to int8 has to keep one lane per four
  floats: with eight times that a lane, the merged kernels were slower than separate steps.
  `GX_MERGE` is a sum of 1 norms, 2 activations, 4 rotations, 8 before and 16 after the state
  update, 32 Hadamard, 64 joined products; 0 turns all off. The text is the same with any value.

  | Model | writing before | after |
  |---|---:|---:|
  | Qwen3.5 4B | 70.9 | 77.0 |
  | Dory 2, 2 loops | 46.9 | 48.8 |
  | Cascade 3 30B | 46.6 | 48.3 |

- **Block attention for heads of 64 and 256** as well as 128 (`GX_BLOCK`; rewritten since, see 10k).

  | Model | reading, before | after | writing, before | after |
  |---|---:|---:|---:|---:|
  | Cascade 3 30B | 381 | 657 | 54.6 | 55.9 |
  | Gemma 4 26B | 220 | 428 | 17.7 | 19.7 |
  | Qwen3.6 35B | 294 | 542 | 41.0 | 40.7 |

- **Does it stay accurate?** Loss on the true next token, against full precision everywhere:
  LFM2.5 8B 4.115, 4.089 with the 8-bit experts (1,024 positions); Gemma 4 26B 4.677, 4.661 with
  them and long blocks (2,048 positions).

## 10k. Attention again, and how to write a kernel for this card (2026-12-26)

- **One token (`gx_one_*`).** A simdgroup takes one range of the keys (up to `GX_SEGS` ranges) for
  one to three query heads that share them. A lane reads its 16 bytes of up to 16 keys at once, and
  the lanes add up their parts of the scores by exchange (`gx_sums`), without threadgroup memory.
  Per layer 129 -> 50 us (heads of 256, 2k keys), 472 -> 237 (128, 16k), 728 -> 178 (512, 2k).
  `GX_ONE=0` goes back to the pair kernels.
- **A block of the prompt (`gx_block_*`).** A group is one query head and 32 tokens and takes 128
  keys at a time. Operands stay in pairs of fp16 as they are stored, and each thread reads all of
  its share of a part at once. TFLOP/s at 4,096 keys:

  | head size | pair kernel | first block kernel | now |
  |---|---:|---:|---:|
  | 64 | 0.74 | 2.12 | 3.03 |
  | 128 | 1.44 | 1.95 | 3.13 |
  | 256 | 1.40 | 0.88 | 3.20 |
  | 512 | 0.86 | | 3.02 |

  The sums of the scores are fp32 for heads of 128 and more. fp16 is a tenth faster, but Gemma 4
  does not scale its scores down, and its loss is lower with fp32 (12B: 7.65 against 7.76 to 7.87).
- **8-bit K/V rows** (Dory 2, Cascade) only for contexts over 32k tokens: `gx_one_*` reads fp16.
- **Writing with it**, A B B A: OLMoE 93 -> 185 tok/s (one query head per key head, so the pair
  kernel had 2 to 3 groups doing the same work), Bonsai 8B 66 -> 77, Dory 2 53 -> 60; at 8k
  tokens Dory 2 +10%, Cascade +4%; at 16k Qwen3.5 4B +6.5% (reading +27%).
- **Dory's scan** reads the inputs of four tokens ahead: 8 -> 5.5% of the reading time.

What the measurements say about RDNA1 behind Metal:

- **Waiting for memory.** A thread that reads one piece per loop turn waits each turn. Read
  everything a step needs first, in one unrolled loop, then compute.
- **Registers.** The compiler moves all reads of an unrolled loop to its start. If they do not fit
  in 256 registers it spills to memory: two to four times slower, visible as hundreds of extra
  buffer instructions. Even without a spill, a kernel that uses all registers runs few groups at
  once. `GX_LOOP` keeps a loop a loop; where the compiler unrolls anyway, a length it cannot know
  helps (`n32` in `gx_block_body`).
- **Branches.** `?:` on arrays between lanes became 290 branches; bit masks and `simd_shuffle(x,
  lane ^ b)` (one instruction) do the same without any.
- **Rows a power of two apart** fall into the same cache sets: the 8-bit matrix product drops from
  4.8 to between 0.8 and 2.6 TMAC/s without the 32 bytes of padding.
- **No help where the arithmetic is the limit**: reading two chunks of weights at once in `gx_mvd` gains
  nothing, four lose 25%; the 8 reads of `t_attn_pair` (Qwen4) in one go gain 4% of that kernel.
- **Where it ends.** The 8-bit product runs at 4.5 to 4.9 TMAC/s; larger scale blocks, other
  staging sizes, other orders and paddings gain nothing. (It was not the end: 10n.) Unpacking weights to int8 moves 330 GB/s,
  all the VRAM has.
- **A timer has to be like the engine**: private buffers (a shared one is read over PCIe), the
  same row padding, fast math off, the same threads per group, bursts of 30 ms and more. Each of
  these has misled us once.

## 10l. Pictures, video and sound (2026-12-26)

`src/see.c` keeps the pictures of a prompt for both backends. `src/vision.m` runs three
encoders on the card (qwen3vl_merger, gemma4v, inkling2v); Gemma 4 12B has none, only
projections, done on the CPU in `src/unified.c`. `tools/serve.py` turns the APIs' pictures,
videos and sounds into tokens.

- **Sizes.** Google's processor enlarges a small picture until it fills the budget of 280
  tokens; llama.cpp does not (640 x 488: 266 tokens against 130). We follow Google.
- **Video.** Gemma: 32 single frames of 70 tokens, each after its time. Qwen: 2 frames a second,
  joined in pairs.
- **Both ways.** Gemma's picture tokens see each other in both directions, so a picture goes
  through in one tile, and the tile and the mixer's slice grow with it.
- **Inkling:** picture rows skip the norm that word rows go through.
- **Memory.** Encoder matrices are streamed two layers at a time.
- **The matrix kernel** adds a few products in fp16 before each fp32 sum. Against the encoder in
  exact fp32 numpy (Qwen3.5 4B, 266 tokens; relative error, worst cosine of a row):

  | products added in fp16 | error | worst row |
  |---:|---:|---:|
  | 4 (`VI_HALF 1`, used) | 0.024 | 0.964 |
  | 8 | 0.031 | 0.979 |
  | 16 | 0.053 | 0.807 |
  | 32 | 0.059 | |

  Holding 32 products in registers and adding them in fours is as exact, but spills: three times slower.

**First-generation DFlash** files load too (`v1` in `src/dflash.m`): the same layers without
convolutions and selector, and causal or not per layer. On two models it keeps as many
drafts as DFlash 2 on the prompt tried: 3.73 and 3.73 tokens a step on Qwen3.5 4B, 3.57 and
3.38 on Ornith 1.5.

## 10m. A saved accuracy test, and 8-bit experts in drafted steps (2026-12-26)

- **`make test-accuracy MODEL=... DRAFT=...`** compares Qwen4's decode with the CPU's
  fp32 logits at 170 positions (prose, Python, a question), 40 seconds for plain and
  drafted steps together. The reference, `tests/qwen4_ref.txt`, holds the 32 best tokens
  of each position (85 KB). It fails over a mean KL of 0.01; with the experts left out
  the KL is 9.3.
- **The CPU reference uses all cores** (`sg_mv`): 2.4 s a token, 15 before.
- **`few_xdot`** (`SG_FEW_XDOT=0`: `few_x`) runs a drafted step's experts in int8, as
  `mv_xdot` does for plain decode, checked against the CPU at every start. The experts
  were 45% of a step. 160 tokens, A B B A: 52.4 and 53.3 -> 49.7 and 49.8 ms a step.
- **What it costs.** One text, so read small differences with care:

  | | KL | rms | same top token |
  |---|---:|---:|---:|
  | plain, int8 (the default) | 0.0057 | 0.290 | 161 of 170 |
  | plain, float | 0.0056 | 0.272 | 164 |
  | drafted, int8 (the default) | 0.0080 | 0.288 | 163 |
  | drafted, float | 0.0051 | 0.283 | 162 |

  A quarter of what int8 adds to the drafted steps' KL comes from one position (0.08 ->
  0.20). The rounding is the one plain decode already uses.
- **n-gram rows of a prompt: `pread` past the file cache, not the mapped file**
  (`sg_ple_gather`). More threads on the mapping had not helped (32,768 cold rows: 517 to
  762 ms with `dispatch_apply`, 593 to 1,259 with 32 to 128 threads): page faults hold each
  other up. 29,696 random rows of the 38 GiB BF16 table, seconds:

  | Threads | Mapped | Mapped, `MADV_RANDOM` | `pread` | `pread`, `F_NOCACHE` |
  |---|---|---|---|---|
  | 12 | 0.53-0.87 | 0.31 | 0.29 | 0.29 |
  | 24 | 0.44-0.81 | 0.26 | 0.19 | 0.18 |
  | 48 | 0.59-0.92 | 0.34 | 0.17 | 0.15 |
  | 96 | 0.79-0.95 | 0.35 | 0.16 | 0.15 |

  A 1,856-token prompt with that table: 3.32 and 3.46 s before, 3.03 and 2.96 s after, the
  wait for the rows 0.50-0.54 to 0.11-0.12 s, same text. A drafted step's 64 rows go
  through `dispatch_apply`: 1.0 ms, mapped 2.0, 48 threads 1.6.
- **BF16 or IQ4_NL n-gram table with UD-IQ2_XS** (38.1 or 10.7 GiB; the rest of the file is
  the same). Mean loss, 568 tokens of a man page: 2.0276 and 2.0437, paired difference
  -0.0161 +- 0.0056; 868 tokens of prose and C: 1.8804 and 1.8798, +0.0006 +- 0.0062. With
  GSQ-RCO IQ3_XXS: 2.1091 and 2.1093, 1.9221 and 1.9172. Decode is as fast with both (31.1
  and 30.7 ms a token, CPU equally throttled): 299 tokens waited 14 ms for their rows.

## 10n. Past 1,000 tok/s: measuring, and the 8-bit product again (from 2026-12-26)

**The timing script (`tools/abbench.py`).** Two builds or two settings in the
order A B B A on one model: each run starts at 64 C or less with the CPU's heat
level at 100 or less, reads 2,000 tokens and writes 128; clock, watts and
temperature are sampled every second, the text is saved and compared, and runs
under low power mode or a CPU limit are thrown away. It holds the fans up for
the test and gives them back. About 25 s a run plus the cooling.

- The same build as A and as B, Qwen3.5 4B: reading 822.2 and 823.4 tok/s,
  writing 83.74 and 83.61, the same text four times. So 1 % is visible there.
- Qwen4, one run each: 590 and 606 (2.7 %), 34.1 and 35.3 (3.3 %). It moves
  experts, and one run a side is not enough: use the four.
- The card is at its limit of 50 W in all of these, at 970 to 1,110 MHz. A
  faster kernel that burns more only lowers the clock: work per joule counts.

**Accuracy gates for the general backend (`tests/test_accuracy.sh`,
`tests/ref/`).** 100 positions of each model against llama.cpp's logits (one
token at a time, flash attention off), once in a block through the 8-bit prompt
kernels and once token by token. The mean KL, and the limit in the test:

| Model | block | one token | limit |
|---|---|---|---|
| Qwen3.5 4B | 0.0005 | 0.0002 | 0.003 |
| Ornith 1.5 9B | 0.0012 | 0.0004 | 0.005 |
| gpt-oss 20B | 0.0036 | 0.0014 | 0.01 |
| Cascade 3 30B | 0.0057 | 0.0071 | 0.015 |
| Qwen3.6 35B | 0.0060 | 0.0049 | 0.015 |

Gemma 4 26B was added later: 0.028 in a block, 0.022 for one token and also
with every 8-bit kernel off, limit 0.04. That is four times the others', so not
those kernels alone; it enlarges any rounding (plan 2.7e below). Its reference was read in one block,
one token at a time took llama.cpp 25 s each here. On a raw man page Gemma
writes loops, and so it should: llama.cpp's loss on the same 100 tokens is 6.78,
ours 6.82. Judge its texts on ordinary prose.

A build with the weights' scales 6 % too large fails (Cascade 3: 0.29). The
first version of the test did not notice that build: 100 tokens are too few
for the 8-bit path, so the test sets `GX_DOT_MIN=32`.

**The 8-bit product, 1.6 times the work per clock (plan 2.1).** The card can do
10,240 8-bit multiply-adds a clock (2,560 lanes of four). The kernels did 3,860.
`make bench-dot` prints that number; it is the same at 489 and at 845 MHz, so
unlike TMAC/s it does not depend on how hot the laptop is. Three causes, found
in the machine code of the kernels:

| Change | a clock |
|---|---:|
| before | 3,860 |
| rows in panels of 64, so the lanes of a wave read neighbouring bytes and not 32 cache lines | 4,600 |
| the inner loop stays a loop to the compiler | 6,100 |
| the sums start at the bits of 12582912.0 | 6,630 |
| all three in the engine's kernel | 6,060 |

- **The loop.** Unrolled, the compiler put the eight dot products of one sum
  one after the other. Each waits for the one before it, about five clocks. It
  also needed 220 to 236 registers, so only four waves fit on a SIMD. With
  `unroll(disable)` each step is one product for each of the 64 sums, and 168 to
  190 registers do.
- **The base.** The dot product adds to an integer, and the sum had to become a
  float and be scaled, two instructions. An integer added to the bits of
  12582912.0 is a float already, that much too large, and one multiply-add takes
  it off and scales. It is exact when the scale has two spare bits at the end,
  so the scales of the weights are rounded that way (2e-7 of their value).
- Rows are rounded up to whole panels, for each expert too. The activations of
  the expert kernels stay row after row: their tokens come from a list.
- **No gain:** other orders of the blocks (5 % either way), barriers to steer
  the compiler (it removes them), sharing operands between lanes. A
  `simd_shuffle` goes through the memory hardware (`ds_bpermute`).

Whole models, 2,000 tokens, A B B A, the same texts in all runs:

| Model | reading before | now | | J a token |
|---|---:|---:|---:|---:|
| Qwen3.5 4B | 835 | **1,037** | +24.2 % | -22 % |
| Cascade 3 30B | 766 | **948** | +23.7 % | -11 % |
| Qwen4 35B UD-IQ2_XS | 606 | **730** | +20.4 % | +3 % |

Writing is unchanged. The gates (block): Qwen3.5 0.0006, Ornith 1.5 0.0011,
Cascade 3 0.0072, Qwen3.6 0.0053, gpt-oss 0.0026, all under their limits. Qwen4,
100 positions after a prompt of 1,900 tokens, against its fp16 kernels: KL
0.0049, the old 8-bit kernels 0.0047. The expert kernel gives the same bits as
before; in the dense one the last rounding falls elsewhere.

`make test-accuracy` for Qwen4 needs the file its reference was made with. The
copy with the BF16 n-gram table stands at 0.0107 with old and new kernels, over
the limit of 0.01, because its table is another one.

**Where a prompt's time goes (plan 1.2).** 2,000 tokens with the kernels of plan
2.1, `GX_PROF=1` (Qwen4: `SG_TILE_PROF=1`, which costs it some speed). The times
of the kernels add up to within 3 % of the wall time, Qwen4's to 90 %.

| Model | tok/s | dense 8-bit products | experts | attention | recurrent part | other |
|---|---:|---:|---:|---:|---:|---|
| Qwen3.5 4B | 1,038 | 73 % | - | 5 % | 7 % | weights to int8 6 % |
| gpt-oss 20B | 1,027 | 11 % | 64 % | 9 % | - | fetching experts 4 % |
| Cascade 3 30B | 958 | 18 % | 37 % | 3 % | 9 % | fetching experts 6 % |
| Qwen3.6 35B | 940 | 11 % | 42 % | 5 % | 7 % | gates in fp32 3 % |
| Gemma 4 26B | 893 | 15 % | 32 % | 15 % | - | fetching experts 7 % |
| Qwen4 35B | 692 | 24 % | 32 % | 9 % | 8 % | hyper-connections 15 % |
| Ornith 1.5 9B | 575 | 81 % | - | 3 % | 4 % | weights to int8 6 % |


Qwen4 over the length of the prompt, share of the GPU time:

| Prompt | tok/s | attention | recurrent qkv | experts | SiLU and norms | block scores | block choice |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | 602 | 20 % | 12 % | 29 % | 7 % | 1.8 % | 0.7 % |
| 128,000 | 369 | 19 % | 11 % | 28 % | 7 % | 6.6 % | 1.3 % |

The second run was hot at the end (567 MHz on average, 103 C), so its tok/s is no
measure; the shares are. Nothing but the block scores grows with the prompt.

- Two models were past 1,000 tok/s after plan 2.1 already.
- The time stamps of this GPU come one kernel late: a line can hold the time of
  the kernel next to it. Cascade 3's "add silu", 9 %, is the Mamba-2 scan.
- The first table `GX_PROF` prints is the warm-up of 32 tokens. Read the second.

**Attention with 8-bit scores (plan 2.3, `src/dattn.*`).** The keys of a prompt
tile and its queries become int8 rows, the scores are the GPU's 8-bit dot
products, and the values stay as they were. Both backends use it, from 64 tokens
on. A group of 128 threads takes 64 tokens and 64 keys (heads of 64 and 128) or
32 and 128 (256 and 512), whichever was faster. TFLOP/s, 2,048 tokens after 0
and after 6,144 others, with the time for making the int8 rows in it, against
the fp16 kernels without theirs:

| Head size | fp16 | 8-bit |
|---|---:|---:|
| 64 | 2.9 / 2.9 | 3.5 / 4.7 |
| 128 | 3.0 / 3.2 | 4.6 / 6.1 |
| 256 | 3.2 / 3.0 | 4.9 / 6.2 |
| 512 | - | 4.7 / 5.6 |

| Model | prompt | reading before | now | |
|---|---:|---:|---:|---:|
| Qwen4 35B UD-IQ2_XS | 2,000 | 726 | **784** | +8.0 % |
| Qwen3.5 4B | 8,000 | 930 | **1,000** | +7.5 % |
| Gemma 4 26B | 2,000 | 921 | **949** | +3.1 % |
| gpt-oss 20B | 2,000 | 1,034 | **1,056** | +2.2 % |

A B B A, the same texts (Gemma: other ones, see its gate above). Qwen4 reads
30,000 tokens at 602 tok/s, timed kernel by kernel; attention is 20 % of that.

- **One scale a row was too coarse for gpt-oss:** KL 0.0098, limit 0.01, against
  0.0026 with fp16. There is one for every 64 dimensions now, and for every 32
  in heads of 64: 0.0049. It costs the heads of 64 a tenth of their speed and
  the others nothing. The other gates stand where they were; Qwen4 0.0057.
- The loop over 8 products has to be unrolled by the compiler, the one over 16
  by the driver: the other way round each is 10 to 20 % slower.
- The kernels are built, patched and checked against the CPU at the start, not
  at the first prompt, which would wait 0.65 s. `SG_DATTN=0` turns them off,
  `make test-dattn` checks every head size and kind.
- **Plan 2.2 is skipped:** the 8-bit kernels compiled from Metal reach what a
  kernel in assembled code was meant to reach.

**Recurrent kernels (plan 2.4): faster alone, not in the models, so left out.**

| Kernel, 512 tokens | before | after |
|---|---:|---:|
| Mamba-2 scan (`gx_mamba2`) | 1.94 ms | 1.03 ms |
| gated delta net (`gdn_seq_rows`) | 1.24 ms | 1.09 ms |

- Two thirds of the scan's gain are `fast::exp2` and `fast::log2`, single
  instructions of the GPU. With fast math off `exp` and `log` are long sequences.
  The rest: eight sums over the lanes in five shuffles instead of two `simd_sum`.
- The delta net reads two tokens' rows at once, so the second one's arrive during
  the first one's sums. The bits are the same.
- Tried and slower: the scan in blocks of 16 tokens as matrix products (1.30 ms),
  16 or 32 dimensions a simdgroup (1.08, 1.52); the delta net with both sums
  at once (1.42) or four tokens a round (1.43).
- With both, and the gates' matrices of 32 rows in 8 bits: Cascade 3 +0.5 %,
  Qwen3.6 +2.0 %, Qwen3.5 +1.6 %. Under the 3 % this plan asks for.
- **Cascade 3 waits for its experts.** The scan took 88 ms less of 2,143, and
  "fetch cold experts" 65 ms more: the GPU reached the layers before their
  experts had crossed PCIe. Faster kernels do not help it until that is solved.

**Experts from RAM beside the layer that computes (plan 2.7).** Cascade 3, gpt-oss
and Gemma 4 keep 40 to 60 % of their experts in RAM, and a prompt's blocks copy
them to a stage in VRAM on a queue of their own. A trace of both queues showed no
copy that ran beside a layer reading the stage, though it was another part of it:
Metal tracks conflicts by buffer, between queues too. Gate with up and down are
two buffers now. And the first layer of the next block is copied at the end of a
block, not at its start.

| Model, 2,000 tokens | reading before | now | | writing |
|---|---:|---:|---:|---:|
| gpt-oss 20B | 1,055 | **1,096** | +3.9 % | -0.1 % |
| Cascade 3 30B | 976 | **1,004** | +2.8 % | -0.3 % |
| Gemma 4 26B | 935 | **950** | +1.6 % | +0.3 % |
| Qwen3.6 35B | 976 | 974 | -0.1 % | +0.6 % |

A B B A, the same texts; the logits after 6,300 tokens have the same bits with
the copies on and off (`GX_EARLY=0`).

- **A second place for gate and up** lets the next layer's arrive while this one's
  are in use. Gemma 4 read 1,018 tok/s with it (+10 %), the others gained
  nothing more. It takes VRAM from experts, and writing fell by 4.7 % there and
  2 to 3 % in gpt-oss and Qwen3.6: from about 75 written tokens on that costs
  more than the prompt gains, so it is out.
- As one tracked buffer with that second place it was a trap: every copy waited
  for the layer before it, Cascade 3 read 713 tok/s instead of 963.
- What is left of the waiting: the first layer's experts in the first block,
  45 ms in Cascade 3.

**Qwen4's block scores in 8 bits (plan 2.5).** Past 2,048 keys every token scores
all blocks of 4 keys with its 4 indexer queries, fp32 until now and 6.6 % of the
GPU time at 128,000 tokens. `da_fit` in `src/dattn.metal` does it with the GPU's
8-bit dot products over int8 rows made for each tile. 2,048 tokens:

| Prompt before them | fp32 | 8-bit, with the int8 rows |
|---:|---:|---:|
| 30,000 | 7.6 ms | 1.4 ms |
| 126,000 | 32.9 ms | 5.8 ms |

The whole prompt of 128,000 tokens, timed kernel by kernel: 346.7 -> 328.9 s, **389**
tok/s for 369 (+5.4 %), the scores 22.2 -> 6.3 s, the same 32 tokens after it. One
run each, both as hot: at this length no run stays free of macOS's low power mode.
At 30,000 tokens the scores were 1.8 %, so there it is about 1 %.

- 0.55 % of the chosen blocks are other ones, nearly all next to the cutoff
  (`SG_SEL_VERIFY=1`). After 20,480 tokens the loss of the next 200 is 0.468
  against 0.466, KL 0.0022; the two fp32 kernels are 0.0016 apart by rounding.
- In fp32, with 128 blocks a group and plain multiply-adds: no faster, 34 ms.
- Written tokens and blocks under 64 tokens still use fp32.

**Dense models read 1,024 tokens at a time (plan 2.7a).** The general backend cut a
prompt into blocks of 512 tokens unless the model has experts. A sweep over ten dense
models (one run each, 2,048 tokens, tok/s; VRAM as loaded, GiB):

| Model | 512 | 1,024 | 2,048 | VRAM |
|---|---|---|---|---|
| Qwen3.5 2B | 2,605 | 2,785 | 2,854 | 1.38 / 1.44 / 1.57 |
| Qwen3.5 4B | 1,072 | 1,114 | 1,134 | 2.88 / 2.97 / 3.16 |
| Qwen3 4B | 1,057 | 1,102 | 1,120 | 2.82 / 2.92 / 3.11 |
| Bonsai 8B (Q1) | 591 | 630 | 642 | 1.57 / 1.69 / 1.94 |
| Ternary Bonsai 8B | 592 | 631 | 643 | 2.68 / 2.81 / 3.06 |
| Bonsai 2 9B | 584 | 613 | 627 | 2.65 / 2.80 / 3.10 |
| Ornith 1.5 9B | 585 | 617 | 631 | 6.18 / 6.31 / 6.56 |
| Gemma 4 12B | 382 | 398 | 367 | 7.19 / 7.50 / 7.80 |
| Bonsai 2.5 27B PTQ1_0 | 162 | 169 | 171 | 7.03 / 7.24 / 7.65 |
| Bonsai 2.5 27B Q2_0 | 151 | 163 | 165 | 7.26 / 7.47 / 7.88 |

2,048 adds only 1 to 3 % more, for twice the extra VRAM. The buffers of a larger block
are paid for by writing when the card is nearly full: with 2,048 Gemma 12B wrote 11.3
instead of 40 tok/s and Bonsai 2.5 27B Q2_0 3.2 instead of 21.3, and in the server they
come out of the context (Gemma 12B 5,600 tokens instead of 15,840). So a block is 1,024
tokens when the weights take less than 6 GiB, 512 above (Gemma 12B, the 27B models).
Models with experts keep 2,048. `--tile` still overrides it.

A B B A, the same texts in every run:

| Model | Prompt | Reading, 512 -> 1,024 | Writing | J a prompt token |
|---|---|---|---|---|
| Qwen3.5 4B, drafter | 2,000 | 967 -> 996 (+3.0 %) | +0.1 % | -5 % |
| Qwen3.5 4B | 8,000 | 1,002 -> 1,046 (+4.4 %) | 0 | -4 % |
| Ornith 1.5 9B, drafter | 2,000 | 474 -> 505 (+6.7 %) | -0.1 % | -4 % |
| Ternary Bonsai 8B | 2,000 | 599 -> 632 (+5.6 %) | -0.2 % | -8 % |

One of Ornith's two runs at 512 was slow (452, the other 495); against the faster one the
gain is 2 %. KL to llama.cpp as before: Qwen3.5 0.00063, Ornith 0.00108.

**The shared matrices of a written Qwen4 token in 8 bits (plan 3.1).** Q5_K, Q6_K and
Q8_0 matrices were the largest float products left in plain decode. `mv_rpd` rounds the
input to 8 bits per run of 32 or 256 values and takes the product with the card's 8-bit
dot; Q5_K and large Q6_K matrices get their input from one pass before (`rpd_pack`),
the others round it themselves. The bench of each shape, µs:

| Matrix | fp32 | 8 bits |
|---|---|---|
| Q5_K 2048 x 12288 (q, k, v) | 68.5 | 56.5 |
| Q6_K 2048 x 8192 (attention q) | 52 | 47 |
| Q6_K 4096 x 2048 (recurrent out) | 28.7 | 25.4 |
| Q6_K 256 x 8192 (mixer up) | 16.6 | 9.2 |
| Q8_0 512 x 2048 (shared expert down, now repacked too) | 15.2 | 6.3 |
| F32 2048 x 256 (router), a better fp32 kernel | 28.7 | 8.3 |

The output matrix gained nothing and keeps its kernel; it already reads 340 GB/s.
In the engine, 2,000 tokens read and 256 written, A B B A: 37.3 -> 39.4 tok/s (+5.6 %),
1.27 -> 1.14 J a token. With the drafter nothing changes (51.4 and 51.3), its steps
take several tokens at once; they got their own kernel in 3.1b. `SG_RPDOT=0` turns it off.

- KL to the CPU over 170 rows 0.0086, before 0.0057 (limit 0.01). Two other texts,
  600 tokens each: loss 0.647 -> 0.652 and 1.413 -> 1.407, KL between the two kernels
  0.006 and 0.007. So it rounds differently, without a side.
- The plain text is another one from token 240 on; both read fine.
- Of the goal (38 -> 42) about half: experts are the larger part of a token.

**One written token of the Q4_K_M models (plan 3.2, not kept).** A token of Qwen3.5 4B
takes 11.6 ms and reads 2.7 GB of weights, 235 GB/s over everything; the matrix kernels
alone run at 280 to 340 of the 385 GB/s the memory has on paper. A bench of 17 kernel
shapes on the 13 largest matrices found one better for wide inputs, 2 rows shared by 4
simdgroups instead of 4 rows by 2:

| Matrix | 4 rows, 2 groups | 2 rows, 4 groups |
|---|---|---|
| Q6_K 9216 x 2560 | 69 µs | 57 |
| Q4_K 9216 x 2560 | 50 | 40 |
| Q4_K 12288 x 4096 | 95 | 82 |
| Q6_K 12288 x 4096 | 140 | 120 |
| Q4_K 4096 x 4096 | 31 | 29 |
| Q5_K 4096 x 131072 (output) | 1,099 | 1,130 |

With it, and Qwen4's new router kernel for Qwen3.6, 400 tokens after 1,000, A B B A:

| Model | Writing, tok/s | J a token |
|---|---|---|
| Qwen3.5 4B | 85.9 -> 88.1 (+2.5 %) | -2.7 % |
| Ornith 1.5 9B | 52.7 -> 53.9 (+2.3 %) | -2.5 % |
| Qwen3.6 35B | 44.5 -> 45.3 (+2.0 %) | -2.9 % |

All gates passed, but under 3 % the code is not worth its lines. More speed for these
models has to come from fewer passes over the weights, so from drafts.

**The 2 to 4 tokens of a drafted step in 8 bits (plan 3.1b).** Drafted steps still read
Qwen4's shared matrices with the fp32 kernel. `few_rpd` takes their tokens through one read
of the weights in int8, as `rpd` does for one token; x is rounded by `few_rpx` first.
Bench, 4 tokens, best shape:

| Matrix | fp32 | int8 |
|---|---|---|
| Q5_K 2048 x 12288 | 133 µs | 79 |
| Q6_K 2048 x 8192 | 97 | 56 |
| Q6_K 4096 x 2048 | 58 | 33 |
| output 2048 x 98304 | 997 | 664 |

Four tokens want one simdgroup a group on the many-row matrices, two and three want two.
2,000 tokens read, 256 written with the drafter, A B B A:

| | before | after |
|---|---|---|
| Writing, tok/s | 51.4 | 59.9 (+16.6 %) |
| GPU time of a check | 37.4 ms | 30.9 |
| J a written token | 1.00 | 0.87 |

Reading is the same (752 tok/s). Both sides took 110 steps. The texts differ from rounding
and both read well. Gate: plain KL 0.00858, drafted 0.00811 (0.00595 before, limit 0.01).
Each kernel is checked against the fp32 one at start and left out if it is wrong;
`SG_FEWDOT=0` turns them off.

**Drafted steps after a long prompt (plan 3.3a).** A trace of steps by length showed that 2
tokens took 15 ms after a short prompt and 22 after 1,900 tokens (Qwen3.5 4B). Three
kernels walked their input a piece at a time and waited for memory at each:

| Kernel, Qwen3.5 4B | before | after |
|---|---|---|
| Attention of 2 / 4 tokens, a layer | about 1.1 ms | 91 / 152 µs |
| The largest logit of 4 rows | 1,731 µs | 201 |
| The drafter's attention, 8 rows, a layer | 881 µs | 316 |

- One written token has long had its keys cut into ranges that run side by side; 2 to 7
  tokens walked all keys in one group each, 8 went through the prompt kernel. Now up to 8
  tokens use the one-token kernel, a group per token and range. `GX_CUT=1` is the old way.
- `gx_argmax` reads 16 values a thread with up to 1,024 threads.
- The drafter's attention read one key at a time, divided for its place in the ring and
  took every exponential in all 32 lanes. It reads 8 keys at once and each lane takes
  the exponential of its own score.

GX_PROF charged most of the attention to the step before it ("qk"): do not trust the
split between two neighbours, only their sum.

2,000 tokens read, 400 written with the DFlash 2 drafter, A B B A:

| Model | Writing, tok/s | J a token |
|---|---|---|
| Qwen3.5 4B | 97.4 -> 131.0 (+34.5 %), same text | -13 % |
| Ornith 1.5 9B | 61.8 -> 76.2 (+23 %) | -15 % |

Ornith's text parts from the old one at a near tie; both read well. Gemma 4 12B with
its drafter stays at 3 to 5 tok/s: together they do not fit into the 8 GB.

**Qwen4's drafter in 8 bits (plan 3.3b).** The general backend has run its drafters through
the int8 kernels for a while, Qwen4's still used fp32. `df_fast8` builds the kernels in
the drafter's own library, so Qwen4 gets them too: a draft takes 3.7 ms of GPU time instead
of 5.1. 2,000 tokens read, 256 written, A B B A: 61.5 -> 65.5 tok/s (+6.4 %), 0.83 -> 0.77 J a
token; 148 of 210 drafts right, before 145 of 205. `SG_DRAFT8=0` turns it off. With 3.1b
and this, drafted writing went from 51 to 65 tok/s.

**Drafts from the text itself (plan 3.3).** `src/lookup.c`: when the last 3 to 32 tokens
stood in the text before, what followed them there is the draft. No file, no GPU time. Its
chance of being right is learnt per length of the match and fades; it is taken when it
promises more tokens a second than the drafter's last steps, or than a plain token when
there is no drafter. The server does this for every model whose experts are not in system
memory; `run` with `--lookup`; `GX_LOOKUP=0` turns it off. 400 tokens, greedy, tok/s:

| Model, task | plain | from the text | drafter | both |
|---|---|---|---|---|
| Qwen3.5 4B, edit a C file | 86.5 | 241.0 | 186.9 | 240.8 |
| Qwen3.5 4B, quote a manual page | 86.0 | 108.7 | 175.7 | 172.9 |
| Qwen3.5 4B, a story | 89.0 | 87.6 | 91.7 | 92.2 |
| Ornith 1.5, edit | 52.4 | 167.5 | 133.8 | 166.2 |
| Ornith 1.5, quote | 52.2 | 68.0 | 129.1 | 128.0 |
| Ornith 1.5, a story | 53.6 | 53.3 | 58.1 | 57.9 |

One run each, from cool. All quoted texts are the plain ones; the others part from them at
near ties ("a hash value for" / "a hash for").

- The first version lost 9 % on stories: a plain step waited for its token before the next
  one was written. Now the next plain step is encoded while the current one runs (`G_sp.held`)
  and dropped if a draft turns up.
- Qwen4: tried in `ml_draft_step`, not kept. Edit 66.3 -> 68.6 tok/s, quote 81.5 -> 76.6,
  story the same: its drafter is right 282 times of 311 there and costs 4 of 51 ms. What
  holds it back on such texts is the limit of 3 drafts a step (3.99 of 4 tokens on the quote).

**Draft length by acceptance (plan 3.4).** The general backend already takes the length
that promises the most tokens a second from the drafter's probabilities, how often they held
lately and the measured cost of a step; nothing to gain there. Qwen4 had a fixed limit of 3
drafts. Steps of up to 8 tokens were built and measured, and are not in the engine:

- `few_plan8` sorts up to 64 routed experts, an expert that more than 4 of them chose is
  listed again. A step of 8 costs per token what one of 4 does (170 tokens fed: 2.31 and
  2.36 s): different tokens want different experts. So only sure drafts pay.
- The drafter took 12.6 ms for 7 drafts and 3.7 for 3: its 8-bit kernels ended at 4
  rows. With `gx_mvd8` 6.
- 7 drafts while more than 2.5 of the last ones held, from the fourth on only at a chance of
  0.7: editing a C file 65.9 -> 72.8 tok/s, a quote 81.5 -> 93.9, a story 68.4 -> 68.3 (400 tokens, one run each).
  After a prompt of 2,000 tokens of a manual page, A B B A: 65.6 -> 65.4, the same text.
- Choosing every length by its cost, as the general backend does, lost 3 % on the story: more
  drafts hold than the drafter's probabilities say.
- The accuracy gate stops it: KL 0.0102 with steps of 8, limit 0.01. By length, 1 to 8:
  0.0098, 0.0093, 0.0093, 0.0081, 0.0109, 0.0097, 0.0095, 0.0102. That looks like
  scatter from rounding, not like a trend, but 170 rows cannot show it.

**Writing after a long prompt (plan 3.5).** Where Qwen4's time goes when it writes after a
long prompt, from saved sessions (`SG_SESSION`), started cool, 127 tokens:

| After | ms a token | GPU | |
|---:|---:|---:|---|
| 2,000 | 27.3 | 23.5 | |
| 2,000, room for 131,072 | 32.9 | 26.2 | the KV cache takes 1.1 GiB of VRAM from the experts |
| 128,000 | 37.8 | 29.4 | and the length itself |

The plan was 8-bit block scores. The scores are 0.08 ms a layer, though; it was choosing the
best 512 blocks, 0.24 ms, which the profiler had booked on the scores before it.
`t_idx_select_few` is one threadgroup for a token, and it was waiting: scores loaded one after
the other, each lane from a cache line of its own, searches of 31 steps, loops over 256
counters. Now a simdgroup loads 8 rows of 32 neighbouring scores at once and packs the ones it
keeps with a bit count, and a search takes 11 steps of 8 ways. `make bench-select`, ms, every
list equal to a CPU sort's:

| Tokens at once, after | before | now |
|---|---:|---:|
| 1, 30,000 | 0.128 | 0.048 |
| 1, 128,000 | 0.240 | 0.066 |
| 256, 129,000 | 1.97 | 0.43 |
| 256, 129,000, most scores equal | 72 | 1.6 |

Written tokens, A B B A, the same text: 36.5 -> 37.0 tok/s after 2,000, 35.3 -> 36.1 after
30,000, 26.4 -> **27.7** after 128,000 (+4.6 %). The goal of 28 was just missed.

- The accuracy gate's 170 tokens never choose blocks. What stands for the change is the CPU
  sort and the same text at all three lengths.
- Straight after reading the 128,000 tokens and from cool: the same speed.
- Scores with a block for each thread, 32 loaded at once: 0.064 ms for 0.083, half a percent
  of a token. Not kept.
- What a session run prints as wall time has the saving of the session in it, 0.4 s at
  30,000 tokens and 1.1 at 128,000.

**Blocks of 4,096 prompt tokens, once more (plan 2.6).** `SG_TILE=4096` for Qwen4 with a prompt
of 16,384 tokens and 128 written ones, A B B A: reading 690 -> 674 tok/s, writing after it
35.8 -> 32.7. The larger blocks halve what is copied to VRAM (35.6 -> 20.9 GiB), but the copies
run beside the GPU's work and hold nothing up any more, while the buffers take 0.5 GiB from the
experts. 2,048 stays.

**Qwen4 UD-IQ4_XS, where a token's time goes (plan 3.6).** Two texts, 2,000 tokens read, 300
written. Reading missing experts from the SSD is about 4 % of a token (3.6 of 88 ms). The cost is
the second run: the GPU computes all 40 layers (48 ms), then the token's misses are known, and
everything from the first missing layer on is computed again (32 ms). 2.6 and 3.4 experts are
missing a token. The "93 of 153 ms" above, taken as SSD time in the plan, was mostly this.
From the recorded misses of both texts, against 87 and 99 ms measured:

| Idea | Predicted gain |
|---|---|
| Read ahead, half of the misses foreseen | 14 to 17 % |
| Read ahead, 70 % foreseen | 27 to 29 % |
| Look for misses after every 4 to 10 layers, repeat only those | 21 to 32 % |

Looking more often needs no guess and passes the plan's 20 %, so that is what was built. How many
misses a guess would foresee was not measured. A simulation of the experts in memory alone
(least recently used out) gave 7.4 misses a token instead of 2.6: the real misses were recorded instead.

**Qwen4 UD-IQ4_XS looks for missing experts every three layers (plan 3.7).** A token's layers go
to the GPU three at a time (`ml_ram_piece`, `SG_RAM_PIECE=n`, 0 = all at once as before). After
each piece `ml_ram_steps` reads what was missing and repeats that piece from the missing layer on;
the next piece starts from a right input. Only when experts stay on the SSD for good (`g_ram.base`);
prompts and other files run as before.

| Layers a piece | all | 10 | 5 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|
| ms a token, man pages | 89 to 90 | 74.4 | 69.9 | 68.3, 70.8 | 69.3 | 78.5 |

Second text, old new new old: 9.6, 12.2, 12.2, 9.0 tok/s (+31 %). Man pages 11.1 -> 14.1 to 14.6,
one run each. Same text everywhere, and the logits of 169 given tokens are the same byte for byte,
so the KL of 0.0073 above still holds. The goal was 9 to 10 tok/s.
A command queue has 64 unfinished buffers and `commandBuffer` waits for ever past that: one layer a
piece hung, with this token's 40 and the next one's 40 built ahead. At most 28 a token now.

**Why Gemma 4 26B is four times further from llama.cpp (plan 2.7e).** It enlarges any rounding.
The engine's own two paths, the same 100 tokens in blocks and one at a time, are as far from each
other as each is from llama.cpp. KL, gpt-oss 20B as the control:

| | Gemma 4 26B | gpt-oss 20B |
|---|---|---|
| Blocks to llama.cpp | 0.0299 | 0.0049 |
| One token at a time to llama.cpp | 0.0220 | 0.0014 |
| Blocks to one at a time, both ours | 0.0285 | 0.0048 |
| One at a time, 8-bit kernels on to off | 0.0167 | 0.0013 |
| Blocks to one at a time, 8-bit kernels off | 0.0079 | not run |

Two llama.cpp runs of Gemma were 0.037 apart (10h). Without the 8-bit kernels ours are 0.0079
apart and still 0.022 from llama.cpp; that rest fits llama.cpp's own rounding but was not split
further. No sign of a wrong step in the engine, nothing changed. The text matters too: on a chat
Gemma's KL was 0.007 (10h).

**A small model picks what the large one reads (plan 2.8, opt-in).** Speculative Prefill
(arXiv 2502.02789): the small model reads the whole prompt and writes 8 tokens; the prompt tokens
these look at most, mean over layers and heads, are kept in pieces of 32, with the first 32 and
the last 96 tokens. `run SMALL --ids-file LONG --skim SHORT [--keep 25]`, then `run LARGE
--ids-file SHORT` (`src/skim.c`, `make test-skim`). Both must share a tokenizer: Qwen3.5 2B does
with Ornith 1.5, Qwen3.6 and Qwen4. Unlike the paper the kept tokens are read as one short
prompt, not at their old positions. Tried with Ornith 1.5 9B only.

- **Speed**, 8,069 tokens, A B B A from cool: first token after 15.5 -> 10.2 s, both times. Of the
  10.2 s, 3.2 are the small model's reading, 0.1 the choice, 3.4 the short prompt and about 3.5
  starting the small model.
- **A fact in 8,000 tokens of manual pages**, at 8 depths: found 8 of 8 times with 25 % and with
  10 % of the tokens. With a random 25 % it was not found; three of those 8 runs may have read a
  wrong prompt (two test scripts shared a file), the other five are sound.
- **What follows the text** (loss over 256 tokens after 4,000; lower is better):

| Text | everything | 25 % chosen | last 25 % | random 25 % |
|---|---|---|---|---|
| Manual pages, first place | 0.775 | 0.827 | 0.794 | 0.838 |
| Manual pages, second place | 1.344 | 1.470 | 1.471 | 1.442 |
| This file | 2.467 | 2.571 | 2.601 | 2.615 |

So it finds what a question asks for, and is no better than cutting the text off when all of it
matters. Not in the server: which tokens are kept changes with every question, and the server's
reuse of a conversation it has read already saves more. Off unless asked for.

**Pausing as PowerGovernor suggests (plan 4.3): not kept.** `pgctl pacing --json` names a busy
share (`dutyCycle`); a copy of `src/pace.c` asked it every 5 s and paused by it. It began after
63 and 66 s, with 75 %. Qwen4, 60,000 tokens, each run from cool, in this order:

| Pauses | reading, tok/s | writing after it | GPU while busy | hottest |
|---|---|---|---|---|
| none | 370 | 28.6 | 565 MHz, 33 W | 102 C |
| as suggested | 354 | 30.5 | 648 MHz, 36 W | 101 C |
| as suggested | 345 | 30.6 | 617 MHz, 35 W | 101 C |
| none | 360 | 26.0 | 550 MHz, 33 W | 101 C |

The clocks are higher between the pauses, which does not make up for the pauses: reading is 4 %
slower and nothing is cooler. Writing gains 12 %, about 0.5 s in 128 tokens, against 7 s lost.
In all four runs macOS had the CPU at 27 % and low power mode came on.

**Fans before the load (plan 4.4): no gain, so the server gets no option for it.** Qwen4, 60,000
tokens, from cool, with the fans at maximum before the prompt began (`pgctl announce`) and
without:

| Fans | reading, tok/s | writing after it | GPU while busy | hottest |
|---|---|---|---|---|
| as usual | 361 | 26.1 | 557 MHz, 33 W | 103 C |
| early | 363 | 26.3 | 558 MHz, 33 W | 102 C |
| early | 359 | 25.9 | 555 MHz, 33 W | 102 C |

The two runs without pauses in 4.3 (370 and 360) are further controls. A long prompt outlasts
whatever a head start of the fans takes away, and PowerGovernor raises them by itself.

**Where the heat comes from (plan 4.1).** Watts of the card and the CPU package, each run from
cool, means over the phase (Qwen4 three runs, 8,000 tokens read and 500 written; Ornith 1.5 two
runs, 4,000 and 500):

| | tok/s | card | CPU | J a token | of that drawn idle too |
|---|---|---|---|---|---|
| idle | | 12 W | 8 W | | |
| Qwen4 reading | 691 | 48 to 50 W | 10 W | 0.085 | 34 % |
| Qwen4 writing | 37.2 | 38 to 40 W | 9 W | 1.28 | 42 % |
| Ornith 1.5 reading | 580 | 50 W | 9 W | 0.102 | 34 % |
| Ornith 1.5 writing | 48.0 | 50 W | 9 W | 1.23 | 34 % |

The heat is the card's. Three of the four phases sit at its limit of 50 W, so there the clock
is what is left after the work per token has been paid for (Ornith writes at 820 MHz, Qwen4 at
1,110 with 39 W). Being done sooner also saves the idle share: a drafted Qwen4 token
costs 0.77 J (plan 3.3b).

**Less CPU work (plan 4.2): nothing to save.** The CPU draws 8 W idle, 9 W while a model writes
and 10 W while Qwen4 reads and moves experts. Ornith's process uses 0.05 s of CPU time a second
while writing and almost none while reading. No thread spins. Even without any CPU work the
machine would draw 1 to 2 W less out of 48 to 60, under the 3 % that a change has to bring.

**Ten minutes of work, the baseline for hot speed (plan 4.5).** `tools/soakbench.py`: a new text
of about 7,000 tokens and 300 written ones, again and again, through `tools/serve.py`:

| | first minute | minutes 6 to 10 | last against first |
|---|---|---|---|
| Qwen4 reading, tok/s | 365 | **280** | 78 % |
| Qwen4 writing | 29.3 | **30.5** | 104 % |
| Ornith 1.5 reading | 312 | **246** | 78 % |
| Ornith 1.5 writing | 30.0 | **28.0** | 93 % |

The goal of 85 % is missed for reading. The first minute is already hot for the most part: the
same machine reads 690 and 580 from cool. From the second minute on nothing changes any more,
the minutes differ by 3 %. `pgctl doctor` afterwards: the card at 102 % of its peak, nothing
stuck. The engine paused a quarter of the time while reading (`SG_PACE=auto`, on in the server).

**What slows the card down (plan 4.6).** The samples of 4.5, a second apart. Both models give the
same picture; Qwen4, means while the card is busy:

| Seconds | MHz | W | C | CPU level | GPU level | CPU limit |
|---|---|---|---|---|---|---|
| 0 to 12 | 1,019 | 49 | 91 | 100 | 90 | 100 % |
| 12 to 30 | 1,043 | 44 | 95 | 115 | 100 | 74 % |
| 30 to 45 | 906 | 37 | 96 | 140 | 120 | 36 % |
| 45 to 60 | 380 | 29 | 87 | 146 | 136 | 28 % |
| 60 to 120 | 575 | 30 | 82 | 144 | 129 | 31 % |
| 300 to 600 | 659 | 32 | 83 | 142 | 110 | 34 % |

- First comes `machdep.xcpm.cpu_thermal_level`, over 100 after 11 to 12 s; the CPU's limit falls with it.
- The card keeps its 50 W until `gpu_thermal_level` passes 100, after 30 s. Then it falls to about
  30 W within 15 s and stays there. macOS holds that level just above 100 from then on.
- Low power mode comes after 55 to 60 s, when the card is slow already. It is not the cause.
- After the first minute the card is at 82 to 85 C, not at its limit. What is left is a budget
  of about 32 W for the card and 5 W for the CPU, so hot speed is that budget over the joules a token.
- `sg_pace` looks at the CPU's level, so it begins to pause after 10 to 12 s, about 20 s before
  the card is slowed down.

**Measuring hot (plan 1.4 and 1.5).** `tools/soakbench.py` is the ten-minute run through the server
(4.5). `tools/abbench.py --hot 240` compares two builds or settings on a hot Mac: side A runs for
240 s, then A B B A follow without a break. Qwen4, 12,000 tokens read and 400 written:

| | A | B | |
|---|---|---|---|
| the same build twice: reading, tok/s | 398, 420 | 400, 404 | -1.7 % |
| writing | 28.8, 29.6 | 29.3, 29.7 | +1.0 % |
| B with DFlash 2: writing | 29.7, 29.9 | 39.5, 39.2 | **+32 %** |
| J a written token | 1.18 | 0.88 | -26 % |

So a difference under 2 % says nothing, as with cool runs. Two runs of the soak itself differ by
2 % for Ornith 1.5 and by up to 9 % for Qwen4 (4.8), so the goal of 3 % is missed for Qwen4.

**No more pauses on a hot Mac (plan 4.3b).** Once the CPU's heat level passed 100 the engine
rested a quarter of the time in long prompts (`SG_PACE=auto`), and only timing runs had it off.
A hot A B B A, 12,000 tokens read, 400 written (Ornith 300), and the ten-minute soak:

| | Qwen4, pauses | none | Ornith 1.5, pauses | none |
|---|---|---|---|---|
| A/B, reading, tok/s | 350 | **402** | 261 | **302** |
| writing after it | 33.5 | 29.8 | 27.8 | 22.6 |
| J a prompt token | 0.105 | 0.097 | 0.135 | 0.125 |
| soak, minutes 6 to 10, reading | 280 | **315** | 246 | **283** |
| writing | 30.5 | 27.6 | 28.0 | 24.2 |
| seconds a request, minutes 2 to 10 | 33.7 | **32.2** | 37.8 | **36.0** |
| of these until the first token | 23.9 | **21.4** | 27.0 | **23.6** |

The pauses save heat that the answer then uses up, which is why writing is slower without them,
but the time they take is more than that. The clock of a running card costs 19 W with
almost no work, so done sooner is cheaper. Hottest in both cases 101 to 103 C in the first minute,
84 to 87 C after it. `SG_PACE` now does nothing unless it is set; `auto` brings the pauses back.
Before the int8 kernels it was the other way round (section 10).

**Joules by kind of work (plan 1.6).** `make bench-joule`, six seconds a kind, started at 72 C; the
last line is `bench_dot` with `SECS=6`. J a unit in all, and over the 20 W of a card whose clock
is up and that does nearly nothing:

| | W | MHz | rate | J a unit | over 20 W |
|---|---|---|---|---|---|
| idle, or waiting for an event | 9 to 10 | 90 to 150 | | | |
| one thread group busy | **20** | 1,118 | | | |
| fp32 multiply-adds | 38 | 1,096 | 2.49 TMAC/s | 15.2 | 7.2 |
| fp16 multiply-adds | 36 | 1,086 | 5.00 TMAC/s | 7.2 | 3.2 |
| 8-bit product, with its memory reads | 39 | 704 | 3.45 TMAC/s | 11.3 | |
| reading the card's memory | 45 | 1,102 | 291 GB/s | 0.15 | 0.09 |
| reading RAM over PCIe | 25 | 1,134 | 4.1 GB/s | 6.2 | 1.2 |
| copying RAM to the card | 22 | 1,110 | 6.3 GB/s | 3.6 | 0.4 |

- **Half of the hot budget of 32 W goes to a running clock.** What saves time saves joules,
  almost whatever the work is; what only saves watts beside other work saves little.
- A wait outside the GPU costs 10 W instead of 20, but the clock needs time to come back.
- The bench refuses a rate above the card's peak: its first versions let the compiler drop work.
- Not done: adding these up to the joules of a whole prompt block. That needs the operations
  of every kernel, and the fixed part would hide any mistake in them.

**Fewer expert copies (plan 2.10): not built.** Qwen4 copies 2.2 GiB to the card for 1,000 prompt
tokens. Beside the GPU's other work that costs 0.4 J a GB, 1 J of the 97 to 110 that 1,000 tokens
take on a hot Mac: 1 %. The copies hold nothing up either (staging wait 0.001 s in 30).

**Fewer reads over PCIe while writing (plan 3.10): not built.** After 12,000 tokens Qwen4 reads
11 MiB of experts a token in place from RAM and swaps as much in and out (96.4 % hits). At 4.1 GB/s
the reads take 2.8 ms of a hot token's 34, so even a policy that never missed could save 8 %
at most. A policy that saves milliseconds
is the same one that saves joules, and other eviction rules for Qwen4 were measured before without
a gain.

**Draft length on a hot Mac (plan 3.8): the same as on a cool one.** Qwen4 with DFlash 2, 3,000
tokens read, 500 written, hot, A B B A; writing against three drafts and the limit of 0.35 for the
drafter's confidence:

| Text | 3 drafts, 0.35 | two drafts | limit 0.2 | limit 0.55 |
|---|---|---|---|---|
| README | 49 tok/s | -3.6 % | -1.2 % | -9.8 % |
| C code | 70 | -10.2 % | +1.0 % | -14.2 % |
| a manual page | 53 | -5.5 % | (+8.1 %) | (+8.7 %) |

The last two are the text and not the setting: at token 41, a near tie, the run took another
continuation that repeats itself. Joules a token follow the speed in every line. The general backend
measures the cost of its steps as it goes and so finds the right length by itself, hot or cool.

**`--skim` on a hot Mac, and for two more models (plan 2.12).** Prompts of 8,069 tokens after two
minutes of load, Qwen3.5 2B choosing 25 %, the whole prompt and the short one in turn. The time
for the choice is in the second number:

| Model | first token | | hidden fact found, whole / short |
|---|---:|---:|---|
| Qwen4 35B UD-IQ2_XS | 18.6 -> 8.8 s | 2.1x | 8 / 8 of 8 |
| Qwen3.6 35B | 13.4 -> 8.0 s | 1.7x | 8 / 8 of 8 |
| Ornith 1.5 9B | 22.3 -> 10.2 s | 2.2x | 4 / 4 of 4 |

Cool, Ornith gained 1.5x: heat makes the choice worth more, as the small model needs few joules.
A fact that the question names is the easy case, so this stays off by default.

**The card's idle time between two Qwen4 tokens (plan 4.7), not kept.** Plain writing leaves the card
idle for 1.6 to 1.7 ms of a 26 to 28 ms token on a hot Mac (6.3 %) and 1.5 ms cool (5.6 to 6.0 %), so
a slowed CPU is not what makes the gap. Where it goes, mean ms, hot:

| Part | ms |
|---|---:|
| end of the token to the thread waking | 0.12 |
| best of the logits, on the CPU | 0.18 |
| statistics, printing, embedding | 0.12 |
| plan of the next expert swaps | 0.43 |
| rows of the n-gram table | 0.14 |
| commit to the card's start | 0.65 |

- **Tried:** the next token is committed first and does layer 0's recurrent mixer, which needs no
  expert, while the CPU plans the swaps; an event holds its experts back. The best token is found
  on the card. Commit to start fell to 0.2 to 0.4 ms.
- **Result:** 3,000 tokens read, 500 written, the same text in all ten runs. Hot (A B B A A B) 36.6 ->
  37.2 tok/s, +1.8 %, joules a token unchanged. Cool (A B B A) 38.7 -> 39.7, +2.6 %. Under the 3 % that
  a change has to bring, for 340 lines in the token loop. The patch is kept outside the repo.
- Committing early behind an event, without giving the card work, saves 0.01 to 0.02 ms: the shortest
  gap between two command buffers was 0.4 ms in the bench either way.
- **Drafted steps** idle for 2.4 to 2.8 ms, 5.2 % hot. The next draft is encoded ahead already for
  every number of accepted tokens; not tried further.

**Prompt kernels by joules (plan 2.9): the fastest cool one stays.** A hot card gets 32 W whatever
it runs, so TMAC/s at 32 W is the measure. The 8-bit product (2,560 x 9,728, 512 tokens) in groups of
other sizes, two runs each in the order 1 2 3 4 4 3 2 1, results checked against the CPU:

| Rows x tokens a group | MACs a clock | hot, TMAC/s | pJ a MAC |
|---|---:|---:|---:|
| 64 x 64 (`mm_dot`) | 5,900 | 2.43 | 13.2 |
| 64 x 128 | 5,080 | 2.52 | 12.7 |
| 128 x 64 | 4,720 | 2.28 | 14.1 |
| 128 x 128 | 4,240 | 2.45 | 13.1 |

- Larger groups read each row and token from memory less often but do less a clock; at a fixed
  wattage the two nearly cancel. 64 x 128 is 3.5 % better hot, under 2 % of a whole prompt, and 14 %
  slower a clock when cool. Not worth a second kernel and a switch.
- **8-bit attention** against fp16, Qwen4, 12,000 tokens, hot, A B B A: 420 and 417 tok/s, 0.097 and
  0.098 J a token. Its cool gain (+8 % at 2,000 tokens, 2.3) is within the noise here, but it costs nothing.
- The goal of 5 % fewer joules a prompt token is not reached. No kernel here is better hot and
  worse cool by enough to need a hot mode (4.9).

**The recurrent kernels again (plan 2.11): the Mamba-2 scan is in, the delta net is not.** Since 2.7
Cascade 3 computes while experts arrive, so the faster scan of 2.4 (`gx_mamba2`, 1.94 -> 1.03 ms alone)
now shows in the model. The scan alone, tok/s, every run of the new one faster than every old one:

| Cascade 3 30B, ordinary text | reading | writing |
|---|---:|---:|
| cool, 2,048 tokens and 128 written, 3 runs each | 985 -> **1,022** (+3.8 %) | 21.5 -> 22.2 (+3.4 %) |
| hot, 12,000 tokens and 400 written, 3 runs each | 588 -> 606 (+3.1 %) | 26.3 -> 27.1 (+3.3 %) |

- Its price: the GPU's own `exp2` and `log2` are less exact. Gate, old and new build: KL 0.0074 -> 0.0081
  in blocks, 0.0071 -> 0.0078 one token at a time, limit 0.015; the texts differ.
- Writing depends on how many experts the text needs from RAM: this text writes at 22 tok/s, not at
  the README's 74.
- **The delta net** (`gdn_seq_rows`, both halves in one build), hot: Qwen3.5 4B +0.5 % reading, +3.0 %
  writing with 8 % between runs of one build (8 runs); Qwen4 -0.5 and +0.6 %. Left out.

**Small savings together (plan 3.9), not kept.** The one-token kernels of 3.2 and both recurrent
kernels of 2.4 in one build, hot, reading and writing: Ornith 1.5 -3.1 and -0.1 %, Qwen3.6 +0.7 and
+1.2 %, Qwen3.5 4B +1.9 and +0.7 % (8 runs, joules +2.3 and 0.0 %). Its first comparison said +15.7 and
+4.0 %: the first run was slower than all others. Runs of one build differ by 8 % on that model
when hot, so four runs are not enough there.

**CPU limits and Low Power Mode (plan 4.8): no setting to recommend.** Ten-minute soaks of Qwen4 with
PowerGovernor's settings changed for one run each (with the user's consent, put back and checked
after each); minutes 6 to 10:

| Settings | reading | writing | 7,000 in, 300 out | MHz | C | Low Power Mode |
|---|---:|---:|---:|---:|---:|---:|
| CPU 35/45 W, heat limit 90 C (as always) | 315 | 27.6 | 33.0 s | 613 | 83 | 95 % |
| the same, two hours later | 342 | 30.1 | 30.5 s | 664 | 85 | 95 % |
| CPU 20/30 W | 364 | 32.1 | 28.6 s | 693 | 88 | 95 % |
| heat limit 100 C | 360 | 31.7 | 28.9 s | 684 | 86 | 90 % |

- Two unlike changes gave the same speed, and the two runs without a change differ by 9 %. So
  this shows the spread between runs, not an effect. The card drew 30 to 33 W in all four.
- The CPU draws 5 W once the Mac is hot, far below either limit.
- A heat limit of 100 C did not keep Low Power Mode away: it came in the second minute instead of
  the first. Hottest 103 to 104 C in the first minute in all runs; the card at 102 % of its peak after.
- So a soak finds differences above 10 % only. The 3 % asked of it (1.4) is not reached for Qwen4;
  Ornith 1.5 repeated within 2 %. Smaller ones need `abbench.py --hot`, which alternates.

**No separate hot mode (plan 4.9).** It was meant for settings that are better hot and worse cool. Steps
2.9, 2.10, 3.8, 3.9 and 3.10 found none: the kernels, block sizes and draft lengths that win cool also
win hot. The one setting that did depend on heat, the pauses, is gone (4.3b).

**The ten minutes again (plan 4.10): 8 to 12 % less time a request, both goals only partly met.** As in
4.5, on the final build; minutes 6 to 10, "a request" is 7,000 tokens read and 300 written:

| | reading | writing | first token | a request | last minute against the first |
|---|---:|---:|---:|---:|---|
| Qwen4, baseline 4.5 | 280 | 30.5 | 24.9 s | 34.7 s | 78 / 104 % |
| Qwen4 now | 342 | 30.1 | 20.5 s | 30.5 s | 79 / 103 % |
| Qwen4 now, with DFlash 2 | 331 | 39.8 | 21.1 s | 28.7 s | 69 / 90 % |
| Ornith 1.5, baseline 4.5 | 246 | 28.0 | 28.5 s | 39.3 s | 78 / 93 % |
| Ornith 1.5 now | 289 | 24.7 | 24.2 s | 36.3 s | 74 / 76 % |

- **Goal of 15 % more hot speed:** reached for reading (+22 and +17 %), not for writing (-1 and -12 %).
  Without the pauses of 4.3b the heat goes into the prompt and the answer has less of it left.
  Runs of Qwen4 differ by up to 9 %, so its gain is known to about that.
- **Goal of 85 % in the last minute:** missed for reading. The first minute got faster too.
- Hottest 102 to 105 C for at most 7 s; `pgctl doctor` afterwards 100 to 102 % of the card's peak.
- **Ornith 1.5 with its drafter** was slower in its soak (234 read, 27.9 written, 40.5 s), but that run was
  not like the others: 97 C in place of 86, the CPU not limited, fewer clocks for the same watts,
  and shorter texts, since only 7,264 tokens fit beside the drafter. Side by side, hot, A B B A,
  6,000 read and 300 written: reading 357 -> 332 (-7 %; the two runs with it 358 and 305), writing
  28.6 -> 36.0 (+26 %). So it pays off up to about 34 prompt tokens for each written one.

**Next to Linux (plan 5.2).** Qwen4 `UD-IQ2_XS` on this laptop. The right-hand column stays empty until
`tools/linux/polystrata_check.py` has run in Fedora (5.1), so this is no comparison yet.

| Prompt | MetalAXC from cool | hot (minutes 6 to 10) | PolyStrata, corrected | as reported, unchecked |
|---:|---:|---:|---|---|
| 2,048 | 782 tok/s | | not measured | 996 to 1,020 |
| about 7,000 | | 342 | not measured | |
| 30,000 | 602 | | not measured | |
| 131,000 | 414 | | not measured | |

Quality of MetalAXC on the same file: KL 0.0086 against the reference (limit 0.01), and the facts hidden
in long texts are found. The reported number is higher at 2,048 tokens. Whether it holds is what
5.1 answers.

**The whole plan, before and after (plan 5.3).** Commit `b80348e` against the final build, the same text,
each run from cool, both sides on 2026-12-27; tok/s:

| Qwen4 `UD-IQ2_XS` | reading | writing after it | J a prompt token |
|---|---|---|---|
| 2,048 tokens (A B B A) | 609 -> **782** (+28 %) | 36.0 -> 38.2 | 0.097 -> 0.078 |
| 30,000 (A B B A) | 473 -> **602** (+27 %) | 31.1 -> 36.1 | 0.112 -> 0.092 |
| 131,000 (one run each) | 336 -> **414** (+23 %) | 24.1 -> 27.2 | 0.122 -> 0.101 |

- The 17 other models with 2,048 tokens: reading +15 % (Inkling 2) to +51 % (LFM2.5 8B), about a third for
  most; writing +0 to +8 %. Over 1,000 tok/s: OLMoE 3,043, Qwen3.5 2B 2,749, LFM2.5 8B 2,470, LFM2.5
  24B 1,423, Qwen3.5 4B 1,106, gpt-oss 1,082, Cascade 3 1,050. Qwen4 misses its goals of 800 and 1,000.
- With DFlash 2, after 2,000 tokens: Qwen4 51 -> 65, Qwen3.5 4B 97 -> 131, Ornith 1.5 62 -> 76.
- macOS slows the Mac down within any prompt of 30,000 tokens, so those runs count here with the
  slowdown in them (`abbench.py` throws them out). A run started warm read 30,000 at 523 in place of 602.
- A build measured twice with other texts gives other writing speeds when experts lie in RAM:
  Cascade 3 wrote 74 on the text of 2026-12-26 and writes 28 here, in the old build too.
- Server test, plain Qwen4: 18 of 19. One saved answer (a Fibonacci function) comes in other
  words, also right. With `SG_RPDOT=0` it is the saved one, with all kernels in higher precision the
  new one again: two answers the model finds nearly equal. `tests/answers.json` is unchanged.

**The Linux number, rechecked from the source (`tools/linux/`).** PolyStrata
reported 996 to 1,020 tok/s for reading Qwen4 on this laptop, with a note that
its quality was not checked. Its branch for this card switches the 8-bit prompt
kernel on for gfx1011, but the list in `i8_mma.cuh` that gives the kernel its
body (`I8M_DOT4`) does not name gfx1011, and without a body the experts'
products are left out. That is read from the source, not run: it needs Linux.

- `polystrata-i8m-gfx1011.patch` adds gfx1011 and gfx1012 to the list. It
  applies to the branch `gfx1011-rdna1-support`.
- `polystrata_check.py OLD NEW --ids FILE -- ARGUMENTS`, run in Linux, compares
  the logits after four prompts read by the prompt path with those of the same
  prompts read one token at a time, for both builds and with that kernel off,
  then times both. Tested here with a stand-in engine only.
- Until it has run, the README does not compare MetalAXC with that number.

## 10o. A closer 4-bit attention memory (2026-12-27)

Qwen4 keeps its keys and values in 8 bits, and in 4 bits past 64k positions. A paper on keeping that
memory small (arXiv 2612.40502) was the reason to look at the 4-bit rows again. They take half the VRAM
of the 8-bit ones (18 against 36 bytes for 32 values).

- **Before:** the step of a block of 32 values came from its largest value alone.
- **Now (`KVQ_FIT=2`):** 16 candidate steps of both signs are tried, the one with the smallest squared
  error is refitted by least squares. In `make test-kvq` the rms error is 0.879 of the plain rule's and
  no block is worse. The format on the card is the same, so nothing that reads it changed.
- **The 8-bit rows gained too:** the compiler took the reciprocal of the step in half precision, 4e-4 off,
  so codes near .5 went to the wrong side. With the step widened by its bits the KL on new text went from
  0.0120 to 0.0097 (24k).
- **Copy test:** a text with 480 tokens to be copied from far back, and new text after it. Top tokens
  that are right, and the KL against the reference (f32 at 24k, 8-bit at 72k):

| Rows | 24k: copied | KL copied | KL new text | 72k: copied | KL copied | KL new text |
|---|---:|---:|---:|---:|---:|---:|
| f32 | 474 | 0 | 0 | | | |
| 8-bit | 474 | | 0.0097 | 471 | 0 | 0 |
| 4-bit, plain rule | 473 | 0.0030 | 0.0210 | 471 | 0.0043 | 0.0219 |
| 4-bit, now | 472 | 0.0023 | 0.0168 | 472 | 0.0033 | 0.0140 |

So 4 bits copy as well as 8 (the counts differ by what one text gives), and the new rows are 20 to 36 %
closer in every column. For new text they are still further from f32 than 8 bits, so 8 bits stay the
default below 64k. One text a length, so small differences between the rows mean nothing.

Qwen4's accuracy test (8-bit rows, limit 0.01), the build before against this one, on the same day: plain
0.0092 -> 0.0093, drafted steps 0.0105 -> 0.0093. That is scatter, not a gain, and this model sits close
to its limit either way.

## 10p. Mistral 5 Nano, a model too big for card and RAM (2026-12-27)

`NemoChonk-Nano-95B-A7B-Preview` (GGUF architecture `nemochonk`), `UD-IQ2_XXS`, 26.8 GB: 40 layers, 14,336
experts with 21.7 GiB between them, 280 used for a token. It runs in `genx`.

**What is new in the graph**
- Three residual streams with read, write and mix weights a layer (`hc()`, `gx_hc`).
- 32 recurrent layers, Dory 2's kind with 128 keys and 64 values a head (`gx_gdp_wide`), and 8 attention
  layers with 16 query heads on one shared key and value head, without positions.
- Experts that work on a narrow projection (768 wide) of the state before the mixer.
- Past 2,048 tokens a token attends to the 2,048 keys that a small index scores highest (`attend_top`).
- The activation is `(16 tanh(max(x, 0) / 16))^2`. The 16 is not in the file, llama.cpp has it in its code;
  without it the KL was 0.61.

**Experts in three places.** What fits neither in VRAM nor in RAM stays in the file (`M.disk`). While a token
is written the card stops after each router, the CPU reads the missing experts into the RAM pool in the
place of those not used for longest, and the card goes on. Prompt blocks get their experts through a
ring of four 48 MiB buffers. After a prompt the most used experts move into VRAM: that takes 1.5 to 3 seconds and
raises the share of uses served by VRAM from 15 to 75 %. Of the 280, about 210 then come from VRAM, 48 from
RAM and 21 from the file.

**Accuracy** against llama.cpp: 100 tokens KL 0.0012 at the full block size; the saved gate 0.0043 in blocks and
0.0025 one token at a time (limit 0.01); 2,600 tokens 0.0091, the same before and after position 2,048.

**Two faults found by comparing with llama.cpp**
- `gx_ix_score` held all 128 values of a key in registers. The driver's compiler then lost parts of the products, and the
  scores were 2 to 23 % wrong. It reads four values at a time now. `make bench-genx ARGS=index` checks
  scores, choice and attention against the CPU.
- Blocks whose token count times 10 is no multiple of 64 gave changing results: the kernel that counts experts read an
  argument that another product had overwritten.

**What made it faster**
- *Less RAM.* The first version took all the memory macOS calls available but 2.5 GiB. That was up to 10 GiB, and macOS
  swapped out gigabytes for it. With 6 GiB left alone and 4.5 taken at most, nothing is swapped, and
  a 2,600-token prompt reads at 225 tok/s in place of 60 to 160.
- *No copying.* 4.5 GiB of pools fit into what the card can map in one submission, so the CPU no longer copies about 130 MB a
  token into a small buffer (`G_bo.map`). With the CPU slowed to 20 % by heat, 60 tokens after 100, one run each:
  5.3 -> 6.3 tok/s with 3 GiB of pools, 5.6 -> 5.8 with 5.
- *No gain, taken out:* a spinning wait in place of the event listener, smaller pieces of an expert, and
  computing the experts in VRAM while the CPU reads the others.

**More RAM (2026-12-28).** The most it takes is now 6.5 GiB, as with Qwen4, and still 6 GiB stay free. 2,048 tokens read
and 128 written, two runs each, no swapping in any:

| RAM for experts | from the file, a token | time to bring them | writes |
|---:|---:|---:|---:|
| 4.5 GiB | 25.2 | 21.5 ms | 9.85, 9.75 |
| 5.5 | 22.1 | 19.9 ms | 10.00, 9.77 |
| 6.5 | 19.1 | 18.9 ms | 10.26, 9.74 |

Reading gains 7 %: 2,048 tokens at 367, 372 and 372 tok/s with 6.5 GiB against 350, 345, 346 and 344 with 4.5. But the
first run after the RAM grew read at half the speed (198 and 180), as did the very first one with 4.5 (221), perhaps because
macOS first has to free that memory. In one of these later runs 760 MB were swapped out, without a slower prompt.

The gain in writing is within the scatter: most of a token's time is the card's work. In the server a prompt of 6,177 tokens
went through with at least 181 MiB of VRAM free. The table against llama.cpp below was measured with 4.5.

**A GPU reset.** With 7.4 GiB for the model the server had 20 to 47 MiB of VRAM free. In a prompt of 5,245
tokens one command buffer stood still for 15 seconds, and macOS reset the card. The report shows no wait on
another queue, but page-table and paging work at that moment. So the likely cause is the driver moving
buffers out; this was not tried a second time. This model now gets 7.15 GiB, which leaves 277 MiB, and the
same prompt runs through with no command buffer over 1.7 s.

**In the server.** Chat, tool calls and their results work. Thinking `off` starts the answer after a finished
thought of one sentence; after an empty one the model often thought aloud in its answer.

**Against llama.cpp** (`fd36a77cf` with the `top_k_mask` patch, `--moe-cache-fit -fitt 350 -fa off -t 8`), 2,048 tokens
read and 128 written, the same tokens, A B B A with about 6 minutes of rest before each run (66 to 68 C, CPU not limited):

| | reads | writes |
|---|---:|---:|
| MetalAXC | 360, 346 | 9.9, 9.4 |
| llama.cpp | 98, 87 | 7.1, 5.3 |

The writing includes the 2 seconds of moving experts after the prompt; without them it is about 11.5 tok/s. On a
hot Mac the server wrote 5 to 9. The guess before the port was 12 to 15.

## 10q. The smallest one, Qwen3.5 0.8B (2026-12-28)

`Q4_K_M` of unsloth, 0.5 GB, ran without a change. 2,048 tokens read and 128 written: 5,506 and 5,481 tok/s read, 283 and 294
written; llama.cpp (`fd36a77cf`, flash attention off, blocks of 2,048) 1,644 and 137. 16,384 tokens: 4,171 and 244. KL
against llama.cpp over 100 tokens 0.0010 in blocks and 0.0004 one at a time, 0.00001 in blocks without the 8-bit kernels.
It makes mistakes of its own: asked to rename a variable in a file, it copied the file unchanged.

## 11. Milestones

| # | Deliverable | Acceptance |
|---|---|---|
| M0 | GGUF reader (C), metadata, tensor inventory, CLI | reads both shards of the 35B, prints the same metadata as `gguf_meta.py` |
| M1 | Tokenizer (BPE + qwen4 pre + chat template) | encode/decode round-trip; token ids identical to llama.cpp on a corpus |
| M2 | CPU reference: HC mix, SSM layer, MoE, attention on one layer | activations match llama.cpp debug tensors within tolerance |
| M3 | CPU full model, greedy | 32 tokens identical to llama.cpp at temp 0 (slow is fine) |
| M4 | Metal substrate + first kernels | rmsnorm/matvec per quant type match CPU oracle |
| M5 | Metal single layer (SSM + MoE streamed) | layer output matches CPU |
| M6 | Streaming: expert cache, prefetch, grouped prefill | hit-rate and tok/s instrumented; no synchronous SSD reads |
| M7 | Full Metal model | 64 greedy tokens identical to M3; all 40 layers resident, per-layer KV/SSM/PLE state, output head on Metal. Measured 0.22 s/token decode with dense weights in VRAM |
| M8 | Performance: grouped prefill, overlap, MTP, governor | decode >= 20 tok/s at 32k context, thermally stable. Status (2026-12-18): 0.11 s/position decode (~9 tok/s) and 1.15 s / 13-token prefill at SG_VRAM_GIB=7.2 - from 0.19 / 1.80 the same day, by vectorized matvec decoders (Q8_0, Q6_K, Q5_K, IQ2_XS, IQ2_S, F32), 256-thread grouped rmsnorm and gate dot (the 32-thread versions were latency-bound at ~95 us a call; SG_PROF_DISPATCH=1 prints per-dispatch GPU time), and before that by moving the recurrent state into Private VRAM, the coalesced simdgroup GDN step, overlapping the victim writeback with the next mixer, and parallel staging copies; before that, 0.21 s/position decode (4.7 tok/s) and 2.4 s / 13-token prefill on the 5600M with the display on the iGPU, from 0.50 s/position before small-buffer expert staging; decode is pipelined one layer deep, the expert FFN runs all 8 routed experts in 4 grouped dispatches plus one weighted-sum dispatch, and short matrices use split-warp matvec; next: batched dense projections, Metal ppl, MTP, Q8_0 KV, governor |

## 12. Open questions

- Real wired-memory ceiling on this macOS version.
- Whether `simdgroup_matrix` is worth anything on RDNA1 (no matrix hardware).
- QSA compress ratio and its effect on long-context KV size.
- Best internal weight format: keep the file's native ~10 ggml types, or
  prepack once into a Metal-friendly layout (and possibly a lower-bit requant).
- The fused `hc_*_down_inject` [hc_dim, hc_lr + hc] column order: settled -
  down rows first, inject rows last (the inject matched the oracle after the
  upstream 1/hc pre-scale).
- Long-context QSA selection (pos > 2048, where the indexer drops cells):
  settled on 2026-12-22, positions 2400 to 3520 match llama.cpp as closely as
  shorter ones do.
- Whether MTP speculation pays on a 8/256 MoE (each draft still touches
  experts) - measured +14 % on Linux with llama.cpp, must be re-measured here.
