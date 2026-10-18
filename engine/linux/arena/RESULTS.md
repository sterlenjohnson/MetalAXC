# The expert arena at long context — what it can and cannot buy on the 5600M

**Status: measured 2026-10-17.** Raw rows: `../data/arena_ctx_35b.csv`. Design: [`DESIGN.md`](DESIGN.md).
Cost model background: [`../MOE_CACHE_REVIEW.md`](../MOE_CACHE_REVIEW.md).

Model: Qwen3.6-35B-A3B-MTP UD-IQ3_XXS (40 MoE layers, 10 attention layers, 2 kv heads x 256).
Fixed: `-ngl 99 -fa 1 -t 8 -b/-ub 256 -n 64 --temp 0 --n-cpu-moe 27`, every run under the shared GPU
lock, cooled to 65 C, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (so an overflow fails instead of
silently spilling to host memory).

## 1. Why an arena has a hard ceiling here: both pools are already full

`--n-cpu-moe 27` pins **7398 MiB** of host experts (from the `MoE cache size ... for N MiB of host
experts` line), plus ~500 MiB of other CPU-side weights (token embedding, norm, the slot maps) — so
**GTT is at 7900 MiB of its 7933 MiB cap in every configuration**, at every context length.

VRAM (8176 MiB) then holds everything else: resident expert layers, attention weights, the KV cache,
the arena, and the scheduler's compute buffers. Measured peaks with the largest arena that loads:

| ctx | arena | KV | VRAM peak | VRAM slack | GTT peak |
|---:|---:|---|---:|---:|---:|
| 2048 | 2048 | q8_0 | 8040 | 136 | 7878 |
| 32768 | 1792 | q8_0 | 8137 | 40 | 7933 |
| 65536 | 1536 | q8_0 | 8055 | 121 | 7923 |
| 131072 | 768 | q8_0 | 8133 | 43 | 7955 |

The arena bank is allocated with the **device** buffer type and is genuinely read from HBM, not host
RAM: at 2k context a 2048 MiB arena decodes at 27.2 tok/s, while expert weights read over PCIe
(~1.2 GB activated per token at ~6 GB/s) would cap it near 5 tok/s. So the arena's budget is *free
VRAM*, and the arena's ceiling is therefore exactly the VRAM slack — which shrinks as the KV grows.

What happens past that ceiling is not a slowdown: the allocation smears into GTT, finds the last
~30 MiB of headroom gone, and the device is lost
(`radv/amdgpu: Not enough memory for command submission` → `vk::Queue::submit: ErrorDeviceLost`).
Every failed arena row in `data/moe_cache_35b.csv`-era logs is this. `--moe-cache-mib 2048` at 128k
allocates its 2047.51 MiB bank successfully and *then* dies in the compute buffers.

Consequence for the design: `DESIGN.md`'s planner rule (VRAM budget first, then pinned experts within
GTT) is right, but the margin has to be ~100 MiB, not 0 — and an arena larger than the VRAM slack is
a device loss, not a graceful fallback.

## 2. Maximising the arena means shrinking something else

Only three things can free VRAM: the KV type, the resident expert layers, or the context itself.

| lever | VRAM freed at 128k | notes |
|---|---:|---|
| `-ctk q8_0 -ctv q4_0` (k8 v4) | 320 MiB | V needs FA on that backend |
| `-ctk q4_0 -ctv q4_0` | 640 MiB | costs **+0.14% PPL** at 16k (`../LONG_CONTEXT.md` §7) |
| `--n-cpu-moe 27 → 28` | 0 | 274 MiB/layer of GTT is already spent; 28 overshoots the cap |

Measured, shallow (~2k positions in a 64k/128k cache), `-t 8 -b/-ub 256`, arena from the planner:

| ctx | KV | planner max arena | measured arena(s) | decode tok/s | VRAM peak |
|---:|---|---:|---|---:|---:|
| 65536 | q8_0/q4_0 | 1408 | 1024 (discarded †) | — | 7546 |
| 65536 | q4_0/q4_0 | 1664 | 1280 | **26.04** | 7636 |
| 131072 | q8_0/q4_0 | 896 | 768 / 896 | 23.91 / 23.86 | 7836 / 7964 |
| 131072 | q4_0/q4_0 | **1280** | 1280 | **26.37** | 8027 |

† The 64k arena-1024 pair was the first launch of the chain and hit the CPU-throttle artifact
(sampling time 2.0 ms/token vs ~0.5 on every clean row); a cooled re-run reproduced it. Not quoted.

- **A 2048 arena does not become reachable at 128k.** The arithmetic ceiling with q4_0/q4_0 KV is
  1280 MiB, and 1280 is what loads and runs (VRAM 8027 of 8176). k8 v4 tops out at 896.
- **The extra arena is the whole point.** At 128k, q4_0/q4_0 + 1280 reads **26.4** tok/s against
  **23.9** for q8_0/q4_0 + 896 (+10%), and the hit rate rises 65% → 72%. q8_0 KV at 128k also runs at
  arena 768 (24.4 tok/s measured, VRAM 7884) even though the planner's conservative ceiling for it is
  640 — the planner is a pre-flight guard, not a measured maximum.
- GTT is 7626–7658 MiB of the 7933 MiB cap in every row; the pinned set, not the arena, owns the host
  side. The whole trade is VRAM.

## 3. The decode drop with depth

The controlled probes hold the layout fixed (same `-c`, same arena, same placements) and vary only the
number of KV positions filled, plus an arena-0 pair at each depth. Three clean repeats each:

| ctx | arena | decode tok/s |
|---:|---:|---:|
| 32768 | 0 | 16.79 / 16.72 / 17.01 (new/legacy split) |
| 131072 | 0 | 17.05 / 17.21 / 17.27 |
| 131072 | 1280 (q4_0/q4_0) | **27.05 / 27.22 / 27.95** |
| 32768 | arena from §1 (q8) | ~24.2 (real fill, earlier series) |

- **With the arena at 0, decode is flat from 32k to 128k** (16.7 vs 17.2 — inside the ±2% spread). So the
  context length itself does not degrade the expert path. What moves decode is whether there is an
  arena at all: 17.2 (arena 0) → 27.2 (arena 1280) at 128k, **+58%**.
- That reframes the original 27.2 → 24.2 → 10.3 → 9.55 series: the 10.3 and 9.55 endpoints were
  **CPU-clamped** real fills (they sit at the clamp's ~11 tok/s floor, not at an attention cost), and
  the 24.2 was a real fill at a smaller arena. On clean repeats the arena wins monotonically, and the
  shallow 128k row at arena 1280 reads 27.2 — the same as 2k. The attention-at-depth cost of a
  genuinely filled cache is therefore **unmeasured** ([`../DECODE_CLIFF.md`](../DECODE_CLIFF.md)); the
  unclamped 128k fill is estimated at ~17 tok/s. That residual is the next thing to attack.
- The arena-0 and legacy/new pairs also settle the old "arena 0 beats arena 1024" claim: that row was a
  CPU-throttle artifact (`samp_ms_per_tok` 2.09 vs 0.61), and on clean repeats the arena wins monotonically.

## 4. Is 64k or 128k usable?

**For generation, yes; for a cold prompt, TTFT is the wall.** Prefill on the 35B is CPU-side-expert
bound and barely moves with depth (~160–165 tok/s shallow; ~80 tok/s on a real 126k fill), so a real
fill costs ~27 min at 128k and ~8–10 min at 64k. Once loaded:

| ctx | arena (measured) | decode, shallow | decode, real fill | TTFT |
|---:|---:|---:|---|---:|
| 2k | 2048 | 27.2 | 27.2 | 19 s |
| 32k | 1792 | ~24 | 24.2 | 3.2 min |
| 64k | 1280 measured (1664 ceiling) | **26.0** | not measured | 7.6–9.5 min |
| 128k | 1280 | **26.4** | 9.55 ‡ | 26.7 min |

- **64k is the practical long-context point**: the arena still fits at 1280–1664, so shallow decode
  holds at 26 tok/s, and the prefill is minutes rather than half an hour.
- **128k is batch/offline only** on this box: a real fill takes ~27 min to reach, and the 9.55 tok/s it
  decodes at (‡) is a CPU-clamped run (§3) — unclamped it is estimated at ~17 tok/s. Either way it is
  far off the shallow 26.4, so interactively it does not work.
- Every one of these configs leaves GTT at ~7.6 GiB of the 7933 MiB cap, so nothing else pinned may be
  resident at the same time.

## 5. Recommended config

| use | flags |
|---|---|
| ≤ 8k | `-fa 1 -t 8 -b/-ub 256 -ctk q8_0 -ctv q8_0 --n-cpu-moe 27 --load-mode none --moe-cache-mib 2048` |
| 32k | same, `--n-cpu-moe 27 --moe-cache-mib 1792` |
| 64k | `-ctk q4_0 -ctv q4_0 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1280` (1664 is the planner ceiling, untested) |
| 128k | `-ctk q4_0 -ctv q4_0 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1280` |

- q4_0 K/V is the enabler at 64k and 128k: it is what makes the 1280 arena fit (VRAM 8027 of 8176) and
  it costs **+0.14% PPL** at 16k (`../LONG_CONTEXT.md` §7) — a cross-model proxy, since the 35B's own
  128k quality gate is still open ([`../README.md`](../README.md#caveats-and-open-items)). Below 64k
  keep q8_0, which is free.
- Always `--load-mode none` and always under the shared GPU lock, cooled to 65 °C, with
  `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. Check `mem_info_gtt_used` first: one pinned process at a time.
- `telemetry/plan.py` is the pre-flight guard (it projected every row above); where it and a measurement
  disagree (q8_0 KV at 128k: planner 640, measured 768), the planner is the conservative side.
