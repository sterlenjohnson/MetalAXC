# The decode cliff: a platform CPU clamp (2026-10-17)

Box: MacBookPro16,4, i9-9880H, Radeon Pro 5600M 8 GB, Fedora 44 RADV. Model: Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS
(experts IQ2_S gate/up, IQ3_S down, ~1.07 MiB each). Probes: 2k prompt at the target `-c` allocation, N=128,
`--load-mode none`, `-fa 1`, `-t 8`, cooled. Numbers are medians of 3 unclamped repeats unless noted.
Raw data: [`data/arena_ab_v4.csv`](data/arena_ab_v4.csv) (v4 harness, rows `cl.*` and `sy.*`).

## Headline

Decode of the cached 35B is bimodal: **~27 tok/s or ~11 tok/s**, nothing in between. The slow mode is a platform
clamp of CPU and GPU together, not context length, cache size, or heat. Most "context cost" and "cache is a loss"
findings in [`HANDOFF-linux-vulkan.md`](HANDOFF-linux-vulkan.md) were clamped runs compared with unclamped ones.

## Diagnosis

Evidence chain:
- Discriminator: single-thread host work per token (sampling time / decode runs, `samp_ms`). ~0.5 ms is fast;
  ~2.1 ms is slow. It splits every cache-on run without exception (15 runs at first analysis, all v4 runs since).
- During slow runs every core averages exactly 800 MHz (cpuinfo_min) while one thread is 100% busy, the package is
  only 59-65 C, the thermal throttle counter does not move, and the dGPU drops from 1145 to 500 MHz at the same moment.
- A 3-s single-core busy loop also stayed at 800 MHz.
- Hot-vs-cold CPU A/B: 26.6 vs 27.2 tok/s, so heat is not the cause.
- The clamp comes and goes on its own (power-budget-like), e.g. prefill at 3-3.6 GHz, then clamp at decode start.
- Consistent with the SMC asserting BD PROCHOT (likely adapter power budget). **Unconfirmed**: needs root, below.
  The macOS notes describe the same effect (pmset CPU_Speed_Limit 20-30 giving decode up to 10x slower).

Confirm with root: `sudo turbostat --quiet --show Bzy_MHz,PkgWatt,CorWatt,GFXWatt -i 2 -n 3` during a slow run, and
`sudo rdmsr -a 0x1FC` (see the last section).

## What context really costs

Unclamped shallow-fill (2k prompt) cached decode, single runs unless noted:

| allocation | decode tok/s |
|---|---|
| 64k | 27.03 |
| 96k q4 | 26.58 |
| 128k q4 m1280 | 27.22 (median of 3) |
| 160k q4 | 26 / 25.94 |
| 192k q4 m768 | 23.27 |

So allocated context is not the cause; the handoff's "cost scales with allocated context" was the clamp. The deep
real fills (64k 10.1-10.3, 128k 9.55 decode) were clamped runs. **Deep fills unclamped are still to be measured**;
the unclamped 128k real fill is estimated at ~17 tok/s (an estimate, not a result).

## 128k A/B tables

Unclamped, medians of 3, v4 harness:

| arm | decode tok/s | pp tok/s | TTFT (2k) s |
|---|---|---|---|
| q4_0 n26 cache 0 | 17.21 | 160.2 | 23.9 |
| q4_0 n26 cache 512 | 22.90 | 164.6 | 22.8 |
| q4_0 n26 cache 1024 | 26.05-26.29 | 163.8 | 22.4 |
| q4_0 n26 cache 1152 | 27.20 | 163.8 | 22.3 |
| q4_0 n26 cache 1280 | 27.22 | 163.9 | 22.2 |
| q8_0 n27 cache 0 | 16.59 | 157.6 | 22.8 |
| q8_0 n27 cache 768 | 24.50 | 162.0 | 22.3 |
| q8_0 n26 cache 512 | 22.95 | 164.5 | 22.5 |
| q4_0 cache 1024 -ub 512 | 26.04 | **247.8** | **19.1** |
| q4_0 cache 1152, -t 2 vs -t 8 | 26.71 vs 27.20 | - | - |

- The MoE cache is a large win at 128k: **+58%** (27.2 vs 17.2). "Arena 0 beats 1024 by 37%" compared a clamped
  cached run with an unclamped no-cache run, and was wrong.
- Bigger arena is better, saturating at ~1152 MiB (q4_0 KV frees the room; `plan.py` max at 128k q4 n26 is 1280, floored).
- KV q8 vs q4 at equal arena: identical decode, so q4_0's value is the extra arena room (quality gate still pending).
- `-ub 512`: +51% prefill, -15% TTFT, ~-1% decode. Max arena at ub512 n26 128k is 1024 (1152 refused by `plan.py`).
- `-t 2` is about `-t 8` with the cache; the handoff's "+64% at -t 8" was measured against a clamped run.

## Recommended configs

128k, CPU unclamped:
- Best decode: `-ctk q4_0 -ctv q4_0 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1280 -ub 256` gives ~27 tok/s.
- Best prompts: `-ctk q4_0 -ctv q4_0 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1024 -ub 512` gives pp 248, ~26 tok/s.
- With the clamp active, both fall to ~11 tok/s.

## Engine patches tried

- [`patches/moe-cache-one-sync.patch`](patches/moe-cache-one-sync.patch) (`~/llama.cpp-sync` b942988): 3 to 1 blocking
  GPU round-trip per cached layer; slot maps and ids readback in pinned memory. Byte-identical greedy output (2k, 32k),
  MUL_MAT_ID 939/939. A/B: **neutral unclamped** (26.11 vs 26.05; 24.31 vs 23.88); single runs while clamped showed
  +16-21% (12.9-13.6 vs 10.7-11.2). Toggle `LLAMA_MOE_CACHE_SYNC_LEGACY=1`.
- [`patches/moe-no-pcie-decode.patch`](patches/moe-no-pcie-decode.patch) (`~/llama.cpp-hyb` 24b4992): **rejected**.
  Cache hits on GPU, misses on CPU, no decode uploads. Slower: 22.5-25.1 vs 25.4-26.1 tok/s (single runs, unclamped);
  frozen cache hit 58% vs LRU 69%; 106 vs 28 graph splits. Kept for its `LLAMA_PCIE_STATS=1` counter.

PCIe bytes per decode token (`LLAMA_PCIE_STATS`, upload path):

| item | size |
|---|---|
| expert uploads | 72,476 KiB (197 transfers) |
| logits (full 248,320-float readback every token) | 970 KiB |
| graph inputs | 284 KiB |
| slot maps | 26 KiB |
| activations | 16 KiB |
| ids | 0.8 KiB |
| total | 72.0 MiB/token, 98% expert uploads |

## CPU kernel throughput

`test-backend-ops` MUL_MAT_ID, CPU backend, 8 threads, unclamped: iq2_xs ~13 GB/s (grid lookup, compute-bound) vs
iq4_xs ~32-40 and q4_K ~45-54. iq2_s/iq3_s have no perf case; repack never applies to experts in pinned Vulkan_Host
buffers. IQ2_XXS: the 35B has no IQ2_XXS tensors; IQ2_XXS experts would be ~1.39x fewer bytes, not ~3x. See
[`IQ2XXS_STATUS.md`](IQ2XXS_STATUS.md).

## iGPU verdict

UHD 630: not useful. Same DDR4 bandwidth as the CPU, no int-dot/coopmat, IQ types on the float path; measured
2.71 tok/s experts-on-iGPU vs 8.35 CPU. It shares the package power budget (may worsen the clamp).

## Harness v4 and the tracker

Bugs found in v3: `inner3.sh` reads smp3 columns off by one (edge column = VIS_VRAM MiB; OVERLAP check reads
temperature); `smp3.sh` CPU columns always 0 (`pgrep -x` vs 15-char comm). Fixed in v4 (`inner4`/`smp4`/`run4`,
`results4.csv`); v3 was not modified (shared). v4 also waits for CPU <=60 C and a stable throttle count, and records
samp_ms, throttle delta, CPU MHz, pkg temp, load/prompt ms, TTFT, and a `/CPU_THROTTLED` status flag.

Tracker ([`telemetry/`](telemetry/), `track.py`: decode/pp/TTFT/hit%/samp_ms/throttled):

```
python3 engine/linux/telemetry/track.py --results4 ~/lin_work/arena_ctx/results4.csv
```

## In progress (not results yet)

- FA decode kernel for GQA-8/hs256 (`~/llama.cpp-kern`).
- Async/overlapped expert uploads and prefill fill policy (`~/llama.cpp-hyb` async-upload).
- Host-overhead / GPU argmax (`~/llama.cpp-cpu`).

## What the user must do for the clamp

1. Use an adapter of **>=96 W**.
2. During a slow run: `sudo turbostat --quiet --show Bzy_MHz,PkgWatt,CorWatt,GFXWatt -i 2 -n 3`
3. `sudo rdmsr -a 0x1FC`.
4. `~/t2-powercap.sh`
5. Last resort only: clear BD PROCHOT (via MSR 0x1FC). **Safety:** this removes a protection the
   firmware set; the clamp may be guarding the adapter/battery power budget. Watch temperatures, expect it to
   re-assert, and revert if anything misbehaves.

See also [`HANDOFF-linux-vulkan.md`](HANDOFF-linux-vulkan.md) and [`telemetry/`](telemetry/).
