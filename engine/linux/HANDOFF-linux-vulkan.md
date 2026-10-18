# Handoff — Linux/Vulkan 35B-A3B work (fresh-context brief)

**Provenance.** This is the state of the *measurement* session (the one that owns
`~/lin_work/`, `engine/linux/telemetry/`, commits `d45f0bc`/`ece06ed`). It is written for a
fresh-context Claude picking up the same box and the 35B workstream. Everything below is either
measured on this machine today or explicitly marked open/pending. Single runs on this box swing
1.5–1.7×, so only effects **>10%** are treated as real, and none of the small deltas here are.

## Status and corrections — 2026-10-17 (later session)

**Main finding:** decode is bimodal (~27 vs ~11 tok/s) because of a platform CPU/GPU clamp (all cores pinned at
800 MHz, dGPU 1145 to 500 MHz, package only 59-65 C), not context, cache size or heat. Details, tables and the
root-only confirmation steps: [`DECODE_CLIFF.md`](DECODE_CLIFF.md). Wrong claim, then correction:

- "Arena 0 beats 1024 by 37%" (§5): compared a clamped cached run with an unclamped no-cache run. Unclamped, the cache
  is **+58%** at 128k (27.2 vs 17.2 tok/s).
- "Cost scales with allocated context" (§5): that was the clamp. Unclamped shallow-fill decode is 27.03 (64k) to
  27.22 (128k q4) tok/s.
- The 64k/128k decode figures (10.1-10.3, 9.55, 11.43) were clamped; unclamped deep fills are still to be measured.
- "`-t 8` gives +64%" (§5): measured against a clamped run; `-t 2` is about `-t 8` with the cache (26.71 vs 27.20).
- "CPU pinned-expert read 6.9 GB/s" (§4): that is the DMA upload rate, not a CPU read rate.
- IQ2_XXS "~3x" (§9.3): the 35B has no IQ2_XXS tensors; ~1.39x fewer bytes. See [`IQ2XXS_STATUS.md`](IQ2XXS_STATUS.md).

**§9 status:** 9.1 and 9.2 done (cache +58%, best arena 1152-1280). 9.3 corrected (above). 9.4 q4_0 KV ppl gate still
pending. 9.5 answered by the clamp. 9.6 done (`plan.py --max-arena`,
arena auto).

**Harness:** v3 bugs: `inner3.sh` reads smp3 columns off by one (edge column = VIS_VRAM; OVERLAP check reads
temperature); `smp3.sh` CPU columns always 0 (`pgrep -x` vs 15-char comm). v4 (`inner4`/`smp4`/`run4`, `results4.csv`)
fixes them and adds a cool-down wait, `samp_ms`, throttle delta and a `/CPU_THROTTLED` flag. Track with
`telemetry/track.py --results4 ~/lin_work/arena_ctx/results4.csv`.

New patches: [`patches/moe-cache-one-sync.patch`](patches/moe-cache-one-sync.patch) (neutral unclamped),
[`patches/moe-no-pcie-decode.patch`](patches/moe-no-pcie-decode.patch) (rejected).

---

## 1. Box, stack, scope

| | |
|---|---|
| machine | MacBookPro16,4 — i9-9880H (8c/16t), 16 GB RAM, **Radeon Pro 5600M** (gfx1012, 8 GB HBM2) + UHD 630 |
| OS/driver | Fedora 44, kernel 7.2.8, Mesa 26.2.3 **RADV** |
| driver link | dGPU is on **PCIe 3.0 ×8** (endpoint negotiates ×16, its upstream bridge is ×8) |
| pools | VRAM **8176 MiB**, VIS_VRAM **1024 MiB** (BAR window), GTT **7933 MiB** |
| model | Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS (n_embd 2048, 40 layers, 16 q / 2 kv heads, hs 256, 256 experts, 8 used, n_ctx_train 262144, vocab 248320; expert ≈ 1.07 MiB) |
| binary | `~/llama.cpp-ctx/build/bin/llama-completion` (all 35B work uses this build) |
| scope | IQ2_XXS prototype is the only quant experiment in scope; `app/` is macOS-only — ignore |

**Always prefix:** `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. Without it every host-visible
allocation lands in the 1 GiB BAR window/GTT instead of the fast pool — this was the original
"Linux is slow" root cause.

---

## 2. Root causes (each one cost real time; don't re-derive)

1. **Placement trap.** `ggml_vk_create_buffer_device()` (in `ggml-vulkan-buffers.cpp` ~215–250)
   prefers `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT`. On RADV that matches the **1024 MiB BAR
   window / GTT**, never the 8176 MiB fast pool — a type-flag policy blind to pool *speed*.
   Fix = the env var above.
2. **`--fit` is advisory here.** With `-ngl 99` set it prints
   `failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort`
   and **proceeds**. The run then dies `rc=134` / `vk::Queue::submit: ErrorDeviceLost`, or at load
   with `Not enough memory for command submission`. `-fit off` changes nothing.
3. **The binding budget at 128k is VRAM, not GTT.** The observed death is "arena + model + KV does
   not fit in 8176 MiB ⇒ load fails". GTT (7933) is a *second* wall that n27 sits 15 MiB from.
   See §3 for the model that predicts both.
4. **The shared GPU lock could deadlock.** The sampler is forked *after* `gpu.sh` takes `flock`, so
   it inherits the lock fd; an orphaned sampler then holds `gpu.lock` forever (a 53-min wedge was
   observed, with 12 waiters parked and the GPU idle). Fix in every sampler: close inherited fds
   (`exec 3<&- 4<&- … 9<&-`) and `kill -0 $PPID || exit 0`. Applied to `inner*.sh`/`smp3.sh`.
5. **Scripts silently lost their +x** (`inner2.sh`, `inner3.sh`, `smp3.sh` were 644 after a
   rewrite) — v3 rows died with `Permission denied` *after* acquiring the lock, so the driver
   walked the spec and produced nothing. **Check modes whenever a harness is rewritten.**

---

## 3. The budget model — the headline deliverable (`plan.py`)

Two-pool planner, calibrated against every observed pass/fail. Constants (MiB unless noted):

```
GTT_PER_LAYER 274.0   GTT_OTHER 520.0   GTT_MAX_NCM 26
W_BASE 2280 (+0.64 per -ub unit, at ub 256)   VRAM_RESERVE 32
KV/token: q8_0 10.65 KiB | q4_0 5.60 KiB | f16 21.3 KiB
VRAM_PRED = W_BASE + 0.64·(ub-256) + 274·(40-ncm) + KV + arena
GTT_PRED  = 274·ncm + 520

death rule   : VRAM_PRED + 32 <= 8176  AND  GTT_PRED <= 7933     (both refuse)
frontier rule: --max-arena answers ceiling - WALL_MARGIN (128 MiB), floored to 128
```

* **Retrodiction: 8/10.** Both misses explained — the `mmap` row is a different regime, and
  `p2.128k.q8.m1024` is a knife-edge false-refuse whose identical config failed for the other ⚠ corrected 2026-10-17, see top
  session. All 6 observed FAILs are correctly refused.
* ⚠ **corrected 2026-10-18:** the GTT half is a *death rule*, not policy. `ncm 28` (GTT_PRED 8192) and
  `ncm 30` (8740) are over the 7933 MiB pool and device-lose at load — `dy5.c` did, twice, and the old
  gate printed `GTT 8740 / 7933 (free -807)` and returned **PASS**. It refuses now (retrodict 0/55 on
  `results_dyn.csv`). n27 (7918, +15) still only warns. See [`arena/DYNAMIC-MEMORY-AUDIT.md`](arena/DYNAMIC-MEMORY-AUDIT.md) §5.
* **GTT headroom by `--n-cpu-moe`:** n24 +837, n25 +563, n26 **+289**, n27 **+15** MiB — so n27 rows do
  complete at small contexts, but only until any other GTT claimant appears.
* **Ceiling arena @ n26** (the raw table; `plan.py --max-arena --wall-margin 0`), and the context
  ceiling it implies. **Use `ceiling − 128`**: rows that peak at the wall decode 8–12% slower
  (`dy8.a/b` at 8167 → 23.9/24.4 vs `dy7.c` at 8104 → 26.0/26.5), so `--max-arena` now stops 128 MiB
  short.

| ctx | q8_0 KV ceiling | q4_0 KV ceiling | q4_0 frontier (usable) |
|---|---|---|---|
| 2k | 2007 | 2017 | 1792 |
| 32k | 1687 | 1849 | 1664 |
| 64k | 1346 | 1670 | 1536 |
| 96k | 1006 | 1490 | 1280 |
| **128k** | **665** | **1311** | **1152** |
| 160k | 324 (edge) | 1132 | 896 |
| 192k | −17 → **won't fit** | 953 | 768 |
| 256k | −698 → **won't fit** | 594 | 384 |

**Answers:** *q8_0 KV caps just past 128k; q4_0 KV reaches the model's full 262144-token train
length.* The **128k fix is `-ctk/-ctv q4_0 --n-cpu-moe 26` + arena ≤1280** (ceiling 1311; 1280 is
inside the margin and is measured good at 26.4, so it stays the recommendation for that shape), which
sits at VRAM 8027/8176 and GTT 7644/7933 (**+289** MiB) instead of the old q8/n27 at (+15). At 16k with
`-ub 1024` the frontier lands exactly on the best measured row (`dy7.c`, 26.0–26.5 tok/s).

---

## 4. Bandwidth ceiling — kills the "experts in host memory" idea

Measured today with a standalone Vulkan probe (`~/lin_work/bw/`, 1 GiB grid-stride streaming kernel,
uvec4, verified loads):

| pool | shader-read bandwidth |
|---|---|
| **VRAM** | **389.7 GB/s** (99% of the 5600M's 394 GB/s HBM2 ⇒ the probe is sound) |
| **GTT / host memory** | **6.79 GB/s** |

Two independent probes agree (GPU shader stream 6.79; CPU pinned-expert read 6.9; pageable 4.4). ⚠ corrected 2026-10-17, see top
The cause is the **PCIe 3.0 ×8** link: 7.88 GB/s theoretical × 86% = 6.8 GB/s. This is a hardware
ceiling.

**Consequence:** putting cold experts in host memory costs the same ~6.8 GB/s whether the *CPU* or
the *GPU* reads them. At 128k the off-device expert traffic is ≈232 MiB/token ⇒ **≈34 ms/token,
irreducible for any "experts in GTT" design**. So:

* the proposed `Vulkan_Host` buffer-type lever is **not worth building** (it would need a one-line
  addition to `parse_tensor_buffer_overrides()`, `common/arg.cpp:248-260`, which today enumerates
  only `ggml_backend_dev_buffer_type(dev)`);
* the only real levers are **fewer bytes** — higher arena hit rate, a smaller expert type
  (IQ2_XXS), q4_0 KV.

---

## 5. Measured decode points (shallow 2001-token fill at the *target* allocation, unless noted)

This instrument is the point: it reproduces the memory layout and graph of the deep case in
~20–90 s instead of 26 min.

| config | ctx | arena | KV | pp tok/s | decode tok/s | VRAM/GTT peak | note |
|---|---|---|---|---|---|---|---|
| reference small | 2k | 2048 | q8 | — | **27.18** | — | the "good token" baseline |
| `d2.64k.q8.m1536` | 64k | 1536 | q8 | 158.71 | **27.03** | 7944 / 7900 | hit 74.02% |
| `d2.32k.q8.m1792` | 32k | 1792 | q8 | 157.96 | **11.71** | — / 7933 | recovered row |
| `p2.128k.q8.m1024` | 128k | 1024 | q8 | 157.67 | **11.43** | 8149 / 7932 | hit 66.9% |
| `p2.128k.q8.m0` | 128k | **0** | q8 | 157.01 | **15.64** | 7127 / 7932 | **no cache — 37% faster** | ⚠ corrected 2026-10-17, see top
| `a128k.mmap.m2048` | 128k | 2048 mmap | q8 | 22.58 | 5.03 | 8051 / 1673 | mmap regime — ruled out |
| their `c131072…m768` | 128k | 768 | q8 | **80.55** | 9.55 | 8133 / 7955 | real 126013-token fill | ⚠ corrected 2026-10-17, see top

Three conclusions that survive the noise:
* **The 128k decode drop is not attention-at-depth.** 2k *filled* at the 128k layout = 11.43 tok/s ⚠ corrected 2026-10-17, see top
  vs 27.18 at `-c 2048`. Cost scales with **allocated** context/layout, not with fill depth.
* **A big MoE cache can be a loss at the 128k layout** (arena 0 beat arena 1024 by 37%). Single ⚠ corrected 2026-10-17, see top
  runs, so *confirm before acting* — but the mechanism is plausible: cache misses pay PCIe uploads
  at 6.8 GB/s (3645 misses / 3901 MiB uploaded in the 64k row).
* **TTFT decomposition** (prefill): a fill-depth term (attention FLOPs ≈6.1 ms/token at 126k
  filled) plus an allocation term (+55%, ≈18% of the 26-min TTFT at only 2001 tokens).
  Attention FLOPs = 163840·f per token ⇒ ≈2.6 PFLOPs at f=126k ⇒ **≥31%** of the 1564 s prefill at
  peak TFLOPS; `-fa 1` only; quantized KV does not reduce these FLOPs.
  Corrected TTFT: **2k 19 s / 32k 3.2 min / 64k 7.6–9.5 min / 128k 26.7 min**.

Other established results (earlier, still standing): `-t 8` gives **+64%** over `-t 2` (18.70 vs ⚠ corrected 2026-10-17, see top
11.43-class numbers; t7/t14 no gain); `-fa 1` inverts the macOS result on RADV; MTP pays only when
the model is fully VRAM-resident; Bonsai 27B wants the **g64** pack (`block_q2_0`), not the PrismML
g128 fork; the 128k context *crash* fix is `patches/p021-heads-first.patch` (toggle
`GGML_VK_DISABLE_P021_MR`).

---

## 6. Harness contract (use it; don't rewrite it)

`~/lin_work/arena_ctx/` — spec line: `tag ctx prompt arena loadmode ncm ub t kv [env...]`

```bash
run3.sh specs_X.txt          # gated v3 runner: smp3 sampler + plan.py pre-flight + v3 columns
bash gpu.sh inner3.sh TAG CTX PROMPTFILE ARENA LOADMODE NCM UB T [KV] [ENV..]
```

* `run3.sh`/`inner3.sh` = telemetry v3 (20 card channels: vram, gtt, vis_vram, edgeC, procs,
  busy%, mem_busy%, watts, sclk/mclk + DPM active states, load1, cpuTicks, hotTicks, nThreads,
  ctxtSw, rss, junctionC, memC; plus a 5 Hz load trace) and the card-derived budget **gate**.
* Deep loggers are **pure env, no rebuild**: `GGML_SCHED_DEBUG=2`, `GGML_VK_SYNC_LOGGER=1`,
  `GGML_VK_MEMORY_LOGGER=1`, `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=100000`
  (+ `GGML_VK_PERF_LOGGER_CONCURRENT=1` for true concurrent node times).
* `analyze.py TAG` prints `[sampler] [load trace] [scheduler] [barriers] [placement] [gpu ops]`.
  Validated by replay on a real perf log: MUL_MAT_ID 33.5% (285 GFLOPS/s), MUL_MAT_VEC 31.7% (281),
  MUL_MAT 8.5% (471), FLASH_ATTN_EXT 1.8% (237).
* **Every GPU run goes through `gpu.sh`** (flock + cool-to-65 °C). Benchmarking without it
  contaminated rows in both sessions' studies.

---

## 7. Hazards that will bite a fresh session

* **Do not edit a spec file while its `while read` chain is executing it** (byte-offset reads ⇒
  skipped lines). Appending data lines is safe; deleting/reordering is not.
* **Killing a driver leaves its queued `flock` child alive** — it still runs one row. Kill both,
  and identify orphans by `ppid=systemd --user` (they still hold queue slots).
* **Self-match trap:** `kill`/`pkill -f` patterns match your own shell — use bracket patterns
  (`pkill -f "specs_12[8]k.txt"`) or explicit PIDs.
* **Cooldown is charged per row:** with the card left at 96 °C by another job, `gpu_cool_to 65` adds
  minutes *per row*. Expect contention to dominate wall-clock, not compute.
* **Don't rebuild `~/llama.cpp-ctx` (or `build-vulkan`) while a benchmark runs from it.**
* **GTT is a driver setting** (`amdgpu.gttsize`, default ≈half RAM) — raising it needs sudo, as does
  mlock (`RLIMIT_MEMLOCK` is 8 MB). Keep pinned host sets under the 7.75/7.93 GiB cap;
  `--cpu-moe --load-mode none` wants 11.5 GiB and reliably device-losts.
* `edge` in `results.csv` is GPU edge **temperature**, not utilization. `hwmon/freq*_input` read 0
  on this card — use `pp_dpm_sclk`/`pp_dpm_mclk` active (`*`) states.
* Disk is ~99% full: keep new logs/traces small (deep probes use a 2k prompt, `N=4`).

---

## 8. What is in flight right now

* `specs_tele.txt` (6 rows, deep loggers) and `specs_bigctx.txt` (8 cheap ceiling probes + 2 real
  fills at 96k/128k), both queued behind the other session's `llama-bench` (3000 s) jobs.
* Ceiling probe set: 96k/160k/192k/256k on q4_0, 96k on q8_0, 256k with arena 512/256/0, 96k ub512.
  All pass the gate. Decision rule baked into the spec: if 192k/256k shallow decode is **< 8 tok/s,
  quit above 128k** — local models also degrade a little past ~100k, so the useful window is
  96k–128k and no multi-hour fill above 128k is queued.
* Two rows ran but were not appended by the harness (log complete, `results.csv` untouched):
  `d2.64k.q8.m1536` (pp 158.71 / dec 27.03, hit 74.02%) and `p2.128k.q8.m0` (pp 157.01 /
  dec 15.64). Treat as recovered side data, not as `results.csv` rows.

---

## 9. What to try next (ranked by expected value per GPU-hour)

1. **Confirm the arena-0 win at the 128k layout.** This is the highest-value single experiment: if ⚠ corrected 2026-10-17, see top
   "no MoE cache" really beats a 1024 MiB cache by 37% at large contexts, the default is wrong.
   A/B `--moe-cache-mib 0 / 512 / 1024 / 1536` at `-c 131072` with a 2k fill, **N=192 and 3
   repeats** (single runs swing 1.5–1.7×, so one run proves nothing).
2. **Now that the fix gives +289 MiB of GTT headroom**, sweep the arena at the *128k q4_0/n26* ⚠ corrected 2026-10-17, see top
   config (768 → 1280) and find the decode optimum. The sign of the cache effect may flip once the
   arena is not competing with GTT.
3. **Finish the IQ2_XXS prototype** — it is the only lever that attacks the irreducible ~232 MiB/token ⚠ corrected 2026-10-17, see top
   of expert traffic (1.07 MiB → ~0.35 MiB per expert could cut the off-device term ~3×). Sequence:
   rebuild, `test-backend-ops -o MUL_MAT,MUL_MAT_ID`, ppl gate, `iq2xxs_ab.sh`, then **revert and
   document** (as already agreed).
4. **Price q4_0 KV on quality** (it buys 646 MiB at 128k). Run the ppl gate before adopting it for ⚠ corrected 2026-10-17, see top
   real work — the speed case is already won.
5. **Land the utilization answer** once `specs_tele` runs: `busy%` vs `mem_busy%` vs CPU-parallelism ⚠ corrected 2026-10-17, see top
   and hot-thread share for `t.128k.q8.m768.d8` / `t.128k.q8.m0.d8` / `t.2k.q8.m2048.d8` /
   `t.128k.q4.n26.m1280.d8`. This is what tells you whether the remaining ~70 ms/token is GPU work
   or PCIe-wait.
6. **Make the arena card-derived by default.** `plan.py` already computes the max arena for ⚠ corrected 2026-10-17, see top
   ctx/KV/ub/ncm; nothing in the engine does. Either emit the recommended value from the pre-flight
   or wire it into the harness as the default, so a run cannot be started at a size that will OOM.
7. **Do not build the `Vulkan_Host` path** (see §4) unless (1) and (2) both fail.
8. Lower priority, already-scoped: MTP at `-t 8`
   (`T=8 OUT=~/lin_work/mtp_35b_t8.csv bash mtp_35b.sh`), forward `patches/p021-heads-first.patch`
   upstream, and append a dated correction to `.scratch/apple-intel-assistant/issues/01-model-selection.md`.

---

## 10. File map / ownership

**Mine (safe to read and extend):**
`~/lin_work/arena_ctx/` — `inner.sh` (v1) `inner2.sh`/`run2.sh` (v2) `inner3.sh`/`run3.sh` (v3),
`smp3.sh`, `plan.py`, `analyze.py`, `busy_stats.py`, `specs_{128k,knob,tele,bigctx,depth,real,screen}.txt`,
`results.csv` (3 rows), `logs/` (incl. `*.RECOVERED.txt`), `prompts/`, `TELEMETRY.md`, `README.md`,
`tests/` (parser fixtures) · `~/lin_work/bw/` (bandwidth probe + `vram.csv`/`host.csv`) ·
repo: `engine/linux/telemetry/` (committed: `d45f0bc`, `ece06ed`).

**Other session's — do not clobber:** `engine/linux/arena/RESULTS.md`, `engine/linux/LONG_CONTEXT.md`,
`engine/linux/MOE_CACHE_REVIEW.md`, `engine/linux/{data,patches,tools,fan}/`, `~/llama.cpp-ctx`,
`~/llama.cpp-arena`, `~/llama.cpp-moe`, and the shared `gpu.sh`.

**Do not touch `~/llama.cpp`'s `ggml-cuda`** — it was never compiled (`GGML_CUDA:BOOL=OFF`); CUDA
is a reference only. ROCm is not viable (gfx1012).
