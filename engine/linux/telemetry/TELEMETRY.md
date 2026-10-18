# TELEMETRY: the instrument ladder ("what is used, what waits on what")

Entry point and run instructions: [`README.md`](README.md). Five independent layers; each answers
what the one below cannot. Enable only what the question needs: the engine-side loggers serialize
output, so deep rows use short probes (2k prompt, `N=4`). `analyze.py TAG` reads all five.

| # | layer | enable | answers | cost |
|---|-------|--------|---------|------|
| 1 | card counters | `smp3.sh` (always on in `inner3.sh`) | is the GPU busy, waiting on host or on its own memory, is a buffer in the wrong pool | 1 Hz + 5 Hz, negligible |
| 2 | graph split map | `GGML_SCHED_DEBUG=2` | ops on Vulkan vs CPU, splits (= GPU<->CPU handoffs), tensors and bytes crossing each boundary | one dump per graph shape |
| 3 | barrier trace | `GGML_VK_SYNC_LOGGER=1` | dispatches per pipeline barrier (wave size): how much the GPU can run back-to-back | one line per dispatch |
| 4 | placement trace | `GGML_VK_MEMORY_LOGGER=1` | every allocation: size + `device` vs `host` (GTT) | one line per allocation |
| 5 | per-op GPU time | `GGML_VK_PERF_LOGGER=1` + `GGML_VK_PERF_LOGGER_FREQUENCY=100000` | GPU ms and GFLOPS per op class (one table at shutdown) | one table per run |

## Layer 1: `smp3.sh` card channels

Columns: vram, gtt, **vis_vram**, edge C, procs, gpu_busy%, **mem_busy%**, watts, sclk, mclk, DPM
states, load, cpu-ticks, **hot-thread ticks**, n_threads, **ctxt switches/s**, rss, junction, mem C.

- **`mem_busy%` vs `gpu_busy%`.** `gpu_busy%` counts any time work is queued, including memory stalls.
  Both high: bandwidth-bound (streaming experts over PCIe). `gpu_busy%` low and `mem_busy%` low: the GPU
  ran dry and waits on the host (sync, copy, CPU expert compute).
- **`vis_vram`** (eDeviceLocal + host-visible, the 1 GiB BAR window) is the fallback detector. Non-trivial
  use means an allocation hit the slow pool that `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` avoids.
- **DPM states, not hwmon.** `hwmon/freq1_input`/`freq2_input` read 0 on this card. `pp_dpm_sclk`/
  `pp_dpm_mclk` mark the active state with `*`; `sclk = 0` means the hardware itself idled.
- **Hot-thread share** = busiest thread's share of process CPU ticks. `hot ~ total/nthreads`: the worker
  pool is working (CPU expert matmul). `hot >> mean`: the dispatch/synchronize thread is the bottleneck
  (sync overhead, not compute).
- **wakeups/s** = voluntary + nonvoluntary context switches; large means sync-per-layer.
- `<tag>.load`: 5 Hz VRAM/GTT/vis/RSS over the first ~120 s. 1 Hz misses the transient allocation spike
  before `ErrorDeviceLost`; `analyze.py` reports the peak and its time (how "driver grows GTT past its
  stated total" was pinned).

## Layers 2-5

- **Split map.** Reports splits per graph with backend (the GPU<->CPU handoffs per token, where
  per-layer sync cost lives), bytes crossing each boundary with tensor names (per-token PCIe map; for the
  MoE design the crossing set should be expert activations only), and activation bytes per backend.
- **Barriers.** Small waves (1-3) mean the GPU is serialized; large waves mean it can fill queues. Tells
  you whether a kernel-level win is reachable at all.
- **Placement.** `eDeviceLocal` includes the BAR window, so this trace cannot separate it from real
  VRAM: pair with `vis_vram`. Shows which allocation chose the host path and how big it was.
- **Per-op time.** `analyze.py` groups by op class with share and GFLOPS. Plain logger numbers are
  pessimistic floors (it drains per op); shares and rankings survive. `GGML_VK_PERF_LOGGER_CONCURRENT=1`
  reports per-node concurrent times when dispatches overlap.

## Pre-flight gate: `plan.py`

```
./plan.py                      # budget summary + max-arena table (usable + ceiling) + GTT headroom
./plan.py --retrodict          # score the model against every completed row
./plan.py --csv --ctx 131072 --kv q4_0 --ub 256 --ncm 26 --arena 1280   # exit 3 == do not launch
```

`inner3.sh` calls it before every launch, writes the projection to `logs/<tag>.plan`, appends it to
`results.csv`, and records `PLAN_REFUSE(...)` instead of launching a configuration that cannot fit the
card as it is right now. Calibration and residuals: `plan.py --retrodict`.

Two rules, and they are different rules:

- **The death rule** — `VRAM_PRED + 32 <= 8176` **and** `GTT_PRED <= 7933`. Both refuse (exit 3). The
  GTT half was a warning until 2026-10-18, which let `--n-cpu-moe 28..30` pass the gate and then
  device-lose at load with `Not enough memory for command submission` (the driver grows the pool past
  7933 and the submit fails); it now refuses, and retrodicts 0/55 on the dynamic-memory chain.
- **The frontier rule** — `--max-arena` answers `ceiling - WALL_MARGIN (128 MiB)`, floored to 128, not the
  ceiling. Rows that peak at the wall decode 8-12% slower than the same config ~128 MiB lower
  ([`../arena/DYNAMIC-MEMORY-AUDIT.md`](../arena/DYNAMIC-MEMORY-AUDIT.md) §3), so filling to the ceiling
  is a loss. `--wall-margin 0` (or `--ceiling`) reproduces the raw arithmetic table, which is what the
  handoff §3 table is.

**Arena `auto`:** put `auto` in the spec's arena field and `inner3.sh` resolves it with
`plan.py --max-arena --ctx C --kv KV --ub UB --ncm N` (largest arena *worth using*, floored to a
multiple of 128 MiB; prints a bare integer, exit 3 if even arena 0 does not fit -> `PLAN_REFUSE`). The
resolved number is what `.plan` and the `results.csv` arena column record. `--max-arena` sizes; the
`--csv` pre-flight is what refuses, so a GTT-over-budget `ncm` still gets its reason written to `.plan`.
Test: `tests/test_max_arena.sh`.

## Hazard: orphaned sampler holds `gpu.lock` (fixed 2026-10-17)

The sampler is forked after the shared GPU lock is taken, so it inherits the lock fd; an orphaned sampler
keeps `gpu.lock` open and `flock` locks out every session. Seen once: **~53 minutes** with the GPU idle
at 0%, twelve waiters parked in `locks_lock_inode_wait`, and a row that completed at 08:44 never written.
Both runners now carry the fix:

```sh
( exec 3<&- 4<&- 5<&- 6<&- 7<&- 8<&- 9<&- 2>/dev/null   # drop the inherited lock fds
  while :; do
    kill -0 $PPID 2>/dev/null || exit 0                  # and do not outlive the shell that owns the run
    ... sampler body ...
    sleep 1
  done ) > "$smp" & sp=$!
```

Detection: every waiter in `locks_lock_inode_wait` and no `llama-*` running. Find the holder with
`readlink /proc/*/fd/* | grep gpu.lock` and check whether it is a sampler whose parent is gone.

## Other engine hooks on this tree (not wired in)

`GGML_VK_PIPELINE_STATS=<filter>` (per-shader pipeline statistics), `GGML_VK_MAX_NODES_PER_SUBMIT`,
`GGML_VK_SERIALIZE_SUBMISSIONS`, `GGML_VK_ASYNC_USE_TRANSFER_QUEUE`, `GGML_VK_DISABLE_ASYNC`,
`GGML_VK_SUBALLOCATION_BLOCK_SIZE`, `GGML_VK_ENABLE_MEMORY_PRIORITY`,
`GGML_VK_FORCE_MAX_ALLOCATION_SIZE`, `GGML_VK_FORCE_MAX_BUFFER_SIZE`, `GGML_VK_DEBUG_MARKERS`
(with renderdoc), `GGML_VK_MEMORY_LOGGER`'s deallocation half, `GGML_SCHED_DEBUG_REALLOC`.
