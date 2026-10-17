# TELEMETRY — the instrument ladder for "what components are used, and what waits on what"

Five independent layers. Each answers a question the layer below cannot. Enable only what the question
needs: the engine-side loggers are free to run but they serialize output, so deep rows use short probes
(2k prompt, `N=4`).

| # | layer | how to enable | answers | cost |
|---|-------|---------------|---------|------|
| 1 | card counters | `smp3.sh` (always on in `inner3.sh`) | is the GPU busy at all, is it waiting on the host or on its own memory, is a buffer in the wrong pool | 1 Hz + 5 Hz, negligible |
| 2 | graph split map | `GGML_SCHED_DEBUG=2` | which ops run on Vulkan vs CPU, how many splits (= GPU↔CPU handoffs), **which tensors cross each boundary and how many bytes** | one dump per distinct graph shape |
| 3 | barrier trace | `GGML_VK_SYNC_LOGGER=1` | how many dispatches sit between pipeline barriers (wave size), i.e. how much of the graph the GPU can run back-to-back | one line per dispatch per compute |
| 4 | placement trace | `GGML_VK_MEMORY_LOGGER=1` | every allocation: size + `device` (eDeviceLocal = VRAM **and** the 1 GiB BAR window) vs `host` (GTT) | one line per allocation |
| 5 | per-op GPU time | `GGML_VK_PERF_LOGGER=1` + `GGML_VK_PERF_LOGGER_FREQUENCY=100000` | GPU ms and GFLOPS per op class (one accumulated table at shutdown) | one table per run |

All five are read by `analyze.py TAG`:

```
./analyze.py t.128k.q8.m768.d8 --top 10
```

## Layer 1 — `smp3.sh`, the card channels

Columns (see the header of `smp3.sh`): vram, gtt, **vis_vram**, edge C, procs, gpu_busy%, **mem_busy%**,
watts, sclk, mclk, DPM states, load, cpu-ticks, **hot-thread ticks**, n_threads, **ctxt switches/s**,
rss, junction, mem C.

Reading it:

* **`mem_busy%` vs `gpu_busy%`** — the whole point. `gpu_busy%` counts any time the GPU has work queued,
  including when it is stalled on memory. If `gpu_busy%` is high *and* `mem_busy%` is high, the card is
  bandwidth-bound (streaming experts over PCIe). If `gpu_busy%` drops while `mem_busy%` is low, the GPU
  has run dry and is waiting on the **host** (a sync, a copy, or CPU expert compute).
* **`vis_vram` (eDeviceLocal + host-visible, the 1 GiB BAR window)** — the fallback detector. Non-trivial
  use here means an allocation landed in the slow host-visible device-local heap. This is the pool
  `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` exists to avoid, and the DCC/BAR-window path the allocator
  prefers when it is not set.
* **DPM states, not hwmon** — `hwmon/freq1_input`/`freq2_input` read 0 on this card. `pp_dpm_sclk`/
  `pp_dpm_mclk` mark the *active* state with `*`; `sclk = 0` means the hardware itself decided it was
  idle. That is ground truth, independent of the driver's busy counter.
* **hot-thread share** — fraction of process CPU ticks in the single busiest thread. `hot ≈ total/nthreads`
  means the worker pool is doing the work (CPU expert matmul). `hot ≫ mean` means one thread (the graph
  dispatch / synchronize loop) is the bottleneck: that is a *sync-overhead* signature, not compute.
* **wakeups/s** — voluntary + nonvoluntary context switches per second. A sync-per-layer design shows up
  here as a large number; a batched design does not.

Plus `<tag>.load`: a **5 Hz** VRAM/GTT/vis/RSS trace over the first ~120 s. 1 Hz cannot see the
transient allocation spike that precedes `ErrorDeviceLost`; this can. `analyze.py` reports the peak and
the time of the peak, which is how the "driver grows GTT past its stated total" failure was pinned.

## Layer 2 — the split map (`GGML_SCHED_DEBUG=2`)

`analyze.py` reduces the dump to:

* splits per graph and the backend of each (`Vulkan` / `CPU`) — **this is the number of GPU↔CPU
  handoffs per token**, and it is where per-layer synchronization cost lives;
* bytes of inputs crossing each split boundary, with the tensor names — the per-token PCIe traffic map.
  The MoE design lives or dies here: the crossing set should be expert activations, nothing else;
* activation bytes per backend and top ops by bytes.

## Layer 3 — barriers (`GGML_VK_SYNC_LOGGER=1`)

Output is a per-dispatch trace with a bare `sync` line wherever the backend had to insert a pipeline
barrier. `analyze.py` reports dispatches per barrier and the wave-size distribution. Small waves (1–3)
mean the GPU is being serialized; large waves mean it can fill its queues. This is the layer that tells
you whether a kernel-level tuning win is even reachable.

## Layer 4 — placement (`GGML_VK_MEMORY_LOGGER=1`)

Every allocation with its size and whether it is `device` (`eDeviceLocal`) or `host`. Caveat that
matters: **`eDeviceLocal` includes the host-visible BAR window**, so this trace alone cannot distinguish
the 1 GiB window from real VRAM — pair it with the `vis_vram` column from layer 1.

This is the "it knows the card, so why fall back?" answer in raw form: you can see exactly which
allocation chose the host path and how big it was.

## Layer 5 — per-op GPU time (`GGML_VK_PERF_LOGGER=1`)

One accumulated table (`FREQUENCY=100000` => printed at shutdown, not per compute). `analyze.py` groups
by op class with share-of-total and GFLOPS. Use `GGML_VK_PERF_LOGGER_CONCURRENT=1` instead when
dispatches overlap, which reports per-node concurrent times rather than drained per-op times (the plain
logger's absolute numbers are pessimistic floors when the GPU pipelines work; shares and rankings
survive).

## Operational hazard the instrumentation exposed (fixed 2026-10-17)

The sampler is forked **after** the shared GPU lock is taken, so it inherits the lock's file descriptor.
A background child that outlives its parent therefore keeps `gpu.lock` open, and `flock` on an open file
description locks out every session. That is not hypothetical: a killed chain left its sampler subshell
alive, and the lock stayed held for **~53 minutes** with the GPU idle at 0% (all twelve waiters parked in
`locks_lock_inode_wait`) while a row that had *completed* at 08:44 never got its result written.

Two lines make it structurally impossible, and both runners now carry them:

```sh
( exec 3<&- 4<&- 5<&- 6<&- 7<&- 8<&- 9<&- 2>/dev/null   # drop the inherited lock fds
  while :; do
    kill -0 $PPID 2>/dev/null || exit 0                  # and do not outlive the shell that owns the run
    ... sampler body ...
    sleep 1
  done ) > "$smp" & sp=$!
```

Detection, if it happens again: every waiter is in `locks_lock_inode_wait` and no `llama-*` is running —
then look for the process holding the lock fd (`readlink /proc/*/fd/* | grep gpu.lock`) and check whether
it is a *sampler* (its parent is already gone) rather than a live row.

## Other engine hooks found on this tree (not yet wired in)

`GGML_VK_PIPELINE_STATS=<filter>` (per-shader pipeline statistics), `GGML_VK_MAX_NODES_PER_SUBMIT`,
`GGML_VK_SERIALIZE_SUBMISSIONS`, `GGML_VK_ASYNC_USE_TRANSFER_QUEUE`, `GGML_VK_DISABLE_ASYNC`,
`GGML_VK_SUBALLOCATION_BLOCK_SIZE`, `GGML_VK_ENABLE_MEMORY_PRIORITY`,
`GGML_VK_FORCE_MAX_ALLOCATION_SIZE`, `GGML_VK_FORCE_MAX_BUFFER_SIZE`, `GGML_VK_DEBUG_MARKERS`
(via `GGML_VK_DEBUG_MARKERS` + renderdoc), `GGML_VK_MEMORY_LOGGER`'s deallocation half,
`GGML_SCHED_DEBUG_REALLOC`.

## The pre-flight gate

`plan.py` turns layers 1 and 5 into a decision *before* a run instead of a post-mortem:

```
./plan.py                      # budget summary + max-arena table + GTT headroom per n-cpu-moe
./plan.py --retrodict          # score the model against every completed row
./plan.py --csv --ctx 131072 --kv q4_0 --ub 256 --ncm 26 --arena 1280   # exit 3 == do not launch
```

`inner3.sh` calls it before every launch, writes the projection to `logs/<tag>.plan`, appends it to
`results.csv`, and records `PLAN_REFUSE(...)` instead of launching a configuration that cannot fit the
card as it is right now. Calibration and residuals: `plan.py --retrodict`.
