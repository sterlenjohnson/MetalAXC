# engine/linux/telemetry — what the GPU and the engine are actually doing

Four tools that answer "which component is used, and what is it waiting on" for the 35B-A3B runs on
this box. They are the instrumentation behind the utilization / placement findings; see `TELEMETRY.md`
for the reasoning and for how to read each channel.

| file | what it is |
|------|------------|
| `smp3.sh OUT [FAST]` | the sampler. 20 card channels at 1 Hz (GPU busy%, **memory-controller busy%**, **BAR-window use**, DPM states, per-thread CPU ticks, hot-thread share, wakeups/s, RSS, temps) plus a **5 Hz** VRAM/GTT/vis/RSS trace to `FAST` for the first 120 s, where the transient allocation overshoot that precedes `ErrorDeviceLost` happens. |
| `analyze.py TAG` | turns one log into a component report: `[sampler]` phase table, `[load trace]`, `[scheduler]` split map with per-boundary bytes, `[barriers]` wave sizes, `[placement]` device-vs-host allocations, `[gpu ops]` per-op-class ms/GFLOPS. |
| `plan.py` | the card-derived budget. `--retrodict` scores the model against completed rows; `--csv` is the pre-flight gate (`exit 3` = will not fit); bare invocation prints the max-arena table per context/KV/ubatch and the GTT headroom per `--n-cpu-moe`. |
| `TELEMETRY.md` | the instrument ladder: five layers, what each answers, what it costs, and the engine env hooks behind them. |

## Enabling the engine-side layers

They are plain environment variables, so they need no rebuild and no patch:

```sh
GGML_SCHED_DEBUG=2            # graph split map (needs -v: the DEBUG level is dropped by default)
GGML_VK_SYNC_LOGGER=1         # per-dispatch trace with pipeline-barrier insertions
GGML_VK_MEMORY_LOGGER=1       # every allocation: device vs host, with sizes
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=100000   # one accumulated per-op GPU table
```

Run them on **short probes** (2k prompt, `N=4`) at the context you care about: `-c` allocates the whole
KV cache, so a shallow fill reproduces the allocation layout and the graph for ~20 s instead of 26 min.

## Where the runner lives

The runner that drives these (`inner3.sh` / `run3.sh`, which wire the sampler in, apply the `plan.py`
gate before each launch, and append the projection to the results CSV) is machine-local and keeps
absolute paths to the shared GPU lock, so it stays in `~/lin_work/arena_ctx/` together with the specs,
logs and raw rows. These four files are the copy worth keeping in the repo; `~/lin_work/arena_ctx/` is
the live one.

`gpu_sysfs.sh` (the source of `gpu_busy_pct`, `mem_info_vram_used`, the hwmon reads) lives one directory
up and is sourced by `smp3.sh` as `../gpu_sysfs.sh` when run from here.
