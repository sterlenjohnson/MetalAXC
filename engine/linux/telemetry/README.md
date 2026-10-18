# engine/linux/telemetry: what the GPU and the engine are doing

Instrumentation for the 35B-A3B runs on the 5600M: which component is busy, and what it waits on.
Reference (channels, how to read them, hazards, pre-flight gate): [`TELEMETRY.md`](TELEMETRY.md).

| file | role |
|------|------|
| `smp3.sh OUT [FAST]` | sampler: 20 card channels at 1 Hz to `OUT`, plus a 5 Hz VRAM/GTT/vis/RSS trace to `FAST` for the first 120 s |
| `analyze.py TAG` | one log to a component report (`[sampler] [load trace] [scheduler] [barriers] [placement] [gpu ops]`) |
| `plan.py` | card-derived VRAM/GTT budget and pre-flight gate (details in `TELEMETRY.md`) |

## Run

Engine-side layers are plain env vars (no rebuild, no patch):

```sh
GGML_SCHED_DEBUG=2            # graph split map (needs -v: the DEBUG level is dropped by default)
GGML_VK_SYNC_LOGGER=1         # per-dispatch trace with pipeline-barrier insertions
GGML_VK_MEMORY_LOGGER=1       # every allocation: device vs host, with sizes
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=100000   # one accumulated per-op GPU table
```

Use **short probes** (2k prompt, `N=4`) at the `-c` you care about: `-c` allocates the whole KV cache,
so a shallow fill reproduces the allocation layout and graph in ~20 s instead of 26 min.
Then `./analyze.py <tag> --top 10`.

## Where things live

- The runner (`inner3.sh` / `run3.sh`: sampler wiring, `plan.py` gate, `results.csv` append) is
  machine-local, with absolute paths to the shared GPU lock. The live copy is `~/lin_work/arena_ctx/`,
  which also holds specs, `logs/` and raw rows. This directory is the repo copy of the tools only.
- Outputs per run `<tag>`: `<tag>.load` (5 Hz trace), `logs/<tag>.plan` (projection), a row in
  `results.csv`.
- `smp3.sh` sources `../gpu_sysfs.sh` (`gpu_busy_pct`, `mem_info_vram_used`, hwmon reads) when run from here.

## Tracker

`python3 -I track.py [--results4 PATH] [--csv OUT] [LOGDIR ...]` parses `llama-completion -v` logs (default `~/lin_work/arena_ctx/logs`) into one row per run and prints a summary table. `samp_ms_per_tok` (sampling ms / decode tokens) flags CPU-thermal throttling: `cpu_throttled` = above 1.0 (normal ~0.5, throttled ~2.1). Stdlib only.
