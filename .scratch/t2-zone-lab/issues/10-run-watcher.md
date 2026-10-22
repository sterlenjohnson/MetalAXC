# 10 — The run watcher: replace the three shell watchers

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

Today a benchmark is wrapped in three cooperating scripts:

- `engine/linux/junction_watch.sh` — kills the engine when the junction
  crosses the limit,
- `/tmp/opencode/llama_watch.sh` — the 1 Hz telemetry sampler and the
  cool-to-65 °C gate,
- `/tmp/opencode/cpu_while_busy.py` — the CPU clock distribution over the busy
  samples.

The watcher is the same three things in one place, with the junction drawn
against the limit rather than printed in a log tail.

## The panel

- junction against the watchdog limit, live, with the margin in degrees;
- the prefill rate so far (token count and tok/s);
- the CPU clock histogram over the busy samples, and the share of samples
  under 1000 MHz — the number that shows the clamp biting;
- the host-cache hit rate when the engine reports it;
- running peaks for junction, watts and CPU clock;
- the kill: when the junction crosses the limit the panel says so *before*
  the engine is killed, and records what it reached.

## What it replaces and what it must not replace

The shell harness stays the way benchmarks are run — the watcher does not own
the measurement discipline yet (see the open question in the spec). This
ticket is the *view* of a run that something else started: the watcher
follows the process, reads its log and its telemetry, and shows the numbers.

The gate logic (cool to 65 °C edge, 68 °C junction, AC power, lid open, one
process) is displayed as a checklist the operator ticks, not silently
assumed.

## The three layouts

The three scripts' telemetry layouts differ, and any parser must branch on
the layout, not on a column index:

```
epoch loadavg jct sclk cpu watts            (llama_watch.sh)
epoch jct mem sclk cpu watts                (ubsweep.sh)
epoch edge jct mem sclk watts cpu fan ...    (level.sh, 12 fields)
```

The Rust parser should accept all three, keyed on the field count, and say
which one it read.

## Acceptance

- The panel's numbers agree with the engine's own `common_perf_print` lines
  when the run finishes.
- The kill path works: the engine is stopped at the limit and the panel says
  what it reached.
- The CPU clock statistics match `cpu_while_busy.py` on the same `.smp`
  file — including the filter, which is GPU watts ≥ 30 W and excludes the
  idle samples. That filter is what makes the median meaningful, and the
  panel must not drop it.
- The panel states, in one line, which sampler layout it is reading.
