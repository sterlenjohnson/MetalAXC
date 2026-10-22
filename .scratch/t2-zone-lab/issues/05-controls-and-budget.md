# 05 — Every basic change in one place, and the cap × depth table

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The shared model behind all three surfaces: the list of knobs, their ranges,
what each one costs, and the depth-budget table. The CLI, the TUI and the
GTK4 view render *this* model, so they cannot drift apart, and the guard
validates against *this* model, so the policy in the UI is the policy in the
daemon.

## The knobs

| knob | range | default | written by the guard through |
|---|---|---|---|
| dGPU power cap | 30–50 W | 40 | LACT's socket |
| CPU floor | 2000–4000 MHz | 3000 | `scaling_max_freq` or the SMC's `smc_cpu_floor` |
| BD PROCHOT clamp | on / off | off | MSR `0x1FC` |
| fan mode | auto / full | full | SMC `fanN_target` |
| fan curve | LOW_C, HIGH_C, JUNCTION_OFFSET, MIN_FRAC, DOWN_STEP | 55/85/10/0/3 | as above |
| battery charge limit | 50–100 % | 80 | SMC `battery_charge_limit` |
| sclk state | the card's states | max | LACT's clock commands |
| mclk state | the card's states | max | LACT's clock commands |
| depth | 2k / 32k / 64k / 128k | 32k | nothing — it is the policy's input |

Each knob carries three things: its range, its current value, and **what it
costs** — the measured consequence at the selected depth. "45 W" is never a
bare number in this tool; it is "45 W — 97–104 °C at 64k, one run died".

## The depth-budget table

A cap × depth grid. Each cell carries:

- the measured prefill tok/s and decode tok/s,
- the junction peak of that run,
- a red "died" marker with the `n_past` it reached, if the run was killed,
- or "not measured" — never a blank that reads as zero.

The source is `engine/linux/data/ubatch_arena_depth.csv`, the record's own
CSV, which the tool **reads** and never writes. A cell with no measurement
says so.

The table is what makes the guard's refusals make sense: the guard refuses
45 W at 64k because the table says a run died there, and the surface that
refused it can show the row.

## The presets

One click for a whole configuration, each carrying its numbers and its flags:

| preset | cap | clamp | fans | depth | why |
|---|---|---|---|---|---|
| interactive | 45 W | clear | full | 2k | the cap does not bind at 2k; 336.6 tok/s prefill |
| long fill 64k | 40 W | clear | full | 64k | 195.9 tok/s prefill, junction 97 °C, completes with margin |
| deep 128k | 35 W | clear | full | 128k | 122.4 tok/s prefill, 17.2 minutes, junction 91 °C |
| safe | 35 W | clear | full | any | the only cap that finishes 128k with room to spare |

The flags to show with each: `-b 1024 -ub 1024 --moe-cache-mib 640` (768 up
to 32k), `-fa 1 -ctk q4_0 -ctv q4_0`, `--n-cpu-moe 26`, `-t 8`.

## Acceptance

- The knob list is one table in one module; the CLI, the TUI and the GUI all
  render it, and the guard validates against it. There is no second list.
- Every knob row shows its range, its value and its cost.
- The table's cells match the CSV row for row.
- A preset applies every knob it names, and only those.
