# t2-zone-lab — a monitor and a limiter for the T2 zone controls

**Feature slug:** `t2-zone-lab`
**Status:** planned (spec only, nothing built yet)
**Owner:** the 5600M record work
**Language:** Rust

## What the research changed

The first draft of this spec proposed building a Rust daemon that owns the
dGPU's power cap over a JSON Unix socket, with a CLI, a TUI and a GTK4 GUI on
top. The research says: **half of that already exists on this box, and it is
good.**

**LACT 0.10.1 is installed and running** (`lactd.service`, since 2026-10-20).
It is a Rust GPU daemon with a GTK4 GUI, a CLI, and a JSON API over
`/run/lactd.sock` (mode `srw-rw---- root wheel`). It has already found our
card:

```
INFO lact_daemon::server::handler: initialized amd controller for GPU
1002:7360-106B:021E-0000:03:00.0 at '/sys/class/drm/card2/device'
(Navi 12 [Radeon Pro 5600M/V520/BC-160])
```

and it reports the cap we set by hand:

```
"power": { "average": 4.0, "cap_current": 40.0, "cap_max": 50.0,
            "cap_min": 20.0, "cap_default": 50.0 }
```

LACT can set that cap, re-applies the settings it owns every five seconds
(`apply_settings_timer: 5`), has profiles with rules, and has a
`hold_profile` / `release_profile` pair — the same shape as
`powerprofilesctl launch`, which runs a command while holding a profile.

So the GPU half of this tool **should not be built**. It exists, it is
maintained, it is in Rust, and it already speaks to the card. Rebuilding it
would be the second implementation of a solved problem, on the one machine
where a second implementation of a solved problem costs a benchmark.

What LACT does not know, and cannot know, is everything about the T2's
**shared zone**: the SMC's one heatpipe and one power budget across the dGPU
and the CPU, the BD PROCHOT assertion that pins the CPU to 800 MHz when the
GPU is hot, the SMC's own CPU floor, the SMC's battery charge limit, and —
the thing that matters most here — **which cap is safe at which prompt
depth**, which is a table of measurements taken on this machine and nothing
else.

So the tool is the T2 zone layer, built on LACT:

```
   t2-zone-ctl ──┐
   t2-zone-tui ──┼──►  t2-zone-guard  ──►  LACT socket  ──►  power1_cap
   t2-zone-lab ──┘     (root, ours)         /run/lactd.sock      fan PWM
                            │
                            ├──► MSR 0x1FC            (BD PROCHOT clamp)
                            ├──► smc_cpu_floor        (the SMC's CPU floor)
                            ├──► battery_charge_limit (the SMC's charge limit)
                            └──► the policy: cap x depth, the junction limiter
```

LACT owns the card; the guard owns the zone and the policy; the three
surfaces are clients of the guard.

## The problem this solves

Six knobs decide whether a benchmark survives, and they multiply:

| knob | values | where it lives |
|---|---|---|
| dGPU power cap | 30 / 35 / 40 / 45 / 50 W | `power1_cap`, set through LACT |
| CPU frequency floor | 2.5 / 3.0 / 3.5 GHz | the SMC's `smc_cpu_floor`, or `scaling_max_freq` |
| CPU ceiling (PL1/PL2) | 35 / 60 W | `intel-rapl` constraints |
| BD PROCHOT clamp | on / off | MSR `0x1FC` bit 0, per CPU |
| fan mode | auto / full | `t2fan-gpu` today, LACT's fan curve tomorrow |
| battery charge limit | 100 / 95 / 90 / 80 % | the SMC's `battery_charge_limit` |

and they are not independent of each other, or of the workload:

- 45 W at a 64k prompt **dies** at 104 °C with the clamp set, and completes at
  102 °C with it clear — the cap and the clamp decide the run together.
- 45 W at a 32k prompt is on the edge in *both* clamp states (one run of two
  was killed at 101 °C).
- 40 W at a 32k prompt is on the edge too: one of two runs died at 101 °C.
- 40 W at a 128k prompt completed, but at a 102 °C junction peak — 11 °C
  hotter than 35 W, with a 1 °C margin against the watchdog.
- 35 W is the only cap that finishes 128k with room to spare.
- The GPU cap only binds past 2k: at 2k the 35 W, 40 W and 45 W runs are the
  same speed, because the run is not power-limited there.
- The battery is at 756 cycles and 79 % of its design capacity
  (6 966 000 µAh against 8 790 000 µAh). Charging it to 100 % every session
  is the wrong default for a cell with this much history.

Today changing any of the thermal knobs means
`sudo bash zone-mode.sh <mode>`, which rewrites a systemd drop-in and
restarts the service. That is fine once and miserable in a loop: the
operator is iterating over a five-dimensional table, and each cell of that
table needs a different combination of cap, floor, clamp and fan mode.

So the tool has two halves:

- a **limiter** that owns the zone's limits, holds them, and can be adjusted
  live without a human typing `sudo`;
- a **monitor** that shows what the machine is doing right now, so the choice
  is made against evidence.

And the limiter does a second job that the record proves is needed: it
**watches the junction and pulls the cap back before the card dies**. Two runs
in the 2026-10-21 ladder were killed by heat at 101 °C and 104 °C, both of
them because the cap was 5 W above what the depth could take.

## The architecture

### `t2-zone-guard` — the limiter (root, one systemd service)

A daemon that owns the T2 zone and is the only privileged process we add.
It:

- **holds** the CPU floor, the clamp and the battery's charge limit, and
  re-applies them on a tick (the SMC pushes back; a limit written once is not
  a limit held — this is why the existing `t2-zone-power` daemon loops at
  0.25 s);
- **sets the dGPU cap through LACT's socket**, not by writing sysfs, so there
  is exactly one writer for `power1_cap` and no sudo;
- **owns the clamp**: keeps MSR `0x1FC` bit 0 in the state the policy says,
  re-checking it every tick, because the EC can put it back and a reboot
  certainly will;
- **limits thermally**: a junction policy that steps the cap down when the
  card gets too hot and restores it when it cools, with hysteresis and a log
  of every step;
- **holds the battery's charge limit** — the one knob that is *not* restored
  on exit, because a charge limit you have to re-apply after every reboot is
  not a charge limit;
- **refuses the lethal combinations**: the cap × depth table from the record
  is policy, and setting a cap that the record says kills the card at the
  selected depth needs an explicit force;
- **serves a Unix socket** (`/run/t2-zone-guard.sock`) with a small JSON
  protocol: `get`, `set`, `policy`, `subscribe`;
- **restores everything on exit**, the way `t2-zone-power` does.

### Three surfaces over the socket

**`t2-zone-ctl` — the CLI.** Scriptable, non-interactive, no prompts. It is
the surface an agent uses and the one the shell keeps using:

```
t2-zone-ctl status                        # human-readable state
t2-zone-ctl status --json                 # the same, machine-readable
t2-zone-ctl get cap                      # one field
t2-zone-ctl set cap 40                   # a live change, no sudo
t2-zone-ctl set cap 45 --depth 64k       # refused: the policy knows this kills
t2-zone-ctl set cap 45 --depth 64k --force
t2-zone-ctl watch                         # a live table, like watch(1)
t2-zone-ctl watch --jsonl --duration 300  # a sample stream, for a script
t2-zone-ctl policy --depth 64k            # what is allowed, and the measurement
t2-zone-ctl limiters                      # the thermal limiter's state and log
t2-zone-ctl charge-limit 80               # the battery's charge limit
t2-zone-ctl battery                       # charge, cycles, health, limit
```

Exit codes carry meaning, because an agent will branch on them: `0` ok,
`2` usage, `3` refused by policy, `4` the guard is not running, `5` the
underlying hardware rejected the value.

**`t2-zone-tui` — the terminal view.** A terminal interface for a human at a
terminal, which is how this machine is usually driven — the agent session
itself is a tty (`XDG_SESSION_TYPE=tty`), and the box is reachable over SSH.
It shows the same panels as the desktop app: the live junction against the
limiter's thresholds, the sparkline, the cap and floor in force, the clamp
state, the battery, the depth-budget table, and the controls.

**`t2-zone-lab` — the GTK4 desktop view.** The same panels in a window.

### Two precedents worth copying

**LACT's "pending config, confirm or revert."** LACT's API takes a setting
change and *reverts it* after five seconds unless the client confirms. The
reason, from its own docs: "needed to avoid saving settings that instantly
crash a system." Our guard should do the same for a cap change: the change
is live immediately, but it is not *committed* until the operator (or a
watchdog, or the run) confirms it. A benchmark that survives five minutes at
the new cap is a cap that was worth setting.

**power-profiles-daemon's "launch under a profile."**
`powerprofilesctl launch make` runs a command while holding a profile. Our
equivalent is `t2-zone-ctl launch --profile deep -- llama-completion ...`:
the benchmark starts inside a known cap, floor, clamp and fan state, and
holds it for the life of the command. That is how the record's own harness
should eventually run, and it is a ticket.

## The socket protocol

A line of JSON in, a line of JSON out, in the same shape LACT uses (so an
agent that already speaks to LACT speaks to this too):

```
$ socat - UNIX-CONNECT:/run/t2-zone-guard.sock
{"command":"get"}
{"command":"set","args":{"cap_w":40,"cpu_floor_mhz":3000,"clamp":"off","fan":"full","depth":"64k"}}
{"command":"subscribe"}                      # then a stream of telemetry lines
{"command":"policy","args":{"depth":"64k"}}  # what is allowed, and why
```

Every argument is an integer in a known range or one of a closed set of
strings; an unknown key is an error, not a field to ignore. Nothing from a
client is ever passed to a shell, ever.

## The thermal limiter

The policy is a small table, because the measurements are a small table:

| junction | action |
|---|---|
| below 98 °C | hold the configured cap |
| 98 °C and above | step the cap down one notch: 45 → 40 → 35 → 30 W |
| below 94 °C for 30 s | step it back up one notch |

98 °C is chosen from the ladder, not from a rule of thumb: the two runs that
died died at 101 °C and 104 °C, and the runs that survived peaked at 97 °C
(40 W, 64k), 102 °C (45 W, 64k, clamp clear) and 102 °C (40 W, 128k). The
junction alone does not predict death — a survivor reached 102 — so the
threshold sits below the lowest death, and the cap itself is the second half
of the safety.

Hysteresis on both edges, because a card sitting at 98 °C must not
oscillate the cap every tick. Every step is logged with the junction that
caused it, and every surface shows the current notch and the reason.

What the limiter buys, from the record: the 32k run at 45 W that was killed at
101 °C and the 64k run at 45 W that was killed at 104 °C were both one notch
too hot. A limiter that steps 45 → 40 W at 98 °C would have moved both of
them onto the cap that survives. That is a claim to be measured, not
asserted — the ticket for it includes re-running the two killed workloads
with the limiter on.

## The battery

The T2's SMC owns the battery, and it exposes the knob macOS uses for
Battery Health Management: `battery_charge_limit` on the `t2smc` hwmon
device, currently `100`. The kernel also exposes a second path,
`/sys/class/power_supply/BAT0/charge_control_end_threshold` (also 100); the
SMC's is the machine's own and the one to own.

The case for capping it: 756 cycles, 6 966 000 µAh against a design
8 790 000 µAh — 79 % health. Holding the charge at 80 % keeps the cell off
the top of its curve for most of the day, and the box is on AC for every
benchmark anyway.

Two properties make this different from the other knobs:

- it is **sticky**. The guard persists it and re-applies it at start; it is
  deliberately *not* restored to 100 on exit. Every other limit is a
  session-scoped experiment; this one is a property of the machine.
- it is **visible**. Every surface shows the limit, the current charge, the
  cycle count and the health, because a charge limit nobody can see is a
  charge limit that gets blamed for a flat battery.

Note that the wider T2 world already has GUI for this: KaiT2en's Fedora
packages ship `t2-smc-control`, a GUI for the charge limit and the SMC
sensors. It is not installed on this box, and it cannot do the other five
knobs — but if the plan ever narrows to "just the battery", that is the
answer, not a new program.

## Layout — a Rust workspace

```
engine/linux/t2-zone-lab/
  Cargo.toml                 the workspace
  crates/
    t2-core/                 the shared model: the protocol types, the socket
                             clients (ours and LACT's), the state, the budget
                             table, the presets, the sensor readers
    t2-guard/                the root daemon      (bin t2-zone-guard)
    t2-ctl/                  the CLI              (bin t2-zone-ctl)
    t2-tui/                  the terminal view    (bin t2-zone-tui)
    t2-lab/                  the GTK4 view        (bin t2-zone-lab)
  packaging/
    t2-zone-guard.service
    t2-zone-lab.desktop
    install.sh               installs the binaries, the unit, the desktop entry
    uninstall.sh             removes exactly what install.sh put down
  README.md
```

### Dependencies, and why each is there

| crate | used by | why |
|---|---|---|
| `clap` (derive) | ctl | the CLI surface, with subcommands and `--json` |
| `serde`, `serde_json` | all | the socket protocol, both directions |
| `ratatui`, `crossterm` | tui | the terminal view — ratatui is the ecosystem leader (22.9k stars, v0.30, used by the Codex CLI, yazi, gitui) and draws with a per-frame diff, which suits a live sparkline |
| `gtk4` (gtk4-rs) | lab | the desktop view — 0.11.5 is current and mature enough, but it needs `gtk4-devel` at build time |
| `libc` | guard | the MSR file descriptor, `SIGTERM`, `chown` for the socket |
| `anyhow`, `thiserror` | all | errors that say which limit refused and why |

No async runtime: the daemon is a tick loop plus a thread per connection, and
the surfaces are a socket reader plus a redraw. Threads and blocking sockets
keep the dependency list short and the failure modes obvious.

### Building

`cargo build --release` produces all four binaries. The GTK4 view needs
`gtk4-devel` (not installed on this box today; it is in the Fedora repos) and
is behind a cargo feature, so the guard, the CLI and the TUI build and install
without it:

```
cargo build --release --workspace                    # needs gtk4-devel
cargo build --release -p t2-guard -p t2-ctl -p t2-tui # does not
```

The crates.io registry is reachable from this box (verified by fetching
`libc`, `serde` and `serde_json`), so there is no vendoring step. The first
build fetches; after that the tree builds offline. Rust 1.98.1 and cargo are
installed.

## The fan, which is already ours

The fan controller is **in this repo**: `engine/linux/fan/t2fan-gpu.sh`, with
`install.sh` and the unit. It replaced `t2fanrd`, which read the wrong GPU
(card0 is a USB display device; the Radeon Pro 5600M is card2) and left the
card soaking at 95–98 °C. It drives both fans from
`max(CPU package, GPU edge, GPU junction − JUNCTION_OFFSET)` on a linear
curve, with a `MODE=full` setting for benchmarks — which is the state every
measurement in the record was taken in.

Two things about it matter for this plan.

**The repo's copy is stale.** The installed `/usr/local/bin/t2fan-gpu` is a
newer version with two backends — `applesmc` (`APP0001:00/fanN_manual` +
`fanN_output`) and `t2smc` (`hwmon fanN_target`) — and it prefers `t2smc`
when the kernel provides it, which is the case on this box:

```
t2fan-gpu: backend=t2smc fans 1 2 at /sys/class/hwmon/hwmon1,
           cpu=/sys/class/hwmon/hwmon5 gpu=/sys/class/drm/card2/device/hwmon/hwmon6
t2fan-gpu: mode=full t=66C (cpu 66 gpu 64 jct 67) fan1=5452 fan2=5049
```

The repo's copy only knows the `applesmc` backend, and on this box there are
no `fan*_output` nodes under `APP0001:00` at all. So the script in the repo
would not run here as written, and the version that does run is not in the
repo. That gap is closed by this work (the newer backend lands in the repo),
because the repo is supposed to be the record of what actually runs.

**The fan is a knob, not a config file.** Today the mode is changed by
`sed`-ing `/etc/t2fan-gpu.conf` and waiting for the daemon's next loop, and
the curve is four numbers in a shell file. The guard should own the fan the
way it owns the cap: mode and curve as first-class settings, applied live
by writing `fanN_target` on the `t2smc` backend, restored to the SMC's
control (`fanN_target = 0`) on exit.

**There is no conflict with LACT's fan control.** The first draft of this
spec said there was; that was wrong, and the difference matters.
`t2fan-gpu` drives the T2's two chassis fans through the SMC's
`fanN_target` (1836–5452 and 1700–5049 rpm). LACT's fan control drives the
*dGPU's own blower* through `hwmon6/pwm1` (currently PWM 53, and the blower
is at 0 rpm — the T2's fans are doing the cooling). Two different fans on the
same heatpipe, so the question is not "who owns the node" but "should the
blower be used at all", and the record's numbers were all taken with the
chassis fans at maximum and the blower idle.

## Overclocking, and the honest version of it

Overclocking is the biggest lever on the heat/performance balance — if it
exists. On this card it does not, and the record already says why:

```
$ cat /sys/class/drm/card2/device/pp_od_clk_voltage
OD_RANGE:
$ ls /sys/class/drm/card2/device/pp_od_clk_voltage/
0  1  2          # every level directory is empty
```

An empty OD table means no sclk offset, no mclk offset and no voltage
offset: there is nothing to set. `power_dpm_force_performance_level` takes
only `auto` on this card, so the manual performance levels are out too. The
only clock control that exists is **state selection**:

```
sclk: S: 0Mhz * 1: 300Mhz  2: 1145Mhz          # three states, no offsets
mclk: 0: 316Mhz * 1: 337Mhz * 2: 680Mhz  3: 770Mhz
```

LACT already exposes that as `get_power_states`, `set_enabled_power_states`,
`set_clocks_value` and `batch_set_clocks_value`, and it holds whatever it is
asked to hold with the same five-second re-apply.

So the panel is written to the card it finds, not to a wish:

- **the OD table is populated** (a different card, or a future kernel):
  the real controls appear — the sclk/mclk offset and the voltage offset,
  applied through LACT's overdrive commands and held against the driver's
  resets. An undervolt is the most valuable thing a user with a populated
  table could do here, because it buys headroom *without* the power cap.
- **the OD table is empty** (this card): the panel says so in as many words,
  shows the two sclk states and the four mclk states that can be selected,
  and offers that selection as the poor man's clock control. It does **not**
  show a clock-offset slider that silently does nothing, and it does not
  pretend that `power_dpm_force_performance_level` is available.

The "hold" part matters as much as the setting: an overclock that the driver
resets is not an overclock. The guard's job is to re-assert whatever the
operator chose, at the tick, and to restore the stock values on exit — the
same contract as the cap and the clamp.

One measurement the panel should show, because it is the reason this matters
here: the card's own OD_RANGE is empty, but the *power cap* works, and the
cap is what actually sets the ceiling on this machine. An overclock without a
cap is a different machine; a cap without an overclock is this one.

## What it replaces, and what it must not fight

- **`~/strata-work/zone-mode.sh`** — the mode switcher that rewrites the
  drop-in. The guard takes over the *values*; the shell script stays for the
  shell.
- **`/usr/local/sbin/t2-zone-power`** — the SMC-following daemon. It is
  currently the one holding the 40 W cap, at a 0.25 s tick. Once the cap
  moves to LACT, its dGPU duty should be switched off (`--no-dgpu`), or the
  two will fight over `power1_cap`. **Which of them writes the cap is the
  first thing the ticket has to settle**, and it is settled by a measurement,
  not an opinion: LACT re-applies its settings every 5 s, t2-zone-power every
  0.25 s, and the SMC resets the cap in between. The question is whether 5 s
  is enough to hold it through a benchmark.
- **`t2fan-gpu`** — the T2's fan daemon, currently in `MODE=full` (both fans
  at max, 5452/5049 rpm) for the benchmarks. The guard takes over its mode
  and curve; the script stays for the shell. See the fan section above: it
  drives the chassis fans via the SMC, not the dGPU's blower, so it does not
  fight LACT's fan control.
- **`engine/linux/prochot.py`** — the clamp tool. The guard owns the clamp in
  steady state; the script stays for the shell and for the record's own
  provenance.

## Constraints the design has to respect

- **The GUI must not perturb what it measures.** The desktop compositor
  already takes 1.0–1.4 GB of the dGPU's VRAM on this machine, so every extra
  window is a tax on a card with 8 GB. The TUI is the better surface for
  measurement work for exactly this reason.
- **The measurement rules are not optional.** AC power, lid open, one process,
  cool to 65 °C edge / 68 °C junction before each run, three reps, and a
  difference under 20 % is unresolved. If the tool ever starts benchmarks, it
  shows these as preconditions it enforces, not as advice.
- **The record stays the record.** The surfaces read the record's CSV; they do
  not write to it. New measurements land in the guard's own log and are
  handed back to the record by hand, the way every other number in
  `ORDER_OF_EVENTS.md` got there.
- **This machine only.** RADV/Vulkan on the Radeon Pro 5600M. Nothing here is
  CUDA/NVIDIA and nothing here is meant to be portable.

## Measured content the tool ships with

From the 2026-10-21 ladder (clamp cleared unless stated), `-ub 1024` and
arena 640, 128k context:

| depth | 35 W | 40 W | 45 W |
|---|---|---|---|
| 2k | 336.3 pp / 23.5 tg, jct 80 °C | 313.3 pp / 23.7 tg, jct 84 °C | 336.6 pp / 23.5 tg, jct 80 °C |
| 32k | 220.2 / 20.8, jct 85 °C | 251.9 / 20.4, jct 82 °C | 259.0 / 21.5, jct 101 °C |
| 64k | 170.8 / 18.3, jct 92 °C | 195.9 / 18.7, jct 97 °C | 210.6 / 19.2, jct 102 °C |
| 128k | 122.4 / 17.3, jct 91 °C | 135.9 / 18.2, jct 102 °C | not measured — 45 W would not survive |

The 2k row is the control: the cap does not bind there, and the 40 W row's
313.3 against 336.6 is run-to-run spread on a six-second prefill, not a
result.

The 45 W cell at 64k with the clamp **set** is the run that was killed at
104 °C after 51 200 of 63 094 tokens.

## Tickets

Built in this order — the daemon, then the surface an agent can use, then the
surface a human uses at a terminal, then the desktop.

| # | ticket |
|---|---|
| 01 | `01-guard-daemon.md` — the root daemon: state, the tick loop, the socket, restore on exit |
| 02 | `02-cap-writer-decision.md` — who owns `power1_cap`: LACT, the guard, or t2-zone-power, settled by measurement |
| 03 | `03-cli-client.md` — `t2-zone-ctl`: the scriptable and agent surface |
| 04 | `04-tui.md` — the terminal view: telemetry, the controls, the budget table |
| 05 | `05-controls-and-budget.md` — every basic change in one place, and the cap × depth table |
| 06 | `06-thermal-limiter.md` — the junction policy, and the re-runs that prove it |
| 07 | `07-clamp-ownership.md` — the guard owns MSR 0x1FC: the policy, the EC re-assertion, the reboot case |
| 08 | `08-battery-charge-limit.md` — the SMC's charge limit: the knob, the stickiness, the battery panel |
| 09 | `09-fan-control.md` — the fan as a knob: mode, curve, and the SMC's `fanN_target` |
| 10 | `10-run-watcher.md` — watch a run; replace the three shell watchers |
| 11 | `11-gui.md` — the GTK4 desktop view over the same model layer |
| 12 | `12-presets-and-packaging.md` — the workload presets, `launch`, install, the record |
| 13 | `13-setup-script.md` — the setup script: expose what the base T2 did not, install, and the safe defaults |

## One place

Every basic change the machine offers is in one place, in all three
surfaces, in the same order and with the same wording:

```
  dGPU power cap        40 W      <- LACT, no sudo
  CPU floor          3000 MHz     <- the SMC's own knob
  CPU ceiling PL1/PL2  35 / 60 W  <- read-only here, changed by hand
  BD PROCHOT clamp       off      <- MSR 0x1FC, per CPU
  fans                 full      <- mode + curve, SMC fanN_target
  battery limit          80 %    <- the SMC's charge limit
  clocks              1145 / 770  <- sclk / mclk states; no OD table here
  preset               deep      <- one click for a whole configuration
```

Nothing is in two places, nothing is hidden behind a config file, and every
row says what it does *and* what it costs: the depth-budget table is beside
the controls, so "45 W" is never a bare number.

## Open questions

- **Who owns `power1_cap`, and can LACT hold it?** LACT re-applies every 5 s,
  t2-zone-power every 0.25 s, and the SMC resets the cap in between. If 5 s
  is not enough, the guard must write the cap itself and LACT must be told
  not to manage it. This is ticket 02 and it is a measurement.
- **Does the limiter change the cap, or the depth?** If the operator sets
  "64k", the cap is a consequence of the depth; the limiter then only has to
  hold that consequence. Cleaner, but it takes the operator's freedom away.
- **Should the guard run benchmarks at all?** A limiter that watches a run it
  started can enforce the cool gate and the kill itself, which would make the
  shell harness redundant. That is a bigger claim than this spec makes.
- **What charge limit by default?** 80 % is the usual answer for a worn cell,
  but the box is on AC for every benchmark and a lower limit means a smaller
  buffer when the cable comes out.
- **Should the fan be t2fan-gpu or LACT's curve?** LACT's fan control is the
  better mechanism (a curve, not a fixed maximum) but it writes the node
  t2fan-gpu owns. One of them has to go, and that is a decision about the
  measurement discipline: the record's runs were all taken with both fans at
  maximum.
