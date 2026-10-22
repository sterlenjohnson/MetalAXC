# 04 — `t2-zone-tui`: the terminal view

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The terminal interface. It is the surface this machine is actually used from:
the agent session is a tty (`XDG_SESSION_TYPE=tty`), the box is reachable
over SSH, and — the reason that matters most — **the desktop compositor takes
1.0–1.4 GB of the dGPU's VRAM**, so every window opened during a benchmark
is a tax on a card with 8 GB. The TUI costs nothing.

It is also the surface that proves the model layer before the GTK4 view is
built on top of it.

## The panels

One home screen, "one place", with every basic change:

```
  dGPU power cap        40 W      <- LACT, no sudo
  CPU floor          3000 MHz     <- the SMC's own knob
  BD PROCHOT clamp       off      <- MSR 0x1FC, per CPU
  fans                 full      <- mode + curve, SMC fanN_target
  battery limit          80 %    <- the SMC's charge limit
  clocks              1145 / 770  <- sclk / mclk states; no OD table here
  preset               deep
```

Above it, the live state: junction as a large number against the limiter's
thresholds, a five-minute sparkline, watts, sclk/mclk, VRAM, GPU busy, CPU
clocks, fan RPMs, the battery, and the limiter's current notch with the
junction that caused it.

Beside it, the depth-budget table: cap × depth, with the measured prefill and
decode rates, the junction peak, and a red "died" marker with the `n_past` it
reached.

## Keys

- `↑ ↓` — move between rows; `← →` or `+ -` — change the value
- `enter` — apply (and start the five-second confirmation window)
- `y` — confirm a pending change
- `tab` — switch between the controls, the table and the log
- `d` — the depth selector, which changes what the policy allows
- `p` — the preset picker
- `w` — the run watcher (ticket 10)
- `?` — the key map and the state of every limit in words
- `q` — quit (the guard restores what it changed; the TUI changes nothing)

## The library

`ratatui` with `crossterm`. ratatui is the ecosystem leader — 22.9k stars,
v0.30.2, actively maintained, and used by the Codex CLI, yazi, gitui and
atuin — and its immediate mode is a good fit here: the render function is a
pure function of the state, so the sparkline and the table are just views of
the last telemetry frame. It also has a `TestBackend`, so the layout can be
snapshot-tested without a terminal.

No async runtime: the socket reader is a thread, the redraw is a timer.

## Acceptance

- It runs over SSH and in this tty session, with no font or colour support
  assumed beyond what the terminal provides.
- The junction number and the sparkline agree with `hw temp2_input` read by
  hand at the same moment.
- The home screen lists every knob the guard owns, and each row's value
  matches `t2-zone-ctl status --json`.
- Changing a value in the TUI and changing it with the CLI are
  indistinguishable from the state afterwards.
- A snapshot test covers the home screen at 80×24 and at 200×50.
