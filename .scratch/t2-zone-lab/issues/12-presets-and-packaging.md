# 12 — Presets, `launch`, packaging, and the record

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## The presets

One click per workload, each setting every knob it names, carrying its
numbers and its flags (the table is in ticket 05; this ticket is the
plumbing):

- interactive — 45 W, clamp clear, fans full, 2k
- long fill 64k — 40 W, clamp clear, fans full, 64k
- deep 128k — 35 W, clamp clear, fans full, 128k
- safe — 35 W, clamp clear, fans full, any depth

## `launch`

`powerprofilesctl launch make` runs a command while holding a profile. Ours
is the same with the zone in it: the command starts inside a known cap, CPU
floor, clamp state, fan mode and charge limit, and the state is held for the
life of the command and restored afterwards — including when the command is
killed.

This is how the record's harness should eventually run, so that the
configuration under test is the configuration that was measured. It is also
the natural home of the **cool gate**: the guard can hold the run until the
card is at 65 °C edge and 68 °C junction, which is the rule every
measurement in the record obeys.

## Packaging

- `engine/linux/t2-zone-lab/` holds the workspace; `packaging/install.sh`
  puts the binaries in `/usr/local/bin` (`t2-zone-guard` in
  `/usr/local/sbin`), the unit in `/etc/systemd/system/`, the desktop entry
  in `~/.local/share/applications/`, and enables the service.
- `packaging/uninstall.sh` removes exactly what `install.sh` put down. It
  must not touch the zonepower daemon's drop-in beyond what the guard wrote,
  and it must not disable `lactd`.
- The box must stay fully usable from the shell without the tool — that is
  the current state of the world and must stay true.

## The record

- `engine/linux/ORDER_OF_EVENTS.md` / `.html` are generated; the tool never
  writes them. If the tool exports a measurement, it exports a row in the
  shape of `engine/linux/data/ubatch_arena_depth.csv`, and a human adds it
  to the record the way every other number got there.
- The tool's README points at `engine/linux/ORDER_OF_EVENTS.md` for the
  measurements it displays, and says which record date it is showing.
- The stale `engine/linux/fan/t2fan-gpu.sh` is brought up to the installed
  version's `t2smc` backend (ticket 09), because the repo is the record of
  what runs.

## Acceptance

- Each preset reaches its documented state and the panel shows the matching
  numbers.
- `launch` restores the previous state after the command, including when the
  command is killed with SIGTERM.
- Install → uninstall → install leaves no stray files, no broken daemon
  drop-in, and `lactd` still running.
- The GUI reads the record's CSV rather than a copy of it.
