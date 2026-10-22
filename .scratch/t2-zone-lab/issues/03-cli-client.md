# 03 — `t2-zone-ctl`: the scriptable and the agent surface

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The CLI. It is the surface an agent uses, the surface a script uses, and the
one the shell keeps using when there is no terminal window. Everything it can
do is also possible over the socket, so the CLI is a thin, well-behaved
client of the guard — not a second implementation of the rules.

## The commands

```
t2-zone-ctl status                        # human-readable state
t2-zone-ctl status --json                 # the same, machine-readable
t2-zone-ctl get cap                      # one field
t2-zone-ctl set cap 40                   # a live change, no sudo
t2-zone-ctl set cap 45 --depth 64k       # refused: the policy knows this kills
t2-zone-ctl set cap 45 --depth 64k --force
t2-zone-ctl set clamp off
t2-zone-ctl set cpu-floor 3000
t2-zone-ctl set charge-limit 80
t2-zone-ctl watch                         # a live table, like watch(1)
t2-zone-ctl watch --jsonl --duration 300  # a sample stream, for a script
t2-zone-ctl policy --depth 64k            # what is allowed, and the measurement
t2-zone-ctl limiters                      # the thermal limiter's state and log
t2-zone-ctl battery                       # charge, cycles, health, limit
t2-zone-ctl launch --profile deep -- <cmd> <args>
```

## The agent-facing rules

- **no prompts, ever.** No confirmation, no TTY check, no "are you sure". The
  `--force` flag is how a human says "yes", and it is the only way.
- **exit codes carry meaning**, because an agent will branch on them:
  - `0` ok
  - `2` usage error
  - `3` refused by policy
  - `4` the guard is not running
  - `5` the hardware rejected the value (the kernel or the SMC said no)
  - `6` the change is pending and has not been confirmed
- **`--json` on every command**, and `--jsonl` for the streaming ones, so
  nothing has to be parsed out of a human-readable table.
- **`--timeout`** on the commands that wait, so an agent cannot hang.
- the output is stable: same fields, same names, same order, in both the
  human and the JSON form.

## `launch`

`powerprofilesctl launch make` runs a command while holding a profile. Ours
is the same idea with the zone in it: the command starts inside a known cap,
CPU floor, clamp state and fan mode, and the state is held for the life of
the command. This is how the record's harness should eventually run, so
that the configuration under test is the configuration that was measured.

The launch holds the profile and restores the previous state afterwards,
even if the command was killed.

## Acceptance

- Every command works with no TTY and with stdout piped.
- `set cap 45 --depth 64k` exits 3 and prints the measurement that says it
  is lethal; `--force` makes it exit 0.
- `watch --jsonl` emits one object per sample with a timestamp, and stops
  cleanly on `--duration` or on SIGINT.
- `launch` restores the previous state after the command, including when the
  command is killed with SIGTERM.
- The CLI's JSON schema is documented in the crate's doc comment, so the
  TUI and the GUI can share the same client types.
