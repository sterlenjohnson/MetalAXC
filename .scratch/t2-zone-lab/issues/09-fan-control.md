# 09 — The fan as a knob

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The fan control is already in this repo — `engine/linux/fan/t2fan-gpu.sh` —
and already installed. Two things are wrong with it as it stands, and this
ticket fixes both.

## The repo's copy is stale

The installed `/usr/local/bin/t2fan-gpu` is a newer version with two
backends:

```
applesmc  -> APP0001:00 fanN_manual / fanN_output
t2smc     -> hwmon fanN_target (the KAIT2EN driver)
```

and it prefers `t2smc` when the kernel provides it. The repo's copy only
knows the `applesmc` backend — and on this box there are no `fan*_output`
nodes under `APP0001:00` at all, so the repo's version would exit with "no
fan*_output under ..." here. The version that runs is not in the repo.

Landing the newer backend in the repo is part of this ticket: the repo is
supposed to be the record of what actually runs on the machine, and right now
it records a version that cannot run on it.

## The fan should be a knob, not a config file

Today the mode is changed by `sed`-ing `/etc/t2fan-gpu.conf` and waiting for
the daemon's next loop, and the curve is five numbers in a shell file. The
guard should own the fan the way it owns the cap:

- `MODE` (auto / full) and the curve (`LOW_C`, `HIGH_C`, `JUNCTION_OFFSET`,
  `MIN_FRAC`, `DOWN_STEP`) become settings in the guard's state;
- the guard writes `fanN_target` on the `t2smc` backend directly, at the
  tick, with the same curve arithmetic the shell script does;
- on exit it hands the fans back to the SMC (`fanN_target = 0`), which is
  what the script's `restore` does.

The curve arithmetic is small enough to port exactly:
`t = max(cpu_package, gpu_edge, gpu_junction − JUNCTION_OFFSET)`,
`frac = (t − LOW_C) / (HIGH_C − LOW_C)` clamped, rising instantly and
falling at most `DOWN_STEP` per interval.

## The blower question

The T2's two chassis fans (`fan1` 1836–5452 rpm, `fan2` 1700–5049 rpm) are
not the same as the dGPU's own blower. The chassis fans are the SMC's, via
`hwmon1/fanN_target`; the blower is the dGPU's, via `hwmon6/pwm1`, and it is
currently at PWM 53 with 0 rpm — the chassis fans do the cooling.

So there is no node conflict with LACT's fan control. The real question is
whether the blower should be used at all: it is a second fan on the same
heatpipe, and LACT could drive it with a curve instead of leaving it at the
SMC's default. The record's numbers were all taken with the chassis fans at
maximum and the blower idle, so any change here invalidates the comparison
and has to be said out loud before it is tried.

## Acceptance

- The repo's `engine/linux/fan/t2fan-gpu.sh` knows the `t2smc` backend, and
  the installed version and the repo's version agree.
- The fan mode and curve are settings in the guard, changeable live through
  the CLI and the TUI without touching a config file.
- The guard's fan curve produces the same RPM as the shell script for the
  same temperatures (compare them side by side at 60 °C, 75 °C and 90 °C).
- The guard's exit hands the fans back to the SMC, and `fanN_target` reads 0.
- The panel shows both fans' target and measured RPM, and the dGPU blower's
  PWM, so the operator can see which fan is doing what.
