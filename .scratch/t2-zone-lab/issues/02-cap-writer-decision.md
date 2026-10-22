# 02 — Who owns `power1_cap`: LACT, the guard, or t2-zone-power?

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## The question

Three things can write the dGPU's power cap on this box, and two of them
writing it at once is a fight:

1. **LACT** (`lactd.service`, running, `apply_settings_timer: 5`) — Rust,
   has the card, exposes `set_power_cap` and `set_gpu_config` over
   `/run/lactd.sock` (mode `srw-rw---- root wheel`), and re-applies what it
   manages every five seconds.
2. **`/usr/local/sbin/t2-zone-power`** — the SMC-following daemon, currently
   running in `ceil40` mode with `--dgpu-cap-w 40 --cpu-floor-mhz 3000`. It
   re-applies the cap every 0.25 s, and it is the thing currently holding
   the 40 W cap.
3. **the guard** — the daemon this project is building.

Two writers means a cap that drifts, and a drift that shows up as a run that
was supposed to be at 40 W and was not. This ticket has to settle it, by
measurement, before any other ticket is built.

## The measurement

The SMC resets the cap behind the driver's back, so the question is not "who
can write it" but "who can hold it".

**Measured on 2026-10-21, and it is worse than two writers:** LACT's config
API writes the *whole* GPU config and reverts an unconfirmed change after
five seconds, and the revert restores **LACT's last confirmed value** - not
whatever the kernel currently has. The `t2-zone-power` daemon writes
`power1_cap` directly, so LACT never learns about it:

```
cap 40 W (set by the daemon)  ->  a rejected LACT fan-control call  ->  the
revert puts the cap back to 50 W, LACT's last confirmed value
```

That is how the cap silently drifted from 40 W to 50 W during the 2026-10-21
session, and it is the clearest possible statement of the problem: with two
writers, the *reverting* writer wins, and the run that was supposed to be at
40 W was not.

The experiment:

1. stop the dGPU duty of `t2-zone-power` (`--no-dgpu`), so LACT is the only
   writer;
2. set the cap to 40 W through LACT's API:
   `{"command":"set_power_cap","args":{"id":"1002:7360-106B:021E-0000:03:00.0","cap":40}}`
   — and **confirm** it (`{"command":"confirm_pending_config","args":{"command":"confirm"}}`),
   or it reverts;
3. sample `/sys/class/drm/card2/device/hwmon/hwmon6/power1_cap` at 1 Hz for
   ten minutes, and record every sample that is not 40 W;
4. repeat with the guard writing the cap at the tick rate instead, and
   compare the two distributions of "time at the wrong cap".

The answer is the one with fewer and shorter excursions. The card dies at
104 °C and the 45 W rows die at 101–104 °C, so a cap that is wrong for even
a few seconds during a prefill is a cap that can kill a run.

There is a third possibility worth measuring: the guard writes the cap every
0.25 s *and* tells LACT to manage it too. Two writers agreeing is fine as
long as they agree, but that is a fragile invariant and it should not be the
answer.

## The decision, and what follows from it

**If LACT holds it** (5 s is enough): the guard never writes `power1_cap`.
It asks LACT for the cap and verifies it. LACT keeps the card; the guard
keeps the zone. `t2-zone-power` loses its `--dgpu` duty and keeps the iGPU
and memory steps.

**If LACT cannot hold it**: the guard writes the cap at the tick rate, and
LACT is configured not to manage the power cap (a `set_gpu_config` with the
power cap unset, or a config that leaves `current_profile: null`). LACT
becomes the monitor and the fan-curve provider.

## Also in this ticket

**The fan node.** `t2fan-gpu` and LACT's fan control both write
`/sys/class/drm/card2/device/hwmon/hwmon6/pwm1` (currently 53). LACT's fan
control is off today (`"control_enabled": false`); t2fan-gpu is in
`MODE=full` for the benchmarks. Only one may own it. LACT's curve is the
better mechanism, but the record's measurements were all taken with both
fans at maximum, so switching fan policy invalidates the comparison — that
has to be said out loud before it is done.

## Acceptance

- A written answer in the ticket's comments with the two distributions, the
  chosen owner, and the configuration that implements it.
- The chosen owner is the only one writing the cap, verified by watching
  `power1_cap` while changing it three times through the guard.
- A run at 40 W with the chosen owner in place reports the same prefill rate
  as the 40 W row in the record (251.9 tok/s at 32k, within the ±20 %
  resolution floor) — that is the check that the cap really was held.
