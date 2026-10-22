# 03 — The thermal limiter: the junction policy

Status: ready-for-agent

Part of `t2-zone-lab` (see `../spec.md`).

## What

The limiter does a second job beyond holding a fixed cap: it watches the
junction and pulls the cap back before the card dies.

This is not speculative. The 2026-10-21 ladder produced two runs that were
killed by heat — a 32k run at 45 W killed at 101 °C, and a 64k run at 45 W
killed at 104 °C after 51 200 of 63 094 tokens — and both were one notch
above the cap that the same depth survives.

## The policy

| junction | action |
|---|---|
| below 96 °C | hold the configured cap |
| 96 °C and above | step the cap down one notch: 45 → 40 → 35 → 30 W |
| below 92 °C, sustained 30 s | step the cap back up one notch |

Hysteresis on both edges, because a card sitting at 96 °C must not
oscillate the cap every tick. The notch floor is 30 W; the notch ceiling is
the configured cap. The limiter never raises the cap above what the operator
configured — it only ever lowers it, and it restores towards the configured
value.

Every step is logged with the junction that caused it, the notch, and the
time, to the guard's own CSV log and to the socket's event stream.

## The thresholds are measurements, not guesses

96 °C is chosen from the ladder: the 40 W 64k run peaked at 97 °C and
survived; the 45 W 64k run peaked at 102 °C and survived; the 40 W 32k run
peaked at 82 °C; the 35 W 128k run peaked at 91 °C. A limiter that steps at
96 °C catches the 45 W runs before they reach 100 °C and moves them onto the
40 W cap, which is the cap that completes 64k.

The thresholds are therefore a policy file with the measurements next to
them, and changing them is a change to the record, not a config tweak.

## The proof

The ticket is not done when the code runs. It is done when the two workloads
that died are re-run with the limiter on, and both survive:

1. the 32k prompt at 45 W — killed at 101 °C without the limiter;
2. the 64k prompt at 45 W with the clamp set — killed at 104 °C without the
   limiter.

With the limiter on, both should step down to 40 W and finish, and the log
should show the step and the junction that caused it. The before-and-after
goes into the record as a new event.

## Acceptance

- The limiter steps down at the threshold and does not oscillate (a run of at
  least ten minutes with the card held near the threshold shows no chatter in
  the log).
- It restores the cap when the card cools, and only after the hysteresis.
- It never raises the cap above the operator's configured value.
- Both killed workloads complete with the limiter on, and the record says so.

## Notes

The limiter and the run watcher (ticket 06) are the same mechanism seen from
two sides: one watches the junction to hold a limit, the other watches it to
tell the operator what a run is doing. They should share the sampler.
