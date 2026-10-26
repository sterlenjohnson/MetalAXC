# 05 - Hot-set sweep at 32k: 2, 4, 8 pinned experts per layer on one decode trace

Status: resolved
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 55 (top-4 alive in direction), Event 28 (subset rule predicts the knee)

## Context

Event 55 priced the full profile negative and the top-4 subset a hair positive with
decode inside the noise floor. The sweep asks the shape question: where is the peak of
the hot-set size P, and where does the Event 28 crowding knee arrive? Slot arithmetic
puts P = 8 at ~44 percent of each layer's ~19-slot share - inside crowding.

## Protocol

Same 32k capture (STRP top-P offline truncations of the 2048-token decode trace:
top2 52 pairs, top4 104, top8 208) and the 32k ladder protocol via
`engine/linux/moe_pin_35b.sh` with replay cooling (62 C, 66 jct settle), two
interleaved reps per arm, window telemetry, arm proof from the profile-load line,
greedy byte-identity check per P.

## Result

`data/moe_pin_top2_32k.csv`, `data/moe_pin_top4_32k.csv` (Event 55's),
`data/moe_pin_top8_32k.csv` - hits deterministic per arm in every batch:

| P | hits (plain 57.06) | uploaded (plain 12328.93 MiB) | decode delta |
|---|---|---|---|
| 1 | 57.83 (+0.77) | 12107.38 (-1.80%) | -1.0% (noise) |
| 2 | 57.71 (+0.65) | 12140.55 (-1.53%) | +0.4% (noise) |
| 4 | 57.47 (+0.41) | 12209.05 (-0.97%) | +2.3% (noise) |
| 8 | 56.82 (-0.24) | 12396.36 (+0.55%) | -0.7% (noise) |

Peak at P = 1 (one hot expert per layer, ~5 percent of the slots), monotone decline
after it; the byte channel follows the hit channel at every P. Greedy byte-identical
at every P. The token gain stays inside the 3% floor at every P - pinning is a knob,
not a win, and the default stays the plain 50/50 SLRU.

## Next

DONE - four-rep P = 1 decode pair (`data/moe_pin_top1_32k_r4.csv`): decode +2.05%
with combined standard error ~1.23% - a real, reproducible gain below the 3% floor.
Pinning closes as a documented opt-in knob (top-1 profile, Event 58); default stays
the plain 50/50 SLRU. Ticket 04 (capture-side truncation) stands as the ship form
if a future byte regime makes the gain cross the floor.
