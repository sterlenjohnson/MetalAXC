# 06 - Arena ladder at 32k: 640 / 768 / 1024 on the plain SLRU, priced on tokens

Status: resolved (768 wins, 1024 dead at 32k)
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 14 (128k grid hits side), Event 28 (hits curve 640→1024→1152), Events 54/55 (byte-bound regime)

## Context

The byte-bound decode converts hit rate into upload bytes, and the arena knob was
proved only on hits (Event 14: 59.5→62.6% at 128k; Event 28: to 68.6% at 1024). The
token channel at 32k was unpriced.

## Protocol

`engine/linux/ab_arena_35b.sh`: 32k ladder protocol, arms = `--moe-cache-mib`
{640, 768, 1024}, 2 interleaved reps, window telemetry, arm proof from the cache
init line `budget = N.0 MiB` (inverse check), replay cooling.

## Result

`data/arena_ladder_32k.csv`:

| arena | hits | uploaded (MiB) | decode tok/s |
|---|---|---|---|
| 640 | 57.06 | 12328.93 | 20.41 / 20.50 |
| 768 | 60.42 (+3.36) | 11363.51 (−7.83%) | 21.55 / 21.46 |
| 1024 | rc 1 | — | — |

768 = **decode +5.1%**, deterministic hits/bytes — the first token-level win of the
byte-regime family. 1024 overruns VRAM at ctx 131072 (fit warning + DeviceLost).
Baseline arm reproduces the ladder exactly.

## Next

DONE at 2k (`data/arena_ladder_2k_c131k.csv`): 768 wins there too - hits 65.54
(+3.06), uploaded 9892.90 (−8.15%), decode 23.99 vs 23.05 = **+4.1%**, deterministic.
Adoption: ladder runs `--moe-cache-mib 768` at 2k and 32k (zero code).

- 1024 is dead on the current tree (budget allocates, model offload DeviceLost,
  both ctx variants) - Event 28's 1024 row no longer starts.
- The ctx-4096 variant reproduces the deterministic channels exactly (identical
  hits/uploaded) but its decode level collapses −41% - flagged anomaly, mechanism
  unnamed.
- Open: 128k control (needs the 30-35 W out-of-band cap write), greedy-text
  identity at 768.
