# 09 - The decode ctx plateau: 14.5-15.5 tok/s for ctx 2048-32768, +60% only at 131072

Status: needs-info (mechanism unnamed; sweep complete)
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 61 (ctx-4096 anomaly flag), Event 62 (ctx-2048 MTP baseline)

## Context

Three rows (ctx 2048: 13.9, ctx 4096: 14.0, ctx 131072: 24.0) looked contradictory.
The sweep maps it.

## Result

`data/ctx_decode_35b.csv` (2k prompt, ub 1024, arena 768, n 128):

| ctx | decode tok/s | hits | uploaded MiB |
|---|---|---|---|
| 2048 | 14.46 | 62.59 | 3994.41 (trim regime) |
| 4096 | 15.12 | 65.54 | 9892.90 |
| 8192 | 15.50 | 65.54 | 9892.90 |
| 16384 | 15.13 | 65.54 | 9892.90 |
| 32768 | 14.81 | 65.54 | 9892.90 |
| 65536 | rc 134 (VRAM: KV 360 + arena 768 + compute 1002 > 8 GiB) | | |
| 131072 | 24.47 | 65.54 | 9892.90 |

Plateau mechanism candidates: KV allocation layout threshold between 360 and
720 MiB; graph reuse config; alloc path. Byte channels identical across the
plateau and the outlier — the +60% is NOT byte-side.

## Next

Probe: (a) `-c 131072` vs `-c 131072 --k-off -km 32` KV migration config,
(b) graph reuse off (`-gr 0`) at 4096, (c) watch per-token ms distribution
(first tokens?) for a warmup-shape difference. Cheap probes, decode-only rows.
