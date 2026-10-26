# 09 - The decode ctx plateau: 14.5-15.5 tok/s for ctx 2048-32768, +60% only at 131072

Status: needs-info (delta isolated to KV allocation size; fdinfo placement probe queued)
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

## Result (Oct 26 update)

The log-preserved structural pair REPRODUCED the jump: ctx 4096 = 14.65,
ctx 131072 = 24.77 (data/struct_pair.csv, hits/uploaded byte-identical
65.54/9892.90). The log diff isolates the delta: graph nodes (3939/4095),
splits (80/28), reallocation lines, upload bytes, hit rate, prefill (330 vs
332) are all identical. The ONLY structural difference in the two logs is
the KV buffer allocation: Vulkan0 KV 22.50 MiB vs 720.00 MiB. The used KV
window is 2138 cells in both, so read bytes are identical - the effect is
allocation-side, matching the GTT/VRAM placement trap recorded earlier
(RADV placement heuristics flip on allocation size).

## Next

Instrument probe (decisive, cheap): poll the per-fd `vram_size`/`gtt_size`
lines of `/sys/class/drm/card*/device/fdinfo-*` during decode at ctx 4096
and ctx 131072 - it directly reports how radv placed the buffers. If the
131072 run shows a different vram/gtt split for the KV dma-buf, the plateau
is a placement phenomenon and the lever is placement control (allocation
order, RADV env), not bytes. Other queued probes: (a) `-c 131072` vs
`-c 131072 --k-off -km 32` KV migration config, (b) graph reuse off
(`-gr 0`) at 4096, (c) watch per-token ms distribution
(first tokens?) for a warmup-shape difference. Cheap probes, decode-only rows.

## Closed (Event 67)

Placement pair ran (fork binary, arena 768, ncm 26, load-mode none, p2000,
2k protocol): decode 14.43 at ctx 4096 and 24.29 at ctx 131072 - +68.3%,
the fourth single-delta reproduction of the jump (data/struct_pair.csv line
of the same pair, confirmed again on the merged binary's q4_0 control:
14.91 -> 24.89). The decisive fdinfo instrument is NOT MEASURABLE at
runtime: this kernel exposes no fdinfo-* nodes under
/sys/class/drm/card*/device (amdgpu per-fd stats require a boot-time enable
flag; root-only, like power1_cap). /tmp/opencode/placement.<ctx>.fdinfo.txt
are empty. The placement hypothesis stays open; the plateau itself is
reproducible, load-bearing facts: bytes are not it (turbo4's 8.3% smaller
KV did not remove it, and it OOM-launched at 131072), graph reuse is on
for both arms, and the jump survives every binary in the record.
