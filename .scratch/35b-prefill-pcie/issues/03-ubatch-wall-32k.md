# 03 - Prefill ubatch at 32k: is there room above ub 1024?

Status: resolved (no - the wall answers)
Type: measurement
Feature: 35b-prefill-pcie
Depends on: Event 14/16 (128k ubatch grid), ticket 01 (prefill is PCIe-bound: 5900.9 kiB/token at ub 1024)

## Context

Ticket 01 priced prefill as DMA-bound at 86 percent of the pinned ceiling; the upload
union per batch grows sublinearly with ubatch, so a bigger -ub should cut bytes/token
and lift prefill (Events 14/16 measured prefill close to linear in ub at 128k, with the
VRAM wall). The 32k point with the shipped ladder config (ctx 128k reserve, KV q4_0,
arena 640, ncm 26) was unmapped. The question carried the qualifier: "unless there is
not space left."

## Protocol

`engine/linux/ub_prefill_35b.sh`: 32k protocol, -b = -ub (Law 2), arms 1024/2048/
3072/8192 then fine probes 1280/1536, two interleaved reps per arm, replay cooling,
rc 134 = ggml VRAM abort, 137 = host OOM.

## Result

`data/ub_prefill_32k.csv`, `data/ub_prefill_32k_fine.csv` - all failures
deterministic across reps:

| ub | rc | Vulkan0 compute buffer | outcome |
|---|---|---|---|
| 1024 | 0 | 1002.01 MiB | prefill 248.04/248.00 (reproduces the ladder) |
| 1280 | 134 | 1812.51 MiB | Not enough memory for command submission |
| 1536 | 134 | 2227.01 MiB | start-fail |
| 2048 | 134 | 2896.02 MiB | start-fail |
| 3072 | 134 | 4234.02 MiB | start-fail |
| 8192 | 137 | 3456.06 + 10064.68 host | SIGKILL (host RAM: 10 GiB compute buffer over the host-resident experts) |

**No space left.** The radv command-submission pool is the wall, between 1002 and
1812 MiB at 32k with the 640 arena; ub 1024 is the ceiling, prefill stays 248. The
bytes/token attack moves to overlap (DBUF at depth, Event 41's +13 percent), not batch
shape.
