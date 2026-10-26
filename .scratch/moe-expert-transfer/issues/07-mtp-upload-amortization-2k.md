# 07 - MTP upload-amortization in the cache regime: the 2k price

Status: resolved (promoted at 2k: +31.4% decode)
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 30 (MTP +14.2% pre-cache), Event 54 (byte-bound regime), Events 60/61 (arena 768 adopted)

## Context

The decode wall is the per-layer upload sync, paid per decode plan. MTP accepted
passes generate mean_len 2.85 tokens per plan — the amortization the byte-bound
regime pays for. Event 30 measured the MTP win before the MoE cache existed; this
prices it inside the cache regime at the adopted arena 768.

## Protocol

`engine/linux/ab_mtp_amort_35b.sh`: ctx 2048 (the draft context clones the target
KV — +720 MiB at ctx 131072, unseatable), ub 512 (Law 2), arena 768, llama-cli,
arms nomtp / mtp-n2 (`--spec-type draft-mtp --spec-draft-n-max 2`), 2 interleaved
reps, window telemetry, arm proof from the draft-mtp init line.

## Result

`data/mtp_amort_2k.csv`:

| arm | decode tok/s | acceptance | mean len | hits | uploaded MiB (128 tok) | prefill |
|---|---|---|---|---|---|---|
| nomtp | 13.44 / 14.37 | — | — | 58.54 | 3967.65 (31.0/tok) | 236.6 |
| mtp-n2 | 18.35 / 18.20 | 0.92308 | 2.85 | 47.65 | 3718.27 (29.05/tok) | 217.1 |

Decode **+31.4%** — past the 20% promotion bar. Upload bytes per generated token
−6.3% (the amortization beats the union tax: hits −10.9 pts, but the union grows
slower than the pass length). Prefill −8.2%. All channels deterministic per arm.

## Next

32k/128k: draft-KV fit probe (ctx 32768, arena 640/512) — the arena shrink costs
hits in the other direction; greedy-text identity under MTP.
