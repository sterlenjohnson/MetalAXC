# 08 - DFlash block-16 sidecar: measured null on the 5600M byte regime

Status: resolved (null: decode −32% vs baseline, union tax fatal)
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 62 (MTP n2 promoted), Event 54 (byte-bound regime), Events 57/59 (command-submission wall)

## Context

The fork implements draft-dflash/dflash2/lilicorr; z-lab trains a DFlash draft for
Qwen3.6-35B-A3B. The record's macOS-era note (block verify touches the expert union
across draft positions) predicts a union tax here; MTP n2 escaped it.

## Protocol

Sidecar: `~/models/dflash/Qwen3.6-35B-A3B-DFlash-Q8_0.gguf` (421 MiB, arch dflash,
block_size 16). llama-cli, ctx 2048 (131072 unseatable: draft clone DeviceLost),
arena fit probe {512, 640} (768 dies), ub 512, p2000, n 64.

## Result

`data/dflash_null_2k.csv`: acceptance 0.54167, mean len 4.25; hits 9.72/14.97
(baseline 58.54); uploaded 7357/6929 MiB for 38 tokens = 182-193 MiB/token
(nomtp 31.0, MTP n2 29.05); decode 9.38/9.68 vs 13.91/18.28; prefill 70.8-71.9
vs 236.6 (draft-forward tax).

Byte-per-token rule explains all speculation results: nomtp 31.0, MTP 29.05
(+31.4% win), DFlash 182-193 (−32% null).

## Next

None for DFlash on this card — the sidecar stays as null evidence. If the
degraded IQ2_XXS build lands (Event 65), its halved bytes/token changes the
union-tax arithmetic; a 15-minute re-probe would settle it.
