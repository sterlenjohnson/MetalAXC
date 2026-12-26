# Inference optimization campaign - Radeon Pro 5600M, 2026-11-06

Engines: Vulkan fork `vk-rdna1` (commit d51927a2f), unpatched upstream llama.cpp `c7fc50941`, Avalon `d727ccf63` (HIP). Models: Qwen3.6-35B-A3B (IQ3_XXS, IQ2_M) and Flint 40B-A2.5B (IQ3_XXS, IQ2_XXS). Machine, bottleneck analysis and method are in [`STATE.md`](STATE.md); raw rows in [`results.csv`](results.csv); harness in [`harness/`](harness/). GPU cap fixed at 35 W for every row; every row is a single server session on a cooled card (65/68 C start), model files dropped from page cache before the session, junction watchdog at 101 C.

**Scope actually delivered:** the campaign started 07:40 and its experiment queue finished at 10:34. The remaining time to the 11:40 deadline was lost to a usage-limit pause, so the last planned item (128k full-depth points for the *new* recommended configs) did not run and is listed under open items.

## 1. Summary, every model

| model | decode start | decode now | prefill start | prefill now | what changed it | quality cost |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (2k / 8k / 32k prompts) | 23.6-25.4 / 20.0-22.1 / 19.8-20.3 | **26.6-29.2 / 24.9-26.1 / 24.4** | 289-291 / 278-280 / 219-222 | 291-293 / 274-280 / 223 | IQ3_XXS -> IQ2_M (2 GB smaller) lets 4 more expert layers stay on the GPU (`--n-cpu-moe 26` -> 22) | perplexity +2.5% prose, +2.6% docs, +4.9% code; code check 3/3 |
| Flint 40B-A2.5B (2k / 8k / 32k prompts) | 17.0-17.7 / 16.3-18.1 / 16.0-16.6 | **18.2-18.8 / 18.3-19.2 / 19.1** | 232-240 / 211-212 / 163 | **258-265 / 229-232 / 173** | IQ3_XXS -> IQ2_XXS and `--n-cpu-moe 30` -> 26 | **unresolved**: both Flint files emit corrupted tokens in simple code completions (see section 6) |

"Start" = the fork's ladder config at the beginning of the campaign (IQ3_XXS, `--n-cpu-moe` 26 for Qwen and 30 for Flint, 640 MiB cache for Qwen, `-ub 1024`, q4_0 KV, 131072 context allocated). Units: tok/s; ranges are min-max over 1-3 repetitions (the 32k and 64k points are 1-2 runs). Time to first token at 128k is still about 16-23 minutes.

## 2. Performance over context

Prompts are real text (the repo's arena_ctx corpus) cut at line boundaries; actual token counts differ by tokenizer and are in the tables. VRAM is constant per config because the full 131072 context is reserved at load. The 128k rows are from an earlier session (MTP-build file for Qwen, same flags), not re-measured today.

![prefill](tables/ladder_prefill.svg)
![decode](tables/ladder_decode.svg)

### Qwen3.6-35B IQ3_XXS, fork Vulkan, ladder

| prompt | prompt tokens | prefill tok/s | decode tok/s | reps | VRAM MiB | junction C |
|---|---|---|---|---|---|---|
| 2k | 2001 | 289 to 291 | 23.6 to 25.4 | 3 | 7544.0 | 64.0 |
| 8k | 7703 | 278 to 280 | 20.0 to 22.1 | 3 | 7544.0 | 76.0 |
| 16k | 16782 | 253 to 257 | 22.3 to 24.0 | 2 | 7544.0 | 82.0 |
| 32k | 32367 | 219 to 222 | 19.8 to 20.3 | 2 | 7544.0 | 87.0 |
| 64k | 63887 | 175 | 18.6 | 1 | 7544.0 | 90.0 |
| 128k (prior session, MTP file, same flags) | ~126000 | 130.2 | 17.01 | 1 | - | 88 |

### Flint 40B IQ3_XXS, fork Vulkan, ladder

| prompt | prompt tokens | prefill tok/s | decode tok/s | reps | VRAM MiB | junction C |
|---|---|---|---|---|---|---|
| 2k | 1904 | 232 to 240 | 17.0 to 17.7 | 3 | 7871.0 | 84.0 |
| 8k | 7377 | 211 to 212 | 16.3 to 18.1 | 3 | 7871.0 | 90.0 |
| 16k | 15649 | 192 | 16.2 to 16.8 | 2 | 7871.0 | 90.0 |
| 32k | 30433 | 163 | 16.0 to 16.6 | 2 | 7871.0 | 91.0 |
| 64k | 60301 | 122 | 16.2 | 1 | 7871.0 | 92.0 |
| 128k (prior session, MTP file, same flags) | ~126000 | 84.7 | 12.89 | 1 | - | 88 |

## 3. Best flags

Qwen3.6-35B-A3B IQ2_M (decode 24.9-29.2 at 2k-8k; VRAM 7745 MiB with 131072 reserved). **Not yet measured at full 128k depth**: if it fails there, drop to `--n-cpu-moe 24` (7279 MiB).
```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 GGML_VK_VISIBLE_DEVICES=<amd index> \
~/llama.cpp/build-vulkan/bin/llama-server -m Qwen3.6-35B-A3B-UD-IQ2_M.gguf \
  -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -b 1024 -ub 1024 -t 8 \
  --n-cpu-moe 22 --load-mode none --moe-cache-mib 640 --host 127.0.0.1
```
Verified 128k config for the IQ3_XXS file (earlier session): `--n-cpu-moe 26`, same other flags, 130.2 prefill / 17.0 decode at ~126k tokens.

Flint IQ2_XXS (prefill 229-265, decode 18.2-19.2; VRAM 7375 MiB). Same caveat on quality.
```
... -m flint-UD-IQ2_XXS.gguf -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -b 1024 -ub 1024 -t 8 --n-cpu-moe 26 --load-mode none
```
Machine: GPU cap 35 W (set through LACT, no root), cool to 65 C between long runs.

## 4. Quants and quality

Speed by quant and split (Qwen file sizes: IQ3_XXS 13.2 GB, IQ2_M 11.5 GB; Flint: IQ3_XXS 14.5 GB, IQ2_XXS 11.9 GB):

| config | 2k pp | 2k tg | 8k pp | 8k tg | 32k pp | 32k tg | VRAM MiB |
|---|---|---|---|---|---|---|---|
| Qwen IQ3_XXS n26 (ladder) | 289 to 291 | 23.6 to 25.4 | 278 to 280 | 20.0 to 22.1 | 219 to 222 | 19.8 to 20.3 | 7544 |
| Qwen IQ2_M n22 | 291 to 293 | 26.6 to 29.2 | 274 to 280 | 24.9 to 26.1 | 223 | 24.4 | 7745 |
| Qwen IQ2_M n24 | 284 to 287 | 25.0 to 26.6 | 270 to 272 | 21.6 to 25.3 | 220 | 22.5 | 7279 |
| Qwen IQ2_M n26 | 282 to 285 | 25.3 to 26.6 | 267 to 270 | 22.1 to 23.8 | 220 | 21.3 | 6817 |
| Flint IQ3_XXS n30 (ladder) | 232 to 240 | 17.0 to 17.7 | 211 to 212 | 16.3 to 18.1 | 163 | 16.0 to 16.6 | 7871 |
| Flint IQ2_XXS n26 | 258 to 265 | 18.2 to 18.8 | 229 to 232 | 18.3 to 19.2 | 173 | 19.1 | 7375 |
| Flint IQ2_XXS n28 | 253 to 262 | 18.6 to 19.3 | 226 to 228 | 17.9 to 18.5 | 171 | 17.4 | 6960 |
| Flint IQ2_XXS n30 | 246 to 253 | 17.6 to 18.4 | 222 to 223 | 16.8 to 18.1 | 169 | 18.1 | 6528 |

Perplexity (teacher-forced, 16 chunks of 512 tokens per corpus; +/- is the tool's standard error). Only compare within one model: tokenizers differ across models.

| model | prose | docs | code |
|---|---|---|---|
| qwen_iq3 | 7.6405 +/-0.30518 | 9.1682 +/-0.39405 | 2.7006 +/-0.08834 |
| qwen_iq2m | 7.8292 +/-0.31193 | 9.4092 +/-0.40934 | 2.8338 +/-0.09496 |
| flint_iq3 | 29.5857 +/-1.92576 | 25.6465 +/-1.46333 | 5.1876 +/-0.24775 |
| flint_iq2xxs | 21.5168 +/-1.21667 | 21.2063 +/-1.10583 | 4.4254 +/-0.18406 |

code pass/fail (3 tasks): F_flint_iq2xxs=2/3, F_flint_iq3=2/3, Q_flint_iq2xxs=2/3, Q_flint_iq3=2/3, Q_qwen_iq2m=3/3, Q_qwen_iq3=3/3

For Flint, GPU and CPU-only runs on the same 4 prose chunks agree (IQ3_XXS 29.25 vs 29.53, IQ2_XXS 18.91 vs 18.90) and switching the fork's kernels off one at a time or together does not change the score (29.5857 each), so the Vulkan path is numerically fine.

## 5. Engines compared (same flags, same prompts)

| engine/config | 2k pp | 2k tg | 8k pp | 8k tg | 16k pp | 16k tg | 32k pp | 32k tg |
|---|---|---|---|---|---|---|---|---|
| fork (ladder, Qwen IQ3 n26) | 289 to 291 | 23.6 to 25.4 | 278 to 280 | 20.0 to 22.1 | 253 to 257 | 22.3 to 24.0 | 219 to 222 | 19.8 to 20.3 |
| upstream (Qwen IQ3 n26) | 262 to 267 | 25.2 to 25.8 | 245 to 248 | 21.9 to 22.5 | - | - | 191 | 21.5 |
| Avalon HIP n20 (Qwen IQ3) | 105 to 123 | 22.9 to 24.6 | - | - | - | - | - | - |
| Avalon HIP n26 | 72 to 124 | 22.9 to 24.6 | - | - | - | - | - | - |
| Avalon HIP n30 | 115 to 123 | 23.4 to 23.6 | - | - | - | - | - | - |
| fork (ladder, Flint IQ3 n30) | 232 to 240 | 17.0 to 17.7 | 211 to 212 | 16.3 to 18.1 | 192 | 16.2 to 16.8 | 163 | 16.0 to 16.6 |
| upstream (Flint IQ3 n30) | 224 to 227 | 17.3 to 17.7 | 202 to 202 | 16.5 to 17.2 | - | - | 154 | 15.3 |
| Avalon (Flint) | - | - | - | - | - | - | - | - |

- Fork vs upstream, matched flags: prefill is **9-15% faster on Qwen** and 4-6% faster on Flint; decode is equal within noise, and on Qwen upstream is about 5-8% ahead. An earlier claim of "+18% decode" for the fork at 128k used different batch and cache flags for the two engines and does not hold.
- Avalon: decode equals the fork at 2k, prefill is about 40% of it, and it hits the 101 C watchdog on 8k prompts at `-ncmoe` 20 and on the third 2k request at 26 and 30. It cannot load Flint (architecture missing).
- InferSSD (earlier session): about 28 tok/s average prefill at 75% of a 126k prompt; built for models larger than memory.

## 6. Negative results

Knob sweep (Qwen IQ3_XXS, fork, base config; baseline run at the start and end of the sweep agree):

| knob | 2k pp | 2k tg | 8k pp | 8k tg |
|---|---|---|---|---|
| base0 | 280 to 281 | 22.7 to 23.3 | 263 to 267 | 20.9 to 21.5 |
| t6 | 279 to 280 | 23.2 to 24.7 | 264 to 267 | 20.4 to 21.2 |
| t12 | 281 | 22.7 to 23.3 | 264 to 268 | 19.8 to 22.4 |
| t8_tb16 | 275 to 277 | 22.7 to 23.4 | 263 to 266 | 20.5 to 22.4 |
| cpu_range0-7_strict | 280 to 281 | 23.3 to 23.9 | 264 to 267 | 20.7 to 22.6 |
| prio2 | 281 | 23.3 to 23.6 | 264 to 270 | 20.7 to 21.8 |
| nogttspill | 280 | 21.3 to 25.0 | 264 to 267 | 20.1 to 23.0 |
| offload_min_batch128 | 281 | 23.6 to 25.2 | 263 to 269 | 20.6 to 21.2 |
| offload_min_batch512 | 280 to 281 | 24.4 to 25.4 | 263 to 268 | 20.4 to 21.5 |
| offload_min_batch2048 | 166 to 167 | 23.8 to 25.3 | 161 | 19.5 to 21.9 |
| kv_q8 | 275 to 278 | 23.9 to 26.2 | 253 to 258 | 21.4 to 21.9 |
| ncmoe24 | 283 to 284 | 25.2 to 25.7 | 267 to 270 | 22.1 to 22.9 |
| server failed to start ncmoe28 | FAILED | - | FAILED | - |
| cache0 | 276 to 280 | 18.9 to 19.6 | 257 to 262 | 18.1 to 18.9 |
| cache860 | 282 to 284 | 25.8 to 26.1 | 265 to 271 | 21.4 to 21.9 |
| abl_E_P021_MR | 275 to 278 | 24.2 to 25.3 | 263 to 265 | 21.5 to 21.9 |
| abl_E_FA_WIDE | 276 to 277 | 22.2 | 257 to 261 | 20.0 to 20.8 |
| abl_E_FA_GQA | 278 | 22.1 to 22.9 | 264 to 267 | 21.0 to 21.3 |
| abl_E_MMVQ | 280 | 23.5 to 24.1 | 265 to 269 | 21.7 to 22.6 |
| ngram_mod | 277 to 279 | 19.4 to 24.2 | 264 to 266 | 19.4 to 51.8 |
| base1 | 280 to 281 | 22.2 to 24.9 | 266 to 269 | 21.0 to 21.9 |

- **No effect:** `-t 6`, `-t 12`, `-tb 16`, CPU pinning (`--cpu-range 0-7 --cpu-strict 1`), `--prio 2`, `RADV_PERFTEST=nogttspill`, `GGML_OP_OFFLOAD_MIN_BATCH` 128 and 512. Both prefill and decode are bound by the PCIe link and the CPU expert path, not by thread count or scheduling.
- **Harmful:** `GGML_OP_OFFLOAD_MIN_BATCH=2048` (above `-ub`) cuts prefill 40%; no expert cache cuts decode 12-19%; q8_0 KV buys nothing and fills VRAM to 8162 of 8176 MiB.
- **Does not start:** `--n-cpu-moe 28` for Qwen IQ3_XXS with pinned loading (`device lost`, the command-submission memory limit).
- **Patch ablations at 2k-8k:** P021, GQA staging and the integer mat-vec show nothing at these depths (their benefit is at longer context); FA wide loads is worth 2-3%.
- **N-gram speculation:** no gain on fresh text; 51.8 tok/s only on a third identical request (an artifact of repeating the prompt). Useful only for repetitive output.
- **Earlier in this work, all losses:** DFlash block drafting (13% acceptance, 2.69 vs 6.63 tok/s), MTP drafting on the 35B, TurboQuant/RotorQuant KV (hidden driver residency above the KV savings), Avalon's expert cache, InferSSD.
- **Flint output defect:** on the 3-task code completion check both Flint files pass only 2 of 3 and show corrupted tokens (`if n <  claustically 2:` for IQ3_XXS, `if n <  READ_SNIPPET_START:` and `s: sharp s` for IQ2_XXS); both Qwen files pass 3/3. Perplexity inverts (the smaller Flint file scores better). CPU and GPU agree, so it is not the Vulkan backend. Cause not found.

## 7. Open items

- **Flint quality:** find out whether the corrupted tokens come from the GGUFs (Unsloth UD quants) or from the `flint` architecture code in llama.cpp; try another quant or the reference weights. Until then do not rely on Flint output.
- **128k full-depth for the new configs** (Qwen IQ2_M `--n-cpu-moe 22`, Flint IQ2_XXS `--n-cpu-moe 26`) was queued but skipped after the deadline.
- **Needs root, untested:** fans to maximum, `power_dpm_force_performance_level=high`, clearing BD PROCHOT (`prochot.py`), raising the GPU cap above 35 W (the card overheats at 50 W).
- **Researcher ideas not tested:** `--cache-reuse` for multi-turn prompts (could cut time to first token 2-10x in chat), `expert_used_count` override (needs a quality check), transparent hugepages, ik_llama.cpp AVX2 IQ kernels (needs code), expert prefetch.
- **Method limits:** the hardware analyst role (per-layer profiling) and a fresh host-to-device bandwidth measurement were not done; the 6.8 GB/s figure is from the repo record. The thinker role was folded into the manager. The 64k points are single runs; perplexity uses only 16 chunks per corpus; the code check is 3 small tasks.

## 8. Reproduce

`python3 harness/stages.py <A|Q|P|V|W|B|C|E|D|F>` runs a stage through `harness/camp.py` (needs the scratchpad prompts); `python3 harness/report.py tables/` rebuilds the tables and charts from `results.csv`.
