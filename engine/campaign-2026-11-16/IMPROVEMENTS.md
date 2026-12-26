# Inference campaign - Radeon Pro 5600M, 2026-11-16 (Fedora 45, 50 W)

Continues [2026-11-06](../campaign-2026-11-06/IMPROVEMENTS.md) and the [Fedora 45 recheck](../campaign-2026-11-07-fedora45/NOTES.md). Machine, method and defaults are in [`STATE.md`](STATE.md); raw rows in [`harness/results.csv`](harness/results.csv); all tables in [`tables/tables.md`](tables/tables.md).

Engines: `fork` = the 11-06 binary (`~/llama.cpp/build-vulkan`, f937352d3), `camp3` = fork + upstream PRs #30904/#31419/#31658, `up` = upstream master e8fbcad85 (2026-11-16), worktree `~/llama.cpp-up1116`, branch `camp3-upstream`.
Models: Qwen3.6-35B-A3B UD-IQ2_M (`--n-cpu-moe 22`), Flint 40B-A2.5B UD-IQ2_XXS (`--n-cpu-moe 26`).

**What is different on this boot.** The `t2smc` module is missing on kernel 7.2.15, so the GPU power cap is pinned at 50 W (it was 35 W on 11-06) and any prompt of 8k or more heats the card past 95 C. The harness now runs a thermal governor: it pauses the server (SIGSTOP) at 93-95 C junction and resumes at 83-85 C, with a hard kill at 103 C. Paused seconds are counted inside every tok/s figure below, so the numbers are what a user would see. Rows from 11-06 (35 W) and today (50 W + governor) are not strictly comparable; the same-session fork rows (stage E) are the baseline for every claim here.

## 1. Summary

Same-session baseline = the 11-06 recommended config on the 11-06 fork binary, rerun today at 50 W with the governor (stage E). "Honest decode" = three different ~2k prompts, 256 tokens each, no repeats (stage XD/C); the 2k/8k rows repeat one prompt and flatter the expert cache.

| model | decode start (fork, today) | decode now | prefill start (fork, today) | prefill now | what changed it | quality cost |
|---|---|---|---|---|---|---|
| Qwen3.6-35B IQ2_M | 2k 28.0-29.0 / 8k 25.8-26.1 / honest 20.7-21.3 without cache, 26.6-28.3 with | 2k 27.7-30.2 / 8k 25.2-27.3 / honest 26.6-27.1 / 32k 25.1 / 100k 21.3 | 2k 318-369 / 8k 274-282 | **2k 439-538 / 8k 336-367 / 32k 234 / 100k 136** | upstream head (+11% at 2k) and `-ub 2048` (+15-30%); context capped at 102400 because ub 2048 dies at ~115k | none measured: perplexity 5.56 / 5.84 / 2.13 (prose/docs/code) on upstream vs 5.58 / 5.86 / 2.13 on the fork; code check 6/6 on both (perplexity runs use `-ub 512`; the batch size changes only how the prompt is split) |
| Flint 40B IQ2_XXS | 2k 19.7-20.7 / 8k 18.8-19.7 / honest 19.0-19.6 | all-round config (ub 1536 + cache 448): honest **21.0-21.8**, 8k 20.1-26.2; prefill config (ub 2048): 2k 18.1-18.9 / 32k 15.7 | 2k 236-314 / 8k 219-228 | all-round: 8k **276-287**; prefill config: **2k 353-425 / 8k 271-291 / 32k 192** / 100k 102 | `--moe-cache-mib 448` (+10-13% decode) with `-ub 1536` (+25% prefill at 8k); `-ub 2048` without cache for long prompts | none from these flags; the model's own output defect is unchanged (section 5) |

## 2. Performance over context (recommended configs)

![prefill](tables/ladder_prefill.svg)
![decode](tables/ladder_decode.svg)

All on upstream e8fbcad85, 50 W, governor on, q4_0 KV, `-t 8`. Every point is a fresh-prompt request; tok/s include thermal pauses ("paused s"). VRAM is constant per config (everything is reserved at load).

**Qwen3.6-35B IQ2_M**, `--n-cpu-moe 22 --moe-cache-mib 640 -ub 2048`, context 131072 for 2k-64k, 102400 for the 100k point; the 128k point needs `-ub 1024`.

| prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | VRAM MiB |
|---|---|---|---|---|---|---|
| 2k | 1973 | 439-538 | 27.7-30.2 | 3 | 0-1 | 8163 |
| 8k | 7513 | 336-367 | 25.2-27.3 | 2 | 5-7 | 8163 |
| 16k | 16781 | 282-287 | 28.1-29.2 | 2 | 20-21 | 8163 |
| 32k | 32127 | 234 | 25.1 | 1 | 49 | 8163 |
| 64k | 61892 | 168 | 23.2 | 1 | 143 | 8163 |
| 100k (`-c 102400`) | 97338 | 136 | 21.3 | 1 | 275 | 7915 |
| 128k, ub 2048 + cache 640 | 121075 | FAILED: device lost at 116,736 tokens | - | 1 | - | 8155 |
| 128k, ub 2048 + cache 448 | 121075 | FAILED: device lost at 114,688 tokens | - | 1 | - | 7991 |
| 128k, `-ub 1024` + cache 640 | 121075 | 108 | 8.5 (a thermal pause probably fell inside the 64-token decode) | 1 | 334 | 7747 |

**Flint 40B IQ2_XXS**, `--n-cpu-moe 26 -ub 2048`, no expert cache, context 131072 (100k point at 102400; 128k needs `-ub 1024`).

| prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | VRAM MiB |
|---|---|---|---|---|---|---|
| 2k | 1876 | 353-425 | 18.1-18.9 | 3 | 0-1 | 7766 |
| 8k | 7197 | 271-291 | 17.3-18.2 | 2 | 6-8 | 7767 |
| 16k | 15648 | 241-245 | 16.2-17.9 | 2 | 17-18 | 7767 |
| 32k | 30208 | 192 | 15.7 | 1 | 46 | 7767 |
| 64k | 58437 | 136 | 14.4 | 1 | 140 | 7767 |
| 100k (`-c 102400`) | 91881 | 102 | 12.7 | 1 | 346 | 7434 |
| 128k, ub 2048 | 114105 | FAILED: device lost at 114,101 tokens (the last batch) | - | 1 | - | 7767 |
| 128k, `-ub 1024` | 114105 | 80.5 | 13.0 | 1 | 414 | 7382 |

Max context for both models is 131072 as configured (the models allow 262144, which does not fit 8 GB). Past ~64k the governor pauses for 20-35% of the wall time, so long-prompt numbers are set by heat, not by the engine.

### Qwen IQ3_XXS with the new findings (added 21:25-21:43, one session each, back to back)

Upstream, `--n-cpu-moe 26` (IQ3_XXS needs 4 more CPU expert layers than IQ2_M to fit), cache 640, context 131072. The card ran hotter this evening (98 C peaks), so compare only within this block.

| config | fresh-prompt decode (3 x 256) | 2k pp / tg | 8k pp / tg | 32k pp / tg | VRAM MiB |
|---|---|---|---|---|---|
| IQ3_XXS n26, ub 1024 | 22.2-23.1 | 193-195 / 25.2-26.3 | 184-194 / 23.3-24.9 | 174 / 22.1 | 7538 |
| IQ3_XXS n26, **ub 2048** | 21.8-23.5 | 285-334 / 24.9-25.1 | **286-310** / 22.2-24.0 | **229** / 21.7 | 7974 |
| IQ2_M n22, ub 1024 (control) | 26.6-28.2 | 258-260 / 28.6-30.9 | 262-281 / 27.1-27.6 | 212 / 26.4 | 7748 |

IQ3_XXS decodes ~17% slower than IQ2_M (the extra CPU layers); `-ub 2048` lifts its prefill by 30-55% to IQ2_M-at-ub-1024 level. Perplexity from 11-06: IQ3_XXS is 2.5% (prose), 2.6% (docs) and 4.9% (code) better than IQ2_M; both pass the code check. 128k with ub 2048 was not tried on IQ3_XXS; at 7974 MiB expect the same ~115k device lost, so cap the context at 102400.

## 3. Best flags

Common prefix (upstream build; the fork binary works with the same flags but prefills ~11% slower):
```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 GGML_VK_VISIBLE_DEVICES=1 ~/llama.cpp-up1116/build/bin/llama-server \
  -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -t 8 --load-mode none --host 127.0.0.1
```
Qwen3.6-35B IQ2_M, up to 100k context (prefill 439-538 at 2k, 136 at 98k; honest decode 26.6-27.1):
```
  -m ~/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf --n-cpu-moe 22 --moe-cache-mib 640 -c 102400 -b 2048 -ub 2048
```
Qwen, full 131072 context (prefill 108 at 121k): same, with `-c 131072 -b 1024 -ub 1024`.

Qwen IQ3_XXS when quality matters more than ~17% of decode speed (fresh-prompt decode 21.8-23.5, 8k prefill 286-310):
```
  -m ~/models/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf --n-cpu-moe 26 --moe-cache-mib 640 -c 102400 -b 2048 -ub 2048
```

Flint IQ2_XXS, prompt-heavy work such as code context (prefill 353-425 at 2k, 192 at 30k; decode 15.7-18.9):
```
  -m ~/models/flint/flint-UD-IQ2_XXS.gguf --n-cpu-moe 26 -c 102400 -b 2048 -ub 2048
```
Flint, chat and short-to-medium prompts (honest decode 21.0-21.8, 8k prefill 276-287; VRAM 8021 MiB; measured with prompts up to 8k only):
```
  -m ~/models/flint/flint-UD-IQ2_XXS.gguf --n-cpu-moe 26 --moe-cache-mib 448 -c 131072 -b 1536 -ub 1536
```
If that ever reports device lost on a long prompt, drop to `-b 1024 -ub 1024` (same decode, prefill 224-249 at 8k).
Flint, full 131072 with ub 2048: not possible (device lost at the last batch); use `-ub 1024`.

Thermal: until `t2smc` is back, run with something that pauses the server at ~93-95 C. The harness's governor (`camp.py`, class `Watch`) is the reference; without it, 8k+ prompts reach 103-104 C.

## 4. What changed the numbers

1. **Upstream master (e8fbcad85) over the fork for Qwen** (stage E, same flags): 2k prefill 352-419 vs 318-369, decode 28.3-31.6 vs 28.0-29.0; equal at 8k, where heat sets the pace. For Flint the two are equal (2k 239-315 / 18.7-20.5 vs 236-314 / 19.7-20.7). The fork's RDNA1 kernels no longer give it an edge; upstream has the ClassLRU expert cache (#31233), unused-input upload skip (#31419) and ReBAR detection (#31658). The fork plus three small PRs (`camp3`) measured the same as the fork.
2. **`-ub 2048`** (stage U, C, L): fewer expert uploads per prompt token. Qwen 2k 413-416 vs 318-369 on the fork; on upstream with the cache, 439-540. Flint 2k 346-425 vs 236-315, 8k 271-291 vs 219-232. It costs VRAM (Qwen 8163 of 8176 MiB) and dies with device lost at 114-117k filled tokens on both models regardless of the 170-400 MiB headroom difference, so it is a per-submission limit at depth, not plain VRAM. `-ub 512` is worse (Qwen 2k 246-284).
3. **Flint expert cache** (never measured before; on 11-04 it was queued and cancelled). Honest decode with 448 or 640 MiB: 21.0-22.1 vs 19.0-19.6. 256 MiB gives nothing on fresh prompts (19.5-20.2 at ub 2048, vs 19.0-20.2 without). The repeated-prompt rows (22.6-30.1) overstate it because identical greedy generations replay the same expert routing. The fork's gated admission fills more slowly (2k 20.4-20.8 with 640 MiB).
4. **Flint middle ground** (stage M): `-ub 1536` + cache 448 keeps the cache's decode (honest 21.0-21.8) and most of the bigger batch's prefill (8k 276-287). It is the best single Flint config measured up to 8k.
5. **Qwen expert cache, re-measured honestly**: 26.6-28.3 vs 20.7-21.3 (+28-33%), confirming the 11-06 recommendation.

## 5. Flint output quality (unresolved, narrowed)

Both Unsloth Flint files still emit wrong tokens in simple code completions. The defect now has a sharp signature: after `    if n <` the model puts probability ~1.0 on a lone space token (correct: this tokenizer has no space+digit tokens, so `< 2` is `' <', ' ', '2'`), and the next distribution is near-flat junk (` READ` -2.05, ` NO` -2.18, ` e` -2.19, ` supposedly` -2.33) with no digit in the top 6. Completions read `if n <  READ_NEEDED:`, `if n <  NO_LIMIT:`, `s: sharp_string: str`.

Ruled out today, each with the 6-task code check (5/6 every time, same failure) and the next-token probe:
- **llamafile sgemm** (upstream #31680 reports Flint corruption from sgemm on POWER10): a CPU backend built `-DGGML_LLAMAFILE=OFF` gives identical perplexity (15.8666 prose) and the same junk.
- **KV cache type**: f16 and q8_0 KV give the same junk (`READ_N`), so q4_0 KV is not the cause.
- **Tokenizer**: llama.cpp's `flint` pre-tokenizer regex is identical to the reference `tokenizer.json`; the vocab has no `Ġ<digit>` tokens; BOS is off in both.
- **Architecture metadata**: NoPE layers [0,1,5,...,45,48], the SWA layer set, window 513 ("current token and 512 preceding"), learned per-head sinks, sigmoid routing with normalized top-6, no router bias tensor: GGUF and reference config agree. The test prompts are under 513 tokens, so SWA masking is not involved.
- **Fork vs upstream graph code**: the only Flint change upstream since the fork (#31683, per-model rope) is equivalent for this model; upstream gives the same output.
- **One quantizer's recipe**: bartowski's IQ2_XXS (different recipe: Q8_0 embedding/output, no IQ1_S) also corrupts (3/6, `sum MAth of`, `Ops... wait`) and has *worse* perplexity (24.4 / 17.2 / 5.37 vs Unsloth 15.9 / 11.8 / 4.31 prose/docs/code). The same odd candidates (` READ`, ` sharp`, ` akin`) show up in both files' top-6. Downloaded for the test, then deleted.

What is left: damage common to ~2.3-2.6 bpw expert quants of this model, or a llama.cpp numeric issue that only shows on this model. The decisive test is a Q4_K_M (ggml-org/Flint-GGUF, 23.4 GB): upstream #31680 reports it correct once llamafile is off. It does not fit on this machine today (15 GB free disk, 15 GiB RAM + 8 GB VRAM), see open items. Chat-template use is less affected: `/v1/chat/completions` produced a correct `is_prime` on every file.

## 6. Negative results

| what | result | why |
|---|---|---|
| amdgpu power profiles through LACT (POWER_SAVING, COMPUTE, VIDEO) at the stuck 50 W cap | POWER_SAVING: decode 15.2-17.5 (vs 24.9-26.8) and still hit 103 C; COMPUTE: equal; VIDEO: decode 21.9-23.0 | profiles change clock heuristics, not the power limit; the heat comes from the 50 W cap |
| memory clock capped at 680 MHz (770 state disabled) | 292-357 / 23.7-26.2 vs 248-357 / 24.9-26.8: inside noise, slightly fewer pauses | HBM power is a small share |
| `--moe-cache-cpu-share` (#30966, merged 11-07) | Qwen 0.5: 30.0-31.9, 0.95: 23.6-26.5 (128-token requests; matched baselines 29.0-30.2, share 0.25: 28.1-30.3); Flint 0.5: 22.6-25.3, 0.95: 24.6-25.8 vs cache alone 25.6-29.6 | experts are pinned (`--load-mode none`), so uploads run at full link speed, and the CPU is already the bottleneck for the `--n-cpu-moe` layers; the upstream doc says as much |
| fork + PRs #30904, #31419, #31658 (`camp3`) | Qwen equal to fork, Flint equal or slightly lower | IQ2_M has few GPU IQ3_XXS tensors for #30904 to speed up |
| Flint `-ub 2048` together with a 256 MiB cache | decode 19.5-20.2 vs 19.0-20.2 without | 256 MiB holds too few of Flint's 256 x 47 experts to matter on fresh text |
| `-ub 2048` at full 128k | device lost at 114-117k tokens on both models, with 170-400 MiB VRAM headroom | per-submission limit at depth (same class as Events 71-72), not free VRAM |
| bartowski IQ2_XXS for Flint | same speed, worse perplexity (+35-54%), worse code check | quant recipe |
| CPU power, frequency, turbo, fans | not settable without root (`intel-rapl`, `cpufreq`, `intel_pstate` all root-owned; fans are SMC-controlled) | - |
| trading context for GPU expert layers (`-c 32768`, fork, ub 1024) | Qwen n20: 2k 375-378 / 26.8-30.5, 8k 281-299 / 26.2-28.2 (vs n22 at 131k: 318-369 / 28.0-29.0, 274-282 / 25.8-26.1); **n18 and n16 collapse to ~98 / 11-12** (7938-8092 MiB, memory spills). Flint n24/n22/n20: 318-337 / 19.3-21.3 at 2k, at most +5% | the KV saved at 32k buys only 2-6 expert layers, and the extra layers sit next to the spill cliff; `-ub 2048` at full context gains more |

## 7. Open items

- **Needs root: restore the 35 W GPU cap.** Load a `t2smc` module for kernel 7.2.15 (or boot the 7.2.8 kernel) so `power1_cap_min` drops to 20 W again; then rerun stage L at 35 W. At 50 W every prompt of 8k+ spends 7-35% of its time paused for heat, which caps long-context numbers.
- **Flint quality, the decisive test:** free ~25 GB of disk and run the 6-task code check and probe on ggml-org's Flint Q4_K_M (23.4 GB) via mmap (slow but enough for short prompts). If Q4_K_M is clean, the defect is low-bit quant damage and Flint needs a ≥3.5 bpw quant (Q3_K_M 19.5 GB would page from SSD here). If it is not clean, file a llama.cpp issue with the probe JSON (`harness/logs/*_probe.json`).
- **ub 2048 past 115k:** find the failing submission (likely the FA or MUL_MAT_ID dispatch at that KV length) and split it; would give +25-30% prefill at full 128k.
- **Qwen 128k decode 8.5:** one run; likely a governor pause landed in the 64-token decode. Rerun with a longer generation to separate it.
- **Flint ub 1536 + cache 448 beyond 8k prompts:** not measured; its VRAM (8021 MiB) is where the ub 2048 configs failed at depth.
- **Not tried:** `--cache-reuse` for multi-turn chat; speculative decoding with the density gate (#27332, still open); a `-ub 1536` middle point at full 128k; `-np 1` (both engines allocate 4 slots).

## 8. Reproduce

```
cd engine/campaign-2026-11-16/harness
printf "E\nXD\nC\nL:qwen\nL:flint\n" > queue.txt && ./dq.sh     # file-driven GPU queue; restores GPU settings on exit
python3 report.py ../tables "Qwen IQ2_M=L_qwen_up_ub2048_c640+L_qwen_up_ub2048_c640_128k" "Flint IQ2_XXS=L_flint_up_ub2048_c0+L_flint_up_ub2048_c0_128k"
```
Prompts are wikitext prefixes cut at line ends (`p2k`..`p124k`) plus three distinct ~2k prompts (`d2k_a/b/c`: two prose, one C++). The perplexity corpora (`ppl_prose/docs/code.txt`) are rebuilt by the snippet in this campaign's history; the upstream build needs `-DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1` because the sysroot symlink in `~/lin_work/sysroot` points at a libvulkan that Fedora 45 removed.
