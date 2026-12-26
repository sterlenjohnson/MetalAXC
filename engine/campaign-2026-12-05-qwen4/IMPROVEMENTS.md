# Qwen4-35B-A3B on the Radeon Pro 5600M - campaign 2026-12-05 (Fedora 45, 50 W)

Machine, method and the defaults chosen are in [`STATE.md`](STATE.md); raw rows in [`harness/results.csv`](harness/results.csv);
generated tables in [`tables/tables.md`](tables/tables.md). Continues [2026-11-16](../campaign-2026-11-16/IMPROVEMENTS.md).

Model: Unsloth **Qwen4-35B-A3B UD-IQ2_XS**. The core file is 12.95 GB. The per-layer n-gram table
(`per_layer_token_embd`, IQ4_NL, 11.52 GB, shard 2) stays on the SSD. Upstream's `--lazy-mode auto`
(on by default for tensors over 4 GiB) reads its rows on demand. During a 100k-token prompt, 647 MB of the
10.7 GiB shard sat in the page cache, and total RAM in use was 8.5 of 15.5 GB.

Engines: `up` = upstream llama.cpp master db7654fe6 (2026-12-05, Vulkan). `upf` = the same plus open PRs
#33710 (Qwen4 hc_post gate fusion) and #33412 (generated epilogue fusion), worktree `~/llama.cpp-q4f`, branch
`q4-fusion`. Avalon main fb78456b1 (HIP gfx1010). Strata main f60fcb3 / v0.2.28 (HIP gfx1010, q4_lite geometry).

**Heat sets most of these numbers.** `t2smc` is still missing on this kernel, so the GPU cap is pinned at 50 W.
The junction rises from ~76 C to ~90 C within 5 s at 45 W. The harness governor pauses the server (SIGSTOP),
and paused seconds are counted in every tok/s figure. On the sweeps it paused at 93 C and resumed at 83 C. On the
ladder it pauses at 88 C and resumes at 80 C, because 93 C overshot to the 103 C hard kill on about 1 run in 6.
Decode drifts 10-25% between the first, cool request of a session and the later ones. Compare only within one
stage, and read the ranges, not single numbers.

## 1. Summary

| model | decode start | decode now | prefill start | prefill now | what changed it | quality cost |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ2_XS | master, n24, ub 1024, 131k: 3 distinct prompts 11.6-17.1, 2k 16.5-17.5 (cool card: 16.8-18.0) | fused, n24, ub 2048, 131k: 3 prompts 17.7-18.0, 2k 17.8-19.1 | master ub 1024: 2k 175-346 (cool 371-374) | fused ub 2048: **2k 243-424, 8k 233-267, 32k 195, 64k 146** | #33710 + #33412 (decode +4-8%, 10 of 10 pairs ahead); `-ub 2048` (prefill +15-25%) | none: perplexity 5.011 / 4.826 / 2.072 (prose/docs/code) vs master 5.023 / 4.815 / 2.074 (±0.25 / 0.25 / 0.08); code check 6/6 on both |

For scale: Qwen3.6-35B IQ2_M decoded 26.6-30 tok/s on this card on 11-16. Qwen4 is about 35% slower per token.
The cause is GPU-side, not the CPU experts (section 4).

## 2. Performance over context

Each point is a fresh-prompt request: 64 generated tokens, n24, q4_0 KV, `-t 8`, governor at 88/80 C. The
paused seconds are included in tok/s. Past 32k, a pause often lands inside the 64-token decode, so the long-context
decode figures are heat, not engine (11-16 saw the same).

**Recommended: fused build (`upf`), `-ub 2048`, context 131072** (100k point at `-c 102400`; 128k needs `-ub 1024`).

| prompt | tokens | prefill tok/s | decode tok/s | reps | paused s | VRAM MiB |
|---|---|---|---|---|---|---|
| 2k | 1973 | 243-357 | 15.3-19.0 | 3 | 1-4 | 7855 |
| 8k | ~7.5k | 233-237 | 17.6-19.3 | 2 | 15 | 7872 |
| 16k | ~16.8k | 219-221 | 16.9-17.0 | 2 | 33-35 | 7908 |
| 32k | ~32k | 195 | 16.4 | 1 | 77 | 7968 |
| 64k | ~62k | 146 | 10.3 (pause inside decode) | 1 | 162 | 8086 |
| 100k (`-c 102400`) | ~97k | 100 | 4.3 (pauses inside decode) | 1 | 264 | 8132 |
| 128k, ub 2048 | ~121k | FAILED: Vulkan device lost (same per-submit limit at depth as 11-16) | - | 1 | - | 8129 |
| 128k, `-ub 1024` | ~121k | 134 | 13.7 | 1 | 376 | 8026 |

**Baseline: master (`up`), `-ub 1024`, context 131072**, same session and governor:

| prompt | prefill tok/s | decode tok/s | paused s | VRAM MiB |
|---|---|---|---|---|
| 2k | 194-315 | 16.7-17.5 | 1-5 | 7737 |
| 8k | 180-182 | 16.1-16.4 | 20 | 7746 |
| 16k | 179-182 | 15.8-15.9 | 40-42 | 7764 |
| 32k | 139 | 16.7 | 60 | 7794 |

Fused + ub 2048 over master + ub 1024: prefill +13-30% at 2k, +29% at 8k, +21% at 16k, +40% at 32k.
Decode +7-18% at 8-16k and equal at 2k/32k (one row each at 32k).
Max context: the model allows 1M; 131072 fits 8 GB (8026-8132 MiB at depth).

## 3. Best flags

```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 GGML_VK_VISIBLE_DEVICES=1 ~/llama.cpp-q4f/build/bin/llama-server \
  -m ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  -ngl 99 --n-cpu-moe 24 -fa 1 -ctk q4_0 -ctv q4_0 -t 8 -np 1 --load-mode none \
  -c 131072 -b 2048 -ub 2048 --host 127.0.0.1
```
- The n-gram shard (`-00002-of-00002`) is found next to shard 1 and read lazily. Don't pass `--lazy-mode off`:
  it would need 11.5 GB of RAM.
- `-np 1` matters: the default 4 slots keep 4 KV caches.
- Chat use: `--jinja`. Non-thinking sampling per the model card is `--temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`,
  and thinking is `--temp 1.0 --top-p 0.95 --top-k 20`.
- Up to 32k context only: `-c 32768 --n-cpu-moe 21` gives decode 16.9-20.5 (VRAM 7436 MiB, ub 1024).
  `--n-cpu-moe 20 -ub 2048` reaches 7977 MiB, at the edge.
- Without the fusion build, master (`~/llama.cpp-q4`) takes the same flags and is ~4-8% slower in decode.
- Building `upf` needs shaderc. The headers come from `dnf download libshaderc-devel`, unpacked into
  `~/lin_work/shaderc-dev`, plus `-DGGML_VULKAN_SHADERC_GLSLC/LIBRARY/INCLUDE_DIR` (see `STATE.md`).
  #33412 conflicts with #33710 in one hunk of `ggml_vk_build_graph`: keep the `fused_hc_post_gate` branch first,
  then `if (ctx->num_additional_fused_ops && !ctx->epilogue)`.

## 4. Where the time goes (decode, n24)

Vulkan perf logger (`GGML_VK_PERF_LOGGER`), master build, 48 decoded tokens:
- **66 ms per token = ~40 ms GPU + ~26 ms CPU experts (24 layers) and the 25 CPU/GPU hand-offs.**
- 2,270 Vulkan dispatches per token. Most are tiny: 240 SCALE, 180 SIGMOID, 82 x hc_pre / hc_post, 82 RMS_NORM_MUL,
  94 MUL, 84 SILU. Each costs 6-10 us on RDNA1/RADV whatever its size, about 15-18 ms per token in total.
  Qwen4's 4-stream hyper-connections and gates add these; Qwen3.6 had ~1,365 dispatches.
- Large GEMVs run at ~37% of HBM bandwidth: GDN in-proj q5_K 12288x2048 at 118 us, ~147 GB/s of ~394.
- Lever order: fewer dispatches (fusion; done in part), more GPU expert layers (VRAM-bound), heat (needs root).

## 5. What changed the numbers

1. **Fusion PRs #33710 + #33412** (stage FU, interleaved master/fused/master/fused, same prompts). Fused decode was
   ahead in all 10 matched pairs: 13.4-18.5 vs 11.6-17.5, about +4-8%. Prefill was equal within heat noise.
   test-backend-ops DSV4_HC_POST passes 23/23. Perplexity and the code check are unchanged (section 1).
2. **`-ub 2048`** (stage UB): 2k 277-424 vs 243-346 (ub 1024) vs 193-256 (ub 512); 8k 254-267 vs 223-225 vs
   175-176. Decode is unchanged. Costs ~60 MiB of VRAM at 131k.
3. **Context for expert layers** (stage CX): KV + compute at 131k is ~960 MiB more than at 32k, not the ~0.7 GiB
   the 10-attention-layer KV suggests. 32k n22: decode 17.1-19.9 (7204 MiB). 32k n21: 16.9-20.5 (7436).
   32k n20 ub2048: 17.4-20.3 (7977, edge). About +5-10% over n24 at 131k, inside heat noise for single rows.

## 6. Engines

| engine | build | 2k prefill | decode | verdict |
|---|---|---|---|---|
| llama.cpp upstream + fusion PRs (Vulkan) | `~/llama.cpp-q4f` | 243-424 | 17-19 | **use this** |
| llama.cpp upstream master (Vulkan) | `~/llama.cpp-q4` | 175-374 | 16-18 | fine |
| Avalon fb78456b1 (HIP gfx1010 + our RDNA1 FA patch) | `~/avalon-q4` | 114-166 | 1.7-2.8 with its expert cache; n24 cache off died at 104 C | not viable |
| Strata v0.2.28 (HIP gfx1010, q4_lite, patched) | `~/strata-q4/build-q4lite-hip` | 106-126 | 5.3-8.0 | not viable |

- **Avalon** now loads Qwen4 and gives correct output (probe + chat `is_prime`). Its expert cache fills the VRAM
  (pool 2047/5990 experts, 5.7 GB) and decode collapses to 1.7-2.8 tok/s. HIP kernels on this card run hotter
  than Vulkan: two of three sessions hit the 103-105 C kill. The RDNA1 FA patch rebased cleanly:
  `avalon-fb78456b1-rdna1-fa.patch`.
- **Strata** needed three changes to run on the 5600M (`strata-rdna1-q4lite-iq2.patch`):
  - `rdna_gr.cu` / `rdna_mmvq.cu` used `__builtin_amdgcn_sdot4` with no gfx1010 branch (no dot1-insts): added a
    byte-wise fallback (the same sequence as Strata's own `dp4a_rdna1`).
  - IQ2_XS / IQ2_S added to the down-projection formats (`STRATA_D_FMTS`). Unsloth's IQ2_XS stores downs as
    IQ2_S, and the engine refused the file.
  - Built `-DSTRATA_OWN_CPU_QUANT=OFF`: Strata's own CPU IQ2_XS path ran at 1.5 GB/s (71 ms per round); ggml-cpu
    runs at 15 GB/s (7 ms).

  Conversion: `qwen4_split_gguf.py` writes a 12.5 GB trunk view, and `iq_pack.py --compat-bf16` writes a 0.8 GB pack.
  Output is coherent. Decode is still 5.3-8.0, because the GPU verify window takes 82-147 ms per round on RDNA1.
  The native pack requires `--spec >= 2`, and lookup drafts are accepted only 3-12% of the time.

## 7. Negative results

| what | result | why |
|---|---|---|
| `--moe-cache-mib 448 / 640` (upstream expert cache) | prefill 81-92 vs 175-291 without; decode 13.4-14.6 vs 13.9-17.8 | the cache steals the expert upload path; Qwen4's GPU-side cost, not CPU experts, dominates decode |
| `-t 6`, `-t 7` vs `-t 8` | decode 15.1-17.5 / 15.6-18.0 vs 17.7-18.3; same heat | fewer threads do not cool the shared heatpipe enough to matter |
| `GGML_VK_MAX_NODES_PER_SUBMIT` 30 / 300 vs 100 | first pass 30 looked +5%; interleaved repeat (30/100/30/100, stage SUB2): 30 = decode 11.5-19.8, 100 = 12.2-19.9, prefill equal; 300 no gain | submit granularity is not the limit; dispatch count is |
| `--n-cpu-moe 22` at 131k | 8164 MiB, decode 18.9-19.5 | at the VRAM edge; n20 at 131k spills (2k prefill 68-86, decode 13-14) |
| `--n-cpu-moe 40` (all experts on CPU) | device lost at load | not investigated |
| Avalon, Strata on HIP | see section 6 | - |
| MTP drafting | not retested | a 1.3x-9x loss on this box for every MoE tried (RESULTS.md); Qwen4's head is 2 GB Q8_0 |
| PR #33745 (fused Vulkan MoE kernels) | not tried | conflicts with #33412 and touches only the 16 GPU expert layers (~2.5 ms of 66) |

## 8. Open items

- **Root: restore the 35 W cap** (`t2smc` for kernel 7.2.15). Every number past 8k is set by heat.
  The junction-to-edge gap is ~15 C at 45 W, which also hints at tired thermal paste.
- **More dispatch fusion for qwen4exp on Vulkan.** About 1,600 tiny dispatches per token remain after the PRs:
  hc_pre + RMS_NORM_MUL, SIGMOID + MUL gates, CONCAT/CPY.
- **ub 2048 past ~115k**: device lost at 128k again (section 2). Same open item as 11-16.
- **Higher quants**: IQ2_S (14.0 GB) or IQ3_XXS (17.2 GB) would need more CPU expert layers and ~1-4 GB more disk.
  Disk has 4.6 GB free; the Strata trunk view (12.5 GB, `~/models/qwen4/strata/`) can be deleted to make room.
- **Campaign ended at 13:15, 3.5 h before the deadline.** Every lever left needs either root (power cap) or
  shader work (more qwen4exp fusions). More flag sweeps would stay inside the heat noise.

## 9. Reproduce

```
cd engine/campaign-2026-12-05-qwen4/harness
printf "FIT 24 22 20\nFU 24\nFUQ\nMC 24\nUB 24\nCX\nCX2\nSUB\nTH\nAV 24\nST\nL 24\nL0\n" > queue.txt && GOV_HI=88 GOV_LO=80 ./dq.sh
python3 report.py ../tables
```
Prompts are the 11-16 set (wikitext prefixes `p2k`..`p124k` plus three distinct ~2k prompts). Strata needs the
pre-tokenized `tok_*.txt` (made with `llama-tokenize --ids`).

## 10. Follow-up (16:20-17:15): updates, hardware telemetry, clock levers, drafters

**Updates checked 16:15.** Upstream llama.cpp has 7 new commits, none for Qwen4 text or RDNA1. PRs #33710, #33412, #33745, #33287, #33288 and #33170 are unchanged and still open. Avalon has nothing new. Strata only has packaging updates (Control 0.1.75.2).

**Telemetry** (`harness/telemetry.py`, 4 Hz, no root; stage TEL, fused build, n24, ub 2048):

| phase | GPU busy | server CPU | DMA engine | NVMe read | VRAM | RAM available |
|---|---|---|---|---|---|---|
| prefill 2k-8k | 82-97 % | 0.4-1.1 cores | 0 % | 6-23 MB/s | 7.82-7.86 GB | 6.2-6.8 GB |
| decode | 56-61 % | 6.2-6.7 cores | 0 % | 0.3-4 MB/s | 7.84-7.97 GB | 6.1-6.7 GB |

- PCIe stays at Gen3 x8 at the root port (GPU side 8.0 GT/s x8 DPM state 1) and never downshifts.
- Uploads run on the compute queue, never on the DMA engine.
- HBM drops to 316 MHz in ~19 % of GPU-busy samples.
- The SSD is not a factor; the n-gram table costs <1 MB/s during decode.
- Decode alternates between CPU (experts) and GPU, and neither saturates.

**Clock levers** (stage CLK, one session each, bracketed by two auto sessions):

| config | 3 prompts x256 decode | 2k pp/tg | 8k pp/tg |
|---|---|---|---|
| auto (x2) | 12.7-18.1 | 195-215 / 18.2-18.5 | 213-222 / 18.1-18.4 |
| HBM pinned 770 MHz (LACT) | 12.8-17.6 | 197 / 18.2 | 222 / 18.2 |
| **performance level high (LACT)** | **15.0-22.0** | 217 / 18.7 | 216 / **25.6** |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` | 12.5-17.3 | 215 / 17.5 | 212 / 17.1 |

Perf level high was confirmed in stage SPEC2: no-drafter chat ran 12.1-24.5 vs 10.0-18.2 at auto.

**Drafters** (stages SPEC, SPEC2; chat, thinking off, temperature 0, 256 tokens, x2; `--n-cpu-moe 25 -ub 1024 -c 32768`).
`edit` = return a 60-line file with one rename; `summary`; `prose`.

| drafter | edit | summary | prose | accepted |
|---|---|---|---|---|
| none (x2) | 12.1-18.2 | 10.0-14.8 | 10.3-11.5 | - |
| ngram-simple | 32.7-34.4 | 10.5-15.9 | 10.6-11.2 | edit 86 % |
| ngram-mod | 29.2-44.8 | 17.3 | 10.8-11.0 | edit 76-86 % |
| ngram-suffix (PR #33352, `~/llama.cpp-q4s`) | 39.7-62.7 | 15.3-17.7 | 10.2-11.2 | edit 97-100 % |
| MTP 1 | 21.1-23.3 | 15.4-17.7 | 13.6-13.7 | 74-100 % |
| **MTP 2** | 22.4-24.7 | **17.6-20.5** | **14.0-15.4** | 56-88 % |
| MTP 3 | 20.6-22.7 | 13.3-15.1 | 11.5-12.0 | 41-67 % |
| suffix + MTP 2 | 36.2-61.7 | 12.6-20.2 | 11.9-13.4 | - |
| **suffix + MTP 2, perf high** | **40.8-65.7** | 13.9-21.4 | 13.7-14.4 | - |

- **Output check.** The edit is byte-identical under every drafter. Suffix and ngram-mod also give byte-identical summary and prose. MTP (and ngram-simple on the summary) takes a different but accurate path; the summaries were read side by side.
- **MTP now wins on this box.** It was a 1.3-9x loss before. Qwen4's decode is GPU-dispatch-bound, so verifying 2-3 tokens costs little more than one.
- **Recommendation.**
  - Chat: `--spec-type draft-mtp --spec-draft-n-max 2`.
  - Code and agents: the suffix PR build with `--spec-type ngram-suffix,draft-mtp --spec-draft-n-max 2`.
  - Both: perf level high via LACT.
  - The combo's summary rep 2 was weaker (121 of 359 drafts accepted, 12.6 tok/s). The shared suffix history replays the previous answer, so for repeated identical requests consider `--spec-ngram-suffix-shared 0`.
- **Not measured:** MTP with `-ub 2048` at 131k context.

Artifact: `qwen4-5600m.html` (published).

## 11. Follow-up (18:50-20:30): DFlash2, more Vulkan PRs, RDNA1 levers

New worktrees, all local:
- `~/llama.cpp-q4d` (branch `q4-dflash`): q4-suffix + PR #33695 (Qwen4 hidden-state capture for DFlash2).
- `~/llama.cpp-q4m` (branch `q4-moe`): q4-dflash + PRs #33170 (topk_moe) and #33745 (fused MoE gate+up / down+sum; merge conflicts with #33412 resolved), plus an opt-in `GGML_VK_MMVID_DENSITY=1` gate ported from #27332.

Drafter: `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF` Q8_0 (431 MB, sha256 7a6e254e…), a conversion of RadixArk's 5-layer, block-8 DFlash2 for Qwen4-35B-A3B.
Same chat prompts as section 10. Settings: `--n-cpu-moe 26` to make room for the drafter, `-ub 1024 -c 32768`, perf level auto.

| drafter (build q4d) | edit | summary | prose | drafts accepted |
|---|---|---|---|---|
| none (x2) | 15.4-18.2 | 10.3-16.9 | 11.4-12.6 | - |
| MTP 2 (x2) | 21.5-24.4 | 17.0-19.9 | 13.4-14.8 | 60-86 % |
| DFlash2 n 3 | 26.1-29.1 | 19.5-19.7 | 12.3-13.2 | edit 99 %, prose 39 % |
| DFlash2 n 5 | 25.3-32.4 | 17.0-18.3 | 10.3-10.6 | edit 97 %, prose 29 % |
| DFlash2 n 7 | 24.4-32.3 | 13.2-14.3 | 8.5-8.8 | edit 92 %, prose 21 % |
| DFlash2 n 5, p-min 0.3 | 28.9-32.9 | 17.5-19.1 | 9.8-11.1 | |
| **DFlash2 n 5, p-min 0.6** | **28.2-33.0** | 17.4-18.7 | **14.3** | edit 100 %, prose 68 % |
| DFlash2 n 7, p-min 0.6 | 23.6-33.1 | 17.0-18.6 | 14.0-14.5 | |
| suffix + DFlash2 n 5 | 39.7-62.1 | 13.8-18.2 | 7.9-11.2 | |
| MTP + DFlash2 | fails: `failed to create MTP context` (MTP with an external draft model is not supported yet; see draft PR #27897) | | | |

- **DFlash2 works on RDNA1.** With the selector cutoff `--spec-draft-p-min 0.6` it is the best single drafter: edits +35 % over MTP 2, prose equal, summaries ~5 % lower.
- **The cutoff matters.** Without it, prose drafts get rejected (21-39 % accepted) and long drafts lose to no drafter.
- **Output.** The edit is byte-identical under every drafter. Summary and prose take different but accurate wording, as with MTP.
- **Code and agents.** suffix + DFlash2 ties suffix + MTP 2 on edits. The suffix drafter does the copying either way.

**Vulkan MoE PRs (stage MOE, decode-only, n24 ub2048 131k, alternating x2):** q4d 14.1-18.6 vs q4m 14.9-17.8 decode. No change.
- Qwen4 stores gate and up as separate tensors, so the fusion pattern can match.
- With `--n-cpu-moe 24`, only 16 layers run their experts on the GPU, saving ~32 of ~2,270 dispatches per token.

**Density gate (#27332, stage DEN, suffix drafter x2 each):** edit 38.4-63.2 off vs 40.1-62.7 on. No change.
- Verify batches of 16-64 tokens are limited by the CPU expert layers, not by the GPU mat-vec choice.

**RADV wave32 compute (`RADV_PERFTEST=cswave32`, stage RADV):** decode 14.2-18.6 vs 14.2-17.7 default. No change.
- Two default-config requests were killed by the 103 °C junction watchdog. That is thermal, not a crash (see fans below).

**KV cache type (stage KV, 40k context, n24 ub2048; decode unchanged at 15-18):**

| KV | 8k pp | 32k pp | VRAM |
|---|---|---|---|
| q4_0 (x2) | 298-308 | 195-226 | 7.22 GB |
| **q8_0** | 323 | **251** | 7.47 GB |
| f16 | 427 | 257 | 7.93 GB |

**KV2, 64k context** (warm-up request first; q8_0 x2, f16 x2):

| KV | 8k pp | 32k pp | decode | VRAM |
|---|---|---|---|---|
| q4_0 | 320 | 227 | 16.5-17.5 | 7.47 GB |
| **q8_0** | **338-339** | **245-254** | 16.6-18.0 | 7.87 GB |
| f16 | 102 | 87-94 | 10.9-13.6 | 7.85 GB, spills |

- **q8_0 is a free +6-12 % on prefill** up to 64k, and it is higher precision than q4_0, so no quality cost.
- At 131k it needs about another 0.8 GB, so use `--n-cpu-moe 25-26` there. That combination is untested.
- f16 only fits to about 40k.

**Skipped:**
- #27973 (fuse the GDN state write into the cache) targets an older ggml-vulkan layout and would need a hand port. It saves 30 dispatches per token (~1 %).
- #24720 (command-buffer reuse) is a June prototype; its author measured no gain.

**Found: the GPU-aware fan daemon is not working.**
- `t2fan-gpu.service` logs `Permission denied` every 2 s since boot. Neither SMC driver is loaded: `t2smc` is not built for this kernel, and `applesmc.ko` ships with the kernel but was never loaded.
- So the fans run on firmware auto and do not follow the Radeon junction, which reached 103 °C in this session.
- Fix (root):
  - `sudo modprobe applesmc && sudo systemctl restart t2fan-gpu`
  - to keep it across reboots: `echo applesmc | sudo tee /etc/modules-load.d/applesmc.conf`
- Then optionally set `MODE=full` in `/etc/t2fan-gpu.conf` while benchmarking.
- This is the cheapest likely gain left: the thermal governor pauses decode, and the clock-level test showed +10-40 % when the GPU holds its clocks.

**Updated recommendation:**
- Chat: `--spec-type draft-dflash2 -md Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-draft-n-max 5 --spec-draft-p-min 0.6` (build q4d), or MTP 2 when VRAM is tight.
- Code: keep `ngram-suffix` in front.
- Long prompts: `-ctk q8_0 -ctv q8_0` up to 64k.

## 12. Follow-up (2026-12-08 evening): the nine remaining ideas, measured

Baseline for this round: q4r + `GGML_VK_MMV_SMALLK` + graph replay + async split-input reads + `LLAMA_KV_EDGE`, fans on (t2smc
working since Dec 07), perf level high, kernel 7.3.4. Reproduced: decode 27.7-29.6 tok/s on the RD prompts, 28.3 at 8k
(`ALLBASE`). Harness stages `ALLBASE/ALLFIT/ALLPROF/ALLQ2KQ/ALLUB64/ALLRPLD/ALLCOMBO/ALLCAP/ALLCACHE/ALLFIT2/ALLQ2K/
ALLUB64B/ALLRPLD2/ALLHCG9/ALLCACHE2` in `harness/stages.py`; rows in `harness/results.csv`.

1. **More tiny-op fusion - histogram says the epilogue well is dry.** Per-op decode profile on the best config
   (`ALLPROF`, 47 tokens): 1,522 dispatches/token (was 2,270 pre-fusion), 18.31 ms GPU/token under the logger.
   Top shares: q5_K GDN in-proj 1,952 us (263 GB/s), q6_K hc-up (k=256) 1,400 us (97 GB/s), lm_head 1,208 us (345 GB/s),
   q6_K m2048k4096 1,120 us (243 GB/s). The chains are already fused (`MUL_MAT+SCALE+[SILU]`, `MUL_MAT+[ADD+SOFTPLUS+MUL]`,
   `SSM_CONV+SILU`, `RMS_NORM+MUL`, `UNARY+SCALE SIGMOID`); `GGML_VK_HC_POST_GATE_FIRST` re-measured with replay on
   (`ALLHCG9`, off/on/on/off): RD decode means 30.2 off vs 29.7 on - a wash. What dispatch overhead remains sits in
   already-fused 2-op kernels (RMS_NORM+MUL 124x/token at ~6 us) and CPYs; going further needs prologue fusion
   (norm-into-matvec), a new shader feature, for an estimated 1-3%. Not built.
2. **CPU-layer experts requantized to Q2_K - speed yes, quality no.** A mixed GGUF was built by splicing the UD-IQ2_XS
   shard at the byte level (header patched in place) and converting only blk.0-23 `*_exps` tensors IQ2_XS/IQ2_S -> Q2_K
   with ggml's own row functions (72 tensors; everything else byte-identical;
   `~/models/qwen4q2k/`). Same-session A/B (`ALLQ2K`, 2 rounds mirrored): decode **+12-17%** (RD prompts 31.0-35.6 vs
   29.3-30.9; 8k 32.1-34.1 vs 29.0-30.0), prefill **-7-13%**, code check 6/6 both. But perplexity (`ALLQ2KQ`):
   prose 5.8325 vs 5.6509 (+3.2%), docs 3.3490 vs 3.2803 (+2.1%), code 1.5673 vs 1.5434 (+1.5%) - over the gate, so
   **not adopted**. (Absolute PPLs differ from section 1 because shard 2 is now the GSQ Q8_0 n-gram table from the
   Dec 07 symlink; the comparison above is same-session.) The recovery path is an imatrix-weighted requant of the
   same tensors; it needs `llama-imatrix` built and ~14 GB of disk (5.9 GB free after this file).
3. **Replay coverage for drafter verify graphs - already covered.** `GGML_VK_REC_TIMING` steady state (`ALLRPLD2`):
   plain 0.043 ms/graph, MTP-2 ~0.054, DFlash2 ~0.050, all labelled replayed - about 0.5 ms per generated token under
   drafters vs 1.2 ms plain. Verify-shape bucketing would buy <1%. Closed without a build.
4. **n23 at 131k - closed negative in both variants.** ub2048: loads at 8,098 MiB but prefill collapses to 102-105 and
   decode 15.4-17.6 (the full-VRAM spill). ub1024 (`ALLFIT2`): prefill recovers (340-351) but decode is *worse* than the
   n24 control at the same context (19.5 at 8k vs 25.8, 8,167 MiB used). n24 stays.
5. **ub2048 at depth - ring timeout on this kernel; ub256 is the recipe.** A 64k prompt at ctx 131072 dies with
   `radv/amdgpu: The CS has been cancelled` (device lost, junction 95-97 C): ub2048 at 16,384 tokens in, ub1024 at
   54,272, and replay-off ub2048 also dies (replay exonerated). Replay on with **ub256 finishes: 134.4 prefill /
   20.0 decode**. On kernel 7.3.4 use `-ub 256` for prompts past ~32k (Dec 05's ub2048-at-64k success was on 7.2.15;
   the EDGE q8 KV layers were on in every arm here and were not isolated).
6. **MTP + external draft combo - PR applied, both-active decode broken upstream of it.** Cherry-pick of PR #27897
   (separate MTP/external draft contexts) onto q4r (`~/llama.cpp-q4x`, branch `q4-spec-combo`, b2b9bcf4f) builds and
   loads, but the first decode fails: the MTP catch-up `process()` sees its context KV at position 848 against a batch
   starting at 846 (`llama_process(ctx_dft) head=0 failed`). The PR preserves the contexts but does not synchronize
   their process passes; its upstream test only covers the degrade-only case (target without MTP layers). Singles on
   q4x with replay: MTP-2 edit 34.8/38.2, summary 30.3/31.1, prose 26.5/26.1; DFlash2-p0.6 edit 38.1/45.0,
   summary 24.9/28.6, prose 21.9/23.0. Fenced pending an upstream process-sync fix; q4x is not adopted.
7. **128-byte-aligned repack - fenced by arithmetic, not built.** From the same histogram: dense GEMVs already run
   62-88% of HBM peak; the low-bandwidth ops are the GPU trellis expert mat-vec-ids (45-96 GB/s), which are
   lookup-ALU-bound (the CPU-side finding of section 11/IDEAS) and only 8% of GPU time. Block straddle is not their wall.
8. **Cap ladder - the cap is still not writable.** `power1_cap_min == power1_cap_max == 50 W` on kernel 7.3.4 despite
   t2smc being loaded (fans work); `t2-zone-power` is inactive. The 35/40/50 W arms (`ALLCAP`) are therefore three
   replicates at 50 W: 32k prefill 313-329, decode 22.1-23.4, junction 96-97 C. An SMC-following governor through
   LACT is blocked by the same range. Repasting (the ~15 C junction-edge gap) remains the human-only item.
9. **Prompt-cache persistence - works, adopt as config.** Intra-session (`ALLCACHE`, `--cache-reuse 256`): 8k prompt
   17,750 ms cold -> 152 ms warm (prompt_n=4); shared-prefix variant processes only the new half (8,273 ms, 3,827 tokens).
   Cross-restart (`ALLCACHE2`): with `--slot-save-path DIR`, `POST /slots/0?action=save` with body `{"filename": ...}`
   saves 262 MB in 98 ms; a fresh server `action=restore` (109 ms) then answers the same 8k prompt in 550 ms vs
   17,727 ms cold. For the app: save the slot after the system-prompt/RAG warmup, restore at launch.

**Net of the round:** adopted - the ub256 depth recipe (5) and the cache config (9), both launch-time only. Measured
and not adopted: the Q2_K-CPU mixed file (2, quality gate), n23 (4), combo build (6, upstream fence). Closed by
measurement: fusion headroom (1), replay padding (3), repack (7), cap ladder (8, driver fence).

## 13. Follow-up (2026-12-08 evening): the Dec-07 updated MTP head

Unsloth published an updated MTP head on Dec 07 (acceptance draft-2 0.49 -> 0.68, draft-3 0.16 -> 0.54, mean accepted
length 2.51 -> 3.07 on their B200 table) both as separate GGUFs (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, downloaded here)
and graftable into downloaded files (`MTP/graft_mtp.py`, sha-verified in-place patch of the blk.40 range).

- **External Q8_0 head on q4r (`ALLNEWMTP`): no win.** Acceptance identical to the built-in head (edit 170/170,
  summary 124/180 both) but decode 15-20% slower (edit 29.0/31.6 vs 33.8/38.8; summary 24.4-24.7 vs 30.1-30.8) -
  the separate draft context costs more per draft step than it saves. At n-max 3 the same pattern (new3 prose
  18.8-19.2 vs builtin3 23.1-23.9, acceptance 0.45 vs 0.47). Not used; the file stays at `~/models/qwen4/` (2.0 GB,
  re-downloadable).
- **Graft: already up to date.** `graft_mtp.py` ran against our UD-IQ2_XS shard 1 and reported it byte-identical to
  the current main revision - the shard was re-downloaded on Dec 08, after the Dec 07 update, so the built-in head
  measured all along in sections 10-12 *is* the updated head (built-in summary acceptance 124/180 = 0.69 at n-max 2
  matches Unsloth's updated column). Nothing to patch, nothing to adopt - the gain is already in the baseline.

## 14. Follow-up (2026-12-08 late): depth isolation, imatrix v3, cap diagnosis, app persistence

1. **Depth recipe refined (`ALLDEPTH`): the EDGE q8 KV layers are the ring-timeout trigger.** 64k prompt at ctx 131072
   with `LLAMA_KV_EDGE` off and ub2048 *finishes* (233.4 prefill), where EDGE-on died at ub2048 and ub1024 and
   replay-off also died. And ub256 with EDGE on completes a 124k prompt (123.9 prefill / 17.9 decode). Recipes on
   kernel 7.3.4: prompts to ~64k use ub2048 with EDGE off; past that use ub256. (The EDGE-off decode at 64k depth
   reads 10.35 tok/s - attention over 62k cached tokens plus governor pauses inside the decode window.)
2. **Imatrix-weighted Q2_K CPU experts (v3): gate passes, decode +10-12%.** Two attempts: (a) full-file
   `llama-quantize` with Unsloth's imatrix failed catastrophically (+129% PPL) because stock IQ2_XS rules requantize
   434 tensors UD keeps at Q8_0/Q6_K down to IQ2_XS - not a viable path for UD mixed files. (b) The clean splice
   with a weighted quantizer: `quantize_row_q2_K_impl` copied verbatim from ggml-quants.c, fed per-expert imatrix
   weights (`in_sum2/counts` from `imatrix_unsloth.gguf`), everything except blk0-23 experts byte-identical
   (`harness/mixed_gguf3.py`, `harness/iq2_to_q2kw2.c`). Quality vs original (same session): prose 5.7570 vs 5.6763
   (+1.42%), docs 3.3168 vs 3.2843 (+0.99%), code 1.5573 vs 1.5436 (+0.89%), code check 6/6 - **passes**.
   Speed (`ALLQ2KV3`, mirrored): decode +10-12% (RD prompts 32.7-35.7 vs 29.4-31.3; 8k 32.3-33.0 vs 28.7-29.4),
   prefill -7-10%. **Adopted for decode-heavy use**: `~/models/qwen4q2k3/Qwen4-35B-A3B-MIX3-Q2KCPU-00001-of-00002.gguf`
   (shard 2 = UD's own). Two splice bugs found en route, both now in the scripts: parallel temp files must not live
   on the 7.8 GB tmpfs, and IQ2_S blocks are 82 bytes (IQ2_XS 74), not 84/66 as first assumed. Also restored UD's
   own IQ4_NL PLE shard 2 (the GSQ Q8_0 PLE it replaced measured neutral: 5.651 vs 5.676 prose) and deleted the
   21 GB GSQ file.
3. **Cap daemon diagnosis: boot-ordering skip, needs sudo.** `t2-zonepower` is enabled but its
   `ConditionPathExists=/sys/module/t2smc` is evaluated before the module loads, so systemd skips it every boot
   (journal confirms). Non-interactive start is polkit-denied and there is no passwordless sudo here; LACT accepts
   `set_power_cap` but the sysfs cap never leaves 50 W (SMC/driver pin). To run it:
   `sudo systemctl start t2-zonepower`, and to make it stick remove the condition (drop-in:
   `systemctl edit t2-zonepower` with an empty `ConditionPathExists=` line - `Restart=on-failure` already retries).
   Note the drop-in also forces fixed `--dgpu-cap-w 40` mode, which will fight harness LACT writes (section 11's
   two-writer caution); the SMC-following mode needs that flag dropped too.
4. **app/rust-core slot persistence.** `start_server` now passes `-np 1` and `--slot-save-path <app-support>/slots`
   (probed via `--help` first, so older llama-server builds without the flag still start);
   `warm_up_default_system` restores the persisted slot 0 (`system-slot.bin`) when present and skips the warm-up
   completion, otherwise warms up as before and saves. Compile status: `cargo build` succeeded on this box once
   crates.io DNS recovered (18 s, clean); the Mac build should be identical (portable code), still worth one
   confirm there.

## 15. Follow-up (2026-12-08 late): rebase + combo fix (item 6)

**Rebase.** q4r's stack was ported onto current upstream master (`0a59041a3`, ~100 commits past the Dec-05 base) in
`~/llama.cpp-q4base` (branch `q4-rebase`): density gate, KV_EDGE, matvec tuning + HC_POST_GATE_FIRST, SCHED_TIMING,
SMALLK, graph replay + async-get, and suffix drafting (b40c693e9) cherry-picked cleanly; PR #33412 (generated
epilogue fusion) cherry-picked with one shader conflict (upstream's new floor/ceil ops duplicated in
`unary_ops.glsl` - dropped the copies in unary.comp); the hc_post_sigmoid_gate pattern/helpers ported from q4r
(upstream lacks them). Skipped as upstream-present or measured-null: #33710, #33745, #33170, #33698, hexagon.
Plain sanity (`ALLBASE2`): decode 29.2-31.2 tok/s matches q4r's 27.7-29.6, but prefill at 2k/8k prompts reads
300/330 vs q4r's 471/429 - an upstream delta in the intervening ~100 commits (fused-QKV fix 218c576c8 is a suspect),
unisolated. q4r stays the prefill reference; q4base is the tree to carry forward once that is understood.

**Combo fix (the section-12 fence, now fixed).** Root cause, traced: with PR #27897's separate `ctx_mtp`, the
server's post-verify cleanup (checkpoint load + `seq_rm`) only ever cleans `ctx_dft`; the MTP context keeps the
draft-region KV written by `draft()`, so the next MTP `process()` catch-up re-feeds positions 33..35 into a KV
already ending at 35. Fix (13 lines, `common/speculative.cpp`): in MTP `process()`, `seq_rm` the draft context
from this batch's first position before catch-up - a no-op on the single-drafter path where the server already
cleaned the same context. Validated on q4base (`ALLCOMBO2`): combo3/combo5 run to completion (previously HTTP 500
on every request), single-MTP numbers unchanged (edit 34.5/38.7, summary 30.1/30.8, prose 25.4/26.1). The combo
itself shows no stacking gain - impls are tried in priority order (ngram > MTP > DFlash2), so combo ≈ MTP with
DFlash2 fallback, slightly slower than MTP-2 alone on summary/prose. (DFlash2 alone also reads lower on this tree -
edit acceptance 163/229 vs 211/213 on q4x - an upstream DFlash2 delta, separate from the fix.) Worktree
`~/llama.cpp-q4x` has the same fix uncommitted; the canonical copy is q4-rebase commit 87e0394bc.

**Prologue fusion: fenced on arithmetic.** RMS_NORM+MUL is already one dispatch (124/token at ~6 us);
folding it into the following matvec saves at most ~0.7 ms/token (~2%) and requires a new matvec shader variant
with a norm prologue (row norms recomputed per workgroup or a persistent scale buffer). Days of shader work and
correctness risk for ~2% - not built. If item 6 is revisited, the combo fix above is the upstreamable piece.

## 16. Follow-up (2026-12-08 late): prefill-regression verdict, depth recipe extended, outside-box round

**q4base prefill "regression" - retracted (was thermal, not replay, not upstream).** `ALLBASE2B` (replay off)
read 471.7/427.9 at 2k/8k, matching q4r - but its late prompts also had 0 governor pauses against `ALLBASE2`'s
3/7 s at JCT 97 after 768 decode tokens of warmup, so the first isolation was confounded. The mirrored
`ALLBASE2C` (on/off/off/on, cooled each arm, 2k/8k only) settles it: at 2k with 0 pauses in every arm,
replay-on reads 436.4/436.7 vs replay-off 424.4/432.2 - on is equal or ahead. At 8k the spread tracks pause
seconds exactly (on 429.9 @0 s, 380.5 @3 s; off 322.1 @7 s, 304.6 @9 s; the off arms also ran during a
concurrent CPU build, when `cool()` needed 930 s twice). Section 15's "upstream delta" suspicion is withdrawn:
q4base prefill matches q4r when the card is cool and unpaused (2k 436-472, 8k 428-430). Replay stays on.

**Depth recipes finalized (`ALLDEPTH2`, `ALLQ8KV`).**
- ub2048 with EDGE off finishes a 124k prompt, not just 64k: 130.3 prefill (vs ub256 EDGE-on 123.9); its 4.59
  decode is pause-corrupted (61 paused s inside 32 tokens) and not a recipe property. On kernel 7.3.4 the
  ring-timeout rule is now simply: EDGE off + ub2048 to ~124k; ub256 remains the fallback.
- q8_0 KV (no EDGE) at ctx 131072, n27/ub1024: loads (7,825 MiB) and finishes 8k (354.8 pp), but device-lost
  at ~29.7k tokens into a 32k prompt - the same ring timeout. q8 KV is dead at 131k depth; keep q4_0 + EDGE
  there, q8 only at <=64k context (section 11).

**Outside box 1: TQ2_0 CPU experts - kernel yes, quality no.** `mt.c` method on q4base libs (cpu-docs):
TQ2_0 vec_dot runs 31.1 GB/s at 8 threads vs Q2_K's 30.8 - RAM-bound equal - but its row is 528 B vs 672 B
per 2048 elements, so a TQ2_0 expert set would read ~156 MB/token (~5.0 ms) vs v3's ~198 MB (~6.4 ms) and the
IQ original's ~206 MB (~11.2 ms). A weighted splice v4 was built (`harness/iq2_to_tq2w.c`: per-256-block
ternary scale chosen to minimize imatrix-weighted MSE by alternating assignment/optimal-scale steps from five
initial scales; `harness/mixed_gguf4.py`, 72 tensors, blk0-23 experts only, 12.1 GB). The gate fails by an
order of magnitude: prose 6.8973 vs 5.6763 (+21.5%), docs 3.9235 vs 3.2843 (+19.5%), code 1.6377 vs 1.5436
(+6.1%), same session; code check 6/6 and code-check decode was ~28% faster than the IQ original, so the
speed is real and irrelevant. One scale per 256 ternary values is too lossy next to Q2_K's sixteen subblock
scale/min pairs, even with an optimal weighted scale. **Not adopted; v4 file deleted.** v3 (weighted Q2_K)
remains the adopted decode-heavy file.

**Outside box 2: coopmat/MFMA for prefill GEMMs - driver dead end.** RADV's loader answers a
16x16x16 cooperative-matrix shape query (including f16->f32) on the 5600M, but the feature itself is not
present: `vkGetPhysicalDeviceFeatures2` reports `cooperativeMatrix=0`, device creation with it fails
`VK_ERROR_FEATURE_NOT_PRESENT`, the 5600M section of `vulkaninfo` has no cooperative-matrix extension or
feature (the ones in a full dump belong to llvmpipe), and ggml logs `matrix cores: none` for the card in
both trees. There is no force-enable env (`GGML_VK_DISABLE_COOPMAT` only disables). Using Navi 12's MFMA
needs RADV feature enablement plus ggml gating work - not a flag. Prefill stays on the MMQ path.

**Net:** production config unchanged (q4r or q4base - now known prefill-equal - with v3 for decode-heavy use,
replay on, EDGE on to 64k / EDGE-off ub2048 past it). The two outside-box candidates both measured out: one
quality-gated, one driver-gated.

## 17. Follow-up (2026-12-09): upstream rebase + candidate PR tests

**Rebase.** q4base was rebased from `0a59041a3` onto current master `3a4d30417` (36 commits; the only ones
touching this stack: #33710 hc_post sigmoid-gate fusion merged, #33170 topk_moe, #33963 moe-cache in-graph
rework, #33256 split host copies). The local hc_post_sigmoid_gate port (7a3be9169) was dropped - upstream
#33710 landed identical pattern/edges/can_fuse helpers. One conflict only, in the #33412/#33710 graph-code
intersection, resolved per section 3 (fused_hc_post_gate branch first, then the `&& !ctx->epilogue` guard).
New tip `37b44ca76`; pre-rebase tip preserved as `q4-rebase-backup-dec08`. Baseline (`ALLUP0`, RD + 2k/8k/32k):
decode 30.3-31.3 tok/s clean - matches or beats q4r's best; late prefill again pause-limited. PRs we carry are
still open upstream (#33412 updated today but conflicted, #33745, #27897 untouched since Nov 16, #33352 and
#27332 mergeable, #27973 stale) - all remain local cherry-picks.

**Candidate PRs tested, all neutral-to-negative - none adopted** (picks preserved on branch
`q4-rebase-testarms`, dropped from `q4-rebase`):
- **#34153 + #28507** (scalar flash_attn optimization + shmem staging for discrete RDNA, `ALLUPFA`): RD decode
  29.9-31.7 vs baseline 30.3-31.3; prefill within pause noise (32k 276.5 @36 paused s vs 273.8 @32 s). No gain -
  attention is not the bottleneck even on the scalar path at these sizes.
- **#34104** (LOAD_VEC_A=8 packed16 dequant for IQ3_S/IQ3_XXS, `ALLUPLOAD`): RD decode 30.2-31.6, 32k 271.1 -
  identical to baseline. The GPU-side IQ3_XXS down matvec (only 16 layers) is not measurable here.
- **moe-cache retest** (new in-graph impl from #33963, `--moe-cache-mib 512`, interleaved off/on/on/off,
  `ALLMOE2`): the old prefill collapse is *fixed* (2k 439.9 off vs 441.3/442.5 on; 8k 437.5 vs 444.6/444.7,
  all paused=0) - but decode drops a consistent ~10% (2k tg 25.3 -> 22.6/22.8, 8k tg 28.9 -> 25.9/25.5, and
  the final off arm recovers exactly), at +512 MiB VRAM. Still not adopted; the section-7 verdict stands on
  decode grounds.

**Net:** q4base is now current-master-based with all local features intact; nothing from the candidate round
survives measurement. Not tested (deferred): #34011 upstream command-buffer reuse (vs our replay), #33912
FP8 KV, #33537/#33879 DFlash fixes. Production recommendation unchanged from section 16.

## 18. Follow-up (2026-12-09): exposing MFMA - AMDVLK coopmat works, and is slow

Section 16 closed coopmat as a driver dead end *on RADV*. The follow-up asked whether the RDNA1 MFMA
instructions themselves are reachable another way. They are - through AMD's proprietary ICD.

**Why RADV can never do it.** Mesa main gates the feature in one line
(`radv_cooperative_matrix_enabled`: `gfx_level >= GFX11 && !use_llvm`, src/amd/vulkan/radv_physical_device.c) -
AMD/Navi 12 is GFX10, and there is no env override. The 16x16x16 shapes the loader answers for this card are
the generic table, not a support promise.

**The AMDVLK route.** The prebuilt `amdvlk-2025.Q2.1.x86_64.rpm` from GPUOpen-Drivers/AMDVLK releases was
extracted (not installed) to `~/amdvlk-probe/` with its ICD json pointed at the local `amdvlk64.so`, selected
via `VK_ICD_FILENAMES`. Probe on the 5600M: `cooperativeMatrix=1`, device creation with the feature succeeds,
and the shape table includes 16x16x16 f16xf16->f32 (subgroup scope) - exactly what ggml's cm1 kernels need.
Two ggml-side changes were required: none for the driver dance (AMDVLK enumerates the card as device 0 under
a single-ICD loader), but ggml's own gate (`ggml_vk_khr_cooperative_matrix_support`) allowed AMD-open-source
drivers only on RDNA3/4 (the Windows proprietary driver reports support everywhere, hence the gate). Local
patch `bbe0fefb3` on q4-rebase allows RDNA1/2 for `eAmdOpenSource` only; inert under RADV. Result:
`matrix cores: KHR_coopmat`, and **test-backend-ops MUL_MAT passes 6966/6966 on Vulkan0 under AMDVLK** -
LLPC lowers the coopmat shaders to RDNA1 MFMA (K=16 decomposed into K=4 MFMA sequences) *correctly*.

**Performance: decisively negative (`ALLCM0` vs the `ALLUP0` RADV baseline, same reqs).** Prefill 60-80 tok/s
vs 396-453 (~6x slower), decode 15.4-17.5 vs 30.3-31.3 tok/s (~1.8x slower - matvec costlier too, LLPC vs ACO
codegen generally), junction pegged at 100 C with long governor pauses, and the 32k prompt device-lost at
20,480 tokens. Contributing factors visible in the device line: AMDVLK reports 32 KiB shared memory vs RADV's
64 KiB, forcing smaller tiles; ggml's coopmat tile choices assume RDNA3-class shapes.

**Verdict:** the MFMA path is *exposed and correct* via AMDVLK + the gate patch (kept in q4base; the probe
tree stays at `~/amdvlk-probe/`, harness stage `ALLCM0`), but at current tuning it is a 2-6x pessimization
and thermally untenable. Not adopted for serving; RADV remains the driver. Making MFMA pay here would need
RDNA1-shaped coopmat tiles (K=4 MFMA-native) in ggml - a research project whose starting point is now
measured, not conjectured.

## 19. Follow-up (2026-12-09): AMDVLK tuning campaign - split path recovers prefill, thermals foreclose

A tuning campaign on the section-18 path (AMDVLK/LLPC): isolate, attribute per-op, then split the coopmat
usage by op class. ~1.5 h of the requested 7 h budget was spent; the remaining ideas all sit under hard
ceilings measured below, and the campaign stopped at the thermals rather than re-measuring them.

**Isolation (`ALLCM1`, AMDVLK scalar):** prefill 187-256 pp, decode 15.6-16.1 tok/s - i.e. LLPC generally
runs ggml's shaders at ~55% of ACO/RADV speed on this card, and device-lost at the 8k prompt. Coopmat decode
was the same 15-17, so the decode gap is LLPC codegen, not coopmat.

**Attribution (perf-logger profiles, same 2,021-token workload; GPU ms):**

| op | RADV | AMDVLK scalar | AMDVLK coopmat |
|---|---|---|---|
| total | 3,816 | 7,684 | 19,593 |
| MUL_MAT | 1,466 | 2,039 | 11,308 (5.5x scalar) |
| MUL_MAT_ID | 1,105 | 1,166 | 5,283 (4.5x) |
| FLASH_ATTN_EXT | 181 | 2,197 | 618 (3.5x *faster* than scalar) |
| MUL_MAT_VEC (decode) | 327 | 524 | 509 |

ggml's cm1 matmul kernels under LLPC on RDNA1 are catastrophic (K=16 coopmat decomposed to K=4 MFMA with
layout conversions; 32 KiB shmem forces the medium tile at ~26.6 KiB + LUT, one workgroup resident), while
cm1 FLASH_ATTN is a genuine win over LLPC's scalar FA (which is 12x RADV). Upstream context: ggml already
knows AMD's proprietary driver had a "large tile much slower than medium" bug (#31587, fixed Adrenalin
26.10.1); on Linux AMDVLK the large tile here is shmem-disabled anyway. No LLPC-side mfma tuning env exists
(`amdgpu-mfma-padding-ratio` is a compile-time LLVM opt; strings-mined).

**Split patch (q4-rebase `19e5fef64`):** `coopmat_mm_support` split from `coopmat_support`, env
`GGML_VK_DISABLE_COOPMAT_MM=1` keeps scalar MUL_MAT/MUL_MAT_ID pipelines with coopmat FA retained (all MM
tuning/shmem sites follow the MM flag; FA sites untouched; inert under RADV). Spot correctness passed.
**`ALLCM5` (split):** early prefill 329/367 pp - recovers most of the coopmat damage and beats scalar-AMDVLK
by ~50% (the FA win), i.e. ~85% of RADV's early prefill; decode unchanged ~17 tok/s (LLPC vec ceiling);
32k prompt still device-lost.

**Depth/stability variants (`ALLCM6` EDGE-off, `ALLCM7` EDGE-off + ub1024):** neither helps - both die by
harness watchdog at JCT 102 C within three prompts (LLPC's inefficiency turns into sustained power the
chassis cannot shed; RADV sessions peak at 97-99 C and survive). AMDVLK also device-lost at 8k scalar and
32k split where RADV completes the same sessions.

**Verdict:** MFMA execution via AMDVLK is proven correct and, split-tuned, prefill-competitive-ish (~85%
early, before thermals). It is still not adoptable: decode caps at ~55% of RADV (LLPC), and sustained AMDVLK
load thermally kills the machine in minutes. RADV remains the production driver; the gate patch and the
split flag stay in q4base (both inert under RADV) and `~/amdvlk-probe/` + `ALLCM0/1/5/6/7` stages remain
for reproduction. Untested residue (f16-accum preference, MMV wave knobs under LLPC, s-tile-only coopmat)
is fenced by the measured ceilings above, not by lack of ideas.

## 20. Follow-up (2026-12-10): CPU micro-levers closed - no change

- **Thread pinning: already optimal.** `lscpu` topology: CPUs 0-7 are the first thread of each physical
  core (SMT siblings are 8-15), and the production config already passes `-C FF --cpu-strict 1` - one thread
  per physical core, pinned. Nothing to gain.
- **`-t 16` end-to-end (`ALLCPUT`, mirrored t8/t16/t16/t8): worse.** RD decode 27.0-30.0 tok/s at 16 threads
  vs 29.7-31.3 at 8 (both rounds, ~-5%, SMT contention + heat), prefill equal (391-395 / 451-458 pp early).
  The kernel bench plateau (Q2_K 31.7 -> 33.4 GB/s) does not survive end-to-end. Keep `-t 8`.
- **`mitigations=off`: assessed, not pursued.** `gather_data_sampling` shows the Downfall microcode
  mitigation on, but the hot paths don't gather: the only `_mm256_i32gather` in the x86 quant kernels is in
  the F8_E4M3 dequant (unused by this model), and the IQ3 grid gathers are commented out as slower. Expected
  gain ~0 at a real security cost; would also need a reboot. Skip.

**Net:** CPU configuration unchanged (-t 8, mask FF, mitigations on, v3 Q2_K experts for decode). The CPU
levers are closed; remaining headroom on this machine is thermal (section 16) only.

## 21. Follow-up (2026-12-10): why the cap range collapsed to 50-50 (kernel-source root cause)

The binding fix worked (t2smc owns APP0001:00 again, daemon active with 0 restarts), but `power1_cap`
stays 50 W and direct writes are rejected (`Invalid argument`). Traced in current amdgpu source
(torvalds/linux, sparse clone): `smu_get_ppt_limit`/`smu_set_ppt_limit` derive the range from the vbios
PPTABLE in `navi10_get_ppt_limit` - `min = default * (100 - od_percent_lower)/100`,
`od_min = min`, `od_max = default * (100 + od_percent_upper)/100`, where the percents come from the
vbios overdrive table **only if `SMU_11_0_ODCAP_POWER_LIMIT` is set**. This vbios has no OD power
entries, so both percents are 0 and min=max=od_min=od_max=50 W by construction; the setter rejects
anything outside. Overdrive was already enabled (`PP_OVERDRIVE_MASK` bit 14 is set in the stock
`0xfff7ffff` mask; flipping bit 19 `PP_GFX_DCS_MASK` via `amdgpu.ppfeaturemask=0xffffffff` changed
nothing - `OD_RANGE` stays empty). Upstream history names the change: `25f4a46b0c` "derive stable PPT
limits from PPTable" (2026-07-30) + `6c9e0328d1` refactor, present in the 7.2.15+ .t2 kernels; the
7.2.8/7.2.9 builds reported the old 20-50 W range. The daemon's own clamp to sysfs min/max is not the
blocker - the driver validation is.

**Verdict:** on 7.3.4 there is no knob that reopens the range short of a patched kernel (one-line
change in `navi10_get_ppt_limit`, full kernel rebuild - not attempted) or raw SMU mailbox writes
(rejected as unsafe here). The cmdline bit-19 experiment should be reverted
(`grubby --update-kernel=ALL --remove-args="amdgpu.ppfeaturemask=0xffffffff"`). Cap stays pinned at
50 W on current kernels; 7.2.9 remains the only known-good ladder kernel.

## 22. Follow-up (2026-12-10): cap control restored on 7.3.4 - patched amdgpu, 40 W held

Two independent blockers, both fixed and verified end-to-end:

**1. SMC binding (the daemon).** Upstream `macsmc-*` drivers in the 7.2.15+ .t2 kernels claim APP0001:00
at boot, orphaning DKMS `t2smc` (loaded, bound to nothing - no `t2smc` hwmon, no `smc_plimit_raw`).
Fix installed from `~/t2-zone-fix/install.sh`: blacklist upstream macsmc modules, autoload `t2smc`,
patched daemon (also accepts `macsmc_hwmon`), boot-condition drop-in. After reboot: `t2smc APP0001:00
initialized: keys=1161 ... PLimit data version 3`, daemon active. A boot race remained (daemon's
one-shot fixed write ran before the amdgpu hwmon registered); the daemon now re-asserts the fixed cap
every 10 s until readback matches, self-healing the race and any external resets.

**2. Cap range (the driver).** Section 21's root cause stands, so amdgpu itself was patched: one hunk
in `navi10_init_ppt_limits` - when the vbios has no OD power table, fall back to `od_percent_lower = 60`
(the pre-refactor 20 W floor). Patch: `~/t2-zone-fix/amdgpu-navi10-ppt-min.patch`. Build saga, each
failure diagnostic: torvalds v7.3.0 base gave `__this_module` 1280 B vs stock 1344 B (config delta:
`DEBUG_INFO_BTF_MODULES` guards extra struct-module fields - pahole fetched via `dnf download` to
enable BTF exactly as stock) and a CRC64 xz the kernel decompressor rejects (status 6; recompress
`--check=crc32`); v7.3.0-based module loaded but oopsed in `amdgpu_vm_set_task_info` (ABI drift vs the
7.3.4-based running kernel); v7.3.4-based module oopsed in `kfd_create_process` (`task_struct` layout:
stock config has `CONFIG_SCHED_CLASS_EXT=y`, ours had dropped it - enabling it fixed the layout).
Final build: gregkh v7.3.4 + patch + stock config verbatim (BTF on, SCX on), `M=drivers/gpu/drm/amd/amdgpu`,
`__this_module` = 1344 B, vermagic exact, loads clean with zero oops. Installed at the stock module path
(md5 `5e173311...`); stock backup at `~/amdgpu.ko.xz.stock-backup` (rollback = restore + depmod + reboot).
Rebuild recipe: clone gregkh/linux v7.3.4, apply patch, `SUBLEVEL=4 EXTRAVERSION=-310.t2.fc45`,
`/boot/config` + PAHOLE on PATH, `LOCALVERSION=.x86_64`, build amdgpu only, strip, `xz --check=crc32`.
Build trees were removed after verification (patch + artifact + this recipe are the durable record);
a future kernel upgrade overwrites amdgpu with stock and the range collapses again until repatched.

**Result - 40 W held, range restored.** `power1_cap_min/max/current` = 20/50/40 W; LACT reports
"40W (Configurable Range: 20W to 50W)"; daemon log: `fixed dGPU cap at 40 W`. 40 W re-baseline
(`ALLUP0`, same sequence as the 50 W baseline): decode unchanged (30.4-31.5 vs 30.3-31.3 tok/s -
decode bursts don't bind against the cap), early prefill ~12% lower (356-395 vs 396-453 pp - the cap
binds there), but **zero governor pauses** across the whole session (junction <=93 C vs 97-98 C at
50 W) and the 32k prompt completes *faster* wall-clock (288.1 pp clean vs 273.8 pp with 32 s paused).
Report workloads are pause-dominated past ~8k, so 40 W fixed is the better sustained regime on this
chassis; short-burst prefill trades ~12% for it. Repasting remains the other thermal lever.

## 23. Follow-up (2026-12-10): PolyStrata HIP on gfx1011 - works, and it's the fastest engine here

Avalon under the cap completes some configs and watchdog-dies at 102 C in others (continuous HIP load
runs hotter than Vulkan at the same watts); the original Strata was not retested (trunk deleted).
**PolyStrata** (simplexai-labs/PolyStrata, Strata's successor) was built and run instead - upstream
states its Qwen4 HIP path "has not yet been measured on physical AMD GPU hardware"; this box is now
that measurement. It reads our existing UD-IQ2_XS shards directly (mmap, no repack).

**Blockers found and patched** (diff: `~/t2-zone-fix/polystrata-gfx1011.patch`, 2 files, +14/-1):
1. rocBLAS ships no Tensile library for gfx1011 (Apple-only SKU; gfx1010/gfx1012 exist) - startup
   abort. Workaround: `ROCBLAS_TENSILE_LIBPATH=~/rocblas-tensile/` with the gfx1012 dat symlinked
   under gfx1011 names (initializes; any actual rocBLAS GEMM launch still fails, see 3).
2. The int8 prompt kernel is gated by an exact `gfx1010` arch-string match - gfx1011 (same RDNA1
   ISA) was excluded, forcing Q8_0 prompt products into the rocBLAS loop. Gate widened to
   gfx1010/1011/1012.
3. Large single-group projections route to `cublasSgemm` (rocBLAS) - rerouted to the engine's own
   `gemm_tile` kernels under HIP.
4. Prefill attention takes the own-kernel FP32 path only with `STRATA_HIP_PREFILL_FP32=2` and a q8
   cache (`--kv q8_0`); the default FP16 path is rocBLAS-batched and dead on this arch.
With (1) for startup plus (2)-(4), generation works end-to-end. Build: cmake preset-style flags,
`-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1011`, target `strata-poly` (their docs list
this exact card as "builds with 0 errors, untested on hardware").

**Measured (UD-IQ2_XS, 40 W cap held, wikitext prompts, embedded MTP on unless noted):**
2k prompt: prefill 874.8 tok/s, decode 52.0 tok/s (MTP 178/181 accepted - counting text, inflated);
8k: prefill 826.0, decode 52.8 (512 tokens sustained, junction peak 94 C);
8k `--no-draft`: prefill 963.1, decode 36.8 (lookup drafting still on);
32k: prefill 921.7, decode 39.7 at ctx 32768, junction peak 101 C (105 C in the back-to-back
no-draft run). Experts 87-96% from VRAM, CPU experts <=0.4 ms/token, router wait 1-2 ms/token.
Against the 40 W Vulkan llama.cpp baseline (prefill 356-395, decode 30.4-31.5): **prefill ~2.4x,
decode ~1.2x without MTP and ~1.7x with it** - the fastest engine measured on this machine.

**Caveats, plainly:** quality is uncertified (no PPL/code gate run; int8 prompt path and the tile
reroute can move last-bit results vs rocBLAS - outputs were coherent continuations, nothing stricter
claimed); wikitext acceptance rates flatter MTP; sustained HIP load equilibrates at 101-105 C junction
at 40 W (SMC throttles rather than dies - no watchdog kill observed, but there is no headroom, and
the harness watchdog at 102 C would kill it in staged runs); startup needs a rocBLAS library that
resolves gfx1011 - the old gfx1012-alias dir works for init only, the generated native library
(below) replaces it. Binary kept at `~/PolyStrata/build-hip-poly/strata-poly`; run it with
`ROCBLAS_TENSILE_LIBPATH=~/rocblas-native4 STRATA_HIP_PREFILL_FP32=2 ... --kv q8_0`
(scripts: `~/t2-zone-fix/poly-smoke*.sh`, `poly-bench*.sh`).
Production recommendation is unchanged for now (Vulkan llama.cpp: certified quality, cooler), with
PolyStrata as the measured-fast alternative pending a quality gate.

**Native gfx1011 rocBLAS library - attempted, not viable in reasonable scope (2026-12-10).**
rocBLAS's own target lists (5.6 through 6.5, CMakeLists) never include gfx1011, and 7.2 moved the
Tensile tool into the ROCm monorepo (`shared/tensile`) with no per-arch solution YAMLs left in the
rocBLAS tree to port from gfx1010. The library was nevertheless generated and made to work:
rocBLAS 7.2's generic Logic YAMLs (asm_lite + hip_lite + hip_full + asm_full/hip, 345 files) were
staged with their `gfx000` stub tags rewritten to `fallback`, and
`TensileCreateLibrary --architecture=gfx1011 --code-object-version=V4 --lazy-library-loading
--merge-files --separate-architectures` produced a real gfx1011 library. Two lessons: the
develop-branch Tensile's dat is silently incompatible with the installed rocBLAS 7.2.0 runtime
(initializes, launches nothing - minimal SGEMM/HGEMM probe status 6, clean sync); the matched
Tensile `rocm-7.2.0` tag (plus a local guard for empty lazy groups in its merge) generates a
library that actually executes: probe SGEMM/HGEMM return 0 with correct results, and PolyStrata's
default FP16 path generates end-to-end on it (699.8 pp / 52.2 tg on the 2k smoke, vs 874.8/52.0
for the own-kernel FP32 path - native rocBLAS works, own kernels still win prefill). The working
generated set is persisted at `~/t2-zone-fix/rocblas-gfx1011-native/` (119 files, 14 MB) and
staged for use at `~/rocblas-native4/` via `ROCBLAS_TENSILE_LIBPATH`. Guides:
`~/t2-zone-fix/guides/` (PolyStrata AMD_HIP / OLDER_GPUS, rocBLAS install and programmers guides).

**Fully-native double-check + A/B (2026-12-10).** Audit of the staged native set: the gfx1011
`.dat`/`.hsaco` are regular generated files (md5 `a744e54a...` / `dfc2c4f4...`, ELF `gfx1011, xnack
any`, ABI 4, identical to the persisted set); hiding the lazy `.dat` makes rocBLAS fail with
`Cannot read ... for GPU arch: gfx1011`, restoring it makes the probe pass - the runtime loads this
library, no alias. A pristine PolyStrata worktree (`ba4ff36`, no local patches) built for gfx1011
also generates on it. Same workload both arms (1973-token prompt + 256 generated, 40 W cap held,
junction peak 105/104 C): **A** pristine + native library, default path - 148.8 pp / 30.42 tg,
wall 32.7 s, 87.9% experts in VRAM, router wait 6.1 ms/token, 92/115 guessed tokens right;
**B** patched binary + `STRATA_HIP_PREFILL_FP32=2 --kv q8_0` + native library - 952.4 pp /
48.13 tg, wall 15.3 s, 92.0% in VRAM, router wait 2.0 ms/token, 186/189 right. Verdict: a fully
native stack (unpatched engine + generated gfx1011 rocBLAS, no alias, no env workarounds) is
functional - that closes the `Cannot read TensileLibrary.dat for GPU arch: gfx1011` blocker at the
source - but the patched own-kernel path is 6.40x prefill / 1.58x decode faster in this A/B, so it
stays the recommended PolyStrata configuration; the native library is the correctness/portability
fallback (and the 699.8/52.2 figure above was the patched binary with native rocBLAS carrying the
remaining GEMMs, not a pristine binary). Logs script: `~/t2-zone-fix/poly-ab.sh`, logs copied to
`~/t2-zone-fix/poly-ab-20261210/`. Note on B's decode: the A/B ran B immediately after A with no
cooldown, starting heat-soaked (junction 104 C) - that trimmed B's decode to 48.13. A standalone
cooled rerun of the identical B command (start 60 C) gives 1019.4 pp / **57.20 tg** with
token-identical output and the same 186/189 acceptance, above even the first alias-dir runs
(52.0-52.8): the dip was thermal sequencing, not MTP or the native library (log
`ab_B2_cooled.log`). The A/B's like-for-like ratios therefore understate B's cooled decode.
**Native vs alias libpath, controlled (2026-12-10):** ABBA interleaved, cooled (<=65 C starts),
identical patched FP32/q8 command, only `ROCBLAS_TENSILE_LIBPATH` differs: native
(`~/rocblas-native4`) 1020.1/58.07 + 996.1/56.18 (means 1008.1 pp / 57.13 tg) vs alias
(`~/rocblas-tensile`, gfx1010 dat symlinked under gfx1011 names) 1004.8/56.26 + 1004.5/56.38
(means 1004.7 pp / 56.32 tg) - +0.3% / +1.4%, inside run variance, outputs token-identical
(256/256 all arms). As expected: on the FP32 path no rocBLAS GEMM executes (projections rerouted
to own tiles), so either library only satisfies startup init - the alias-era ~52 vs
cooled-native ~57 gap was thermal history, not the library. The two differ only where rocBLAS
GEMMs actually run (the default FP16 path): alias launches fail there, native executes. Logs:
`~/t2-zone-fix/poly-native-vs-alias-20261210/`.
**Tuned-port experiment (2026-12-10) - nothing to gain.** Sourcing check first: no gfx1010-tuned
asm_full set exists upstream in rocBLAS 5.7.1, 6.4.3, or 7.2.0 (all three Logic trees checked;
RDNA1 always builds from the generic asm_lite/hip_lite/hip_full/asm_full-hip sets - native4
already equals upstream's gfx1010 inputs). The nearest tuned RDNA set is navi21 (gfx1030): its 32
YAMLs were retagged (ScheduleName navi21->navi12, ArchitectureName gfx1030->gfx1011, filenames
`navi12_*` - TensileCreateLibrary's `findLogicFiles` only matches stems containing the codename
or `hip`) and generated merged with the generic sets (matched Tensile 7.2.0, V4): 348 logic
files, 5,071 kernel tasks, 818 s build, probe-correct, persisted at
`~/t2-zone-fix/rocblas-gfx1011-native5-tuned/` (151 files, 28 MB; arch-specific gfx1011 dats add
SS 1,913 + HH 2,202 solutions over the generic fallback-only 54/375), staged at
`~/rocblas-native5/`. Benchmarks (default FP16 path, cooled <=65 C starts, 40 W): patched binary
ABBA tuned 956.9/59.03 + 984.4/58.79 (means 970.7 pp / 58.91 tg) vs generic 962.8/58.80 +
961.3/59.01 (962.1 / 58.91), outputs token-identical - +0.9% / +0.0%. Pristine binary singles:
tuned 159.2/36.91 vs generic 158.2/35.01 (+0.6% / +5.4%, single-run noise; both ~6x behind
patched prefill regardless). Neither beats the patched FP32/q8 path (cooled means 1008.1/57.13).
Note the earlier 699.8/52.18 default-path point was a warm-start single run (no cooldown,
junction peaked 92 C); cooled interleaved default-path runs on either library give ~960-985 pp -
the patched binary's prefill is carried by its own int8-prompt/projection kernels, so the
remaining rocBLAS GEMMs are minor at 2k. Verdict: the tuned port gains nothing usable (navi21
tiles tuned for 80-CU RDNA2 do not transfer to 36-CU RDNA1 where it matters); the generic native
library stands as correctness/portability, alias as init-only shim. Logs:
`~/t2-zone-fix/poly-tuned-bench-20261210/`.
**Upstream PR + fork README (2026-12-10).** The gfx1011 patches were submitted upstream as
simplexai-labs/PolyStrata#638 (fork `sterlenjohnson/PolyStrata`, branch `gfx1011-rdna1-support`,
base `ba4ff36`): (1) int8 gate widened to gfx1010|gfx1011|gfx1012; (2) projection reroute scoped
to gfx1011 - a compile-time `__gfx1011__` guard compiled OUT on the host side of `kernels.cu`
(first scoped build: prefill fell to 736/655 pp via generic rocBLAS, tokens diverged - caught by
token-identity smoke), so the PR matches `gcnArchName` at runtime via the existing
`strata/kernels/gfx_arch.hpp` helper; the corrected scoped build is token-identical to the
locally-patched binary on both paths (FP32 1016.9 pp / 54.51 tg, 186/189; default 944.3 / 58.26,
190/192); (3) OLDER_GPUS docs entry with the native rocBLAS recipe and reporter numbers, quality
limits stated (no PPL gate run; gfx1012 hardware untested). Separately, the fork's own README
(`main` @ `31f5492`) carries a fork-note section comparing this card's PolyStrata numbers against
best llama.cpp Vulkan (prompt 956-1,020 vs 356-395 tok/s, decode 56-59 vs 30.4-31.5 at 40 W).
**gfx1011 tuning sweep (2026-12-10).** Scoped PR binary, cooled <=65 C starts, 40 W; wikitext ids
1973+256 (acceptance ~98% there and on the second prompt - both repetitive; gains may shrink on
ordinary text). Single-factor vs BASE (FP32=2 --kv q8_0): FP32=1 (hipBLAS SGEMM, now viable with
the native library) 986.9/56.91 token-identical = parity; STRATA_BLOCK_GUESS=1 930.6/55.30
token-identical = worse; --prompt-batch 4096 1077.9/52.19 diverges at token 0 and is slower
end-to-end (6.74 s vs 6.42 s generation time) - rejected; --expert-swaps 0 1018.6/53.30 identical
(decode -8%: router wait halves but CPU-expert time dominates), 256 = parity; --lookup 0
1023.8/50.32 identical (lookup extends verify windows; keep on); --no-draft diagnostic 1054.5/35.63
(lookup alone offered 6 guesses, 0 right - the MTP block is the drafter that matters);
--tail-skip 6 1024.5/40.15 diverges, 3,620 experts left out, acceptance 74% - rejected;
--draft-vocab-file 952.6/52.40 diverges at token 2 - rejected; --window caps at 8 (12 is a hard
error). Two answer-changing levers, ABBA-confirmed (prompt1) then cross-checked on prompt2
(AMD_HIP.md tokenized, 1973+256): --draft-head-q4 decode +12% (sweep), +14.6% (ABBA means 61.59
vs BASE 53.76), +10.5% (prompt2 60.52 vs BASE pair mean 54.77), prefill within pair variance -
but output diverges from BASE at token 2 (prompt1) / token 0 (prompt2): draft-head numerics leak
into accepted tokens in this build despite upstream bit-exact tests on their suite, so it is a
speed mode with a quality flag, not a default. --dense-requant q4_0: prompt1 ABBA decode +14.9%
(61.76 vs 53.76), prefill +2.1% means; prompt2 decode -3.8% (does not replicate), prefill +9.7%
against a noisy pair (identical BASE reruns spanned 901.9-1,025.7 pp); weights change by design
(answers move from token 0) - inconsistent, not recommended. DHQ4+DENSEQ4 combo conflicts
(50.23 tg, 2,636 swaps) - rejected. Verdict: production stays BASE (cooled ABBA means 1008.1 pp /
57.13 tg); the only replicated gain is DHQ4 decode, at the cost of changed answers. Scripts/logs:
`~/t2-zone-fix/poly-tune1.sh`, `poly-tune2.sh`, `poly-tune-20261210/`.
**CPU pool 7 vs 8, suffix-drafter min-match (2026-12-10).** `--threads` 7 vs 8 (i9-9880H, 8
physical cores; engine default pool is 11), alternating cooled x3 each, BASE config: decode means
54.05 (7) vs 56.10 (8) tok/s = 8 is +3.8%; prefill 976.4 vs 984.3 (+0.8%, noise - the first run
of each was cold-cache slow); CPU-expert time 0.3 ms/token both arms, outputs token-identical.
8 (one thread per physical core) adopted for the pool; note gains are decode-round noise-adjacent
(paired diffs +3.77/+2.90/-0.52 tok/s). Suffix (lookup) drafter: `--lookup N` is min-match
(clamped >=3 in Session; 1 and 2 are identical to 3), max-match hard-coded 64, DraftPolicy picks
lookup vs MTP windows online by expected tokens/ms. Mixed-mode sweep (threads 8, bookended L3
55.41/55.92): L4 56.06, L5 56.36, L6 56.27, L8 56.38, L12 56.40 = +0.7..+1.3% over L3, all
token-identical (higher min-match only filters the 1-3 rejected short-match guesses: L3 missed
3/189, L4+ missed 0-1). Suffix-only diagnostics (--no-draft): L3 35.08 tg with 0/7 guesses right,
L6 36.44 with 0/0 offered - alone the policy learns q~0 and stops proposing, so the suffix
drafter's value is only as mixed-mode window extension (lookup-off cost -13% decode in the
tuning sweep). Verdict: keep defaults (lookup 3; anywhere 4-12 is equivalent), threads 8.
Scripts/logs: `~/t2-zone-fix/poly-cputhreads.sh`, `poly-suffix.sh`, `poly-suffix-20261210/`.
**131k depth (2026-12-10).** Scoped PR binary, FP32/q8, threads 8, `--max-context 131072`, native
libpath; prompt = 130,816 tokens of tokenized in-tree docs (no tiling), +256 generated = 131,072
total. Completes clean (rc=0, wall 226.1 s, junction peak 105 C, cap held 40 W; no thermal
pause - load+prefill+decode segments sum to 225.4 s of the wall, the 105 C peak absorbed as
clock trim inside the averaged rates rather than governor stalls): **prefill
613.6 tok/s averaged over the full depth, decode 26.29 tok/s** (182/186 guessed right on this
repetitive technical text; experts 83.8% VRAM during decode, CPU experts 0.0 ms/token, router
wait 1.3 ms/token). Against llama.cpp Vulkan's depth record (124k finishing at ~124-130 pp,
17.9 tg ub256), PolyStrata at 131k is ~4.8x prefill and ~1.5x decode - and it is the first engine
here to complete a full 131,072-token context (llama.cpp q8_0 KV device-lost at ~29.7k tokens in
section 16; the 124k finishes were the ub256/EDGE-off recipes). Log:
`~/t2-zone-fix/poly-131k-20261210/run131k.log`.
**131k campaign phase 1 + GSQ (2026-12-10/11).** Seventeen configs at full 131k (same prompt,
cooled <=65 C starts, 40 W; incremental CSV in `~/t2-zone-fix/poly-131k-campaign/`). Headline
caveat first: the bookends drift badly - BASE (439.1 pp / 27.61 tg) vs BASE2 identical config
(707.7 pp / 6.80 tg) - prefill rises through the session (cache warm-up) while decode falls
(sustained-load state), so late-run decode numbers are depressed by drift and only early-window
comparisons are trustworthy. Early-window results vs BASE 439.1/27.61: PB2048 528.0/32.35 (best
decode), DEFFF16 (default FP16 path) 632.2/30.81, DENSEQ4 765.1/30.12 - candidate levers needing
fresh-session ABBA confirmation. Clear negatives: DHQ4 decode collapses at depth (492.9 pp /
**4.30 tg**, run 2 adjacent to BASE - the 2k decode lever inverts at 131k), STAGE4K 608.6/11.33
and Q4KV 552.1/12.31 roughly halve decode, FP32=1 crashes at depth (`attention values: cuBLAS
status 3` after load - the SGEMM-dequant path does not survive 131k), DFLASH arm invalid
(PolyStrata's DFlash2 wants a safetensors dir + config.json; the local GGUF draft is for
llama.cpp - untested here, and the download is space-blocked, see below). NODRAFT at depth:
585.8/8.92 with lookup offering 135/148 - suffix drafting works at depth on this prompt when
alone but plain-window decode is the floor. THREAD11 posts the best prefill (779.1) late-session.
**GSQ leg:** freed space by removing the Qwen3.6 DFlash draft and Qwen3.5-4B (Flint was never
present; one Bonsai - the 27B - kept, three deleted), downloaded GSQ-RCO-IQ3_XXS file 1
(15,537,914,144 B exact; disk now 99% full, 2.83 GB free - no further model downloads fit).
N-gram interchange works: PolyStrata `--ple-gguf` takes the PLE table from the UD shard 2
(IQ4_NL mmap), no separate n-gram download needed. GSQ-IQ3_XXS 2k smoke read anomalously low
(449.2 pp / 45.58 tg, cold-cache right after the download); at 131k it measures **567.9 pp /
24.36 tg** (rc=0, wall 251.3 s, peak 105 C, 174/180 guessed) - within ~7% of UD's standalone
131k (613.6/26.29) and above the 20 tok/s floor, so per the standing rule there is no switch to
Q2_K_XL: IQ3_XXS stays as the quality-leaning alternative (upstream claims 100.2% task recovery
at 3.25 bpw) at a modest speed cost. Single-run caveat applies (session drift above).
**GSQ warm-pair thrash + DFlash2 (2026-12-11).** A warm 2k GSQ-vs-UD pair is invalid as a
comparison: GSQ read 266.8 pp (itself worse than the cold smoke's 449.2) and the UD run right
after collapsed to 25.9 pp / 22.46 tg with 2.9 ms/token CPU experts - the two 15-24 GB mmaps
evict each other from 15 GB RAM, so alternating models back-to-back measures disk thrash, not
engines. (Same-session 131k UD-vs-GSQ ABBA would need blocked warm runs, not alternation.)
Space: deleted the kept Ternary-Bonsai-2.5-27B (7.37 GiB) at the user's selection - free space
10.74 GB; no GSQ models existed to delete before that (dir was empty). DFlash2 room was never
actually a problem: the canonical safetensors drafter (RadixArk/Qwen4-35B-A3B-Dflash2,
790,326,352 B + config.json) fits the pre-deletion free space too; downloaded to
`~/models/dflash2/`. PolyStrata consumes it via `--draft-model <dir>` (the local Qwen4
DFlash2-Q8_0 GGUF is llama.cpp-format and rejected by this loader path). Warm-cache ABBA at 2k
(plain / DFlash2 interleaved, token checks): plain pp 1034.3 tg 55.41 means; DFlash2 pp 954.0
(-7.8%, draft reserves 542 MiB VRAM, 3,639 vs 4,360 experts cached) tg 57.85 (+4.4%, both runs
above both plains), 186/193 guessed both runs, end-to-end wash (6.49 s vs 6.53 s); answers
diverge from plain at token 4 (draft-path numerics, as with DHQ4). DFlash2 at 131k untested -
draft rounds attend the full KV (cf. DHQ4's depth collapse to 4.30 tg), so treat the 2k decode
gain as short-context only until measured.
**sel4 pack / CB_Q4 draft (2026-12-11).** `dflash2-q4_0-sel4.pack` (222,655,488 B, alesha-pro
repo) is a pre-packed Q4_0+selector DFlash2 for alesha-pro's CUDA Strata fork (sm_86), not
upstream PolyStrata: the loader has no `.pack` path and rejects it (`not a GGUF file (bad
magic)`, rc=1) - downloaded, tried, deleted as dead weight here (redownloadable). Upstream's
in-tree Q4 draft equivalent, `STRATA_POLY_DF2_CB_Q4=1` (codebook_q4 at load), tested on the
RadixArk safetensors at 2k: draft VRAM 542.3 -> 368.0 MiB but acceptance collapses 186/193 ->
**46/187**, rounds 48 -> 97, decode 57.85 -> **28.00 tg** (prefill 925.8; output token-identical
to plain - verification rejects the bad drafts). Rejected: the RadixArk safetensors loaded as
Q8_0 (+4.4% decode at 2k) remains the DFlash2 to use on this engine.
**Kernel-path tuning: IQ8/tiles no-ops on UD, GSQ nondeterministic, DFlash2-on-GSQ harmful
(2026-12-11).** Blocked 2k runs (warmup discarded, threads 8, FP32/q8). UD IQ2_XS: PLAIN
762.5/53.56, +STRATA_POLY_CPU_IQ8 859.9/53.78, +STRATA_POLY_EXPERT_TILES 876.4/54.35, PLAIN2
874.7/54.45 - all token-identical, and the no-knob bookend matches the knob runs: both knobs are
no-ops on UD (the apparent prefill gains are cache warm-up; load times 11-15 s this session vs
3-4 s in the earlier clean ABBA at 1034 pp show the page cache is still polluted by the GSQ
download). GSQ IQ3_XXS: pp climbs monotonically through the block (52.8 warm -> 268.3 -> 566.6
+IQ8 -> 630.0 plain2 -> 731.6 +tiles) = warm-up curve, not knob effects; **every GSQ run's
tokens differ from every other run's, including same-config plain vs plain** (acceptance counts
163-204 offered vary run to run; swaps 1,752-3,091) - GSQ's mixed per-tensor expert types plus
async staging make greedy output run-dependent on this engine, unlike UD which is bit-stable.
No trustworthy GSQ kernel-knob effect is measurable without freezing the expert split
(STRATA_FREEZE_EXPERTS) first. DFlash2 on GSQ: 517.9 pp / **26.31 tg** (vs plain neighbors
43-52 tg) - draft VRAM reservation drops cached experts to 3,068, CPU experts jump to 2.3
ms/token, acceptance falls to 130/158; rejected for GSQ. Logs:
`~/t2-zone-fix/poly-kernel-tune-20261210/`.
**Frozen-split GSQ kernel retest (2026-12-11).** With `STRATA_FREEZE_EXPERTS=1` GSQ greedy
output becomes bit-deterministic (plain/IQ8/tiles/swaps0/stage4k repeats all token-identical;
only cold-LUT and prompt-batch 2048 diverge, as before). Under freeze (no swap promotion,
experts 31.8% VRAM, CPU experts 1.3-1.4 ms/token): plain 650.1/48.39 -> bookend plain2
816.6/51.59 (prefill warm-up drift persists via page cache even frozen); +CPU_IQ8 697.7/50.07
with CPU-expert time unchanged at 1.4 ms - the 8-row dispatch does not cover GSQ's mixed types,
no-op; +expert-tiles 758.9/49.50 likewise on the warm-up curve, no-op; --cold-lut catastrophic
(repack 52 s at load, 6,796 experts, RAM 7.58 -> 8.75 GiB, prefill 12.7 tok/s, answers change) -
rejected; --prompt-batch 2048 (590.1/34.55, diverges) and --stage-mib 4096 (321.3/46.36) no
benefit. Freeze itself is ~free (tg 48-52 frozen vs 43-52 unfrozen warm) and buys repeatability.
Verdict: no existing knob speeds GSQ expert kernels; the generic default path stands for both
quants, and a real GSQ kernel win needs new dispatch work for its per-tensor types. Logs:
`~/t2-zone-fix/poly-gsq-kernel-20261210/`.
**34 W fill-in + fork README restructure (2026-12-11).** The knee fill-ins are complete: 33 W
519.2 pp / 30.58 tg (eq 90.0 C, residual 0.8 s), **34 W 505.8 pp / 24.78 tg (peak 104 C, eq
101.7 C, residual 0.7 s, CPU avg 3,691 MHz / min 1,616 / 12.7% under 3,000 MHz)**, 37 W
620.2/15.13 (eq 92.6 C) - decode saturation really begins at 33 W; the 37 W halving with
identical CPU-MHz profile to 33 W (avg 3,066 vs 3,043 MHz) and identical acceptance (193/197)
is session drift, recorded as such. Set-cap helper generalized to any integer 20-50 W
(passwordless, range-validated). Fork README restructured per user direction: highlight summary,
then the full fork-note (machine specs, scaling tables + chart, watt table incl. 33/34/37 rows,
pause + CPU-MHz notes), then the upstream base content - pushed to fork main.
