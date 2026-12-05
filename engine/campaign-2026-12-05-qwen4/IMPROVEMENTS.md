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
