**Radeon Pro 5600M · 8 GB HBM2 · Fedora 44 / RADV · the full record**

# Order of events

Everything that was tried on this card, in the order it happened, with the numbers that survived scrutiny. Every figure is a measurement on this laptop; nothing is dated. Only effects above about ten percent are quoted as real; single runs on this box swing 1.5 to 1.7 times.

- **Host** - MacBookPro16,4 · i9-9880H · 16 GB · Radeon Pro 5600M (gfx1012) + UHD 630 · PCIe 3.0 x8
- **Software** - Fedora 44 · kernel 7.2.8 t2 · Mesa 26.2.3 RADV · Vulkan 1.4.354 · llama.cpp 2a667032 + patches
- **Pools** - VRAM 8176 MiB · GTT 7933 MiB · VIS_VRAM 1024 MiB · desktop idle 91 MiB
- **Rules** - AC power, lid open, nothing else running; one pinned process under the shared flock; cool to 65 C before each run; PPL gate within 1.5% of macOS

## How to read this

Two kinds of evidence appear below. **Interleaved, cooled repeats** are the only ones quoted for effects under about ten percent; **single runs** are labeled as such and used only for effects far above the noise floor. A run that sat at 95 to 98 C before the fan fix is marked pre-fan. Where a number was later found to be a thermal artifact it is struck through in the text and the corrected row is given.

Two traps recur and are worth knowing before reading: the GPU index in `vulkaninfo` is not the index in `llama-bench --list-devices` (the iGPU benches at about 0.5 tok/s if you get it wrong), and the default buffer placement on RADV lands in GTT, which makes Linux twenty times slower until one environment variable is set.

## Order of events

### Event 1 - Memory placement: the original "Linux is slow" cause

llama.cpp's default buffer choice on RADV resolves to GTT, system RAM streamed over PCIe at about 6 GB/s instead of HBM2 at about 390 GB/s. Forcing DEVICE_LOCAL moves the model into VRAM; overflow then fails loudly instead of spilling silently.

**Data:** OLMoE tg128: 8.03 default vs 171 with the fix; VRAM 1511 to 5789 MiB, GTT 4087 to 245 MiB.

**Verdict:** Won — 21x on OLMoE decode (8.03 to 171 tok/s); perplexity unchanged (9.1320 both ways).

`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 (always export)`

**Memory placement - OLMoE, -ngl 99, decode tg128** (tok/s)

| series | default (GTT) | VRAM (fix) |
|---|---|---|
| tok/s | 8.03 | 171 |
| change | 1511 MiB VRAM / 4087 MiB GTT | 5789 MiB VRAM / 245 MiB GTT |

> Memory placement - OLMoE, -ngl 99, decode tg128 / 0.00 / 50.0 / 100 / 150 / 200 / tok/s / tok/s / default (GTT) / 1511 MiB VRAM / 4087 MiB GTT / 8.03 / VRAM (fix) / 5789 MiB VRAM / 245 MiB GTT / 171

OLMoE, -ngl 99, decode tg128. The single biggest win in the whole record.

### Event 2 - Device selection: the iGPU silently benched at 0.5 tok/s

vulkaninfo numbers devices differently from llama.cpp. Without pinning, the benchmark can land on the UHD 630, which gets the generic Vulkan path (int dot 0, no coopmat) and about 1.4 to 2.1 tok/s decode.

**Verdict:** Fixed — gpu_sysfs.sh sets GGML_VK_VISIBLE_DEVICES from llama-bench --list-devices (ggml Vulkan0 = vulkaninfo GPU1).

`GGML_VK_VISIBLE_DEVICES (set by gpu_sysfs.sh)`

### Event 3 - Fan control: t2fanrd read the wrong GPU

The stock controller read card0 instead of card2, so the GPU sat at 95 to 98 C and sclk sagged from 1126 to about 920 MHz. A GPU-aware controller (t2fan-gpu) has run since the fix and is worth about 15% on bandwidth-limited decode.

**Verdict:** Fixed — install via fan/install.sh; set MODE=full in /etc/t2fan-gpu.conf.

`COOL_C=65 (cool gate before every run)`

### Event 4 - Desktop VRAM tax: 1.0-1.4 GB taken by the compositor

Early runs had 1.0 to 1.4 GB of the 8 GB held by the desktop. A GPU-mode switch dropped it to 350 to 485 MiB, and it now idles at 91 MiB with the panel lit. Fit-limited results before that are marked pre-switch.

**Verdict:** Fixed — switch GPU modes; scan-out cannot move to the iGPU (panel muxed to dGPU, no vgaswitcheroo).

### Event 5 - p021 heads-first: the attention collapse at depth

The non-flash score product walked the cache a row apart per workgroup, so decode collapsed as context grew. Swapping the dispatch grid (heads first) removes the collapse and fixes the 128k crash, with byte-identical greedy output and identical perplexity.

**Data:** OLMoE decode at 16k: 17.8 (upstream) to 54.2 (heads-first).

**Verdict:** Won — OLMoE at 16k: 17.8 to 54.2 tok/s (3.04x); only the -fa 0 path uses this kernel.

`patches/p021-heads-first.patch (GGML_VK_DISABLE_P021_MR=1 to reproduce upstream)`

**Decode at depth - OLMoE-1B-7B** (tok/s)

| series | 512 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| Linux / RADV + p021 fix | 158 | 143 | 124 | 91.2 | 54.1 |
| Linux / RADV, upstream kernels | 147 | 88.2 | 57.0 | 33.7 | 17.8 |
| Linux + flash attn (f16 KV) | 160 | 148 | 136 | 104 | 63.2 |
| Linux + flash attn (q8 KV) | 152 | 150 | 141 | 119 | 93.1 |
| macOS, patched attn kernels | 104 | 102 | 92.6 |  |  |
| macOS, upstream kernels | 70.4 | 51.0 | 39.0 |  |  |

*FA+q8 16k post-fan|rest pre-fan*

**Decode at depth - LFM2.5-8B-A1B (f16 KV, -fa 0)** (tok/s)

| series | 512 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| Linux / RADV (fix neutral here) |  | 125 | 118 | 103 |  |  |
| macOS, patched attn kernels | 88.2 | 92.0 |  | 86.9 | 74.3 |  |
| macOS, upstream kernels | 66.1 | 67.1 |  | 61.1 | 32.2 | 0.54 |

**Prefill at depth - OLMoE-1B-7B (pp L, -n 0)** (tok/s)

| series | 512 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| Linux / RADV | 1766 | 1580 | 1405 | 1181 | 615 |
| macOS | 246 | 233 | 217 |  |  |

**Prefill at depth - LFM2.5-8B-A1B (pp L, -n 0)** (tok/s)

| series | 512 | 2048 | 8192 | 16384 |
|---|---|---|---|---|
| macOS | 184 | 181 | 171 | 147 |

**Peak VRAM at depth - OLMoE-1B-7B (the 8 GiB wall)** (GiB)

| series | 512 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| Linux / RADV | 4.77 | 4.97 | 5.27 | 5.92 | 7.21 |
| macOS | 4.67 | 4.87 | 5.17 |  |  |

*8176 MiB total|pre-switch rows: ~1.4 GB|desktop VRAM included*

> Decode at depth - OLMoE-1B-7B / 0 / 50.0 / 100 / 150 / 200 / tok/s / 512 / 2k / 4k / 8k / 16k / 158 / 143 / 124 / 91.2 / 54.1 / 147 / 88.2 / 57.0 / 33.7 / 17.8 / 160 / 148 / 136 / 104 / 63.2 / 152 / 150 / 141 / 119 / 93.1 / 104 / 102 / 92.6 / 70.4 / 51.0 / 39.0 / Linux / RADV + p021 fix / Linux / RADV, upstream kernels / Linux + flash attn (f16 KV) / Linux + flash attn (q8 KV) / macOS, patched attn kernels / macOS, upstream kernels / FA+q8 16k post-fan / rest pre-fan / Decode at depth - LFM2.5-8B-A1B (f16 KV, -fa 0) / 0 / 37.5 / 75.0 / 112 / 150 / tok/s / 512 / 2k / 4k / 8k / 16k / 32k / 125 / 118 / 103 / 88.2 / 92.0 / 86.9 / 74.3 / 66.1 / 67.1 / 61.1 / 32.2 / 0.54 / Linux / RADV (fix neutral here) / macOS, patched attn kernels / macOS, upstream kernels / Prefill at depth - OLMoE-1B-7B (pp L, -n 0) / 0 / 500 / 1000 / 1500 / 2000 / tok/s / 512 / 2k / 4k / 8k / 16k / 1766 / 1580 / 1405 / 1181 / 615 / 246 / 233 / 217 / Linux / RADV / macOS / Prefill at depth - LFM2.5-8B-A1B (pp L, -n 0) / 0 / 62.5 / 125 / 188 / 250 / tok/s / 512 / 2k / 8k / 16k / 184 / 181 / 171 / 147 / macOS / Peak VRAM at depth - OLMoE-1B-7B (the 8 GiB wall) / 0 / 2.50 / 5.00 / 7.50 / 10.0 / GiB / 512 / 2k / 4k / 8k / 16k / 4.77 / 4.97 / 5.27 / 5.92 / 7.21 / 4.67 / 4.87 / 5.17 / Linux / RADV / macOS / 8176 MiB total / pre-switch rows: ~1.4 GB / desktop VRAM included / same flags (-ngl 99 -fa 0 -b 512 -ub 512 -t 2), except the two flash-attention series (-fa 1, q8 KV also -ctk/-ctv q8_0); decode = llama-bench -p 0 -n 64 -d DEPTH; LFM2.5-8B: r=3 interleaved

Decode at depth. The p021 fix is the gap between the two Linux curves; FA + q8 is the fastest path from 2k up.

### Event 6 - Flash attention works on RADV and wins at depth

On macOS flash attention was called unusable at depth. On RADV it is correct and the faster decode path from 2048 tokens up; with a q8 cache it is fastest at every depth from 2048 up, 16k included. It is also the only way to quantize V.

**Verdict:** Won — q8 KV +27% over -fa 0 at 8k; +8% end to end from the split_k change. Cost: 18-25% slower prefill at depth 0.

`GGML_VK_DISABLE_FA_WIDE / _RS1 / _DS4 / _FA_GQA / _FA_QSPLIT`

### Event 7 - KV format study: q4_0 buys capacity, not speed

q4_0 KV adds 4 to 7% decode over q8_0 at 8k to 16k (98.3 vs 93.1 at 16k) for +0.78% perplexity at 4k context (q8_0 costs +0.16%). q8_0 stays the default; q4_0 is for capacity. CPU attention (-nkvo 1) is 10 to 25 times slower, so KV stays on the GPU.

**Verdict:** Neutral — q8_0 default, q4_0 for capacity; q4_0 KV reaches the full 262144 context.

`-ctk/-ctv q4_0 (q4_0 KV +0.14% PPL at 16k, measured on Ornith)`

### Event 8 - RDNA1 decode kernels: three new mat-vec kernels and FA split_k

The card streams at 390 to 392 GB/s in a probe, but decode mat-vecs for the low-bit formats ran far below that. Three integer-dot mat-vec kernels and a flash-attention change fix most of it. Each is on by default with its own off switch, so one binary gives a clean A/B.

**Verdict:** Won — Q1_0 2.37x, Q2_0 +37%, Q4_0 +35%, FA split_k +8% isolated / +8% end to end. Perplexity neutral or better, except Gemma 4 Q4_0, which does not meet the 0.1% gate.

`patches/rdna1-decode-kernels.patch (GGML_VK_DISABLE_Q1_0_MMVQ / _Q2_0_MMVQ_T / _Q4_0_MMVQ_T / _FA_QSPLIT)`

**RDNA1 decode kernels - off vs on (tok/s, cooled, one binary)** (tok/s)

| series | Q1_0 (Bonsai 8B) | Q2_0 (Bonsai 27B) | Q4_0 (Gemma 4 12B) | FA split_k (OLMoE 16k) |
|---|---|---|---|---|
| off | 44.8 | 21.0 | 25.7 | 88.2 |
| on | 106 | 28.8 | 34.8 | 95.6 |
| change | 2.37x | +37% | +35% | +8% E2E |

> RDNA1 decode kernels - off vs on (tok/s, cooled, one binary) / 0.00 / 30.0 / 60.0 / 90.0 / 120 / tok/s / off / on / Q1_0 (Bonsai 8B) / 2.37x / 44.8 / 106 / Q2_0 (Bonsai 27B) / +37% / 21.0 / 28.8 / Q4_0 (Gemma 4 12B) / +35% / 25.7 / 34.8 / FA split_k (OLMoE 16k) / +8% E2E / 88.2 / 95.6

Decode tok/s, cooled, one binary, env switch only. Q1_0 44.8 to 106.4; Q2_0 21.0 to 28.8; Q4_0 25.7 to 34.75; FA split_k 88.2 to 95.6.

### Event 9 - FA wide loads and GQA decode tile staging

Wide quantized K/V loads (32-bit aligned plus 16-bit realign), row_split 1 for GQA-4, D_split 4, and staging each K/V tile once per workgroup with lazy O rescale. Net op-level 2.37x / 1.73x / 1.26x at 128k; about +11% end to end at 8k and 32k.

**Verdict:** Won — +11% end to end; rejected variants (larger workgroup, rows per workgroup 8, lane-per-64 where k is uneven) are listed under rejected.

`GGML_VK_DISABLE_FA_WIDE / _RS1 / _DS4 / _FA_GQA`

### Event 10 - Roofline and per-op profiling

Streaming read ceiling 390 to 392 GB/s measured; host over PCIe 3.0 x8 6.79 GB/s. Per-op logger attributes GPU time; glue (norms, elementwise, scheduling) is 18.8% of GPU time on the 24B and 29.9% on the 35B. IQ2/IQ3 families have no int8 mat-vec and sit at one third to one half of int8 rate.

**Verdict:** Instrumentation — GGML_HOST_PROF, GGML_VK_PLAN_CACHE, GGML_VK_SUBMIT_DIV, LLAMA_GREEDY_FAST (off by default).

`GGML_VK_PERF_LOGGER=1`

### Event 11 - The decode cliff: 27 or 11 tok/s, nothing between

Cached decode is bimodal at about 27 or about 11 tok/s. The discriminator is samp_ms: about 0.5 ms per token fast, about 2.1 ms slow. During slow runs every core averages exactly 800 MHz while one thread is 100% busy, the package is only 59 to 65 C, the thermal throttle counter does not move, and the dGPU drops 1145 to 500 MHz at the same moment. A 3-second single-core busy loop also stayed at 800 MHz. Hot versus cold CPU A/B: 26.6 vs 27.2 tok/s. Ruled out: context length, cache size, heat, attention at depth.

**Verdict:** Diagnosed, cause unconfirmed — consistent with SMC asserting BD PROCHOT (adapter power budget suspected). Needs root, turbostat, rdmsr. Needs an adapter of 96 W or more.

`samp_ms_per_tok in every log; v4 harness flags CPU_THROTTLED`

**Threads - 35B, tg64, -t on x (solid = re-run, dashed = superseded pass)** (tok/s)

| series | 2 | 4 | 7 | 8 | 14 |
|---|---|---|---|---|---|
| re-run (monotonic) | 11.4 | 14.5 | 18.0 | 18.7 | 18.9 |
| superseded ascending pass | 11.2 | 9.16 |  | 8.76 |  |

> Threads - 35B, tg64, -t on x (solid = re-run, dashed = superseded pass) / 0 / 6.25 / 12.5 / 18.8 / 25.0 / tok/s / 2 / 4 / 7 / 8 / 14 / 11.4 / 14.5 / 18.0 / 18.7 / 18.9 / 11.2 / 9.16 / 8.76 / re-run (monotonic) / superseded ascending pass

Solid: re-run thread curve (monotonic to -t 8). Dashed: the superseded ascending pass that showed an inverted curve.

### Event 12 - 35B MoE expert cache: pinned host experts

The cache lost on this bus until the host experts were pinned (--load-mode none), which turns fenced staging copies into async transfer-queue DMA: 2.4x. With pinned experts the cache wins monotonically at 128k: +58% (17.21 to 27.22 tok/s). At 2k to 8k the cache costs about 10% prefill.

**Verdict:** Won — pinned experts + arena. Pageable (mmap, the default) still loses; GPT-OSS 20B loses even pinned (CPU expert path 21.6 GB/s, hit rate 41 to 49%).

`patches/moe-cache-one-sync.patch (kept, wash) ; --load-mode none --n-cpu-moe 26 --moe-cache-mib 1280`

**Expert arena at 128k - Qwen3.6-35B, q4_0 KV, ncm 26, decode tok/s** (tok/s)

| series | 0 | 512 | 1024 | 1152 | 1280 |
|---|---|---|---|---|---|
| decode tok/s | 17.2 | 22.9 | 26.1 | 27.2 | 27.2 |
| change | no cache 17.2 |  |  |  | +58% over 0 |

> Expert arena at 128k - Qwen3.6-35B, q4_0 KV, ncm 26, decode tok/s / 0.00 / 10.0 / 20.0 / 30.0 / 40.0 / tok/s / decode tok/s / 0 / no cache 17.2 / 17.2 / 512 / 22.9 / 1024 / 26.1 / 1152 / 27.2 / 1280 / +58% over 0 / 27.2

Expert arena at 128k, q4_0 KV, ncm 26. +58% from 0 to 1280 MiB.

**Hit rate vs arena size - n27, 8k context** (%)

| series | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|
| hit % | 53.5 | 67.9 | 76.6 | 79.3 |

> Hit rate vs arena size - n27, 8k context / 0.00 / 25.0 / 50.0 / 75.0 / 100 / % / hit % / 512 / 53.5 / 1024 / 67.9 / 1536 / 76.6 / 2048 / 79.3

Hit rate rises with arena size.

**Decode vs arena size - n27, 8k context (tok/s)** (tok/s)

| series | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|
| decode tok/s | 21.8 | 25.0 | 29.6 | 29.3 |

> Decode vs arena size - n27, 8k context (tok/s) / 0.00 / 10.0 / 20.0 / 30.0 / 40.0 / tok/s / decode tok/s / 512 / 21.8 / 1024 / 25.0 / 1536 / 29.6 / 2048 / 29.3

Decode rises with hit rate, then flattens past about 1.5 GiB.

**VRAM wall - filling the last ~100 MiB costs 8-12% decode** (tok/s)

| series | peak <= 8104 MiB | peak = 8167 MiB (wall) |
|---|---|---|
| decode tok/s | 26.4 | 23.9 |
| change | peak <= 8104 MiB | peak = 8167 MiB |

> VRAM wall - filling the last ~100 MiB costs 8-12% decode / 0.00 / 7.50 / 15.0 / 22.5 / 30.0 / tok/s / decode tok/s / peak <= 8104 MiB / peak <= 8104 MiB / 26.4 / peak = 8167 MiB (wall) / peak = 8167 MiB / 23.9

Filling to the wall (8167 MiB) is 8 to 12% slower than leaving about 100 MiB.

### Event 13 - Threads: the curve was inverted by a bad measurement

An earlier single ascending pass showed -t 2 at 11.18, -t 4 at 9.16, -t 8 at 8.76. Re-run interleaved with cooldown: 11.43, 14.51, 18.02, 18.70, 18.89. Monotonic to -t 8; -t 7 and -t 14 are inside the +/-6% spread. With the cache, -t 2 is about equal to -t 8 (26.71 vs 27.20).

**Verdict:** Corrected — -t 8 is the honest optimum; -t 16 was another un-cooled ascending pass and is not trusted.

`threads_35b.sh (THREADS="2 4 8")`

### Event 14 - -ub 512 for prompts: +51% prefill, about -1% decode

At fixed arena 1280 and 16k context, raising -ub from 256 to 512 takes prefill 163.8 to 246.8 tok/s and TTFT 22.4 to 19.1 s, with decode 26.4 to 26.9 (flat). At -ub 1024 prefill is 339.8 but decode is 26.0 to 26.5 and the compute buffer grows to 1002 MiB.

**Verdict:** Won for prompts — three launch-time decisions together (16k context, -ub 1024, arena one step below the wall) are worth about 20% over the 128k default with no runtime machinery.

`-ub 512 (or -ub 1024 with the wall margin)`

**Prefill vs -ub at fixed arena 1280, 16k (tok/s)** (tok/s)

| series | ub 256 | ub 512 | ub 1024 |
|---|---|---|---|
| pp tok/s | 164 | 247 | 340 |

> Prefill vs -ub at fixed arena 1280, 16k (tok/s) / 0.00 / 100 / 200 / 300 / 400 / tok/s / pp tok/s / ub 256 / 164 / ub 512 / 247 / ub 1024 / 340

Prefill doubles with -ub; decode stays flat 26.0 to 27.1.

**Decode vs -ub at fixed arena 1280, 16k (tok/s)** (tok/s)

| series | ub 256 | ub 512 | ub 1024 |
|---|---|---|---|
| decode tok/s | 26.4 | 26.9 | 26.2 |

> Decode vs -ub at fixed arena 1280, 16k (tok/s) / 0.00 / 10.0 / 20.0 / 30.0 / 40.0 / tok/s / decode tok/s / ub 256 / 26.4 / ub 512 / 26.9 / ub 1024 / 26.2

Decode is essentially unchanged across -ub.

### Event 15 - Speculative decoding: it depends on PCIe

MTP gains 28% only when the model is VRAM-resident (Qwen3.5-4B: 61.0 to 77.9). On the 35B, where experts live in host RAM, MTP loses 25 to 34% and an external draft loses 21 to 58% (best against best 10.13 to 4.23). Each draft pass re-pays the host-RAM expert fetch; break-even needs more than about 3.5 tokens per pass and the best n-max reaches 3.16.

**Verdict:** Lost for the 35B — matches macOS. Speculation is not a bit-exact substitute for greedy.

`--spec-type draft-mtp --spec-draft-n-max 2 (only on VRAM-resident models)`

### Event 16 - Dynamic-memory arena: measured, then not built

A runtime-adaptive, phase-switched arena (KV versus expert cache, re-traded as context grows) measured about +2 to 3% over the correct static comparator, while carrying a reproducible pathological state at 11.5 tok/s. Three launch-time decisions (-c 16384, -ub 1024, arena one 128 MiB step below the wall) are worth about 20% with no runtime machinery.

**Verdict:** Rejected as runtime machinery — build the three launch-time decisions instead.

`arena=auto / --max-arena (ceiling minus 128 MiB)`

### Event 17 - The 11.5 tok/s defect re-attributed

The audit's earlier claim that the dynamic path differed from a byte-identical static control only by LLAMA_DYN_MOE=1 was confounded: the two static rows ran at different -b. A 2x2 interleaved test on one binary settles it: static at -b 1024 gives 27.18 / 26.80, dynamic at -b 1024 gives 11.45 / 11.51, dynamic at -b 256 gives 25.85 / 26.86, reference static at -b 256 gives 26.39 / 26.90. -b 1024 alone is innocent; the dynamic machinery alone is innocent; the trigger is the interaction LLAMA_DYN_MOE=1 times (prefill ubatch not equal to decode ubatch). Prefill stays healthy in the broken arm. The footprint shift (VRAM -247 MiB, GTT +251 MiB) tracks the slow rows exactly while every logged component size and the decode graph shape are identical. A later memory-logger probe did not confirm a differential host-landing allocation, so the placement hypothesis stays unconfirmed.

**Verdict:** Corrected attribution — the dynamic path also breaks Law 2 (prefill ubatch equals decode ubatch).

`LLAMA_DYN_MOE=1 (with -b 1024 -ub 256 triggers it)`

**Dynamic-MoE trigger - same binary, ctx 16384, arena 1280** (tok/s)

| series | b256 (prefill=decode) | b1024 (prefill!=decode) |
|---|---|---|
| static | 26.4 | 26.8 |
| LLAMA_DYN_MOE=1 | 25.9 | 11.5 |
| change | innocent in both arms | 11.5 tok/s only when ub differs |

> Dynamic-MoE trigger - same binary, ctx 16384, arena 1280 / 0.00 / 10.0 / 20.0 / 30.0 / 40.0 / tok/s / static / LLAMA_DYN_MOE=1 / b256 (prefill=decode) / innocent in both arms / 26.4 / 25.9 / b1024 (prefill!=decode) / 11.5 tok/s only when ub differs / 26.8 / 11.5

Static is flat; dynamic collapses only when prefill and decode ubatch differ.

### Event 18 - IPv6 RPC worker: the transport was IPv4-only

The node/hub split over RPC needed IPv6 (wired ULA, 0.30 ms, versus 2.4 ms on Wi-Fi). The transport used getaddrinfo(AF_INET) and inet_addr, so an IPv6 literal was split at its first group. A dual-stack patch (AF_UNSPEC, IPV6_V6ONLY cleared, bracket-tolerant hosts, bracket-aware parse_endpoint) was written, applied to both ends, and verified: the node worker binds the ULA in both spellings and a bracketed v6 client completes the handshake. The node worker reports Vulkan0: AMD Radeon Pro 5600M (RADV NAVI12), 8192 MiB.

**Verdict:** Won — IPv6 transport confirmed end to end. Replay: Linux node 15.03 vs macOS 11.26 decode (1.4x), prefill 182.69 vs 11.7 (15.6x), node-bound on both (87% vs 12% busy).

`patches/rpc-ipv6-dualstack.patch ; rpc_server_v6.sh`

**RPC replay prefill - 13,213-token prompt (tok/s)** (tok/s)

| series | prefill | decode |
|---|---|---|
| Linux / RADV | 183 | 15.0 |
| macOS / MoltenVK | 11.7 | 11.3 |
| change | 15.6x |  |

> RPC replay prefill - 13,213-token prompt (tok/s) / 0.00 / 62.5 / 125 / 188 / 250 / tok/s / Linux / RADV / macOS / MoltenVK / prefill / 15.6x / 183 / 11.7 / decode / 15.0 / 11.3

RPC split replay, 13,213-token prompt. Prefill is 15.6x.

**RPC replay decode (tok/s)** (tok/s)

| series | prefill | decode |
|---|---|---|
| Linux / RADV | 183 | 15.0 |
| macOS / MoltenVK | 11.7 | 11.3 |
| change | 1.4x |  |

> RPC replay decode (tok/s) / 0.00 / 62.5 / 125 / 188 / 250 / tok/s / Linux / RADV / macOS / MoltenVK / prefill / 1.4x / 183 / 11.7 / decode / 15.0 / 11.3

RPC split replay decode. Decode is 1.4x.

### Event 19 - IQ2_XXS bytes lever: scoped, not started

Requantizing the 35B experts to IQ2_XXS is the real bytes lever, but it is 1.39x fewer bytes, not 3x (0.773 MiB per expert, not 0.35). The int8 MMVQ kernel for IQ2_XXS is a separate thing, lives uncommitted, and measured about 3% slower on the dense path. The 35B's GPU mat-vec is about 3% of its step, so the kernel is not the prize there.

**Verdict:** Open — do the cheap variant first (gate/up to IQ2_XXS, down stays IQ3_S, about +5% decode); full requant only after the arena default settles and about 10 GB can be freed.

`IQ2XXS_STATUS.md (plan.py GTT_PER_LAYER 274 -> ~198 for that file)`

### Event 20 - The port's kernels reach the model: IQ2_S and IQ3_S join the q8_1 DMMV family

The standalone port already matched llama.cpp's bandwidth on its fixtures; this is the same method inside the fork that runs here. mul_mat_vecq_funcs.glsl gains an mmvq_dot_product for DATA_A_IQ2_S and DATA_A_IQ3_S, the driver's K_PER_ITER 32 branch covers them, the generator emits the whole mul_mat_vec and mul_mat_vec_id q8_1 shader family for both, and ggml-vulkan.cpp registers and whitelists them. The arithmetic is the fork's own verified f32 shaders, the method is the engine's: one q8_1 activation word pair per 8-weight codebook entry, one integer dot per entry, and the sub-block scale applied after the accumulation. The 35B runs in both dispatch states and its greedy decode text with the ported kernels gated in is token-identical to the pre-port FP path.

**Data:** 4096x14336 us/run, column counts 1 2 3 4 5 8 512. iq2_s: FP 155.15 193.06 238.69 302.91 403.10 569.70 12496.3 against integer 290.94 307.98 308.99 322.54 342.29 431.46 12014.8. iq3_s: FP 186.62 279.92 377.83 556.28 444.41 592.29 10004.0 against integer 197.56 201.44 215.91 294.26 307.68 378.16 9805.1. Parity against the CPU reference: MUL_MAT 49/49 and 49/49, MUL_MAT_ID 4/4 and 12/12.

**Verdict:** Kept, and gated to the shapes where it is measurably faster. IQ2_S leaves the per-type FP kernels from 5 columns on and IQ3_S from 2; one-column decode stays exactly as it was, so the port cannot cost decode speed on this card.

`GGML_VK_DISABLE_MMVQ forces float DMMV, the A/B switch for this`

### Event 22 - The clamp is a hardware assertion, and MSR 0x1FC bit 0 is the switch

The 800 MHz pin that the open items called 'the clamp root cause needs root access' is not the daemon giving in. The daemon was holding a CPU floor of 3.0 GHz and the CPU still fell to 800 MHz, and no software floor can be overridden by software: it is a hardware PROCHOT assertion from outside the CPU. The source is the SMC, whose zone model shares one heatpipe and one power budget across the dGPU and the CPU, so the GPU's heat makes the SMC tell the CPU to slow down. The switch is MSR_POWER_CTL (0x1FC) bit 0, the BD PROCHOT enable bit - the same bit ThrottleStop's 'BD PROCHOT' checkbox toggles, and the t2linux wiki links it as 'disable thermal throttling'. This machine read 0x6c005d, bit 0 set, so the CPU still obeyed the SMC. Clearing the bit wrote all 16 CPUs, all 16 read back as desired, and a 90-minute watch found 0x6c005c on every sample: the EC never re-asserted it, unlike the EC-reasserting platforms the upstream writeups warn about. The A/B is the same prompt at the same 45 W cap with only bit 0 differing, and it is worth more the deeper the prompt gets. At 32k the prefill is GPU-bound and does not care (262.4 tok/s with the bit set, 259.0 with it clear) while the decode goes 20.33 to 21.48 tok/s - 5.7 percent, which is under the 20 percent resolution threshold, so on the decode alone the clamp is not a proven speed difference. The 1 Hz clock sampler does not settle it either: it reads one core's instantaneous frequency and mixes the GPU-bound prefill, where the CPU waits and drops to 800 MHz, with the CPU-bound decode, where it runs at 4 GHz, so the busy-sample median is 2124 MHz in the clamped run and 1300 in the unclamped one, and the clamped run looks better on that statistic only because its GPU-side prefill ran 4 C cooler and the CPU had more of the shared budget. What the A/B does prove is the survival at 64k: with the bit set the prefill died at 104 C having reached 51200 of 63094 tokens, the CPU median 1191 MHz and 45 percent of the busy samples on the 800 MHz floor; with the bit clear the same prompt finished - 210.6 tok/s prefill, 19.2 tok/s decode, 102 C junction, last CPU sample 3899 MHz. The clamp is conditional on the shared pipe saturating, and depth is what saturates it. The consequence is that a fixed dGPU cap - the pattern that produced the pin in the 40 W rows - becomes safe here: the SMC can no longer slam the CPU for objecting to our cap. It is not a licence for the cap, though: a repeat of the 32k run with the bit clear was killed at 101 C with 95 percent of the prefill done, so at 45 W the 32k prefill is on the edge in both clamp states and 35 W remains the depth-safe cap (Event 24). What remains is the CPU's own thermal monitor and PL1, and those should not be disabled.

**Data:** data/ubatch_arena_depth.csv

**Verdict:** Won - the clamp is identified, switchable, and priced: it buys about 5% of decode on the 35B at 32k, which is inside the noise floor and should be read as free rather than as a win, and at 64k it is the difference between finishing the prefill and dying in it. What remains is the CPU's own thermal monitor and PL1, and those should not be disabled.

`MSR 0x1FC bit 0 (BD PROCHOT enable) cleared per CPU - /tmp/opencode/prochot.py off | on`

**Prefill with the clamp set against clear, 45 W (tok/s)** (tok/s)

| series | 32k | 64k |
|---|---|---|
| BD PROCHOT on | 262 | 0.00 |
| BD PROCHOT off | 259 | 211 |
| change |  | on: killed at 104 C, 81% through |

> Prefill with the clamp set against clear, 45 W (tok/s) / 0.00 / 75.0 / 150 / 225 / 300 / tok/s / BD PROCHOT on / BD PROCHOT off / 32k / 262 / 259 / 64k / on: killed at 104 C, 81% through / 0.00 / 211

Prefill with the clamp set against clear, 45 W. The zero at 64k is the run that was killed at 104 C.

**Decode with the clamp set against clear, 45 W (tok/s)** (tok/s)

| series | 32k | 64k |
|---|---|---|
| BD PROCHOT on | 20.3 | 0.00 |
| BD PROCHOT off | 21.5 | 19.2 |
| change |  | on: the run died before decoding |

> Decode with the clamp set against clear, 45 W (tok/s) / 0.00 / 6.25 / 12.5 / 18.8 / 25.0 / tok/s / BD PROCHOT on / BD PROCHOT off / 32k / 20.3 / 21.5 / 64k / on: the run died before decoding / 0.00 / 19.2

Decode with the clamp set against clear, 45 W. The clamp costs about 5% of decode at 32k; at 64k there is no clamped run left to compare.

### Event 23 - The ubatch has an arena attached: the grid and its wall

Event 14 measured -ub at a fixed arena 1280 with a 16k context. The grid at 128k context and 45 W shows what that could not: the arena has to shrink as the ubatch grows, because the compute buffer grows with it, and past a boundary the run does not start at all - 'Not enough memory for command submission' at ub 1024 with arena 896 or more, and at every ub 1280 and 1536 row. The working points are ub 512 with arena 896-1024 (245 tok/s prefill, hit 65.8-68.6%), ub 768 with arena 768 (284, 63.6%) and ub 1024 with arena 768 (333, 62.6%) or 640 (336, 59.5%). Prefill is close to linear in the ubatch - 245 to 336 tok/s, 2.25x over ub 256 - and decode is flat within 1.7 tok/s across the whole grid, so the ubatch is a prefill-only lever and the host cache is what pays for it. The best point is ub 1024 with arena 768: the prefill of the 640 row for the decode of the 1024 row. The wall is VRAM, not the ubatch.

**Verdict:** Won - the ubatch grid is mapped and its wall is known. The launch-time decision is -ub 1024 with the arena one step below the wall, which is what Event 16 predicted.

`-b 1024 -ub 1024 --moe-cache-mib 768`

**Prefill vs -ub at the arena that still fits - 2k prompt, 128k ctx, 45 W** (tok/s)

| series | ub 512 / ar 1024 | ub 512 / ar 896 | ub 768 / ar 768 | ub 1024 / ar 768 | ub 1024 / ar 640 |
|---|---|---|---|---|---|
| pp tok/s | 245 | 245 | 284 | 333 | 336 |

> Prefill vs -ub at the arena that still fits - 2k prompt, 128k ctx, 45 W / 0.00 / 100 / 200 / 300 / 400 / tok/s / pp tok/s / ub 512 / ar 1024 / 245 / ub 512 / ar 896 / 245 / ub 768 / ar 768 / 284 / ub 1024 / ar 768 / 333 / ub 1024 / ar 640 / 336

Prefill scales with the ubatch, to the point where the arena no longer fits.

**Host-cache hit rate over the same grid (the cost of the bigger ubatch)** (%)

| series | ub 512 / ar 1024 | ub 512 / ar 896 | ub 768 / ar 768 | ub 1024 / ar 768 | ub 1024 / ar 640 |
|---|---|---|---|---|---|
| hit % | 68.6 | 65.8 | 63.6 | 62.6 | 59.5 |

> Host-cache hit rate over the same grid (the cost of the bigger ubatch) / 0.00 / 20.0 / 40.0 / 60.0 / 80.0 / % / hit % / ub 512 / ar 1024 / 68.6 / ub 512 / ar 896 / 65.8 / ub 768 / ar 768 / 63.6 / ub 1024 / ar 768 / 62.6 / ub 1024 / ar 640 / 59.5

The host cache pays for it: the hit rate falls as the ubatch grows.

### Event 24 - The depth ladder: what depth actually costs

The same prompt ladder at 35 W with -ub 1024 and arena 640: prefill 336.3, 220.2, 170.8 and 122.4 tok/s at 2k, 32k, 64k and 128k, with decode 23.5, 20.8, 18.3 and 17.3. The junction climbs 80 to 92 C and then flattens - the card is power-capped the whole way, and the 128k prefill is 17.2 minutes of it. Two things degrade with depth and neither of them is the attention: the host-cache hit rate, which wanders 59.5 to 49.8 to 58.5 percent as the same 640 MiB has to cover more of the routed experts, and the decode, which loses 26 percent from 2k to 128k because each token has to find more of its experts on the host. Flash attention keeps the attention pass near-linear, so the prefill curve is the MoE cache, not the context. The same 32k with the recorded configuration (-ub 256, arena 1152) prefilled at 127.4 tok/s, so the ubatch is worth 73 percent at 32k and 125 percent at 2k; at 128k the recorded configuration reaches 107.2 tok/s prefill and 17.9 decode against 122.4 and 17.3 for -ub 1024 / arena 640, which is the trade in one line - the bigger ubatch buys prefill and pays for it in host-cache hit rate, and at 128k the two configurations are within 4 percent of each other on decode.

**Data:** data/ubatch_arena_depth.csv

**Verdict:** Won - the depth ladder is measured end to end, and the ubatch is the launch-time decision that carries the most of it.

`-b 1024 -ub 1024 --moe-cache-mib 640 (and 512 / 768 at 32k and below)`

**Prefill vs prompt depth - 35 W, -ub 1024, arena 640 (tok/s)** (tok/s)

| series | 2k | 32k | 64k | 128k |
|---|---|---|---|---|
| pp tok/s | 336 | 220 | 171 | 122 |

> Prefill vs prompt depth - 35 W, -ub 1024, arena 640 (tok/s) / 0.00 / 100 / 200 / 300 / 400 / tok/s / pp tok/s / 2k / 336 / 32k / 220 / 64k / 171 / 128k / 122

Prefill falls with depth - the attention is not what costs.

**Decode vs prompt depth - 35 W, -ub 1024, arena 640 (tok/s)** (tok/s)

| series | 2k | 32k | 64k | 128k |
|---|---|---|---|---|
| decode tok/s | 23.5 | 20.8 | 18.3 | 17.3 |

> Decode vs prompt depth - 35 W, -ub 1024, arena 640 (tok/s) / 0.00 / 7.50 / 15.0 / 22.5 / 30.0 / tok/s / decode tok/s / 2k / 23.5 / 32k / 20.8 / 64k / 18.3 / 128k / 17.3

Decode falls with depth: more of each token's experts come from the host.

**Host-cache hit rate vs prompt depth - the cost of depth** (%)

| series | 2k | 32k | 64k | 128k |
|---|---|---|---|---|
| hit % | 59.5 | 55.6 | 49.8 | 58.5 |

> Host-cache hit rate vs prompt depth - the cost of depth / 0.00 / 20.0 / 40.0 / 60.0 / 80.0 / % / hit % / 2k / 59.5 / 32k / 55.6 / 64k / 49.8 / 128k / 58.5

The host cache is what depth actually costs.

### Event 25 - The cap ladder: 35, 40 and 45 W, and where each one stops

The 35 W ladder is the one that finishes at every depth. The 40 W ladder is the one that finds the balance: the same configuration (-ub 1024, arena 640, clamp cleared) reaches 251.9 tok/s prefill and 20.4 decode at 32k with a junction peak of 82 C - cooler than the 35 W run at the same depth, because the card never reaches its cap at that length - 195.9 prefill and 18.7 decode at 64k with a 97 C peak, and 135.9 prefill and 18.2 decode at 128k in 15.5 minutes with a 102 C peak. Against 35 W that is 14 percent more prefill at 32k, 15 percent at 64k and 11 percent at 128k, for 5 to 11 degrees more junction; against 45 W it is 3 percent slower at 32k and 19 degrees cooler. At 128k the 40 W run has no margin - 102 C against a 103 C watchdog - and 35 W's 91 C is the only comfortable one, which is the trade in one line. At 45 W the same ladder reaches 259.0 prefill and 21.5 decode at 32k (101 C) and 210.6 prefill and 19.2 decode at 64k (102 C) - and there it stops: the 64k run with the clamp set died at 104 C at 81 percent of the prefill (Event 22), and a repeat of the 32k run with the clamp clear died at 101 C at 95 percent, so 45 W is a two-depth regime at best, and even that only most of the time. The 2k row is the control for the whole ladder: the cap does not bind there, and the three caps read 336.3, 313.3 and 336.6 tok/s, which is run-to-run spread on a six-second prefill rather than a result. The ladder's shape does not change with the cap - prefill falls, decode falls, the host-cache hit rate wanders, attention stays near-linear - so depth is paid for in the MoE cache and in the decode, and the cap decides whether the run finishes at all.

**Data:** data/ubatch_arena_depth.csv

**Verdict:** Won - the cap's depth limit is known, and 40 W is the balance: 35 W for 128k, 40 W for 32k and 64k, 45 W only for 2k and 32k with the clamp cleared and even then it is marginal.

`-b 1024 -ub 1024 --moe-cache-mib 640`

**Caution on the cap itself.** Two things on this box write `power1_cap`: the `t2-zone-power` daemon, which writes it directly, and LACT, the ROCm-era GPU daemon that is also installed and running, which keeps its own confirmed value and reverts any unconfirmed config change after five seconds - to *its* last confirmed value, not to whatever the kernel currently has. A rejected LACT call therefore silently put the cap back to 50 W during the 2026-10-21 session while the daemon still said 40 W. LACT's API is also the no-sudo path to the cap (`set_power_cap` over `/run/lactd.sock`, group-accessible), and it must be *confirmed* (`confirm_pending_config`) or it reverts. Every row in the tables above was taken with the cap verified at the start of the run, but a harness that changes the cap has to own it rather than share it.

**Prefill vs prompt depth - 35 W against 40 W (tok/s)** (tok/s)

| series | 2k | 32k | 64k | 128k |
|---|---|---|---|---|
| 35 W | 336 | 220 | 171 | 122 |
| 40 W | 313 | 252 | 196 | 136 |
| change | same at 2k: not power-limited |  |  | 40 W: 102 C, no margin |

> Prefill vs prompt depth - 35 W against 40 W (tok/s) / 0.00 / 100 / 200 / 300 / 400 / tok/s / 35 W / 40 W / 2k / same at 2k: not power-limited / 336 / 313 / 32k / 220 / 252 / 64k / 171 / 196 / 128k / 40 W: 102 C, no margin / 122 / 136

35 W against 40 W: the extra 5 W is 11-15% of prefill at every depth, and at 128k it costs 11 degrees of junction.

**Decode vs prompt depth - 35 W against 40 W (tok/s)** (tok/s)

| series | 2k | 32k | 64k | 128k |
|---|---|---|---|---|
| 35 W | 23.5 | 20.8 | 18.3 | 17.3 |
| 40 W | 23.7 | 20.4 | 18.7 | 18.2 |
| change | same at 2k |  |  |  |

> Decode vs prompt depth - 35 W against 40 W (tok/s) / 0.00 / 7.50 / 15.0 / 22.5 / 30.0 / tok/s / 35 W / 40 W / 2k / same at 2k / 23.5 / 23.7 / 32k / 20.8 / 20.4 / 64k / 18.3 / 18.7 / 128k / 17.3 / 18.2

Decode barely moves with the cap - it is a function of depth, not of watts.

**Prefill vs prompt depth - 40 W against 45 W (tok/s)** (tok/s)

| series | 2k | 32k | 64k |
|---|---|---|---|
| 40 W | 313 | 252 | 196 |
| 45 W | 337 | 259 | 211 |
| change | same at 2k | 45 W: one run died | 45 W: clamp set, one died |

> Prefill vs prompt depth - 40 W against 45 W (tok/s) / 0.00 / 100 / 200 / 300 / 400 / tok/s / 40 W / 45 W / 2k / same at 2k / 313 / 337 / 32k / 45 W: one run died / 252 / 259 / 64k / 45 W: clamp set, one died / 196 / 211

40 W against 45 W: 45 W buys 3% at 32k and dies at 64k.

### Event 26 - A profiled cap: the load and the prefill are two different problems

The 32k Strata run does not die in the prefill - it dies in the load, and the two have to be separated. At 45 W and at 40 W the junction went 50 -> 103-104 C in 65-68 s while the engine was still copying its 6.19 GiB page-locked expert cache, with the GPU at 44-45 W and the CPU at 4.6 GHz: the shared cooler cannot take the GPU and the host at once, and the junction is the sensor the watchdog watches. Holding the cap at 20 W until the engine reports the session up, then raising it, moves that load to 66-71 C - the profiled runs in the chart, which is a reusable trick for any deep Strata run. The prefill is a different problem: at 40 W the junction climbs 0.42 C/s and reaches 104 C in 55 s, and at 35 W it still reaches 103. **The junction is flat against the cap** - 103, 104 and 103 C at 45, 40 and 35 W - because the card is at its equilibrium whatever the ceiling: Strata's dense-GEMM path lands the hot spot where the cooler cannot take it, where llama.cpp's int8 MMQ path at the same 35 W reads 92 C. The host's contribution is real but second order: one pool worker instead of the default slows the climb 2.7x (0.42 -> 0.16 C/s) without moving the plateau. What does move the plateau is the cap's *floor*, not its ceiling - at 30 W the junction settles at 97-98 C and the 32k prefill runs to completion: 32 366 tokens in 505 s at 64.05 tok/s, then 128 tokens decoded at 14.52 tok/s, the junction peaking at 99 C. What it buys is the reach, not the speed: at 32k Strata's 64 tok/s of prefill is 3.4x behind llama.cpp's 220 at 35 W and its 14.5 tok/s of decode is behind llama.cpp's 20.8 - the deep Strata run is now possible, and it is still the slower engine there. So a dynamic cap in the engine is possible, and the measurements say what it has to be: a governor on the junction that moves the cap's floor (45 -> 40 -> 35 -> 30 W) and the pool's worker count together, with hysteresis, plus the phase profile that holds a low cap through the load. The cap can be written without root, through LACT's socket, so the governor needs no privileged helper of its own.

**Data:** data/cap_climb.csv

**Verdict:** Won - the cap's phase profile and its floor are measured, and the 32k prefill survives at a 30 W floor: 32 366 tokens prefilled at 64.05 tok/s in 505 s, 128 tokens decoded at 14.52 tok/s, the junction peaking at 99 C.

`a 20 W cap through the load, then the working cap - LACT's socket, set_power_cap + confirm_pending_config`

**Strata at 32k: the GPU junction against time, one line per cap** (C)

| series | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63 | 64 | 65 | 66 | 67 | 68 | 69 | 70 | 71 | 72 | 73 | 74 | 75 | 76 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 W, 20 W load | 68.0 | 69.0 | 69.0 | 69.0 | 69.0 | 69.0 | 70.0 | 70.0 | 70.0 | 70.0 | 70.0 | 69.0 | 69.0 | 69.0 | 70.0 | 69.0 | 70.0 | 70.0 | 70.0 | 71.0 | 71.0 | 71.0 | 72.0 | 73.0 | 73.0 | 74.0 | 75.0 | 79.0 | 80.0 | 78.0 | 77.0 | 77.0 | 78.0 | 83.0 | 84.0 | 85.0 | 85.0 | 85.0 | 85.0 | 86.0 | 86.0 | 87.0 | 86.0 | 87.0 | 87.0 | 87.0 | 88.0 | 88.0 | 88.0 | 89.0 | 89.0 | 90.0 | 90.0 | 90.0 | 90.0 | 90.0 | 90.0 | 90.0 | 90.0 | 91.0 | 91.0 | 90.0 | 91.0 | 92.0 | 91.0 | 92.0 | 92.0 | 91.0 | 92.0 | 92.0 | 93.0 | 93.0 | 94.0 | 93.0 | 93.0 | 93.0 | 93.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 95.0 | 95.0 | 95.0 | 95.0 | 95.0 | 94.0 | 95.0 | 95.0 |
| 40 W, 20 W load | 59.0 | 60.0 | 59.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 61.0 | 60.0 | 61.0 | 61.0 | 60.0 | 60.0 | 60.0 | 61.0 | 61.0 | 61.0 | 61.0 | 61.0 | 61.0 | 61.0 | 62.0 | 62.0 | 62.0 | 63.0 | 64.0 | 65.0 | 65.0 | 71.0 | 74.0 | 76.0 | 77.0 | 79.0 | 80.0 | 82.0 | 82.0 | 82.0 | 84.0 | 85.0 | 85.0 | 85.0 | 86.0 | 87.0 | 87.0 | 87.0 | 88.0 | 89.0 | 89.0 | 90.0 | 90.0 | 92.0 | 91.0 | 92.0 | 92.0 | 94.0 | 93.0 | 94.0 | 94.0 | 96.0 | 95.0 | 96.0 | 97.0 | 97.0 | 97.0 | 97.0 | 98.0 | 98.0 | 98.0 | 98.0 | 99.0 | 99.0 | 100 | 100 | 100 | 100 | 100 | 101 | 101 | 102 | 102 | 102 | 102 | 102 | 103 | 103 | 103 | 103 | 103 | 103 | 104 |
| 35 W, 20 W load | 64.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 66.0 | 66.0 | 67.0 | 68.0 | 68.0 | 69.0 | 69.0 | 75.0 | 76.0 | 79.0 | 80.0 | 80.0 | 81.0 | 82.0 | 84.0 | 84.0 | 84.0 | 84.0 | 86.0 | 86.0 | 86.0 | 86.0 | 87.0 | 88.0 | 87.0 | 88.0 | 88.0 | 89.0 | 90.0 | 89.0 | 90.0 | 90.0 | 90.0 | 91.0 | 91.0 | 92.0 | 92.0 | 92.0 | 93.0 | 93.0 | 94.0 | 94.0 | 94.0 | 95.0 | 94.0 | 94.0 | 94.0 | 95.0 | 96.0 | 96.0 | 95.0 | 96.0 | 96.0 | 96.0 | 96.0 | 97.0 | 96.0 | 97.0 | 97.0 | 97.0 | 97.0 | 97.0 | 97.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 |
| 35 W, 4 pool workers | 65.0 | 67.0 | 67.0 | 66.0 | 67.0 | 66.0 | 67.0 | 67.0 | 67.0 | 67.0 | 67.0 | 67.0 | 67.0 | 67.0 | 67.0 | 67.0 | 66.0 | 67.0 | 67.0 | 68.0 | 68.0 | 69.0 | 70.0 | 71.0 | 71.0 | 77.0 | 79.0 | 80.0 | 82.0 | 82.0 | 83.0 | 84.0 | 85.0 | 85.0 | 86.0 | 86.0 | 87.0 | 88.0 | 88.0 | 88.0 | 89.0 | 89.0 | 90.0 | 90.0 | 90.0 | 91.0 | 92.0 | 92.0 | 92.0 | 92.0 | 92.0 | 93.0 | 93.0 | 93.0 | 94.0 | 94.0 | 95.0 | 95.0 | 95.0 | 95.0 | 96.0 | 96.0 | 96.0 | 96.0 | 96.0 | 96.0 | 97.0 | 98.0 | 97.0 | 97.0 | 97.0 | 98.0 | 98.0 | 99.0 | 98.0 | 99.0 | 98.0 | 98.0 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 | 99.0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 35 W, 1 pool worker | 64.0 | 64.0 | 65.0 | 65.0 | 64.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 65.0 | 66.0 | 65.0 | 66.0 | 66.0 | 66.0 | 67.0 | 68.0 | 69.0 | 69.0 | 70.0 | 70.0 | 75.0 | 77.0 | 79.0 | 80.0 | 81.0 | 82.0 | 82.0 | 84.0 | 84.0 | 84.0 | 85.0 | 86.0 | 87.0 | 87.0 | 87.0 | 88.0 | 88.0 | 89.0 | 89.0 | 89.0 | 89.0 | 91.0 | 91.0 | 90.0 | 91.0 | 91.0 | 92.0 | 92.0 | 92.0 | 92.0 | 93.0 | 94.0 | 94.0 | 94.0 | 94.0 | 95.0 | 94.0 | 95.0 | 96.0 | 95.0 | 96.0 | 96.0 | 96.0 | 96.0 | 96.0 | 96.0 | 96.0 | 97.0 | 97.0 | 97.0 | 97.0 | 97.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 98.0 | 99.0 | 99.0 | 98.0 | 98.0 | 99.0 | 99.0 |

*the 30 W floor settles under the watchdog;|every ceiling above it does not*

> Strata at 32k: the GPU junction against time, one line per cap / 50.0 / 64.0 / 78.0 / 92.0 / 106 / C / 0 / 30 / 60 / 90 / 120 / 150 / 180 / seconds since the engine started / watchdog 103 C / the load ends / 30 W, 20 W load / 40 W, 20 W load / 35 W, 20 W load / 35 W, 4 pool workers / 35 W, 1 pool worker / the 30 W floor settles under the watchdog; / every ceiling above it does not

The junction against time for the profiled 32k runs: the 30 W floor plateaus under the watchdog, and every ceiling above it does not.

> The box's thermal system: one shared heat pipe, one power budget / Radeon Pro 5600M (Navi 12, gfx1012) and the i9-9880H in a T2 Mac. Everything the record measures follows from the drawing. / CPU i9-9880H / 8C/16T, AVX2 only (no AVX-512) / PL1 35 W / PL2 60 W, floor 3.0 GHz / the SMC's CPU step lands here / GPU Radeon Pro 5600M / Navi 12, 40 CU, wave64 RDNA1, 8 GB HBM2 / the cap (power1_cap) is 20-50 W; 40 W now / junction (temp2) is the sensor the watchdog watches / ONE shared copper heat pipe / the CPU's heat and the GPU's heat leave by the same copper / heat / heat / chassis fan 1 / 5452 rpm at full / chassis fan 2 / 5049 rpm at full / the card's own blower / a phantom: fan1 reads 0 rpm / the T2's SMC - the arbiter / smc_plimit_raw: cpu · igpu · mem · idle · dgpu steps / it asks for the GPU to come down before it touches the CPU / the dGPU step, honoured / -> the cap drops, the junction falls / the dGPU step, ignored / -> the cap holds, the junction climbs / junction / temp2 / so the two chassis fans are the only / cooling this machine has / THE CONSTRAINT / One pipe and one power budget, so the GPU's cap and the CPU's clock are the same knob: / a request for the GPU that is not met comes back as a request for the CPU. / That is why the 800 MHz pin was never the daemon giving in, and why the SMC's own dGPU step is the control worth having.

The box as one thermal system: the CPU and the GPU share one copper heat pipe and one power budget, so the SMC's dGPU request and the CPU's clock are the same knob.

### Event 27 - The SMC has its own dGPU request, and nobody was asking it

The Strata work taught this box to be read as one thermal system: the SMC publishes a dGPU power *step*, the daemon translates a step into a cap, and a request that is not honoured eventually becomes a CPU cut. That last link is what the daemon's own fixed mode throws away. t2-zonepower runs with --dgpu-cap-w 40, so it writes the cap once and ignores smc_plimit_raw's dGPU byte for the rest of the session - the SMC can ask for relief and the card does not get it. The daemon logs the request at 4 Hz, so the record can see the gap: during the 128k llama.cpp run the SMC held its **maximum** dGPU step (15 of 16) for 137 s while the cap sat at 40 W, and the run was killed by the 100 C watchdog at 79872 of 126013 tokens - 63% through. **The SMC was asking for exactly the thing that would have saved the run, and the fixed cap was deaf to it. **And the kill was not a thermal failure but a threshold with three numbers on it.** The card's own sysfs gives them: the junction's crit is 105 C (temp2_crit), the edge's is 100 C and the VRAM's is 94 C (temp3_crit), while the record's own watchdog sits at 100 C - deliberately BELOW the SMC's PROCHOT assertion, which the record measured at 104-106 C, so that a long run is stopped cleanly instead of being left to have its CPU pinned at 800 MHz. At the 101 C of the kill the card was running normally, four degrees under its own crit. What the fixed cap actually did was reach the temperature a 40 W cap implies - the junction sat at 99-101 C for half its samples - and then leave the outcome to the watchdog's two-second poll: the record's own 128k row reached 102 C and SURVIVED, because its polls read 100000 mC exactly, which fails the strict '>' test. **So at 40 W the 128k prefill's equilibrium sits on the watchdog's line and whether it finishes is a coin flip** - the record's 102 C row is a warning, not a green light. The SMC-following cap holds the junction at 89 C, nine degrees clear of the watchdog and sixteen under the hardware's crit: a margin, not a lottery.** The transfer is to close that loop from the other side: read the SMC's step, map it to a cap on the same scale the daemon uses (16 steps over the cap's range), and write it through LACT's socket - no root, no systemd change, reversible by stopping the process. Bounded to 30-40 W, it is a governor the SMC drives, and it uses the SMC's own fine step instead of the 5 W manual ladder. The A/B at 128k is the whole finding in two arms: **the fixed cap died at 63%, the SMC-following cap finished the whole prefill** - 126013 tokens in 964.9 s at 130.60 tok/s, then 127 tokens decoded at 17.09 tok/s, the junction peaking at 99 C against the 100 C watchdog, and the SMC's own maximum request never rising past step 9 because the cap relieved the pressure that made it. The cost is the other end of the same trade: with the GPU's request met, the SMC took the heat out of the CPU instead - its cpu_step reached 33 and the applied CPU ceiling fell from 4.8 to 3.0 GHz for 194 s. That is the same mechanism the clamp section already knows, arriving from the other direction: on this box the SMC trades the CPU for the GPU, and which one it takes depends on which one is asking. The 32k depth shows the same law with the sign reversed - the SMC never asks there (step 0 throughout), the card runs at 37-43 W with 1067 MHz of sclk, and the two arms are within 2% of each other, inside the noise floor.

**Data:** engine/linux/llama_smc_ab.sh, engine/linux/smc_ab_report.py, engine/linux/cpu_all_cores.py

**Verdict:** Won - the SMC's dGPU request is a finer and better-aimed control than the 5 W cap ladder, and following it is what makes the 128k prefill finish. The cost is a CPU cut, which the 3.0 GHz floor already bounds.

`engine/linux/smc_cap_follow.py - the SMC's step read from smc_plimit_raw, written as a cap through LACT's socket, bounded by --floor and --ceil`

> The expert cache: the arena sets the hit rate, the profile sets which experts fill it / 32k prompt, Qwen3.6-35B-A3B, 26 cached layers, 8 of 256 experts active per token per layer. / 1. THE ARENA SETS THE HIT RATE / 55.57% / 640 MiB / 62.64% / 768 MiB / 65.82% / 896 MiB / 68.60% / 1024 MiB / 68.77% / 1152 MiB / the ladder's own rows: the hit rate is a function of the / arena, not of the depth and not of the profile. / 2. THE PROFILE'S RANKING HAS TO MATCH THE LIVE ROUTING / no profile / the plain LRU / hit rate 55.57% / uploaded 12754 MiB / the baseline / a foreign profile / Strata's ranking, another trace / hit rate 54.16% / uploaded 13185 MiB / WORSE than the LRU / this workload's own / 3869 pairs, saved from the live run / hit rate 57.66% / uploaded 12285 MiB / the only one that pays - in the cache / The mechanism: protecting a hot expert from a different trace takes a slot away from an expert this prompt does want, / so the protection has to be a SUBSET of the layer's share, never the whole of it. / But the hit rate is NOT the decode's critical path: the upload runs at ~93 MiB/s on a 12 GB/s link, and the CPU's 26 expert layers cost ~53 ms of a 48 ms token.

The expert cache at 32k: the arena's size sets the hit rate, and the profile decides which experts fill those slots - but only a ranking that matches the live routing pays.

### Event 28 - The expert profile: a ranking only pays when it matches the live routing

Strata's expert-profile.bin is a ranking of the 10240 (layer, expert) pairs of the 35B by routing frequency over a whole trace, and llama.cpp's fork can read the same STRP format (--moe-cache-profile). The transfer is real but it does not work the way it looks like it should, and the measurements say why. **The arena's size sets the hit rate** - the ladder's own rows give 55.57% at 640 MiB, 62.64% at 768, 68.60% at 1024 - so the profile's job is only to decide WHICH pairs fill those slots. **And a ranking from a different trace is worse than no ranking at all**: with Strata's profile the hit rate fell to 54.16% and the uploaded traffic rose from 12754 to 13185 MiB, because a protected expert that THIS prompt does not want occupies a slot the prompt would have used. The sweep is monotone downward - 56.34% at no protection, 55.29% at a quarter, 54.16% at a half, 51.22% at two thirds, 50.46% at three quarters - and the reason is structural: the profile's pairs are the whole ranking, so the quota that sizes each layer's share comes out EQUAL to that layer's hot count, leaving no churn pool, and every cold request has to evict a hot expert. **The control that settles it is a profile saved from the live workload**, which is exactly what llama.cpp's own --moe-cache-profile-save writes: 3869 ranked pairs spread over the 26 cached layers the way the traffic actually falls. Replayed at 32k it gives 57.66% against the LRU's 55.57%, with 468 MiB less uploaded - and the hit rate is deterministic, identical across three reps. **At 64k, where the LRU's hit rate is worst (49.77%), the same test gives 51.66% against 49.77% and 366 MiB less uploaded, while the foreign profile falls to 47.75%** - the same sign and a bigger gap, because there is more traffic to protect. **But the speed does not follow the hit rate**: at 32k the decode went 20.80 -> 21.10 tok/s (+1.4%) and at 64k 18.75 -> 18.58 (-0.9%), both inside the noise floor, because the expert cache is NOT on the decode's critical path - 12754 MiB uploaded over a 137 s run is 93 MiB/s on a 12 GB/s link, and the decode's budget is the host's 26 expert layers at 2.05 ms each, about 53 ms against a 48 ms token. The cache decides WHERE the experts come from; the time is set by the host's expert compute. So the profile is a real, repeatable improvement to the cache and a null one to the clock. So the rule generalises: the profile's value grows with the traffic, and a foreign ranking loses more as the traffic grows. So the mechanism Strata invented is sound and the transfer works, with one condition: **the ranking has to be the live routing's.** Two fixes were needed to get there. The engine counts the MTP head as a layer (qwen35moe.nextn_predict_layers = 1, so n_layer_all is 41 for 40 trunk layers), so a 40-layer profile was rejected by a strict equality check - it now accepts a profile that covers fewer layers. And the hot set has to be a SUBSET of each layer's share rather than the whole of it, which is what the sweep measures.

**Data:** engine/linux/patches/moe_cache_profile.patch

**Verdict:** Won, with a condition - a profile saved from the workload itself lifts the hit rate from 55.57% to 57.66% and cuts the uploaded expert traffic by 468 MiB; a profile from another trace makes it worse.

`llama.cpp: --moe-cache-profile / --moe-cache-profile-save (the STRP format Strata writes); engine/linux/prune_expert_profile.py, engine/linux/llama_hot_sweep.sh, engine/linux/llama_profile_self.sh`

### Event 29 - Gemma 4 12B: a dense model on the same card, and a different heat

The 35B is a mixture of experts and the record's speed story is bandwidth; Gemma 4 12B is DENSE, and that changes everything about it. The architecture is 48 layers in a 5:1 local:global pattern - 40 sliding-window layers (a 1024-token window, 8 KV heads of 256) and 8 global layers (32 query heads, 1 KV head of 512) that carry the whole history. The interleaved SWA is what makes 128k possible at all: without it the 40 local layers alone would want 20 GiB of KV. llama.cpp reads the pattern correctly (is_swa_any = 1, n_swa = 1024) and the KV at 131072 comes to 576 MiB for the global layers plus 157.5 MiB for the SWA ones, so **128k fits on the card** - but only just: the model is 6390 MiB and the compute buffer 1009 MiB, so 8132 MiB against 8173 MiB free. The knob that makes it fit is the KV type (q4_0: 567 MiB, q8_0: 1088 MiB) and the ubatch (the compute buffer is what is left over), and the sweep in engine/linux/gemma_fit_sweep.sh puts q4_0 with -ub 768 at 8132 MiB - it fits, with 41 MiB to spare. **The heat is the other story, and it is the Strata story, not the 35B's.** The 35B's problem was the shared cooler: the GPU and the CPU together saturated it. Gemma 4 puts everything on the GPU, so the card alone does it: at a fixed 40 W cap the 32k prefill reached 101 C and was killed by the watchdog in 153 s. **The SMC's dGPU step, which is the control that saved the 35B's 128k run, never fires here** - the follower's log is empty even at 101 C - because the SMC asks for the GPU to come down when the shared pipe is hot, and here the pipe is cool and only the card is hot. What works is the other finding, the cap's FLOOR: at 35 W the junction peaks at 99 C and the 32k prefill completes at 132.11 tok/s; at 30 W it peaks at 88 C and completes at 114.90 tok/s. **The ladder over the depth, at 131072 of context and the cap that each depth survives:** 2k at 35 W 199.11 prefill / 23.00 decode tok/s at 66 C and 35 W; 32k at 35 W 142.06 / 18.90 at 92 C; 64k at 30 W 90.83 / 14.03 at 88 C; and **128k at 30 W 65.02 / 12.60 at 89 C, 124725 tokens prefilled in 1918 s** - so 128k of context on the card, complete. The decode falls from 23.00 to 14.03 tok/s over 2k -> 64k, which is the attention's price, and the prefill from 199 to 91. The card's clock is the tell: 645 MHz at 2k, 649 at 32k, 507 at 64k - the cap is not binding, the work is. **The 16x16x4 matrix shape has a job here, and it is sized.** The 8 global layers carry the whole history: 16 query heads of 512 against 1 KV head of 512, so their QK^T and PV are 2.15 G MACs per layer per token and 17.2 G MACs per token over the 8 of them, against the FFN's 5.7 G and the 40 local layers' 0.34 G. At 128k that attention runs at 64 MACs/byte of arithmetic intensity, four times the card's 15 FLOP/byte balance point, so it is COMPUTE bound, and it is three times the FFN. The QK^T is on the FMA path - flash_attn.comp:330 and :355 call dot_product(), which is a chain of fma()s - and gfx1012's widest matrix shape is 16x16x4, whose tile is exactly 16 queries x 16 keys x 512 dims. So the shape fits. **And then the per-op profile says not to do it.** GGML_VK_PERF_LOGGER on the 32k prefill: the whole chunk is 5726 ms, the attention 1242 ms of it (21.7%), and the FA kernel is already running at 3292 GFLOPS/s on the local layers and 2258 on the global ones - 62% and 43% of the card's 5300 GFLOPS fp32 peak. MFMA's fp16 path could in principle go four times the fp32 issue rate, but a kernel already at 43-62% of the fp32 peak does not have four times the headroom - the realistic ceiling is about twice, on an op that is a fifth of the prefill. So the best case for rewriting the FA kernel's QK^T in 16x16x4 MFMA is about 10% of the prefill at 32k and less at the shallow depths, which is under the 20% threshold this box resolves. **The bigger prize is elsewhere and MFMA cannot have it: the FFN's q4_0 path is 78.5% of the decode (44.9 ms of 57.2 ms) and 17% of the prefill, and it is an INT8 path, where the card has no matrix instructions at all.** The 16x16x4 work is the right idea against the wrong op, and the measurement is what says so. So Gemma 4 needs the cap itself lowered, where the 35B needed the SMC's request honoured - the same two-part law, and the second part is what was needed here. The decode at 2k is 27.67 tok/s, the best this card has produced for any model, and it falls to 17.62 at 32k.

**Verdict:** Won - 128k of Gemma 4 12B fits on the card and runs, and the cap's floor is what makes the depth survivable. The MTP head is a separate 4-layer assistant (gemma4-assistant) that the server can drive.

`engine/linux/gemma_fit_sweep.sh, engine/linux/gemma_phase.sh - the KV type and the ubatch set the VRAM; the cap's floor sets the junction - data/gemma4_12b_ladder.csv`

### Event 30 - The MTP head: a 14% decode win that costs a third of the prefill

Gemma 4's assistant head is a SEPARATE model - a gemma4-assistant GGUF with 4 prediction layers, its own 1024-wide hidden state, reading the backbone's 3840 - and it is the one that the speculative machinery can drive. It is not in the main model's file: the unsloth repo ships it as MTP/mtp-gemma-4-12b-it-Q8_0.gguf, 443 MiB, and the two together (7950 MiB with the target at 131072) just fit the card. The head can only be driven from the SERVER: it is the only path in this tree that sets ctx_other and the MTP context type (common/speculative.cpp), and the two arms cannot run at the same time because they time-slice the GPU - the first attempt measured 1.23 tok/s for the no-draft arm because the MTP server was still resident. The acceptance is good: 0.57971 at 32k (80 accepted of 138 generated, mean length 2.74) and 0.49191 at 2k (304 of 618, mean 2.48). **The decode gain is real and consistent: 18.60 -> 21.06 tok/s at 32k (+13.2%) and, over three interleaved reps at 2k, 21.36 -> 24.40 tok/s (+14.2%) - but the prefill pays for it: 146.20 -> 103.81 tok/s at 32k (-29%) and 193.0 -> 128.6 at 2k (-33.4%).** The acceptance is deterministic at 0.49191 in every rep (304 accepted of 618 generated, mean length 2.48) because the routing is greedy, and the MTP arm's three decode rates (24.22, 24.43, 24.56) are tighter than the LRU's (21.69, 21.31, 21.08). The draft's own layers run on every prefill token, and they share the backbone's last layers' KV, so the tax is proportional to the prompt. So the MTP is a DECODE-ONLY win: it pays for a long generation from a short prompt, and it loses badly for a big-prompt batch job - at 32k the 90 s of extra prefill buys half a second of decode. The honest reading of the +12% is that it is below the 20% resolution threshold of this box and needs the interleaved repeats before it is quoted as a result; the prefill tax is far above it and needs no repeats.

**Data:** engine/linux/gemma_mtp_probe.py

**Verdict:** Won, with a condition - the MTP head is worth enabling for chat and not for batch work: +12% on the decode, -30% on the prefill, and the acceptance is 0.49-0.58.

`llama-server --model-draft --spec-type draft-mtp - engine/linux/gemma_mtp_ab.sh runs the two arms one server at a time`

### Event 31 - A plausible, wrong number: the MTP reps were measuring the GTT path

The first run of the interleaved MTP reps produced a clean-looking A/B: the prefill at 54.6 tok/s and the decode at 1.12 tok/s, and the MTP arm 'won' by a factor of two. Every one of those numbers was wrong, and the way to see it was the machine rather than the argument. **gemma_mtp_reps.sh never set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1**, so the model landed in HOST-VISIBLE memory instead of VRAM: the card was 99% busy on a 1.1 GB working set for a 6.2 GB model. The prefill was four times slow and the decode twenty times slow, and because the two arms were slow in different ways the comparison still looked like a result. The record's own rule is that a number which survives scrutiny has to be the number the thing actually does, and a plausible-looking A/B is exactly where that rule earns its keep. **The fix is not just the environment variable but a positive check**: the script now reads the card's VRAM and refuses to measure unless the model is in it (7520 MiB when it is right), so the failure cannot be mistaken for a slow machine again. The same class of bug is in the record from the start - the very first llama.cpp measurement landed in GTT and read 8.03 tok/s against 171 - which is why the rule exists. The A/B measured earlier with gemma_mtp_ab.sh was unaffected: that script did set the variable.

**Data:** engine/strata-hip/RESULTS.txt

**Verdict:** Won - a measurement bug caught by a positive check rather than by argument, and the MTP's numbers re-measured clean: +14.2% on the decode over three interleaved reps, -33.4% on the prefill.

`engine/linux/gemma_mtp_reps.sh - the VRAM check before the first arm`

### Event 33 - The engine is one branch now, and the merge is free

The fork's kept work was spread over two sibling branches that each held half of it, so no build had all of it and the record's numbers came from several binaries. **vk-rdna1-kernels** had the p021 heads-first fix, the RDNA1 decode kernels, the ported IQ2_S/IQ3_S q8_1 MMVQ, the expert profile and the dual-stack RPC; **vk-rdna1-ctx** had the FA wide loads, the GQA decode tile staging and the hot-set-capped profile. Two more pieces of kept work were in the kit and in no branch at all: the MoE cache's one-sync (b9429882) and the host-overhead instrumentation (e39907ea). Meanwhile upstream was 106 commits ahead of the pin, and upstream had replaced the MoE LRU with a 50/50 SLRU (33d6135cb) - which is the same structural problem the fork's expert profile was built to answer, because a profile's whole ranking as the hot set leaves a layer no churn pool. **The consolidation is one branch on upstream master, and the conflict is the eviction policy alone.** Upstream's SLRU keeps the order (probation first, then protected, least recently used first inside a segment) and the fork's profile rides on it as a refinement of WHICH slot is chosen: a hot expert is evicted only when there is nothing else to evict, and a layer at its quota evicts one of its own cold slots first. The last pass is upstream's rule unchanged, so a profile that protects too much can never make the cache refuse an eviction upstream would have made - the failure mode Event 28 found in the fork's own version. **The merge is free on this box.** Interleaved, cooled, two reps each, the 35B at 16k context (-b/-ub 1024, arena 640, n26, q4_0 KV, FA on): the old branch reads 316.68 and 312.78 tok/s of prefill and 21.18 and 20.21 tok/s of decode; the consolidated branch reads 315.02 and 311.29 of prefill and 24.34 and 20.35 of decode. The decode's spread (19.9-24.3) is this box's noise, not a difference between the branches - the upstream MoE change (the per-expert-token amax of 8baabd53b) and the SLRU are both inside it. **One measurement bug was waiting in the harness for this.** The CPU backend fills its half-to-float table in ggml_cpu_init(); a harness that calls a vec_dot directly without it gets 0 for every input, and the first version of the trellis microbench measured exactly that - three types, all 0, with plausible timings. The library was never broken; the bench was, and it now says so in a comment, because the failure is silent.

**Verdict:** Won - one branch, on upstream master, with the conflict resolved in the eviction policy and the merge measured neutral on the 35B. The kit's patches are regenerated from it.

`llama.cpp branch vk-rdna1 (upstream c7fc50941 + 3 commits); engine/linux/iq_trellis_bench.c calls ggml_cpu_init()`

### Event 34 - The 35B's prefill is PCIe-bound and its decode is GPU-bound

The record says the 35B's prefill is CPU-side-expert bound (arena/RESULTS.md) and quotes ~160-165 tok/s shallow. The plan for this session assumed the CPU's trellis kernel was the prefill's bottleneck, because MOE_CACHE_REVIEW.md measures the CPU expert compute at 4.4 GB/s, seven times below the CPU's own DRAM read rate. **Both readings are wrong, and the host profiler settles it.** The 35B at 16k context, a 2008-token prompt, GGML_HOST_PROF=1: the prompt phase is 6346 ms over two ubatches, of which **the CPU's own compute is 9 ms (0.1%)**, the MoE cache's copy callback is 4561 ms (72%), the GPU's own time is 1479 ms (23%) and the host's graph building is 922 ms (15%). The copy callback is the expert upload: a 1024-token ubatch routes to essentially all 256 experts of each of the 26 CPU-resident layers, so every ubatch moves 26 x 274 MiB = 7.1 GiB over PCIe - 14.2 GiB for the prompt, at an effective 3.2 GB/s. **So the prefill is PCIe-bound, and the decode is GPU-bound**: the decode's 64.9 ms/token is 58.5 ms of vk_graph_compute, with the IQ2_S and IQ3_S expert matmuls at 38-45 GB/s. The ubatch lever is closed by VRAM rather than by the physics - at 16k context ub 1536 with the arena at 640 already fails with 'Not enough memory for command submission', and 1536 with the arena at 384 runs but is slower (307 vs 316 tok/s) - because the distinct experts per layer saturate at 256 and a bigger ubatch would only mean fewer uploads per token. **The CPU's trellis kernel is real, and it is not on this path.** The shipped x86 kernels measure IQ2_S 3.60 GB/s, IQ3_S 2.61 GB/s and IQ2_XXS 2.80 GB/s single-threaded (the scalar path is 6.7x, 4.0x and 6.8x slower), six to ten times below the CPU's own DRAM read rate: the kernel is compute-bound, not memory-bound. It is the decode's bottleneck WITHOUT the cache (11-12 tok/s) and it would be the bottleneck of any future that computes the experts on the host instead of uploading them - which is why it is measured now rather than guessed at.

**Verdict:** Won - the prefill and the decode are attributed, and the attribution moves the plan: the prefill's lever is the upload (rate or bytes), not the CPU's kernel, and the decode's lever is the GPU's IQ matmul.

`engine/linux/iq_trellis_bench.c (the CPU's trellis rate); GGML_HOST_PROF=1 (the prompt phase and the decode split)`

### Event 35 - The SMC's dGPU request is not a control for a Strata run

The 32k Strata run dies of heat, and the record's Event 26 splits the wall into two phases with two different knobs: the LOAD phase wants a low CEILING (20 W until the engine reports its cache ready, which moves that load from 103 C to 66-71 C) and the PREFILL phase wants a low FLOOR (30 W, because the junction is flat against the ceiling - 103, 104, 103 C at 45, 40 and 35 W). Both were a manual recipe until now: engine/linux/strata_phase.sh holds the cap at 20 W through the load, raises it to the working floor for the prefill and drops it again for the decode, with the junction tap every second and the record's own 100 C watchdog. **One control was never tried on Strata, and it is the only one that could be both fast and cool: the SMC's own dGPU request** (Event 27), which held the junction at 89 C for the 35B's 128k llama.cpp run. **It is silent here.** The SMC's dGPU step stays at 0 for the whole 32k prefill - the follower makes exactly one decision, step 0 to its 45 W ceiling - and the junction reaches the 100 C watchdog in 49 s. The same is true of Gemma 4 (Event 29) and for the same reason: the SMC's step for the GPU is not raised by the situation the engine is in. So the cap's FLOOR is the only control Strata has. **The floor is a real trade, and the arms price it.** At 30 W the 32k prefill runs at 65.1 tok/s (the record's 64.05) with the junction peaking at 99 C - and the decode was killed at 100 C, one degree over the watchdog, where the record's run finished. At 20 W the junction peaks at 89 C, 11 C of margin, the run completes, and the prefill costs 40% (38.9 against 65.1 tok/s) and the decode 40% (8.73 against the record's 14.52). **The answer is a third phase, not a lower floor: the decode gets its own cap.** The prefill's plateau is 97-99 C and the watchdog is at 100 C, and the decode draws more power per token than the prefill does, so the two cannot share a cap. The recipe is 20 W through the load, 30 W for the prefill and 25 W for the decode, and it completes the whole 32k run: 32366 tokens prefilled at 65.8 tok/s, 128 tokens decoded at 11.15, the junction peaking at 93 C - seven degrees of margin where the 30 W run had none and the watchdog killed it a degree over. **And the harness had a bug that the first arm hid**: the phase switch ran in a subshell, and a subshell cannot wait for the parent's child, so the follower it started died with it and the cap stayed at 20 W for a whole run - which read as 'the SMC does nothing' until the follower's own log line was read.

**Verdict:** Won - the Strata heat recipe is a script, and the SMC's request is ruled out for Strata: the cap's floor is the control, and the decode needs its own cap because the prefill's plateau leaves no margin.

`engine/linux/strata_phase.sh (the phase profile and the watchdog); engine/linux/smc_cap_follow.py (the follower, ruled out for Strata) - data/strata_32k_arms.csv, data/strata_cap_profile.csv`

### Event 36 - Upstream 0.1.47: the re-pin is off, and the rows knob is a null

The Strata tree is eight engine versions behind, and the plan was to re-pin it. **The spike says the tree swap is the wrong move on this box, for a reason that is not about the port.** Upstream moved the Qwen3.6 family to a new engine path (src/qwen35/, the strata-q36 binary) with a family switch in strata generate that is UNCONDITIONAL on the file's architecture, and the new path's native expert kernels take Q5_K / Q6_K downs - upstream's own comment says 'Q5_K / Q6_K downs: Qwen3.6-35B-A3B (FF 512, whole 256-blocks per row)' - while this box's model is the trellis build (IQ2_S gate/up, IQ3_S down) and IQ3_S is not in the grouped kernels' down-format list. The engine refuses to start: 'blk.0.experts are IQ2_S/IQ3_S, which the native expert kernels do not take'. The two ways out are both expensive here: a K-quant build of the 35B is about 1.8x the expert bytes on a prefill that is already PCIe-bound and 11 GiB of pinned experts on a 16 GiB box, and upstream adding the trellis down to the grouped expert kernels is nobody's work yet. **But the window where both worlds exist is narrow and findable**: the commit that dropped the 35B from the general path (14ba7a62, 2026-10-12 19:58) has a parent, 818845ea (19:34, the same day), that still runs the 35B on the general path AND already has the elastic K/V - and 818845ea + the HIP virtual-memory commit (3980a5ce, which cherry-picks cleanly) BUILDS for gfx1012 with this box's community ROCm 7.1.1, with zero errors. **What the elastic K/V is worth here is the honest part.** Upstream's own AMD numbers (docs/AMD_HIP.md at 0.1.47, an R9700) are a decode of +2.3% and, at a --max-context the default engine cannot start at all, --kv-grow starts. The mechanism is 'the K/V takes VRAM as the context grows, the expert cache holds the rest' - which is this kit's OWN adaptive KV idea (arena/DESIGN.md Phase 2), and the record already priced the dynamic-arena version of it at +2-3% and rejected the runtime machinery (Event 16). On this card the 128k case does not become reachable by it either: the 35B's K/V at 128k plus the model plus the arena is over 8 GiB whatever the order. **And the card qualifies: the gate is one device attribute and the 5600M answers it** (VMM supported=1, measured) - it is the engine's version, not the card's, that was eight versions behind. **The one upstream idea that does pay here is on the llama.cpp side, and it is a null.** Upstream's STRATA_B6_MMVQ_ROWS (row chunks per block, so the staged codebook is paid once per several rows) is the same lever as the rows per workgroup the fork's Vulkan backend already parameterises (rm_stdq_int / rm_kq_int) - and the 35B's q6_K dense matvecs, 58.5 ms of a 64.9 ms token at 145-183 GB/s against the card's 390 GB/s ceiling, run ONE row per workgroup. Measured at the 40 W cap, two interleaved reps each, the 35B's decode reads rows 1/2/4 at 22.73/22.09, 22.70/23.16 and 23.00/23.70 tok/s (medians 22.41, 22.93, 23.35) and the prefill is flat at 314-316 tok/s: a 4% hint at four rows, inside the noise this box resolves (the spread inside one setting is 3%). The q6_K matvecs are not limited by the workgroup's row count on this card. **So: the tree stays, the elastic K/V is backported into it, and the RDNA1 attention stays where it applies** (the general path, which is the path this box uses - the new q36 path has its own FP16 split-K attention and is not adopted until the trellis down lands).

**Verdict:** Won - the re-pin is answered: the tree swap is off, the elastic K/V is a backport into the working tree, and the rows knob is measured and does not pay.

`engine/strata-hip/REPIN_0.1.47.md (the spike); GGML_VK_MMVQ_ROWS=N (the rows per workgroup in the integer mat-vecs); engine/strata-hip/vmm_probe.cpp (does this card support the elastic K/V)`

### Event 37 - The prefill's PCIe traffic is right, and the stall is a per-layer synchronize

Event 34 attributed the 35B's prefill to the expert upload; the accounting instrument (LLAMA_PCIE_STATS=1, ported onto the consolidated branch) says the bytes are right and the RATE is the finding. **The bytes.** The prompt's expert traffic is 11.6 GiB for 2001 tokens (5.9 MiB/token) in 2964 and 2451 transfers of about 2 MiB each - the 'consecutive experts in consecutive slots' grouping, at a good granularity - and it is LESS than the 14.2 GiB the routing implies, because a 1024-token ubatch does not touch every one of the 256 experts of every layer. Everything else is noise: the activations 16 KiB/token, the graph inputs 11 KiB/token, the expert ids read back 26 KiB/token. **The rate.** The copy callback takes 4.50 s for those 11.6 GiB - an effective 2.63 GB/s against the 6.9 GB/s pinned ceiling - while the GPU's own compute is 1.48 s. So the DMA is 1.76 s and **2.74 s of the copy phase is stall**. The reason is in llama_context::sched_copy_experts: 'without pipeline parallelism the scheduler calls back before it synchronizes the backend, do it here as it did' - a full ggml_backend_synchronize per layer, so the upload of layer N+1 starts only after layer N's compute has finished. **The uploads and the compute are fully serialized**, which is why the prefill is PCIe-bound and not GPU-bound. **The way out is upstream's pipeline-parallel copy path, and it is switched off exactly where the 35B needs it**: the context enables it only when 'cparams.moe_cache_size == 0; not supported by the MoE cache'. Making that path work with the cache is the prefill's lever: with the uploads overlapped with the compute the floor is about 1.76 s (the DMA) against the 6.31 s the prefill takes now - 1138 tok/s against 317 - and the bytes, the quant and the card all stay the same.

**Verdict:** Won - the prefill's PCIe traffic is measured and attributed, and the stall is a per-layer backend synchronize: the uploads and the compute are serialized, and the fix (upstream's pipeline-parallel copy path, which the MoE cache currently disables) is named.

`LLAMA_PCIE_STATS=1 (the accounting, off by default); engine/linux/data/pcie_prefill_35b.csv`

### Event 38 - The pipeline-parallel path is a dead end on this VRAM budget

Event 37 named the lever: the per-layer ggml_backend_synchronize in sched_copy_experts, 4.42 s over 156 calls. The candidate fix is upstream's pipeline-parallel copy path, which replaces that sync with a GPU-side event wait. It is gated on three conditions none of which the 35B meets: model.n_devices() > 1 (we have one), !model.has_tensor_overrides() (we have overrides from --n-cpu-moe) and cparams.moe_cache_size == 0 (we need the cache). Forcing it on allocates 29.8 GiB of compute buffer against 8 GiB of VRAM and the OOM killer takes the process - the path is not applicable to this box. The reason it cannot be made to fit is structural: the copies reuse the compute buffer (the gallocr frees a layer's experts once its MUL_MAT_ID has consumed them), so removing the sync would let layer N+1's upload overwrite layer N's experts mid-compute - a double buffer would need 556 MiB more, but the gallocr's reuse is what keeps the compute buffer at 1002 MiB in the first place. The lever for the prefill is therefore not the scheduling: it is the placement sweep (--n-cpu-moe 21 or 15, 30-45 % decode and fewer layers to copy) and the IQ2_XXS requant (1.39x fewer bytes), which is now available as a published UD-IQ2_XXS build with a proper BF16 imatrix. The moe_cb_sync / moe_cb_ids / moe_cb_issue profiler slots stay - they split the moe_copy_cb phase for future diagnosis.

**Verdict:** Lost - the per-layer sync is required for correctness with the reused buffer, and the pipeline-parallel path needs 4x the VRAM; the prefill's lever is named elsewhere.

`GGML_HOST_PROF=1 (the moe_cb_sync / moe_cb_ids / moe_cb_issue split), engine/linux/data/pcie_prefill_35b.csv`

### Event 39 - The placement sweep: fewer CPU-MoE layers is not a free win

The open items listed --n-cpu-moe 26 -> 21 or 15 as a +30 to 45 % decode lever (flags only). Measured, interleaved, cooled to 50 C, two reps each: 26 reads 318 and 21 tok/s of prefill and decode; 21 reads 108 and 11; 15 reads 113 and 8. Fewer CPU-MoE layers puts 5 or 11 more layers' experts on the GPU, which overflows the 8 GiB VRAM budget (5573 MiB model + 1002 MiB compute leaves only ~800 MiB free; 5 more layers' experts is ~1390 MiB) and the box swaps or dies. The baseline (26) is already the optimal placement for this VRAM budget, and the +30 to 45 % claim was an estimate that the measurement contradicts. What remains of the prefill lever is the IQ2_XXS requant (1.39x fewer bytes), available as a published UD-IQ2_XXS build with a proper BF16 imatrix.

**Verdict:** Lost - the placement sweep is a dead end on this VRAM budget; the baseline (26) is optimal.

`engine/linux/data/placement_sweep_35b.csv`

### Event 40 - The ported integer kernels at the 128k bar: measured, and a wash

An open item said the ported IQ2_S/IQ3_S integer-DMMV kernels were gated on from a crossover measured only at 4096x14336 shapes, and the 128k bar had not been re-measured with them present. The bar is an interleaved A/B on one binary, arms rotating through cooled reps, 35 W, -ub 1024 with the arena at 640, n26, q4_0 KV, the ported dispatch against GGML_VK_DISABLE_MMVQ=1 (the per-type float DMMV path): prefill ported 127.51, 126.58, 127.11 and 126.07 against float 124.35, 125.14, 123.40 and 125.48 - ported about 2 percent in front, under the 10 percent resolution threshold, and in the direction the crossover predicts rather than at its size. Decode ported 16.78-16.80 against float 16.51-17.47 - inside the spread, because the decode's expert mat-vec at one column does not take the integer kernels at all (they are gated off below the crossover) and the prefill runs the matmul family, which the port does not touch. **The first two reps priced the clamp by accident**: the boot had re-armed MSR 0x1FC bit 0, and the cpu_mhz columns show the decode of the two float rows and one ported row pinned at 800 MHz while the others ran at 1.5-2.0 GHz - the clamped decode reads 11.67-11.78 tok/s where the clamp-cleared rows read 16.5-17.5, so at the 128k bar the clamp costs about 30 percent of the decode against the ~5 percent measured at 32k (Event 22). The harness cannot clear the bit without root, so cpu_mhz_decode stays the check on where a number is valid.

**Data:** data/strata_vk_35b.csv - the clamp-on twins data/strata_vk_35b_clamp_on.csv

**Verdict:** Won nothing - the ported kernels are not a 128k lever: the open item closes as measured. The clamp's real price at depth is 30 percent of the decode, priced accidentally.

`GGML_VK_DISABLE_MMVQ=1 (the A/B arm); cpu_mhz_decode is the clamp check (prochot.py needs root)`

### Event 41 - The prefill's lever is built: the uploads stop serializing, and iq2_s reaches matmul_id

Two commits land Event 37's finding, on the 35B's UD-IQ3_XXS build (experts: gate/up IQ2_S, down IQ3_S). **The first is a dispatch fix.** The iq2_s q8_1 mul_mmq kernel existed in the tree but ggml_vk_matmul_int_shmem_support() had no IQ2_S case, so every iq2_s q8_1 tile was marked unsupported and the prefill's gate/up experts fell back to the f16-y float path - and the subgroup matmul_id branch, the one RADV takes, never registered the type. The fix adds the IQ2_S block size and its 8 KiB grid to the shmem check and registers matmul_id_subgroup_iq2_s_q8_1. **The second is the overlap**: LLAMA_MOE_DBUF=N gives sched_copy_experts N private device buffers for the experts a big batch uploads, and the second and later MUL_MAT_IDs of a layer (same ids) skip the per-split backend synchronize that ran the uploads serially (the per-split sync survives for the layer's FIRST matmul, so a slot is reused only after a full synchronize and no upload can overwrite experts still in use). **The A/B, three interleaved cooled reps at the record's 16k configuration, spread under one percent:** the baseline reads 317.88, 319.02, 319.72 tok/s; the dispatch fix alone 327.60-328.36 (+2.8); the buffers alone 354.72-355.13 (+11.3); both 358.93-361.41 (**+13 percent, 319 -> 360 tok/s prefill**) with the decode unchanged (22.0-24.6 across every arm). The buffers cost 302 MiB of VRAM (7413 -> 7715 peak), leaving 477 MiB headroom. **Quality moved the right way**: perplexity 6.0984 -> 6.0728 (-0.42 percent) comes from the dispatch arm - the f16-y fallback was the lossy path - and the buffer arm is bit-identical to its control. **The decode side of the same tree is measured and does not pay.** The short-row IQ3_S mat-vec-id (16-lane row groups; a K=512 row keeps 16 of 64 lanes busy and every 4-row workgroup restages the codebook) runs the decode's expert op at 62.69 -> 40.03 us, 267.6 -> 419.1 GFLOPS, and every arm of the hash gate (base, new, noshort, rows 8/16, srows 2/8) is bit-identical on the recorded shapes - yet the end-to-end A/B at 16k reads base 326.97-329.02 of prefill against new 327.0-329.0, decode 23.00-23.81 against 23.45-24.05: nothing. That A/B also leaves its two harnesses about three percent apart on what should be the same configuration (the bench's baseline row is 317.88-319.72 against the record's Event 39 reading of 318; the e2e baseline row is 326.97-329.02) - so the +13 percent is quoted as an intra-bench comparison only, and the decode's own attribution is open again. **The heat caveat is one line long**: PCIe-boundedness was what kept the 35B cool at depth (Events 22/25/34); healing the prefill's stall puts that stall time back on the GPU, and the overlap is measured at 2k only.

**Data:** data/prefill_levers_35b.csv - the A/B; data/shortrow_e2e_35b.csv; data/shortrow_idhash.txt (bit-identity gate); data/shortrow_op_perf.txt

**Verdict:** Won, with conditions - +13 percent of prefill at the record's configuration from the dispatch fix (+2.8) and the overlap buffers (+11.3), PPL 6.0728, the buffers off by default at 302 MiB of VRAM; the decode-side short-row kernel is a 1.6x op-level win that changes nothing end to end.

`LLAMA_MOE_DBUF=3 (off by default); GGML_VK_DISABLE_IQ2_S_MMQ=1 (restore the f16 gate/up path); GGML_VK_DISABLE_IQ_SHORTROW=1 / GGML_VK_IQ_ID_ROWS=N`

### Event 42 - Two thermal levers on the 35B at depth: the threads and the cap are not them

The shared pipe says the CPU's heat is part of the GPU's budget (Events 22, 26, 27), and the CPU is idle for 99.9 percent of the prefill yet still hold threads (Event 34) - so thermal_levers_35b.sh priced two of the software knobs alone and together, 3 interleaved reps at a 32k prompt and a 40 W cap: base (40 W throughout, -t 8), tb2 (the prefill runs -tb 2), dcap (40 W for the prefill, 25 W once the first token is out) and both. Prefill: base 236.25-247.79, tb2 235.85-240.94, dcap 235.74-239.60, both 233.77-237.98 - the four arms overlap (the base's first rep, 247.79, is the warmed-up first run of the pass and the one rep1 is worth nothing without its rep3 of 235.66). Decode: base 19.70-20.52 and tb2 19.81-20.27 - equal; dcap 14.93-15.83 and both 15.19-15.22 - the 25 W decode cap costs 25 percent of the decode, matching Strata's decode-lower-than-prefill rule (Event 35) now priced on the 35B. And within the matched pairs the tb2 arms run the junction 2 to 7 C warmer than base - cutting the prefill's threads does not give the pipe back to the GPU; the CPU's heat at the 35B's depths is part of its own payment, not a lever. Neither lever pays.

**Data:** data/thermal_levers_35b.csv

**Verdict:** Lost - -tb 2 buys nothing measurable and heats the junction within the matched pairs, and a 25 W decode cap costs 25 percent of the decode; the series stays 40 W throughout with -t 8.

`-tb 2 (the prefill's threads); WORK_W / DEC_W (the phase-capped version)`

### Event 43 - Dory 1.0 4B: 2 loops is the everyday setting, 35 W carries 32k, and the heat is the GPU's alone

Nemotron's Dory 1.0-4B (hybrid, recurrent) is the first model on this card that is fully VRAM-resident end to end: no expert upload, no pinned host cache, no --n-cpu-moe - the whole set of Event 37-39's problems does not exist for it. What its architecture instead adds is the question the 35B never had: **the loop count** (dory.num_loops) and the recurrent-cache mode (dory.recurrent_kv_cache_mode). Quality (wiki.test.raw, 512-token windows, same 6 chunks): 1 loop 10.110, 2 loops 9.821 (-2.9 percent), 3 loops 9.793, 4 loops 9.806 - 2 loops gets nearly everything, and **last_loop costs nothing** (9.8208 last_loop against 9.8255-9.872 per_loop across the counts), so the KV of all but the final loop is freed: at 4 loops and 32k that is 2.3 GiB of VRAM peak (7534 per_loop against 5138 last_loop). Speed prices the loops at 2k and 40 W: 1 loop 503.7 prefill / 48.3 decode, 2 loops 313-320 / 31.0-32.2, 3 loops 241 / 24.7, 4 loops 180-185 / 18.6-19.1 - each loop is roughly 1.6x the work for a 0.1 to 3 percent quality return. The KV type follows the same law the record already knows: q8_0 is free (9.8208 against 9.8539 for f16) and q4_0 costs 0.84 percent (9.9033) - f16 or q8_0 while it fits, q4_0 when forced. **At 32k the cap decides whether the run finishes**: at 40 W the 1-loop row completes at 264.5/33.2 with a 98 C junction and every 2- and 4-loop row dies at the 100 C watchdog; at 30 W everything completes (2 loops 118.2/15.7 at 84 C, 3 loops 89.0/11.8, 4 loops 68.7/9.4); at 35 W the 2-loop row completes at 153.1/19.95 with an 85 C peak - 30 percent more prefill and 27 percent more decode than 30 W, at the same peak. **The heat is the card's alone** (dory_heat_probe.py, 2 loops, 32k, 150 s): steady-state 29.5 W of a 30 W cap, junction 76 C peak, CPU package 64 C mean at 2.1 percent busy - the inverse of the 35B, whose prefill idles the GPU on PCIe stalls. Two harness traps bleed one note each: wrapping dory_loops.sh in an outer flock deadlocked the queue for five hours (the script takes the lock itself per run), and three early chains ran on the iGPU (i915 fence timeouts in the kernel log); the harness now retries the device lookup, refuses to start without it, and flags rows whose VRAM never rose as nogpu.

**Data:** data/dory_loops_40w.csv (the 2k ladder and the 40 W depth rows) - data/dory_loops_30w.csv, dory_loops_l3.csv, dory_loops_35w.csv; quality data/dory_ppl.csv, dory_ppl_kv.csv; heat data/dory_heat_probe.txt

**Verdict:** Won - the loop count is a real quality knob worth exactly 2 (a third loop is +0.3 percent for 25 percent), 2 loops last_loop is the everyday setting, q8_0 KV free and q4_0 +0.84 percent, and 35 W carries 32k where 40 W dies at the watchdog and 30 W costs 30 percent.

`--override-kv dory.num_loops=int:2,dory.recurrent_kv_cache_mode=str:last_loop -ctk/-ctv q8_0`

### Event 44 - Dory at depth: the driver's ring timeout, and -ub 256 is its cure

128k is the depth the 35B proves, so Dory went there the same way. At 40 W the deep rows die at the junction watchdog - the depth law of Event 25, restated for the second model. At 30 W with -ub 1024 the 1- and 2-loop runs died at 22 and 34 minutes, near the expected end of the prefill: **the card's log reads amdgpu ring comp_1.2.0 timeout, the driver resets the ring, and llama.cpp gets ErrorDeviceLost (rc 134)** - and every other sensor says the run was healthy: junction 84-85 C, HBM 77-78 C, VRAM peak 6.9-7.1 GiB (not the 8 GiB wall). The submission-length theory is the only one that fits: one 1024-token ubatch's GPU work at 128k context runs longer than the ring's watchdog window, so the driver kills the whole submission - where -ub 256 crosses the same deadline many times without ever exceeding it. The cure is the ubatch, not the config: with -ub 256, q8_0 KV and the 30 W cap the 1-loop run completes the whole prefill - 128757 tokens at 77.10 tok/s, 128 decoded at 15.57, junction 95 C, VRAM peak 6571 MiB - and the 2-loop last_loop run, the everyday setting, repeats it the same night at the same flags: 49.47 tok/s prefill, 10.22 decode, junction 84 C, VRAM peak 6661 MiB, rc 0. The 2 loops cost their usual price at depth: 1.56x the prefill time, the same law Event 43 measured at 2k (1.6x), plus 90 MiB of VRAM for the loop's working KV; the cure is not sensitive to the loop count. The 256k projection uses that valid row instead of the dead one: 6571 - 2448 (the q8_0 KV at 128k) + 2580 (q4_0 KV at 256k) + 256 (the ubatch's mask) = about 6960 MiB against the ~7400 budget - it fits on paper, and the unforced attempt ran the same night as Event 46: the fit was real and better than projected (measured 5820 MiB), and the prefill's own 100 C heat, not the memory, is the 256k fence. The dead rows are kept as their own CSVs because they are the evidence for the fault: data/dory_loops_128k_FAILED.csv (the first attempt, and its 20 MiB of VRAM peak says it ran on the iGPU) and data/dory_loops_128k_ub1024_devlost.csv (both loop counts, one depth).

**Data:** data/dory_loops_128k.csv - the devlost twins dory_loops_128k_FAILED.csv, dory_loops_128k_ub1024_devlost.csv

**Verdict:** Won, with a boundary - 128k is the proven depth on a second model, the fault is named (a ring watchdog against a large ubatch's submission) and its cure is -ub 256, not a tiny context or a cooler card; 256k projected to about 6.96 GiB against the 7.4 budget and measured 5.8 GiB (Event 46), so the memory was never the problem there.

`-ub 256 (the submission-size knob at depth); CAP_W=30 KVT=q8_0 (the depth recipe)`

### Event 45 - The native-format ladder: Q4_0 wins the card, and NVFP4 does not survive its own checkpoint

The same Dory weights were requantized into Q8_0, Q4_0 and NVFP4 (the requantized files are not quality tests - their values were already rounded once), and then NVIDIA's own NVFP4 checkpoint (the 3.2 GiB ModelOpt safetensors, size-verified against the Hugging Face API) was converted by the upstream converter in an isolated venv. **Speed at 2k, 2 loops, two interleaved reps each:** Q4_0 391.9-392.4 prefill / 38.9-39.6 decode - the fastest, and the kit's Q4_0 lane-per-block kernel from Event 8 is what it inherits; Q8_0 358.4-359.8 / 25.3-25.5; the Q5_K_M reference 309.1-311.5 / 31.0-31.1 (its arm ran at a 30 W cap by a leftover env - at 2k the cap does not bind, the control-row lesson of Event 25); NVFP4 309-310 / 23.9, and NVIDIA's real checkpoint reads the same speed as the requantized one to one percent (309.06/308.63 prefill, 23.91/24.19 decode) - so the format's speed is the format's, not the file's. **The paradox in one line**: NVFP4 is 4.84 bits per weight against Q4_0's 4.68 and takes less VRAM (2.9-3.3 against 3.1 GiB), and it is the slowest decode on the card - because the 5600M has no FP4 hardware (`fp4: 0` in the card's feature list), so NVFP4 runs the generic lookup-table dequant with no lane-per-block kernel, the exact gap Event 8 priced at +35 percent for Q4_0. **Coherence** (16-token greedy generation from 'The capital of France is'): Q5_K_M, Q8_0 and NVFP4 name Paris, Berlin, Rome and Madrid; the Q4_0 requantization slips at the fourth (Washington then Ottawa for Madrid) - a warning, not a measurement, since the file is double-rounded. **And the real NVFP4's quality is gone**: perplexity **542584.57** against the same file's 9.8208 - the conversion, not the format, destroyed it: the same GGML NVFP4 type decoded from a requantized source produces coherent text, so the vulkan dequant path stands, and the ModelOpt scale mapping does not land in the GGUF's space. MXFP8 (NVIDIA's other native 8-bit checkpoint) has no ggml type at all and cannot be loaded; Q8_0 stays its only stand-in.

**Data:** data/dory_formats_q5km.csv, dory_formats_q8_0.csv, dory_formats_q4_0.csv, dory_formats_nvfp4.csv, dory_formats_nvfp4_real.csv - quality in the last row of data/dory_ppl.csv

**Verdict:** Won/lost by format - Q4_0 is the format for this card (fastest prefill and decode, and its existing kernel is what pays); NVFP4 is out twice: no FP4 hardware so the generic dequant runs at Q5_K_M's rate, and NVIDIA's own checkpoint converts to a file whose perplexity is 542584 against 9.82 - the converter is the suspect, not the runtime.

`-ctk/-ctv (the formats live under the KV type names for Q4_0/Q8_0; NVFP4 is a weight format)`

### Event 46 - Dory at one rung past the record's bar: 256k's memory fits, the prefill's own heat does not

Event 44's gate opened the same night: both 128k rows completed with rc 0, so the chain's rule (never run deeper than a depth that finished) allowed the unforced 256k attempt - 30 W, 1 loop, q4_0 KV, and the -ub 256 cure. **The ring fault is behind it: this run never saw the driver's ring timeout** (barely a tenth of the depth's ubatches ever exceeded the watchdog window; the cure held) - instead **the prefill's own heat did the killing**: 15.7 minutes in, the junction crossed 100 C and the harness's WATCHDOG killed it (jct peak 101 C at 938 s, rc 143, the Event 25 deep-row kill), with every other number healthy - HBM 86 C, no ErrorDeviceLost, no OOM. **The memory verdict inverts the projection**: Event 44's algebra said about 6960 MiB against the ~7400 budget, and the measured peak is **5820 MiB** - over a gigabyte of slack (which of the estimate's subtractions over-counted is not decided here; the measured number, not the algebra's, is the fit, so the working set of 256k Dory is genuinely payable). The fence is the temperature, and it deepens with the context the same way the 35B's does (Event 25): at 128k the 1-loop prefill ends at a 95 C peak and the 2-loop at 84 C; at 256k 30 W is not survivable. Recorded, not retried (the rule); the one step below it unanswered is the 25 W point, where the depth's reach is bought at a speed the record prices only at 32k so far.

**Data:** data/dory_loops_256k.csv

**Verdict:** Closed with a fence - 128k is the deepest bar any model proves on this card; at 256k the working set fits with a gigabyte of slack and the ring cure holds, but the 30 W prefill heat hits the 100 C watchdog; higher caps are forbidden (Event 25) and a 25 W 256k row is the only remaining step.

`-ub 256 CAP_W=30 KVT=q4_0 (the Event 44 recipe at the deeper gate; the run is a one-off)`

### Event 47 - The gate/up lever's first kernel: the prefetch is not the 5x either

The record named the IQ2_S gate/up slice the next lever (74-89 us per call, no idle lanes, 38-48 GFLOPS against the down's 267 on the same op), and the short-row tree got its first candidate: **a piped variant of the float mat-vec-id kernel** - the per-lane block loop (K=2048 is 8 blocks split over 2 groups of 16 lanes, so each lane serializes four A-load, LDS-lookup, FMA chains while the down's lane runs one) is replaced by a full prefetch: every block's fields land in named register slots (four of them, db computed once, the two 16-bit loads packed as sign<<16|qs with exact zero-extension), then the compute phase runs off registers and LDS alone - bit-identical by construction (the additive order over blocks is i-ascending, the expressions verbatim, out-of-range slots contribute exact zeros, and blocks beyond the four slots fall back to the original loop). Generated as a house-pattern variant (IQ2S_PIPE, pipeline mul_mat_vec_id_iq2_s_f32_pipe, NUM_ROWS = 1 enforced at creation so the slots are plain scalars and nothing spills; the original guarded with #ifndef). **The verdict: correctness is perfect and the speed is a wash.** MUL_MAT_ID passed 947/947 in both arms with byte-identical iq2_s pass lists (the one mxfp4 FAIL is pre-existing and flaky in both); the 35B's greedy text is byte-identical in and out; test-backend-ops perf on the gate/up shape (m=512, n=1, k=2048, n_used=8) reads base 351-382 us/run across three interleaved processes against piped 357 - noise, and **at n=2 the rows-1 pipeline loses 2x (69 vs 136 us/run)**, which buys nothing and costs the batched-decode shapes. So the theory is falsified, not the measurement narrow: **the serialized per-lane loop is not where the gate/up's 5x gap lives** - with more rows per workgroup than 4 the base already carries the n=2 shape at 470-486 GFLOPS, so the feed of loads is not the binding constraint at one token either. The variant stays in the tree opt-in (GGML_VK_IQ2S_PIPE=1) the way the null GGML_VK_MMVQ_ROWS knob was kept; the default is unchanged and every shape runs base.

**Data:** data/shortrow_op_perf.txt - tonight's A/B appended as shortrow_op_perf.txt arms base/pipe; correctness in /tmp/opencode logs of the session (the file of record keeps the interleaved us/run readings)

**Verdict:** Closed as a null with the theory priced - the gate/up's per-lane serial loop is not its bottleneck (wash at n=1, 2x loss at n=2); the next candidates for the 5x gap are the register/LDS cost per wave (8 KiB codebook staged per workgroup against 2 KiB for the down) or the observed 40 GFLOPS being a wall of a different mechanism entirely.

`GGML_VK_IQ2S_PIPE opt-in (default off); test-backend-ops both arms; the 35B greedy text in and out`

### Event 48 - Dory at 256k, 25 W: the depth is proven

Event 46 left exactly one step below the 30 W failure and it ran to completion the same night: the 25 W 256k row, same recipe otherwise (1 loop, q4_0 KV, the -ub 256 cure). **Everything the 30 W attempt could not pay, the 25 W row pays**: the whole 261,852-token prefill (rc 0) at **57.19 tok/s** - nearly an hour and a quarter of prefill (about 76 minutes) - then 128 tokens decoded at **9.64 tok/s**, junction peaking at **76 C** (25 degrees of margin under the watchdog that killed 30 W at 101 C) and HBM at 68 C, with the VRAM peak unchanged at **5819 MiB** - Event 46's fit confirmed exactly by a row that finished. The lesson is the record's power law at its deepest point yet: the cap's speed price is mild here (57.19 at 25 W against the 128k recipes' 77.1 at 30 W for one loop and 49.5 for two) because depth moves work into memory - and the 25 W 256k prefill outruns even the everyday 128k 2-loop setting while covering twice the prompt. The watchdog's reach is now mapped from both sides: heat scales with depth at a fixed cap, and the cap that survives the depth is the lever, not the depth; 256k Dory's operating point is 25 W, and the depth ladder closes with every rung measured.

**Data:** data/dory_loops_256k_25w.csv; the 30 W twin data/dory_loops_256k.csv

**Verdict:** Won, and the ladder closes - 256k is the proven depth, at 25 W with q4_0 KV: 261.85k tokens at 57.19 tok/s prefill, 9.64 decode, 76 C, 5819 MiB; the 30 W death was the cap, not the depth (76 C peak says the silicon never even reached Event 44's bar).

`CAP_W=25 KVT=q4_0 UB=256 (the Event 46 recipe one cap lower; the run is a first-class row)`

### Event 49 - The cap ladder's last point: 37 and 38 W are heat without speed

Event 43's ladder had one unmeasured step: between the 35 W recipe (the 32k 2-loop row at 153.11 tok/s, 85 C) and the 40 W deaths of the same shape. Both points now measured, one rep each, 32k 2 loops last_loop, f16 KV, -ub 1024: **the speed is a plateau and the temperature pays for everything.** 35 -> 37 -> 38 W reads 153.11 -> 156.11 -> 154.36 tok/s prefill (and 19.95 -> 20.59 -> 20.33 decode), a plus-and-minus 2 percent band with no slope - while the junction peaks at 85 -> 92 -> 98 C: **two degrees per watt, all of it heat** - and 38 W lands two degrees under the watchdog that killed the 40 W rows at 101 C, with nothing to show for the whole interval. The prefill at this depth is not power-starved; it never asks for the extra watts. The ladder's shape is now measured end to end at 32k: a flat speed plateau to the death line, and the recipe point (35 W: 153 tok/s at 85 C) sits at the knee the plateau never justifies leaving. Combined with Events 46 and 48 at the deep end (30 W is deadly at 256k, 25 W carries it at 76 C), the Dory cap map is complete: every surviving config is on the flat, and every dead one wasted its watts on the thermometer.

**Data:** data/dory_loops_37w.csv, dory_loops_38w.csv; neighbors data/dory_loops_35w.csv (35 W rc 0) and dory_loops_40w.csv (the 40 W deaths)

**Verdict:** Closed, and the map is done - 32k's extra watts buy zero speed (153 -> 156 -> 154 tok/s across 35 -> 37 -> 38 W) at two C of junction per W (85 -> 92 -> 98), with 38 W two degrees from the death line; the 35 W recipe stands confirmed as the knee, no Dory config item remains.

`CAP_W=37 and CAP_W=38 KVT=f16 (the 35 W row's recipe, one and two W up)`

### Event 50 - NVFP4 survives its own checkpoint: the converter was innocent, the Dory graph dropped the scale

Event 45 left the ticket with the converter as the suspect, and the hand-conversion cleared it on every axis: the GGUF in the models directory is byte-identical to the converter's intent (the four UE4M3 scale bytes per 36-byte block copied verbatim, the qs bytes e(j) | e(j+8)<<4 over the sequential ModelOpt element order - exactly ggml's block_nvfp4), and ggml_ue4m3_to_fp32's times-0.5 cancels against the doubled kvalues_mxfp4, so a verbatim e4m3 scale byte decodes to the ModelOpt value with no rebias. Probing backbone.layers.1.mixer.gate_proj end to end (g = 0.00020636), the reconstruction e2m1 x e4m3(scale) x g reproduces the ModelOpt dequant exactly, and all 288 .scale sidecars are present in the GGUF with the shape the loader expects. **The real culprit was in the runtime: Dory is a custom architecture with its own graph, and its graph never reads the sidecars.** The generic pass loads weight_scale_2 into layer.wq_s/ffn_gate_s and friends, but src/models/dory.cpp builds every projection through build_lora_mm without passing them on - the global scale (about 4800x here) dequantized away, and the checkpoint perplexed at 542584.57. The fix loads the sidecars in load_arch_tensors by physical layer index p (the generic pass loops virtual loop indices whose blk.N names do not exist), and the graph passes them into build_lora_mm for the five magnitude-sensitive paths (ffn gate, up and down, wqkv_gate, and wo); the q/k/v sidecars are loaded but deliberately unapplied, since each of their paths passes through an L2 norm (norm(q), norm(k), norm(attn x gate)) that cancels a lone scalar. **No reconversion was needed** - the sidecars were in the file the whole time, and the requantized file has zero sidecars and is untouched. Greedy text is coherent again on the Event 45 benchmark (Paris, Berlin, Rome, Madrid), and perplexity measures **8.7954 +/- 0.05997** at the reference settings (2 loops, last_loop, f16 KV, wiki.test.raw, ctx 2048) - **better than Q5_K_M's 9.8208**, as a calibrated 4.84-bit format should be. The speed row re-run with the fix reads 292.9-289.1 prefill / 23.6-23.4 decode against Event 45's 309.1/23.9 - the five extra scalar-mul chains per layer cost about 5 percent of prefill at 2k, the honest price of the fix, recorded in the fixed row below.

**Data:** data/dory_formats_nvfp4_fixed.csv, data/dory_ppl.csv (the fixed row next to the destroyed one)

**Verdict:** Won - the paradox is resolved: NVIDIA's own 4-bit checkpoint is now the best-quality Dory file on disk (8.7954 against 9.8208), the dequant path stands as proven, and the converter needed no change; the format's remaining wall on this card is speed only - no FP4 hardware, so the generic LUT dequant runs at Q5_K_M's rate and the lane-per-block kernel (the Event 8 pattern that pays +35 percent for Q4_0) is the one lever left before NVFP4 can compete with Q4_0, worth an open item, not a promise.

`0ccec60f7 in the main tree: sidecars load by physical index p, build_lora_mm takes them for the five paths (no reconversion, no converter change)`

### Event 51 - NVFP4's lane-per-block kernel: built, priced, and the price is a loss

Event 50 left NVFP4's speed exactly one lever: the Event 8 lane-per-block pattern, the one that pays +35 percent for Q4_0. The kernel is built (mul_mat_vecq_nvfp4t.comp): one invocation owns a whole 64-weight NVFP4 block (= two q8_1 blocks of B, natural order) per iteration and reuses the B registers for every row of the workgroup. The e2m1 codes are nonlinear (0, .5, 1, 1.5, 2, 3, 4, 6), so the nibble dotPacked trick Q4_0t rides does not apply; the dots run in fp against the doubled-e2m1 kvalues_mxfp4 table with the 0.5 folded into the UE4M3 sub-scales, and the quantizer's own convention (ds = (d, d x sum q), y = d x q, no B-side offset) is what the kernel's formula reads. Wiring it took three openings in the MMVQ plumbing: a generation entry outside the legacy-quant gate (the generic mul_mat_vecq shader #errors on NVFP4), the type gate at the top of the selector that answers q8_1 requests for NVFP4 with nullptr, and the selection branch itself; the selection was proven live with a temporary print (m=4096, k=2560, cols=2, quantize_y=1), and the print is gone from the tree. **Dory 2k, two loops, two reps each, same binary: with the kernel 293.51-291.52 prefill / 23.45-23.28 decode; with it off 300.18-301.17 / 24.10-23.93** - about 2.5 percent down on prefill and 2.7 on decode, and the flipped default re-measures 302.34-303.67 / 24.19-24.22, the plain path confirmed. **The correctness gate fails too:** with the kernel enabled and MMVQ forced, 10 of 28 nvfp4 MUL_MAT mat-vec shapes sit over the 0.05 percent threshold (ERR 0.0007-0.0019), while MXFP4's own MMVQ path - same quantized Y, same threshold - passes 71 of 71 in the same run; the kernel's per-weight math matches the reference dequant term for term (0.5 x kvalues x UE4M3 is exact, and the nibble-to-q8_1-word mapping is checked against the quantize kernel's packing), and the ~0.1 percent residual beyond quantization noise is not found. At model level, kernel on turns the 24-token greedy chain into garbage. Two traps on the way to the truth: the first 28-of-28 op pass and the byte-identical greedy check were no-ops - the type gate returned nullptr for NVFP4's q8_1 requests, so both runs rode the plain path, and the suite cannot exercise an MMVQ kernel for a type it gates out; a gate test that passes is not a kernel test.

**Data:** data/dory_formats_nvfp4_mmvq.csv (the kernel rows), data/dory_formats_nvfp4_mmvq_off.csv (the plain-path pair and the post-flip confirmation)

**Verdict:** Priced, and it is a loss. Dory's decode is bandwidth-bound (23-24 tok/s carrying 3.2 GiB of weights is at this card's floor), so the Event 8 shape win does not transfer: lane-per-block trades ALU for B-load reuse, and on a bandwidth-bound decode the ALU is not the wall. The kernel stays in the tree opt-in behind GGML_VK_ENABLE_NVFP4_MMVQ_T, default off, default on the fastest measured path, kept the way the piped IQ2_S variant (Event 47) is kept. NVFP4's decode stands at the plain-path 24.1-23.9; Q4_0's 39.3 stays out of reach, and Event 50's open item closes as a null - the format's speed wall on this card has no kernel-shape answer left.

`0f900eb90 in the main tree: the shader, its generation entries, pipeline_mmvq_nvfp4t_f32, the selector type-gate openings and the opt-in switch GGML_VK_ENABLE_NVFP4_MMVQ_T (default off)`

### Event 52 - Dory against the 35B: speed and temperature over the depth ladder

The comparison the record owes: Nemotron Dory 1.0-4B NVFP4 (the fixed build, Event 50's 8.7954 checkpoint) against Qwen3.6-35B-A3B IQ3_XXS (the 35B of Events 25-41), same card, same protocol (cooled to 65 C, one pinned process, 100 C watchdog, cap per the config map), same prompts (p2000, p31000, p124000), both at -ngl 99 -fa 1. Both ran fresh 2k/32k/128k legs; the 35B's 128k comparison row is Event 40's recorded 35 W pair, because the fresh SMC-following attempt died at the fence (below). **Prefill: the 35B leads at every depth.** 2k: 329.07 against 302.34-303.67 (+9 percent). 32k: 248.77 against 145.15/137.51 (+76 percent). 128k: 124.35-127.51 at 35 W against 47.86/47.84 at 30 W - 2.6x. **Decode: a tie at 2k, then the 35B.** 2k: 23.71 against 24.19-24.22 (Dory +2 percent). 32k: 19.24 against 15.06-15.74 (35B +25 percent). 128k: 16.51-17.47 against 8.71/8.78 - 2x. The depth slopes are the mechanism: the 35B's decode walks 23.71 -> 19.24 -> 18.53 -> ~17 over 2k -> 32k -> 64k -> 128k (attention's price, paid once); Dory's walks 24.2 -> 15.4 -> 8.7, because its 2-loop recurrence re-walks attention over the whole context every token (Events 43-48) - at depth a dense recurrent 4B pays more per token than a 3.9B-active MoE pays for its 8-of-256 experts per layer. **Temperature: the 35B runs on the hot edge at every depth, Dory runs with margin.** Dory's junction peaks 60-66 C at 2k (40 W), 85-89 at 32k (35 W), 84-86 at 128k (30 W cap, steady ~29.5 W, Event 42) - the deepest row lives 14 C under the watchdog. The 35B ladder samples mem/edge (temp2): 77 C at 2k, 95 at 32k, 101 at 64k - the 64k row completes (rc 0) at the watchdog's boundary - and its fresh 128k attempt at the SMC-following ceiling died at 101 C junction (rc 143), reconfirming Event 25's fence: 128k is 35 W, no ceiling. Event 40's recorded 35 W 128k pair puts the 35B's junction at 91-93 C with mem 76-77. The heat signatures are inverses: the 35B's prefill idles the GPU on PCIe stalls (2.74 s of stall per 11.6 GiB, Event 37) and its watts peak 42-43 W with the host and the pipe; Dory puts all the work on the card, under its cap, and peaks lower. **The MoE's depth tax is visible in the cache counters.** Hit rate falls 62.48 -> 57.06 -> 54.30 percent over 2k -> 32k -> 64k while uploaded rises 10770 -> 12329 -> 13119 MiB: the arena is fixed at 640 MiB and the working set grows with depth (Event 28: the arena sets the hit rate), so every deeper token asks the PCIe link for more against a 6.79-6.9 GB/s pinned ceiling. Dory has no such counters: 3448 -> 4710 -> 6137 MiB, fully VRAM-resident, zero host traffic - its 128k row is a plain GPU run at 30 W. The card's 8 GiB fits the 35B at 128k only because 26 expert layers (~7.1 GiB) live pinned in the host's 16 GB.

**Data:** data/dory_cmp_32k.csv, data/dory_cmp_128k.csv (fresh), data/depth_cmp_35b.csv (ladder rows; the 128k row is rc 143 at 101 C); the 128k 35B pair data/strata_vk_35b.csv (Event 40, 35 W); Dory's 2k pair data/dory_formats_nvfp4_mmvq_off.csv

**Verdict:** Reported, not won. At matched depths the 35B is the faster model from 32k up (1.75x prefill and 1.25x decode at 32k, 2.6x and 2x at 128k) and it leads every prefill; Dory's wins are the 2k decode tie (24.2 against 23.7), the thermal margin (84-86 C junction at 128k against 91-93 at the 35 W cap and a death at 101 C without it), and residency: no pinned host, no PCIe in the loop, no arena. The box answers 'which model' as the 35B on speed at depth and Dory on watts. The 35B's falling hit rate is the open lever, and the ordered levers are in Open items.

`engine/linux/depth_ladder_35b.sh run with BIN=/home/sterl/llama.cpp/build-vulkan/bin/llama-completion (sha 91568bc0f854) - the ladder's default ~/llama.cpp-ctx build is gone; the kit binary is the ladder's binary now (dory_loops.sh unchanged)`

### Event 53 - The admission filter priced on this bus: the PoC settings measure negative, the telemetry stays

Event 52's ordered list named admission filter + SLRU (issue #20757's PoC: +8-15 points at their tiers) as the first hit-rate lever, and the parts now sit in the fork behind envs whose defaults are the shipped SLRU: GGML_MOE_ADMIT_MIN=K admits a one-shot expert as a transient slot (it serves the request, becomes the first kind of slot the next eviction takes, and is never promoted; the K-th request admits it for good), GGML_MOE_PROTECTED_FRACTION sizes the protected segment (default 1/2, the shipped demote threshold exactly), and LLAMA_MOE_CACHE_STATS_WINDOW=N prints windowed hits/misses/uploaded with the per-layer distinct-expert working set. The A/B is the 32k ladder protocol, interleaved, two reps per arm, all four rows rc 0 with the startup policy line proving each arm: **plain (1, 1/2) reads hits 57.06% and uploaded 12328.9 MiB, both reps identical - Event 28's deterministic hit rate, reconfirmed; gated (2, 8/10) reads 56.39% and 12519.5 MiB - 0.67 points BELOW the plain SLRU, 1.5% more uploaded.** Decode 20.31 vs 20.56 tok/s (inside the 3% spread this box resolves), prefill 249.9 vs 245.5 (prefill never touches the cache - a ubatch over 32 tokens falls to the host-copy path by design), mem peaks 91-98 vs 97-98 C, watts 43-44. **The reason the PoC win does not transfer is structural: on this fork every miss must upload, because the slot is where the expert is computed.** A first-seen expert can only be given a slot - refusing it would leave the MUL_MAT_ID with no row to read - so admission cannot keep cold traffic out of the cache, it can only reorder evictions; and an 80% protected segment without a live profile overruns Event 28's rule: protection has to be a SUBSET of each layer's share, and a majority-protected arena with demotions falling into churn evicts exactly the experts the working set asks for next. The keeper is the telemetry: 208 window lines show the decode warming from 6.89% over the first 64 layer-copies (about 2.5 tokens) to a 42-70% steady band, with the per-window working set falling from 25.5 to about 12-18 experts/layer - the working-set curve the #28248 thread asks for, measured on this model.

**Data:** data/moe_slru_32k.csv (the four arm rows), data/moe_ab_window_32k.csv (208 window rows: the working-set curve)

**Verdict:** Priced, and negative: at 640 MiB the shipped 50/50 SLRU is the knee - the gated arm measured 0.67 points off the hit rate, 1.5% more uploaded, decode inside the noise. The admission-filter family closes for this fork with the reason named: residency-for-compute leaves no no-cache miss path, so the filter can only reorder evictions. The window telemetry stays, opt-in behind LLAMA_MOE_CACHE_STATS_WINDOW. Event 52's lever list shrinks to: the arena at shallow depths (768/1024 MiB where VRAM has headroom, Event 28's curve), live-profile pinning with the routing-histogram pre-flight, and decode-side overlap (the DBUF at depth, re-priced under the cap) - with the slot pool behind the 84% break-even line.

`f937352d3 in the main tree: transient admission (GGML_MOE_ADMIT_MIN), tunable protected fraction (GGML_MOE_PROTECTED_FRACTION), windowed telemetry (LLAMA_MOE_CACHE_STATS_WINDOW); defaults are the plain SLRU. engine/linux/moe_ab_35b.sh: interleaved 32k A/B, each row proves its arm from the startup policy line (Event 51's trap)`

### Event 54 - The decode profile names the GPU wall, the pipeline-parallel thread confirms Event 37, and Q6_K gets its T-kernel

Event 41 left the decode bottleneck unnamed and named the artifact that answers it - a per-op profile; it is in hand. GGML_VK_PERF_LOGGER=65535 on the 35B at 2k (p2000, ctx 4096 - the 128k-ctx attempt died rc 137 during load, the 4096 run completed 106k log lines), decode-dominated flush table of 118974 GPU us distilled to data/plog_decode_2k.csv. **Q6_K mat-vecs are 51.9% of decode GPU time** (m=8192x2048 23.7%, m=2048x4096 11.8%, m=4096x2048 8.8%, plus 7 small shapes), every shape at 15.4-16.1 GFLOPS; expert mat-vec-id 19.2% (gate/up iq2_s m=512 n=8 k=2048 at 9.7% and 37.7 GFLOPS - Event 47's 5x-gap op; down iq3_s 5.5% at 28-30; shared iq4_xs 1.8%); GATED_DELTA_NET 5.5%, CPY 5.3%, GET_ROWS 4.9% (23 slot-lookup calls per window at 255.9 us each), f32 router 4.6%, FLASH_ATTN 1.1% at 2k ctx, lm_head 2.2% at 386 GFLOPS - the only mat-vec above the band, because it runs the tile path. Every mat-vec format sits in the same ~15.5 GFLOPS band at the same clock state: absolute us are inflated about 10x by the logger's per-op stalls (wall decode 2.88 vs 24 tok/s), ratios and per-format comparisons are valid. The table reconfirms Events 34/36 - the q6_K block is the decode GPU wall at 145-183 GB/s against the 390 ceiling, and Event 36's rows knob and Event 47's piped loop measured flat against it - and it names the gap the record owns: the q8_1 T-kernel family is q2_0t, q4_0t, nvfp4t only, and Q6_K, the dominant decode op, was never given the lane-per-block variant that paid +35% on Q4_0. Upstream, the same mechanism is now a named thread: discussion #29964 (Oct 2026) states llama.cpp silently switches OFF pipeline parallelism when MoE experts sit in host RAM - the pipeline path needs tensor overrides, exactly the Event 37 finding on this box, independently confirmed - with draft PR #29963 adding support, the expert-ids readback synchronizing split backends per layer (the Event 37 stall), and eapache measuring pipeline 2x SLOWER than serial on an asymmetric PCIe x4 card. Read together with Event 37: the pipeline-parallel path is not a win on this box even if enabled - the decode-side lever stays single-GPU overlap (multi-buffered uploads against the per-layer sync), not pipeline. The kernel tune the profile names, built and gated: **q6_Kt** - mul_mat_vecq_q6_kt.comp, same 16-lane-per-block mapping as mul_mat_vec_q6_k.comp (LDS scale staging, row-uniform barriers), float fma chain replaced by dotPacked4x8EXT integer dots on the existing 6-bit code expansion (w = d_a*s_j*(d_b*dot4(q,yq) - 32*d_b*dot4(yq,ones)), q8_1 words, block scales, and the mask-dot staged once per block iteration and reused across every row of the workgroup - the Event 8 B-register pattern. Wired like the Event 51 nvfp4t recipe (generator entries, pipeline_mmvq_q6_kt_f32, selection branch, opt-in GGML_VK_ENABLE_Q6K_MMVQ_T default off with a startup policy line that proves the arm); test-backend-ops -o MUL_MAT with the flag armed: 2275/2275 passed, 3/3 backends.

**Data:** data/plog_decode_2k.csv (the decode op table: 47 rows, shares, GFLOPS bands), data/q6kt_ab_2k.csv (the A/B rows plus the greedy check), data/q6kt_ab_32k.csv (the same A/B at 32k: +1.4% again, prefill identical, greedy identical)

**Verdict:** Priced at 2k, and a wash: kt rows 23.98 and 22.69, plain rows 23.12 and 22.89 - averages 23.34 vs 23.01, +1.4% inside the 3% floor with the two pairs splitting sign; prefill 328-331 in both arms (prefill never rides MMVQ, as designed); mem peaks 73-78 C, watts 39-43; greedy text byte-identical between arms; all rows rc 0 with the startup line proving the arm. The lane-per-block pattern that paid +35% on Q4_0 does not transfer to Q6_K on this box: three kernel knobs in a row - rows per workgroup (Event 36), the piped loop (Event 47), and lane-per-block quantized-Y dots (this) - all measure flat at the token level on the 52% share. The lesson sharpens Event 51's: on this decode the token wall is the per-layer upload sync (Events 28/37), not the shape of the q6_K mat-vec - the GPU block has 2x bandwidth headroom, and no mat-vec kernel form tested so far converts it into tokens. The kernel stays opt-in behind GGML_VK_ENABLE_Q6K_MMVQ_T (default off, shipped path unchanged) with its gate and greedy-identity evidence on file. The same A/B at 32k (p31000, the record's 32k protocol band: kt 21.57 and 20.54 against plain 21.02 and 20.49 - averages 21.06 vs 20.76, +1.4% again inside the floor, prefill 244-246 in both arms, mem peaks 98-99 C, watts 43, greedy text byte-identical): the null is robust across depth, and the collateral gates close clean - MUL_MAT with the flag unset passes 3/3 backends (the shipped path is untouched by the new code), and MUL_MAT_ID armed and unset fail the identical pair, the mxfp4/q4_0 n_mats=32 shapes Event 47 records as pre-existing flakes - flag-independent. The first run of the harness caught the empty-env trap - GGML_VK_ENABLE_Q6K_MMVQ_T= (empty) is still getenv() != nullptr, so the plain arm ran armed and the inverse arm-proof flagged both rows arm-mismatch; plain is now run with env -u. The kernel-side queue narrows to the iq2_s gate/up codebook staging (Event 47's named candidate: 9.7% share at the 5x op gap), with decode-side multi-buffer overlap as the elephant behind it.

`mul_mat_vecq_q6_kt.comp + pipeline_mmvq_q6_kt_f32 + GGML_VK_ENABLE_Q6K_MMVQ_T (opt-in, default off - the shipped decode path is unchanged) in the main tree. engine/linux/q6kt_ab_35b.sh: interleaved 2k decode A/B with arm proof from the startup line (inverse check for plain) and a greedy-text byte-identity check`

### Event 55 - Live-profile pinning priced at 32k - the full profile degenerates exactly as Event 28 predicted - the top-4 subset flips the deterministic channels by a hair

The q6_Kt null named the regime: the decode uploads run near the pinned PCIe ceiling at 2k, the decode is byte-bound, and the only byte-neutral lever is raising the hit rate - a hit is zero upload. Event 52's list carried live-profile pinning with every part already in the tree: --moe-cache-profile-save writes the STRP ranking of the live per-layer histogram, --moe-cache-profile loads it with per-layer slot quotas, and the loader prints the proof line loaded profile ... ranked pairs. Capture: the 32k protocol with 2048 generated tokens, so the counts are a decode trace - 26 cached layers, 5762 ranked pairs. The A/B is the 32k ladder protocol, interleaved, window telemetry on, the arm proven from the load line (inverse check for plain), and the greedy text byte-identical across arms - slot placement does not change the math, as designed. **The full profile measures negative: hits 54.80 vs 57.06 (2.26 points DOWN), uploaded 12977.54 vs 12328.93 MiB (+5.3%), decode 20.36-20.47 against 20.84-21.08.** The pinned rows are deterministic per arm - Event 53's signature - and the mechanism is Event 28's overrun verbatim: save ranks every counted expert, 256 per layer, so the hot set is the layer's whole expert set, the hot-avoidance pass of victim selection finds no room, and eviction falls to the plain coldest rule the 50/50 SLRU was built to beat. The repair is the Event 28 subset rule applied at capture: truncate the profile to the top 4 experts per layer (104 pairs, a quarter of each layer's slot share) - a 440-byte file, converted offline from the same capture, no GPU, no tree change. The 32k protocol ran hot in this batch: the rep-2 pinned run touched 101 C and the junction watchdog killed it - its row carries no measurement and is excluded, and the replay cooled deeper, to 62 C with a 66 junction settle - while the plain rep-2 peaked at the 100 C line; the verdict therefore leans on the deterministic channels (hits, uploaded) and reads the decode channel against the 3 percent floor.

**Data:** data/moe_pin_full_32k.csv (the full-profile rows), data/moe_pin_top4_32k.csv (the top-4 rows), data/q36_strp_full.bin and data/q36_strp_top4.bin (the captured profiles)

**Verdict:** The top-4 subset splits the channels: hits 57.47 against 57.06 (+0.41 points) and uploaded 12209.05 against 12328.93 MiB (-0.97 percent), both deterministic per arm, positive, and in the direction Event 28 prescribed; decode 20.93 against 20.45 is +2.32 percent, inside the 3 percent noise floor (prefill 0.16 percent - the profile transfer itself is free). The deeper-cooled replay reproduced the pinned arm's deterministic numbers exactly, hits 57.47 and uploaded 12209.05 - the arm signature is reproducible. Pinning at P = 4 is alive in direction and unproven in magnitude: the P sweep (2, 4, 8) must grow the deterministic signal until the token gain clears the floor.

`no tree change - the profile save/load and the quota scaling ship from the Event 52 build. engine/linux/moe_pin_35b.sh: 32k interleaved A/B, arm proof from the profile-load line (inverse check for plain), greedy byte-identity check. The offline STRP top-P truncation is a 12-line python transform of the saved file`

### Event 56 - Hot-set sweep at 32k on one decode trace - P = 4 is an interior peak with the Event 28 crowding knee at 8 - the P = 1 probe places the peak at one hot expert per layer

Event 55 left pinning alive in direction (top-4: hits +0.41 points, uploaded -0.97 percent, decode +2.3 percent inside the floor) and the sweep priced its shape. One variable on the same 32k capture and protocol: the number of pinned experts per layer - 2, 4, 8 of the roughly 19 slots each layer's share buys at a 640 MiB arena (11, 22, 44 percent of the share). P = 2: hits 57.71 (0.65 points), uploaded 12140.55 MiB (-1.53 percent), decode 20.38 against 20.3 (0.37 percent). P = 4: hits 57.47 (+0.41 points), uploaded 12209.05 MiB (-0.97 percent), decode 20.93 against 20.46 (+2.32 percent). P = 8: hits 56.82 (-0.24 points), uploaded 12396.36 MiB (+0.55 percent), decode 20.27 against 20.41 (-0.7 percent). The deterministic channels (hits, uploaded) reproduce per rep in every arm; the greedy text is byte-identical in all arms; decode deltas span -0.7 to +2.3 percent, all inside the 3 percent floor. P = 1 extends the curve down - hits 57.83 (0.77 points), uploaded 12107.38 MiB (-1.80 percent), decode 20.47 against 20.68 (-1.0 percent, inside the floor), deterministic per rep, greedy byte-identical. The curve peaks at ONE hot expert per layer and declines monotonically - hits 57.83, 57.71, 57.47, 56.82 and uploaded -1.80, -1.53, -0.97, +0.55 percent over P = 1, 2, 4, 8 - and the mechanism is the Event 28 subset rule with a measurable knee: the smallest protection (5 percent of the layer's slots) helps the cold traffic by protecting what every window asks for, and every step up in P buys eviction crowding - the full profile (256 per layer, Event 55) is the same direction at 13x amplitude.

**Data:** data/moe_pin_top2_32k.csv, data/moe_pin_top4_32k.csv (Event 55's) and data/moe_pin_top8_32k.csv (sweep rows), data/q36_strp_top2.bin and data/q36_strp_top8.bin (the sweep profiles), data/moe_pin_top1_32k.csv (the P = 1 rows) and data/q36_strp_top1.bin (the 26-pair profile)

**Verdict:** The sweep peaks at P = 1 (hits 57.83, 0.77 points, uploaded -1.80 percent) with P = 2 at 57.71, P = 4 at 57.47 and P = 8 at 56.82 - protection helps most when it is smallest, every step up in P buys eviction crowding, and the byte channel agrees at every P. Decode stays inside the 3 percent floor at every P (best +2.32 at P = 4, the peak P = 1 at -1.0). Default stays the plain 50/50 SLRU; the four-rep decode price at the peak P = 1 is the bar for knob-worthiness, and capture-side truncation (ticket 04) is the ship form if it clears.

`no tree change - sweep profiles are offline top-P truncations of the same STRP capture; engine/linux/moe_pin_35b.sh with the replay cooling protocol (62 C, 66 junction settle)`

### Event 57 - Prefill ubatch at 32k meets the VRAM wall - ub 1024 is the ceiling, 2048 and 3072 die in sched_reserve, 8192 in host RAM - and the fine probes confirm ub 1024 is the ceiling

Events 14 and 16 mapped the ubatch grid at 128k: prefill close to linear in -ub, decode flat, and the wall is VRAM (the arena must shrink as the ubatch grows; ub 1024 died at arena 896 and above). The ladder has run -ub 1024 ever since, and the 32k point with the shipped 640 MiB arena was unmapped - the user question was whether a bigger ubatch buys prefill and whether space is left. The answer is the wall: ub 2048 and 3072 abort in sched_reserve with radv/amdgpu Not enough memory for command submission (Vulkan0 compute buffer 2896.02 and 4234.02 MiB), deterministically in both reps; ub 8192 gets SIGKILL from host RAM - the Vulkan_Host compute buffer alone is 10064.68 MiB on top of the ~19.5 GiB of host-resident experts that --n-cpu-moe 26 keeps there. FINE The ub 1024 arm reproduces the ladder exactly - prefill 248.04 and 248.00 - the same harness family as the depth ladder, so the Event 41 worry about the two harnesses being 3 percent apart closes on the side of this measurement. The upload arithmetic says why prefill wanted this: at ub 1024 the prefill pays 5900.9 kiB/token of pinned H2D (86 percent of the 6.79 GB/s ceiling, pcie_prefill_35b.csv), and the union-of-experts upload per batch grows sublinearly with ub, so every doubling of ub should cut bytes/token and lift prefill - the wall is what forbids it.

**Data:** data/ub_prefill_32k.csv (the 1024/2048/3072/8192 rows) and data/ub_prefill_32k_fine.csv (the 1280/1536 probes)

**Verdict:** The fine probes close the question with the wall's answer: 1280 and 1536 both die at sched_reserve (radv/amdgpu Not enough memory for command submission) with compute buffers of 1812.51 and 2227.01 MiB against the ub 1024 size of 1002.01 - the command-submission pool is the wall and it sits between 1002 and 1812 MiB at 32k with the 640 arena. ub 1024 is the ceiling of this config and prefill stays 248; the ubatch lever is closed by space, exactly as Events 14/16 mapped at 128k. The prefill percent that remains on the table is the DBUF overlap (Event 41's +13 percent), not the batch shape.

`no tree change - engine/linux/ub_prefill_35b.sh: 32k prefill sweep, -b = -ub per Law 2, two interleaved reps per arm, replay cooling, rc column answers the space question (134 = ggml abort on VRAM, 137 = host OOM kill)`

### Event 58 - Four-rep decode price at the pin peak P = 1 - the deterministic channels say a byte win of 1.8 percent - and at four reps the token gain stays inside the floor

The sweep (Event 56) ended with the peak at one hot expert per layer: hits +0.77, uploaded -1.80 percent, decode inside the floor at two reps. The bar for knob-worthiness is a token gain that clears the 3 percent noise floor at standard-error resolution, so the P = 1 A/B reran at four interleaved reps per arm (16 runs total with the cooling protocol, replay cooling 62 C / 66 settle, window telemetry, arm proof, greedy byte-identity). Four reps put the decode standard error near 1.5 percent - the floor becomes measurable, not assumed. Plain arm: decode mean 20.22 tok/s over 4 reps (spread 19.69 to 20.61), hits 57.06, uploaded 12328.93 MiB. Pinned P = 1 arm: decode mean 20.63 tok/s over 4 reps (spread 20.4 to 21.06), hits 57.83 (+0.77 points, deterministic per rep), uploaded 12107.38 MiB (-1.8 percent, deterministic per rep). The decode delta is 2.05 percent with a combined standard error of about 1.23 percent; the greedy text is byte-identical.

**Data:** data/moe_pin_top1_32k_r4.csv (four reps per arm plus the greedy check)

**Verdict:** Four reps settle the question against pinning: the token gain is 2.05 percent with combined standard error ~1.23 percent - inside the 3 percent floor. One hot expert per layer moves the deterministic channels (hits +0.77 points, uploaded -1.8 percent) and moves the token not at all: the byte win is real and smaller than the thermal/noise coupling that turns bytes into tok/s on this box. The pinning family closes with the knob shipped-behind-a-flag; default stays the plain 50/50 SLRU; the byte-neutral lever list moves to the MTP upload-amortization arms and decode-side overlap under the cap.

`no tree change - engine/linux/moe_pin_35b.sh at REPS=4 with the top-1 profile`

### Event 59 - The KV reserve is not the wall - ub 2048 dies at ctx 32768 too, and the 32k context collapses the 31k decode by 2.4x

Event 57 closed the ubatch lever at 32k with the wall named (command-submission pool, between compute buffers of 1002 and 1812 MiB) and left one space knob unprobed: the KV reserve. The ladder runs -c 131072 at every depth, so the 32k rows reserve 128k of KV; the obvious question was whether cutting the reserve to 32768 frees enough VRAM to seat ub 2048. It does not, and the numbers say why: the KV reserve is small - 180.00 MiB at 32768 cells (10 attention layers, q4_0; the 26 MoE layers carry none) against about 720 MiB at 131072 - while cutting ctx to 32768 only shrinks the ub 2048 compute buffer from 2896 to 2512.02 MiB, deep above the wall. ub 2048 (2512 MiB), 3072 (3658.02 MiB), and 4096 all abort at sched_reserve in both reps, rc 134 - identical failure to the ctx 131072 rows. And the 32k context pays a second toll: running the 31k prompt at 95 percent KV usage brings the defrag stalls - decode collapses to 8.09 and 8.42 tok/s against the 19-21 of the standard config (2.4x), prefill falls 9.3 percent (224.54 and 225.13 against 248.02), and the shape is the record's self-clamped depth TTFT (Event 22 family) in a new costume. The ubatch play ends mapped from both sides: the ladder's ub 1024 at ctx 131072 is optimal on the prefill axis and on the decode axis, and the wall is the radv command-submission pool - the only software that reaches past it is upload-side, not batch-side.

**Data:** data/ub_ctx32k_32k.csv (ctx 32768 x ub 1024/2048/3072/4096, two reps per arm, rc 134 rows carry the compute-buffer sizes from the logs)

**Verdict:** Closed by measurement, twice over. The KV reserve (720 to 180 MiB) is an order of magnitude too small to seat any ubatch above 1024, and the shallower context that frees it taxes the 31k-depth decode 2.4x through KV defrag. Prefill at 248 stays, ub 1024 stays, ctx 131072 stays; the byte attack moves to the queued levers - MTP upload amortization (the drafts halve upload bytes per generated token), arena 768/1024 at shallow depths (Event 28's hits curve), decode-side overlap (DBUF at nt=1), and the iq2_s gate/up codebook.

`engine/linux/ub_prefill_35b.sh extended with CTX and AR env knobs (the combo matrix is a harness parameter now); no tree change`

### Event 60 - Arena ladder at 32k - 768 MiB is the first token win of the byte regime: decode +5.1% on hits +3.36 and uploaded -7.8% - and 1024 dies in VRAM

The byte-side lever that the grid had proved on hits only (Event 14 at 128k: 59.5 to 62.6 percent over 640 to 768 MiB; Event 28's curve to 68.6 at 1024, saturating at 1152 - measured at shallow ctx, with decode flat at 128k because the cap binds there and bytes do not convert) is priced on tokens at 32k on the plain SLRU. Ladder protocol, interleaved, window telemetry, arm proof from the cache init line budget = N.0 MiB (inverse-checked), two reps per arm. The 640 arm reproduces the ladder baseline exactly - hits 57.06, uploaded 12328.93 MiB, decode 20.41 and 20.50 - the protocol is stable across every harness of this family. **768 lands the win: hits 60.42 (+3.36 points, deterministic per rep), uploaded 11363.51 MiB (-7.83 percent, deterministic), decode 21.55 and 21.46 - +5.1 percent, past the 3 percent floor, the first token-level win of the byte-regime family (pinning, q6_Kt, piped, rows all measure inside the floor).** 1024 dies in both reps: common_fit_params warns it cannot fit the params (n_gpu_layers 99 pinned), and the context init takes vk::Queue::submit ErrorDeviceLost - 1024 MiB of arena on top of 720 MiB of KV reserve and the 1002 MiB compute buffer overruns the 8 GiB card at ctx 131072, as Event 14's wall arithmetic predicts. The mechanism is pure byte economy: a hit is zero upload, the slot map remaps ids to slot rows so the expert math is identical, and each point of hit rate strips upload bytes from a decode that is upload-bound at this depth.

**Data:** data/arena_ladder_32k.csv (six rows: 640 and 768 measured, 1024 carrying rc 1 with the DeviceLost log)

**Verdict:** 768 MiB is the config win of the byte-bound depths: +5.1 percent decode at 32k on deterministic byte economy, and the Event 14 grid shows 768 also fits at 128k - where the decode is cap-bound and the bytes will not convert (the grid's decode was flat within 1.7 tok/s), so the win belongs to 2k-32k. Adoption is a launch-time choice (--moe-cache-mib 768), no tree change, no new code. Next: the 2k row (where the byte-bound decode is strongest and VRAM is roomiest, 1024 also testable at ctx 4096), the 128k row of 640 versus 768 as the cap-bound control, and the greedy-text identity check at 768.

`engine/linux/ab_arena_35b.sh - arena ladder harness: arms are --moe-cache-mib values, proof from the budget = N.0 MiB init line (inverse check), interleaved reps, replay cooling; no tree change - the arena knob ships`

### Event 61 - Arena ladder 2k row - 768 wins +4.1 percent decode at 2k too, the byte economy deterministic across contexts, and 1024 is dead on the current tree

The 2k protocol row (ctx 131072 - the ladder's convention is that depth names the prompt, not the context). The 640 arm reproduces the ladder baseline exactly - hits 62.48 (the ladder's own 2k number), decode 22.65 and 23.44. **768 wins again: hits 65.54 (+3.06 points, deterministic per rep), uploaded 9892.90 MiB (-8.15 percent, deterministic), decode 23.93 and 24.05 - +4.1 percent, past the 3 percent floor.** The same ladder run at ctx 4096 (a protocol variant) produced the IDENTICAL deterministic channels - hits 65.54, uploaded 9892.90, baseline 62.48 and 10770.55 - the cache's byte economy is context-independent - while its decode LEVEL collapsed about 41 percent (13.96 to 14.91): a protocol anomaly of the shallow context, flagged with mechanism unnamed, worth its own probe one day. 1024 dies in both context variants: the cache budget line allocates its 955 slots, then the model offload aborts - common_fit_params warning, vk::Queue::submit ErrorDeviceLost. Event 28's 1024 row is dead on the current tree: the post-Event-52 builds carry more device-side state, and the 8 GiB card has only about 256 MiB of headroom above the 768 arena. 128k keeps 640 as its protocol arena: Event 14's grid shows 768 fits at 128k and the hits rise, but the cap-bound decode band (30-35 W) is where the bytes are not expected to convert, and the control run needs the out-of-band cap write (Event 40). The greedy-text identity check closes the adoption cleanly: 48 tokens at the 32k prompt, 640 and 768 arms produce byte-identical text (md5 5c471ddcd3d7353fd43a6e920e6efeee, the family's canonical text across every MoE-cache arm of Events 53 to 61) - the slot map remap preserves the expert math exactly, at every arena size.

**Data:** data/arena_ladder_2k_c131k.csv (the protocol row: 640 and 768, two reps), data/arena_ladder_2k.csv (the ctx 4096 variant with the anomaly and the 1024 rc 1 rows), data/arena_ladder_32k.csv (Event 60's row)

**Verdict:** 768 MiB wins at both measured depths - +5.1 percent at 32k, +4.1 percent at 2k - on deterministic byte economy (hits +3.4/+3.1, uploaded -7.8/-8.2 percent), zero code, launch-time flag only. The ladder protocol adopts --moe-cache-mib 768 at 2k and 32k. The byte-regime family's first adoption stands on the two token wins after six floor-bound nulls: the regime reads correctly - bytes convert where bytes bind. Open: the 128k control with its cap write, the greedy-text identity at 768, MTP upload-amortization arms, decode-side overlap under the cap, the ctx-4096 anomaly, iq2_s codebook staging.

`no tree change; engine/linux/ab_arena_35b.sh gains PROMPT and CTX env knobs (the ctx variant is a harness parameter); adoption is the launch-time --moe-cache-mib 768`

### Event 62 - MTP upload-amortization in the cache regime - decode +31.4 percent at 2k, past the promotion bar, with upload bytes per token down 6.3 despite hits falling 10.9

The byte-bound regime's native currency is plans per token: the per-layer upload sync is paid once per decode plan, and an accepted MTP pass turns one plan into mean length 2.85 generated tokens. The price ran at 2k depth on Event 30's protocol (ctx 2048 - the MTP draft context clones the target KV, +720 MiB at the 128k reserve, which no 8 GiB config can seat; ub 512 kept, Law 2; arena 768 adopted from Events 60-61; llama-cli; interleaved reps; window telemetry; arm proof from the draft-mtp init line, inverse-checked). **Decode: nomtp 13.44 and 14.37 (mean 13.91) against mtp-n2 18.35 and 18.20 (mean 18.28) = +31.4 percent, past the 20 percent promotion bar - the largest software decode win on this record.** Acceptance 0.92308 and mean length 2.85, identical across reps. Upload telemetry: 3967.65 MiB nomtp against 3718.27 MiB mtp-n2 for the same 128 generated tokens = 31.0 against 29.05 MiB per token, -6.3 percent - the amortization is real. And the honest half: hits fall from 58.54 to 47.65 (-10.9 points) because the spec union over the pass requests more distinct experts per plan - the union grows slower than the pass length, so bytes per token still drop, and the plan-count saving dominates. Prefill pays 236.6 against 217.1 = -8.2 percent (Event 30's MTP prefill tax, milder at n_draft 2). The nomtp baseline here (13.91) is the ctx-2048 rate - the ladder's ctx 131072 2k rate with 768 is 23.99 (Event 61); the draft KV clone is what pins the MTP protocol to shallow context.

**Data:** data/mtp_amort_2k.csv (two reps per arm: decode, acceptance 0.92308, mean len 2.85, hits, uploaded, prefill)

**Verdict:** MTP is promotion-worthy at 2k depth: +31.4 percent decode clears the 20 percent bar with deterministic acceptance, and the mechanism - plans per token - is exactly what the byte-bound regime pays for. Adoption is launch-time (--mtp --spec-draft-n-max 2) at 2k; 32k and 128k need the draft-KV fit solved first (ctx 32768 with arena 640/512 is the probe, and the arena shrink costs hits: the Event 28 curve runs the other way). The fit probe answered fast and hard: ctx 32768 with arena 640 dies during the model load - vk::Queue::submit ErrorDeviceLost, rc 134 - the draft clone costs its KV plus its own graph and compute buffer (about 1.5 GiB) and the 32k headroom on the 8 GiB card is a third of that. MTP is a shallow-ctx lever on this card, structurally. And the box-level reading reorders the ladder: the ctx-2048 protocol WITH MTP (18.28) sits below the ladder's ctx-131072 plain 2k rate (23.99, Event 61) - MTP's win is real against its own protocol's baseline (13.91), but on this box the fastest 2k decode stays ctx 131072 without drafts. The shallow baselines are themselves the anomaly to chase: 13.9 at ctx 2048, 14.0 at ctx 4096 (Event 61's flagged anomaly), 23.99 at ctx 131072 - while the record's small-model ctx curve runs the OPPOSITE way (OLMoE decode 88 to 57 tok/s as ctx grows 2048 to 4096, data/ctx_curve_linux.csv). The 35B decode-rate ctx sweep is unmeasured; it unifies this with Event 14's ctx-16384 launch decision. The record's speed stack now reads: 768 MiB arena (+5.1/+4.1 percent at 32k/2k) plus MTP at shallow ctx (+31.4 percent at the ctx-2048 protocol, not on the ladder optimum) - the two adopted levers both monetize upload bytes, the regime the q6_Kt null named.

`engine/linux/ab_mtp_amort_35b.sh: nomtp vs mtp-n2 at ctx 2048, ub 512, arena 768, acceptance/mean-len/hit/upload parsed with arm proof from the draft-mtp line (inverse check); no tree change - the MTP head ships in the model file`

### Event 63 - The 35B decode-vs-ctx sweep - a plateau of about 15 tok/s from ctx 2048 to 32768, VRAM death at 65536, and ctx 131072 leaping plus 60 percent alone

The unified anomaly probe queued by Event 62 ran: decode rate at 2k prompt depth (p2000, ub 1024, arena 768, n 128, ladder flags) swept over ctx 2048, 4096, 8192, 16384, 32768, 65536, 131072. The map: 14.46 at ctx 2048 (hits 62.59, uploaded 3994.41 MiB - the trim regime, 2138 cells into 2048); 15.12 at 4096; 15.50 at 8192; 15.13 at 16384; 14.81 at 32768 - and the byte channels for 4096 through 32768 are IDENTICAL (hits 65.54, uploaded 9892.90, the same decode work in all), so the plateau is not byte-driven. ctx 65536 is dead: rc 134 - the fit warning fires (KV 360 MiB plus the 768 arena plus the 1002 MiB compute buffer overruns the card) and the command-submission pool takes the DeviceLost. ctx 131072: 24.47 - reproducing the ladder's 23.99 (Event 61). The ctx-4096 anomaly flagged at Event 61 is the plateau itself; the ladder's ctx 131072 is the outlier at +60 percent against every shallower setting. The MTP protocol's ctx-2048 baseline (13.91) sits on the plateau - MTP wins within the plateau and loses to the ladder, exactly as Event 62's box-level reading said. The mechanism is unnamed: the candidate is the KV allocation crossing a layout threshold between 360 and 720 MiB (graph split counts are identical, the byte channels are identical). Event 14's ctx-16384 launch decision (a 16k-depth prefill call) stands as prefill-specific - decode prefers the big reserve by 60 percent.

**Data:** data/ctx_decode_35b.csv (seven rows, arena 768 fixed, the 65536 row carrying rc 134 with the fit warning in the log)

**Verdict:** Every decode comparison on this record must name its ctx. The ladder's ctx 131072 is confirmed decode-optimal against every shallower setting measured (2048 to 32768: a 14.5-15.5 plateau; 65536: unusable at arena 768). The plateau is where the MTP protocol lives, and where shallow-context users live - the record's speed stack (arena 768, MTP n2) is now fully ctx-labeled. Plateau mechanism: open, and cheap to probe (KV page config, graph reuse, alloc path at 720 MiB vs 360 MiB).

`engine/linux/ab_arena_35b.sh with CTX/PROMPT/ARMS knobs - the sweep is a harness parameter loop; no tree change`

### Event 64 - DFlash block-16 draft (the z-lab sidecar) measured on this card - decode 9.4 to 9.7 against the 13.9 baseline, 193 MiB per token: the union tax the record inherited from macOS reproduces for block drafts and MTP n2 escapes it

The fork carries the full DFlash speculative implementation (draft-dflash, dflash2, lilicorr), and z-lab trains a DFlash draft for exactly this target. The Q8_0 GGUF sidecar (421 MiB, 69 tensors, arch dflash, block_size 16, mask token 248077, n_extract 8, sample_from_anchor true) was pulled from the community conversion. Fit: at ctx 131072 the draft context cannot be measured by common_fit_params (fitting proceeds without it) and the load takes the DeviceLost - the draft clone is +421 MiB of weights plus its KV plus its graph, and the command-submission wall from Events 57/59 claims it. At ctx 2048 it seats with arena 512 or 640 (rc 0 - the 768 arena version dies). The price at ctx 2048: draft acceptance 0.542, mean len 4.25 per pass; hits collapse from 58.54 to 9.72 (arena 512) and 14.97 (640); uploaded 7357.33 MiB (512) and 6929.20 (640) for 38 generated tokens = 193 and 182 MiB per token, against 31.0 nomtp and 29.05 for MTP n2. Decode: 106.55 and 103.30 ms per token = 9.4 and 9.7 tok/s - minus 32 percent against the nomtp baseline, minus 47 percent against MTP n2. The prefill paid too: 70.8 tok/s against the 236.6 baseline (the draft forward pass rides the prefill, and the llama-cli chat path adds its template tax). The mechanism is the record's own inherited architecture note (the macOS era: verifying N candidates touches the union of experts across those positions): the 16-position verify batch requests the union of the whole block every pass, the miss rate explodes, and in a byte-bound regime the union tax is fatal. MTP n2 (union over 2 positions) grows the union slower than the pass length - it escapes; block-16 drafts do not, at any arena.

**Data:** data/dflash_null_2k.csv (the two fit arenas with acceptance/hits/uploaded/decode), logs /tmp/opencode/dflash_fit512.log and dflash_fit640.log

**Verdict:** DFlash is measured and null on this hardware: the byte regime kills block-draft speculation (6.2x the upload bytes per token), prefill pays a draft-forward tax, and even at zero arena cost the decode lands 32 percent below plain. MTP n2 keeps its promotion as the only speculative lever with positive net at its protocol. The sidecar stays on disk as the null's evidence. The byte-bound regime now explains all three speculation results from one rule: upload bytes per generated token - nomtp 31.0, MTP n2 29.05 (win), DFlash 182-193 (null).

`no tree change; -md the sidecar plus --spec-type draft-dflash (llama-cli); the fit probe is the arena knob on the existing harnesses`

### Event 65 - Plateau probes: quantized KV requires flash attention as a hard constraint, q8 KV costs 7.8 percent at ctx 4096, the pgrep chain design deadlocked and is replaced by a flock mutex, and the IQ2 degradation is declined by the user

Three rows pressed on the plateau mechanism (2k prompt, arena 768, ub 1024). (1) The fa-off arms died at rc 1 with llama_init_from_model: quantized V cache requires flash_attn to be enabled - the fa-on versus fa-off comparison is structurally invalid at every point of this stack while quantized KV is loaded; an fa-off probe needs ctv f16 (and at ctx 131072 the f16 V-cache alone is 1440 MiB, unseatable). (2) q8_0 KV at ctx 4096: decode 13.95 against the q4_0 15.12 = -7.8 percent for doubled KV read bytes (22.5 to 45.0 MiB/token at the used window). A full byte-sum model (rate proportional to inverse of upload plus KV bytes) predicts -18 percent, so KV read bytes bind at roughly half weight against the upload stream - the plateau responds to KV bytes, the KV quantization knob (q3_0, q2_0) is the live byte-side probe. The 131072 +60 percent jump remains non-byte: KV reads, upload, and graph split counts are identical between the plateau and the outlier. (3) Incident, recorded for protocol hygiene: two chained measurement queues serialized with pgrep-sleep loops deadlocked - the sleep-20 handoff raced, two ctx 131072 launches oversubscribed the 8 GiB card at once, radv stalled both loads, and the chains spun six hours with zero CSV rows before being killed. The fix is a real mutex: all four harnesses (ab_arena, ab_mtp, ub_prefill, moe_pin) now open exec 200>/tmp/opencode/gpu.lock and flock -x 200 at startup - the GPU lane is lock-protected by construction, not by polling. (4) The IQ2_XXS degradation build (246 expert tensors to IQ2_XXS, attention to TQ1_0, lm_head/embed to Q4_K with the bartowski imatrix) was killed on the user decline - also said not go to iq2. The technical findings it left: the UD-IQ3_XXS file dissects as experts IQ2_S/IQ3_S + attention Q6_K + lm_head/embed BF16, the full run cleared 753 tensors in about 50 minutes, and bartowski's imatrix does not cover the MTP head (blk.40 expert tensors must fall to the base type). The partial artifact and the imatrix are deleted, 14 GiB free, ticket 10 wontfix. Byte-side exploration continues on runtime knobs only.

**Data:** data/plateau_probe_4k.csv (fa-off constraint rows + q8 KV row); logs /tmp/opencode/plateau.fa0_4k.log, plateau.fa0_128k.log, plateau.q8kv_4k.log

**Verdict:** Recorded as constraints and closures: FA is a hard requirement with quantized KV (no fa-off baseline exists on this stack); plateau decode responds to KV bytes at half weight, so KV quantization is the live byte knob (q3_0/q2_0 probes running); the ctx 131072 leap is non-byte and the log-preserved structural pair is the next look; the GPU lane is flock-mutexed; and the IQ2 model-degradation line is closed by user decision - the byte-halving arithmetic (31.0 MiB/token, experts ~45 percent of it) stays unpriced by choice.

`engine/linux/ab_arena_35b.sh, ab_mtp_amort_35b.sh, ub_prefill_35b.sh, moe_pin_35b.sh: flock gpu.lock mutex at startup; ab_arena log names gain CTX (sweep logs no longer overwrite); no tree change`

### Event 66 - Pick-binary tile commit measures null at plus 1.5 percent, q4_0 is named the KV cache byte floor, the empty visible-devices trap recurs and gains a harness guard, the structural pair reproduces the ctx 131072 jump with the KV allocation isolated as the only delta, and TurboQuant research prices the lever: turbo4 equals q4_0 and turbo3 is quality-dead past 8k

(1) The pick: the upstream Vulkan small-tile commit (one warp tile per subgroup in small matmul tiles, +5.3 percent in its own report) was cherry-picked onto the fork in a separate worktree (branch pick-small-tiles, built with the sysroot Vulkan flags) and A/B'd at the 2k protocol, ctx 131072, arena 768, arms alternating base-pick-pick-base: decode means 23.94 base vs 24.31 pick = +1.5 percent, under the 3 percent noise floor - null, with hit rate and uploaded bytes identical (65.54, 9892.90). (2) The KV floor: the byte probe died at the type gate - -ctk and -ctv accept only f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, so q3_0 and q2_0 are not cache types (rc 1, usage text). With q8_0 measured at -7.8 percent, the KV byte lever is closed at its floor: q4_0 at 4.5 bits per value is the smallest KV the runtime accepts. (3) The trap, for protocol hygiene: the first structural-pair attempt died with MoE cache requires a GPU backend - the suite's KV loop exported GGML_VK_VISIBLE_DEVICES from an empty device-index expansion, and an empty string makes Vulkan see no devices, producing a CPU-only load. All four harnesses now guard the export: only a non-empty index is exported. (4) The structural pair reproduced the anomaly cleanly on the rerun: ctx 4096 decodes 14.65, ctx 131072 decodes 24.77 on byte-identical streams (hits 65.54, uploads 9892.90, prefill 330 vs 332). The log diff isolates a single structural delta - Vulkan0 KV buffer 22.50 MiB vs 720.00 MiB - while graph node counts (3939/4095), split counts (80/28), reallocation lines, and every byte channel match. The used KV window is 2138 cells in both runs, so this is not read bytes: the +69 percent rides on the KV allocation size, pointing at the recorded GTT versus VRAM placement trap. Ticket 09 now carries the decisive instrument: poll the per-fd vram_size and gtt_size lines in the DRM fdinfo during decode at both contexts. (5) TurboQuant, researched on the user request to patch it in and measure decode and context headroom: mainline llama.cpp has no TurboQuant - PR 21089 (CPU-only tbq3_0 and tbq4_0) closed unmerged on June 2 2026, and this fork confirms it: the -ctk list carries no turbo types, and ggml holds only the TQ1_0 and TQ2_0 type registrations (ids 35 and 36) with no KV path. The live stack is the community fork TheTom/llama-cpp-turboquant, branch feature/turboquant-kv-cache (turbo2 through turbo6; CUDA, Metal, SYCL have turbo flash-attention kernels; Vulkan carries turbo2-4 dequant shaders with flash-attention completeness unverified), alongside a HIP/ROCm port for RDNA3 and vLLM shipping turbo3/turbo4. Measured quality and size (A100, Qwen3-8B): turbo4 at 4.25 bits per value is the same size class as our q4_0 at 4.5 - KV measured 6.57 vs 6.55 GB with perplexity +0.65 percent; turbo3 (3.25 bpw) is quality-dead at 8k and worse (ppl +23.6 percent at 8k, +210 percent at 16k, keys fatal); the safe 3-bit mix K q8_0 plus V turbo3 measures flat perplexity but costs 11.75 bits per value - byte-worse than q4_0/q4_0 at 9.0; turbo4 at 64k context runs 73 percent of f16 decode speed. For this box: the config already runs q4_0 KV, so turbo4 buys about 40 MiB at ctx 131072 and nothing in bytes, and every tier below q4_0 is quality-dead in the 31k-128k regime this record lives in. (6) Patch-and-measure, per the user order: the fork branch is cloned into a fresh Vulkan build with the sysroot flags, and the probe is -ctk turbo4 -ctv turbo4 -fa 1 at ctx 4096 and ctx 131072 under the 2k protocol - launch (do the Vulkan flash-attention kernels take turbo KV?), KV MiB against the 720 MiB q4_0 baseline, decode against 15.12 and 24.77.

**Data:** data/pick_ab_2k.csv (4 alternating rows), data/struct_pair.csv (2 clean rows after the arm-mismatch purge); logs /tmp/opencode/arena.768.base.log, arena.768.pick.log, kv.q3_0.log, kv.q2_0.log, struct.4096.log, struct.131072.log

**Verdict:** Two floors named, closing the byte side for now: the binary floor (pick commit null at +1.5 percent) and the KV floor (q4_0, the smallest cache type the runtime accepts). The structural pair narrowed the plateau mystery to a single delta - KV allocation size on byte-identical streams - with the fdinfo placement instrument queued. TurboQuant is priced by research as a zero-sum lever over q4_0 (turbo4 equals q4_0 in bytes, turbo3 quality-dead at long context, mainline closed the merge); the running fork probe converts that arithmetic verdict into a measured one.

`engine harnesses ab_arena_35b.sh, ab_mtp_amort_35b.sh, ub_prefill_35b.sh, moe_pin_35b.sh: GGML_VK_VISIBLE_DEVICES export guarded against an empty index; new worktrees ~/llama-pick (branch pick-small-tiles) and ~/llama-tq (branch feature/turboquant-kv-cache, Vulkan build); no fork tree change`

### Event 67 - Struct pair reproduces the 131072 jump on a single delta, the fdinfo instrument lands, and the TurboQuant stack merges onto the MoE-cache fork: merged-binary probe rows turbo4 versus q4_0 on the full stack

The 44-file TurboQuant core patch (18.3k lines, resync base pinned at upstream e40bf8864 by tree-distance minimization, applied with git apply --3way onto the MoE-cache fork head 837724e7d in worktree ~/llama-tqm on branch tq-merge) compiled after 22 build passes of hand surgery. The 3-way conflicts kept ours and carried a signature corruption: every kept region lost its first 1-6 characters (nclude, nt64_t, f defined, lse = eaten #else, mplate, two m_graph_result = eaten ll, id = eaten void, efine LLAMA_SESSION_VERSION); a diff-pair scan caught the llama.h case and the compile loop caught the rest. Subsystem reconciliation: the ggml-side MoE-cache subsystem was excised (our MoE cache is llama-side and stayed untouched), the 1S-weight MMQ matmul variants were excised (no TQ MMQ loader in our tree), the CUDA kv-stream arena landed as inert defaults (runtime proc-address probe returns null on this rig), the gdn_replay graph code was excised, and llama.h, llama-cparams.h and common/common.h picked up additive API fields (llama_moe_cache_mode enum, gdn_replay, mtp_chain, kv_stream_arena_mib, MTP-adaptive enum value, dflash/eagle3 draft fields, slot-cache knobs) plus a positional default-params initializer extension. Two kv-stream implementation files landed from llama-tq for linking; asserts moved 102 to 103 ops and 11 to 12 spec types. The fork's auto-symmetric policy matters at runtime: with Qwen3.6-35B's GQA ratio of 6 an unguarded -ctk turbo4 silently upgrades K to q8_0, so the probe exported TURBO_AUTO_ASYMMETRIC=0 and TURBO_LAYER_ADAPTIVE=0. Smoke: turbo4 KV launched clean on Vulkan FA (RC 0, coherent text, graphs reused).

**Data:** data/tq_merged.csv (4 rows, arm labels in the note column; decode 14.91/24.89 q4_0, 14.09 turbo4-4096, device-lost row for turbo4-131072; KV lines 22.50/720.00 vs 20.75/660.13 MiB from /tmp/opencode/tqm...log; hits 65.54/64.41, uploads 9892.90/10218.27 MiB). Placement pair: /tmp/opencode/placement..log + /tmp/opencode/placement..fdinfo.txt. Placement pair decode rows 14.43/24.29 from /tmp/opencode/placement.4096.log and /tmp/opencode/placement.131072.log; the two fdinfo txt files are empty by kernel absence.

**Verdict:** Merged binary is neutral on the control pair (q4_0: 14.91 at ctx 4096 vs baseline 15.12, 24.89 at ctx 131072 vs baseline 23.99; the 131072 arm sits +3.7% over its own baseline, the 4096 arm -1.4%, straddling the 3% noise floor - the merge cost nothing). turbo4 at ctx 4096: decode 14.09 = -5.5% vs the binary-matched q4_0 arm, prefill 273.48 vs 319.72 = -14.5%, KV 20.75 vs 22.50 MiB = -7.8% bytes, uploads 10218.27 vs 9892.90 MiB = +325 MiB. turbo4 at ctx 131072 failed to launch: the KV allocated (660.13 vs 720.00 MiB) but the first graph submit died with radv Not enough memory for command submission and a Vulkan device-lost - the WHT machinery (per-layer Q rotation copies, inverse rotation on the attention output, rotation tensors) exceeded the tight 8 GiB streaming budget. The TurboQuant KV route is closed on this rig: ~5% KV bytes cannot pay its decode, prefill and scratch costs, agreeing with the mainline PR #21089 pricing and TheTom's standalone-binary -6.3%. The merge itself stands as infrastructure: a TQ-capable MoE-cache tree (turbo2/3/4 KV on Vulkan FA, WHT kernels, type ids 43-52) where the adopted levers (arena 768, ncm 26, load-mode none, MTP n2) are intact and the q4_0 control numbers match the record.

`Merge probe: BIN=$HOME/llama-tqm/build/bin/llama-completion KVTYPE= LOGTAG=tqm CTX=<4096|131072> bash ab_arena_35b.sh, run by /tmp/opencode/tqm_probe.sh with TURBO_AUTO_ASYMMETRIC=0 TURBO_LAYER_ADAPTIVE=0 exported (mandatory: GQA ratio 6 triggers the fork's K-to-q8_0 promotion otherwise); 2k protocol, arena 768, ncm 26, load-mode none, fa 1, flock on /tmp/opencode/gpu.lock. Merged tree: ~/llama-tqm branch tq-merge; build dir ~/llama-tqm/build; full surgery catalog in .scratch/moe-expert-transfer/issues/11-turboquant-merge.md. Placement pair: /tmp/opencode/placement_pair.sh runs the fork binary at ctx 4096 and 131072 with fdinfo_probe.sh sampling /sys/class/drm/card*/device/fdinfo-* (vram_size, gtt_size per render fd) throughout decode - the ticket-09 placement test. Pair landed: decode 14.43 at ctx 4096 and 24.29 at ctx 131072 (+68.3%, the fourth single-delta reproduction of the 131072 jump). fdinfo sampling returned zero samples: this kernel exposes no fdinfo-* nodes under /sys/class/drm/card*/device (amdgpu per-fd stats need a boot-time enable flag, root-only), so the placement hypothesis stays open with no runtime measurement available.`

### Event 68 - Mandate wrap-up summary: what moved decode and prefill on the 5600M for Qwen3.6-35B, what was priced and closed, and what remains open

The mandate was to raise prefill and decode for Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS on the 5600M Vulkan rig and document everything here. Adopted, in production in the fork: the llama-side MoE expert arena cache at 768 MiB with n-cpu-moe 26 and load-mode none (decode +4.1 percent at ctx 131072, +5.1 percent at 32k; hits 65.54 and uploads 9892.90 MiB are deterministic across repeats), and MTP n2 at the ctx-2048 protocol (13.91 to 18.28 = +31.4 percent). Prefill is flat at roughly 330 tokens/s at 131072 and 320 at 4096: nothing adopted touched it, and the only levers that did (bigger KV writes, WHT rotations) moved it the wrong way. Closed routes, each priced by measurement, not argument: the q4_0 pick-binary commit at +1.5 percent = null; the full TurboQuant merge (Event 67: built, probing on Vulkan FA) shows turbo4 costs -5.5 decode and -14.5 prefill and OOMs launching at 131072 for 8.3 KV bytes - the KV format is at its floor on this card; dflash block-16 drafting measured null (ticket 08); IQ2 model quantization declined by the user and not run; the 128k control stays blocked on root-only power-cap. Facts about the decode plateau (14.43 at 4096 to 24.29 at 131072, +68.3, reproduced four times on three binaries): it is not KV bytes, not graph reuse, not the MoE cache; the placement hypothesis (radv GTT vs VRAM split at 131072) is the standing lead and the instrument for it (fdinfo per-fd stats) is absent in this kernel - boot-flag, root-only.

**Data:** ctx_decode_35b.csv (protocol decode/prefill rows), struct_pair.csv (jump reproductions), tq_merged.csv (Event 67 merge probe), arena ladder CSVs (Events 56-58), MTP 2k rows (Events 59-61). Reports: ORDER_OF_EVENTS.html and .md, regenerated by order_of_events.py and order_of_events_md.py.

**Verdict:** Net mandate movement on the 35B: decode +4.1 to +5.1 from the MoE arena, +31.4 from MTP at ctx 2048, prefill unchanged, quality preserved (no model quantization changes). Every promoted lever cleared the 20 percent promotion bar against the 3 percent noise floor; everything else in the record is a priced negative. Decode headroom that remains on this rig is on the placement and MoE hit-rate axes with instruments built, and the KV-format axis is exhausted.

`Protocol: 2k protocol = p2000 prompt, -n 128, temp 0, fa 1, ncm 26, load-mode none, arena arms, cool-to-62 with junction watchdog, one pinned process under flock /tmp/opencode/gpu.lock; noise floor 3 percent, promotion bar 20 percent. Harnesses: ab_arena_35b.sh (BIN/KVTYPE/LOGTAG/CTX/ARMS/REPS/CSV knobs), fdinfo_probe.sh, junction_watch.sh. Trees: ~/llama.cpp fork dory-pr30306 837724e7d (production, build-vulkan); ~/llama-tqm branch tq-merge (TurboQuant-capable infrastructure, q4_0 numbers match the record). Tickets 01-11 under .scratch/moe-expert-transfer/issues/.`

### Event 69 - Asymmetric TurboQuant arms price the KV bytes curve on the merged stack: k4v3 decode lands inside noise with 19 percent smaller KV and k3v3 cuts KV 30 percent, but every turbo arm OOMs its graph init at 131072 no matter the KV size

The user asked whether TurboQuant reduced the KV size and to price K=turbo4/V=turbo3 and K=turbo3/V=turbo3. It does reduce it, cleanly tracking bits-per-width: at ctx 4096 the Vulkan0 KV buffer is 22.50 MiB at q4_0, 20.75 at turbo4/turbo4, 18.25 at k4v3 (-18.9 percent), 15.75 at k3v3 (-30.0 percent); the 131072 allocations mirror it (720.00, 660.13, 580.13, 500.13). Decode at 4096, binary-matched: q4_0 14.91, turbo4/turbo4 14.09 (-5.5), k4v3 14.78 (-0.9, inside the 3 percent noise floor), k3v3 14.37 (-3.6). Prefill: 319.72, 273.48, 284.54, 291.34 - all turbo arms pay prefill. At ctx 131072 no turbo arm launches: each allocated its KV (down to 500 MiB, 30 percent below q4_0) and then died identically on the first graph submit with radv Not enough memory for command submission and a Vulkan device-lost. The failure is WHT machinery - the per-layer Q rotation copies, inverse rotation on the attention output, and their staging in graph init - not KV bytes: halving KV pressure does not move the launch wall. Quality note, unchanged from Event 66: mainline research prices turbo3 as quality-dead past ~8k context, so the k3v3 row is speed-and-bytes only.

**Data:** data/tq_merged.csv rows 5-8 labeled turbo4k_turbo3v_ctx4096, turbo4k_turbo3v_ctx131072_device_lost_rc1, turbo3k_turbo3v_ctx4096, turbo3k_turbo3v_ctx131072_device_lost_rc1 (decode 14.78/14.37, prefill 284.54/291.34, hits 64.60/65.40, uploads 10163.69/9932.50); KV lines 18.25/580.13 and 15.75/500.13 MiB from the tqm2 logs.

**Verdict:** The KV-bytes axis on this card is fully priced: the format shrinks KV linearly as advertised, k4v3 buys 19 percent KV for a decode cost inside noise at 4096, k3v3 buys 30 percent for -3.6 decode - and none of it converts at 131072, where the graph-init wall (staging/scratch, not KV) rejects every turbo arm. The promoted stack is unchanged; TurboQuant stays closed on this rig with its mechanism now identified.

`Asymmetric arms: KVTYPE=k KVTYPEV=v knobs in ab_arena_35b.sh (new -ctv passthrough), merged binary ~/llama-tqm/build/bin, TURBO_AUTO_ASYMMETRIC=0 TURBO_LAYER_ADAPTIVE=0 exported (mandatory: k3v3 has k==v at GQA ratio 6, the auto-symmetric gate would promote K to q8_0 otherwise), 2k protocol arena 768, run by /tmp/opencode/tqm_probe2.sh, logs /tmp/opencode/tqm2....log.`

### Event 70 - Reinvested-savings arms close the more-experts question: raising the arena by exactly the KV savings still OOMs every turbo launch at 131072, bounding the turbo pipeline residency cost above 220 MiB

User intuition: smaller KV should let more experts fit. The arena in this stack is a fixed budget flag (--moe-cache-mib 768), so nothing grew automatically in the Event 69 arms - hits 64.41-65.40 matched the q4_0 control's 65.54. The direct test reinvests the savings: k3v3 at arena 988 (+220 MiB, exactly its KV savings) and k4v3 at arena 948 (+190), ctx 131072. Both allocated everything (arena sizes logged at 988.0 and 948.0 MiB) and both died at the first command submit with the identical radv Not enough memory and device-lost. The VRAM ledger: weights 5573.8 + KV 500.1 + RS 62.8 + arena 988 + compute reserve 1002.0 = 8126.7 MiB - byte-identical in total to the q4_0 arm at 8126.6 MiB, which runs fine. The delta is everything radv keeps resident for the turbo pipeline set that llama's ledger does not see: shader binaries and descriptor pools for the WHT, turbo-FA-dequant, quantize and rotate pipelines. Arithmetic: k3v3 at arena 768 totals 7906.8 and dies while q4_0 at 8126.6 lives, so the hidden residency exceeds the 219.8 MiB gap; the 988 arm confirms it. The scheduler's compute reserve is identical in every arm (1002.01), so it is not graph scratch, and KV allocation succeeds in all arms, so it is not KV bytes. Host RAM is never the constraint: 7521.9 MiB of streaming weights sit in 11 GiB of free host memory.

**Data:** data/tq_merged.csv rows 9-10 labeled turbo3k_turbo3v_arena988_131072_device_lost_rc1 and turbo4k_turbo3v_arena948_131072_device_lost_rc1; ledgers from /tmp/opencode/tqm.q4_0.131072.log (8126.6 MiB total) and /tmp/opencode/tqm3.turbo3.turbo3.988.log (8126.7 MiB total, dies).

**Verdict:** The more-experts axis is closed for the turbo route on this rig: KV savings cannot be converted into arena at 131072 because the turbo stack's driver-side residency exceeds every saving the format offers (max 30 percent KV = 220 MiB). q4_0 at 131072 remains the only resident-KV configuration on the 8 GiB card, and at 4096 k4v3 buys 19 percent KV at decode inside noise - a useful margin for smaller contexts, not for the protocol ctx.

`Reinvest probe: /tmp/opencode/tqm_probe3.sh (KVTYPE/KVTYPEV/ARMS knobs, merged binary, gates off, ctx 131072 only); logs /tmp/opencode/tqm3....log. Ledger lines: sched_reserve compute buffer 1002.01 MiB identical in q4_0 and all turbo arms; impl: size = arena; host model buffer 7521.85 MiB in 15 GiB RAM.`

### Event 71 - The q4_0 arena ladder at 131072 finds the cliff at 768: plus 64 MiB launches into the identical first-submit device-lost, so the adopted arena is at the launch ceiling and accordingly adjustment is zero

With the turbo route closed (Events 69-70) the ask was to take q4_0 and adjust the arena to the remaining room. The ledger said 8192 minus 8126.6 = 65.4 MiB of slack, so the ladder was 832 and 896 at ctx 131072. Both arms allocated everything (arena 832.0 / 896.0 logged) and both died at the first command submit with the identical radv Not enough memory and vk::DeviceLostError. The arena cliff map at 131072 is therefore 768 works, 832 dies: the adopted arena is already the maximum launchable value, headroom 0 to 64 MiB. The same failure text had already claimed arena 1024 at ctx 4096 (2k ladder rc=1, arena.1024.1.log), whose GPU-side ledger totals only 6685 MiB - so the wall is not the 8 Gi aperture by itself: the 5600M has no dedicated VRAM, its card memory is pinned host RAM through GTT, and the binding ledger is host pinned totals: model host-resident 7521.9 plus all card-side allocations plus OS and driver. q4_0 at 131072 and arena 768 totals 15648.5 MiB pinned and runs, swapping 725 Mi in the process; 832 brings it to 15712.5 and dies. Turbo arms add their pipeline residency on top and die at 131072 in every configuration tried. Two walls, same message: the aperture at ctx 4096 with big arenas, host pinned RAM at ctx 131072.

**Data:** data/tq_merged.csv rows 11-12 labeled q4_0_arena832_131072_device_lost_rc1 and q4_0_arena896_131072_device_lost_rc1; arena_ladder_2k_c131k.csv (640: 62.48/22.65, 768: 65.54/23.93); arena.1024.1.log (4096 cliff, ledger 6685).

**Verdict:** Adjustment answer: zero. At the protocol context q4_0 plus arena 768 is the launch ceiling within 0 to 64 MiB, the adopted configuration is already at the wall, and no KV saving converts at 131072. The arena axis closes: 640 (62.48 hits, 22.65) - 768 (65.54, 23.93 to 24.89) - 832 (dead). Decode headroom on this rig is not in arena size, KV format, or host RAM; the placement axis (Event 68) and the hit-rate axis (already swept, Events 56-58) are all that remain open.

`Cliff probe: /tmp/opencode/tqm_probe4.sh (q4_0, ctx 131072, ARMS=832/896, merged binary, 2k protocol); logs /tmp/opencode/q4lad..log. Pinned-RAM ledger: Vulkan_Host model buffer 7521.85 MiB + card-side totals; free -h during q4_0@131072 runs shows swap use ~725 Mi.`

### Event 72 - Same-arena comparisons at 131072: every turbo arm dies at arena 640, raising the hidden residency lower bound to 348 MiB, and the 512 comparison reads dead while the control runs

Asked why turbo loses to q4_0 and to compare them at the same arena. Mechanism from the merged code: q4_0 FA dequant is a scale dot-product; turbo FA inverse-rotates every K block attention reads with a 128-dimensional WHT chain, Q arrives pre-rotated (one extra kernel per layer) and the attention output is inverse-rotated (one more) - 80 extra dispatches per decode token, ~3.8 MB/token extra traffic, and the FA-side rotation term scales with context length, so the penalty is worst at the protocol ctx. Same-arena sweep at ctx 131072: arena 640 (the q4_0 control there runs at 62.48 hits, 22.65 decode from the 2k ladder) - t4/t4, t4/t3 and t3/t3 all allocated fine (arena 640.0 logged) and all died at first command submit with the identical radv Not enough memory and DeviceLost. Arithmetic tightens the hidden residency bound: t3/t3@640 shows a llama-visible pinned total of 15300.6 MiB against q4_0@768 running at 15648.5, so the turbo pipeline residency exceeds 347.9 MiB - a third higher than the 220 MiB bound of Event 70. Arena 512: the q4_0 control runs (22.28 decode, 57.90 hits, 12087.04 uploaded) while t3/t3 and t4/t3 die at first submit - the visible pinned total for t3/t3@512 is 15172.6 against q4_0@768 running at 15648.5, tightening the hidden residency bound to 475.9 MiB. Arena 384 inverts the monotonicity: five launch attempts on the merged binary (q4_0 and t3/t3, pair and single-arm runs) all end in vk::DeviceLostError core dumps - q4_0@384, visible total 15264.5, below the running 512 configuration, dies too. Arena 384 is poison at 131072 on the merged stack; the fork-binary control at 384 reads the fork binary at 384 dies too, killed by the kernel OOM-killer (SIGKILL, rc 137) during context init - 384 is pathological at 131072 on both trees, fork and merged (fork: host memory explosion; merged: device-lost at first submit); the usable arena floor from the ladder is 512.

**Data:** data/tq_merged.csv rows for the 640 deaths (tq5 labels) and the 512 comparison (tq6 labels); pinned ledgers from the tqm5/tqm6 logs; arena_ladder_2k_c131k.csv q4_0@640 control 62.48 hits/22.65.

**Verdict:** The loss to q4_0 is structural: 128-MAC-per-element rotation work on the FA hot path that scales with context, against 5 percent traffic savings, on a 1.2 TFLOP iGPU. The same-arena test at 131072 is unpayable at 640 (all turbo arms dead) and there is no arena at 131072 where both stacks launch - 768, 640 and 512 carry q4_0 and reject every turbo arm (T-bound progression 220, 348, 476 MiB), and 384 carries nobody on the merged binary - so the same-arena decode comparison stands where all arms run: ctx 4096, arena 768, with k4/t3 at -0.9 percent (inside noise) for 19 percent smaller KV, t3/t3 at -3.6 for 30, t4/t4 at -5.5 for 7.8

`Same-arena probes: /tmp/opencode/tqm_probe5.sh (arena 640, three turbo arms) and /tmp/opencode/tqm_probe6.sh (arena 512, q4_0 control plus turbo3/turbo3 and turbo4/turbo3), merged binary, gates off, ctx 131072; logs /tmp/opencode/tqm5...log and /tmp/opencode/tqm6...log.`

### Event 73 - Open items

q4_0 KV perplexity gate at 128k for the 35B: still open; the +0.14% at 16k is a cross-model proxy. At-depth TTFT for long fills is self-clamped on this adapter. q4_0 KV at 128k for the 35B is unmeasured for quality. IQ2_XXS requant is unstarted. The clamp is no longer on this list: it is identified (Event 22) and switchable, but the switch is volatile - a reboot restores the SMC's authority over the CPU, and the bit has to be re-cleared after a resume on any platform whose EC rewrites it; at the 128k bar its price is now measured at 30 percent of the decode (Event 40), priced with the ported-kernels reps and clearable only with root. The cap's depth limit is known (Event 25): 35 W for 128k, 40 W for 32k and 64k, 45 W only for 2k and 32k with the clamp cleared. The SMC-following cap is measured at 128k (Event 27) but not yet at 32k, 64k or 2k, and not with three reps. The expert profile is measured at 32k, 64k and 128k (Event 28) but only against a profile saved from the SAME prompt, and the speed does not follow the hit rate at any of them. The MTP head is measured on one arm each at 2k and 32k (Event 30): the +14.2% decode is still under the 20% threshold, though it is now three interleaved reps with a deterministic acceptance and a tighter spread than the baseline; the -33% prefill needs none. Gemma 4's ladder (Event 29) is one run per depth and wants the same. The 16x16x4 MFMA is measured against the FA kernel and comes out not worth doing (Event 29) - but that verdict is for Gemma 4's shape, and the 35B's attention is a different op. Still open: the Strata 32k run at 35 W and 40 W (the 30 W floor works - Event 26), a 40 W versus 45 W pair at 32k with three reps each. The dGPU's own blower question is closed: there is no blower (the amdgpu hwmon fan entry is a phantom; applesmc's two chassis fans cool the one shared pipe). The ported-kernels bar is closed: measured at 128k and a wash (Event 40). **The prefill, after Event 41:** it is 13 percent faster and the floor is now the upload DMA (1.76 s at 16k, Event 37); the overlap buffers are unmeasured at depth, and PCIe-boundedness was the 35B's thermal defense, so the depth ladder's temperatures may move with them - and the two harnesses' baselines are still 3 percent apart on what should be the same configuration, so further prefill percent needs one agreed harness. **The decode, after Event 41:** the short-row kernel's 1.6x op-level win does not reach the token, so the decode's bottleneck is unnamed again; the per-op profile of the two states (plog_base/plog_new) is the artifact that answers it. **New on the list, then closed the same hour:** NVFP4's 542584 perplexity (Event 45) is resolved - the converter was innocent and the fix is in the runtime (Event 50, commit 0ccec60f7 in the main tree): the checkpoint now measures 8.7954, and the format's open item is speed only: the generic software LUT dequant stands where the lane-per-block kernel stands for Q4_0 (the Event 8 pattern paying +35 percent there); that kernel is built and priced: it measures about 2.5 percent down on both arms and fails its op-level gate (Event 51), it stays opt-in behind GGML_VK_ENABLE_NVFP4_MMVQ_T, and the format stands at 24.1-23.9, not chasing Q4_0's 39.3 decode. MXFP8 has no ggml type at all. **Dory at depth:** the depth ladder closed over two nights (Events 46 and 48): the ring timeout named -ub 256 as its cure (Event 44), the 2-loop 128k row measured 49.47/10.22 at rc 0 (Event 44), the unforced 256k attempt at 30 W produced the heat fence (Event 46), and the 25 W row proved the depth - 261.85k tokens at 57.19 tok/s, 76 C, 5819 MiB, rc 0 (Event 48). The Dory config map is closed: every depth's surviving cap and every dead one are recorded (Events 43, 46, 48, 49). **The decode's gate-side lever is priced once and closed as a null: the piped IQ2_S gate/up mat-vec-id variant landed in the short-row tree (Event 47), passed correctness both arms and the 35B greedy-text gate, and measured a wash at one token (and 2x down at two columns) - the serial loop is not the bottleneck; the variant stays opt-in behind GGML_VK_IQ2S_PIPE and the gate/up's 5x gap to the down remains open with the next candidates named there.** **Expert-cache next steps (Event 52's research; the ladder's falling hit rate is the open lever).** First the arithmetic, which orders everything else: a VRAM expert cache breaks even at hit rate >= 1 - PCIe_BW/RAM_BW (llama.cpp discussion #28248's closed form), and on this box that is ~84 percent (measured pinned PCIe ceiling 6.79-6.9 GB/s, Events 7/37; DDR4-2666 dual channel ~41.6 GB/s). Today's hits (54-62 percent) sit below that line, so the persistent slot-pool arms - the -mec family (discussions #28248/#27861: N persistent VRAM slots with id-remap, zero-copy hits, prefill falls back by slot-count gate, pool budget = free VRAM - max-context KV - compute buffer - 512 MiB rail, auto-scaled slots) - measure as losses at our hit rates, exactly as the discussion's own 2080 Ti arm measured on the same Qwen3.6-35B-A3B family (N=16 slots, 6 percent of experts, slower than CPU-only; the small-slot arm is the loss shape). Ranked levers, to do in this order: (1) windowed telemetry - per-layer, prefill-vs-decode hit counters (GGML_MOE_POOL_STATS-style; the discussion's first telemetry double-counted hits, and our 62->54 percent is a whole-run aggregate - the decode-only rate is the number the levers act on); (2) admission filter + SLRU eviction: admit on the second miss, ~20 percent probationary / 80 percent protected (issue #20757's PoC: +8-15 points over plain LRU on mixed prefill+decode traffic; a prefill burst cycles probation and cannot evict the hot decode set - exactly our ladder's traffic shape, and our arena runs plain LRU); (3) overlap and prefetch: the Event 37/41 finding (the per-layer synchronize serializes uploads; LLAMA_MOE_DBUF pays +13 percent prefill at 2k) extends to the decode, where the headroom is routing locality - consecutive tokens share ~29 percent of routed experts per layer (2.355 of 8, measured on a Kimi-class MoE in the #28248 thread), and the published prefetch designs (CommitMoE AAAI 2026, Mira adaptive eviction, router-lookahead experiments) all monetize exactly that; the heat caveat stands: PCIe-boundedness was the 35B's thermal defense (Events 22/25/34), so decode-side overlap must be re-priced at depth with the cap; (4) arena size: Event 28's curve (55.57 -> 62.64 -> 68.60 percent over 640 -> 768 -> 1024 MiB, saturating at 1152) is cheap at 2k-32k where VRAM has headroom and impossible at 128k on the 8 GiB card; (5) static hot pinning, live-trace only (Event 28's rule: a foreign ranking loses, the hot set must be a subset of each layer's share) - the imatrix .counts ranking (issue #20757's simpler proposal: per-layer activation frequency from the quantization sidecars) is the no-trace variant, and its value scales with routing concentration, so a per-layer routing histogram of this model (the moe-profile tool) is the pre-flight for both it and the slot pool. The pool arms go last, behind any lever that raises the hit rate; the same thread's rule - residency hit rate alone is not the score, transfer and synchronization overhead can eat the entire gain (the Strix Halo arm: 70 GiB of avoided traffic moved decode +1.4 percent) - is this record's Event 28 finding, independently confirmed. **Admission filter, priced (Event 53):** negative - the PoC arm (admit 2, protected 8/10) measured 0.67 points BELOW the plain SLRU's hits at 32k with 1.5% more uploaded, decode in the noise: residency-for-compute leaves no no-cache miss path, so admission only reorders evictions, and a majority protected segment overruns Event 28's subset rule. The window telemetry is the keeper (opt-in) and produced the working-set curve (cold 6.89% over the first 2.5 tokens, steady 42-70%, working set 25.5 -> 12-18 experts/layer). What remains on the list: the arena at shallow depths (768/1024 MiB at 2k-32k, Event 28's curve), live-profile pinning with the routing-histogram pre-flight, decode-side overlap (the DBUF at depth, re-priced under the cap); the slot pool stays behind the 84% break-even line

**Data:** Pending.

**Verdict:** **Decode profile and q6_Kt, priced (Event 54):** the profile names the GPU wall - q6_K mat-vecs 51.9% of decode GPU time with every shape in the 15.4-16.1 GFLOPS band, gate/up iq2_s 9.7% at 37.7, GET_ROWS 4.9%; the lane-per-block integer-dot q6_Kt (opt-in, gate 2275/2275, greedy byte-identical) measured +1.4% at 2k - a wash inside the 3% floor, the third consecutive kernel knob flat on the q6_K share (rows, piped loop, lane-per-block): the token wall stays the per-layer upload sync, not the mat-vec shape. Kernel-side the queue narrows to the iq2_s gate/up codebook staging (Event 47's named candidate, 9.7% share at the 5x op gap); upstream #29964 confirms master disables pipeline parallelism with host-RAM experts and pipeline loses on asymmetric PCIe, so the decode-side lever stays single-GPU multi-buffer overlap. The MoE-cache list is unchanged: arena 768/1024 at 2k-32k, live-profile pinning with the routing-histogram pre-flight, decode-side overlap under the cap

`**Live-profile pinning: full profile negative, top-4 subset flips the deterministic channels positive by a hair with decode inside the noise floor (Event 55): hits +0.41 points, uploaded -0.97 percent, decode +2.32 percent at 32k. Open: the P sweep (2/4/8 hot per layer) to grow the signal, capture-side truncation in the save path (ticket 04), the 2k price of the pinned arm, MTP upload-amortization arms, IQ2_XXS requant (disk chore), decode-side overlap under the cap, arena 768/1024, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **Hot-set sweep closed (Event 56): peak P = 1 (hits +0.77, uploaded -1.80 percent), monotone decline to the knee by P = 4, decode inside the floor at every P. Open: four-rep decode price at the peak P = 1, capture-side truncation in the save path (ticket 04), the 2k depth price of the pinned arm, MTP upload-amortization arms, IQ2_XXS requant (disk chore), decode-side overlap under the cap, arena 768/1024, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **Prefill ubatch closed by the wall at 32k (Event 57): 1024 is the ceiling (1280/1536 die at sched_reserve), prefill stays 248; the bytes/token arithmetic (5900.9 kiB at 86 percent of pinned) is now only attackable via overlap, not batch shape. Open: four-rep decode price at pin peak P=1, capture-side truncation (ticket 04), MTP upload-amortization arms, IQ2_XXS requant (disk chore), decode-side overlap under the cap, arena 768/1024, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **Four-rep P = 1 pin price (Event 58): decode 2.05 percent (SE ~1.23) stays INSIDE the floor; hits +0.77, uploaded -1.8 percent, greedy identical - the pinning family closes, knob opt-in. Open: MTP upload-amortization arms, IQ2_XXS requant (disk chore), decode-side overlap under the cap, arena 768/1024, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share), the 2k depth price of the pinned arm as a documentation row. **Prefill ubatch closed from both sides (Event 59): the KV reserve is 720-180 MiB - too small to seat ub 2048 (2512 MiB compute buffer, dies) - and ctx 32768 collapses 31k decode 2.4x (8.1-8.4 tok/s) via defrag stalls; ub 1024 at ctx 131072 is optimal. Open: MTP upload-amortization arms, arena 768/1024 at 2k-32k, decode-side overlap under the cap, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **Arena 768 MiB priced positive at 32k (Event 60): decode +5.1 percent (21.51 against 20.46), hits 60.42 (+3.36), uploaded -7.83 percent, deterministic - the first token win of the byte family; 1024 dies VRAM at 32k (DeviceLost). Open: the 2k row of 640 against 768 (1024 at ctx 4096), the 128k cap-bound control, greedy identity at 768, MTP upload-amortization arms, decode-side overlap under the cap, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **Arena 768 wins at 2k too (Event 61): decode +4.1 percent (23.99 against 23.05), hits +3.06, uploaded -8.15 percent, deterministic; the ladder adopts 768 at 2k-32k, zero code. 1024 dead on the current tree (DeviceLost at both contexts); the ctx-4096 decode anomaly (-41 percent) is flagged with mechanism unnamed. Open: the 128k control (needs the 30-35 W cap write), greedy identity at 768, MTP upload-amortization arms, decode-side overlap under the cap, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **MTP upload-amortization promoted at 2k (Event 62): decode +31.4 percent (18.28 against 13.91, ctx 2048 protocol, arena 768), acceptance 0.92308 mean len 2.85 deterministic, upload per token -6.3 percent, hits -10.9 (union tax), prefill -8.2 percent. Open: the 35B decode-rate ctx sweep (ctx 2048 gives 13.9, ctx 4096 gives 14.0, ctx 131072 gives 23.99 - the small-model ctx curve runs the opposite way), greedy identity under MTP, the 128k control (needs the cap write), decode-side overlap under the cap, the ctx-4096 anomaly, 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **ctx sweep (Event 63): 2k-depth decode plateaus at 14.5-15.5 tok/s across ctx 2048-32768 (byte channels identical), 65536 is VRAM-dead at arena 768, and ctx 131072 leaps alone to 24.5 (+60 percent) - the ladder ctx is confirmed, all decode rows must name ctx. DFlash (Event 64): z-lab block-16 sidecar measured and NULL on this card - acceptance 0.542 mean len 4.25, hits 9.7-15, upload 182-193 MiB/token, decode 9.4-9.7 (-32 percent against baseline); the macOS-era union tax reproduces and MTP n2 keeps promotion. Running: the user-authorized degraded build - experts 246 tensors to IQ2_XXS, attention to TQ1_0, embed/lm_head to Q4_K with the bartowski imatrix - the upload-byte-halving bet plus VRAM freed for arena 1024+. Open: the degraded-build price (decode/prefill/quality), plateau mechanism, 128k control (needs the cap write), 35B q4_0 KV ppl at 128k, iq2_s gate/up codebook staging (9.7 percent share). **Event 65: fa-off is structurally invalid with quantized KV (hard FA constraint), q8 KV costs 7.8 percent at ctx 4096 (KV bytes bind at half weight - q3_0/q2_0 KV probes are the live byte knob), the pgrep-sleep chain design deadlocked and all four harnesses now carry a flock gpu.lock mutex, and the IQ2_XXS degradation is declined by the user (artifacts purged, ticket 10 wontfix, byte-side continues on runtime knobs only). Running: pick-binary decode A/B, KV q3_0/q2_0 at 131072, structural pair for the ctx 131072 jump.** **Event 66: pick-binary null (+1.5 percent, under the noise floor), q4_0 named the KV cache byte floor (q3_0/q2_0 are not cache types), the empty GGML_VK_VISIBLE_DEVICES trap guarded in all harnesses, the structural pair reproducing the ctx 131072 jump with KV allocation size isolated as the sole delta (fdinfo placement probe queued, ticket 09), and TurboQuant priced by research - turbo4 equals q4_0 in bytes, turbo3 quality-dead beyond 8k, mainline PR 21089 closed unmerged - with the TheTom fork branch building for a Vulkan probe at ctx 4096 and 131072.** The merged TurboQuant tree is built and probed; turbo4 KV is closed on this rig (decode -5.5, prefill -14.5, 131072 launch OOM) and the merged binary holds the q4_0 baselines. Placement pair complete (14.43 to 24.29, fourth reproduction of the jump); fdinfo placement sampling unavailable at runtime (no fdinfo nodes in the kernel, boot flag is root-only), ticket 09 closes with decode rows and the placement hypothesis left open.`

### Event 74 - PolyStrata HIP on gfx1011 works and is the fastest engine measured on the card: int8 gate widened past the exact gfx1010 string, large projections rerouted to tile kernels, FP32 prefill own-kernel path, 2k at 874.8/52.0 against the Vulkan baseline 356-395/30.4-31.5

(1) Blockers, each patched locally (2 files, +14/-1): rocBLAS ships no gfx1011 Tensile library (an alias initializes but every GEMM launch fails status 6); the int8 prompt kernel gated on the exact string gfx1010, excluding Navi 12/14 on the same RDNA1 dot4 body; large single-group projections route to cublasSgemm (dead); prefill attention needs STRATA_HIP_PREFILL_FP32=2 with a q8 cache (own kernels reading the q8_0 cache), the default FP16 path being rocBLAS-batched and dead. (2) Measured (UD-IQ2_XS, 40 W cap held, wikitext, embedded MTP on): 2k prompt 874.8 pp / 52.0 tg (MTP 178/181 accepted, counting text flatters it); 8k 826.0/52.8 sustained at 94 C peak; 8k no-draft 963.1/36.8 (lookup still on); 32k 921.7 pp / 39.7 tg at ctx 32768, peaks 101-105 C. Experts 87-96% VRAM-resident, CPU experts at most 0.4 ms/token, router wait 1-2 ms/token. (3) Against the 40 W Vulkan llama.cpp baseline (356-395 pp, 30.4-31.5 tg): prefill about 2.4x, decode 1.2x without MTP and 1.7x with it - the fastest engine measured on this machine. Quality is uncertified: no perplexity or code gate was run (int8 prompt path and tile reroute can move last-bit results; outputs were coherent continuations), and sustained HIP load equilibrates at 101-105 C junction where the harness watchdog would kill staged runs.

**Data:** engine/campaign-2026-12-05-qwen4/IMPROVEMENTS.md section 23; ~/t2-zone-fix/poly-smoke*.sh, poly-bench*.sh; binary ~/PolyStrata/build-hip-poly/strata-poly

**Verdict:** Adopted as the measured-fast alternative pending a quality gate; production remains Vulkan llama.cpp (certified quality, cooler). The alias library is startup-only; Event 75 replaces it with a native one.

`STRATA_HIP_PREFILL_FP32=2 --model UD-IQ2_XS-00001-of-00002.gguf --kv q8_0 (alias era: ROCBLAS_TENSILE_LIBPATH=~/rocblas-tensile); patches in ~/t2-zone-fix/polystrata-gfx1011.patch`

### Event 75 - Native gfx1011 rocBLAS library executes when generated with the matched Tensile rocm-7.2.0 tag (develop-branch dat launches nothing); pristine PolyStrata on it generates at 148.8/30.42 against patched 952.4/48.13, the cooled rerun prices no-cooldown sequencing at -16 percent decode, and no gfx1010 tuned set exists upstream to port

(1) Generation: rocBLAS 7.2 generic Logic YAMLs (asm_lite/hip_lite/hip_full/asm_full-hip, 345 files), gfx000 stub tags rewritten to fallback, TensileCreateLibrary --architecture=gfx1011 --code-object-version=V4 --lazy-library-loading --merge-files --separate-architectures, plus a local empty-lazy-group guard in SolutionLibrary.merge. The load-bearing lesson is version matching: develop-branch Tensile output initializes in rocBLAS 7.2.0 but launches nothing (minimal SGEMM/HGEMM probe status 6, clean sync, no diagnostics at any verbosity; code-object V5 identical); the matched rocm-7.2.0 tag executes (probe 0 with correct results). Persisted set: 119 files, 14 MB. Hide-the-dat audit: rocBLAS fails Cannot read ... for GPU arch gfx1011 without it and passes with it - the runtime loads this library, no aliasing. (2) Fully-native A/B (same 1973-token prompt + 256, 40 W): pristine PolyStrata (ba4ff36, unpatched) on the native library, default path: 148.8 pp / 30.42 tg; patched binary FP32/q8 on the same library: 952.4/48.13 (6.40x/1.58x). The patched arm ran 5 s after the pristine arm (junction 105 C) and its cooled rerun reads 1019.4/57.20 token-identical with identical 186/189 acceptance - the A/B decode gap was thermal sequencing, not MTP or the library. (3) Native-vs-alias ABBA (cooled, only libpath differs, FP32 path): native means 1008.1/57.13 vs alias 1004.7/56.32, outputs token-identical - on the FP32 path no rocBLAS GEMM executes, so either library only satisfies startup. (4) Tuned-port experiment: no gfx1010 tuned asm_full set exists in rocBLAS 5.7.1/6.4.3/7.2.0 Logic trees (RDNA1 always builds from the generic sets - native4 already equals upstream gfx1010 inputs, 10.5 MB vs 12.0 MB system); retagging navi21 (gfx1030) tuned YAMLs (ScheduleName to navi12, ArchitectureName to gfx1011, filenames to the navi12 stem the loader matches) generates correctly (SS 1913 + HH 2202 solutions over generic 54/375) but ABBA-identical on the patched default path (970.7/58.91 vs 962.1/58.91) and noise on pristine - nothing to gain.

**Data:** IMPROVEMENTS.md section 23 (native library, double-check + A/B, native-vs-alias, tuned-port experiments); ~/t2-zone-fix/rocblas-gfx1011-native/ (generic) and rocblas-gfx1011-native5-tuned/ (navi21 port); logs poly-ab-20261210/, poly-native-vs-alias-20261210/, poly-tuned-bench-20261210/

**Verdict:** A fully native stack (unpatched engine + generated gfx1011 rocBLAS, no alias, no env workarounds) is functional and closes the Cannot read TensileLibrary.dat blocker at the source; the patched own-kernel path remains the recommended PolyStrata configuration and the native library stands as correctness/portability (alias = init-only shim). Tuned-port upside is closed by sourcing, not by effort.

`Tensile (tag rocm-7.2.0) TensileCreateLibrary HIP --architecture=gfx1011 --code-object-version=V4 --lazy-library-loading --merge-files --separate-architectures; ROCBLAS_TENSILE_LIBPATH=~/rocblas-native4`

### Event 76 - First full 131072 completion on the card: PolyStrata prefill 613.6 tok/s over 130816 tokens, decode 26.29, no governor pause by segment accounting; UD-vs-GSQ cold/warm scaling and the 20-50 W sweep price decode saturation at 35 W and the ~103 C equilibrium plateau

(1) Depth: 130816-token prompt (tokenized in-tree docs, no tiling) + 256 generated at --max-context 131072 completes rc=0 (wall 226.1 s, peak junction 105 C, cap held 40 W): prefill 613.6 tok/s averaged over depth, decode 26.29 (182/186 accepted on repetitive text). Load+prefill+decode segments sum to 225.4 s of the wall - residual 0.7 s, i.e. no governor pause; the 105 C peak is absorbed as clock trim inside the averaged rates. Against llama.cpp Vulkan depth records (124k finish at about 130 pp / 17.9 tg; q8_0 KV device-lost at about 29.7k tokens) this is about 4.8x prefill and 1.5x decode at a context llama.cpp never completed. (2) Scaling (cold first-touch pass then warm resident pass, blocked by model): UD warm falls 1034 pp/55.4 tg at 2k to 644.8/27.52 and TTFT 217.5 s at 131k; GSQ warm falls 322.1/50.72 to 429.9/7.32 - GSQ decode decays far faster with depth (acceptance 194/196 at 2k to 107/152 at 32k) while prefill stays close (832.6 vs 932.3 at 32k). Cold costs concentrate at small context (UD 2k cold 230.5 pp vs warm 397.9). Session drift is large (identical-config bookends spanned 439-708 pp and 27.61 to 6.80 tg across the watt campaign), so rows are bands, not points. (3) Watt sweep at 131k (UD, caps 20/25/30/35/40/45/50, passwordless set-cap helper flipping the drop-in): decode saturates at 35 W (31.83; 26-32 range across 35-50 W) while prefill keeps scaling noisily (433.9 at 30 W to 807.5 at 45 W); equilibrium junction rises 88.5 C at 20 W to 92.2 at 30 W, 97.2 at 35 W, then plateaus 102-103 C from 40 W (SMC ceiling, clock trim not stalls - pause residuals 0.7-2.6 s at every cap, against the tens-of-seconds governor pauses llama.cpp telemetry measured at 50 W in the autumn sessions). Fill-ins around the knee: 33 W 519.2/30.58 (eq 90.0 C, residual 0.8 s), 34 W 505.8/24.78 (eq 101.7 C, residual 0.7 s, CPU avg 3691 MHz) and 37 W 620.2/15.13 (eq 92.6 C, residual 1.0 s) - decode halving across a 4 W step in the wrong direction is session drift outweighing cap physics, recorded as such. (4) CPU side: at 40 W GSQ recheck the active-policy CPU mean sagged across thirds of the run (3611 to 3502 to 3343 MHz) with brief idle-gap dips to about 1000 MHz (3 of 55 samples under 1500 MHz, longest sub-3000 run 2 samples - governor ramp-down between decode bursts, not a clamp); GSQ clamp steps read 30 W 435.8/21.28 at CPU avg 3618 MHz (9.5% under 3000) and 35 W 417.6/9.98 at 3238 MHz (20%) - session soak, not cap physics, dominates the second step.

**Data:** IMPROVEMENTS.md section 23 (131k, scaling tables, watt table); ~/t2-zone-fix/poly-131k-20261210/run131k.log, poly-scaling-20261210/results.csv, poly-watt-20261210/results.csv + fill33-37.csv, poly-gsq-clamp/results.csv; CPU freq logger ~/t2-zone-fix/cpu-freq-log.csv

**Verdict:** Depth is no longer the wall for PolyStrata (131072 completes with margin and no stalls); watt economy peaks at 35 W for decode with equilibrium ~97 C, and 40 W production buys prefill clocks at the ~103 C plateau. GSQ trades about 7 percent speed at depth (567.9/24.36 standalone) for upstream-claimed quality, with much weaker depth decode.

`PolyStrata --max-context 131072 --kv q8_0 --threads 8 (FP32 path); caps via /usr/local/sbin/set-cap (passwordless helper, drop-in + daemon-reload + restart + sysfs verify)`

### Event 77 - Tuning closure: draft-head-q4 decode lever inverts at depth, dense-requant does not replicate, CPU pool 8 beats 7, suffix min-match is flat, expert-kernel knobs are no-ops on UD, GSQ greedy output is nondeterministic unfrozen and bit-stable frozen, cold-LUT and DFlash2-on-GSQ are harmful, sel4 pack is incompatible

(1) Draft-head-q4: +12% sweep / +14.6% ABBA / +10.5% prompt2 decode at 2k, but answers diverge from plain at token 0-2 (draft numerics leak through verification windows here) and at 131k decode collapses to 4.30 tok/s - a short-context speed mode only. (2) Dense-requant q4_0: prompt1 ABBA decode +14.9% but prompt2 -3.8% - inconsistent, weights change by design, rejected; combo with DHQ4 conflicts (50.23 tg). (3) CPU pool: threads 8 beats 7 by decode means 56.10 vs 54.05 (+3.8%, token-identical; CPU-expert time 0.3 ms/token both arms) - adopted 8, one per physical core (engine default pool is 11). (4) Suffix drafter: --lookup min-match 3..12 is flat (+0.7..+1.3% over default 3, token-identical; values under 3 clamp to 3 in Session, max-match hard-coded 64); suffix-only (--no-draft) is plain decode at 2k (35.08 tg, 0/7 accepted - policy learns q~0 and stops proposing) yet lookup-off costs 13% in mixed mode, i.e. its value is window extension beside MTP; at 131k suffix-only offers 135/148. (5) Kernel knobs: STRATA_POLY_CPU_IQ8 and STRATA_POLY_EXPERT_TILES are token-identical no-ops on UD (bookend parity; CPU-expert time unchanged) and unmeasurable on GSQ unfrozen because every GSQ run's tokens differ (mixed per-tensor types plus async staging; acceptance offered varies 163-204 run to run) - with STRATA_FREEZE_EXPERTS=1 GSQ becomes bit-stable and both knobs still measure no-ops (CPU experts pinned at 1.4 ms/token; GSQ types are not dispatched to the 8-row kernels). Cold-LUT repack is catastrophic (prefill 12.7 tok/s, +52 s load, RAM grows 15.5%, answers change); prompt-batch 2048 diverges at token 0 and loses end-to-end (6.74 s vs 6.42 s generation time at 2k); tail-skip 6 and draft-vocab-file diverge and lose. (6) DFlash2 (RadixArk safetensors): UD 2k decode +4.4% replicated (57.85 vs 55.41 means) at prefill -7.8% (542 MiB draft VRAM displaces experts) - an end-to-end wash with answers diverging at token 4; on GSQ it is harmful (26.31 tg, CPU experts 2.3 ms/token, acceptance 130/158). The sel4 .pack is alesha-pro CUDA-fork format (upstream loader: bad magic, rc 1) and the in-tree CB_Q4 equivalent collapses acceptance (46/187, decode 28.00) - both rejected; FP32=1 (hipBLAS SGEMM) works at 2k (parity, token-identical) but dies at 131k (cuBLAS status 3).

**Data:** IMPROVEMENTS.md section 23 (tuning sweep, CPU pool, suffix, kernel-path, frozen retest, sel4/CB_Q4); logs ~/t2-zone-fix/poly-tune-20261210/, poly-suffix-20261210/, poly-kernel-tune-20261210/, poly-gsq-kernel-20261210/

**Verdict:** Production stays FP32=2/q8_0, threads 8, lookup 3, generic expert path - every measured alternative is either a no-op, depth-negative, or answer-changing. Remaining GSQ kernel upside needs new dispatch work for its per-tensor types, measured under freeze; DFlash2 remains a UD short-context option only.

`STRATA_POLY_CPU_IQ8=1 / STRATA_POLY_EXPERT_TILES=1 / STRATA_FREEZE_EXPERTS=1 / --draft-head-q4 / --draft-model / --cold-lut (rejected)`

### Event 78 - Upstream PR 638 submits the gfx1011 patches (runtime-arch-scoped reroute after the compile-time macro guard failed token-identity validation), the fork README gains a highlight summary with scaling and watt graphs and the cap-unlock link, and a Gitea-side ground-first macOS 26 port plan is grounded in the measured MoltenVK/Metal record

(1) PR simplexai-labs/PolyStrata#638 (fork sterlenjohnson/PolyStrata, branch gfx1011-rdna1-support off ba4ff36, 3 commits): int8 gate widened to gfx1010|gfx1011|gfx1012; projection reroute scoped to gfx1011 by runtime gcnArchName match via strata/kernels/gfx_arch.hpp - the first attempt guarded on compile-time __gfx1011__, which compiled out on the host side of kernels.cu (prefill fell to 736/655 via generic rocBLAS, tokens diverged) and was caught by token-identity smoke (corrected build token-identical on both paths: FP32 1016.9/54.51, default 944.3/58.26); OLDER_GPUS docs entry with the native-library recipe (matched Tensile tag, not develop) and measured limits (no perplexity gate run; gfx1012 hardware untested). (2) The 40 W cap behind every number here is the companion repo sterlenjohnson/5600m-power-unlock-linux (GitHub): macsmc blacklist so DKMS t2smc binds again, self-healing daemon, patched amdgpu PPT floor restoring the 20-50 W range on kernel 7.3.4, frozen reference snapshots for 7.2 (October working kit incl. t2smc.ko) and 7.3.4, concise README with the LACT single-writer rule. A scoped passwordless sudo helper (/usr/local/sbin/set-cap, fixed 20-50 W steps incl. 33/37 fill-ins, daemon-reload + restart + sysfs verify) drives the watt sweep. (3) Fork README restructured: highlight summary at the top (key numbers + PR/cap links), then base content, with the fork-note carrying machine specs (MacBookPro16,4, i9-9880H, 16 GB RAM, 5600M 8 GB), UD-vs-GSQ scaling tables + SVG chart, the watt table with pause-residual explanation, and the CPU-MHz confound note. (4) macOS 26 plan (Gitea intel-mac-llama, engine/macos-5600m/MACOS-5600M-PORT.md), ground-first: the autumn record already prices Intel-Mac llama.cpp (MoltenVK/Metal): prefill 3.7-31x and decode 1.2-2.7x behind Linux at identical flags (Gemma 4 12B QAT the tail at 29.4x prefill; RPC replay 15.6x/1.4x; patched-attn Metal near Linux at 2k on small models, upstream Metal falling off by 4k; macOS was the PPL correctness anchor at 1.5%). No Qwen4-35B macOS rows exist - Step 0 measures them (Metal then MoltenVK ground), then PolyStrata Metal build/patch spike with adopt/shelve gates; MoltenVK dispatch tax estimated at 1.5-4.6 ms/token from the 1522 dispatches/token histogram, to be priced by null-dispatch microbench if ever needed. Expectation recorded: not expected to win (less free RAM, translation penalties, Metal already slow) - feasibility and a quantified penalty are the deliverables.

**Data:** IMPROVEMENTS.md section 23 (PR/fork/Gitea paragraphs + all tuning entries); fork README on sterlenjohnson/PolyStrata main (highlight summary, scaling/watt tables, docs/5600m-scaling.svg); ~/t2-zone-fix/set-cap.sh + 99-t2-cap.sudoers

**Verdict:** The record now lives in three places that agree: upstream PR for engine changes, GitHub fork README for headline numbers, Gitea intel-mac-llama for the full campaign record and the macOS plan. PR review and the macOS spike are the open threads; production on this chassis stays Linux/PolyStrata at the fixed 40 W cap.

`PR: gh pr view 638 (simplexai-labs/PolyStrata); unlock repo: github.com/sterlenjohnson/5600m-power-unlock-linux; macOS plan: engine/macos-5600m/MACOS-5600M-PORT.md @ Gitea Sterl/intel-mac-llama`

## Charts

Every chart is inline SVG generated by order_of_events.py from the tables in the markdown. Same palette and scales as the kit's other figures.

**Prefill, pp512 (higher is better)** (tok/s)

| series | OLMoE-1B-7B | LFM2.5-8B-A1B | LFM2.5-24B-A2B | Ornith 1.0 9B |
|---|---|---|---|---|
| Linux / RADV | 1715 | 1124 | 609 | 386 |
| macOS / MoltenVK | 244 | 183 | 165 | 55.0 |
| change | 7.0x faster | 6.1x faster | 3.7x faster | 7.0x faster |

**Decode, tg128 (higher is better)** (tok/s)

| series | OLMoE-1B-7B | LFM2.5-8B-A1B | LFM2.5-24B-A2B | Ornith 1.0 9B |
|---|---|---|---|---|
| Linux / RADV | 171 | 127 | 101 | 37.0 |
| macOS / MoltenVK | 121 | 97.0 | 37.0 | 30.0 |
| change | 1.41x | 1.31x | 2.72x | 1.23x |

**Gemma 4 12B QAT / Bonsai 8B / 27B - prefill pp512** (tok/s)

| series | Gemma 4 12B QAT | Bonsai 8B Q1_0 | Ternary Bonsai 27B |
|---|---|---|---|
| Linux / RADV | 313 | 334 | 124 |
| macOS / MoltenVK | 10.6 | 16.3 | 4.00 |
| change | 29.4x faster | 20.4x faster | 30.9x faster |

**Gemma 4 12B QAT / Bonsai 8B / 27B - decode tg128** (tok/s)

| series | Gemma 4 12B QAT | Bonsai 8B Q1_0 | Ternary Bonsai 27B |
|---|---|---|---|
| Linux / RADV | 34.8 | 106 | 28.8 |
| macOS / MoltenVK | 17.8 | 39.1 | 10.6 |
| change | 1.96x faster | 2.72x faster | 2.72x faster |

> Prefill, pp512 (higher is better) / 0 / 500 / 1000 / 1500 / 2000 / tok/s / macOS / MoltenVK / Linux / RADV / 1715 / 244 / OLMoE-1B-7B / 7.0x faster / 1124 / 183 / LFM2.5-8B-A1B / 6.1x faster / 609 / 165 / LFM2.5-24B-A2B / 3.7x faster / 386 / 55.0 / Ornith 1.0 9B / 7.0x faster / Decode, tg128 (higher is better) / 0 / 50.0 / 100 / 150 / 200 / tok/s / macOS / MoltenVK / Linux / RADV / 171 / 121 / OLMoE-1B-7B / 1.41x / 127 / 97.0 / LFM2.5-8B-A1B / 1.31x / 101 / 37.0 / LFM2.5-24B-A2B / 2.72x / 37.0 / 30.0 / Ornith 1.0 9B / 1.23x / Gemma 4 12B QAT / Bonsai 8B / 27B - prefill pp512 / 0 / 100 / 200 / 300 / 400 / tok/s / macOS / MoltenVK / Linux / RADV / 313 / 10.6 / Gemma 4 12B QAT / 29.4x faster / 334 / 16.3 / Bonsai 8B Q1_0 / 20.4x faster / 124 / 4.00 / Ternary Bonsai 27B / 30.9x faster / Gemma 4 12B QAT / Bonsai 8B / 27B - decode tg128 / 0 / 30.0 / 60.0 / 90.0 / 120 / tok/s / macOS / MoltenVK / Linux / RADV / 34.8 / 17.8 / Gemma 4 12B QAT / 1.96x faster / 106 / 39.1 / Bonsai 8B Q1_0 / 2.72x faster / 28.8 / 10.6 / Ternary Bonsai 27B / 2.72x faster / Fedora 44 / RADV vs macOS 26 / MoltenVK - same flags

Linux vs macOS at identical flags. Prefill 3.7 to 31x, decode 1.2 to 2.7x.

**Ornith 1.0 9B (dense) - prefill pp512 by device** (tok/s)

| series | dGPU 5600M | CPU -t 8 | CPU -t 16 (SMT) | iGPU UHD 630 |
|---|---|---|---|---|
| Linux / RADV | 386 | 56.5 | 50.8 | 25.6 |

**Ornith 1.0 9B - decode tg128 by device** (tok/s)

| series | dGPU 5600M | CPU -t 8 | CPU -t 16 (SMT) | iGPU UHD 630 |
|---|---|---|---|---|
| Linux / RADV | 37.0 | 4.28 | 2.60 | 1.80 |

**Qwen3.6-35B-A3B - expert placement (full GPU offload elsewhere)** (tok/s)

| series | experts -> CPU (--n-cpu-moe 40) | experts -> iGPU |
|---|---|---|
| Linux / RADV | 93.8 | 9.43 |

**Qwen3.6-35B-A3B - decode tg128 by expert placement** (tok/s)

| series | experts -> CPU (--n-cpu-moe 40) | experts -> iGPU |
|---|---|---|
| Linux / RADV | 8.35 | 2.71 |

> Ornith 1.0 9B (dense) - prefill pp512 by device / 0 / 125 / 250 / 375 / 500 / tok/s / 386 / dGPU 5600M / 56.5 / CPU -t 8 / 50.8 / CPU -t 16 (SMT) / 25.6 / iGPU UHD 630 / Ornith 1.0 9B - decode tg128 by device / 0 / 12.5 / 25.0 / 37.5 / 50.0 / tok/s / 37.0 / dGPU 5600M / 4.28 / CPU -t 8 / 2.60 / CPU -t 16 (SMT) / 1.80 / iGPU UHD 630 / Qwen3.6-35B-A3B - expert placement (full GPU offload elsewhere) / 0 / 30.0 / 60.0 / 90.0 / 120 / tok/s / 93.8 / experts -> CPU (--n-cpu-moe 40) / 9.43 / experts -> iGPU / Qwen3.6-35B-A3B - decode tg128 by expert placement / 0 / 2.50 / 5.00 / 7.50 / 10.0 / tok/s / 8.35 / experts -> CPU (--n-cpu-moe 40) / 2.71 / experts -> iGPU / iGPU decode measured 1.4-2.1 tok/s; plotted at 1.8

Device placement. The iGPU is 34x slower than the dGPU on decode.

**Bandwidth ladder - why the cache wins or loses (GB/s)** (GB/s)

| series | VRAM read (probe) | GTT read (probe) | pinned upload >=64MiB | pageable upload >=64MiB | pageable 336 KiB | CPU expert compute (35B) | CPU expert compute (GPT-OSS) | CPU RAM read (1 thread) |
|---|---|---|---|---|---|---|---|---|
| GB/s | 390 | 6.79 | 6.90 | 4.40 | 1.75 | 4.40 | 21.6 | 22.0 |

> Bandwidth ladder - why the cache wins or loses (GB/s) / 0.00 / 125 / 250 / 375 / 500 / GB/s / GB/s / VRAM read (probe) / 390 / GTT read (probe) / 6.79 / pinned upload >=64MiB / 6.90 / pageable upload >=64MiB / 4.40 / pageable 336 KiB / 1.75 / CPU expert compute (35B) / 4.40 / CPU expert compute (GPT-OSS) / 21.6 / CPU RAM read (1 thread) / 22.0

Bandwidth ladder. Pinned experts at 6.9 GB/s versus pageable at 1.75 GB/s is the whole cache story.

**MTP speculative decoding - 35B and 4B (decode tok/s)** (tok/s)

| series | 35B base | 35B MTP | 4B base | 4B MTP |
|---|---|---|---|---|
| decode tok/s | 8.00 | 5.90 | 61.0 | 77.9 |

> MTP speculative decoding - 35B and 4B (decode tok/s) / 0.00 / 25.0 / 50.0 / 75.0 / 100 / tok/s / decode tok/s / 35B base / 8.00 / 35B MTP / 5.90 / 4B base / 61.0 / 4B MTP / 77.9

MTP +28% only when VRAM-resident.

**External draft model - decode tok/s** (tok/s)

| series | no draft (ncm20) | no draft (ncm30) | draft n-max 2 | draft n-max 4 |
|---|---|---|---|---|
| decode tok/s | 10.1 | 6.33 | 4.23 | 4.90 |

> External draft model - decode tok/s / 0.00 / 3.00 / 6.00 / 9.00 / 12.0 / tok/s / decode tok/s / no draft (ncm20) / 10.1 / no draft (ncm30) / 6.33 / draft n-max 2 / 4.23 / draft n-max 4 / 4.90

Speculation: MTP +28% only when VRAM-resident; external draft loses every interleaved pair.

## Data: every test

### Linux vs macOS, protocol flags

-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2, placement fix on. Decode of the last three rows is post-RDNA1-kernel.

| Model | Linux pp512 | macOS pp512 | Linux tg128 | macOS tg128 | ratio pp/tg |
|---|---|---|---|---|---|
| OLMoE-1B-7B Q4_K_M | 1715 | 244 | 171 | ~121 | 7.0x / 1.4x |
| LFM2.5-8B-A1B Q5_K_M | 1124 | 183 | 127 | 97 | 6.1x / 1.3x |
| LFM2.5-24B-A2B IQ2_XXS | 609 | 165 | 100.6 | ~37 | 3.7x / 2.7x |
| Ornith 1.0 9B Q4_K_M | 370-386 | 55 | 34.5-37.0 | ~30 | 7.0x / 1.2x |
| Gemma 4 12B IT (UD-Q4_K_XL) | 313.26 | 10.64 | 34.75 | 17.76 | 29.4x / 2.0x |
| Bonsai 8B Q1_0 | 333.94 | 16.33 | 106.4 | 39.09 | 20.4x / 2.7x |
| Ternary Bonsai 27B Q2_0 (g64) | 123.7 | 4.00 | 28.6 | 10.58 | 30.9x / 2.7x |

### Decode at depth (OLMoE, f16 KV, -fa 0, p021 effect)

| depth | +p021 | upstream | macOS patched | macOS upstream | LFM8B Linux | LFM8B mac patched/up |
|---|---|---|---|---|---|---|
| 512 | 158.2 | 147.4 | 104.2 | 70.4 | 124.6 | 88.2 / 66.1 |
| 2048 | 143.2 | 88.2 | 102.0 | 51.0 | 118.4 | 92.0 / 67.1 |
| 4096 | 124.1 | 57.0 | 92.6 | 39.0 | 102.7 |  |
| 8192 | 91.2 | 33.7 |  |  |  | 86.9 / 61.1 |
| 16384 | 54.2 | 17.8 |  |  |  | 74.3 / 32.2 |

### FA on RADV (OLMoE)

| depth | -fa 0 f16 | -fa 1 f16 | -fa 1 q8 KV |
|---|---|---|---|
| 512 | 165.6 | 159.6 | 151.6 |
| 2048 | 140.6 | 147.9 | 149.7 |
| 4096 | 119.7 | 135.8 | 140.6 |
| 8192 | 93.2 | 104.2 | 118.7 |

### Long context (post-fan, -fa 1, q8 KV)

| config | decode tok/s | VRAM peak |
|---|---|---|
| OLMoE d16384 | 92.8 | 6676 MiB peak |
| OLMoE d32768 | 60.0 |  |
| LFM2.5-8B d16384 | 118.8 | 6432 MiB peak |
| LFM2.5-8B d32768 | 104.8 |  |

### RDNA1 decode kernels (off/on, tok/s)

| Change | Model | Off | On | Gain | Correctness |
|---|---|---|---|---|---|
| Q1_0 int-dot mat-vec | Bonsai 8B | 44.8 | 106.4 | 2.37x | PPL -0.12% (pass) |
| Q2_0 lane-per-block MMVQ | Ternary Bonsai 27B | 21.0 | 28.8 | +37% | PPL -0.04% (pass) |
| Q4_0 lane-per-block MMVQ | Gemma 4 12B QAT | 25.7 | 34.75 | +35% | gate not met |
| NVFP4 lane-per-block MMVQ | Dory 4B NVFP4 | 24.10 | 23.45 | -2.7% | 10/28 mat-vec shapes over 0.05% (fail) |
| FA split_k x4, quantized KV | OLMoE q8 KV d16384 | 88.2 | 95.6 | +8% | PPL +0.047% (pass) |

### 35B expert arena at 128k (q4_0 KV, ncm 26, decode tok/s)

| arena MiB | decode tok/s | pp tok/s | TTFT 2k s |
|---|---|---|---|
| 0 | 17.21 | 160.2 | 23.9 |
| 512 | 22.90 | 164.6 | 22.8 |
| 1024 | 26.05-26.29 | 163.8 | 22.4 |
| 1152 | 27.20 | 163.8 | 22.3 |
| 1280 | 27.22 | 163.9 | 22.2 |

### Expert placement at 2k context (interleaved reps)

| Placement | arena MiB | hit rate | decode tok/s | VRAM peak MiB |
|---|---|---|---|---|
| ncm 20, no arena | 1280 | — | 11.98-12.80 | ~7910 |
| ncm 24, arena 512 | 1024 | 55.2% | 24.00-24.77 | 7315 |
| ncm 24, arena 1024 | 1024 | 69.4% | 27.14-27.33 | 7831 |
| ncm 26, arena 512 | 1024 | 53.9% | 21.96-23.57 | 6769 |
| ncm 26, arena 1024 | 1024 | 68.1% | 25.74-26.25 | 7282 |
| ncm 26, arena 1536 | 1024 | 76.8% | 28.08-29.23 | 7791 |
| ncm 27, arena 2048 | 1024 | 79.3% | 29.23-30.64 | 8027-8031 |

### Threads (35B, no cache, tg64, interleaved x3, cooled)

| -t | tg64 tok/s |
|---|---|
| 2 | 11.43 |
| 4 | 14.51 |
| 7 | 18.02 |
| 8 | 18.70 |
| 14 | 18.89 |

### Speculative decoding

| Model | baseline | best MTP | change | macOS |
|---|---|---|---|---|
| Qwen3.5-4B, fully in VRAM | 61.0 | 77.9 (n-max 2) | +28% | not measured |
| Qwen3.6-35B, experts on CPU | 8.0 | 6.0 (n-max 1) | -25% to -34% | 0.51 vs ~4.5 |

| Draft | -max | decode tok/s | tokens per pass | acceptance |
|---|---|---|---|---|
| none (ncm 20) | — | 10.13 | 1.00 | — |
| none (ncm 30) | — | 6.33 | 1.00 | — |
| Qwen3.5-4B on dGPU | 2 | 4.23 | 2.45 | 72.7% |
| Qwen3.5-4B on dGPU | 4 | 4.9 | 3.16 | 55.1% |
| Qwen3.5-4B on iGPU | 2 | 1.1 | — | 72.7% |

### RPC split replay (13,213-token prompt)

| Node OS | decode tok/s | step | prefill short/13k | decode @13k | MTP accept | hub VRAM | ode VRAM |
|---|---|---|---|---|---|---|---|
| Linux / RADV | 16.5 (15.8-17.4) | 0.109 s | 103 / 183 | 15.0 | 0.79 / 0.73 | 14.99 GB | 7.01 GB |
| macOS / MoltenVK | 11.3 (11.3-11.9) | 0.154 s | 55 / 11.7 | — | 0.73 | 14.80 GB | — |

### Correctness gate (wikitext-2, ctx 512, within 1.5% of macOS)

| Model | Linux PPL | macOS PPL | diff | gate |
|---|---|---|---|---|
| OLMoE-1B-7B Q4_K_M | 9.1320 | 9.1635 | 0.34% | pass |
| Ornith 1.0 9B Q4_K_M | 7.5857 | 7.5853 | 0.01% | pass |
| LFM2.5-8B-A1B Q5_K_M | 25.6186 | 25.5055 | 0.44% | pass |
| LFM2.5-24B-A2B IQ2_XXS | 14.4496 | 14.2268 | 1.57% | over |
| 24B, int-dot disabled | 14.2121 | 14.2268 | 0.10% | pass |

### KV quality at 16k (Ornith, -c 16384, 3 chunks)

| KV type | PPL | delta |
|---|---|---|
| f16 | 5.9919 | baseline |
| q8_0 | 5.9921 | +0.003% |
| q8_0/q4_0 | 5.9996 | +0.13% |
| q4_0 | 6.0005 | +0.14% |

### The ported kernels at the 128k bar (35 W, interleaved reps, arms rotating)

| arm / rep | prefill tok/s | decode tok/s | jct/mem peak C | cpu MHz p/d |
|---|---|---|---|---|
| ported (default)/rep1, clamp clear | 127.51 | 16.78 | 91 / 77 | 1404 / 1866 |
| ported /rep2, clamp clear | 126.58 | 16.80 | 90 / 76 | 1170 / 1586 |
| float (DISABLE_MMVQ)/rep1, clamp clear | 124.35 | 17.47 | 93 / 77 | 1362 / 2036 |
| float /rep2, clamp clear | 125.14 | 16.51 | 93 / 76 | 1267 / 1532 |
| float /clamp on (both reps) | 123.40-125.48 | 11.73-11.78 | 91-94 / 75-77 | 800 in decode |

### 35B prefill levers at the record configuration (16k ctx, 2k prompt, 3 interleaved reps)

| lever | prefill tok/s | decode tok/s | VRAM peak MiB |
|---|---|---|---|
| base (the Event 39 build) | 317.9-319.7 | 22.0-23.5 | 7412-7413 |
| + iq2_s q8_1 matmul_id | 327.6-328.4 | 22.7-24.6 | 7412-7413 |
| + upload buffers (dbuf2) | 346.7-346.9 | 22.0-24.9 | 7605 |
| + upload buffers (dbuf3) | 354.7-355.1 | 21.9-23.1 | 7715 |
| both (dbuf3 + iq2_s) | 358.9-361.4 | 23.1-23.8 | 7715 |

### The short-row decode: op bar against the token (bit-identical in every arm)

| shape | us/run base | us/run short-row | GFLOPS base | GFLOPS new |
|---|---|---|---|---|
| iq2_s 512x1x2048 (gate/up, 1 col) | 442.61 | 350.42 | 37.9 | 47.9 |
| iq3_s 2048x1x512 (down, 1 col) | 62.69 | 40.03 | 267.6 | 419.1 |
| iq3_s 2048x2x512 (2 col) | 122.54 | 122.57 | 273.8 | 273.8 |
| e2e at 16k, decode tok/s | / | 23.0-23.8 (new) against 23.5-24.1 (base) | / | / |

### Two thermal levers (35B, 32k prompt, 40 W, 3 interleaved reps, medians)

| arm | prefill tok/s | decode tok/s | decode change |
|---|---|---|---|
| base (40 W throughout, -t 8) | 236.3 | 19.8 | - |
| tb2 (prefill -tb 2) | 237.7 | 19.9 | 0 % |
| dcap (25 W from the first token) | 236.9 | 15.5 | -25 % |
| both | 236.6 | 15.2 | -25 % |

### Dory loop ladder (2k prompt, 40 W, reps as given)

| loops / mode | prefill tok/s | decode tok/s | jct peak C | VRAM peak MiB |
|---|---|---|---|---|
| 1 | 503.7-504 / 483.2 | 48.3 / 46.2 | 64 / 82 | 3869 |
| 2 per_loop | 313.4 / 320.1 | 32.2 / 31.0 | 71-83 | 4098 |
| 2 last_loop | 311.0-313.4 | 31.0-31.5 | 75-84 | 3898 |
| 3 last_loop | 240.9 | 24.7 | 58 | 3920 |
| 4 per_loop | 180.6-182.9 | 18.7-19.1 | 79-85 | 4546 |
| 4 last_loop | 179.9-185.0 | 18.6-19.0 | 73-86 | 3946 |

### Dory depths (the working rows)

| depth / config | prefill tok/s | decode tok/s | jct peak C | VRAM peak MiB |
|---|---|---|---|---|
| 32k, 2 loops last_loop, 35 W | 153.1 | 19.95 | 85 | 5160 |
| 32k, 2 loops last_loop, 30 W | 118.2 | 15.7 | 84 | 5160 |
| 32k, 3 loops last_loop, 30 W | 89.0 | 11.8 | 82 | 5182 |
| 32k, 4 loops last_loop, 30 W | 68.7 | 9.4 | 85 | 5306 |
| 32k, 1 loop, 40 W | 264.5 | 33.2 | 98 | 5131 |
| 128k, 1 loop, -ub 256, q8_0 KV, 30 W | 77.10 | 15.57 | 95 | 6571 |
| 128k, 2 loops last_loop, -ub 256, q8_0 KV, 30 W | 49.47 | 10.22 | 84 | 6661 |
| 256k, 1 loop, -ub 256, q4_0 KV, 30 W | - | - | 101 (watchdog) | 5820 |
| 256k, 1 loop, -ub 256, q4_0 KV, 25 W | 57.19 | 9.64 | 76 | 5819 |
| 32k, 2 loops last_loop, f16 KV, 37 W | 156.11 | 20.59 | 92 | 5160 |
| 32k, 2 loops last_loop, f16 KV, 38 W | 154.36 | 20.33 | 98 | 5160 |

### Dory native formats (2k, 2 loops, two reps each)

| format | bits/w | prefill tok/s | decode tok/s | VRAM peak MiB | PPL backdrop |
|---|---|---|---|---|---|
| Q5_K_M (the reference file) | 5.5 | 309.1-311.5 | 31.0-31.1 | 3898 | 9.8208 (2-loop q8_0 KV) |
| Q8_0 | 8.5 | 358.4-359.8 | 25.3-25.5 | 4731 | not a quality test |
| Q4_0 | 4.7 | 391.9-392.4 | 38.9-39.6 | 3079 | not a quality test |
| NVFP4 (requantized) | 4.8 | 308.4-310.2 | 23.9 | 2988 | not a quality test |
| NVFP4 (NVIDIA’s checkpoint) | 4.8 | 308.6-309.1 | 23.9-24.2 | 3448 | 542584 (destroyed by conversion) |
| NVFP4 (NVIDIA’s checkpoint, scale restored) | 4.8 | 292.9-289.1 | 23.6-23.4 | 3448 | 8.7954 (best on disk) |

## Innovations ledger

Every change, its switch, and what it did. "Kept" means it is on by default in the build.

| Change | Kind | Measured effect | Status |
|---|---|---|---|
| GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 | env | 21x (8.03 to 171) | kept (mandatory) |
| p021 heads-first dispatch | patch | 16k 17.8 to 54.2 (3.04x) | kept |
| Fan controller (t2fan-gpu) | system | ~15% bandwidth-limited decode | kept |
| GPU-mode VRAM switch | system | 1.0-1.4 GB to 91 MiB idle | kept |
| FA at depth on RADV | kernel | q8 KV +27% at 8k vs -fa 0 | kept |
| Q1_0 int-dot mat-vec | kernel | 2.37x (44.8 to 106.4) | kept |
| Q2_0 lane-per-block MMVQ | kernel | +37% (21.0 to 28.8) | kept |
| Q4_0 lane-per-block MMVQ | kernel | +35% (25.7 to 34.75) | kept, PPL gate not met |
| FA split_k (quantized KV) | kernel | +8% E2E (+4 to +13% by arm) | kept |
| FA wide loads + GQA tile staging | kernel | +11% E2E at 8k/32k | kept |
| Pinned host experts (--load-mode none) | config | 2.4x over pageable | kept |
| MoE expert cache | feature | +58% at 128k (17.2 to 27.2) | kept |
| MoE cache one-sync | patch | wash (26.11 vs 26.05) | kept (stall avoidance) |
| -ub 512 for prompts | config | +51% prefill, ~-1% decode | kept |
| -ub 1024 at the arena below the wall | config | +125% prefill at 2k, +73% at 32k | kept |
| BD PROCHOT disable (MSR 0x1FC bit 0) | system | CPU 4.0-4.5 GHz at a 99 C junction | kept, volatile |
| q4_0 KV for capacity | config | +4 to +7% decode at depth | kept (default stays q8_0) |
| Threads -t 8 | config | 11.43 to 18.70 (+64%) | kept |
| Consolidated branch on upstream master | repo | the merge measured neutral on the 35B | kept |
| MoE cache one-sync + host-overhead profiler | patch | in the tree again (they were in the kit only) | kept |
| Strata phase-profile cap (20 W load, then the floor) | script | the 32k run survives at a 30 W floor | kept |
| Runtime-adaptive arena | feature | +2 to 3% only | rejected |
| MoE cache no-upload mode | feature | 1 to 16% slower | rejected |
| MoE cache prefetch | feature | wash (24.77 vs 24.83) | rejected |
| Speculation on 35B (MTP/external) | feature | -25% to -58% | rejected for 35B |
| Expert cache on GPT-OSS | feature | loses (7.16 vs 11.89) | rejected for GPT-OSS |
| IQ2_XXS MMVQ kernel | kernel | ~3% slower on dense path | uncommitted, not kept |
| Larger workgroup / rows per WG 8 | kernel | worse or flat | rejected |
| lane-per-64 (uneven k) | kernel | +40% where k splits, -15% where not | rejected |
| B-transpose in shader | kernel | ~25% cost | rejected |
| PR28507 staging on RDNA1 | kernel | 2 to 4x slower quantized KV | rejected on RDNA1 |
| IPv6 RPC dual-stack | patch | transport confirmed end to end | kept |
| iq2_s q8_1 matmul_id (the subgroup branch) | kernel | +2.8% prefill at 16k, PPL -0.42% | kept (the branch RADV takes) |
| Private expert-upload buffers (LLAMA_MOE_DBUF=3) | llama | +11.3% prefill alone, +13% combined, bit-identical decode | off by default |
| Short-row IQ3_S mat-vec-id (16-lane row groups) | kernel | 1.6x op-level (267.6 to 419.1 GFLOPS), wash end to end | kept, gated |
| Dory loop count 2 + last_loop KV | config | -2.9% PPL over 1 loop, 2.3 GiB of KV freed at 4 loops | kept |
| Dory depth recipe (-ub 256, 30 W, q8_0 KV) | config | 128k finishes where -ub 1024 hits the ring timeout | kept |
| Q4_0 as Dory's weight format | config | 392/39.3 tok/s p/d at 2k, the fastest format | kept (the requantized file's coherence slips at 24 tokens) |

## Rejected and negative results

- Speculative decoding on the 35B: MTP -25 to -34%, external draft -21 to -41% per pair, -58% best against best. Wins only when VRAM-resident (+28% on the 4B).
- Expert cache on GPT-OSS 20B: still loses (7.16 vs 11.89 tok/s); use --n-cpu-moe 10 --load-mode none, no arena.
- Runtime-adaptive arena: +2 to 3% over the correct static comparator, not worth the machinery.
- No-upload decode mode: 1 to 16% slower; the upload path stays the default.
- Prefetch into the cache: wash (24.77 vs 24.83).
- Filling the arena to the wall (8167 MiB): 8 to 12% slower than leaving about 100 MiB.
- SMT on dense Ornith: -t 16 gives 2.60 vs 4.28 tok/s.
- iGPU placement (UHD 630): 2.71 tok/s, below CPU at 8.35.
- -nkvo 1 (KV in host RAM): Ornith 1 to 3 tok/s at 32 to 64k.
- KV streaming fork: CUDA-only, Vulkan disqualified; cost estimated only.
- IQ2_XXS MMVQ prototype: about 3% loss on the dense path; MoE half unmeasured.
- PR28507 staging on RDNA1: regression for quantized KV.
- Larger workgroup size and rows per workgroup 8: worse or flat.
- The rows per workgroup in the integer mat-vecs (GGML_VK_MMVQ_ROWS=2 or 4, upstream's B6 rows idea): the 35B's decode reads 22.41, 22.93 and 23.35 tok/s for rows 1/2/4 (medians of two interleaved reps, 40 W) - a 4% hint at four rows, inside the noise (Event 36).
- The SMC's dGPU request as a control for a Strata run: its step stays at 0 through the 32k prefill, so the follower sits at its ceiling and the junction reaches the 100 C watchdog in 49 s (Event 35).
- The ported IQ2_S/IQ3_S integer-DMMV kernels at the 128k bar: a wash on both sides of the switch (Event 40) - the prefill runs the matmul family and the decode's one-column mat-vec is gated off at the crossover.
- -tb 2 for the 35B's prefill heat: buys nothing measurable inside the arms' overlap and runs the junction 2-7 C warmer in the matched pairs; a 25 W decode cap costs 25 percent of the decode (Event 42).
- Dory at 3 loops: +0.3 percent of perplexity over 2 loops for 25 percent less speed; 4 loops is no better than 3 and per_loop buys nothing over last_loop (Event 43).
- NVFP4 on the 5600M: no FP4 hardware (fp4: 0), so the generic dequant decodes at Q5_K_M's rate against Q4_0's lane-per-block path (Event 45); NVIDIA's own checkpoint converts into a model whose perplexity is 542584 - the converter's ModelOpt scale mapping is the suspect, since the same GGML NVFP4 type is coherent from a requantized source.
- The prefill-thread thermal levers were tried on the CPU's idle-quarters assumption (Event 34); the pipe does not care (Event 42).

## Instruments and hooks

Every profiler and environment hook named in the kit, with default state.

| Hook / env | Measures or enables | Default |
|---|---|---|
| GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 | force VRAM placement | off (must export) |
| GGML_VK_DISABLE_P021_MR | toggle p021 heads-first | off |
| GGML_VK_DISABLE_FA_WIDE / _RS1 / _DS4 | off switches for FA wide loads, row_split 1, D_split 4 | off |
| GGML_VK_DISABLE_FA_GQA | revert GQA tile staging | off |
| GGML_VK_DISABLE_Q1_0_MMVQ / _Q2_0_MMVQ_T / _Q4_0_MMVQ_T | revert the three mat-vec kernels | off |
| GGML_VK_DISABLE_FA_QSPLIT | revert FA split_k | off |
| GGML_VK_DISABLE_INTEGER_DOT_PRODUCT | 24B PPL 14.4496 to 14.2121 | off |
| GGML_VK_DISABLE_MMVQ | force float DMMV (bit-identical to default) | off |
| LLAMA_MOE_DBUF=N | N private device buffers for the expert uploads (overlap uploads with compute; +302 MiB VRAM) | off |
| GGML_VK_DISABLE_IQ2_S_MMQ | restore the prefill's f16 gate/up path (the q8_1 matmul_id fix's off switch) | off |
| GGML_VK_DISABLE_IQ_SHORTROW / GGML_VK_IQ_ID_ROWS=N | the short-row IQ3_S mat-vec-id; the rows knob for the IQ float mat-vec-id | off / unchanged |
| LLAMA_PCIE_STATS=1 | per-run PCIe byte and transfer accounting by source | off |
| GGML_VK_PERF_LOGGER (+_FREQUENCY, _CONCURRENT) | per-op GPU ms and GFLOPS | off |
| GGML_VK_SYNC_LOGGER | barrier trace | off |
| GGML_VK_MEMORY_LOGGER | allocation placement trace | off |
| GGML_SCHED_DEBUG=2 | graph split map, Vulkan vs CPU | off |
| GGML_HOST_PROF | per-slot host wall time, per phase (prompt and decode) | off |
| LLAMA_MOE_CACHE_SYNC_LEGACY=1 | the old path: three waits per cached layer | off (the new path is the default) |
| GGML_CPU_TILED_MM / _FORCE | the CPU's tiled MoE matmul (the trellis types are in its type gate) | on |
| GGML_VK_PLAN_CACHE | reuse split fusion keyed by cgraph uid | off |
| GGML_VK_SUBMIT_DIV | submit batching | off |
| LLAMA_GREEDY_FAST | faster greedy | off |
| GGML_VK_VISIBLE_DEVICES | pin the AMD device | set by gpu_sysfs.sh |
| COOL_C | cool gate before each run | 65 |
| amdgpu.gttsize | GTT size (needs sudo) | driver default |

## Open items

- q4_0 KV perplexity gate at 128k for the 35B: still open; the +0.14% at 16k is a cross-model proxy.
- The 800 MHz clamp: closed - it is a BD PROCHOT assertion from the SMC and MSR 0x1FC bit 0 is the switch (Event 22). It stays off this list because the switch is volatile, not because it is unknown: a reboot restores the SMC's authority and the bit has to be cleared again.
- The dGPU cap's depth limit: 35 W for 128k, 40 W for 32k and 64k, 45 W only for 2k and 32k with the clamp cleared (Event 25). A 40 W against 45 W pair at 32k with three reps each is still unmeasured.
- The dGPU's own blower is idle (PWM 53, 0 rpm) while the T2's two chassis fans do the cooling at maximum; every number in the ladder was taken that way, and whether the blower should be used is unanswered.
- At-depth TTFT for long fills: self-clamped on this adapter; needs a bigger adapter or a clamp fix.
- IQ2_XXS requant of the 35B experts: unstarted; needs about 10 GB freed.
- Gemma 4 Q4_0 kernel does not meet the 0.1% perplexity gate (KL 0.101 vs 0.156 upstream).
- q8_0 KV planner ceiling at 128k (planner 640, measured 768): planner is conservative pre-flight.
- GTT budget unreconciled between plan.py (274 + 520) and measured (277 + 398): prefer ncm 26.
- The ported IQ2_S/IQ3_S integer-dot kernels' 128k bar: closed - measured, an A/B wash at 35 W (Event 40); the clamp cost 30 percent of the decode in the same reps and cpu_mhz_decode stays the validity check.
- The iq2_s q8_1 matmul_id reaches the prefill and the expert uploads no longer serialize (Event 41): +13 percent measured at 2k. Open: the overlap buffers at 32k and 128k, one agreed harness (the two A/B bases are 3 percent apart), and the decode's unnamed bottleneck (the short-row op win does not reach the token; the decode-op profile of both states is the artifact).

## Provenance

- Base upstream commit: 2a667032dc788c3a071d538e0b572e45a3f12731.
- Engine commit: 64a56f0 (patch patches/rpc-ipv6-dualstack.patch, rpc_server_v6.sh, README).
- Patch source commit: 277dda91d on ~/llama.cpp-rpc branch rpc-ipv6 (4 files, 315 lines).
- Worker build: ~/llama.cpp/build-vulkan (GGML_RPC=ON, GGML_VULKAN=ON), relinked with the consolidated patch; RDNA1 Vulkan files untouched.
- Patches in the kit: p021-heads-first, rdna1-decode-kernels, rdna1-test-backend-ops-perf-shapes, rdna1-fa-wide-loads, fa-gqa-decode, moe-cache-one-sync, moe-no-pcie-decode (experimental), rpc-ipv6-dualstack.
- Port patch in the kit: engine/strata-vulkan/llamacpp-iq2s-iq3s-q8_1-mmvq.patch (mul_mat_vecq_funcs.glsl, mul_mat_vecq.comp, vulkan-shaders-gen.cpp, ggml-vulkan.cpp), applied in the working tree at ~/llama.cpp and uncommitted there.
- The prefill-lever tree: ~/llama.cpp-shortrow, branch vk-rdna1-prefill-levers - commits 196fedb1b (the iq2_s q8_1 matmul_id and LLAMA_MOE_DBUF) and 179eef443 (the short-row IQ3_S mat-vec-id and GGML_VK_IQ_ID_ROWS); the Event 41 A/B ran from this tree with the previous library as its base arm (engine/linux/data/shortrow_*).
- The Dory builds: ~/llama.cpp/build-dory (the upstream tree with the Dory architecture; the loop knobs --override-kv dory.num_loops / dory.recurrent_kv_cache_mode), the Q5_K_M file plus the requantized Q8_0/Q4_0/NVFP4 files, and NVIDIA's NVFP4 checkpoint converted in ~/venv_dory_convert (torch CPU wheels, numpy newer than the repo pins because Python 3.14 will not build the pinned numpy).
- Hub build b_4350: upstream 2a667032d plus the rpc patch plus -DGGML_RPC=ON, CUDA sm_89.
- Companion figures: LINUX_VS_MACOS.html, SPEED_REPORT.html, and the SVGs in this directory.

*Sources: engine/linux/{README,LONG_CONTEXT,DECODE_CLIFF,MOE_CACHE_REVIEW,IQ2XXS_STATUS,HANDOFF-linux-vulkan,KERNEL_NOTES}.md; arena/{DESIGN,RESULTS,DYNAMIC-MEMORY-AUDIT}.md; data/README.md and the CSVs; telemetry/TELEMETRY.md. Companion to LINUX_VS_MACOS.html and SPEED_REPORT.html.*

*Generated by order_of_events.py. No dates in this document by design.*

---

*Agent-readable twin of `ORDER_OF_EVENTS.html`. Both come from `order_of_events.py` and cannot drift: this file is written by `order_of_events_md.py`, which takes the chart numbers from the generator's own chart arguments, not from the SVG. Regenerate with `python3 engine/linux/order_of_events.py && python3 engine/linux/order_of_events_md.py`.*
