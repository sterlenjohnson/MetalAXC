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

Expert arena at 128k, q4_0 KV, ncm 26. +58% from 0 to 1280 MiB.

**Hit rate vs arena size - n27, 8k context** (%)

| series | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|
| hit % | 53.5 | 67.9 | 76.6 | 79.3 |

Hit rate rises with arena size.

**Decode vs arena size - n27, 8k context (tok/s)** (tok/s)

| series | 512 | 1024 | 1536 | 2048 |
|---|---|---|---|---|
| decode tok/s | 21.8 | 25.0 | 29.6 | 29.3 |

Decode rises with hit rate, then flattens past about 1.5 GiB.

**VRAM wall - filling the last ~100 MiB costs 8-12% decode** (tok/s)

| series | peak <= 8104 MiB | peak = 8167 MiB (wall) |
|---|---|---|
| decode tok/s | 26.4 | 23.9 |
| change | peak <= 8104 MiB | peak = 8167 MiB |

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

Prefill doubles with -ub; decode stays flat 26.0 to 27.1.

**Decode vs -ub at fixed arena 1280, 16k (tok/s)** (tok/s)

| series | ub 256 | ub 512 | ub 1024 |
|---|---|---|---|
| decode tok/s | 26.4 | 26.9 | 26.2 |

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

RPC split replay, 13,213-token prompt. Prefill is 15.6x.

**RPC replay decode (tok/s)** (tok/s)

| series | prefill | decode |
|---|---|---|
| Linux / RADV | 183 | 15.0 |
| macOS / MoltenVK | 11.7 | 11.3 |
| change | 1.4x |  |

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

### Event 21 - Open items

q4_0 KV perplexity gate at 128k is still open (the +0.14% at 16k is a cross-model proxy). The clamp root cause needs root access. At-depth TTFT for long fills is self-clamped on this adapter. q4_0 KV at 128k for the 35B is unmeasured for quality. IQ2_XXS requant is unstarted.

**Verdict:** Pending.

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

Device placement. The iGPU is 34x slower than the dGPU on decode.

**Bandwidth ladder - why the cache wins or loses (GB/s)** (GB/s)

| series | VRAM read (probe) | GTT read (probe) | pinned upload >=64MiB | pageable upload >=64MiB | pageable 336 KiB | CPU expert compute (35B) | CPU expert compute (GPT-OSS) | CPU RAM read (1 thread) |
|---|---|---|---|---|---|---|---|---|
| GB/s | 390 | 6.79 | 6.90 | 4.40 | 1.75 | 4.40 | 21.6 | 22.0 |

Bandwidth ladder. Pinned experts at 6.9 GB/s versus pageable at 1.75 GB/s is the whole cache story.

**MTP speculative decoding - 35B and 4B (decode tok/s)** (tok/s)

| series | 35B base | 35B MTP | 4B base | 4B MTP |
|---|---|---|---|---|
| decode tok/s | 8.00 | 5.90 | 61.0 | 77.9 |

MTP +28% only when VRAM-resident.

**External draft model - decode tok/s** (tok/s)

| series | no draft (ncm20) | no draft (ncm30) | draft n-max 2 | draft n-max 4 |
|---|---|---|---|---|
| decode tok/s | 10.1 | 6.33 | 4.23 | 4.90 |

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
| q4_0 KV for capacity | config | +4 to +7% decode at depth | kept (default stays q8_0) |
| Threads -t 8 | config | 11.43 to 18.70 (+64%) | kept |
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
| GGML_VK_PERF_LOGGER (+_FREQUENCY, _CONCURRENT) | per-op GPU ms and GFLOPS | off |
| GGML_VK_SYNC_LOGGER | barrier trace | off |
| GGML_VK_MEMORY_LOGGER | allocation placement trace | off |
| GGML_SCHED_DEBUG=2 | graph split map, Vulkan vs CPU | off |
| GGML_HOST_PROF | per-slot host wall time | off |
| GGML_VK_PLAN_CACHE | reuse split fusion keyed by cgraph uid | off |
| GGML_VK_SUBMIT_DIV | submit batching | off |
| LLAMA_GREEDY_FAST | faster greedy | off |
| GGML_VK_VISIBLE_DEVICES | pin the AMD device | set by gpu_sysfs.sh |
| COOL_C | cool gate before each run | 65 |
| amdgpu.gttsize | GTT size (needs sudo) | driver default |

## Open items

- q4_0 KV perplexity gate at 128k for the 35B: still open; the +0.14% at 16k is a cross-model proxy.
- Root cause of the 800 MHz clamp: needs root, turbostat, rdmsr; adapter of 96 W or more untested.
- At-depth TTFT for long fills: self-clamped on this adapter; needs a bigger adapter or a clamp fix.
- IQ2_XXS requant of the 35B experts: unstarted; needs about 10 GB freed.
- Gemma 4 Q4_0 kernel does not meet the 0.1% perplexity gate (KL 0.101 vs 0.156 upstream).
- q8_0 KV planner ceiling at 128k (planner 640, measured 768): planner is conservative pre-flight.
- GTT budget unreconciled between plan.py (274 + 520) and measured (277 + 398): prefer ncm 26.
- The ported IQ2_S/IQ3_S integer-dot kernels are enabled from a crossover measured at 4096x14336 shapes only, and the 128k bar has not been re-measured with them present.
- Prefill never reaches the ported kernels: at large n the experts go to the matmul family, where iq3_s already has matmul_id_iq3_s_q8_1 and iq2_s has no Q8_1 kernel at all (y falls back to f16); an iq2_s Q8_1 matmul on the fork tc_mmq_int_k machinery is the next prefill-side lever.

## Provenance

- Base upstream commit: 2a667032dc788c3a071d538e0b572e45a3f12731.
- Engine commit: 64a56f0 (patch patches/rpc-ipv6-dualstack.patch, rpc_server_v6.sh, README).
- Patch source commit: 277dda91d on ~/llama.cpp-rpc branch rpc-ipv6 (4 files, 315 lines).
- Worker build: ~/llama.cpp/build-vulkan (GGML_RPC=ON, GGML_VULKAN=ON), relinked with the consolidated patch; RDNA1 Vulkan files untouched.
- Patches in the kit: p021-heads-first, rdna1-decode-kernels, rdna1-test-backend-ops-perf-shapes, rdna1-fa-wide-loads, fa-gqa-decode, moe-cache-one-sync, moe-no-pcie-decode (experimental), rpc-ipv6-dualstack.
- Port patch in the kit: engine/strata-vulkan/llamacpp-iq2s-iq3s-q8_1-mmvq.patch (mul_mat_vecq_funcs.glsl, mul_mat_vecq.comp, vulkan-shaders-gen.cpp, ggml-vulkan.cpp), applied in the working tree at ~/llama.cpp and uncommitted there.
- Hub build b_4350: upstream 2a667032d plus the rpc patch plus -DGGML_RPC=ON, CUDA sm_89.
- Companion figures: LINUX_VS_MACOS.html, SPEED_REPORT.html, and the SVGs in this directory.

*Sources: engine/linux/{README,LONG_CONTEXT,DECODE_CLIFF,MOE_CACHE_REVIEW,IQ2XXS_STATUS,HANDOFF-linux-vulkan,KERNEL_NOTES}.md; arena/{DESIGN,RESULTS,DYNAMIC-MEMORY-AUDIT}.md; data/README.md and the CSVs; telemetry/TELEMETRY.md. Companion to LINUX_VS_MACOS.html and SPEED_REPORT.html.*

*Generated by order_of_events.py. No dates in this document by design.*

---

*Agent-readable twin of `ORDER_OF_EVENTS.html`. Both come from `order_of_events.py` and cannot drift: this file is written by `order_of_events_md.py`, which takes the chart numbers from the generator's own chart arguments, not from the SVG. Regenerate with `python3 engine/linux/order_of_events.py && python3 engine/linux/order_of_events_md.py`.*
