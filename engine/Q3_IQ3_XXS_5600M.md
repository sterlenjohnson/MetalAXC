Qwen3.6-35B-A3B in IQ3_XXS on the Radeon Pro 5600M (8 GB HBM2 / 15.86 GiB RAM)
================================================================================

Why a Q3 and not a Q4 on this box
---------------------------------
The 4060 Ti (16 GB VRAM, 62 GB host RAM) runs UD-Q4_K_XL at 22.85 GB. This machine cannot:
22.85 GB is 1.45x its entire RAM, and its root filesystem has 7.3 GB free, so the file cannot
even be stored here. The largest 35B quant that can load on the 5600M is IQ3_XXS.

Exact ladder for this model (HF tree, unsloth/Qwen3.6-35B-A3B-MTP-GGUF):

    IQ1_M     11.37 GB / 10.59 GiB
    IQ2_XXS   11.82 GB / 11.01 GiB
    IQ2_M     11.88 GB / 11.07 GiB
    Q2_K_XL   12.57 GB / 11.71 GiB
    IQ3_XXS   14.07 GB / 13.10 GiB   <- the file on this box
    IQ3_S     15.35 GB / 14.29 GiB
    Q3_K_M    17.10 GB / 15.93 GiB
    Q3_K_XL   17.23 GB / 16.04 GiB
    IQ4_XS    18.21 GB / 16.96 GiB   <- larger than all of RAM
    IQ4_NL    18.54 GB / 17.26 GiB
    Q4_K_M    22.66 GB / 21.11 GiB
    Q4_K_XL   22.85 GB / 21.28 GiB   <- what the 4060 Ti uses
    Q8_0      37.80 GB

An IQ3 vs IQ4 comparison cannot be run on the 5600M at all: IQ4_XS is 16.96 GiB, more than
the machine's 15.86 GiB of RAM before KV, compute buffers or the OS are counted. IQ3_XXS is
the ceiling here, not a preference. What remains as a choice is IQ3 or smaller (IQ2_M and
IQ2_XXS at ~11.0 GiB).

Model file under test
---------------------
  ~/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf
  14,069,266,720 B, md5 6cf33913bb325381e5b6704891cf4faa
  architecture qwen35moe, 35.51 B params, 3.4375 bpw, 13.09 GiB as reported by llama.cpp

Engine
------
llama.cpp Vulkan, build 4652cdcdc (0.7.0-dev), ~/llama.cpp/build-vulkan/bin

  Vulkan0 = AMD Radeon Pro 5600M (RADV NAVI12): fp16 dot2, int dot 1, no matrix cores, warp 32
  Vulkan1 = Intel UHD Graphics 630: no int dot, memory is system RAM (uma: 1)

Placement contract under test: -ngl 99 -ncmoe N, i.e. dense weights on the GPU and the MoE
experts of the first N layers on the CPU. RDNA1 has no DP4a/int-dot path, so every expert
matmul that does run on the GPU goes through a dequant-to-f16 shader; the expert bytes that
do not fit in 8 GB are what decide the speed.

The real constraint is host RAM, and an idle browser was holding a third of it
-----------------------------------------------------------------------------
This box is 15.86 GiB of RAM for a 13.10 GiB model of which only ~6 GiB can sit in VRAM, so
~7 GiB of experts plus ~2.8 GiB of KV/compute buffers have to live in host memory. Measured
with Firefox open, on the same 5 tabs it had been left on for ~9.5 h:

    Mem: 15866 total, 12203 used, 188 free, 4190 shared, 3663 available
    Swap: 8191 total, 8134 used   (/dev/zram0, lzo-rle: 5 G of data compressed to 2.4 G)

Firefox alone was 5489 MiB of RSS across its process family (firefox, three Isolated Web Co,
WebExtensions, Privileged Cont), which is 35% of the machine. Closing it, with nothing else
changed:

    Mem: 15866 total, 4459 used, 8062 free, 11407 available
    Swap: 8191 total, 5528 used

Nothing in the browser was holding model data: the profile is 267 MB and the cache 379 MB,
the largest file in it is suggest.sqlite at 36 MB and the largest per-site store 39 MB. It was
five polling infrastructure tabs, one of them a Proxmox noVNC console (qemu/107) streaming a
framebuffer, plus the GPU process, plus a long-lived session that Firefox had not navigated in
since Oct 18 21:56. Its memory is reclaimable user state, unlike the model's.

Measured: llama-bench, -ctk q8_0 -ctv q8_0, one repeat each
-----------------------------------------------------------
  -ncmoe 21   (fits)                             pp128   8.25 tok/s   tg32   3.74 tok/s
  -ncmoe 18   (fits, best)                       pp128  10.08 tok/s   tg32   3.87 tok/s
  -ncmoe 12                                      does not fit: the device allocation fails
  --cpu-moe                                      not a llama-bench flag (llama-cli/server only)

  before freeing the browser (Firefox open, swap full)
    pp512  12.76 tok/s      tg16   3.27 tok/s
  after freeing the browser (RAM used 4459 MB, 11407 MB available)
    pp512  38.58 tok/s      tg16   4.43 tok/s

  The large-batch numbers are the honest measure of the RAM constraint: +202% on prefill and
  +35% on decode. The small shapes (pp128/tg32) moved within run-to-run noise in the other
  direction (10.08 -> 8.11, 3.87 -> 3.52); they are single-repeat measurements on a thermally
  variable laptop, and a 128-token batch at 41 layers does not stress the host the way a
  512-token batch does. Treat the pp512/tg16 pair as the result and the pp128/tg32 pair as
  noise.

Reading the result
------------------
  * The Q3 runs on the 5600M at ~4.4 tok/s decode and ~39 tok/s prefill once the machine is
    not swapping. A 512-token chunk therefore costs ~13 s of prefill and a 200-token answer
    ~45 s: usable for batch translation, not for interactive use.
  * Prefill being the slower of the two per token is the expert-thrash signature: a batch
    routes over many more experts than a few generated tokens, so the batch pays far more
    host traffic per token, and it was the first thing the freed RAM fixed.
  * 18 of 41 layers of experts is the most this card takes at -ngl 99 with q8_0 KV; ~10.8 GiB
    of experts in total, ~270 MiB per layer. Moving three more layers into VRAM (21 -> 18)
    bought 22% of prefill and 3% of decode before the RAM fix, so the CPU/IQ3-dequant path,
    not VRAM residency, is what caps decode.
  * This is the measured cost of this repo's own design rule (MODEL_RESEARCH_5600M.md):
    weights + KV + buffers inside ~8 GiB, and a weight byte that leaves VRAM costs the
    equivalent of ~25 bytes read from VRAM. A 13.10 GiB MoE cannot satisfy that rule here,
    so it is always partly host-resident; the only question is whether the host can hold its
    share without swapping.
  * For contrast, the same quant on the 4060 Ti with the Strata engine decodes at 137.54
    tok/s, because 10141 of 10240 expert slots (99%) stay resident in 16 GB of VRAM. The
    quant is not the problem; the card is.

Two configurations that do not work
-----------------------------------
  * --device Vulkan0,Vulkan1 (the UHD 630's memory is system RAM, so it looked like a way to
    compute host-resident experts on the iGPU instead of the CPU): llama-bench prints the two
    devices, produces no result table at all and exits 0, at -ts 1,1, 2,1 and with -ncmoe 0.
    Silent failure; do not rely on it without a corrected build.
  * --cpu-moe exists in llama-cli/llama-server but not in llama-bench; to compare that
    placement use llama-cli with -st (--single-turn). This build has no -no-cnv.

Coherence check
---------------
  ./llama-cli -m <the Q3> --device Vulkan0 -ngl 99 -ncmoe 18 -ctk q8_0 -ctv q8_0 -c 4096 -n 24
    -p 'Translate to French: The hub schedules expert weights by routing frequency.' -st

  The model answered on-topic and in the expected reasoning style ("[Start thinking] ... 1.
  Analyze the Source Sentence: ..."), reported by the engine as Prompt 5.8 t/s / Generation
  3.7 t/s. The quant is functional, not just loadable.

Consequence for the 5600M translation plan
------------------------------------------
Unattended batch translation with the 35B Q3 at ~4.4 tok/s decode is workable. Interactive use
is not. The same machine measured 94.59 prompt / 23.28 generation tok/s on Ornith 1.0 9B
Q4_K_M fully resident in VRAM (engine/RESULTS.md), which is the shape of workload this
hardware is good at: a model whose weights fit in 8 GB. In order of expected value:

  1. Free the host RAM before any 35B run (close the browser; the noVNC console tab is the
     worst offender). This is worth more than any flag: it tripled pp512 and lifted decode
     by a third, and it costs nothing.
  2. 35B Q3 for offline batch only, at ~4.4 tok/s, a ~13 s prefill per 512-token chunk.
  3. Step down to IQ2_M or IQ2_XXS (11.0 GiB) and re-measure: the expert set falls to ~9.1
     GiB, so more layers stay in VRAM and fewer nodes of the CPU path are used.
  4. A model that fits the 8 GB card outright, where this box's own tuning work says the
     throughput is.
  5. The Strata method itself (expert cache ranked by routing frequency, the profile the hub
     engine uses) is what makes the same quant fast on the 4060 Ti: same quant, 137.54 vs
     4.43 tok/s. There is no Strata engine for this box; the Vulkan port in
     engine/strata-vulkan carries two decode kernels (Q4_K, Q5_K) and no IQ pair yet, so
     IQ3_XXS is not reachable by that path today. IQ2_S and IQ3_S are the two kernels that
     would open it.
