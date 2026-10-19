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
the ceiling here, not a preference. The choice that remains on this hardware is IQ3 or
smaller (IQ2_M / IQ2_XXS at ~11.0 GiB).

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

Measured: llama-bench, -p 128 -n 32, -ctk q8_0 -ctv q8_0, one repeat
-------------------------------------------------------------------
  -ncmoe 21   (fits)                pp128   8.25 tok/s   tg32   3.74 tok/s
  -ncmoe 18   (fits, best measured) pp128  10.08 tok/s   tg32   3.87 tok/s
  -ncmoe 12                         does not fit: the device allocation fails
  --cpu-moe                          not a llama-bench flag (llama-cli and llama-server only)

  Memory: 8.0 GB of zram swap consumed of 8.19 GB; 190 MB free of 15866 MB at the peak.

Reading the result
------------------
  * The Q3 does run on the 5600M, but 3.9 tok/s decode and 10 tok/s prefill put it in the
    batch/text-at-rest class, not the interactive class.
  * Prefill is the slower of the two per token, which is the signature of expert thrash: a
    128-token batch routes over many more experts than 32 generated tokens do, so the batch
    pays far more host traffic per token.
  * 18 of 41 layers of experts is the most this card takes at -ngl 99 with q8_0 KV. The
    remaining 23 layers' expert bytes (~10.8 GiB of experts in total, ~270 MiB per layer)
    are touched every token out of system RAM, on a machine whose RAM is already a third
    occupied by the desktop (Firefox alone was 1.5 GB) and which fell back to zram swap.
  * Moving three more layers into VRAM (21 -> 18) bought 22% of prefill and 3% of decode:
    the decode path is not VRAM-residency-limited any more, it is CPU/IQ3-dequant-limited.
  * This is the measured cost of this repo's own design rule (MODEL_RESEARCH_5600M.md):
    weights + KV + buffers inside ~8 GiB, and a weight byte that leaves VRAM costs the
    equivalent of ~25 bytes read from VRAM. A 13.10 GiB MoE cannot satisfy that rule here.
  * For contrast, the same quant on the 4060 Ti with the Strata engine decodes at 137.54
    tok/s, because 10141 of 10240 expert slots (99%) stay resident in 16 GB of VRAM. The
    quant is not the problem; the card is.

Consequence for the 5600M translation plan
------------------------------------------
Unattended batch translation with the 35B Q3 at ~3.9 tok/s is workable but slow; interactive
use is not. The same machine measured 94.59 prompt / 23.28 generation tok/s on Ornith 1.0 9B
Q4_K_M fully resident in VRAM (engine/RESULTS.md), which is the shape of workload this
hardware is good at: a model whose weights fit in 8 GB. In order of expected value:

  1. 35B Q3 for offline batch only, at ~3.9 tok/s, accepting zram swap pressure.
  2. Step down to IQ2_M or IQ2_XXS (11.0 GiB) and re-measure: the expert set drops to
     ~9.1 GiB, so more layers stay in VRAM and the CPU path handles fewer experts.
  3. A model that fits the 8 GB card outright, which is where this box's own tuning work
     says the throughput is.
  4. The Strata method itself (expert cache ranked by routing frequency, the profile the hub
     engine uses) is what makes the same quant fast on the 4060 Ti. There is no Strata engine
     for this box: the Vulkan port in engine/strata-vulkan carries two decode kernels (Q4_K,
     Q5_K) and no IQ pair yet, so IQ3_XXS is not yet reachable by that path.
