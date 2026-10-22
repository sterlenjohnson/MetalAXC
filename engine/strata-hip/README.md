# strata-hip

Strata's engine (UnbiasedStrata) built with its HIP backend for this laptop's Radeon Pro 5600M and run on
`Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf`.

- [`RESULTS.txt`](RESULTS.txt) - build recipe, VRAM plan, decode / prefill / MTP numbers, open items.
- [`patches/`](patches/) - the two source patches the port needs (Q2_K/Q3_K native expert kernels and the
  RDNA1 `__align__(16)` fix; the MTP packer's type lists).

Headline: **28-36 tok/s decode** (four clean 128-token runs: 33.8, 36.3, 28.5) and **110-135 tok/s
prefill** with `STRATA_PREFILL_MMQ=ON` (best 174), measured with the daemon's 45-50 W cap.  Those
numbers and the llama.cpp figures quoted beside them were taken under different caps and are not a
comparison; the like-for-like run - both engines, same GPU, same caps, same 2001-token prompt, same
cooling rule - is in [`RESULTS.txt`](RESULTS.txt) "A/B against llama.cpp Vulkan, same caps".  It is
a **draw, decided by heat and by MoE placement rather than by the backend**: at the same 50 W cap
llama.cpp's best configuration does 248.8 tok/s prefill / 24.2 decode at a 78 C junction, Strata
does 226.7 / 29.9 at 89 C.  Strata wins decode, llama.cpp wins prefill and runs cooler, and the
difference is how hard each engine drives the card into the power cap.  At depth it degrades
smoothly, not by a cliff: prefill 120 -> 66 tok/s from 1k to 32k (depth^2 attention), decode 19 -> 13
tok/s (CPU expert pool as the prompt's routing spreads past the 5.3 GiB cache).  The MTP drafter
loads and accepts 70% of its drafts but is a net loss on this card: a 4-row verify window costs
3.8x a 1-row window.
