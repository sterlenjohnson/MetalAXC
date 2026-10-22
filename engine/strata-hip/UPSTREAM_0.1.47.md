# UnbiasedStrata: 0.1.39 (local) vs 0.1.47 (upstream)

What the local tree has, what upstream has, and what a re-pin costs. Measured 2026-10-21 against
upstream `Niko1221/Strata` at engine **0.1.47** (0.2.2), commit `011c9e60`; the local tree is the
UnbiasedStrata fork pinned to upstream engine **0.1.39**, commit `6f32ec07`.

## The short answer

**Yes, the local tree needs updating, and the piece that matters most is the elastic (adaptive) K/V
cache** — upstream has it, the local tree does not, it is exactly what this card needs (8 GB of
VRAM, a K/V that does not fit at 128k next to the expert cache), and **this card supports it**
(`hipDeviceAttributeVirtualMemoryManagementSupported` = 1, measured — `vmm_probe.cpp`).

But the re-pin is not free: the fork's own RDNA1 work is still not upstream, and it is the more
valuable half.

## What upstream 0.1.47 has and the local tree does not

| what | upstream | local | why it matters here |
|---|---|---|---|
| **the elastic K/V** (`--kv-grow`, `STRATA_KV_GROW=1`, `qsa_set_kv_elastic`) | yes | **no** (the local tree has no `vmm.cpp` and no `--kv-grow` at all) | the K/V's VRAM range grows with the context instead of being sized for the maximum up front. On an R9700 upstream measured: the decode +2.3%, and — the point — **at `--max-context 262144` the default engine "finds no VRAM left for the cache on that budget and does not start", while `--kv-grow` starts** (7,877 slots, 94.4 tok/s), with 20K and 60K prompts reading as fast as without it |
| **the HIP virtual-memory path** (3980a5ce, 2026-10-18) | yes | no | `hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess` in 2 MiB chunks, gated on the card reporting VMM. Upstream's own doc: *"until then every AMD card printed `--kv-grow` is off"*. **This box qualifies** (measured: VMM supported = 1) |
| `STRATA_PCIE_BALANCE` | yes | no | picks each layer's PCIe count from *measured* costs — the same open question the llama.cpp side has (the 35B's prefill uploads 14.2 GiB at 3.2 GB/s) |
| `STRATA_ADAPT_LAG` / `STRATA_ADAPT_NOWAIT` | yes | `NOWAIT` only | the adaptive tier's evictions reach the device's residency table before the next window |
| `STRATA_IO_PF_*` (a dozen knobs) | yes | no | the io prefetch scheduling and the decode gate for the experts.bin packs |
| `STRATA_NUMA_SPLIT` | yes | no | the expert complement's per-NUMA placement, pinned first touch |
| `STRATA_EXCHANGE_ROTATE` | yes | no | the rotation for packs whose layers differ in expert block size |
| `STRATA_REFILL_PARTS` | yes | no | refilling a prompt's lent expert slots from the GGUF mapping's pieces |
| the HIP first-window verify hang fix (86d10ed8) | yes | no | the PLE flag is raised before the first launch of each window graph (a first-window hang on gfx1151) |
| the HIP queue priming fix (f05725c3) | yes | no | the priming stands aside when `GPU_MAX_HW_QUEUES` is 1 or 2 |
| the gfx906 / HIP wave64 build fixes | yes | no | the 0.1.40 tree did not build on HIP/gfx906 at all |
| the trellis "N rows per block" MMVQ for the B6X formats (q6_K) | yes | no | `STRATA_B6_MMVQ_ROWS`, off by default because it needs per-card measurement |

## What the local tree has and upstream 0.1.47 still does not

| what | local | upstream | why it matters here |
|---|---|---|---|
| **the Q2_K / Q3_K int8 dots** (the `-MTP` file's `blk.40` experts) | yes, as a patch | **no** (`vec_dot_q2_K` / `vec_dot_q3_K` appear nowhere in upstream's kernels) | the MTP head's experts |
| **the RDNA1 `__align__(16)` shared-memory fix** | yes, as a patch | no | the shared grid buffer's alignment on RDNA1 |
| **the RDNA1 Q4_0 prompt attention** (`qsa_prompt_attn_hip.cu`, a whole new file) | yes, as a patch | **no**: upstream's HIP branch still only accepts the RDNA4 WMMA kernel (gfx1200/gfx1201) and refuses everything else, and upstream's new `STRATA_HIP_WMMA` is RDNA4 too | **the biggest single item the fork owns**: without it this card falls back to `qsa_decode_attn_batch` over the whole prompt — one 8-byte gather per lane per cell and a five-shuffle reduction per (cell, head) — which was **213.8 s of a 493 s prefill at 32k, 43 % of the prompt pass, quadratic in the prompt length**, and the reason the engine cannot do 64k |

So the two halves are complementary: **upstream has the adaptive K/V and the expert-path tuning;
the fork has the RDNA1 attention and the K-quant dots.** Neither alone is the engine this box wants.

## The measured verdict on one upstream idea (do not port it)

0.1.47 stages the IQ codebooks and the sign-mask tables in shared memory. Its own comments measure
that idea, and the verdict is against it *for the path the fork uses*:

- *"The single-matrix mmvq (128-thread blocks, one per 4 rows) pays the 2-8 KB staging per block: on
  the RTX 5070 its IQ2_XS / IQ2_S / IQ1_M calls were **10-20 % slower staged at 3-8 columns**"* — and
  the fork's Vulkan IQ2_S kernel is gated on from five columns and its IQ3_S from two, i.e. exactly
  that range. Upstream therefore leaves the staging **off** for that path
  (`STRATA_IQ_STAGE_GRID_MMVQ=1` to enable it).
- for the grouped expert kernels the decode was **0.97-1.03x** of the unstaged kernels on a P100
  (noise) and **3-13 % longer** on a 3090 Ti with it forced on.

**So: the shared-memory staging of the trellis codebooks is not the win for the fork's Vulkan IQ
path.** It is upstream's answer for its grouped expert kernels, which the fork does not have.

## What a re-pin costs

The local tree's delta over upstream is small and known (its own `UPSTREAM.md` says so):

- upstream 0.1.39 + three source changes (`robust_read`, the expert loader's progress and
  error text, `--ple-io ram`) + the C++ front end + the build + **four RDNA1 patches**.

So the re-pin is: take upstream 0.1.47, re-apply the three source changes, and re-derive the four
patches. Two of them are additive new code (the Q2_K/Q3_K dots; the whole HIP prompt-attention
file) and re-base by hand rather than by conflict; one needs re-doing because its target moved
(`tools/mtp_qwen36_pack.py` does not exist in 0.1.47); one is a test harness.

**The risk to watch:** upstream 0.1.47 is a much bigger tree (the expert source grew 3,046 →
6,388 lines) and its HIP path has moved, so the HIP build on this community ROCm 7.1.1 tree has to be
re-proven. The upstream HIP fixes since 0.1.39 (the first-window hang, the queue priming, the
gfx906 build) are all *newer* than the local tree's build, so they should help rather than hurt.

## The three questions this answers

1. **Where do the experts come from?** Upstream's expert cache (the "R4" GPU cache) and its
   adaptive tier; the local tree is eight engine versions behind and has none of the nine new knobs.
2. **Where does the adaptive K/V come from?** Upstream's `--kv-grow` (the elastic range), added
   between 0.1.39 and 0.1.47, with the HIP VMM path added on 2026-10-18 so it could run on AMD at
   all. The local tree has neither.
3. **Is the support already there?** Yes — merged upstream, not a pending PR (the HIP VMM commit
   3980a5ce and the docs commit d9070189 carry no PR number; the related PRs are #1548
   (STRATA_PCIE_BALANCE), #1683 (the resident RAM budget), #2042 (STRATA_EXCHANGE_ROTATE), #3480
   (the queue priming), #3484 (the Strix Halo port), #1752 (the gfx906 room rule)). And this card
   qualifies: VMM supported = 1.
