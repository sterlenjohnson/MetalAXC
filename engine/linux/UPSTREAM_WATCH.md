# Upstream watch

What the upstreams have that this box can use, and what is already in the fork. Written
2026-10-21, against upstream `llama.cpp` `c7fc50941` and `Niko1221/Strata` at engine 0.1.47.

## llama.cpp

Upstream was **106 commits ahead** of the pin the fork used (`2a667032d`), and the fork is now on
top of it (branch `vk-rdna1`, ten commits, one per feature — see [`patches/README.md`](patches/README.md)).

| what | commit | what it means here |
|---|---|---|
| **the MoE cache's SLRU** | `33d6135cb` (Evan Huus, 2026-10-19) | upstream replaced the LRU with a 50/50 probation/protected cache. This is the same structural problem the fork's expert profile was built to answer — a profile's whole ranking as the hot set leaves a layer no churn pool. **Merged**, with the profile riding on it as a refinement of *which* slot is evicted (Event 33). |
| **the MoE down projection's per-expert-token amax** | `8baabd53b` (gg, 2026-10-21) | replaces the global amax rescaling with a per-expert-token factor (a POOL_1D max over the intermediate dimension). An accuracy change on the MoE path, and one more glue op per expert-token. **Merged**; measured inside the noise on the 35B (Event 33). |
| **d2t placed by its set_rows use** | `eb182d85c` (Aman Gupta) | keeps a device-to-host tensor on the GPU. Relevant to the expert path in principle; nothing measured here. |
| **the MoE router's determinism in the tests** | `7879491cf` (gg) | the router's selection is now independent of the backend's noise. **This matters for the record**: the expert-profile measurements are routing measurements, and a router that flips under numerical noise makes a hit-rate comparison a coin toss. |
| **faster MMVQ for the low-bit types** | `2744e48d1` (Aman Gupta) | CUDA, but the *idea* is portable and is exactly the shape of the Vulkan IQ kernel's problem: "low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism". The fork's own "rows per workgroup" experiment rejected rows=8; rows=2 for the low-bit types at ncols=1 is a different thing and is the next thing to try on the Vulkan side. |
| **grouped-experts top-k fusion** | `f2f667b02` | CUDA, MoE. Worth reading for the shape, not directly portable. |
| the upstream Vulkan backend itself | — | **quiet**: two commits since 2026-08-01. The fork's Vulkan work (the p021 fix, the RDNA1 kernels, the FA wide loads and the GQA staging, the ported IQ int8 mat-vecs) is *ahead* of upstream, not behind it. That is a maintenance liability, not a gap: the kit's patch series is what keeps it portable. |

Upstream's own guidance that this box contradicts: the MoE cache's `--moe-cache-mib` and the
expert profile are upstream features now, so the fork's version of the cache is a *fork of an
upstream feature*, and every upstream change to `src/llama-moe-cache.cpp` is a merge to make.

## Niko1221/Strata

The local tree (`~/strata-work/UnbiasedStrata-main`) is the **UnbiasedStrata** fork, pinned to
upstream engine **0.1.39** (`6f32ec070f23ced9f50e704d854d775da52591ab`). Upstream is at engine
**0.1.47**, so the tree is eight engine versions behind.

| what | why it matters here |
|---|---|
| **the trellis expert kernels** (the int8 codebook staged in shared memory, the 8-lane rows) | the IQ2_S/IQ3_S path on the Vulkan side is the 35B's decode's cost, and this is the same optimisation on the other side. Portable in idea: the codebook is 4-8 KB, it belongs in shared memory, and the row staging is what makes the "two rows per block" trick work. |
| **the gfx906 (HIP wave64) build is fixed again** | the T2's 5600M is gfx1012, but the fix is in the same HIP source list, and "gfx906 (HIP wave64) builds again" is the closest thing upstream has to a wave64 RDNA1 build. |
| **the HIP first-window verify hang** (the PLE flag raised before the first launch of each window graph) | a first-window hang on gfx1151; the same shape of bug would bite on this card, and the fix is small. |
| **the HIP queue priming stands aside when `GPU_MAX_HW_QUEUES` is 1 or 2** and **"open two GPU queues instead of five at start"** | the queue count is a knob this box has never touched; the upstream change says five is not always better. |
| **the per-NUMA-node task slices in the CPU expert pool** (`--pool-cores`) | the CPU pool is what the 35B's prefill leans on when the experts are on the host, and the pool's placement is unmeasured here. |
| **the io prefetch and the decode gate for the expert packs** | the pack path's prefetch, which the record's own "prefetch into the cache: a wash" verdict was about on the llama.cpp side. |
| the hipBLASLt tuning tables | the tables exist for gfx1151 only; the 5600M (gfx1012) has none, and the *mechanism* (a per-arch solution table) is what a ROCm-less card would want. |
| **Qwen3.8-Flash-Next and the "Gyro" trellis types** | the model family, not the card. |

**The Strata engine is not the better engine here** — the record's A/B at the same caps is a draw
decided by heat and by MoE placement — so the upstream Strata work matters to this box as
*kernels and as fixes*, not as an engine to adopt.

## The 0.1.47 re-pin: the spike's answer

The full account is in [`../strata-hip/REPIN_0.1.47.md`](../strata-hip/REPIN_0.1.47.md). In short:

- **0.1.47 builds for gfx1012** on this box's community ROCm 7.1.1, with one fix (the two
  `__shared__ alignas(16) int4` sites that upstream's own #778 macro handles for the u32 case but
  missed for int4 - upstream's bug, one line each).
- **But the 35B cannot use 0.1.47**: upstream moved the Qwen3.6 family to a new engine path
  (`src/qwen35/`, the `strata-q36` binary) behind an *unconditional* family switch, and that path's
  native expert kernels take **Q5_K/Q6_K downs** (upstream's comment names the 35B) while this
  box's model is the trellis build (**IQ2_S gate/up, IQ3_S down**) - the engine refuses to start.
  A K-quant build of the 35B is ~1.8x the expert bytes on a PCIe-bound prefill and 11 GiB of
  pinned experts on a 16 GiB box; the trellis down in the grouped expert kernels is upstream's work,
  not ours.
- **The window is `818845ea`** (the commit just before the family switch, same day): it still runs
  the 35B on the general path **and already has the elastic K/V**. With the HIP VMM commit
  (`3980a5ce`, cherry-picks cleanly) it builds here with zero errors.
- **The elastic K/V's honest value here**: upstream's AMD numbers are +2.3 % of decode and "the
  engine starts at a --max-context it otherwise cannot" (on an R9700). The mechanism is the kit's
  own adaptive-KV idea, which the record already priced at +2-3 % and rejected as runtime
  machinery; and the 35B's 128k case is VRAM-bound here whatever the order. The card *qualifies*
  (VMM supported = 1) - it is the engine's version that was behind.
- **The one upstream idea that pays on this box is on the llama.cpp side, and it is a null**:
  upstream's `STRATA_B6_MMVQ_ROWS` is the rows-per-workgroup lever the fork's Vulkan backend
  already parameterises, and on the 35B's decode rows 1/2/4 read 19.12/19.68, 18.96/19.26 and
  18.47/19.34 tok/s - inside the noise.

**So: the tree stays, the elastic K/V is backported into it, and the RDNA1 attention stays where it
applies** (the general path, which is the path this box uses).

## UnbiasedStrata 0.1.39 vs upstream 0.1.47

The full comparison is in [`../strata-hip/UPSTREAM_0.1.47.md`](../strata-hip/UPSTREAM_0.1.47.md). The
short version: upstream has the **elastic (adaptive) K/V cache** (`--kv-grow`, with the HIP
virtual-memory path added on 2026-10-18 so it could run on AMD at all — *"until then every AMD card
printed --kv-grow is off"*), and **this card qualifies**: `hipDeviceAttributeVirtualMemoryManagementSupported`
= 1, measured with [`../strata-hip/vmm_probe.cpp`](../strata-hip/vmm_probe.cpp). The local tree is
eight engine versions behind and has neither, along with nine new expert-path knobs (including
`STRATA_PCIE_BALANCE`, which picks each layer's PCIe count from measured costs).

The fork's half is still not upstream: the **RDNA1 Q4_0 prompt attention** (upstream's HIP branch
still only accepts the RDNA4 WMMA kernel, so on this card the engine falls back to the quadratic
batch decode attention — 43 % of the 32k prefill) and the Q2_K/Q3_K int8 dots. The two halves are
complementary; a re-pin is the way to get both, and it is affordable because the fork's delta over
upstream is three source changes plus four patches.

## What the upstreams do not have

- **The hardware's own answers.** The junction plateau (flat against the cap), the phantom
  blower, the SMC's dGPU step being silent in a Strata prefill, the 800 MHz clamp's source: all of
  it is this machine, and none of it is upstream's business.
- **A trellis kernel for the CPU that is not scalar**: upstream's x86 IQ2_S/IQ3_S path exists and
  is 4-7x over the scalar one, but it runs at 2.6-3.6 GB/s, six to ten times below the CPU's own
  DRAM read rate ([`iq_trellis_bench.c`](iq_trellis_bench.c)).
- **A PCIe accounting instrument for the 35B's prefill**: the one in the kit
  ([`patches/moe-no-pcie-decode.patch`](patches/moe-no-pcie-decode.patch), `LLAMA_PCIE_STATS=1`)
  was written for the llama.cpp fork before the merge and does not apply on top of the current
  series.
