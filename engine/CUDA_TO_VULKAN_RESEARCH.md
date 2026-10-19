# CUDA → Vulkan research for the 5600M (Strata / UnbiasedStrata)

Question: can Strata's CUDA engine be moved to Vulkan, and what would that actually buy on this
machine?

Scope: the 35B-A3B target. The 125B cannot run here at all — its expert weights alone are 31.64 GiB,
against 8 GB VRAM + 16 GB RAM (`include/strata/kernels/s2_gemv.hpp` states the resident set).
Everything
below is measured on this hardware, from this repo's own instruments, or read out of the two
`vulkaninfo` dumps committed here.

Prior work this extends: [`BACKEND_RESEARCH.md`](BACKEND_RESEARCH.md) (ROCm vs Vulkan decision),
[`strata-moltenvk-poc/`](strata-moltenvk-poc/) (one kernel ported and proven correct),
[`linux/HANDOFF-linux-vulkan.md`](linux/HANDOFF-linux-vulkan.md) (the Linux/Vulkan 35B state and the
bandwidth ceiling).

## Bottom line

1. **The port is smaller than the "~26,000 lines of CUDA" framing suggests, and lopsided.** The
   tensor-core surface is 5 files and only the prompt path. The decode-time hot path is `dp4a` +
   subgroup shuffles, both of which have first-class Vulkan equivalents — and llama.cpp's Vulkan
   backend already implements this exact quantized-matmul scheme in GLSL
   (`dotPacked4x8EXT` in `mul_mmq_funcs.glsl`).
2. **On Linux/RADV the path is open. On macOS/MoltenVK it is closed for the decode kernels.**
   MoltenVK reports `integerDotProduct4x8BitPackedSignedAccelerated = VK_FALSE` (RADV reports
   `VK_TRUE`), and llama.cpp folds exactly that flag into its `integer_dot_product` capability — so
   on macOS the integer-dot-product matmul path is *disabled*, not merely slower. This is the
   mechanism behind the Linux-vs-macOS divergence already measured in this repo.
3. **A Vulkan port does not raise the ceiling that is actually binding here.** Experts in GTT are read
   at 6.79 GB/s (PCIe 3.0 ×8), which is ~232 MiB/token at the 128k layout ⇒ ≈34 ms/token irreducible
   regardless of kernel language. Decode wins on this machine come from *placement*, not from GLSL.
4. **A Vulkan port does not fix prefill either.** The `sm_80+` `mma.sync` int8 prompt kernels have no
   Vulkan target on gfx1012 (`VK_KHR_cooperative_matrix` is absent in *both* dumps); the 128k TTFT is
   already 26.7 min, of which attention FLOPs are ≥31%. Fall back to a SIMD/dp4a prefill and that
   gets worse, not better.
5. Recommendation: if the goal is Strata's *method* on this machine, port the planner/arena/KV
   placement into the existing Vulkan fork (small, high-value) rather than hand-porting the kernel
   set (large, and the payoff is capped by facts 3 and 4). Details in §7.

## 1. What the CUDA actually is (measured, not estimated)

| engine | `.cu` files | `.cu` lines | `__global__` kernels | launch sites (`<<<`) |
|---|---|---|---|---|
| Strata (hub, v0.1.27) | 50 | 15,452 | 221 | 302 |
| UnbiasedStrata (v0.1.39) | 55 | 26,159 | 298 | 418 |

UnbiasedStrata's launch sites split 335 `src/kernels/cuda`, 80 `src/prefill`, 3 `src/core`.

Feature histogram over all `.cu` (UnbiasedStrata; the hub engine is a subset and has *no* `mma.sync`
outside the QSA path):

| CUDA feature | uses | Vulkan equivalent | portable? |
|---|---|---|---|
| `dp4a` | 84 | `dotPacked4x8EXT` (`GL_EXT_shader_integer_dot_product`) | **yes** — and already written in llama.cpp |
| `__shfl*` | 162 | subgroup ops (`GL_KHR_shader_subgroup_*`, core Vulkan 1.1) | **yes**, if the width is pinned (§2) |
| `cp.async` | 38 | *none* | **no** — manual restructure |
| `wmma` | 27 | `VK_KHR_cooperative_matrix` | **no** on gfx1012 (absent) |
| `mma.sync` | 16 | `VK_KHR_cooperative_matrix` (int8 needs RDNA3+/sm_80) | **no** |
| `ldmatrix` | 6 | none | **no** |
| `cublas*` | 35 | none | **no** — hand-written or MMQ path |
| `cooperative_groups` | 0 | — | n/a |
| `cudaGraph` | 0 | — | n/a |

Where the tensor cores actually are — 5 files, all prompt-path or selection:

| file | `mma.sync`/`wmma` hits |
|---|---|
| `src/kernels/cuda/qsa_prompt_attn.cu` | 20 |
| `src/kernels/cuda/qsa_select.cu` | 15 |
| `src/prefill/moe_fused_iq.cu` | 4 |
| `src/prefill/moe_fused.cu` | 3 |
| `src/kernels/cuda/native_qsa_score.cu` | 1 |

`moe_fused.cu` is the file the PoC README calls out (gated `#if __CUDA_ARCH__ >= 800`), and it is
prompt-only: decode is GEMV (batch 1) and never touches it. Decode — the thing that runs for minutes
per token at depth — is `dp4a`.

**The real port surface is the API, not the line count.** `include/strata/kernels/*.hpp` declares
**234 public functions across 45 headers**. That is the per-backend contract.

**Backend precedent, and why it does not generalise.** `cmake/hip_backend.cmake` compiles the *same*
`.cu` sources as HIP (`set_source_files_properties(... LANGUAGE HIP)`) behind
`include/strata/hip_compat/` — 125 lines of shim total (`cuda_runtime.h` 102, `cublas_v2.h` 19). A
second backend therefore cost Strata ~125 lines because HIP is source-compatible C++. Vulkan is
SPIR-V/GLSL: no `threadIdx`, no warp shuffle, no `<<<>>>`. The same trick buys nothing here.

Two constraints on the AMD-shaped path that predate any port work: HIP support is `FATAL_ERROR` for
anything but `gfx1100` wave32, and it depends on hipBLAS/hipBLASLt — which do not exist for
gfx1012. So the Vulkan port is a *third* backend, not a retarget of the HIP one.

**The port has an oracle already in the tree.** 24 `*_parity.cpp` files in `src/kernels/` (37 in the
newer tree) plus `tests/hip/` encode exactly the reference values each kernel must reproduce — that is
what the PoC reused for `s2_gemv`. Any Vulkan port should be validated kernel-by-kernel against those,
not against a new reference.

## 2. Device facts (from the two dumps committed in this repo)

`../VP_VULKANINFO_AMD_Radeon_Pro_5600M_(RADV_NAVI12)_26_2_3.json` (Linux, RADV, Mesa 26.2.3) and
`VP_VULKANINFO_AMD_Radeon_Pro_5600M_0_2_2210.json` (macOS, MoltenVK 1.4.x). Same GPU, two
drivers — this is the whole comparison.

| capability | RADV (Linux) | MoltenVK (macOS) | why it matters |
|---|---|---|---|
| `VK_KHR_shader_integer_dot_product` | present | present | the extension alone is not enough |
| `integerDotProduct4x8BitPackedSignedAccelerated` | **True** | **False** | **the decisive row** — §3 |
| `integerDotProduct8BitUnsignedAccelerated` | True | False | same |
| `VK_AMD_shader_core_properties` | present | **absent** | llama.cpp's AMD arch gate (`ggml-vulkan.cpp:28`) |
| `VK_EXT_subgroup_size_control` | present | present | 32-wide subgroups can be required |
| | `requiredSubgroupSizeStages` = compute+fragment | `[]` (empty) | on MoltenVK there is no stage to pin a size for |
| `subgroupSize` (min/max) | 64 (32/64) | 32 (32/32) | CUDA's warp-32 assumption breaks on RADV unless pinned |
| `VK_KHR_cooperative_matrix` | **absent** | **absent** | no matrix path on gfx1012 at all |
| 8-bit / 16-bit storage | yes | yes | sub-byte-packed quant buffers are fine |
| `shaderInt8`, `shaderFloat16` | yes | yes | |
| int64 buffer/shared atomics | yes | no | affects counter/telemetry kernels |
| `VK_KHR_shader_clock` | present | absent | in-kernel timing telemetry needs another source |
| storage buffers / stage | 8,388,606 | **31** (155 per set) | fused kernels must pack descriptors on macOS |
| push constants | 256 B | 4096 B | opposite pressure to the row above |
| max storage-buffer range | 4 GiB | ~3.75 GiB | |
| shared memory, workgroup | 64 KiB, 1024 | 64 KiB, 1024 | identical |

`VK_KHR_portability_enumeration` (instance) and `VK_KHR_portability_subset` (device) are mandatory
under MoltenVK — standard, and already handled in the PoC's `main.cpp`. (Neither appears in the
MoltenVK dump, because both are enabled at instance/device creation rather than being queried from
the profile; their absence there is not evidence of absence.)

Caveat on the dumps: both are Vulkan *profile* dumps, so they carry a curated subset of property
structs. `VkPhysicalDeviceShaderCorePropertiesAMD` is not in either file, so the value llama.cpp uses
to distinguish RDNA1 (`wavefrontsPerSimd == 20`) cannot be read out of the JSON — RADV advertises the
extension, but the RDNA1 classification is inferred, not dumped.

## 3. The decisive asymmetry: dp4a is accelerated on Linux, not on macOS

`ggml-vulkan.cpp:4027`:

```cpp
device->integer_dot_product = device->integer_dot_product &&
    shader_integer_dot_product_props.integerDotProduct4x8BitPackedSignedAccelerated;
```

Llama.cpp does not merely check that `VK_KHR_shader_integer_dot_product` exists — it requires the
*accelerated* property, which MoltenVK reports `VK_FALSE` (Metal has no int8 dot instruction on this
AMD part; MoltenVK advertises the SPIR-V capability by emulation). Consequence: on macOS every
capacity check downstream (`ggml_vk_fa_scalar_uses_mmq` at `:1578`, the `mul_mmq` selection) is off,
and the backend falls back to dequantise-then-FMA.

Independently, `:8–28` classifies an AMD device by requiring `VK_AMD_shader_core_properties`, which
MoltenVK does not expose — the device lands in `vk_device_architecture::OTHER` with all AMD tuning
skipped.

This is consistent with the divergence already measured in this repo (Linux prefill **15.6×**,
decode **1.4×** vs macOS, [`linux/LINUX_VS_MACOS.html`](linux/LINUX_VS_MACOS.html)): the missing
int8 path costs prefill most, exactly as a quantized-matmul kernel would.

For a Strata port the reading is blunt: **the decode kernels ported to MoltenVK would run their dot
products unaccelerated.** Any macOS-side port has to be justified on RADV first, and the honest
expectation is that the same shaders are slower through MoltenVK by a large, currently unmeasured
factor.

## 4. Feature-by-feature mapping

| CUDA | Vulkan/GLSL | gfx1012 RADV | MoltenVK | work to port |
|---|---|---|---|---|
| `__dp4a(a,b,c)` | `dotPacked4x8EXT(a,b,c)` | hardware | emulated | **lowest** — llama.cpp's `mul_mmq_funcs.glsl` is a working template (q4_0/q5_0/q8_0 + IQ dequant shaders) |
| `__shfl_*_sync`, ballot | `subgroupShuffle*`, `subgroupBallot` | yes (pin to 32) | yes (native 32) | low, but every warp-width assumption must be made explicit |
| `atomicAdd` global | `atomicAdd` on SSBO | yes | yes | trivial |
| int64 atomics | `VK_KHR_shader_atomic_int64` | yes | no | avoid on macOS |
| `cp.async` staged load | — | — | — | **restructure**: preload to shared with more registers / split kernels; the overlap is lost |
| `wmma`/`mma.sync` int8 | `VK_KHR_cooperative_matrix` int8 | absent | absent | **no target**: must be re-expressed as dp4a (or f16 SIMD) — this is the prompt path |
| `ldmatrix` | — | — | — | falls out with the above |
| `cublasSgemm`/hipBLASLt | — | — | — | hand-written tiled GEMM shader, or route prefill through the MMQ kernels as llama.cpp does |
| `cuMemCreate`/VMM, `cudaHostRegister` | `HOST_VISIBLE`/`HOST_CACHED` + staging | partial | limited (`portability_subset`) | the arena/pinned design maps, the fine control does not |
| `clock64()` | `clockRealtime2x32EXT` (`VK_KHR_shader_clock`) | yes | **no** | telemetry needs a different timer |
| CUDA graphs | — | — | — | none used; 418 launch sites are launched individually |

## 5. Port order (ranked by runtime share ÷ port difficulty)

Decode, per token — the kernels that decide tok/s, all dp4a/simple:

1. `s2_gemv.cu`, `s2_gemv_q8.cu`, `iq_kernels.cu` (expert GEMV, 6 quant formats) — 84 `dp4a` uses
   between them. **Already proven** for `s2_gemv` (PoC: exact match, 0 rows over tolerance, at
   2560×640 and 5120×1280 and a non-multiple shape 128×37).
2. `router_top10`, `ple.cu`, `rope`/`mrope`, `kv_q8`/`kv_q4`, `kv_stream` — small, elementwise-ish.
3. `sampler.cu` — read-modify-write, trivial.
4. `s2_expert_grouped.cu` (17 kernels) — the grouped-expert GEMM; the biggest decode-side job.
5. `native_mmvq.cu`, `native_moe.cu`, `shared_expert.cu`, `gr`/`gdn`/`fused_gr` — 30+ kernels,
   moderate.

Prefill/prompt — the expensive half, and the half whose value on this machine is capped:

6. `qsa_*` (attention + sparse selection) — 2,348 lines across four files, and the only place with
   real `mma.sync`. This needs `mma.sync` → dp4a rewrites, and it is where the 128k TTFT lives.
7. `prefill/moe_fused*.cu`, `prefill/gemm.cu`, `prefill/kernels.cu` (36 kernels) — sm_80-only in
   places; `kernels.cu` is mechanical, `moe_fused*` is the hard one.

`verify_kernels.cu` (24 kernels) and `elementwise.cu` (17) are mechanical but numerous.

Infrastructure the port needs that does not exist yet: a GLSL build step and a dispatch layer for
234 entry points. llama.cpp's precedent is a 1,427-line shader generator producing 152 shader sources
with per-quant/per-arch define matrices (`vulkan-shaders/vulkan-shaders-gen.cpp`). Strata's
alternative is writing each shader by hand, which is why the shader-generator route is the only
sane one at this function count.

## 6. What a port would and would not buy on this machine

**The binding ceiling is not compute.** Measured here (`linux/MOE_CACHE_REVIEW.md`, two independent
probes):

| pool | flow |
|---|---|
| VRAM shader read | **389.7 GB/s** (99% of the 5600M's 394 GB/s HBM2) |
| GTT / host memory shader read | **6.79 GB/s** (= PCIe 3.0 ×8, 7.88 GB/s × 86%) |
| pinned upload | 6.9 GB/s |
| pageable upload | 4.4–4.6 GB/s (1.75–2.7 for per-expert chunks with a fence each) |
| CPU RAM read, AVX2 | 22 (1 thread) / 31 (2) / 34 (4–8) GB/s |
| 35B CPU expert path, IQ2_S/IQ3_S | **4.4 GB/s** — dequant-bound, 7× below DRAM |
| GPT-OSS 20B CPU expert path, MXFP4 | 21.6 GB/s (the same code is 5× faster on that quant family) |

At the 128k layout the off-device expert traffic is ≈232 MiB/token ⇒ **≈34 ms/token irreducible for
any "experts in GTT" design** — the same 6.8 GB/s whether the CPU or the GPU reads them. That is why
the Vulkan_Host buffer-type lever was ruled out, and it is why the kernel language matters less than
it looks: whichever engine runs, the misses cost the same.

The measured Vulkan-side consequences at the 128k layout already show this: llama.cpp's own MoE cache
is a **loss** at depth — arena 0 = 15.64 tok/s vs arena 1024 MiB = 11.43 tok/s (37% worse), the
misses paying PCIe. The levers that survive are "fewer bytes" and "better placement", both planning
problems.

**Where Strata's method actually differs** (measured on the 4060 Ti node with one harness for all
three engines — that platform has no PCIe cliff for resident experts, so this isolates *method* from
*placement*; the numbers live in the llamaHub tree, see References):

| config | short decode | ~13k decode | 131k decode | 131k prefill |
|---|---|---|---|---|
| hub Strata 125B-A6B (int8 KV, pool 5) | 45.29 | 35.13 | 34.25 | 1287.3 |
| UnbiasedStrata 35B-A3B (Q4_K_XL, q4_0 KV) | 106.32 (`--spec 4`) / 96.26 (`--spec 2`) | 98.23 / 80.98 | 38.31 | 428.2 |
| llama.cpp 35B-A3B (IQ3_XXS, f16 KV) | 73.59 | 57.71 @d16384 | 24.03 † | 867.9 † |

† llama.cpp cannot create a 131k context on this card with f16 KV at all (`d131072` fails); the 131k
column is **q8_0 KV**, and that quantized-KV path costs >2× decode (24.03 vs 48.81 at 98k) — a cliff
Strata's engine does not pay. Closest f16-KV points: d98304 = 48.81, d65536 = 55.41.

UnbiasedStrata holds only 58% of experts in VRAM (6,022/10,240 slots, 95.7% VRAM hit rate) and still
leads fully-resident llama.cpp by 1.31× at short and 1.40× at ~13k **before** MTP (`--spec 2` is the
floor; MTP adds 18–21% on top). So the method gap is real and it is a *placement + fused-kernel* gap,
not a quant gap — UnbiasedStrata runs the *higher* quant (Q4_K_XL vs IQ3_XXS) in both cases.

The 125B's 3× prefill advantage over the 35B here (1287 vs 428 tok/s at 131k) is QSA selection vs
dense attention, i.e. architectural, and it is the single most interesting thing to bring across.

What does **not** transfer:

* The `sm_80` fused int8-MoE prompt kernel: no `VK_KHR_cooperative_matrix` on gfx1012, on either
  driver.
* Prefill headroom generally: llama.cpp's Vulkan prefill on this machine is ~157–158 tok/s at 32–64k
  layout, and the 128k TTFT is 26.7 min with ≥31% of it being attention FLOPs at peak. Even a
  perfect dp4a prefill cannot remove FLOPs; only a sparse/selection attention can, and QSA needs the
  tensor-core-free rewrite of step 6 above.
* Any assumption that "running it on the GPU" is itself the win: at this PCIe width, a CPU-side
  expert path reads GTT at the same 6.8 GB/s.

## 7. Recommendation

**Do not start with the kernel port.** Three options, in the order I would take them:

**A. Vertical slice, RADV only (weeks, bounded).** Port the decode hot set only — items 1–4 of §5 —
against the existing parity oracles, on Linux/RADV. Success criterion is a single number: match
llama.cpp's 27 tok/s fast-path at 2k with Strata's planner and fewer bytes, then beat it at 128k where
llama.cpp's cache is a measured 37% loss. Explicitly out of scope: prefill, QSA, and macOS.

**B. Strata's *method* inside the Vulkan fork (smallest, most likely to pay).** The moe-cache fork
already has the placement seam; what it lacks is Strata's plan — profile-ranked per-layer arena
sizing, resident KV, a hit-rate-first policy instead of LRU, and "never pay PCIe for an expert you
will not use". That is the part of the 4060 Ti result that is not kernel-language dependent. This is
where option 8 of the handoff ("do not build the Vulkan_Host path") and item 6 ("make the arena
card-derived by default") already point.

**C. Faithful full port (do not scope this as one task).** 234 public API functions, 298 kernels, 418
launch sites, plus a shader-generator build step, with the prompt half landing on a hardware path
that does not exist. Multi-person-month, and §6 caps the payoff.

Whichever route: **target Linux/RADV, treat macOS/MoltenVK as a secondary target that will be slower**
— §3 is not a tuning problem, it is a missing instruction.

## 8. Not verified here

* No shader was compiled for gfx1012 in this study; timings for ported kernels are expectations, not
  measurements. The only measured Vulkan/MoltenVK result in-repo remains the `s2_gemv` PoC
  (correctness, single dispatch, HOST_VISIBLE buffers — not throughput).
* `wavefrontsPerSimd` (RDNA1 classification input) is not present in either committed dump.
* MoltenVK's dot-product flags are read from the committed dump; they were not re-queried against a
  newer MoltenVK, and a future version could change them. The claim to re-test before committing to
  a macOS target is a one-line change to `ggml-vulkan.cpp:4027`'s condition.
* Registered/host-visible memory behaviour under MoltenVK's `portability_subset` was not probed.
* Nothing here says a Ported Strata would beat the moe-cache fork *at equal bytes*; §6's 4060 Ti
  comparison is a different platform with a different bottleneck (no PCIe cliff for resident experts).

## References

* This repo: `BACKEND_RESEARCH.md`; `strata-moltenvk-poc/{README.md,s2_gemv.comp,main.cpp}`;
  `linux/{HANDOFF-linux-vulkan.md,MOE_CACHE_REVIEW.md,DECODE_CLIFF.md,LONG_CONTEXT.md,KERNEL_NOTES.md}`;
  `../VP_VULKANINFO_AMD_Radeon_Pro_5600M_(RADV_NAVI12)_26_2_3.json` and
  `VP_VULKANINFO_AMD_Radeon_Pro_5600M_0_2_2210.json` (the two dumps §2 reads).
* Strata / UnbiasedStrata: `include/strata/kernels/*.hpp` (the 234-function API),
  `cmake/hip_backend.cmake` (the HIP precedent), `include/strata/hip_compat/`,
  `src/kernels/*_parity.cpp` (oracles), `src/kernels/cuda/*.cu`, `src/prefill/*.cu`.
* llama.cpp Vulkan backend (the working prior art): `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
  (arch/feature gates at `:8–120`, `:1578`, `:4027`),
  `vulkan-shaders/mul_mmq_funcs.glsl` (`dotPacked4x8EXT`),
  `vulkan-shaders/{mul_mm_id_funcs.glsl,topk_moe.comp,flash_attn*.comp}`,
  `vulkan-shaders/vulkan-shaders-gen.cpp`.
* The 4060 Ti numbers in §6 were measured on the llamaHub node, in that tree's
  `benchmark-local/tuning-4060ti-3700x/` (`REPORT.md`,
  `results/{llamacpp-35b-4060ti,unbiasedstrata-35b-4060ti,kvint8-*}`) — they are not in this repo,
  and the 4060 Ti has no PCIe cliff for resident experts, so that comparison isolates method, not
  placement. The 5600M side of the comparison is §4/§5 above.
