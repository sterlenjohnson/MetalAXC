# PolyStrata on macOS 26 / x86_64 / 5600M — spike result (2026-12-11)

The spike planned in [`MACOS-5600M-PORT.md`](MACOS-5600M-PORT.md), executed on the
macOS side (MacBookPro16,4, macOS 26.4.1, Xcode CLT AppleClang 21, cmake/ninja).
Upstream PolyStrata (fork `sterlenjohnson/PolyStrata` at `ba3ea5f`, the same tip the
Linux campaign verified) states in `docs/MAC.md`: "Intel Macs cannot run it" — the
installer gate is `mac_problems()` in `terminal/strata_control/mac_fit.py`
(non-arm64 → refuse). This spike bypassed the installer and built the Metal engine
directly with CMake for x86_64, logging every breakage as the plan's Step 1 asks.

**Verdict: shelve** (the plan's Step-4 criterion: "Metal build needs deep kernel
surgery"). The host build and the portable kernel tree work on the 5600M, but the
optimized MMA/cooperative-tensor kernels are Apple-Silicon-only GPU features and do
not compile or run on the AMD Metal driver. Details below.

## What it took to build (all patches in `polystrata-x86_64-metal-spike.patch`, +39/−11 over 6 files, local clone only, not pushed)

Build (both engines):
`cmake -S engine/metal -B <dir> -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 -DMETAL_CPP_DIR=<metal-cpp_26> [-DSTRATA_METAL_POLY=ON]`
(metal-cpp zip SHA-256 verified against the pin in `engine/metal/setup_mac.py`.)

1. **`engine/metal/include/metal_compat/immintrin.h`** — the arm64 shim defines
   `_mm_pause`/`_mm_sfence` as `static inline`; on x86_64 they are real SSE
   intrinsics and the stubs collide ("static declaration follows non-static
   declaration" in every host TU). Guarded: x86_64/i386 → `#include_next <immintrin.h>`.
2. **`engine/metal/CMakeLists.txt`** — three x86 assumptions:
   - `STRATA_CPU_X86` was hard-set `OFF` before `strata_quant_layer()`, so the x86
     quant tiers (which contain the AVX2 IQ2_XS dot) were never compiled; runtime
     AVX2 dispatch then found no kernel ("the CPU has no dot product for tensor
     type 17"). Now processor-conditional.
   - The host source list omits `tq_avx2.cpp`, `tq_avx512.cpp`, `iq_avx2.cpp`
     (arm64 list); `tq_cpu.cpp` dispatches to them under `__x86_64__`. Added for
     x86_64 with per-file `-mavx2/-mfma/-mf16c` (AVX-512 file needs
     `-mavx512f/bw/vl/dq/vnni`; this CPU has no AVX-512, dispatch guards it).
   - Four generated stubs (`q8k_quant_avx2`, `iq4nl256_down_rows`, `iq256_gu_rows`,
     `iq256_gu_rows_exact_one`) duplicate the real AVX2 definitions in
     `iq_avx2.cpp`; removed from `stubs.cpp`/`stubs_0145.cpp`/`stubs_current.cpp`.
3. **`engine/metal/src/gpu/runtime.cpp`** — MTLResidencySet is Apple-Silicon-only:
   creation is tolerated but `-[GFX10_MtlCmdBuffer useResidencySet:]` throws
   NSInvalidArgumentException on the AMD driver (first crash in `runtime_hello`).
   Added a one-time ObjC-runtime capability probe (`newResidencySet:withError:`);
   when unsupported, no residency set is created or used (discrete-GPU buffers stay
   resident while held by the command buffer; `addAllocation`/`commit` on a nil
   set are no-ops through metal-cpp).

With those, both `strata` (5.6 MiB) and `strata-poly` (3.7 MiB) link as x86_64
Mach-O, first try for poly after the quant fix. Note strata-poly on Metal hard-
requires `STRATA_OWN_CPU_QUANT=ON` (`CMakeLists.txt:277`), so the ggml-cpu pool
fallback used on Linux HIP is not available here — the x86 quant tiers above are
the only route.

## Device enumeration (Step 2): pass

`MTLCreateSystemDefaultDevice()` returns the 5600M on this machine (the parity
tests print `device AMD Radeon Pro 5600M`); the UHD 630 is never selected. No
discrete-VRAM accounting exists upstream (the runtime budgets from system RAM:
"≤24 GiB balanced Metal budget: capping total Metal working set at 7864 MiB
(48% of 16384 MiB RAM…)" — a unified-memory assumption, harmless here because the
expert cache is separately capped at ~3.6–4.0 GiB in VRAM).

## Kernel tree on the AMD driver (measured)

| test | result |
|---|---|
| `gemv_parity` (Q6_K, NVFP4 tiles) | **ALL PASS** (rel L2 ~1e-7, bitwise window parity) |
| `gr_parity` (GDN/router-prep, ntok 1/3/8) | **ALL PASS** |
| `runtime_hello` | graphs/host-buffer/dispatch OK; step 1 (blit copies → kernel → cross-stream event → D2H) FAIL — 65470/65536 values wrong, exactly the count consistent with the first axpy seeing a stale (zero) `x`: copy→compute ordering on the AMD driver in the unoptimized stream path. Uninvestigated beyond that fingerprint. |
| `moe_mm_parity` | coop_layout pipelines fail to compile: MetalPerformancePrimitives `matmul2d` cooperative tensors — "unsupported deferred-static-alloca-size function body" (Apple-Silicon-only MPP feature) |

## Qwen4 smoke (Step 3): blocked in the optimized kernels

Model files: the Linux partition (`disk0s3`, ext4) read read-only from macOS via a
userspace ext4 reader; `/home/sterl/models/qwen4/` shards are byte-identical in
size to the Unsloth HF `UD-IQ2_XS` files used for the runs below
(12,954,108,000 + 11,520,258,240 bytes; GGUF header verified from disk).

- Default (optimized): **loads** (59.2 s cold page cache, 3757/10496 routed
  experts in VRAM, 3.6 GiB), then pipeline compile fails:
  `poly_mulr2_q5_K_mma256: SC compilation failure — There is a call to an
  undefined label` (the `simdgroup_matrix`/MMA kernel family).
- `--no-metal-optimize`: **loads** (25.6 s warm, 4002 experts in VRAM), then the
  router kernel dies at execution: `strata metal: command buffer failed:
  Internal Error (e00002bd:Internal Error)` → `router: command buffer failed`.
  No tokens generated in either configuration; pp/tg therefore unmeasured.

## Decision

Per the port plan's gates: **shelve macOS on this chassis; PolyStrata stays
Linux/HIP-only here.** The remaining work is not build plumbing (done, cheap) but
new AMD-fallback Metal kernels for the poly router and the MMA projection path
(`mulr2_*_mma256`, cooperative layouts), plus the `runtime_hello` step-1
copy-ordering question — i.e. deep kernel surgery, against a driver (AMD-under-
Metal) whose feature gaps are exactly what the plan feared. Revisit only if
upstream adds Intel-AMD Metal support or funds the fallback kernels.

Not done (plan Step 0): the Qwen4-35B llama.cpp macOS ground rows. The local
`~/Projects/llama.cpp` build is currently broken (dangling `libllama.0.dylib`
symlink in `build/bin`), so no clean Metal/MoltenVK Qwen4 baseline exists yet;
small-model ground from the autumn campaigns is in `MACOS-5600M-PORT.md`.

Artifacts: patch above; build trees in the local clone
(`~/Projects/PolyStrata/engine/build-metal-x86`, `build-metal-poly-x86`, both with
the patches applied); model at `~/models/qwen4-raw/UD-IQ2_XS/`.

## Follow-up same day — registration fix, culprit isolation, governor

**Raw-pointer registration (fixed).** `runtime_hello` step 1 failed with the first
kernel seeing `x` as zeros. Decomposition probes (fresh processes, one precursor
each) proved the mechanism: without residency sets, a buffer must be
encoder-registered (`useResource`/blit touch) before a raw-pointer kernel can read
or write it on the AMD driver — blit-touching both buffers made the test pass,
touching only the destination read garbage, touching only the source dropped the
write, and a dummy dispatch changed nothing. Fix in the patch (`runtime.cpp`,
`dispatch()`): when residency sets are unsupported and dispatch resources are
incomplete, scan the ≤4 KiB kernel args for allocation pointers and register them
(+ hazard accesses). `runtime_hello` then passes fully. This also explains the
step-2/step-3 passes before the fix (their buffers had been blit-touched by step 1).

**Router fault pinpointed.** With `STRATA_METAL_TRACE=1` + a new env-gated
`STRATA_METAL_TRACE_SYNC=1` (flush+wait after every dispatch, both in the patch),
the unoptimized smoke's Internal Error lands exactly after
`poly_mul_iq2_xs_1 grid=1024,1,1 threads=32,1,1` — the first IQ2_XS expert matvec
at that shape. No `*_mma` kernel is in the unoptimized sequence, so the router
failure and the MMA compile failures are distinct blockers.

**Parity tests under the governor (below).** `poly_qwen4_parity`: all `q4_gr_*`,
PLE, idx and `q4_qsa_score/topk` sections pass, then aborts compiling
`q4_qsa_score_batch_mma` (same undefined-label SC failure). `poly_quantized_parity`:
passes until `mma/k4 mmvq q8_0 2112x256 r=2` returns **4224 mismatches** (silent
wrong results on AMD, `r=1` clean), then aborts compiling
`poly_mulr2_q8_0_mma256`. The MMA family is thus three-way broken on this driver:
won't compile (`mulr2_*_mma256`, `q4_qsa_score_batch_mma`, coop_layout), computes
wrong answers at some shapes (`q8_0 r=2`), or faults at execution
(`poly_mul_iq2_xs_1` at grid 1024).

**PowerGovernor guardrails (ChargeGuard, rebuilt from `verify-wizard` HEAD).**
Two ungoverned sustained runs thermal-tripped the machine (power-off, no SMC log).
The governor now guards runs, after fixing a defaults-domain trap that made
`pgctl` useless from a debug symlink: `pgctl` spawns the sibling bare `.build`
PowerGovernor binary, whose `UserDefaults.standard` domain is `PowerGovernor`,
while the GUI app uses `local.powergovernor.app` — watch lists and session
requests silently landed in a domain the app never reads (phase stuck at
`unknown` on both the Sep 7 installed app and a fresh HEAD build, until the
install was fixed). Correct install: real copy of release `pgctl` in
`~/.local/bin` (no sibling bare binary; symlinks are resolved and fall into the
trap), so it spawns the bundled app binary. The orphan `PowerGovernor` defaults
domain was deleted. With that fixed: watch list
(`strata-poly`, `strata`, `llama-server`) added persistently, manual session
verified end-to-end (pre-spin countdown → `running` at 120 s, fans held
4355–5484 rpm, GPU 56–64 °C across all guarded tests, clean `session off` →
fans back to the automatic curve). Worth an upstream ticket: `pgctl`'s candidate
order prefers a sibling bare binary over the bundled app, which is exactly the
broken configuration `swift build` produces by default.

Verdict unchanged: shelve macOS PolyStrata on this chassis. The governor work is
reusable for every future sustained macOS run (llama.cpp included).
