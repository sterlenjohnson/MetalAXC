# Bringing PolyStrata to macOS 26 on the 5600M (MacBookPro16,4) — ideas & spike plan

*Planning doc in this repo (intel-mac-llama, Gitea). The Linux/HIP work this builds on is
recorded in `engine/campaign-2026-12-05-qwen4/IMPROVEMENTS.md` §23 and mirrored in the GitHub
fork's README fork-note; the engine patches are upstream
[PR #638](https://github.com/simplexai-labs/PolyStrata/pull/638).*

## Context

The bench machine is a MacBook Pro 16,4 (Core i9-9880H, 16 GB RAM) with a Radeon Pro 5600M
(Navi 12, `gfx1011`, 8 GB HBM2). Under Linux (7.3 t2 kernel, ROCm 7.2) PolyStrata now runs it
well — measured baselines this fork is built on (40 W cap, cooled starts):

| Workload | Prefill | Decode |
| --- | ---: | ---: |
| ~2K prompt (UD-IQ2_XS, FP32/q8 path) | 996–1,020 tok/s | 56–58 tok/s |
| 130,816-token prompt (full 131,072 context) | 613.6 tok/s | 26.29 tok/s |
| Watt sweep @131K | decode saturates ≥35 W (~26–32 tok/s), equilibrium plateau ~103 °C, no governor pauses ≤2.6 s residual at 20–50 W |

macOS 26 is the last macOS line supporting Intel Macs, so this chassis has a closing window to
remain a usable PolyStrata machine. The question this doc scopes: **what does it take to run
PolyStrata under macOS 26 on the 5600M, and what will it cost?**

## Paths

### A. Native Metal backend (the realistic path)

Upstream PolyStrata has a Metal backend (`STRATA_GPU_METAL`); Qwen4 on Apple Silicon Metal is
measured upstream. Nothing about Intel + discrete AMD under macOS is tested. Hurdles to spike:

- **Device selection**: must pick the 5600M over the UHD 630 iGPU (device-pick logic exists for
  HIP/CUDA multi-GPU; verify the Metal enumerator prefers the discrete card and reports its
  memory correctly — discrete-VRAM accounting vs the unified-memory assumptions documented for
  Apple Silicon in `BENCHMARK_PROTOCOL.md`).
- **Kernel assumptions**: Metal kernels were written against Apple-Silicon `simdgroup` shapes.
  AMD RDNA1 wave32 matches the 32-wide simdgroup width, which helps; anything using
  Apple-specific matrix intrinsics, `simdgroup_matrix` layouts, or unified-memory zero-copy
  tricks will need an AMD fallback (the `PC paths stay separate` rule in `MAC.md` already
  anticipates this split).
- **Memory**: 16 GB unified system RAM (plus 8 GB VRAM) is much tighter than the Linux bench
  setup for expert caching — expect resident-expert counts and staging sizes to shrink; the
  UD-IQ2_XS shards (24.5 GB) exceed RAM, so mmap page-out behavior under macOS matters.
- **Power/thermals**: no `t2smc`-style watt cap control under macOS (the Linux 40 W cap comes
  from the companion unlock repo, not applicable here). SMC default power management decides;
  measure junction clocks/temps and watch for the governor-pause pattern the Linux watt sweep
  ruled out at fixed caps.

### B. MoltenVK (Vulkan translation) — overhead expected to hurt

PolyStrata's engines are CUDA/HIP/Metal/SYCL — there is no Vulkan frontend to feed MoltenVK, so
this path would mean porting kernels to Vulkan first, then paying translation on top. The
overhead concern, quantified from our Linux measurements:

- Vulkan-style engines dispatch a lot of small kernels: our llama.cpp fusion histogram counted
  **1,522 dispatches/token** (epilogue chains saturated). MoltenVK translates every dispatch
  through its Metal backend; even a lean 1–3 µs/dispatch of CPU-side translation/validation is
  **1.5–4.6 ms/token** — against a ~17.5 ms/token GPU decode time at 57 tok/s, that's a
  **~9–26% decode tax before any GPU-side losses**, and it lands on the CPU thread that also
  feeds expert staging.
- AMD-under-Metal feature gaps (fp16 storage modes, atomics scope, subgroup widths) are
  unverified on the 5600M and could force slower fallbacks on top of translation cost.
- MoltenVK is therefore the *fallback of last resort* (e.g. only if Metal kernels prove
  unportable), and any attempt should start with a null-dispatch microbenchmark: 10k empty
  compute dispatches, Metal-native vs MoltenVK, on the 5600M under macOS 26.

### C. SYCL / other — dismissed

No viable AMD SYCL stack on macOS for this card; not pursued.

## Spike plan (ordered, with gates)

1. **Build**: upstream `main` + this fork's branch, Metal backend, x86_64 macOS 26, Xcode CLT.
   Gate: compiles; log every Apple-Silicon-ism that breaks (that's the porting list).
2. **Enumerate**: confirm 5600M is selected over UHD 630 and VRAM is reported as discrete 8 GB.
3. **Smoke**: UD-IQ2_XS shards (same files as Linux), 2K prompt + 256 generated, FP32/q8-equivalent
   Metal path if present. Gate: generates coherent output; record pp/tg/TTFT vs Linux ~1008/57.
4. **Dispatch tax**: empty-kernel dispatch microbench, Metal vs MoltenVK (only if step 1–3 fail
   and a Vulkan route is reconsidered).
5. **Depth check**: 32K then 131K prompt smoke (thermals, pauses via segment-residual method,
   CPU MHz sag logging as on Linux).
6. **Decision**: adopt Metal-native port if step 3 lands ≥~50% of Linux speed; otherwise shelve
   macOS on this chassis and keep it Linux-only.

## Open questions

- Which Metal kernels used by qwen4exp assume Apple-Silicon-only features (matrix intrinsics,
  unified memory, TBDR tile memory) vs portable simdgroup code?
- Does the Metal backend's device pick handle discrete AMD + integrated Intel coherently
  (iGPU must stay out of the way — it benches ~0.5 tok/s class)?
- macOS 26 AMD driver power behavior: any equivalent of the Linux fixed-watt cap, or does the
  SMC run its own curve (with pause-style governor stalls)?
- RAM pressure: 16 GB total with a 15.5 GB GSQ file also in play — expert cache sizing under
  macOS memory pressure needs empirical answers.

## References

- Linux measurements, watt sweep, scaling tables + chart: `IMPROVEMENTS.md` §23 in this repo;
  headline mirror in the GitHub fork README fork-note section.
- gfx1011 engine patches (upstream PR): simplexai-labs/PolyStrata#638.
- Native gfx1011 rocBLAS generation recipe: `docs/OLDER_GPUS.md` gfx1011 bullet (PR branch).
- 40 W cap unlock (Linux/t2 only): https://github.com/sterlenjohnson/5600m-power-unlock-linux
- Upstream Metal notes: `docs/MAC.md`, `docs/BACKENDS.md`, `docs/BENCHMARK_PROTOCOL.md`.
