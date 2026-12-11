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

## Prior work (read first — `engine/linux/ORDER_OF_EVENTS.md`, `IMPROVEMENTS.md` §6)

This machine's macOS side is not unmeasured territory; the autumn campaigns ran llama.cpp on
macOS 26 (MoltenVK and native Metal with patched attention kernels) against Linux RADV at
identical flags (`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2`). Headline ratios
(Linux pp512 / tg128 vs macOS):

| Model | Linux pp / macOS pp | Linux tg / macOS tg |
| --- | --- | --- |
| OLMoE-1B-7B Q4_K_M | 1715 / 244 (7.0×) | 171 / ~121 (1.4×) |
| LFM2.5-8B-A1B Q5_K_M | 1124 / 183 (6.1×) | 127 / 97 (1.3×) |
| LFM2.5-24B-A2B IQ2_XXS | 609 / 165 (3.7×) | 100.6 / ~37 (2.7×) |
| Ornith 1.0 9B Q4_K_M | ~378 / 55 (7.0×) | ~35 / ~30 (1.2×) |
| **Gemma 4 12B IT UD-Q4_K_XL** | **313.26 / 10.64 (29.4×)** | 34.75 / 17.76 (2.0×) |
| Bonsai 8B Q1_0 | 333.94 / 16.33 (20.4×) | 106.4 / 39.09 (2.7×) |
| Ternary Bonsai 27B Q2_0 | 123.7 / 4.00 (30.9×) | 28.6 / 10.58 (2.7×) |

Depth series (OLMoE decode at 512/2k/4k): Linux RADV+p021 158/143/124, macOS patched-attn
104/102/92.6, macOS upstream 70.4/51.0/39.0 — patched macOS Metal kernels nearly match Linux
at 2k on small models, upstream falls off a cliff by 4k. RPC replay (Event 18, 13,213-token
prompt): prefill 182.69 Linux vs 11.7 macOS/MoltenVK (15.6×), decode 15.03 vs 11.3 (1.4×).
VRAM at depth was comparable (OLMoE 4.67 GiB macOS vs 4.77 Linux @512). Quality convention:
Linux PPL gates were set within 1.5% of the macOS reference (wikitext-2, ctx 512) — macOS was
the correctness anchor. Event 64's "union tax" (verify windows touching the union of experts
per pass, fatal for block drafts in a byte-bound regime) was inherited from the macOS era and
reproduced on Linux RDNA1.

For PolyStrata specifically there is **no** prior Intel-Mac attempt; the nearest precedents are
Linux HIP: Avalon (decode collapse 1.7–2.8 tok/s with its expert cache; HIP runs hotter than
Vulkan, 103–105 °C kills) and Strata v0.2.28 on gfx1010 (decode 5.3–8.0; verify window
82–147 ms/round on RDNA1 was its bottleneck, plus three porting patches: sdot4 byte fallback,
IQ2_XS down-format, own-CPU-quant off at 1.5 GB/s vs ggml-cpu 15 GB/s). PolyStrata's Linux
numbers above are what replaced those.

**Adjusted expectations for Qwen4-35B on macOS 26:** no macOS numbers exist yet for this model
(Step 0 fills that), but the measured cross-model pattern says prefill will pay roughly
4–30× and decode roughly 1.2–2.7× versus Linux — with Gemma-4-12B (29.4× prefill!) as the
cautionary tail for models whose Metal kernels miss. That is the quantitative form of "less
free RAM, translation penalties, Metal already slow": the plan below therefore treats
*not losing badly* as success.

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

## Build plan (ground-first, expectations set low)

Stance: **the Intel-Mac llama.cpp numbers are the ground; PolyStrata-on-macOS is not expected
to beat them, let alone Linux.** Less free RAM under macOS, translation penalties on any
Vulkan/MoltenVK route, and Metal on Intel AMD being slow already (ggml-Metal experience) all
point one way. The goal of this plan is therefore feasibility + a quantified penalty, not a win:
know exactly what macOS-on-this-chassis costs, in RAM and in tok/s, before deciding it stays
Linux-only. Qwen4 will need patching either way — the Linux gfx1011 patches (int8 gate,
projection routing) do not transfer to Metal; equivalents must be found in the Metal backend.

### Step 0 — Ground: Intel-Mac llama.cpp baseline (record before touching PolyStrata)

On macOS 26, same machine, same UD-IQ2_XS shards (mmap from the Linux side's files if the
volume is readable, else copy). Small-model ground already exists (Prior work above, incl. the
patched-attention-kernel Metal series); the missing rows are Qwen4-35B UD-IQ2_XS specifically:

1. llama.cpp Metal backend (default ggml Metal), 2K + 32K prompts: record load time, pp, tg,
   TTFT, peak GPU temp/memory (Activity Monitor / `top` footprint).
2. If Metal is unusable, llama.cpp via MoltenVK (Vulkan ICD): same numbers — this also prices
   the translation tax on a known-good engine, the reference for any MoltenVK discussion.
3. Record free RAM at idle on macOS (the real budget PolyStrata would get).

Gate: baseline table exists. Everything after is measured against it, not against Linux.

### Step 1 — PolyStrata Metal build attempt (x86_64 macOS 26)

1. Clone upstream PolyStrata; configure the Metal build (`STRATA_GPU_METAL`) for x86_64.
2. Log every compile breakage verbatim — Apple-Silicon-isms (simdgroup matrix intrinsics,
   unified-memory assumptions, TBDR tile memory, `__APPLE__` guards that assume Apple GPUs)
   are the patch list. Expect the `PC paths stay separate` seams in `MAC.md` to be where AMD
   fallbacks belong.
3. Device pick: force/confirm the 5600M over UHD 630; confirm discrete-VRAM accounting
   (8 GB) rather than unified-pool reporting.

### Step 2 — Qwen4 patching on Metal

Port the *intent* of the Linux gfx1011 patches to the Metal backend, as separate reviewable
hunks (mirroring PR #638's structure):

- RDNA1-class kernel selection: wherever Metal kernels gate on Apple-Silicon capabilities,
  add the AMD wave32 path or a portable simd fallback; verify against the Linux numbers.
- Expert staging/cache sizing for discrete VRAM + 16 GB RAM (smaller resident set by design;
  measure page-out thrash — the Linux UD/GSQ alternation thrash will be worse here).
- KV formats: start q8_0-equivalent; fp16 KV only if RAM/VRAM accounting allows.

### Step 3 — Smoke + dispatch tax

1. 2K smoke (UD-IQ2_XS, +256): coherent output? pp/tg/TTFT vs Step-0 ground.
2. Only if Metal kernels block: null-dispatch microbenchmark (10k empty dispatches,
   Metal-native vs MoltenVK) to price translation before considering any Vulkan route.
3. 32K, then 131K spot checks: thermals (pause-residual method from the Linux watt sweep),
   CPU MHz sag logging (same 5 s logger approach; macOS via `powermetrics` if sysfs-style
   counters unavailable).

### Step 4 — Decision gates

- **Adopt**: runs at ≥~50% of the Step-0 llama.cpp ground at 2K and completes 32K without
  RAM meltdown → keep as a secondary, documented path.
- **Shelve**: Metal build needs deep kernel surgery, or lands <~25% of ground, or page-out
  thrash makes it unusable → record numbers, stay Linux-only on this chassis, revisit only if
  upstream adds Intel-AMD Metal support.
- Either way the numbers (ground + PolyStrata-mac) get written into this doc — the penalty
  quantification is a deliverable even if the answer is "don't".

### RAM budget reality check (measure in Step 0, plan around it)

16 GB total. macOS idle footprint eats several GB before any model loads. UD shards are
24.5 GB mmap (pages evictable, but expert staging reads them per layer — under pressure this
is disk-thrash territory, as measured on Linux when UD/GSQ alternated). GSQ file 1 is
15.5 GB with the PLE interchange trick (UD shard 2 mmap for the table) — smaller file, same
PLE working set. Whichever model the smoke uses, watch `vm_pressure` footprints, not just
tok/s.

## References

- Linux measurements, watt sweep, scaling tables + chart: `IMPROVEMENTS.md` §23 in this repo;
  headline mirror in the GitHub fork README fork-note section.
- gfx1011 engine patches (upstream PR): simplexai-labs/PolyStrata#638.
- Native gfx1011 rocBLAS generation recipe: `docs/OLDER_GPUS.md` gfx1011 bullet (PR branch).
- 40 W cap unlock (Linux/t2 only): https://github.com/sterlenjohnson/5600m-power-unlock-linux
- Upstream Metal notes: `docs/MAC.md`, `docs/BACKENDS.md`, `docs/BENCHMARK_PROTOCOL.md`.
