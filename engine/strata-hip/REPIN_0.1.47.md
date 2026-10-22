# The 0.1.47 re-pin: what the spike found

**Status: the tree swap is off. The features are backported instead.** Written 2026-10-22, from
`~/strata-work/strata-repo` (upstream `Niko1221/Strata` + the branch `unbiased/5600m-040`).

## What the spike established

1. **0.1.47 builds for gfx1012** with the community ROCm 7.1.1 tree
   (`-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1012 -DSTRATA_NATIVE_EXPERTS=ON
   -DSTRATA_PREFILL_MMQ=ON`) — one fix, the two `__shared__ alignas(16) int4` sites that upstream's
   #778 macro handles for the u32 case but not for int4. That fix is upstream's, not the fork's:
   upstream's `iq_kernels.cu` grew the same two sites and hit the same wall.
2. **But the 35B cannot use 0.1.47.** Upstream moved the Qwen3.6 family to a new engine path
   (`src/qwen35/`, the `strata-q36` binary) with a **family switch** in `strata generate` that is
   unconditional on the file's architecture (`qwen35moe` → the q36 path). The new path's native
   expert kernels take **Q5_K / Q6_K downs** — upstream's own comment says *"Q5_K / Q6_K downs:
   Qwen3.6-35B-A3B (FF 512, whole 256-blocks per row)"* — while this box's model is the trellis
   build (**IQ2_S gate/up, IQ3_S down**), and IQ3_S is not in the grouped kernels' down-format list
   (`STRATA_D_FMTS`). The engine refuses to start: *"blk.0.experts are IQ2_S/IQ3_S, which the native
   expert kernels do not take"*.
   The two ways out are both expensive here: a **K-quant build** of the 35B (UD-Q5_K_XL /
   UD-Q6_K_XL) — ~1.8x the expert bytes on a prefill that is already PCIe-bound, and 11 GiB of
   pinned experts on a 16 GiB box — or **upstream adding the trellis down to the grouped expert
   kernels**, which nobody has done.
3. **The window where both worlds exist is narrow and findable.** The commit that dropped the 35B
   from the general path is `14ba7a62` (2026-10-12 19:58, *"recognised, geometry and layout from the
   GGUF, no engine path yet"*). Its parent `818845ea` (19:34, the same day) still runs the 35B on the
   general path **and already has the elastic K/V** (the `--kv-grow` commit `9e3dbfe7`, 2026-10-05, is
   an ancestor of it). So:
   - **`818845ea` + the HIP VMM commit (`3980a5ce`, cherry-picks cleanly) is the re-pin target.**
   - It still needs the fork's own Qwen3.6 layer carried across: the geometry
     (`include/strata/core/model_geometry.hpp`, 262 lines, and `qsa_shapes.hpp`, 30) with its
     qwen35moe branch and `has_ple`, and the CLI's **PLE-optional** logic — upstream requires a PLE
     table (the second GGUF shard) and this box's model is a single file without one.
   - The HIP fixes that postdate it (the first-window verify hang `86d10ed8`, the queue priming
     `f05725c3`) are for a tree that has the priming at all; `f05725c3` is moot here (no priming
     before it, and the R9700 measurement in its own message says priming *hurts* a two-queue
     runtime — 681-753 against 1188-1238 tok/s — which is what this box has).

## What the elastic K/V is worth here, honestly

Upstream's own numbers (docs/AMD_HIP.md at 0.1.47, on an R9700): the decode +2.3 % (96.3 → 98.5
tok/s) and, at a `--max-context` the default engine cannot start at all, `--kv-grow` starts. The
mechanism is *"the K/V takes VRAM as the context grows, the expert cache holds the rest"* — which is
this kit's own **adaptive KV** idea (`arena/DESIGN.md` Phase 2), and the record already priced the
dynamic-arena version of it at **+2-3 %** over the correct static comparator and rejected the
runtime machinery (Event 16).

On this card the 128k case does not become reachable by it: the 35B's K/V at 128k (q4_0, ~1.2 GB)
plus the model plus the arena is over 8 GiB whatever the order. What it can buy is the *dynamic
re-trade* — a bigger arena at a shallow context, a smaller one at depth — which is the +2-3 % the
record already measured. **And this card qualifies for the feature at all**: the gate is one device
attribute, and the 5600M answers it (`vmm_probe.cpp`: `VMM supported=1`), so it is the engine's
version, not the card's, that was eight versions behind.

## So the plan is

| instead of | do |
|---|---|
| swapping the tree | backport the **elastic K/V + the HIP VMM** into the fork's working tree (0.1.39 + the Qwen3.6 port), where the 35B runs today |
| the RDNA1 prompt attention re-hang | keep it: it is on the **general path**, which is the path this box uses. The new q36 path has its own FP16 split-K attention and is not adopted until the trellis down lands (or the model is requantized) |
| porting upstream's trellis codebook staging | **do not**: upstream measured it 10-20 % *slower* for the single-matrix mmvq path at 3-8 columns, exactly the range the fork's Vulkan IQ2_S kernel is gated on |

## The one upstream idea that does pay here, and it is on the llama.cpp side

Upstream 0.1.47's `STRATA_B6_MMVQ_ROWS` (the B6X formats, q6_K: *"row chunks per block so the
staged codebook is paid once per several rows"*) is the same lever the 35B's **decode** needs: the
decode is dominated by the q6_K dense matvecs (58.5 ms of a 64.9 ms token, at 145-183 GB/s against
the card's 390 GB/s ceiling), and the fork's Vulkan backend already parameterises the rows per
workgroup (`rm_stdq_int` / `rm_kq_int` / `rm_iq_int` in `ggml-vulkan.cpp`) — the 35B's q6_K int8
matvec runs **one row per workgroup** today. That is a one-line change plus a measurement, on the
side that actually costs this box its time.
