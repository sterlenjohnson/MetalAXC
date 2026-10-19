# strata-vulkan — the port, kernel by kernel

The CUDA→Vulkan research (engine/CUDA_TO_VULKAN_RESEARCH.md) concluded that the port surface is not
the 298 `.cu` kernels but the 234 functions the rest of the engine actually calls, and that the first
thing worth porting is the decode-time expert matvec, because that is the whole token loop's cost on
a bandwidth-bound box.  This directory is that port, started at the hot end.

## What is ported

| Kernel | Source (UnbiasedStrata) | Shader | State |
| --- | --- | --- | --- |
| Q8_1 activation quantize | `src/kernels/cuda/native_mmvq.cu :: native_quantize_q8_1_kernel` | `shaders/quantize_q8_1.comp` | ported, verified |
| Q4_K MMVQ (batch-1 GEMV) | `native_q4_k_mmvq_kernel` + `q4_q8_dot` + `q4_q8_dot_impl` | `shaders/mmvq_q4_k.comp` | ported, verified (see `RESULTS.txt`) |

Q4_K is not a random starting point: the 35B this machine runs (`UD-Q4_K_XL`) keeps **gate and up
projections of every expert in Q4_K**, and those are the weights the token loop reads.  Q5_K (the
down projections, same file), Q6_K, and the IQ family follow the same shape and are next.

## How the port stays faithful

The port is a transcription, not a redesign:

* `__dp4a` → `dotPacked4x8EXT` (`GL_EXT_integer_dot_product`), the same 4x8 packed signed dot.
* CUDA's `warp_max`/`warp_sum` → `subgroupMax`/`subgroupAdd`, with the subgroup **pinned to 32 lanes**
  at pipeline creation (`VK_EXT_subgroup_size_control`).  RADV's default wave64 would reduce the
  quantizer over 64 elements and quantize against the wrong `amax`, so the device is refused rather
  than run at the wrong width.
* The workgroup is CUDA's launch shape (`local_size_x = WARP = 32`, `local_size_y = WARPS = 4`), and
  `tid = WARP * threadIdx.y + threadIdx.x` reproduces CUDA's flattened thread id — every index
  expression in the shader is the CUDA one, unmodified.
* Block layouts are byte-for-byte the engine's (`Q4KBlock` = 144 B, `Q81Block` = 36 B).

Two deliberate differences, neither numerical:

1. The Q8_1 activation buffer is split into a dense `uint ds[]` (one word per 32 elements) and a dense
   `int8 qs[]`, and the shader packs four bytes into the int32 word the dot needs.  The word is bit
   for bit CUDA's; only the instruction count differs, and it is on the small side of the traffic.
2. The cross-warp reduction is `subgroupAdd` instead of CUDA's shared-memory + `warp_sum`.  Same sum,
   different floating-point order — which is why parity is a tolerance, exactly as the engine's own
   `iq_parity.cpp` states for this dot ("a few 1e-3 relative", not bitwise).

## Verified against what

The engine validates its MMVQ kernels against a **dequantized float reference of the same raw blocks**
(`src/kernels/iq_parity.cpp`, fixtures from generated raw block bytes).  This port is checked the same
way, and does not need a CUDA machine in the loop:

    python3 tools/gen_fixture.py --out fixtures --rows 640 --cols 2560
    build/mmvq_parity fixtures

`tools/gen_fixture.py` writes raw Q4_K block bytes, the f32 matrix those blocks dequantize to
(a transcription of ggml's `dequantize_row_q4_K` + `get_scale_min_k4`), and the activation vector.

Pass criteria:

* **quantizer — exact.** The Q8_1 block scale `fp16(amax/127)` and all 32 quantized bytes must match a
  bit-for-bit reference. This is integer arithmetic, so no tolerance is involved; the fp16 warp sum is
  the only field compared loosely, because the shader reduces over the subgroup and the reference adds
  in order.
* **dot — the activation rounding.** Every row must land inside the error the Q8_1 format itself
  forces: `sum_i |x_i - fp16(d_b) q8_i| |w_i|`, computed per row from the quantized activations. That
  is the engine's own criterion ("within the activation rounding"), and it is a real gate rather than a
  flat relative tolerance - a wrong kernel's error has nothing to do with the activation scale, so it
  misses by orders of magnitude (with the barrier missing, the kernel returned zeros against a nonzero
  reference, hundreds of times the envelope rather than a shade over it).
  The aggregate relative error is printed too, but always against the same fixture's rounding floor,
  because on its own it is not comparable between fixtures: with `x ~ N(0,1)` the dot is a random walk
  while the rounding is ~1% per element, so an aggregate of 4.6e-3 here *is* the floor (0.026x of it),
  not headroom.

Measured results for both fixtures and for the kernel with its weights in VRAM and in GTT are recorded
in `RESULTS.txt`.

## Bandwidth

    build/mmvq_parity fixtures --bench 200          # weights in VRAM
    build/mmvq_parity fixtures --bench 200 --gtt    # weights in GTT (host-visible)

Both numbers matter on this target.  The research document's ceiling argument for the 5600M is about
which memory the weights come from, so the runner reports the same kernel with the weights in each,
plus the MiB moved per token-step, which is what a tok/s figure divides into.

## Build

    sh build.sh

Needs the sysroot at `~/lin_work/sysroot` (glslc + Vulkan headers) or `GLSLC`/`SYSROOT` overrides.

## Two things that will bite anyone porting the next kernel

Both were found the hard way here, and both are properties of the CUDA->Vulkan move rather than of this
kernel, so they cost the same again on Q5_K, Q6_K and the rest:

1. **Every dispatch that consumes another dispatch's writes needs an explicit barrier.** CUDA code runs
   in an in-order stream and gets this for free; Vulkan does not. Without
   `Ctx::dispatch_barrier` between the quantize and MMVQ dispatches, MMVQ read the activation buffer as
   it was *before* the quantizer ran - on a fresh buffer, all zeros - and the port produced zero for
   every row while the Q8_1 check (which read the buffer after a fence) still reported an exact match.
   A fence at the end of the submit is not enough: it orders host-visible results, not dispatch against
   dispatch.
2. **Quantize with the fp32 scale, dot with the fp16 one - and size the error bound accordingly.** The
   engine (like ggml) divides by `amax/127` in fp32 but stores that scale as fp16 and dequantizes with
   the fp16 value, so a per-element activation can land slightly *further* than half a step from the
   fp32 nearest value. A half-step envelope then reports false failures at 1.005x. The exact bound is
   `sum_i |x_i - fp16(d_b) q8_i| |w_i|`, computed from the quantized activations themselves; with that,
   the one-hot probe lands at 0.9998x - which is the useful outcome, because it says the kernel adds no
   error of its own.

## Debugging the port

Two instruments made the failures above findable in one iteration each, and are worth reusing:

* `--debug-dump FILE` has the kernel write each lane's raw operands (word-level: `v`, `u`, the packed
  `sc`/`m`, `d8`, `dm`, the block/lane indices, the per-lane partial and the reduced value) into a
  side buffer. `tools/diff_reads.py` recomputes what a Python transcription of the *same* CUDA kernel
  should have read and diffs field by field, base-2, so a divergence names the field instead of showing
  a tolerance miss. On the failure above it proved every read was correct and moved the search to the
  reduction and the barrier.
* `tools/gen_fixture.py --probe` builds 256 rows where row `e` carries a single unit weight at element
  `e` and the activations are distinct, so `dot[e]` must come back as a function of element `e` alone.
  That maps, element by element, which element each lane/nibble/scale slot actually addresses - the
  fastest way to localize an indexing error in a kernel read from source.

`tools/verify_algorithm.py` is the third: a Python transcription of the CUDA kernel checked against the
dequantized reference. It answers "is my understanding of the algorithm wrong?" separately from "is my
GLSL wrong?", which is the question that decides where to look next.
