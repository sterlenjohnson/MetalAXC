# Strata → MoltenVK proof-of-concept

Answers one question concretely: can any of
[robertkarl/UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata)'s CUDA kernels run,
correctly, through Vulkan/MoltenVK on this machine's AMD Radeon Pro 5600M? Scope and context in
`.scratch/apple-intel-assistant/` session notes; short version below.

## Why not the whole engine

UnbiasedStrata is ~26,000 lines of hand-written CUDA (`src/kernels/cuda/`, `src/prefill/`,
`src/core/`) — its own fused-MoE GEMM, flash attention, gated-delta-net recurrence, IQ-quant
dequantizers, router, RoPE, samplers. Its existing AMD path (`STRATA_ENABLE_HIP`) only works because
HIP is *source-compatible* C++ with CUDA (`__global__`, `threadIdx`, `cudaMalloc` all exist under HIP
too, via `include/strata/platform/hip_compat/` header shims) — the same `.cu` files compile unmodified.
Vulkan has no such shim: it's SPIR-V/GLSL, a different language, with no `threadIdx` or warp-shuffle
built-ins. Porting the whole engine means hand-translating every kernel; the hottest one
(`src/prefill/moe_fused.cu`) is gated to `sm_80+` and built entirely on `mma.sync` int8 tensor-core
PTX, which has no Vulkan equivalent at all on this hardware. Not a session-sized task — see the main
conversation for the full breakdown.

## What was actually ported and proven here

`src/kernels/cuda/s2_gemv.cu` (`s2_gemv_kernel`) — Strata's own **Phase-2 "naive" reference** GEMV for
its S2/Q2_0 2-bit expert-weight format: one thread per output row, on-the-fly dequant
(`code {0,1,2,3} -> symbol {-1,0,+1,+2}, v = (code-1)*d`), scalar FP32 accumulation. No warp shuffles,
no tensor cores, no `cp.async` — genuinely portable, and it's the real decode-time (GEMV = batch-1)
expert path, not a toy.

- [`s2_gemv.comp`](s2_gemv.comp) — the GLSL compute shader port. Same loop order, same dequant math.
  Activations are `float16_t` (bit-identical reinterpretation of the CUDA kernel's `uint16_t`, via
  `GL_EXT_shader_16bit_storage`); weight codes are exposed as packed `uint32` words (4 bytes each)
  instead of `uint8_t`, since sub-byte storage buffers need a separate extension this port doesn't
  need — byte extraction in the shader reconstructs the identical bytes.
- [`main.cpp`](main.cpp) — a standalone Vulkan harness. Test vectors, the CPU reference
  (`fp16_to_fp32` + `dequantize_q2_0`), and the tolerance methodology are **reproduced verbatim from
  Strata's own** `src/kernels/s2_gemv_parity.cpp` / `include/strata/artifact/dequant.hpp` — this
  compares against the same thing Strata's own CUDA parity test compares against, not a reference
  invented for this port.

## Result

```
Vulkan device: AMD Radeon Pro 5600M
Vulkan device: Intel(R) UHD Graphics 630
Using: AMD Radeon Pro 5600M
s2_gemv (Vulkan/MoltenVK port): n_in 2560, n_out 640, 0 rows over tolerance, worst rel 0.000e+00 (tol 1.0e-05)
  PASS: Vulkan dispatch on AMD Radeon Pro 5600M agrees with the CPU reference (Strata's own
  dequant_q2_0 + fp16_to_fp32, same accumulation order as the CUDA kernel)
```

Exact match (not just within tolerance), at the real engine shapes (`n_in=2560`, `n_out=640` — the
real `n_embd` / expert intermediate width per Strata's own parity test), and re-confirmed at two other
shapes (`5120×1280`, `128×37`, the latter deliberately not a multiple of the 128-wide workgroup to
exercise the bounds check). Runs through the system MoltenVK ICD
(`/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json`), needing `VK_KHR_portability_enumeration` at the
instance level and `VK_KHR_portability_subset` at the device level — both standard MoltenVK
requirements, not specific to this kernel.

**This is a correctness check, not a benchmark.** Buffers are `HOST_VISIBLE|HOST_COHERENT` and there's
a single dispatch — no streaming, no batching, no attempt at the throughput the real engine would need.
It proves the mechanism (Strata's 2-bit dequant-and-accumulate, on this exact GPU, via Vulkan) is
sound, not that a full port would be fast.

## Build & run

```bash
cd engine/strata-moltenvk-poc
glslc --target-env=vulkan1.2 -O s2_gemv.comp -o s2_gemv.spv
clang++ -std=c++17 -O2 \
  -I/usr/local/Cellar/vulkan-headers/1.4.357.0/include \
  main.cpp -L/usr/local/lib -lvulkan \
  -o s2_gemv_poc
./s2_gemv_poc                       # default shapes, n_in=2560 n_out=640
./s2_gemv_poc --n-in 128 --n-out 37 --tol 1e-5
```
