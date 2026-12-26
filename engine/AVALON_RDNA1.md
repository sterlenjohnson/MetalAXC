# Avalon on the Radeon Pro 5600M (gfx1011, RDNA1)

Source: github.com/freriadoc/Avalon @ d727ccf63. Patch: `AVALON_RDNA1.patch` (one hunk, `fattn-common.cuh`).

## What works (measured 2026-10-31, Fedora 44, ROCm 7.1.1 from the distro)
OLMoE-1B-7B Q4_K_M, `-ngl 99 -c 2048`, loopback: ~97 tok/s decode, ~125 tok/s prompt eval, flash attention on or off.

## Recipe
    R=/usr/lib64/rocm
    cmake -S . -B build-gfx1010 -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1010 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=$R/llvm/bin/amdclang -DCMAKE_CXX_COMPILER=$R/llvm/bin/amdclang++ \
      -DCMAKE_PREFIX_PATH="/usr;$R" -DLLAMA_CURL=OFF
    cmake --build build-gfx1010 -j6 --target llama-server
    HSA_OVERRIDE_GFX_VERSION=10.1.0 ./build-gfx1010/bin/llama-server -m MODEL.gguf -ngl 99 ...

Packages: hipcc rocm-clang rocm-hip-devel rocminfo rocm-comgr hipblas-devel rocblas-devel hipblas-common-devel
rocm-cmake rocprim-devel hipcub-devel rocthrust-devel.

## Why gfx1010 with an override, not gfx1011
- Fedora's rocBLAS ships Tensile kernels for gfx1010 and gfx1030 but not gfx1011; a native gfx1011 build dies on the first rocBLAS call.
- gfx1010 code is a subset of gfx1011's ISA, so it is safe to run on the 5600M.
- **Do not use gfx1030 + HSA_OVERRIDE_GFX_VERSION=10.3.0.** It put llama-server into uninterruptible D state in the amdgpu driver and needed a reboot.

## The patch
The HIP runtime reports 0 blocks/SM for the flash-attention tile kernel on RDNA1 although the launch is valid
(256 threads, 33 KiB LDS, 256 VGPRs, 2000 B local spill), which tripped `GGML_ASSERT(max_blocks_per_sm > 0)`.
The patch floors it at 1 on HIP + RDNA1.

## Not done
- The Avalon model (Qwen3.8-Flash-Next 125B, ~89 GiB, 64 GB RAM) cannot run on this machine; expert-cache paths were not exercised.
- `install.sh` still refuses non-RDNA3 GPUs.
- Only one prompt was compared for fa on vs off.

## Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS (14 GB) on the same build (2026-10-31)
`-ngl 99 -c 4096 -fa on`, HSA_OVERRIDE_GFX_VERSION=10.1.0, one 96-token prompt, temperature 0:

| experts                          | decode tok/s |
|----------------------------------|--------------|
| all on CPU (`-cmoe`)             | 20.8         |
| `-ncmoe 29` (11 layers on GPU)   | 26.4         |
| `-ncmoe 24`                      | 26.4 - 27.1  |
| `-ncmoe 20`                      | 27.7 - 27.9  |

`--moe-cache on` aborts: `MUL_MAT_ID with host weights outside a hosted MoE block (ffn_moe_gate-0)`.
Avalon's expert cache is written for its own model's graph and dimensions, so it does not apply to Qwen3.6-35B.
Not yet probed: ncmoe below 20 (where VRAM runs out), prompt-eval scaling, MTP speculative decoding.

## Qwen3.6-35B follow-up: why the expert cache cannot win on the 5600M

Findings (Avalon d727ccf63, gfx1010 build, `HSA_OVERRIDE_GFX_VERSION=10.1.0`, IQ3_XXS 35B-A3B):

- `--moe-cache on` aborted with "MUL_MAT_ID with host weights outside a hosted MoE block" because the cache's
  minimum expert size defaults to 512 KiB and this model's experts are ~335 KB (IQ2_S gate/up), so no pool was created
  ("accepted 0"). `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=128` fixes that.
- The hosted block then asserts in the fused q8 up/gate kernel (`mmvq.cu`, `mul_mat_vec_q_moe_entries_launch`).
  `GGML_CUDA_MOE_Q8_FUSED=0` avoids it.
- With both set the cache runs, but it is slower than no cache and unstable:

| config | decode tok/s |
|---|---|
| `-cmoe --moe-cache on` (both env set) | 19.7 (128 tokens) |
| `-ncmoe 40 --moe-cache on` | ~20, then stalled after ~100 tokens |
| `-ncmoe 30 --moe-cache on` | hung in prefill (1 thread at 100 % CPU) |
| `-ncmoe 20 --moe-cache off` | 27.6 |
| `-ncmoe 26 --moe-cache off` | 26.1 |
| `-ncmoe 26 --spec-type draft-mtp --spec-draft-n-max 2` | 13.0 (draft acceptance 4 %) |

Conclusion: best Avalon-HIP config is `-ncmoe 20 --moe-cache off -fa on -t 8` at ~27.6 tok/s, still below the repo's
Vulkan best (29-31). MTP drafting is a net loss on the MoE (also noted in `linux/AGENT_SUMMARY.md`). `-ncmoe 20` with an
MTP context runs out of VRAM.
