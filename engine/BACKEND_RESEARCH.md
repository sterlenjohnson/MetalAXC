# ROCm and Vulkan research for this Intel Mac

## Hardware and local checks

The machine is an Intel `MacBookPro16,4` with an AMD Radeon Pro 5600M (8 GB) and macOS x86_64.

Local checks found:

- No `rocminfo`, `hipcc`, `hipconfig`, or `rocm-smi` executable.
- No Homebrew ROCm/HIP runtime was installed.
- Earlier checks used `molten-vk 1.4.1`; the 2026-08-10 recheck used `molten-vk 1.4.2` at `/usr/local/opt/molten-vk`.
- With the MoltenVK ICD selected explicitly, `vulkaninfo` reported AMD `subgroupSize = 32` and `minSubgroupSize = maxSubgroupSize = 32`.
- llama.cpp's Vulkan build enumerates both `Vulkan0: AMD Radeon Pro 5600M` and `Vulkan1: Intel UHD Graphics 630` through MoltenVK.
- A no-build CMake probe with `-DGGML_HIP=ON` fails because CMake cannot find a HIP root directory; it does not produce a usable ROCm build.

## ROCm conclusion

ROCm is not a practical backend on this installation:

1. AMD's current ROCm system requirements are for supported Linux distributions. The current compatibility matrix applies to Linux and Windows; macOS is not a supported ROCm host.
2. AMD's supported GPU table does not list the Radeon Pro 5600M. AMD explicitly says an unlisted GPU is not officially supported; community enablement is separate and unsupported.
3. llama.cpp's HIP instructions require ROCm and show Linux/Windows build paths. They do not provide a macOS path.
4. Installing random HIP libraries or forcing an unlisted `gfx` target would not be a meaningful benchmark and could produce invalid results.

A real ROCm comparison would require moving the workload to a supported Linux/Windows AMD system and supported GPU. Boot Camp would not solve the missing macOS ROCm stack, and the 5600M is still absent from the current official support list.

## Vulkan conclusion

Vulkan is usable here, but it is not a native AMD Vulkan driver. Khronos describes MoltenVK as a Vulkan 1.4 implementation built on Apple's Metal framework. It translates SPIR-V to Metal Shading Language and runs Vulkan applications on macOS.

That distinction matters:

- Vulkan avoids llama.cpp's problematic Metal backend paths and has already produced correct, faster output on this Mac.
- Vulkan still ultimately uses Apple's Metal driver through MoltenVK, so it is not independent of the graphics stack.
- The installed MoltenVK ICD and `Vulkan0` AMD device are valid for testing.

One later finding qualifies the first bullet: MoltenVK does not report
`integerDotProduct4x8BitPackedSignedAccelerated`, and llama.cpp folds that flag into its
integer-dot-product capability, so on macOS the int8 `mul_mmq` path is disabled rather than merely
slower. [`CUDA_TO_VULKAN_RESEARCH.md`](CUDA_TO_VULKAN_RESEARCH.md) covers that asymmetry and the rest
of the CUDA→Vulkan picture.

The previously measured mainline Vulkan winner remains the useful historical comparison baseline: 8 threads, batch/ubatch 128, flash attention off, AMD `Vulkan0`. The 2026-08-10 Prism/MoltenVK 1.4.2 recheck also measured FA on and off; keep FA off for Llama/Gemma speed, not because FA is unvalidated.

## Model/backend implications

- Gemma 4 12B QAT runs on the mainline Vulkan build and is the best candidate for a Vulkan benchmark.
- Bonsai 8B uses the Prism-specific `Q1_0` format. The official Prism Vulkan build loads and runs it. Its default placement leaves `token_embd.weight` CPU-mapped; `--no-host -ot token_embd.weight=Vulkan0` puts the embedding on Vulkan as well.
- Ternary Bonsai 27B uses the Prism-specific Q2_0 format. The official Prism Vulkan build loads and runs all 65 layers on Vulkan0 with the same embedding override.
- Gemma 4 12B QAT also runs on the official Prism Vulkan build. Its default placement leaves a 540 MiB CPU-mapped embedding; the override produces a pure model-weight Vulkan run.

## Completed follow-up

Do not install ROCm on this Mac. The official Prism Vulkan comparison is now complete:

- Bonsai 8B Q1_0: 16.33 prompt / 39.09 generation tok/s.
- Ternary Bonsai 27B Q2_0: 4.00 prompt / 10.58 generation tok/s.
- Gemma 4 12B QAT: 10.64 prompt / 17.76 generation tok/s.

All use `Vulkan0`, `-ngl 99`, `-sm none`, `-mg 0`, `--no-host`, and `-ot token_embd.weight=Vulkan0`, with 8 threads, batch/ubatch 128, and flash attention off. Verbose logs reported every model layer on Vulkan0 and a zero-byte CPU compute buffer. CPU still performs tokenization/sampling; Vulkan_Host is staging/output memory, not a model fallback.

Gemma was also tested with `llama-parallel --parallel 2 --sequences 2 --kv-unified -pps --fit off -c 2048 -b 320 -ub 128`. It completed two concurrent requests with `n_ctx=2048`, `n_ctx_seq=2048`, `kv_unified=true`, and a shared 2048-cell KV pool; the context was not split into per-client halves.

A four-way run with `--parallel 4 --sequences 4 --kv-unified`, `--cache-type-k q8_0`, and `--cache-type-v q8_0` also completed on Vulkan. The Q8 KV run requires `-fa on` in this Prism build; `-fa off` is rejected by the V-cache path.

### References

- [AMD ROCm system requirements and supported GPU table](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html)
- [AMD ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
- [llama.cpp backend build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- [Khronos MoltenVK README](https://github.com/KhronosGroup/MoltenVK/blob/main/README.md)
