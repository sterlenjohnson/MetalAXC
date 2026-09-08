# llama.cpp speed optimization research for this Intel Mac

## Scope

This applies to the official Prism branch at commit `9ca265a57f85f2117942490f421f64a226dd9847`, built as a separate Vulkan/MoltenVK tree at `$HOME/llama.cpp/build-prism-vulkan`.

The AMD Radeon Pro 5600M is exposed as `Vulkan0`. The Vulkan device reports no matrix cores and no accelerated integer-dot-product capability, so CUDA/ROCm tuning advice does not transfer directly.

## Validated baseline

For pure model-weight Vulkan placement:

```text
--device Vulkan0 -ngl 99 -sm none -mg 0
--no-host -ot token_embd.weight=Vulkan0
-t 8 -tb 8 -b 128 -ub 128 -fa off
```

The tensor override is needed because the current model loader intentionally assigns the input layer to the CPU by default (`src/llama-model.cpp`). The large `token_embd.weight` makes that placement measurable on this Mac.

Validated pure-Vulkan single-sequence results at `p128/n32` from the earlier baseline:

| Model | Prompt tok/s | Generation tok/s |
|---|---:|---:|
| Bonsai 8B Q1_0 | 16.33 | 39.09 |
| Ternary Bonsai 27B Q2_0 | 4.00 | 10.58 |
| Gemma 4 12B QAT | 10.64 | 17.76 |

## Flags worth using

### High-confidence defaults

- `--device Vulkan0 -ngl 99 -sm none -mg 0`: select only the Radeon and offload all layers.
- `--no-host -ot token_embd.weight=Vulkan0`: use this for a strict pure-GPU placement/memory test. Recent Bonsai 1.7B A/B runs were faster when `--no-host` was omitted, so it is not a universal speed setting; test both when the model fits.
- `-t 8 -tb 8`: best measured CPU-thread setting on this eight-core Intel CPU. More threads add heat and did not improve generation.
- `-b 128 -ub 128`: safe interactive setting. A recent FA-off `p1024` sweep saw `ub96` reach 70.80 tok/s versus 66.56 at `ub128`, but the advantage was thermally unstable; retest `ub96` after cooldown before changing the default.
- `-fa off` with the normal F16 KV cache: the reliable single-request profile on this Radeon/MoltenVK path.
- `--fit off` after manually confirming that the model fits: avoids startup probing; it does not change steady-state kernels.
- Keep `--repack`, `--op-offload`, and KV offload enabled. Do not use `--no-kv-offload`: it moves the KV cache off the GPU and violates the pure-Vulkan profile.

### Conditional options

- `--parallel 2` or `4` plus `--kv-unified`: for concurrent requests only. This improves aggregate throughput, not single-request latency.
- `--cache-type-k q8_0 --cache-type-v q8_0`: useful when context/parallel KV memory is the constraint. In this Prism Vulkan build, quantized V cache requires `-fa on`; it is not the default single-request speed profile.
- `--cache-reuse N` can help repeated Pi system/tool prompts. It benefits prompt reuse, not raw generation kernels.
- Keep `--mmap` enabled. Disabling it makes loading slower and is not a generation optimization. `--mlock` can reduce page faults but is risky with 16 GB RAM.
- Keep `--swa-full` off unless a model-specific test shows a benefit; it increases KV memory.

## Flags tested or rejected

### Device-local Vulkan memory

`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` forces device-local Vulkan allocations; this is separate from llama.cpp's `--no-host` model-buffer option. It was slower on this MoltenVK dGPU:

| Configuration | Prompt tok/s | Generation tok/s |
|---|---:|---:|
| Default memory selection | 10.64 | 17.76 |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | 9.42 | 15.07 |

Leave it unset. The default host-visible video-memory path is beneficial on this Mac.

### Flash Attention and partial KV quantization

- Normal F16 KV: keep it off for Llama/Gemma speed. Earlier Gemma testing showed generation falling from about 18.8 to 9.6 tok/s with Flash Attention enabled; the 2026-08-10 MoltenVK 1.4.2 recheck confirmed the same direction. The same recheck found FA on about 60% slower for Q1_0 Bonsai 8B but about 22% faster for Q2_0 Ternary Bonsai 27B, so FA performance is model/kernel-shape dependent. See [RESULTS.md](RESULTS.md) for the current A/B rows.
- Q8 K with F16 V is accepted with `-fa off`, but it was slower in a controlled Gemma test: 9.58 prompt / 11.25 generation tok/s versus the F16-K/F16-V baseline of 10.64 / 17.76. The 2026-08-10 recheck measured Q8 K/F16 V at 10.6847 prompt / 11.8543 generation tok/s with FA off and 10.7114 / 9.6611 with FA on. A Jinja smoke produced coherent thought text, so this is a memory option, not a speed option.
- Q8 V cache: Flash Attention is required by this Prism build. `q8_0/q8_0 -fa off` emitted `V cache quantization requires flash_attn` and then hit a branch-level crash. Use `-fa on` only with the Q8-KV profile and a correctness smoke test.

### Other Vulkan environment switches

The current Vulkan source has `GGML_VK_DISABLE_GRAPH_OPTIMIZE`, `GGML_VK_DISABLE_FUSION`, `GGML_VK_DISABLE_F16`, `GGML_VK_DISABLE_ASYNC`, `GGML_VK_FORCE_MMVQ`, `GGML_VK_DISABLE_MMVQ`, and `GGML_VK_ALLOW_GRAPHICS_QUEUE`. These are diagnostics/workarounds, not safe generic speed knobs:

- Do not disable graph optimization, fusion, F16, or async execution in production.
- Do not force MMVQ or a graphics queue without a model-specific benchmark; the backend already selects paths by device/vendor/shape.
- `GGML_VK_PREFER_HOST_MEMORY=1` and `GGML_VK_ALLOW_SYSMEM_FALLBACK=1` are memory fallbacks, not speed settings.
- `GGML_VK_VISIBLE_DEVICES=0` only hides other GPUs; it is useful for deterministic selection, not faster kernels.

## Build-level findings

- `GGML_VULKAN=ON`, `GGML_METAL=OFF`, Release, `GGML_NATIVE=ON`, Accelerate/BLAS are appropriate for this Mac.
- BLAS and OpenMP mainly affect CPU work and larger prompt batches; they are unlikely to improve steady-state GPU token generation. Keep BLAS for prompt processing, but do not expect it to fix decode speed.
- LTO/IPO may reduce CPU dispatch overhead, but GPU kernels dominate these measurements. It is a low-priority A/B build, not a justified default patch.
- Do not mix Prism GGML libraries with stock llama.cpp. Keep the separate `build-prism-vulkan` tree.

## Latest Bonsai 1.7B optimization findings (2026-08-15)

Targeted Prism Vulkan tests on AMD `Vulkan0` found:

- F16/F16 KV remained fastest at cached depth 4096: 39.60 tok/s versus 19.97 for Q8-K/F16-V, 15.87 for F16-K/Q8-V, and 17.86 for Q8/Q8.
- The earlier F16/F16 `FA on` rows were not measuring the Vulkan Flash Attention shader on this Apple/AMD build: the backend's conservative `__APPLE__` gate disabled subgroup shuffle, so `GGML_OP_FLASH_ATTN_EXT` was rejected and the graph fell back. Those rows must not be used as Vulkan FA kernel comparisons.
- With the new opt-in `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1`, actual Vulkan FA timing became visible. At `n_depth=4096`, F16/F16, `p512/n2`, one cooled sample measured FA off at 70.89/32.79 prompt/generation tok/s versus actual FA on at 55.06/25.53 tok/s. This confirms the real FA path is slower in this shape, while avoiding the previous fallback comparison.
- `GGML_VK_FA_DECODE_SPLIT_K=1/2/4` produced no repeatable gain over the default heuristic. Keep the control opt-in.
- `GGML_VK_FA_SPLIT_K_NARROW_BARRIER=1` also produced no repeatable gain versus the full barrier: depth-4096 medians were 45.99 versus 46.09 tok/s, and depth-8192 means were 36.21 versus 36.15 tok/s. Keep this barrier experiment opt-in.
- `GGML_VK_FA_DISABLE_SUBGROUPS=1` reduced `p1024` prompt speed from 66.68 to 57.22 tok/s. Keep subgroup-32 enabled.
- A same-process FA-off microbatch sweep measured `ub96=70.80`, `ub112=61.97`, and `ub128=66.56` tok/s at `p1024`; `ub96` is a candidate, not yet a stable default.
- Omitting `--no-host` was faster in the latest A/B runs, while `--no-host -ot token_embd.weight=Vulkan0` remains the strict-placement configuration. Do not conflate placement correctness with speed.
- An opt-in AMD/MoltenVK single-submit decode mode (`GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1`) reduced intermediate queue submissions for one-row graphs. A five-repeat A/B measured 58.42 versus 57.18 tok/s (+2.2%) including the first sample; excluding the first sample, the means were 64.03 versus 62.50 tok/s (+2.4%). Prompt throughput was effectively unchanged (71.06 versus 71.33 tok/s). Keep it opt-in pending more models and contexts; do not make it a default yet.
- Follow-up non-FA investigation found no additional safe toggle: MMVQ is unavailable for Q2_0 on this device, device-local memory was previously slower, and the AMD/MoltenVK large-DMMV experiment reduced generation from 47.19 to 41.87 tok/s in its two-repeat trial. The remaining F16 attention mat-vec hotspot uses the conservative shared-memory reduction path; re-enabling subgroup arithmetic is not justified because of MoltenVK/AMD correctness risk. A custom four-row DMMV shader remains a high-risk research prototype, not a default candidate.

The actual FA path is now instrumented: `GGML_VK_FA_TIMING=1` uses a separate Vulkan timestamp query pool and reports main/reduction dispatches without disturbing `GGML_VK_PERF_LOGGER`. The AMD/MoltenVK subgroup opt-in is scoped to FA support/tuning; the global device capability remains conservative for non-FA shaders. More split-K heuristics or subgroup disabling are not justified by current measurements, and the FA opt-in remains pending broader correctness testing.

## Useful source-level changes

### 1. MoltenVK AMD Qwen3.5/Gated Delta Net fix

The unpatched Prism Vulkan build produced deterministic gibberish for the Qwen3.5-family Ornith model, while CPU output was coherent. The successful local fix is in `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp`: the shared-memory Gated Delta Net path now uses `gl_LocalInvocationID.x` for lane/column addressing instead of `gl_SubgroupInvocationID`. On this MoltenVK AMD device, the local-ID path avoided the corrupt subgroup-ID translation.

After rebuilding the generated shaders, `-c 32768 -ctk q8_0 -ctv q8_0 -fa on` passed two pure-Vulkan smokes and reached 23.28 generation tok/s. This is a targeted Prism/MoltenVK workaround, not yet a general upstream guarantee. Keep the patch paired with deterministic English/code smoke tests; do not revert it while using Ornith.

The related upstream Gated Delta Net state-layout change and the MoltenVK scalar Flash Attention subgroup workaround were tested separately/combined but did not fix this case by themselves. The local patch is intentionally narrower than changing the recurrent state layout.

### 2. Make input placement an explicit policy

`src/llama-model.cpp` currently contains:

```cpp
// there is very little benefit to offloading the input layer, so always keep it on the CPU
pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };
```

A small upstream-quality change would add an opt-in `--gpu-input`/`--offload-input` parameter, or select the first GPU buffer when the device supports `GGML_OP_GET_ROWS`. That would make the current `-ot token_embd.weight=Vulkan0` workaround unnecessary. It must remain opt-in or model-tested: pure placement is required for the no-model-CPU-fallback profile, but input offload is not universally faster.

### 3. Profile MoltenVK AMD fused kernels before changing them

The Vulkan backend deliberately avoids some subgroup arithmetic/fusion paths on Apple devices because of RDNA1/MoltenVK correctness history. Re-enabling those paths without a backend-op test can recreate gibberish or command-buffer failures. A safe patch would:

1. add a MoltenVK/AMD capability gate;
2. benchmark fused and unfused RMS/attention paths separately;
3. run deterministic short completions for every affected quantization type;
4. retain the conservative path on failure.

This is the most plausible code-level route to better decode speed, but it needs upstream MoltenVK-specific validation rather than a blind flag change.

### 4. Investigate prompt-only regressions separately

Upstream reports have identified MoltenVK prompt-processing regressions while decode can remain comparatively stable. A patch should be bisected against the Prism base and measured with separate `p128`/`p1024` and `n32` cases; changing decode kernels based on a prompt regression risks making generation worse. Flash-attention failures on Mac AMD also need an isolated fix and must not be conflated with ordinary F16 KV.

### 5. Preserve the tested memory policy

A source-level allocator change should not force device-local memory on this Mac: the controlled test above was slower. Keep host-visible video memory available for the default Vulkan allocator and use staging/device-local policy only when a backend capability test shows a benefit.

## Next bounded experiments

Run one-variable, cooled tests rather than changing several flags at once:

1. `-t 4,8,12,16` and `-b 64,128,256` with the same `p128/n32` workload.
2. `--cpu-mask`/`--cpu-strict` versus the default if CPU orchestration is measurable; pinning can also increase heat.
3. `--poll 0,50,100` and `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` versus the default/`GGML_VK_DISABLE_ASYNC=1`; retain a change only if it improves repeated runs and smoke correctness. A first sequential poll sweep was thermally confounded, so it is not a recommendation.
4. A source bisect for MoltenVK prompt/decode regressions, with thermals and exact commit recorded.

## References

- [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- [llama-bench documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
- [server/runtime options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [upstream multi-GPU/device guidance](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
- [MoltenVK/RDNA1 correctness issue #15846](https://github.com/ggml-org/llama.cpp/issues/15846)
- [MoltenVK prompt-performance discussion #19781](https://github.com/ggml-org/llama.cpp/discussions/19781)
- [Mac AMD Flash Attention issue #13450](https://github.com/ggml-org/llama.cpp/issues/13450)
