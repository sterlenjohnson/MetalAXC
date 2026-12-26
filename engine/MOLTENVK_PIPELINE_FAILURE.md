# Intermittent Vulkan pipeline-creation failure (MoltenVK)

Status: mitigated (retry), not root-caused. Patch: `engine/macos-moltenvk-pipeline-retry.patch`.

## Symptom

The 35B MoE model dies mid-generation with:

```text
ggml_vulkan: compute pipeline creation failed for matmul_id_subgroup_iq2_s_f32_f16acc_aligned_0:
               vk::Device::createComputePipeline: ErrorInitializationFailed
srv  update_slots: decode() failed: vk::Device::createComputePipeline: ErrorInitializationFailed
Error: decode() failed: vk::Device::createComputePipeline: ErrorInitializationFailed
```

First observed with:

```sh
llama-cli -m Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf --device Vulkan0 -ngl 99 -ncmoe 26 \
          -c 2048 -b 512 -ub 512 -fa 0 -t 8 -n 8 -p "The capital of France is" --temp 0
```

`matmul_id_subgroup_iq2_s_*` is the expert `MUL_MAT_ID` kernel for IQ2_S tensors. The
`_aligned_0` suffix is tile 0's 16-byte-aligned variant (specialization constant `ALIGNED=1`).

## Why it aborts the whole decode

This tree compiles Vulkan pipelines **lazily, on first use** (`ggml_vk_create_pipeline`
only records a declaration; `ggml_vk_load_shaders(device, requested)` does the
`vkCreateComputePipeline`). The failure therefore lands in the middle of generation, and
`ggml_vk_create_pipeline_func` rethrows, so `decode()` fails fatally. One transient driver
hiccup costs the whole request.

## What the evidence says

- **Not deterministic.** The exact failing command was rerun twice afterwards and decoded
  normally, with no pipeline message at all.
- **Not the argument buffers.** `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` was set on the
  failing run only; reruns with the default (and with `=0`) both work.
- **Not VRAM pressure, as far as it can be tested.** A standalone repro (`MUL_MAT_ID`,
  IQ2_S `[2048, 512, 256]`, `n_used=8`, token counts 1…1024) compiles and runs the same
  pipeline fine, including with 6.6 GiB of VRAM deliberately held (of ~7.8 GiB free).
- **Not the shape.** The repro mirrors the real expert op (`k=2048, m=512, n_mats=256,
  n_used=8`) and never reproduces it.

Remaining plausible cause: a Metal compiler hiccup, or `vkCreateComputePipeline` racing
with in-flight GPU work at first use.

## Fix

`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, pipeline creation is now retried instead of
failing on the first error:

1. Up to 3 attempts (override with `GGML_VK_PIPELINE_RETRIES`).
2. Between attempts the device is idled (`vkDeviceWaitIdle`) and the code backs off
   200 ms × attempt, so in-flight work and transient allocations are released first.
3. If every attempt fails, the original exception is rethrown with the attempt count in
   the message — behaviour degrades to today's, with a clearer log.

A test hook, `GGML_VK_FAIL_PIPELINE=<substring>`, forces creation failure for pipelines
whose name contains the substring, so the retry path can be exercised on demand without
waiting for a flaky driver.

### Verification

- Forced failure (`GGML_VK_FAIL_PIPELINE=matmul_id_subgroup_iq2_s_f32_f16acc_aligned_0`,
  `GGML_VK_PIPELINE_RETRIES=2`): logs `attempt 1/2 … retrying`, then `after 2 attempts`, as expected.
- Normal path: IQ2_S `MUL_MAT_ID` repro, 82 shapes, all `GGML_STATUS_SUCCESS`, zero retries.
- 35B smoke with the original failing flags: decodes, no pipeline failures.
- No performance change: OLMoE Q4_K_M `-p 512 -n 64 -r 2` measures 95.6 prompt / 18.7
  generation tok/s both with and without the patch (a pristine `ggml-vulkan.cpp` rebuild
  was benchmarked for the A/B).

## Rejected

**Falling back to the tile's unaligned variant when the aligned one fails to compile.**
Implemented, functionally correct under the forced-failure test (every shape still
computed correct results), but it requires compiling at selection time instead of dispatch
time and silently changes the kernel actually used. It was dropped because the failure
cannot be reproduced on demand, so the fallback could not be validated against the real
event — and the retry alone already covers the transient case.

## Measurement note

Several earlier macOS numbers in this repo's history are not comparable to today's runs.
OLMoE Q4_K_M on AC power currently measures ~95 prompt / ~19 generation tok/s at
`-p 512 -n 64 -b 512 -ub 512 -fa 0 -t 8`, which matches the recorded macOS baselines in
`engine/RESULTS.md`. A 719 prompt / 64 generation tok/s run recorded earlier in the same
session was an outlier and should not be used as a baseline.

## Reapplying

The patch applies to `/Users/sterlenjohnson/Projects/llama.cpp` on branch
`moe-cache-vulkan-5600m`:

```sh
cd /Users/sterlenjohnson/Projects/llama.cpp
git apply /Users/sterlenjohnson/Projects/Intel-Mac-llama/engine/macos-moltenvk-pipeline-retry.patch
cmake --build build-moe-vulkan --target ggml-vulkan -j8
```
