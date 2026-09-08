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

## Source-level audit of the AMD/MoltenVK subgroup gate (2026-09-08)

Read `ggml/src/ggml-vulkan/ggml-vulkan.cpp` directly in the Prism tree to check whether the conservative AMD/MoltenVK subgroup gate discussed above (`GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS`) is still the right shape, now that MoltenVK 1.4.2 is confirmed to report the correct 32-lane subgroup size. Findings:

- The gate is a compile-time `#ifdef __APPLE__` block (around line 5681) that unconditionally sets `device->subgroup_arithmetic = false` and `device->subgroup_shuffle = false` for **any** AMD device, citing [issue #15846](https://github.com/ggml-org/llama.cpp/issues/15846). It does not check the MoltenVK version or actually probe whether the bug is present — it disables the capability outright regardless of driver version.
- `ggml_vk_fa_subgroup_shuffle_enabled()` is the FA-scoped exception: it re-enables `subgroup_shuffle` for FA specifically when `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` is set. This is exactly the opt-in this repo already validated in the "Actual Vulkan Flash Attention dispatch instrumentation" section above.
- I traced the actual upstream history of this bug via web research: it was originally reintroduced by upstream PR #19625 (which moved scalar FA to `subgroupShuffleXor` reductions), then root-caused and fixed in the driver itself by [KhronosGroup/MoltenVK#2755](https://github.com/KhronosGroup/MoltenVK/pull/2755) — MoltenVK was misreporting `maxSubgroupSize=64` for AMD GPUs when RDNA hardware actually runs 32-wide waves, corrupting any subgroup shuffle/arithmetic through Metal's simdgroup translation. A parallel llama.cpp-side workaround, [PR #23218](https://github.com/ggml-org/llama.cpp/pull/23218), was closed unmerged once the MoltenVK fix landed, with the author confirming: *"Superseded by MoltenVK fix... The fix changes this to 32 (matching RDNA wave32 mode), making subgroup operations work correctly without needing disable_subgroups."* This matches this repo's own 2026-08-10 recheck, which independently found MoltenVK 1.4.2 reports `subgroupSize=32` correctly and produces no garbage output.
- Conclusion: the blanket compile-time disable is now driver-fix-shaped stale on any machine running MoltenVK ≥ the version containing #2755 (this Mac's installed 1.4.2 qualifies). The FA-scoped opt-in already captures the practical benefit for dense-model decode. I checked the other call sites gated by `subgroup_arithmetic`/`subgroup_shuffle`: `fwht` (Fast Walsh-Hadamard Transform) and the `conv2d` collectives path are unused by the text-only GGUFs this repo benchmarks. The `topk` pipeline selection is **not** a dead end, though — `ggml-vulkan.cpp` names explicit fused patterns `topk_moe_early_softmax`/`topk_moe_late_softmax` (around line 507), meaning this same top-k/argsort machinery is how MoE expert routing is implemented, and GPT-OSS (an MoE model this repo already benchmarks) uses it every decode step. With `subgroup_arithmetic`/`subgroup_shuffle` forced off, GPT-OSS's expert routing falls back from the faster `topk_nary_search_f32` pipeline to the plain `topk_argsort_f32` one (see the branch around line 5114). This is an unverified, unbenchmarked hypothesis, not a measured result — I have not isolated how much of GPT-OSS's routing cost this fallback actually costs — but it means the gate is not purely an FA/GDN-only concern and is worth a dedicated A/B once the version-check idea below is prototyped. Separately, the GDN patch this repo carries for Ornith (`gl_LocalInvocationID.x` instead of `gl_SubgroupInvocationID`) is the same fix pattern the upstream PR author independently converged on for the same root cause, which is a good sign it's the correct approach and not a local hack.
- A genuine, cheap follow-up: since the root cause is now understood to be MoltenVK-version-specific rather than permanently broken hardware, a small source patch could replace the blanket `__APPLE__`/AMD disable with a runtime MoltenVK version check (or simply always trust `subgroup_shuffle`/`subgroup_arithmetic` as reported, now that #2755 is upstream in the driver) instead of requiring the opt-in env var. This would need a correctness smoke test on whatever MoltenVK version ships in CI/other users' machines before defaulting it, since older MoltenVK installs without #2755 would regress to garbage output.

## MoE Bonsai availability check (2026-09-08)

Checked Hugging Face for a mixture-of-experts Ternary Bonsai variant before spending benchmark time on it: prism-ml has not shipped one. The `Ternary-Bonsai-27B-gguf` discussions page has an open, unanswered request titled ["MoE models next please!"](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf/discussions/23). The only Bonsai sizes that exist are the dense ternary 1.7B/4B/8B/27B and the 1-bit 8B already in `DOWNLOADS.md` — there is no MoE Bonsai to benchmark yet. The MoE model in this repo's lineup remains GPT-OSS 20B; see the retry results in [RESULTS.md](RESULTS.md).

## GGML_VK_ALLOW_GRAPHICS_QUEUE (checked, not benchmarked)

This flag exists in the Prism tree (`ggml-vulkan.cpp`, device-queue-selection block) and forces Vulkan to use the graphics queue family instead of a dedicated compute queue. The source comment ties its benefit explicitly to RADV ("can increase performance on RADV"), and outside reports found the same: a small (~1%, "noise"-level) gain on RADV/Linux. RADV is the Linux/Mesa AMD driver; this Mac runs MoltenVK, an unrelated driver stack with a different queue implementation. Deprioritized without a benchmark run — it is not expected to transfer, consistent with this file's existing "do not force ... without a model-specific benchmark" guidance.

## Speculative decoding: rejected (2026-09-08)

`llama-speculative` is built in the Prism Vulkan tree and fully supports independent `--device`/`--n-gpu-layers`/KV-cache settings per draft/target model. Tested two draft/target pairings as a candidate speedup for the slowest model in this repo's lineup (Ternary Bonsai 27B, ~10.6 tok/s solo at a fresh `p128/n32`). Both `--fit off` (manually reasoned VRAM budget, since `--fit on` refuses to honor a pinned `-ngl 99` on both models) and `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1` were used throughout, `-c` kept small (1024–2048), single fixed prompt/seed, no cooldown needed between these since the models involved are all small-to-mid and the GPU stayed under thermal level 100 throughout.

### Bonsai 27B target, Qwen3.5-0.8B draft — vocab-compatible, but broken

Ternary Bonsai 1.7B (same "Bonsai" family, 151,669-token vocab) was tried first as a draft for the 27B target (248,320-token vocab, `qwen3.6`-hybrid-attention backbone per its model card) and failed immediately: `llama-speculative`'s hard vocab-compatibility check refused the pair (`difference 96651, max allowed 128`) — despite sharing a product name, the two Bonsai sizes are not the same base architecture. Downloaded the real `unsloth/Qwen3.5-0.8B-GGUF` (Q8_0, 812 MB, and separately Q4_K_M, 508 MB — both verified byte-exact against the HF `content-length`) on the theory that Qwen3.5 is a closer generation to the 27B's Qwen3.6 base than plain Qwen3, and vocab compatibility passed with no error using either quant.

But a second, more fundamental problem surfaced: every `llama_decode` call after the first few tokens failed with an M-RoPE positional-consistency error (`the last position stored ... is X = N`, `starting position ... Y = N`, `it is required that X < Y`), repeating continuously for the rest of generation and visibly corrupting the output stream (the completion text is cut off mid-word and interleaved with the error text). This is `llama-speculative`'s KV-cache rewind-on-rejection logic conflicting with the 27B's M-RoPE position bookkeeping, which enforces a strictly-increasing-position invariant that ordinary (non-multimodal) RoPE models don't have. The bug reproduced identically regardless of which draft quant was used:

| Draft | Decoded tok/s | Draft accept rate | Notes |
|---|---:|---:|---|
| Qwen3.5-0.8B Q8_0 | 1.29 | 15.2% (10/66 drafted) | Output visibly corrupted by interleaved decode-failure spam |
| Qwen3.5-0.8B Q4_K_M | 15.04 | 17.5% (11/63 drafted) | Same bug; wall-clock varies wildly run-to-run (this is not a stable win — see below) |

The wall-clock swing between the two runs (1.29 vs 15.04 tok/s) is not a real precision-driven speedup — it reflects how many costly decode-failure/retry cycles happened to occur in each run, not a repeatable property of the quant. Both runs produced corrupted, truncated output. **Conclusion: do not use `llama-speculative` with Ternary Bonsai 27B as the target in this Prism build, regardless of draft model.** This is a target-architecture bug, not something a different draft fixes.

### Bonsai 8B target, Bonsai 1.7B draft — correct, but still slower than solo decode

Same-family pairing (both plain Qwen3-architecture Ternary Bonsai, no M-RoPE) loaded and ran with **no errors** and coherent, uncorrupted output — draft acceptance was a healthy 42.9% (18/42 drafted). But a matched solo-decode baseline (`llama-completion`, identical `-c 2048`, `-t 8/-tb 8`, `-b/-ub 128`, `-fa off`, same prompt/seed) came in faster than the speculative pair:

| Configuration | Decode tok/s |
|---|---:|
| Bonsai 8B solo (`llama-completion`) | **39.48** |
| Bonsai 1.7B draft → Bonsai 8B target (`llama-speculative`) | 22.06 |

Speculative decoding was **~44% slower** than just running the 8B model alone, despite a good acceptance rate. Root cause: this GPU has no matrix cores and no accelerated integer-dot product (`int dot: 0` in the Vulkan device report), so batched verification of drafted tokens is not meaningfully cheaper per-token than sequential single-token decode on this hardware — there's no batching speedup to amortize the draft model's own compute cost against. Speculative decoding's benefit fundamentally depends on the target GPU being able to verify a batch of N tokens for close to the cost of verifying 1; that assumption doesn't hold on the 5600M.

**Overall conclusion: speculative decoding is not a viable optimization on this hardware with the models currently in this repo.** One pairing is blocked by a target-model architecture bug; the other works correctly but is a net slowdown due to the GPU's lack of batch-verification acceleration. Do not pursue this further without first confirming batched-verify throughput scales sub-linearly on this device (it currently doesn't, per the batching-matrix numbers elsewhere in this file).

## Next bounded experiments

Run one-variable, cooled tests rather than changing several flags at once:

1. `-t 4,8,12,16` and `-b 64,128,256` with the same `p128/n32` workload.
2. `--cpu-mask`/`--cpu-strict` versus the default if CPU orchestration is measurable; pinning can also increase heat.
3. `--poll 0,50,100` and `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` versus the default/`GGML_VK_DISABLE_ASYNC=1`; retain a change only if it improves repeated runs and smoke correctness. A first sequential poll sweep was thermally confounded, so it is not a recommendation.
4. A source bisect for MoltenVK prompt/decode regressions, with thermals and exact commit recorded.
5. Replace the blanket compile-time AMD/MoltenVK subgroup disable with a runtime MoltenVK-version check (see the source-level audit above), then rerun the FA correctness smokes across all models on the newly-default path before removing the `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS` opt-in gate.
6. Rerun Ternary Bonsai 27B Q2_0 and Bonsai 8B Q1_0 at the same `p128/n32/d4096` profile used in the 2026-09-08 retry (see RESULTS.md) now that the other five sweep models are covered — these were intentionally skipped this round as the highest thermal-risk, largest-parameter models.
7. Isolate the cost of the `topk_argsort_f32` MoE-routing fallback on GPT-OSS: A/B `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` (widened, if needed, to cover the topk pipeline selection rather than only the FA-scoped helper) against the current default at a fixed depth, with a correctness smoke on the routing output before trusting any speed delta.

## References

- [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- [llama-bench documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
- [server/runtime options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [upstream multi-GPU/device guidance](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
- [MoltenVK/RDNA1 correctness issue #15846](https://github.com/ggml-org/llama.cpp/issues/15846)
- [MoltenVK prompt-performance discussion #19781](https://github.com/ggml-org/llama.cpp/discussions/19781)
- [Mac AMD Flash Attention issue #13450](https://github.com/ggml-org/llama.cpp/issues/13450)
- [llama.cpp PR #23218, closed/superseded — MoltenVK+AMD flash-attention garbage-output fix](https://github.com/ggml-org/llama.cpp/pull/23218)
- [KhronosGroup/MoltenVK PR #2755 — fixes AMD subgroup size misreport (64 → 32) that caused the above](https://github.com/KhronosGroup/MoltenVK/pull/2755)
- [prism-ml/Ternary-Bonsai-27B-gguf discussion — MoE Bonsai not yet released](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf/discussions/23)
