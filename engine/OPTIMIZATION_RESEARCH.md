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

### Follow-up tested and rejected: the runtime version-check patch breaks Llama/Gemma (2026-09-08)

Implemented the version-check patch proposed above: a local helper parses `driver_props.driverInfo` (MoltenVK reports a clean `"1.4.2"` string) and only applies the blanket AMD subgroup disable below MoltenVK 1.4.2, trusting the reported capability at 1.4.2+. Rebuilt `build-prism-vulkan` and ran FA-on correctness smokes — the exact test this repo's own guidance always calls for before trusting a change like this — on three models with `GGML_VK_FA_TIMING=1` to confirm the real subgroup path (not a CPU fallback) was actually in use:

| Model | FA-on output | Real subgroup path used? |
|---|---|---|
| Llama 3 8B | **Garbled** (`.` then `quant`, truncated) | Yes (`subgroup=32` confirmed in FA timing log) |
| Gemma 4 12B QAT | **Garbled** (degenerate `1.\n1.\n1....` loop) | Yes |
| Ternary Bonsai 8B Q2_0 | Coherent, correct | Yes |

Only Bonsai came out correct; Llama 3 8B and Gemma 12B — two of this repo's core benchmarked models — were both corrupted. This means MoltenVK 1.4.2's fix (#2755, the subgroup-size misreport) does **not** make the scalar FA kernel safe across all model shapes on this GPU; it fixed the shape the upstream PR author tested (and evidently whatever shape Bonsai exercises), but a different, still-unfixed correctness bug remains for at least the Llama/Gemma FA shape. This also means the *existing* FA-scoped opt-in (`GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1`) was previously validated correctness-wise on Bonsai 1.7B only (see "Actual Vulkan Flash Attention dispatch instrumentation" above) — that opt-in should not be assumed safe for other models without its own per-model smoke test, even though its comment doesn't say so.

**The version-check patch was reverted; do not re-apply it as a default.** By the same logic, the GPT-OSS `topk`/MoE-routing widening floated above is also not being pursued — it would face the identical unverified-correctness risk on a different shader, and this test just showed the "MoltenVK 1.4.2 fixes it" premise is not reliable enough to extend without its own dedicated per-shape correctness check.

**Process note for future sessions:** `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS`, and two other local patches this repo had accumulated in `ggml-vulkan.cpp` — `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT` (the single-submit decode optimization from 2026-08-15) and `GGML_VK_FA_TIMING` (the GPU timestamp-pair FA instrumentation) — exist only as **uncommitted working-tree edits** in `~/llama.cpp`, not as commits on the local `prism` branch. A `git checkout -- ggml-vulkan.cpp` during this session's revert wiped all three at once, not just the new version-check patch. `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS` was restored exactly (its code was read and recorded earlier in this same session); `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT` and `GGML_VK_FA_TIMING` were **not** restored — reconstructing them from a one-line env-var reference and a prose description would mean guessing at correctness-sensitive Vulkan submission/query-pool code, which wasn't done. Anyone wanting that tooling back needs to rewrite it from the behavioral description in the 2026-08-15 sections above. **If this file ever needs reverting again, diff and hand-revert the specific lines instead of `git checkout --`.**

> **Update 2026-09-13: `GGML_VK_FA_TIMING` has been rewritten and is now committed as
> [`VULKAN_GPU_TIMING.patch`](VULKAN_GPU_TIMING.patch)**, so it can no longer be lost with the working
> tree. See "Flash attention timing instrumentation rewritten" in [RESULTS.md](RESULTS.md).
> `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT` is still unreconstructed.

## MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS: validated and now the default (2026-09-12)

> **Status: adopted.** The 2026-09-08 lead below was validated on 2026-09-12 across three models at `r5` with byte-identical correctness diffs, and is now the harness default (`MVK_ARG_BUFFERS=0`) and the app default. See "MoltenVK Metal argument buffers disabled by default" in [RESULTS.md](RESULTS.md) for the full tables. Summary: prompt processing +63-80% on Bonsai 8B / Llama 3 8B / Gemma 12B, generation unchanged-to-better, output bit-identical under a fixed seed, and the cold-start cost confirmed to be **once per process** (only sample 1), so a long-lived `llama-server` absorbs it at warm-up.

### Original lead (2026-09-08)

While investigating whether MoltenVK itself (not just llama.cpp's use of it) has any actionable performance levers, found that `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS` is a genuine MoltenVK runtime environment variable (no source rebuild needed), enabled by default since MoltenVK 1.2.11, that independent reports (DXVK/DX11 games) have flagged as an AMD performance regression in other Vulkan workloads. Tested disabling it against Ternary Bonsai 8B Q2_0, `llama-bench`, `p128/n32`, `r3`, `t8/b128/ub128`, `fa off`, `c` default (depth 0), same `--no-host`/tensor-override profile as elsewhere in this file. Note: both rows below were run after the local `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT` patch was lost (see the process note above) — the env var was still set out of habit in the command but is now inert, so neither row has single-submit active. That doesn't affect the validity of the A/B comparison between them, but means these numbers aren't directly comparable to older single-submit-enabled rows elsewhere in this file.

| Config | Prompt tok/s (samples) | Generation tok/s (samples) |
|---|---|---|
| Default (argument buffers on) | 15.23 (15.05, 15.33, 15.31) | 37.93 (37.73, 38.18, 37.88) |
| `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` | 21.15 incl. cold-start outlier; **~27.1 steady-state** (9.29, 27.14, 27.03) | 31.66 incl. cold-start outlier; **~38.4 steady-state** (18.09, 38.50, 38.39) |

A `llama-completion` correctness smoke with the variable disabled produced the same coherent sentence as the default config, so this is not a correctness regression, at least for this model. The pattern is consistent across both metrics: the *first* sample after process start is much slower (9.29 vs steady ~27 for prompt; 18.09 vs steady ~38.4 for generation) — a one-time cost, plausibly Metal building pipeline-state/binding-table objects differently without argument buffers on first use — then steady-state settles in at roughly parity for generation and a **~78% improvement for prompt processing** (27.1 vs 15.23 tok/s).

This is a single model, single session, `r3` sample size — not yet enough to trust as a default, but promising enough to be the most concrete unexplored lever this session found. Next steps before considering it: repeat on Llama 3 8B and Gemma 12B (both dense, GQA, different shapes than Bonsai) with more repetitions to separate real signal from the small sample size, characterize whether the one-time cost is paid once per process (fine for a long-lived `llama-server`) or recurs, and run a longer/more thorough correctness check (not just one short completion) before touching any default profile.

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

## Device-property misdetection under MoltenVK (2026-09-12)

Read `ggml-vulkan.cpp` in the upstream tree (`~/Projects/llama.cpp`, the build the app uses) to check what the Vulkan backend actually believes about this GPU, rather than what it should believe. Two properties are wrong, both verified live with `vulkaninfo`, not inferred:

- **Architecture is detected as `OTHER`, not `AMD_RDNA1`.** `get_device_architecture()` distinguishes AMD parts purely by the reported subgroup-size range: GCN is `max==64 && min==64`, RDNA is `max==64 && min==32`. MoltenVK 1.4.2 reports **`minSubgroupSize == maxSubgroupSize == 32`** for the 5600M (confirmed: `vulkaninfo` and the repo's own `VP_VULKANINFO_*.json` agree), which matches neither branch, so the function falls through to `OTHER`. Note this is a *consequence of* the MoltenVK #2755 fix this repo tracked — correcting the 64→32 misreport is what moved the device out of the RDNA branch.
- **`shader_core_count` is 0.** It is populated from `VK_AMD_shader_core_properties2` (`activeComputeUnitCount`), and MoltenVK implements neither that extension nor its v1. The 5600M is Navi 12 with 40 CUs; the backend thinks it has none.

`shader_core_count == 0` has a concrete consequence: `ggml_vk_guess_split_k()` is gated on `shader_core_count != 0`, so the **matmul split-K heuristic never runs on this machine**. This is a different code path from the FA decode split-K (`GGML_VK_FA_DECODE_SPLIT_K`) tested in RESULTS.md — that one is about flash attention; this one is the tiled GEMM used for prompt processing, and it has never been exercised here.

### Tested: both overrides, no benefit (negative result)

A small patch adding two env overrides — `GGML_VK_SHADER_CORE_COUNT` and `GGML_VK_FORCE_ARCHITECTURE` — was written, built, and A/B'd. It is saved as [`VULKAN_DEVICE_OVERRIDES.patch`](VULKAN_DEVICE_OVERRIDES.patch) so it is not lost the way earlier local patches were, and is **inert unless one of its env vars is set**. Results on Bonsai 8B Q2_0 `_g64` (`p128`, `r4`, `-b 128 -ub 128`, argument buffers off, each arm cooled to `gpu_thermal_level <= 50`):

| Setting | pp128 steady tok/s |
|---|---:|
| baseline (`shader_core_count = 0`) | 27.08 |
| `GGML_VK_SHADER_CORE_COUNT=40` (true CU count) | 27.29 |
| `GGML_VK_SHADER_CORE_COUNT=1024` (forces split-K to engage) | 27.67 |
| `GGML_VK_MAX_NODES_PER_SUBMIT=100000` | 26.99 |
| `MVK_CONFIG_FAST_MATH_ENABLED=1` | 25.90 |

All within run-to-run noise. Even the deliberately absurd core count, chosen so `split_k` is guaranteed to trigger, moved nothing — at these shapes `m_tiles * n_tiles` far exceeds `shader_core_count / 2`, so the heuristic would return `split_k = 1` at the true count of 40 anyway. **Do not pursue split-K on this hardware without first changing the matmul shapes.**

Forcing the architecture is provably inert here, by source inspection rather than benchmark: every architecture-specific branch in the file requires `AMD_GCN`, `AMD_RDNA3`, coopmat support, or `driver_id == eAmdProprietary` (the Windows driver). `OTHER` and `AMD_RDNA1` take identical paths on this device. The FA occupancy-limiting tweak that *does* apply (`limit_occupancy_shmem`) is gated on `architecture != AMD_GCN`, which is already true for `OTHER`, so it is active either way.

**Caveat on the generation numbers from this session:** decode throughput drifted across runs (a repeated baseline moved from 36.20 to 29.45 tok/s as the machine heat-soaked), so no decode conclusion should be drawn from the table above. Prompt processing at `p128` was stable across every run and is the only column worth reading. Anything claiming a decode effect at this cadence needs much longer cooldowns than were used.

## Upstream now ships replacements for two patches this repo lost (2026-09-12)

The process note above records that `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT` and `GGML_VK_FA_TIMING` were wiped as uncommitted edits and never restored. Both now have first-class upstream equivalents in `~/Projects/llama.cpp`, so **they do not need to be rewritten**:

- **`GGML_VK_MAX_NODES_PER_SUBMIT`** replaces the single-submit patch. `device->max_nodes_per_submit` defaults to 100 and is the primary trigger in the submit decision; setting it very high approximates one submission per graph. Measured at 100000 on Bonsai 8B: no change (26.99 vs 27.08 baseline pp128), so the old patch's reported ~2.4% is not reproducible here — but the capability is available without patching.
- **`GGML_VK_PERF_LOGGER=1`** replaces (and far exceeds) the FA timing patch: it prints per-op GPU timings with invocation counts and GFLOPS for the whole graph. This is now the right tool for any Vulkan performance question on this machine.

Also present upstream but absent from the prism tree: `GGML_VK_SERIALIZE_SUBMISSIONS`, `GGML_VK_DISABLE_DOT2`, `GGML_VK_DISABLE_OCP_FP4`. Note the prism tree still has `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS`, which upstream does not — the two trees are not interchangeable for env-var experiments.

## Top lead: a mis-tiled f16 attention matmul burns ~22-25% of the prompt graph (2026-09-12)

`GGML_VK_PERF_LOGGER=1` on a `p32` prompt immediately surfaced a single pathological op, and it reproduces across two different model families and quant formats:

| Model | Op | Invocations | Total | Share of prompt graph | Throughput |
|---|---|---:|---:|---:|---:|
| Bonsai 8B Q2_0 | `MUL_MAT f16 m=256 n=32 k=128 batch=32` | 36 | 71,024 us | ~22% | **33.5 GFLOPS/s** |
| Bonsai 8B Q2_0 | `MUL_MAT f16 m=128 n=32 k=256 batch=32` | 36 | 447 us | 0.1% | 5,394 GFLOPS/s |
| Gemma 4 12B QAT | `MUL_MAT f16 m=256 n=32 k=256 batch=16` | 80 | 125,603 us | ~25% | **42.7 GFLOPS/s** |
| Gemma 4 12B QAT | `MUL_MAT f16 m=512 n=32 k=256 batch=16` | 8 | 14 us | ~0% | 74,198 GFLOPS/s |

These are the batched f16 attention matmuls (one pair per layer, `batch` = head count), run with `-fa off`. Within a single model the two members of the pair move the *same* amount of data, yet differ by 150x on Bonsai and ~1700x on Gemma. The slow member is `m == 256` in every case; `m == 128` and `m == 512` are both fast. That points at a workgroup-tile/alignment cliff at `m = 256` for the f16 batched path on this GPU — the same *class* of effect as the already-documented TQ2_0 `-ub 32` cliff (P3), not a bandwidth limit. The accompanying `CONT` op (26,574 us on Gemma) suggests layout conversions are being inserted around it.

This is the single largest identified inefficiency in the prompt path on this machine, and unlike the split-K idea it is measured rather than theorized. Reproduce with:

```bash
GGML_VK_PERF_LOGGER=1 llama-bench -m MODEL -p 32 -n 4 -r 1 \
  --device Vulkan0 -ngl 99 -sm none -mg 0 -fa off --no-warmup
```

**Attempted and closed 2026-09-13 — this lead was a measurement artifact.** The pipeline actually
selected for `m=256` was traced (`GGML_VK_MM_TRACE=1`) and it is the *same* tile as the fast member:
`matmul_f16_aligned_s`, `wg_denoms=32x32`, `aligned=1`, `split_k=1`. There is no tile cliff to force
around. Timestamp-bracketing the node's individual dispatches showed 96% of its cost sits in the
region *before* its first dispatch, not in the matmul or the operand copies. See "The `m=256`
matmul cliff is a measurement artifact" in [RESULTS.md](RESULTS.md) for the full breakdown and
the replacement lead.

**Ruled out as the fix:** flash attention. `-fa on` removes this op entirely, and the perf logger's per-graph totals drop dramatically, which looks like a win until it is measured end to end — actual throughput on Bonsai 8B is tg32 15.07 tok/s with FA on versus ~29-36 with FA off. The per-graph "Total time" lines are not comparable across FA modes (different graph decomposition and evaluation counts). FA stays off; P4 is unchanged.

## Intermittent MoltenVK pipeline-creation failure (2026-10-29)

The 35B MoE model once died mid-generation with `compute pipeline creation failed for
matmul_id_subgroup_iq2_s_f32_f16acc_aligned_0: ErrorInitializationFailed`, which aborted
`decode()` outright. This tree compiles Vulkan pipelines lazily at first use, so a single
transient `vkCreateComputePipeline` failure kills the request instead of retrying it.

The failure is intermittent: the exact command decoded normally on two later reruns, a
standalone IQ2_S `MUL_MAT_ID` repro of the same shapes never failed (including with 6.6 GiB
of VRAM deliberately held), and neither argument-buffer setting reproduces it. Mitigated
with a retry (`GGML_VK_PIPELINE_RETRIES`, default 3, device idle + backoff between attempts)
in `engine/macos-moltenvk-pipeline-retry.patch`. Full write-up:
`engine/MOLTENVK_PIPELINE_FAILURE.md`. The unaligned-variant fallback was implemented and
works under a forced-failure test, but was rejected because the real failure cannot be
reproduced on demand to validate it.

## Autotuner and Strata comparison (2026-10-06)

Strata (a Qwen3.8-Flash-Next engine) gets its speedup from MTP speculative drafting, int8 KV, frequency-ranked expert placement and a per-GPU preset. Only the last idea fits this Mac: speculative decoding and quantized KV are already rejected above, and the 5600M has no matrix cores. `autotune.sh` is the per-hardware version: interleaved ABAB runs, a GPU-thermal cooldown gate and a swap check. `patches/prism-vulkan-local.patch` is a snapshot of the uncommitted Vulkan edits in `~/llama.cpp`. It does not include the lost single-submit or FA-timing code.

First sweep (Ternary Bonsai 4B, 2 rounds): **inconclusive**. Baseline decode drifted from ~45 tok/s on a cold GPU to ~21 tok/s at `gpu_thermal_level` 88-95, so the rows are not comparable. Threads 4/6/8 were identical at the throttled plateau. `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` showed +75% prompt but contradicted itself when combined with `ub96` (-10%), so it is not validated. Rerun with `COOL_TARGET=50`, the emulator closed and one config per cooled start.

## Next bounded experiments

Run one-variable, cooled tests rather than changing several flags at once:

1. `-t 4,8,12,16` and `-b 64,128,256` with the same `p128/n32` workload.
2. `--cpu-mask`/`--cpu-strict` versus the default if CPU orchestration is measurable; pinning can also increase heat.
3. `--poll 0,50,100` and `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` versus the default/`GGML_VK_DISABLE_ASYNC=1`; retain a change only if it improves repeated runs and smoke correctness. A first sequential poll sweep was thermally confounded, so it is not a recommendation.
   1. ~~**Highest-value open item:** chase the `m=256` f16 batched-attention matmul cliff~~ — **done and closed 2026-09-13**: same tile as the fast member, no cliff. Replaced by the pre-dispatch stall lead in RESULTS.md.
   2. Any decode-side A/B from now on needs a cooldown protocol strong enough to hold a repeated baseline stable; this session's could not (36.20 -> 29.45 on an unchanged config).
4. A source bisect for MoltenVK prompt/decode regressions, with thermals and exact commit recorded.
5. ~~Replace the blanket compile-time AMD/MoltenVK subgroup disable with a runtime MoltenVK-version check~~ — **done and rejected 2026-09-08**: implemented, rebuilt, and correctness-smoke-tested; it corrupts Llama 3 8B and Gemma 12B FA output even though Bonsai 8B is fine. See "Follow-up tested and rejected" above. Do not retry without a per-model-shape correctness check, which is exactly what this attempt already failed.
6. ~~Rerun Ternary Bonsai 27B Q2_0 and Bonsai 8B Q1_0~~ — **done 2026-09-08**: 27B reached 2.66 prompt / 6.28 generation tok/s at depth 4096 (consistent with the earlier 3.78/6.09 baseline); Bonsai 8B Q1_0 reached 11.76 / 26.07. See RESULTS.md.
7. ~~Isolate the cost of the `topk_argsort_f32` MoE-routing fallback on GPT-OSS~~ — **not pursued 2026-09-08**: would require the same widened-subgroup-gate approach that item 5 just showed is unsafe without per-shape verification; not worth the correctness risk until/unless someone identifies why Llama/Gemma break while Bonsai doesn't.
8. ~~Characterize `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` further~~ — **done and adopted 2026-09-12**: validated at `r5` on Bonsai 8B, Llama 3 8B and Gemma 12B (+63-80% prompt processing, generation unchanged to +13%), correctness confirmed by byte-identical deterministic output in both arms on all three, and the cold-start cost confirmed to be paid **once per process** rather than recurring. Now the default in both `run_benchmark.sh` (`MVK_ARG_BUFFERS`, default `0`) and `app/rust-core`. See RESULTS.md.
9. Soak the 35B (`-ncmoe 26 -ub 512`) for a few consecutive runs with the pipeline-retry patch to see whether the pipeline failure recurs at all, and whether any retry line appears in the log. Capture the full log; the failure has so far appeared exactly once.
10. **Residency gate before every row** (Linux Events 2, 31): make `run_benchmark.sh` read `ioreg IOAccelerator` VRAM-used and refuse to record a row if the model is not resident on the dGPU. Assert the device index too. A plausible-looking number from the wrong memory (Linux: 20x slow) is not evidence.
11. **35B thread sweep** (Linux Event 13): the app's `-t 2` came from the GPU-resident 9B heat test, which does not apply to a CPU-expert model. Interleaved, cooled, >=3 reps of `-t 2,4,8` on the 35B at `--n-cpu-moe 20`; treat <20% as unresolved.
12. **35B depth ladder** (Linux Events 24, 63): 2k / 32k / 64k prefill and decode with one prompt, cooled and interleaved, recording the exit code (134 = VRAM abort, 137 = host OOM kill). macOS currently has only the `-c 4096` number (3.38 tok/s).
13. **Re-run the cache-versus-edge conclusion with q4_0 KV** (Linux Events 7, 14, 16, 65): the "cache regresses 12x at `--n-cpu-moe 20`" result used f16/q8 KV and `-ub 512`. Linux frees VRAM with `-fa 1 -ctk q4_0 -ctv q4_0` and a 16k context (KV reserve ~180 MiB), then sizes the arena one step below the wall. Test `--n-cpu-moe 22-26` with a 512-768 MiB arena. Quantized KV requires flash attention (Event 65), and the q4_0 perplexity gate is unmeasured even on Linux, so gate it.
14. **Device-lost soak against `-ub`** (Linux Events 44, 71): Linux's first-submit device-lost sits at the VRAM/ubatch wall and `-ub 256` cures the ring timeout. Compare `-ub 256` with `512` in the item-9 soak and log VRAM headroom at the moment of any pipeline failure.
15. **Lower priority:** WindowServer's VRAM tax on the dGPU (Event 4); upload/compute overlap in prefill (Events 37, 41, +13% on Linux); the built-in MTP head (Events 30, 62), only after item 10; Gemma 4 12B at depth (Events 29, 48); a perplexity gate for the IQ2_S/IQ3_S int-dot kernels (Event 20); a junction watchdog at 100 C plus `CPU_Speed_Limit` logging per run.
16. Re-run the A/B on GPT-OSS 20B (the lineup's MoE model). Deliberately skipped on 2026-09-12: it needs `--n-cpu-moe 12`, which puts experts in system RAM by design and so violates the VRAM-only constraint this session was working under.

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
- [MoltenVK_Configuration_Parameters.md — MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS](https://github.com/KhronosGroup/MoltenVK/blob/main/Docs/MoltenVK_Configuration_Parameters.md)
- [MoltenVK issue #2146 — guidance on MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS](https://github.com/KhronosGroup/MoltenVK/issues/2146)
