# Review run results

Model: Meta-Llama-3-8B-Instruct GGUF, Q4_K_M, 8.03B parameters, 4.58 GiB.

Benchmark settings: `-p 128 -n 32 -r 1 -t 8 -b 128 -ub 128 -fa 0 --no-warmup`.

## Source build

Source was cloned from `ggml-org/llama.cpp` at commit `687e7789271ec1276e3470f158428e11a4f80b6f` and built with AppleClang for x86_64.

| Build | Device | Prompt tok/s | Generation tok/s | Smoke result |
|---|---|---:|---:|---|
| `GGML_METAL=ON`, default concurrency | `MTL0` AMD Radeon Pro 5600M | 3.03 | 0.98 | **FAIL**; corrupt text |
| `GGML_METAL=ON`, `GGML_METAL_CONCURRENCY_DISABLE=1` | `MTL0` AMD Radeon Pro 5600M | 3.00 | 0.98 | **PASS** with `-fa off` |
| `GGML_VULKAN=ON`, `GGML_METAL=OFF`, `GGML_BLAS=ON` | `Vulkan0` AMD Radeon Pro 5600M via MoltenVK | 16.32 | 20.45 | **PASS**; normal English |
| `GGML_VULKAN=ON`, `GGML_METAL=OFF`, `--device none` | CPU/Accelerate | 14.84 | 5.49 | **PASS**; normal English |

Device discovery from the source builds:

```text
Metal:  MTL0: AMD Radeon Pro 5600M (8176 MiB)
Vulkan: Vulkan0: AMD Radeon Pro 5600M (8176 MiB)
        Vulkan1: Intel(R) UHD Graphics 630 (shared)
CPU:    BLAS: Accelerate / Intel Core i9-9880H
```

Fixed-seed smoke prompt: `Explain quantization in one sentence.`

- CPU: returned a coherent explanation.
- Vulkan: returned a coherent explanation.
- Metal with default concurrency: returned `A:* the/. -, is/h from-s C c.ant`.
- Metal with `GGML_METAL_CONCURRENCY_DISABLE=1`: returned a coherent explanation.

The workaround is described in [llama.cpp issue #19601](https://github.com/ggml-org/llama.cpp/issues/19601). The harness keeps Metal disabled unless explicitly requested, enables this workaround by default when requested, and still requires a smoke test because a model-load benchmark alone is not a correctness test.

## Tuning pass

Vulkan, same model, `-p 128 -n 32 -r 1 -b 128 -ub 128 -fa 0` unless noted:

| Setting | Prompt tok/s | Generation tok/s |
|---|---:|---:|
| 4 threads | 16.81 | 30.27 |
| 8 threads | 17.19 | 30.35 |
| 16 threads | 17.14 | 25.78 |
| batch 128, prompt 512 | 15.79 | 28.21 |
| batch 256, prompt 512 | 15.12 | 28.21 |
| batch 512, prompt 512 | 13.29 | 28.07 |
| flash attention off | 16.66 | 29.79 |
| flash attention on | 16.68 | 16.39 |

The chosen starting profile is 8 threads, 8 batch threads, batch/ubatch 128, flash attention off, context 2048. Repeated sweeps caused temporary thermal limiting, so these numbers should not be treated as fixed machine-wide ratings.

## Downloaded model tests

The additional models and exact file hashes are recorded in [DOWNLOADS.md](DOWNLOADS.md). The Vulkan rows use the earlier mainline b10330 Vulkan build; the Bonsai rows use the Prism ML branch build at `9ca265a57f85f2117942490f421f64a226dd9847`.

| Model / build | Device | Prompt tok/s | Generation tok/s | Result |
|---|---|---:|---:|---|
| Gemma 4 12B QAT, mainline Vulkan, `fa=off` | Vulkan0 / AMD Radeon Pro 5600M | 9.27 | **18.81** | Chat smoke passed with `--jinja` |
| Gemma 4 12B QAT, mainline Vulkan, `fa=on` | Vulkan0 / AMD Radeon Pro 5600M | 9.69 | 9.61 | Rejected; slower generation |
| Bonsai 8B Q1_0, Prism ML | MTL0 / AMD Radeon Pro 5600M | 10.21 | 3.90 | **Pass** with concurrency disabled |
| Ternary Bonsai 27B Q2_0, Prism ML | BLAS / CPU | 0.261 | 0.240 | Pass; compatibility fallback only |

The Gemma completion wrapper needed `--jinja` for its custom chat template. Without it, raw completion returned end-of-text and conversation mode could abort with “this custom template is not supported.” The successful smoke was intentionally short and produced meaningful thought output before truncation.

## Correct Prism ML fork recheck

The correct [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) `prism` branch is active at commit `9ca265a57f85f2117942490f421f64a226dd9847`. It was built with Metal and CPU/Accelerate support, and its Metal build contains the `Q1_0_g128` kernel required by the downloaded Bonsai 8B file.

The existing `Bonsai-8B-Q1_0.gguf` loaded directly; no recoding was needed with this official fork. With `GGML_METAL_CONCURRENCY_DISABLE=1`, the recheck completed both an output smoke test and the optimized benchmark:

| Official Prism ML build / model | Device | Prompt tok/s | Generation tok/s | Result |
|---|---|---:|---:|---|
| `9ca265a`, Bonsai 8B Q1_0 | MTL0 / AMD Radeon Pro 5600M | 10.30 | 3.36 | **Pass** with concurrency disabled |

An earlier cooled run reached 10.21 prompt / 3.90 generation tok/s; the difference is normal single-pass thermal variance. The practical fix is the official Prism branch plus `GGML_METAL_CONCURRENCY_DISABLE=1`; do not use the Mintplex fork for this setup.

The official Prism branch also reads the Ternary Bonsai 27B Q2_0 file on CPU, but its Metal execution still fails with a Radeon command-buffer internal error. Keep that model off Metal.

## Official Prism ML Vulkan recheck

A separate clean build was made from the official Prism `prism` branch at `9ca265a57f85f2117942490f421f64a226dd9847`:

```text
GGML_VULKAN=ON GGML_METAL=OFF GGML_BLAS=ON GGML_BLAS_VENDOR=Apple
build: $HOME/llama.cpp/build-prism-vulkan
```

The AMD device was selected explicitly with `--device Vulkan0`, `-ngl 99`, `-sm none`, and `-mg 0`. To prevent the default CPU-repack choice for each model's `token_embd.weight`, the pure-Vulkan runs also used:

```text
--no-host -ot token_embd.weight=Vulkan0
```

This is important: without the tensor override, the model layers still offload, but the large token-embedding tensor remains in a CPU-mapped buffer. With the override, verbose logs showed every model layer on Vulkan0, no CPU model buffer, and `CPU compute buffer size = 0.00 MiB`. CPU threads still handle tokenization/sampling and Vulkan_Host remains a host staging/output buffer; neither is model inference fallback.

| Official Prism model | Prompt tok/s | Generation tok/s | Vulkan model buffer | Result |
|---|---:|---:|---:|---|
| Bonsai 8B Q1_0 | 16.33 | **39.09** | 1,099.30 MiB | Pass; 37/37 layers on Vulkan0 |
| Ternary Bonsai 27B Q2_0 | 4.00 | **10.58** | 6,822.71 MiB | Pass; 65/65 layers on Vulkan0 |
| Gemma 4 12B QAT | 10.64 | **17.76** | 6,930.13 MiB | Pass; 49/49 layers on Vulkan0 |

Settings: `p128/n32`, one repetition, `t8/tb8`, `b128/ub128`, flash attention off, no warmup, `--no-host`, explicit `token_embd.weight=Vulkan0` override. The JSON records the official Prism commit and `devices: Vulkan0`; the build also contains BLAS for CPU support, but the verbose runs reported zero CPU compute buffer.

### Ornith 1.0 9B Q4_K_M

The downloaded `ornith-1.0-9b-Q4_K_M.gguf` is a Qwen3.5-family (`qwen35`) model. Before the fix, CPU/Accelerate was coherent but pure Vulkan/MoltenVK produced non-language Unicode/gibberish with F16 KV and Q8 K/V. The current mainline Vulkan build reproduced the failure. `GGML_VK_DISABLE_F16`, async/fusion/MMVQ toggles, and the upstream MoltenVK Flash Attention workaround did not fix it.

A local Prism patch changes the shared-memory Gated Delta Net shader to use `gl_LocalInvocationID.x` rather than `gl_SubgroupInvocationID` for lane/column addressing. After rebuilding the Vulkan shaders and executables, the requested pure-Vulkan `-c 32768 -ctk q8_0 -ctv q8_0 -fa on` configuration passed deterministic reasoning and Python-code smokes. The final 64-token run measured 94.59 prompt tok/s and 23.28 generation tok/s. All model weights remained on Vulkan0 using `--no-host -ot token_embd.weight=Vulkan0`; the patch is local/experimental and should remain covered by correctness smoke tests.

A controlled Gemma 12B A/B test set `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` while keeping every other setting unchanged. It reached 9.42 prompt / 15.07 generation tok/s versus the default 10.64 / 17.76, so the variable is left unset in the recommended profile. A second one-variable test with Q8 K and F16 V (`-ctk q8_0 -ctv f16 -fa off`) reached 9.58 prompt / 11.25 generation tok/s; a Jinja smoke passed, but it is a memory option rather than a speed option.

### Unified-KV parallel test

Gemma 12B was also run with the requested parallel flags:

```text
llama-parallel --parallel 2 --sequences 2 --kv-unified -pps --fit off -c 2048 -b 320 -ub 128
```

with the same Vulkan0/no-host/tensor-override settings. It completed two concurrent requests with coherent output. The verbose log confirmed:

```text
n_seq_max = 3                 # two clients plus the shared system sequence
n_ctx = 2048
n_ctx_seq = 2048
kv_unified = true
Vulkan0 KV buffer = 640 MiB  # 2048 cells, shared unified cache
CPU compute buffer = 0.00 MiB
```

Thus the context was not divided into one half-sized cache per client. The `-pps` shared prompt and `--kv-unified` cache used one 2048-cell KV pool; parallel sequences consume cells from that pool. The final safe run returned coherent output for both clients at 2.95 tok/s per client for four generated tokens (short-run result; use the batched benchmark below for throughput comparisons).

For a repeatable throughput-oriented parallel measurement, `llama-batched-bench` with `-kvu -pps -npp 128 -ntg 32 -npl 1,2` reported:

| Parallel sequences | Prompt tok/s | Generation tok/s | Total tok/s |
|---:|---:|---:|---:|
| 1 | 9.27 | 5.34 | 8.08 |
| 2 | 9.07 | **14.46** | **10.36** |

These parallel numbers use shared prompt accounting and are not directly comparable with the single-sequence `llama-bench` rows above.

### Four-way parallel with Q8 KV cache

Gemma was tested with four parallel sequences and both KV cache types quantized:

```text
--parallel 4 --sequences 4 --kv-unified -pps --fit off
--cache-type-k q8_0 --cache-type-v q8_0 -fa on
```

`llama-parallel` completed four concurrent requests with coherent output. Verbose placement remained pure Vulkan: `n_seq_max=5` (four clients plus the shared system sequence), `n_ctx=2048`, `n_ctx_seq=2048`, `kv_unified=true`, Vulkan0 KV buffer 340 MiB, and CPU compute buffer 0 MiB.

The matched batched benchmark (`npp=128`, `ntg=32`, shared prompt) reported:

| Parallel sequences | Prompt tok/s | Aggregate generation tok/s | Total tok/s |
|---:|---:|---:|---:|
| 1 | 9.67 | 10.41 | 9.81 |
| 2 | 8.38 | 11.12 | 9.13 |
| 4 | 5.00 | **13.35** | 7.28 |

Q8 V-cache requires flash attention in this Prism build. The initial `q8_0/q8_0` test with `-fa off` emitted `V cache quantization requires flash_attn` and then hit a branch-level segmentation fault; do not use that combination. The successful Q8 runs used `-fa on`.

## MoltenVK 1.4.2 Flash Attention recheck (2026-08-10)

A clean Prism Vulkan rebuild at commit `9ca265a57` (`9ca265a57f85f2117942490f421f64a226dd9847`) was rechecked on AMD `Vulkan0` with MoltenVK `1.4.2` and Vulkan loader `1.4.357.0`. `VK_ICD_FILENAMES` selected `/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json`; `vulkaninfo` reported AMD `subgroupSize = 32` (with `minSubgroupSize = maxSubgroupSize = 32`). These are observed single-run results. The common controlled setup was:

```text
--device Vulkan0 -ngl 99 -sm none -mg 0 --no-host
-ot token_embd.weight=Vulkan0
-t 8 -tb 8 -p 128 -n 32 -r 1 -b 128 -ub 128 --no-warmup
```

The two rows for each model differ only in `-fa off` versus `-fa on`; KV cache was F16/F16. The llama-bench rows used `t8`, while completion smokes used `t8/tb8`. GPT-OSS used Q4_K_M with `--n-cpu-moe 12`.

| Model | FA | Prompt tok/s | Generation tok/s |
|---|---|---:|---:|
| Llama 3 8B, F16/F16 | off | 12.3995 | 18.3725 |
| Llama 3 8B, F16/F16 | on | 16.9639 | 15.7134 |
| Gemma 4 12B, F16/F16 | off | 10.6036 | 19.2491 |
| Gemma 4 12B, F16/F16 | on | 9.90705 | 9.40706 |
| Ornith 9B, F16/F16, local Gated Delta Net `gl_LocalInvocationID` patch | off | 15.0075 | 26.8045 |
| Ornith 9B, F16/F16, local Gated Delta Net `gl_LocalInvocationID` patch | on | 15.7751 | 23.0571 |
| GPT-OSS 20B Q4_K_M, F16/F16, `--n-cpu-moe 12` | off | 15.7824 | 11.9497 |
| GPT-OSS 20B Q4_K_M, F16/F16, `--n-cpu-moe 12` | on | 23.3311 | 10.9902 |
| Bonsai 8B Q1_0, F16/F16 | off | 14.9220 | 40.4358 |
| Bonsai 8B Q1_0, F16/F16 | on | 14.6580 | 16.1960 |
| Ternary Bonsai 27B Q2_0, F16/F16 | off | 3.77655 | 6.08989 |
| Ternary Bonsai 27B Q2_0, F16/F16 | on | 4.03554 | 7.44956 |

An additional Gemma Q8 K/F16 V-cache isolation run was accepted in both modes:

| KV | FA | Prompt tok/s | Generation tok/s |
|---|---|---:|---:|
| Q8 K / F16 V | off | 10.6847 | 11.8543 |
| Q8 K / F16 V | on | 10.7114 | 9.6611 |

Llama, Bonsai 8B, Ternary Bonsai 27B, Ornith, and GPT-OSS smoke outputs passed/started coherently in both modes. Gemma chat mode also started coherently in both modes, while a raw `--no-conversation` smoke returned `[end of text]`; do not call that latter result a full semantic pass.

Reproducibility notes for the Homebrew runtime and clean external Prism build:

```bash
# Existing installation used for this recheck:
brew update
brew upgrade molten-vk vulkan-loader
brew install vulkan-tools   # install separately if it is not already installed
brew info molten-vk vulkan-loader vulkan-tools

cd "$HOME/llama.cpp"
rm -rf build-prism-vulkan
cmake -S . -B build-prism-vulkan \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_METAL=OFF \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=Apple \
  -DGGML_NATIVE=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-prism-vulkan --parallel 8

export VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
```

Conclusion: in this recheck, MoltenVK 1.4.2 fixes/avoids the AMD subgroup correctness failure; its reported AMD subgroup is 32 lanes and no garbage output was observed. It does not restore FA to FA-off speed on Llama or Gemma, where FA remains a performance regression. Bonsai shows why the Vulkan FA path needs model/kernel-shape specialization: FA on was about 60% slower for Q1_0 Bonsai 8B but about 22% faster for Q2_0 Ternary Bonsai 27B. Ornith and GPT-OSS show smaller FA deltas; Ornith still depends on the local Gated Delta Net shader patch. Laptop thermals are sensitive, and this single run is not directly comparable to older results.

## GPT-OSS 20B MoE offload matrix (2026-08-10)

Controlled runs used `$HOME/llama.cpp/models/gpt-oss-20b-Q4_K_M.gguf` with `$HOME/llama.cpp/build-prism-vulkan/bin/llama-completion` on `Vulkan0` (AMD Radeon Pro 5600M). Exact common flags were: `--device Vulkan0 -ngl 99 -sm none -mg 0 --no-host -ot token_embd.weight=Vulkan0 -t 8 -tb 8 -c 512 -b 128 -ub 128 -fa off -no-cnv -st --jinja --no-display-prompt --no-perf --color off`; verbose logs were redirected outside the repository. The fixed seed was `123`, with a fixed concise-explanation prompt and `-n 16`. `--n-cpu-moe N` means the first N layers' MoE expert weights remain CPU-side; `--cpu-moe` keeps all MoE expert weights CPU-side. Each run was allowed to load fully and had a 15–20 second cooldown.

All seven processes exited 0 and produced coherent English beginning `A mixture-of-experts model is...`; the short completion reached 15 generated runs before the model's stopping behavior. “Generation wall” is the logged post-load total for the 29 prompt+generated tokens (the prompt was only 14 tokens), with approximate generated tok/s calculated as 15 / wall seconds. Placement is from verbose `load_tensors`/memory logs; non-expert layers and token embedding remained Vulkan0. For N>0, the first N layers' MoE expert weights moved to CPU_REPACK; N=0 attempted to keep all experts on Vulkan0.

| Setting | Layer placement | Vulkan0 / CPU_REPACK buffers | Generation wall / approx tok/s | Result |
|---|---|---:|---:|---|
| `--n-cpu-moe 0` | 25/25 layers Vulkan0; experts GPU | 11,073.83 / 0 MiB | 259.24 s / 0.06 | PASS, but effectively infeasible/VRAM pressure |
| `--n-cpu-moe 8` | 25/25 layers Vulkan0; first 8 experts CPU | 7,838.05 / 3,227.34 MiB | 66.70 s / 0.22 | PASS |
| `--n-cpu-moe 12` | 25/25 layers Vulkan0; first 12 experts CPU | 6,220.16 / 4,841.02 MiB | 2.30 s / 6.51 | PASS |
| `--n-cpu-moe 16` | 25/25 layers Vulkan0; first 16 experts CPU | 4,602.27 / 6,454.69 MiB | 4.46 s / 3.36 | PASS |
| `--n-cpu-moe 20` | 25/25 layers Vulkan0; first 20 experts CPU | 2,984.38 / 8,068.36 MiB | 8.45 s / 1.78 | PASS |
| `--n-cpu-moe 24` | 25/25 layers Vulkan0; first 24 experts CPU | 1,366.48 / 9,682.03 MiB | 16.01 s / 0.94 | PASS |
| `--cpu-moe` (all) | 25/25 layers Vulkan0; all experts CPU | 1,366.48 / 9,682.03 MiB | 19.86 s / 0.76 | PASS |

The Vulkan0 figures are the final model buffer plus compute allocations; CPU_REPACK is the final expert-weight buffer. The separate `Vulkan_Host` staging buffer was 2.78 MiB for N=0 and about 14.03–14.08 MiB for the other rows. The surprising N=0 behavior (exit 0 but 259-second generation and an 11,073.83 MiB Vulkan model buffer on an 8,176 MiB GPU) makes it unsuitable rather than a useful baseline; it was not retried. N=12 was the fastest controlled point, while increasing CPU placement beyond 12 progressively slowed decode. `--cpu-moe` is distinct from N=24 because the model has 24 layers but retains the same rounded buffer footprint in this build.

### GPT-OSS 20B N=12 no-mmap/mlock recheck

The N=12 point was rerun with `--no-mmap --mlock` (the Prism binary exposes `--mlock`; `--memlock` is not a supported spelling), keeping the other matrix flags and seed unchanged. The run loaded with `mmap = false`, reported no mlock error, offloaded 25/25 layers to Vulkan0, and returned coherent output:

| Setting | Vulkan0 / CPU_REPACK buffers | Load time | Generation wall / approx tok/s | Result |
|---|---:|---:|---:|---|
| `--n-cpu-moe 12 --no-mmap --mlock` | 6,220.16 / 4,841.02 MiB | 9.20 s | 2.25 s / 6.66 | PASS |

The decode result is effectively unchanged from the earlier N=12 result (6.51 tok/s). This was a warm-cache recheck, so the 9.20-second load should not be compared with the earlier cold matrix load time.

## GPT-OSS batching and Q8-KV measurements (2026-08-10)

Using the Prism Vulkan `llama-bench` at `$HOME/llama.cpp/build-prism-vulkan/bin` and `$HOME/llama.cpp/models/gpt-oss-20b-Q4_K_M.gguf`, AMD `Vulkan0`, `--n-cpu-moe 12`, `-ngl 99`, `-sm none`, `-mg 0`, `--device Vulkan0`, `--no-host 1`, `t/tb=8`, `p=512`, `n=16`, one repetition, and no warmup. The final timing command used llama-bench's `--no-host 1`, but not the completion tensor override because this build rejected `token_embd.weight=Vulkan0` for llama-bench. It also used the default mmap setting; llama-bench has `-mmp 0` rather than the completion binary's `--no-mmap` spelling, and has no `--mlock` option. Therefore these timing rows are not no-mmap/mlock measurements; the matching completion memory checks below used the full placement, `--no-mmap`, and `--mlock` flags. Initial attempts with incompatible aliases/flag spellings failed at argument parsing; all corrected matrix runs completed successfully.

| KV | FA | batch/ubatch | Prompt tok/s | Generation tok/s |
|---|---:|---:|---:|---:|
| f16/f16 | off | 64/64 | 20.77 | 14.20 |
| f16/f16 | off | 128/128 | 28.11 | 14.34 |
| f16/f16 | off | 256/256 | 30.48 | 13.26 |
| f16/f16 | off | 512/512 | **34.95** | 13.76 |
| q8_0/q8_0 | on | 64/64 | 13.62 | **5.62** |
| q8_0/q8_0 | on | 128/128 | 15.81 | 5.24 |
| q8_0/q8_0 | on | 256/256 | 18.65 | 5.25 |
| q8_0/q8_0 | on | 512/512 | **19.31** | 5.21 |

Short matching verbose `llama-completion` checks at `-c 1024` with `--no-mmap --mlock` and the full Vulkan0/tensor-placement flags passed. Q8 K/V with FA on confirmed `mmap = false`, 25/25 layers on Vulkan0, CPU_REPACK expert buffer 4,841.02 MiB, Vulkan0 model buffer 6,220.16 MiB, Vulkan0 compute buffer 99.59 MiB, Vulkan0 KV buffers 12.75 MiB and 3.19 MiB (K/V allocations), Vulkan_Host output 0.77 MiB and compute 13.04 MiB, and CPU compute 0 MiB. The matched f16 K/V, FA-off check used the same model placement and measured 24.00 MiB K plus 6.00 MiB V, with 14.28 MiB Vulkan_Host compute. Thus Q8 reduced the KV allocation from 30.00 MiB to 15.94 MiB at this context, about 47%, but reduced generation speed substantially. The Q8 V cache requires flash attention in this build; Q8 with FA off is unsupported and was not used. The 16-token generation is short and results are hardware/thermal-sensitive. Recommendation: f16 K/V with 512/512 for prompt throughput (or 128/128 as a balanced setting); use Q8 K/V primarily when memory capacity requires it.

## Bonsai 1.7B Vulkan optimization experiments (2026-08-15)

These targeted tests used `$HOME/llama.cpp/models/Ternary-Bonsai-1.7B-Q2_0.gguf` with the Prism Vulkan build at `9ca265a57`, AMD `Vulkan0`, `t8`, `--no-warmup`, and `-ot token_embd.weight=Vulkan0`. Unless noted, the tests used `b128/ub128`, F16/F16 KV, and a short two- or three-sample run. Laptop thermal variation is visible in the samples, so these are directional results rather than fixed ratings.

### Flash Attention at real context depth

`llama-bench -p 128 -n 16` does not measure generation after a 128-token prompt. The `-d N -n 16` form was used to prefill a cached depth and then measure decode.

| Cached depth | FA off | FA on | Result |
|---:|---:|---:|---|
| 4096 | 50.33 tok/s | 44.44 tok/s | FA off ~12% faster |
| 8192 | 49.33 tok/s | 34.01 tok/s | FA off ~45% faster |
| 16384 | 45.67 tok/s | 22.29 tok/s | FA off ~2.0x faster |

These runs used `--no-host 0`; the same direction was observed in the other controlled decode runs. Normal F16 KV therefore remains the fast single-request profile with FA off. Quantized V-cache still requires FA on in this Prism build.

### KV-cache formats at depth 4096

| K/V cache | Generation tok/s | Interpretation |
|---|---:|---|
| F16/F16 | **39.60** | fastest |
| Q8/F16 | 19.97 | capacity option, slower |
| F16/Q8 | 15.87 | slowest tested |
| Q8/Q8 | 17.86 | capacity option, slower |

This matrix used `--no-host 1`; values are not directly comparable with the FA table, but the ranking is clear for this model: use F16/F16 unless KV memory is the limiting factor.

### Split-K and subgroup experiments

The opt-in split-K cap was tested at depth 4096 with FA on and F16/F16 KV:

| Setting | Generation tok/s |
|---|---:|
| default heuristic | 43.50 |
| `GGML_VK_FA_DECODE_SPLIT_K=1` | 43.56 |
| `GGML_VK_FA_DECODE_SPLIT_K=2` | 43.94 |
| `GGML_VK_FA_DECODE_SPLIT_K=4` | 44.12 |

The differences are within run variance; no cap is enabled by default. An additional opt-in `GGML_VK_FA_SPLIT_K_NARROW_BARRIER=1` experiment replaced the full split-K memory barrier with a compute shader-write/read barrier. At depth 4096, five-sample medians were 45.99 tok/s (default) versus 46.09 tok/s (narrow); at depth 8192, two-sample means were 36.21 versus 36.15 tok/s. No repeatable gain was established, so the narrow barrier also remains opt-in. The scalar-FA subgroup fallback was also tested. At `p1024` it measured 66.68 tok/s with the default subgroup path versus 57.22 tok/s with `GGML_VK_FA_DISABLE_SUBGROUPS=1`. Keep subgroup-32 enabled.

### Microbatch and host-memory experiments

A same-process FA-off sweep at `p1024`, fixed `b128`, produced:

| Ubatch | Prompt tok/s | Samples |
|---:|---:|---|
| 96 | **70.80** | 73.50, 73.47, 65.44 |
| 112 | 61.97 | 61.59, 61.93, 62.38 |
| 128 | 66.56 | 66.53, 66.47, 66.67 |

`ub96` is worth retesting after a cooldown, but `ub128` remains the safer default because the advantage was not thermally stable. Values above 128 were not compared with `b128` because `n_ubatch` must not exceed `n_batch`.

In separate A/B runs, omitting `--no-host` was faster than forcing it: approximately 68.96 versus 58.79 tok/s for `p1024` FA-on prompt processing, and 66.10 versus 56.31 tok/s for depth-4096 FA-off decode. Use `--no-host` for the pure-placement/memory policy; omit it when raw speed is the priority and the model fits.

The current optimization conclusion is to prioritize the FA decode main/reduction path, not split-K caps or subgroup removal.

## Backend feasibility research

ROCm was not benchmarked because this macOS installation has no ROCm/HIP toolchain, CMake cannot find a HIP root, and AMD's current official ROCm requirements target supported Linux/Windows systems and GPUs—not this Radeon Pro 5600M. Vulkan remains the viable GPU comparison: the older baseline used MoltenVK 1.4.1, while the 2026-08-10 recheck used MoltenVK 1.4.2 and produced no garbage output. See [BACKEND_RESEARCH.md](BACKEND_RESEARCH.md) for sources and the completed Vulkan follow-up.

## Installed Homebrew build

Homebrew `llama.cpp` b7060 was built for x86_64 with Accelerate/BLAS and exposed no GPU device:

```text
Available devices:
  BLAS: Accelerate
```

Using the same 8B Q4_K_M model with `-ngl 0`, `-p 128`, `-n 32`, and one repetition:

| Threads | Prompt tok/s | Generation tok/s |
|---:|---:|---:|
| 4 | 10.57 | 0.93 |
| 8 | 10.70 | 1.44 |
| 16 | 9.84 | 1.36 |

The old build favored 8 threads. The newer source CPU build is faster, so always record the build commit with benchmark results.

## Thermal observations

- After cumulative source builds and inference tests, `pmset -g thermlog` recorded `CPU_Speed_Limit = 62` and `CPU_Scheduler_Limit = 100`.
- During the later aggressive tuning sweep, the CPU speed limit briefly reached 29 and GPU thermal level reached 96; after roughly 60 seconds idle, CPU/GPU thermal levels returned to 100/50.
- `pmset` reported no thermal warning or performance warning.
- The unprivileged battery sensor reported roughly 31–32 °C; this is not CPU/GPU core temperature.

### Controlled Ornith thermal run

After a 60-second cooldown, a fresh router `/completion` request generated exactly 256 tokens from a 50-token prompt with `cache_prompt=false` and `ignore_eos=true`. The request returned HTTP 200:

```text
server prompt:     50 tokens / 3,901.79 ms = 12.81 tok/s
server generation: 256 tokens / 11,508.05 ms = 22.25 tok/s
server total:      306 tokens / 15,409.84 ms
curl wall time:    22.741 s
```

Unprivileged thermal sysctls sampled every two seconds showed `cpu_thermal_level=100` throughout, while `gpu_thermal_level` rose from **50 → 65 → 82 → 100** during generation and remained at 100 through the final sample. Decode checkpoints declined only modestly from 22.91 to 22.37 tok/s across the run. This short test therefore shows GPU heat buildup but **no severe within-request performance collapse**. These levels are thermal-management indicators, not core temperatures; `powermetrics` requires root on this installation.

See [README.md](README.md) for interpretation and external heat references.

## Actual Vulkan Flash Attention dispatch instrumentation (2026-08-15)

The first timing runs emitted no FA records because Prism conservatively disables AMD subgroup shuffle under `__APPLE__`. That makes Vulkan `GGML_OP_FLASH_ATTN_EXT` unsupported on the Radeon/MoltenVK path, even when the graph requests Flash Attention. An FA-scoped opt-in was added; the global device capability remains conservative for all non-FA operations:

```text
GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1
```

With that variable set, the backend executed the real scalar Vulkan FA kernels. `GGML_VK_FA_TIMING=1` records separate GPU timestamp pairs for FA main and `split_k_reduce` dispatches using a separate query pool, preserving the existing perf-logger query indices.

A short timing run produced, for example:

```text
Vulkan FA timing: flash_attn main split_k=4 KV=4352 N=2: 172.22 us
Vulkan FA timing: flash_attn split_k_reduce split_k=4 KV=4352 N=2: 2.15 us
Vulkan FA timing: flash_attn main split_k=4 KV=4352 N=2: 3.16 us
Vulkan FA timing: flash_attn split_k_reduce split_k=4 KV=4352 N=2: 0.76 us
```

Controlled one-sample A/B at `n_depth=4096`, F16/F16 KV, `p512/n2`, `t8/b128/ub128`, Vulkan0:

| Configuration | Prompt tok/s | Generation tok/s | Interpretation |
|---|---:|---:|---|
| FA off | 70.89 | 32.79 | Vulkan non-FA baseline |
| FA on, default Apple/AMD gate | 53.04 | 5.78 | FA graph fallback; not Vulkan FA |
| FA on + `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` | 55.06 | 25.53 | Actual Vulkan FA path |

The opt-in path produced non-garbled completion output and passed a short `llama-completion` smoke. It is not enabled by default because this bypasses a known MoltenVK/AMD subgroup correctness workaround and actual FA remained slower than FA-off in this shape. The next work should be repeated correctness tests across model shapes and deeper contexts before considering any broader subgroup change.

## Single-submit decode experiment (2026-08-15)

`GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1` suppresses intermediate Vulkan submissions only for AMD/MoltenVK graphs whose compute nodes all have one row. It is disabled when perf logging or FA timing is active and does not change the default submission policy.

Bonsai 1.7B Q2_0, FA off, F16/F16 KV, `n_depth=4096`, `p512/n2`, `t8/b128/ub128`, five repetitions per fresh process:

| Configuration | Prompt tok/s | Generation tok/s | Generation samples |
|---|---:|---:|---|
| Baseline | 71.33 | 57.18 | 35.87, 61.92, 62.58, 62.76, 62.76 |
| Single-submit opt-in | 71.06 | **58.42** | 36.00, 64.44, 64.11, 63.89, 63.69 |

Including the first sample, generation improved about 2.2%; excluding the first sample, the means were 64.03 versus 62.50 tok/s (+2.4%). Prompt throughput was effectively unchanged. A gated `llama-completion` smoke passed. Retain as an experimental opt-in only and test other models/contexts before considering a default.

The other non-FA candidates were rejected. MMVQ is unavailable for Q2_0 on this Radeon because the required accelerated integer-dot path is absent. Device-local allocation was already slower in earlier tests. An opt-in large-DMMV workgroup trial reduced generation from 47.19 to 41.87 tok/s and its completion smoke timed out. The remaining F16 attention mat-vec hotspot uses the conservative shared-memory reduction path; a subgroup-arithmetic override is not acceptable on this MoltenVK/AMD setup because of correctness risk. A custom four-row DMMV shader is possible future research, but requires separate shader variants and extensive numerical testing.

## Cross-model sweep attempt (2026-08-19)

The approved all-model sweep used Vulkan0, FA off, F16/F16 KV, `p128/n32`, `n_depth=4096`, `t8/b128/ub128`, explicit Vulkan token-embedding placement, and `GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1`. Only two models completed before severe thermal/power throttling made the remaining runs invalid:

| Model | Prompt tok/s | Generation tok/s | Result |
|---|---:|---:|---|
| Gemma 4 e4b QAT | 24.44 | 31.15 | Completed, 3 repetitions |
| Ternary Bonsai 1.7B Q2_0 | 33.82 | 47.08 | Completed, 3 repetitions |
| GPT-OSS 20B Q4_K_M | — | — | Timed out during Vulkan startup/execution |
| Gemma 4 12B QAT | — | — | Timed out |
| Ternary Bonsai 4B/8B Q2_0 | — | — | Timed out after thermal throttling began |
| Bonsai 8B Q1_0 | — | — | Timed out after thermal throttling began |
| Ternary Bonsai 27B Q2_0 | — | — | Timed out after thermal throttling began |

Battery fell from full charge to about 41% during the run. The machine ended on AC power with `CPU_Speed_Limit=20` and `CPU_Scheduler_Limit=54`, so this was not a valid cross-model performance comparison. Raw logs are in `results/all-models-vulkan-partial-20260819T111257Z.json` and `.log`; rerun the larger models only after cooling on AC power.

## Cross-model sweep retry: GPT-OSS, smaller Bonsai, Gemma 4 12B QAT (2026-09-08)

The 2026-08-19 sweep left five models unmeasured after thermal/power throttling; this retry covers the MoE model, the untested smaller ternary Bonsai sizes, and Gemma 4 12B QAT, deliberately excluding Ternary Bonsai 27B (largest, highest thermal risk, not part of this request). Each model ran as its own `llama-bench` invocation — not one combined sweep — with an explicit cooldown to `machdep.xcpm.gpu_thermal_level=50` (the documented resting baseline) between runs, starting from AC power at 100% battery with both thermal sysctls at their idle floor. Settings matched the 2026-08-19 sweep exactly for comparability:

```text
llama-bench -m MODEL -p 128 -n 32 -d 4096 -r 3 --delay 3 -t 8 -b 128 -ub 128 \
  -ctk f16 -ctv f16 --device Vulkan0 -ngl 99 -sm none -mg 0 -fa off --no-host 0 \
  -ot token_embd.weight=Vulkan0 --no-warmup -o json
GGML_VK_AMD_MOLTENVK_SINGLE_SUBMIT=1
```

GPT-OSS additionally used `--n-cpu-moe 12`, the offload point this repo already established as fastest in the "GPT-OSS 20B MoE offload matrix" above. Its absence is almost certainly why GPT-OSS timed out in the original sweep: with `--n-cpu-moe` at its default of 0, every MoE expert stays GPU-resident, which the offload matrix already showed produces an ~11 GB Vulkan model buffer on an 8 GB card and a multi-minute stall rather than a hang — llama-bench's fixed timeout simply cut it off first.

| Model | Prompt tok/s | Generation tok/s | GPU thermal after | Result |
|---|---:|---:|---:|---|
| Ternary Bonsai 4B Q2_0 | 24.57 | 32.69 (18.15, 39.97, 39.94) | 95 | Pass; high sample variance, first rep is a cold-cache outlier |
| Ternary Bonsai 8B Q2_0 | 16.22 | 28.98 | 78 | Pass |
| Gemma 4 12B QAT | 9.74 | 18.45 (17.57, 18.84, 18.93) | 71 | Pass; roughly in line with the earlier no-depth baseline of 10.64/17.76, though depth-4096 prefill and cold `p128/n32` are not a like-for-like comparison |
| GPT-OSS 20B Q4_K_M, `--n-cpu-moe 12` | 19.50 | 13.65 (10.22, 15.38, 15.36) | 100 | Pass; previously timed out with the default `--n-cpu-moe 0` |

All four completed cleanly with no timeouts, and the machine stayed on AC power at full charge throughout — the deliberate one-model-at-a-time cadence with cooldowns avoided the thermal/power collapse that invalidated the earlier combined sweep. Ternary Bonsai 4B and 8B Q2_0 had no prior benchmark numbers in this file at all (only 1.7B and 27B were previously measured); both are now covered. GPT-OSS 20B's generation number here (13.65 tok/s at depth 4096, `p128/n32/r3`) is not directly comparable to the shallower-context `p512/n16` batching-matrix numbers above; use this row for cross-model-sweep comparisons and the batching matrix for tuning `-ncmoe`/batch size in isolation.

Raw JSON is in `results/bonsai4b-20260908T161833Z.json`, `results/bonsai8b-20260908T162437Z.json`, `results/gemma12b-20260908T163146Z.json`, and `results/gptoss20b-20260908T164253Z.json`.

## Sweep completion: Ternary Bonsai 27B and Bonsai 8B Q1_0 (2026-09-08)

The two models intentionally skipped in the retry above — the largest-parameter, highest thermal-risk ones from the original 2026-08-19 sweep — were run the same day, same one-model-at-a-time cadence with cooldown to `gpu_thermal_level=50` between runs, same command as above (`p128/n32/d4096/r3`, `-fa off`, `--n-cpu-moe` not applicable to either). This completes the full seven-model 2026-08-19 sweep list.

| Model | Prompt tok/s | Generation tok/s | GPU thermal after | Result |
|---|---:|---:|---:|---|
| Ternary Bonsai 27B Q2_0 | 2.66 (2.75, 2.66, 2.56) | 6.28 (6.28, 6.29, 6.28) | 70 | Pass; consistent with the earlier depth-4096 baseline of 3.78/6.09 within run-to-run variance |
| Bonsai-8B-Q1_0 | 11.76 (10.26, 12.53, 12.48) | 26.07 (23.85, 26.22, 28.15) | — | Pass |

The full `llama-bench` run for Ternary Bonsai 27B took about 27 minutes wall-clock (17:30:25–17:57:51 UTC) — it is a genuinely slow model on this hardware at depth 4096, not something that was timing out due to a fixable configuration issue. **Metadata correction:** the GGUF's own `model_type` field reports `qwen35 27B Q2_0` — this is the Qwen3.5 architecture family, not "Qwen3.6" as an earlier web-search summary (cited in `OPTIMIZATION_RESEARCH.md`'s speculative-decoding section) implied about its "hybrid-attention backbone." Treat that Qwen3.6 mention as an unverified secondary-source claim, not a model-card fact confirmed from the file itself.

Raw JSON is in `results/bonsai27b-20260908T173019Z.json` and `results/bonsai8b-q1-20260908T175903Z.json`.

## MoltenVK Metal argument buffers disabled by default (2026-09-12)

Validation of the `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` lead recorded in `OPTIMIZATION_RESEARCH.md` (previously "promising, needs more validation" — a single model, `r3`, one session). This pass ran the three models that lead asked for, `r5`, **one model at a time**, each preceded by a cooldown to `machdep.xcpm.gpu_thermal_level <= 50`, on AC power at full charge. Settings match the cross-model sweeps elsewhere in this file:

```text
llama-bench -m MODEL -p 128 -n 32 -r 5 -t 8 -b 128 -ub 128 \
  -ctk f16 -ctv f16 --device Vulkan0 -ngl 99 -sm none -mg 0 -fa off --no-host 0 \
  -ot token_embd.weight=Vulkan0 --no-warmup -o json
```

Because the first sample after process start is a known one-time outlier (see below), the table reports **steady state** = the mean of samples 2-5, with all five samples shown.

| Model | Arg buffers | Prompt tok/s (steady) | Prompt samples | Gen tok/s (steady) | Gen samples |
|---|---|---:|---|---:|---|
| Ternary Bonsai 8B Q2_0 | on (default) | 15.65 | 15.58, 16.02, 16.00, 15.89, 14.74 | 36.82 | 36.22, 36.87, 37.08, 36.95, 36.99 |
| Ternary Bonsai 8B Q2_0 | **off** | **28.25 (+80%)** | 9.30, 28.37, 28.32, 28.31, 28.00 | 38.25 (+3.9%) | 18.12, 39.08, 38.52, 38.46, 36.93 |
| Llama 3 8B Q4_K_M | on (default) | 17.08 | 15.18, 17.09, 17.05, 17.08, 17.11 | 28.12 | 28.47, 28.44, 28.14, 27.87, 27.69 |
| Llama 3 8B Q4_K_M | **off** | **29.06 (+70%)** | 21.81, 29.27, 29.12, 29.04, 28.81 | 28.15 (+0.1%) | 28.44, 28.48, 28.21, 27.83, 27.77 |
| Gemma 4 12B QAT | on (default) | 10.56 | 10.40, 10.56, 10.59, 10.58, 10.37 | 12.16 | 12.94, 11.95, 11.93, 11.99, 12.01 |
| Gemma 4 12B QAT | **off** | **17.20 (+63%)** | 11.91, 17.31, 17.12, 16.20, 14.19 | 13.79 (+13%) | 13.98, 14.44, 13.90, 13.42, 13.20 |

The prompt-processing win reproduces across all three models and across three different quant formats (TQ2_0 ternary, Q4_K_M, Q4_K_XL QAT), at 63-80%. Generation is unchanged to modestly better — never worse. Wall-clock for the whole `llama-bench` invocation also dropped in every case despite the cold first sample (Bonsai 51s->39s, Llama 58s->34s, Gemma 110s->85s). The Gemma prompt samples decay across the run (17.31 -> 14.19) as the GPU heats toward thermal level 117-120; that is thermal, not the setting.

### The cold-start cost is once per process

This was the open question from the original lead. With `r5` it is unambiguous: **only sample 1 is slow**, and samples 2-5 hold steady. The penalty is paid once when the process first builds its Metal pipeline-state/binding-table objects without argument buffers, not per benchmark repetition and not per request. For a long-lived `llama-server` this is absorbed entirely by the startup warm-up, which is why the app can take the setting unconditionally.

### Correctness: bit-identical, not merely "looks fine"

The earlier lead only had one short completion behind it. This pass ran a deterministic completion (`--temp 0 -s 42 -n 120`, fixed prompt, `-fa off`) under both settings for each model and **diffed the two outputs byte-for-byte**:

| Model | Output diff, arg buffers on vs off |
|---|---|
| Ternary Bonsai 8B Q2_0 | Identical |
| Llama 3 8B Q4_K_M | Identical |
| Gemma 4 12B QAT | Identical |

Identical output under a fixed seed is much stronger evidence than "the sentence reads correctly": the setting is not perturbing numerics at all, it only changes how MoltenVK binds resources to Metal. Note that Gemma 4 12B QAT emits degenerate text for this raw-completion prompt (`$ \text \text ... 0000`) — but it does so **identically in both arms**, so it is a pre-existing model/prompt interaction unrelated to this change.

### App configuration (`-ub 32`) behaves differently, as expected

The assistant runs Bonsai TQ2_0 at `-b 512 -ub 32` (the P3 ternary microbatch peak), which deliberately avoids ggml-vulkan's batch-GEMM path. Since the batch GEMM is exactly what argument buffers penalize, the prompt win largely disappears there and the gain moves to decode. Measured on the app's own model and binary (`Projects/llama.cpp/build`, `Ternary-Bonsai-8B-Q2_0_g64.gguf`, `r5`):

| Config | Prompt tok/s (steady) | Gen tok/s (steady) |
|---|---:|---:|
| `-b 512 -ub 32`, arg buffers on | 122.18 | 37.83 |
| `-b 512 -ub 32`, arg buffers **off** | 124.27 (+1.7%, noise) | **39.99 (+5.7%)** |

The argument-buffers-off run started *hotter* (gpu_thermal_level 50 vs 36) and still won on generation, so the decode gain is real rather than a thermal artifact. Raw JSON for every run above is in the session scratch, summarized here.

### Applied as the default

`run_benchmark.sh` now exports `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` on the vulkan leg, controlled by a new `MVK_ARG_BUFFERS` env var (default `0`; set `MVK_ARG_BUFFERS=1` to restore MoltenVK's default and reproduce the slower path). `app/rust-core` sets the same variable when it spawns `llama-server`. End-to-end verification through the patched harness: Bonsai 8B `BACKEND=vulkan REPS=3` reported 28.51 prompt / 39.84 generation tok/s, matching the standalone measurement, and the Llama 3 8B smoke test passes with the setting active.

## Qwen3.6-28B-REAP20-A3B IQ3_XXS partial-offload (2026-09-12)

`barozp/Qwen3.6-28B-REAP20-A3B-GGUF`, `Qwen3.6-28B-REAP20-A3B-IQ3_XXS.gguf` (10.0 GiB file, GGUF reports `qwen35moe 35B.A3B IQ3_XXS`, 28.2B params, 3.06 bpw, 40 blocks, 205 experts/layer with 8 active, 2048 embedding, 262K native ctx). Mainline `Projects/llama.cpp/build` (`67672dc`), `p128/n32/r3`, `t8/b128/ub128`, `-fa off`, `--device Vulkan0 -ngl 99 -sm none -mg 0`, `c2048`:

| Config | Prompt tok/s | Generation tok/s | Result |
|---|---:|---:|---|
| `--n-cpu-moe 20` (20 layers' experts on GPU) | — | — | **Crash**: `matmul_id_subgroup_iq3_xxs_*` compute-pipeline creation fails (`ErrorInitializationFailed`, SIGABRT) — the IQ3_XXS MoE-expert subgroup kernel does not compile on MoltenVK/AMD. Same failure class as #13450. `--n-cpu-moe 12` re-verified 2026-09-12: identical abort in ~39s, so *any* GPU-resident expert count below 40 is fatal, not just 20. |
| `--n-cpu-moe 40` (all experts CPU) | 12.80 | 4.04 | Pass; smoke coherent on both mainline and Prism trees |
| `--n-cpu-moe 40` + default op-offload, `p128` | — | — | **Crash**: with op-offload on (default), 128-row prompt batches migrate CPU expert ops back to Vulkan and hit the same broken kernel. Small prompts/decode (≤13 rows) stay CPU-side and survive. |

Two mandatory flags for this model, both non-obvious: `--n-cpu-moe 40` (any GPU-resident expert aborts) **and** `--no-op-offload 1` (otherwise long prompts re-trigger the crash even with all experts CPU-placed). The Prism tree predates `--no-op-offload` and runs the model fine at small prompts. Thermals stayed clean (`CPU_Speed_Limit=100`, no warnings). At 4.04 gen tok/s it trails Ternary 27B Q2_0 (10.58, full GPU) and GPT-OSS 20B Q4 partial (13.65) — the all-CPU-expert placement plus mainline's unpatched hybrid-attention path cost real speed. It is a reasoning-quality option, not a speed pick.

Raw logs: `results/qwen36-iq3xxs-n20-smoke-*.log` (crash), `results/qwen36-iq3xxs-cpumoe-smoke-*.log` (pass), `results/qwen36-iq3xxs-ncmoe40-nopo-bench-*.log` (numbers), `results/qwen36-iq3xxs-prism-probe*.log`.

## Flash attention timing instrumentation rewritten (2026-09-13)

`GGML_VK_FA_TIMING`, lost with the working tree on 2026-09-08, has been re-implemented from the
behavioral description in the 2026-08-15 section above and is now committed as
[`VULKAN_GPU_TIMING.patch`](VULKAN_GPU_TIMING.patch) rather than left as an uncommitted edit.
Applies to the prism tree (`~/llama.cpp`, `9ca265a57`), not the upstream tree.

It records a GPU timestamp pair around each flash attention dispatch — the main kernel and, when
`split_k > 1`, the `split_k_reduce` pass — in **its own query pool**, so the `GGML_VK_PERF_LOGGER`
query indices are untouched and both can be enabled in the same run. Output matches the original
format:

```text
Vulkan FA timing: flash_attn main split_k=4 KV=4352 N=2: 6.78 us
Vulkan FA timing: flash_attn split_k_reduce split_k=4 KV=4352 N=2: 2.62 us
```

### One required change beyond the original description

The restored `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS` opt-in was **incomplete**: it covered the FA
tuning-params path but not `ggml_backend_vk_supports_op`, which gates `GGML_OP_FLASH_ATTN_EXT` on
the *global* `device->subgroup_shuffle`. The device-init blanket AMD/MoltenVK disable sets that
false, so FA was rejected before any tuning-params opt-in could run and the Vulkan graph contained
no FA op at all — reproducing the "first timing runs emitted no FA records" symptom from
2026-08-15 exactly. The patch routes that gate through `ggml_vk_fa_subgroup_shuffle_enabled()` as
well. Behavior with the env var unset is unchanged, which was verified directly (see below).

### Verification (Ternary Bonsai 1.7B Q2_0, Vulkan0, `-ngl 99 -sm none -mg 0`, cooled, `gpu_thermal_level` 39)

| Check | Result |
|---|---|
| `GGML_VK_FA_TIMING=1` + subgroups opt-in, `-fa 1 -p 32 -n 4` | 252 records, `split_k=1 KV=256 N=32` |
| Same at `-d 4096 -n 2` (split_k path) | both labels emit, `split_k=4 KV=4352 N=2`, main ~6.8 us / reduce ~2.5 us |
| No env vars, `-fa 0` | 0 records |
| `GGML_VK_FA_TIMING=1` alone, no subgroups opt-in | 0 records, clean exit (FA correctly unsupported) |
| `GGML_VK_PERF_LOGGER=1` + `GGML_VK_FA_TIMING=1` together | both print; perf-logger table intact incl. its own `FLASH_ATTN_EXT` row |
| `llama-completion`, seed 1234, FA on + instrumented vs FA off baseline | **byte-identical output** |

The shape recorded at depth 4096 (`split_k=4 KV=4352 N=2`) matches the 2026-08-15 log exactly, and
the reduce/main ratio is the same order, so this is the original tool's behavior rather than a
lookalike.

### Caveat on what the numbers mean

Timestamps use `eAllCommands`, so like the perf logger each pair measures "everything submitted so
far has drained" rather than an isolated dispatch; under concurrent dispatch the leading edge can
absorb prior overlapping work. Treat the values as relative, within one run.

The correctness smoke here covers **Bonsai only**. `GGML_VK_ALLOW_AMD_MOLTENVK_SUBGROUPS=1` remains
Llama/Gemma-unsafe per the 2026-09-08 rejection, and this patch does not change that — it only makes
the existing opt-in reach the gate that was blocking it.

## The `m=256` matmul cliff is a measurement artifact (2026-09-13)

The "top lead" in [OPTIMIZATION_RESEARCH.md](OPTIMIZATION_RESEARCH.md) — a suspected
workgroup-tile/alignment cliff at `m=256` in the batched f16 attention matmul, claimed to be worth
22-25% of the prompt graph — was chased and **does not exist**. The recommended fix (force a
different tile) would have optimized a phantom.

Two temporary diagnostics were added to the prism tree for this, both in
[`VULKAN_GPU_TIMING.patch`](VULKAN_GPU_TIMING.patch): `GGML_VK_MM_TRACE=1` prints the pipeline and
conversion flags chosen for every matmul, and `GGML_VK_MM_TIMING` extends the FA timestamp-pair
mechanism to the matmul path (`=1` brackets each sub-dispatch, `=node` brackets the whole node).

### Step 1: both members select the same tile

```text
slow  MM f16 m=256 n=32 k=128 batch=32 | pipeline=matmul_f16_aligned_s          wg_denoms=32x32 align=32 aligned=1 split_k=1 x_non_contig=1 y_non_contig=1 qx_deq=1 qy_deq=1
fast  MM f16 m=128 n=32 k=256 batch=32 | pipeline=matmul_f16_f32_f16acc_aligned_s wg_denoms=32x32 align=32 aligned=1 split_k=1 x_non_contig=0 y_non_contig=0 qx_deq=0 qy_deq=0
```

Same tile, same alignment, same `split_k`. There is no cliff to force around. In the non-coopmat2
branch of `ggml_vk_guess_matmul_pipeline` the selection is driven by `n <= 32`, which is true for
both, so `m` never enters the decision. The only real difference is operand contiguity: the QK^T
member reads a strided KV-cache view and a permuted Q, so both operands get copied to contiguous
f16 first.

### Step 2: the copies are not the cost either

Bonsai 8B Q2_0, `p32`, Vulkan0, `-ngl 99 -sm none -mg 0 -fa 0`, cooled (`gpu_thermal_level` 36),
`GGML_VK_MM_TIMING=1`, per-sub-dispatch brackets on the `m=256` node:

| Region | total | mean | share of node |
|---|---:|---:|---:|
| **pre** (node entry → first dispatch) | **62,510.6 us** | 1736.41 us | **96%** |
| x_copy (strided K → contiguous f16) | 611.0 us | 16.97 us | 0.9% |
| y_copy (permuted Q → contiguous f16) | 955.7 us | 26.55 us | 1.5% |
| matmul | 1,182.5 us | 32.85 us | 1.8% |

The matmul this lead proposed to re-tile is **1.8% of the node it was blamed for**.

### Step 3: the node total is real, so the perf logger was not wrong — its attribution was

`GGML_VK_MM_TIMING=node` brackets the whole function, and in the same process it agrees with the
perf logger to within 0.1%: 62,228.9 us (bracket) vs 62,281.8 us (perf logger). So the node really
does cost ~62 ms; that cost simply isn't in any of its three dispatches. Running with
`GGML_VK_DISABLE_ASYNC=1` did not move it (75,166.7 us), so it is not async overlap.

The `pre` region contains the `prealloc_x`/`prealloc_y` scratch-buffer checks,
`ggml_pipeline_request_descriptor_sets`, and the `prealloc_*_need_sync` barriers. The QK^T node is
the **only** node in the graph that needs both scratch buffers (both operands non-contiguous), so it
is the node that waits on them. Every other shape shows the same `pre` region at smaller size
(`m=12288`: 19,379.6 us; `m=4096 k=12288`: 15,256.0 us), which is what a general per-node
serialization point looks like rather than anything specific to `m=256`.

### What this means for earlier numbers

Per-op GFLOPS figures from `GGML_VK_PERF_LOGGER` on this MoltenVK device are **not** per-op costs —
they include whatever the node stalls on. The impossible entry in the original table is the tell:
Gemma's "fast" member was reported at 74,198 GFLOPS/s, roughly 7x this GPU's f16 peak. Treat the
perf logger as a node-level attribution tool, not an op-level one, and confirm anything surprising
with dispatch-level brackets.

### Replacement lead (not yet attempted)

The shared `prealloc_x`/`prealloc_y` scratch buffers are reused by every layer, so each layer's
attention node must wait for the previous layer's users of those buffers — a WAR hazard that
serializes at exactly one point per layer. Whether any of that ~62 ms is *recoverable* is the open
question: a drain is only waste if the work being drained could have overlapped with something.
Double-buffering the scratch allocations, or giving each layer a distinct offset, would test it.
That should be measured before being believed, given what this section just found.
