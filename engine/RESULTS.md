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

## Strata's GPU expert-cache logic, Qwen3.6-35B-A3B, and a Vulkan kernel port (2026-10-14)

Starting point: can [Niko1221/Strata](https://github.com/Niko1221/Strata) (or its fork
[robertkarl/UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata)) run here, or be ported, to
get its GPU-resident hot-expert-cache behavior on this machine? Strata itself is CUDA/HIP/SYCL only —
no Vulkan, no macOS path. UnbiasedStrata's AMD support (`STRATA_ENABLE_HIP`) only works because HIP is
source-compatible CUDA C++; its ~26k lines of hand-written kernels (`src/kernels/cuda/`,
`src/prefill/`) have no Vulkan equivalent, and the hottest one (`moe_fused.cu`) is `sm_80+` tensor-core
PTX with nothing to port to on this hardware. Full engine port: not attempted, not realistic for this
repo. Full writeup and the one real, validated kernel port (`s2_gemv`, Strata's own 2-bit dequant GEMV,
exact match against Strata's own CPU reference on this GPU via MoltenVK) are in
[`strata-moltenvk-poc/README.md`](strata-moltenvk-poc/README.md).

What *is* backend-agnostic: mainline llama.cpp merged the same core idea (GPU LRU cache for MoE
experts kept in host RAM) as `--moe-cache-mib` on 2026-10-07 (ggml-org/llama.cpp#29887), implemented
against the generic `ggml_backend_*` API, not CUDA kernels. Branch `moe-cache-vulkan-5600m` in
`$HOME/Projects/llama.cpp` carries it forward from the Sep-12 checkout this repo had been pinned to
(779 commits behind), plus this repo's `ORNITH_VULKAN_FIX.patch` and a previously-uncommitted
MoltenVK architecture-detection workaround (`GGML_VK_FORCE_ARCHITECTURE`,
`GGML_VK_SHADER_CORE_COUNT` env overrides) that predated this session and would otherwise have been
lost on the next `git fetch`.

**`--moe-cache-mib` A/B, `llama-completion`, `--cpu-moe` baseline vs. `--cpu-moe --moe-cache-mib 3072`, same seed/prompt, `-n 64`–`96`:**

| Model | Host experts | Baseline decode | With 3 GiB cache | Decode-time hit rate | Net effect |
|---|---:|---:|---:|---:|---|
| Qwen3.6-28B-REAP20-A3B IQ3_XXS | 9417 MiB | 2.40 tok/s | 2.51 tok/s | 85.38% | +4.6% |
| Qwen3.6-35B-A3B UD-IQ3_XXS | 10594 MiB | 2.78 tok/s | 1.57 tok/s | 79.20% | −44% |

Both runs had a high decode-time hit rate (the cache mechanism is working correctly — this is the
same 72–89% range the upstream PR reports on CUDA cards) but the net wall-clock effect flipped sign
between the two models in these single, uncooled, back-to-back runs. No thermal-warning level was
recorded (`pmset -g therm`) and swap stayed flat (~85–210 MiB, unchanged) in every run, so this isn't
the memory-pressure failure mode this repo normally screens for — but it also wasn't repeated or
cooled between models, so the 35B regression is not yet trustworthy as a verdict on this flag; it
needs a `-r 3`-style repeat with cooldown before concluding `--moe-cache-mib` is net-negative here
specifically, versus the 28B result being the fluke. MoltenVK logged
`VK_EXT_external_memory_host` as unsupported on both models ("host memory will be staged, not
pinned") — **this claim was wrong and has since been corrected**, see below.

### Correction: the `external_memory_host` warning was a stale ggml check, not a MoltenVK or Metal limitation

Dispatched an Opus agent (full report: agent transcript this session, 2026-10-14) to investigate
whether MoltenVK could be patched to add real host-pointer-pinned-memory support, on the assumption
above that it didn't have it. That assumption was wrong on both counts it could have been wrong on:

- **MoltenVK 1.4.2 (the installed version) already implements `VK_EXT_external_memory_host`** —
  added in MoltenVK PR #1854, confirmed by `vulkaninfo` advertising it on both the 5600M and the
  Intel UHD 630. ggml's own `ggml-vulkan.cpp` unconditionally disabled it for any MoltenVK driver,
  citing MoltenVK PR #2622 (a host-memory-handle-type bug) as the reason — but #2622 merged into
  MoltenVK 1.4.1, so the installed 1.4.2 already has the fix the disable was waiting on. The gate
  just never got updated to know that.
- **Metal on this discrete, non-UMA AMD GPU genuinely supports true host-pointer import, not just in
  principle.** Apple's own "Choosing a resource storage mode for Intel and AMD GPUs" doc: a `Shared`
  storage mode buffer "resides in system memory accessible to both the CPU and the GPU" for both
  memory models it describes. `newBufferWithBytesNoCopy` backing a Shared buffer is a true,
  zero-copy host import on the 5600M, not a fallback copy.

Fixed in `ggml-vulkan.cpp` (committed on `moe-cache-vulkan-5600m`, `e4671b3`): parse MoltenVK's own
`driverInfo` version string (a plain `"1.4.2"`-style string, not the `driverVersion` field, which
MoltenVK uses for something unrelated) and only disable the extension below 1.4.1. Rebuilt and
confirmed clean: the "staged, not pinned" warning no longer appears, loads and runs correctly.

**But it barely matters, and here's why**, which the same investigation nailed down precisely: under
`--cpu-moe`, expert weights are plain CPU/mmap buffers and never touch this code path at all — the
pinned-memory path here only ever carries ~6 MB of small staging buffers (confirmed directly: two
successful host-pointer imports logged per run, 5,251,072 B + 995,328 B — everything that goes
through it). Measured decode effect of the fix: about 2% faster, direction consistent across 6 paired
runs (sign-test p≈0.03) but close to this hardware's run-to-run noise floor. Not nothing, but nowhere
near what "fixing the pinned-memory tax" sounded like it should be worth.

**What actually matters more — found as a side effect of this same investigation:** page-cache
residency. When free RAM gets tight relative to a model's mmap'd size, the OS evicts the model's
pages between runs, and the next run re-reads the *entire model from SSD* on first touch. Measured
**2.2x decode slowdown** (182 ms/token → ~390–450 ms/token) this way on the 28B model, confirmed via
`vm_stat` pagein counts matching the model's page count almost exactly, and load time jumping from
6–13 s to a steady 28 s. This is a far bigger lever than the cache A/B or the EMH fix above, and it
plausibly explains some of the variance in both tables above — none of this session's back-to-back
runs controlled for page-cache residency. Any future MoE benchmark on this machine should record
pageins per run (`vm_stat` before/after) or force residency (`--mlock`/`--no-mmap`) rather than
assume mmap's page cache stays warm between runs, especially for the 35B model (13 GiB, i.e. always
close to this machine's 16 GiB ceiling).

**Strata-style static tiered placement** (the leftover `run_strata_moe.sh` memory-gated `--n-cpu-moe`
sweep, fixed up — it predated this session with an invalid `-fa 0` and a wrong default model path —
then run against the real model): Qwen3.6-35B-A3B-UD-IQ3_XXS (34.66B params, 12.29 GiB), `llama-bench`
`p128/n32/r1`, Vulkan0, `-sm none -mg 0 -fa off -t 8`:

| `--n-cpu-moe` | Prompt tok/s | Decode tok/s |
|---:|---:|---:|
| 40 | 3.28 | 2.82 |
| 36 | 3.26 | 1.24 (outlier, `r1`, no repeats) |
| 32 | 3.60 | 3.02 |
| 28 | 3.44 | 2.97 |
| 24 | 3.56 | **3.22** (best of this sweep) |

Memory stayed safe throughout both the sweep and the A/B above (`memory_pressure` free% never dropped
below 79%, swap flat) — the download (13.2 GiB, `unsloth/Qwen3.6-35B-A3B-GGUF:UD-IQ3_XXS` to
`$HOME/llama.cpp/models/`) and every run here ran back-to-back with no cooldown, so model-to-model
comparisons above carry the same uncooled-thermal caveat as the cache A/B. `n=36`'s lone bad decode
sample is why `run_strata_moe.sh`'s own `NS` sweep should move to `-r 3` rather than `-r 1` before its
numbers are trusted individually.

### GPT-OSS 20B revisit at realistic context (`-c 4096`), and a quant-format trap

Earlier rows in this file used shallow `-c 512/1024`. At `-c 4096`, reproduced twice: `--n-cpu-moe 12`
gets **8.18 tok/s** decode steady-state (cold-start first run was 6.19 tok/s — don't trust a single
run after a big download). Full `--cpu-moe` is worse on every axis (4.23–4.55 tok/s decode) and pushed
swap to ~2.8–3.1 GiB transiently (self-resolved, never dangerous, but clearly worse) — `--n-cpu-moe 12`
remains the right config for this model. The MoE expert cache (`--moe-cache-mib`) **cannot activate on
GPT-OSS at all**, under either placement: `"no layer has all of its experts in host memory, MoE cache
is disabled"` every time. A first A/B that looked like a +32%/+119% win from the cache was reproduced
with the cache flag *removed entirely* — identical numbers. That was pure cold-start noise, not the
cache; always rerun the bare baseline before crediting a flag.

Separately, attempting a custom `IQ2_XXS` requant of GPT-OSS's expert tensors (`llama-quantize
--tensor-type "ffn_(up|down|gate)_exps=IQ2_XXS"`) silently fell back to `iq4_nl` (no size reduction at
all) because GPT-OSS's hidden dim (2880) isn't divisible by 256, which every super-block K-quant/IQ
type requires — this is also why the *stock* Q4_K_M quant already falls back on 145 of 459 tensors.
`Q2_0` (64-element blocks, 2880 ÷ 64 = 45) worked cleanly: 11.07 GiB → 6.52 GiB (4.44 → 2.61 bpw), no
fallback. Speed impact of that smaller quant was not benchmarked before the session moved on to a
different model; if picked back up, the question is whether PCIe-bound decode speed scales with the
smaller expert payload as a pure bandwidth story would predict.

## Bonsai-2 27B (Qwen3.8-27B-based ternary): fully GPU-resident dense beats PCIe-bound MoE here

Prompted by "MoE is usually faster than dense" not holding on this hardware (see the MoE-cache section
above: every MoE model tested stayed PCIe-bound). A dense model that fits entirely in VRAM pays its
weight-transfer cost exactly once, never per-token, which is the opposite failure mode. Confirmed via
[`prism-ml/Ternary-Bonsai-2-27B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
(`Ternary-Bonsai-2-27B-PTQ1_0.gguf`, 5.95 GiB, 1.75 bpw ternary):

- **Real correctness trap, caught before trusting any number:** this model's packed-ternary tensors
  (`GGML_TYPE_PTQ1_0`) need a Hadamard-activation runtime only the `PrismML-Eng/llama.cpp` fork has.
  The model card says stock llama.cpp "loads Q2_0 without warning and produces garbage" for the
  sibling packing — silently, no error. Loading against our own stale fork checkout (`prismml/master`,
  10,616 commits behind) failed loudly instead (`invalid ggml type 143` — good, a loud failure beats a
  silent wrong one) because that ref predates `GGML_TYPE_PTQ1_0` entirely; the right ref was
  `prismml/merge/upstream-20261011`. Branch `bonsai2-vulkan-5600m` in `$HOME/llama.cpp` (separate
  checkout from the `moe-cache-vulkan-5600m` one in `$HOME/Projects/llama.cpp` — this model needs the
  Prism fork's custom type system, which mainline doesn't have). Confirmed coherent output
  ("The capital of France is" → "Paris. Paris is the city of light...") before trusting any benchmark.
- **Fully GPU-resident, as expected:** 5.95 GiB model on an 8 GiB card, `-ngl 99` works cleanly.
- **Decode: 6.42–7.88 tok/s** at `-c 2048`, `-fa off` (varies run-to-run; not yet repeated with `-r 3`).
  Beats every MoE model tested this session (GPT-OSS's 8.18 tok/s is the only close comparison, and
  that needed real tuning to get there; Bonsai-2 just needed `-ngl 99`).
- **KV-cache quantization (`-ctk/-ctv q8_0`, `-fa on`, required for quantized V-cache) didn't yet pay
  off at moderate context:** at `-c 8192` and `-c 24576`, q8_0 KV (5.64–5.76 tok/s) and f16 KV
  (5.48–5.77 tok/s) performed essentially identically — the KV cache isn't yet big enough at these
  lengths for its precision to matter against the ~2 GiB of VRAM headroom left after the 5.95 GiB
  model. At `-c 65536` with q8_0 KV, decode collapsed to **0.54 tok/s** (a ~10x regression) with
  `common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to
  99, abort` — forcing `-ngl 99` overrode the auto-fit safety check and the run proceeded into a real
  VRAM overflow rather than refusing. The real ceiling is somewhere between 24576 and 65536; whether
  q8_0 moves that ceiling further out than f16 (the actual point of quantizing KV at all) was not yet
  isolated before the session redirected — that bisection is the obvious next step, not what's reported
  here. **Lesson for next time:** don't force `-ngl 99` past the point `--fit-target`/auto-fit warns;
  that warning is a real signal here, not noise (unlike the cosmetic `fit params` line that also fires
  harmlessly at shorter contexts that work fine).

### Consolidating every hardware-specific patch into one build per codebase

Two genuinely incompatible codebases ended up each needing their own copy of this session's
MoltenVK-specific fixes, since Bonsai-2's custom ggml types (`GGML_TYPE_PTQ1_0 = 143`) and Hadamard
runtime don't exist in mainline llama.cpp at all — porting either direction would mean porting a type
system, not a patch. What *was* portable (small, self-contained, already proven to cherry-pick clean
once) got carried onto both:

- `moe-cache-vulkan-5600m` (`$HOME/Projects/llama.cpp`, mainline + `--moe-cache-mib`): the EMH
  version-gate fix and the `GGML_VK_FORCE_ARCHITECTURE`/`GGML_VK_SHADER_CORE_COUNT` env overrides,
  applied directly (see the EMH correction section above).
- `bonsai2-vulkan-5600m` (`$HOME/llama.cpp`, Prism fork): same two fixes, carried forward a second
  time onto `prismml/merge/upstream-20261011`. This branch *already* had `--moe-cache-mib` for free —
  that upstream-merge ref (2026-10-11) postdates the moe-cache PR's merge into mainline (2026-10-07),
  so it came along automatically. Verified both patches coexist correctly: the EMH fix removes the
  staging warning and MoE-cache activates correctly (`Vulkan0 MoE cache size = 1023.26 MiB for 9417.19
  MiB of host experts`) on `Qwen3.6-28B-REAP20-A3B-IQ3_XXS.gguf`, and Bonsai-2 still produces coherent
  output, both on the same build.

Net result: `moe-cache-vulkan-5600m` is the one build for mainline-compatible models (Qwen, GPT-OSS,
anything standard-GGUF) with every mainline-side fix from this session. `bonsai2-vulkan-5600m` is the
one build for Prism-only ternary models (Bonsai-2) with the *same* MoltenVK fixes plus Bonsai-2's own
native support. That's the practical ceiling for "one build" here — one per codebase, not one overall,
because the codebases themselves don't merge.

## Qwen3.6-35B-A3B: the real `--n-cpu-moe` optimum, why the cache hurts there, and the iGPU experiment

Continuing the `--n-cpu-moe` sweep below the earlier best (24) found the actual optimum is lower and
sharper than it looked. `n_layer = 40` (confirmed from GGUF metadata), `-ngl 99` fixed throughout (never
lowered — layer offload isn't the lever being tuned here, `--n-cpu-moe`/placement is):

| `--n-cpu-moe` | Decode tok/s | Note |
|---:|---:|---|
| 24 | 3.22 | earlier sweep's best |
| **20** | **3.72** | **the real optimum** |
| 16 | 0.20 | VRAM overflow |
| 12 | 0.13 | VRAM overflow |
| 8 | 0.11 | VRAM overflow |

20 is a sharp edge, not a plateau: one step lower (16) and decode collapses ~18x. At `-c 4096` (real
context, not the shallow probes earlier in this file) `--n-cpu-moe 20` alone gets **3.38 tok/s** decode
— the best real number for this model all session.

**Layering `--moe-cache-mib` on top of that optimum is a clean regression, not noise.** With a
conservative 512 MiB cache added to `--n-cpu-moe 20`: decode fell to **0.28 tok/s** (~12x worse),
hit rate cratered to 48.57%/0.46% (vs. 85%+ when the cache was tested against a non-edge placement
earlier), swap peaked at 2.5 GiB. The reason is structural: `n=20` is already VRAM-maxed — that's
*why* it's the edge-optimal point — so there is no free VRAM slack left to hand the cache; turning it
on just consumes the margin that was keeping the static placement stable. **The cache helps when a
placement has real slack (the earlier full-`--cpu-moe` A/B); it actively hurts at an edge-optimal
static split.** Know which regime you're in before reaching for it.

### The iGPU-for-experts idea: structurally clever, a real scheduler fix needed, a clean net loss

Prompted by a real question: the discrete GPU is PCIe-bound reading host RAM, and the CPU is
PCIe-free but slow; the integrated Intel UHD 630 is *also* PCIe-free (UMA — no bus to cross to reach
system RAM at all) but has GPU-shaped compute. Could routing some MoE experts to the iGPU instead of
the CPU beat both?

**First attempt crashed, and it wasn't the fused-op problem it looked like.** `-ot
"blk\.3[6-9]\.ffn_(up|down|gate)_exps=Vulkan1"` with `-sm none -mg 0` aborted:
`ggml-backend.cpp:1089: pre-allocated tensor ... that cannot run the operation (NONE)`. Traced it to
source rather than guess: `ggml_backend_vk_device_supports_op` returns `true` unconditionally for
`GGML_OP_NONE` (checked directly — not the blocker), so the real cause is `-sm none -mg 0` meaning
"use exactly one GPU for compute" — Vulkan1 is visible for buffer allocation via `--device` but never
registered as a scheduler backend at all under that split mode, so a tensor pinned there has no
backend that can even nominally own it. Fix: `-sm layer` registers both devices. (The earlier "patch
the scheduler" framing was a reasonable hypothesis before reading the source — it turned out to be a
flag, not a bug.)

**`-sm layer` alone over-corrected:** it auto-splits *all 40 layers'* dense/attention weights across
both devices by relative free memory, not just the 4 explicitly-overridden expert layers — swap
ballooned to 2.7–4.3 GiB, an uncontrolled/confounded test. Fixed with `--tensor-split 999,1`: pins the
automatic split almost entirely to Vulkan0, leaving only the explicit `-ot` override's 4 layers on
Vulkan1. Swap back to a flat 400–700 MiB with this control in place.

**Result: correct, and dramatically worse.** Output was coherent ("The capital of France is" → "a
major European city and a major European centre of art, fashion" — sane). But: load time 368.7s (vs.
~100–160s typical), decode **0.08 tok/s** (vs. 3.38–3.72 tok/s for the same layers on CPU — roughly a
40x loss, not a win). The theoretical advantage (GPU-shaped compute, zero PCIe) didn't survive contact
with this specific iGPU's actual throughput and/or heterogeneous-device Vulkan synchronization
overhead. **Verdict: don't offload MoE experts to the Intel UHD 630 on this hardware — CPU placement
is substantially faster for the same tensors.**

**Side finding, independent of the above:** `--list-devices` reports Vulkan1 (the iGPU) has a fixed
free-memory ceiling of 1527 MiB — confirmed *not* a live reading by checking it at two very different
system memory-pressure points (82% free and 30% free system-wide); the number didn't move either time.
This is a fixed Metal/IOKit working-set budget for the integrated GPU, not something recoverable by
freeing RAM elsewhere on the machine — relevant to any future idea that assumes more iGPU headroom is
available than this.

**Process note, logged honestly because it happened:** the `--n-cpu-moe` sweep above was queued as one
batch (`20,16,12,8`) before the `n=16` result (collapse) came back; it should have been killed the
moment that trend was clear instead of letting `n=12` run a full ~2-minute reload only to confirm the
same collapse. No data integrity issue, just wasted wall-clock.

## Research round: four more directions, one ruled out architecturally, one real but inconclusive

### Speculative/lookahead decoding — ruled out structurally, not just by the earlier M-RoPE bug

This repo already rejected draft-model speculative decoding for this model lineage over an M-RoPE
decode bug (`OPTIMIZATION_RESEARCH.md`). Worth knowing it wouldn't have helped anyway, independent of
that bug: a community benchmark on **this exact model** (Qwen3.6-35B-A3B, dual RTX 3090, fast CUDA —
not a Mac/PCIe-bandwidth problem) found draft speculation net-negative, 139 tok/s baseline dropping to
65–85 tok/s with a draft model. The stated reason: verifying N candidate token positions in one pass
touches the *union* of experts activated across all N positions, not a shared subset — so the
expert-fetch cost per verification pass goes *up* with speculation depth rather than amortizing down.
That's the opposite of what speculation needs to pay off, and it's a property of this model's routing,
not of any particular hardware. Lookahead/Jacobi-style decoding (no separate draft model, so immune to
the M-RoPE mismatch specifically) doesn't exist as a built-in llama.cpp mode as of this search — only
n-gram "prompt lookup" (helps repetitive-text tasks like code edits, not general chat) and MTP draft
heads where a model ships one. **Verdict: don't pursue speculative/lookahead decoding further for this
model on this hardware — it's disproven at the architecture level, confirmed on hardware that doesn't
share our bottleneck.**

#### Follow-up: MTP self-speculative draft heads — tested directly, also a net loss, different mechanism

The paragraph above left MTP draft heads as an open exception ("where a model ships one") because MTP
uses the model's own trained continuation head on the same weights, not an external approximator — so
the union-of-experts argument that sank external draft speculation doesn't directly apply. Downloaded
`unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (`UD-IQ3_XXS`, 14.1 GB, MTP head tensors embedded in the same GGUF at
`blk.40.nextn.*` — no separate draft-model file needed) and tested it directly with `llama-cli
--spec-type draft-mtp` (the activating flag; `--spec-draft-n-max` alone is a depth limit and does
nothing without it — confirmed by first getting `no implementations specified for speculative decoding`
with the flag missing). Since the MTP head lives in the target model's own weights, llama.cpp's
`common_speculative_init_result` reuses the already-loaded target model for the draft context when no
`-md` is given (`common/speculative.cpp` line ~2649) — no second multi-GB model load, confirmed by swap
staying under ~1 GB used throughout.

Same `--n-cpu-moe 20` edge-optimal config as the non-speculative baseline (~4.5 tok/s decode). Result:
**100% draft acceptance (9/9 accepted, mean accepted length 2.00)** — the self-speculative head is
essentially perfectly calibrated to its own target model, as expected. Decode throughput anyway
collapsed to **0.51 tok/s, ~9x slower than the same config without MTP.** Mechanism: MTP still requires
a full extra forward pass per step (the draft head's own attention + FFN + CPU-mapped MoE experts ahead
of the target's verify pass), so every output token now pays the PCIe-bound CPU-expert-fetch cost
*twice* instead of once. On hardware with idle matrix-core throughput, that extra pass is close to free
and the 2x-per-call batching wins; on this card (no matrix cores, PCIe-bandwidth-bound expert streaming
already the dominant cost — see the `--moe-cache-mib` regression above) there is no slack to hide it in,
so a perfect accept rate still nets a loss. **Verdict: MTP confirmed not viable on this hardware too —
same PCIe-bandwidth bottleneck as every other speculative-decoding variant tried, just reached by a
different path (double forward pass vs. union-of-experts) since MTP has no separate draft model to
blame.**

### RDNA1 `mul_mat_vec` rows-per-workgroup tuning — real, applied, inconclusive on this exact chip

Found a community fork (`TechMakesArt/llama.cpp-bc250`) reporting AMD RDNA1 gets no special-case
tuning upstream at all — `rm_kq` (rows per workgroup for K-quant `mul_mat_vec`) stays at the generic
default of 2, while `AMD_GCN` gets 4. Their fork sets RDNA1 to 4 as well, measuring ~3% faster decode
on an AMD BC-250 (gfx1013) under RADV/Linux — not merged upstream, and explicitly flagged as needing
validation on other RDNA1 parts.

Applied the same change here (`e4671b3`'s sibling commit `1438c4d`), gated behind
`GGML_VK_FORCE_ARCHITECTURE=rdna1` — the env-var fix built earlier this session to correct MoltenVK's
architecture misdetection, **confirmed never actually exercised in any benchmark until this research
round** (grepped every log from today: zero hits). Two things worth separating:
- The architecture-detection fix *alone* (no `rm_kq` change) showed no measurable effect at `-fa off`
  (4.31 vs 4.14 tok/s, within noise) — expected, since the only RDNA1-gated upstream path found
  (flash-attention kernel selection) doesn't apply when FA is off, which is this repo's standing
  default on this hardware.
- The `rm_kq=4` patch itself, `r=3` in one `llama-bench` invocation: decode 4.35±0.05 → 5.25±0.58
  tok/s (+20% mean, but 10x the baseline's variance), prompt-eval 13.51±2.81 → 11.04±5.85 (worse
  mean, also high variance). **Inconclusive** — the variance is too wide within one back-to-back-reps
  invocation to trust either direction, and this chip (gfx1012) is a different RDNA1 part from the one
  the 3% figure was measured on, under a different driver stack entirely (MoltenVK/Metal vs.
  RADV/native Vulkan — the thing actually scheduling these dispatches isn't AMD's own hardware
  scheduler here). Committed anyway because it's zero-risk: dead code unless the env var is set, and
  honestly commented as unverified. **Next step if this gets revisited: a real cooled A/B — separate
  process launches with a cooldown between them, not `-r 3` in one invocation — before trusting a
  verdict either way.**

### REAP expert pruning beyond 20% — real method, no pre-built checkpoint exists yet

REAP (Router-weighted Expert Activation Pruning, ICLR 2026) permanently removes the lowest-scoring
experts from a MoE model — directly relevant here since fewer total experts means less to ever stream
from host RAM, attacking the actual bottleneck rather than working around it. The `Qwen3.6-28B-REAP20-A3B`
variant already in use all session is exactly this, at a 20% pruning rate. Checked for anything more
aggressive: nothing found above 20% for this model family as a pre-built GGUF (the paper's own 50%
results are on much larger models — Qwen3-Coder-480B, Kimi-K2 — not this one). Going further would
mean running Cerebras's own REAP pipeline (open-sourced, actively maintained) ourselves, which needs
calibration-data inference passes over the full model — a real but much bigger undertaking than
anything else in this file, and not attempted this session.

## GPT-OSS's MoE cache was never actually broken, and why bandwidth-slack explains everything else here

Earlier in this file, GPT-OSS 20B's expert cache is reported as architecturally incompatible
("no layer has all of its experts in host memory, MoE cache is disabled" on every attempt). That
finding does not reproduce on the current build. **It was wrong — almost certainly a stale binary at
the time**, the same failure mode this session already hit once before (the original Aug-26
`llama-server`/`llama-cli` segfault, fixed by a full rebuild). Rebuilt and retested clean:

```
Vulkan0 MoE cache size =  1021.15 MiB for 4841.02 MiB of host experts   (--n-cpu-moe 12, --moe-cache-mib 1024)
Vulkan0 MoE cache size =  2042.30 MiB for 9682.03 MiB of host experts   (--cpu-moe,       --moe-cache-mib 2048)
```

Confirmed via a debug instrumentation pass (temporary, not kept) printing each layer's
`is_host_weight` check directly: all three expert tensors per layer report `buffer=CPU_Mapped
usage=1 is_host=1` — a clean pass, no architecture-specific rejection anywhere in the code. There was
nothing to fix in `llama-moe-cache.cpp`; the cache genuinely works on this model.

**But it's a real, repeatable, worsening regression — at both tested arena sizes:**

| Config | Decode tok/s | Hit rate (ubatch≤8) | Uploaded |
|---|---:|---:|---:|
| `--n-cpu-moe 12` (no cache) | **8.18** | — | — |
| `--n-cpu-moe 12 --moe-cache-mib 1024` | 3.40 | 49.82% | 29,349 MiB |
| `--n-cpu-moe 12 --moe-cache-mib 2048` | ~0.29 (interrupted; live per-token deltas ~3.3–3.5s) | not reached | — |

A *bigger* arena made it *worse*, not better — the opposite of what simple hit-rate theory predicts,
and the reason why is bandwidth, not capacity: this GPU's PCIe link is already carrying the
`--n-cpu-moe` expert-streaming traffic, and every eviction the cache performs competes for that same
scarce bandwidth. 49.82% hits with 29 GiB of upload traffic for a 1 GiB cache means heavy churn, not a
working set that fits — and a bigger cache just gives that churn more bytes to copy per cycle on a bus
with no slack to absorb it.

This directly reconciles an outside data point: the same `llama.cpp-adaptive-kv-streaming` project
researched earlier in this session (see the Bonsai-2/KV-streaming section above) reportedly shows *no*
decode penalty on an RTX 4060 Ti, even at a zero-sized resident arena — because that card's PCIe Gen4
link plus genuine CUDA pinned-memory bandwidth has slack to hide a transfer behind. This 2019
laptop's PCIe link does not. **The practical conclusion is unchanged, now on firmer evidence: don't
use `--moe-cache-mib` with GPT-OSS on this hardware, at any arena size tried; `--n-cpu-moe 12` alone
remains the best real config (8.18 tok/s).**

### Real per-expert usage telemetry (not guessed)

The open question from this session's earlier web research ("is this model's routing flat like one
camp claims, or skewed like the RFC-driving camp claims?") can now be answered from the model's own
behavior instead of secondary sources. Added `LLAMA_EXPERT_USAGE_DEBUG=1` to `llama-completion`
(`91cb4a4`): taps the official `ggml_backend_sched_eval_callback` hook on the `ffn_moe_topk` tensor
`build_moe_ffn()` already names per layer — the actual expert IDs the router selected, counted live,
not inferred. Zero cost when unset.

First real run, GPT-OSS 20B, `--n-cpu-moe 12`, 123 real tokens (prompt + 96 generated), 492 real
selections sampled per layer (4 experts × 123 tokens):

| Layer | Top-5-of-32 share | Hottest expert |
|---:|---:|---:|
| 0 | 29.7% | 7.32% |
| 1 | 41.9% | 14.43% |
| 2 | 39.8% | 9.55% |
| 3 | 50.0% | 15.04% |
| 4 | 46.1% | 14.23% |
| 5 | 43.1% | 10.98% |
| 6 | 36.4% | — |

(Output was cut short at layer 6 of 24 — an atexit/logging-ordering quirk not chased down further;
the 7 layers captured are each a full, legitimate 492-selection sample, not partial.)

**Real finding: modest but genuine skew**, consistently in the 30–50% range for the top 5 of 32
experts per layer — meaningfully above the ~19.5% a uniform-chance baseline would produce at this
sample size, but nowhere near the "10% of experts, 80% of tokens" high-skew claim from that earlier
research. This is real, useful data — on hardware with PCIe slack, it would be enough to justify
profile-guided static placement (ranking experts by actual measured frequency across all layers,
rather than `--n-cpu-moe`'s naive first-N-layers cutoff) over the current naive heuristic. **On this
specific hardware it most likely still doesn't help**, for the same reason the cache itself doesn't:
a smarter static split still can't out-run a PCIe link with no bandwidth to spare, and we have no
evidence yet that a frequency-ranked split would actually reduce total bytes moved versus a
layer-prefix split enough to matter at this bus's throughput. Telemetry now exists to test that claim
properly if it's worth pursuing further; it wasn't tested this session.

## Fully VRAM-resident small-active MoE — the best decode result on this machine

Every earlier MoE result here was PCIe-bound because the expert set did not fit in 8 GiB. A MoE whose
*whole* expert set fits reads only its active parameters per token and never touches PCIe. Tested with
`llama-bench -ngl 99 -fa 0 -p 128 -n 128 -r 2` on the `bonsai2-vulkan-5600m` build (657685ac6), Vulkan0 only,
no `--n-cpu-moe`:

| Model | Quant | File | Active | pp128 | tg128 |
|---|---|---|---|---|---|
| OLMoE-1B-7B-0924-Instruct | Q4_K_M | 3.92 GiB | 1.7B | 68.8 | **112.7** |
| LFM2.5-24B-A2B (unsloth UD) | IQ2_XXS | 6.95 GiB | ~2B | 25.2 | **35.7** |

For scale: dense 8–9B Q4_K_M decodes at 20–27 tok/s, and the dense 27B ternary at 6.4–7.9. The 24B MoE is
~5x the 27B dense at a similar file size. Caveats: IQ2_XXS quality is unmeasured (run a quality check before
adopting), and prompt processing is weak (`mul_mat_id` batched path), so long prompts are the new bottleneck.
Candidate next steps: quality-check LFM2.5 at IQ2_M / Q2_K_XL (7.0 / 7.5 GiB, tight for KV), and profile
`mul_mat_id` prompt eval, which is the highest-value kernel target for MoE here.

## Forced integer-dot (MMQ) on MoltenVK — prompt processing +56–78% on Q4_K, decode unchanged

MoltenVK advertises `VK_KHR_shader_integer_dot_product` and `shaderIntegerDotProduct: true`, but reports
`integerDotProduct4x8BitPackedSignedAccelerated: false` (Metal exposes no packed dot4 on this AMD GPU), so
ggml-vulkan turns off its integer-dot pipelines (`int dot: 0`). A new opt-in `GGML_VK_FORCE_INT_DOT=1`
(branch `bonsai2-vulkan-5600m`, `ggml-vulkan.cpp`) skips that gate so the MMVQ/MMQ shaders are built and
run with MoltenVK's emulated dot. All runs `-ngl 99 -fa 0`, thermally cooled (`CPU_Speed_Limit=100`),
separate invocations. The earlier "pp is slower than decode" gap on this card is largely this missing path.

| Model | Config | pp128 | tg |
|---|---|---:|---:|
| OLMoE-1B-7B Q4_K_M | baseline | 68.3 | 110.9 |
| | `FORCE_INT_DOT=1` | 121.8 | 92.7 (MMVQ decode is slower) |
| | `FORCE_INT_DOT=1 DISABLE_MMVQ=1` | **121.6** | **110.9** |
| Ornith 1.0 9B Q4_K_M (throttled, relative only) | baseline | 13.8 | 9.6 |
| | `FORCE_INT_DOT=1 DISABLE_MMVQ=1` | 21.6 | 9.7 |
| LFM2.5-24B-A2B IQ2_XXS | baseline | 25.5 | 35.6 |
| | `FORCE_INT_DOT=1 DISABLE_MMVQ=1` | 26.5 | 35.7 |

Recommended setting: `GGML_VK_FORCE_INT_DOT=1 GGML_VK_DISABLE_MMVQ=1` (MMQ for prompts, original dequant mat-vec for decode).
Correctness: OLMoE wikitext-2 perplexity, 4 chunks at ctx 512, 9.058 baseline vs 9.131 forced (+0.8%), the
expected cost of quantizing activations to 8 bit. The gain is on Q4_K-class types; IQ2_XXS gains only ~4%.

**Measurement hazard:** this machine throttles hard under sustained load (`CPU_Speed_Limit` fell to 20–27).
Decode here is bound by CPU-side Vulkan dispatch, so a throttled CPU cut OLMoE decode from 111 to 10–20 tok/s with
the same binary. Check `pmset -g therm` before trusting any number. Running several GPU jobs at once also drove
swap to 7.6 GB and caused a Vulkan `ErrorDeviceLost`.

## Int dot is now the default on AMD/MoltenVK; ubatch sweeps (2026-10-14)

`bonsai2-vulkan-5600m` (`e09f82256`) and a port on `prism-intdot-5600m` (worktree `~/llama-prism-intdot`) now
keep the emulated integer dot on by default for AMD under MoltenVK and keep decode off MMVQ. Opt out with
`GGML_VK_DISABLE_INT_DOT=1`; `GGML_VK_FORCE_INT_DOT=1` still forces it on for other drivers. No env vars needed:
OLMoE p128 is 121.5 pp / 107.9 tg by default versus 69.2 / 107.1 with the opt-out.

**The `-b 128 -ub 128` used in the benchmark recipes and cross-model sweeps understates prompt speed.** llama.cpp's
default ubatch is 512. OLMoE Q4_K_M, `p512`, int dot on: ub 128 = 126, ub 256 = 184, **ub 512 = 244**, ub 2048 = 233
(ub 1024 gave one outlier run, 104 ± 139). With the old path at ub 512 it was 120.5, so int dot is a 2.0x gain at
the default batch. Use `-ub 512` for prompt measurements.

**Ternary Q2_0 is the exception, and int dot does not help it.** Ternary Bonsai 4B Q2_0 (`p512`):

| ub | 8 | 16 | 24 | 32 | 40 | 48 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pp tok/s | 109 | 108 | 159 | **210** | 17 | 21 | 25 | 29 | 28 | 25 |

Int dot on vs off is identical at every ub (210 vs 210 at ub 32): Q2_0 has no integer-dot matmul kernel. The cliff
above 32 is real and is why the app passes `-ub 32`. Lead: the small-tile matmul pipeline is fast for Q2_0 and the
medium/large tiles are ~8x slower, so forcing the small tile for Q2_0 (or fixing the larger pipelines) would remove the
workaround and might raise the 210 ceiling.

**App model does not load — in the Prism builds.** `app/models/Ternary-Bonsai-8B-Q2_0_g64.gguf` fails
in both Prism builds (`tensor 'output_norm.weight' has offset 174722688, expected 165015872`): it is
the Q2_0 **group-size-64** layout, and the Prism builds read the **g128** pack instead. That is the
mirror image of the 27B result below, and it means this file should load on **upstream** llama.cpp:
g64 (`QK2_0 = 64`, 18-byte block) is exactly mainline's `block_q2_0`, which is what
`Ternary-Bonsai-27B-Q2_g64.gguf` now runs on (see [linux/README.md](linux/README.md)). The failure is
a property of the Prism fork, not of the file, so the issue-tracker claim that it "does not load in
any available llama.cpp build" is wrong for an upstream build. (The app's `LLAMA_BIN` separately
points at `Projects/llama.cpp/build/bin`, whose `libllama` symlinks are broken.)

## Heat, threads and the card's real clocks (2026-10-15)

**Heat against thread count** (`engine/heat_vs_threads.sh`, data in `engine/heat_threads/`; ornith-1.0-9B Q4_K_M, `-ngl 99 -fa 0 -p 0 -n 384 -r 4`, frozen
binary, order 1,8,2,4,4,2,8,1, cooldown to GPU 60 C between runs, PowerGovernor telemetry every 3 s, two runs per setting):

| -t | tok/s | CPU W | GPU W | CPU C | GPU C | samples flagged throttled |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24.98 | 4.4 | 36.7 | 62 | 74 | 63% |
| 2 | 24.69 | 3.9 | 40.0 | 62 | 78 | 72% |
| 4 | 24.41 | 4.3 | 41.5 | 62 | 78 | 79% |
| 8 | 23.83 | 5.3 | 39.3 | 63 | 79 | 80% |

Thread count changes little: ~1 W of CPU power, ~5 C of GPU temperature, <5% decode speed. The dGPU (~40 W) is the heat source. Sustained decode (~24-25 tok/s)
sits ~15% below the cool-start 29-30 tok/s. `CPU_Speed_Limit` still fell to 35-41% in two runs with the CPU near 62 C: the platform cuts the CPU on the shared
cooling budget, not on CPU temperature. n=2 per setting; the two 1-thread runs differed by 2 tok/s. An earlier single-run version of this experiment was
confounded (the binary was rebuilt mid-run) and is kept in `heat_threads_v1_confounded/`. The app now launches `llama-server` with `-t 2`.

**Memory and core clock under load** (`ioreg -r -c IOAccelerator`, `PerformanceStatistics`, sampled during a 9B decode): idle is Memory Clock 626 MHz /
Core 0 / 5 W. Under decode the memory clock is 1380-1512 MHz (the figure is the HBM2 data rate: 1504 x 2048 bit / 8 = 385 GB/s, ~98% of the 394 GB/s spec),
so the memory ceiling is real and the card is not stuck at its idle memory clock. The core clock falls from ~1100 MHz to 770-970 MHz as board power reaches
42-50 W, so decode is power-limited at the card's ~50 W TGP. Cheaper dequant ALU work per byte should let the core clock stay higher.

**Guessed SMC GPU-power keys removed from PowerGovernor.** `PowerGovernor --smc-keys` (new, read-only) lists all 1161 SMC keys on this MacBookPro16,4. No key is a documented GPU
power limit. The former candidate list included `GPUC`, which exists here as a writable 4-byte key of unknown meaning, so the probe would have adopted it and written watt
values into it (and the writer swapped bytes twice). `gpuPowerCandidates` is now empty and the writer's byte order is fixed. Web search found no macOS mechanism that caps a
5600M's draw; GPU draw on this machine depends on display configuration and workload only.

**Independent review (Opus agent) of the llama.cpp patches** found and led to fixes for: `rm_kq=4` also moving IQ/FP4 types (now excluded), unvalidated `GGML_VK_RM_*`
values (now clamped 1-8), the Q2_0 tile force applying to every vendor (now AMD+MoltenVK only, env read once), and a banner that printed `int dot: 0` while the path was on. It also noted weak statistics: the
`rm_kq` +6% is a single model (a second model, Gemma e4b, was neutral), the perplexity check was 4 chunks of one model, and Q6_K/IQ/flash-attention int-dot correctness is unchecked.

**Engine ideas from the Opus research pass, not yet tested** (estimates, ranked by the agent): pass rows-per-expert, not token count, to the `mul_mat_id` tile selector (MoE prompt speed);
re-enable `subgroup_arithmetic` on AMD/MoltenVK behind an env var (also gates topk_moe and add+rms_norm fusion); fewer queue submits per token; unroll the Q4_K superblock loop;
re-quantize the Q6_K output tensor to Q5_K/Q4_K. The per-op "10-25 us" figure for tiny ops includes a barrier and timestamp that `GGML_VK_PERF_LOGGER` adds, so fusion gains need an
end-to-end A/B (`GGML_VK_DISABLE_FUSION`) before being believed.

## MoE prompt speed: select mul_mat_id tiles by rows per expert (2026-10-15)

The MoE matmul (`ggml_vk_mul_mat_id_q_f16`) passed the whole batch's token count as N to the tile selector, so with `-ub 512` it always chose the large
128-wide tile although each expert sees only about `nei0*nei1/n_as` rows (OLMoE: ~64). Passing rows per expert instead (AMD+MoltenVK default; commit on
`bonsai2-vulkan-5600m`; `GGML_VK_MOE_TILE_BY_BATCH=1` restores the old choice) was A/B tested on a frozen binary, interleaved, `-p 512 -b 512 -ub 512 -r 3`, CPU at full speed:

| Model | old tile choice | rows-per-expert |
|---|---:|---:|
| OLMoE-1B-7B Q4_K_M (64 experts) | 244.1 / 246.4 | 246.0 / 244.1 (no change) |
| LFM2.5-24B-A2B IQ2_XXS | 60.8 / 59.5 | 166.3 / 159.5 (2.7x) |

Decode is unchanged (LFM2.5 tg 35.3 vs 34.4; decode uses `mul_mat_vec_id`). Perplexity over 3 wikitext chunks at ctx 512 is identical to four decimals (14.2268 both ways).
With no env vars the shipped build gives LFM2.5 pp512 165 tok/s / tg64 35.3, against 56 / 34 with the opt-out. Only two MoE models were tested; MoE models with a different expert count are unmeasured.

## Subgroup arithmetic on AMD/MoltenVK is now the default (MoltenVK >= 1.4.2) (2026-10-15)

ggml-vulkan forced `subgroup_arithmetic` off for every AMD GPU on Apple (upstream issue 15846). That one flag also gated the shuffle-based mat-vec reduction,
the `topk_moe` router fusion and the add+RMS-norm fusion. It is now on by default for AMD under MoltenVK 1.4.2 or newer (this Mac: 1.4.2); older MoltenVK keeps the workaround;
`GGML_VK_DISABLE_AMD_MOLTENVK_SUBGROUP_ARITH=1` forces it off (`bonsai2-vulkan-5600m`, commit f7c633019).

Decode (`-p 0 -n 64/96 -t 2 -fa 0`), frozen binary, GPU cooled to <=60 C between runs where noted:

| Model | off | on |
|---|---:|---:|
| OLMoE-1B-7B Q4_K_M (MoE) | 113.1, 113.1 | 123.9, 122.3 (first A/B); default vs opt-out later: 120.6 vs 115.1 |
| LFM2.5-24B-A2B IQ2_XXS (MoE) | 34.9, 35.3 | 36.6, 36.7; default vs opt-out later: 36.9 vs 35.3 |
| Gemma 4 e4b QAT (cooled ABBA) | 41.17, 41.33 | 42.21, 42.07 |
| Ornith 1.0 9B Q4_K_M (cooled ABBA) | 29.15, 28.76 | 29.15, 29.64 (neutral) |

Prompt speed is unchanged in every case. The first uncooled dense runs showed apparent losses (Ornith 26.6 -> 23.9, Gemma 41.3 -> 38.0); they were thermal drift (both modes fell
to ~18.6 in the next round) and disappeared when the GPU was cooled between runs. Perplexity over 3 wikitext chunks at ctx 512: OLMoE 9.1635 both, Gemma e4b 21.8395 both,
Ornith 7.5829 off vs 7.5853 on (+0.03%). Gains are small and consistent: +4-9% on the two MoE models, ~+2% on Gemma, none on Ornith. Not tested: flash attention, quantized
KV cache, other quant families, and AMD Macs with other GPUs (the 1.4.2 gate keeps older MoltenVK on the old behavior but cannot tell GPUs apart).

## Q4_K mat-vec superblock unroll: no gain, rejected (2026-10-15)

Hypothesis (from an Opus research pass): the superblock loop in `mul_mat_vec_q4_k.comp` has a runtime trip count, so the compiler cannot unroll it, and a bandwidth-bound HBM2 card wants more loads in
flight. Tried 2x and 4x manual unrolling (several `calc_superblock` calls per trip plus a tail loop; patch kept in `engine/q4k_unroll_rejected.patch`). Cooled ABBA decode against a frozen baseline binary:

| Model | baseline | 2x | 4x |
|---|---:|---:|---:|
| Ornith 9B Q4_K_M | 27.89, 27.48 / 27.72, 27.59 | 27.68, 27.49 | 27.95, 27.69 (mean 27.82 vs 27.66, +0.6%) |
| OLMoE Q4_K_M | 110.20, 110.66 | n/a | 109.97, 110.43 |

The 12288x4096 Q4_K matvec measured 152.4 us baseline, 152.0 us at 2x and 145.1 us at 4x (single perf-logger samples), about -5% on that op but under 1% end to end, which is inside run-to-run
noise, and OLMoE did not move. Perplexity was identical (Ornith 7.5853 both). The loads were evidently already overlapping (rows are unrolled inside `calc_superblock`), so load-issue serialization is not what limits these
kernels. Remaining suspects are the power-limited core clock under load (it falls from ~1100 to 770-970 MHz at 42-50 W), ALU work per byte in the dequant, and fixed per-dispatch cost. The shader edit was reverted.

## Queue-submit tweaks: nothing worth changing (2026-10-15)

`ggml_vk_graph_compute` splits each graph into about 40 submissions by FLOPs. A temporary `GGML_VK_SUBMIT_DIVISOR` env var was swept on a frozen binary (cooled, order mirrored, `-p 0 -n 128 -r 3`, OLMoE decode tok/s):

| divisor | 1 | 4 | 10 | 20 | 40 (default) | 80 | 160 | 320 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMoE | 115.0, 117.5 | 115.4, 119.2 | 119.0, 119.4 | 121.7, 122.2 | 121.2, 123.9, 122.9, 123.7 | 124.2, 124.8 | 119.6, 120.0 | 113.3, 111.9 |

Fewer, larger submissions are slower (-5% at 1); the default is near the optimum. 80 is +1.0% on OLMoE, +0.5% on LFM2.5 (36.86 vs 36.67) and -0.3% on Ornith 9B (29.72 vs 29.81): inside noise, so the default stays and the env var was reverted.

MoltenVK settings on OLMoE (baseline 123.3-123.5): `MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS=0` 121.8 / 120.0 (slightly worse); `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` 124.6 / 124.4 (+0.9%, unverified on other models); 
**`MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS=1` reads 500-503 tok/s, which is not real**: perplexity is 50304 (random output) against 9.1635, and 500 tok/s exceeds the card's bandwidth ceiling for this model. 
It skips or corrupts the GPU work. A throughput number is only meaningful with a perplexity or output check beside it.

## Requantizing the Q6_K output tensor (ornith-1.0-9B Q4_K_M, 2026-10-15)

`output.weight` (4096 x 248320) is the largest single tensor: 795.7 MiB as Q6_K, about 15% of the file, read once per token. Requantized with
`llama-quantize --allow-requantize --output-tensor-type <type> in.gguf out.gguf Q4_K_M 2`; only that tensor changed (666.9 MiB as Q5_K, 545.6 MiB as Q4_K; file 5357.9 -> 5229.1 / 5107.8 MiB).
Files: `models/ornith-1.0-9b-Q4_K_M-outq5_K.gguf`, `-outq4_K.gguf` (not in the repo).

| Output tensor | file | pp512 tok/s | tg96 tok/s | wikitext PPL (6 chunks, ctx 512) |
|---|---:|---:|---:|---:|
| Q6_K (original) | 5.23 GiB | 54.83, 54.95 | 28.34, 28.07 (mean 28.21) | 7.6215 |
| Q5_K | 5.11 GiB | 54.93, 54.93 | 28.95, 28.69 (28.82, +2.2%) | 7.6462 (+0.32%) |
| Q4_K | 4.99 GiB | 54.79, 54.75 | 29.01, 28.85 (28.93, +2.6%) | 7.6780 (+0.74%) |

Order was orig, q5, q4, q4, q5, orig with the GPU cooled below 60 C before each run; frozen binary; `-ngl 99 -fa 0 -b 512 -ub 512 -r 3 -t 2`. Prefill is unchanged; decode gains match the
expected saving (the tensor costs ~3.7 ms of a ~35 ms token). Q5_K is the better trade (+2.2% speed for +0.32% perplexity); Q4_K buys 0.4 points more speed for twice the quality cost. Caveats: one
model, 6 wikitext chunks, and the new tensors were requantized from Q6_K, not from the original weights, so quantizing from the F16 source would likely lose less. Any model with a large vocabulary (Qwen 3.5 and Gemma 4 here) has this big output tensor.

## LFM2.5-8B-A1B (Liquid AI, 8.47 B total / ~1 B active) — fully VRAM-resident MoE (2026-10-15)

Official GGUFs from `LiquidAI/LFM2.5-8B-A1B-GGUF`. All fit on the GPU (only Q8_0, 8.39 GiB, would not). `llama-bench -ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2`, frozen binary
with every default from today, GPU cooled below 60 C before each run, order Q4_K_M, Q5_K_M, Q6_K, Q6_K, Q5_K_M, Q4_K_M. Perplexity: wikitext-2, ctx 512, 6 chunks.

| Quant | file | prefill tok/s | decode tok/s | PPL |
|---|---:|---:|---:|---:|
| Q4_K_M | 4.79 GiB | 193.4, 193.4 | 97.1, 96.4 | 25.52 |
| Q5_K_M | 5.61 GiB | 182.7, 182.9 | 97.0, 97.0 | 25.51 |
| Q6_K | 6.47 GiB | 179.7, 179.7 | 84.9, 84.2 | 27.25 |

Q5_K_M decodes as fast as Q4_K_M and scores the same perplexity, so it is the pick; Q6_K costs ~13% decode. Compared with the other candidates measured today (same flags): 3.2x the decode of Ornith 9B (~30 tok/s) and 2.6x that of
LFM2.5-24B-A2B IQ2_XXS (~37 tok/s), with 3.3x the prefill of Ornith (55 tok/s) and about the same prefill as the 24B (165). Perplexity values are not comparable across different models; quality against Ornith 9B has not been measured.

**Unresolved: Q6_K scores worse than Q4_K_M/Q5_K_M (27.25 vs 25.5) although it is the larger quant.** The six-chunk errors are about +/-2.3, but all variants run on the same text, so an inversion of this size is suspicious.
It is not caused by today's patches: with int dot, subgroup arithmetic, `rm_kq=4` and the MoE tile selection each disabled in turn the value stays 27.25 (27.38 with int dot off, 27.38 with all four off). Either this
Q6_K file is simply worse, or a Q6_K path in the stock backend misbehaves for this architecture; Ornith's Q6_K tensors give normal perplexity, which argues for the file. A second Q6_K file of the same model (for example `unsloth/LFM2.5-8B-A1B-GGUF`
`UD-Q6_K`, 6.6 GiB) or a CPU reference run would settle it; the CPU run was skipped because a CPU model run once OOM-killed this machine. Recommendation stands: use Q5_K_M.

## Where the performance goes: Metal vs MoltenVK vs the hardware ceiling (2026-10-15)

Tools: `engine/bandwidth-probe/` (`metal_bw.swift` native Metal, `vk_bw.cpp` + `vk_bw.comp` the same kernel through MoltenVK, `metal_sustain.swift` a sustained roofline, and `with_gpu_stats.sh`, which samples the card's
IOAccelerator counters (GPU activity %, memory clock as HBM2 data rate, core clock, board watts, temperature) once a second around any command).

**Streaming read of 1 GiB, burst (best of workgroup/loads-in-flight grid):** native Metal 375-385 GB/s, MoltenVK 359-368 GB/s (about 4% lower). Workgroup size and loads in flight made almost no difference.
**Per-dispatch cost (1000 tiny dispatches):** Metal 1.5 us with a barrier (0.5 without), MoltenVK 2.5 us either way. About 500 dispatches per token is therefore ~1-1.3 ms of a ~35 ms token (3-4%).
**Sustained (8 s) streaming:** 340-344 GB/s at about 45 W, memory clock 1366-1408 MHz (spec peak is ~1500), core clock ~1110-1126 MHz. The card is already at its ~45-50 W limit with a trivial kernel.
**Arithmetic per byte (dependent FMAs per float, 0 / 4 / 16 / 64):** 344 / 340 / 338 / 160 GB/s. Bandwidth holds up to about 4 FMA per byte and halves at 16 per byte; the core clock fell to 856 MHz at 16.

Conclusion: neither Metal nor the MoltenVK translation limits streaming bandwidth (4%), and per-dispatch overhead is a few percent. The real matvec kernels reach 130-225 GB/s against a 340 GB/s sustained ceiling, so the
shortfall is in the kernels' memory access and dequant work, the small ops around them, and the 45-50 W power limit. A faster translation layer has little to give; kernel work does.

**llama.cpp's Metal backend vs Vulkan, same build, same models** (`-p 128 -n 32 -b 128 -ub 128 -r 2 -t 2 -fa 0`, Metal with `GGML_METAL_CONCURRENCY_DISABLE=1`; GPU counters averaged over samples where activity >= 50%):

| Model | Backend | prefill tok/s | decode tok/s | mem clock | core clock | power |
|---|---|---:|---:|---:|---:|---:|
| OLMoE Q4_K_M | Vulkan | 182.2 | 91.4 | 1208 MHz | 913 MHz | 27 W |
| OLMoE Q4_K_M | Metal | 11.8 | 6.8 | **645 MHz** | 1119 MHz | 23 W |
| Ornith 9B Q4_K_M | Vulkan | 45.9 | 27.3 | 1087 MHz | 1074 MHz | 35.5 W |
| Ornith 9B Q4_K_M | Metal | fails: command buffer status 5, "Internal Error" | | | | |

Metal is 15x slower on prefill and 13x slower on decode on OLMoE, and the Qwen3.5-style Ornith model crashes the Metal command buffer. While the Metal run reports 81% GPU activity, the memory clock stays near its 645 MHz
low state instead of ramping to ~1500, which caps it near 165 GB/s on its own. (The Vulkan counters average over short runs that include load and idle samples, so they understate steady-state clocks.) Verdict: leave Metal off.

## Q8_0 vs Q4_K_M (2026-10-15)

Vulkan, all of today's defaults, `-p 512 -n 128 -b 512 -ub 512 -r 3 -t 2 -fa 0`, GPU cooled to 60 C before each run, order Q4, Q8, Q8, Q4, with `with_gpu_stats.sh` sampling the card once a second (counters averaged over samples with activity >= 50%).
Perplexity: wikitext-2, ctx 512, 6 chunks. The sampling costs CPU time, which depresses dispatch-bound decode (OLMoE decoded ~121 tok/s unsampled, 80-90 here); compare rows to each other, not to other tables.

| Model | Quant | file | prefill | decode | PPL | mem clock | core clock | power | max temp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B (dense) | Q4_K_M | 2.32 GiB | 96.7, 97.1 | 45.1, 45.1 | 15.66 | 1259-1295 MHz | 1030 MHz | 39-40 W | 82-88 C |
| Qwen3-4B (dense) | Q8_0 | 3.98 GiB | 89.4, 88.5 | 35.0, 34.5 | 13.33 | 1455 MHz | 985 MHz | 47 W | 94-96 C |
| OLMoE (MoE) | Q4_K_M | 3.92 GiB | 238.7, 239.6 | 87.9, 90.0 | 8.65 | 1107-1121 MHz | 950 MHz | 33-36 W | 80-81 C |
| OLMoE (MoE) | Q8_0 | 6.85 GiB | 167.7, 172.5 | 81.2, 80.0 | 8.52 | 1446 MHz | 1010 MHz | 43-44 W | 84-87 C |

- Dense 4B: Q8_0 moves 1.71x the bytes for 23% less decode and 8% less prefill (about 148 GB/s of weights vs 112 for Q4_K_M; the memory clock sits at its 1455 MHz maximum). Purely bandwidth-bound, Q4 would be ~1.7x faster (~59 tok/s) rather than 1.30x, so K-quant dequantization costs roughly a quarter of its potential speed. Q8 buys a large quality gain here: Q4_K_M perplexity is 17.5% worse (15.66 vs 13.33).
- OLMoE: Q8_0 is 9% slower on decode and 29% slower on prefill, with 1.75x the file size and only 1.5% better perplexity (8.52 vs 8.65). MoE decode is latency/dispatch-limited, so extra bytes cost little; the quality gain is also small.
- Q8_0 runs the card hotter (94-96 C, 47 W: at the power limit) than Q4_K_M (82-88 C, 40 W).
- Only two models and 6 chunks. Q8_0 does not fit for the 8-9B models (LFM2.5-8B-A1B 8.39 GiB, Ornith 9B ~9.5 GiB), so this comparison covers smaller models only.

## Standalone Q4_K and Q8_0 matvec probes: where the kernel ceiling is (2026-10-15)

`engine/bandwidth-probe/qmv_metal.swift` (native Metal) and `qmv_vk.cpp` + `qmv_vk.comp` (Vulkan through MoltenVK) implement the same y = W x for ggml Q4_K (144-byte blocks) and Q8_0 (34-byte blocks), with a family of kernels
(rows per workgroup, workgroup width, wide loads, shared-memory or subgroup reduction), checked against a CPU dequantizer, then timed as 10 back-to-back dispatches per command buffer over weight copies larger than any cache. Written by Opus agents; benchmarks run by me with
`with_gpu_stats.sh`. During both runs the card sat at its limit: 49 W, core clock 686-809 MHz, memory clock ~1520 MHz data rate, up to 87-95 C.
CSVs: `qmv_metal_result.csv`, `qmv_vk_result.csv`. Metal: 80 rows, all verified. Vulkan: 120 rows; the 9 Q4_K 2560x2560 rows for the A and B kernels were 0.3-0.6% off the reference on one near-zero row and are excluded below (a probable tolerance artifact, not proven).

Best verified variant per shape, GB/s of weight traffic (sustained streaming ceiling on this card: ~340):

| Format | Shape | native Metal | MoltenVK | llama.cpp in-graph |
|---|---|---:|---:|---:|
| Q4_K | 4096x4096 | 162 | **183** | ~130 (mid-size tensors) |
| Q4_K | 12288x4096 | 172 | **211** | 186-195 (145-152 us) |
| Q4_K | 248320x4096 | 141 | **162** | ~224 (q6_K output tensor) |
| Q8_0 | 4096x4096 | 271 | **299** | n/a |
| Q8_0 | 12288x4096 | 275 | **333** | n/a |

Findings:
1. **The translation layer is not the limit.** Through MoltenVK the best kernels are as fast as or faster than my native Metal kernels (+10-23% on the large shapes); the difference is the kernel design, not the API.
2. **Q4_K is dequantization-bound at roughly 160-210 GB/s (50-62% of the ceiling).** No variant got past 211. llama.cpp's own Q4_K kernel already reaches 186-195 GB/s on the 12288x4096 tensor, within ~10% of the best variant here, which matches the unroll experiment (under 1% end to end). More memory-level tuning of the Q4_K matvec has little left; a cheaper dequant formulation is the only lever.
3. **Q8_0 matvec reaches 270-333 GB/s, essentially the memory ceiling.** But whole-model Q8_0 decode on Qwen3-4B only moves ~148 GB/s of weights: weights 4.27 GB at ~300 GB/s would take ~14 ms per token, and a token takes ~29 ms (34.7 tok/s). About half of each token is spent outside the matvec kernels, in the small operations, attention and synchronization around them. That is the largest measured headroom left for dense decode, and it is not in the matrix kernels.
4. Isolated dispatch costs 2.5 us in MoltenVK, but ~500 dependent dispatches per token would then cost only ~1.3 ms, so the in-graph cost per small operation (descriptor binding, push constants, full-pipeline barriers) must be several times the synthetic figure. This is unexplained and testable: compare per-token time against the sum of kernel times with `GGML_VK_PERF_LOGGER_CONCURRENT=1`.

## In-graph small-op overhead, measured (Qwen3-4B Q8_0 decode, 2026-10-15)

Question left by the matvec probes: a token takes ~28 ms but its matvecs should take ~14 ms at probe speeds; is the rest small-op overhead? Measured on a frozen binary, GPU cooled, `-ngl 99 -fa 0 -p 0 -t 2`.

**Wall time per token:** 35.1 tok/s = 28.5 ms.

**GPU time per token** (`GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1`, which timestamps only at the synchronization points the backend already has; the default per-op logger inserts a drain after every node and inflates small ops):
total 22.3 ms, of which the Q8_0 matvecs are 19.2 ms (86%) and all other operations 3.1 ms (14%): f16 attention matvecs 1.3 ms, RMS norm and rope-with-set-rows 1.0 ms, GLU 0.35, CONT 0.28, softmax 0.14, the rest under 0.2.
(An earlier estimate that tiny ops cost 10-25 us each came from the default logger's per-op drain and was wrong.)

**Per-dispatch cost in the real graph:** fusion removes 324 of 941 dispatches per token (617 with fusion, 941 with `GGML_VK_DISABLE_FUSION=1`) and is worth 0.8 ms per token (35.05/35.22 vs 34.07/34.15 tok/s), so about 2.5 us per dispatch, matching the isolated test.
At 617 dispatches that is ~1.5 ms per token (5%) at most. Small-op dispatch overhead is not where the speed goes.

**Matvec kernels in the graph vs the standalone probes** (GB/s of weights): gate+up (m=9728, k=2560) 224; down (m=2560, k=9728) 195; qkv 187; o-proj 159, against standalone best 268-333 for Q8_0 at similar shapes. The in-graph Q8_0 matvec runs about 30% below
the best simple kernel in the probe (workgroup 256, one row per subgroup, `B_w256`). Q4_K is within about 10% of its best. Applying the probe's structure to the Q8_0 matvec could save up to ~5 ms of 28.5 per token (+20% decode on Q8_0 models), but Q8_0 only fits in 8 GiB for models up to about 4B dense or the OLMoE class.

**What is left (~6 ms of 28.5, 21%):** CPU-side work per token. A 5 s `sample` of the decoding process puts the main thread's time at: recording Vulkan commands (`ggml_vk_build_graph`) 8%, submitting (`ggml_vk_submit` / `vkQueueSubmit`) 7%, waiting on fences 15%, with `llama_decode`'s `process_ubatch` 51% of the main thread overall.
That is why decode collapses when the CPU is throttled. llama.cpp's graph reuse is working (`LLAMA_GRAPH_REUSE_DISABLE=1` drops decode from 35.1 to 22.3 tok/s), so the llama graph build is already avoided; the Vulkan backend still re-records and re-submits its command buffers every token (about 40 submits).
Replaying recorded command buffers is the structural fix and a large backend change.

## Correction: the Q8_0 vs Q4_K_M speed rows, and the "sampling slows OLMoE" claim (2026-10-15)

The Q8_0/Q4_K_M speed table above was measured with `with_gpu_stats.sh` sampling the card once a second, and I attributed the low OLMoE decode there (88-90 tok/s, against ~121 earlier) to the sampler's CPU use. That attribution was wrong:
OLMoE also measured 92.5 and 91.6 tok/s with no sampler (on AC while charging, then on battery at the charge cap), and the agent that evaluated command-buffer replay saw 88.8-92 on a separate build, while minutes later the same binary measured 124.6-124.9 and 122.3.
The slow state is real, transient (~25% on this CPU-dispatch-bound model), and its cause is not identified. It was not the power source or charging (the same battery-only state gave both 91.6 and 124.7), an idle GPU before the run (first run after 60 s of idle: 124.9), a heat-soaked CPU (8 busy loops for 90 s to 66 C: 124.4),
or the GPU thermal level. Lesson: interleave every A/B, repeat a reference run, and distrust absolute numbers that were not bracketed by a fast reference.

Clean re-measurement, no sampler, order Q4, Q8, Q8, Q4 (and the same for Qwen3-4B), GPU cooled below 60 C, `-p 512 -n 128 -b 512 -ub 512 -r 3 -t 2`:

| Model | Quant | prefill tok/s | decode tok/s | weight GB/s at decode |
|---|---|---:|---:|---:|
| OLMoE (MoE) | Q4_K_M | 245.6, 245.4 | 121.9, 122.7 | n/a (MoE) |
| OLMoE (MoE) | Q8_0 | 166.6, 170.5 | 105.3, 108.5 | n/a |
| Qwen3-4B (dense) | Q4_K_M | 97.2, 97.0 | 52.6, 49.2 | ~127 |
| Qwen3-4B (dense) | Q8_0 | 87.8, 85.8 | 38.1, 36.1 | ~159 |

So: OLMoE Q8_0 is 13% slower on decode and 31% slower on prefill than Q4_K_M (not 9% and 29%). Qwen3-4B Q8_0 is 27% slower on decode and 11% slower on prefill (not 23% and 8%); Q8_0 moves ~159 GB/s of weights vs ~127 GB/s for Q4_K_M, so the dequantization-cost argument stands.
Perplexity is unchanged (Qwen3-4B 15.66 Q4_K_M vs 13.33 Q8_0; OLMoE 8.65 vs 8.52). The memory clock, power and temperature columns in the earlier table came from the sampled run and are still valid as indicators.

## Command-buffer replay in the Vulkan backend: dropped (2026-10-15)

An Opus agent in an isolated worktree (`~/llama-replay`, branch `vk-cmdbuf-replay`, diagnostic commit `86abb5937` adding `GGML_VK_REPLAY_PROF` and `GGML_VK_RECORD_DELAY_US`, off by default) estimated the upper bound before building anything.
Per decode token: recording 2.5 ms (Qwen3-4B Q8_0), 3.3-3.6 ms (Ornith 9B), 1.6 ms (OLMoE); `vkQueueSubmit` 3.4 ms (19 submits, ~180 us each, MoltenVK encodes at submit so replay would keep it); graph_compute CPU time 6.6 ms; ~3.8 ms per token outside graph_compute (input upload, logits readback).
Adding artificial recording delay (+2.1 ms Qwen, +2.4 ms Ornith, +0.55 ms OLMoE) did not change tok/s, so recording is hidden behind GPU work and removing it cannot gain more than ~1%. Not implemented. Two other leads from that analysis: the ~19-22 submits per token at ~180 us, and the ~3.8 ms outside graph_compute.
The agent's own OLMoE baseline (89-92) fell inside the slow episodes described above.

## Decode attention kernels: the context-depth slowdown, fixed (2026-10-15/16)

**Symptom.** Decode fell steeply with context: OLMoE 123.8 / 109 / 98 / 84 / 64 tok/s at depth 0 / 256 / 512 / 1024 / 2048, about +3.7 ms per 1000 tokens against ~0.2 ms for the bandwidth to read the cache. (Single-run `-r 1` numbers had overstated the drop; warm `-r 3` numbers are the ones above.)
**Profile.** `GGML_VK_PERF_LOGGER_CONCURRENT=1`: one op group grew, the non-flash-attention score product `MUL_MAT_VEC f16 m=2304 n=1 k=128 batch=16`: 0 -> 5.52 ms per token at depth 2048 (~27 GB/s); the value-side product stayed fast (~255 GB/s).
**Cause (an Opus agent, confirmed by test).** Not only the tiny-workgroup count: with heads in dispatch z, consecutive workgroups read 256 B each a whole cache row apart and the cache was swept once per head. Changing only the old kernel's dispatch order (heads first) took 2304x128, 16 heads from 349 to 63 us and 8448 positions from 1440 to 227 us.

**Fix** (branch `vk-attn-decode`, 3 commits; `patches/attn-decode/` in the fork repository): `mul_mat_vec_p021_mr.comp` (workgroup covers 32-64 positions of one K head, heads first, 16-byte loads, rows split over 2-4 invocations, q vectors of the GQA heads in shared memory), `mul_mat_vec_nc_mr.comp` (value side: shares V and probability loads across the GQA heads of one V head, subgroupAdd), and routing of the contiguous-V case to it. Old kernels remain for unsupported shapes. Switches: `GGML_VK_DISABLE_P021_MR`, `GGML_VK_DISABLE_NC_MR`, `GGML_VK_P021_SPLIT`.
Isolated (`test-backend-ops perf`, agent): KQ 2304x128x16 heads 349 -> 42 us; 8448 positions GQA 4 386 -> 84-93 us; KQV 43.5 -> 27 us and 146 -> 80 us.

**Independent verification (me), `llama-bench -ngl 99 -fa 0 -p 0 -n 64 -d DEPTH -r 3 -t 2`, GPU cooled <= 60 C, order baseline/new/new/baseline, baseline = the same tree without the three commits, reference runs at both ends stable at 122-124:**

| Model | depth | baseline | new | gain |
|---|---:|---:|---:|---:|
| OLMoE Q4_K_M | 0 | 122.8 | 123.5 | none |
| OLMoE Q4_K_M | 2048 | 64.2 | 105.5 | +64% |
| OLMoE Q4_K_M | 4096 | 46.0 | 93.9 | 2.04x |
| Qwen3-4B Q4_K_M | 2048 | 42.8 | 48.6 | +13% |
| Qwen3-4B Q4_K_M | 8192 | 27.0 | 39.5 | +46% |
| LFM2.5-8B-A1B Q5_K_M | 8192 | 80.6 | 87.8 | +9% |

The agent's own table agrees (OLMoE at 8192: 29.0 -> 77.5; Qwen3-4B 8192: 27.0 -> 39.4, flagged by it as having few clean pairs, which my run supplies). Perf-logger op time per token (agent): KQ OLMoE depth 2048 6.32 -> 1.01 ms, Qwen3-4B depth 8192 13.54 -> 3.89 ms.

**Correctness.** `test-backend-ops -o MUL_MAT -b Vulkan0`: 2921/2923 (agent: 2920/2923), plus ~290 added KQ/KQV decode shapes passing on new, old and forced-split paths. Greedy `llama-cli --temp 0 -n 64` after a ~3.5k-token prompt is byte-identical to baseline on OLMoE, Qwen3-4B and LFM2.5 (agent). Perplexity with `-ub 1` (which does use the decode kernels) differs by 1e-4 to 2e-4 relative, consistent with summation order (agent). `-ub 512` perplexity does not exercise these kernels.

**Correction to the agent's report, found while verifying:** it said the two failing cases (q4_0, type_b=f32, m=40 k=32 n=9 and m=100 k=96 n=9, NaN) also fail on the baseline. They do, but only because its baseline already contained my emulated int-dot default. They pass with `GGML_VK_DISABLE_INT_DOT=1` (and with all four of today's defaults off), fail with the new attention kernels off, and fail with subgroup arithmetic off. **They are a bug in the int-dot path for q4_0 at small k, not in the attention kernels.** Real layers have k in the thousands: a Gemma 4 e4b (Q4_0-type) perplexity run forced to 9-token batches gave 16.5017 with int dot and 16.4877 without, no NaN. Fix it, or gate small k, before proposing the int-dot default upstream.

**Limits:** one GPU/driver; thresholds and split sizes tuned here; batch size above 1, head dim above 256, multiple sequences on the KQV path, fused-bias branches and caches beyond ~8.5k positions untested; the flash-attention path is untouched. The old p021 kernel ignores `b_offset`/`d_offset` while the new ones honour them (a possible latent upstream issue, unconfirmed). An independent code review of the three commits is in progress.

## Long context without spilling: LFM2.5-8B-A1B Q5_K_M (2026-10-15/16)

**Method.** `fit_finder.sh` loads `llama-server` at a given context and cache setting, reads VRAM from PowerGovernor telemetry, and runs a short greedy generation: a context counts only if it loads, generates at >= 85% of that setting's small-context speed, and does not push VRAM to the limit (a near-full allocation collapses decode, a sign of spilling). `depth_check.sh` then sends one long wikitext prompt (about 80% of the context) with a 64-token generation and reads prefill, TTFT (prefill time plus one decode step) and decode speed at that depth from the server's own timings, plus peak VRAM. The patched attention kernels are in the server used for the depth rows.

**What fits (short-depth generation speed, VRAM):**

| Cache setting | 16K | 32K | 64K | 128K |
|---|---|---|---|---|
| `-fa off -ub 512` (the old default) | 91.6 tok/s, 7.31 GiB | **0.6 tok/s, 7.53 GiB (collapse)** | not tried | not tried |
| `-fa off -ub 128` | 90.8, 6.46 | 91.8, 6.91 | 91.2, **7.81** | 0.4, 7.62 (collapse) |
| `-fa on` f16 | 66.0, 6.25 | 64.9, 6.44 | 65.0, 6.82 | 65.6, 7.57 |
| `-fa on` q8_0 cache | 64.1, 6.17 | 65.1, 6.27 | 64.8, 6.47 | 64.6, 6.86 |
| `-fa on` q4_0 cache | 65.0, 6.12 | 64.8, 6.17 | 64.7, 6.28 | 65.3, 6.49 |

The default batch of 512 collapses at 32K because without flash attention the attention scratch buffer grows with context times batch; dropping the batch to 128 fixes that and reaches 64K.

**Real depth** (`-fa off -ub 128` unless noted; prompt tokens; prefill; TTFT; decode at that depth; peak VRAM):

| Setting | Prompt | Prefill tok/s | TTFT | Decode tok/s | VRAM |
|---|---:|---:|---:|---:|---:|
| fa off, ub 128 (~8K context) | 5,859 | 137.2 | 42.7 s | 85.6 | 6.35 GiB |
| fa off, ub 128 (32K), run 1 / run 2 | 24,838 | 112.8 / 113.1 | 220.2 / 219.7 s | 64.6 / 65.4 | 6.98 / 7.04 |
| fa off, ub 128 (64K) | 48,910 | 89.8 | 544.9 s | 57.2 | **7.89** |
| fa on, f16 cache (~8K) | 5,859 | 124.7 | 47.1 s | **13.0** | 6.27 |
| fa on, q8_0 cache (~8K) | 5,859 | **35.0** | 167.4 s | **12.7** | 6.25 |
| fa on, q8_0 cache (32K) | aborted | ~8 tok/s incremental at 14K tokens (trace in `depth_check/aborted_fa_q8_prefill_trace.txt`) | >1 h projected | | |

Before the attention-kernel patch, the same 25K-token prompt decoded at 50.7 tok/s (prefill 111.0, TTFT 223.9 s) with identical VRAM: the patch is worth +27% decode there and nothing for prefill.

**Conclusions.** Flash attention is unusable on this stack: it fits 128K in less VRAM but collapses decode at depth (12.7-13.0 tok/s) and, with a quantized cache, prefill (35 tok/s). Quantized cache therefore needs flash attention (a quantized V cache requires it) and is not available either. The working long-context mode is `-fa off -ub 128`: about 32K comfortably (7.0 GiB, 65 tok/s at depth, 3.7 min to first token) and 64K at the limit (7.89 of 7.98 GiB, 57 tok/s, 9.1 min to first token). Prefill from an empty context dominates the cost; cached follow-up turns avoid it.
Notes: the first batch of depth runs used the unpatched server by mistake and was discarded; a macOS-bash `mapfile` bug in `depth_check.sh` briefly re-ran the default list, which produced the repeat 32K row (a useful reproducibility check: 112.8 vs 113.1 prefill, 64.6 vs 65.4 decode).

## Linux (Fedora 44 / RADV) vs macOS (MoltenVK): the first full comparison (2026-10-16)

First run of `engine/linux/` on the T2 Fedora partition. Same machine, same flags
(`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2`), upstream llama.cpp `2a667032dc78` with **no**
MoltenVK/Prism patches, Mesa 26.2.3 RADV, kernel 7.2.8-310.t2.fc44. Full write-up and the runnable kit:
`linux/README.md`.

### The one thing that invalidates every other number unless it is fixed

`ggml_vk_create_buffer_device()` asks RADV for `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` first
("use rebar if available"). On this Mac's RADV that resolves to **GTT (system RAM)**, so the whole
model streams over PCIe (~6 GB/s) instead of HBM2 (~394 GB/s):

| OLMoE-1B-7B, `-ngl 99` | vram_used | gtt_used | tg128 |
|---|---:|---:|---:|
| default | 1511 MiB | 4087 MiB (≈ the model) | **8.03** |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | 5789 MiB | 245 MiB | **171** |

Perplexity is identical both ways (OLMoE 9.1320), so this is pure placement, not a numerics change.
**Export `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` for every run**; the Linux kit's scripts now do.

### Speed, same flags (r=1, fix on)

| Model | Linux pp512 | macOS pp512 | Linux tg128 | macOS tg128 |
|---|---:|---:|---:|---:|
| OLMoE-1B-7B Q4_K_M | **1715** | 244 | **171** | ~121 |
| LFM2.5-8B-A1B Q5_K_M | **1124** | 183 | **127** | 97 |
| LFM2.5-24B-A2B IQ2_XXS | **609** *(first pass 411)* | 165 | **100.6** *(first pass 38.5)* | ~37 |
| Ornith 1.0 9B Q4_K_M | **370–386** | 55 | **34.5–37.0** | ~30 |

Prefill **3.7–7×**, decode **1.2–2.7×** (the 24B's first-pass 411 / 38.5 re-reads 609 / 100.6 cooled with the fans fixed). The 24B prefill corrects the earlier "judge it against 60"
note: RADV reports hardware int-dot (`int dot: 1`) and gets the MMVQ path unpatched, so 609 is the
real figure. `-r 3` back-to-back is thermally unstable here (GPU 87–98 °C, sclk 1126 → ~920), so
repeat runs read lower (OLMoE 1341 ± 231 / 134.8 ± 16.2) — cool between reps.

![Linux/RADV vs macOS/MoltenVK, same flags](linux/linux-vs-macos-speed.svg)

**Correctness gate:** OLMoE 9.1320 (macOS 9.1635, 0.34%), Ornith 7.5857 (7.5853, 0.01%),
LFM2.5-8B 25.6186 (25.5055, 0.44%). **LFM2.5-24B IQ2_XXS 14.4496 vs 14.2268 (+1.57%) — closed, and
it is the integer-dot path.** With `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` the 24B reads **14.2121,
0.10% from macOS and inside the gate**; `GGML_VK_DISABLE_MMVQ=1` is bit-identical to the default, so
MMVQ is not involved, and both values are deterministic across repeats. RADV is the only one of the two
stacks taking a hardware integer-dot path here, so it is that kernel on IQ2_XXS: the fast 609 tok/s
24B prefill costs ~1.6% of perplexity on this one model, and no other gate moves.

**Perplexity is only comparable at the same `--chunks`, and that is what hid the answer.** With model
and flags fixed, OLMoE reads **9.1320 / 9.4726 / 11.3518** at **3 / 8 / 20** chunks. Every macOS
reference here is a 3- or 6-chunk number, and at 20 chunks the int-dot difference dilutes from 1.6% to
0.3% — so the first attempt at this recheck (20 chunks) read as a dead end while actually answering a
different question.

### The context speed crash: reproduced on Linux, and fixed there too

Decode collapses with depth on Linux exactly as it did here before the attention patch — same defect,
same shape (the non-FA score product `MUL_MAT_VEC f16 m=2304 n=1 k=128` grows with depth). The fork
that carried the fix (`patches/attn-decode/`, branch `vk-attn-decode`) is not reachable from this
machine, but the diagnosis above names the dominant half of it: *"Changing only the old kernel's
dispatch order (heads first) took 2304x128, 16 heads from 349 to 63 us."* That half is a pure
re-indexing of `mul_mat_vec_p021.comp`, so it was ported to the Linux tree directly
(`engine/linux/patches/p021-heads-first.patch`, runtime switch `GGML_VK_DISABLE_P021_MR`). Upstream
launches a `{1, rows, channels}` workgroup grid, so consecutive workgroups differ in the **row**
(key/position) index and each reads 256 B with a stride of `nchannels*ncols*2 ≈ 4 KB` — the cache is
swept once per head. Swapping to `{1, channels, rows}` makes those reads contiguous.

Decode tok/s at depth (`llama-bench -p 0 -n 64 -d DEPTH -r 1`, f16 KV, `-fa 0`):

| depth | OLMoE Linux **+ fix** | OLMoE Linux upstream | OLMoE macOS patched | OLMoE macOS upstream |
|---:|---:|---:|---:|---:|
| 512 | 158.2 | 147.4 | 104.2 | 70.4 |
| 2048 | **143.2** | 88.2 | 102.0 | 51.0 |
| 4096 | **124.1** | 57.0 | 92.6 | 39.0 |
| 8192 | **91.2** | 33.7 | | |
| 16384 | **54.2** | 17.8 | | |

Upstream falls **8.3×** from 512 to 16k; with the fix it falls only **2.9×** and holds a plateau through
8k. At 16k the same binary runs **3.04×** faster, and the Linux fixed curve now sits *above* macOS's
full patch for the depths both cover. The upstream column reproduces the earlier independent run
(145.7 / 88.5 / 57.4 / 33.5 / 18.4), so the env toggle is a faithful A/B.

**Correctness.** Byte-identical greedy output (`--temp 0`, md5 of the generated text matches between the
two orders) and identical perplexity (9.1320 both). Expected — re-indexing changes which workgroup
visits what first, never the arithmetic.

**Scope.** This kernel is in the `-fa 0` path only (FA has its own attention kernels), and it only
matters where it is selected. OLMoE gains 2.2–3.0× at 4k–16k (1.07× at 512, 1.62× at 2048). LFM2.5-8B-A1B and Ornith 9B are flat inside the
noise (r=3 interleaved: LFM2.5-8B up 124.5/125.1 vs new 122.6/126.1 at 2048, up 107.2/94.0 vs new
106.9/102.9 at 8192; Ornith up 31.3/31.9 vs new 31.2/31.8 at 8192), because Linux does not crash on
those models at the depths that fit — unlike macOS, which collapses to 32.2 at 16k and 0.54 at 32k on
LFM2.5-8B; those depths do not fit here. The full three-commit macOS fix — shared memory, 16-byte
loads, 32–64 positions per workgroup, and `mul_mat_vec_nc_mr` on the value side — goes further than
this dispatch-order half.

![The context speed crash: decode tok/s against depth](linux/linux-context-crash.svg)

The crash also sets the fit wall: OLMoE (4.2 GB) needs **7.21 GiB of the 8.176 GiB total at 16k**, so
16k loads at 18.4 t/s and 32k does not. LFM2.5-8B (6.0 GB) peaks near 7.6 GiB at 16k. The margin is
eaten by the desktop: the panel is wired to the dGPU (`card2-eDP-2` enabled, all Intel connectors
disconnected), so gnome-shell holds **~1.4 GB** of the 8 GB. Moving the compositor to the iGPU is not
possible here (no `vgaswitcheroo`; `apple_gmux.force_igd` acts only at module load and needs an
absent `apple-set-os` EFI variable).

**What does work today: flash attention.** FA avoids the slow kernel and quantized V *requires* FA, so
`-fa 1 -ctk q8_0 -ctv q8_0` both halves the cache and sidesteps the crash. Measured: OLMoE
`tg64 @ d16384` = **60.2 t/s** cooled (q8; 63.2 f16 FA; one cool-GPU pick read 92.3) (vs 18.4 for f16 non-FA at the same depth). This is the opposite of
the macOS conclusion ("flash attention is unusable on this stack") — FA works correctly on RADV.
`-fa 0` + q8 V is rejected (`failed to create context`), the same rule the Prism build enforced.

### Device placement: dGPU ≫ CPU > iGPU, and expert offload

Ornith 1.0 9B, same protocol:

| Placement | pp512 | tg128 |
|---|---:|---:|
| dGPU 5600M | 386.13 | 37.00 |
| CPU i9-9880H `-t 8` | 56.48 | 4.28 |
| CPU `-t 16` (SMT) | 50.76 | 2.60 |
| iGPU UHD 630 | 25.59 | 1.4–2.1 |

**SMT hurts** (`-t 16` < `-t 8`). The iGPU is unoptimized by design: `get_device_architecture()`
recognizes only Xe1/Xe2, so Gen9.5 falls to `OTHER`, and the banner confirms `uma: 1 | int dot: 0 |
matrix cores: none` — no DP4A, no cooperative matrix.

![Device placement and MoE expert placement](linux/linux-device-placement.svg)

Qwen3.6-35B-A3B (12.30 GiB, `qwen35moe`), where macOS's best was `--n-cpu-moe 20` = 3.38 tok/s:

| Config | pp512 | tg | note |
|---|---:|---:|---|
| `--n-cpu-moe 20` | 59.77 | **9.50** (n=128) | **2.8× macOS** |
| `--n-cpu-moe 40` (all experts → CPU) | 93.85 | 8.35 (n=32) | |
| experts → iGPU (`-ts 999/1`) | 9.43 | 2.71 (n=32) | macOS: 0.08 |

**CPU beats the iGPU as the expert target** (~3× decode, ~10× prefill). The iGPU is still *viable*
on Linux (~34× macOS) only because macOS capped it at 1527 MiB while Linux gives it ~8 GB of shared
system RAM. `-ts` needs **slash** separators. The expert cache reproduces macOS's net loss:
`--cpu-moe` 14.84 tok/s → `--cpu-moe --moe-cache-mib 3072` **10.06** (−32% decode, −61% prefill).

**Post-switch re-sweep:** once the desktop was moved off the dGPU (idle VRAM 91 MiB rather than
~1.4 GB) the sweep was re-run: the optimum is still `--n-cpu-moe` **18–20**, and at 20 the same config
reads **11.75** tok/s through `llama-bench` (**~10.1** through `llama-cli`) against the 9.50 above. The
freed ~1 GB buys about one more resident layer, not four — the compute buffers grow with the batch.
Raw rows: `linux/data/post_switch_results.csv` (test A).

### Gemma 4 and Bonsai

| Model | Linux pp512 | Linux tg128 | macOS pp512 | macOS tg128 |
|---|---:|---:|---:|---:|
| Gemma 4 12B IT QAT (UD-Q4_K_XL) | **313.26** | **34.75** *(25.74 before the Q4_0 kernel)* | 10.64 | 17.76 |
| Bonsai 8B Q1_0 | **333.94** | **106.4** *(43.03 before the Q1_0 kernel)* | 16.33 | 39.09 |
| Ternary Bonsai 27B Q2_0 (**g64**) | **123.7** | **28.6** *(~21 before the Q2_0 kernel)* | 4.00 | 10.58 |

All three beat macOS on decode as well as prefill. The decode figures are the post-kernel ones (see
"RDNA1 decode kernels" in [linux/README.md](linux/README.md)); the bracketed ones are the same models
before those kernels. The Prism-era `--no-host -ot token_embd.weight=Vulkan0` trick is **not** a win
here (`--no-host 1` halved Gemma prefill, 313 → 135); the placement fix already keeps the embedding on
the GPU.

**The 27B was never missing a kernel — it was the wrong pack.** Prism ships two ternary packs for the
27B and they are not interchangeable: `Q2_0` averages **17 bytes** per 64 weights (one f16 scale per
128 — a g128 group) and is readable only by the PrismML fork's `PQ2_0` kernels, while `Q2_g64` is
**18 bytes** (scale per 64), exactly upstream's `block_q2_0` (`QK2_0 = 64`, `ggml-common.h:187`).
Fetch `Ternary-Bonsai-27B-Q2_g64.gguf` (sha256 `59a45d1e…`, see [DOWNLOADS.md](DOWNLOADS.md)) and it
loads and runs on stock upstream with all the Linux patches intact: **123.7 / 28.6 against macOS's
4.00 / 10.58 — 30.9× prefill, 2.70× decode.** At 7.06 GiB dense into ~7.7 GiB usable it fills the
card and leaves ~450–477 MiB of scratch in GTT whatever the flags, and `-ngl 62` (two layers on the
CPU to free VRAM) is far worse at 5.30. `-ub 512` looked bimodal (10.6 / 17.8 tok/s on identical runs)
while `-ub 128`–`256` was a consistent ~18.3 — but that was the **broken fans**, not a fit cliff: with
the fans fixed, `-ub 512` reads 123.3 / 28.9 and `-ub 256` 126.7 / 28.6, and the `-ub` choice stops mattering. **Correction:** those runs were on a build that already had the new
Q2_0 decode kernel; on one binary the kernel alone is 21.0 → 28.8, so the fans gave ~18.3 → 21 and the
kernel the rest (see "RDNA1 decode kernels" in [linux/README.md](linux/README.md)). Details: [linux/README.md](linux/README.md).

### Speculative decoding, both flavours: measured losses, and a reason for the draft model

macOS rejected draft-model speculation for this model (see ~731 above), but on a *community CUDA
benchmark* rather than a measurement here, blaming the union of experts activated across the N
verification positions. That deserved a direct re-test on RADV, where the memory path is now fixed
and a 4B model is fully VRAM-resident. Instructions, sweep and raw CSV: `linux/draft_35b.sh`,
`linux/data/draft_35b.csv`.

A draft has to share the target's tokenizer, and the GGUF metadata leaves exactly one candidate here:

| model | arch | vocab | `tokenizer.ggml.tokens` md5 |
|---|---|---:|---|
| `Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS` (target) | `qwen35moe` | 248320 | `de29070d1778` |
| `Qwen3.5-4B-MTP-Q4_K_M` (the draft) | `qwen35` | 248320 | `de29070d1778` |
| `Ternary-Bonsai-27B-Q2_g64` | `qwen35` | 248320 | `de29070d1778` |
| `Ternary-Bonsai-4B` / `-1.7B` | `qwen3` | 151669 | cannot draft |

**It loses everywhere.** Same placement, interleaved 3× (`--spec-draft-n-max 2`): 8.4→5.5,
4.8→3.8, 5.8→3.4 tok/s — **−21% to −41%, mean −33%** — at **72.7% acceptance** and 2.45
tokens per target pass. Best-against-best is worse: **10.13 tok/s with no draft** (`--n-cpu-moe 20`)
against 4.23 with one, **−58%**. Parking the draft on the iGPU (uma, so it costs no VRAM) collapses
to 0.8–1.1 tok/s.

**Why. ** Solving `time = passes × V + drafts × D` gives a verify-pass cost of **≈3.5× a plain
single-token pass** (3.2–4.5× across the sweep) and — the important part — *the same multiple
whether that pass verifies 2 positions or 5*. The best any `n-max` reaches is 3.16 tokens per pass, so
the break-even condition `tokens-per-pass > ≈3.5` is never met. The union-of-experts effect is
reproduced on hardware it was not derived on, and is stronger than predicted: the cost is flat in
position count, not merely sublinear, because a batched verify leaves the single-token kernels (MMVQ
on the GPU, the per-token expert gather on the CPU) for the batched matmul path. Same verdict as
macOS (139 → 65–85 tok/s), same sign, similar magnitude.

That also closes the MTP question from the same direction: MTP on the 35B loses here (−25% to
−34%), while MTP on a fully resident 4B **wins +28%** — the split is residency, not mechanism.

### Tooling correction

The first Linux context sweep reported every decode-at-depth row as `FIT-FAIL`, which was read as a
VRAM wall at 16k. It was a parser bug: llama-bench labels a depth run `tg64 @ d512`, and the sweep's
`tg[0-9]+ *|` pattern only matched `tg128`, so the rate was never extracted. Decode at 16k in fact
works. Both `ctx_sweep_linux.sh` and the new `ctx_curve_linux.sh` now parse the t/s column instead. Both
are committed, along with their raw CSVs and the rest of the brought-back data, under
[linux/data/](linux/data/) (see its README for what each file backs).

## Full circle: the Strata fork that actually solves the 35B (2026-10-16)

The Linux work started from `Niko1221/Strata` (`engine/strata-moltenvk-poc/`, the ported `s2_gemv`
kernel). That line has an end: [robertkarl/UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata)
is a stripped-down Strata fork ("Strata minus the bullshit") that exists mainly to serve
**Qwen3.6-35B-A3B on one NVIDIA card**, and it solves the exact problem this machine cannot.

**What it does.** Splits the expert set between VRAM and pinned RAM, plans the split for the card it
finds (`--vram-cap`, `--ram-cap`), and computes ~85% of the decode window on the GPU against
llama.cpp's 39–45%. It ships its own pack format and MTP draft head. Against llama.cpp on the same
card (RTX 4090, 262,144 context) it reports **1.5–1.9× decode at 24 GB and up to 7.3× at 8–16 GB** —
the win *grows* as VRAM shrinks, i.e. exactly where our 8 GB 5600M lives. On a GTX 1080 Ti it is
1.8–2.5× llama.cpp decode.

**Why it cannot run here.** CUDA only — one NVIDIA card, `libcudart`/`libcublas`, Linux x86-64, Pascal
(sm_61) or newer. The fork has no AMD/Intel/MoltenVK path (upstream Strata had an Intel port; this fork
dropped it). This is a hard stop for the 5600M, not a tuning problem.

**What transfers.**
1. Its default 35B quant is **Q4_K_XL, not IQ3_XXS**, *because K-quants are the fast AVX2 path for the
   experts the CPU computes*. Our `--n-cpu-moe` runs used IQ3_XXS, whose CPU-side expert path is
   slower per byte — a plausible part of why our CPU-expert decode is only 8–9.5 tok/s. (Q4_K_XL is
   22.4 GB; the disk here has ~14 GB free, so it needs a cleanup first.)
2. The MTP draft head is worth about **a third of decode** on the 1080 Ti ("49 tok/s without drafts").
   That is the opposite of the macOS MTP result here (a 9× loss), and it was attributed there to the
   PCIe expert fetch happening twice — with experts resident, MTP should pay off.
3. It confirms our file choice byte for byte: our `Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf` is the same
   artifact it lists, `9c964e657212fea1f24905dd7b0a89b82fd807d19fab0b41da14251b07b88fbe`.
4. **An architecture fact we had not recorded:** Qwen3.6-35B-A3B is 40 layers, **256 experts with 8
   routed per token**, **30 Gated DeltaNet layers and only 10 full-attention layers**, at a 262,144-token
   context. Only a quarter of the layers carry a KV cache — which is why the model reaches 256k at all,
   and why its context behaviour is not OLMoE's.

**Honest summary for this machine.** The expert-offload problem has a real, measured solution, but it
is CUDA/NVIDIA and it wants more host RAM than this 16 GB Mac has (their 8 GB-card row asks 32 GB for
Q4_K_XL, 16 GB for IQ3_XXS). On the 5600M the ceiling stays llama.cpp on RADV: **9.5 tok/s** decode at
`--n-cpu-moe 20`, against macOS's 3.38 and 2.8× better than it.

## MTP / speculative draft heads on Linux/RADV: +28% decode when the model is VRAM-resident (2026-10-16)

macOS's MTP experiment was a **9× loss** (0.51 tok/s) and the cause was identified: the 35B MoE kept
its experts on the CPU, and a draft pass pays the PCIe expert fetch twice. UnbiasedStrata reports the
opposite when experts are resident ("the draft head is worth a third of the decode speed"). This is the
direct test of that claim on RADV.

Model: `Qwen3.5-4B-MTP-Q4_K_M.gguf` (2.64 GB, dense 4B, NextN head embedded at `blk.32.nextn.*`,
`qwen35.nextn_predict_layers = 1`) — fully VRAM-resident. `llama-cli -fa 1 -t 2 -b 512 -ub 512 --temp 0
-n 128 -st -c 2048`, greedy, GPU < 80 °C.

| config | prefill tok/s | decode tok/s | vs baseline |
|---|---:|---:|---:|
| baseline | 190.8 | 61.0 | |
| `--spec-type draft-mtp --spec-draft-n-max 1` | 155.7 | **75.1** | +23% |
| `--spec-type draft-mtp --spec-draft-n-max 2` | 149.9 | **77.9** | **+28%** |
| `--spec-type draft-mtp --spec-draft-n-max 3` | 146.9 | 72.7 | +19% |

**MTP is a win on this hardware when there is no PCIe expert fetch** — exactly the condition
UnbiasedStrata states. It raises decode 28% and costs ~21% of prefill; `--spec-draft-n-max 2` is the
sweet spot (3 drafts lose to acceptance falloff plus the extra draft pass).

Consequences: (1) the macOS 9× loss was a consequence of CPU-resident experts, not of MTP itself;
(2) on this 8 GB/16 GB machine MTP should pay for any model that fits fully in VRAM and should still
lose for the 35B under `--n-cpu-moe`; (3) the draft pass costs prefill, so this is a decode-latency
optimisation, not a TTFT one. Note also that speculative decoding **changes the output stream** versus
plain greedy (the earlier macOS note on greedy drift), so it is not a bit-exact substitute.

Tooling note: `llama-cli --perf` prints `[ Prompt: P t/s | Generation: G t/s ]`, **not** "N tokens per
second"; the first version of the A/B script grepped the latter and reported every run as FAIL.

### The 35B: MTP loses here too — but 1.3× slower, not 9× (2026-10-16)

Prediction (2) above held. The 35B has to keep half its experts in host RAM, and every draft pass
re-pays the expert fetch, so this is the negative case — the same sign as macOS, at a seventh of the
penalty. Model: `Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf` (the plain `UD-IQ3_XXS` carries **no** NextN
head; the `-MTP-` twin adds `blk.40.nextn.*` and three norm tensors, 753 vs 733 tensors, 14.07 vs
13.21 GB). `llama-cli -ngl 99 -fa 1 -t 2 -b 512 -ub 512 --temp 0 --n-cpu-moe 20 -n 128 -st -c 2048`:

| config | decode tok/s | vs baseline | macOS |
|---|---:|---:|---:|
| baseline | 8.0 | — | |
| `--spec-type draft-mtp --spec-draft-n-max 1` | 6.0 | **−25%** | |
| `--spec-type draft-mtp --spec-draft-n-max 2` | 5.9 | **−26%** | |
| `--spec-type draft-mtp --spec-draft-n-max 3` | 5.3 | **−34%** | −89% (0.51 tok/s) |

(The `pp` column from this run is noise — the prompt is ~25 tokens, so it is all fixed overhead; 4.2 /
3.6 / 7.2 / 7.1 t/s say nothing.)

- **The sign is the same as macOS, so the macOS diagnosis was right**: speculative decode is not free
  when the batch you are verifying against lives off-device. The *magnitude* is 1.3× here versus 9×
  there, because the Linux baseline is already 2.8× faster and better balanced.
- Together the two halves give the rule: **MTP pays ~+28% only when the whole model is VRAM-resident**
  (4B dense), and costs 25–34% as soon as experts are off-device (35B under `--n-cpu-moe`). Since the
  35B cannot be resident in 8 GB, MTP is off the table for the model Strata actually targets — on this
  hardware the expert fetch is the wall, and speculation multiplies it.


## Qwen4-35B-A3B and Inkling-2-Mini, Vulkan vs ROCm/HIP (2026-12-05/06)

Full reports: [`campaign-2026-12-05-qwen4/IMPROVEMENTS.md`](campaign-2026-12-05-qwen4/IMPROVEMENTS.md) and
[`campaign-2026-12-05b-q4-inkling/IMPROVEMENTS.md`](campaign-2026-12-05b-q4-inkling/IMPROVEMENTS.md) (best flags in section 3, patches in `patches/`).

- **The Navi 12 chip is gfx1011 and has dot instructions.** `HSA_OVERRIDE_GFX_VERSION=10.1.0` throws them away. Building HIP for gfx1012 with the dp4a/dot2 guards widened (and running with override 10.1.2) gives Qwen4 prefill 166 -> 429 and decode 25-26 tok/s, with the same perplexity as Vulkan.
- **Heat decides the sustained number.** The 50 W cap is fixed and the fan daemon is broken (applesmc not loaded). HIP holds 1145 MHz, so it is paused ~68 % of the time. Vulkan with LACT perf level `high` sustains 176 tok/s, against 147 for HIP and 92 for Vulkan at `auto`.
- **Qwen4 (Vulkan, perf level high):** decode ~25 tok/s at 2k-8k. DFlash2 reaches 28-33 on edits, and the suffix drafter 40-65 on code edits. Context reaches 131072 with ub 1024 and q4_0 KV.
- **Inkling-2-Mini UD-IQ2_XXS:** decode 18-24 tok/s at short context, and flatter at long context (12.4 at 64k).
  - The DSpark drafter loses (6-9 tok/s).
  - Fewer loop passes ruins quality.
- **No gain:** MoE fusion PRs #33745 and #33170, the tile PRs #33784 and #30738, and `GGML_OP_OFFLOAD_MIN_BATCH`.

### Follow-up (2026-12-06/07): KV types, expert cache, Strata, speed rounds

Section 8 of the 12-05b report. Measured with fans still uncontrolled.
- **q4 KV is free.** q4/q8/mixed/adaptive KV (opt-in `LLAMA_KV_EDGE`, per-layer KV patch) all stay within error of f16 on prose/docs/code perplexity for both models, and pass the 6/6 code check. q4 is as fast as q8.
- **`-ub 2048` at 32k: +25-30 % prefill** (Qwen4 394/356/326 vs 306/300/275).
  It loses the device when combined with a drafter, so use ub 1024 there.
- **The GPU expert cache does not pay.**
  - Same-session checks with a rest before each run show `--moe-cache-mib` costs ~1 tok/s at short context.
  - At 64k it decodes slower than the static split (16.6 vs 17.9-19.1).
  - All 40 expert layers on the CPU with a big cache: 8-21 vs 29, and it needs `--no-host`.
  - Best Qwen4 stays n24 with no cache: decode 25.8-27.3, prefill 238-458, at 32k context.
- **Inkling:** `-ot` layers 5,18,19 on CPU stays best (decode 24-24.8). n8 + cache: 14-20.
- **Hot decode (~10) is heat pauses**, not slower kernels.
  - The pauses account for the whole gap.
  - Moving the governor resume point (83/88/91 °C) changes nothing.
  - Perf level auto is 10-13 % slower than high.
  - Fixing the fans (`t2smc` for kernel 7.2.15, built in `~/src/t2smc-kait2en`, needs root to install) is the remaining lever.
- **Strata:** decode 6.4 -> 9.6-13.2 with an opt-in patch (`STRATA_NODRAFT_T1`; it stops verifying stale draft rows when no drafter is loaded). GPU time per token matches llama.cpp; heat pauses and slow prefill make it lose. Parked.
- **Drafters (Qwen4 chat):** suffix + DFlash2 (p-min 0.6): edits 48-72, summary 12-22. Inkling suffix: no gain.

