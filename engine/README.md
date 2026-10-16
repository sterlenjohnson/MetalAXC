# Intel Mac + llama.cpp review

This folder contains a repeatable check for an Intel 16-inch MacBook Pro with the Radeon Pro 5600M. It does not download models automatically. The manually downloaded Gemma 4 QAT and Prism ML Bonsai files, branch, hashes, and smoke-test results are recorded in [`DOWNLOADS.md`](DOWNLOADS.md); [`GGUF_INVENTORY.txt`](GGUF_INVENTORY.txt) lists the GGUF files found under `$HOME`; ROCm/Vulkan feasibility research is in [`BACKEND_RESEARCH.md`](BACKEND_RESEARCH.md); additional flag and source-level optimization research is in [`OPTIMIZATION_RESEARCH.md`](OPTIMIZATION_RESEARCH.md).

## Executive result

The machine is a good **CPU or Vulkan/MoltenVK** host for small and medium GGUF models. The default **Metal path is broken on this discrete AMD GPU**, but a current-source workaround makes it correct for the tested case:

- The installed Homebrew `llama.cpp` build is x86_64 and exposes only Accelerate/BLAS, so `-ngl` cannot use the 5600M.
- A source build with Metal detected the 5600M, but an 8B Q4_K_M model produced visibly corrupt text by default.
- Setting `GGML_METAL_CONCURRENCY_DISABLE=1` and keeping flash attention off made that same Metal test produce correct text, but it remained much slower than Vulkan.
- A source build with Vulkan/MoltenVK detected the 5600M, produced sensible text, and was substantially faster than CPU inference in the short benchmark.
- Prefer Vulkan GPU 0 or CPU. Use Metal only with the workaround and always run the smoke test before trusting its output.

## Hardware observed

`system_profiler` reports:

| Component | Observed configuration |
|---|---|
| Model | `MacBookPro16,4` / A2141, 16-inch Intel MacBook Pro family |
| CPU | 2.3 GHz 8-core Intel Core i9-9880H, 16 logical CPUs |
| Memory | 16 GB 2666 MHz DDR4, onboard/non-upgradable |
| GPUs | Intel UHD Graphics 630 + AMD Radeon Pro 5600M |
| AMD VRAM | 8 GB HBM2; separate from the 16 GB system RAM |
| OS | macOS 26.4.1, x86_64 |
| Battery | 731 cycles; 7032 mAh full-charge capacity vs 8790 mAh design; macOS condition reported Normal |

Apple groups this hardware under **MacBook Pro (16-inch, 2019)**. The 5600M was added as a higher-end BTO option in June 2020, so it is best described as the 2019 16-inch chassis/family with the later 5600M option. `MacBookPro16,4` and the 2.3 GHz i9/16 GB/5600M combination match the reference configuration.

## Model guidance for 16 GB RAM / 8 GB VRAM

Approximate Q4 model-weight budgets (actual use also needs KV cache, compute buffers, the OS, and the application):

| Model class | Expected fit | Recommendation |
|---|---:|---|
| 0.5–4B Q4/Q5 | ~0.5–2.5 GB | Coolest and most responsive; best for routine local use |
| 7–8B Q4_K_M | ~4.5–5 GB | Sweet spot; fits system RAM and the 5600M at modest context |
| 7–8B Q6/Q8 | ~5.5–8.5 GB | Better quality, but 8 GB VRAM becomes tight once buffers/KV are included |
| 12–14B Q4_K_M | ~8–9 GB | Can run in 16 GB RAM with a modest context; expect slower CPU or partial offload |
| ~20B Q4 | ~12–14+ GB | Marginal on 16 GB after KV/OS; likely to compress or swap; avoid as a default |
| 30B+ Q4 | ~18+ GB | Not a practical fit in 16 GB system RAM |
| 70B Q4 | ~40+ GB | Not feasible on this machine |

For the 8B Llama 3 Q4_K_M model tested here, the GGUF was 4.58 GiB. With a 2048-token context, llama.cpp reported about 256 MiB for the F16 KV cache and 258 MiB for compute buffers. Context length increases memory use, so start at 2048 or 4096 rather than 8192+.

## Measured llama.cpp results

Test model: `Meta-Llama-3-8B-Instruct`, 8.03B parameters, Q4_K_M, 4.58 GiB. Test settings: 128 prompt tokens, 32 generated tokens, 8 threads, one repetition, flash attention off. Results are a sanity check, not a universal benchmark.

| Build/backend | Prompt (tokens/s) | Generation (tokens/s) | Output correctness |
|---|---:|---:|---|
| Current source, CPU/Accelerate | 14.84 | 5.49 | Pass |
| Current source, Vulkan0 → AMD 5600M | 16.32 | 20.45 | Pass |
| Current source, Metal → AMD 5600M (default) | 3.03 | 0.98 | **Fail: corrupt output** |
| Current source, Metal + `GGML_METAL_CONCURRENCY_DISABLE=1` → AMD 5600M | 3.00 | 0.98 | Pass with `-fa off` |

The main table records one run; the later tuning pass below was run after cooling and observed higher Vulkan generation throughput. Sustained laptop thermals make these measurements variable.

The older installed Homebrew build (b7060, BLAS-only) also worked on CPU. Its thread sweep showed 8 threads was better than 4 or 16 for generation on this 8-core/16-thread CPU: approximately 1.44, 0.93, and 1.36 tokens/s respectively with its older CPU backend and settings. Start with `THREADS=8`; retest after changing builds.

The default Metal failure is important: benchmark throughput alone is not sufficient. The same fixed prompt/seed returned normal English on CPU and Vulkan, but output similar to `A:* the/. -, is/h from-s C c.ant` on Metal. Setting `GGML_METAL_CONCURRENCY_DISABLE=1` corrected the output in this test; this is the workaround described in [llama.cpp issue #19601](https://github.com/ggml-org/llama.cpp/issues/19601). A separate report documents the same class of discrete-AMD correctness problem on a Radeon Pro 5300M: [issue #19563](https://github.com/ggml-org/llama.cpp/issues/19563). The 2026-08-10 Prism/MoltenVK 1.4.2 recheck now records both FA modes; keep FA off for Llama/Gemma speed because FA remained slower there. See [RESULTS.md](RESULTS.md) for the dated comparison.

### Tuning pass

A separate Vulkan tuning pass on a cool system produced these observations for the same 8B model:

| Change | Prompt tok/s | Generation tok/s | Decision |
|---|---:|---:|---|
| 4 threads | 16.81 | 30.27 | works |
| **8 threads** | **17.19** | **30.35** | **use this** |
| 16 threads | 17.14 | 25.78 | slower generation / more heat |
| batch 128 | 15.79 | 28.21 | **best interactive choice** |
| batch 256 | 15.12 | 28.21 | no benefit |
| batch 512 | 13.29 | 28.07 | slower prompt processing |
| flash attention off | 16.66 | **29.79** | **default** |
| flash attention on | 16.68 | 16.39 | correct in the short smoke test, but much slower |

These are short single-pass measurements; laptop thermals can move the result substantially. Keep `THREADS=8`, `THREADS_BATCH=8`, `BATCH=128`, `UBATCH=128`, and `FLASH_ATTN=0` as the starting profile. The harness now exposes these settings and pauses between backends during `BACKEND=all` to reduce heat-related skew.

The table above is an older historical baseline. The 2026-08-10 MoltenVK 1.4.2 Flash Attention recheck, including both Bonsai formats, is recorded in [RESULTS.md](RESULTS.md).

## Building a GPU-enabled copy

The Homebrew build on this machine is CPU-only. A reproducible Vulkan build can be made outside this folder:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
cd /tmp/llama.cpp
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_METAL=OFF \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-vulkan --config Release --parallel 8 \
  --target llama-completion llama-bench
```

With Homebrew MoltenVK, select the AMD device explicitly:

```bash
export VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
export LLAMA_BENCH=/tmp/llama.cpp/build-vulkan/bin/llama-bench
export LLAMA_COMPLETION=/tmp/llama.cpp/build-vulkan/bin/llama-completion
```

For the official Prism ML branch, keep its Vulkan build separate from stock llama.cpp libraries:

```bash
cd "$HOME/llama.cpp"              # official Prism `prism` branch
cmake -S . -B build-prism-vulkan -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_METAL=OFF \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
  -DGGML_NATIVE=ON -DGGML_CCACHE=OFF \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON
cmake --build build-prism-vulkan --parallel 8 \
  --target llama-bench llama-completion llama-parallel llama-batched-bench
```

To keep model weights and graph execution on the AMD Vulkan device rather than the default CPU-repack embedding buffer, add:

```text
--device Vulkan0 -ngl 99 -sm none -mg 0 --no-host \
-ot token_embd.weight=Vulkan0
```

For a unified, unsplit context with two concurrent sequences, use the Prism `llama-parallel` example:

```text
llama-parallel --parallel 2 --sequences 2 --kv-unified -pps --fit off \
  -c 2048 -b 320 -ub 128
```

For four-way parallel Q8 KV testing, use both cache flags and enable flash attention; this Prism branch requires flash attention for a quantized V cache:

```text
--parallel 4 --sequences 4 --kv-unified \
--cache-type-k q8_0 --cache-type-v q8_0 -fa on
```

The same source build with `-DGGML_METAL=ON -DGGML_VULKAN=OFF` can be used for exploratory Metal testing. For this discrete GPU, set `GGML_METAL_CONCURRENCY_DISABLE=1` and `-fa off`; `METAL_SAFE=1` does this automatically in the harness. `METAL_SAFE=0` intentionally reproduces the broken default path.

## Running the check

```bash
cd /Users/sterlenjohnson/Projects/Intel-Mac-llama
MODEL="$HOME/llama.cpp/models/Ternary-Bonsai-8B-Q2_0.gguf"

# Safe default: CPU benchmark
./run_benchmark.sh "$MODEL"

# Recommended GPU path if a Vulkan build is installed
BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"

# CPU plus Vulkan; Metal is skipped unless explicitly enabled
BACKEND=all RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"

# Experimental Metal path with the discrete-AMD workaround and output check
BACKEND=metal ALLOW_METAL=1 METAL_SAFE=1 RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"

# Reproduce the known broken default Metal path (expected smoke failure)
BACKEND=metal ALLOW_METAL=1 METAL_SAFE=0 RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
```

The script records a redacted log in `results/`. It uses `llama-bench`, basic hardware information, battery state, and `pmset` thermal-limit snapshots. A short run is safer than looping large models. Keep the Mac on a hard surface with clear vents, use AC power, and pause between model tests.

For Vulkan on this Mac, select `Vulkan0` (the AMD GPU). Do not assume the Intel UHD device is faster merely because MoltenVK reports shared memory for it.

### Thermal control with PowerGovernor

Sustained runs on this laptop are cooling-limited: the CPU package and the 5600M share one thermal system, and a hot start makes back-to-back backend results incomparable. Where the [PowerGovernor](../../ChargeGuard) menu-bar app is installed, the harness uses it as a thermal source. Nothing here is required — without PowerGovernor the harness behaves exactly as it did before.

```bash
# Read-only: the default. Snapshots record fans/temps/watts, and the cooldown
# between backends waits for the machine to actually be cool.
BACKEND=all RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"

# Opt-in: hold the "cool" profile (lower PL1/PL2, Turbo off) for the run and
# restore whatever was set before on the way out, including on ^C.
POWER_PROFILE=cool BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"

# Point at a specific build, or turn the temperature gate off entirely.
POWER_GOVERNOR=/path/to/PowerGovernor COOLDOWN_TEMP_C=0 ./run_benchmark.sh "$MODEL"
```

| Variable | Default | Meaning |
|---|---|---|
| `POWER_GOVERNOR` | installed `.app`, then `PATH` | PowerGovernor executable |
| `POWER_PROFILE` | unset (read-only) | `cool`, `balanced`, or `performance` to hold for the run |
| `COOLDOWN_TEMP_C` | `70` | wait until the CPU is at or below this before a sustained run; `0` disables |
| `COOLDOWN_MAX_SECONDS` | `180` | ceiling on that wait |
| `COOLDOWN_POLL_SECONDS` | `5` | interval between temperature reads |
| `PG_TIMEOUT` | `20` | hard bound on any single PowerGovernor call |

Two behaviours are worth knowing about:

- **A PowerGovernor older than its control surface does not reject an unknown verb.** It falls through and launches the menu-bar app instead of answering, so an unbounded call would hang the benchmark and leave a stray instance behind. Every call is bounded and killed at `PG_TIMEOUT`; a call that times out is treated as no reading. Requires a build with the `temps=` line in `--hardware-status` — rebuild with `swift build` and reinstall if `COOLDOWN_TEMP_C` never seems to gate anything.
- **`POWER_PROFILE` is refused when the current profile cannot be read**, rather than applied and left behind. A setting the harness could not put back is not one it will change.

### MoltenVK argument buffers

The harness sets `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0` on the Vulkan backend by default. MoltenVK turns Metal argument buffers on by default (since 1.2.11), and on this discrete AMD GPU they measurably slow llama.cpp's batch-GEMM prompt path:

| Model | Prompt tok/s, arg buffers on | Prompt tok/s, arg buffers off |
|---|---:|---:|
| Ternary Bonsai 8B Q2_0 | 15.65 | **28.25** (+80%) |
| Llama 3 8B Q4_K_M | 17.08 | **29.06** (+70%) |
| Gemma 4 12B QAT | 10.56 | **17.20** (+63%) |

Generation is unchanged to modestly better, and deterministic output is byte-identical with the setting on or off, so this is a pure binding-path change and not a numerics change. The only cost is a single slower sample per process while Metal builds its binding tables; it does not recur. Set `MVK_ARG_BUFFERS=1` to restore MoltenVK's default. Full method and per-sample data: [RESULTS.md](RESULTS.md).

## Heat and throttling

The 16-inch redesign has substantially better cooling than the preceding 15-inch Intel MacBook Pro, but it is still a thin, high-power Intel laptop:

- Notebookcheck's 2019 5500M review of the same chassis measured 42 °C maximum surface temperature, 46.1 dB(A) peak fan noise, CPU cores briefly reaching 99 °C before settling around 77 °C, and macOS stress temperatures around 82 °C CPU / 76 °C GPU. It also described the internal temperatures as high even though sustained GPU throttling was not observed.
- A 10-run Cinebench test by AppleInsider measured roughly 96 °C under sustained CPU load while the 2.4 GHz i9 settled around 3.19 GHz, above its rated base clock. That demonstrates improved cooling, not a cool/silent system.
- A direct 5600M heat/noise comparison by Bare Feats concluded that the 5600M 16-inch MacBook Pro ran hottest and loudest in its comparison workload: [Bare Feats test](https://barefeats.com/16-inch-macbook-pro-5600M-heat-noise-test.html).
- During the initial cumulative llama.cpp builds and tests for this report, `pmset` recorded a temporary `CPU_Speed_Limit=62`; after about 15 seconds idle it returned to 100. In a later aggressive tuning sweep, the limit briefly reached 29 and the GPU thermal level reached 96; after about 60 seconds idle both returned to normal. No thermal or performance warning was recorded, and the battery sensor stayed near 31–32 °C. macOS does not expose CPU/GPU core temperature through the basic unprivileged commands used here, so these are signs of transient power/thermal limiting, not core-temperature measurements.

Practical settings: use 8 threads, moderate batch sizes, 2048–4096 context, and stop if the machine becomes excessively hot, noisy, or starts swapping. A cooling pad or raising the rear can help airflow, but do not block the intake/exhaust.

## Sources

- [Apple: MacBook Pro (16-inch, 2019) technical specifications](https://support.apple.com/en-us/111932)
- [EveryMac: 2.3 GHz i9 / 16 GB / Radeon Pro 5600M, MacBookPro16,4](https://everymac.com/systems/apple/macbook_pro/specs/macbook-pro-core-i9-2.3-eight-core-16-2019-5600m-16-4-scissor-specs.html)
- [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) — Metal and Vulkan build paths
- [llama.cpp issue #19601](https://github.com/ggml-org/llama.cpp/issues/19601) — discrete AMD Metal correctness workaround
- [llama.cpp issue #19563](https://github.com/ggml-org/llama.cpp/issues/19563) — discrete AMD Metal correctness report
- [llama.cpp issue #19431](https://github.com/ggml-org/llama.cpp/issues/19431) — Intel Mac Metal/Vulkan performance comparison and flash-attention caveat
- [Notebookcheck: MacBook Pro 16 2019 thermal review](https://www.notebookcheck.net/Apple-MacBook-Pro-16-2019-Laptop-Review-A-convincing-Core-i9-9880H-and-Radeon-Pro-5500M-powered-multimedia-laptop.445902.0.html)
- [AppleInsider: 16-inch MacBook Pro thermal test](https://appleinsider.com/articles/19/11/20/putting-the-16-inch-macbook-pros-thermal-management-to-the-test)
- [9to5Mac: Radeon Pro 5600M performance tests](https://9to5mac.com/2020/06/17/initial-tests-shows-impressive-performance-gains-with-new-5600m-amd-gpu-in-16-inch-macbook-pro/)
