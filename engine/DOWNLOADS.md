# Downloaded models and Prism ML support

Downloaded/verified from Hugging Face into `$HOME/llama.cpp/models`:

| Model | Hugging Face file | Bytes | SHA-256 |
|---|---|---:|---|
| Gemma 4 12B IT QAT | [`unsloth/gemma-4-12B-it-qat-GGUF`](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) / `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` | 6,716,356,800 | `90fd44e29e0d7cffeb0fd00dc73cfdab9ed0b0e95306ecf7821ea634c940c370` |
| Bonsai 8B 1-bit | [`prism-ml/Bonsai-8B-gguf`](https://huggingface.co/prism-ml/Bonsai-8B-gguf) / `Bonsai-8B-Q1_0.gguf` | 1,158,654,496 | `284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54` |
| Bonsai 27B ternary | [`prism-ml/Ternary-Bonsai-27B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf) / `Ternary-Bonsai-27B-Q2_g64.gguf` | 7,585,330,240 | `59a45d1ecef702b14531b06d22949f33b25c1897da31a8c0b298e01e4d9138eb` |
| Ornith 1.0 9B | [`ornith-ai/Ornith-1.0-9B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.0-9B-GGUF) / `ornith-1.0-9b-Q4_K_M.gguf` | 5,629,108,704 | `5720d1f671b4996481274fffe01868c3c36e87c135cc8538471cc7bd6087b106` |
| Qwen3.5 0.8B Q8_0 | [`unsloth/Qwen3.5-0.8B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) / `Qwen3.5-0.8B-Q8_0.gguf` | 811,843,840 | `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c` |
| Qwen3.5 0.8B Q4_K_M | [`unsloth/Qwen3.5-0.8B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) / `Qwen3.5-0.8B-Q4_K_M.gguf` | 532,517,120 | `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517` |

The Gemma file was already present but was refreshed from Hugging Face because the remote file had a newer size/hash. The Hugging Face Xet transfer cache was removed after downloading; the model files were retained.

**Bonsai 27B: use the `g64` pack, not `Q2_0`.** Prism ships two ternary packs for the 27B and they are not interchangeable:

- `Ternary-Bonsai-27B-Q2_0.gguf` (7,165,121,600 B, sha256 `868c1171…`) is the **g128** pack — one f16
  scale per 128 weights, averaging **17 bytes per 64-element block**. It loads only on PrismML's
  [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp) fork (`PQ2_0`).
- `Ternary-Bonsai-27B-Q2_g64.gguf` (7,585,330,240 B, sha256 `59a45d1e…`) is the **g64** pack — one f16
  scale per 64 weights, **18 bytes per block**, which is exactly upstream's `block_q2_0`
  (`QK2_0 = 64`, `ggml-common.h:187`). This is the one to fetch.

Feeding the 17-byte file to upstream builds the tensor wrong at load and the model does not run; that
was the earlier "Ternary Bonsai 27B Q2_0 won't load" result in [linux/README.md](linux/README.md),
and the bytes were never the problem. Check a file with
`python3 engine/linux/tools/expert_size.py`-style block arithmetic (`gguf_types.py` pattern: size ÷
(n_elements/64)) — 18.0 means upstream, 17.0 means the Prism fork.

The two Qwen3.5 0.8B quants were pulled as speculative-decoding draft-model candidates for the Ternary Bonsai 27B target (Qwen3.6-hybrid-backbone, per its model card), on the theory that Qwen3.5 is a closer generation to that base than the plain-Qwen3 smaller Bonsai sizes, whose vocab (151,669 tokens) is incompatible with the 27B's (248,320 tokens). Both quants passed the vocab check but hit an unrelated M-RoPE decode bug in `llama-speculative`; see the "Speculative decoding: rejected" section in [OPTIMIZATION_RESEARCH.md](OPTIMIZATION_RESEARCH.md) for the full result. Both files were removed 2026-09-12 (1.3 GB reclaimed) now that the rejection is final; hashes above allow exact re-fetch if ever needed.

## Prism ML branch

`$HOME/llama.cpp` is currently on the Prism ML `prism` branch:

- Remote: `https://github.com/PrismML-Eng/llama.cpp`
- Commit: `9ca265a57f85f2117942490f421f64a226dd9847`
- Builds: the original compatibility build was Metal enabled with Vulkan disabled at `$HOME/llama.cpp/build` (removed 2026-09-12 to reclaim 1.3 GB; rebuildable with `-DGGML_METAL=ON -DGGML_VULKAN=OFF`); the clean Vulkan recheck is Metal disabled, Vulkan enabled, and Accelerate/BLAS enabled at `$HOME/llama.cpp/build-prism-vulkan`.
- Test executables: `$HOME/llama.cpp/build/bin/llama-simple` and the Vulkan build's `llama-bench`, `llama-completion`, and `llama-parallel`.

The Prism branch is required for the `Q1_0`/`Q2_0` Bonsai GGUF formats. Do not mix its GGML libraries with a stock llama.cpp build.

## Smoke tests on this Intel Mac

- Bonsai 8B Q1_0: **passed on Metal** with `GGML_METAL_CONCURRENCY_DISABLE=1`; generated sentence-like output at roughly 3.9 tok/s.
- Bonsai 27B ternary Q2_0: **passed on CPU**, but only about 0.05 tok/s for a four-token smoke test.
- Bonsai 27B ternary Q2_0: **Metal failed** with a Metal command-buffer internal error on the Radeon Pro 5600M.
- Gemma 4 12B QAT: **passed on CPU**; Metal failed with the same command-buffer internal error under the Prism branch.

For this Intel AMD Mac, use the Prism branch for Bonsai format support but treat Prism Metal execution for the 27B ternary and Gemma 12B files as unsupported until the backend issue is fixed. Keep the previously validated mainline Vulkan path for ordinary GGUF models.

## Official Prism Vulkan recheck

A clean official Prism build at commit `9ca265a57f85f2117942490f421f64a226dd9847` was configured with `GGML_VULKAN=ON`, `GGML_METAL=OFF`, and Apple Accelerate/BLAS. All runs selected `Vulkan0` (AMD Radeon Pro 5600M), `-ngl 99`, `-sm none`, `-mg 0`, `--no-host`, and `-ot token_embd.weight=Vulkan0`. The tensor override is required for a true no-model-weight-CPU-fallback run because the default buffer selection leaves the large token embedding CPU-mapped.

| Model | Prompt tok/s | Generation tok/s | Result |
|---|---:|---:|---|
| Bonsai 8B Q1_0 | 16.33 | 39.09 | Pass; 37/37 layers Vulkan0, CPU compute buffer 0 MiB |
| Ternary Bonsai 27B Q2_0 | 4.00 | 10.58 | Pass; 65/65 layers Vulkan0, CPU compute buffer 0 MiB |
| Gemma 4 12B QAT | 10.64 | 17.76 | Pass; 49/49 layers Vulkan0, CPU compute buffer 0 MiB |

Gemma was additionally tested with `llama-parallel --parallel 2 --sequences 2 --kv-unified -pps --fit off -c 2048 -b 320 -ub 128`; verbose logs confirmed `n_ctx=2048`, `n_ctx_seq=2048`, and `kv_unified=true`. The unified KV cache used one 2048-cell pool rather than splitting the context into per-client halves.

A four-way test used `--parallel 4 --sequences 4 --kv-unified`, `--cache-type-k q8_0`, `--cache-type-v q8_0`, and `-fa on`. It completed four Vulkan requests; the batched benchmark reached 13.35 aggregate generation tok/s. Q8 V-cache requires flash attention in this build; `q8_0/q8_0` with `-fa off` is unsupported. See [RESULTS.md](RESULTS.md) for the full parallel table.

## Ornith 1.0 9B Vulkan test

The Q4_K_M file is a Qwen3.5-family (`qwen35`) GGUF with a 262,144-token model context. The unpatched Prism Vulkan build and a separately built current mainline Vulkan build produced non-language Unicode/gibberish with pure Vulkan; CPU/Accelerate was coherent. `GGML_VK_DISABLE_F16`, async/fusion/MMVQ toggles, and the upstream MoltenVK Flash Attention workaround did not fix the failure.

A targeted local Prism fix was applied in `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp`: the shared-memory Gated Delta Net path now derives its lane/column addresses from `gl_LocalInvocationID.x` instead of `gl_SubgroupInvocationID`. This avoids the MoltenVK/AMD subgroup-ID path that was corrupting Qwen3.5 state. The Vulkan shaders and both `llama-completion` and `llama-server` were rebuilt.

With the patch, the requested pure-Vulkan profile passed two reasoning/code smokes at 32K context and Q8 K/V:

```text
-c 32768 -ctk q8_0 -ctv q8_0 -fa on
--device Vulkan0 -ngl 99 -sm none -mg 0 --no-host
-ot token_embd.weight=Vulkan0 -t 8 -tb 8 -b 128 -ub 128
```

The final 64-token run reached 94.59 prompt tok/s and 23.28 generation tok/s. Ornith is now loaded by the local llama.cpp router on `127.0.0.1:8080` and registered in Pi as `ornith-1.0-9b-Q4_K_M`. The patch is local/experimental; keep the correctness smoke test after rebuilding or changing the Vulkan source.

## Pi integration

A symlink-only model directory was created at `$HOME/llama.cpp/ornith-pi-models` so the router exposes Ornith without duplicating the 5.6 GB file. The patched router is running in a cmux pane with 32K context, Q8 K/V, Flash Attention on, Vulkan0, no host fallback, and the embedding tensor override. Pi's built-in `llama.cpp` provider is configured at `http://127.0.0.1:8080`; `/model` can select `ornith-1.0-9b-Q4_K_M` after the router is running. The same setup can be started with `LLAMA_BASE_URL=http://127.0.0.1:8080 LLAMA_API_KEY=local pi` if needed.

## Optimized benchmark starting point

The previous winner on this Mac was Vulkan/MoltenVK with 8 threads, batch/ubatch 128, and flash attention off. I used that profile as the starting point:

- **Gemma 4 12B QAT, mainline Vulkan:** 9.27 prompt tok/s and 18.81 generation tok/s at `p128/n32`, `t8`, `b128/ub128`, `fa=off`.
- **Gemma 4 12B QAT, flash attention on:** 9.69 prompt tok/s and 9.61 generation tok/s; rejected.
- **Bonsai 8B Q1_0, Prism Metal:** 10.21 prompt tok/s and 3.90 generation tok/s at the same profile.
- **Ternary Bonsai 27B Q2_0, Prism CPU/Accelerate:** 0.261 prompt tok/s and 0.240 generation tok/s on a short `p16/n8` run; use only as a compatibility fallback.

For Gemma chat correctness, the Vulkan completion binary required `--jinja`; without it, the older completion wrapper returned end-of-text or aborted on the model's custom template. The 16-token Jinja smoke produced meaningful thought output before truncation.

These are single-pass measurements and were taken while the laptop was thermally loaded. Use `THREADS=8`, `THREADS_BATCH=8`, `BATCH=128`, `UBATCH=128`, `FLASH_ATTN=0`, and a 2048 context as the conservative starting profile.

These optimized rows are retained as historical baselines; the 2026-08-10 MoltenVK 1.4.2 Flash Attention recheck is recorded in [RESULTS.md](RESULTS.md).

See [`GGUF_INVENTORY.txt`](GGUF_INVENTORY.txt) for all non-empty `.gguf` files found under `$HOME` (including vocabulary files and duplicate source-checkout files).
