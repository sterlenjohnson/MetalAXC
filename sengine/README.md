# sengine

A from-scratch C inference engine for the 2019 16-inch MacBook Pro with the
Radeon Pro 5600M (8 GB HBM2), 16 GB RAM and the i9-9880H. First model:
Qwen4-35B-A3B (GGUF, arch `qwen4exp`).

See [`DESIGN.md`](DESIGN.md) for the architecture and the measurements it is
built on.

## Build

```sh
make
```

## Usage

```sh
M=~/models/qwen4-raw/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf

./build/sengine info  $M                     # metadata, type histogram, totals
./build/sengine info  $M --tensors           # per-tensor inventory
./build/sengine model $M                    # qwen4exp hyperparameters + tensor check
./build/sengine tok   $M --text "hello"      # encode/decode
./build/sengine tok   $M --file DESIGN.md --roundtrip
```

The GGUF reader handles v2/v3, all metadata value types (including nested
arrays), and split files (`-00001-of-00002.gguf`): shards are discovered from
the first path and merged into one tensor list.

## Status

| milestone | state |
|---|---|
| M0 GGUF reader + CLI | done |
| M1 tokenizer (byte-level BPE, qwen-style splitter) | done, round-trips; ids verified identical to upstream llama.cpp on test prompts. The `qwen4` pre-tokenizer is upstream PR #33626 = qwen35 splitter + tiktoken `ignore_merges` (flag not yet implemented) |
| M2 CPU reference layers | done: all layer math implemented and running on real weights (`sengine probe`) |
| M3 CPU full model | done: greedy generation is coherent ("The capital of France is Paris"), per-position token ids and NLL match the upstream llama.cpp oracle across a 38-token text (continuous PPL 4.32 vs chunked 4.62; 3 positions with |dNLL| > 0.25, all from the oracle's q8 activation quantization). Oracle comparisons live in `tools/oracle_logits.cpp` |
| M4 Metal substrate | in progress: capability probe (`sengine metal-probe`); kernel harness (`sengine metal-test`) validates Metal against the CPU oracle - dequant bit-exact and Wave32 matvec (cos 1.0, max|rel| ~1e-6) for **all 11 quant types**; HBM residency proven (`sengine metal-bw`: 3 GiB live slab, tail == head at ~280 GB/s, zero swapouts, wired host pool held); dual-queue overlap probe next |

Known deltas vs the oracle (all understood): the oracle quantizes activations to q8 inside quantized matmuls, so its values carry ~0.5 % noise; the HC `inject` rows are pre-scaled by 1/hc upstream (same math, different placement).

## Layout

```
src/gguf.{h,c}       GGUF reader (mmap, split files, tensor inventory)
src/model.{h,c}      qwen4exp hyperparameters + tensor check
src/tokenizer.{h,c}  byte-level BPE tokenizer
src/cpu.{h,c}        scalar float kernels (oracle)
src/main.c           CLI
tools/               unicode table generator
DESIGN.md            architecture, constraints, milestones
```
