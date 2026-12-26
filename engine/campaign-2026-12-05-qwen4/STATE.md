# Campaign state - 2026-12-05, Qwen4-35B-A3B (started 09:41 CST, deadline 16:41)

## Defaults chosen
- Model: Qwen4-35B-A3B, Unsloth **UD-IQ2_XS** (core 12.95 GB, user's pick: closest to the Qwen3.6 IQ3_XXS size)
  + the per-layer n-gram ("engram"/PLE) table, IQ4_NL, 11.52 GB, shard 2, read lazily from the SSD.
  Disk freed for it (user approved): deleted Flint IQ3_XXS and Qwen3.6 IQ3_XXS.
- Engines: `up` = upstream llama.cpp master db7654fe6 (2026-12-05, has Qwen4 #33626 and `--lazy-mode`), worktree `~/llama.cpp-q4`
  (branch `q4-campaign`), Vulkan; `av` = Avalon main fb78456b1 (2026-12-05, Qwen4 + its own expert cache), worktree
  `~/avalon-q4` (branch `q4-rdna1`) + our RDNA1 FA patch, HIP gfx1010 build, `HSA_OVERRIDE_GFX_VERSION=10.1.0`;
  Strata main f60fcb3 (v0.2.28) cloned at `~/strata-q4` (Qwen4 path needs a trunk re-split + pack, see report).
- Protected: `~/llama.cpp` and the other old worktrees, `~/Projects/Avalon` (its uncommitted debug diff saved as
  `avalon-d727ccf63-local.diff`), tracked repo files outside this folder.
- PROD_SERVICE: none. DOCS_FILE: `IMPROVEMENTS.md` here. No push.

## Machine (re-read today)
| | |
|---|---|
| CPU | i9-9880H, 8C/16T, AVX2+FMA, no AVX-512 |
| RAM | 15.5 GiB, ~11-12 GiB available, zram 8 GiB |
| GPU | Radeon Pro 5600M (Navi 12, gfx1011), 8176 MiB HBM2, no ReBAR, PCIe Gen3 x8 (~6.8 GB/s H2D) |
| OS | Fedora 45, kernel 7.2.15-310.t2.fc45, Mesa RADV |
| Power | `t2smc` still absent: GPU cap pinned at 50 W (min = max = 50 W). Harness governor (SIGSTOP at 93 C, resume 83 C) stays on. |
| Disk | NVMe, 19 GB free after the download |

## Model facts that set the bottleneck
- 40 layers = 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention), each followed by MoE (256 experts, 8 routed + 1 shared, expert FFN 512).
- KV only on the 10 QSA layers: 20 KiB/token at f16, ~5.6 KiB at q4_0 -> 128k context is ~0.7 GiB at q4_0 (Qwen3.6 needed more).
- PLE table: 128 x 160M rows IQ4_NL; a few 72-byte rows per token per head -> random SSD reads, tiny for decode.
- Bottleneck expected as Qwen3.6: CPU expert mat-vec for `--n-cpu-moe` layers + PCIe for expert uploads in prefill; heat at 50 W.

## Method
Same harness as 11-16 (`harness/camp.py`): one GPU queue under flock, idle check, model shards dropped from page cache
(includes the PLE shard, so every session starts with a cold table), cool to 65/68 C, governor, 2-3 reps, ranges.

## Builds
- `~/llama.cpp-q4f` (branch `q4-fusion`, local): master db7654fe6 + cherry-pick of #33710 (653ee6f29) + merge of #33412.
  Configure adds `-DGGML_VULKAN_SHADERC_GLSLC=~/lin_work/sysroot/usr/bin/glslc -DGGML_VULKAN_SHADERC_LIBRARY=/usr/lib64/libshaderc_shared.so.1
  -DGGML_VULKAN_SHADERC_INCLUDE_DIR=~/lin_work/shaderc-dev/usr/include` (headers from `dnf download libshaderc-devel`, unpacked with rpm2cpio, no root),
  plus the usual sysroot Vulkan paths (`-DVulkan_INCLUDE_DIR=~/lin_work/sysroot/usr/include -DVulkan_GLSLC_EXECUTABLE=... -DSPIRV-Headers_DIR=...`).
- Strata: `cmake -S engine -B build-q4lite-hip -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1010 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_OWN_CPU_QUANT=OFF`
  + `strata-rdna1-q4lite-iq2.patch`; python tools need a venv with numpy + regex (`~/lin_work/strata-venv`).
