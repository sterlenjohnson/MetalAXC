# Campaign state - 2026-11-06 (4 h, deadline 11:40:47 CST, no new experiments after 11:10:47)

## Defaults chosen (no questions asked)
- ENGINE_REPO: ~/llama.cpp branch `vk-rdna1` (Vulkan fork, build-vulkan), plus unpatched upstream `c7fc50941` (worktree build) and Avalon `d727ccf63` (HIP, gfx1010 build + `HSA_OVERRIDE_GFX_VERSION=10.1.0`).
- PRIMARY models: Qwen3.6-35B-A3B (IQ3_XXS; IQ2_M added) and Flint 40B-A2.5B (IQ3_XXS; IQ2_XXS added). SECONDARY: none. BASELINE_ONLY: none.
- PROTECTED_PATHS: ~/llama.cpp main checkout (branch dory-pr30306), ~/Projects/Avalon sources, ~/Projects/intel-mac-llama tracked files. Work happens in scratchpad copies, worktrees, and this folder.
- PROD_SERVICE: none user-facing. System daemon `t2-zone-power` left untouched. GPU power cap restored to its pre-campaign value (35 W) at the end.
- DOCS_FILE: engine/campaign-2026-11-06/IMPROVEMENTS.md (+ results.csv). No push.

## Machine
| | |
|---|---|
| CPU | Intel Core i9-9880H, 8 cores / 16 threads, 2.3 GHz base, 4.8 max, AVX2 + FMA + F16C only (no AVX-512), L3 16 MiB, governor `powersave`, no pinning limits (bare metal) |
| RAM | 15 GiB (zram 8 GiB swap present), THP = madvise |
| GPU | AMD Radeon Pro 5600M (Navi 12, RDNA1 gfx1011, 40 CU), 8176 MiB HBM2, GTT limit 7933 MiB; Mesa 26.2.3 RADV, Vulkan 1.4.354; board power cap range 20-50 W (campaign fixed at 35 W) |
| PCIe | link reports 8 GT/s x16 (3.0); measured host->device 6.8 GB/s in the repo record (engine/linux/ORDER_OF_EVENTS.md); not re-measured today |
| Storage | Apple NVMe 1 TB, ext4; not benchmarked (model files are pinned in RAM or page-cached; disk only matters for the mmap path) |
| OS | Fedora 44, kernel 7.2.8-310.t2.fc44 (t2linux), 16 logical CPUs |
| Thermal | CPU and GPU share one heat pipe; at 50 W cap every 128k run hit the 101 C junction watchdog within 2 min, at 35 W junction peaks 87-93 C |

## Bottleneck per model (from earlier measurements; re-checked by this campaign's ladder)
- Both models are MoE with most expert weights in host RAM (`--n-cpu-moe`): decode is bound by the CPU-side expert mat-vec (~2 ms per CPU layer per token) and PCIe upload of cache misses; prefill is bound by PCIe (6.8 GB/s) plus CPU experts. GPU compute is not the limit.
- Context depth adds attention cost and, for Flint, makes decode fall faster than for Qwen.
- VRAM is the hard wall: 7.5-7.9 GB used at 100-128k; going over gives `device lost` ("Not enough memory for command submission").

## Method
- One GPU queue, `flock /tmp/claude-1000/gpu.lock`, GPU idle check, model files dropped from page cache (posix_fadvise DONTNEED), cap 35 W, cool-down to 65/68 C, junction watchdog 101 C, kill by process group. Harness: scratchpad `camp/camp.py`; every row goes to `results.csv`.
- Prompts: real text (arena_ctx corpus), cut to 2k / 8k / 16k / 32k / 64k; actual token count recorded per row.
