# Campaign state - 2026-11-16 (started 15:46 CST, deadline 22:46; GPU queue ran 16:13-21:15 after a ~20 min usage-limit pause at the start)

## Defaults chosen (no questions asked)
- ENGINE_REPO: `~/llama.cpp`. Three builds compared: `fork` = `build-vulkan` (f937352d3, the 2026-11-06 baseline binary), `camp3` = worktree `~/llama.cpp-camp3` (branch `camp3-fork`, the fork plus small upstream PRs), `up` = worktree `~/llama.cpp-up1116` (branch `camp3-upstream`, upstream master e8fbcad85 of 2026-11-16).
- PRIMARY: Qwen3.6-35B-A3B (UD IQ2_M, IQ3_XXS) and Flint 40B-A2.5B (UD IQ2_XXS, IQ3_XXS). No secondary or baseline-only models.
- PROTECTED: `~/llama.cpp` main checkout (dory-pr30306) and its `build-vulkan`, the other existing worktrees, tracked files in this repo outside this folder.
- PROD_SERVICE: none. `lactd` settings (power profile mode) restored to BOOTUP_DEFAULT after every thermal test.
- DOCS_FILE: `IMPROVEMENTS.md` in this folder. No push.

## Machine (re-read today)
| | |
|---|---|
| CPU | i9-9880H, 8 cores / 16 threads, AVX2 + FMA, no AVX-512/VNNI, governor powersave |
| RAM | 15 GiB, ~13 GiB available at start, zram swap 8 GiB |
| GPU | Radeon Pro 5600M (Navi 12, gfx1011), 8176 MiB HBM2, CPU-visible 1024 MiB, no ReBAR |
| PCIe | **Gen 3 x8** per LACT (the 11-06 notes said x16); host-to-device 6.8 GB/s from the repo record, consistent with x8 |
| OS | Fedora 45, kernel 7.2.15-310.t2.fc45, Mesa 26.2.6 RADV |
| Power | `t2smc` module absent on this kernel: `power1_cap_min = max = 50 W`, the 35 W cap of 11-06 cannot be set. sudo needs a password. |
| Thermal | at 50 W an 8k Qwen prompt reached 104 C on 11-07. This campaign adds a harness governor: pause the server (SIGSTOP) at 95 C junction, resume at 85 C, hard kill at 103 C. Paused seconds are recorded per request and are included in the reported tok/s. |

## Bottleneck per model (unchanged from 11-06)
Decode: CPU expert mat-vec for the `--n-cpu-moe` layers plus PCIe uploads of expert-cache misses. Prefill: PCIe uploads plus CPU experts. VRAM is the wall (device lost above ~7.9 GB). On this boot, heat is a second wall for prompts of 8k and more.

## Method
One GPU queue under `flock /tmp/claude-1000/gpu.lock`, GPU idle check, model file dropped from page cache, cool to 65/68 C before each server session, real-text prompts (wikitext prefix cut at line ends: 2k/8k/16k/32k/64k/124k), 2-3 repetitions, ranges reported. Rows in `harness/results.csv`.
