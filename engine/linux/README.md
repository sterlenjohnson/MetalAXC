# T2 Fedora benchmark kit (Radeon Pro 5600M, native Vulkan / RADV)

Purpose: find out how much the macOS stack (MoltenVK over Metal) holds the 5600M back, and whether Linux gives real power and clock control.
Everything here mirrors the macOS protocol in `../RESULTS.md` so the numbers are comparable. Nothing was run on Linux when this was written; treat the scripts as untested until your first run.

## Steps

```bash
cd engine/linux
./setup_fedora.sh          # deps, builds upstream llama.cpp (Vulkan), prints kernel/Mesa/devices and the amdgpu sysfs files it can see
./fetch_models_linux.sh    # ~24 GB into ~/models (same models as the macOS runs) + wikitext
./ppl_check.sh             # correctness gate: perplexity must match macOS within 1.5%
./bench_linux.sh           # prefill + decode per model, with watts/temps/clocks
./power_cap_sweep.sh       # decode speed against the amdgpu power cap (asks for sudo; restores the cap on exit)
```

Bring back `results/*.csv` and `results/env_*.txt` (plus the setup script's printout). Run the benchmark on AC power with the lid open, nothing else running. Check `ppl_check.sh` first: a speed result with a perplexity mismatch is not a result.

## What to compare against (macOS, MoltenVK, same flags: `-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2`)

| Model | prefill tok/s | decode tok/s |
|---|---:|---:|
| OLMoE-1B-7B Q4_K_M | 244 | ~121 |
| LFM2.5-8B-A1B Q5_K_M | 183 | 97 |
| LFM2.5-24B-A2B IQ2_XXS | 165 | ~37 |
| Ornith 1.0 9B Q4_K_M | 55 | ~30 |

macOS board power under decode is about 40-50 W with the core clock falling from ~1100 to 770-970 MHz; memory clock 1380-1512 MHz.

## Things that can differ and why they matter

- Linux llama.cpp is upstream, without the MoltenVK patches used on macOS (emulated int-dot default, MoE tile selection, Q2_0 tile, rows per workgroup). RADV may report hardware int dot, which would enable the MMVQ path by itself. If a model's perplexity mismatches, stop and report before trusting speed.
- The Ornith (Qwen3.5 hybrid) model needs gated-delta-net support in the Vulkan backend; if its output is garbled, that is a backend issue, not a measurement.
- `power_cap_sweep.sh` only writes `power1_cap`. Overclocking, voltage tables (`pp_od_clk_voltage`) and forced DPM levels are deliberately not scripted; read them from the setup printout and decide for yourself.
- If `power1_cap` is absent, the kernel exposes no GPU power cap through hwmon for this chip. That is a valid answer for the "can Linux cap it" question.
- The dGPU on a T2 MacBook Pro can be muxed with the Intel iGPU. The scripts pick the AMD device by name from `vulkaninfo`; confirm `env_*.txt` shows `GGML_VK_VISIBLE_DEVICES` and the AMD device name.

## Reviewer notes (an independent read of these scripts, untested on hardware)

- **Memory clock and watts are not like-for-like.** macOS `Memory Clock(MHz)` is the HBM2 data rate (1380-1512 under load); Linux `freq2_input` most likely reports the memory clock itself, about half that. macOS board watts come from the driver's `PerformanceStatistics`; Linux `power1_average` is the SMU's socket power. Compare trends, not absolute watts.
- **The 24B prefill will differ by about 2.7x for a reason that is not the OS.** Upstream llama.cpp lacks the rows-per-expert MoE tile selection (60 vs 165 tok/s on macOS, see `../RESULTS.md`). Judge LFM2.5-24B prefill against 60, not 165, before blaming Linux.
- **Pin the commit.** `LLAMA_REF=<sha> ./setup_fedora.sh` checks out a fixed llama.cpp; record the one you used.
- **Fans.** On T2 Macs the SMC drives the fans; install and run `t2fanrd` or the cooldown wait will not reach 60 C and thermals will not match macOS. `fan1_input` may be blank (amdgpu does not own the fans).
- **power1_cap behaviour.** Expect lowering the cap to work and raising it above the default to be refused unless `amdgpu.ppfeaturemask` enables overdrive. It does not survive a reboot.
- **Display and VRAM.** If the dGPU drives the internal panel, the compositor takes VRAM and the 24B IQ2_XXS model could spill into system memory without an error. Check `mem_info_vram_used` during a run.
- **Unverified build details:** whether current `llama-perplexity` still accepts `-fa 0`; whether llama.cpp now wants `openssl-devel` rather than `libcurl-devel`. If the build complains, install what it names.
