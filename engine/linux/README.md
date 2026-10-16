# T2 Fedora benchmark kit (Radeon Pro 5600M, native Vulkan / RADV)

Purpose: find out how much the macOS stack (MoltenVK over Metal) holds the 5600M back, and whether Linux gives real power and clock control.
Everything here mirrors the macOS protocol in `../RESULTS.md` so the numbers are comparable. **The kit has now been run** (Fedora 44, kernel 7.2.8-310.t2.fc44, Mesa 26.2.3 RADV, Vulkan 1.4.354, upstream llama.cpp `2a667032dc788c3a071d538e0b572e45a3f12731`, 2026-10-16). Results, and the one change you must make before any of them mean anything, are below.

## Steps

```bash
cd engine/linux
# llama.cpp: clone, pin, and apply the one engine patch BEFORE building (git apply fails if already applied)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp     # skip if it exists
git -C ~/llama.cpp checkout 2a667032dc788c3a071d538e0b572e45a3f12731   # LLAMA_REF
git -C ~/llama.cpp apply "$PWD/patches/p021-heads-first.patch"
./setup_fedora.sh          # deps, builds into ~/llama.cpp/build-vulkan (Vulkan), prints kernel/Mesa/devices and the amdgpu sysfs files it can see
./fetch_models_linux.sh    # ~24 GB into ~/models (same models as the macOS runs) + wikitext
./ppl_check.sh             # correctness gate: perplexity must match macOS within 1.5%
./bench_linux.sh           # prefill + decode per model, with watts/temps/clocks
./power_cap_sweep.sh       # decode speed against the amdgpu power cap (asks for sudo; restores the cap on exit)
```

Bring back `results/*.csv` and `results/env_*.txt` (plus the setup script's printout). Run the benchmark on AC power with the lid open, nothing else running. Check `ppl_check.sh` first: a speed result with a perplexity mismatch is not a result. The runs quoted in the docs are brought back under [`data/`](data/), with a README mapping each file to the script that made it.

Every script reads `LLAMA_BUILD` (default `~/llama.cpp/build-vulkan`; point it at another build directory to switch builds), and `gpu_sysfs.sh` finds the AMD card and its hwmon by vendor ID rather than by card number. Each run waits for the GPU edge temperature to reach `COOL_C` (default 65 °C; set `COOL_C` to change it). `bench_linux.sh`'s pp/tg columns are llama-bench means over its three `-r 3` repetitions.

**Device selection comes from llama.cpp, not vulkaninfo.** The scripts export `GGML_VK_VISIBLE_DEVICES` from `gpu_sysfs.sh`'s `amd_vulkan_index`, which parses `llama-bench --list-devices`. ggml indexes the devices it enumerates *in its own process*, and that order is not vulkaninfo's: here vulkaninfo reports the Radeon as `GPU1` while ggml reports it as `Vulkan0`. Taking vulkaninfo's index therefore selects the **Intel iGPU** and every bench silently runs on it at ~0.5 tok/s with no dGPU VRAM in use. If a run looks CPU-slow, check the `ggml_vulkan: 0 = ...` banner line first.

`power_cap_sweep.sh` restores the original `power1_cap` on exit. A SIGKILL or a power loss cannot run that restore; the cap then stays at the last value written until the next reboot, which resets it. To restore by hand, write the original value from `env_*.txt` back with `echo <uW> | sudo tee <amdgpu hwmon>/power1_cap`.

`patches/p021-heads-first.patch` is the one engine change this kit carries — apply it to the llama.cpp
checkout and rebuild (see "The context speed crash" below). Skip it to reproduce the upstream-kernel
numbers; the switch `GGML_VK_DISABLE_P021_MR=1` reverts it at runtime.

## What to compare against (macOS, MoltenVK, same flags: `-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2`)

| Model | prefill tok/s | decode tok/s |
|---|---:|---:|
| OLMoE-1B-7B Q4_K_M | 244 | ~121 |
| LFM2.5-8B-A1B Q5_K_M | 183 | 97 |
| LFM2.5-24B-A2B IQ2_XXS | 165 | ~37 |
| Ornith 1.0 9B Q4_K_M | 55 | ~30 |

macOS board power under decode is about 40-50 W with the core clock falling from ~1100 to 770-970 MHz; memory clock 1380-1512 MHz.

---

# Measured results: Linux (RADV) vs macOS (MoltenVK)

## ⚠️ First, the thing that dwarfs everything else: default memory placement is wrong on RADV

`ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp`, in `ggml_vk_create_buffer_device()`, picks for a
non-UMA device the memory-type set

```
{ DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT,   // "use rebar if available"
  DEVICE_LOCAL }
```

On this Mac's RADV the first type resolves to **GTT (system RAM)**, so the whole model lands in GTT and
every weight is streamed over PCIe (~6 GB/s) instead of HBM2 (~394 GB/s). Observed on OLMoE, `-ngl 99`:

| | vram_used | gtt_used | tg128 |
|---|---:|---:|---:|
| default | 1511 MiB | 4087 MiB (≈ the model) | **8.03** |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | 5789 MiB | 245 MiB | **171** |

**Export `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` for every run.** It forces `DEVICE_LOCAL` (= VRAM);
with `allow_sysmem_fallback` false, an overflow then *fails loudly* instead of silently spilling —
which is what you want for a clean fit/no-fit answer. The "memory clock stuck at 316 MHz" symptom seen
before the fix is a *symptom*: with it, mclk ramps to 770 MHz, sclk ~1126, ~44 W. Correctness is
unchanged (OLMoE PPL 9.1320 both ways; macOS 9.1635).

## Linux vs macOS, same flags (`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2`)

r=1, fix on, nothing else running:

| Model | Linux pp512 | macOS pp512 | Linux tg128 | macOS tg128 |
|---|---:|---:|---:|---:|
| OLMoE-1B-7B Q4_K_M | **1715** | 244 | **171** | ~121 |
| LFM2.5-8B-A1B Q5_K_M | **1124** | 183 | **127** | 97 |
| LFM2.5-24B-A2B IQ2_XXS | **411** | 165 | **38.5** | ~37 |
| Ornith 1.0 9B Q4_K_M | **370–386** | 55 | **34.5–37.0** | ~30 |

Linux is **2.5–7× on prefill and 1.04–1.4× on decode** (the 24B is 411/165 = 2.5×, 38.5/37 = 1.04×). The plot uses the top of the Ornith ranges (386 pp512, 37.0 tg128). Correctness gate: OLMoE 9.1320 (macOS 9.1635,
0.34%), Ornith 7.5857 (7.5853, 0.01%), LFM8B 25.6186 (25.5055, 0.44%). **Open mismatch:** LFM2.5-24B
IQ2_XXS 14.4496 vs 14.2268 (**1.57%**, over the 1.5% gate) — recheck with int-dot off before trusting
its speed.

`-r 3` back-to-back is thermally unstable on this laptop (GPU 87–98 °C, sclk sags 1126 → ~920), so r=3
means sit well below the r=1 table (e.g. OLMoE 1341 ± 231 / 134.8 ± 16.2). Cool between reps.

**This contradicts the reviewer note below:** Linux gets the 24B to **411 tok/s** where macOS got 165,
because RADV reports hardware int-dot (`int dot: 1`) and takes the MMVQ path with no MoltenVK patches.
Judge the 24B against 411, not 60.

![Linux/RADV vs macOS/MoltenVK, same flags](linux-vs-macos-speed.svg)

## The desktop's VRAM tax: 1.4 GB at first, 0.09–0.5 GB after switching GPU modes

In the initial runs the dGPU drove the internal panel (`card2-eDP-2`) in the default GPU mode, and
**every Intel connector was disconnected**, so the compositor's buffers were charged against the same
8 GB as the model. Switching GPU modes afterwards freed most of it:

| state | desktop MiB | free at idle MiB |
|---|---:|---:|
| total VRAM | 8176 | 8176 |
| initial, default GPU mode (gnome-shell + Xwayland) | ~1400 | ~6780 |
| initial, later reading | ~1050 | ~7130 |
| after switching GPU modes | 347–485 | ~7690–7830 |
| later still, panel lit and idle (2026-10-16 17:20) | **91** | **~8085** |

The panel connector still reports on the dGPU after the switch (`card2-eDP-1` connected, all `card1`
Intel connectors disconnected on 2026-10-16), so what the mode change cut is the compositor's VRAM
footprint, not the scan-out device. The last row is steady over repeated samples with the panel
**lit** (`dpms: On`), so that is the compositor's buffers genuinely gone from the dGPU rather than
blanked away — the card is left with the firmware/ring reservation and little else.

**Results measured before the switch were tuned against ~1.0–1.4 GB less VRAM than the card now
has.** At 91 MiB that is nearly a gigabyte, or ~3½ more resident expert layers for the 35B, which is
why the long-context limits and `--n-cpu-moe 20` are being re-measured.

Consequence: it sets where a model *loads* — 16k f16-KV for a 6.0 GB model (LFM8B) peaks near 7807 MiB
against an 8176 MiB total — and it is why long context is tight here. **Correction:** an earlier pass
claimed decode-at-depth *fails* at 16k. It does not; that was a parsing bug in the sweep (the
llama-bench test label for a depth run is `tg64 @ d512`, which a `tg[0-9]+` pattern misses), so every
decode row was mislabelled `FIT-FAIL`. See "The context speed crash" below for the real numbers.
Freeing that VRAM was the single biggest lever for long context, and the GPU-mode switch above is how
it was freed.

A full move of the panel to the iGPU is still not available: the panel is muxed to the dGPU, there is
no `vgaswitcheroo`, and although `apple_gmux` is loaded its `force_igd` parameter only acts at module
load and requires an `apple-set-os` EFI variable (absent here). The mode switch gets most of the
benefit without it.

## The context speed crash: reproduced here, and fixed here

Decode collapses as the cache grows. This is **not** a Linux quirk — it is the same defect the macOS
work profiled and fixed in `../RESULTS.md` ("Decode attention kernels: the context-depth slowdown,
fixed"): the non-flash-attention score product (`MUL_MAT_VEC f16 m=2304 n=1 k=128 batch=16`) grows
with depth because consecutive workgroups walk the cache a row apart. **The fix is now applied on Linux
too.**

Upstream dispatches that kernel's workgroups as `{1, rows, channels}`, so consecutive workgroups differ
in the row (key) index and each reads 256 B with a stride of `nchannels*ncols*2 ≈ 4 KB` — the cache is
swept once per head. Swapping the grid to `{1, channels, rows}` makes those reads contiguous. That is
the dominant half of the macOS fix (their diagnosis: *"changing only the old kernel's dispatch order
(heads first) took 2304x128, 16 heads from 349 to 63 us"*), and it is pure re-indexing, so the output is
unchanged.

Apply [`patches/p021-heads-first.patch`](patches/p021-heads-first.patch) to upstream llama.cpp and
rebuild; the switch `GGML_VK_DISABLE_P021_MR=1` restores the upstream order, so one binary does both.

Decode tok/s at depth (`llama-bench -p 0 -n 64 -d DEPTH -r 1`, f16 KV, `-fa 0`):

| depth | OLMoE **+ fix** | OLMoE upstream | OLMoE macOS patched | OLMoE macOS upstream | LFM2.5-8B Linux | LFM2.5-8B macOS patched | LFM2.5-8B macOS upstream |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | **158.2** | 147.4 | 104.2 | 70.4 | | 88.2 | 66.1 |
| 2048 | **143.2** | 88.2 | 102.0 | 51.0 | 124.6 | 92.0 | 67.1 |
| 4096 | **124.1** | 57.0 | 92.6 | 39.0 | 118.4 | | |
| 8192 | **91.2** | 33.7 | | | 102.7 | 86.9 | 61.1 |
| 16384 | **54.2** | 17.8 | | | | 74.3 | 32.2 |
| 32768 | | | | | | | **0.54** |

- Upstream falls **8.3×** from 512 to 16k; with the fix it falls **2.9×** and holds a plateau through 8k.
  At 16k the same binary is **3.04×** faster (17.8 → 54.2). The upstream column reproduces an
  independent earlier run (145.7 / 88.5 / 57.4 / 33.5 / 18.4), so the toggle is a faithful A/B.
- **Correctness:** byte-identical greedy output (`--temp 0`, md5 of the generated text matches) and
  identical perplexity (9.1320 both). It is a visit order, not arithmetic.
- **Scope:** only the `-fa 0` path uses this kernel, and only where it is selected. OLMoE gains
  2.2–3.0× at 4k–16k (1.07× at 512, 1.62× at 2048). LFM2.5-8B-A1B is flat inside the noise (r=3, interleaved: up 124.5/125.1 vs new 122.6/126.1
  at 2048; up 31.3/31.9 vs new 31.2/31.8 for Ornith 9B at 8192) — Linux does not crash on those at the
  depths that fit, unlike macOS, which collapses to 32.2 at 16k and 0.54 at 32k on LFM2.5-8B.
- The full three-commit macOS fix — shared memory, 16-byte loads, 32–64 positions per workgroup, and
  `mul_mat_vec_nc_mr` on the value side — still goes further than this dispatch-order half.
- It also sets the fit wall: OLMoE needs 7.21 GiB at 16k (of 8.176) for **54.2 t/s**, so 16k loads and
  32k does not. This is why long context is tight here, and the 1.4 GB desktop tax is why.

**Escape hatch available today: FA.** Flash attention skips that kernel, and quantized V *requires*
FA, so `-fa 1 -ctk q8_0 -ctv q8_0` halves the cache *and* avoids the slow path: OLMoE
`tg64 @ d16384` = **60.2 t/s** (q8; 63.2 for f16 FA), both cooled. A cool-GPU pick read 92.3 for q8; see the 16k caveat below.

![The context speed crash: decode tok/s against depth](linux-context-crash.svg)

## Flash attention: does it work, and is it fast?

**FA works correctly on RADV** (this was the macOS/MoltenVK sore spot). `-fa 0` and `-fa 1` both run
and agree. At **depth 0** its effect is model-dependent — roughly neutral on the small MoE models, a
clear win on the dense 9B:

| Model, pp4096 / tg128 at depth 0 | fa | KV | pp4096 | tg128 |
|---|---|---:|---:|---:|
| OLMoE-1B-7B (A1.7B) | 0 | f16 | 1175.50 | 176.14 |
| OLMoE-1B-7B | 1 | f16 | 963.19 | 175.63 |
| OLMoE-1B-7B | 1 | q8_0 | 879.11 | 151.76 |
| LFM2.5-8B-A1B | 0 | f16 | 648.17 | 90.19 |
| LFM2.5-8B-A1B | 1 | f16 | 632.46 | 89.85 |
| LFM2.5-8B-A1B | 1 | q8_0 | 611.94 | 88.87 |
| Ornith 1.0 9B (dense) | 0 | f16 | 226.05 | 28.79 |
| Ornith 1.0 9B (dense) | 1 | f16 | **268.92** | **32.10** |

`tg128` here is **depth 0**: llama-bench resets the cache between the pp and tg phases, so these read
FA's kernel cost, not its behaviour at depth (that is the section above).

- `-ctk q8_0 -ctv q8_0` with `-fa 0` fails (**`failed to create context`**) for every model. Quantized
  V **requires FA on**. (Same constraint macOS's Prism build had — a general llama.cpp rule, not a
  MoltenVK quirk.)
- Summary: FA is not broken on Linux. Its real value is avoiding the context speed crash and
  enabling quantized KV.

### FA at depth on Linux: it *wins* — the opposite of macOS

OLMoE decode at depth, `-p 0 -n 64 -d DEPTH -r 1`, one binary (p021 fix on), f16 cache unless noted:

| depth | `-fa 0` f16 | `-fa 1` f16 | `-fa 1` q8 KV |
|---:|---:|---:|---:|
| 512 | **165.6** | 159.6 | 151.6 |
| 2048 | 140.6 | 147.9 | **149.7** |
| 4096 | 119.7 | 135.8 | **140.6** |
| 8192 | 93.2 | 104.2 | **118.7** |
| 16384 | 58.9 | **63.2** | 60.2 |

- The crossover is between 512 and 2048 (FA is already ahead at 2048: 147.9 vs 140.6). At 512 the non-FA path is marginally ahead; above the crossover FA wins and the gap
  widens with depth, because the non-FA score product keeps re-walking the whole cache.
- `-ctk q8_0 -ctv q8_0` adds a second win at depth — it halves the K/V bytes read — peaking at 8192
  (**+27%** over `-fa 0`). It converges back to f16-FA at 16k, where OLMoE is at the VRAM wall.
- **Caveat on the 16k row:** it is bimodal and thermally limited. Two identical repeats of
  `-fa 1` q8 at 16k gave **92.3** and **59.9** (f16: 74.6 and 62.1) — a fast pick on a cool GPU, then
  the soaked value. The row above is the cooldown-waited value. llama-bench's `± 0.00` is *within* one
  process, so it hides this completely; the GPU sits at 95–98 °C at 16k and sclk sags. Treat the 16k
  column as ±50%. Independently, the f16 cache at 16k is 16 layers × 16 KV heads × 128 dim × 2 (K,V) × 2 B = 128 KiB/token = **2048 MiB at 16k** (q8 is ~1088 MiB). Model (4014 MiB) plus f16 KV is 6062 MiB, which fits the 7126 MiB usable even with the initial ~1050 MiB desktop and is consistent with the measured 7.21 GiB peak at 16k. So the 16k bimodality is thermal, not a fit failure.
- **This is the reverse of macOS**, where the patched *non-FA* path (91 tok/s at 16k on LFM2.5-8B) beat
  FA (~65) and FA was called "unusable". On RADV, FA is both correct and the faster depth path.
- Cost: FA is 18–25% slower on **prefill at depth 0** (OLMoE pp4096 1175 → 963 f16, 879 q8). So for a
  long *first* prompt the non-FA path is the TTFT choice; for cached follow-ups FA is the decode choice.

## MoE expert placement and the expert cache (Qwen3.6-35B-A3B)

12.30 GiB for the plain `UD-IQ3_XXS` (the macOS file), `qwen35moe`. macOS best was `--n-cpu-moe 20` = 3.38 tok/s.

| Config | pp512 | tg | note |
|---|---:|---:|---|
| `--n-cpu-moe 20` | 59.77 | **9.50** (n=128) | **2.8× macOS** |
| `--n-cpu-moe 40` (all experts → CPU) | 93.85 | 8.35 (n=32) | |
| experts → iGPU (`-ot ..._exps=Vulkan1`, `-ts 999/1`) | 9.43 | 2.71 (n=32) | macOS: 0.08 |

- **CPU is the better expert target** (~3× decode, ~10× prefill vs the iGPU).
- The iGPU is nonetheless *viable* on Linux (~34× better than macOS) purely because macOS capped
  it at 1527 MiB while Linux gives it ~8 GB (shared system RAM).
- Quirks: `-ts` takes **slash** separators (`999/1`); a comma is parsed by llama-bench as a *sweep*.
  `--cpu-moe` exists in llama-cli/llama-completion but **not** llama-bench (use `--n-cpu-moe <n_layer>`).
- **Expert cache is net-negative here too.** `--moe-cache-mib` is present (upstream #29887) but is a
  llama-cli/llama-completion flag only. `--cpu-moe` 14.84 tok/s → `--cpu-moe --moe-cache-mib 3072`
  **10.06** (−32% decode, −61% prefill). macOS saw −44% on the same model. Skip it on this hardware.

## Dense device placement, Gemma 4 and Bonsai

Ornith 9B, same protocol:

| Placement | pp512 | tg128 |
|---|---:|---:|
| dGPU 5600M | 386.13 | 37.00 |
| CPU i9-9880H `-t 8` | 56.48 | 4.28 |
| CPU `-t 16` (SMT) | 50.76 | 2.60 |
| iGPU UHD 630 | 25.59 | 1.4–2.1 |

dGPU ≫ CPU > iGPU; **SMT hurts** (`-t 16` < `-t 8`). The iGPU is unoptimized by design:
`get_device_architecture()` (`ggml-vulkan.cpp:57-92`) recognizes only Xe1/Xe2, so Gen9.5 falls through
to `OTHER` — the banner confirms `uma: 1 | int dot: 0 | matrix cores: none` (no DP4A, no coopmat).

![Device placement: dense dGPU vs CPU vs iGPU, and MoE expert placement](linux-device-placement.svg)

| Model | Linux pp512 | Linux tg128 | macOS pp512 | macOS tg128 |
|---|---:|---:|---:|---:|
| Gemma 4 12B IT QAT (UD-Q4_K_XL) | **313.26** | **25.74** | 10.64 | 17.76 |
| Bonsai 8B Q1_0 | **333.94** | **43.03** | 16.33 | 39.09 |
| Ternary Bonsai 27B Q2_0 (**g64** pack) | **118.3** | **18.32** | 4.00 | 10.58 |

- The Prism-era trick `--no-host -ot token_embd.weight=Vulkan0` is **not** a win here: with the
  (required) `--no-host 1` form, Gemma prefill *halved* (313 → 135). The placement fix already puts
  the embedding on the GPU. Also note `--no-host` needs an explicit value.
- **The 27B loads now, and it was never a missing kernel — it was the wrong pack.** Prism ships two
  ternary packs for the 27B: `Q2_0` averages **17 bytes** per 64 weights (one f16 scale per 128, i.e.
  a g128 group) and only the PrismML fork's `PQ2_0` kernels read it; `Q2_g64` is **18 bytes**
  (scale per 64), which is exactly upstream's `block_q2_0` (`QK2_0 = 64`, `ggml-common.h:187`). We
  fetch `Ternary-Bonsai-27B-Q2_g64.gguf`; see `../DOWNLOADS.md`. This is why the earlier run
  "wouldn't load" — the bytes were correct, the block layout was not.
- **Result: 118.3 / 18.32 against macOS's 4.00 / 10.58 — ~30× prefill and 1.7× decode.** Its prefill ratio
  is tied with Gemma 4 for the largest here (29.6× vs 29.4×).
- **`-ub` decides the fit.** The model is 7.06 GiB dense into ~7.7 GiB usable (8176 MiB minus the ~450 MiB desktop when these rows were taken; the card idles near 91 MiB now), so it fills the card
  and leaves ~477 MiB of scratch in GTT regardless of flags. At `-ub 512` it is bimodal
  (10.6 / 17.8 tok/s measured on identical runs); at `-ub 128`–`256` it is consistently **~18.3**.
  Use `-ub ≤ 256` for this model.
- **Do not spill deliberately.** `-ngl 62` (two layers on the CPU, to free VRAM for the scratch) is
  far worse: 89.9 / **5.30**. All-on-GPU-even-with-spill is the right side of that tradeoff.
- **FA is neutral here** (18.34 vs 18.28), unlike the longer-context models — the cache is only
  64 KiB/token because just 16 of 64 layers are full attention (`full_attention_interval = 4`, GQA
  4 KV heads × 256 × 2 × 2 B).
- **Coherence checked** before trusting any of it: a single-shot `llama-cli --temp 0 -n 40` run
  answered the prompt in plain English and matched the bench at `Generation: 19.5 t/s`. Q2_0's RADV
  decode uses no integer-dot kernel (the same caveat as macOS's Q2_0 tile), so a coherent result is
  the check that matters.

## MTP / speculative decode: +28% when the model is VRAM-resident

`llama-cli -st --spec-type draft-mtp` uses the NextN head embedded in the GGUF. Model:
`Qwen3.5-4B-MTP-Q4_K_M` (2.64 GB, dense, fully VRAM-resident), `-fa 1 -t 2 -b 512 -ub 512 --temp 0
-n 128 -c 2048` (`mtp_test.sh`):

| config | prefill tok/s | decode tok/s | vs baseline |
|---|---:|---:|---:|
| baseline | 190.8 | 61.0 | — |
| `--spec-draft-n-max 1` | 155.7 | 75.1 | +23% |
| `--spec-draft-n-max 2` | 149.9 | **77.9** | **+28%** |
| `--spec-draft-n-max 3` | 146.9 | 72.7 | +19% |

- **MTP pays when nothing has to cross PCIe.** This is the opposite of macOS's loss on
  the 35B: 0.51 tok/s against a ~4.5 tok/s baseline (~9× slower; RESULTS.md ~763), and it matches UnbiasedStrata's "the draft head is worth a third of the decode speed".
- `n-max 2` is the sweet spot; 3 drafts lose to acceptance falloff plus the extra draft pass.
- The draft pass costs ~21% of **prefill** (prefill is batched; decode is not), so this is a
  decode-latency win, not a TTFT one.
- Speculative decoding **changes the output stream** versus plain greedy — not a bit-exact substitute.
- The 35B is the case that actually matters (Strata's model), and there MTP **loses here too**: the
  plain `UD-IQ3_XXS` carries no head, but the `-MTP-` twin does (`blk.40.nextn.*`), and with
  `--n-cpu-moe 20` decode falls **8.0 → 6.0 / 5.9 / 5.3** tok/s at n-max 1/2/3 (**−25% to −34%**).
  Same sign as macOS's loss (0.51 vs ~4.5 tok/s), a far smaller one here (−25% to −34%): every draft pass re-pays the host-RAM expert
  fetch. `mtp_35b.sh`; full table in `../RESULTS.md`.

---

## Qwen3.6-35B-A3B: what actually moves the needle (and what doesn't)

The 35B is the model Strata serves and the hard case here. Its weights decompose as **11.105 GiB of
expert tensors** at **277 MiB per expert layer** (40 MoE layers + the MTP head) plus **1.998 GiB of
everything else** — 13.10 GiB total for the `-MTP-` twin the Linux scripts load (llama-bench reports 13.09 GiB). With ~6.7 GiB usable VRAM at the time of these rows (8176 MiB minus the initial ~1400 MiB desktop; ~7.7 GiB with the current ~91 MiB idle) only about half the expert layers can
be resident; the rest are re-read from host RAM for every token. (`tools/expert_size.py` derives this
from the GGUF tensor offsets, so it is exact, not an estimate.)

### First fix: `-fa 1 -ctk q8_0 -ctv q8_0` is +18% decode

The protocol rows above use `-fa 0` with f16 KV for comparability with macOS. For speed, on the same
`--n-cpu-moe 20` placement:

| config | pp512 | tg64 |
|---|---:|---:|
| `-fa 0` f16 (the protocol row) | 59.77 | 9.50 |
| `-fa 1 -ctk q8_0 -ctv q8_0` | 52.4 | **11.18** |

FA plus a quantized cache also shrinks the KV, which is the same budget the expert layers come out of.

### Threads: never SMT, and 2 is fine

`-t` matters less than expected because the offloaded expert matmuls are bandwidth-bound, not
compute-bound — macOS measured the same thing (<5%). The one large effect is SMT:

| `-t` | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| tg64 | **11.18** | 9.16 | 10.60 | 8.76 | 9.85 | **4.01** |

`-t 16` (8 physical cores + SMT) **halves** decode — same failure mode as the dense 9B and as macOS.
The t=2..12 spread is inside this machine's run-to-run noise (see below); treat any of 2–8 as
equivalent except that 16 is not.

### Measurement quality on this laptop is poor, and that is itself the finding

Single runs of the *same* 35B config varied over **pp512 36–128 tok/s and tg64 6.2–11.2 tok/s**
(1.7×), and OLMoE at 16k varied 59.9–92.3 (1.5×). Sources: the GPU sits at 95–98 °C and sclk sags;
`llama-bench`'s `± 0.00` is *within* one process so it hides this completely. Consequences:

- Every 35B placement result below `--n-cpu-moe 24` is confounded — the numbers overlap the noise.
- Only the large effects are safe to quote: the 20× placement fix, the 3× p021 fix, FA at depth, MTP
  (±28% / −30%), and SMT (−2×).
- **Re-run anything ≥10% with interleaved repetitions** (`threads_35b.sh` interleaves and waits for
  cooldown to ≤ `COOL_C`, 65 °C); do not trust single runs from this box.

Empirically `--n-cpu-moe 20` sits right at the wall: the experts want 20 × 277 MiB = 5.4 GiB, which
does not cleanly fit alongside 2 GiB of non-expert tensors, the KV and the compute buffers. Hence the
spread. **Moving the desktop off the dGPU is the real lever.** The desktop held ~1050 MiB in the initial runs; after switching GPU modes idle VRAM reads 347–485 MiB, i.e. ~600–700 MiB back, or ~2–2½ more resident expert layers. Not every `--n-cpu-moe` row above records which mode it ran in, so treat them as pre-switch until re-run. Re-tune `--n-cpu-moe` downward after any such change, and check
`mem_info_vram_used` before trusting a run:

```bash
source ./gpu_sysfs.sh && find_amd_gpu && echo "$(( $(cat "$GPU_DEV/mem_info_vram_used")/1024/1024 )) MiB used"   # ~350–485 after the GPU-mode switch, ~1050–1400 in the default mode
./moe_cliff_35b.sh     # sweeps --n-cpu-moe with -fa 1 -t 2 and samples VRAM/GTT during each run
./threads_35b.sh       # interleaved -t 2/4/8 with cooldown, for anything within 10%
./bonsai27.sh          # Ternary Bonsai 27B (g64 pack) protocol + tuned rows
./bonsai27_fit.sh      # the -ub/-ngl fit sweep that found the GTT-spill cliff at -ub 512
./ctx_curve_linux.sh   # prefill + decode + peak VRAM against depth (f16 and q8 KV); wrote data/ctx_curve_linux.csv
./ctx_sweep_linux.sh   # the 16k/32k/64k fit sweep; wrote data/ctx_sweep_linux.csv
./post_switch_queue.sh # A-H re-measurement queue for the post-switch, post-fan state (see its header)
```

## Things that can differ and why they matter

- Linux llama.cpp is upstream, without the MoltenVK patches used on macOS (emulated int-dot default, MoE tile selection, Q2_0 tile, rows per workgroup). RADV may report hardware int dot, which would enable the MMVQ path by itself. If a model's perplexity mismatches, stop and report before trusting speed.
- The Ornith (Qwen3.5 hybrid) model needs gated-delta-net support in the Vulkan backend; if its output is garbled, that is a backend issue, not a measurement.
- `power_cap_sweep.sh` only writes `power1_cap`. Overclocking, voltage tables (`pp_od_clk_voltage`) and forced DPM levels are deliberately not scripted; read them from the setup printout and decide for yourself.
- If `power1_cap` is absent, the kernel exposes no GPU power cap through hwmon for this chip. That is a valid answer for the "can Linux cap it" question.
- The dGPU on a T2 MacBook Pro can be muxed with the Intel iGPU. The scripts pick the AMD device by name from `vulkaninfo`; confirm `env_*.txt` shows `GGML_VK_VISIBLE_DEVICES` and the AMD device name.

## Reviewer notes (an independent read of these scripts, untested on hardware)

- **Memory clock and watts are not like-for-like.** macOS `Memory Clock(MHz)` is the HBM2 data rate (1380-1512 under load); Linux `freq2_input` most likely reports the memory clock itself, about half that. macOS board watts come from the driver's `PerformanceStatistics`; Linux `power1_average` is the SMU's socket power. Compare trends, not absolute watts.
- **[CORRECTED — this prediction was wrong.]** The 24B prefill *did not* regress on Linux. It measured **411 tok/s** (macOS 165), because RADV reports hardware int-dot (`int dot: 1`) and takes the MMVQ path without needing the MoltenVK patches. Judge LFM2.5-24B prefill against **411**, not 60 or 165. (Its perplexity is the one number still over the gate — 1.57%.)
- **Pin the commit.** `LLAMA_REF=<sha> ./setup_fedora.sh` checks out a fixed llama.cpp; record the one you used.
- **Fans.** On T2 Macs the fans are driven through `APP0001:00/fan*_output`, not amdgpu (`fan1_input` under amdgpu reads 0). **`t2fanrd` does not see this GPU:** it reads the GPU temperature from `card0`, which here is a USB display device (the Radeon is `card2`), so the fans follow only the CPU and the GPU soaked at 95–98 °C. `fan/install.sh` (run with sudo) replaces it with `t2fan-gpu`, which drives both fans from max(CPU package, GPU edge, GPU junction − 10) on a 55–85 °C linear curve, rises at once and falls gradually. Set `MODE=full` in `/etc/t2fan-gpu.conf` for benchmarks; `install.sh --uninstall` restores t2fanrd. Installed 2026-10-16 15:19, so runs before that were made with CPU-only fan control.
- **power1_cap behaviour.** Expect lowering the cap to work and raising it above the default to be refused unless `amdgpu.ppfeaturemask` enables overdrive. It does not survive a reboot.
- **[VERIFIED, and bigger than expected.]** In the default GPU mode the compositor took **~1.4 GB of the 8 GB** on the dGPU-driven panel (all Intel connectors disconnected); switching GPU modes cut that to ~350–485 MiB, and a later reading with the panel lit and idle shows **91 MiB**. This is *the* long-context constraint and the `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` fix makes an overflow a hard failure rather than a silent spill. See "The desktop's VRAM tax" above. There is still no usable mux switch to move scan-out to the iGPU.
- **Unverified build details:** whether current `llama-perplexity` still accepts `-fa 0` (**verified: it does**); whether llama.cpp now wants `openssl-devel` rather than `libcurl-devel`. If the build complains, install what it names.
