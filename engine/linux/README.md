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
| LFM2.5-24B-A2B IQ2_XXS | **609** *(first pass 411)* | 165 | **100.6** *(first pass 38.5)* | ~37 |
| Ornith 1.0 9B Q4_K_M | **370–386** | 55 | **34.5–37.0** | ~30 |

Linux is **3.7–7× on prefill and 1.2–2.7× on decode** at these flags. The 24B was the low end in the first pass (411 / 38.5, 2.5× / 1.04×), but cooled with the fans fixed it reads **609 / 100.6** (3.7× / 2.7×); the first pass probably spilled while the desktop held ~1.4 GB of VRAM. None of the new kernels below touch IQ2_XXS, so that change is not from them. The plot uses the top of the Ornith ranges (386 pp512, 37.0 tg128).

Correctness gate (`ppl_check.sh`: wikitext-2, ctx 512, `-fa 0`, within 1.5% of macOS): OLMoE 9.1320
(macOS 9.1635, 0.34%), Ornith 7.5857 (7.5853, 0.01%), LFM8B 25.6186 (25.5055, 0.44%).

**The one open row is now closed, and the answer was the integer-dot path.** LFM2.5-24B IQ2_XXS read
14.4496 against macOS 14.2268 (+1.57%, over the 1.5% gate). With
`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` it reads **14.2121 — 0.10% from macOS, inside the gate**;
`GGML_VK_DISABLE_MMVQ=1` is bit-identical to the default (14.4496), so MMVQ is not involved. Both
figures are deterministic across repeats, so this is a real numerical difference, and RADV is the only
one of the two stacks taking a hardware integer-dot path here. Practical reading: the fast 609 tok/s
24B prefill is bought with about 1.6% of perplexity on this one IQ2_XXS model. No other model's gate
moves.

**Perplexity here is only comparable at the same `--chunks`, and that is what hid the answer above.**
Nothing about the model changes — only how much text gets averaged:

| `--chunks` | OLMoE PPL | vs 3 chunks | LFM2.5-24B, int-dot on → off |
|---:|---:|---:|---|
| 3 | 9.1320 | — | 14.4496 → **14.2121** (1.6% apart) |
| 8 | 9.4726 | +3.7% | |
| 20 | 11.3518 | +24.3% | 17.6500 → 17.5927 (0.3% apart) |

The macOS references are 3- and 6-chunk numbers, so a 20-chunk run cannot pass or fail the gate — it
answers a different question, and at 20 chunks the int-dot difference is diluted almost to nothing. Read
the 24B row at 3 chunks, where the whole 1.57% is accounted for.

`-r 3` back-to-back is thermally unstable on this laptop (GPU 87–98 °C, sclk sags 1126 → ~920), so r=3
means sit well below the r=1 table (e.g. OLMoE 1341 ± 231 / 134.8 ± 16.2). Cool between reps.

**This contradicts the reviewer note below:** Linux gets the 24B to **609 tok/s** where macOS got 165,
because RADV reports hardware int-dot (`int dot: 1`) and so takes the integer-dot kernels — MMQ for
batched prefill, MMVQ for single-token decode — with no MoltenVK patches. Judge the 24B against 609,
not 60. The same hardware path is what shifts its perplexity by 1.6% (above); disabling MMVQ alone
changes neither the speed nor the perplexity, so the difference lives in the batched matmul path.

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
- **Expert cache is net-negative here too, and at 3072 MiB it kills the device.** `--moe-cache-mib` is
  present (upstream #29887) but is a llama-cli/llama-completion flag only. `--cpu-moe` 14.84 tok/s →
  `--cpu-moe --moe-cache-mib 3072` **10.06** (−32% decode, −61% prefill). macOS saw −44% on the same
  model. Re-measured 2026-10-17 at `-t 8` (`moe_cache_35b.sh`, `data/moe_cache_35b.csv`): `--cpu-moe`
  **10.1** → `+3072 MiB` **8.3** tok/s (−18% decode, −22% prefill on one rep), and then the next run
  died `vk::Queue::submit: ErrorDeviceLost` while the kernel logged `amdgpu … Not enough memory for
  command submission!` + `amdgpu_vm_validate() failed` — a 3 GiB arena exhausts amdgpu's VM on a
  16 GB box. So the flag is not merely unprofitable at that size; retest at 512–1024 MiB if it is ever
  revisited.
- **But the expert path is not closed, and "skip it" was too strong.** All of the losses above are with
  *default experts*, i.e. an mmap'd pageable source, which forces ggml-vulkan's `sync_staging`
  fallback: a memcpy into a shared staging buffer plus a `ggml_vk_synchronize` **per upload call**, so
  the CPU waits on the GPU every miss. `MOE_CACHE_REVIEW.md` (in flight) measures the other side of
  that: with `--load-mode none` (host experts in a pinned `Vulkan_Host` buffer) uploads become true
  async copies on the transfer queue, and the cache then **roughly doubles decode** over the best
  static `--n-cpu-moe` (12.7 → 26–28 tok/s on the 35B). Pinned host experts are additionally capped by
  the GTT limit (7.75 GiB), which is what the device-lost above is: `--cpu-moe` wants 11.5 GiB.
  Treat this row as **open** until that review's upstream-binary check lands — and note its table was
  taken at `-t 2`, which the thread curve below says is 64% off the CPU-side optimum, so the
  cache-vs-no-cache comparison has not yet been made at the thread count that flatters the path the
  cache replaces.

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
| Gemma 4 12B IT QAT (UD-Q4_K_XL) | **313.26** | **34.75** *(25.74 before the Q4_0 kernel)* | 10.64 | 17.76 |
| Bonsai 8B Q1_0 | **333.94** | **106.4** *(43.03 before the Q1_0 kernel)* | 16.33 | 39.09 |
| Ternary Bonsai 27B Q2_0 (**g64** pack) | **123.7** | **28.6** *(~21 before the Q2_0 kernel)* | 4.00 | 10.58 |

All three beat macOS on decode as well as prefill. The decode values are the post-kernel ones (see
"RDNA1 decode kernels" below); the bracketed ones are the same models before those kernels.

- The Prism-era trick `--no-host -ot token_embd.weight=Vulkan0` is **not** a win here: with the
  (required) `--no-host 1` form, Gemma prefill *halved* (313 → 135). The placement fix already puts
  the embedding on the GPU. Also note `--no-host` needs an explicit value.
- **The 27B loads now, and it was never a missing kernel — it was the wrong pack.** Prism ships two
  ternary packs for the 27B: `Q2_0` averages **17 bytes** per 64 weights (one f16 scale per 128, i.e.
  a g128 group) and only the PrismML fork's `PQ2_0` kernels read it; `Q2_g64` is **18 bytes**
  (scale per 64), which is exactly upstream's `block_q2_0` (`QK2_0 = 64`, `ggml-common.h:187`). We
  fetch `Ternary-Bonsai-27B-Q2_g64.gguf`; see `../DOWNLOADS.md`. This is why the earlier run
  "wouldn't load" — the bytes were correct, the block layout was not.
- **Result: 123.7 / 28.6 against macOS's 4.00 / 10.58 — 30.9× prefill and 2.70× decode.** That is the
  largest prefill ratio here (Gemma 4 is 29.4×, Bonsai 8B 20.4×), and its decode ratio is the largest of
  any model in the table.
- **The `-ub` "fit cliff" was thermal, not a fit cliff.** The model is 7.06 GiB dense into ~7.7 GiB
  usable, so it fills the card and leaves ~450–477 MiB of scratch in GTT whatever the flags — that
  part still holds. But pre-fan, `-ub 512` read 10.6 / 17.8 on identical runs while `-ub 128`–`256`
  was a consistent ~18.3, which was read as a fit cliff. With the fans fixed, `-ub 512` reads
  **123.29 / 28.85** and **124.06 / 28.41** (VRAM 7702, GTT 452) and `-ub 256` reads **126.68 / 28.55**
  and **125.61 / 28.26** (VRAM 7432, GTT 429) — same flags, peak edge 83–84 °C. Decode
  **18.3 → 28.6**; the old 10.6–17.8 spread was the card sitting at 95–98 °C. **The
  "use `-ub ≤ 256`" guidance no longer applies**, and the two `-ub` values are now equal inside the noise.
  **Correction: those 28.x runs were on build `66ee501`, which already carried the new Q2_0 decode
  kernel** (see "RDNA1 decode kernels" below). The 18.3 → 28.6 is two effects, not the fans alone. On one
  binary, cooled, `-ub 256`: kernel off **21.1 / 20.9**, kernel on **28.8 / 28.7**. So the fans bought
  about 18.3 → 21 (+15%) and the kernel 21 → 28.8 (+37%).
- **Do not spill deliberately.** `-ngl 62` (two layers on the CPU, to free VRAM for the scratch) is
  far worse: 89.9 / **5.30**. All-on-GPU-even-with-spill is the right side of that tradeoff.
- **FA is neutral here** (18.34 vs 18.28), unlike the longer-context models — the cache is only
  64 KiB/token because just 16 of 64 layers are full attention (`full_attention_interval = 4`, GQA
  4 KV heads × 256 × 2 × 2 B).
- **Coherence checked** before trusting any of it: a single-shot `llama-cli --temp 0 -n 40` run
  answered the prompt in plain English and matched the bench at `Generation: 19.5 t/s`. Q2_0's RADV
  decode was assumed to use no integer-dot kernel (the same caveat as macOS's Q2_0 tile); that
  assumption turned out to be wrong (see "RDNA1 decode kernels" below), so a coherent result is the
  check that matters.

## RDNA1 decode kernels (2026-10-16)

Four kernel changes on branch `vk-rdna1-kernels` in `~/llama.cpp`, exported as
[`patches/rdna1-decode-kernels.patch`](patches/rdna1-decode-kernels.patch) (applies after
`p021-heads-first.patch`; test shapes in `patches/rdna1-test-backend-ops-perf-shapes.patch`). Each is on
by default and has its own off switch. Full numbers, every repetition and the rejected variants:
[`KERNEL_NOTES.md`](KERNEL_NOTES.md).

The probe ceiling on this card is **390–392 GB/s**. Before these changes, in-graph mat-vec bandwidth was
Q1_0 **57**, IQ2_XXS 89, Q2_0 202, Q4_0 ~240, Q4_K 258–276, Q6_K ~286 GB/s, so the 1- and 2-bit formats
were the furthest from it.

| Change | Off switch | Model, decode tok/s | Before | After | Correctness |
|---|---|---|---:|---:|---|
| Q1_0 integer-dot mat-vec (upstream had none) | `GGML_VK_DISABLE_Q1_0_MMVQ` | Bonsai 8B Q1_0 | 44.8 | **106.4** (2.37×) | test-backend-ops 140/140; PPL 12.4121 → 12.3968 (−0.12%) |
| Q2_0 lane-per-block integer-dot mat-vec | `GGML_VK_DISABLE_Q2_0_MMVQ_T` | Ternary Bonsai 27B | 21.0 | **28.8** (+37%) | 140/140; PPL 10.1590 → 10.1552 (−0.04%) |
| Q4_0 lane-per-block integer-dot mat-vec | `GGML_VK_DISABLE_Q4_0_MMVQ_T` | Gemma 4 12B QAT | 25.7 | **34.75** (+35%) | 176/176; **perplexity gate not met**, see below |
| FA split_k ×4 for a quantized KV cache | `GGML_VK_DISABLE_FA_QSPLIT` | OLMoE, q8 KV, d16384 | 86.5 | 95.6 (+4–13%) | FLASH_ATTN_EXT 5332/5332; PPL +0.047% |

Bonsai 8B and 27B rows are my own re-check on one binary, cooled to 65 °C, order off/on/on/off, `-r 2`,
perplexity at `-c 512 -ub 1 --chunks 4` (`-ub 1` so the decode kernels run). Gemma and the FA row are
the agent's (`-r 3`, interleaved). `MUL_MAT,MUL_MAT_ID` passes 3214/3214 overall. None of the four
touches IQ2_XXS or the standard activation quantizer.

- **Gemma's gate.** Gemma 4 IT sits at PPL ~285 on wikitext and moves a lot between code paths: float
  path 284.83, upstream integer-dot 287.14 (+0.81%), new kernel 280.90 (−1.38%). Against the
  float-path logits the new kernel is *closer* than upstream (mean KL 0.101 vs 0.156, same top token
  90.9% vs 89.5%), but the 0.1% gate as written is not met by either integer-dot path.
- **The FA change is an op win, not an end-to-end one.** Isolated, the OLMoE-shaped q8 case at kv 16384
  drops 382 → 278 µs (−27%). End to end, cooled with the new fans, 16k decode is already 84–94 tok/s
  rather than the old 60, and the change adds only 4–13% there and nothing at 8k. FA still reads the
  q8 cache at ~177 GB/s at 16k (6.5 ms of ~13.6 ms per token against a 2.97 ms floor at 390 GB/s), so
  that kernel is the remaining 16k lever.
- **Not started:** IQ2_XXS / IQ3_XXS mat-vec (89 GB/s, ~55% of GPU time on the 24B), a Q4_K rewrite
  (≤20% headroom), the non-FA `p021_mr` port.
- **Correction to earlier text:** Q2_0 is *not* without an integer-dot kernel on RADV; upstream already
  uses one for k ≥ 2048 on AMD, at ~200 GB/s. The new one reaches 333–373 GB/s.

## Bonsai 1.7B / 4B and GPT-OSS 20B against macOS (2026-10-16)

Same flags as the macOS rows they are compared with, build `90dde58` (RDNA1 kernels on, so the
ternary models use the new Q2_0 decode kernel), fans fixed, cooled to 65 °C, `post_switch_queue.sh F G`.
The Bonsai files are the **g64** packs (`*-Q2_0_g64.gguf`); macOS ran Prism's g128 `Q2_0` pack, the
only one its build reads. Raw rows: `data/post_switch_results.csv`.

| Model, flags | Linux pp / tg | macOS pp / tg | Ratio |
|---|---:|---:|---:|
| Ternary Bonsai 1.7B, sweep flags (`-p 128 -n 32 -d 4096 -t 8 -b/-ub 128`) | **987 / 115.5** | 33.8 / 47.1 | 29× / 2.5× |
| Ternary Bonsai 4B, sweep flags | **455 / 73.8** | 24.6 / 32.7 | 18.5× / 2.3× |
| GPT-OSS 20B Q4_K_M, sweep flags, `--n-cpu-moe 12` | **94.1 / 17.0** | 19.5 / 13.7 | 4.8× / 1.25× |
| GPT-OSS 20B, batching flags (`-p 512 -n 16 -t 8 -b/-ub 512`), f16 KV | **247 / 17.1** | 35.0 / 13.8 | 7.1× / 1.24× |
| GPT-OSS 20B, batching flags, `-fa 1` q8_0 KV | **200 / 19.1** | 19.3 / 5.2 | 10× / 3.7× |

At this kit's own protocol (`-fa 0 -p 512 -n 128 -b/-ub 512 -t 2`): Bonsai 1.7B **1891 / 207.8**,
Bonsai 4B **753 / 121.1** (no macOS row at these flags).

- **The 4B `-ub` cliff is a MoltenVK thing.** macOS read pp512 210 at `-ub 32` and 25 at `-ub 512`
  (an 8× cliff from the medium/large matmul tiles), which is why the app passes `-ub 32`. On RADV it
  is the other way round: `-ub 32` **276**, `-ub 128` **626**, `-ub 512` **734**. On Linux, drop the
  `-ub 32` workaround; it costs 2.7× prefill.
- **FA at depth flips again on the 1.7B.** Linux, `-n 16 -b/-ub 128 -t 8`: FA off / on =
  109.9 / **127.6** at 4k, 91.3 / **110.3** at 8k, 57.2 / **83.1** at 16k. macOS was FA off 50.3 /
  49.3 / 45.7, FA on 44.4 / 34.0 / 22.3. Linux FA at 16k is 1.8× macOS's best path and 3.7× its FA.
- **GPT-OSS fits more experts now.** With the desktop at 91 MiB, `--n-cpu-moe` 12 → 9 keeps improving
  decode at `-t 2`: 14.1 / 14.6 / 15.9 / **16.6** tok/s (VRAM peak 6397 → 7613 MiB). macOS could not go
  below 12 (8 stalled at 0.22). 8 should be tried next; 9 is ~560 MiB from the wall.
- **FA + q8 KV is a win on GPT-OSS here** (19.1 vs 17.1 decode), where macOS lost 62% with it.

## Long context and the KV-cache format (2026-10-16)

`post_switch_queue.sh C H`, fans fixed, build `90dde58`.

- **32k fits and is usable.** OLMoE (`-fa 1`, q8 KV): d16384 **92.8**, d32768 **60.0** tok/s,
  VRAM peak 6676 MiB. LFM2.5-8B: d16384 **118.8**, d32768 **104.8**, VRAM peak 6432 MiB. The hybrid
  model barely notices 32k; the MHA model loses a third.
- **q4_0 KV is +4–7% decode for +0.6% perplexity.** OLMoE decode, q8 / q4 / q8 interleaved:
  d4096 141.3 / **146.9** / 147.3, d8192 120.7 / **129.0** / 121.2, d16384 93.1 / **98.3** / 93.1.
  Perplexity at `-c 4096 --chunks 8`: f16 **9.4141**, q8_0 9.4288 (+0.16%), q4_0 9.4872 (+0.78%).
  q8_0 is the safe default; q4_0 buys capacity more than speed.
- **The 16k number is now 93, not 60.** The old cooled 60.2 was the broken fans; with them fixed
  (and the FA split change in this build) OLMoE q8 at 16k reads 93.1 twice.
- `GGML_VK_ENABLE_MEMORY_PRIORITY` and `GGML_VK_FORCE_MMVQ` do nothing measurable on Ornith 9B
  (tg128 38.2–38.6 vs 38.4–39.1, inside the noise).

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

### External draft model: same verdict, and now a measured reason

The other flavour of speculation is a separate, smaller draft model
(`-md`/`--spec-draft-model` with `--spec-type draft-simple`) rather than a self-speculative head.
This is the variant the repo ruled out from a CUDA benchmark (`../RESULTS.md` ~731: 139 → 65–85
tok/s on this exact model on dual 3090s), so it is worth a direct test now that RADV's memory path is
fixed.

**A draft must share the target's tokenizer, and that leaves exactly one candidate here.** Read
straight from the GGUF KV block:

| model | arch | vocab | `tokenizer.ggml.tokens` md5 |
|---|---|---:|---|
| `Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS` (target) | `qwen35moe` | 248320 | `de29070d1778` |
| **`Qwen3.5-4B-MTP-Q4_K_M`** | `qwen35` | 248320 | **`de29070d1778`** |
| `Ternary-Bonsai-27B-Q2_g64` | `qwen35` | 248320 | `de29070d1778` |
| `Ternary-Bonsai-4B` / `-1.7B` | `qwen3` | 151669 | (different vocab) |

So the smaller siblings one would reach for — the Ternary Bonsai 1.7B and 4B — **cannot draft for
this target at all**; they are `qwen3` with a 151669-token vocab. `Qwen3.5-4B` is the only draft.

The draft is ~2.75 GiB, so it competes with the resident experts for the same 8 GB. Two ways to pay:
evict ~10 expert layers to host RAM (`-devd Vulkan0`), or park the draft on the Intel iGPU, which is
`uma: 1` and so costs no VRAM at all (`-devd Vulkan1`). `draft_35b.sh` (llama-cli, `--temp 0`, `-n 96`,
`-c 512`, `-fa 1` + q8 KV, `-t 2`):

| `--n-cpu-moe` | draft | `n-max` | decode tok/s | tokens per target pass | acceptance |
|---:|---|---:|---:|---:|---:|
| 30 | — | — | 6.33 *(4.8–8.4)* | 1.00 | — |
| 30 | dGPU | 1 | 3.3 | 1.77 | 76.6% |
| 30 | dGPU | 2 | **4.23** *(3.4–5.5)* | 2.45 | 72.7% |
| 30 | dGPU | 3 | 5.2 | 2.93 | 65.1% |
| 30 | dGPU | 4 | 4.9 | 3.16 | 55.1% |
| 20 | iGPU | 2 / 3 / 4 | 1.1 / 1.0 / 0.8 | — | same as dGPU |
| 20 | — | — | **10.13** *(9.9–10.3)* | 1.00 | — |

- **It loses in every interleaved pair**: −21%, −35%, −41% (`n-max 2`, 3 pairs, 96 tokens
  each, cooldown to 65 °C between runs). Best-against-best is worse still: **10.13** tok/s with no
  draft at `--n-cpu-moe 20` versus 4.23 with one, **−58%**.
- **The iGPU escape hatch is dead.** Parking the draft on the UHD 630 keeps the experts resident, but
  the draft itself runs so slowly that decode collapses to **0.8–1.1 tok/s** — the draft pass
  then dominates the step entirely (GTT rises to 1008 MiB: the draft, in system RAM).
- Acceptance is **identical** between the two draft devices at a given `n-max`
  (76.6 / 72.7 / 65.1 / 55.1%), which is what `--temp 0` should give: the only variable is where the
  draft runs, not what it proposes.

**Why it loses, measured.** Solving `time = passes × V + drafts × D` with a generous 25 ms per
4B draft token gives a verify-pass cost of **≈3.5× a plain single-token pass** (3.2–4.5×
across the sweep) — and *the same multiple whether the pass verifies 2 positions or 5*. The verify
pass does not amortize at all. That is the union-of-experts effect the repo predicted, and it is
starker than predicted: cost is flat in the number of positions, so break-even needs
`tokens-per-pass > ~3.5`, and the best any `n-max` reaches is 3.16 (at 55% acceptance). The likely
reason a batched pass costs ~3.5× rather than ~1× is that multi-token verification leaves the
single-token kernels — MMVQ on the GPU, the per-token expert gather on the CPU — and takes the
batched matmul path instead.
- **Side effect on the placement table below:** the `--n-cpu-moe 30` rows swing 1.75× (4.8–8.4)
  while `--n-cpu-moe 20` is steady (9.9–10.3) *in the same interleaved pass*. 30 × 277 MiB
  ≈ 8.3 GiB of experts in 16 GB of host RAM is the difference: the further the experts are pushed to
  the CPU, the less reproducible those rows are.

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

### Threads: 8 is the top of the curve, and the old table had it upside down

The table below was taken as one ascending pass — `-t 2` first, `-t 16` last, no cooldown — so every
run started hotter than the last, which on a GPU that sags hard at 95 °C means the ordering is not
evidence. Re-run interleaved with cooldown to ≤65 °C, 3 reps per setting (`threads_35b.sh`,
`--n-cpu-moe 20 -fa 1`, q8 KV; all 9 runs inside a 3 °C start band):

| `-t` | 2 | 4 | 8 | 7 | 14 |
|---|---:|---:|---:|---:|---:|
| tg64, interleaved ×3 | 11.43 | 14.51 | **18.70** | 18.02 | 18.89 |

The old ascending pass read 11.18 / 9.16 / 10.60 / 8.76 / 9.85 / **4.01** for 2 / 4 / 6 / 8 / 12 / 16:
it had the curve inverted, and it flattered `-t 16`, which ran last and hottest.

The curve is monotonic from 2 to 8 and its top is **8, not 2** — **+64%** over the protocol's `-t 2`,
and the fast runs sat at the *hottest* starts, so that is a floor rather than a thermal artefact.

Two probes above 8 buy nothing. `-t 7` (leave one physical core for the submission thread, the driver
and the desktop) and `-t 14` (leave two SMT threads) both land inside the ±6% within-setting spread,
and `-t 14`'s best single reading (20.15) is matched by `-t 8`'s (20.03). Leaving headroom free does
not pay here: **8 stands.**

The old reading — "`-t` matters less than expected because the offloaded expert matmuls are
bandwidth-bound, not compute-bound" — does not hold in this config. At `--n-cpu-moe 20` those matmuls
*are* the CPU backend's own work, so `-t` is on the critical path, and the machine's noise does not
excuse a 64% monotone gap.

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
spread. **Moving the desktop off the dGPU is the real lever.** The desktop held ~1050 MiB in the initial runs; after switching GPU modes idle VRAM reads **91 MiB** — steady over repeated samples with the panel lit, so those buffers are genuinely gone — i.e. ~960–1300 MiB back, or ~3½–4¾ more resident expert layers. Not every `--n-cpu-moe` row above records which mode it ran in, so treat them as pre-switch until re-run. Re-tune `--n-cpu-moe` downward after any such change, and check
`mem_info_vram_used` before trusting a run:

**Post-switch re-measurement.** With the desktop at 91 MiB, a single ascending `--n-cpu-moe` pass on
llama-bench puts the optimum at **18–20** (24 → 10.03, 22 → 10.55, 20 → **11.75**,
18 → 12.38, 16 → 7.24, 14 → 11.99 tok/s) — where the pre-switch sweep also landed. The
freed ~1 GB buys about one more resident layer, not four, because the compute buffers grow with the
batch. Those are single passes and neighbouring values disagree, so read them as a range.

The interleaved llama-cli A/B is steadier and says the same thing at the placement that matters:
`ncm 20` reads **9.9 / 10.2 / 10.3** while `ncm 30` swings **4.8 / 5.8 / 8.4** *in the same interleaved
pass*. 30 × 277 MiB ≈ 8.3 GiB of experts in 16 GB of host RAM is the difference — the further
the experts are pushed to the CPU, the less reproducible those rows are. Beware the instrument change:
the same `ncm 20` config reads ~10.1 through llama-cli and ~11.75 through llama-bench. Raw rows:
`data/post_switch_results.csv` (test A) and `data/draft_35b.csv` (the `ab-*` rows).

```bash
source ./gpu_sysfs.sh && find_amd_gpu && echo "$(( $(cat "$GPU_DEV/mem_info_vram_used")/1024/1024 )) MiB used"   # 91 now (post-switch, panel lit, idle); ~1050–1400 in the default mode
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
- **[CORRECTED — this prediction was wrong.]** The 24B prefill *did not* regress on Linux. It measured **609 tok/s** cooled (macOS 165, first pass 411), because RADV reports hardware int-dot (`int dot: 1`) and takes the MMVQ and MMQ paths without needing the MoltenVK patches. Judge LFM2.5-24B prefill against **609**, not 60 or 165. (Its perplexity was the one number over the gate — 1.57% as first measured; read at the reference 3 chunks with the integer-dot path off it is 14.2121, 0.10% from macOS and inside the gate.)
- **Pin the commit.** `LLAMA_REF=<sha> ./setup_fedora.sh` checks out a fixed llama.cpp; record the one you used.
- **Fans.** On T2 Macs the fans are driven through `APP0001:00/fan*_output`, not amdgpu (`fan1_input` under amdgpu reads 0). **`t2fanrd` does not see this GPU:** it reads the GPU temperature from `card0`, which here is a USB display device (the Radeon is `card2`), so the fans follow only the CPU and the GPU soaked at 95–98 °C. `fan/install.sh` (run with sudo) replaces it with `t2fan-gpu`, which drives both fans from max(CPU package, GPU edge, GPU junction − 10) on a 55–85 °C linear curve, rises at once and falls gradually. Set `MODE=full` in `/etc/t2fan-gpu.conf` for benchmarks; `install.sh --uninstall` restores t2fanrd. Installed 2026-10-16 15:19, so runs before that were made with CPU-only fan control.
- **power1_cap behaviour.** Expect lowering the cap to work and raising it above the default to be refused unless `amdgpu.ppfeaturemask` enables overdrive. It does not survive a reboot.
- **[VERIFIED, and bigger than expected.]** In the default GPU mode the compositor took **~1.4 GB of the 8 GB** on the dGPU-driven panel (all Intel connectors disconnected); switching GPU modes cut that to ~350–485 MiB, and with the panel lit and idle it now reads a steady **91 MiB** (20 s of samples), so the buffers are genuinely gone. This is *the* long-context constraint and the `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` fix makes an overflow a hard failure rather than a silent spill. See "The desktop's VRAM tax" above. There is still no usable mux switch to move scan-out to the iGPU.
- **Unverified build details:** whether current `llama-perplexity` still accepts `-fa 0` (**verified: it does**); whether llama.cpp now wants `openssl-devel` rather than `libcurl-devel`. If the build complains, install what it names.
