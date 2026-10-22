# T2 Fedora benchmark kit (Radeon Pro 5600M, native Vulkan / RADV)

How much does macOS (MoltenVK) hold the 5600M back? Same protocol as [`../RESULTS.md`](../RESULTS.md).
Measured on Fedora 44, kernel 7.2.8-310.t2.fc44, Mesa 26.2.3 RADV,
Vulkan 1.4.354, upstream llama.cpp `2a667032dc788c3a071d538e0b572e45a3f12731` (+ the patches below),
2026-10-16/17. Single runs on this laptop swing 1.5–1.7× ([measurement quality](#measurement-quality)),
so only effects above ~10% are quoted as real.

**The full record is [`ORDER_OF_EVENTS.md`](ORDER_OF_EVENTS.md)** — every event in order, the data behind it, the innovations ledger, the rejected ideas, the instrument hooks and the open items. Generated, with its human-report twin [`ORDER_OF_EVENTS.html`](ORDER_OF_EVENTS.html), by `order_of_events.py` and `order_of_events_md.py`.

## Headline results

1. **The 35B's slow decode (~11 tok/s) is a platform CPU clamp at 800 MHz (likely SMC PROCHOT), not context or cache size.** Unclamped, cached decode holds 23–27 tok/s from 64k to 192k. See [DECODE_CLIFF.md](DECODE_CLIFF.md).
2. **One env var is worth 21×.** Default Vulkan placement puts the model in GTT (system RAM over PCIe);
   `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` puts it in VRAM: OLMoE decode **8.03 → 171 tok/s**. → [Memory placement](#memory-placement)
3. **Linux beats macOS on every model: 3.7–31× prefill, 1.2–2.7× decode** at identical flags
   (e.g. Ternary Bonsai 27B 123.7 / 28.6 vs 4.00 / 10.58). → [Linux vs macOS](#linux-vs-macos-protocol-flags)
4. **The context speed crash is fixed** by `patches/p021-heads-first.patch`: OLMoE decode at 16k
   **17.8 → 54.2 tok/s** (3.04×), byte-identical output. → [Decode at depth](#decode-at-depth-p021-fa-and-kv-format)
5. **FA wins at depth on RADV** (the reverse of macOS): with q8_0 KV, OLMoE reads **93 tok/s at 16k,
   60 at 32k**; LFM2.5-8B **104.8 at 32k**. → [Decode at depth](#decode-at-depth-p021-fa-and-kv-format)
6. **RDNA1 decode kernels** (`patches/rdna1-decode-kernels.patch`): Bonsai 8B **44.8 → 106.4** (2.37×),
   Bonsai 27B 21.0 → 28.8, Gemma 4 12B 25.7 → 34.75. → [RDNA1 kernels](#rdna1-decode-kernels)
7. **The 35B expert cache wins +58% at 128k.** Unclamped, q4_0 KV, `--n-cpu-moe 26`: `--moe-cache-mib 1280`
   decodes **27.2 tok/s** vs **17.2** with no arena (medians of 3). Recommended 128k configs:
   best decode `-ctk/-ctv q4_0 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1280 -ub 256` (~27 tok/s);
   best prompts `-ctk/-ctv q4_0 --n-cpu-moe 26 --load-mode none --moe-cache-mib 1024 -ub 512` (~26 tok/s, see 9).
   With the CPU clamp active, both fall to ~11 tok/s. → [35B](#qwen36-35b-a3b)
8. **Threads don't matter with the cache.** The +64% at `-t 8` (18.70 vs 11.43, no cache) was measured against
   a clamped run. With the cache, `-t 2` ≈ `-t 8` (26.71 vs 27.20 at 128k, q4_0, n26, arena 1152). → [35B threads](#threads-cpu-side-experts)
9. **`-ub 512` for prompts:** +51% prefill (pp 247.8 vs 163.8 at `-ub 256`, 128k, arena 1024), TTFT
   22.4 → 19.1 s at a 2k fill, ~1% decode cost (26.04 vs 26.05–26.29).
10. **Speculation loses on the 35B** (MTP −25 to −34%, external draft −21 to −58%) and wins only when
   the model is VRAM-resident (MTP **+28%** on Qwen3.5-4B). → [Speculative decoding](#speculative-decoding)
11. **The desktop's VRAM tax went from ~1.4 GB to 91 MiB** after switching GPU modes. → [Desktop VRAM tax](#the-desktops-vram-tax)
12. **Host-memory bandwidth is a hard 6.8 GB/s** (PCIe 3.0 ×8; VRAM probes at 389.7 GB/s), so the only
    35B long-context levers are fewer bytes: arena hit rate, q4_0 KV, smaller expert types (only ~1.39×, [`IQ2XXS_STATUS.md`](IQ2XXS_STATUS.md)). → [35B long context](#long-context-and-the-budget)
13. **The last ~20% is three launch-time decisions, not runtime machinery.** `-c 16384` + `-ub 1024` + an
    arena capped one 128 MiB step *below* the VRAM wall takes a 2k-prompt + 512-token wall clock from
    **31.3–31.9 s** (128k, `-ub 256`, arena 1280) to **25.5–25.8 s** with decode unchanged within noise —
    and filling to the wall, which `plan.py --max-arena` used to recommend, is **8–12% slower**. A
    runtime-adaptive (phase-switched) arena measured only **+2–3%** over the correct static config, so it
    was not built. → [`arena/DYNAMIC-MEMORY-AUDIT.md`](arena/DYNAMIC-MEMORY-AUDIT.md)

## Setup and steps

```bash
cd engine/linux
# llama.cpp: clone, pin, and apply the patch series BEFORE building (git apply fails if already applied)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp     # skip if it exists
git -C ~/llama.cpp checkout c7fc50941   # LLAMA_REF (upstream master, 2026-10-21)
for p in "$PWD"/patches/[0-9][0-9]-*.patch; do
  git -C ~/llama.cpp apply "$p" || echo "FAILED: $p"
done
# the series is ten patches, in order, and the result is byte-identical to the branch
# vk-rdna1 - see patches/README.md
./setup_fedora.sh          # deps, builds into ~/llama.cpp/build-vulkan (Vulkan), prints kernel/Mesa/devices and the amdgpu sysfs files it can see
./fetch_models_linux.sh    # ~24 GB into ~/models (same models as the macOS runs) + wikitext
./ppl_check.sh             # correctness gate: perplexity must match macOS within 1.5%
./bench_linux.sh           # prefill + decode per model, with watts/temps/clocks
./power_cap_sweep.sh       # decode speed against the amdgpu power cap (asks for sudo; restores the cap on exit)
```

- **Patches.** The whole of the fork's kept work is **one patch series of ten**, in
  [`patches/`](patches/README.md), and it is the portable form of the branch `vk-rdna1` in
  `~/llama.cpp`: the same ten commits, in the same order, and the patched tree is byte-identical to
  the branch. The series is the p021 heads-first fix (the context-crash fix, runtime off switch
  `GGML_VK_DISABLE_P021_MR=1`), the RDNA1 decode kernels (Q1_0 int-dot mat-vec, the lane-per-block
  Q2_0/Q4_0 MMVQ, FA split_k; `GGML_VK_DISABLE_Q1_0_MMVQ`/`_Q2_0_MMVQ_T`/`_Q4_0_MMVQ_T`/`_FA_QSPLIT`),
  the backend-ops perf shapes, the ported IQ2_S/IQ3_S int8 mat-vecs (`GGML_VK_DISABLE_MMVQ`), the MoE
  cache's expert profile (`--moe-cache-profile`/`--moe-cache-profile-save`, `GGML_MOE_HOT_FRACTION`),
  the dual-stack RPC, the FA wide loads and the GQA tile staging with the hot set capped below the
  quota (`GGML_VK_DISABLE_FA_WIDE`/`_RS1`/`_DS4`/`_FA_GQA`), the MoE cache's one-sync
  (`LLAMA_MOE_CACHE_SYNC_LEGACY=1` reverts it) and the host-overhead instrumentation
  (`GGML_HOST_PROF`, `GGML_VK_PLAN_CACHE`, `GGML_VK_SUBMIT_DIV`, `LLAMA_GREEDY_FAST`; off by
  default). The two that are *not* applied are in the same directory and say so: the rejected IQ2_XXS
  MMVQ prototype and the no-upload mode, which carries the **PCIe byte accounting**
  (`LLAMA_PCIE_STATS=1`) the 35B's prefill wants. `LLAMA_REF=<sha> ./setup_fedora.sh` pins a commit;
  record the one you used.
- **The 35B's prefill is PCIe-bound and its decode is GPU-bound** ([ORDER_OF_EVENTS](ORDER_OF_EVENTS.md)
  Event 34): the prefill's 72% is the expert upload and its 0.1% is the CPU's own compute, so the
  lever is the upload's rate or the expert bytes, and the ubatch lever is closed by VRAM.
  `iq_trellis_bench.c` measures the CPU's trellis kernels on their own (the decode's bottleneck
  *without* the cache, and a trap for anyone who calls a vec_dot without `ggml_cpu_init()`).
- **The Strata heat profile is a script**, [`strata_phase.sh`](strata_phase.sh): a 20 W cap through the
  load, the working floor for the prefill, and a lower one for the decode, with the junction tap and
  the record's own 100 C watchdog. The SMC's own dGPU request is *not* a control for a Strata run
  (its step stays at 0; see Event 35).
- **Always export `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`** ([why](#memory-placement)).
- **Builds:** scripts read `LLAMA_BUILD` (default `~/llama.cpp/build-vulkan`); the 35B long-context work
  uses `~/llama.cpp-ctx`.
- **Where the fork lives.** `~/llama.cpp`, branch **`vk-rdna1`** (ten commits on upstream master, one per
  feature, the same series as `patches/`). Its gitea remote points at `git.sterl.xyz/Sterl/llama.cpp`,
  **which no longer exists** — the API lists `Sterl/intel-mac-llama` (this kit) and not the fork, and
  the server refuses to create a repository from the stored token. So the fork's commits are currently
  only in the local clone, and **`patches/` is the durable copy**: re-apply the series to a fresh
  upstream and the tree is byte-identical to the branch. Re-create the gitea repository (or point the
  fork's `origin` somewhere else) before the next session.
- **Device selection comes from llama.cpp, not vulkaninfo.** `gpu_sysfs.sh` sets `GGML_VK_VISIBLE_DEVICES`
  from `llama-bench --list-devices` (ggml says `Vulkan0`, vulkaninfo `GPU1`); vulkaninfo's index silently
  benches the iGPU at ~0.5 tok/s. If a run looks slow, check the `ggml_vulkan: 0 = ...` banner.
- **Fans:** `t2fanrd` reads GPU temperature from the wrong card, so the GPU soaked at 95–98 °C.
  `fan/install.sh` (sudo) installs `t2fan-gpu` (fans follow max(CPU, GPU edge, junction − 10));
  `MODE=full` in `/etc/t2fan-gpu.conf` for benchmarks, `--uninstall` reverts. Runs before 2026-10-16
  15:19 had CPU-only fan control. Each run waits for edge ≤ `COOL_C` (65 °C).
- **GPU lock:** run benchmarks under the shared `flock` (`gpu.sh`, machine-local like the runner
  scripts); see [`data/README.md`](data/README.md)
  and the inherited-lock hazard in [`telemetry/TELEMETRY.md`](telemetry/TELEMETRY.md).
- **Power cap:** after a SIGKILL the cap stays until reboot; restore with
  `echo <uW> | sudo tee <amdgpu hwmon>/power1_cap` (original value in `env_*.txt`).
- AC power, lid open, nothing else running; `ppl_check.sh` first. Raw runs are in [`data/`](data/)
  ([`data/README.md`](data/README.md) maps files to scripts).

macOS under decode: ~40–50 W board power, sclk ~1100 → 770–970 MHz, mclk 1380–1512 MHz.

---

# Results

## Memory placement

`ggml_vk_create_buffer_device()` (`ggml-vulkan-buffers.cpp`) prefers, for a non-UMA device,
`{ DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, DEVICE_LOCAL }`. On RADV the first type resolves to the
1 GiB BAR window / GTT, so the model is streamed over PCIe instead of read from HBM2. OLMoE, `-ngl 99`:

| | vram_used | gtt_used | tg128 |
|---|---:|---:|---:|
| default | 1511 MiB | 4087 MiB (≈ the model) | **8.03** |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | 5789 MiB | 245 MiB | **171** |

With it, overflow fails loudly instead of spilling, and mclk ramps to 770 MHz (the old "stuck at
316 MHz" was a symptom). PPL unchanged (OLMoE 9.1320 both ways).

## Linux vs macOS, protocol flags

`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2`, placement fix on. Decode for the last three rows is
post-RDNA1-kernel ([below](#rdna1-decode-kernels)).

| Model | Linux pp512 | macOS pp512 | Linux tg128 | macOS tg128 | ratio pp / tg |
|---|---:|---:|---:|---:|---:|
| OLMoE-1B-7B Q4_K_M | **1715** | 244 | **171** | ~121 | 7.0× / 1.4× |
| LFM2.5-8B-A1B Q5_K_M | **1124** | 183 | **127** | 97 | 6.1× / 1.3× |
| LFM2.5-24B-A2B IQ2_XXS | **609** | 165 | **100.6** | ~37 | 3.7× / 2.7× |
| Ornith 1.0 9B Q4_K_M | **370–386** | 55 | **34.5–37.0** | ~30 | 7.0× / 1.2× |
| Gemma 4 12B IT QAT (UD-Q4_K_XL) | **313.26** | 10.64 | **34.75** | 17.76 | 29.4× / 2.0× |
| Bonsai 8B Q1_0 | **333.94** | 16.33 | **106.4** | 39.09 | 20.4× / 2.7× |
| Ternary Bonsai 27B Q2_0 (**g64** pack) | **123.7** | 4.00 | **28.6** | 10.58 | 30.9× / 2.7× |
| Ternary Bonsai 1.7B / 4B (g64) | 1891 / 753 | — | 207.8 / 121.1 | — | no macOS row |

![Linux/RADV vs macOS/MoltenVK, same flags](linux-vs-macos-speed.svg) · full report page: [`LINUX_VS_MACOS.html`](LINUX_VS_MACOS.html)

- 24B: the earlier 411 / 38.5 likely spilled (desktop held ~1.4 GB); cooled re-runs read 609–619 / ~101,
  via RADV's hardware int-dot MMQ/MMVQ.
- 27B: needs the upstream `block_q2_0` g64 pack (`Ternary-Bonsai-27B-Q2_g64.gguf`, see
  [`../DOWNLOADS.md`](../DOWNLOADS.md)); Prism's g128 `Q2_0` only loads in the PrismML fork. The old
  "`-ub ≤ 256`" cliff was thermal (both now ~124–127 / ~28.5), and the old "fans gave 18.3 → 28.6" was
  two effects: fans 18.3 → ~21, Q2_0 kernel 21 → 28.8 (that A/B is `-ub 256` on one binary; the
  table's 28.6 is the mean of four post-fan `-ub 256/512` runs, 28.26–28.85). `-ngl 62` (deliberate spill) reads 89.9 / 5.30.
- `--no-host 1 -ot token_embd.weight=Vulkan0` (Prism-era trick) halves Gemma prefill (313 → 135).
- `-r 3` back-to-back is thermally unstable (OLMoE 1341 ± 231 / 134.8 ± 16.2); cool between reps.

**Correctness gate** (`ppl_check.sh`: wikitext-2, ctx 512, `-fa 0`, 3 chunks, within 1.5% of macOS):
OLMoE 9.1320 (macOS 9.1635, 0.34%), Ornith 7.5857 (7.5853, 0.01%), LFM8B 25.6186 (25.5055, 0.44%).
LFM2.5-24B reads 14.4496 (+1.57%, over the gate) on RADV's hardware integer-dot path and **14.2121
(0.10%)** with `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`; `GGML_VK_DISABLE_MMVQ=1` is bit-identical to
the default, so the difference is in the batched matmul. The fast 24B costs ~1.6% perplexity.
**PPL is comparable only at the same `--chunks`**: OLMoE reads 9.1320 / 9.4726 / 11.3518 at 3 / 8 / 20
chunks, and at 20 chunks the 24B's int-dot gap dilutes to 0.3% (17.6500 vs 17.5927). The macOS
references are 3- and 6-chunk numbers.

## The desktop's VRAM tax

In the default GPU mode the compositor took ~1050–1400 MiB of the 8176 MiB. After switching GPU modes,
idle VRAM is a steady **91 MiB** with the panel lit (69–91 later), so ~1 GB came back; pre-switch rows
had that much less. Scan-out cannot move to the iGPU (panel muxed to the dGPU, no `vgaswitcheroo`,
`apple_gmux force_igd` needs an absent `apple-set-os` EFI variable). Check `mem_info_vram_used` before
trusting a run ([command](#35b-scripts)).

## Decode at depth: p021, FA and KV format

**The context speed crash** is the defect macOS profiled (`../RESULTS.md`, "Decode attention kernels"):
the non-FA score product walks the cache a row apart per workgroup. `p021-heads-first.patch` swaps the
grid from `{1, rows, channels}` to `{1, channels, rows}`: byte-identical greedy output, identical PPL. Decode tok/s, `llama-bench -p 0 -n 64 -d DEPTH -r 1`, f16 KV, `-fa 0`:

| depth | OLMoE **+ p021** | OLMoE upstream | OLMoE macOS patched | OLMoE macOS upstream | LFM2.5-8B Linux | LFM2.5-8B macOS patched / upstream |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | **158.2** | 147.4 | 104.2 | 70.4 | | 88.2 / 66.1 |
| 2048 | **143.2** | 88.2 | 102.0 | 51.0 | 124.6 | 92.0 / 67.1 |
| 4096 | **124.1** | 57.0 | 92.6 | 39.0 | 118.4 | |
| 8192 | **91.2** | 33.7 | | | 102.7 | 86.9 / 61.1 |
| 16384 | **54.2** | 17.8 | | | | 74.3 / 32.2 |
| 32768 | | | | | | — / **0.54** |

Only `-fa 0` uses this kernel; LFM2.5-8B and Ornith 9B are flat with it (no crash on Linux at depths that
fit). The full macOS fix (shared memory, 16-byte loads, `mul_mat_vec_nc_mr`) goes further.

![The context speed crash: decode tok/s against depth](linux-context-crash.svg)

**Flash attention works on RADV and is the faster depth path** (macOS called it unusable). OLMoE,
`-p 0 -n 64 -r 1`, p021 on, pre-fan:

| depth | `-fa 0` f16 | `-fa 1` f16 | `-fa 1` q8_0 KV |
|---:|---:|---:|---:|
| 512 | **165.6** | 159.6 | 151.6 |
| 2048 | 140.6 | 147.9 | **149.7** |
| 4096 | 119.7 | 135.8 | **140.6** |
| 8192 | 93.2 | 104.2 | **118.7** |

- q8 KV adds +27% over `-fa 0` at 8k. The old 16k row (~60) was the broken fans; now OLMoE q8 at 16k
  reads **93.1** twice.
- At depth 0 FA helps dense Ornith 9B (pp4096 / tg128 226 / 28.8 → 269 / 32.1) but costs OLMoE 18–25% of
  prefill (pp4096 1175 → 963 f16, 879 q8): non-FA for a long first prompt, FA for cached follow-ups.
- Quantized V requires FA (`-fa 0` with q8 KV: `failed to create context`).
- Bonsai 1.7B (`-n 16 -b/-ub 128 -t 8`), FA off / on: 109.9 / **127.6** at 4k, 91.3 / **110.3** at 8k,
  57.2 / **83.1** at 16k (macOS best 45.7 at 16k).

**Long context** (`post_switch_queue.sh C H`, fans fixed, build `90dde58`, `-fa 1` q8 KV): 32k fits.
OLMoE d16384 **92.8**, d32768 **60.0** (VRAM peak 6676 MiB); LFM2.5-8B d16384 **118.8**, d32768
**104.8** (6432 MiB). Per-model KV sizes to 128k: [`LONG_CONTEXT.md`](LONG_CONTEXT.md) §1.

**KV format.** OLMoE decode q8 / q4_0 / q8 interleaved: d4096 141.3 / **146.9** / 147.3, d8192 120.7 /
**129.0** / 121.2, d16384 93.1 / **98.3** / 93.1 (+4–7%). PPL at `-c 4096 --chunks 8`: f16 9.4141, q8_0
9.4288 (+0.16%), q4_0 9.4872 (+0.78%). q8_0 is the safe default; q4_0 buys capacity more than speed.
`-nkvo 1` (KV in host RAM, CPU attention) frees the cache from VRAM but Ornith decodes 1–3 tok/s at
32–64k ([`LONG_CONTEXT.md`](LONG_CONTEXT.md) §3). `GGML_VK_ENABLE_MEMORY_PRIORITY` and
`GGML_VK_FORCE_MMVQ` do nothing measurable (Ornith tg128 38.2–38.6 vs 38.4–39.1).

## RDNA1 decode kernels

Branch `vk-rdna1-kernels`, exported as [`patches/rdna1-decode-kernels.patch`](patches/rdna1-decode-kernels.patch).
Each change is on by default with its own off switch; every rep, rejected variants and the code review are
in [`KERNEL_NOTES.md`](KERNEL_NOTES.md). Probe ceiling 390–392 GB/s (before: Q1_0 57, IQ2_XXS 89, Q2_0 202, Q4_0 ~240, Q4_K 258–276, Q6_K ~286 GB/s in-graph).

| Change | Off switch | Model, decode tok/s | Before | After | Correctness |
|---|---|---|---:|---:|---|
| Q1_0 integer-dot mat-vec | `GGML_VK_DISABLE_Q1_0_MMVQ` | Bonsai 8B Q1_0 | 44.8 | **106.4** (2.37×) | 140/140; PPL −0.12% |
| Q2_0 lane-per-block MMVQ | `GGML_VK_DISABLE_Q2_0_MMVQ_T` | Ternary Bonsai 27B | 21.0 | **28.8** (+37%) | 140/140; PPL −0.04% |
| Q4_0 lane-per-block MMVQ | `GGML_VK_DISABLE_Q4_0_MMVQ_T` | Gemma 4 12B QAT | 25.7 | **34.75** (+35%) | 176/176; PPL gate not met (below) |
| FA split_k ×4, quantized KV | `GGML_VK_DISABLE_FA_QSPLIT` | OLMoE q8 KV d16384 | 88.2 | 95.6 (+8%; +4–13% by arm) | 5332/5332; PPL +0.047% |

- Independently re-checked (Q1_0 44.99 → 105.19, Q2_0 20.05 → 27.75, Q4_0 26.50 → 36.15);
  `MUL_MAT,MUL_MAT_ID` 3214/3214.
- Gemma 4 IT sits at PPL ~285 and moves between paths (float 284.83, upstream int-dot +0.81%, new −1.38%);
  against float logits the new kernel is closer than upstream (KL 0.101 vs 0.156), but neither int-dot path
  meets the 0.1% gate.
- The FA change is −27% at the op level and **+11% end to end** (Ornith 9B, q8_0 KV: 37.03/29.97 with
  the new path vs 33.41/26.91 with all three switches off, at 8k/32k; perplexity gate 6.1893 both
  ways). Further FA decode work (up to 2.37× at the op level at 128k): [`LONG_CONTEXT.md`](LONG_CONTEXT.md) §5.
- Only the FA change is RDNA1-gated; other GPUs applying the patch get the mat-vec kernels too.
- **What's left** (KERNEL_NOTES §7): the IQ2/IQ3 family has no int8 mat-vec and is 60.7% of the 24B's GPU
  time at 71–124 GB/s (the 35B is IQ2_S 47.7% / IQ3_S 32.0%); elementwise/norm glue is 18.8% / 29.9%
  and needs fusion. An IQ2_XXS MMVQ prototype was a ~3% **loss** on the dense path
  (`patches/iq2xxs_mmvq_rejected.patch`, `data/iq2xxs_ab.csv`); its MoE half is unmeasured. The 35B has
  no IQ2_XXS tensors; IQ2_XXS experts would be ~1.39× smaller, not ~3× (HANDOFF §9 item 3 is corrected by
  [`IQ2XXS_STATUS.md`](IQ2XXS_STATUS.md)).

## Other models at macOS's own flags

Build `90dde58`, fans fixed, cooled to 65 °C (`post_switch_queue.sh F G`, `data/post_switch_results.csv`).

| Model, flags | Linux pp / tg | macOS pp / tg | Ratio |
|---|---:|---:|---:|
| Ternary Bonsai 1.7B, sweep flags (`-p 128 -n 32 -d 4096 -t 8 -b/-ub 128`) | **987 / 115.5** | 33.8 / 47.1 | 29× / 2.5× |
| Ternary Bonsai 4B, sweep flags | **455 / 73.8** | 24.6 / 32.7 | 18.5× / 2.3× |
| GPT-OSS 20B Q4_K_M, sweep flags, `--n-cpu-moe 12` | **94.1 / 17.0** | 19.5 / 13.7 | 4.8× / 1.25× |
| GPT-OSS 20B, batching flags (`-p 512 -n 16 -t 8 -b/-ub 512`), f16 KV | **247 / 17.1** | 35.0 / 13.8 | 7.1× / 1.24× |
| GPT-OSS 20B, batching flags, `-fa 1` q8_0 KV | **200 / 19.1** | 19.3 / 5.2 | 10× / 3.7× |

- **Drop the app's `-ub 32` workaround on Linux.** The Bonsai 4B `-ub` cliff is MoltenVK's; RADV reads
  pp512 276 / 626 / 734 at `-ub 32 / 128 / 512` (−2.7× at 32).
- **GPT-OSS:** with the desktop at 91 MiB, `--n-cpu-moe` 12 → 9 improves decode 14.1 / 14.6 / 15.9 /
  **16.6** at `-t 2` (VRAM peak 6397 → 7613 MiB; 8 untried). With pinned experts, `--n-cpu-moe 10
  --load-mode none` reads 15.58 ([`MOE_CACHE_REVIEW.md`](MOE_CACHE_REVIEW.md) §7). The expert cache
  **loses** on GPT-OSS, pinned or not (MXFP4's CPU path runs at 21.6 GB/s; 41–49% hits).

## Qwen3.6-35B-A3B

`UD-IQ3_XXS`, `qwen35moe`: 11.105 GiB of experts (40 MoE layers plus the MTP head — 41 blocks — ~274–277 MiB
each, 1.07 MiB per expert,
8 of 256 used) + 1.998 GiB of everything else = 13.10 GiB for the `-MTP-` twin. About half the expert
layers fit in VRAM; the rest live in host RAM. macOS best: `--n-cpu-moe 20` = 3.38 tok/s.

### Expert cache with pinned experts: the current best config

> **Update 2026-10-17 (128k; unclamped medians of 3, `results4.csv`, v4 harness).** At 128k the cache is a
> large win: q4_0 n26 arena 0 → 1280 is 17.21 → 27.22 tok/s (+58%). The 64k ~10.1–10.3 and 128k 9.55 decode
> figures are clamped runs; see [DECODE_CLIFF.md](DECODE_CLIFF.md).
>
> | arm | decode tok/s | pp tok/s | TTFT (2k) s |
> |---|---|---|---|
> | q4_0 n26 cache 0      | 17.21 | 160.2 | 23.9 |
> | q4_0 n26 cache 512    | 22.90 | 164.6 | 22.8 |
> | q4_0 n26 cache 1024   | 26.05–26.29 | 163.8 | 22.4 |
> | q4_0 n26 cache 1152   | 27.20 | 163.8 | 22.3 |
> | q4_0 n26 cache 1280   | 27.22 | 163.9 | 22.2 |
> | q8_0 n27 cache 0      | 16.59 | 157.6 | 22.8 |
> | q8_0 n27 cache 768    | 24.50 | 162.0 | 22.3 |
> | q8_0 n26 cache 512    | 22.95 | 164.5 | 22.5 |
> | q4_0 cache 1024 -ub 512 | 26.04 | **247.8** | **19.1** |
> | q4_0 cache 1152 -t 2 vs -t 8 | 26.71 vs 27.20 | — | — |
>
> The 2k-8k recommendation below (`--moe-cache-mib 1536`) is still valid for shallow context; for 128k use
> the `-ctk/-ctv q4_0` configs in [headline item 7](#headline-results).

From [`MOE_CACHE_REVIEW.md`](MOE_CACHE_REVIEW.md) (llama-completion, `-fa 1` q8 KV, `-t 2`, `-c 2048`,
two interleaved reps, independently re-checked at 30.38 / 29.82 with byte-identical greedy output):

| Placement | Arena MiB | Hit rate | Decode tok/s | VRAM peak MiB |
|---|---:|---:|---|---:|
| `--n-cpu-moe 20`, no arena | — | — | 11.98–12.80 | ~7910 |
| `--n-cpu-moe 26` | 1024 | 68.1% | 25.74, 26.25 | 7282 |
| `--n-cpu-moe 26` | **1536** | 76.8% | **28.08, 29.23** | 7791 |
| `--n-cpu-moe 27` | 2048 | 79.3% | 30.64, 29.23 | 8027–8031 |

- **Recommended:** `--load-mode none --n-cpu-moe 26 --moe-cache-mib 1536` (28–30 tok/s at 2k–8k,
  27.3 at 32k). n27 + 2048 is ~1 tok/s faster but sits at the edge of both pools.
- **Why:** `--load-mode none` pins host experts (`Vulkan_Host`), so misses are async transfer-queue
  copies at 6.9 GB/s, while the 35B's IQ2_S/IQ3_S CPU expert path is compute-bound at ~4.4 GB/s. Per
  token ≈ 26 ms + miss_MiB / 6.6 GB/s (the fitted constant, a notch below the 6.9 GB/s ceiling);
  returns flatten past ~1.5 GiB of arena; prefill costs ~10%.
- **Earlier "the cache is net-negative" was wrong** because those runs used the default mmap: each miss
  took the fenced `sync_staging` path (1.75–2.7 GB/s) plus page-cache thrash. (On mmap it still loses:
  `--cpu-moe` 10.1 → 8.3 with `--moe-cache-mib 3072` at `-t 8`.)
- **Pool limits:** pinned experts use GTT (cap **7933 MiB**, shared by all GPU processes): n26 safe,
  n27 at the edge, n28 and `--cpu-moe` (11.5 GiB) device-lose at load. With GTT full, VRAM overflow is a
  device loss too. Check `mem_info_gtt_used` first; one pinned process at a time. Rule/planner:
  [`MOE_CACHE_REVIEW.md`](MOE_CACHE_REVIEW.md) §5, [`telemetry/plan.py`](telemetry/plan.py).
- Its table is at `-t 2`. A cooled A/B at the 128k q4_0/n26/arena-1152 config (`results4.csv`,
  `cl.q4.m1152.t2` vs `.t8.cold`) reads **26.6–26.8** at `-t 2` vs **27.0–27.4** at `-t 8` — inside the
  noise, so the cached `-t 8` case is a wash (each side's first rep was CPU-throttled and excluded).
  See `.scratch/moe-expert-transfer/`.
- **Decode path ([`MOE_CACHE_REVIEW.md`](MOE_CACHE_REVIEW.md) §9):** the upload path stays the default. The
  one-sync patch is a wash at 128k; the router prefetch predictor is too imprecise to pay for itself; and a
  no-upload mode that runs the misses on the CPU instead of uploading them is slower (39.8–44.5 vs
  38.3–39.4 ms/token).

### Threads (CPU-side experts)

`threads_35b.sh`, `--n-cpu-moe 20 -fa 1` q8 KV, no cache, interleaved ×3, cooled to ≤65 °C:

| `-t` | 2 | 4 | 7 | 8 | 14 |
|---|---:|---:|---:|---:|---:|
| tg64 | 11.43 | 14.51 | 18.02 | **18.70** | 18.89 |

Use `-t 8`; 7 and 14 are inside the ±6% spread. The earlier table (2 fastest, `-t 16` at 4.01) was wrong:
it was one ascending pass with no cooldown, so each setting ran hotter than the last. `-t 16` is the one
setting not re-run. On dense Ornith on the CPU alone, SMT hurts (`-t 16` 2.60 vs `-t 8` 4.28 tok/s).

### Static placement without the cache

`-fa 1 -ctk q8_0 -ctv q8_0` is +18% over the protocol row at `--n-cpu-moe 20` (tg64 9.50 → 11.18; the
protocol row is 2.8× macOS). Post-switch the `--n-cpu-moe` optimum is still **18–20** (11.75–12.38, single
llama-bench pass): the freed ~1 GB buys about one layer. The same `ncm 20` reads ~10.1 via llama-cli;
`ncm 30` swings 4.8–8.4 on mmap. All experts on the CPU (`--n-cpu-moe 40`) 93.85 / 8.35 vs on the iGPU
(`-ot ..._exps=Vulkan1 -ts 999/1`) 9.43 / 2.71 (macOS 0.08). `-ts` takes slashes (a comma is a sweep);
`--cpu-moe`/`--moe-cache-mib` are llama-cli/llama-completion flags, not llama-bench.

### Long context and the budget

From [`HANDOFF-linux-vulkan.md`](HANDOFF-linux-vulkan.md), [`arena/RESULTS.md`](arena/RESULTS.md) and
[`LONG_CONTEXT.md`](LONG_CONTEXT.md); the placement rows are 3-repeat or fresh-process controlled, the
depth and capacity rows are still mostly single runs.

- **Bandwidth:** VRAM 389.7 GB/s, host 6.79 GB/s (PCIe 3.0 ×8), so host experts cost ~34 ms/token at
  128k whoever reads them; a `Vulkan_Host` buffer-type lever is not worth building.
- **Budget model** (`telemetry/plan.py`, death-rule mismatches 4/29 observed rows): q8_0 KV caps just past 128k;
  q4_0 KV fits the full 262144 context. Two rules — VRAM **and** GTT (host experts past the 7933 MiB pool
  device-lose at load: `ncm` 28+; it used to warn and proceed). For 128k use
  `-ctk/-ctv q4_0 --n-cpu-moe 26` with arena ≤1280 MiB (VRAM 8027/8176, GTT +289 MiB). `--fit` is advisory
  with `-ngl 99` set: it prints `abort` and proceeds, then device-loses.
- **Sizing the arena — the wall is a trap.** The ceiling is not the frontier: rows that peak at the
  8167 MiB limit decode 21.2–24.4 tok/s while rows at ≤8104 decode 26.0+ (`dy8.a/b` vs `dy7.c`, same
  config either side). `plan.py --max-arena` (and `arena=auto`) now answer **ceiling − 128 MiB**, which at
  16k/`-ub 1024`/n26 is exactly the best measured row; `--wall-margin 0` prints the raw table.
  → [`arena/DYNAMIC-MEMORY-AUDIT.md`](arena/DYNAMIC-MEMORY-AUDIT.md) §3.
- **Recommended 35B config (all launch-time):** `-c 16384 -ub 1024` + the arena above, i.e. **pp 340 /
  decode 26.2 / 25.5–25.8 s** for 2k+512 against **pp 163 / decode 26.8 / 31.3–31.9 s** today. Raising
  `-ub` is what buys the prefill: at a fixed arena, decode is flat from `ub 256` to `1024` (26.0–27.1) while
  prefill doubles, so the old "`-ub` costs decode" was an artifact of spending the freed VRAM on arena.
- **Measured** (`-t 8 -b/-ub 256`, q8 KV): 2k + 2048 arena 27.2 tok/s; a real 126k fill at 128k with a
  768 arena decodes 9.55 tok/s (clamped; see [DECODE_CLIFF.md](DECODE_CLIFF.md)) at 80.55 tok/s prefill. TTFT: 2k 19 s, 32k 3.2 min, 64k 7.6–9.5 min,
  128k 26.7 min.
- **Arena at 128k — resolved (3 repeats each, `results4.csv`):** the earlier "arena 0 beats 1024"
  (15.64 vs 11.43) was a CPU-throttle artifact — the 1024 row ran at `samp_ms_per_tok` 2.09, arena 0 at
  0.61. On a fixed config the arena wins monotonically: q4_0/n26 arena 0 **17.2** → 512 **22.9** →
  1024 **26.1** → 1152 **26.8** → 1280 **27.2** tok/s, and q8_0/n27 arena 0 **16.6** vs 768 **24.5**.
  The `--moe-cache-mib` default stands.
- **q4_0 K/V is what buys the arena at 64k/128k.** With `-ctk/-ctv q4_0` the 128k ceiling is a
  1280 MiB arena (VRAM 8027 of 8176), decoding **26.4** tok/s shallow against **23.9** for k8-v4 at
  896; at 64k the same 1280 config reads **26.0**. It costs **+0.14% PPL** at 16k
  ([`LONG_CONTEXT.md`](LONG_CONTEXT.md) §7). → [`arena/RESULTS.md`](arena/RESULTS.md) §2/§5.

### Speculative decoding

**MTP** (`llama-cli -st --spec-type draft-mtp`, the NextN head in the GGUF; `mtp_test.sh`, `-fa 1 -t 2
-b/-ub 512 --temp 0 -n 128 -c 2048`): on fully resident `Qwen3.5-4B-MTP-Q4_K_M`, baseline 190.8 / 61.0,
`--spec-draft-n-max` 1 / **2** / 3 → decode 75.1 / **77.9 (+28%)** / 72.7; prefill drops ~21%, and the
output stream differs from plain greedy. On the 35B `-MTP-` twin at `--n-cpu-moe 20` (`mtp_35b.sh`)
decode falls 8.0 → 6.0 / 5.9 / 5.3 (−25 to −34%; macOS 0.51 vs ~4.5): every draft pass re-pays the
host expert fetch.

**External draft** (`draft_35b.sh`: llama-cli, `--temp 0 -n 96 -c 512`, `-fa 1` q8 KV, `-t 2`). The only
tokenizer-compatible draft is `Qwen3.5-4B-MTP-Q4_K_M` (vocab 248320, tokens md5 `de29070d1778`); the
Ternary Bonsai 1.7B/4B are `qwen3` with a 151669 vocab and cannot draft for it.

| `--n-cpu-moe` | draft | `n-max` | decode tok/s | tokens / target pass | acceptance |
|---:|---|---:|---:|---:|---:|
| 30 | — | — | 6.33 *(4.8–8.4)* | 1.00 | — |
| 30 | dGPU | 2 | **4.23** *(3.4–5.5)* | 2.45 | 72.7% |
| 30 | dGPU | 1 / 3 / 4 | 3.3 / 5.2 / 4.9 | 1.77 / 2.93 / 3.16 | 76.6 / 65.1 / 55.1% |
| 20 | iGPU | 2 / 3 / 4 | 1.1 / 1.0 / 0.8 | — | same as dGPU |
| 20 | — | — | **10.13** *(9.9–10.3)* | 1.00 | — |

It loses in every interleaved pair (−21 / −35 / −41%), −58% best-against-best: a verify pass costs
≈3.5× a single-token pass whether it checks 2 or 5 positions (union of experts), and the best is 3.16
tokens per pass. Same verdict as macOS. Speculation at `-t 8` or with the pinned cache is unmeasured.

## Dense device placement

Ornith 9B, protocol flags:

| Placement | pp512 | tg128 |
|---|---:|---:|
| dGPU 5600M | 386.13 | 37.00 |
| CPU i9-9880H `-t 8` | 56.48 | 4.28 |
| CPU `-t 16` (SMT) | 50.76 | 2.60 |
| iGPU UHD 630 | 25.59 | 1.4–2.1 |

The UHD 630 (Gen9.5) gets llama.cpp's generic Vulkan path (`int dot: 0`, no coopmat). Linux gives it
~8 GB of shared RAM (macOS: 1527 MiB), so it works, but stays below the CPU.

![Device placement: dense dGPU vs CPU vs iGPU, and MoE expert placement](linux-device-placement.svg)

## RPC worker over IPv6

`rpc_server_v6.sh` starts this box as the node-side worker for the hub/node A/B replay. Upstream's
RPC transport is IPv4-only and its endpoint parser split on the first `:`, so an IPv6 literal was
cut at its first group; [`patches/rpc-ipv6-dualstack.patch`](patches/rpc-ipv6-dualstack.patch)
replaces `AF_INET`/`inet_addr`/`gethostbyname` with `getaddrinfo(AF_UNSPEC)` on both the accept and
the dial side, and makes `parse_endpoint` accept `[addr]:port`. The wildcard bind is dual-stack: it
prefers IPv6 with `IPV6_V6ONLY` cleared, so one socket serves IPv6 and IPv4-mapped clients and falls
back to IPv4 where IPv6 cannot bind. Applied here onto the `4652cdcdc` engine base, where the two
`ggml-rpc` files are otherwise unmodified.

Both spellings of an IPv6 literal bind — `-H fd00::1` and `-H [fd00::1]` — as does `-H ::`.
Measured on the node worker as built from `~/llama.cpp/build-vulkan`: it binds the wired ULA
(`fd00:526:2025:1::/64`; the hub measured 0.30 ms on the wire against 2.4 ms over WiFi), reports
`Vulkan0: AMD Radeon Pro 5600M (RADV NAVI12) (8192 MiB)`, and a bracketed client
(`rpc_v6_test "[fd00:…]:50055"`) completes the handshake.

```bash
./rpc_server_v6.sh                     # this box's ULA, port 50053, Vulkan0, under the shared GPU flock
BIND=:: ./rpc_server_v6.sh             # dual-stack wildcard (accepts IPv4 too)
```

The worker owns the 5600M for the whole replay, so the launcher takes the shared `flock` and waits
for the edge temperature to reach `COOL_C`. The **hub side needs the same patch**: with only this
node patched, `--rpc "[fd00:…]:50053"` still dies with `Cannot resolve host '[fd00'` — the client's
own `parse_endpoint` is what splits the literal.

## Linux vs macOS: the RPC split, replayed

The hub's Sep-18 macOS baseline for the 27B Q5 (hub `b_1684`, MoltenVK node over wired IPv6 RPC) is
replayed here on this box's RADV build with the recorded settings unchanged: 100k ctx, `-ts 36,64`,
`-ub 128`, q4_0 K/V plus q4_0 draft KV, `--spec-type draft-mtp --spec-draft-n-max 1`, `-np 1`, `-t 4`,
`-fa auto`, `ngl 99`, `--device RPC0,CUDA0`. The hub moved with the replay — `b_4350` is upstream
`2a667032d` + [`patches/rpc-ipv6-dualstack.patch`](patches/rpc-ipv6-dualstack.patch) with
`-DGGML_RPC=ON` and CUDA `89-real;89-virtual` — because a matched pair is mandatory: the Sep-18
runtime is ggml 0.24.0 (llama.cpp `972d2313`), which cannot talk to a proto-8 node, and no proto-8
build exists at that commit.

Harness as recorded: a direct container run against llama-server's `/completion` with `n_predict=128`,
`ignore_eos`, `cache_prompt=false`; three short-context runs (median) then one 13,213-token prompt.
Draft acceptance is content-dependent, so each decode number is paired with the step time it implies.

| Node OS (5600M) | Decode tok/s | Decode step | Prefill short / 13k | Decode @13k | MTP accept | Hub VRAM | Node VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linux / RADV (this box)** | **16.5** (15.8–17.4) | **0.109 s** | **103 / 183** | 15.0 | 0.79 / 0.73 | 14,985 MiB | 7,013 MiB |
| macOS / MoltenVK (Sep 18) | 11.3 (11.3–11.9) | 0.154 s | 55 / 11.7 | — | 0.73 | 14,800 MiB | — |

- **Long-prompt prefill is 15.6× the macOS rate on the same split, and the node paces it either way.**
  Across the 13k prefill the 5600M reads 87% mean / 99% peak busy while the 4060 Ti sits at 12% mean:
  the split is node-bound on both OSes, so the gap is per-token cost, not scheduling. MoltenVK has no
  fast q5_K batched matmul here (261 GFLOPS — [Finding the slow RPC prefill](#finding-the-slow-rpc-prefill-mac-5600m-moltenvk)),
  while RADV carries this repo's RDNA1 kernel ladder and reports `fp16: dot2`.
- **Decode is 1.4×, not 15×.** Per step, acceptance-normalised: 0.109 s against 0.154 s — the same
  shape as the macOS-side finding that matvec GFLOPS were close and batched matmul was not.
- **Placement is unchanged:** the split still fits, hub peak 14,985 MiB against the recorded 14,800,
  and the node holds 7,013 MiB of 8,192 MiB for its 36 layers plus KV share. The hub host is headless
  (no desktop login), so the container gets essentially the whole 16 GB card.
- **Caveats:** the hub runtime moved with this replay (`b_1684` `972d2313`/ggml 0.24.0 → `b_4350`
  `2a667032d`/ggml 0.27.0), so the delta mixes OS and driver with a five-week upstream bump; the
  recorded prompt text is lost, so acceptance varies with content (0.73–0.81 across these runs) and
  the "short" column is not like-for-like (that prompt's length is unknown, and prefill tok/s rises
  with it — a 40-token prompt here, a 200-token one read 99); and this box is not vanilla upstream —
  the `vk-rdna1-kernels` worktree carries in-progress quantised-matvec Vulkan edits (63 added lines
  beyond `4652cdcdc`), so part of the prefill gap is kernel work rather than the driver alone.

Two operational notes for a replay:

- **Drive it through the hub, or relaunch per window.** The hub unloads an idle backend after
  `idleTimeoutMinutes` (10 here). Traffic sent straight to the published container port is invisible to
  that timer, so this replay's backend was torn down mid-measurement and had to be launched again.
- **`directUlaReachable: false` on the launch response is not a failure.** That flag only means
  something in the hub's `direct-ula` addressing mode; under `backendAddressing: ipv6` the container
  dials this box's ULA with the port published on the hub. Verified mid-load:
  `ESTAB [fd00:526:2025:1:373:6e7b:3f37:62b5]:50053 ← [fd00:526:2025:25:8d8d:ca3c:7ec8:69b3]:38978`.

The node ran with only `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (beside `GGML_VK_VISIBLE_DEVICES=0`) —
each OS at its own documented default, no `GGML_VK_DISABLE_F16` and no `MAX_NODES_PER_SUBMIT`, which is
what the Sep-18 row used. Thermals: 53 °C edge before, 62 °C after two 13k prefills; the second run
was 1% slower than the first.

## Measurement quality

Single runs of the same 35B config varied pp512 36–128 and tg64 6.2–11.2 (1.7×); OLMoE at 16k
59.9–92.3 (1.5×, pre-fan). llama-bench's `± 0.00` is within one process and hides this. Re-run anything
under ~10% interleaved with cooldown (`threads_35b.sh` does); 35B placement rows below `--n-cpu-moe 24`
are confounded by noise. On a 16 GB box `--load-mode none` is also the more reproducible instrument
(no page-cache thrash).

<a id="35b-scripts"></a>

```bash
source ./gpu_sysfs.sh && find_amd_gpu && echo "$(( $(cat "$GPU_DEV/mem_info_vram_used")/1024/1024 )) MiB used"   # 91 now (post-switch, panel lit, idle); ~1050–1400 in the default mode
./moe_cliff_35b.sh     # sweeps --n-cpu-moe with -fa 1 -t 2 and samples VRAM/GTT during each run
./threads_35b.sh       # interleaved -t 2/4/8 with cooldown, for anything within 10%
./bonsai27.sh          # Ternary Bonsai 27B (g64 pack) protocol + tuned rows
./bonsai27_fit.sh      # the -ub/-ngl fit sweep (the old "-ub 512 cliff" was thermal, see below)
./ctx_curve_linux.sh   # prefill + decode + peak VRAM against depth (f16 and q8 KV); wrote data/ctx_curve_linux.csv
./ctx_sweep_linux.sh   # the 16k/32k/64k fit sweep; wrote data/ctx_sweep_linux.csv
./post_switch_queue.sh # A-H re-measurement queue for the post-switch, post-fan state (see its header)
```

(`bonsai27_fit.sh`'s "-ub 512 cliff" turned out to be thermal; see the 27B note above.)

## Caveats and open items

- **Clocks/watts aren't like-for-like:** macOS reports the HBM2 data rate and driver watts; Linux
  `freq2_input` is likely half that (and reads 0 here; use `pp_dpm_*`) and `power1_average` is SMU
  socket power. Compare trends.
- **Power-cap sweep not run** (`power_cap_sweep.sh` is untested on this box). Expect lowering to work and
  raising to need `amdgpu.ppfeaturemask` overdrive; overclock/voltage/DPM forcing is deliberately not
  scripted.
- **`build-vulkan` may still carry the uncommitted IQ2_XXS prototype, enabled by default**, so IQ2_XXS
  runs from the default `LLAMA_BUILD` use it until reverted ([`IQ2XXS_STATUS.md`](IQ2XXS_STATUS.md)).
- **Unverified:** whether the build now wants `openssl-devel` instead of `libcurl-devel` (install what
  it names).
- **Arena 0 vs 1024 at 128k — resolved.** The cache wins +58% (27.2 vs 17.2 tok/s, unclamped). The earlier
  "arena 0 beats 1024 by 37%" compared a clamped cached run with an unclamped no-cache run. See
  [Long context and the budget](#long-context-and-the-budget) and [DECODE_CLIFF.md](DECODE_CLIFF.md).
- **q4_0 KV perplexity gate — open.** The 128k configs use q4_0 K/V to free arena room. Decode is identical
  to q8_0 at equal arena, so the gain is the room; the quality gate is still pending before q4_0 is
  recommended for 128k.
