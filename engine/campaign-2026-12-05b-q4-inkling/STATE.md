# Campaign 2026-12-05b: Qwen4 vs Inkling 2 Mini, Vulkan vs ROCm/HIP, RDNA1 (10 h, deadline 2026-12-06 07:12)

Machine facts, build recipes and the harness are inherited from `../campaign-2026-12-05-qwen4/STATE.md`, so the GPU queue, results.csv and logs stay in one place (`../campaign-2026-12-05-qwen4/harness`).

**Hardware:**
- Radeon Pro 5600M (Navi 12, gfx1011, run as gfx1010 for HIP), 8 GB HBM2 at 394 GB/s peak.
- PCIe Gen3 x8.
- GPU cap stuck at 50 W: `t2smc` is not built for kernel 7.2.15-310.t2.
- Fans on firmware auto: `applesmc` is not loaded, so `t2fan-gpu.service` cannot drive them. Fixing either needs root.

**Software:** ROCm 7.2.1 (Fedora packages: hipcc, rocBLAS 7.2.0, hipBLAS), Mesa RADV 26.2.6.

**Engines:**

| key | tree | contents |
|---|---|---|
| upd | `~/llama.cpp-q4d` | Vulkan: master db7654fe6 + fusion #33710 #33412 + suffix drafter #33352 + Qwen4 DFlash2 #33695 |
| upm | `~/llama.cpp-q4m` | upd + #33745 + #33170 + `GGML_VK_MMVID_DENSITY` gate |
| uph | `~/llama.cpp-q4h` | HIP from q4-dflash, `GPU_TARGETS=gfx1010;gfx1011`, run with `HSA_OVERRIDE_GFX_VERSION=10.1.0` |
| uph11 | same binary | no override (native gfx1011) |

**Models:**
- Qwen4-35B-A3B UD-IQ2_XS: 12.95 GB core + 11.5 GB n-gram shard on SSD.
- Inkling-2-Mini UD-IQ2_XXS: 8.49 GB, mainline `inkling2_loop` layout from `unsloth/Inkling-2-Mini-GGUF/Mainline_Support`, plus DSpark Q8_0 drafter (0.50 GB).

**Bottlenecks at the start:**
- Qwen4 decode alternates between GPU dispatch (~2,270 ops per token) and CPU experts (24 layers). Prefill is GPU compute.
- Inkling decode is GPU plus thermal (junction 98 °C, paused). Prefill is GPU compute (99 % busy).

Inkling fit sweep (Vulkan upm, 32k context, ub 1024):

| CPU expert layers | prefill | decode | note |
|---|---|---|---|
| 2 | 41-49 | 10-17 | VRAM overcommitted |
| 4 | 134-177 | 19-21 | best |
| 6 | 132-173 | 17-18.5 | |
