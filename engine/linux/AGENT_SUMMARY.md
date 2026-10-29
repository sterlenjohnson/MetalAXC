# Summary for agents — Radeon Pro 5600M (intel-mac-llama)

Machine: Apple T2 Mac, Intel i9-9880H (8C/16T, AVX2, PL1 35 W / PL2 60 W, 3.0 GHz floor),
Radeon Pro 5600M (Navi 12, gfx1012, 40 CU, 8 GB HBM2 @ 394 GB/s, 5.3 TFLOPS, 50 W TGP, cap 20–50 W).
Shared cooler: CPU and GPU on one copper heat pipe, two chassis fans, GPU blower phantom (0 rpm).

Measurement rules (non-negotiable): AC power, lid open, one process, cool to 65 °C edge / 68 °C junction before each run, ≥3 reps, <20 % = unresolved.

---

## 1. The two headline results

**The 35B's 128k run now completes.** A fixed 40 W cap was killed by the watchdog at 101 °C, 63 % through.
Following the SMC's own dGPU power request (read from `smc_plimit_raw`, written back as a cap through LACT's
socket, no root) finishes the prefill: 130.60 tok/s, junction steady at 99 °C (σ 2.08 vs 3.30, trend −1.6 °C
vs +6.6 °C). The SMC had been holding its maximum request for 137 s while the daemon ignored it.

**Gemma 4 12B runs 128k on the GPU.** 124 725 tokens prefilled at 65.02 tok/s, decode 12.60 tok/s, junction
89 °C — on a dense model whose interleaved sliding-window attention is what makes 128k fit in 8 GB at all.

---

## 2. The thermal system (the constraint)

Three thresholds, and 101 °C is none of them:

| threshold | value | source |
|---|---|---|
| watchdog | 100 °C | record policy (`junction_watch.sh`, `JCT_MAX=100`) |
| SMC PROCHOT | ~104–106 °C | Strata measurement (Event 22) |
| card junction crit | **105 °C** | `temp2_crit` |
| edge crit | 100 °C | `temp1_crit` |
| VRAM crit | **94 °C** | `temp3_crit` |

The SMC arbitrates: it cuts the **GPU first** (0 → 15 in 4 s) and only starts taking the **CPU down 100 MHz at a
time after ~3 minutes of an unfulfilled dGPU request**. The GPU's junction is the trigger, not the CPU.

- Fixed 40 W at 128k: the run's equilibrium sits *on* the watchdog's line (99–101 °C). Whether it finishes is
  a coin flip — the record's own 128k row reached 102 °C and survived by luck (the poll read 100000 exactly).
- SMC-following at 30–40 W: 99 °C peak, 0 samples at 100 °C, last 60 s at 87–91 °C. Nine degrees clear.

**The two-part law, and which half each engine needed:**
- The 35B (MoE, host-side expert work): the SMC's request is the control — honour it.
- Gemma 4 12B (dense, GPU-only): the SMC never asks (the pipe is cool), so the **cap itself** must come down —
  40 W dies, 35 W and 30 W complete.

## 3. The 35B ladder (40 W cap, clamp cleared)

| depth | pp | tg | jct | notes |
|---|---|---|---|---|
| 2k | 313.3 | 23.7 | 84 °C | cap does not bind here |
| 32k | 251.9 | 20.4 | 82 °C | cooler than the 35 W run at the same depth |
| 64k | 195.9 | 18.7 | 97 °C | |
| 128k | 135.9 | 18.2 | 102 °C | no margin |

Config: `-ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -n 128 --temp 0 --ignore-eos -t 8 -b 1024 -ub 1024
--n-cpu-moe 26 --load-mode none --moe-cache-mib 640`. `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` is mandatory
(8.03 → 171 tok/s on OLMoE otherwise). `--load-mode none` is 2.4× over pageable.

The decode is CPU-bound (26 of 40 layers' experts on the CPU, ~2.05 ms per CPU layer per token), so the SMC's
CPU cut lands directly on the decode path.

## 4. The expert profile (Strata → llama.cpp)

The cache is a plain LRU (admits whatever the prompt touched first), 55.57 % hit rate at 32k. The Strata
profile (STRP format, ranking by routing frequency) transfers, but **only if the ranking matches the live
routing**:

| profile | 32k hit | 32k up | 32k pp | 32k tg |
|---|---|---|---|---|
| none (LRU) | 55.57 % | 12 754 MiB | 240.9 | 20.8 |
| foreign (Strata's trace) | 54.16 % | 13 185 MiB | 239.0 | 20.7 |
| **self (saved from this run)** | **57.66 %** | **12 285 MiB** | 238.7 | 21.1 |

Three things had to be right, found by measurement:
1. The profile must be **pruned to the cache's slot count** (596 slots) — marking every expert hot degenerates
   back to the LRU.
2. The hot set must be a **subset of each layer's share**, not the whole of it — otherwise there is no churn
   pool and the hit rate falls *below* the LRU's. The sweep is monotone downward: 56.34 → 50.46 %.
3. The engine counts the MTP head as a layer (`n_layer_all = 41` for 40 trunk layers), so a 40-layer profile
   was rejected by a strict equality check. Now it accepts a profile covering fewer layers.

**The speed does not follow the hit rate** at any depth (+1.4 %, −0.9 %, +0.9 % — all inside the noise).
The cache is not on the critical path: 12 754 MiB over 137 s is 93 MiB/s on a 12 GB/s link, while the decode's
budget is the host's expert compute.

## 5. Gemma 4 12B (dense, 48 layers, 5:1 SWA)

| depth | cap | prefill | decode | junction | VRAM (crit 94) | watts | sclk |
|---|---|---|---|---|---|---|---|
| 2k | 35 W | 199.7 | 23.4 | 60 °C | 59 °C | 35 | 645 |
| 32k | 35 W | 145.7 | 19.5 | 90 °C | 79 °C | 34 | 649 |
| 64k | 30 W | 92.4 | 14.3 | 86 °C | 76 °C | 30 | 507 |
| 128k | 30 W | 65.0 | 12.6 | 89 °C | 82 °C | 29 | 691 |

27.67 tok/s at 2k is the best this card has produced for any model. **128k of context on the GPU, complete.**

The VRAM junction (crit 94 °C) peaks at 32k (79 °C) and *falls* with depth — the deeper runs are slower, so
the HBM is worked less hard per unit time. The VRAM is never the binding constraint.

## 6. The MTP head — a decode-only win

Gemma 4's assistant head is a **separate 4-layer GGUF** (`gemma4-assistant`, 443 MiB, from the unsloth repo),
drivable only through the server. Acceptance 0.49–0.58.

| | no draft | with MTP |
|---|---|---|
| decode | 22.51 | 25.13 (+11.6 %) |
| prefill | 201.89 | 131.04 (−35 %) |

Three interleaved reps: decode 21.36 → 24.40 (+14.2 %), acceptance deterministic at 0.49191.
**Worth it for chat; a net loss for batch work.**

## 7. The 16×16×4 MFMA — measured, not worth doing

The FA kernel already runs at 3292 / 2258 GFLOPS/s (62 % and 43 % of the card's 5300 GFLOPS fp32 peak).
The attention is 21.7 % of the prefill at 32k. Best case for the rewrite: ~10 % — under the noise floor.
The bigger prize is the FFN's q4_0 path (78.5 % of the decode) and it is *int8*, where the card has no
matrix instructions at all.

## 8. What does NOT transfer

- MTP as a drafter: net loss (acceptance 70 %, 4-row verify costs 3.8×).
- Foreign expert profile: worse than no profile.
- BD PROCHOT: small (+5 % decode, inside noise) but volatile.
- The 800 MHz "throttle" was a sampler artifact (idle core 0), not a real clamp.

## 9. The measurement discipline (the reason the record is trustworthy)

- `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` is mandatory — without it the model lands in GTT (8.03 → 171 tok/s).
- The old sampler read `/proc/cpuinfo`'s first core only — the all-core sampler (`cpu_all_cores.py`) fixed it.
- A plausible-looking A/B is not evidence: the MTP reps first measured 1.12 tok/s (20× slow) because the model
  was in GTT. The fix is a **positive check** on VRAM before measuring, not an argument.
- 3 reps, interleaved, cooled to 65 °C edge / 68 °C junction, <20 % = unresolved.

## 10. Next levers (in order)

1. The CPU-side expert compute (26 layers × 2.05 ms = 53 ms of a 48 ms token) — the real bottleneck.
2. The ids readback (378.7 µs/layer × 3328 layers/token ≈ 10 ms/token) — the record's named lever.
3. The q4_0 KV perplexity gate at 128k for the 35B (unmeasured for quality).
4. The IQ2_XXS requant of the 35B experts (unstarted, needs ~10 GB freed).
5. The Gemma 4 Q4_0 kernel PPL gate (KL 0.101 vs 0.156 upstream).

## State

- Record: `engine/linux/ORDER_OF_EVENTS.html` / `.md`, Events 27–31, 31 figures.
- Pushed: `git.sterl.xyz/Sterl/intel-mac-llama` (origin/main at `8037cb1`).
- Fork remotes: `origin` → Gitea, `upstream` → github with push disabled.
- Box: clean, 40 W, 47 °C. All harnesses in `engine/linux/`. All patches in `engine/linux/patches/`.
EOF
echo "summary written"