# Dynamic memory on the 35B-A3B box: what is runtime-adaptive, what it is worth, and where the wall is

Status: complete enough to decide. `dy5`-`dy8` measured; engine `/home/sterl/llama.cpp-dyn` (branch `dynamic-moe`,
spike patch uncommitted, base `4652cdcdc`).
Model: Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS (`qwen35moe`, hybrid), 40 layers + 1 nextn, `full_attention_interval=4`,
`head_count_kv=2`, `key_length=value_length=256` -> `n_embd_k_gqa = n_embd_v_gqa = 512`.

---

## 0. Recommendation

**Do not build the dynamic-moe patch.** Measured against the *right* static comparator it is worth **~2-3%**, and
it carries a reproducible pathological state (section 5).

**The win is three launch-time decisions, worth ~20% total, requiring no runtime machinery:**

> **`-c 16384` + `-ub 1024` + arena sized one 128 MiB step *below* the VRAM wall.**

| config | pp tok/s | decode tok/s | total (2k + 512) |
|---|---|---|---|
| today: 128k, ub256, arena 1280 | 163 | 26.8 | 31.3 - 31.9 s |
| 16k, ub256, arena 1920 | 163 | 30.1 | 29.4 s |
| 16k, ub512, arena 1280 | 247 | 26.8 | 27.2 - 27.4 s |
| **16k, ub1024, arena 1280 (static)** | **340** | **26.2** | **25.5 - 25.8 s** |
| 16k, dyn-moe, arena 1920 | 324 | 29.7 | 24.7 - 25.4 s |

---

## 1. The load-time memory map (128k ctx, q4_0 KV, ncm=26)

| item | MiB | runtime-movable? |
|---|---|---|
| GPU model weights | 5573.8 | no |
| host expert weights | 7521.9 | no (and GTT-capped) |
| KV cache (128k) | 720.0 | realloc+migrate only |
| KV cache (16k) | 90.0 | " |
| recurrent/SSM state | 62.8 | realloc only |
| compute buffer | 296 (ub256) / 1002 (ub1024) | yes (done) |
| MoE arena (VRAM mirror) | 1279 - 1919 | rebuild only |

Only 10 of 40 layers carry attention, so the KV is cheap in bytes. The expert pool dominates: 7522 MiB host +
5574 MiB GPU.

---

## 2. The three laws, from the measurements

All rows: 2k prompt + 512 gen, ncm 26, q4_0 KV, one binary (`bin_sha` constant), `mclk 770` (healthy DPM),
upload = cumulative `uploaded`/511 MiB per decode token.

| arm | ctx | arena | ub pf/dec | mode | hit | upload | pp | decode | vram |
|---|---|---|---|---|---|---|---|---|---|
| `dy6.g` | 16k | 1920 | 256/256 | static | 83.87% | 36.05 | 163.3 | 30.07 / 30.31 | 7989 |
| `dy5.b` | 16k | 1920 | 1024/256 | dyn | 80.74% | 42.89 | 323.9 | 29.96 / 29.50 | 7985 |
| `dy3.a` | 128k | 1280 | 256/256 | static | 73.07% | 60.17 | 163.5 | 26.79 / 26.80 | 8025 |
| `dy7.a` | 16k | 1280 | 256/256 | static | 73.07% | 60.17 | 163.8 | 26.39 / 26.90 | 7349 |
| `dy7.c` | 16k | 1280 | 1024/1024 | static | 70.25% | 66.48 | 339.8 | 26.03 / 26.47 | 8104 |
| `dy7.b` | 16k | 1280 | 512/512 | static | 72.13% | 62.27 | 246.8 | 26.76 / 27.14 | 7601 |
| `dy6.i` | 128k | 1280 | 1024/256 | dyn | 70.50% | 65.67 | 312.0 | 25.78 / 25.76 | 8021 |
| `dy4.e` | 128k | 1024 | 512/512 | static | 67.25% | 73.20 | 246.2 | 25.44 / 25.21 | 7976 |
| `dy8.b` | 16k | **1408** | 1024/1024 | static | 72.40% | 61.68 | 310.6 | 24.41 / 24.33 | **8167** |
| `dy8.a` | 16k | **1344** | 1024/1024 | static | 71.43% | 63.86 | 339.1 | 23.93 / 24.20 | **8167** |
| `dy6.e` | 16k | 1408 | 1024/1024 | static | 72.40% | 61.68 | 288.2 | 23.00 / 24.24 | 8167 |
| `dy3.d` | 128k | 768 | 1024/1024 | static | 59.62% | 90.24 | 339.5 | 21.19 / 22.32 | 8167 |

### Law 1 -- decode rate is set by the arena, via the PCIe expert upload

`decode_ms ~= 24 ms compute + upload_MiB_per_tok / 4.65 GB/s`. Fit on the healthy rows:
`dy5.b` 33.7/33.7, `dy5.a` 38.1/38.1, `dy4.e` 39.3/39.3, `dy3.d` 44.0/46.0.
Each 100 MiB of arena buys ~0.016 hit-points ~= **+2.3% decode**. A perfect arena would cap at **~42 tok/s** --
that is the entire headroom available to any memory reshaping. Expert upload is still **27% of decode at 80.7% hit**.

### Law 2 -- prefill rate is set by `ub`, and at a *fixed arena* a bigger `ub` is free

`dy7.a/b/c` hold ctx 16k and arena 1280 and vary only `ub`:

| ub | pp | decode |
|---|---|---|
| 256 | 163.8 | 26.39 / 26.90 |
| 512 | 246.8 | 26.76 / 27.14 |
| 1024 | 339.8 | 26.03 / 26.47 |

Decode is flat (26.0-27.1); prefill doubles. So the "ub vs arena" tension is **not** intrinsic to `ub` -- it only
appears when the arena is sized to fill the budget (a bigger `ub` grows the compute buffer and forces a smaller
arena).

### Law 3 -- the context size affects nothing directly; only through the arena it permits

At arena 1280, `dy3.a` (ctx **128k**) and `dy7.a` (ctx **16k**) both report **73.07% hit / 30747.94 MiB
uploaded**, and decode within noise (26.79/26.80 vs 26.39/26.90). Independently, the dyn arms `dy5.a` (128k) and
`dy6.h` (16k) both report **70.50% / 33556.44 MiB**. So `dy5.a -> dy5.b`'s +14.7% is the arena (1280 -> 1920),
proven by identical counters; the smaller context only *frees* the VRAM that lets the arena grow.

---

## 3. The VRAM ceiling is a trap -- and `plan.py --max-arena` walks into it

`dy8.a` (arena 1344) and `dy8.b` (arena 1408) both land at a sampled peak of **exactly 8167 MiB**, and decode at
**23.9 / 24.4** -- *slower* than `dy7.c` (arena **1280**, peak **8104**) at **26.0 / 26.5**, despite `dy7.c`
uploading **more** (66.5 vs 61.7 MiB/tok). More arena, better hit rate, worse result: the last ~128 MiB of arena
costs more than it buys.

Corroboration: `dy2.c` is one config measured twice with the same arena (128k, arena 1280, ub256, dyn) --
`vram_peak` 7968 -> 26.56 tok/s, `vram_peak` 8150 -> 24.47 tok/s. And every 8167 row in the table
(`dy2.d`, `dy3.d`, `dy6.e`, `dy8.a`, `dy8.b`) decodes at 21.2-24.4, while every row at <=8104 decodes at 26.0+.

**Rule: cap the arena ~100 MiB below the wall** (one 128 MiB arena step, which is what `plan.py`'s
`WALL_MARGIN` is). `plan.py --max-arena` used to do the opposite -- it fills to 8167 by
construction -- so its recommended frontier points (`ub1024/arena768` at 128k, `ub1024/arena1408` at 16k) are
exactly the slow rows. `plan.py` does refuse arena 2048 at 16k (`dy8.c`: "REFUSE: VRAM over budget by 110 MiB"),
so the absolute gate is right; it just has no notion that sitting *at* the gate is 8-12% slower.

---

## 4. Axis-by-axis verdict

| axis | verdict |
|---|---|
| **context length** | REAL (+12-15% decode) but **redundant**: achievable statically by choosing `-c`, and the dyn patch adds only ~2-3% on top. |
| **MoE-on-CPU (`ncm`)** | **BLOCKED**. `ncm=30` -> host experts 8618 MiB vs a **7933 MiB GTT cap** -> `radv/amdgpu: Not enough memory for command submission` -> device lost. `ncm=26` already sits at 7522/7933 (~290 MiB headroom). Also placement is immutable: it *is* the tensor's backend buffer (`llama-model-loader.cpp:1236-1266`, `:1329/:1364`), read back via `llama_model::dev_layer` (`llama-model.cpp:2663`); no relocation API. |
| **KV cache type** | same code path as context growth (`kv_size = cparams.n_ctx_seq`, `llama-kv-cache.cpp:144`, `:233-234`; no resize/defrag in this fork; migrate via `state_write`/`state_read`, `:2259`/`:2556`). q4_0 is already the floor. |
| **`n_ubatch` / `n_batch`** | already adaptive (the spike; `n_batch` not in `allow_reuse`, `llama-graph.h:835-865`). |

---

## 5. Defects found

1. **The dyn patch has a reproducible pathological state.** (16k, arena 1280, dyn) decodes at **11.5 tok/s, five
   identical reps** (`dy6.d.r1/r2`, `dy6.h.r1/r2/r3`: 11.58, 11.63, 11.58, 11.51, 11.56), `vram_peak` 7103,
   `mclk` 680/316. The byte-identical **static** config (`dy7.a`) decodes at **26.4-26.9** with `vram_peak` 7349,
   `mclk` 770. Same ctx/arena/ub/ncm; only `LLAMA_DYN_MOE` differs. Not a footprint effect (my earlier guess) --
   specific to the dyn path. **Blocker.**
2. ~~**`plan.py`'s GTT gate is broken.** It prints the overflow and still returns PASS:
   `GTT 8740 / 7933 (free -807)` -> `PASS`. `inner_dyn.sh`'s pre-flight then launches a config that device-loses.~~
   **Fixed 2026-10-18.** `verdict()` now carries the GTT rule beside the VRAM one (both refuse, exit 3), so
   `--csv` returns `refuse` and `--max-arena`/the summary table mark it. Retrodicts **0/55** on
   `results_dyn.csv` -- including both `dy5.c` reps (ncm 30) and `dy8.c` (arena 2048) -- while the chain
   it was calibrated on (`results.csv` + `p35.csv`) is unchanged at 4/29, with no observed row newly
   misclassified. `ncm 27` still passes and warns (+15 MiB).
   Separately, `--max-arena` now answers `ceiling - WALL_MARGIN (128 MiB)` instead of the ceiling: the
   recommended points it used to print (`ub1024/arena1408` at 16k) *were* the slow rows. `--wall-margin 0`
   reproduces the raw table. Tests: `telemetry/tests/test_max_arena.sh` (22 checks).
3. ~~**A device-lost poisons subsequent rows** in a chain (mclk stuck low). `run_dyn.sh` should abort or cool down.~~
   **Fixed 2026-10-18.** `run4.sh`/`run_dyn.sh` now read the row back and `CHAIN_ABORT` on
   device-lost/OOM/assertion instead of measuring the next row on a poisoned card.
4. ~~**The clamp discriminator misses the DPM trap.** `status_flags` keys on `samp_ms_per_tok` (~0.5 fast / ~2.1
   slow); the trapped rows read ~0.58 and pass as `OK`.~~ **Fixed 2026-10-18.** `status_flags` takes the
   decode-phase `mclk_state` (`smp_mclk_state`, sampler channel 12) and appends `/DPM_LOW(<mhz>)` below 700 MHz.
   Verified on the stored traces: `dy7.a/c`, `dy8.b`, `dy3.a`, `dy6.g` -> 770 -> `OK`; `dy6.d.r1/r2`,
   `dy6.h.r1`, `dy5.c.r1` -> 680/316 -> flagged.

---

## 6. Correctness

Generated-token hashes (greedy, temp 0):

```
dy5.a.r1  dy5.a.r2   128k, arena 1280, dyn           a0bb7eeae89c5fbf
dy5.b.r1  dy5.b.r2    16k, arena 1920, dyn           a0bb7eeae89c5fbf
dy6.e.r1              16k, arena 1408, static ub1024 a0bb7eeae89c5fbf
dy6.g.r1  dy6.g.r2    16k, arena 1920, static ub256  a4e10b17a28662df
dy3.a.r1             128k, arena 1280, static ub256  a4e10b17a28662df
```

Exactly two output groups, separated by **prefill ubatch** (1024 vs 256 -> different reduction order).
Output is **invariant to arena size, context size, and every dynamic phase switch**, and reproducible across reps.
The dynamic arm lands bit-exactly in its prefill-ub group. The MoE-cache path is not bit-transparent to the
*non-cache* path (`dy2.b`, arena 0, differs by one token) -- pre-existing, noted for the record.

---

## 7. Where the wall is

At 16k: model 5574 + KV 90 + RS 63 + compute 296 = 6023; ceiling 8167, so the arena can be ~2100 but the useful
maximum is ~1280-1500 (section 3). Every lever beyond that is closed: no free VRAM, no GTT (~290 MiB), KV nearly
exhausted (16k frees 90 MiB over 4k), decode compute already 296 MiB. 100% hit (~42 tok/s) is unreachable without
freeing model weights.

---

## 8. What to do instead

1. **Launcher (`plan.py` / `common/fit.cpp:616-730`, which already auto-fits CPU-MoE):** pick `{ctx, ub, arena}`
   from the workload and probed VRAM, with **arena capped 128 MiB below the wall** and the **largest `ub`** that
   still leaves that arena. That is the ~20%.
2. **`plan.py`'s GTT gate and the arena frontier -- done 2026-10-18.** The gate refuses on GTT
   (`verdict()`), and `--max-arena`/`arena=auto` answer the *frontier* (ceiling - 128 MiB), which at
   16k/`ub1024`/n26 lands on the best measured row. `--wall-margin 0` keeps the raw ceiling for the
   handoff table. No warning is emitted for the wall itself: the planner's VRAM error inside one shape
   (~+-130 MiB) is as large as the good/bad separation, so a prediction-based warning would be noise.
3. **Harness -- done 2026-10-18.** `run4.sh`/`run_dyn.sh` abort the chain on device-lost; the status column
   now carries `/DPM_LOW(<mhz>)` beside `/CPU_THROTTLED`, so the clamp can no longer hide behind a fast
   sampling time.
4. **Do not build the dyn-moe patch** until (a) it beats the correct static comparator by more than noise and
   (b) the 11.5 tok/s state is explained. The cheap-switch work (`llama_moe_cache::resize`, no full re-reserve)
   is only worth starting if (a) becomes true.

---

## 9. Data provenance

`~/lin_work/arena_ctx/results_dyn.csv` (`dy`..`dy8`), logs in `logs/<tag>.log`, per-row budget projections in
`logs/<tag>.plan`. Specs: `specs_dyn_switch{,2..9}.txt`. All GPU runs under `gpu.sh` (flock + 65 C cool gate),
`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, one process at a time.
