# Outside-the-box ideas, round 1 (2026-12-05b, Qwen4-35B-A3B + Inkling-2-Mini)

Read-only analysis. Nothing was run on the GPU. Flags were checked against `llama-server --help` of
`~/llama.cpp-q4m` and `~/llama.cpp-q4d` (both have `-ot`, `--override-kv`, `--spec-draft-n-ubatch`,
`-ctkd/-ctvd`, `--spec-ngram-suffix-n-max`, `-kvu`, `-np`). Env vars and metadata keys were checked in the q4m source.
Tensor sizes come from the GGUF headers (parser: scratchpad `gguf_sizes.py`).

## Facts that drive the ideas

- **Qwen4 per layer:** trunk 33 MB, shared expert 3 MB, routed experts 230 MB (layers 0-23) or 262 MB (layers 24-39).
  - Each token reads only 8/256 of each expert tensor: ~7.2 MB per CPU layer.
  - The MTP block `blk.40` has **432 MB of Q8_0 routed experts**. It is loaded only with `draft-mtp` (`TENSOR_SKIP` otherwise).
  - `--n-cpu-moe` never covers it, so it sits in VRAM.
- **Inkling layout:** prelude 0-5, loop core 6-17 run 3 times, coda 18-23. That is 48 layer visits per token.
  - `loop.varying = False`, so at least 2 passes are required.
  - Expert tensors per layer range from 218 MB (layers 0-4) to 349-390 MB (layers 5, 9, 11, 17, 18, 19).
  - `--n-cpu-moe 4` frees 871 MB using 4 hand-offs per token.
- **Inkling INK rows (32k ctx):**

  | `--n-cpu-moe` | decode tok/s | prefill tok/s | VRAM MiB |
  |---|---|---|---|
  | 2 | 10-16 | 41-48 (spills) | 7939 |
  | 4 | 18.7-21.0 | 134-177 | 7969 |
  | 6 | 16.7-18.5 | 132-173 | 7478 |

  - Each extra CPU expert layer costs Inkling ~7 % of decode.
  - The junction averages 88-90 C in every row.
- **Vulkan op offload** (`ggml_backend_vk_device_offload_op`): a MUL_MAT_ID with **>= 32 tokens** (`GGML_OP_OFFLOAD_MIN_BATCH`, default 32) runs on the GPU.
  - Before it runs, the CPU-resident expert weights are copied over PCIe. For Qwen4 n24 that is ~5.5 GB per batch, ~0.85 s at Gen3 x8.
  - This hits every speculative verify batch of 32-65 tokens (ngram-suffix default n-max 64).
  - It also hits every short prompt tail, for example the last 100 tokens of a 2148-token prompt.
- **Thermals:** the GPU cap is locked at 50 W (`lact cli power-limit get`: range 50-50). OD is disabled (`OD_RANGE` is empty) and sclk has only 2 DPM states.
  - The LACT socket works without root (admin group `wheel`). Power profile `5 COMPUTE` exists.
  - `tuned-adm` has `mbp-quiet` (no turbo, EPP balance_power). The active profile is `mbp-balanced`.

---

## Ranked ideas (expected value / cost)

### 1. Stop uploading CPU experts for verify batches: `GGML_OP_OFFLOAD_MIN_BATCH=128`

- **Why it could win:**
  - Suffix and n-gram drafts verify 32-65 tokens at once. Each such batch triggers the full PCIe upload of all CPU-resident expert tensors: Qwen4 n24 ~5.5 GB (~0.85 s), Inkling n4 ~0.9 GB (~0.13 s).
  - On the CPU, a 64-token batch over 24 layers is ~77 GFLOP of IQ2 work, roughly 0.2-0.4 s on 8 AVX2 cores. That is faster than the upload.
  - This fits the DEN finding that verify batches of 16-64 tokens are limited by the CPU expert layers.
  - It also speeds up chat follow-ups (32-127 new tokens after a cached prefix) and prompt tails.
- **What it does not touch:**
  - Prefill ubatches of 2048 still offload (128 <= 2048).
  - MTP and DFlash2 verify batches (<= 6 tokens) never offloaded.
- **Expected:**
  - Suffix and ngram-mod edit throughput +30-100 % on Qwen4 (40-65 -> 60-100 tok/s), if the upload is the cost.
  - 2k prefill +5-15 % from the tail.
  - Small for Inkling.
- **Quality risk:** none. Same math, different device.
- **Cheap test** (q4d has the suffix drafter; interleave to beat heat):
  ```python
  def stage_OMB():
      for mb in ('32', '128', '32', '128', '1024'):
          spec_run(('suffix',), 'upd', ncmoe=24, env={'GGML_OP_OFFLOAD_MIN_BATCH': mb}, label=f'_omb{mb}')
          q4('OMB', f'OMB_upd_{mb}_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=2048,
             reqs=[('2k', P('p2k'), 64, 2)], env={'GGML_OP_OFFLOAD_MIN_BATCH': mb})
  ```
  - Raw command: `GGML_OP_OFFLOAD_MIN_BATCH=128 GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 GGML_VK_VISIBLE_DEVICES=1 ~/llama.cpp-q4d/build/bin/llama-server -m ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf -ngl 99 --n-cpu-moe 24 -fa 1 -ctk q4_0 -ctv q4_0 -c 32768 -b 2048 -ub 2048 -t 8 -np 1 --load-mode none --jinja --spec-type ngram-suffix`
  - Secondary check: `--spec-ngram-suffix-n-max 31` at the default threshold. That keeps verifies under 32 the other way.

### 2. Inkling with 2 loop passes instead of 3: `--override-kv inkling2_loop.loop.count=int:2`

- **Why it could win:**
  - Inkling is GPU-bound, and 36 of its 48 layer visits per token are the loop core.
  - With 2 passes there are 36 visits (-25 %) and 12 fewer KV/conv cache slots. Decode and prefill both scale with visits.
  - The freed VRAM may allow `--n-cpu-moe 2` without spilling, which stacks another ~+7 %.
  - The loader accepts the change: it is a scalar key read by `ml.get_key` with override support, and a fixed loop needs >= 2 passes.
- **Expected:** decode +25-35 % (~20 -> 25-27 tok/s), prefill +25-30 %.
- **Quality risk: high, but measurable.** The model was trained for 3 passes; the controls/gates are pass-aware.
  - Gate it on perplexity on the three corpora, the code check, and a side-by-side chat read.
  - Accept it only if prose perplexity rises < ~5 % and code stays 6/6.
  - Not compatible with the DSpark drafter: `dflash.target_layers = [5, 23, 41, 48]` assumes 48 visits.
- **Cheap test:**
  ```python
  OV2 = ['--override-kv', 'inkling2_loop.loop.count=int:2']
  def stage_LOOP():
      for n in (4, 2):
          q4('LOOP', f'LOOP_upm_n{n}_l2_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=n, ub=1024, ctx=32768, reqs=RD + R28, extra=OV2)
      ppl3('LOOPQ', 'LOOPQ_upm_n4_l2', 'upm', 4, q='ink', extra=OV2); codecheck('LOOPQ_upm_n4_l2_code', 'upm', 4, q='ink', extra=OV2)
  ```
  - Compare against INK n4 and INKQ (3 passes).

### 3. Put the MTP block's 432 MB of experts on the CPU: `-ot 'blk\.40\.ffn_(gate|up|down)_exps=CPU'`

- **Why it could win:**
  - With `draft-mtp`, `blk.40` loads 432 MB of Q8_0 routed experts into VRAM. That is why MTP runs needed n25 at 32k.
  - Each draft token reads only 8/256 of them (~13.5 MB, ~1 ms on the CPU, one extra hand-off per draft).
  - Freeing 432 MB buys back ~2 GPU expert layers (n25 -> n23). It should also let MTP run at 131k with n24 and `-ub 2048`, which section 10 lists as unmeasured.
- **Expected:** +3-6 % on MTP chat, plus MTP at long context. The DFlash2 path is unaffected.
- **Quality risk:** none.
- **Cheap test:**
  ```python
  SPEC_CFG['mtp2ot'] = SPEC_CFG['mtp2'] + ['-ot', r'blk\.40\.ffn_(gate|up|down)_exps=CPU']
  def stage_MTPOT():
      spec_run(('mtp2',), 'upd', ncmoe=25); spec_run(('mtp2ot',), 'upd', ncmoe=23); spec_run(('mtp2ot',), 'upd', ncmoe=22)
      q4('MTPOT', 'MTPOT_131k_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=2048, reqs=R28, extra=['--jinja'] + SPEC_CFG['mtp2ot'])
  ```
  - Check the VRAM column first. Stop at the first configuration that exceeds ~8000 MiB.

### 4. Choose CPU expert layers by tensor size, not by position (fewer hand-offs for the same VRAM)

- **Why it could win:** each CPU expert layer costs a GPU -> CPU -> GPU round trip per token, worth ~7 % per layer on Inkling. `--n-cpu-moe N` always picks the smallest tensors (layers 0..N-1).
- **Inkling:**
  - Layers 5, 18 and 19 (prelude/coda, run once each) hold 1088 MB of experts. That is 3 hand-offs for 217 MB *more* VRAM than n4 frees with 4 hand-offs.
  - Never pick loop-core layers 6-17: each would cost 3 hand-offs per token.
- **Qwen4:**
  - Layers 18-39 (22 layers, 5572 MB) free the same VRAM as n24 (24 x 230 = 5520 MB) with 2 fewer hand-offs.
  - CPU bytes read per token rise only ~1 %.
- **Expected:**
  - Inkling +5-8 % decode, plus headroom for 64k or q8_0 KV.
  - Qwen4 +2-4 % (at ~0.6 ms per hand-off).
- **Quality risk:** none.
- **Cheap test:**
  ```python
  def stage_OTL():
      q4('OTL', 'OTL_ink_5_18_19', eng='upm', q='ink', ncmoe=0, ub=1024, ctx=32768, reqs=RD + R28, extra=['-ot', r'blk\.(5|18|19)\.ffn_(gate_up|down)_exps=CPU'])
      q4('OTL', 'OTL_ink_18_19',   eng='upm', q='ink', ncmoe=0, ub=1024, ctx=16384, reqs=RD + R28, extra=['-ot', r'blk\.(18|19)\.ffn_(gate_up|down)_exps=CPU'])
      q4('OTL', 'OTL_ink_n4_ref',  eng='upm', q='ink', ncmoe=4, ub=1024, ctx=32768, reqs=RD + R28)
      q4('OTL', 'OTL_q4_18_39',    eng='upm', ncmoe=0, ub=2048, reqs=RD + R28, extra=['-ot', r'blk\.(1[89]|[23][0-9])\.ffn_(gate|up|down)_exps=CPU'])
      q4('OTL', 'OTL_q4_n24_ref',  eng='upm', ncmoe=24, ub=2048, reqs=RD + R28)
  ```
  - The 2-layer Inkling variant (739 MB) probably spills at 32k. Watch the VRAM and prefill columns; a spill shows as prefill < 60.
- **If 2 and 4 both win, combine them:** with 2 loop passes, try `blk\.(18|19)` alone.

### 5. Use 6 routed experts instead of 8 (`expert_used_count` override)

- **Why it could win:**
  - Qwen4's CPU expert time (~11-12 ms of compute per token at n24) scales with k. GPU expert GEMVs shrink too, and fusion is unaffected.
  - Inkling reads ~790 MB of experts per token across its 48 visits, so a smaller k cuts that by 25 %.
  - The key is a scalar read through `get_key_or_arr`, so the override applies to every layer.
- **Expected:** Qwen4 +5-8 % decode and more for verify batches; Inkling +3-6 %.
- **Quality risk:** moderate. Top-8 -> top-6 typically costs +1-4 % perplexity on Qwen-style MoE with normalized top-k. Gate it on ppl3 + codecheck.
- **Cheap test:**
  - Qwen4: `extra=['--override-kv', 'qwen4exp.expert_used_count=int:6']`, n24, ub 2048, reqs `RD + R28`, then `ppl3(..., extra=same)` + `codecheck`.
  - Inkling: `'inkling2_loop.expert_used_count=int:6'`, n4.
  - Also try `=int:7` if 6 costs too much.

### 6. Serve two requests at once (`-np 2 -kvu`): use the idle half of a dispatch-bound GPU

- **Why it could win:**
  - Qwen4 decode is ~2,270 fixed-cost dispatches plus 25 hand-offs per step. A second sequence in the same step adds GEMV columns, not dispatches.
  - The CPU experts grow to up to 16 distinct experts per layer, but they are ~11 ms of the 55-66 ms step.
  - The assistant app can run a background summary next to chat, or agents can run two sub-tasks.
- **Expected:** aggregate +60-80 % for 2 streams, with each stream ~10-15 % slower. Single-stream latency does not improve.
- **Quality risk:** none.
- **Cheap test:**
  ```bash
  ~/llama.cpp-q4m/build/bin/llama-server -m $Q4 -ngl 99 --n-cpu-moe 24 -fa 1 -ctk q4_0 -ctv q4_0 -c 65536 -kvu -np 2 -b 2048 -ub 2048 -t 8 --load-mode none --port 8091 &
  for f in d2k_a d2k_b; do jq -Rs '{prompt:., n_predict:256, temperature:0, cache_prompt:false}' harness/$f.txt | \
    curl -s localhost:8091/completion -d @- | jq '.timings.predicted_per_second' & done; wait
  ```
  - Sum the two rates and compare with `-np 1` on the same prompts run back-to-back.

### 7. Cool the shared heatpipe from the CPU side: `tuned-adm profile mbp-quiet`

- **Why it could win:**
  - The CPU (35 W PL1) and GPU share heatpipes.
  - Decode keeps 6.2-6.7 CPU cores busy. Every number from 8k up is set by governor pauses at 88 C.
  - No turbo and EPP balance_power should cut CPU package power roughly in half. Earlier thread-count tests (fewer threads) did not lower the clock, so they could not show this.
  - CPU experts are only ~11 ms of the step, so a slower CPU costs little.
- **Expected:**
  - Neutral to -7 % on cool short requests.
  - +10-25 % on sustained 8k-32k runs, if paused seconds drop.
- **Quality risk:** none.
- **Cheap test:**
  - `tuned-adm profile mbp-quiet`, then run stage `CLK`'s `run('auto')` (RD + 2k + 8k, telemetry on). Then `tuned-adm profile mbp-balanced` and repeat.
  - Read paused_s, jct_avg and tok/s.
  - Also try it combined with perf level high: does the quiet CPU let the high-clock GPU stay under 88 C?
  - tuned switches go through polkit (`com.redhat.tuned.switch_profile`). If it prompts, it needs the user.

### 8. GPU power profile COMPUTE instead of perf level high

- **Why it could win:**
  - Perf high's +10-40 % suggests the decode loop's GPU idle gaps (CPU expert phases) let the clocks ramp down.
  - The COMPUTE profile changes the ramp heuristics (minimum active frequency, booster) while keeping auto DPM. It may hold clocks through the gaps with less heat than pinning them.
- **Expected:** between auto and high on short runs, and possibly better than high on long runs (fewer pauses).
- **Quality risk:** none.
- **Cheap test** (LACT socket, no root, reuses `stages.py` helpers):
  ```python
  def stage_CMP():
      try:
          lact('set_performance_level', {'id': GPU_ID, 'performance_level': 'manual'}); confirm()
          lact('set_power_profile_mode', {'id': GPU_ID, 'index': 5, 'custom_heuristics': []}); confirm()
          q4('CMP', 'CMP_compute', eng='upm', ncmoe=24, ub=2048, reqs=RD + R28, prep=tele('CMP_compute'))
      finally:
          restore_gpu()
      q4('CMP', 'CMP_auto', eng='upm', ncmoe=24, ub=2048, reqs=RD + R28)
  ```

### 9. Shrink the drafter's VRAM so DFlash2 runs at n25 instead of n26

- **Why it could win:**
  - DFlash2 drafts blocks of 8, but its context inherits `-ub 1024` (compute buffer) and f16 KV.
  - Trimming both may return the ~230 MB that one expert layer needs, which is worth ~3 %.
- **Expected:** +2-4 % on the best chat drafter.
- **Quality risk:** none for n-ubatch. Draft KV q8_0 only changes acceptance, never output.
- **Cheap test:** `SPEC_CFG['df5p6s'] = SPEC_CFG['df5p6'] + ['--spec-draft-n-ubatch', '16', '-ctkd', 'q8_0', '-ctvd', 'q8_0']`.
  - Run `spec_run(('df5p6s',), 'upd', ncmoe=25)` against `spec_run(('df5p6',), 'upd', ncmoe=26)`, and check VRAM.

### 10. A contiguous CPU block (`-ngl` below the layer count) instead of 24 interleaved hand-offs (low prior, cheap)

- **Why it could win:** layers 0-7 fully on the CPU would cost 8 x (33 MB trunk + 7 MB experts) of CPU reads, ~10-12 ms per token. In exchange:
  - 8 x ~57 GPU dispatches disappear: 3.6 ms at ~8 us each.
  - 16 hand-offs become 1. The other CPU-expert layers 8-23 still hand off, so it is a partial win.
  - The hyper-connection ops are sub-microsecond on the CPU.
- **Expected:** -5 % to +5 %. The math says roughly break-even, but the dispatch cost on RDNA1 is the uncertain term.
- **Quality risk:** none.
- **Cheap test:** `extra=['-ngl', '33']` (args() puts `-ngl 99` first; the later flag wins in llama's parser, but put it in `args()` if not). Use n24, ctx 32768, reqs `RD + R28`.
  - Confirm in the log that layers 0-7 report on the CPU.

---

## Considered and rejected

| idea | why not |
|---|---|
| DFlash2 / DSpark drafter on the CPU (`-devd none`) to free VRAM | It frees 431-504 MB (2 expert layers, ~2 ms/token), but the CPU reads the whole drafter each round (~15-20 ms vs ~3-5 ms on the GPU). Net loss. |
| CPU drafting concurrently with GPU verify | llama-server's speculative loop is sequential, so this needs code. Ideas 1 and 6 harvest the same idle capacity. |
| Hot-expert pinning from routing stats | `-ot` is per tensor, and all 256 experts of a layer are one tensor. Needs GGUF surgery or code. The upstream `--moe-cache-mib` attempt already lost. |
| Attention/GDN on the CPU, experts on the GPU (full inversion) | Trunk is only 1.3 GB, but all experts are 9.6 GB and cannot fit in VRAM. Idea 10 is the partial version. |
| Mixed HIP + Vulkan, or an RPC split | One GPU: two drivers would fight over 8 GB, and no `rpc-server` is built. RPC only helps with a second device. |
| Lower `qwen4exp.attention.indexer.top_k` (2048) | It only matters past 2k context. The long-context prefill drop is mostly the indexer scoring pass, which top_k does not shrink. |
| Requantize Qwen4 `output.weight` (398 MB) lower | ~1 ms/token, but it needs a full 13 GB requant with 4.6 GB of disk free. |
