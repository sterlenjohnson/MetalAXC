# Raw measurements

The brought-back CSVs behind the claims in [`../README.md`](../README.md), [`../../RESULTS.md`](../../RESULTS.md)
and the three `../linux-*.svg` charts. The scripts write to `$HOME/lin_work`; these are copies of the
runs quoted in the docs. The two `post_switch*` / `draft_35b` files are the exception — they were
taken **after**. Everything else predates the two changes of 2026-10-16 evening:

- the **GPU-mode switch** that cut the desktop's VRAM from ~1.0–1.4 GB first to ~350–485 MiB and
  then to a steady **91 MiB** (panel lit, idle), and
- the **`t2fan-gpu` fan fix** — until 15:19 the fans followed only the CPU and the GPU sat at 95–98 °C.

So they are the pre-switch record. Fit-limited rows (the 35B's `--n-cpu-moe`, the long-context limits,
the 27B's `-ub`) are worth re-measuring; see `../post_switch_queue.sh`.

| File | Produced by | Backs |
|---|---|---|
| `threads35_248.csv` | `../threads_35b.sh`, default `THREADS="2 4 8"` | The 35B thread curve, interleaved ×3 with cooldown: **11.43 / 14.51 / 18.70** tg64 at `-t 2 / 4 / 8`. Replaces the one-ascending-pass numbers behind the old "2 is fine" claim — see the caveat below. |
| `threads35_7_8_14.csv` | `../threads_35b.sh` with `THREADS="8 7 14"` | The probes above `-t 8`: **18.70 / 18.02 / 18.89** — leaving a physical core (7) or two SMT threads (14) free buys nothing inside the ±6% within-setting spread. |
| `moe_cache_35b.csv` | `../moe_cache_35b.sh` | The 2026-10-17 `--cpu-moe` vs `--cpu-moe --moe-cache-mib 3072` A/B at `-t 8`. Only the two `-t 8` rows are valid: the `-t 2` baseline died `vk::DeviceLostError`, kernel-side `amdgpu … Not enough memory for command submission!` + `amdgpu_vm_validate() failed`. |
| `iq2xxs_ab.csv` | `../iq2xxs_ab.sh`, with `../patches/iq2xxs_mmvq_rejected.patch` applied | The IQ2_XXS int8 MMVQ dense-path A/B, 12 interleaved cooled runs: `-t 8` 97.82 ON vs 101.04 OFF, `-t 2` 98.73 vs 102.25 — a ~3% **loss** both ways. The prototype's MoE/`MUL_MAT_ID` half is still unmeasured. |
| `profile_ops_24b.csv`, `profile_ops_35b.csv` | `GGML_VK_PERF_LOGGER=1 llama-bench ... -p 0 -n 128`, reduced by `../profile_ops.py` | The per-token op tables of `../KERNEL_NOTES.md` section 7: which types have no int8 mat-vec, and how much of each model's GPU time the elementwise glue holds. Columns are per token, averaged over the log's 129 steps. |
| `suite_r1.csv` | the suite protocol (`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2`), r=1 | The OLMoE / LFM2.5-8B / Ornith rows of the Linux side of the speed chart |
| `suite_r3.csv` | same, `-r 3` | The thermal-instability note: OLMoE reads 1341 ± 230 because `-r 3` back-to-back soaks the card |
| `p021_ab.csv` | `GGML_VK_DISABLE_P021_MR` A/B, OLMoE decode at depth | The `linux` (upstream) and `linux_fix` (heads-first) series of `linux-context-crash.svg`; the 2.2–3.0× gain |
| `p021_ab_models.csv` | same A/B, LFM2.5-8B, r=1 | Superseded by the r=3 file below; kept because it is what first showed the 2048 step (81 vs 111) |
| `p021_ab_models_r3.csv` | same A/B, interleaved r=3 | The "flat inside the noise for LFM2.5-8B and Ornith" claim |
| `ctx_curve_linux.csv` | `../ctx_curve_linux.sh` | `CTX_PREFILL` and `CTX_VRAM` in `../plot_linux_vs_macos.py` — the prefill-vs-depth panel and the 16k fit analysis |
| `ctx_sweep_linux.sh` output (`ctx_sweep_linux.csv`) | `../ctx_sweep_linux.sh` | The 16k/32k `FIT-FAIL` rows and the parser-bug story |
| `fa_curve_linux.csv` | `../fa_curve.sh` | The FA-at-depth table in `../README.md` and the FA series of the context chart |
| `arena_ctx_35b.csv` | `../run5.sh` + `../inner5.sh` (telemetry v4; live copy `~/lin_work/arena_ctx/results4.csv`) | The 35B expert-arena and long-context rows: `cl.*` (arena/ub/depth sweeps), `sy.*` (one-sync and CPU-throttle interleaved A/B) and `kv64.*`/`kv128.*` (64k/128k at k8-v4 and q4-v4). Backs `../arena/RESULTS.md` and `../LONG_CONTEXT.md` §6. Every row carries the sampler columns and the `plan.py` projection; `samp_ms_per_tok > 1.0` is the CPU-throttle flag. |
| `long_context/` | `../finish_campaign.sh` (2026-10-17 run, live copy `~/lin_work/finish_campaign/`) | The FA end-to-end A/B (`e2e.*`), Ornith on-GPU depth (`depth.*`), FA and KV-quantity perplexity (`ppl.*`), and the capacity matrix including the fresh-process re-checks (`cap.*`). Backs `../LONG_CONTEXT.md` §2/§3/§5/§7. |
| `moe35_sweep.csv` | `../moe_place_35b.sh`, and `../threads_35b.sh` as it stood then | The expert-placement rows, plus the 35B thread row from the one-ascending-pass attempt. That thread row is **superseded** by `threads35_248.csv` and `threads35_7_8_14.csv` — the pass had the curve inverted. |
| `mtp_test.csv` | `../mtp_test.sh` | The Qwen3.5-4B MTP result (+28%) in `../README.md` |
| `mtp_35b.csv` | `../mtp_35b.sh` | The 35B MTP loss (−25% to −34%) |
| `bonsai27.csv`, `bonsai27_fit.csv` | `../bonsai27.sh`, `../bonsai27_fit.sh` | The Ternary Bonsai 27B result and the `-ub`/`-ngl` fit sweep |
| `post_switch_results.csv` | `../post_switch_queue.sh D A B`, then `C E F G H` | The post-fan 27B `-ub` result, the post-switch 35B `--n-cpu-moe` sweep, the LFM2.5-24B perplexity recheck; then 32k fit (C), env switches (E), Bonsai 1.7B/4B vs macOS (F), GPT-OSS 20B vs macOS (G), q4_0 vs q8_0 KV at depth (H). Rows carry the built llama.cpp sha. |
| `draft_35b.csv` | `../draft_35b.sh` | The external-draft-model result (matrix + interleaved A/B): the loss on the dGPU, the collapse on the iGPU, and the verify-pass cost the break-even argument rests on |
| `rpc_replay_linux_vs_macos.csv` | `../rpc_replay.py` (run on the hub, this box as the node) | The IPv6-RPC split replayed against the hub's recorded macOS row: `../README.md` §Linux vs macOS: the RPC split, replayed. Linux 16.5 tok/s decode and 183 tok/s prefill over a 13,213-token prompt against macOS's 11.3 / 11.7. The 5600M reads 87% mean busy across that prefill while the 4060 Ti sits at 12%, so the split is node-bound on both OSes and the gap is per-token cost rather than scheduling. |
| `ubatch_arena_depth.csv` | `../mk_ubatch_csv.py` (built from the logs and the 1 Hz telemetry of `../ubatch_sweep_35b.sh`, `../depth_ladder_35b.sh` and the clamp A/B runs; 2026-10-21) | The ubatch x arena grid for the 35B at 128k context (2k prompt, 45 W dGPU cap): prefill 245 to 336 tok/s as -ub goes 512 to 1024 with the arena shrinking 1024 to 640, the wall rows (`Not enough memory for command submission`) at -ub 1024 with arena 896+ and at every -ub 1280 and 1536 row, the depth ladder at 35 / 40 / 45 W (32k / 64k / 128k) with its junction peak, and the clamp A/B rows. Backs Event 22 (the clamp), Event 23 (the grid and its wall), Event 24 (the depth ladder) and Event 25 (the cap ladder). The `clamp` column is the MSR 0x1FC bit 0 state for the row: `on` = the CPU still obeys the SMC, `off` = the bit was cleared with `../prochot.py off`, `-` = not part of the A/B and immaterial (the 2k grid rows never took the junction past 84 C, and the clamp does not fire below about 95 C). `KILLED` rows carry the `n_past` the run reached and the junction at death. |

## Caveats that are easy to get wrong

- **The 35B thread curve was inverted by thermal ordering until 2026-10-17.** Read as a sequence,
  the old pass had `-t 2` fastest and SMT catastrophic; interleaved with cooldown the curve is
  monotonic *up* to `-t 8` (+64% over `-t 2`) and `-t 7` / `-t 14` are indistinguishable from it.
  `-t 16` is the one row that ordering *flattered* (it ran last, hottest), so its 4.01 is plausibly
  optimistic — and it is still the only un-re-run row of the set.
- **GPU access on this box is arbitrated by an `flock`.** A second session (a context-length study
  in `llama.cpp-ctx/`) benchmarks the same GPU and holds
  `/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-…/scratchpad/gpu.lock` for the
  length of its queue. The first `moe_cache_35b.csv` attempt overlapped it for one row, which is why
  that file has only two valid rows. Run benchmarks under `flock <gpu.lock> -c '…'`.
- **Perplexity rows are only comparable at the same `--chunks`.** With model and flags fixed,
  OLMoE reads 9.1320 / 9.4726 / 11.3518 at 3 / 8 / 20 chunks — so a 20-chunk run cannot be
  checked against the 3- and 6-chunk macOS references in `../ppl_check.sh`. It also dilutes real
  effects: the 24B's integer-dot difference is 1.6% at 3 chunks and 0.3% at 20. All `B` rows in
  `post_switch_results.csv` are 3 chunks, which is the comparable count.
- **`post_switch_results.csv`'s `A` rows are one ascending pass each** (`p1`) plus a single `p2`
  point, and at high `--n-cpu-moe` those rows are not reproducible: pushing 30 × 277 MiB
  ≈ 8.3 GiB of experts into 16 GB of host RAM makes them swing ~1.75×. `draft_35b.csv`'s
  interleaved `ab-*` rows are the reliable read of that range (steady 9.9–10.3 at `ncm 20`).
- **LLM throughput from `llama-cli --perf` is not the same instrument as `llama-bench`.** The
  same 35B config reads ~10.1 tok/s through llama-cli and ~11.75 through llama-bench at
  `--n-cpu-moe 20`. Compare like with like; `draft_35b.csv` is all llama-cli, because
  `llama-bench` has no speculative-decoding path.
- **The `llama_sha` column is the binary's own commit, and two of the shapes in it are local WIP
  commits.** `common/build-info.cpp` is regenerated at every build, so `llama-cli --version` names the
  tree the running binary was compiled from (that is what the kit records) — and it can name a commit
  that was later rewritten or reset away. The kernel work sat on `vk-rdna1-kernels` as two such WIP
  commits, `fb6acf0` (Q1_0 kernel only) and then `66ee501`; at 19:36 they were **reset away** and
  re-committed as `90dde58` + `4652cdc`, which is what `patches/rdna1-decode-kernels.patch` exports.
  `66ee501`'s content equals `90dde58` except for four removed tuning-aid env hooks
  (`GGML_VK_{Q1_0_MMVQ,Q2_0T,Q4_0T}_ROWS`, `GGML_VK_EXP_DMMV_WG`), whose defaults are unchanged, so a
  default-flag row measured on it is valid for the exported patch. Rows marked `66ee501` are that
  RDNA1 build; only the three `B` (24B perplexity) rows are `fb6acf0`, and no kernel in the set
  touches IQ2_XXS, so their values stand. `llama_build_commit` in `../gpu_sysfs.sh` asks the binary.
- **`ctx_curve_linux.csv`'s `f16` decode column is upstream dispatch order.** That run predates the
  p021 patch in the build, so it shows the crash (18.4 t/s at 16k) rather than the fix (54.2). The
  chart uses `p021_ab.csv` for that series. Its `f16` **prefill** and **peak VRAM** columns are
  unaffected — but note they were taken with the desktop at ~1.4 GB, so VRAM floors here are ~600–700
  MiB higher than a post-switch run would show.
- **`ctx_curve_linux.csv`'s `q8` decode column disagrees with `fa_curve_linux.csv`** (66.5 vs 140.6 at
  4096). Both are the same flags; the difference is heat and the broken fans, not the config. Trust
  `fa_curve_linux.csv` — it is the later, cooled run and it is what the chart plots.
- **`llama-bench` resets the cache between phases**, so `-p 512 -n 128` is depth-0 decode. Only
  `-d DEPTH` measures depth, and it is labelled `tg64 @ d512` — a `tg[0-9]+` pattern misses it, which
  is what produced the original bogus `FIT-FAIL` column.
- **The 2026-10-16 kernel re-check is in prose, not here.** The independent second pass over the
  Q1_0 / Q2_0 / Q4_0 A/Bs and the LFM2.5-24B protocol row (numbers, command and per-arm values) is
  section 6 of [`../KERNEL_NOTES.md`](../KERNEL_NOTES.md); it was run by hand rather than by a script
  in this directory, and did not sample VRAM or temperature, so it has no CSV of its own.
- **The `profile_ops_*.csv` GB/s columns are floors, not throughput.** `GGML_VK_PERF_LOGGER=1` drains
  the queue after every op to read its timestamps, so the same 24B row reads 81.0 tok/s logged and
  101.0 unlogged, and the 35B 4.31 against ~10.1 (there the drain also destroys the CPU/GPU overlap
  that hides most of the GPU work). The per-op *shares* and the ranking of one type against another
  inside one run survive that; the absolute milliseconds and GB/s do not. The 35B's log is also ~21
  graph submits per decode step rather than one, because the scheduler splits the graph at each
  CPU-offloaded MoE layer - `../profile_ops.py` divides by the number of steps (blocks holding an
  lm_head-sized op), not by the number of blocks, so both shapes read out per token.
- **`± 0.00` inside one run is not an error bar.** Across processes the same 35B config has read
  pp512 36–128 and tg64 6.2–11.2. Re-run anything ≥10% interleaved, and check the live
  `mem_info_vram_used` before trusting a placement result.
- `arena_ab_v4.csv` — v4-harness (inner4/smp4/run4) 128k arena/KV/ub/thread A/B behind [`../DECODE_CLIFF.md`](../DECODE_CLIFF.md): header plus the `cl.*` and `sy.*` rows of `~/lin_work/arena_ctx/results4.csv` (`kv64*`/`kv128*` excluded).
