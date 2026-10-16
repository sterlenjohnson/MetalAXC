# Raw measurements

The brought-back CSVs behind the claims in [`../README.md`](../README.md), [`../../RESULTS.md`](../../RESULTS.md)
and the three `../linux-*.svg` charts. The scripts write to `$HOME/lin_work`; these are copies of the
runs quoted in the docs. Every one of them was taken **before** the two changes of 2026-10-16 evening:

- the **GPU-mode switch** that cut the desktop's VRAM from ~1.0–1.4 GB to ~350–485 MiB, and
- the **`t2fan-gpu` fan fix** — until 15:19 the fans followed only the CPU and the GPU sat at 95–98 °C.

So they are the pre-switch record. Fit-limited rows (the 35B's `--n-cpu-moe`, the long-context limits,
the 27B's `-ub`) are worth re-measuring; see `../post_switch_queue.sh`.

| File | Produced by | Backs |
|---|---|---|
| `suite_r1.csv` | the suite protocol (`-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2`), r=1 | The OLMoE / LFM2.5-8B / Ornith rows of the Linux side of the speed chart |
| `suite_r3.csv` | same, `-r 3` | The thermal-instability note: OLMoE reads 1341 ± 230 because `-r 3` back-to-back soaks the card |
| `p021_ab.csv` | `GGML_VK_DISABLE_P021_MR` A/B, OLMoE decode at depth | The `linux` (upstream) and `linux_fix` (heads-first) series of `linux-context-crash.svg`; the 2.2–3.0× gain |
| `p021_ab_models.csv` | same A/B, LFM2.5-8B, r=1 | Superseded by the r=3 file below; kept because it is what first showed the 2048 step (81 vs 111) |
| `p021_ab_models_r3.csv` | same A/B, interleaved r=3 | The "flat inside the noise for LFM2.5-8B and Ornith" claim |
| `ctx_curve_linux.csv` | `../ctx_curve_linux.sh` | `CTX_PREFILL` and `CTX_VRAM` in `../plot_linux_vs_macos.py` — the prefill-vs-depth panel and the 16k fit analysis |
| `ctx_sweep_linux.sh` output (`ctx_sweep_linux.csv`) | `../ctx_sweep_linux.sh` | The 16k/32k `FIT-FAIL` rows and the parser-bug story |
| `fa_curve_linux.csv` | `../fa_curve.sh` | The FA-at-depth table in `../README.md` and the FA series of the context chart |
| `moe35_sweep.csv` | `../threads_35b.sh`, `../moe_place_35b.sh` | The 35B thread row (SMT halves decode) and the expert-placement rows |
| `mtp_test.csv` | `../mtp_test.sh` | The Qwen3.5-4B MTP result (+28%) in `../README.md` |
| `mtp_35b.csv` | `../mtp_35b.sh` | The 35B MTP loss (−25% to −34%) |
| `bonsai27.csv`, `bonsai27_fit.csv` | `../bonsai27.sh`, `../bonsai27_fit.sh` | The Ternary Bonsai 27B result and the `-ub`/`-ngl` fit sweep |

## Caveats that are easy to get wrong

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
- **`± 0.00` inside one run is not an error bar.** Across processes the same 35B config has read
  pp512 36–128 and tg64 6.2–11.2. Re-run anything ≥10% interleaved, and check the live
  `mem_info_vram_used` before trusting a placement result.
