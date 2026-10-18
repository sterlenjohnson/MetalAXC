# IQ2_XXS prototype — status and what "finishing" it means (desk review, 2026-10-17)

No GPU, no builds. Sources: `HANDOFF-linux-vulkan.md` §4/§9 item 3, `KERNEL_NOTES.md` §7.1,
`data/README.md`, `patches/iq2xxs_mmvq_rejected.patch`, `iq2xxs_ab.sh`, `~/lin_work/iq2xxs_*`,
`~/lin_work/verify_iq2xxs.log`, `git -C ~/llama.cpp diff`, and the 35B GGUF header (read-only).

## 1. What the prototype is — two different things share the name

**(a) What exists: an int8 MMVQ *kernel* for IQ2_XXS weights.** It changes no bytes.
* Lives **uncommitted in `~/llama.cpp`** (branch `vk-rdna1-kernels`, HEAD `4652cdcdc`), 5 files:
  `ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `mul_mat_vecq.comp`, `mul_mat_vecq_funcs.glsl`,
  `vulkan-shaders-gen.cpp`. Adds `mmvq_dot_product` for `DATA_A_IQ2_XXS` (codebook magnitudes
  8..43 → int8, sign+parity in registers, `dotPacked4x8EXT`), a `mul_mat_vec_iq2_xxs_q8_1_f32`
  pipeline, and env gate `GGML_VK_DISABLE_IQ2_XXS_MMVQ`. Not in `-ctx/-moe/-arena`.
* The working tree is the **successor** of the saved patch: it adds one extra line, the
  `mul_mat_vec_id_iq2_xxs_q8_1_f32` (MUL_MAT_ID/MoE) pipeline. Source edited 23:56; `build-vulkan`
  last built 23:29 ⇒ **the built binary has the dense half only and is stale vs. source.**
* **Hazard:** `build-vulkan` is the default `LLAMA_BUILD` (`gpu_sysfs.sh:6`) and its
  `libggml-vulkan.so` still contains the prototype, *enabled by default*. Anything run from it
  (`ppl_check.sh`, `bench_linux.sh`, IQ2_XXS models) is on the patched kernel until reverted.
* Measured:
  - Bit layout: `~/lin_work/iq2xxs_check.py` re-derives both paths from `ggml-common.h`; exact match.
  - `verify_iq2xxs.log` (23:33): **3214/3214 OK** on Vulkan0, 0 failures — but taken on the
    dense-only build, so the `MUL_MAT_ID` iq2_xxs rows there exercised the *float* path.
  - `iq2xxs_ab.csv` (LFM2.5-24B UD-IQ2_XXS, 12 interleaved cooled runs): tg128 `-t 8` 97.82 ON vs
    101.04 OFF, `-t 2` 98.73 vs 102.25 ⇒ **~3% loss**; pp512 flat (~619). Patch saved as
    `patches/iq2xxs_mmvq_rejected.patch`. MoE (`MUL_MAT_ID`) half: **unmeasured**.
  - No ppl run with the prototype exists (`ppl_check_rerun.log` 18:21 predates it).

**(b) What §9 item 3 describes: smaller 35B experts.** Nothing of this exists. The 35B file
(`~/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf`, 13.09 GiB, experts 11.11 GiB) contains **zero
IQ2_XXS tensors**. Per-expert layout (41 blocks incl. MTP `blk.40`):

| tensor | type (blocks) | MiB/expert | at IQ2_XXS |
|---|---|---|---|
| ffn_gate_exps | IQ2_S (39), IQ3_S (blk 39), Q2_K (blk 40) | 0.320 | 0.258 |
| ffn_up_exps | same | 0.320 | 0.258 |
| ffn_down_exps | IQ3_S (37), IQ4_XS (34/38/39), Q3_K (40) | 0.430 | 0.258 |
| **expert total** | | **1.07 (avg 1.083)** | **0.773 (−28%)** |

**Correction to §9 item 3:** "1.07 → ~0.35 MiB, ~3×" is wrong; 0.35 MiB/expert would be ~0.9 bpw.
IQ2_XXS (2.06 bpw) gives **1.39×**, not 3×. (Even IQ1_S would only reach 0.586 MiB, 1.83×.)
The kernel (a) does not touch the off-device term at all; it only speeds GPU-side mat-vec, which
`KERNEL_NOTES.md` §7.1 already showed is ~3% of the 35B step. **(a) and (b) are independent.**

## 2. Checklist

Constraints now: queue (`run3.sh specs_{tele,bigctx,arenaab}`) runs `~/llama.cpp-ctx/build`
`-t 8`; nothing queued uses `build-vulkan` (grep of `arena_ctx/*.sh`, `specs_*.txt`). A
rebuild/quantize would still steal CPU from those `-t 8` decodes ⇒ **do CPU-heavy steps only when
the queue is drained**; every GPU step through `gpu.sh`. Never touch `-ctx/-moe/-arena`.

**A. Close out the kernel prototype (a)** — `~/llama.cpp` only; disk ≈ +0.05 GB (incremental;
`build-vulkan` is 442 MB already). ~30 GPU-min.
```bash
git -C ~/llama.cpp diff > ~/lin_work/iq2xxs_mmvq_v2.patch          # successor, incl. MUL_MAT_ID line
cmake --build ~/llama.cpp/build-vulkan -j8 --target test-backend-ops llama-bench llama-perplexity
GGML_VK_VISIBLE_DEVICES=0 ~/llama.cpp/build-vulkan/bin/test-backend-ops -b Vulkan0 -o MUL_MAT    > ~/lin_work/verify_iq2xxs_v2_mm.log
GGML_VK_VISIBLE_DEVICES=0 ~/llama.cpp/build-vulkan/bin/test-backend-ops -b Vulkan0 -o MUL_MAT_ID > ~/lin_work/verify_iq2xxs_v2_id.log
TOL_PCT=1.5 bash engine/linux/ppl_check.sh                     # LFM 24B row: ON; then again with
GGML_VK_DISABLE_IQ2_XXS_MMVQ=1 bash engine/linux/ppl_check.sh  # OFF (ref 14.4496 linux / 14.2268 mac)
CSV=~/lin_work/iq2xxs_ab_v2.csv bash engine/linux/iq2xxs_ab.sh  # now covers MUL_MAT_ID too
git -C ~/llama.cpp checkout -- ggml/src/ggml-vulkan/            # REVERT (5 files, all under here)
cmake --build ~/llama.cpp/build-vulkan -j8                      # clean binary back as default
```
Accept only if the AB shows ≥10% tg gain (box noise is 1.5–1.7× single-run; 3% is noise-level
and was a loss). Then copy `iq2xxs_mmvq_v2.patch` over `patches/iq2xxs_mmvq_rejected.patch`, add the
v2 row to `data/README.md`. Expected outcome: still rejected (dense half −3%; KERNEL_NOTES §7.1 caveat that the
codebook gather, not float math, is the wall).

**B. The actual bytes lever (b): requantize the 35B experts to IQ2_XXS.** Needs no kernel change
(upstream Vulkan float DMMV + CPU both support IQ2_XXS). `llama-quantize` **refuses IQ2_XXS without
an imatrix** (`src/llama-quant.cpp:882`), and same-type tensors are copied verbatim (`:1264`).
1. imatrix (GPU, via `gpu.sh`, ~20–40 min; file ≈0.2 GB):
   `llama-imatrix -m <35B> -f ~/models/eval/wiki.test.raw -ngl 99 --n-cpu-moe 26 -c 512 --chunks 150 -t 8 -o ~/lin_work/q35.imatrix`
   (prefix `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`). Calibrating on an already-quantized model is a
   compromise; no BF16 source fits on this disk (~70 GB).
2. Tensor-type file pinning every non-expert tensor to its current type (generate from the header,
   e.g. with `~/lin_work/gguf_types.py`'s reader) plus `ffn_(gate|up|down)_exps=iq2_xxs`; then
   `llama-quantize --allow-requantize --imatrix ~/lin_work/q35.imatrix --tensor-type-file types.txt --dry-run <in> <out> IQ3_XXS 8`
   and confirm only `_exps` change, then run for real. Output ≈ **9.92 GiB (10.65 GB)**; CPU-only,
   ~10–20 min, needs the queue idle (RAM: GTT pins ~7.6 GiB during runs).
3. Gate: `llama-perplexity -c 512 -b 512 -ub 512 -fa 0 --chunks 20 --n-cpu-moe 26` on *both* files
   from the same build. No 35B perplexity baseline exists yet (the 16k gate in `LONG_CONTEXT.md` §7 is
   Ornith, not the 35B); KLD is out (248k-vocab logits ≈ 5 GB for 20 chunks).
4. Speed: shallow-fill rows through `run3.sh` at `-c 131072 -ctk/-ctv q4_0`, same ncm (26) and a
   re-placed ncm (see §3), arena 0 and 1280, N≥64, 3 repeats. `plan.py`'s `GTT_PER_LAYER 274`
   becomes ≈198 MiB for this file — recalibrate before trusting its gate.

**Disk.** Free now: 2.0 GB. A needs ~0.05 GB (fits). B needs ≈10.65 (GGUF) + 0.2 (imatrix) + ~1
margin ≈ **12 GB ⇒ ~10 GB must be freed** (no other usable filesystem; `/boot` 323 MB). Single
candidates large enough, for the user to choose (nothing deleted): `~/models/gpt-oss-20b-Q4_K_M.gguf`
(11.6 GB), or `Ternary-Bonsai-27B-Q2_g64.gguf` (7.6) + `Bonsai-8B-Q1_0.gguf` (1.2) + `Ternary-Bonsai-4B/1.7B`
(1.6). Alternative: download a published UD-IQ2_XXS 35B (if one exists) — same ~10 GB, better quality
(proper imatrix from BF16).

## 3. Expected value

PCIe 6.8 GB/s; off-device ≈232 MiB/token ≈ 34 ms (§4). Ceiling assumes that term is purely
bandwidth-bound and CPU IQ2_XXS dot cost ≤ IQ2_S's (unverified; HANDOFF §9 item 3 is the origin of
* **Same placement (ncm 26/27):** 232 → 167 MiB ⇒ −9.5 ms/token. 128k arena-1024 row 11.43 →
  ~12.9 tok/s (**+13%**); arena-0 row 15.64 → ~18.5 (**+16%**). Barely above the 10% noise floor.
* **Re-placed (the real prize):** each layer's experts 274 → 198 MiB, so the same VRAM holds ~5–11
  more expert layers: ncm 26 → ~21 (keep arena 1280) or ~15 (arena 0). Off-device 130 / 93 MiB ⇒
  19 / 14 ms ⇒ −14…−20 ms/token: arena-0 row → ~20–23 tok/s (**+30–45% ceiling**).
* Kernel (a) adds ~0 for the 35B: GPU mat-vec is ~3% of its step, and it measured −3% on the 24B.

**Quality risk.** Gate/up drop 2.56→2.06 bpw; **down drops 3.44→2.06 bpw** (the sensitive tensor,
which is why Unsloth keeps it at IQ3_S/IQ4_XS). Upstream tables put IQ2_XXS well behind IQ2_S/IQ3_XXS
on dense models; experts-only on a 256-expert MoE dampens it. Expect **ppl +5–15% vs the current
file** (estimate, unmeasured). That fails any 1–1.5% gate — note `ppl_check.sh`'s 1.5% is a
cross-platform *correctness* gate, not a quality budget, so B needs an explicit decision. A
lower-risk variant: gate/up → IQ2_XXS, keep down at IQ3_S ⇒ 0.946 MiB/expert (−12%, ~+5% decode
same-placement) — likely not worth the disk. **Recommendation:** do A cheaply to close the ticket;
do B only after HANDOFF §9 items 1-2 settle the arena default, and only if ~10 GB can be freed.
