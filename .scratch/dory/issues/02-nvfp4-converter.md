# 01 — NVFP4 on this card: the converter was innocent, the runtime dropped the scale

Status: resolved
Type: research
Feature: dory
Resolved: 2026-10-25 (Events 45 → 50 ledger)

## What the evidence said (Event 45)

- NVIDIA's own `NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4` checkpoint converted
  cleanly (795 tensors, 3.2 GiB, size-verified download) and measured
  **PPL 542584.57** against the model's 9.8208 — destroyed. Ticket hypothesis:
  the converter's ModelOpt→GGUF scale mapping.

## What the hand-conversion actually found

- The GGUF is **byte-identical to the converter's intent**: block scales copied
  verbatim (7-bit UE4M3 × 4 scales per 36-byte block), `qs` = e(j) | e(j+8)<<4
  over the sequential ModelOpt element order — exactly ggml's `block_nvfp4`.
  `ggml_ue4m3_to_fp32`'s ×0.5 cancels against the doubled `kvalues_mxfp4`, so a
  verbatim e4m3 scale byte decodes to the ModelOpt value with **no rebias**.
- Reconstruction `e2m1 × e4m3(scale) × g` reproduces the ModelOpt dequant
  exactly (probed on `backbone.layers.1.mixer.gate_proj`, g = 0.00020636).
- All 288 `.scale` sidecars are present in the GGUF with the shape the loader
  expects ({1}).

## The real culprit

**Dory's custom graph never reads the sidecars.** The generic pass in
`llama-model.cpp` loads them into `layer.wq_s`/`ffn_*_s`, but
`src/models/dory.cpp` builds every projection through `build_lora_mm` without
passing them on — so the global scale (per-tensor `weight_scale_2`, ~4800×
here) dequantizes away. Fixed in the main tree commit `0ccec60f7`:

- sidecars load in `load_arch_tensors` **by physical layer index p** (the
  generic pass loops virtual indices whose `blk.N.` names do not exist);
- the graph passes them to `build_lora_mm` for ffn gate/up/down, `wqkv_gate`
  and `wo` (the five magnitude-sensitive paths);
- q/k/v sidecars are loaded but deliberately unapplied: each of their paths
  passes through an L2 norm (`norm(q)`, `norm(k)`, `norm(attn × gate)`) that
  cancels a lone scalar.
- No reconversion needed; the requantized file has zero sidecars and is
  unaffected.

## Results

- Greedy text coherent again: Paris / Berlin / Rome / Madrid (the Event 45
  benchmark the requantized file passed).
- **PPL = 8.7954 ± 0.05997** at the fixed runtime (2 loops, last_loop, f16 KV,
  wiki.test.raw, ctx 2048) — *better* than the Q5_K_M reference 9.8208, as a
  calibrated 4.84-bit format should be. Row `nvfp4_real_fixed_build_dory` in
  `data/dory_ppl.csv`; the destroyed 542584.57 row kept for the contrast.
- 2k speed with the fix: `data/dory_formats_nvfp4_fixed.csv` (Event 45's speed
  numbers were measured with the scale dropped).

## What remains open on NVFP4

- Speed is still Q5_K_M's (the generic software LUT dequant; `fp4: 0`): NVFP4
  needs a lane-per-block kernel in the Q4_0 mold (Event 8) before the format
  can compete on this card, if ever.
- MXFP8 has no ggml type at all — out of scope until one exists.
