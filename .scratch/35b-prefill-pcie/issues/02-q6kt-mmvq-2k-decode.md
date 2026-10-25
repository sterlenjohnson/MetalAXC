# 02 - q6_Kt: lane-per-block integer-dot MMVQ for Q6_K decode

Label: resolved - built, gated, priced; the kernel stays opt-in as a named null.

## Context

The decode per-op profile (`data/plog_decode_2k.csv`, distilled from
`/tmp/opencode/plog_decode.log`) names the wall: Q6_K dense mat-vecs are 51.9% of
decode GPU time, all shapes at 15.4-16.1 GFLOPS (idle-clock inflated, ratios valid),
running at 145-183 GB/s against the 5600M's ~390 GB/s ceiling (Event 36).  The decode
op already rides the generic int-k MMVQ (`mul_mat_vecq.comp` DATA_A_Q6_K + q8_1 Y,
`rm_kq_int` rows knob), and Event 36's rows knob measured flat.  The untried lever is
the Event 8 pattern (lane-per-block block ownership, B registers reused across all
rows of the workgroup, +35% on Q4_0t, +37% on Q2_0t on this card): the T-family has
q2_0t/q4_0t/nvfp4t only, Q6_K was never given a T-variant.

## Implementation

`ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_q6_kt.comp`:
- same 16-lane-per-block mapping as `mul_mat_vec_q6_k.comp` (thread owns 4 groups of
  4 weights per 256-weight block; LDS scale staging and barriers row-uniform);
- replaces the `unpack8` + 16-fma chain with `dotPacked4x8EXT` integer dots: each
  4-weight group is one packed int32 word of 6-bit codes (0..63) dotted against the
  q8_1 word covering the same 4 activations:
  `sum = d_a * s_j * (d_b*dot4(q,yq) - 32*d_b*dot4(yq,ones))`;
- the q8_1 words, block d_b, and the 32*sum(y) mask-dot are staged once per
  (block iteration, column) and reused for every row (Event 8 B-register reuse).

Wiring (mirrors the nvfp4t recipe from Event 51): generator entries in
`vulkan-shaders-gen.cpp` (plain/subgroup/subgroup_no_shmem), `pipeline_mmvq_q6_kt_f32`
in `ggml-vulkan-types.h` + creation in `ggml-vulkan.cpp` (subgroup16, `rm_kq_int`
rows), selection branch in `ggml_vk_get_dequantize_mul_mat_vec`, opt-in
`GGML_VK_ENABLE_Q6K_MMVQ_T` default off with a startup policy line that proves the arm.

## Gate

`test-backend-ops -o MUL_MAT` with the flag armed: 2275/2275 tests passed, 3/3
backends.  (The Event 51 threshold trap: the gate must run with the flag ON.)

## Price protocol

`engine/linux/q6kt_ab_35b.sh`: 2k ladder protocol (128k ctx, p2000, FA, q4_0 KV,
ncm 26, arena 640, -b/-ub 1024, -t 8, cooled to 65 C per rep, watchdog 100 C),
interleaved plain/kt x2, arm proof from the startup line (inverse check for plain),
plus a greedy-text byte-identity check (48 tokens, temp 0) between arms.

**Trap caught on the first run (the arm-proof doing its job):** `GGML_VK_ENABLE_Q6K_MMVQ_T=`
with an empty value is still `getenv() != nullptr` - the plain arm ran armed (both plain
rows flagged arm-mismatch by the startup-line inverse check).  The harness now uses
`env -u GGML_VK_ENABLE_Q6K_MMVQ_T` for plain and an explicit `=1` for kt.  The greedy
text check must extract `--no-display-prompt` stdout with the timing/slot lines
stripped; an md5 of empty input compares vacuously (first run: both md5s = d41d8cd...).

## Result

Wash, and the arm-proof earned its keep.  The first harness run caught the empty-env
trap (plain was armed); the corrected interleaved rows: plain 23.12/22.89, kt
23.98/22.69 tok/s decode (averages 23.34 vs 23.01, +1.4% inside the 3% floor, pairs
split sign), prefill 328-331 identical in both arms, mem peaks 73-78 C, watts 39-43,
all rc 0, notes ok, greedy text byte-identical (md5 bcb3079...).

Same A/B at 32k (p31000, Event 53's protocol band): plain 21.02/20.49, kt 21.57/20.54
(averages 21.06 vs 20.76, +1.4% again inside the floor), prefill 244-246 in both arms,
mem peaks 98-99 C, watts 43, greedy byte-identical (md5 5c471ddd) - the null is robust
across depth.  Collateral gates: MUL_MAT flag-unset 3/3 backends (shipped path
untouched); MUL_MAT_ID armed and flag-unset fail the identical pair (mxfp4 + q4_0 on
the n_mats=32 shapes - Event 47's pre-existing flake, flag-independent).

The lane-per-block pattern that paid +35% on Q4_0 does not transfer to Q6_K here:
three consecutive kernel knobs on the 51.9% q6_K share (rows - Event 36; piped loop -
Event 47; lane-per-block quantized-Y dots - this) all measure flat at the token
level.  The token wall stays the per-layer upload sync (Events 28/37), not the
mat-vec shape.  The kernel stays opt-in behind GGML_VK_ENABLE_Q6K_MMVQ_T (default
off).  Kernel-side next candidate: the iq2_s gate/up codebook staging (9.7% share at
the 5x op gap, Event 47's named candidate #1).
