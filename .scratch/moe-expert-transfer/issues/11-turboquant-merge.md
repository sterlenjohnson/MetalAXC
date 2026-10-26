# 11 - TurboQuant merge: TheTom fork's TQ KV stack onto the MoE-cache fork

Status: ready-for-agent (merge applied in ~/llama-tqm, build iterating)
Type: port + measurement
Feature: moe-expert-transfer
Depends on: Event 66 (TQ research pricing, TheTom probe), ticket 09 (placement)

## What was merged

Base: our fork HEAD (dory-pr30306 @ 837724e7d, upstream 2026-10-21 + MoE-cache
commits). Stack: TheTom/llama-cpp-turboquant feature/turboquant-kv-cache
(squash-resynced upstream 2026-08-07, verified by tree-distance minimum at
upstream commit e40bf8864).

Patch: `git diff e40bf8864..HEAD` restricted to 44 TQ-core files
(list: /tmp/opencode/tq-files.txt; CUDA/Metal/SYCL/MUSA backends, model
files, quantize tools deliberately excluded) -> /tmp/opencode/tq-core.patch
(18.3k lines) applied with `git apply --3way` in worktree ~/llama-tqm.

Conflict policy: keep OURS for API drift (October renames: llama_lazy_mode,
ctx params, MoE-cache params, batch_ext API), append theirs' decode_phase API,
and hand-graft every TurboQuant hunk:

- shaders: turbo cases into fa_types.glsl + flash_attn_dequant.glsl switches;
  FA vec load guards in flash_attn.comp; new files from the fork
  (dequant_turbo*.comp, turbo_wht.comp, tq_rotate_act.comp, copy_to_quant.comp,
  dequant_tq3_1s/tq4_1s.comp, mul_mat_vec_tq3_1s/tq4_1s.comp, moe_cache_mv.comp)
- host: ggml_vk_turbo_wht() op handler, pipeline_turbo_wht/pipeline_tq_rotate_act
  members in ggml-vulkan-types.h; FA gate + create lines survived as clean hunks
- llama: innerq/get_turbo_innerq_scale_inv (kv-cache, memory.h), inverse WHT on
  FA output + forward Q rotation in llama-graph.cpp MHA path, decode_phase API
- ggml-cpu: ggml_compute_forward_turbo_wht (WHT signs arrays + f32 kernel +
  dispatcher)
- asserts: GGML_OP_COUNT 102 -> 103 (TURBO_WHT), ggml-rpc static_assert

Skipped (CUDA-only / experimental): llama-kv-cache hunk@200/1783/2932
(kv_stream phase arena, CUDA), kv-cache hunk@781 (rotation-policy env knobs -
October upstream attn_rot kept), context hunk@2519 (kv_stream targets),
ops/context MoE weight-type gates (1S weight types unused by this stack).

## Why it matters

The TheTom binary alone collapses to ~4.6 tok/s (no MoE cache, ncm 170).
On our stack the question is binary-matched: turbo4 vs q4_0 at identical
arena/ncm/MTP settings. Expected from research: turbo4 ~ q4_0 bytes (4.25 vs
4.5 bpw) => ~40 MiB freed at 131072, decode flat. The merge makes the
measured verdict possible on this card.

## Probe

/tmp/opencode/tqm_probe.sh: merged binary, arena 768, ncm 26, load-mode none,
fa 1; arms q4_0 (control) vs turbo4 at ctx 4096/131072, 2k protocol;
CSV data/tq_merged.csv; logs /tmp/opencode/tqm.<kv>.<ctx>.log.
Pass bar: launch clean + decode within 3% of the q4_0 arm on the same binary.
The probe exports TURBO_AUTO_ASYMMETRIC=0 + TURBO_LAYER_ADAPTIVE=0: with Qwen3.6-35B's
GQA ratio of 6 the fork's auto-symmetric policy would silently upgrade -ctk turbo4
K to q8_0, making the comparison meaningless.

## Build-surgery catalog (what the 3-way apply needed by hand)

Merge-boundary corruption pattern: every conflict kept-ours region lost its first
1-6 characters; fixed instances: ggml-vulkan.cpp:1 `nclude`, :200 `nt64_t`,
:2670 `f defined`; llama-graph.cpp:709 `id` (= eaten `void`); llama-context.cpp
`nclude llama-moe-cache.h`, `#i#include`, ` check that`, `atic const`, `mplate`,
two `m_graph_result` (= eaten `ll`); ops.cpp:12258 section comment; llama.h
`efine LLAMA_SESSION_VERSION`; mul_mm_funcs.glsl:348 `lse` (= eaten `#else`);
flash_attn_base.glsl:98 `nclude`.

Subsystems:
- ggml-cpu.c: excised the fork's ggml-side MoE-cache (include, allow_moe_cache
  param, begin/plan/collect/end blocks, fused-state struct, try_fuse_moe_cache +
  its call in ggml_cpu_try_fuse_ops, work_size add); re-grafted clipped
  ggml_cpu_try_fuse_ops signature. Our MoE cache is llama-side only - 0 refs needed.
- ops.cpp: WHT CPU kernel grafted from ~/llama-tq source (hunk cut mid-function,
  full section 11655..11751); ggml_cpu_get_to_float decl added to ggml-cpu-impl.h
  (file not in patch scope); FA-CPU `kv_type` -> `v_type`.
- shaders: ggml_type_ids.glsl gained TURBO2/3/4/TQ3_1S/TQ4_1S/Q5-Q6-Q8_CR ids 43-52;
  matmul_tq3_1s/tq4_1s MMQ generation block excised (no TQ MMQ loader in our tree);
  dequant_tq*/mul_mat_vec_tq*/moe_cache_mv.comp copied in from llama-tq.
- ggml-vulkan: turbo_wht handler + pipeline members in ggml-vulkan-types.h;
  turbo cases in fa_types.glsl + flash_attn_dequant.glsl switches; FA vec guards
  in flash_attn.comp; dead tq_rotate descriptor request + ggml_vulkan_moe_cache_register
  removed; gdn push-const emit_mode initializer removed (Oct shader); silu_back
  linkage restored to extern (declared in ggml-vulkan-common.h).
- llama: llama.h += llama_moe_cache_mode enum + context_params gdn_replay/
  moe_cache_mode/moe_cache_budget_mib/mtp_chain (kv_stream_arena_mib survived clean)
  + llama-cparams.h mirrors them + default-params positional initializer extended;
  decode_phase member grafted to llama-context.h; dead llama_model_has_cacheable_moe_weights
  excised; gf_res_prev array-reset adapted; gdn_replay graph code excised (9 lines);
  llama-kv-stream-plan.h + llama-kv-stream-config.h from llama-tq; kv-cache ctor gets
  inert kv_stream_stage_bytes/phase_arena/maximum_pool locals (CUDA-only streaming);
  cur_experts decl restored; delta-net + test-backend-ops gdn calls + emit_mode arg.
- asserts: GGML_OP_COUNT 102->103 (ggml.c x2, ggml-rpc.h).
- link: llama-kv-stream-config.cpp + llama-kv-stream-plan.cpp copied from llama-tq
  into src/ and added to LLAMA_CORE_SOURCES in src/CMakeLists.txt (headers had landed,
  implementations had not; four llama_kv_stream_* undefined refs).
- ctor alignment: llama_kv_cache gains kv_stream_stage_bytes/phase_arena/maximum_pool_bytes
  params (defaults 0/null/null) because the clean-applied hybrid call passes them;
  llama_memory_hybrid ctor keeps gdn_replay_req and its two call sites
  (llama-memory-hybrid-idx.cpp base call, llama-model.cpp:3201) pass an explicit false;
  llama_memory_recurrent ctor unchanged (August call site stripped of gdn_replay_req -
  a default param before the non-default filter cb is illegal C++);
  delta-net-base + test-backend-ops ggml_gated_delta_net calls gained emit_mode=0.
- common/common.h += COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE enum, draft.n_min_adaptive,
  n_parallel_explicit, kv_stream_arena_mib, slot_cache_key_similarity (clean arg.cpp
  hunks reference them).
