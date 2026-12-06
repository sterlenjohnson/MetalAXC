# Research R1: ranked experiments for the 5600M (Navi 12) — Qwen4-35B-A3B + Inkling-2-Mini

Researcher, 2026-12-05 evening. No GPU work was run for this. Everything below comes from static checks on this machine (clang/llc/comgr/vulkaninfo/GGUF headers/`git apply --check`) plus `gh` against ggml-org/llama.cpp.
Status labels: **[verified]** means checked locally. **[reported]** means taken from a PR or issue and not reproduced here. **[unverified]** means my own inference.

## 0. Facts established locally (these change the plan)

1. **The card is gfx1011, and gfx1011 HAS the dot instructions.** KFD reports `gfx_target_version 100101` [verified].
   - Clang target-features for gfx1011 and gfx1012 are identical: `+dot1 +dot2 +dot5 +dot6 +dot7 +dot10`. gfx1010 has none of these [verified, `clang -mcpu=... -emit-llvm` diff].
   - `__builtin_amdgcn_sdot4` compiles to `v_dot4c_i32_i8` on gfx1011/gfx1012. On gfx1010 it is a compile error ("needs dot1-insts").
   - Inline-asm `v_dot2_f32_f16` assembles for gfx1012 and is rejected for gfx1010 [verified].
   - So the current `HSA_OVERRIDE_GFX_VERSION=10.1.0` (gfx1010 code objects) throws away native dp4a and fp16-dot2 that the silicon has.
2. **Building natively for gfx1011 today gains nothing and may be wrong.**
   - `vendors/hip.h` defines `RDNA1` only for gfx1010/1012/1013, and `ggml_cuda_dp4a` uses `sdot4` only for CDNA/RDNA2/gfx906.
   - So a gfx1011 code object takes the *generic C* dp4a. I compiled it and it emits `v_bfe`/`v_mul_i32_i24_sdwa`/`v_mad_i32_i24`, no `v_dot4`, which is worse than the RDNA1 asm path [verified].
   - Also, `mmvq.cu` picks its parameter table on the host from cc (→ RDNA1 for 0x1011) but on the device from the `RDNA1` macro (undefined for gfx1011 → GENERIC). That is a host/device warps-per-block mismatch, so **the `uph11` (no-override) config is suspect** [unverified effect, code read].
3. **Fedora rocBLAS 7.2.0 ships Tensile kernels for gfx1010 and gfx1012, but not gfx1011** [verified, `/usr/lib64/rocblas/library`]. So the native-dot route is: build for **gfx1012** and run with `HSA_OVERRIDE_GFX_VERSION=10.1.2`.
4. **The Fedora comgr VGPR bug (#27674) does not affect us.** comgr 22-14.rocm7.2.1.fc45 reports `TotalNumVGPRs=1024` for gfx1010/1011/1012 [verified by calling `amd_comgr_get_isa_metadata`]. HIP FA occupancy is fine.
5. **Vulkan/RADV on the 5600M:**
   - `integerDotProduct4x8BitPackedSignedAccelerated = true`, mixed-signedness = false.
   - `VK_VALVE_shader_mixed_float_dot_product` is present.
   - Shared memory is 64 KiB, subgroup 32–64, and `minStorageBufferOffsetAlignment = 4` [verified, vulkaninfo]. So the DSpark TOP_K misalignment assert (#33228) should not fire here [unverified].
   - The int-dot MMQ path is active for Q2_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ3_S. The LUT i-quants (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, NVFP4) go through the fp16-dequant `mul_mm` path, which has no Vulkan int-dot MMQ for them [verified, code read].
6. **Tensor types** [verified, GGUF header parse]:
   - Qwen4 UD-IQ2_XS experts: IQ2_S 4.48 GiB, IQ2_XS 3.47 GiB, IQ3_XXS 1.53 GiB, Q4_K 0.42 GiB. Dense tensors are Q6_K/Q5_K/Q8_0/IQ4_NL.
   - Inkling UD-IQ2_XXS experts: IQ2_XXS 1.14, IQ2_XS 1.10, IQ2_S 1.01, IQ1_S 0.74 GiB. `ffn_down_exps` are **Q2_0** (~5.8 G elements) and **NVFP4** (~2.4 G elements). Dense tensors are IQ4_XS/Q8_0.
   - So on both backends almost all expert bytes are IQ2/IQ3 LUT types. #32390 (v_pk_mad) does not cover any of them.
7. **#31603 (MMQ grid order) is already fixed in our tree.** `mmq.cuh` uses "row tiles innermost for MoE" under `GGML_USE_HIP` (fix from #31599). No action needed [verified].

## 1. Ranked experiments

Mergeability: "GH" is `gh pr view --json mergeable` against current master. "local" is `git apply --check` on `~/llama.cpp-q4h` (HIP) and `~/llama.cpp-q4m` (Vulkan).

### #1 HIP: native dp4a/dot2 by targeting gfx1012 + override 10.1.2 (both models, prefill and decode)
- **Source:** PR #29427 (gfx1012 native dot; maintainer IMbackK: "true for gfx1011 too ... only gfx1010 lacks"). Issue #32383 is the gfx1010-only emulation story.
- **Change:** `__builtin_amdgcn_sdot4` replaces the 6-instruction emulated dp4a in all MMQ/MMVQ kernels, including IQ2_XXS/XS/S, IQ3_XXS, IQ1_S, Q2_0 and NVFP4. `V_DOT2_F32_F16_AVAILABLE` turns on `v_dot2_f32_f16` for FA-tile/f16 math.
- **Mergeability:**
  - #29427 is GH CONFLICTING and fails local apply (the common.cuh context moved). It is a 3-line manual port.
  - Edit `ggml/src/ggml-cuda/common.cuh`: in `ggml_cuda_dp4a`, add `|| defined(__gfx1011__) || defined(__gfx1012__)` to the `sdot4` branch (it comes before the `RDNA1` asm branch). Add the same two defines to the `V_DOT2_F32_F16_AVAILABLE` condition.
  - Edit `vendors/hip.h`: add `__gfx1011__` to the `RDNA1` define, as #32236 did for gfx1013.
- **Build:** `cmake -S ~/llama.cpp-q4h -B build-g12 -DGGML_HIP=ON -DGPU_TARGETS=gfx1012 -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON -DCMAKE_BUILD_TYPE=Release`
- **Run:** `HSA_OVERRIDE_GFX_VERSION=10.1.2`. Gate with `test-backend-ops -b ROCm0 -o MUL_MAT`, `MUL_MAT_ID` and `FLASH_ATTN_EXT` first.
- **Expected:**
  - Prefill +30–60% on the HIP path. #29427 reported −35% latency on gfx1012 for Q4_K_M. #32383's weaker v_pk_mad substitute alone gave +25%.
  - Decode +5–15% (MMVQ IQ2 is partly ALU-bound on RDNA1).
  - All of this is [unverified on Navi 12].
- **Risk:** the gfx1012 rocBLAS Tensile kernels are untested on Navi 12. They are ISA-identical per LLVM, so the risk is low.

### #2 Vulkan, Inkling prefill: the scalar FA path is the bottleneck on non-coopmat AMD
- **Evidence:**
  - In issue #30832 (comment by kbertalan, Inkling-2-Mini on RDNA2), FLASH_ATTN_EXT on the 8 full-context layers dominates and prefill falls 234→28 t/s with depth. With `-fa off`, 31k depth went from 448 s to 324 s [reported].
  - Issue #30039: RDNA1 long-context pp −20…−45% since the window b10950..b11010. The only scalar-FA change in that window is #28105 (sparse FA, `fa_kv_index`); the other Vulkan commit is cm2-only (#28923). Cause [unverified].
- **(a) PR #28507:** enables K/V shmem staging in the scalar FA path for AMD non-GCN. Reported +12% at d0, +34% at d4096 and +50% at d8192 on gfx1013/RDNA2.
  - GH says MERGEABLE, but it fails local apply (the line moved). Manual 1-line port at `ggml-vulkan.cpp:1347` (`get_fa_tuning_params_scalar`): `result.shmem_staging = (NVIDIA && hsk<256 && hsv<256) || (vendor==AMD && arch != AMD_GCN)`.
- **(b) Runtime A/B:** `-fa off -ctk f16 -ctv f16` against `-fa on` at 2k/8k/32k depth on Inkling.
  - Watch VRAM: the KQ scratch grows with depth, so only ≤32k is realistic at 8 GB.
- **(c) PR #33779:** scalar-FA clamp fix for narrow KV tiles. Clean local apply, correctness only, cheap to carry.
- **Expected:** Inkling pp +15–50% at ≥8k depth [unverified on RDNA1]. Qwen4 QSA/full-attention layers may also gain.

### #3 HIP for Inkling: it inherits the CUDA-only Inkling fusions
- **Already merged in master (CUDA → HIP):** #33060 (short conv, depth mix, loop controller, L2 clip and situ chains fused; ~3,300 fewer dispatches per decode token according to the Vulkan port #33116) and #33507 (float4 depth_mix).
- **Add #33726** (fuse relative-position bias: pad + split-K GEMM + sub → 1 kernel). GH MERGEABLE, local CLEAN.
- **Optional #33564** (depth_mix split at decode). CLEAN, but its author measured no gain after #33507, so skip unless cheap.
- **Optional #33167** (split-K F32 GEMM for untuned rocBLAS on the router and loop controller, ~10% of Inkling prefill on gfx1101). It is gated to RDNA3, so widen it to `GGML_CUDA_CC_IS_RDNA1(cc)` [unverified on RDNA1].
- **Build:** same as #1 (gfx1012 + override). **Run:** `--n-cpu-moe 4 -ub 1024 -fa on`.
- **Expected:** decode is dispatch-bound on Vulkan, so HIP + fusions + HIP graphs could beat Vulkan's ~17–21 t/s. Prefill depends on #1 [unverified].

### #4 HIP: IQ2/IQ3 sign unpack in registers (PR #33207)
- **Change:** removes the `ksigns` table lookups and `vcmpne4`/`vsub4` in the vecdotq/mmq-load-tiles paths for IQ2_XXS/XS/S and IQ3_XXS/S. Reported −9% (IQ2_XXS) to −22% (IQ3_S) VALU on RDNA3/4/CDNA.
- **Mergeability:** GH MERGEABLE, local CLEAN on q4h.
- **Why here:** most expert bytes in both models are exactly these types. It stacks with #1.
- **Expected:** +3–8% on the HIP prefill and decode matmul share [unverified].

### #5 HIP Qwen4: 3-op SIGMOID→SCALE→DSV4_HC_POST fusion (PR #33707)
- **Change:** the CUDA counterpart of Vulkan #33710, which was a win here. It removes 80 unfused hc_post launches per token.
- **Mergeability:** GH MERGEABLE, local CLEAN.
- **Use:** only matters if HIP becomes competitive for Qwen4. Pair it with #1.
- **Note:** on HIP, QSA sparse FA takes the compacted path only for f16 KV. A q4_0 cache falls back to the dense vec kernel (see #33682, which is CUDA/q8_0-only). So run Qwen4 on HIP with `-ctk f16 -ctv f16` or q8_0 [code read].

### #6 Vulkan Inkling: graph fusions port (PR #33116, closed)
- **Change:** five Inkling chains (short_conv, depth_mix, loop_ctrl, l2_clip, situ) fused for Vulkan, 100% hit rate.
- **Reported results:**
  - Arc B390: Q4_0 decode 24.3 t/s and pp512 490.
  - RX 6900 XT: depth-mix-in-registers gave +6% tg.
  - It regressed −15–19% on a GPU without subgroup arithmetic; RADV has it.
- **Mergeability:** CLOSED. Local apply fails on `ggml-vulkan-push-constants.h`. It is a 1,862-line hand port. jeffbolznv said (11-29) he would split it into PRs, so watch for those.
- **Expected:** Inkling decode +10–25% on Vulkan [unverified]. High effort, so do it only if HIP (#3) fails.

### #7 Vulkan: large tile for LUT i-quants and K-quants, extended to RDNA1 (PR #33784)
- **Change:** enables the 128×128 `mul_mat_l` tile for IQ1/IQ2/IQ3/IQ4 and K-quants on non-coopmat AMD. This halves shared-memory traffic per MAC. Reported +21% pp on Vega 20.
- **Mergeability:** GH MERGEABLE, local CLEAN. The PR gates on `AMD_GCN`, so for us also change both gates to `(arch == AMD_GCN || arch == AMD_RDNA1)`. Today RDNA1 without coopmat has `mul_mat_l = false` [verified, ggml-vulkan.cpp:5808].
- **Limitation:** it touches only dense MUL_MAT (`mul_mat_id_l` stays false). That covers attention, GDN, the shared expert and the Inkling dense IQ4_XS tensors, but not the routed experts.
- **Expected:** +3–10% pp [unverified].

### #8 Vulkan Qwen4 decode: jeffbolznv GDN-family fusions
- **#33286:** keep UNARY next to the MUL in graph_optimize. GH MERGEABLE, CLEAN on master, conflicts with the q4d/q4m trees (#33412 overlap). 3 lines, easy to port by hand.
- **#33287:** RMS_NORM+SCALE fusion, matching `build_gdn_l2_norm`. GH MERGEABLE, conflicts on push-constants locally.
- **#33288:** MUL_MAT+RESHAPE+ADD. GH MERGEABLE, conflicts locally (tests only on master).
- **Reported:** +2–6% tg each on Qwen3.5/3.6-35B-A3B (5090).
- **Why here:** with ~2,270 dispatches per token, the 5600M is more dispatch-bound than a 5090, so the gain should be at least as large [unverified].

### #9 Inkling DSpark settings (flags only; source: PR #32773 measurement report)
- **Draft KV:** add `--spec-draft-type-k q4_0 --spec-draft-type-v q4_0`. On a 16 GB RX 9070 XT, f16 draft KV oversubscribed VRAM and made DSpark slower than no drafting: 22.7 → 79.0 t/s on code [reported]. Our 8 GB card is more exposed.
- **Fixed draft length:** use `--spec-draft-n-min` = `--spec-draft-n-max` (for example 3/3, plus 4/4). Every change of verify-batch size rebuilds Inkling's ~12.8k-node graph, about 25 ms [reported].
- **Drop `--spec-draft-p-min 0.6`,** because the variable lengths it causes trigger those rebuilds.
- **Watch:** issue #33091. Some DSpark drafters fail to load (markov_w1 padded vocab 201024 vs 200058). Ours loads, so this is only a note.

### #10 Inkling: expert copy and VRAM headroom (to make `--n-cpu-moe 2–3` fit)
- **#33329:** selective expert copy restored for non-looped host layers. Master copies *all* host experts for inkling2_loop (#32807); our CPU layers 0–3 are non-looped. GH CONFLICTING, fails only in `tests/test-llama-archs.cpp`, so apply with `--exclude=tests/*`.
- **#33256:** one short-lived device copy per split for looped host weights. GH MERGEABLE, CLEAN.
- **#33058:** looped models split by weight-holding layers. CLEAN, multi-GPU mostly. Low priority.
- **Expected:** smaller compute buffer and lower PCIe traffic in prefill, which may let ncmoe 2 fit (the n2 run was "VRAM overcommitted").
- **Zero-cost check first:** start Inkling with `-lv 4` and confirm that no NVFP4 `ffn_down_exps` land in `CPU_Mapped` beyond layers 0–3. Issue #33326 (open) reports that Vulkan without OCP-FP4 rejects NVFP4 MUL_MAT_ID because the shared-memory check counts the ue4m3 LUT, which leaves those experts on the CPU. Our Inkling has NVFP4 down_exps, and RDNA1 has no OCP FP4. If they are on the CPU, that alone explains slow prefill [unverified].

### #11 Vulkan KV path: Q4_0 KV dequant+transpose fast path for FA (PR #30738)
- **Change:** adds a Q4_0 `DEQUANT_TRANSPOSE` pipeline for FA (reported large wins on GCN1 Tahiti).
- **Mergeability:** GH MERGEABLE, local CLEAN.
- **Why:** the current runs use `-ctk q4_0 -ctv q4_0` on the scalar FA path.
- **Alternative:** if the KV sweep showed f16/q8_0 is as fast, skip this.
- **Expected:** a few % pp at depth [unverified].

### #12 HIP knobs (no code), run after #1
- **Graph capture:** `GGML_CUDA_GRAPH_CHUNK_SIZE=0` (whole graph in one capture; the default chunk is 512 nodes) against 1024, for Qwen4 decode (~2,270 nodes).
- **Stream concurrency:** `GGML_CUDA_GRAPH_OPT=1`.
- **Cross-check:** a build with `-DGGML_CUDA_FORCE_CUBLAS=ON` for dense prefill only. MoE will lose, but it shows whether rocBLAS gfx1012 fp16 GEMM beats MMQ for the dense part.
- Keep `GGML_HIP_NO_VMM=ON` and `GGML_HIP_GRAPHS=ON`, which are already set.
- `GGML_HIP_ROCWMMA_FATTN` does not apply (no WMMA). `GGML_CUDA_FORCE_MMQ` is moot because RDNA1 already selects MMQ.

### Fallback: HIP v_pk_mad_i16 MMQ (PR #32390, closed; GH MERGEABLE, local CLEAN)
- **Change:** +25% pp on gfx1010 for Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q4_0/Q4_1/Q5_0.
- **Use:** only if #1 fails (for example, the gfx1012 override misbehaves). It does not cover IQ2/IQ3, so it matters little for these models.

## 2. Checked and not recommended or already done
- **#31603:** fixed in master (see 0.7).
- **#27674 (comgr VGPR):** does not affect Fedora 45 comgr (0.4).
- **ROCm/rocm-systems#11299 (gfx1010 compute-queue fix):** not needed; HIP already runs on this box.
- **#32919/#32529/#32395/#33651:** cm1 (coopmat) MMQ only, not applicable. **#32585:** Strix Halo coopmat1-gated. **#33267:** mostly coopmat2/MLA.
- **#25862** (mul_mat_vec_id for >64 experts): CONFLICTING, and similar in spirit to #27332, which already showed no gain.
- **#29191** (expert streaming with GPU prefill): needs UMA, not applicable.
- **#33853** (fused QKV qwen4exp): needs a re-converted model.
- **#31764** (IQ4_NL int-dot MMQ for Vulkan): CONFLICTING locally. Only 0.27 GiB of Qwen4 dense IQ4_NL is a matmul (the 10.7 GiB IQ4_NL shard is the n-gram table), so the gain would be marginal.
- **#33488** (mul_mat_vecq trip count): CLEAN. It only matters when k is not a multiple of 32·K_PER_ITER. Cheap to carry, but expect noise-level change.
- **Not found:** no open PR adds Vulkan integer-dot MMQ for IQ2_XXS/XS/S or IQ3_XXS. This is the main structural gap for Vulkan prefill on non-coopmat AMD with these quants.

---

## Round 2: HIP VRAM growth, prefill collapse, Inkling ALLOC_FAILED, gfx1012 knobs

These findings come from reading the code in `~/llama.cpp-q4h2` (build: gfx1012, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_GRAPHS=ON`, lib 80 MB) and `strings` on librocblas. Nothing here was run on the GPU.

### Q1. Why VRAM grows, how to cap it, and where ALLOC_FAILED comes from
- **The build uses the legacy pool.** With `GGML_HIP_NO_VMM`, `GGML_USE_VMM` is undefined, so `ggml_cuda_pool_leg` is used (`ggml-cuda.cu:531`).
  - It is a best-fit cache of up to 256 buffers, and each new malloc is rounded up to size×1.05.
  - It never frees a buffer. A larger request than any cached buffer causes a new `hipMalloc`, while the smaller buffers stay cached. Every new temporary shape therefore adds VRAM: MoE gather/ids buffers, which scale with ub×top-k×hidden; the q8_1 copy of src1; FA `dst_tmp`/`KV_max`.
  - It only flushes when `hipMalloc` fails. The flush runs `clear_pool()` and `invalidate_cuda_graphs()`, so every captured HIP graph has to be captured again.
  - There is **no env var to cap the pool** [verified].
- **Caps to try, in order:**
  1. Smaller temporaries: run with `-ub 1024`. The pool scales with ub.
  2. VMM pool: rebuild with `-DGGML_HIP_NO_VMM=OFF`. At runtime ggml checks whether the device supports VMM and falls back to the legacy pool if not, so this is safe to try. The VMM pool is a LIFO stack with no fragmentation, so its peak should be lower. Whether VMM works on gfx10 under ROCm 7.2 is [unverified].
  3. Patch, about 10 lines (not written yet): in `pool_leg::alloc`, before `ggml_cuda_device_malloc`, free cached buffers smaller than `size`. Alternatively, add `GGML_CUDA_POOL_MAX_MIB` and call `clear_pool()+invalidate_cuda_graphs()` when `pool_size` would exceed it.
- **Source of `CUBLAS_STATUS_ALLOC_FAILED`:** it is hipBLAS/rocBLAS failing to allocate its workspace or handle memory because VRAM is already full. rocBLAS manages that memory itself, outside the ggml pool. Fedora has no hipBLASLt, so no HIPBLASLT route exists.
- **Which matmuls use rocBLAS:** F32/F16/BF16-weight matmuls at batch sizes above the mat-vec range (Inkling router, loop controller, relative-position bias; Qwen4 F32/BF16 tensors), plus KQ/KQV when `-fa off`. rocBLAS libs exist for gfx1010/1012 only.
- **`GGML_CUDA_FORCE_MMQ=ON` will not help.** RDNA1 already selects MMQ for every quantized type (`should_use_mmq` returns true for non-CDNA), and F32/F16/BF16 weights never use MMQ.
- **rocBLAS env vars:** both exist in librocblas.so [verified].
  - `ROCBLAS_DEVICE_MEMORY_SIZE=67108864`: a fixed 64 MiB workspace, so it does not grow later.
  - `ROCBLAS_STREAM_ORDER_ALLOC=1`: stream-ordered workspace allocation.
- **To load Inkling on HIP:**
  ```
  ROCBLAS_DEVICE_MEMORY_SIZE=67108864 HSA_OVERRIDE_GFX_VERSION=10.1.2 \
    llama-server ... --n-cpu-moe 6 -ub 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on -lv 4
  ```
  Then work down to n5/n4 and ub 1024. HIP needs more VRAM than Vulkan because of the HIP runtime, code objects, the rocBLAS workspace and the uncapped pool.

### Q2. Why prefill collapses after the first request (429 → 100-140)
There are three candidates. The cheap tests below tell them apart.
- **(a) Pool thrash.** VRAM reaches about 7.92 of 8.0 GB, `hipMalloc` fails, the pool flushes, then graphs are re-captured and buffers re-malloc'd. This is synchronous, so it can repeat every ubatch.
  - Test: run with `-lv 4` and grep the log for `alloc of .* failed, flushing` and `captured CUDA graphs must be captured again`.
  - A cleared or VMM pool, or `-ub 1024`, should fix it.
- **(b) Thermal.** The first request runs on a cool die; junction then reaches 97-104 °C and HIP runs hotter than Vulkan.
  - Test: after requests A and B, sleep 180 s and send a new prompt of the same length on the **same server**.
  - If ~429 comes back, the cause is thermal. If it stays ~120, the cause is server state, so next restart the server per request.
  - Log `cat /sys/class/drm/card*/device/pp_dpm_sclk` and `mem_info_vram_used`/`mem_info_gtt_used` during prefill. A growing GTT figure means a spill, which is unlikely for KFD memory.
- **(c) HIP graphs on prefill.** A repeated ubatch shape passes the 2-call warmup from the second request on.
  - Test: `GGML_CUDA_DISABLE_GRAPHS=1`, and separately `GGML_CUDA_GRAPH_CHUNK_SIZE=0`.
- **If the later prompts are short suffixes** (cached prefix): op-offload copies about 6 GB of host experts over PCIe per ubatch regardless of token count.
  - Test: `GGML_OP_OFFLOAD_MIN_BATCH=512`, an env var that both the HIP and Vulkan backends read. Ubatches with fewer tokens then run their experts on the CPU.
  - This does not apply if the later requests reprocess about 1.9k tokens, as the Vulkan Inkling log shows.

### Q3. Other knobs that fit gfx1012 (in priority order)
1. `GGML_CUDA_DISABLE_GRAPHS=1` vs default vs `GGML_CUDA_GRAPH_CHUNK_SIZE=0` vs `GGML_CUDA_GRAPH_OPT=1`, for decode (~2,270 nodes). `GRAPH_OPT` adds concurrent streams and more pool use, so watch VRAM.
2. FA:
   - Decode with q8_0 K/V uses the vec kernel without conversion.
   - Prefill with a quantized KV converts the K/V views to f16 inside the compute buffer, once per FA call.
   - For Qwen4, which has only 10 attention layers, A/B `-ctk f16 -ctv f16`: it removes the conversion and is the only HIP KV type that keeps the QSA sparse path.
3. MoE cache (master): `--moe-cache-mib 512 --moe-cache-cpu-share 0.5`. It keeps hot host experts on the GPU, but it costs VRAM, so test it only after the pool fix.
4. #32390's RDNA1 MMQ config table (`mmq-config-rdna1.cuh`: 256 threads, occupancy 3, 64 tiles; +10% on gfx1010). It is coupled to the v_pk_mad path, which is slower than native sdot4, so it would need the `-DGGML_NO_*_PK` defines to disable that path. Separability [unverified]. Low priority.
5. Not applicable: `GGML_HIP_MMQ_MFMA` and `GGML_HIP_ROCWMMA_FATTN` (no MFMA/WMMA). `GGML_CUDA_FORCE_CUBLAS` would make prefill depend more on rocBLAS memory, so skip it until VRAM is under control.
