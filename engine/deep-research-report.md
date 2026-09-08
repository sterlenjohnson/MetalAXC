# Optimizing Prism llama.cpp Vulkan + MoltenVK on Radeon Pro 5600M

## Executive summary

The measurements point to a much narrower problem than “Vulkan is slow on Intel Macs.” The Radeon Pro 5600M is capable of good llama.cpp throughput through MoltenVK, and its **8 GB of HBM2 provides 394 GB/s of theoretical memory bandwidth**. The limiting behavior at short-context, batch-one decode is instead dominated by **attention-path dispatch, reduction, synchronization, and quantized-cache decode overhead**. AMD specifies the 5600M as a 40-CU RDNA GPU with 8 GB HBM2 and 394 GB/s bandwidth. citeturn11search2 Your earlier pure-Vulkan results—up to 39.09 tok/s for Bonsai 8B Q1, 10.58 tok/s for Ternary Bonsai 27B, and 17.76 tok/s for Gemma 12B—already demonstrate that the GPU is useful when the kernel path is efficient. fileciteturn0file1

The new Ternary Bonsai measurements are especially diagnostic. Converting throughput to time per generated token shows:

| Model | F16/F16, FA off | F16/F16, FA on | **FA added latency** | Q8K/F16V, FA off | **Q8-K added latency** |
|---|---:|---:|---:|---:|---:|
| Bonsai 1.7B | 9.71 ms | 34.32 ms | **+24.61 ms** | 37.23 ms | **+27.52 ms** |
| Bonsai 4B | 16.46 ms | 46.17 ms | **+29.71 ms** | 48.73 ms | **+32.28 ms** |
| Bonsai 8B | 27.26 ms | 54.23 ms | **+26.97 ms** | 56.47 ms | **+29.20 ms** |
| Mean | — | — | **+27.10 ms** | — | **+29.67 ms** |
| Population σ | — | — | **2.09 ms** | — | **1.97 ms** |

Here “Q8-K” means **a `q8_0` K cache**, not a Q8_K model-weight format.

The near-constant penalty across 1.7B, 4B and 8B is the strongest clue. It is difficult to explain as raw HBM2 bandwidth consumption because the amount of model-weight work differs substantially among those models. It is much more consistent with an **N=1 decode-path cost that is weakly dependent on model size**: extra FA workgroups, split-K temporary storage and resolve dispatches, workgroup/subgroup reductions, MoltenVK command encoding/synchronization, or an inefficient quantized-K matvec/dequant path. This is an inference from your measurements, not yet a GPU timestamp measurement.

Current upstream llama.cpp provides an unusually strong source-level match for that hypothesis. In the Vulkan backend, one-query-row FA is explicitly forced onto the **scalar FA path**; the code subsequently applies a `split_k` heuristic that has no N=1-specific cap. When `split_k > 1`, the backend dispatches the main FA kernel, calls `ggml_vk_sync_buffers()`, and then dispatches `pipeline_flash_attn_split_k_reduce`. The shader itself stores intermediate output plus the softmax `M` and `L` values whenever `k_num > 1`. citeturn18view0turn18view1turn18view3turn14view5 That is the first place I would attack.

The second major discovery is that the **MoltenVK 1.4.2 subgroup fix solved a correctness problem, but llama.cpp's Apple/AMD workarounds may now be overly conservative**. MoltenVK PR #2755 reduced AMD's maximum subgroup size from 64 to 32 after demonstrating that 64-wide Metal simdgroup operations produced incorrect behavior on RDNA GPUs, including a Radeon Pro 5500M. The fix was merged July 11, 2026 and specifically restored correct llama.cpp Flash Attention behavior at 32 lanes. citeturn21view1 Yet current upstream llama.cpp still unconditionally disables `subgroup_arithmetic` **and** `subgroup_shuffle` for AMD under `__APPLE__`. citeturn21view0 If Prism `9ca265a57` contains the same workaround, MoltenVK 1.4.2 creates an opportunity to re-enable those capabilities conditionally and benchmark them rather than automatically falling back.

My implementation priority is therefore:

| Priority | Change | Why |
|---|---|---|
| **Highest** | Instrument actual FA `split_k`, dispatch count and GPU duration | Establish where the 27 ms goes |
| **Highest** | Cap decode `split_k` at 1, then sweep 1/2/4/current | Current code explicitly inserts an extra sync + resolve at `split_k>1` |
| **High** | Test MoltenVK-1.4.2 trusted subgroup path | Current Apple/AMD blanket disables may now be stale |
| **High** | Q8-K fused/in-register dot path | ~30 ms Q8 penalty is almost certainly not justified by memory traffic at p128 |
| **Medium** | Force `SubGroupSize=0` | Excellent diagnostic for shuffle-vs-barrier cost |
| **Medium** | Extend old-RDNA `vec4` shuffle workaround to MoltenVK | Existing upstream workaround already targets RDNA1/2 elsewhere |
| **Medium** | `MVK_CONFIG_FAST_MATH_ENABLED=1` and submission tuning | Almost-free A/B tests |
| **After kernel work** | DSpark 27B placement/verification | Could amortize N=1 costs, but 8-GB VRAM placement is critical |

The principal goal should not be “make Flash Attention always on.” It should be:

> **Build a low-overhead N=1 decode path, and use bandwidth-oriented FA only when context length or speculative verification makes it beneficial.**

That distinction matters because your FA prompt results are already mostly healthy, while decode is where the pathology lives.

## Measured evidence and root-cause model

### The fixed-cost signature

Your Ternary Bonsai results provide an unusually clean experiment because the three models span a large throughput range while using the same Prism/MoltenVK/Radeon stack.

The raw FA-off → FA-on decode changes were:

```text
1.7B     103.00  → 29.14 tok/s
4B        60.77  → 21.66 tok/s
8B        36.68  → 18.44 tok/s
```

In percentages, those look dramatically different. In **milliseconds per token**, however:

```text
FA overhead

1.7B  |█████████████████████████          | 24.61 ms
4B    |██████████████████████████████     | 29.71 ms
8B    |███████████████████████████        | 26.97 ms

mean                                             27.10 ms
```

The Q8-K measurements are even more striking:

```text
q8_0 K-cache overhead, F16 V, FA off

1.7B  |████████████████████████████       | 27.52 ms
4B    |████████████████████████████████   | 32.28 ms
8B    |█████████████████████████████      | 29.20 ms

mean                                             29.67 ms
```

The standard deviations are only ~2 ms. That does **not prove** a single fixed driver cost, because the three architectures can have similar layer counts and similar attention dispatch structures. But it very strongly argues against the regressions being explained simply by “Q8 performs more arithmetic” or “FA reads too much memory.” The right experiment is now to decompose one generated token into GPU encoder/dispatch intervals.

### Why prompt processing and decode separate so dramatically

Your prompt numbers remain nearly unchanged with FA:

| Model | Prompt FA off | Prompt FA on | Difference |
|---|---:|---:|---:|
| 1.7B | 75.51 | 77.40 | +2.5% |
| 4B | 28.26 | 27.39 | -3.1% |
| 8B | 15.91 | 15.80 | -0.7% |

That is precisely the sort of divergence expected when **large-N attention has enough work to amortize fixed kernel orchestration costs but N=1 decode does not**.

Current upstream Vulkan makes this distinction explicitly. `get_fa_tuning_params()` switches cooperative-matrix paths back to `FA_SCALAR` when `n_rows == 1`, with a source comment saying scalar is faster for that case. The scalar tuner then uses `block_rows = 1`, `block_cols = 64` for one row. citeturn18view4turn19view0

There is an additional wrinkle: GQA packing can turn the shader's effective `N` from one raw query row into the GQA ratio. The host code first records `N = neq1`, then, for small-N GQA, substitutes `N = gqa_ratio`. citeturn18view0 This means a decode-specific optimization should key off **the original `neq1 == 1`**, not only the later transformed `N`, or the optimization may miss GQA decode entirely.

The resulting conceptual data flow is:

```mermaid
flowchart LR
    subgraph Prompt["Prompt processing: raw N ≫ 1"]
        P1["128 query rows"] --> P2["Many independent Q rows"]
        P2 --> P3["FA workgroups already plentiful"]
        P3 --> P4["Reduction / launch costs amortized"]
        P4 --> P5["Prompt throughput ≈ unchanged"]
    end

    subgraph Decode["Autoregressive decode: raw N = 1"]
        D1["1 query row"] --> D2["Optional GQA packing"]
        D2 --> D3["Scalar FA path"]
        D3 --> D4{"split_k > 1?"}
        D4 -->|Yes| D5["FA writes O + M + L temporaries"]
        D5 --> D6["ggml_vk_sync_buffers()"]
        D6 --> D7["split_k_reduce dispatch"]
        D7 --> D8["Output"]
        D4 -->|No| D9["Direct output"]
    end
```

That graph mirrors current upstream source: raw N is derived from `neq1`; GQA can reshape the effective N; N=1 selects scalar FA; and split-K uses an intermediate buffer followed by explicit synchronization and a resolve dispatch. citeturn18view0turn18view1turn18view3

### Split-K is the most concrete candidate

Current upstream's FA host path initializes:

```cpp
uint32_t split_kv = KV;
uint32_t split_k  = 1;
```

but then estimates a split count from shader-core count and available workgroups. There is currently no special rule saying “raw N=1 decode should not split.” citeturn18view1

When a split is selected, the code reserves storage for:

```text
O matrix
M values
L values
× split count
× heads/batches
```

and then executes, conceptually:

```cpp
dispatch(flash_attention);
ggml_vk_sync_buffers(...);
dispatch(flash_attention_split_k_reduce);
```

instead of one direct-output dispatch. citeturn18view1turn18view3

The shader agrees with this design. When `p.k_num > 1`, it deliberately leaves final division to the split-K resolve shader and stores intermediate O/M/L state. citeturn14view5

A recent Vulkan performance investigation independently identified the same split-K machinery as a concern at token generation: split count rose with context length and increased workgroups, barriers and split-K reduction work. The issue author specifically asks whether split-K should be capped in token generation because the query side contains only one token. That report is useful corroborating evidence, but its barrier/cache explanation is a community hypothesis rather than a maintainer-confirmed root cause. citeturn15view0

For your **p128 decode case**, the first question to answer is therefore simply:

```text
What is split_k for every affected attention layer?
```

Do not infer it. Print it.

### The subgroup story changed with MoltenVK 1.4.2

MoltenVK PR #2755 is critical context. Before the fix, AMD devices could expose a 64-wide subgroup even though Metal's AMD simdgroup behavior did not correctly implement those 64-wide operations. The PR documents corruption on an x86 Mac with Radeon Pro 5500M and reports correct operation after reducing AMD max subgroup size to 32. citeturn21view1

That aligns with your earlier Ornith discovery: changing Gated Delta Net lane addressing from `gl_SubgroupInvocationID` to `gl_LocalInvocationID.x` restored coherent Vulkan output. fileciteturn0file1

But correctness and speed are separate. Current upstream llama.cpp still does this on Apple AMD:

```cpp
#ifdef __APPLE__
if (device->vendor_id == VK_VENDOR_ID_AMD) {
    device->subgroup_arithmetic = false;
}
...
if (device->vendor_id == VK_VENDOR_ID_AMD) {
    device->subgroup_shuffle = false;
}
#endif
```

citeturn21view0

That workaround predates the newly corrected 32-wide MoltenVK behavior. Therefore, **if Prism `9ca265a57` contains the same logic**, an important experiment is to trust MoltenVK 1.4.2's newly corrected subgroup implementation and re-enable those advertised subgroup operations behind an opt-in flag.

I would not make that unconditional. Older MoltenVK installations remain relevant, and the entire reason those workarounds existed was correctness.

### Subgroup reductions versus shared memory

The current FA shader already contains both implementations.

With `SubGroupSize > 0`, reductions use operations such as:

```glsl
subgroupShuffleXor(...)
```

and sometimes a small amount of shared memory to merge results across subgroups.

With `SubGroupSize == 0`, the shader uses the shared-memory fallback, repeatedly writing to threadgroup storage and placing `barrier()` calls between reduction stages. citeturn14view5

Current upstream even exposes this through the tuning state: `disable_subgroups` causes the pipeline specialization constant `SubGroupSize` to become zero. Intel's scalar FA path already uses this mechanism because of subgroup performance/correctness concerns. citeturn19view0turn19view2

So the requested “shared-memory FA” experiment does **not require a new attention algorithm**. It can be a small host-side pipeline-selection patch.

### The existing RDNA workaround is tantalizing

Current `flash_attn.comp` contains an explicit workaround for older AMD Windows GPUs:

```glsl
if (!OLD_AMD_WINDOWS) {
    Of[r][d] += subgroupShuffleXor(Of[r][d], s);
} else {
    Of[r][d] += FLOAT_TYPEV4(
        subgroupShuffleXor(vec4(Of[r][d]), s)
    );
}
```

The source comment says the `f16vec4` shuffle is problematic on AMD Windows RDNA2 and below, so the workaround promotes to a full `vec4` for the shuffle. citeturn14view5

The corresponding host-side condition currently covers AMD proprietary-driver GCN/RDNA1/RDNA2, **not MoltenVK**. citeturn17view1

Your 5600M is RDNA1. That does not prove the Windows workaround helps MoltenVK, but it is an unusually cheap and well-motivated A/B test.

### SPIR-V → MSL is part of the environment, not necessarily the 27-ms tax

MoltenVK translates Vulkan/SPIR-V shaders for execution through Metal, and it can dump both SPIR-V and generated MSL for inspection. Its configuration documentation exposes `MVK_CONFIG_SHADER_DUMP_DIR` specifically for dumping SPIR-V, generated MSL and pipeline shader lists. citeturn14view2

However, pipeline translation/compilation is not a credible explanation for a repeatable **per-generated-token** penalty once pipelines are cached. The more likely MoltenVK-specific contributors are:

```text
Vulkan command recording
        ↓
Metal command encoder construction
        ↓
shader dispatch
        ↓
barriers / resource synchronization
        ↓
Metal command-buffer scheduling
        ↓
GPU execution
```

or inefficient generated MSL inside the actual FA/Q8 kernel.

That distinction is important. A Metal System Trace should tell you whether the extra 27–30 ms consists of:

```text
one long-running compute kernel
```

or:

```text
many short kernels + gaps + synchronization
```

Those require very different fixes.

### Q8-K is probably a separate decode-path defect

The Q8-K result deserves to be separated from Flash Attention. Your fastest quantized-cache mode is:

```text
Q8 K / F16 V / FA off
```

yet it is ~30 ms/token slower than F16/F16. That means the primary Q8-K problem exists **without FA**.

Current upstream Flash Attention itself already contains an inline Q8_0 dequantization implementation. It binds packed Q8 buffers, performs packed `unpack8` operations, loads the block scale, converts a vector and consumes it directly in the FA shader. It does not inherently require materializing a full F16 K cache first. citeturn15view1 Current upstream also explicitly notes that Q8_0 takes a per-int decode path in an FA MMQ hot loop rather than some of the fast block paths used by lower-bit formats. citeturn14view4

Therefore the correct hypothesis for your **FA-off** Q8-K regression is broader:

> Prism's non-FA `Q × Kᵀ` path is either selecting an inefficient Q8 Vulkan matvec/matmul kernel, performing a separate conversion or synchronization, generating poor MSL for the packed-int operation, or otherwise failing to exploit the reduced memory traffic.

A standalone dequantization kernel is only one possibility. The trace needs to establish whether it actually exists before writing a fusion patch.

## Code hotspots and concrete patch proposals

The exact Prism `9ca265a57` source must be inspected locally because current upstream has continued to change substantially. The paths and snippets below are therefore **diff-level patch designs against the current architecture**, not claims that every line exists identically at Prism commit `9ca265a57`.

The relevant current primary sources are:

[ggml-vulkan.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp), especially FA tuning/dispatch. citeturn18view0turn18view1turn18view3  
[flash_attn.comp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp), especially subgroup reductions and split-K output. citeturn14view5  
[flash_attn_dequant.glsl](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl), especially packed Q8 handling. citeturn15view1  
[MoltenVK PR #2755](https://github.com/KhronosGroup/MoltenVK/pull/2755), for corrected AMD subgroup semantics. citeturn21view1  
[MoltenVK configuration parameters](https://github.com/KhronosGroup/MoltenVK/blob/main/Docs/MoltenVK_Configuration_Parameters.md), for fast math, command-buffer policy and shader dumps. citeturn14view0turn15view2

Start by mapping Prism exactly:

```bash
cd "$HOME/llama.cpp"

git rev-parse HEAD
# Expected:
# 9ca265a57f85f2117942490f421f64a226dd9847

rg -n \
  'get_fa_tuning_params|split_kv|split_k|k_num|pipeline_flash_attn_split|ggml_vk_sync_buffers' \
  ggml/src/ggml-vulkan

rg -n \
  'SubGroupSize|subgroupShuffleXor|OLD_AMD|disable_subgroups|subgroup_shuffle|subgroup_arithmetic' \
  ggml/src/ggml-vulkan

rg -n \
  'Q8_0|q8_0|dequant|mul_mv|mul_mat' \
  ggml/src/ggml-vulkan
```

It is also worth directly comparing Prism's Vulkan backend to current mainline in a second worktree:

```bash
git remote add ggml-upstream https://github.com/ggml-org/llama.cpp.git 2>/dev/null || true
git fetch ggml-upstream master

git diff \
  9ca265a57f85f2117942490f421f64a226dd9847..ggml-upstream/master \
  -- ggml/src/ggml-vulkan/ggml-vulkan.cpp \
     ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp \
     ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl
```

### Decode-specific split-K cap

This is the first patch I would implement.

The critical detail is to capture **raw decode N before GQA rewrites it**:

```cpp
const bool fa_single_token_decode = (neq1 == 1);
```

Then run the normal heuristic, but cap it immediately **before** the existing `if (split_k > 1)` code recomputes `split_kv`:

```diff
 uint32_t split_kv = KV;
 uint32_t split_k  = 1;

+const bool fa_single_token_decode = (neq1 == 1);
+const bool amd_moltenvk =
+    ctx->device->vendor_id == VK_VENDOR_ID_AMD &&
+    ctx->device->driver_id == vk::DriverId::eMoltenvk;

 // existing split_k heuristic
 ...

+if (fa_single_token_decode && amd_moltenvk) {
+    const char * value = getenv("GGML_VK_FA_DECODE_SPLIT_K");
+    if (value != nullptr) {
+        const uint32_t cap =
+            std::max(1u, static_cast<uint32_t>(std::stoul(value)));
+        split_k = std::min(split_k, cap);
+    }
+}

 if (split_k > 1) {
     split_kv = ROUNDUP_POW2(
         std::max(1u, KV / split_k), alignment);
     split_k = CEIL_DIV(KV, split_kv);
 }
```

`GGML_VK_FA_DECODE_SPLIT_K` is a **proposed experimental variable**, not an existing llama.cpp option.

Test:

```bash
GGML_VK_FA_DECODE_SPLIT_K=1 ...
GGML_VK_FA_DECODE_SPLIT_K=2 ...
GGML_VK_FA_DECODE_SPLIT_K=4 ...
unset GGML_VK_FA_DECODE_SPLIT_K   # current heuristic
```

Why `1` is special: current host code naturally skips the temporary buffer, `ggml_vk_sync_buffers()` and split-reduce dispatch when `split_k == 1`. citeturn18view3

Before benchmarking, add one temporary diagnostic:

```cpp
fprintf(stderr,
    "FA: rawN=%u N=%u KV=%u gqa=%u split_k=%u split_kv=%u "
    "Br=%u Bc=%u subgroup=%u\n",
    (unsigned) neq1,
    (unsigned) N,
    (unsigned) KV,
    (unsigned) gqa_ratio,
    (unsigned) split_k,
    (unsigned) split_kv,
    (unsigned) Br,
    (unsigned) Bc,
    (unsigned) fa_pipeline_state.subgroup_size);
```

The first result I want from the machine is not tok/s. It is a table like:

| Model/layer shape | raw N | effective N | KV | split_k current | split_k=1 runtime |
|---|---:|---:|---:|---:|---:|
| Bonsai 1.7B | 1 | ? | ~128–160 | **measure** | 1 |
| Bonsai 4B | 1 | ? | ~128–160 | **measure** | 1 |
| Bonsai 8B | 1 | ? | ~128–160 | **measure** | 1 |

If the current value is 2 or more at p128, this patch becomes extremely compelling.

A production heuristic should not immediately hard-code `split_k=1` forever. After context sweeps, something like:

```cpp
if (single_token_decode && moltenvk_amd) {
    if (KV < crossover_1)
        split_k = 1;
    else if (KV < crossover_2)
        split_k = std::min(split_k, 2u);
}
```

would preserve long-context parallelism.

### Force the shared-memory FA reduction

Current upstream already maps:

```cpp
params.disable_subgroups == true
```

to:

```cpp
SubGroupSize = 0
```

in the FA specialization constants. citeturn19view0turn19view2

An experimental patch therefore needs only an override after final FA tuning:

```diff
 tuning_params =
     get_fa_tuning_params(ctx->device, HSK, HSV, N, KV,
                          k->type, v->type, f32acc);

+if (ctx->device->vendor_id == VK_VENDOR_ID_AMD &&
+    ctx->device->driver_id == vk::DriverId::eMoltenvk &&
+    neq1 == 1 &&
+    getenv("GGML_VK_FA_FORCE_SHMEM") != nullptr) {
+    tuning_params.disable_subgroups = true;
+}
```

Again, `GGML_VK_FA_FORCE_SHMEM` is a proposed test variable.

The shader will then use its existing shared-memory reduction tree rather than `subgroupShuffleXor`. That path contains more explicit `barrier()` operations, so I do **not** predict it will necessarily be faster. Its primary value is diagnostic. citeturn14view5

Interpretation is straightforward:

| Outcome | Conclusion |
|---|---|
| Shmem dramatically faster | MoltenVK subgroup shuffle/MSL path is expensive |
| Similar speed | Fixed tax is elsewhere |
| Shmem much slower | Subgroup path works; focus on split-K/launches |
| Shmem fixes only certain models | Shape-specific subgroup issue |

### Extend the RDNA vec4 shuffle workaround to MoltenVK

Current mainline's old-AMD flag is selected only for AMD's proprietary driver and GCN/RDNA1/RDNA2. citeturn17view1

Make its semantic meaning broader:

```diff
-const bool old_amd_windows =
+const bool old_amd_shuffle_workaround =
     device->vendor_id == VK_VENDOR_ID_AMD &&
     device->driver_id == vk::DriverId::eAmdProprietary &&
     (device->architecture == AMD_GCN ||
      device->architecture == AMD_RDNA1 ||
      device->architecture == AMD_RDNA2);

+const bool force_mvk_vec4 =
+    device->vendor_id == VK_VENDOR_ID_AMD &&
+    device->driver_id == vk::DriverId::eMoltenvk &&
+    getenv("GGML_VK_MVK_VEC4_SHUFFLE") != nullptr;

 uint32_t flags =
     ...
-    (old_amd_windows ? 8 : 0);
+    ((old_amd_shuffle_workaround || force_mvk_vec4) ? 8 : 0);
```

That allows the existing shader branch to execute:

```glsl
FLOAT_TYPEV4(subgroupShuffleXor(vec4(Of[r][d]), s))
```

instead of shuffling the half vector directly. The existing source explicitly calls this a workaround for AMD RDNA2-and-older behavior. citeturn14view5

Risks are modest but real: promoting the shuffle can increase register pressure and execute more FP32 work. I would regard this as a **0-or-small-gain experiment**, not the leading explanation for 27 ms.

### Re-enable corrected MoltenVK 1.4.2 subgroup operations experimentally

This patch was not in the original requested list, but after examining current upstream I consider it important.

Current mainline explicitly discards advertised AMD subgroup arithmetic/shuffle support under Apple. citeturn21view0 MoltenVK 1.4.2 now corrects the AMD width that caused the underlying problem. citeturn21view1

Do not delete the compatibility workaround. Add an opt-in:

```diff
 #ifdef __APPLE__
 if (device->vendor_id == VK_VENDOR_ID_AMD) {
-    device->subgroup_arithmetic = false;
+    if (getenv("GGML_VK_MVK_TRUST_AMD_SUBGROUPS") == nullptr) {
+        device->subgroup_arithmetic = false;
+    }
 }
 ...
 if (device->vendor_id == VK_VENDOR_ID_AMD) {
-    device->subgroup_shuffle = false;
+    if (getenv("GGML_VK_MVK_TRUST_AMD_SUBGROUPS") == nullptr) {
+        device->subgroup_shuffle = false;
+    }
 }
 #endif
```

A production version should gate on:

```text
driver == MoltenVK
AND MoltenVK version >= fixed version
AND actual subgroup size == 32
```

rather than an environment variable.

For the experiment, the environment variable is safer and faster.

The validation bar is high: deterministic Llama, Gemma, Ornith/GDN and Bonsai smokes must all remain coherent.

### Q8-K: fuse dequantization into the decode dot product

The desired dataflow is:

```text
Bad possibility

Q8 K in HBM2
    ↓
dequant dispatch
    ↓
temporary F16/F32 K
    ↓
barrier
    ↓
Q × Kᵀ
```

versus:

```text
Desired

packed Q8 K in HBM2
    ↓
vector load
    ↓
unpack int8 + block scale in registers
    ↓
dot with Q immediately
    ↓
accumulate
```

Current upstream FA already provides the building block:

```glsl
#define FA_DEQUANT4_Q8_0(BUF) {                         \
    const i8vec2 v0 = unpack8(                           \
        int32_t(BUF.data[a_offset + ib].qs[iqs / 2 ])    \
    ).xy;                                                \
    const i8vec2 v1 = unpack8(                           \
        int32_t(BUF.data[a_offset + ib].qs[iqs / 2 + 1]) \
    ).xy;                                                \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) *       \
        FLOAT_TYPEV4(v0.x, v0.y, v1.x, v1.y);            \
}
```

The exact source is in [`flash_attn_dequant.glsl`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl). citeturn15view1

For Prism's non-FA attention path, first use `rg` and the trace to determine whether its existing Q8 mul-mat/mul-mv shader already does that. If it does, **do not create another fusion kernel**; tune the existing one.

If it does not, add an N=1 K-cache specialization conceptually resembling:

```glsl
for each q8 block of K:
    load scale once
    load packed int8 vectors with aligned integer loads

    unpack several elements at once

    // Never write dequantized K to storage.
    acc += dot(
        float_or_half_vector(q_fragment),
        scale * float_vector(q8_values)
    )

reduce acc
write one QK score
```

Specific goals for RDNA1/MoltenVK:

```text
one scale conversion per Q8 block, not per element
aligned 32/64/128-bit packed loads
dequantized values live only in registers
no Vulkan_Host buffer
no global F16 K temporary
no queue synchronization between dequant and dot
one workgroup/head at short context
split only after a measured context crossover
```

Because current upstream FA Q8 decoding uses packed Q8 storage directly, it is a useful functional reference even if Prism's non-FA graph has a different kernel structure. citeturn15view1

The key point is that **Q8 cache should save memory bandwidth**. At p128, where the K cache itself is tiny, its 30-ms penalty says the arithmetic/orchestration cost overwhelms that saving. At large context, a properly fused packed path should become increasingly attractive.

### MoltenVK fast math and command-buffer policy

MoltenVK's current documented default for `MVK_CONFIG_FAST_MATH_ENABLED` is `2`: fast math is enabled, but individual Vulkan shader float-control requirements can constrain the available transformations. Value `1` always enables Metal fast math. MoltenVK says fast math can significantly improve shader floating-point performance, at the cost of strict IEEE-754 behavior. citeturn14view0

So test:

```bash
MVK_CONFIG_FAST_MATH_ENABLED=0
MVK_CONFIG_FAST_MATH_ENABLED=2
MVK_CONFIG_FAST_MATH_ENABLED=1
```

Do **not** compare only `1` against whatever happened to be in the environment.

Also keep:

```bash
export MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS=0
```

as an explicit control. MoltenVK documents `0` as the fastest mode: one Metal command buffer is encoded for the Vulkan command buffers included in a `vkQueueSubmit()`. It is also the default. citeturn15view2

Current upstream llama.cpp exposes another useful lever:

```text
GGML_VK_MAX_NODES_PER_SUBMIT
```

with a default maximum of 100 nodes before a submission. citeturn21view0

After the FA tests, sweep:

```bash
GGML_VK_MAX_NODES_PER_SUBMIT=50
GGML_VK_MAX_NODES_PER_SUBMIT=100
GGML_VK_MAX_NODES_PER_SUBMIT=200
GGML_VK_MAX_NODES_PER_SUBMIT=500
```

provided Prism `9ca265a57` actually contains the variable:

```bash
rg -n 'GGML_VK_MAX_NODES_PER_SUBMIT' ggml/src/ggml-vulkan
```

This will distinguish **queue-submit/Metal-command-buffer cost** from barriers inside a single Vulkan command buffer.

## Validation matrix and exact benchmark procedure

Your recorded stable starting point is the official Prism fork at `9ca265a57f85f2117942490f421f64a226dd9847`, Vulkan only, explicit Radeon `Vulkan0`, `--no-host`, and token embedding placed on the GPU. fileciteturn0file0 Your detailed runs also establish substantial thermal variance, so a patch should not be accepted based on one benchmark. fileciteturn0file1

### Reproducible worktree and build

Avoid changing the known-good tree:

```bash
cd "$HOME/llama.cpp"

git worktree add \
  "$HOME/llama-prism-fa" \
  9ca265a57f85f2117942490f421f64a226dd9847

cd "$HOME/llama-prism-fa"
```

Build the baseline:

```bash
cmake -S . -B build-vk-base \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_METAL=OFF \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=Apple \
  -DGGML_NATIVE=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=ON

cmake --build build-vk-base --parallel 8 \
  --target \
  llama-bench \
  llama-completion \
  llama-server \
  llama-parallel \
  llama-batched-bench
```

Those core build choices match the configuration that has already produced pure-Vulkan results on the 5600M. fileciteturn0file0

Environment:

```bash
export VK_ICD_FILENAMES=\
/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json

export MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS=0
export MVK_CONFIG_FAST_MATH_ENABLED=2

vulkaninfo --summary
brew info molten-vk
```

Record:

```bash
git rev-parse HEAD
system_profiler SPDisplaysDataType
```

### Exact reproduction benchmark

Use your existing p128/n32 no-warmup conditions first:

```bash
BENCH="$HOME/llama-prism-fa/build-vk-base/bin/llama-bench"

COMMON=(
  --device Vulkan0
  -ngl 99
  -sm none
  -mg 0
  --no-host 1
  -t 8
  -tb 8
  -p 128
  -n 32
  -b 128
  -ub 128
  -r 1
  --no-warmup
)
```

Then:

```bash
"$BENCH" -m "$M17" "${COMMON[@]}" \
  -ctk f16 -ctv f16 -fa 0

"$BENCH" -m "$M17" "${COMMON[@]}" \
  -ctk f16 -ctv f16 -fa 1

"$BENCH" -m "$M17" "${COMMON[@]}" \
  -ctk q8_0 -ctv f16 -fa 0
```

Repeat for:

```bash
"$M4"
"$M8"
```

The first acceptance criterion is that the reproduced numbers remain in the neighborhood of:

| Model | F16 FA-off generation | F16 FA-on | Q8K/F16V FA-off |
|---|---:|---:|---:|
| 1.7B | 103.00 | 29.14 | 26.86 |
| 4B | 60.77 | 21.66 | 20.52 |
| 8B | 36.68 | 18.44 | 17.71 |

If not, stop comparing patches until temperature and software state explain the discrepancy.

### Statistical benchmark after reproduction

For real patch evaluation, **allow warmup** and use several repetitions:

```bash
COMMON_STABLE=(
  --device Vulkan0
  -ngl 99
  -sm none
  -mg 0
  --no-host 1
  -t 8
  -tb 8
  -p 128
  -n 128
  -b 128
  -ub 128
  -r 5
)
```

No `--no-warmup` here.

The longer `n128` decode interval reduces the influence of timing noise.

Record both mean and variance. A 3–5% change is not convincing on this laptop unless it repeats across cooled runs; your previous test history has shown much larger thermal movement than that. fileciteturn0file1

### Split-K experiment

With the proposed patch:

```bash
for SK in 1 2 4 8; do
    echo "=== split_k cap $SK ==="

    GGML_VK_FA_DECODE_SPLIT_K="$SK" \
    "$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
      -ctk f16 -ctv f16 -fa 1
done

echo "=== normal heuristic ==="

env -u GGML_VK_FA_DECODE_SPLIT_K \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

Do 1.7B first because its 9.71-ms FA-off baseline makes overhead easiest to see.

Then 8B.

Only then run every model.

### Subgroup/shared-memory matrix

```bash
# Stock subgroup path
env -u GGML_VK_FA_FORCE_SHMEM \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1

# Shared-memory reduction
GGML_VK_FA_FORCE_SHMEM=1 \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

Combine with split-K:

```bash
GGML_VK_FA_DECODE_SPLIT_K=1 \
GGML_VK_FA_FORCE_SHMEM=1 \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

That four-cell factorial is important:

| Split-K | Reduction | What it isolates |
|---|---|---|
| current | subgroup | baseline |
| 1 | subgroup | split/resolve cost |
| current | shmem | subgroup cost |
| 1 | shmem | both removed/changed |

### Vec4 and subgroup-trust matrix

Run these independently before combining them:

```bash
GGML_VK_MVK_VEC4_SHUFFLE=1 \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

Then:

```bash
GGML_VK_MVK_TRUST_AMD_SUBGROUPS=1 \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

Then:

```bash
GGML_VK_MVK_TRUST_AMD_SUBGROUPS=1 \
GGML_VK_MVK_VEC4_SHUFFLE=1 \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

Every subgroup-trust run should be accompanied by deterministic output smokes on at least:

```text
Ternary Bonsai 1.7B
Ternary Bonsai 8B
Gemma
Ornith with the GDN patch
```

because MoltenVK's subgroup problem was a **correctness** problem before it was a performance question. citeturn21view1

### Fast-math matrix

```bash
for FM in 0 2 1; do
    echo "=== MVK fast math = $FM ==="

    MVK_CONFIG_FAST_MATH_ENABLED="$FM" \
    "$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
      -ctk f16 -ctv f16 -fa 0

    MVK_CONFIG_FAST_MATH_ENABLED="$FM" \
    "$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
      -ctk f16 -ctv f16 -fa 1
done
```

MoltenVK documents `2` as the default and `1` as unconditionally enabling Metal fast math. citeturn14view0

Also run Q8:

```bash
MVK_CONFIG_FAST_MATH_ENABLED=1 \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk q8_0 -ctv f16 -fa 0
```

If fast math helps FA but not Q8, the two overheads are less likely to share an arithmetic bottleneck.

### Context crossover experiment

This may be the most important benchmark after split-K:

```bash
for P in 128 512 2048 4096 8192 16384 32768; do
    echo "=== context/prompt $P ==="

    "$BENCH" -m "$M17" \
      --device Vulkan0 \
      -ngl 99 -sm none -mg 0 --no-host 1 \
      -t 8 -tb 8 \
      -p "$P" -n 128 \
      -b 128 -ub 128 \
      -r 3 \
      -ctk f16 -ctv f16 -fa 0

    "$BENCH" -m "$M17" \
      --device Vulkan0 \
      -ngl 99 -sm none -mg 0 --no-host 1 \
      -t 8 -tb 8 \
      -p "$P" -n 128 \
      -b 128 -ub 128 \
      -r 3 \
      -ctk f16 -ctv f16 -fa 1

    "$BENCH" -m "$M17" \
      --device Vulkan0 \
      -ngl 99 -sm none -mg 0 --no-host 1 \
      -t 8 -tb 8 \
      -p "$P" -n 128 \
      -b 128 -ub 128 \
      -r 3 \
      -ctk q8_0 -ctv f16 -fa 0
done
```

Record milliseconds/token, not only tok/s.

The possible outcomes distinguish causes:

| Curve | Interpretation |
|---|---|
| FA penalty stays ~27 ms | fixed orchestration/dispatch component |
| FA penalty grows with context | kernel/KV work increasingly significant |
| FA eventually beats non-FA | FA implementation is sound but crossover is high |
| Q8 penalty stays ~30 ms | fixed Q8 kernel/dispatch/dequant overhead |
| Q8 penalty shrinks and becomes positive | bandwidth savings finally dominate |
| Q8 penalty grows | poor quantized kernel itself |

### Inspect the actual generated MSL

MoltenVK supports shader dumping through `MVK_CONFIG_SHADER_DUMP_DIR`. citeturn14view2

```bash
rm -rf /tmp/mvk-fa-shaders
mkdir -p /tmp/mvk-fa-shaders

MVK_CONFIG_SHADER_DUMP_DIR=/tmp/mvk-fa-shaders \
"$BENCH" -m "$M17" "${COMMON_STABLE[@]}" \
  -ctk f16 -ctv f16 -fa 1
```

Then:

```bash
find /tmp/mvk-fa-shaders -type f -maxdepth 2 -print

rg -n \
  'simd_shuffle|threadgroup|barrier|half4|float4|char|uchar' \
  /tmp/mvk-fa-shaders
```

Compare dumps for:

```text
stock subgroup
vec4 shuffle
SubGroupSize=0
Q8 K
```

The interesting question is whether SPIR-V Cross/Metal turns what looks like a small Vulkan operation into repeated conversions or large threadgroup-memory sequences.

## HBM2 utilization, memory placement, and DSpark

### The 5600M is nowhere near an obvious bandwidth roof

The Radeon Pro 5600M's headline memory bandwidth is **394 GB/s**. citeturn11search2

Your cooled Prism 27B run reported:

```text
Vulkan model buffer: 6,822.71 MiB
generation:          10.58 tok/s
```

fileciteturn0file1

As a deliberately rough streaming proxy:

```text
6.82 GiB × 10.58 tokens/s
≈ 72.2 GiB/s
≈ 77.5 GB/s
```

or only about **20% of 394 GB/s**.

That is not a real hardware-counter measurement: not every allocated byte necessarily has identical access frequency, caches matter, and low-bit kernels have substantial unpack/compute overhead. But it is enough to show that there is no evidence the 5600M is simply saturating HBM2 at 10.6 tok/s.

Prism's own Bonsai 27B model card reinforces the intended optimization direction: it reports approximately **186 GB/s of weight streaming on M5 Pro** for the low-bit target and describes single-sequence decode as bandwidth-oriented on that platform. citeturn21view7 The hardware differs, so 186 GB/s is not a 5600M target guarantee; it is evidence that the compressed representation can sustain far more aggregate memory traffic when the runtime path is efficient.

The optimization objective on the 5600M should therefore be:

```text
HBM2
 │
 ├── packed model weights ───────────────┐
 │                                       │
 ├── packed Q8 KV ─→ register dequant ───┼─→ arithmetic
 │                                       │
 └── recurrent/KV state ─────────────────┘

Avoid:
HBM → temporary → barrier → temporary → kernel
HBM → host-visible bounce → GPU
small dispatch → wait → small dispatch → wait
```

### Preserve the placement that already works

Your pure-Vulkan tests found that:

```bash
--device Vulkan0
-ngl 99
-sm none
-mg 0
--no-host
-ot token_embd.weight=Vulkan0
```

kept all model compute on the Radeon, while the host-visible staging buffers remained small. fileciteturn0file1

You also already tested:

```bash
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
```

on Gemma and saw performance fall from approximately 10.64/17.76 to 9.42/15.07 tok/s. fileciteturn0file1

So **do not globally disable host-visible video memory** as an HBM2 optimization. The goal is to keep hot model/KV tensors GPU-local while preserving whatever MoltenVK staging path is efficient for small control/output transfers.

### Q8 should be a bandwidth win only after the kernel is fixed

At 1024 context in your GPT-OSS test:

```text
F16 K/V allocation:   30.00 MiB
Q8 K/V allocation:    15.94 MiB
```

a roughly 47% reduction. fileciteturn0file1

But your new Bonsai data demonstrate that Q8 K costs roughly 30 ms/token at short context.

This means the current policy should remain:

| Mode | K | V | FA | Purpose |
|---|---|---|---|---|
| **Performance** | F16 | F16 | model-specific | short/medium context |
| **Capacity** | Q8 | F16 | off when possible | reduce K footprint |
| **Maximum KV saving** | Q8 | Q8 | on | memory-bound long context |

After Q8 fusion, the ideal outcome is that the **capacity profile becomes competitive with F16**, particularly at large context where K traffic becomes substantial.

### DSpark placement on an 8-GB discrete GPU

Prism's Ternary Bonsai 27B repository ships a dedicated six-layer DSpark drafter. The published Q4_1 drafter file is approximately **1.95 GB**, but Prism says the drafter-unique serving weights are only approximately **0.5 GB** when embeddings and the output head are shared with the resident target. Its CUDA result reports an accepted length of about 3.7 at depth 4 and a 98 → 131.8 tok/s, 1.34× decode improvement on H100. Prism explicitly says the batch-one Apple-Silicon path does not yet amortize verification, so those speedups cannot be assumed for your Mac. citeturn21view7turn21view9

The official artifact is here: [prism-ml/Ternary-Bonsai-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf). citeturn13search2

Your 5600M reports ~8176 MiB VRAM, and the successful 27B run allocated 6822.71 MiB for the Vulkan model buffer. fileciteturn0file1 That leaves nominally:

```text
8176.00
-6822.71
--------
1353.29 MiB
```

**before** KV, compute buffers, Metal/MoltenVK allocations, display usage and other overhead.

Therefore:

```text
27B target                         ~6.82 GiB measured Vulkan buffer
full Q4_1 DSpark file             ~1.95 GB
---------------------------------------------------------------
naïve independent residency       does not fit safely in 8 GB
```

But:

```text
27B target                         ~6.82 GiB
DSpark unique serving weights     ~0.5 GB claimed
---------------------------------------------------------------
shared-tensor implementation      potentially feasible
```

Prism's ~0.5-GB claim specifically assumes sharing target embeddings/output-head tensors. citeturn21view7

The placement strategy should therefore be:

| Strategy | Recommendation |
|---|---|
| Target GPU + **shared** DSpark unique tensors GPU | **Best case; test first** |
| Target GPU + drafter partially CPU | Test only if tensor sharing is absent |
| Move major target weights to CPU to fit full drafter GPU | Usually unattractive |
| Target + full independent 1.95-GB drafter GPU | **Reject if VRAM overcommits** |

The target should have placement priority. It performs every verification pass and touches the expensive 27B stack; sacrificing target residency to accelerate a six-layer drafter can easily erase the speculative gain.

This conclusion is consistent with your GPT-OSS experiments: once Vulkan allocation exceeded or approached available physical VRAM, technically successful execution could become catastrophically slow. fileciteturn0file1

DSpark is nevertheless highly relevant to the FA work because verification changes the target's workload from repeated one-token operations toward multi-token verification:

```mermaid
flowchart LR
    A["Normal AR"] --> B["N=1 target"]
    B --> C["FA / attention"]
    C --> D["one accepted token"]
    D --> B

    E["DSpark"] --> F["draft up to 4"]
    F --> G["target verifies block"]
    G --> H["accept ~τ tokens"]
    H --> F
```

If your 25–30-ms cost is truly associated with one-row dispatch/synchronization, DSpark may amortize part of it. If the cost is instead a long-running shader proportional to each verified token, it will not.

That makes DSpark an **excellent diagnostic after the FA trace**, not a substitute for fixing FA.

## Metal System Trace and shader-level profiling

Apple explicitly recommends Metal System Trace in Instruments for seeing CPU, GPU and memory work on a common timeline; its Metal performance tools also expose hardware counters and can reveal over-serialization by showing GPU work that fails to overlap. citeturn22view0turn22view1 Apple additionally documents profiling support for non-Apple GPUs, which is directly relevant to the discrete Radeon in this Mac. citeturn21view4

### Capture procedure

First confirm the installed trace template:

```bash
xcrun xctrace list templates | grep -i "Metal"
```

With an Xcode version exposing the expected template, a command-line capture can be attempted along these lines:

```bash
xcrun xctrace record \
  --template "Metal System Trace" \
  --output /tmp/bonsai-fa.trace \
  --launch -- \
  "$BENCH" \
    -m "$M17" \
    --device Vulkan0 \
    -ngl 99 \
    -sm none \
    -mg 0 \
    --no-host 1 \
    -t 8 -tb 8 \
    -p 128 -n 128 \
    -b 128 -ub 128 \
    -ctk f16 -ctv f16 \
    -fa 1 \
    -r 1
```

If the installed `xctrace` does not expose the Metal template for CLI launch, open Instruments:

```bash
open -a Instruments
```

choose **Metal System Trace**, and launch or attach to `llama-bench`.

Apple's current Metal tooling also exposes `gpucapture`, `gpudebug` and `metalperftrace` for command-line-oriented GPU investigation. citeturn22view0

### Add labels before profiling

Metal traces are much more useful when the underlying Vulkan dispatches are identifiable.

Instrument `ggml_vk_dispatch_pipeline()` or its Prism equivalent with `VK_EXT_debug_utils` labels using:

```text
pipeline->name
FA raw N
KV
split_k
K type
V type
```

Conceptually:

```cpp
"FA scalar N1 KV160 split2 f16/f16"
"FA split-k resolve k2"
"QK mul_mv q8_0"
"softmax"
"V matmul f16"
```

Even if MoltenVK's Metal presentation does not preserve every Vulkan label perfectly, internal timestamp/logging alongside labels will give a one-to-one event map.

### What to measure

The most useful trace table for each generated token is:

| Metric | Why it matters | Diagnosis |
|---|---|---|
| **FA main kernel GPU duration** | Measures actual shader cost | Long duration = shader problem |
| **split-K reduce duration** | Isolates second pass | Large = split architecture problem |
| **gap FA → reduce** | Driver/barrier cost | Large gap = synchronization |
| **GPU idle between layers** | Launch/serialization | Repeated gaps explain fixed tax |
| **Metal encoder/CB count** | MoltenVK overhead | Too many = submission issue |
| **CPU command encoding time** | Translation layer overhead | High CPU time = command path |
| **GPU occupancy** | Kernel parallelism | Low = insufficient work/resource limits |
| **occupancy limiter** | Registers/threadgroup memory | Identifies why occupancy is low |
| **device-memory bandwidth** | HBM2 utilization | Low + slow = not bandwidth-bound |
| **cache activity/hit rate** | Split temp/KV behavior | Poor locality points to memory hierarchy |
| **ALU/SIMD activity** | Q8 unpack cost | High ALU + low bandwidth = dequant-bound |
| **threadgroup-memory traffic** | Shmem reduction cost | High after `SubGroupSize=0` is expected |
| **barrier/stall intervals** | Reduction synchronization | Directly tests subgroup hypothesis |

Apple notes that low occupancy can result from threadgroup-memory/resource constraints or a compute grid that simply lacks enough work, so occupancy needs to be interpreted together with workload size and resource limiters. citeturn21view5

### Expected trace signatures

A **split-K/launch problem** should look approximately like:

```text
FA compute       ███
sync/gap            █████
split resolve            ██
next layer                  ███
sync/gap                       █████
```

The desired result after `split_k=1`:

```text
FA compute       █████
next layer            █████
next layer                 █████
```

A **bad subgroup kernel** looks different:

```text
FA kernel        ██████████████████████████
next FA                                      █████████...
```

with little GPU idle time. In that case split-K is not the main answer; compare `SubGroupSize=32`, `0`, and the vec4 workaround.

A **Q8 separate-dequant problem** would expose:

```text
Q8 dequant    ███████
barrier              ███
QK dot                  █████
```

A fused implementation should reduce it to:

```text
Q8 QK fused   ███████
```

A **bad in-kernel Q8 implementation** instead appears as one long Q8 QK kernel with:

```text
low HBM bandwidth
high ALU/conversion activity
poor SIMD utilization
```

In that case the optimization belongs inside the packed Q8 shader rather than in graph fusion.

### Use the generated MSL as a second-level profiler

For each important variant:

```bash
export MVK_CONFIG_SHADER_DUMP_DIR="/tmp/mvk-shaders-$VARIANT"
```

MoltenVK will dump generated shader material for inspection. citeturn14view2

Compare:

```bash
diff -ru \
  /tmp/mvk-shaders-subgroup \
  /tmp/mvk-shaders-shmem

diff -ru \
  /tmp/mvk-shaders-half-shuffle \
  /tmp/mvk-shaders-vec4-shuffle
```

Look specifically for:

```text
simd_shuffle_xor use
half ↔ float conversion
threadgroup arrays
threadgroup_barrier calls
integer unpack sequences
unexpected scalarization
repeated scale conversion
wide temporary vectors
```

This is how to separate a **Vulkan algorithm problem** from a **SPIR-V→MSL code-generation problem**.

## Performance targets, risk, and implementation roadmap

The following are engineering estimates, not promises. They are deliberately expressed as **recoverable fractions of your measured tax** rather than pretending we already know which kernel consumes the time.

### Scenario-based throughput targets

Suppose a patch removes 50%, 75% or 90% of the *extra* FA latency while leaving the FA-off model time unchanged.

| Model | Current FA on | If 50% tax removed | If 75% removed | If 90% removed | FA-off ceiling |
|---|---:|---:|---:|---:|---:|
| 1.7B | 29.1 t/s | **45.4** | **63.0** | **82.2** | 103.0 |
| 4B | 21.7 | **31.9** | **41.9** | **51.5** | 60.8 |
| 8B | 18.4 | **24.5** | **29.4** | **33.4** | 36.7 |

The same calculation for Q8-K:

| Model | Current Q8K/F16V | 50% Q8 tax removed | 75% removed | 90% removed | F16 ceiling |
|---|---:|---:|---:|---:|---:|
| 1.7B | 26.9 t/s | **42.6** | **60.3** | **80.3** | 103.0 |
| 4B | 20.5 | **30.7** | **40.8** | **50.8** | 60.8 |
| 8B | 17.7 | **23.9** | **28.9** | **33.1** | 36.7 |

Those are useful acceptance thresholds. A Q8 patch that takes the 1.7B from 26.9 → 30 t/s is technically faster but has not solved the fundamental problem. A result in the 50–60 t/s range would indicate that a large portion of the fixed overhead had actually been eliminated.

### Patch impact and compatibility assessment

| Patch | Plausible planning impact | Confidence | Main risk |
|---|---|---|---|
| Decode `split_k=1` | **5–20+ ms/token** if resolve/sync dominates | High priority, medium confidence | Less parallelism at long KV |
| Decode split sweep 1/2/4 | Finds crossover | High | None beyond performance |
| Trust MoltenVK 1.4.2 subgroups | 0–meaningful gain across multiple kernels | Medium | Correctness on affected shaders |
| `SubGroupSize=0` | Diagnostic; could be slower or faster | High diagnostic value | More barriers/shmem |
| RDNA1 vec4 shuffle | 0–small/medium | Low-medium | More registers/FP32 work |
| Fast math `1` | 0–single-digit %, occasionally more | Medium-low | Numerical differences |
| Larger node submission | 0–several ms if queue overhead matters | Medium-low | Driver timeout/latency |
| Q8 fused decode dot | **Potentially recover a large fraction of ~30 ms** | Medium after profiling | New shader correctness |
| DSpark | Potential positive only after placement/verify tuning | Medium-low on this GPU | VRAM + verification cost |

The vec4 and shmem changes are particularly valuable because they can **disprove hypotheses cheaply**, even if they produce no final speedup.

### Recommended implementation order

The following sequence minimizes the risk of optimizing the wrong thing.

```mermaid
gantt
    title Radeon Pro 5600M Vulkan optimization experiment sequence
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d

    section Baseline and instrumentation
    Reproduce p128 measurements          :a1, 2026-08-10, 1d
    Log FA shape and split_k             :a2, 2026-08-10, 2d
    Metal System Trace baseline          :a3, 2026-08-11, 1d

    section Flash Attention
    split_k 1/2/4/current sweep          :b1, 2026-08-11, 2d
    subgroup vs shmem                    :b2, 2026-08-12, 2d
    MoltenVK subgroup trust A/B          :b3, 2026-08-13, 1d
    RDNA vec4 shuffle A/B                :b4, 2026-08-13, 1d

    section MoltenVK runtime
    fast-math matrix                     :c1, 2026-08-14, 1d
    command submission sweep             :c2, 2026-08-14, 1d

    section Quantized KV
    Trace Q8 K path                      :d1, 2026-08-15, 1d
    Q8 packed-dot optimization           :d2, 2026-08-15, 3d
    long-context crossover sweep         :d3, 2026-08-17, 2d

    section Speculation and regression
    DSpark placement matrix              :e1, 2026-08-18, 1d
    correctness and thermal regression   :e2, 2026-08-18, 2d
```

The **first implementation milestone** should be a build that prints, for every FA dispatch:

```text
rawN
effective N
KV
GQA
FA path
Br/Bc
subgroup size
split_k
split_kv
K/V types
```

The **second milestone** is `GGML_VK_FA_DECODE_SPLIT_K={1,2,4}`. Given the source structure, this has the best combination of explanatory power, low implementation cost, and potential gain.

The **third milestone** is a four-way comparison:

```text
subgroup + current split
subgroup + split1
shmem    + current split
shmem    + split1
```

That cleanly decomposes the two leading FA hypotheses.

The **fourth milestone** should test whether llama.cpp's Apple/AMD subgroup disable remains necessary under MoltenVK 1.4.2. MoltenVK's AMD width fix is now upstream and explicitly targets the incorrect 64-lane behavior that originally caused llama.cpp failures. citeturn21view1 Current llama.cpp's Apple AMD blanket disable therefore deserves revalidation rather than assumption. citeturn21view0

Only after those results should substantial shader work begin on Q8. The Q8 trace must first answer:

```text
Is there a separate dequant dispatch?
Is Q8 using mul_mv or generic mul_mat?
How long is that kernel?
What bandwidth does it reach?
Does it use subgroup or shmem reduction?
Is the generated MSL vectorized?
```

Then either eliminate a conversion dispatch or optimize the existing packed-Q8 dot kernel.

### Assumptions and limits

The empirical latency calculations in this report come directly from the benchmark matrices supplied in this conversation. Earlier model-placement, Vulkan-buffer, thermal and GPT-OSS measurements come from your uploaded project records. fileciteturn0file0 fileciteturn0file1

The code analysis uses **current upstream llama.cpp as the primary source for locating and understanding the modern Vulkan FA machinery**. Prism commit `9ca265a57` is the required deployment target, but it may predate some of the current structures—notably newer FA tuning and asymmetric K/V dequant work. Therefore every diff above should first be reconciled against the local Prism tree with `rg` and `git diff`; it should not be pasted blindly into `9ca265a57`.

The ~27-ms FA and ~30-ms Q8-K figures are **end-to-end incremental decode latency**, not measured kernel durations. They establish the performance signature; Metal System Trace and/or Vulkan timestamp queries must determine how much belongs to shader execution versus dispatch/synchronization.

The split-K hypothesis is stronger than the other hypotheses because current Vulkan source concretely shows an extra temporary path, synchronization call and resolve dispatch at `split_k > 1`. citeturn18view1turn18view3 It is still a hypothesis until your Prism build logs the actual split values and the trace measures their cost.

The shared-memory reduction is intentionally a diagnostic. Current shader source shows that it replaces subgroup shuffle with multiple shared-memory writes and barriers, so there is no architectural reason to assume it will automatically be faster. citeturn14view5

Likewise, MoltenVK's subgroup=32 fix is primarily a **correctness fix**. The fact that 32-wide subgroup operations now work correctly does not itself establish that they are faster than shared-memory reductions on RDNA1. citeturn21view1

Finally, DSpark should be judged by **effective accepted-token throughput and total VRAM**, not drafter speed alone. Prism's official drafter is target-specific, uses a six-layer architecture, has a ~1.95-GB Q4_1 artifact, claims ~0.5 GB unique serving weights with target tensor sharing, and delivers a measured CUDA gain while failing to amortize batch-one verification in Prism's Apple-Silicon implementation. citeturn21view7turn21view9 On the 5600M, that makes DSpark especially interesting *after* the N=1 Vulkan path is understood: successful block verification could transform the very workload shape that is currently paying the ~25–30-ms penalty.

The central optimization hypothesis is therefore precise and testable:

> **The Radeon Pro 5600M is not fundamentally short of HBM2 bandwidth. The current short-context decoder is failing to feed that bandwidth efficiently because tiny attention and quantized-cache operations carry disproportionate Vulkan/MoltenVK reduction, dispatch, and synchronization cost. First eliminate unnecessary N=1 split/reduce work; then restore the fastest safe 32-lane subgroup path under MoltenVK 1.4.2; then make Q8 K remain packed from HBM2 load through the QK dot product.**

That sequence offers a realistic path from the present **~27–30 ms/token of avoidable-looking overhead** toward a decode path whose time once again scales primarily with the model bytes and KV bytes being streamed rather than with fixed backend machinery.