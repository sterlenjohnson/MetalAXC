# The patch series

Ten patches, in order, on top of upstream `llama.cpp` master (`c7fc50941`).  They are the whole of
the fork's kept work, one commit each, and they are the *portable* form of the branch
`vk-rdna1` in `~/llama.cpp` — the same ten commits, in the same order.

Apply them in order to a clean checkout:

```sh
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
git -C ~/llama.cpp checkout c7fc50941
cd ~/llama.cpp
for p in /path/to/engine/linux/patches/[0-9][0-9]-*.patch; do
    git apply "$p" || echo "FAILED: $p"
done
```

The result is byte-identical to the branch: that is checked, not asserted (the patches are
`git format-patch` output from the branch itself).

| # | what it is | the switch it carries |
|---|---|---|
| 01 | p021 heads-first dispatch order | `GGML_VK_DISABLE_P021_MR` |
| 02 | the RDNA1 decode kernels: Q1_0 int-dot mat-vec, lane-per-block Q2_0/Q4_0 MMVQ, FA split_k | `GGML_VK_DISABLE_Q1_0_MMVQ` / `_Q2_0_MMVQ_T` / `_Q4_0_MMVQ_T` / `_FA_QSPLIT` |
| 03 | the backend-ops perf shapes for the above | (tests only) |
| 04 | the ported IQ2_S/IQ3_S int8 mat-vec kernels | `GGML_VK_DISABLE_MMVQ` |
| 05 | the MoE cache's expert profile, and the MTP head's layer count | `--moe-cache-profile` / `--moe-cache-profile-save`, `GGML_MOE_HOT_FRACTION` |
| 06 | the dual-stack (IPv6) RPC transport | (IPv6 literals) |
| 07 | the FA wide loads, the GQA decode tile staging, and the hot set capped below the quota | `GGML_VK_DISABLE_FA_WIDE` / `_RS1` / `_DS4` / `_FA_GQA` |
| 08 | one blocking wait per cached layer instead of three | `LLAMA_MOE_CACHE_SYNC_LEGACY` |
| 09 | the per-slot host profiler, the plan cache, the submit divider, the fast greedy | `GGML_HOST_PROF` / `GGML_VK_PLAN_CACHE` / `GGML_VK_SUBMIT_DIV` / `LLAMA_GREEDY_FAST` |
| 10 | the host profiler's prompt-phase report (the prefill's split against the clock) | (part of `GGML_HOST_PROF`) |
| 11 | the rows one integer mat-vec workgroup computes | `GGML_VK_MMVQ_ROWS=N` (measured: a null on this card) |
| 12 | the PCIe traffic accounting, by source | `LLAMA_PCIE_STATS=1` (off by default) |
| 13 | the pipeline-parallel path is a dead end on this VRAM budget | (a measurement, no flag) |

## The two that are not applied

- `iq2xxs_mmvq_rejected.patch` — a measured loss (3% on the dense path), kept for the record.
- `moe-no-pcie-decode.patch` — the no-upload decode mode (a loss for the decode) and, more usefully,
  the **PCIe byte accounting** (`LLAMA_PCIE_STATS=1`): it counts every host↔device byte by source
  and prints per-token tables.  It is the instrument the prefill's upload wants, and it does not
  apply cleanly on top of this series (it was written against the pre-merge tree) — see
  `.scratch/35b-prefill-pcie/`.

## `old/`

The previous patch set, kept for provenance.  It was written against upstream `2a667032d` and does
**not** apply to the current upstream: `rdna1-decode-kernels`, `rdna1-fa-wide-loads` and
`fa-gqa-decode` all fail on `ggml-vulkan-types.h`.  One of them (`fa-gqa-decode.patch`, from
`a0b96790`) had lost its source commit entirely — it was the only copy — which is why the series is
now generated from the branch and checked against a clean checkout.
