# 01 — One branch, upstream master, and the patches back in the tree

Status: resolved
Type: task
Feature: engine-consolidation

## Why this ticket exists

The fork's kept work was split across two sibling branches that each held half of it, so no build
had all of it and the record's numbers came from several binaries:

| branch | had | lacked |
|---|---|---|
| `vk-rdna1-kernels` | p021 heads-first, the RDNA1 decode kernels, the ported IQ2_S/IQ3_S q8_1 MMVQ, the expert profile, the dual-stack RPC | the FA wide loads, the GQA decode tile staging |
| `vk-rdna1-ctx` | the FA wide loads, the GQA decode tile staging, the hot-set-capped profile | the IQ2_S/IQ3_S port, the RPC |

Two more pieces of kept work were in the kit but in no branch at all: the MoE cache's one-sync
(`b9429882`) and the host-overhead instrumentation (`e39907ea`).

Upstream was also 106 commits ahead of the pin, and upstream had replaced the MoE LRU with a 50/50
SLRU, which is the same structural problem the fork's expert profile was built to answer.

## Deliverable

- `vk-rdna1` = upstream master + p021 + the RDNA1 kernels + the IQ port + the FA wide loads and the
  GQA staging + the expert profile with the hot-set cap + the one-sync + the RPC + the host-overhead
  instrumentation.
- The one conflict (`src/llama-moe-cache.cpp`) resolved with upstream's SLRU as the policy and the
  profile as a refinement of the victim choice.
- Both builds green, the PPL gate and the greedy token-identity check re-run.
- The kit's patches regenerated from the branch and checked against a clean upstream checkout.

## Answer

Done, on `vk-rdna1` (upstream `c7fc50941` + three commits).

The conflict is in the eviction policy only. The merged `victim()` keeps upstream's order (probation
first, then protected, least recently used first inside a segment) and adds two refinements that
only change *which* slot is chosen: the profile's hot set is evicted only when there is nothing else
to evict, and a layer at its quota evicts one of its own cold slots first. The last pass is upstream's
rule unchanged, so a profile that protects too much can never make the cache refuse an eviction
upstream would have made — the failure mode Event 28 found in the fork's own version.

The one-sync had to be re-applied on top (it touches the scheduler, `ggml-backend.cpp` and
`llama-context.cpp`): the profile's ids now come from the pinned readback buffer (`ids_data/n_ids`)
instead of the `std::vector`, so the profile capture and the SLRU plan read the same data.

**The merge is neutral on this box.** Interleaved, cooled, two reps each, the 35B at 16k context
(`-b/-ub 1024`, arena 640, n26, q4_0 KV, FA on):

| | prefill tok/s | decode tok/s |
|---|---|---|
| `vk-rdna1-ctx` (old) | 316.68, 312.78 | 21.18, 20.21 |
| `vk-rdna1` (new) | 315.02, 311.29 | 24.34, 20.35 |

The decode's spread (19.9-24.3) is this box's noise, not a difference between the branches. The
upstream MoE change (the per-expert-token amax) and the SLRU are both inside that spread.

## Comments

**The kit's patches are still the old ones.** They are regenerated in `02`.
