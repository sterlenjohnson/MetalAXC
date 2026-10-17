# Feature: MoE expert transfer and pinned-host expert placement

## Goal

Close the question "does `--moe-cache-mib` pay on this box?", on the **upstream binary** and at a
thread count that does not already favour the alternative it is being compared against.

Scope is verification, not a new Vulkan path. The Vulkan-side work belongs to
`engine/linux/arena/DESIGN.md`, and what "adaptive KV" means here is that design's Phase 2
(per-layer KV types) — not a separate project.

## Context

- `engine/linux/MOE_CACHE_REVIEW.md` — measured cost model for the cache on this machine: PCIe Gen3 x8,
  pinned upload 6.9 GB/s vs pageable 4.4 GB/s (and 1.75 GB/s at single-expert granularity), the
  `sync_staging` stall on every mmap'd miss, the 7.75 GiB GTT cap that `--cpu-moe` exceeds.
- `engine/linux/arena/DESIGN.md` — the four-phase arena plan (per-layer KV placement, per-layer KV
  types, the placement planner, opt-in streaming), with Phase 2 being the adaptive-KV feature.
- This feature directory holds only the open verification question: `issues/01`.

## Decisions

- 2026-10-17 — Feature opened, then narrowed within the hour. An initial draft here proposed a
  Vulkan-side expert-transfer patch (a memory-type hint for the cache bank, re-testing the AMD
  host-import exclusion). It was withdrawn once `MOE_CACHE_REVIEW.md` and `arena/DESIGN.md` turned up:
  they already cover the expert path, with measurements, and the review puts the root cause where the
  draft did not look — pageable vs pinned host memory, not memory-type flags. Keeping it would have
  created a second, competing plan for the same ground.
- 2026-10-17 — Adaptive-KV is not an open workstream here. It is `arena/DESIGN.md` Phase 2, owned by
  the arena effort.
