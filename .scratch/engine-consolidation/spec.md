# Feature: the 5600M engine, consolidated

## Goal

One branch, one binary, one record: the fork's kept work on upstream master, with the split state
closed and every number in `ORDER_OF_EVENTS.md` attributable to a build.

## Context

- `engine/linux/ORDER_OF_EVENTS.md` — the record. Its Provenance section names the patches, but the
  work itself was spread over six branches and six worktrees, and the record's numbers were taken
  across several of them.
- `~/llama.cpp` — the fork. `vk-rdna1-kernels` and `vk-rdna1-ctx` were siblings from the same parent
  and each held half of the kept work.
- `engine/linux/patches/` — the portable form of that work, and the only copy of one commit
  (`fa-gqa-decode.patch`, from `a0b96790`, which no longer exists in the repository).

## Decisions

- 2026-10-21 — The two sibling branches are merged into `vk-rdna1` on upstream master (106 commits
  ahead of the old pin). Upstream's SLRU MoE cache is the eviction policy; the fork's expert profile
  rides on it as a refinement of *which* slot is evicted, so a hot expert survives a cold request
  while it can and a layer at its quota evicts one of its own slots first. With no profile and no
  quota the merged victim is upstream's exactly.
- 2026-10-21 — The one-sync patch and the host-overhead instrumentation go back into the tree. They
  were in the kit but not in any branch, which is how a "kept" change can be missing from the build
  that produced the numbers.
- 2026-10-21 — The kit's patches are regenerated from the consolidated branch and checked against a
  clean upstream checkout. A patch whose source commit is gone is a patch that cannot be rebased.
