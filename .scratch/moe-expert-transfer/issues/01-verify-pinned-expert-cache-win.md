# 01 — Verify the pinned-expert cache win, upstream and at the right thread count

Status: ready-for-human
Type: task
Feature: moe-expert-transfer

## Why this ticket exists

This supersedes an earlier draft of itself, which proposed a Vulkan "expert transfer path" workstream
(memory-type hint for the cache bank, re-test the AMD host-import exclusion). It was written before
reading `../MOE_CACHE_REVIEW.md` and `../arena/DESIGN.md`, which already own this ground — and the
review's measurements put the root cause somewhere the draft did not look: **pageable vs pinned host
memory, not memory-type flags.**

So there is no second workstream here. What is left is verification of one claim, plus the removal of
one confound in how that claim was measured.

## The claim to verify

`../MOE_CACHE_REVIEW.md` measures, on the 35B with `--load-mode none` (pinned `Vulkan_Host` experts):

| Placement | Arena | Hit rate | Uploaded/token | Decode tok/s |
|---|---:|---:|---:|---|
| `--n-cpu-moe 24 --load-mode none` | 1024 MiB | 69.43% | 63.8 MiB | **26.32, 24.37** |
| `--n-cpu-moe 26 --load-mode none` | 1536 MiB | 76.75% | 52.5 MiB | **26.23, 28.43** |
| `--n-cpu-moe 20 --load-mode none`, no cache | — | — | — | 12.80, 12.58 |

It reports the mechanism as: with the default mmap'd experts, every miss goes through ggml-vulkan's
`sync_staging` fallback (memcpy to a shared staging buffer + `ggml_vk_synchronize`), so the CPU waits on
the GPU per miss; with pinned experts the copy is a true async transfer-queue submission.

Two things in that table are unresolved, and both are measurement jobs:

1. **It used a study build of `libllama` that also pins the slot maps**, and says the upstream-binary
   check is pending. If the win needs the slot-map pinning, it is real but needs a patch; if it
   survives upstream, `../README.md`'s "skip the expert cache on this hardware" is wrong and must be
   rewritten.
2. **Every row is at `-t 2`.** `threads_35b.sh` now shows the CPU expert path is 64% faster at `-t 8`
   (11.43 → 18.70 tg64 at `--n-cpu-moe 20`). The cache's proposition is to *replace* that CPU path, so
   the comparison has been made at the one thread count that most flatters it.

## Deliverable

An interleaved, cooled A/B (`engine/linux/moe_cache_35b.sh`), under the shared GPU lock, crossing:

- binary: upstream tip vs the study build
- threads: `-t 2` vs `-t 8`
- cache: off vs `--moe-cache-mib 1024` and `1536`
- placement: `--n-cpu-moe 24` and `26` with `--load-mode none`

Rows go to `data/moe_cache_35b.csv`; the verdict to `../README.md` and back into the review.

## Constraints

- GPU access is arbitrated. Run everything under
  `/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-…/scratchpad/gpu.sh <cmd>`, which
  takes the lock and cools to 65 °C. Benchmarking without it has already made the ctx study mark one
  of its own rows `#contaminated`, and the same overlap voided one of ours (`data/moe_cache_35b.csv`).
- Keep every pinned host set under the GTT cap (7.75 GiB). `--cpu-moe --load-mode none` wants 11.5 GiB
  and reliably device-losts with `Not enough memory for command submission!`.
- Quote nothing under 10%.

## Comments

**2026-10-17 — the `-t 8` datapoint already exists, on the default path.** `--cpu-moe` 10.1 →
`--cpu-moe --moe-cache-mib 3072` 8.3 tok/s (−18% decode), one clean rep, then the next run
device-lost. That is the mmap'd path at `-t 8` and it is *still a loss*, which is consistent with the
review: `--cpu-moe` cannot be pinned (11.5 GiB host) and so cannot benefit. The interesting cell —
`--n-cpu-moe 24/26 --load-mode none` at `-t 8` — is still unmeasured.
