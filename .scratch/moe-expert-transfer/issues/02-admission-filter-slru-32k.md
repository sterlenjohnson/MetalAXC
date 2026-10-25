# 02 — Admission filter + tunable protected fraction + windowed telemetry, priced at 32k

Status: resolved
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 52 (ladder hit rates 62.48 -> 57.06 -> 54.30%), upstream research in Event 52's open items

## Why this ticket exists

The 35B ladder's MoE-cache hit rate falls with depth (62.48 -> 57.06 -> 54.30 percent over
2k -> 32k -> 64k) while uploads grow (10770 -> 13119 MiB). The upstream thread
(llama.cpp issue #20757, discussion #28248) names the levers: SLRU + frequency-gated admission
(+8-15 pt over plain LRU in the PoC), a protected-segment fraction around 80 percent, and
windowed per-layer telemetry. The tree already ships the SLRU (probation/protected, promote on
hit, quotas + hot-set protection from a profile) — what it lacked is the admission gate, the
tunable fraction, and windowed counters. All three are now in `src/llama-moe-cache.cpp`, each
behind an env with the shipped default (plain SLRU):

- `GGML_MOE_ADMIT_MIN=K` — a miss whose expert has been requested fewer than K-1 times gets its
  slot as a TRANSIENT entry: it serves the request, is the first kind of slot the next eviction
  takes, and is never promoted; the K-th request admits it for good. K=1 (default) = plain SLRU.
- `GGML_MOE_PROTECTED_FRACTION=num/den` — protected-segment size; default 1/2 = the shipped
  demote threshold exactly.
- `LLAMA_MOE_CACHE_STATS_WINDOW=N` — one line per N cached decode ubatches: window hits/misses/
  hit rate/uploaded plus the distinct-expert working set per layer (mean/max) — the working-set
  curve the #28248 thread asks for, sampled by window.

## The measurement

`engine/linux/moe_ab_35b.sh` — the ladder's 32k protocol (128k ctx, q4_0 KV, FA, ncm 26,
arena 640, -b/-ub 1024, -t 8, SMC-following cap, cooled to 65 C, watchdog 100 C), interleaved:

- plain: `GGML_MOE_ADMIT_MIN=1 GGML_MOE_PROTECTED_FRACTION=1/2` (the shipped SLRU)
- gated: `GGML_MOE_ADMIT_MIN=2 GGML_MOE_PROTECTED_FRACTION=8/10` (the PoC's settings)

Window telemetry (64) on both arms. Each arm's run must log its startup policy line matching
its env, else the CSV row is flagged `arm-mismatch` — Event 51's lesson that a gate test that
passes is not a kernel test. CSV: `engine/linux/data/moe_slru_32k.csv`.

## The expected shapes

Event 28's law says the cache is not on the decode's critical path (upload ~93 MiB/s on a
12 GB/s link; the token's budget is the host's 26 expert layers). So the expected outcome is a
hit-rate gain and an uploaded-MiB drop — a real improvement to the cache — with decode inside
the noise floor. The break-even rule (hit >= 1 - PCIe_BW/RAM_BW ~ 84 percent on this box) says
the slot-pool arms stay unprofitable until the hits rise that far; this ticket prices the
hit-rate levers themselves, not the pool.

## Result

(2026-10-25, Event 53, `data/moe_slru_32k.csv` + `data/moe_ab_window_32k.csv`)

Negative on the cache, null on the clock, one keeper:

- plain (admit 1, protected 1/2): hits 57.06%, uploaded 12328.9 MiB - identical in both reps
  (Event 28's determinism, reconfirmed); prefill 253.09/243.73, decode 20.51/20.10 tok/s.
- gated (admit 2, protected 8/10): hits 56.39%, uploaded 12519.5 MiB (+190.5 MiB, +1.5%) -
  identical in both reps; prefill 245.66/245.40, decode 20.84/20.28 tok/s.
- decode delta +1.2%, inside the 3% spread this box resolves; mem peaks 91-98 vs 97-98 C.

The mechanism: on this fork every miss must upload because the slot is where the expert is
computed, so admission cannot keep first-seen experts out of the arena - it only reorders
evictions - and an 80% protected segment without a live profile overruns Event 28's subset rule
(protection must be a subset of each layer's share; a majority-protected arena demotes into churn
and evicts the experts the working set asks for next). The shipped 50/50 is the knee at 640 MiB.

Keeper: `LLAMA_MOE_CACHE_STATS_WINDOW` - 208 window lines measured the working-set curve
(cold 6.89% over the first 64 layer-copies, steady 42-70%; working set 25.5 -> 12-18
experts/layer). The tree commit is f937352d3; defaults are the plain SLRU, every lever env-gated.

Status: resolved (as a null with a keeper). The slot pool stays behind the 84% break-even line;
what remains: arena size at shallow depths, live-profile pinning with the histogram pre-flight,
decode-side overlap re-priced under the cap.
