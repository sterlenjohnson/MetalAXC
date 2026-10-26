# 04 - capture-side profile truncation: `--moe-cache-profile-save` writes every counted pair

Status: ready-for-agent
Type: tree change
Feature: moe-expert-transfer
Depends on: Event 55 (full profile negative because the save has no subset cap)

## Context

Event 55's full-profile pinning run priced negative at 32k (hits 54.80 vs 57.06,
uploaded +5.3%), and Event 28's subset rule explains the shape: the STRP save writes
EVERY pair with count > 0 - after a 2048-token decode trace that is 221 of 256 experts
per cached layer (5762 pairs). Loaded whole, the hot set is the layer's entire expert
set, the hot-avoidance pass of victim selection finds no room, and eviction falls to
the plain coldest rule the 50/50 SLRU was built to beat.

Event 55 repaired this OFFLINE: a 12-line python transform truncates the saved file to
the top 4 pairs per layer (104 pairs, header rewritten, `n_top = n_ranked = 104`).
That transform should live in the capture path so the profile is a subset by
construction.

## Change

`src/llama-moe-cache.cpp`, the STRP save in `impl::~impl()`: after ranking by count
descending, keep the top `per_layer` pairs of each layer before writing the header and
the pair list. `per_layer` from an env knob (`LLAMA_MOE_PROFILE_HOT`, default 4, 0 =
write the full ranking = today's behavior). The loader needs no change:
`set_hot_top` already enforces the per-layer cap, so a truncated file and a
full file loaded through `set_hot_top(..., per_layer)` take the same path.

## Acceptance

- Save with the knob writes `min(per_layer, counted)` pairs per layer and a header
  whose `n_ranked` matches the pair list.
- A profile written by the new save, loaded at 32k, prints the same proof line and
  matches the offline-transform file byte-for-byte at the same `per_layer`.
- No decode-path changes, no test-backend-op changes (this is llama-layer code).

## Result

(pending)
