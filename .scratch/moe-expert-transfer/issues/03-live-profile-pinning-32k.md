# 03 - live-profile pinning: the decode-trace STRP ranking against the plain SLRU

Status: resolved (full profile negative; top-4 subset flips the deterministic channels
Type: measurement
Feature: moe-expert-transfer
Depends on: Event 54 (byte-bound regime), Event 52 (profile knobs ship in the tree), Event 28 (subset rule)

## Context

Event 52's lever list ranked live-profile pinning (lever 5) behind the closed
admission family; Event 54's q6_Kt null sharpened why: at 2k decode the uploads run at
~60-78% of the pinned-PCIe ceiling, so the decode is byte-bound and the only
byte-neutral lever is raising the hit rate (each hit = zero upload). The break-even
line from Event 52 (hit >= 1 - PCIe_BW/RAM_BW = ~84%) keeps slot pools out; the SLRU
itself can still be biased with a live trace.

The pieces already ship in the fork: `--moe-cache-profile-save` writes a STRP ranking
(the live per-layer histogram `expert_counts`, ranked by request count);
`--moe-cache-profile` loads it, `set_hot_top`/quota scaling enforces Event 28's subset
rule (the hot set must be a subset of each layer's share), and the loader prints the
proof line `moe_cache: loaded profile %s: N ranked pairs`.

## Protocol

Capture: 32k protocol (p31000, ncm 26, arena 640) with 2048 generated tokens so the
counts are a decode trace, not prefill noise; profile saved to
/tmp/opencode/q36_strp.bin.

A/B (`engine/linux/moe_pin_35b.sh`): 32k ladder protocol, interleaved, two reps per
arm, window telemetry on (LLAMA_MOE_CACHE_STATS_WINDOW=64), arm proof from the
profile-load line (inverse check for plain), greedy-text byte-identity check
(slot placement must not change the math).

## Expected shape

If the live ranking bites: hits rise (57% baseline), uploads fall, decode rises -
the #28248 rule applies: the score is tokens, not hits; and Event 28's rule says a
FOREIGN ranking loses. A 32k-decode trace applied at 32k is same-distribution by
construction; the transfer question (2k capture -> 32k) is a follow-up.

## Result

Full profile (5762 pairs, all counted experts): **negative**.
`data/moe_pin_full_32k.csv` - hits 54.80 vs 57.06 (-2.26 points, deterministic per
arm), uploaded 12977.54 vs 12328.93 MiB (+5.3%), decode 20.36-20.47 vs 20.84-21.08
(-2.6%, inside the 3% floor), prefill unchanged, greedy byte-identical, all rows
`ok`. Mechanism: Event 28's overrun verbatim - the save ranks every counted expert,
the hot set becomes the layer's whole expert set, victim selection falls to the plain
coldest rule.

Top-4 subset (104 pairs, offline truncation, `data/q36_strp_top4.bin`): **deterministic
channels flip positive by a hair**. `data/moe_pin_top4_32k.csv` - hits 57.47 vs 57.06
(+0.41 points) and uploaded 12209.05 vs 12328.93 MiB (-0.97%), both deterministic per
arm and in the direction Event 28 prescribed; decode 21.31/20.55 vs 20.71/20.20 =
+2.3%, inside the 3% floor; prefill +0.16% (transfer free); greedy byte-identical.
Protocol note: the rep-2 pinned run touched 101 C and the junction watchdog killed it
(row carries no measurement, excluded); the deeper-cooled replay (62 C, 66 jct settle)
reproduced the pinned arm's deterministic numbers exactly (57.47 / 12209.05).

Conclusion: pinning at P = 4 is alive in direction, unproven in magnitude. Next: the
P sweep (2/4/8), capture-side truncation (ticket 04), 2k price of the pinned arm.
