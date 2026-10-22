#!/usr/bin/env python3
"""Prune a Strata STRP expert profile to the pairs that fit in llama.cpp's cache.

The transfer
------------
Strata keeps its VRAM expert tier ranked by routing frequency over a whole
trace (`tools/make_profile.py`), and its own comment records why that matters:

    a profile ranked by routing frequency over a whole trace is what the plan's
    h = 0.6447 refers to, and compulsory-miss measured 0.4864 because it fills
    with whatever the prompt touched FIRST

llama.cpp's MoE cache is a plain LRU: it admits whatever the prompt touched
first and evicts the least recently used, so it lands in the same 0.4864
compulsory-miss regime.  The `--moe-cache-profile` flag in the fork reads a
STRP profile and marks the listed pairs as "hot", so they are not evicted.

Why this tool exists
--------------------
The shipped profile ranks ALL 10 240 (layer, expert) pairs of the 35B - every
expert in the model.  Marking all of them hot makes the protection useless:
the eviction path's "find a non-hot slot" search walks the whole LRU and
finds nothing, so it falls back to evicting the head, which is exactly the
LRU behaviour the profile was meant to replace.

The profile therefore has to be pruned to the number of slots the cache
actually has.  With the 640 MiB arena llama.cpp reports 596 slots spread over
26 layers, so the top 596 ranked pairs are the ones worth protecting.

    python3 engine/linux/prune_expert_profile.py IN.bin --slots 596 -o OUT.bin
    python3 engine/linux/prune_expert_profile.py IN.bin --slots 596 --per-layer-out

The output is the same STRP format, so it is what `--moe-cache-profile` reads.
"""
import argparse
import struct
import sys
from collections import defaultdict

MAGIC = b"STRP"
HEADER = "<5I"          # version, n_layer, n_expert, slots, n_ranked
PAIR = "<HH"            # layer, expert


def read_profile(path):
    blob = open(path, "rb").read()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a STRP profile")
    ver, n_layer, n_expert, slots, n_ranked = struct.unpack_from(HEADER, blob, 4)
    pairs = [struct.unpack_from(PAIR, blob, 24 + 4 * i) for i in range(n_ranked)]
    return dict(version=ver, n_layer=n_layer, n_expert=n_expert,
                slots=slots, n_ranked=n_ranked, pairs=pairs)


def write_profile(path, n_layer, n_expert, pairs):
    out = bytearray()
    out += MAGIC
    out += struct.pack(HEADER, 1, n_layer, n_expert, len(pairs), len(pairs))
    for layer, expert in pairs:
        out += struct.pack(PAIR, layer, expert)
    with open(path, "wb") as f:
        f.write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--slots", type=int, required=True,
                    help="the cache's slot count - the number of pairs to keep")
    ap.add_argument("--per-layer-out", action="store_true",
                    help="also write the per-layer share of the kept pairs")
    ap.add_argument("--layers", default="",
                    help="comma-separated layer indices to keep pairs for (default: all). "
                         "llama.cpp's cache only covers the layers whose experts are on the "
                         "GPU, so pairs for the CPU-side layers are dead weight in the ranking.")
    args = ap.parse_args()

    p = read_profile(args.infile)
    print(f"{args.infile}: {p['n_ranked']} ranked pairs, "
          f"{p['n_layer']} layers x {p['n_expert']} experts")

    pairs = p["pairs"]
    if args.layers:
        want = {int(x) for x in args.layers.split(",") if x.strip() != ""}
        pairs = [(l, e) for (l, e) in pairs if l in want]
        print(f"  filtered to layers {sorted(want)}: {len(pairs)} pairs remain")

    keep = pairs[:args.slots]
    write_profile(args.out, p["n_layer"], p["n_expert"], keep)

    per = defaultdict(int)
    for layer, _ in keep:
        per[layer] += 1
    print(f"wrote {args.out}: {len(keep)} pairs (the top {args.slots} of the ranking)")
    print(f"  layers touched: {len(per)} of {p['n_layer']}")
    counts = sorted(per.items())
    print(f"  per layer: {', '.join(f'{l}:{c}' for l, c in counts)}")

    if args.per_layer_out:
        print("\n  the model has 8 of 256 experts active per token per layer,")
        print("  so the top pairs are what the routing touches most often.")


if __name__ == "__main__":
    main()
