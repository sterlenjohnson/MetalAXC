#!/usr/bin/env python3
"""The expert-profile transfer, drawn: which pairs the cache keeps, and why.

The Strata work keeps its VRAM expert tier ranked by routing frequency over a
whole trace.  llama.cpp's MoE cache is a plain LRU that admits whatever the
prompt touched first.  The fork's --moe-cache-profile reads the same STRP
ranking and marks the listed pairs as hot.

The measurements say three things, and the drawing says them at once:

  - the arena's SIZE sets the hit rate (640 MiB -> 55.6%, 1024 MiB -> 68.6%),
  - the profile decides WHICH pairs fill those slots, and
  - a ranking from a DIFFERENT trace is worse than no ranking at all, because
    a protected expert this prompt does not want occupies a slot this prompt
    would have used.

    python3 engine/linux/profile_diagram.py > profile.svg
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_linux_vs_macos import Canvas, FG, MUTED, GRID, LINUX, MACOS, LINUX_UP

W, H = 1020, 512

INK = "#14201f"
COOL = "#e8f4f1"
HOT = "#fdeee2"


def bar(c, x, y, w, h, frac, fill, label, value):
    """A horizontal bar with its value at the end."""
    c.rect(x, y, w, h, "#f0f3f2", rx=3)
    c.rect(x, y, max(w * frac, 2), h, fill, rx=3)
    c.text(x + w + 8, y + h - 2, value, size=11, anchor="start", fill=INK)
    c.text(x - 8, y + h - 2, label, size=10.5, anchor="end", fill=MUTED)


def main():
    c = Canvas(W, H)

    c.text(24, 30, "The expert cache: the arena sets the hit rate, the profile sets which experts fill it",
           size=15, anchor="start", weight="700", fill=INK)
    c.text(24, 48, "32k prompt, Qwen3.6-35B-A3B, 26 cached layers, 8 of 256 experts active per token per layer.",
           size=11.5, anchor="start", fill=MUTED)

    # ---------------- left: the arena sets the hit rate --------------------
    c.text(40, 84, "1.  THE ARENA SETS THE HIT RATE", size=11.5, anchor="start", weight="700", fill=MUTED)
    bx, bw = 210, 330
    rows = [("640 MiB", 55.57, MACOS, "55.57%"),
            ("768 MiB", 62.64, MACOS, "62.64%"),
            ("896 MiB", 65.82, MACOS, "65.82%"),
            ("1024 MiB", 68.60, LINUX, "68.60%"),
            ("1152 MiB", 68.77, LINUX, "68.77%")]
    for i, (lab, v, col, txt) in enumerate(rows):
        y = 104 + i * 26
        bar(c, bx, y, bw, 15, v / 100.0, col, lab, txt)
    c.text(40, 250, "the ladder's own rows: the hit rate is a function of the",
           size=11, anchor="start", fill=INK)
    c.text(40, 265, "arena, not of the depth and not of the profile.",
           size=11, anchor="start", fill=INK)

    # ---------------- right: the profile's ranking has to match ------------
    c.text(40, 305, "2.  THE PROFILE'S RANKING HAS TO MATCH THE LIVE ROUTING",
           size=11.5, anchor="start", weight="700", fill=MUTED)

    cards = [
        (40, MACOS, "no profile", "the plain LRU", "55.57%", "12754 MiB", "the baseline"),
        (370, MACOS, "a foreign profile", "Strata's ranking, another trace", "54.16%", "13185 MiB", "WORSE than the LRU"),
        (700, LINUX, "this workload's own", "3869 pairs, saved from the live run", "57.66%", "12285 MiB", "the only one that pays - in the cache"),
    ]
    for x, col, title, sub, hit, up, note in cards:
        c.rect(x, 322, 300, 96, "#ffffff", rx=6)
        c.rect(x, 322, 300, 96, "none", rx=6, stroke=col, width=1.5)
        c.text(x + 12, 342, title, size=12, anchor="start", weight="700", fill=INK)
        c.text(x + 12, 358, sub, size=10, anchor="start", fill=MUTED)
        c.text(x + 12, 378, f"hit rate {hit}", size=11.5, anchor="start", weight="700", fill=col)
        c.text(x + 150, 378, f"uploaded {up}", size=11, anchor="start", fill=MUTED)
        c.text(x + 12, 398, note, size=10.5, anchor="start", fill=MUTED)

    # ---------------- the mechanism, stated --------------------------------
    c.rect(40, 432, 940, 66, "#fbf4ea", rx=6)
    c.rect(40, 432, 940, 66, "none", rx=6, stroke="#c98a3d", width=1.4)
    c.text(58, 452, "The mechanism: protecting a hot expert from a different trace takes a slot away from an expert this prompt does want,",
           size=11, anchor="start", fill="#8a5a20")
    c.text(58, 468, "so the protection has to be a SUBSET of the layer's share, never the whole of it.",
           size=11, anchor="start", fill="#8a5a20")
    c.text(58, 484, "But the hit rate is NOT the decode's critical path: the upload runs at ~93 MiB/s on a 12 GB/s link, and the CPU's 26 expert layers cost ~53 ms of a 48 ms token.",
           size=10.5, anchor="start", fill=MUTED)

    return c.svg()


if __name__ == "__main__":
    sys.stdout.write(main())
