#!/usr/bin/env python3
"""Generate the Linux (RADV) vs macOS (MoltenVK) comparison charts as plain SVG.

Data source: engine/linux/README.md, "Measured results: Linux (RADV) vs macOS
(MoltenVK)". Host: MacBookPro16,4 / i9-9880H / Radeon Pro 5600M + UHD 630,
Fedora 44, Mesa 26.2.3 RADV, llama.cpp 2a667032dc78 base + p021 + RDNA1 kernels (builds 66ee501/90dde58).
macOS numbers are from engine/RESULTS.md (MoltenVK, same flags).

No third-party dependencies; writes SVG that GitHub renders inline. Keep the
data here in sync with the tables in the markdown.

Run:  python3 engine/linux/plot_linux_vs_macos.py
"""

import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

LINUX = "#0f8f7a"   # matches SPEED_REPORT.html --moe
LINUX_UP = "#d9853c"  # Linux with the upstream (unfixed) attention dispatch
LINUX_FA = "#7b61c4"   # Linux, flash attention, f16 KV
LINUX_FAQ8 = "#c05fa0"  # Linux, flash attention, q8_0 KV
MACOS = "#3f6f9e"   # matches --dense
MACOS_UP = "#b4532f"
FG = "#14201f"
MUTED = "#566665"
GRID = "#d5dddc"
FONT = "'IBM Plex Sans','Helvetica Neue',Arial,sans-serif"

# --- data ---------------------------------------------------------------
# Same protocol both sides: -ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2
# (model, linux_pp512, macos_pp512, linux_tg128, macos_tg128)
SUITE = [
    ("OLMoE-1B-7B", 1715.0, 244.0, 171.0, 121.0),
    ("LFM2.5-8B-A1B", 1124.0, 183.0, 127.0, 97.0),
    ("LFM2.5-24B-A2B", 609.3, 165.0, 100.6, 37.0),   # re-measured cooled, fans fixed; first pass 411/38.5 likely spilled
    ("Ornith 1.0 9B", 386.0, 55.0, 37.0, 30.0),
]

# (model, linux_pp, macos_pp, linux_tg, macos_tg)
EXTENDED = [
    ("Gemma 4 12B QAT", 313.26, 10.64, 34.75, 17.76),   # decode with the RDNA1 Q4_0 kernel (25.7 without)
    ("Bonsai 8B Q1_0", 333.94, 16.33, 106.4, 39.09),    # decode with the RDNA1 Q1_0 kernel (44.8 without)
    # 27B is the sharpest prefill ratio here; loaded via the upstream-compatible g64 pack.
    # Decode 28.8 is with the RDNA1 Q2_0 kernel; fans alone took it 18.3 -> ~21. The old ub512
    # "bimodality" was thermal, not a fit cliff.
    ("Ternary Bonsai 27B", 123.7, 4.00, 28.8, 10.58),
]

# Ornith 1.0 9B on the dGPU: (placement, pp512, tg128)
PLACEMENT = [
    ("dGPU 5600M", 386.13, 37.00),
    ("CPU -t 8", 56.48, 4.28),
    ("CPU -t 16 (SMT)", 50.76, 2.60),
    ("iGPU UHD 630", 25.59, 1.80),   # measured range 1.4-2.1
]
PLACEMENT_NOTE = "iGPU decode measured 1.4-2.1 tok/s; plotted at 1.8"

# Qwen3.6-35B-A3B expert placement: (config, pp512, tg)
QWEN = [
    ("experts -> CPU (--n-cpu-moe 40)", 93.85, 8.35),   # tg @ n=32
    ("experts -> iGPU", 9.43, 2.71),   # -ot ..._exps=Vulkan1 -ts 999/1, tg @ n=32
]

# --- the context speed crash -------------------------------------------
# decode tok/s at depth, llama-bench `-p 0 -n 64 -d DEPTH`, f16 KV, -fa 0.
#   linux_fix : this machine, with engine/linux/patches/p021-heads-first.patch
#   linux     : this machine, upstream dispatch order (GGML_VK_DISABLE_P021_MR=1)
#   mac_new   : engine/ctx_sweep/results.csv          (repo's PATCHED attention kernels)
#   mac_old   : engine/ctx_sweep_before_attn_fix/results.csv (upstream kernels; 0.54 is the crash)
CTX = {
    "OLMoE-1B-7B": {
        "depths":  [512, 2048, 4096, 8192, 16384],
        "linux_fix": [158.18, 143.23, 124.08, 91.20, 54.15],
        "linux":   [147.44, 88.23, 56.97, 33.69, 17.80],
        # flash attention, same binary, -fa 1 (f16 KV and q8_0 KV). FA crosses over at ~2k and is
        # the faster path from 2k up. Only the q8 16k point (93.12, post_switch_results.csv H) is
        # post-fan; every other series is pre-fan (95-98 C at 16k).
        "linux_fa_f16": [159.58, 147.90, 135.81, 104.15, 63.20],
        "linux_fa_q8":  [151.63, 149.71, 140.63, 118.68, 93.12],
        "mac_new": [104.18, 102.03, 92.57, None, None],
        "mac_old": [70.39, 50.97, 38.99, None, None],
    },
    "LFM2.5-8B-A1B": {
        "depths":  [512, 2048, 4096, 8192, 16384, 32768],
        # the fix has NO measurable effect here (r=3 interleaved), so one Linux curve:
        # means of all four runs per depth (2048: 124.6, 4096: 118.4, 8192: 102.7)
        "linux_fix": [None, None, None, None, None, None],
        "linux":   [None, 124.6, 118.4, 102.7, None, None],
        "mac_new": [88.20, 92.03, None, 86.90, 74.27, None],
        "mac_old": [66.11, 67.10, None, 61.14, 32.22, 0.54],
    },
}

# prefill tok/s at depth (llama-bench -p L -n 0)
# The "linux" series here come from data/ctx_curve_linux.csv (ctx_sweep_linux.sh / ctx_curve_linux.sh).
CTX_PREFILL = {
    "OLMoE-1B-7B": {
        "depths":  [512, 2048, 4096, 8192, 16384],
        "linux":   [1765.77, 1580.37, 1404.61, 1181.17, 615.23],
        "mac_new": [245.79, 232.82, 216.96, None, None],
    },
    "LFM2.5-8B-A1B": {
        "depths":  [512, 2048, 8192, 16384],
        "linux":   [None, None, None, None],
        "mac_new": [184.03, 180.68, 171.32, 147.35],
    },
}

# peak VRAM in GiB at depth
# The "linux" series come from data/ctx_curve_linux.csv, as for CTX_PREFILL.
CTX_VRAM = {
    "OLMoE-1B-7B": {
        "depths":  [512, 2048, 4096, 8192, 16384],
        "linux":   [4.77, 4.97, 5.27, 5.92, 7.21],
        "mac_new": [4.671, 4.867, 5.169, None, None],
    },
    "LFM2.5-8B-A1B": {
        "depths":  [512, 2048, 8192, 16384, 32768],
        "linux":   [None, None, None, None, None],
        "mac_new": [6.484, 6.506, 6.848, 7.507, None],
    },
}


# --- svg helpers --------------------------------------------------------
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.parts = []

    def text(self, x, y, s, size=12, anchor="middle", fill=FG, weight="400", style=""):
        st = f' style="{style}"' if style else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{st}>{esc(s)}</text>'
        )

    def rect(self, x, y, w, h, fill, rx=0, opacity=1.0, stroke=None, width=1, dash=None):
        st = ""
        if stroke:
            d = f' stroke-dasharray="{dash}"' if dash else ""
            st = f' stroke="{stroke}" stroke-width="{width}"{d}'
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w,0):.1f}" height="{max(h,0):.1f}" '
            f'fill="{fill}" rx="{rx}" opacity="{opacity}"{st}/>'
        )

    def line(self, x1, y1, x2, y2, stroke, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>'
        )

    def svg(self):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img">\n'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def nice_max(v):
    if v <= 0:
        return 1.0
    base = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if v <= m * base + 1e-9:
            return m * base
    return 10 * base


def fmt(v):
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def panel(c, x0, y0, w, h, title, cats, series, *, sub=None, ymax=None,
          unit="tok/s", legend=True):
    """Draw one grouped-bar panel. series = [(name, color, [values]), ...]"""
    pad_l, pad_r, pad_t, pad_b = 56, 14, 52, 54
    px, py = x0 + pad_l, y0 + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    c.text(x0, y0 + 22, title, size=14, anchor="start", weight="700")

    top = ymax or nice_max(max(max(s[2]) for s in series) * 1.12)
    n = len(cats)
    nser = len(series)

    # y grid + labels
    steps = 4
    for i in range(steps + 1):
        v = top * i / steps
        y = py + ph - ph * (i / steps)
        c.line(px, y, px + pw, y, GRID, 1, dash=None if i == 0 else "3 3")
        c.text(px - 8, y + 4, fmt(v) if v else "0", size=11, anchor="end", fill=MUTED)
    c.text(px - 8, py - 10, unit, size=11, anchor="end", fill=MUTED)

    # legend
    if legend:
        lx = x0 + pad_l + pw
        lx = px + pw
        for name, color, _ in reversed(series):
            tw = 12 + 6 + len(name) * 6.2
            lx -= tw
            c.rect(lx, py - 30, 12, 12, color, rx=2)
            c.text(lx + 18, py - 20, name, size=11, anchor="start", fill=MUTED)
            lx -= 8

    group_w = pw / n
    bar_w = min(group_w * 0.30, 46)
    gap = min(bar_w * 0.18, 6)

    for i, cat in enumerate(cats):
        gx = px + group_w * i
        cx = gx + group_w / 2
        total_w = nser * bar_w + (nser - 1) * gap
        bx = cx - total_w / 2
        for j, (name, color, vals) in enumerate(series):
            v = vals[i]
            bh = ph * (v / top)
            by = py + ph - bh
            c.rect(bx + j * (bar_w + gap), by, bar_w, bh, color, rx=2)
            c.text(bx + j * (bar_w + gap) + bar_w / 2, by - 5, fmt(v),
                   size=11, weight="600")
        c.text(cx, py + ph + 18, cat, size=12, weight="500")
        if sub and sub[i]:
            c.text(cx, py + ph + 34, sub[i], size=11, fill=MUTED)

    c.line(px, py + ph, px + pw, py + ph, "#8a9997", 1)


def line_panel(c, x0, y0, w, h, title, xs, series, *, ymax=None, unit="tok/s",
               note=None):
    """Line panel over depth (log2 x). series = [(name, color, [v or None]), ...]"""
    pad_l, pad_r, pad_t, pad_b = 62, 168, 52, 54
    px, py = x0 + pad_l, y0 + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    c.text(x0, y0 + 22, title, size=14, anchor="start", weight="700")

    vals = [v for _, _, vs in series for v in vs if v is not None]
    top = ymax or nice_max(max(vals) * 1.12)

    steps = 4
    for i in range(steps + 1):
        v = top * i / steps
        y = py + ph - ph * (i / steps)
        c.line(px, y, px + pw, y, GRID, 1, dash=None if i == 0 else "3 3")
        c.text(px - 8, y + 4, fmt(v) if v else "0", size=11, anchor="end", fill=MUTED)
    c.text(px - 8, py - 10, unit, size=11, anchor="end", fill=MUTED)

    lo, hi = math.log2(xs[0]), math.log2(xs[-1])

    def X(d):
        if hi <= lo:
            return px + pw / 2
        return px + pw * (math.log2(d) - lo) / (hi - lo)

    def Y(v):
        return py + ph - ph * (v / top)

    for d in xs:
        x = X(d)
        c.line(x, py + ph, x, py + ph + 4, "#8a9997", 1)
        c.text(x, py + ph + 18, f"{d // 1024}k" if d >= 1024 else str(d),
               size=11, fill=MUTED)

    for name, color, vs in series:
        pts = [(X(xs[i]), Y(v)) for i, v in enumerate(vs) if v is not None]
        for i in range(len(pts) - 1):
            c.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color, 2.5)
        for i, v in enumerate(vs):
            if v is None:
                continue
            x, y = X(xs[i]), Y(v)
            c.rect(x - 3.5, y - 3.5, 7, 7, color, rx=3.5)
            c.text(x, y - 10, fmt(v), size=10, weight="600", fill=color)

    ly = py + 6
    for name, color, _ in series:
        c.rect(px + pw + 16, ly, 10, 10, color, rx=2)
        c.text(px + pw + 32, ly + 9, name, size=10.5, anchor="start", fill=MUTED)
        ly += 18
    if note:
        for k, line in enumerate(note.split("|")):
            c.text(px + pw + 16, ly + 8 + 12 * k, line, size=9.5, anchor="start", fill=MUTED)

    c.line(px, py + ph, px + pw, py + ph, "#8a9997", 1)


def plot_line(c, x0, y0, w, h, title, xs, series, *, ymin=0.0, ymax=None, xmax=None,
              xlabel="", unit="", note=None, hline=None, hline_label="", vline=None,
              vline_label="", xtick=None):
    """A line chart with a LINEAR x axis - for a time series.

    `line_panel` above is for a value against a log2 depth; this is for a value
    against time (the junction against the seconds, say), with an optional
    horizontal rule (a limit) and a vertical marker (a phase boundary).
    series = [(name, color, [v or None]), ...], one value per x.
    """
    pad_l, pad_r, pad_t, pad_b = 58, 176, 46, 46
    px, py = x0 + pad_l, y0 + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    c.text(x0, y0 + 20, title, size=14, anchor="start", weight="700")

    vals = [v for _, _, vs in series for v in vs if v is not None]
    if not vals:
        return
    top = ymax if ymax is not None else nice_max(max(vals) * 1.06)
    lo = ymin
    xhi = xmax if xmax is not None else xs[-1]

    def X(x):
        return px + pw * (min(x, xhi) - xs[0]) / max(1e-9, (xhi - xs[0]))

    def Y(v):
        return py + ph - ph * (v - lo) / max(1e-9, (top - lo))

    steps = 4
    for i in range(steps + 1):
        v = lo + (top - lo) * i / steps
        y = Y(v)
        c.line(px, y, px + pw, y, GRID, 1, dash=None if i == 0 else "3 3")
        c.text(px - 8, y + 4, fmt(v) if v else "0", size=11, anchor="end", fill=MUTED)
    if unit:
        c.text(px - 8, py - 10, unit, size=11, anchor="end", fill=MUTED)
    if xtick:
        for x in xtick:
            c.text(X(x), py + ph + 18, str(x), size=11, anchor="middle", fill=MUTED)
    if xlabel:
        c.text(px + pw / 2, py + ph + 36, xlabel, size=11, anchor="middle", fill=MUTED)

    if hline is not None:
        yh = Y(hline)
        c.line(px, yh, px + pw, yh, MACOS, 1.5, dash="5 4")
        c.text(px + pw + 6, yh + 4, hline_label, size=10.5, anchor="start", fill=MACOS)
    if vline is not None:
        c.line(X(vline), py, X(vline), py + ph, MUTED, 1, dash="2 5")
        c.text(X(vline) + 4, py + 12, vline_label, size=10, anchor="start", fill=MUTED)

    for name, color, vs in series:
        prev = None
        for i, v in enumerate(vs):
            if v is None:
                prev = None
                continue
            x, y = X(xs[i]), Y(v)
            if prev is not None:
                c.line(prev[0], prev[1], x, y, color, 2)
            prev = (x, y)

    ly = py - 24
    for name, color, _ in series:
        c.rect(px, ly, 10, 10, color, rx=2)
        c.text(px + 15, ly + 9, name, size=11, anchor="start", fill=MUTED)
        ly += 18
    if note:
        for k, line in enumerate(note.split("|")):
            c.text(px, ly + 10 + 12 * k, line, size=9.5, anchor="start", fill=MUTED)

    c.line(px, py + ph, px + pw, py + ph, "#8a9997", 1)


def speedup(a, b):
    if b <= 0:
        return ""
    return f"{a / b:.1f}x faster"


def build_speed():
    W = 900
    panels = [
        ("Prefill, pp512 (higher is better)",
         [m for m, *_ in SUITE],
         [("Linux / RADV", LINUX, [r[1] for r in SUITE]),
          ("macOS / MoltenVK", MACOS, [r[2] for r in SUITE])],
         [speedup(r[1], r[2]) for r in SUITE]),
        ("Decode, tg128 (higher is better)",
         [m for m, *_ in SUITE],
         [("Linux / RADV", LINUX, [r[3] for r in SUITE]),
          ("macOS / MoltenVK", MACOS, [r[4] for r in SUITE])],
         [f"{r[3] / r[4]:.2f}x" for r in SUITE]),
        ("Gemma 4 12B QAT / Bonsai 8B / 27B  -  prefill pp512",
         [m for m, *_ in EXTENDED],
         [("Linux / RADV", LINUX, [r[1] for r in EXTENDED]),
          ("macOS / MoltenVK", MACOS, [r[2] for r in EXTENDED])],
         [speedup(r[1], r[2]) for r in EXTENDED]),
        ("Gemma 4 12B QAT / Bonsai 8B / 27B  -  decode tg128",
         [m for m, *_ in EXTENDED],
         [("Linux / RADV", LINUX, [r[3] for r in EXTENDED]),
          ("macOS / MoltenVK", MACOS, [r[4] for r in EXTENDED])],
         [f"{r[3] / r[4]:.2f}x faster" for r in EXTENDED]),
    ]
    ph = 300
    H = 40 + len(panels) * (ph + 18) + 28
    c = Canvas(W, H)
    y = 18
    for title, cats, series, sub in panels:
        panel(c, 24, y, W - 48, ph, title, cats, series, sub=sub)
        y += ph + 18
    c.text(W - 24, H - 8, "Fedora 44 / RADV vs macOS 26 / MoltenVK - same flags",
           size=10, anchor="end", fill=MUTED)
    return c.svg()


def build_placement():
    W = 900
    ph = 300
    panels = [
        ("Ornith 1.0 9B (dense) - prefill pp512 by device",
         [p[0] for p in PLACEMENT], None,
         [p[1] for p in PLACEMENT]),
        ("Ornith 1.0 9B - decode tg128 by device",
         [p[0] for p in PLACEMENT], None,
         [p[2] for p in PLACEMENT]),
        ("Qwen3.6-35B-A3B - expert placement (full GPU offload elsewhere)",
         [q[0] for q in QWEN], None,
         [q[1] for q in QWEN]),
        ("Qwen3.6-35B-A3B - decode tg128 by expert placement",
         [q[0] for q in QWEN], None,
         [q[2] for q in QWEN]),
    ]
    H = 40 + len(panels) * (ph + 18) + 28
    c = Canvas(W, H)
    y = 18
    for title, cats, _, vals in panels:
        panel(c, 24, y, W - 48, ph, title, cats,
              [("Linux / RADV", LINUX, vals)], sub=None, legend=False)
        y += ph + 18
    c.text(W - 24, H - 8, PLACEMENT_NOTE, size=10, anchor="end", fill=MUTED)
    return c.svg()


def build_context():
    W = 900
    ph = 300
    panels = []

    def keep(series):
        """drop series that have no data at all (avoids phantom legend entries)"""
        return [s for s in series if any(v is not None for v in s[2])]

    for m in ("OLMoE-1B-7B", "LFM2.5-8B-A1B"):
        d = CTX[m]
        fix_used = any(v is not None for v in d["linux_fix"])
        fa_used = any(v is not None for v in d.get("linux_fa_q8", []))
        panels.append((
            f"Decode at depth - {m}" + ("" if fa_used else "  (f16 KV, -fa 0)"),
            d["depths"],
            keep([
                ("Linux / RADV + p021 fix", LINUX, d["linux_fix"]),
                ("Linux / RADV" + (", upstream kernels" if fix_used else " (fix neutral here)"),
                 LINUX_UP if fix_used else LINUX, d["linux"]),
                ("Linux + flash attn (f16 KV)", LINUX_FA, d.get("linux_fa_f16", [])),
                ("Linux + flash attn (q8 KV)", LINUX_FAQ8, d.get("linux_fa_q8", [])),
                ("macOS, patched attn kernels", MACOS, d["mac_new"]),
                ("macOS, upstream kernels", MACOS_UP, d["mac_old"]),
            ]),
            "FA+q8 16k post-fan|rest pre-fan" if fa_used else None, "tok/s",
        ))
    for m in ("OLMoE-1B-7B", "LFM2.5-8B-A1B"):
        d = CTX_PREFILL[m]
        panels.append((
            f"Prefill at depth - {m}  (pp L, -n 0)",
            d["depths"],
            keep([("Linux / RADV", LINUX, d["linux"]),
                  ("macOS", MACOS, d["mac_new"])]),
            None, "tok/s",
        ))
    d = CTX_VRAM["OLMoE-1B-7B"]
    panels.append((
        "Peak VRAM at depth - OLMoE-1B-7B  (the 8 GiB wall)",
        d["depths"],
        keep([("Linux / RADV", LINUX, d["linux"]),
              ("macOS", MACOS, d["mac_new"])]),
        "8176 MiB total|pre-switch rows: ~1.4 GB|desktop VRAM included", "GiB",
    ))

    H = 40 + len(panels) * (ph + 18) + 28
    c = Canvas(W, H)
    y = 18
    for title, xs, series, note, unit in panels:
        line_panel(c, 24, y, W - 48, ph, title, xs, series, unit=unit, note=note)
        y += ph + 18
    c.text(W - 24, H - 8,
           "same flags (-ngl 99 -fa 0 -b 512 -ub 512 -t 2), except the two flash-attention series "
           "(-fa 1, q8 KV also -ctk/-ctv q8_0); decode = llama-bench -p 0 -n 64 -d DEPTH; "
           "LFM2.5-8B: r=3 interleaved",
           size=10, anchor="end", fill=MUTED)
    return c.svg()


def main():
    files = {
        "linux-vs-macos-speed.svg": build_speed(),
        "linux-device-placement.svg": build_placement(),
        "linux-context-crash.svg": build_context(),
    }
    for name, data in files.items():
        path = os.path.join(HERE, name)
        with open(path, "w") as fh:
            fh.write(data)
        print(f"wrote {path} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
