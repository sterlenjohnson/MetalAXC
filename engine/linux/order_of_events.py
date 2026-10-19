#!/usr/bin/env python3
"""Generate ORDER_OF_EVENTS.html — the full record of the 5600M Vulkan work.

One self-contained HTML file: a dated-free "order of events" timeline, the
measured data behind every innovation, inline SVG charts, the innovations
ledger, the rejected ideas, the instrument hooks, and the open items.

Sources: engine/linux/{README,LONG_CONTEXT,DECODE_CLIFF,MOE_CACHE_REVIEW,
IQ2XXS_STATUS,HANDOFF-linux-vulkan,KERNEL_NOTES}.md, arena/{DESIGN,RESULTS,
DYNAMIC-MEMORY-AUDIT}.md, data/README.md + the CSVs, telemetry/TELEMETRY.md.

No dates anywhere in the output. Run:  python3 engine/linux/order_of_events.py
"""
import os, sys, re

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_linux_vs_macos import (Canvas, panel, line_panel, nice_max, fmt,
    LINUX, MACOS, LINUX_UP, LINUX_FA, LINUX_FAQ8, FG, MUTED, GRID, FONT,
    SUITE, EXTENDED, PLACEMENT, QWEN, CTX, CTX_PREFILL, CTX_VRAM,
    build_speed, build_placement, build_context)

# ---------- extra chart data ----------
MEM_PLACE = (["default (GTT)", "VRAM (fix)"], [8.03, 171.0])
KERNELS = (["Q1_0 (Bonsai 8B)", "Q2_0 (Bonsai 27B)", "Q4_0 (Gemma 4 12B)", "FA split_k (OLMoE 16k)"],
           [44.8, 21.0, 25.7, 88.2], [106.4, 28.8, 34.75, 95.6])
ARENA128 = (["0", "512", "1024", "1152", "1280"], [17.21, 22.90, 26.05, 27.20, 27.22])
HIT_ARENA = (["512", "1024", "1536", "2048"], [53.5, 67.9, 76.6, 79.3])
DEC_ARENA = (["512", "1024", "1536", "2048"], [21.8, 25.0, 29.6, 29.3])
THREADS_NEW = (["2", "4", "7", "8", "14"], [11.43, 14.51, 18.02, 18.70, 18.89])
THREADS_OLD = (["2", "4", "7", "8", "14"], [11.18, 9.16, None, 8.76, None])
UB_PP = (["ub 256", "ub 512", "ub 1024"], [163.8, 246.8, 339.8])
UB_DEC = (["ub 256", "ub 512", "ub 1024"], [26.4, 26.9, 26.2])
DYN = (["b256 (prefill=decode)", "b1024 (prefill!=decode)"], [26.4, 26.8], [25.9, 11.5])
MTP1 = (["35B base", "35B MTP", "4B base", "4B MTP"], [8.0, 5.9, 61.0, 77.9])
DRAFT = (["no draft (ncm20)", "no draft (ncm30)", "draft n-max 2", "draft n-max 4"],
         [10.13, 6.33, 4.23, 4.9])
BW = (["VRAM read (probe)", "GTT read (probe)", "pinned upload >=64MiB", "pageable upload >=64MiB",
       "pageable 336 KiB", "CPU expert compute (35B)", "CPU expert compute (GPT-OSS)", "CPU RAM read (1 thread)"],
      [389.7, 6.79, 6.9, 4.4, 1.75, 4.4, 21.6, 22.0])
RPC = (["prefill", "decode"], [182.69, 15.03], [11.7, 11.26])
VRAMWALL = (["peak <= 8104 MiB", "peak = 8167 MiB (wall)"], [26.4, 23.9])

# ---------- chart builders ----------
def fig(svg, caption=None):
    out = '<div class="figure">' + svg + '</div>'
    if caption:
        out += '<p class="muted" style="font-size:12.5px">' + caption + '</p>'
    return out

def hbars(c, x0, y0, w, h, title, cats, series, *, unit="tok/s", sub=None, xmax=None):
    """Horizontal grouped bars; long category labels live on the y axis so nothing overlaps."""
    pad_l, pad_r, pad_t, pad_b = 230, 30, 44, 34
    px, py = x0 + pad_l, y0 + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    c.text(x0, y0 + 22, title, size=13, anchor="start", weight="700")
    allvals = [v for _, _, vs in series for v in vs]
    top = xmax or nice_max(max(allvals) * 1.12)
    n = len(cats); nser = len(series)
    row_h = ph / n
    bar_h = min(row_h * 0.34, 15)
    gap = min(bar_h * 0.35, 4)
    steps = 4
    for i in range(steps + 1):
        v = top * i / steps
        x = px + pw * (i / steps)
        c.line(x, py, x, py + ph, GRID, 1, dash=None if i == 0 else "3 3")
        c.text(x, py + ph + 16, fmt(v), size=10, anchor="middle", fill=MUTED)
    c.text(px + pw, py - 8, unit, size=10, anchor="end", fill=MUTED)
    lx = x0 + pad_l
    ly = y0 + 10
    for name, color, _ in series:
        c.rect(lx, ly, 10, 10, color, rx=2)
        c.text(lx + 14, ly + 9, name, size=10, anchor="start", fill=MUTED)
        lx += 14 + len(name) * 6 + 14
    for i, cat in enumerate(cats):
        ry = py + row_h * i + row_h / 2
        c.text(px - 8, ry + 4, cat, size=10.5, anchor="end", fill=FG)
        if sub and sub[i]:
            c.text(px - 8, ry + 18, sub[i], size=9, anchor="end", fill=MUTED)
        total_h = nser * bar_h + (nser - 1) * gap
        by0 = ry - total_h / 2
        for j, (name, color, vals) in enumerate(series):
            v = vals[i]
            bw = pw * (v / top)
            by = by0 + j * (bar_h + gap)
            c.rect(px, by, bw, bar_h, color, rx=2)
            c.text(px + bw + 6, by + bar_h - 2, fmt(v), size=10, weight="600",
                   fill=FG, anchor="start")
    c.line(px, py, px, py + ph, "#8a9997", 1)

def build_memplace():
    c = Canvas(820, 200)
    hbars(c, 24, 18, 772, 160, "Memory placement - OLMoE, -ngl 99, decode tg128",
          MEM_PLACE[0], [("tok/s", LINUX, MEM_PLACE[1])],
          sub=["1511 MiB VRAM / 4087 MiB GTT", "5789 MiB VRAM / 245 MiB GTT"])
    return c.svg()

def build_kernels():
    c = Canvas(900, 260)
    hbars(c, 24, 18, 852, 220, "RDNA1 decode kernels - off vs on (tok/s, cooled, one binary)",
          ["Q1_0 (Bonsai 8B)", "Q2_0 (Bonsai 27B)", "Q4_0 (Gemma 4 12B)", "FA split_k (OLMoE 16k)"],
          [("off", MACOS, KERNELS[1]), ("on", LINUX, KERNELS[2])],
          sub=["2.37x", "+37%", "+35%", "+8% E2E"])
    return c.svg()

def build_arena():
    c = Canvas(820, 260)
    hbars(c, 24, 18, 772, 220, "Expert arena at 128k - Qwen3.6-35B, q4_0 KV, ncm 26, decode tok/s",
          ARENA128[0], [("decode tok/s", LINUX, ARENA128[1])],
          sub=["no cache 17.2", "", "", "", "+58% over 0"])
    return c.svg()

def build_hit():
    c = Canvas(820, 230)
    hbars(c, 24, 18, 772, 190, "Hit rate vs arena size - n27, 8k context",
          HIT_ARENA[0], [("hit %", LINUX_FA, HIT_ARENA[1])], unit="%")
    return c.svg()

def build_dec_arena():
    c = Canvas(820, 230)
    hbars(c, 24, 18, 772, 190, "Decode vs arena size - n27, 8k context (tok/s)",
          DEC_ARENA[0], [("decode tok/s", LINUX, DEC_ARENA[1])])
    return c.svg()

def build_vramwall():
    c = Canvas(820, 170)
    hbars(c, 24, 18, 772, 130, "VRAM wall - filling the last ~100 MiB costs 8-12% decode",
          VRAMWALL[0], [("decode tok/s", LINUX, VRAMWALL[1])],
          sub=["peak <= 8104 MiB", "peak = 8167 MiB"])
    return c.svg()

def build_threads():
    c = Canvas(860, 320)
    line_panel(c, 24, 18, 812, 280, "Threads - 35B, tg64, -t on x (solid = re-run, dashed = superseded pass)",
              [2, 4, 7, 8, 14],
              [("re-run (monotonic)", LINUX, THREADS_NEW[1]),
               ("superseded ascending pass", MACOS, THREADS_OLD[1])],
              unit="tok/s")
    return c.svg()

def build_ub_pp():
    c = Canvas(820, 200)
    hbars(c, 24, 18, 772, 160, "Prefill vs -ub at fixed arena 1280, 16k (tok/s)",
          UB_PP[0], [("pp tok/s", LINUX, UB_PP[1])])
    return c.svg()

def build_ub_dec():
    c = Canvas(820, 200)
    hbars(c, 24, 18, 772, 160, "Decode vs -ub at fixed arena 1280, 16k (tok/s)",
          UB_DEC[0], [("decode tok/s", LINUX, UB_DEC[1])])
    return c.svg()

def build_dyn():
    c = Canvas(860, 200)
    hbars(c, 24, 18, 812, 160, "Dynamic-MoE trigger - same binary, ctx 16384, arena 1280",
          DYN[0], [("static", LINUX, DYN[1]), ("LLAMA_DYN_MOE=1", MACOS, DYN[2])],
          sub=["innocent in both arms", "11.5 tok/s only when ub differs"])
    return c.svg()

def build_mtp_35():
    c = Canvas(820, 200)
    hbars(c, 24, 18, 772, 160, "MTP speculative decoding - 35B and 4B (decode tok/s)",
          MTP1[0], [("decode tok/s", LINUX, MTP1[1])])
    return c.svg()

def build_mtp_draft():
    c = Canvas(820, 230)
    hbars(c, 24, 18, 772, 190, "External draft model - decode tok/s",
          DRAFT[0], [("decode tok/s", LINUX, DRAFT[1])])
    return c.svg()

def build_bw():
    c = Canvas(900, 360)
    hbars(c, 24, 18, 852, 320, "Bandwidth ladder - why the cache wins or loses (GB/s)",
          BW[0], [("GB/s", LINUX, BW[1])], unit="GB/s")
    return c.svg()

def build_rpc_prefill():
    c = Canvas(820, 170)
    hbars(c, 24, 18, 772, 130, "RPC replay prefill - 13,213-token prompt (tok/s)",
          RPC[0], [("Linux / RADV", LINUX, RPC[1]), ("macOS / MoltenVK", MACOS, RPC[2])],
          sub=["15.6x", ""])
    return c.svg()

def build_rpc_decode():
    c = Canvas(820, 170)
    hbars(c, 24, 18, 772, 130, "RPC replay decode (tok/s)",
          RPC[0], [("Linux / RADV", LINUX, RPC[1]), ("macOS / MoltenVK", MACOS, RPC[2])],
          sub=["1.4x", ""])
    return c.svg()

# ---------- HTML skeleton ----------
CSS = None
# read the CSS block from the existing kit html to stay visually identical
with open(os.path.join(HERE, "LINUX_VS_MACOS.html")) as f:
    html0 = f.read()
m = re.search(r"<style>(.*?)</style>", html0, re.S)
CSS = m.group(1)

def section(title, body):
    return "<section>\n<h2>" + title + "</h2>\n" + body + "\n</section>\n"

def tbl(headers, rows, widths=None):
    h = '<div class="tablewrap"><table><thead><tr>'
    for hd in headers:
        cls = ' class="n"' if hd.startswith("n:") else ""
        h += "<th" + cls + ">" + hd.lstrip("n:") + "</th>"
    h += "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>"
        for i, v in enumerate(r):
            cls = ""
            if i > 0 and isinstance(v, str) and v.startswith("WIN:"):
                cls = ' class="win"'
                v = v[4:]
            elif i > 0 and isinstance(v, str) and v.startswith("BAD:"):
                cls = ' class="bad"'
                v = v[4:]
            if i > 0:
                cls = cls or ' class="n"'
            h += "<td" + cls + ">" + str(v) + "</td>"
        h += "</tr>"
    h += "</tbody></table></div>"
    return h

def pill(text, ok=True):
    return '<span class="pill ' + ("ok" if ok else "fail") + '">' + text + "</span>"

def ev(n, title, body, verdict, switch=None, data=None):
    out = '<div style="border-left:3px solid var(--line);padding:10px 14px;margin:10px 0;background:var(--panel);border-radius:4px">'
    out += '<div class="eyebrow">Event ' + str(n) + '</div>'
    out += '<h3 style="margin:4px 0 6px;font-family:var(--font-display);font-size:16px">' + title + '</h3>'
    out += '<p style="margin:0 0 6px">' + body + '</p>'
    if data:
        out += '<p class="muted" style="font-size:13px;margin:4px 0"><b>Data:</b> ' + data + '</p>'
    out += '<p style="margin:4px 0"><b>Verdict:</b> ' + verdict + '</p>'
    if switch:
        out += '<p class="muted" style="font-size:12.5px;margin:4px 0"><code>' + switch + '</code></p>'
    out += '</div>'
    return out

# ---------- build the document ----------
parts = []
parts.append("<!DOCTYPE html>\n<html lang=\"en\"><head>")
parts.append('<meta charset="utf-8">')
parts.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
parts.append('<meta name="claude:viewport-fit-sides" content="cover">')
parts.append('<title>Order of events — the 5600M Vulkan record</title>')
parts.append('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500&family=JetBrains+Mono:wght@400;500&display=swap">')
parts.append("<style>" + CSS + "</style>")
parts.append("<style>.figure{margin-bottom:22px}.figure svg{margin-bottom:14px;display:block}</style>")
parts.append("</head><body><main>")

parts.append("""<header>
<div class="eyebrow">Radeon Pro 5600M · 8 GB HBM2 · Fedora 44 / RADV · the full record</div>
<h1>Order of events</h1>
<p class="lede">Everything that was tried on this card, in the order it happened, with the numbers that survived scrutiny. Every figure is a measurement on this laptop; nothing is dated. Only effects above about ten percent are quoted as real; single runs on this box swing 1.5 to 1.7 times.</p>
<div class="facts">
<div><b>Host</b>MacBookPro16,4 · i9-9880H · 16 GB · Radeon Pro 5600M (gfx1012) + UHD 630 · PCIe 3.0 x8</div>
<div><b>Software</b>Fedora 44 · kernel 7.2.8 t2 · Mesa 26.2.3 RADV · Vulkan 1.4.354 · llama.cpp 2a667032 + patches</div>
<div><b>Pools</b>VRAM 8176 MiB · GTT 7933 MiB · VIS_VRAM 1024 MiB · desktop idle 91 MiB</div>
<div><b>Rules</b>AC power, lid open, nothing else running; one pinned process under the shared flock; cool to 65 C before each run; PPL gate within 1.5% of macOS</div>
</div>
</header>""")

# ---- 1. how to read ----
parts.append(section("How to read this", """
<p>Two kinds of evidence appear below. <b>Interleaved, cooled repeats</b> are the only ones quoted for effects under about ten percent; <b>single runs</b> are labeled as such and used only for effects far above the noise floor. A run that sat at 95 to 98 C before the fan fix is marked pre-fan. Where a number was later found to be a thermal artifact it is struck through in the text and the corrected row is given.</p>
<p>Two traps recur and are worth knowing before reading: the GPU index in <code>vulkaninfo</code> is not the index in <code>llama-bench --list-devices</code> (the iGPU benches at about 0.5 tok/s if you get it wrong), and the default buffer placement on RADV lands in GTT, which makes Linux twenty times slower until one environment variable is set.</p>
"""))

# ---- 2. order of events ----
parts.append('<section><h2>Order of events</h2>')
parts.append(ev(1, "Memory placement: the original \"Linux is slow\" cause",
  "llama.cpp's default buffer choice on RADV resolves to GTT, system RAM streamed over PCIe at about 6 GB/s instead of HBM2 at about 390 GB/s. Forcing DEVICE_LOCAL moves the model into VRAM; overflow then fails loudly instead of spilling silently.",
  "Won — 21x on OLMoE decode (8.03 to 171 tok/s); perplexity unchanged (9.1320 both ways).",
  "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1  (always export)",
  "OLMoE tg128: 8.03 default vs 171 with the fix; VRAM 1511 to 5789 MiB, GTT 4087 to 245 MiB."))
parts.append(fig(build_memplace(), "OLMoE, -ngl 99, decode tg128. The single biggest win in the whole record."))

parts.append(ev(2, "Device selection: the iGPU silently benched at 0.5 tok/s",
  "vulkaninfo numbers devices differently from llama.cpp. Without pinning, the benchmark can land on the UHD 630, which gets the generic Vulkan path (int dot 0, no coopmat) and about 1.4 to 2.1 tok/s decode.",
  "Fixed — gpu_sysfs.sh sets GGML_VK_VISIBLE_DEVICES from llama-bench --list-devices (ggml Vulkan0 = vulkaninfo GPU1).",
  "GGML_VK_VISIBLE_DEVICES (set by gpu_sysfs.sh)"))

parts.append(ev(3, "Fan control: t2fanrd read the wrong GPU",
  "The stock controller read card0 instead of card2, so the GPU sat at 95 to 98 C and sclk sagged from 1126 to about 920 MHz. A GPU-aware controller (t2fan-gpu) has run since the fix and is worth about 15% on bandwidth-limited decode.",
  "Fixed — install via fan/install.sh; set MODE=full in /etc/t2fan-gpu.conf.",
  "COOL_C=65  (cool gate before every run)"))

parts.append(ev(4, "Desktop VRAM tax: 1.0-1.4 GB taken by the compositor",
  "Early runs had 1.0 to 1.4 GB of the 8 GB held by the desktop. A GPU-mode switch dropped it to 350 to 485 MiB, and it now idles at 91 MiB with the panel lit. Fit-limited results before that are marked pre-switch.",
  "Fixed — switch GPU modes; scan-out cannot move to the iGPU (panel muxed to dGPU, no vgaswitcheroo)."))

parts.append(ev(5, "p021 heads-first: the attention collapse at depth",
  "The non-flash score product walked the cache a row apart per workgroup, so decode collapsed as context grew. Swapping the dispatch grid (heads first) removes the collapse and fixes the 128k crash, with byte-identical greedy output and identical perplexity.",
  "Won — OLMoE at 16k: 17.8 to 54.2 tok/s (3.04x); only the -fa 0 path uses this kernel.",
  "patches/p021-heads-first.patch  (GGML_VK_DISABLE_P021_MR=1 to reproduce upstream)",
  "OLMoE decode at 16k: 17.8 (upstream) to 54.2 (heads-first)."))
parts.append(fig(build_context(), "Decode at depth. The p021 fix is the gap between the two Linux curves; FA + q8 is the fastest path from 2k up."))

parts.append(ev(6, "Flash attention works on RADV and wins at depth",
  "On macOS flash attention was called unusable at depth. On RADV it is correct and the faster decode path from 2048 tokens up; with a q8 cache it is fastest at every depth from 2048 up, 16k included. It is also the only way to quantize V.",
  "Won — q8 KV +27% over -fa 0 at 8k; +8% end to end from the split_k change. Cost: 18-25% slower prefill at depth 0.",
  "GGML_VK_DISABLE_FA_WIDE / _RS1 / _DS4 / _FA_GQA / _FA_QSPLIT"))

parts.append(ev(7, "KV format study: q4_0 buys capacity, not speed",
  "q4_0 KV adds 4 to 7% decode over q8_0 at 8k to 16k (98.3 vs 93.1 at 16k) for +0.78% perplexity at 4k context (q8_0 costs +0.16%). q8_0 stays the default; q4_0 is for capacity. CPU attention (-nkvo 1) is 10 to 25 times slower, so KV stays on the GPU.",
  "Neutral — q8_0 default, q4_0 for capacity; q4_0 KV reaches the full 262144 context.",
  "-ctk/-ctv q4_0  (q4_0 KV +0.14% PPL at 16k, measured on Ornith)"))

parts.append(ev(8, "RDNA1 decode kernels: three new mat-vec kernels and FA split_k",
  "The card streams at 390 to 392 GB/s in a probe, but decode mat-vecs for the low-bit formats ran far below that. Three integer-dot mat-vec kernels and a flash-attention change fix most of it. Each is on by default with its own off switch, so one binary gives a clean A/B.",
  "Won — Q1_0 2.37x, Q2_0 +37%, Q4_0 +35%, FA split_k +8% isolated / +8% end to end. Perplexity neutral or better, except Gemma 4 Q4_0, which does not meet the 0.1% gate.",
  "patches/rdna1-decode-kernels.patch  (GGML_VK_DISABLE_Q1_0_MMVQ / _Q2_0_MMVQ_T / _Q4_0_MMVQ_T / _FA_QSPLIT)"))
parts.append(fig(build_kernels(), "Decode tok/s, cooled, one binary, env switch only. Q1_0 44.8 to 106.4; Q2_0 21.0 to 28.8; Q4_0 25.7 to 34.75; FA split_k 88.2 to 95.6."))

parts.append(ev(9, "FA wide loads and GQA decode tile staging",
  "Wide quantized K/V loads (32-bit aligned plus 16-bit realign), row_split 1 for GQA-4, D_split 4, and staging each K/V tile once per workgroup with lazy O rescale. Net op-level 2.37x / 1.73x / 1.26x at 128k; about +11% end to end at 8k and 32k.",
  "Won — +11% end to end; rejected variants (larger workgroup, rows per workgroup 8, lane-per-64 where k is uneven) are listed under rejected.",
  "GGML_VK_DISABLE_FA_WIDE / _RS1 / _DS4 / _FA_GQA"))

parts.append(ev(10, "Roofline and per-op profiling",
  "Streaming read ceiling 390 to 392 GB/s measured; host over PCIe 3.0 x8 6.79 GB/s. Per-op logger attributes GPU time; glue (norms, elementwise, scheduling) is 18.8% of GPU time on the 24B and 29.9% on the 35B. IQ2/IQ3 families have no int8 mat-vec and sit at one third to one half of int8 rate.",
  "Instrumentation — GGML_HOST_PROF, GGML_VK_PLAN_CACHE, GGML_VK_SUBMIT_DIV, LLAMA_GREEDY_FAST (off by default).",
  "GGML_VK_PERF_LOGGER=1"))

parts.append(ev(11, "The decode cliff: 27 or 11 tok/s, nothing between",
  "Cached decode is bimodal at about 27 or about 11 tok/s. The discriminator is samp_ms: about 0.5 ms per token fast, about 2.1 ms slow. During slow runs every core averages exactly 800 MHz while one thread is 100% busy, the package is only 59 to 65 C, the thermal throttle counter does not move, and the dGPU drops 1145 to 500 MHz at the same moment. A 3-second single-core busy loop also stayed at 800 MHz. Hot versus cold CPU A/B: 26.6 vs 27.2 tok/s. Ruled out: context length, cache size, heat, attention at depth.",
  "Diagnosed, cause unconfirmed — consistent with SMC asserting BD PROCHOT (adapter power budget suspected). Needs root, turbostat, rdmsr. Needs an adapter of 96 W or more.",
  "samp_ms_per_tok in every log; v4 harness flags CPU_THROTTLED"))
parts.append(fig(build_threads(), "Solid: re-run thread curve (monotonic to -t 8). Dashed: the superseded ascending pass that showed an inverted curve."))

parts.append(ev(12, "35B MoE expert cache: pinned host experts",
  "The cache lost on this bus until the host experts were pinned (--load-mode none), which turns fenced staging copies into async transfer-queue DMA: 2.4x. With pinned experts the cache wins monotonically at 128k: +58% (17.21 to 27.22 tok/s). At 2k to 8k the cache costs about 10% prefill.",
  "Won — pinned experts + arena. Pageable (mmap, the default) still loses; GPT-OSS 20B loses even pinned (CPU expert path 21.6 GB/s, hit rate 41 to 49%).",
  "patches/moe-cache-one-sync.patch (kept, wash) ; --load-mode none --n-cpu-moe 26 --moe-cache-mib 1280"))
parts.append(fig(build_arena(), "Expert arena at 128k, q4_0 KV, ncm 26. +58% from 0 to 1280 MiB."))
parts.append(fig(build_hit(), "Hit rate rises with arena size."))
parts.append(fig(build_dec_arena(), "Decode rises with hit rate, then flattens past about 1.5 GiB."))
parts.append(fig(build_vramwall(), "Filling to the wall (8167 MiB) is 8 to 12% slower than leaving about 100 MiB."))

parts.append(ev(13, "Threads: the curve was inverted by a bad measurement",
  "An earlier single ascending pass showed -t 2 at 11.18, -t 4 at 9.16, -t 8 at 8.76. Re-run interleaved with cooldown: 11.43, 14.51, 18.02, 18.70, 18.89. Monotonic to -t 8; -t 7 and -t 14 are inside the +/-6% spread. With the cache, -t 2 is about equal to -t 8 (26.71 vs 27.20).",
  "Corrected — -t 8 is the honest optimum; -t 16 was another un-cooled ascending pass and is not trusted.",
  "threads_35b.sh  (THREADS=\"2 4 8\")"))

parts.append(ev(14, "-ub 512 for prompts: +51% prefill, about -1% decode",
  "At fixed arena 1280 and 16k context, raising -ub from 256 to 512 takes prefill 163.8 to 246.8 tok/s and TTFT 22.4 to 19.1 s, with decode 26.4 to 26.9 (flat). At -ub 1024 prefill is 339.8 but decode is 26.0 to 26.5 and the compute buffer grows to 1002 MiB.",
  "Won for prompts — three launch-time decisions together (16k context, -ub 1024, arena one step below the wall) are worth about 20% over the 128k default with no runtime machinery.",
  "-ub 512  (or -ub 1024 with the wall margin)"))
parts.append(fig(build_ub_pp(), "Prefill doubles with -ub; decode stays flat 26.0 to 27.1."))
parts.append(fig(build_ub_dec(), "Decode is essentially unchanged across -ub."))

parts.append(ev(15, "Speculative decoding: it depends on PCIe",
  "MTP gains 28% only when the model is VRAM-resident (Qwen3.5-4B: 61.0 to 77.9). On the 35B, where experts live in host RAM, MTP loses 25 to 34% and an external draft loses 21 to 58% (best against best 10.13 to 4.23). Each draft pass re-pays the host-RAM expert fetch; break-even needs more than about 3.5 tokens per pass and the best n-max reaches 3.16.",
  "Lost for the 35B — matches macOS. Speculation is not a bit-exact substitute for greedy.",
  "--spec-type draft-mtp --spec-draft-n-max 2  (only on VRAM-resident models)"))

parts.append(ev(16, "Dynamic-memory arena: measured, then not built",
  "A runtime-adaptive, phase-switched arena (KV versus expert cache, re-traded as context grows) measured about +2 to 3% over the correct static comparator, while carrying a reproducible pathological state at 11.5 tok/s. Three launch-time decisions (-c 16384, -ub 1024, arena one 128 MiB step below the wall) are worth about 20% with no runtime machinery.",
  "Rejected as runtime machinery — build the three launch-time decisions instead.",
  "arena=auto / --max-arena  (ceiling minus 128 MiB)"))

parts.append(ev(17, "The 11.5 tok/s defect re-attributed",
  "The audit's earlier claim that the dynamic path differed from a byte-identical static control only by LLAMA_DYN_MOE=1 was confounded: the two static rows ran at different -b. A 2x2 interleaved test on one binary settles it: static at -b 1024 gives 27.18 / 26.80, dynamic at -b 1024 gives 11.45 / 11.51, dynamic at -b 256 gives 25.85 / 26.86, reference static at -b 256 gives 26.39 / 26.90. -b 1024 alone is innocent; the dynamic machinery alone is innocent; the trigger is the interaction LLAMA_DYN_MOE=1 times (prefill ubatch not equal to decode ubatch). Prefill stays healthy in the broken arm. The footprint shift (VRAM -247 MiB, GTT +251 MiB) tracks the slow rows exactly while every logged component size and the decode graph shape are identical. A later memory-logger probe did not confirm a differential host-landing allocation, so the placement hypothesis stays unconfirmed.",
  "Corrected attribution — the dynamic path also breaks Law 2 (prefill ubatch equals decode ubatch).",
  "LLAMA_DYN_MOE=1  (with -b 1024 -ub 256 triggers it)"))
parts.append(fig(build_dyn(), "Static is flat; dynamic collapses only when prefill and decode ubatch differ."))

parts.append(ev(18, "IPv6 RPC worker: the transport was IPv4-only",
  "The node/hub split over RPC needed IPv6 (wired ULA, 0.30 ms, versus 2.4 ms on Wi-Fi). The transport used getaddrinfo(AF_INET) and inet_addr, so an IPv6 literal was split at its first group. A dual-stack patch (AF_UNSPEC, IPV6_V6ONLY cleared, bracket-tolerant hosts, bracket-aware parse_endpoint) was written, applied to both ends, and verified: the node worker binds the ULA in both spellings and a bracketed v6 client completes the handshake. The node worker reports Vulkan0: AMD Radeon Pro 5600M (RADV NAVI12), 8192 MiB.",
  "Won — IPv6 transport confirmed end to end. Replay: Linux node 15.03 vs macOS 11.26 decode (1.4x), prefill 182.69 vs 11.7 (15.6x), node-bound on both (87% vs 12% busy).",
  "patches/rpc-ipv6-dualstack.patch ; rpc_server_v6.sh"))
parts.append(fig(build_rpc_prefill(), "RPC split replay, 13,213-token prompt. Prefill is 15.6x."))
parts.append(fig(build_rpc_decode(), "RPC split replay decode. Decode is 1.4x."))

parts.append(ev(19, "IQ2_XXS bytes lever: scoped, not started",
  "Requantizing the 35B experts to IQ2_XXS is the real bytes lever, but it is 1.39x fewer bytes, not 3x (0.773 MiB per expert, not 0.35). The int8 MMVQ kernel for IQ2_XXS is a separate thing, lives uncommitted, and measured about 3% slower on the dense path. The 35B's GPU mat-vec is about 3% of its step, so the kernel is not the prize there.",
  "Open — do the cheap variant first (gate/up to IQ2_XXS, down stays IQ3_S, about +5% decode); full requant only after the arena default settles and about 10 GB can be freed.",
  "IQ2XXS_STATUS.md  (plan.py GTT_PER_LAYER 274 -> ~198 for that file)"))

parts.append(ev(20, "The port's kernels reach the model: IQ2_S and IQ3_S join the q8_1 DMMV family",
  "The standalone port already matched llama.cpp's bandwidth on its fixtures; this is the same method inside the fork that runs here. mul_mat_vecq_funcs.glsl gains an mmvq_dot_product for DATA_A_IQ2_S and DATA_A_IQ3_S, the driver's K_PER_ITER 32 branch covers them, the generator emits the whole mul_mat_vec and mul_mat_vec_id q8_1 shader family for both, and ggml-vulkan.cpp registers and whitelists them. The arithmetic is the fork's own verified f32 shaders, the method is the engine's: one q8_1 activation word pair per 8-weight codebook entry, one integer dot per entry, and the sub-block scale applied after the accumulation. The 35B runs in both dispatch states and its greedy decode text with the ported kernels gated in is token-identical to the pre-port FP path.",
  "Kept, and gated to the shapes where it is measurably faster. IQ2_S leaves the per-type FP kernels from 5 columns on and IQ3_S from 2; one-column decode stays exactly as it was, so the port cannot cost decode speed on this card.",
  "GGML_VK_DISABLE_MMVQ forces float DMMV, the A/B switch for this",
  data="4096x14336 us/run, column counts 1 2 3 4 5 8 512. iq2_s: FP 155.15 193.06 238.69 302.91 403.10 569.70 12496.3 against integer 290.94 307.98 308.99 322.54 342.29 431.46 12014.8. iq3_s: FP 186.62 279.92 377.83 556.28 444.41 592.29 10004.0 against integer 197.56 201.44 215.91 294.26 307.68 378.16 9805.1. Parity against the CPU reference: MUL_MAT 49/49 and 49/49, MUL_MAT_ID 4/4 and 12/12."))

parts.append(ev(21, "Open items",
  "q4_0 KV perplexity gate at 128k is still open (the +0.14% at 16k is a cross-model proxy). The clamp root cause needs root access. At-depth TTFT for long fills is self-clamped on this adapter. q4_0 KV at 128k for the 35B is unmeasured for quality. IQ2_XXS requant is unstarted.",
  "Pending."))
parts.append('</section>')

# ---- 3. charts ----
parts.append('<section><h2>Charts</h2>')
parts.append('<p class="muted">Every chart is inline SVG generated by order_of_events.py from the tables in the markdown. Same palette and scales as the kit\'s other figures.</p>')
parts.append(fig(build_speed(), "Linux vs macOS at identical flags. Prefill 3.7 to 31x, decode 1.2 to 2.7x."))
parts.append(fig(build_placement(), "Device placement. The iGPU is 34x slower than the dGPU on decode."))
parts.append(fig(build_bw(), "Bandwidth ladder. Pinned experts at 6.9 GB/s versus pageable at 1.75 GB/s is the whole cache story."))
parts.append(fig(build_mtp_35(), "MTP +28% only when VRAM-resident."))
parts.append(fig(build_mtp_draft(), "Speculation: MTP +28% only when VRAM-resident; external draft loses every interleaved pair."))
parts.append('</section>')

# ---- 4. data tables ----
parts.append('<section><h2>Data: every test</h2>')

parts.append('<h3>Linux vs macOS, protocol flags</h3>')
parts.append('<p class="muted">-ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2, placement fix on. Decode of the last three rows is post-RDNA1-kernel.</p>')
rows = [
 ["OLMoE-1B-7B Q4_K_M", "1715", "244", "171", "~121", "7.0x / 1.4x"],
 ["LFM2.5-8B-A1B Q5_K_M", "1124", "183", "127", "97", "6.1x / 1.3x"],
 ["LFM2.5-24B-A2B IQ2_XXS", "609", "165", "100.6", "~37", "3.7x / 2.7x"],
 ["Ornith 1.0 9B Q4_K_M", "370-386", "55", "34.5-37.0", "~30", "7.0x / 1.2x"],
 ["Gemma 4 12B IT (UD-Q4_K_XL)", "313.26", "10.64", "34.75", "17.76", "29.4x / 2.0x"],
 ["Bonsai 8B Q1_0", "333.94", "16.33", "106.4", "39.09", "20.4x / 2.7x"],
 ["Ternary Bonsai 27B Q2_0 (g64)", "123.7", "4.00", "28.6", "10.58", "30.9x / 2.7x"],
]
parts.append(tbl(["Model", "n:Linux pp512", "n:macOS pp512", "n:Linux tg128", "n:macOS tg128", "ratio pp/tg"], rows))

parts.append('<h3>Decode at depth (OLMoE, f16 KV, -fa 0, p021 effect)</h3>')
rows = [
 ["512", "158.2", "147.4", "104.2", "70.4", "124.6", "88.2 / 66.1"],
 ["2048", "143.2", "88.2", "102.0", "51.0", "118.4", "92.0 / 67.1"],
 ["4096", "124.1", "57.0", "92.6", "39.0", "102.7", ""],
 ["8192", "91.2", "33.7", "", "", "", "86.9 / 61.1"],
 ["16384", "54.2", "17.8", "", "", "", "74.3 / 32.2"],
]
parts.append(tbl(["depth", "n:+p021", "n:upstream", "n:macOS patched", "n:macOS upstream", "n:LFM8B Linux", "n:LFM8B mac patched/up"], rows))

parts.append('<h3>FA on RADV (OLMoE)</h3>')
rows = [
 ["512", "165.6", "159.6", "151.6"],
 ["2048", "140.6", "147.9", "149.7"],
 ["4096", "119.7", "135.8", "140.6"],
 ["8192", "93.2", "104.2", "118.7"],
]
parts.append(tbl(["depth", "n:-fa 0 f16", "n:-fa 1 f16", "n:-fa 1 q8 KV"], rows))

parts.append('<h3>Long context (post-fan, -fa 1, q8 KV)</h3>')
rows = [
 ["OLMoE d16384", "92.8", "6676 MiB peak"],
 ["OLMoE d32768", "60.0", ""],
 ["LFM2.5-8B d16384", "118.8", "6432 MiB peak"],
 ["LFM2.5-8B d32768", "104.8", ""],
]
parts.append(tbl(["config", "n:decode tok/s", "VRAM peak"], rows))

parts.append('<h3>RDNA1 decode kernels (off/on, tok/s)</h3>')
rows = [
 ["Q1_0 int-dot mat-vec", "Bonsai 8B", "44.8", "106.4", "2.37x", "PPL -0.12% (pass)"],
 ["Q2_0 lane-per-block MMVQ", "Ternary Bonsai 27B", "21.0", "28.8", "+37%", "PPL -0.04% (pass)"],
 ["Q4_0 lane-per-block MMVQ", "Gemma 4 12B QAT", "25.7", "34.75", "+35%", "gate not met"],
 ["FA split_k x4, quantized KV", "OLMoE q8 KV d16384", "88.2", "95.6", "+8%", "PPL +0.047% (pass)"],
]
parts.append(tbl(["Change", "Model", "n:Off", "n:On", "Gain", "Correctness"], rows))

parts.append('<h3>35B expert arena at 128k (q4_0 KV, ncm 26, decode tok/s)</h3>')
rows = [
 ["0", "17.21", "160.2", "23.9"],
 ["512", "22.90", "164.6", "22.8"],
 ["1024", "26.05-26.29", "163.8", "22.4"],
 ["1152", "27.20", "163.8", "22.3"],
 ["1280", "27.22", "163.9", "22.2"],
]
parts.append(tbl(["arena MiB", "n:decode tok/s", "n:pp tok/s", "n:TTFT 2k s"], rows))

parts.append('<h3>Expert placement at 2k context (interleaved reps)</h3>')
rows = [
 ["ncm 20, no arena", "1280", "—", "11.98-12.80", "~7910"],
 ["ncm 24, arena 512", "1024", "55.2%", "24.00-24.77", "7315"],
 ["ncm 24, arena 1024", "1024", "69.4%", "27.14-27.33", "7831"],
 ["ncm 26, arena 512", "1024", "53.9%", "21.96-23.57", "6769"],
 ["ncm 26, arena 1024", "1024", "68.1%", "25.74-26.25", "7282"],
 ["ncm 26, arena 1536", "1024", "76.8%", "28.08-29.23", "7791"],
 ["ncm 27, arena 2048", "1024", "79.3%", "29.23-30.64", "8027-8031"],
]
parts.append(tbl(["Placement", "arena MiB", "hit rate", "n:decode tok/s", "n:VRAM peak MiB"], rows))

parts.append('<h3>Threads (35B, no cache, tg64, interleaved x3, cooled)</h3>')
rows = [
 ["2", "11.43"],
 ["4", "14.51"],
 ["7", "18.02"],
 ["8", "18.70"],
 ["14", "18.89"],
]
parts.append(tbl(["-t", "n:tg64 tok/s"], rows))

parts.append('<h3>Speculative decoding</h3>')
rows = [
 ["Qwen3.5-4B, fully in VRAM", "61.0", "77.9 (n-max 2)", "+28%", "not measured"],
 ["Qwen3.6-35B, experts on CPU", "8.0", "6.0 (n-max 1)", "-25% to -34%", "0.51 vs ~4.5"],
]
parts.append(tbl(["Model", "n:baseline", "n:best MTP", "change", "macOS"], rows))
rows = [
 ["none (ncm 20)", "—", "10.13", "1.00", "—"],
 ["none (ncm 30)", "—", "6.33", "1.00", "—"],
 ["Qwen3.5-4B on dGPU", "2", "4.23", "2.45", "72.7%"],
 ["Qwen3.5-4B on dGPU", "4", "4.9", "3.16", "55.1%"],
 ["Qwen3.5-4B on iGPU", "2", "1.1", "—", "72.7%"],
]
parts.append(tbl(["Draft", "n:n-max", "n:decode tok/s", "n:tokens per pass", "n:acceptance"], rows))

parts.append('<h3>RPC split replay (13,213-token prompt)</h3>')
rows = [
 ["Linux / RADV", "16.5 (15.8-17.4)", "0.109 s", "103 / 183", "15.0", "0.79 / 0.73", "14.99 GB", "7.01 GB"],
 ["macOS / MoltenVK", "11.3 (11.3-11.9)", "0.154 s", "55 / 11.7", "—", "0.73", "14.80 GB", "—"],
]
parts.append(tbl(["Node OS", "n:decode tok/s", "n:step", "n:prefill short/13k", "n:decode @13k", "n:MTP accept", "n:hub VRAM", "n:node VRAM"], rows))

parts.append('<h3>Correctness gate (wikitext-2, ctx 512, within 1.5% of macOS)</h3>')
rows = [
 ["OLMoE-1B-7B Q4_K_M", "9.1320", "9.1635", "0.34%", "pass"],
 ["Ornith 1.0 9B Q4_K_M", "7.5857", "7.5853", "0.01%", "pass"],
 ["LFM2.5-8B-A1B Q5_K_M", "25.6186", "25.5055", "0.44%", "pass"],
 ["LFM2.5-24B-A2B IQ2_XXS", "14.4496", "14.2268", "1.57%", "over"],
 ["24B, int-dot disabled", "14.2121", "14.2268", "0.10%", "pass"],
]
parts.append(tbl(["Model", "n:Linux PPL", "n:macOS PPL", "n:diff", "gate"], rows))

parts.append('<h3>KV quality at 16k (Ornith, -c 16384, 3 chunks)</h3>')
rows = [
 ["f16", "5.9919", "baseline"],
 ["q8_0", "5.9921", "+0.003%"],
 ["q8_0/q4_0", "5.9996", "+0.13%"],
 ["q4_0", "6.0005", "+0.14%"],
]
parts.append(tbl(["KV type", "n:PPL", "delta"], rows))
parts.append('</section>')

# ---- 5. innovations ledger ----
parts.append('<section><h2>Innovations ledger</h2>')
parts.append('<p class="muted">Every change, its switch, and what it did. "Kept" means it is on by default in the build.</p>')
rows = [
 ["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1", "env", "21x (8.03 to 171)", "kept (mandatory)"],
 ["p021 heads-first dispatch", "patch", "16k 17.8 to 54.2 (3.04x)", "kept"],
 ["Fan controller (t2fan-gpu)", "system", "~15% bandwidth-limited decode", "kept"],
 ["GPU-mode VRAM switch", "system", "1.0-1.4 GB to 91 MiB idle", "kept"],
 ["FA at depth on RADV", "kernel", "q8 KV +27% at 8k vs -fa 0", "kept"],
 ["Q1_0 int-dot mat-vec", "kernel", "2.37x (44.8 to 106.4)", "kept"],
 ["Q2_0 lane-per-block MMVQ", "kernel", "+37% (21.0 to 28.8)", "kept"],
 ["Q4_0 lane-per-block MMVQ", "kernel", "+35% (25.7 to 34.75)", "kept, PPL gate not met"],
 ["FA split_k (quantized KV)", "kernel", "+8% E2E (+4 to +13% by arm)", "kept"],
 ["FA wide loads + GQA tile staging", "kernel", "+11% E2E at 8k/32k", "kept"],
 ["Pinned host experts (--load-mode none)", "config", "2.4x over pageable", "kept"],
 ["MoE expert cache", "feature", "+58% at 128k (17.2 to 27.2)", "kept"],
 ["MoE cache one-sync", "patch", "wash (26.11 vs 26.05)", "kept (stall avoidance)"],
 ["-ub 512 for prompts", "config", "+51% prefill, ~-1% decode", "kept"],
 ["q4_0 KV for capacity", "config", "+4 to +7% decode at depth", "kept (default stays q8_0)"],
 ["Threads -t 8", "config", "11.43 to 18.70 (+64%)", "kept"],
 ["Runtime-adaptive arena", "feature", "+2 to 3% only", "rejected"],
 ["MoE cache no-upload mode", "feature", "1 to 16% slower", "rejected"],
 ["MoE cache prefetch", "feature", "wash (24.77 vs 24.83)", "rejected"],
 ["Speculation on 35B (MTP/external)", "feature", "-25% to -58%", "rejected for 35B"],
 ["Expert cache on GPT-OSS", "feature", "loses (7.16 vs 11.89)", "rejected for GPT-OSS"],
 ["IQ2_XXS MMVQ kernel", "kernel", "~3% slower on dense path", "uncommitted, not kept"],
 ["Larger workgroup / rows per WG 8", "kernel", "worse or flat", "rejected"],
 ["lane-per-64 (uneven k)", "kernel", "+40% where k splits, -15% where not", "rejected"],
 ["B-transpose in shader", "kernel", "~25% cost", "rejected"],
 ["PR28507 staging on RDNA1", "kernel", "2 to 4x slower quantized KV", "rejected on RDNA1"],
 ["IPv6 RPC dual-stack", "patch", "transport confirmed end to end", "kept"],
]
parts.append(tbl(["Change", "Kind", "Measured effect", "Status"], rows))
parts.append('</section>')

# ---- 6. rejected ----
parts.append('<section><h2>Rejected and negative results</h2>')
parts.append('<ul class="notes">')
for t in [
 "Speculative decoding on the 35B: MTP -25 to -34%, external draft -21 to -41% per pair, -58% best against best. Wins only when VRAM-resident (+28% on the 4B).",
 "Expert cache on GPT-OSS 20B: still loses (7.16 vs 11.89 tok/s); use --n-cpu-moe 10 --load-mode none, no arena.",
 "Runtime-adaptive arena: +2 to 3% over the correct static comparator, not worth the machinery.",
 "No-upload decode mode: 1 to 16% slower; the upload path stays the default.",
 "Prefetch into the cache: wash (24.77 vs 24.83).",
 "Filling the arena to the wall (8167 MiB): 8 to 12% slower than leaving about 100 MiB.",
 "SMT on dense Ornith: -t 16 gives 2.60 vs 4.28 tok/s.",
 "iGPU placement (UHD 630): 2.71 tok/s, below CPU at 8.35.",
 "-nkvo 1 (KV in host RAM): Ornith 1 to 3 tok/s at 32 to 64k.",
 "KV streaming fork: CUDA-only, Vulkan disqualified; cost estimated only.",
 "IQ2_XXS MMVQ prototype: about 3% loss on the dense path; MoE half unmeasured.",
 "PR28507 staging on RDNA1: regression for quantized KV.",
 "Larger workgroup size and rows per workgroup 8: worse or flat.",
]:
    parts.append("<li>" + t + "</li>")
parts.append("</ul></section>")

# ---- 7. instruments ----
parts.append('<section><h2>Instruments and hooks</h2>')
parts.append('<p class="muted">Every profiler and environment hook named in the kit, with default state.</p>')
rows = [
 ["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1", "force VRAM placement", "off (must export)"],
 ["GGML_VK_DISABLE_P021_MR", "toggle p021 heads-first", "off"],
 ["GGML_VK_DISABLE_FA_WIDE / _RS1 / _DS4", "off switches for FA wide loads, row_split 1, D_split 4", "off"],
 ["GGML_VK_DISABLE_FA_GQA", "revert GQA tile staging", "off"],
 ["GGML_VK_DISABLE_Q1_0_MMVQ / _Q2_0_MMVQ_T / _Q4_0_MMVQ_T", "revert the three mat-vec kernels", "off"],
 ["GGML_VK_DISABLE_FA_QSPLIT", "revert FA split_k", "off"],
 ["GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "24B PPL 14.4496 to 14.2121", "off"],
 ["GGML_VK_DISABLE_MMVQ", "force float DMMV (bit-identical to default)", "off"],
 ["GGML_VK_PERF_LOGGER (+_FREQUENCY, _CONCURRENT)", "per-op GPU ms and GFLOPS", "off"],
 ["GGML_VK_SYNC_LOGGER", "barrier trace", "off"],
 ["GGML_VK_MEMORY_LOGGER", "allocation placement trace", "off"],
 ["GGML_SCHED_DEBUG=2", "graph split map, Vulkan vs CPU", "off"],
 ["GGML_HOST_PROF", "per-slot host wall time", "off"],
 ["GGML_VK_PLAN_CACHE", "reuse split fusion keyed by cgraph uid", "off"],
 ["GGML_VK_SUBMIT_DIV", "submit batching", "off"],
 ["LLAMA_GREEDY_FAST", "faster greedy", "off"],
 ["GGML_VK_VISIBLE_DEVICES", "pin the AMD device", "set by gpu_sysfs.sh"],
 ["COOL_C", "cool gate before each run", "65"],
 ["amdgpu.gttsize", "GTT size (needs sudo)", "driver default"],
]
parts.append(tbl(["Hook / env", "Measures or enables", "Default"], rows))
parts.append('</section>')

# ---- 8. open items ----
parts.append('<section><h2>Open items</h2>')
parts.append('<ul class="notes">')
for t in [
 "q4_0 KV perplexity gate at 128k for the 35B: still open; the +0.14% at 16k is a cross-model proxy.",
 "Root cause of the 800 MHz clamp: needs root, turbostat, rdmsr; adapter of 96 W or more untested.",
 "At-depth TTFT for long fills: self-clamped on this adapter; needs a bigger adapter or a clamp fix.",
 "IQ2_XXS requant of the 35B experts: unstarted; needs about 10 GB freed.",
 "Gemma 4 Q4_0 kernel does not meet the 0.1% perplexity gate (KL 0.101 vs 0.156 upstream).",
 "q8_0 KV planner ceiling at 128k (planner 640, measured 768): planner is conservative pre-flight.",
 "GTT budget unreconciled between plan.py (274 + 520) and measured (277 + 398): prefer ncm 26.",
 "The ported IQ2_S/IQ3_S integer-dot kernels are enabled from a crossover measured at 4096x14336 shapes only, and the 128k bar has not been re-measured with them present.",
 "Prefill never reaches the ported kernels: at large n the experts go to the matmul family, where iq3_s already has matmul_id_iq3_s_q8_1 and iq2_s has no Q8_1 kernel at all (y falls back to f16); an iq2_s Q8_1 matmul on the fork tc_mmq_int_k machinery is the next prefill-side lever.",
]:
    parts.append("<li>" + t + "</li>")
parts.append("</ul></section>")

# ---- 9. provenance ----
parts.append('<section><h2>Provenance</h2>')
parts.append('<ul class="notes">')
for t in [
 "Base upstream commit: 2a667032dc788c3a071d538e0b572e45a3f12731.",
 "Engine commit: 64a56f0 (patch patches/rpc-ipv6-dualstack.patch, rpc_server_v6.sh, README).",
 "Patch source commit: 277dda91d on ~/llama.cpp-rpc branch rpc-ipv6 (4 files, 315 lines).",
 "Worker build: ~/llama.cpp/build-vulkan (GGML_RPC=ON, GGML_VULKAN=ON), relinked with the consolidated patch; RDNA1 Vulkan files untouched.",
 "Patches in the kit: p021-heads-first, rdna1-decode-kernels, rdna1-test-backend-ops-perf-shapes, rdna1-fa-wide-loads, fa-gqa-decode, moe-cache-one-sync, moe-no-pcie-decode (experimental), rpc-ipv6-dualstack.",
 "Port patch in the kit: engine/strata-vulkan/llamacpp-iq2s-iq3s-q8_1-mmvq.patch (mul_mat_vecq_funcs.glsl, mul_mat_vecq.comp, vulkan-shaders-gen.cpp, ggml-vulkan.cpp), applied in the working tree at ~/llama.cpp and uncommitted there.",
 "Hub build b_4350: upstream 2a667032d plus the rpc patch plus -DGGML_RPC=ON, CUDA sm_89.",
 "Companion figures: LINUX_VS_MACOS.html, SPEED_REPORT.html, and the SVGs in this directory.",
]:
    parts.append("<li>" + t + "</li>")
parts.append("</ul></section>")

parts.append("""<footer>
<div>Sources: engine/linux/{README,LONG_CONTEXT,DECODE_CLIFF,MOE_CACHE_REVIEW,IQ2XXS_STATUS,HANDOFF-linux-vulkan,KERNEL_NOTES}.md; arena/{DESIGN,RESULTS,DYNAMIC-MEMORY-AUDIT}.md; data/README.md and the CSVs; telemetry/TELEMETRY.md. Companion to LINUX_VS_MACOS.html and SPEED_REPORT.html.</div>
<div>Generated by order_of_events.py. No dates in this document by design.</div>
</footer>""")

parts.append("</main></body></html>")

out = "\n".join(parts)
with open(os.path.join(HERE, "ORDER_OF_EVENTS.html"), "w") as f:
    f.write(out)
print("wrote ORDER_OF_EVENTS.html", len(out), "bytes")