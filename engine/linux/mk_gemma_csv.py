#!/usr/bin/env python3
"""Build the record's Gemma 4 12B CSV from the ladder's telemetry.

Gemma 4 12B is 48 layers in a 5:1 local:global pattern: 40 sliding-window
layers (a 1024-token window) and 8 global layers that carry the whole history.
The ladder is 2k -> 32k -> 64k -> 128k of PROMPT at a 131072-token context,
with the cap that each depth survives.

    python3 engine/linux/mk_gemma_csv.py
"""
import csv
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("SCRATCH", "/tmp/opencode")
OUT = os.path.join(HERE, "data", "gemma4_12b_ladder.csv")

# tag -> (prompt tokens, the cap W for the run, what it was)
RUNS = [
    ("g4lad2.2k",   2001,  35, "the ladder, 35 W"),
    ("g4lad2.32k",  32367, 35, "the ladder, 35 W"),
    ("g4lad2.64k",  63094, 30, "the ladder, 30 W"),
    ("g4lad2.128k", 126013, 30, "the ladder, 30 W"),
    ("g4lad.2k",    2001,  40, "the fixed-cap ladder, 40 W"),
    ("g4lad.32k",   32367, 40, "the fixed-cap ladder, 40 W"),
    ("g4lad.64k",   63094, 40, "the fixed-cap ladder, 40 W"),
    ("g4lad.128k",  126013, 40, "the fixed-cap ladder, 40 W"),
    ("g4cap30.32k", 32367, 30, "the cap sweep at 32k"),
    ("g4cap35.32k", 32367, 35, "the cap sweep at 32k"),
    ("g4lad3.2k",   2001,  35, "the ladder, second rep (the VRAM junction is sampled)"),
    ("g4lad3.32k",  32367, 35, "the ladder, second rep (the VRAM junction is sampled)"),
    ("g4lad3.64k",  63094, 30, "the ladder, second rep (the VRAM junction is sampled)"),
    ("g4lad3.128k", 126013, 30, "the ladder, second rep (the VRAM junction is sampled)"),
]


def parse_log(path):
    """The engine's own numbers: the prefill and decode rates, the buffers."""
    out = {}
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return out
    for line in txt.splitlines():
        m = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second", line)
        if m:
            out["pp_ms"] = float(m.group(1))
            out["pp_tok_s"] = float(m.group(3))
        m = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second", line)
        if m:
            out["tg_ms"] = float(m.group(1))
            out["tg_tok_s"] = float(m.group(3))
        m = re.search(r"load time\s*=\s*([\d.]+)\s*ms", line)
        if m:
            out["load_ms"] = float(m.group(1))
        m = re.search(r"Vulkan0 model buffer size\s*=\s*([\d.]+)\s*MiB", line)
        if m:
            out["model_mib"] = float(m.group(1))
        m = re.search(r"Vulkan0 KV buffer size\s*=\s*([\d.]+)\s*MiB", line)
        if m:
            # the log opens with a 0.00 MiB fit pass; the real allocation is later,
            # and Gemma 4 has two buffers (the global layers' and the SWA ones')
            out.setdefault("kv_all", []).append(float(m.group(1)))
        m = re.search(r"Vulkan0 compute buffer size\s*=\s*([\d.]+)\s*MiB", line)
        if m:
            out["compute_mib"] = float(m.group(1))
    kv = out.pop("kv_all", [])
    out["kv_mib"] = sum(v for v in kv if v > 0)
    return out


def parse_smp(path):
    """The 1 Hz telemetry: the junction, the VRAM junction, the clock and watts.

    Two layouts are in the wild: the old one (24 fields: epoch loadavg jct edge
    sclk watts cpu0..15 and the SMC's raw plimit as two tokens) and the current
    one (25 fields), which adds the VRAM junction (temp3) between the edge and
    the clock.  The field count tells them apart.
    """
    rows = []
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None
    for line in txt.splitlines():
        f = line.split()
        if len(f) < 7:
            continue
        try:
            if len(f) >= 25:
                jct, edge, mem = int(f[2]) / 1000.0, int(f[3]) / 1000.0, int(f[4]) / 1000.0
                sclk, watts = int(f[5]) / 1e6, int(f[6]) / 1e6
            else:
                jct, edge, mem = int(f[2]) / 1000.0, int(f[3]) / 1000.0, None
                sclk, watts = int(f[4]) / 1e6, int(f[5]) / 1e6
            rows.append((jct, edge, mem, sclk, watts))
        except ValueError:
            continue
    if not rows:
        return None
    jct = [r[0] for r in rows]
    sclk = [r[3] for r in rows]
    w = [r[4] for r in rows]
    mem = [r[2] for r in rows if r[2] is not None]
    n = max(1, len(jct) // 3)
    return dict(jct_peak=max(jct), jct_mean=statistics.mean(jct),
                sclk_med=statistics.median(sclk), w_med=statistics.median(w), w_peak=max(w),
                jct_first=statistics.mean(jct[:n]), jct_last=statistics.mean(jct[-n:]),
                mem_peak=max(mem) if mem else 0.0,
                samples=len(rows))


def main():
    rows = []
    for tag, depth, cap, note in RUNS:
        log = os.path.join(SCRATCH, tag + ".log")
        smp = os.path.join(SCRATCH, tag + ".smp")
        if not os.path.exists(log):
            continue
        e = parse_log(log)
        t = parse_smp(smp) or {}
        rows.append([
            tag, depth, 131072, cap,
            round(e.get("pp_tok_s", 0), 2), round(e.get("tg_tok_s", 0), 2),
            round(t.get("jct_peak", 0), 1), round(t.get("jct_first", 0), 1),
            round(t.get("jct_last", 0), 1),
            round(t.get("sclk_med", 0), 0), round(t.get("w_med", 0), 1), round(t.get("w_peak", 0), 1),
            round(t.get("mem_peak", 0), 1),
            round(e.get("kv_mib", 0), 1), round(e.get("model_mib", 0), 1), round(e.get("compute_mib", 0), 1),
            "OK" if e.get("pp_tok_s") else "FAILED",
            note,
        ])
    if not rows:
        print("no runs found in", SCRATCH)
        return
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "prompt_tokens", "ctx", "cap_w", "pp_tok_s", "tg_tok_s",
                    "jct_peak_c", "jct_first_third_c", "jct_last_third_c",
                    "sclk_med_mhz", "watts_med_w", "watts_peak_w", "mem_peak_c",
                    "kv_mib", "model_mib", "compute_mib", "status", "note"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
