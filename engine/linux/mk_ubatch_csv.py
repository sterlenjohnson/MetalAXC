#!/usr/bin/env python3
"""Build the record's CSV for the ubatch x arena x depth grid and the clamp A/B
straight from the run logs and telemetry, so no number is transcribed by hand.

Reads <tag>.log (the engine's own perf lines) and <tag>.smp (the 1 Hz
telemetry) from the scratch directory, and writes
engine/linux/data/ubatch_arena_depth.csv.

The clamp column is the BD PROCHOT bit (MSR 0x1FC bit 0) state for the run:
on = the CPU still obeys the SMC, off = the bit was cleared with prochot.py
off.  "-" means the run is not part of the A/B and the state is immaterial:
the 2k grid rows never took the junction past 84 C, and the clamp does not
fire below about 95 C.
"""
import csv
import os
import re
import sys

HERE = os.environ.get("SCRATCH", "/tmp/opencode")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "data", "ubatch_arena_depth.csv")

# tag, depth (prompt tokens), ctx, dGPU cap W, ub, arena MiB, clamp
RUNS = [
    ("ub512.ar1024.r1",  2001, 131072, 45, 512, 1024, "-"),
    ("ub512.ar1024.r2",  2001, 131072, 45, 512, 1024, "-"),
    ("ub512.ar896.r1",   2001, 131072, 45, 512,  896, "-"),
    ("ub512.ar896.r2",   2001, 131072, 45, 512,  896, "-"),
    ("ub768.ar768.r1",   2001, 131072, 45, 768,  768, "-"),
    ("ub768.ar768.r2",   2001, 131072, 45, 768,  768, "-"),
    ("ub1024.ar640.r1",  2001, 131072, 45, 1024, 640, "-"),
    ("ub1024.ar640.r2",  2001, 131072, 45, 1024, 640, "-"),
    ("ub1024.ar768.r1",  2001, 131072, 45, 1024, 768, "off"),
    ("ub1024.ar768.r2",  2001, 131072, 45, 1024, 768, "off"),
    ("ub1024.ar896.r1",  2001, 131072, 45, 1024, 896, "off"),
    ("ub1024.ar1152.r1", 2001, 131072, 45, 1024, 1152, "off"),
    ("ub1280.ar640.r1",  2001, 131072, 45, 1280, 640, "off"),
    ("ub1280.ar512.r1",  2001, 131072, 45, 1280, 512, "off"),
    ("ub1536.ar512.r1",  2001, 131072, 45, 1536, 512, "off"),
    ("d.ll32k",         32367, 131072, 35,  256, 1152, "on"),
    ("depth2.ll32k",    32367, 131072, 45, 1024,  640, "off"),
    ("depth2b.ll32k",   32367, 131072, 45,  512, 1024, "off"),
    ("control.clampON.32k", 32367, 131072, 45, 1024, 640, "on"),
    ("clampOFF.32k",    32367, 131072, 45, 1024,  640, "off"),
    ("clampON.64k",     63094, 131072, 45, 1024,  640, "on"),
    ("clampOFF.64k",    63094, 131072, 45, 1024,  640, "off"),
    ("lad35.32k",       32367, 131072, 35, 1024,  640, "off"),
    ("lad35.64k",       63094, 131072, 35, 1024,  640, "off"),
    ("lad35.128k",     126013, 131072, 35, 1024,  640, "off"),
    ("lad35.128k.b",   126013, 131072, 35,  512, 1024, "off"),
    ("lad40.2k",         2001, 131072, 40, 1024,  640, "off"),
    ("lad40.32k",       32367, 131072, 40, 1024,  640, "off"),
    ("lad40.64k",       63094, 131072, 40, 1024,  640, "off"),
    ("lad40.128k",     126013, 131072, 40, 1024,  640, "off"),
    ("lad40.128k.b",   126013, 131072, 40,  512, 1024, "off"),
]


def telemetry(tag):
    """Peak junction, memory and power from the 1 Hz sampler."""
    path = os.path.join(HERE, tag + ".smp")
    if not os.path.exists(path):
        return None
    jct = mem = watts = 0
    rows = []
    for line in open(path):
        f = line.split()
        if len(f) >= 12:
            # level.sh: epoch edge jct mem sclk watts cpu fan ...
            try:
                rows.append((int(f[2]), int(f[4]), int(f[5])))
            except ValueError:
                pass
        elif len(f) >= 6:
            # two 6-field layouts: f[1] is a load average (llama_watch.sh) or a
            # temperature in mC (ubsweep.sh)
            try:
                if float(f[1]) < 100:      # epoch load jct sclk cpu watts
                    rows.append((int(f[2]), 0, int(f[5])))
                else:                     # epoch jct mem sclk cpu watts
                    rows.append((int(f[1]), int(f[2]), int(f[5])))
            except ValueError:
                pass
    if not rows:
        return None
    for j, m, w in rows:
        jct = max(jct, j)
        mem = max(mem, m)
        watts = max(watts, w)
    return jct / 1000.0, mem / 1000.0, watts / 1e6


def main():
    out = []
    for tag, depth, ctx, cap, ub, arena, clamp in RUNS:
        log = os.path.join(HERE, tag + ".log")
        if not os.path.exists(log):
            print(f"  (no log for {tag}, skipped)")
            continue
        text = open(log, errors="replace").read()
        pp = re.search(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens.*?([0-9.]+) tokens per second", text)
        tg = re.search(r"eval time =\s*([0-9.]+) ms /\s*(\d+) runs.*?([0-9.]+) tokens per second", text)
        hit = re.search(r"hit rate = ([0-9.]+)%", text)
        up = re.search(r"uploaded = ([0-9.]+) MiB", text)
        tel = telemetry(tag)
        jct, mem, watts = tel if tel else ("", "", "")

        if pp and tg:
            status, note = "OK", ""
        else:
            why = re.search(r"Not enough memory[^\n]*", text)
            npast = re.findall(r"n_past = (\d+)", text)
            reached = f"{npast[-1]}/{depth}" if npast else ""
            if why:
                status, note = "FAILED", why.group(0)[:48]
            else:
                status = "KILLED"
                note = (f"killed at n_past {reached}" if reached else "killed before the perf print")
                if jct != "":
                    note += f", junction {jct:.0f} C"
            out.append([tag, depth, ctx, cap, clamp, ub, arena,
                        "", "", "", "", "", "",
                        f"{jct:.0f}" if jct != "" else "",
                        f"{mem:.0f}" if mem != "" else "",
                        f"{watts:.0f}" if watts != "" else "",
                        status, note])
            continue

        out.append([
            tag, depth, ctx, cap, clamp, ub, arena,
            pp.group(3), pp.group(1), tg.group(3), tg.group(1),
            hit.group(1) if hit else "", up.group(1) if up else "",
            f"{jct:.0f}" if jct != "" else "", f"{mem:.0f}" if mem != "" else "",
            f"{watts:.0f}" if watts != "" else "",
            "OK", "",
        ])

    hdr = ["tag", "prompt_tokens", "ctx", "dgpu_cap_w", "clamp", "ub", "arena_mib",
           "pp_tok_s", "pp_ms", "tg_tok_s", "tg_ms", "hit_rate_pct", "uploaded_mib",
           "jct_peak_c", "mem_peak_c", "watts_peak_w", "status", "note"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(out)
    print(f"wrote {len(out)} rows to {OUT}")
    for r in out:
        print("  ", " | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
