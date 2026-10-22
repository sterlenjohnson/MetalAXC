#!/usr/bin/env python3
"""Build the record's cap-climb CSV from the 1 Hz telemetry of the profiled runs.

Each row is one sample of one run: the seconds since the engine started, the
GPU junction, the CPU clock and the package power.  The runs are the profiled
Strata 32k attempts: a 20 W cap through the load phase, then the working cap
for the prefill, with the pool's worker count as the other variable.

    python3 engine/linux/mk_cap_climb.py
"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("SCRATCH", "/tmp/opencode")
OUT = os.path.join(HERE, "data", "cap_climb.csv")

# tag, label, cap W for the prefill, pool workers
RUNS = [
    ("strata.prof.32k.smp",   "40 W, 20 W load", 40, 0),
    ("strata.prof35.32k.smp",  "35 W, 20 W load", 35, 0),
    ("strata.prof35p4.32k.smp", "35 W, 4 pool workers", 35, 4),
    ("strata.prof35p1.32k.smp", "35 W, 1 pool worker", 35, 1),
    ("strata.prof30.32k.smp",  "30 W, 20 W load", 30, 0),
]


def samples(path):
    """(t, jct C, cpu MHz, watts) from the 1 Hz sampler: epoch jct edge sclk cpu watts."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        f = line.split()
        if len(f) < 6:
            continue
        try:
            out.append((int(f[0]), int(f[1]) / 1000.0, float(f[4]), int(f[5]) / 1e6))
        except ValueError:
            continue
    return out


def main():
    rows = []
    for name, label, cap, pool in RUNS:
        s = samples(os.path.join(SCRATCH, name))
        if not s:
            print(f"  (no telemetry for {name}, skipped)")
            continue
        t0 = s[0][0]
        for t, jct, cpu, w in s:
            rows.append([label, cap, pool, t - t0, round(jct, 1), round(cpu), round(w, 1)])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "cap_w", "pool_workers", "t_s", "jct_c", "cpu_mhz", "watts"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
