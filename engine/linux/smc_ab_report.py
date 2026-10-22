#!/usr/bin/env python3
"""Summarise a phase telemetry file: the GPU, every core, and the SMC's ask.

The .smp files written by llama_smc_ab.sh carry one row per second:

    epoch loadavg jct edge sclk watts cpu0..cpu15 smc_plimit_raw

The old sampler's problem is visible here: it read the FIRST core of
/proc/cpuinfo, so a run whose core 0 was idle read as an 800 MHz throttle.
This reports every core, the SMC's dGPU step (the request the daemon in
fixed mode ignores), and the phase the SMC asked in.

    python3 engine/linux/smc_ab_report.py /tmp/opencode/run.smp [...]
"""
import os
import statistics
import sys


def parse(path):
    rows = []
    for line in open(path):
        f = line.split()
        if len(f) < 9:
            continue
        try:
            cpu = [float(x) for x in f[6:22]]
        except ValueError:
            continue
        try:
            jct = int(f[2]) / 1000.0
            edge = int(f[3]) / 1000.0
            sclk = int(f[4]) / 1e6
            watts = int(f[5]) / 1e6
        except ValueError:
            continue
        # the raw plimit is TWO whitespace-separated tokens ("00000000 0f"): the
        # four step bytes as one word, then the dGPU byte
        dg = cpu_step = None
        if len(f) >= 24:
            try:
                word = int(f[22], 16)
                b = word.to_bytes(4, "little")
                cpu_step = b[0] & 0x7F
                dg = int(f[23], 16) & 0x7F
            except (ValueError, IndexError):
                pass
        rows.append(dict(t=int(f[0]), jct=jct, edge=edge, sclk=sclk, watts=watts,
                         cpu=cpu, dg=dg, cs=cpu_step))
    return rows


def report(path, busy_w=20.0):
    rows = parse(path)
    if not rows:
        print(f"{path}: no parsable rows")
        return None
    t0 = rows[0]["t"]
    busy = [r for r in rows if r["watts"] >= busy_w]
    if not busy:
        busy = rows
    meds = []
    for i in range(len(busy[0]["cpu"])):
        v = sorted(r["cpu"][i] for r in busy)
        meds.append(v[len(v) // 2])
    awake = [m for m in meds if m > 900]
    dgs = [r["dg"] for r in busy if r["dg"] is not None]
    css = [r["cs"] for r in busy if r["cs"] is not None]
    caps = set()
    for r in busy:
        if r["dg"] is not None:
            caps.add(r["dg"])

    out = dict(
        path=path, n=len(busy), dur=rows[-1]["t"] - t0,
        jct=max(r["jct"] for r in rows),
        edge=max(r["edge"] for r in rows),
        watts_med=statistics.median(r["watts"] for r in busy),
        watts_max=max(r["watts"] for r in busy),
        sclk_med=statistics.median(r["sclk"] for r in busy),
        n_awake=len(awake),
        cpu_med=statistics.median(awake) if awake else 0,
        cpu_min=min(awake) if awake else 0,
        cpu_max=max(awake) if awake else 0,
        dg_max=max(dgs) if dgs else 0,
        dg_hi=sum(1 for d in dgs if d >= 12) if dgs else 0,
        cs_max=max(css) if css else 0,
        cs_hi=sum(1 for c in css if c >= 10) if css else 0,
        meds=meds,
    )
    print(f"\n=== {os.path.basename(path)}  ({out['n']} busy samples, {out['dur']} s) ===")
    print(f"  GPU      {out['watts_med']:.0f} W median, {out['watts_max']:.0f} W peak, "
          f"sclk {out['sclk_med']:.0f} MHz median")
    print(f"  temp     junction {out['jct']:.0f} C peak, edge {out['edge']:.0f} C peak")
    print(f"  CPU      {out['n_awake']}/16 cores awake, median {out['cpu_med']:.0f} MHz, "
          f"range {out['cpu_min']:.0f}-{out['cpu_max']:.0f}")
    print(f"  per-core medians: {[int(m) for m in meds]}")
    print(f"  SMC      dGPU step max {out['dg_max']} ({out['dg_hi']} samples at >=12), "
          f"CPU step max {out['cs_max']} ({out['cs_hi']} samples at >=10)")
    return out


def main():
    paths = sys.argv[1:]
    if not paths:
        print("give one or more .smp files")
        return
    for p in paths:
        report(p)


if __name__ == "__main__":
    main()
