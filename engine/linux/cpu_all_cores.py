#!/usr/bin/env python3
"""The CPU's clock per core, sampled while something else is running.

The old sampler read `awk '/cpu MHz/{print $2; exit}' /proc/cpuinfo` - the
FIRST core only - so an idle core 0 looked like a 800 MHz throttle when the
box was in fact fine.  This reads every core, every second, and reports the
distribution: the median over the busy cores, the hottest core, and the
package's aggregate (from the busy cores' mean).

    python3 engine/linux/cpu_all_cores.py            # 10 s, prints a table
    python3 engine/linux/cpu_all_cores.py --raw 60   # 60 samples, raw

The GPU's power and clock are sampled at the same time from the hwmon node,
so the CPU's response to the GPU's load is visible in one file.
"""
import os
import re
import sys
import time

GPU_HWMON = None


def find_gpu():
    global GPU_HWMON
    for base in ("/sys/class/drm/card2/device", "/sys/class/drm/card1/device",
                 "/sys/class/drm/card0/device"):
        p = os.path.join(base, "hwmon", "hwmon6")
        if os.path.exists(os.path.join(p, "power1_average")):
            GPU_HWMON = p
            return p
    for card in sorted(os.listdir("/sys/class/drm")):
        if not card.startswith("card"):
            continue
        base = f"/sys/class/drm/{card}/device/hwmon"
        if os.path.isdir(base):
            for h in sorted(os.listdir(base)):
                p = os.path.join(base, h)
                if os.path.exists(os.path.join(p, "power1_average")):
                    GPU_HWMON = p
                    return p
    return None


def hw(name, default=0):
    try:
        return open(os.path.join(GPU_HWMON, name)).read().strip()
    except OSError:
        return default


def all_cores_mhz():
    """Every core's MHz, in core order."""
    out = []
    for line in open("/proc/cpuinfo"):
        m = re.match(r"cpu MHz\s*:\s*([\d.]+)", line)
        if m:
            out.append(float(m.group(1)))
    return out


def sample():
    cores = all_cores_mhz()
    try:
        watts = int(hw("power1_average", "0")) / 1e6
    except ValueError:
        watts = 0.0
    try:
        sclk = int(hw("freq1_input", "0")) / 1e6
        jct = int(hw("temp2_input", "0")) / 1000.0
        edge = int(hw("temp1_input", "0")) / 1000.0
    except ValueError:
        sclk = jct = edge = 0.0
    load = os.getloadavg()[0]
    return dict(cores=cores, watts=watts, sclk=sclk, jct=jct, edge=edge, load=load)


def summarize(rows, busy_w=15.0):
    """The clock over the cores that were actually awake (the GPU was working)."""
    busy = [r for r in rows if r["watts"] >= busy_w]
    if not busy:
        busy = rows
    if not busy:
        return None
    core_medians = []
    for i in range(len(busy[0]["cores"])):
        vals = sorted(r["cores"][i] for r in busy)
        core_medians.append(vals[len(vals) // 2])
    awake = [m for m in core_medians if m > 900]
    flat = sorted(m for r in busy for m in r["cores"])
    return dict(
        n=len(busy),
        core_med=core_medians,
        awake_med=sorted(awake)[len(awake) // 2] if awake else 0.0,
        awake_min=min(awake) if awake else 0.0,
        awake_max=max(awake) if awake else 0.0,
        n_awake=len(awake),
        all_median=flat[len(flat) // 2],
        watts_med=sorted(r["watts"] for r in busy)[len(busy) // 2],
        sclk_med=sorted(r["sclk"] for r in busy)[len(busy) // 2],
        jct_max=max(r["jct"] for r in busy),
    )


def main():
    raw = "--raw" in sys.argv
    n = 10
    for a in sys.argv[1:]:
        if a.isdigit():
            n = int(a)
    find_gpu()
    rows = []
    for i in range(n):
        rows.append(sample())
        if raw:
            print(f"{time.strftime('%H:%M:%S')} "
                  f"gpu={rows[-1]['watts']:5.1f}W sclk={rows[-1]['sclk']:5.0f} "
                  f"jct={rows[-1]['jct']:5.1f} "
                  + " ".join(f"{m:5.0f}" for m in rows[-1]["cores"]), flush=True)
        else:
            time.sleep(1)
    s = summarize(rows)
    if not s:
        print("no samples")
        return
    print(f"\nsamples: {s['n']} (GPU >= 15 W)   GPU {s['watts_med']:.0f} W, "
          f"sclk {s['sclk_med']:.0f} MHz, junction peak {s['jct_max']:.0f} C")
    print("per-core median MHz:")
    for i, m in enumerate(s["core_med"]):
        print(f"  core {i:2d}: {m:7.0f}{'  <- awake' if m > 900 else ''}")
    print(f"\nawake cores: {s['n_awake']}/16   median {s['awake_med']:.0f} MHz   "
          f"min {s['awake_min']:.0f}   max {s['awake_max']:.0f}")
    print(f"all-core median: {s['all_median']:.0f} MHz")


if __name__ == "__main__":
    main()
