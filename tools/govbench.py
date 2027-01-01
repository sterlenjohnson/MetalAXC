#!/usr/bin/env python3
"""Run a benchmark alongside PowerGovernor and say whether it ran unclamped.

PowerGovernor turns on low power mode when the hottest sensor passes its
threshold and releases it 8 C below. This never changes its settings: it waits
for the release, runs the command, and samples the governor while it runs.
Low power mode is read from pmset, since pgctl's "throttled" stays false.

    tools/govbench.py [--wait SECONDS] -- command args...

The command's own output and exit code pass through; the verdict is on stderr.
"""
import json
import subprocess
import sys
import threading
import time


def low_power() -> bool:
    out = subprocess.check_output(["pmset", "-g"], text=True, timeout=5)
    return any(l.split()[-1] == "1" for l in out.splitlines() if "lowpowermode" in l)


def sample() -> dict:
    t = json.loads(subprocess.check_output(["pgctl", "telemetry"], timeout=8))
    gpu = next(g for g in t["gpus"] if not g["integrated"])
    return {"c": t["hottestCelsius"], "w": gpu["watts"], "busy": gpu["activityPercent"] > 50,
            "lpm": low_power(), "at": time.time()}


def main() -> int:
    args = sys.argv[1:]
    wait = 90.0
    if args[:1] == ["--wait"] and len(args) > 1:
        wait, args = float(args[1]), args[2:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    limit = time.time() + wait
    while low_power():
        if time.time() > limit:
            print("govbench: low power mode still on, not starting", file=sys.stderr)
            return 75
        time.sleep(2)

    seen, errors, done = [], [], threading.Event()

    def watch() -> None:
        while not done.is_set():
            try:
                seen.append(sample())
            except Exception as e:  # reported below: a blind run is not a clean run
                errors.append(repr(e))
            done.wait(1.0)

    th = threading.Thread(target=watch)
    th.start()
    try:
        rc = subprocess.call(args)
    finally:
        done.set()
        th.join()
    busy = [s for s in seen if s["busy"]]
    clamped = [s for s in busy if s["lpm"]]
    if rc != 0 and len(busy) < 2:
        verdict = "UNKNOWN (exit %d, %d busy GPU samples)" % (rc, len(busy))
    elif len(busy) < 2:
        verdict = "UNKNOWN (%d busy GPU samples)" % len(busy)
    elif clamped:
        verdict = "CLAMPED %.0f s after the first busy sample" % (clamped[0]["at"] - busy[0]["at"])
    else:
        verdict = "clean"
    print("govbench: %s | busy samples %d, in low power mode %d, failed %d | peak %s C, %s W" % (
        verdict, len(busy), len(clamped), len(errors),
        max((s["c"] for s in seen), default="?"), max((s["w"] for s in seen), default="?")),
        file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
