#!/usr/bin/env python3
"""Component attribution from one deep probe.

Reads logs/<tag>.log (whatever loggers were enabled) + logs/<tag>.smp and prints, in order:

  [sampler]     card-level phase split: GPU busy%, memory-controller busy%, CPU parallelism, hottest-thread
                share, wakeups/s, active DPM states, BAR-window (vis VRAM) peak, RSS peak.
  [scheduler]   GGML_SCHED_DEBUG=2 graph dump: how the graph is cut into backend splits, how many bytes of
                activations each backend owns, which tensors cross a split boundary (the per-token PCIe
                handoff map), and the top ops by bytes per backend.
  [barriers]    GGML_VK_SYNC_LOGGER=1: per graph, how many dispatches sit between pipeline barriers, i.e.
                how coarse the GPU waves are (wave-size histogram) - the serialization structure.
  [placement]   GGML_VK_MEMORY_LOGGER=1: every allocation, device (VRAM/VIS_VRAM) vs host (GTT), sorted by
                size - the ground truth for "what landed where" (the fallback detector).
  [gpu ops]     GGML_VK_PERF_LOGGER: per-op GPU time aggregated by op class, with GFLOPS where reported.

Usage: analyze.py TAG [TAG ...] [--top N]
"""
import os, re, sys
from collections import defaultdict

S = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(S, "logs")
HZ = 100
UNITS = {"B": 1 / 1048576, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}


def load(tag):
    for name in (f"{tag}.log", f"{tag}.deep", f"{tag}.deep.log"):
        p = os.path.join(LOG, name)
        if os.path.exists(p):
            return open(p, errors="replace").read(), name
    return None, None


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def norm(txt):
    """Normalize the log for parsing.

    GGML_LOG_DEBUG output goes through common/log.cpp's callback, which prepends a color code and a
    level letter ("D ") to *every* message -- and the scheduler dump is built from several messages
    ("## SPLIT #N: ..." then ": [inputs]" then the node line then "\n"), so the pieces arrive split
    across callbacks.  Strip the escapes/levels and re-join the split header with its input list.
    """
    txt = ANSI.sub("", txt)
    lines = [re.sub(r"^[IWED] ", "", ln) for ln in txt.splitlines()]
    out = []
    for ln in lines:
        if out and re.match(r"^## SPLIT", out[-1]) and ln.startswith(": "):
            out[-1] += " " + ln[2:]
        else:
            out.append(ln)
    return "\n".join(out)


# ---------------------------------------------------------------- sampler
def sampler(tag, top):
    p = os.path.join(LOG, tag + ".smp")
    rows = []
    try:
        for ln in open(p, errors="replace"):
            f = ln.split()
            if len(f) >= 20:
                rows.append([float(x) for x in f[:20]])
    except OSError:
        pass
    if not rows:
        print("  (no v3 sampler file)\n")
        return
    # phase split from the log
    txt, _ = load(tag)
    load_s = pp_s = 0.0
    if txt:
        m = re.search(r"load time =\s*([0-9.]+) ms", txt)
        if m: load_s = float(m.group(1)) / 1000
        m = re.search(r"prompt eval time =\s*([0-9.]+) ms", txt)
        if m: pp_s = float(m.group(1)) / 1000
    k = min(len(rows), max(2, int(load_s + pp_s) + 1))
    print(f"  {len(rows)} samples, prefill window ends at {load_s+pp_s:.1f}s (load {load_s:.1f} + pp {pp_s:.1f})")
    hdr = (f"  {'window':<14}{'n':>4}{'gpuBusy%':>10}{'memBusy%':>10}{'cpu_par':>9}"
           f"{'hot%':>7}{'wake/s':>8}{'W':>7}{'sclk':>7}{'mclk':>7}{'visMiB':>8}{'rssMiB':>8}")
    print(hdr)

    def blk(name, win):
        if len(win) < 2:
            return
        n = len(win)
        mean = lambda i: sum(r[i] for r in win) / n
        par = (win[-1][13] - win[0][13]) / ((n - 1) * HZ)
        tt = win[-1][13] - win[0][13]
        share = max(0.0, (win[-1][14] - win[0][14]) / tt) if tt > 0 else 0
        wake = (win[-1][16] - win[0][16]) / (n - 1)
        import collections
        sd = collections.Counter(int(r[10]) for r in win).most_common(1)[0][0]
        md = collections.Counter(int(r[11]) for r in win).most_common(1)[0][0]
        print(f"  {name:<14}{n:>4}{mean(5):>10.1f}{mean(6):>10.1f}{par:>9.2f}"
              f"{share*100:>7.0f}{wake:>8.0f}{mean(7):>7.1f}{sd:>7.0f}{md:>7.0f}"
              f"{max(r[2] for r in win):>8.0f}{max(r[17] for r in win):>8.0f}")
    blk("load+prefill", rows[1:k])
    blk("decode", rows[k:])
    blk("all", rows[1:])
    print("  (hot% = share of CPU ticks in the single busiest thread; wake/s = context switches/s; "
          "sclk/mclk = modal active DPM state)\n")


# ---------------------------------------------------------------- load trace
def load_trace(tag, top):
    """5 Hz VRAM/GTT trace over the load window: catches the transient overshoot that 1 Hz misses."""
    p = os.path.join(LOG, tag + ".load")
    rows = []
    try:
        for ln in open(p, errors="replace"):
            f = ln.split()
            if len(f) >= 5:
                rows.append([float(x) for x in f[:5]])
    except OSError:
        pass
    if not rows:
        print("  (no 5 Hz load trace)\n")
        return
    durs = [rows[-1][0]]
    pv = max(rows, key=lambda r: r[1]); pg = max(rows, key=lambda r: r[2]); ps = max(rows, key=lambda r: r[3])
    pr = max(rows, key=lambda r: r[4])
    print(f"  {len(rows)} samples over {durs[0]:.1f}s at 5 Hz")
    print(f"    peak VRAM {pv[1]:>6.0f} MiB at t={pv[0]:>6.1f}s   "
          f"peak GTT {pg[2]:>6.0f} MiB at t={pg[0]:>6.1f}s   "
          f"peak vis {ps[3]:>5.0f} MiB   peak RSS {pr[4]:>7.0f} MiB")
    print(f"    first sample: VRAM {rows[0][1]:.0f} GTT {rows[0][2]:.0f} RSS {rows[0][4]:.0f}")
    # the interesting window: where GTT climbs (allocation phase)
    climb = [r for r in rows if r[2] > rows[0][2] + 100]
    if climb:
        print(f"    GTT above start+100MiB from t={climb[0][0]:.1f}s to t={climb[-1][0]:.1f}s")
    print()


SPLIT_RE = re.compile(r"## SPLIT #(\d+): (\S+) # (\d+) inputs(.*)")
NODE_RE = re.compile(r"^node #\s*(\d+) \(\s*([^)]+?)\s*\):\s*(\S+)\s+\(\s*([0-9.]+) (\w+)\)\s*"
                     r"\[\s*(\S+)\s+([^\]]*)\]")
IN_RE = re.compile(r"\[(\S+) \(\s*([0-9.]+) (\w+)\)\]")


def scheduler(txt, top):
    if "## SPLIT" not in txt:
        print("  (no GGML_SCHED_DEBUG=2 dump)\n")
        return
    # split the text into graphs (each dump starts at a "## SPLIT #0")
    chunks, cur = [], None
    for ln in txt.splitlines():
        if re.match(r"## SPLIT #0:", ln):
            if cur: chunks.append(cur)
            cur = []
        if cur is not None:
            cur.append(ln)
    if cur: chunks.append(cur)
    import collections
    shape = None
    for ci, chunk in enumerate(chunks):
        ftype = ""
        for ln in chunk:
            if "n_tokens = " in ln or "llama_graph" in ln:
                ftype = ln.strip()[:80]
                break
        # graph signature = (n_nodes, sequence of backend transitions)
        be_bytes, be_nodes = collections.Counter(), collections.Counter()
        op_bytes = collections.Counter(); op_nodes = collections.Counter()
        splits, hand = [], []
        for ln in chunk:
            m = SPLIT_RE.search(ln)
            if m:
                backend, n_inp, rest = m.group(2), int(m.group(3)), m.group(4)
                ins = IN_RE.findall(rest)
                tot = sum(float(s) * UNITS.get(u, 1) for _, s, u in ins)
                splits.append((backend, n_inp, tot, sorted(
                    ((float(s) * UNITS.get(u, 1), nm) for nm, s, u in ins), reverse=True)))
                continue
            m = NODE_RE.search(ln)
            if m:
                op, size, unit, backend = m.group(2).strip(), float(m.group(4)), m.group(5), m.group(6)
                mib = size * UNITS.get(unit, 1)
                be_bytes[backend] += mib; be_nodes[backend] += 1
                op_bytes[op] += mib; op_nodes[op] += 1
        sig = (be_nodes.get("Vulkan", 0), be_nodes.get("CPU", 0), len(splits), ftype)
        if len(chunks) > 1 and sig == shape:
            continue          # only report one dump per distinct graph shape
        shape = sig
        print(f"  --- graph dump #{ci}: {be_nodes.get('Vulkan',0)} Vulkan nodes, "
              f"{be_nodes.get('CPU',0)} CPU nodes, {len(splits)} splits")
        nb = sum(splits[i][2] for i in range(len(splits)))
        print(f"      split boundary traffic: {nb:.2f} MiB of inputs per graph execution")
        for i, (backend, n_inp, tot, ins) in enumerate(splits):
            big = ", ".join(f"{nm} {sz:.2f}MiB" for sz, nm in ins[:3])
            print(f"        split {i}: {backend:<7} {n_inp:>2} inputs, {tot:>8.2f} MiB   {big}")
        print(f"      activation bytes by backend: " +
              ", ".join(f"{b} {be_bytes[b]:.1f} MiB/{be_nodes[b]} nodes"
                        for b in sorted(be_bytes, key=be_bytes.get, reverse=True)))
        print(f"      top ops by bytes: " +
              ", ".join(f"{o} {op_bytes[o]:.1f}M/{op_nodes[o]}n"
                        for o in sorted(op_bytes, key=op_bytes.get, reverse=True)[:8]))
    print()


# ---------------------------------------------------------------- barriers
def barriers(txt):
    if not re.search(r"^\s*\d+ \w+", txt, re.M):
        print("  (no GGML_VK_SYNC_LOGGER trace)\n")
        return
    node_re = re.compile(r"^\s*(\d+) (\S+) ")
    nodes = syncs = 0
    waves, cur = [], 0
    for ln in txt.splitlines():
        if ln.strip() == "sync":
            syncs += 1
            if cur: waves.append(cur); cur = 0
        elif node_re.match(ln):
            nodes += 1; cur += 1
    if cur: waves.append(cur)
    if not nodes:
        print("  (sync trace present but no nodes parsed)\n")
        return
    waves.sort()
    import statistics
    print(f"  {nodes} dispatches, {syncs} barrier insertions "
          f"({nodes/max(syncs,1):.2f} dispatches per barrier)")
    if waves:
        print(f"  wave sizes between barriers: min {waves[0]}, median {statistics.median(waves):.0f}, "
              f"max {waves[-1]}, {len(waves)} waves")
    print()


# ---------------------------------------------------------------- placement
MEM_RE = re.compile(r"ggml_vulkan memory: (\S+): \+([0-9.]+) (\w+) (device|host) at (0x[0-9a-f]+)"
                    r"\. Total device: ([0-9.]+) (\w+), total host: ([0-9.]+) (\w+)")


def placement(txt, top):
    ev = MEM_RE.findall(txt)
    if not ev:
        print("  (no GGML_VK_MEMORY_LOGGER trace)\n")
        return
    import collections
    tot = collections.Counter(); cnt = collections.Counter()
    hist = collections.Counter(); big = []
    for _, sz, unit, kind, _, _, _, _, _ in ev:
        mib = float(sz) * UNITS.get(unit, 1)
        tot[kind] += mib; cnt[kind] += 1
        bucket = ("<1" if mib < 1 else "1-8" if mib < 8 else "8-64" if mib < 64
                  else "64-256" if mib < 256 else "256-1024" if mib < 1024 else ">=1G")
        hist[(kind, bucket)] += 1
        if mib >= 64:
            big.append((mib, kind))
    print(f"  {len(ev)} allocation events")
    for kind in ("device", "host"):
        if cnt[kind]:
            print(f"    {kind:<7} {cnt[kind]:>5} allocations, {tot[kind]:>9.1f} MiB total "
                  f"(cumulative total at last event: {ev[-1][5] if kind=='device' else ev[-1][7]} "
                  f"{ev[-1][6] if kind=='device' else ev[-1][8]})")
    print(f"    size histogram: " + ", ".join(
        f"{k[0]} {k[1]}:{v}" for k, v in sorted(hist.items())))
    big.sort(reverse=True)
    print(f"    largest: " + ", ".join(f"{s:.1f}M({k})" for s, k in big[:top]))
    print("    NOTE: 'device' here == eDeviceLocal, which includes the 1 GiB host-visible BAR window; "
          "cross-check the vis-VRAM column in [sampler] to tell them apart.\n")


# ---------------------------------------------------------------- GPU op timings
PERF_RE = re.compile(r"^(?P<name>.+?): (?P<n>\d+) x (?P<avg>[0-9.]+) us = (?P<tot>[0-9.]+) us"
                     r"(?: \((?P<flops>[0-9.]+) GFLOPS/s\))?")


def gpu_ops(txt, top):
    if "Vulkan Timings:" not in txt:
        print("  (no GGML_VK_PERF_LOGGER table)\n")
        return
    tabs = txt.split("Vulkan Timings:")[1:]
    by = defaultdict(lambda: [0, 0.0, 0.0, 0])  # class -> [calls, total_ms, rate_sum, rate_n]
    for tab in tabs:
        for ln in tab.splitlines():
            m = PERF_RE.match(ln.strip())
            if not m:
                continue
            cls = m.group("name").split()[0]
            by[cls][0] += int(m.group("n"))
            by[cls][1] += float(m.group("tot")) / 1000.0
            if m.group("flops"):
                by[cls][2] += float(m.group("flops")); by[cls][3] += 1
    total = sum(v[1] for v in by.values()) or 1.0
    print(f"  {len(tabs)} perf table(s), {total:.1f} ms of GPU op time over the run")
    for cls, (n, ms, fl, fn) in sorted(by.items(), key=lambda kv: -kv[1][1])[:top]:
        g = f" {fl/fn:7.0f} GFLOPS/s" if fn else ""
        print(f"    {cls:<22}{ms:>9.1f} ms  {100*ms/total:>5.1f}%  {n:>7} calls{g}")
    print()


def report(tag, top):
    txt, name = load(tag)
    print(f"\n=== {tag}   (source: {name or 'n/a'})")
    if txt is None:
        print("  no log")
        return
    txt = norm(txt)
    print("\n[sampler]")
    sampler(tag, top)
    print("[load trace]")
    load_trace(tag, top)
    print("[scheduler]")
    scheduler(txt, top)
    print("[barriers]")
    barriers(txt)
    print("[placement]")
    placement(txt, top)
    print("[gpu ops]")
    gpu_ops(txt, top)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    top = 8
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])
    if not args:
        import glob
        args = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(LOG, "*.smp")))
        print(f"# no tag given; using {args}")
    for t in args:
        report(t, top)


if __name__ == "__main__":
    main()
