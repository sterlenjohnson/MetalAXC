#!/usr/bin/env python3
"""Turn a GGML_VK_PERF_LOGGER log into a per-token per-op CSV.

The Vulkan perf logger prints one "Vulkan Timings:" block per graph submit, and clears its
accumulators each time. With `GGML_VK_PERF_LOGGER_FREQUENCY=1` that is one block per decode
step for a fully GPU-resident model; for a model with CPU-offloaded experts the scheduler
splits the step at every offloaded MoE layer, so a step is ~20 blocks and only one of them
(the one holding the lm_head op) marks the step boundary. This script therefore sums every
block in the log and divides by the number of steps, which is correct for both shapes.

Usage:
  profile_ops.py LOG [LOG ...] [--tokens N] [--top N]

  --tokens N  decode steps covered by the log (default: number of blocks containing an op
              with m >= 32768, i.e. the lm_head). Use 1 to reproduce a single logged block.

Output columns:
  label,op,type,m,n,k,batch,count,us_each,total_us_per_token,gflops,bytes_per_token,GBps

Note the logger drains the queue after every op to read timestamps, so the absolute times
(and thus GBps) are pessimistic and the throughput of a logged run is not comparable to an
unlogged one. Shares, and the ranking of ops by time, are what it is for.
"""
import re
import sys
import collections

# ggml_type -> (block_elems, block_bytes)
TYPES = {
    "f32": (1, 4), "f16": (1, 2), "bf16": (1, 2), "q4_0": (32, 18), "q4_1": (32, 20),
    "q5_0": (32, 22), "q5_1": (32, 24), "q8_0": (32, 34), "q8_1": (32, 40),
    "q2_k": (256, 84), "q3_k": (256, 110), "q4_k": (256, 144), "q5_k": (256, 176),
    "q6_k": (256, 210), "q8_k": (256, 292), "iq2_xxs": (256, 66), "iq2_xs": (256, 74),
    "iq3_xxs": (256, 98), "iq1_s": (256, 50), "iq4_nl": (32, 18), "iq3_s": (256, 110),
    "iq2_s": (256, 82), "iq4_xs": (256, 136), "iq1_m": (256, 56), "mxfp4": (32, 17),
    "tq1_0": (256, 54), "tq2_0": (256, 66), "q1_0": (128, 18), "q2_0": (64, 18),
}

OPLINE = re.compile(
    r"^(?P<label>[^:]+):\s+(?P<count>\d+)\s+x\s+(?P<us_each>[0-9.]+)\s+us\s+=\s+"
    r"(?P<total>[0-9.]+)\s+us(?:\s+\((?P<gflops>[0-9.]+)\s+GFLOPS/s\))?\s*$")
MATVEC = re.compile(r"\b(MUL_MAT_ID_VEC|MUL_MAT_VEC|MUL_MAT_ID|MUL_MAT)\s+(\S+?)\s+m=(\d+)\s+n=(\d+)\s+k=(\d+)")


def parse_log(path):
    """Return (list of block dicts, blocks-with-lm_head count)."""
    blocks = []
    cur = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "Vulkan Timings:":
                cur = []
                blocks.append(cur)
                continue
            if line.startswith("----------------") or line.startswith("Total time:"):
                cur = None
                continue
            if cur is None:
                continue
            m = OPLINE.match(line)
            if m:
                cur.append(m.groupdict())
    tokens = sum(1 for b in blocks if any(
        (mv := MATVEC.search(o["label"])) and int(mv.group(3)) >= 32768 for o in b))
    return blocks, tokens


def main(argv):
    paths, tokens, top = [], None, 0
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--tokens":
            i += 1
            tokens = int(argv[i])
        elif a == "--top":
            i += 1
            top = int(argv[i])
        else:
            paths.append(a)
        i += 1

    for path in paths:
        blocks, ntokens = parse_log(path)
        n = tokens if tokens else (ntokens or 1)
        agg = collections.OrderedDict()
        for b in blocks:
            for o in b:
                key = o["label"]
                a = agg.setdefault(key, {"count": 0, "total": 0.0, "gflops": 0.0})
                a["count"] += int(o["count"])
                a["total"] += float(o["total"])
                if o["gflops"]:
                    a["gflops"] += float(o["gflops"]) * float(o["total"])

        print(f"# {path}")
        print(f"# blocks={len(blocks)} steps={n} (blocks with an lm_head-sized op={ntokens})")
        print("label,op,type,m,n,k,batch,count,us_each,total_us_per_token,gflops,bytes_per_token,GBps")
        rows = []
        for label, a in agg.items():
            count = a["count"] / n
            us_each = a["total"] / a["count"]
            us_tok = a["total"] / n
            gfl = a["gflops"] / a["total"] if a["total"] else 0.0
            op = typ = ""
            m = nn = k = batch = 0
            nbytes = 0.0
            mv = MATVEC.search(label)
            if mv:
                op, typ = mv.group(1), mv.group(2)
                m, nn, k = int(mv.group(3)), int(mv.group(4)), int(mv.group(5))
                bb = re.search(r"\bbatch=(\d+)", label)
                batch = int(bb.group(1)) if bb else 1
                be, by = TYPES.get(typ.lower(), (1, 4))
                w = m * k                              # rows x contraction, per weight read
                if op.startswith("MUL_MAT_ID"):
                    w *= nn                            # each column is its own expert slice
                if batch > 1:
                    w *= batch
                nbytes = w / be * by
            nbytes *= count                           # per occurrence -> per token
            gbps = nbytes / us_tok / 1000.0 if us_tok else 0.0
            rows.append((us_tok, f"{label},{op},{typ},{m},{nn},{k},{batch},{count:.2f},"
                                 f"{us_each:.3f},{us_tok:.2f},{gfl:.1f},{nbytes/1e6:.3f},{gbps:.1f}"))
        rows.sort(reverse=True)
        for _, r in rows:
            print(r)
        if top:
            pass
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
