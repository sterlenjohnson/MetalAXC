"""per-token decode profile from a GGML_VK_PERF_LOGGER log: blocks after the last prefill block, normalised by the output head (once per token)"""
import re, sys, collections
t = open(sys.argv[1]).read()
blocks = t.split('Vulkan Timings:')[1:]
def rows(b):
    out = []
    for l in b.splitlines():
        m = re.match(r'(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us', l)
        if m: out.append((m.group(1), int(m.group(2)), float(m.group(4))))
    return out
def is_prefill(rs): return any(re.search(r'\bn=(\d+)', n) and int(re.search(r'\bn=(\d+)', n).group(1)) >= 512 for n, _, _ in rs)
last = max([i for i, b in enumerate(blocks) if is_prefill(rows(b))] or [-1])
agg = collections.defaultdict(lambda: [0, 0.0]); ntok = 0
for b in blocks[last + 1:]:
    for name, c, us in rows(b):
        if 'm=248320' in name: ntok += c
        k = re.sub(r'\(.*', '', name)[:90]; agg[k][0] += c; agg[k][1] += us
tot = sum(v[1] for v in agg.values()) / ntok; nd = sum(v[0] for v in agg.values()) / ntok
print(f'{sys.argv[1]}: decode tokens {ntok}, per token {tot/1000:.2f} ms GPU, {nd:.0f} dispatches')
top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
for k, (c, us) in sorted(agg.items(), key=lambda x: -x[1][1])[:top]: print(f'{us/ntok:8.1f} us {c/ntok:6.1f}x {us/c:7.1f} us/each  {k}')
