import struct, sys, collections, re

p = sys.argv[1]
f = open(p, 'rb')
magic, ver, n_tensors, n_kv = struct.unpack('<IIQQ', f.read(24))

def rd_str():
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def skip(t):
    if t == 8: rd_str()
    elif t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n): skip(et)
    else:
        f.read({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(t, 0))

kvs = {}
for _ in range(n_kv):
    k = rd_str(); t = struct.unpack('<I', f.read(4))[0]
    if t == 8: kvs[k] = rd_str()
    elif t == 4: kvs[k] = struct.unpack('<I', f.read(4))[0]
    else: skip(t)

tensors = []
for _ in range(n_tensors):
    name = rd_str(); nd = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<%dQ' % nd, f.read(8*nd))
    tt = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    tensors.append((name, dims, tt, off))

print(f"{p}")
for k in sorted(kvs):
    if '.block_count' in k or 'architecture' in k or '.name' in k:
        print(f"  {k} = {kvs[k]}")
hist = collections.Counter(tt for _, _, tt, _ in tensors)
print("  type histogram (ggml type id -> count):")
for t, c in sorted(hist.items()):
    print(f"    type {t}: {c} tensors")

# implied bytes-per-block: for each tensor, size/ (n_elem/QK)
ts = sorted(tensors, key=lambda x: x[3])
f.seek(0, 2); file_end = f.tell()
print("  implied bytes per 64-element block, per type:")
bytype = collections.defaultdict(list)
for i, (name, dims, tt, off) in enumerate(ts):
    end = ts[i+1][3] if i+1 < len(ts) else file_end
    size = end - off
    ne = 1
    for d in dims: ne *= d
    bytype[tt].append((size, ne))
for t, lst in sorted(bytype.items()):
    ratios = [s / (ne/64.0) for s, ne in lst if ne % 64 == 0]
    if ratios:
        r0 = ratios[0]
        # all should agree
        agree = all(abs(r - r0) < 0.01 for r in ratios)
        print(f"    type {t}: {r0:.4f} bytes/64-block  ({len(lst)} tensors, consistent={agree})")
        if not agree:
            print(f"      spread: min {min(ratios):.3f} max {max(ratios):.3f}")
