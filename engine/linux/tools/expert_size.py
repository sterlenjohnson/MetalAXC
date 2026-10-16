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
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(t, 0)
        f.read(sz)

for _ in range(n_kv):
    k = rd_str(); t = struct.unpack('<I', f.read(4))[0]
    skip(t)

tensors = []
for _ in range(n_tensors):
    name = rd_str(); nd = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<%dQ' % nd, f.read(8*nd))
    tt = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    tensors.append((name, dims, tt, off))

data_start = f.tell()
f.seek(0, 2); file_end = f.tell()

# sizes from sorted offsets (GGUF tensor data is laid out sequentially)
ts = sorted(tensors, key=lambda x: x[3])
total = 0
per_layer_expert = collections.Counter()
per_layer_other = collections.Counter()
expert_total = 0
other_total = 0
for i, (name, dims, tt, off) in enumerate(ts):
    end = ts[i+1][3] if i+1 < len(ts) else file_end
    size = end - off
    m = re.match(r'blk\.(\d+)\.', name)
    layer = int(m.group(1)) if m else -1
    if 'exps' in name:
        per_layer_expert[layer] += size
        expert_total += size
    else:
        per_layer_other[layer] += size
        other_total += size

print(f"{p}")
print(f"  file {file_end/2**30:.2f} GiB, tensor data {sum(e+p for e,p in [(v,0) for v in [0]]) or (expert_total+other_total)/2**30:.2f} GiB")
print(f"  expert tensors total : {expert_total/2**30:8.3f} GiB")
print(f"  everything else      : {other_total/2**30:8.3f} GiB")
n_expert_layers = sum(1 for k, v in per_layer_expert.items() if v > 0)
if n_expert_layers:
    avg = expert_total / n_expert_layers
    print(f"  expert layers with tensors: {n_expert_layers}")
    print(f"  per expert layer    : {avg/2**20:8.1f} MiB  ({avg/2**30:.3f} GiB)")
    print(f"  per non-expert layer: {other_total/n_expert_layers/2**20:8.1f} MiB")
    print()
    print("  how many expert layers fit in a given free-VRAM budget:")
    for free_mib in (6000, 6700, 7100):
        # a layer costs its experts + its share of everything else
        per = avg + other_total/n_expert_layers
        fit = int(free_mib*2**20 // per)
        print(f"    {free_mib} MiB free -> {fit} of {n_expert_layers} layers resident "
              f"-> --n-cpu-moe {n_expert_layers - fit}")
