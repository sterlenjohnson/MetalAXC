#!/usr/bin/env python3
"""Copy a GGUF shard verbatim except target tensors (blk lo..hi *_exps), converted IQ2_XS/IQ2_S -> Q2_K
via the iq2_to_q2k helper. Header bytes are copied with only tensor type/offset fields patched.
usage: mixed_gguf.py <in.gguf> <out.gguf> <helper> <lo> <hi> <libggml-base.so>
"""
import ctypes, struct, subprocess, sys, os

GGML_Q2_K = 10
T_IQ2_XS, T_IQ2_S = 17, 22

lib = ctypes.CDLL(sys.argv[6])
lib.ggml_type_size.restype = ctypes.c_int
lib.ggml_blck_size.restype = ctypes.c_int
TS = {i: (lib.ggml_blck_size(i), lib.ggml_type_size(i)) for i in range(60)}

# --- imatrix weights (expert-major float32 [256][k] = in_sum2 / counts), as llama-quantize derives them
sys.path.insert(0, '/home/sterl/llama.cpp-q4r/gguf-py')
import gguf as _gguf
import numpy as _np
_im = _gguf.GGUFReader(sys.argv[7])
_IM = {}
for _t in _im.tensors:
    _IM[_t.name] = _t
def weights_for(name, k):
    s2 = _np.asarray(_IM[name + '.in_sum2'].data, dtype=_np.float32).reshape(256, k)
    cn = _np.asarray(_IM[name + '.counts'].data, dtype=_np.float32).reshape(256)
    w = s2 / _np.where(cn > 0, cn, 1.0)[:, None]
    p = '/tmp/opencode/w.bin'
    w.astype(_np.float32).tofile(p)
    return p

def tbytes(dims, tt):
    bs, ts = TS[tt]
    n = 1
    for d in dims: n *= d
    return n // bs * ts

def parse(buf):
    assert buf[:4] == b'GGUF'
    ver, nt, nk = struct.unpack_from('<IQQ', buf, 4)
    off = 24
    def rd_name(o, wide):
        if wide:  # metadata strings: u64 length
            (n,) = struct.unpack_from('<Q', buf, o); return buf[o+8:o+8+n].decode(), o+8+n
        (n,) = struct.unpack_from('<I', buf, o); return buf[o+4:o+4+n].decode(), o+4+n  # tensor names: u32
    def skip_val(o, t):
        fixed = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        if t in fixed: return o + fixed[t]
        if t == 8:
            (n,) = struct.unpack_from('<Q', buf, o); return o + 8 + n
        if t == 9:
            et, n = struct.unpack_from('<IQ', buf, o); o += 12
            for _ in range(n): o = skip_val(o, et)
            return o
        raise ValueError(f'kv type {t}')
    align = 32
    for _ in range(nk):
        key, off = rd_name(off, True)
        (t,) = struct.unpack_from('<I', buf, off); off += 4
        if key == 'general.alignment':
            (align,) = struct.unpack_from('<I', buf, off)
        off = skip_val(off, t)
    tensors = []
    for _ in range(nt):
        name, off = rd_name(off, True)
        (nd,) = struct.unpack_from('<I', buf, off); off += 4
        dims = struct.unpack_from('<' + 'Q'*nd, buf, off); off += 8*nd
        type_off = off; (tt,) = struct.unpack_from('<i', buf, off); off += 4
        off_off = off; (to,) = struct.unpack_from('<Q', buf, off); off += 8
        tensors.append(dict(name=name, dims=dims, type=tt, offset=to, type_off=type_off, off_off=off_off))
    return align, tensors, (off + align - 1)//align*align

def main():
    inp, outp, helper = sys.argv[1], sys.argv[2], sys.argv[3]
    lo, hi = int(sys.argv[4]), int(sys.argv[5])
    with open(inp, 'rb') as f:
        pre = f.read(1 << 24)
    align, tensors, data_start = parse(pre)
    def au(x): return (x + align - 1)//align*align
    def is_target(t):
        if '_exps.weight' not in t['name'] or t['type'] not in (T_IQ2_XS, T_IQ2_S): return False
        try: blk = int(t['name'].split('.')[1])
        except Exception: return False
        return lo <= blk <= hi
    # plan new offsets
    plan = []; rel = 0
    for t in tensors:
        conv = is_target(t)
        src_b = tbytes(t['dims'], t['type'])
        dst_b = tbytes(t['dims'], GGML_Q2_K) if conv else src_b
        plan.append(dict(t=t, conv=conv, src_b=src_b, dst_b=dst_b, new_rel=rel,
                         mode=('iq2_xs' if t['type'] == T_IQ2_XS else 'iq2_s') if conv else None,
                         k=t['dims'][0] if conv else None))
        rel = au(rel + dst_b)
    total = data_start + plan[-1]['new_rel'] + plan[-1]['dst_b'] if plan else data_start
    hdr = bytearray(open(inp, 'rb').read(data_start))
    assert len(hdr) == data_start
    for p in plan:
        if p['conv']:
            struct.pack_into('<i', hdr, p['t']['type_off'], GGML_Q2_K)
        struct.pack_into('<Q', hdr, p['t']['off_off'], p['new_rel'])
    # phase 1: convert target tensors in parallel to temp files (weighted helper is ~40 s/tensor)
    from concurrent.futures import ThreadPoolExecutor
    def conv_one(idx_p):
        idx, p = idx_p
        t = p['t']
        wpath = f'/home/sterl/models/qwen4q2k3/tmp_w_{idx}.bin'
        s2 = _np.asarray(_IM[t['name'] + '.in_sum2'].data, dtype=_np.float32).reshape(256, p['k'])
        cn = _np.asarray(_IM[t['name'] + '.counts'].data, dtype=_np.float32).reshape(256)
        (s2 / _np.where(cn > 0, cn, 1.0)[:, None]).astype(_np.float32).tofile(wpath)
        rpe = (p['src_b'] // (p['k'] // 256 * (74 if p['mode'] == 'iq2_xs' else 82))) // 256
        tmp = f'/home/sterl/models/qwen4q2k3/conv_{idx}.bin'
        r = subprocess.run([helper, p['mode'], str(p['k']), str(rpe), wpath, inp, str(data_start + t['offset']), tmp], capture_output=True)
        assert r.returncode == 0 and os.path.getsize(tmp) == p['dst_b'], (t['name'], r.returncode, r.stderr[:200])
        print(f"convW {t['name']} done", flush=True)
        return tmp
    convs = [(i, p) for i, p in enumerate(plan) if p['conv']]
    with ThreadPoolExecutor(max_workers=8) as ex:
        tmps = dict(zip([i for i, _ in convs], ex.map(conv_one, convs)))
    nconv = 0
    with open(inp, 'rb') as fin, open(outp, 'wb') as fout:
        fout.write(hdr)
        for i, p in enumerate(plan):
            t = p['t']
            assert fout.tell() == data_start + p['new_rel'], (t['name'], fout.tell(), data_start + p['new_rel'])
            if p['conv']:
                with open(tmps[i], 'rb') as tf:
                    while True:
                        c = tf.read(1 << 22)
                        if not c: break
                        fout.write(c)
                nconv += 1
            else:
                fin.seek(data_start + t['offset'])
                rem = p['src_b']
                while rem:
                    c = fin.read(min(rem, 1 << 22)); fout.write(c); rem -= len(c)
            pad = au(p['new_rel'] + p['dst_b']) - (p['new_rel'] + p['dst_b'])
            fout.write(b'\0' * pad)
    print(f'done: {nconv} tensors converted, size {os.path.getsize(outp)} (src {os.path.getsize(inp)})')

if __name__ == '__main__':
    main()
