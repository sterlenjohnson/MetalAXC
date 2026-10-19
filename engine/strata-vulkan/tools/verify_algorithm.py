#!/usr/bin/env python3
"""Re-implement native_q4_k_mmvq_kernel in Python, straight from the CUDA source, and check it
against the fixture's dequantized f32 reference.  Isolates "is my transcription wrong" from
"is the GLSL wrong".

usage: verify_algorithm.py <fixture-dir>
"""
import struct
import sys

QK = 256
Q8K = 32
QI = 32
VDR = 2
WARP = 32
WARPS = 4
BLOCKS_PER_ITER = VDR * WARPS * WARP // QI   # 8


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def i32(v):
    return v - (1 << 32) if v & 0x80000000 else v


def dp4a(a, b, acc):
    """signed 4x8 packed dot, byte-wise."""
    s = 0
    for k in range(4):
        av = (a >> (8 * k)) & 0xFF
        bv = (b >> (8 * k)) & 0xFF
        if av >= 128:
            av -= 256
        if bv >= 128:
            bv -= 256
        s += av * bv
    return acc + s


def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def quantize_q8_1(x, k):
    """engine native_quantize_q8_1_kernel for element k (32-element block)."""
    blk = x[k // 32 * 32:(k // 32 + 1) * 32]
    amax = max(abs(v) for v in blk)
    total = 0.0
    for v in blk:                      # warp_sum order (tree) differs; fp32 sum is close enough
        total += v
    d = amax / 127.0
    if amax == 0.0:
        return 0, d, total
    q = max(-127, min(127, round(x[k] / d)))
    return q, d, total


def q4_q8_dot(w, base_words, ds, qs, n_q81_per_row, block, kby, iqs):
    """transcription of q4_q8_dot + q4_q8_dot_impl."""
    bq8_offset = 2 * ((iqs // 2) // 4)
    ql = 4 * bq8_offset + ((iqs // 2) % 4)      # word index within qs
    v = [u32(w, base_words * 4 + 16 + 4 * ql), u32(w, base_words * 4 + 16 + 4 * ql + 16)]

    j = bq8_offset // 2
    jm = j & 1

    def scales16(idx):
        word = u32(w, base_words * 4 + 4 + 4 * (idx // 2))
        return (word & 0xFFFF) if idx % 2 == 0 else (word >> 16)

    s0 = scales16(jm)
    s2 = scales16(jm + 2)
    s4 = scales16(jm + 4)
    hi = 0xFFFFFFFF if j >= 2 else 0
    aux0 = ((s0 & 0x3f3f) & ~hi) | ((((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi) & 0xFFFF)
    aux1 = ((s2 & 0x3f3f) & ~hi) | (((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi) & 0xFFFF)
    sc = [aux0 & 0xFF, (aux0 >> 8) & 0xFF]
    m = [aux1 & 0xFF, (aux1 >> 8) & 0xFF]

    u = [0, 0, 0, 0]
    d8 = [0.0, 0.0]
    for i in range(2):
        ab = kby + bq8_offset + i
        d8[i] = ds[ab]
        woff = (iqs // 2) % 4
        b0 = ab * Q8K + 4 * woff
        u[2 * i] = i32(u32(qs, b0))
        u[2 * i + 1] = i32(u32(qs, b0 + 16))

    sumf_d = 0.0
    sumf_m = 0.0
    for i in range(2):
        v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f
        v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f
        dot1 = dp4a(v1i, u[2 * i + 1], dp4a(v0i, u[2 * i], 0))
        dot2 = dp4a(0x01010101, u[2 * i + 1], dp4a(0x01010101, u[2 * i], 0))
        sumf_d += d8[i] * (dot1 * sc[i])
        sumf_m += d8[i] * (dot2 * m[i])
    dmw = u32(w, base_words * 4)
    return f16(dmw & 0xFFFF) * sumf_d - f16(dmw >> 16) * sumf_m


def main():
    d = sys.argv[1]
    bin_ = open(d + "/Q4_K.bin", "rb").read()
    typ, rows, cols = struct.unpack_from("<iii", bin_, 0)
    weights = bin_[12:]
    ref = struct.unpack("<%df" % (rows * cols), open(d + "/Q4_K.f32", "rb").read())
    x = struct.unpack("<%df" % cols, open(d + "/Q4_K.x", "rb").read())
    print("fixture Q4_K %d x %d" % (rows, cols))

    blocks_per_row = cols // QK
    q81_blocks = cols // Q8K

    # Q8_1 activations, engine semantics
    qs = bytearray(q81_blocks * Q8K)
    ds = [0.0] * q81_blocks
    for k in range(cols):
        q, dd, total = quantize_q8_1(x, k)
        qs[k] = q & 0xFF
        if k % Q8K == 0:
            ds[k // Q8K] = dd

    def kernel_impl(row0):
        tmp = [0.0] * WARPS
        for ty in range(WARPS):
            tid = WARP * ty + 0
            # every lane of the warp
            acc = [0.0] * WARP
            for lane in range(WARP):
                tid = WARP * ty + lane
                t = 0.0
                kbx = tid // (QI // VDR)
                while kbx < blocks_per_row:
                    kby = kbx * (QK // Q8K)
                    kqs = VDR * (tid % (QI // VDR))
                    base = (row0 * blocks_per_row + kbx) * 36
                    t += q4_q8_dot(weights, base, ds, bytes(qs), q81_blocks, kbx, kby, kqs)
                    kbx += BLOCKS_PER_ITER
                acc[lane] = t
            tmp[ty] = sum(acc)
        return sum(tmp)

    for row in (0, 1, 2):
        got = kernel_impl(row)
        r = sum(x[i] * ref[row * cols + i] for i in range(cols))
        print("row %d: python-kernel %.6f   f32-reference %.6f   rel %.3e"
              % (row, got, r, abs(got - r) / abs(r)))


if __name__ == "__main__":
    main()
