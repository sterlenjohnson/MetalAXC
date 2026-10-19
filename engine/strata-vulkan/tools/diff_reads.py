#!/usr/bin/env python3
"""Diff the operands mmvq_q4_k.comp actually read against a Python re-implementation of the same
CUDA kernel, field by field.

    mmvq_parity <fixture> --debug-dump dump.bin
    diff_reads.py <fixture-dir> dump.bin

The shader writes one record per (row, lane) with the raw operands of its first K iteration:
  0 d8_0  1 v0  2 v1  3 u0  4 u1  5 u2  6 u3  7 sc0  8 sc1  9 m0  10 m1
 11 d8_1  12 dm.x  13 dm.y  14 bq8_offset  15 ql  16 scales16_0  17 scales16_1
 18 tmp (bitcast)  19 unused

Raw bits are compared (uint words and float bit patterns), so a mismatch names the exact field that
diverged instead of showing a tolerance failure.
"""
import struct
import sys

QK, Q8K, QI, VDR, WARP, WARPS = 256, 32, 32, 2, 32, 4
BLOCKS_PER_ITER = VDR * WARPS * WARP // QI
DBG_STRIDE = 20

FIELDS = ["d8_0", "v0", "v1", "u0", "u1", "u2", "u3", "sc0", "sc1", "m0", "m1",
          "d8_1", "dm.d", "dm.dmin", "bq8_offset", "ql", "scales16_0", "scales16_1", "tmp_bits"]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def quantize_q8_1(x, blk):
    seg = x[blk * 32:(blk + 1) * 32]
    amax = max(abs(v) for v in seg)
    d = amax / 127.0
    qs = []
    for v in seg:
        if amax == 0.0:
            qs.append(0)
        else:
            qs.append(max(-127, min(127, round(v / d))))
    return d, qs


def expected_reads(weights, ds, qs_bytes, blocks_per_row, row, tid):
    """The operands the CUDA kernel's first K iteration reads for this (row, lane)."""
    kbx = tid // (QI // VDR)
    if kbx >= blocks_per_row:
        return None
    kby = kbx * (QK // Q8K)
    kqs = VDR * (tid % (QI // VDR))
    base = (row * blocks_per_row + kbx) * 144

    bq8_offset = 2 * ((kqs // 2) // 4)
    ql = 4 * bq8_offset + ((kqs // 2) % 4)
    v = [u32(weights, base + 16 + 4 * ql), u32(weights, base + 16 + 4 * ql + 16)]

    j, jm = bq8_offset // 2, (bq8_offset // 2) & 1
    s0 = (u32(weights, base + 4 + 4 * (jm // 2)) >> (16 * (jm % 2))) & 0xFFFF
    s2 = (u32(weights, base + 4 + 4 * ((jm + 2) // 2)) >> (16 * ((jm + 2) % 2))) & 0xFFFF
    s4 = (u32(weights, base + 4 + 4 * ((jm + 4) // 2)) >> (16 * ((jm + 4) % 2))) & 0xFFFF
    hi = 0xFFFFFFFF if j >= 2 else 0
    aux0 = ((s0 & 0x3F3F) & ~hi) | ((((s4 & 0x0F0F) | ((s0 & 0xC0C0) >> 2)) & hi) & 0xFFFF)
    aux1 = ((s2 & 0x3F3F) & ~hi) | (((((s4 >> 4) & 0x0F0F) | ((s2 & 0xC0C0) >> 2)) & hi) & 0xFFFF)
    sc = [aux0 & 0xFF, (aux0 >> 8) & 0xFF]
    m = [aux1 & 0xFF, (aux1 >> 8) & 0xFF]

    u = [0] * 4
    d8 = [0.0, 0.0]
    for i in range(2):
        ab = kby + bq8_offset + i
        d8[i] = ds[ab]
        off = ab * 32 + 4 * ((kqs // 2) % 4)
        u[2 * i] = struct.unpack_from("<i", qs_bytes, off)[0]
        u[2 * i + 1] = struct.unpack_from("<i", qs_bytes, off + 16)[0]

    dmw = u32(weights, base)
    fields = [struct.unpack("<I", struct.pack("<f", d8[0]))[0], v[0], v[1], u[0] & 0xFFFFFFFF,
              u[1] & 0xFFFFFFFF, u[2] & 0xFFFFFFFF, u[3] & 0xFFFFFFFF, sc[0], sc[1], m[0], m[1],
              struct.unpack("<I", struct.pack("<f", d8[1]))[0],
              struct.unpack("<I", struct.pack("<f", f16(dmw & 0xFFFF)))[0],
              struct.unpack("<I", struct.pack("<f", f16(dmw >> 16)))[0],
              bq8_offset, ql, s0, s4]
    return fields


def main():
    fx_dir, dump_path = sys.argv[1], sys.argv[2]
    blob = open(fx_dir + "/Q4_K.bin", "rb").read()
    _, rows, cols = struct.unpack_from("<iii", blob, 0)
    weights = blob[12:]
    x = struct.unpack("<%df" % cols, open(fx_dir + "/Q4_K.x", "rb").read())
    dump = open(dump_path, "rb").read()

    blocks_per_row = cols // QK
    q81 = cols // Q8K
    ds, qs_bytes = [], bytearray()
    for b in range(q81):
        d, qs = quantize_q8_1(x, b)
        ds.append(d)
        qs_bytes += bytes(q & 0xFF for q in qs)

    print("fixture Q4_K %d x %d; dump %d bytes; lanes that run a first K iteration: %d"
          % (rows, cols, len(dump), min(blocks_per_row * (QI // VDR), WARPS * WARP)))

    mismatched = 0
    checked = 0
    for row in range(rows):
        for tid in range(WARPS * WARP):
            want = expected_reads(weights, ds, bytes(qs_bytes), blocks_per_row, row, tid)
            rec = (row * WARPS * WARP + tid) * DBG_STRIDE
            got = [u32(dump, (rec + k) * 4) for k in range(DBG_STRIDE)]
            if want is None:
                if any(got[:18]):
                    print("row %d lane %d: kernel read operands where the CUDA loop would not run"
                          % (row, tid))
                    mismatched += 1
                continue
            checked += 1
            bad = [FIELDS[k] for k in range(18) if got[k] != want[k]]
            if bad:
                mismatched += 1
                if mismatched <= 3:
                    print("\nrow %d lane %d: %d fields differ: %s" % (row, tid, len(bad), ", ".join(bad)))
                    for k in range(18):
                        flag = "  <-- DIFF" if got[k] != want[k] else ""
                        show_got = f32(got[k]) if k in (0, 11, 12, 13) else got[k]
                        show_want = f32(want[k]) if k in (0, 11, 12, 13) else want[k]
                        print("   %-11s kernel %-14s cuda %-14s%s" % (FIELDS[k], show_got, show_want, flag))
    print("\nchecked %d (row, lane) operand records, %d differ" % (checked, mismatched))


if __name__ == "__main__":
    main()
