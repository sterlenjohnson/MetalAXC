#!/usr/bin/env python3
"""Diff the operands mmvq_q4_k.comp actually read against a Python re-implementation of the same
CUDA kernel, field by field.

    mmvq_parity <fixture> --debug-dump dump.bin
    diff_reads.py <fixture-dir> dump.bin

The shader writes one record per (row, lane) with the raw operands of its first K iteration:
  0 d8_0  1 vl0  2 vl1  3 u0  4 u1  5 u2  6 u3  7 sc0  8 sc1  9 m0  10 m1
 11 d8_1  12 dm.x  13 dm.y  14 bq8_offset  15 ql
 16,17 kernel-specific: Q4_K the first two scale words, Q5_K the two pre-shifted qh words
 18 tmp (bitcast)  19 the reduced value

Raw bits are compared (uint words and float bit patterns), so a mismatch names the exact field that
diverged instead of showing a tolerance failure.
"""
import struct
import sys

QK, Q8K, QI, VDR, WARP, WARPS = 256, 32, 32, 2, 32, 4
BLOCKS_PER_ITER = VDR * WARPS * WARP // QI
DBG_STRIDE = 20

# ggml type id -> (name, block bytes, offsets).  Q5_K keeps Q4_K's dm and 12-byte scales and inserts a
# 32-byte qh plane between them and qs, which is the only layout difference.
TYPES = {
    12: ("q4_k", 144, None),
    13: ("q5_k", 176, 48),   # qs byte offset; qh then starts at 16
}

# Words 16 and 17 mean different things per kernel: Q4_K dumps the first two scale words (the packed
# 6-bit scale/min words), Q5_K dumps the two pre-shifted high-bit words it ORs into the nibbles.
FIELDS = ["d8_0", "vl0", "vl1", "u0", "u1", "u2", "u3", "sc0", "sc1", "m0", "m1",
          "d8_1", "dm.d", "dm.dmin", "bq8_offset", "ql", "extra0", "extra1", "tmp_bits"]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def hround(v):
    """The bits of an f32 after the trip through the fp16 the Q8_1 buffer stores it in.

    Q81Block.d is a half, so the word the shader unpacks is fp16(amax/127), not the fp32 quotient.
    The parity runner's own reference rounds through fp16 for the same reason; without it here,
    d8_0/d8_1 mismatch in their last bits on every record of every run.
    """
    return struct.unpack("<I", struct.pack("<f", f16(struct.unpack("<H", struct.pack("<e", v))[0])))[0]


def quantize_q8_1(x, blk):
    seg = x[blk * 32:(blk + 1) * 32]
    amax = max(abs(v) for v in seg)
    # f32, because that is the precision the shader divides in: the fp16 store rounds the f32
    # quotient, and rounding a float64 quotient instead lands on the other side of the tie for a
    # fraction of the blocks (the harness's own C++ reference divides in f32 and matched the
    # shader's stored d on all of them).
    d = struct.unpack("<f", struct.pack("<f", amax / 127.0))[0]
    qs = []
    for v in seg:
        if amax == 0.0:
            qs.append(0)
        else:
            qs.append(max(-127, min(127, round(v / d))))
    return d, qs


def expected_reads(weights, ds, qs_bytes, blocks_per_row, row, tid, kind):
    """The operands the CUDA kernel's first K iteration reads for this (row, lane)."""
    name, block_bytes, qs_off = kind
    kbx = tid // (QI // VDR)
    if kbx >= blocks_per_row:
        return None
    kby = kbx * (QK // Q8K)
    kqs = VDR * (tid % (QI // VDR))
    base = (row * blocks_per_row + kbx) * block_bytes

    bq8_offset = 2 * ((kqs // 2) // 4)
    wslot = (kqs // 2) % 4
    ql = 4 * bq8_offset + wslot
    qs_base = 16 if qs_off is None else qs_off
    v = [u32(weights, base + qs_base + 16 * bq8_offset + 4 * wslot),
         u32(weights, base + qs_base + 16 * bq8_offset + 4 * wslot + 16)]
    extra = [0, 0]
    if kind[0] == "q5_k":
        # qh: 32 bytes at offset 16, one extra bit per element; the CUDA source pre-shifts the word.
        extra = [u32(weights, base + 16 + 4 * wslot) >> bq8_offset,
                 u32(weights, base + 16 + 4 * wslot + 16) >> bq8_offset]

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
    if kind[0] == "q4_k":
        # The first two of the block's six packed 16-bit scale words, i.e. what the shader's
        # scale_word(base, 0) and scale_word(base, 1) return: the low and high halves of the word at
        # byte offset 4.  (This used to be [s0, s4] - two of the raw get_scale_min_k4 inputs - which
        # no shader ever dumped, so field 17 mismatched on every record of every run and the diff
        # could not be read as a gate.)
        extra = [u32(weights, base + 4) & 0xFFFF, u32(weights, base + 4) >> 16]
    fields = [hround(d8[0]), v[0], v[1], u[0] & 0xFFFFFFFF,
              u[1] & 0xFFFFFFFF, u[2] & 0xFFFFFFFF, u[3] & 0xFFFFFFFF, sc[0], sc[1], m[0], m[1],
              hround(d8[1]),
              struct.unpack("<I", struct.pack("<f", f16(dmw & 0xFFFF)))[0],
              struct.unpack("<I", struct.pack("<f", f16(dmw >> 16)))[0],
              bq8_offset, ql, extra[0], extra[1]]
    return fields


def main():
    fx_dir, dump_path = sys.argv[1], sys.argv[2]
    blob = open(fx_dir + "/weights.bin", "rb").read()
    type_id, rows, cols = struct.unpack_from("<iii", blob, 0)
    if type_id not in TYPES:
        print("fixture type %d is not ported" % type_id)
        return 1
    kind = TYPES[type_id]
    weights = blob[12:]
    x = struct.unpack("<%df" % cols, open(fx_dir + "/act.f32", "rb").read())
    dump = open(dump_path, "rb").read()

    blocks_per_row = cols // QK
    q81 = cols // Q8K
    ds, qs_bytes = [], bytearray()
    for b in range(q81):
        d, qs = quantize_q8_1(x, b)
        ds.append(d)
        qs_bytes += bytes(q & 0xFF for q in qs)

    print("fixture %s %d x %d; dump %d bytes; lanes that run a first K iteration: %d"
          % (kind[0], rows, cols, len(dump), min(blocks_per_row * (QI // VDR), WARPS * WARP)))

    mismatched = 0
    checked = 0
    for row in range(rows):
        for tid in range(WARPS * WARP):
            want = expected_reads(weights, ds, bytes(qs_bytes), blocks_per_row, row, tid, kind)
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
