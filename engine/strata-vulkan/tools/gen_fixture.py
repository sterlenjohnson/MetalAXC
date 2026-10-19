#!/usr/bin/env python3
"""Deterministic fixtures for the ported Strata MMVQ kernels: raw GGUF block bytes, the dequantized
f32 reference, and an activation vector.

Same methodology as the engine's own src/kernels/iq_parity.cpp (which compares its MMVQ dot against a
dequantized reference): this writes raw block bytes plus the f32 matrix those blocks dequantize to, so a
ported kernel can be checked without a CUDA box in the loop.

The dequantization below is a transcription of ggml's dequantize_row_q4_K / dequantize_row_q5_K and
get_scale_min_k4 (ggml/src/ggml-quants.c, llama.cpp), not a re-derivation.

    gen_fixture.py --out DIR [--type q4_k|q5_k] [--rows 640] [--cols 2560] [--seed 1]
    writes DIR/weights.bin  (little-endian header: type, rows, cols; then block bytes, row after row)
           DIR/ref.f32      (rows*cols little-endian f32: the dequantized weight rows)
           DIR/act.f32      (cols little-endian f32: the activation vector)

Files are read by src/parity_mmvq.cpp and tools/diff_reads.py.
"""

import argparse
import os
import random
import struct

QK_K = 256

# type id, block bytes, name.  The ids are ggml's (GGML_TYPE_Q4_K = 12, GGML_TYPE_Q5_K = 13).
TYPES = {
    "q4_k": (12, 144),   # d(2) + dmin(2) + scales(12) + qs(128)
    "q5_k": (13, 176),   # d(2) + dmin(2) + scales(12) + qh(32) + qs(128)
}


def f16_to_f32(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def f32_to_f16_bits(v):
    return struct.unpack("<H", struct.pack("<e", v))[0]


def get_scale_min_k4(j, q):
    """ggml get_scale_min_k4: the 12 scale bytes carry eight 6-bit scales and eight 6-bit mins."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def dequantize_q4_k(block):
    """ggml dequantize_row_q4_K for one 256-element block -> list of 256 floats."""
    d = f16_to_f32(struct.unpack_from("<H", block, 0)[0])
    dmin = f16_to_f32(struct.unpack_from("<H", block, 2)[0])
    scales = block[4:16]
    qs = block[16:144]

    out = []
    is_ = 0
    q = qs
    for _ in range(0, QK_K, 64):
        sc, m = get_scale_min_k4(is_ + 0, scales)
        d1, m1 = d * sc, dmin * m
        sc, m = get_scale_min_k4(is_ + 1, scales)
        d2, m2 = d * sc, dmin * m
        for l in range(32):
            out.append(d1 * (q[l] & 0xF) - m1)
        for l in range(32):
            out.append(d2 * (q[l] >> 4) - m2)
        q = q[32:]
        is_ += 2
    assert len(out) == QK_K
    return out


def dequantize_q5_k(block):
    """ggml dequantize_row_q5_K for one 256-element block -> list of 256 floats.

    Q5_K keeps Q4_K's 12-byte scales and its qs, and adds a 32-byte qh plane holding one extra bit per
    element; the bit for the low half of each 64-element chunk is `1 << 2*c` and for the high half
    `1 << (2*c + 1)`, with c the chunk index - which is why both halves read the same qh byte.
    """
    d = f16_to_f32(struct.unpack_from("<H", block, 0)[0])
    dmin = f16_to_f32(struct.unpack_from("<H", block, 2)[0])
    scales = block[4:16]
    qh = block[16:48]
    qs = block[48:176]

    out = []
    is_ = 0
    q = qs
    u1, u2 = 1, 2
    for _ in range(0, QK_K, 64):
        sc, m = get_scale_min_k4(is_ + 0, scales)
        d1, m1 = d * sc, dmin * m
        sc, m = get_scale_min_k4(is_ + 1, scales)
        d2, m2 = d * sc, dmin * m
        for l in range(32):
            out.append(d1 * ((q[l] & 0xF) + (16 if qh[l] & u1 else 0)) - m1)
        for l in range(32):
            out.append(d2 * ((q[l] >> 4) + (16 if qh[l] & u2 else 0)) - m2)
        q = q[32:]
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    assert len(out) == QK_K
    return out


DEQUANTIZE = {"q4_k": dequantize_q4_k, "q5_k": dequantize_q5_k}


def make_block(rng, kind, raw=False):
    """A structurally valid block, built without needing a quantizer.

    `raw` picks uniformly random scale/min bytes, which is a hostile fixture: random 6-bit `sc` and
    `m` values leave every 32-element group with a large systematic offset, so the rows of the matvec
    cancel heavily and a flat *relative* tolerance stops meaning anything.  The default instead centres
    each group near zero (`m = round(7.5 * sc)`, since a uniform nibble averages 7.5 - and 23.5 for
    Q5_K's 5-bit values), which is what a real tensor looks like and keeps the dot well conditioned.
    """
    d = f32_to_f16_bits(rng.uniform(0.001, 0.02))
    dmin = f32_to_f16_bits(rng.uniform(0.001, 0.02))
    if raw:
        scales = bytes(rng.randrange(256) for _ in range(12))
    else:
        mean_q = 7.5 if kind == "q4_k" else 23.5
        scales = bytes(12)
        for idx in range(8):
            sc = rng.randrange(1, 64)
            m = min(63, max(0, round(sc * mean_q + rng.uniform(-6.0, 6.0))))
            scales = set_scale_min(scales, idx, sc, m)
    qs = bytes(rng.randrange(256) for _ in range(128))
    if kind == "q4_k":
        return struct.pack("<HH", d, dmin) + scales + qs
    return struct.pack("<HH", d, dmin) + scales + bytes(rng.randrange(256) for _ in range(32)) + qs


def set_scale_min(scale_bytes, idx, sc, m):
    """Write scale index `idx` (0..7) of ggml's 12-byte packed scale/min array.

    Indices 0..3 keep `sc`/`m` in the low 6 bits of bytes 0..3 (scales) and 4..7 (mins).
    Indices 4..7 share byte 8..11 for their low nibbles and keep their high 2 bits in the top
    two bits of bytes 0..3 (scales) and 4..7 (mins); this mirrors get_scale_min_k4.
    """
    q = bytearray(scale_bytes)
    if idx < 4:
        q[idx] = (q[idx] & 0xC0) | (sc & 63)
        q[idx + 4] = (q[idx + 4] & 0xC0) | (m & 63)
    else:
        q[idx + 4] = (sc & 0x0F) | ((m & 0x0F) << 4)
        q[idx - 4] = (q[idx - 4] & 0x3F) | ((sc >> 4) << 6)
        q[idx] = (q[idx] & 0x3F) | ((m >> 4) << 6)
    return bytes(q)


def element_slot(e):
    """ggml's placement of element e: (qs byte index, low-nibble?, qh mask bit, scale index)."""
    chunk, within = e // 64, e % 64
    low = within < 32
    byte = 32 * chunk + (within % 32)
    qh_bit = 1 << (2 * chunk + (0 if low else 1))
    return byte, low, qh_bit, 2 * chunk + (0 if low else 1)


def make_one_hot_row(kind, e, high_bit=False):
    """A row whose only non-zero weight is element e, with d=1, dmin=0 so the weight is sc*q.

    Sweeping e maps every element the kernel can address, so a mis-indexed nibble/bit/scale/word shows
    up as a wrong or missing output row instead of a diffuse tolerance failure.  For Q5_K, `high_bit`
    sets the qh plane bit, which makes the element's value 17 instead of 1 - the only difference
    between the Q4_K and Q5_K dot, and therefore the part worth exercising on purpose.
    """
    byte, low, qh_bit, sidx = element_slot(e)
    qval = 1
    scales = set_scale_min(bytes(12), sidx, 1, 0)
    qs = bytearray(128)
    qs[byte] = (qval << 4) if not low else (qval & 0xF)
    head = struct.pack("<HH", f32_to_f16_bits(1.0), f32_to_f16_bits(0.0)) + scales
    if kind == "q4_k":
        return head + bytes(qs)
    qh = bytearray(32)
    if high_bit:
        qh[byte % 32] |= qh_bit
    return head + bytes(qh) + bytes(qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--type", choices=sorted(TYPES), default="q4_k")
    ap.add_argument("--rows", type=int, default=640, help="n_out: weight rows")
    ap.add_argument("--cols", type=int, default=2560, help="n_in: contiguous reduction dim")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--raw", action="store_true",
                    help="hostile fixture: uniformly random scale bytes (heavily cancelling rows)")
    ap.add_argument("--probe", action="store_true",
                    help="one-hot rows: row e has a single unit weight at element e, x[i] = i+1, "
                         "so dot[e] must equal e+1 - a per-element map of what the kernel addresses")
    args = ap.parse_args()

    kind = args.type
    type_id, block_bytes = TYPES[kind]
    dequantize = DEQUANTIZE[kind]

    assert args.cols % QK_K == 0, "n_in must be a multiple of 256"
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    if args.probe:
        # One block per row, one row per element: --cols/--rows are implied.  Q5_K rows carry the qh
        # bit, so the probe checks the bit plane rather than the path the Q4_K probe already covered.
        rows, cols = QK_K, QK_K
        blocks_per_row = 1
        weights = bytearray()
        ref = []
        for e in range(rows):
            block = make_one_hot_row(kind, e, high_bit=(kind == "q5_k"))
            weights += block
            ref.append(dequantize(block))
        # Distinct, positive, and exactly representable: dot[e] must come back as (e+1) scaled.
        x = [float(i + 1) for i in range(cols)]
    else:
        rows, cols = args.rows, args.cols
        blocks_per_row = cols // QK_K
        weights = bytearray()
        ref = []
        for _ in range(rows):
            row_f = []
            for _ in range(blocks_per_row):
                block = make_block(rng, kind, raw=args.raw)
                weights += block
                row_f.extend(dequantize(block))
            ref.append(row_f)
        # Activations: a spread that makes amax meaningful, reproducible from the seed.
        x = [rng.gauss(0.0, 1.0) for _ in range(cols)]
    assert len(weights) == rows * blocks_per_row * block_bytes

    with open(os.path.join(args.out, "weights.bin"), "wb") as f:
        f.write(struct.pack("<iii", type_id, rows, cols))
        f.write(bytes(weights))
    with open(os.path.join(args.out, "ref.f32"), "wb") as f:
        for row in ref:
            f.write(struct.pack("<%df" % cols, *row))
    with open(os.path.join(args.out, "act.f32"), "wb") as f:
        f.write(struct.pack("<%df" % cols, *x))

    # Double-precision dot is the oracle: the kernel's own quantized-activation error is what the
    # envelope covers, so the reference must not add rounding of its own.
    dots = [sum(float(xi) * row[i] for i, xi in enumerate(x)) for row in ref]
    print("wrote %s: %s (type %d) %d x %d, %d blocks/row, %d weight bytes"
          % (args.out, kind, type_id, rows, cols, blocks_per_row, len(weights)))
    print("reference dot[0..3] = %s" % ["%.6f" % v for v in dots[:4]])
    print("reference |dot| max = %.6f" % max(abs(v) for v in dots))


if __name__ == "__main__":
    main()
