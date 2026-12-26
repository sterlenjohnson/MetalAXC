#!/usr/bin/env python3
"""Read a GGUF's metadata and tensor names without loading the tensors.

The token arrays in a modern GGUF are millions of entries, so the reader
seeks past the arrays instead of reading them.

    python3 engine/linux/gguf_meta.py MODEL.gguf [--tensors]
"""
import struct
import sys

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "b", 1: "B", 2: "h", 3: "H", 4: "i", 5: "I", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_val(f, vt, inline=64):
    """Read one GGUF value. Big arrays are skipped, never materialised."""
    if vt == 8:                                       # string
        ln, = struct.unpack("<Q", f.read(8))
        raw = f.read(ln)                              # always consume the bytes
        return raw.decode("utf-8", "replace") if ln < 4096 else f"<{ln} bytes>"
    if vt == 9:                                       # array (10 is uint64, not array)
        et, = struct.unpack("<I", f.read(4))         # the ELEMENT type
        ln, = struct.unpack("<Q", f.read(8))
        if et == 8:                                   # a string array (the tokenizer)
            for _ in range(ln):
                sl, = struct.unpack("<Q", f.read(8))
                f.read(sl)
            return f"<{ln} strings>"
        if et == 9:                                   # nested arrays: walk them
            for _ in range(ln):
                read_val(f, et, inline=0)
        elif ln <= inline:
            return struct.unpack(f"<{ln}{FMT[et]}", f.read(ln * SZ[et]))
        else:
            f.seek(ln * SZ[et], 1)                    # scalar elements: seek past
        return f"<{ln} x type {et}>"
    return struct.unpack("<" + FMT[vt], f.read(SZ[vt]))[0]


def read_meta(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", "not a GGUF"
    ver, = struct.unpack("<I", f.read(4))
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    kv = {}
    for _ in range(n_kv):
        klen, = struct.unpack("<Q", f.read(8))
        k = f.read(klen).decode("utf-8", "replace")
        vt, = struct.unpack("<I", f.read(4))
        kv[k] = read_val(f, vt)

    tensors = []
    for _ in range(n_tensors):
        nlen, = struct.unpack("<Q", f.read(8))
        name = f.read(nlen).decode("utf-8", "replace")
        ndim, = struct.unpack("<I", f.read(4))
        dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
        tt, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        tensors.append((name, dims, tt))
    f.close()
    return ver, kv, tensors


def main():
    path = sys.argv[1]
    want_tensors = "--tensors" in sys.argv
    ver, kv, tensors = read_meta(path)
    print(f"{path}: gguf v{ver}, {len(tensors)} tensors, {len(kv)} kv pairs")
    print("\n-- metadata --")
    for k in sorted(kv):
        v = kv[k]
        if isinstance(v, tuple) and len(v) > 16:
            v = f"({len(v)} values)"
        print(f"  {k} = {v}")
    if want_tensors:
        print("\n-- tensors --")
        for name, dims, tt in tensors:
            print(f"  {name}  {list(dims)}  type {tt}")


if __name__ == "__main__":
    main()
