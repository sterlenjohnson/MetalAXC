"""detok.py MODEL.gguf IDS: token ids (one per line) to text, up to the end-of-turn token."""
import struct
import sys

with open(sys.argv[2]) as idf:
    ids = [int(x) for x in idf.read().split()]
needed = set(ids)

unpack_u32 = struct.Struct('<I').unpack
unpack_u64 = struct.Struct('<Q').unpack
unpack_arr = struct.Struct('<IQ').unpack
size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

vocab = {}
with open(sys.argv[1], 'rb', buffering=1024 * 1024) as f:
    f_read, f_seek = f.read, f.seek
    f_read(8)
    _, n_keys = struct.unpack('<QQ', f_read(16))
    for _ in range(n_keys):
        klen = unpack_u64(f_read(8))[0]
        key = f_read(klen)
        kind = unpack_u32(f_read(4))[0]
        if kind == 8:
            f_seek(unpack_u64(f_read(8))[0], 1)
        elif kind == 9:
            item, n = unpack_arr(f_read(12))
            if item == 8 and key == b'tokenizer.ggml.tokens':
                for idx in range(n):
                    slen = unpack_u64(f_read(8))[0]
                    if idx in needed:
                        vocab[idx] = f_read(slen).decode('utf8', 'replace')
                    else:
                        f_seek(slen, 1)
                break
            elif item == 8:
                for _ in range(n):
                    f_seek(unpack_u64(f_read(8))[0], 1)
            else:
                f_seek(size[item] * n, 1)
        else:
            f_seek(size[kind], 1)

# the byte-level BPE alphabet: printable bytes stand for themselves
plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
byte = {chr(b): b for b in plain}
byte.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)})
trans_map = {ord(c): b for c, b in byte.items()}
for bad_c in range(256):
    if chr(bad_c) not in byte:
        trans_map[bad_c] = 0x100
trans = str.maketrans(trans_map)
out = bytearray()
for i in ids:
    tok = vocab[i]
    if tok in ('<|im_end|>', '<|endoftext|>'):
        break
    try:
        out.extend(tok.translate(trans).encode('latin1'))
    except UnicodeEncodeError:
        out.extend(tok.encode())
print(out.decode('utf8', 'replace'))
