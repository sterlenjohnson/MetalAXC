"""detok.py MODEL.gguf IDS: token ids (one per line) to text, up to the end-of-turn token."""
import struct
import sys

f = open(sys.argv[1], 'rb')
f.read(8)
_, n_keys = struct.unpack('<QQ', f.read(16))
size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def string():
    return f.read(struct.unpack('<Q', f.read(8))[0]).decode('utf8', 'replace')


for _ in range(n_keys):
    key, kind = string(), struct.unpack('<I', f.read(4))[0]
    if kind == 8:
        string()
    elif kind == 9:
        item, n = struct.unpack('<IQ', f.read(12))
        if item == 8:
            vocab = [string() for _ in range(n)]
            if key == 'tokenizer.ggml.tokens':
                break
        else:
            f.seek(size[item] * n, 1)
    else:
        f.seek(size[kind], 1)
# the byte-level BPE alphabet: printable bytes stand for themselves
plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
byte = {chr(b): b for b in plain}
byte.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)})
out = b''
for i in map(int, open(sys.argv[2]).read().split()):
    if vocab[i] in ('<|im_end|>', '<|endoftext|>'):
        break
    out += bytes(byte[c] for c in vocab[i]) if all(c in byte for c in vocab[i]) else vocab[i].encode()
print(out.decode('utf8', 'replace'))
