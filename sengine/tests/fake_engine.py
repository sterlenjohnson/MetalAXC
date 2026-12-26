#!/usr/bin/env python3
"""The engine's side of the serve protocol, without a model: one token per byte.
The last word of the prompt that starts with ! tells it what to do."""
import re
import select
import sys

out, inp = sys.stdout, sys.stdin.buffer
out.write('READY 4096 300\n')
out.flush()
LONG = ' '.join(map(str, range(900))).encode()
while line := inp.readline():
    if line[:1] == b'E':
        d = inp.read(int(line[1:]))
        out.write(f'I {len(d)} {" ".join(map(str, d))}\n')
    elif line[:1] == b'G':
        f = line[1:].split()
        ids = [int(x) for x in f[6:]]
        text = bytes(t for t in ids if t < 256).decode('utf8', 'replace')
        do = (re.findall(r'!(\w+)', text) or [''])[-1]
        out.write(f'R 0 {len(ids)} 0\n')
        out.flush()
        if do == 'die':
            sys.exit(1)
        if do == 'fail':
            out.write('F a token failed\n')
            out.flush()
            sys.exit(1)
        answer = {'loop': b'ab' * 2000, 'slow': b'x y z ' * 600}.get(do, b'ok ' + do.encode())
        if do == 'marks':   # Inkling 2: thinks, writes, calls; every part a message (ids as in test_serve.py)
            answer = [257, 262, *b'hm, ', 258, 257, 260, *b'Here: ', 258, 257, *b'read', 261, *b'{"name":"read","args":{"n":3}}', 258]
        elif do == 'think':
            answer = [259, *b'hm', 260, *b' Here']
        n, why = 0, 'stop'
        if do == 'long':   # goes on after what the prompt already has of it
            had = ids[len(ids) - ids[::-1].index(260):]
            answer = LONG[len(had):]
        for t in answer:
            out.write(f'T {t}\n')
            out.flush()
            n += 1
            if do == 'slow' and select.select([inp], [], [], 0.01)[0] and inp.readline() == b'X\n':
                why = 'cancel'
                break
            if do == 'long' and select.select([inp], [], [], 0.0005)[0] and inp.readline() == b'X\n':
                why = 'cancel'
                if n < len(answer):
                    out.write(f'T {answer[n]}\n')
                break
            if do == 'loop' and select.select([inp], [], [], 0)[0] and inp.readline() == b'X\n':
                why = 'cancel'
                break
        if do == 'dieslow':
            sys.exit(1)
        out.write(f'D {why} {len(ids) + n} {n} 0.1 0.1\n')
    out.flush()
