#!/usr/bin/env python3
"""How fast MetalAXC stays: long prompts and answers for ten minutes, through the real server.

    tools/soakbench.py MODEL.gguf [--draft FILE] [--minutes 10] [--chars 21000] [--gen 300]
        [--text FILE] [--bin build/metalaxc] [--out DIR]

Every request brings a new piece of --text (about 6,000 tokens) and asks for --gen tokens.
Prints tok/s, clock, watts, heat and joules a token of every minute, then the hot speed: the
mean of the second half. --out keeps the server's log, a sample a second and the answers.
Starts from cool, needs pgctl; the fans are at full speed only until the run begins. Other settings (SG_VRAM_GIB ..)
go through the environment.
Exit status: 0, 1 a request failed, 75 the Mac did not cool down.
"""
import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

import abbench as ab


def mean(v):
    v = list(v)
    return statistics.mean(v) if v else 0


def split(row):
    """when a request's reading began, when its writing began and ended, from its line in the server's log"""
    t = row['at'] + row['wait_s']
    return t, t + row['prompt_s'], t + row['prompt_s'] + row['decode_s']


def joules(watch, t0, t1):
    _, gpu, cpu = watch.part(t0, t1)
    return (gpu + cpu) * (t1 - t0)


def summary(rows, watch):
    """tokens over seconds, so that a slow request weighs as much as it lasts"""
    n_read, n_write = sum(r['prompt'] - r['cached'] for r in rows), sum(r['out'] for r in rows)
    t = [split(r) for r in rows]
    s_read, s_write = sum(b - a for a, b, _ in t), sum(c - b for _, b, c in t)
    return {'read': n_read / s_read, 'write': n_write / s_write,
            'read_j': sum(joules(watch, a, b) for a, b, _ in t) / n_read, 'write_j': sum(joules(watch, b, c) for _, b, c in t) / n_write}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model')
    p.add_argument('--draft')
    p.add_argument('--minutes', type=int, default=10)
    p.add_argument('--chars', type=int, default=21000)
    p.add_argument('--gen', type=int, default=300)
    p.add_argument('--text', help="default: the zsh manual that every Mac has")
    p.add_argument('--bin', default=os.path.join(ab.HERE, 'build', 'metalaxc'))
    p.add_argument('--port', type=int, default=8197)
    p.add_argument('--cool', type=int, default=70)
    p.add_argument('--wait', type=int, default=300)
    p.add_argument('--out', default='/private/tmp/soakbench')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    text = ''.join(open(f, errors='replace').read() for f in ([a.text] if a.text else sorted(glob.glob('/usr/share/man/man1/zsh*.1'))))
    if len(text) < 2 * a.chars:
        sys.exit('the text is too short')
    log = os.path.join(a.out, 'requests.jsonl')
    if os.path.exists(log):
        os.remove(log)
    subprocess.run(['pgctl', 'announce', str(min(a.wait, 900))], stdout=subprocess.DEVNULL)   # cools faster
    cool = ab.wait_cool(a.cool, a.wait)
    subprocess.run(['pgctl', 'announce', 'off'], stdout=subprocess.DEVNULL)
    if not cool:
        print(f'still {ab.gpu()[2]} C, heat level {ab.level()} after {a.wait} s', file=sys.stderr)
        sys.exit(75)
    server = subprocess.Popen([sys.executable, os.path.join(ab.HERE, 'tools', 'serve.py'), a.model, '--port', str(a.port), '--ctx', '16384',
                               '--bin', a.bin, '--log', log, '--engine-log', os.path.join(a.out, 'engine.log')] + (['--draft', a.draft] if a.draft else []),
                              stdout=subprocess.PIPE, text=True)
    watch, answers = ab.Watch(), []
    try:
        print(server.stdout.readline().strip(), flush=True)
        watch.start()
        t0, i = time.time(), 0
        while time.time() - t0 < 60 * a.minutes:
            at = i * a.chars % (len(text) - a.chars)
            i += 1
            body = {'messages': [{'role': 'user', 'content': f'Text {i}:\n{text[at:at + a.chars]}\n\nExplain in detail what this part describes.'}],
                    'max_tokens': a.gen, 'temperature': 0, 'reasoning_effort': 'none'}
            q = urllib.request.Request(f'http://127.0.0.1:{a.port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
            answers.append(json.load(urllib.request.urlopen(q, timeout=600))['choices'][0]['message']['content'])
    except OSError as e:
        print('request failed:', e, e.read().decode(errors='replace') if hasattr(e, 'read') else '', file=sys.stderr)
        sys.exit(1)
    finally:
        watch.done.set()
        server.terminate()
        server.wait(60)
    watch.join()
    rows = [json.loads(x) for x in open(log)]
    with open(os.path.join(a.out, 'samples.json'), 'w') as f:
        json.dump({'start': t0, 'samples': watch.rows, 'answers': answers}, f)
    for k in range(a.minutes):
        q = [r for r in rows if 60 * k <= r['at'] - t0 < 60 * (k + 1)]
        g = [x for x in watch.rows if 60 * k <= x[0] - t0 < 60 * (k + 1)]
        s = summary(q, watch) if q else None
        print(f'minute {k + 1:2d}: ' + (f"read {s['read']:5.0f} tok/s {s['read_j']:.3f} J, write {s['write']:5.1f} tok/s {s['write_j']:.2f} J" if s else 'no request began') +
              f" | {mean(x[1] for x in g):4.0f} MHz, {mean(x[2] for x in g):2.0f}+{mean(x[5] for x in g):.0f} W, {max((x[3] for x in g), default=0)} C, "
              f"heat level {max((x[6] for x in g), default=0)}, CPU limit {min((x[9] for x in g), default=0)} %{', low power mode' if any(x[10] for x in g) else ''}")
    hot = [r for r in rows if r['at'] - t0 >= 30 * a.minutes]
    first, last = [r for r in rows if r['at'] - t0 < 60], [r for r in rows if r['at'] - t0 >= 60 * (a.minutes - 1)]
    if hot:
        s = summary(hot, watch)
        print(f"hot speed: read {s['read']:.0f} tok/s, {s['read_j']:.3f} J a token; write {s['write']:.1f} tok/s, {s['write_j']:.2f} J a token ({len(hot)} requests)")
    if first and last:
        x, y = summary(first, watch), summary(last, watch)
        print(f"last minute against the first: read {100 * y['read'] / x['read']:.0f} %, write {100 * y['write'] / x['write']:.0f} %")


if __name__ == '__main__':
    main()
