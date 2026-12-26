#!/usr/bin/env python3
"""test_model.py MODEL.gguf [--save] [--long N] [--bin FILE]

A real model behind tools/serve.py: answers against the saved ones
(tests/answers.json; --save writes them), tool calls, a long prompt, two
conversations taking turns, a queue, a client that goes away, a killed engine.
Needs the GPU to itself. About two minutes with the default sizes.
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

here = os.path.dirname(os.path.abspath(__file__))
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument('model')
a.add_argument('--save', action='store_true')
a.add_argument('--long', type=int, default=12000, help='tokens of the long prompt')
a.add_argument('--bin', default=os.path.join(here, '..', 'build', 'metalaxc'))
a.add_argument('--draft', help='a drafter, passed to serve.py')
a.add_argument('--port', type=int, default=8097)
o = a.parse_args()
url, bad = f'http://127.0.0.1:{o.port}', 0


def check(what, ok, got=''):
    global bad
    bad += not ok
    print(('ok    ' if ok else 'FAIL  ') + what + (f'  ({got})' if got != '' else ''), flush=True)


def post(ms, max_tokens=200, timeout=600, **more):
    b = dict(messages=ms, temperature=0, max_tokens=max_tokens, reasoning_effort='none', **more)
    r = urllib.request.Request(url + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def user(t):
    return {'role': 'user', 'content': t}


def text(r):
    return r['choices'][0]['message']['content'] or ''


sys.path.insert(0, os.path.join(here, '..', 'tools'))
import serve  # noqa: E402
arch = serve.read_vocab(o.model)[0]
two = arch == 'qwen4exp'
log = os.path.join(here, '..', 'build', 'test_model.log')
sv = subprocess.Popen([sys.executable, os.path.join(here, '..', 'tools', 'serve.py'), o.model, '--port', str(o.port), '--bin', o.bin,
                       '--ctx', '65536', '--slots', '2' if two else '1', '--engine-log', log] + (['--draft', o.draft] if o.draft else []), stdout=subprocess.PIPE, text=True)
try:
    line = sv.stdout.readline()
    check('the model loads', line.startswith('ready'), line.strip())
    if not line.startswith('ready'):
        sys.exit(1)

    # ---- answers
    asks = ['What is the capital of France? Answer with one word.',
            'What is 17 * 23? Answer with the number only.',
            'Write a Python function that returns the n-th Fibonacci number. Code only.',
            'Name the planets of the solar system in order, separated by commas.',
            'Translate to German: The weather is nice today.']
    must = ['Paris', '391', 'def ', 'Neptune', 'Wetter']
    got = [text(post([user(q)], 80)) for q in asks]
    for q, m, g in zip(asks, must, got):
        check(f'{m!r} in the answer', m in g, '' if m in g else repr(g))
    path = os.path.join(here, 'answers.json')
    saved = json.load(open(path)) if os.path.exists(path) else {}
    name = os.path.basename(o.model) + (' with drafts' if o.draft else '')   # its steps round differently
    if o.save:
        saved[name] = got
        json.dump(saved, open(path, 'w'), indent=1, ensure_ascii=False, sort_keys=True)
        print('saved')
    elif name in saved:
        same = sum(x == y for x, y in zip(got, saved[name]))
        for x, y in zip(got, saved[name]):
            if x != y:
                print(f'      now {x!r}\n      saved {y!r}')
        check('the saved answers, word for word', same == len(got), f'{same} of {len(got)}')

    # ---- the same question again reads one token only
    again = [text(post([user(asks[0])], 80)) for _ in range(4)]
    check('the same question four times', all(x == got[0] for x in again), again)

    # ---- a tool call and its result
    tools = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a text file', 'parameters': {
        'type': 'object', 'properties': {'path': {'type': 'string'}, 'limit': {'type': 'integer'}}, 'required': ['path']}}}]
    ms = [user('Use the tool to read the first 5 lines of notes.txt, then tell me the code word in it.')]
    r = post(ms, tools=tools)
    m = r['choices'][0]['message']
    c = (m.get('tool_calls') or [{}])[0]
    arg = json.loads(c['function']['arguments']) if c else {}
    check('a tool call', r['choices'][0]['finish_reason'] == 'tool_calls' and arg.get('path', '').endswith('notes.txt'), arg)
    if c:
        r = post(ms + [m, {'role': 'tool', 'tool_call_id': c['id'], 'content': 'hello\nthe code word is marzipan\n'}], tools=tools)
        check('its result is used', 'marzipan' in text(r))

    # ---- a long prompt; each line is a fact of its own
    src = ''.join(open(f).read() for f in sorted(glob.glob(os.path.join(here, '..', 'src', '*.c'))))
    body = src[:int(o.long * 2.9)]
    mid = body.index('\n', len(body) // 3)
    body = body[:mid] + '\n// The maintainer keeps the spare key under the blue flowerpot.\n' + body[mid:]
    a1 = [user(body + '\n\nWhere does the maintainer keep the spare key? One short sentence.')]
    t = time.time()
    r = post(a1)
    check('a fact in the long prompt', 'flowerpot' in text(r), f"{r['usage']['prompt_tokens']} tokens, {time.time() - t:.0f} s")
    a2 = a1 + [r['choices'][0]['message'], user('Which colour does it have? One word.')]

    # ---- a second conversation in between
    b1 = [user(src[-9000:] + '\n\nIn one sentence: what is this code for?')]
    rb = post(b1)
    r = post(a2)
    n = r['usage']['prompt_tokens'], (r.get('timings') or {}).get('cache_n', 0)
    check('back to the first conversation', 'blue' in text(r).lower(), repr(text(r)[:40]))
    if two:
        check('without reading it again', n[1] > n[0] - 100, f'{n[1]} of {n[0]} tokens kept')
        b2 = b1 + [rb['choices'][0]['message'], user('Name one function in it.')]
        r = post(b2)
        kept = (r.get('timings') or {}).get('cache_n', 0)
        check('and back to the second', kept > r['usage']['prompt_tokens'] - 100, f"{kept} of {r['usage']['prompt_tokens']} tokens kept")
        alone = text(r)

    # ---- three at once; one goes away
    out = {}
    ts = [threading.Thread(target=lambda k, q: out.__setitem__(k, text(post([user(q)], 40))), args=(m, q)) for q, m in zip(asks[:3], must)]
    [x.start() for x in ts]
    try:
        post([user('Count from 1 to 500.')], 2000, timeout=3)
        check('a client that goes away', False)
    except OSError:
        pass
    [x.join() for x in ts]
    check('three at once: each its own answer', all(k in out.get(k, '') for k in must[:3]), out if len(out) < 3 else '')

    # ---- the engine is killed
    pid = subprocess.run(['pgrep', '-P', str(sv.pid)], capture_output=True, text=True).stdout.split()
    check('one engine process', len(pid) == 1, ' '.join(pid))
    if len(pid) == 1:
        os.kill(int(pid[0]), signal.SIGKILL)
        t = time.time()
        while time.time() - t < 30:   # giving gigabytes of wired memory back takes seconds
            time.sleep(0.2)
            state = subprocess.run(['ps', '-o', 'stat=', '-p', pid[0]], capture_output=True, text=True).stdout.strip()
            if not state or state.startswith('Z'):
                break
        print(f'      the killed engine took {time.time() - t:.1f} s to go')
        t = time.time()
        check('killed: it starts again', 'Paris' in text(post([user(asks[0])], 40)), f'{time.time() - t:.0f} s')
        if two:   # the second conversation alone, turn by turn: the first one must not have changed it
            check('its first answer is the same alone', text(post(b1)) == text(rb))
            check('and the second', text(post(b2)) == alone)
finally:
    sv.send_signal(signal.SIGTERM)
    try:
        sv.wait(40)
    except subprocess.TimeoutExpired:
        sv.kill()
print(f'{bad} failed' if bad else 'all passed')
sys.exit(bad > 0)
