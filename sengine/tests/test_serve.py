#!/usr/bin/env python3
"""tools/serve.py against a stand-in engine: no model, no GPU, a few seconds."""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import types

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'tools'))
import serve  # noqa: E402

bad = 0


def check(what, ok, got=''):
    global bad
    bad += not ok
    print(('ok    ' if ok else 'FAIL  ') + what + ('' if ok else f': {got!r}'), flush=True)


for i, name in enumerate(('IM_START', 'IM_END', 'END_TEXT', 'THINK', 'END_THINK', 'CALL', 'END_CALL')):
    setattr(serve, name, 256 + i)
vocab = [bytes([b]) for b in range(256)] + [b''] * 7
tmp = tempfile.mkdtemp()
resets = set()
serve.gpu_resets = lambda: set(resets)
log = os.path.join(tmp, 'log')


def server():
    e = serve.Engine(os.path.join(here, 'fake_engine.py'), 'none', 4096, os.path.join(tmp, 'err'), 2)
    sv = serve.Server(e, 'qwen4exp', vocab, log, 'fake')
    h = serve.ThreadingHTTPServer(('127.0.0.1', 0), type('H', (serve.Handler,), {'sv': sv}))
    h.daemon_threads = True
    threading.Thread(target=h.serve_forever, daemon=True).start()
    e.start()
    return e, h.server_address[1]


def ask(port, text, path='/v1/chat/completions', cut=None, **more):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    c.request('POST', path, json.dumps(dict(messages=[{'role': 'user', 'content': text}], reasoning_effort='none', max_tokens=3000, **more)))
    r = c.getresponse()
    if cut:
        r.read(cut)
        c.close()
        r.close()
        return r.status, ''
    return r.status, r.read().decode()


def says(got):
    return json.loads(got[1])['choices'][0]['message']['content'] if got[0] == 200 else got


real_sleep = time.sleep
fast = types.ModuleType('time')
fast.__dict__.update(time.__dict__, sleep=lambda s: real_sleep(min(s, 0.2)))
serve.time = fast

e, port = server()
check('an answer', says(ask(port, 'hi !one')) == 'ok one')
got = ask(port, 'hi !fail')
check('an engine error is told, status 503', got[0] == 503 and 'a token failed' in got[1] and 'again' in got[1], got)
check('the next request starts the engine again', says(ask(port, 'hi !two')) == 'ok two')
got = ask(port, 'hi !dieslow', stream=True)
check('an engine that ends in the middle of a stream: an error event', got[0] == 200 and 'event: error' in got[1], got)
check('and again it recovers', says(ask(port, 'hi !three')) == 'ok three')
got = ask(port, '!loop')
check('an answer that repeats itself is ended', got[0] == 200 and len(says(got)) < 1000, got)
check('the engine stays usable after that', says(ask(port, '!four')) == 'ok four')
ask(port, '!slow', cut=200, stream=True)
t = time.time()
check('a client that goes away frees the engine', says(ask(port, '!five')) == 'ok five' and time.time() - t < 5)
try:
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=0.3)
    c.request('POST', '/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': '!slow'}], 'reasoning_effort': 'none', 'max_tokens': 3000}))
    c.getresponse()
except TimeoutError:
    c.close()
t = time.time()
check('also one that did not stream', says(ask(port, '!again')) == 'ok again' and time.time() - t < 3, time.time() - t)
rs = {}
ts = [threading.Thread(target=lambda k: rs.__setitem__(k, says(ask(port, f'!{k}'))), args=(f'q{k}',)) for k in range(6)]
[x.start() for x in ts]
[x.join() for x in ts]
check('6 requests at once: each its own answer', all(rs[k] == 'ok ' + k for k in rs) and len(rs) == 6, rs)
serve.Engine.SLICE = {'progress': 0.1, 'token': 0.1}
want, done = ' '.join(map(str, range(900))), []
ts = [threading.Thread(target=lambda: done.append(('long', says(ask(port, '!long'))))), threading.Thread(target=lambda: done.append(('long', says(ask(port, '!long'))))),
      threading.Thread(target=lambda: (real_sleep(0.05), done.append(('short', says(ask(port, '!eight'))))))]
[x.start() for x in ts]
[x.join() for x in ts]
check('two long answers taking turns come out whole', [x[1] for x in done if x[0] == 'long'] == [want] * 2, [(x[0], len(x[1])) for x in done])
got = ask(port, 'x' * 5000)
check('too long: status 400 and the size', got[0] == 400 and 'context' in got[1], got)
check('an unknown path: status 404', ask(port, 'x', path='/v1/none')[0] == 404)
c = http.client.HTTPConnection('127.0.0.1', port)
c.request('POST', '/v1/chat/completions', 'no json')
check('not JSON: status 400', c.getresponse().status == 400)
c = http.client.HTTPConnection('127.0.0.1', port)
c.request('POST', '/v1/chat/completions', '{}', {'Origin': 'https://example.com'})
check('a web page is refused', c.getresponse().status == 403)
e.p.kill()
e.p.wait()
check('killed while idle: starts again', says(ask(port, '!six')) == 'ok six')
got = ask(port, '!die')
check('the 4th error within an hour: stays off', got[0] == 503)
got = ask(port, '!seven')
check('and says so', got[0] == 503 and 'stays off' in got[1], got)
c = http.client.HTTPConnection('127.0.0.1', port)
c.request('GET', '/health')
r = c.getresponse()
check('/health is 503 with the reason', r.status == 503 and 'stays off' in r.read().decode())

e, port = server()
check('a new server answers', says(ask(port, '!one')) == 'ok one')
resets.add('Kernel_1.gpuRestart')
time.sleep(0.6)
got = ask(port, '!two')
check('after a GPU reset the engine is not started again', got[0] == 503 and 'reset the GPU' in got[1] and e.p.poll() is not None, got)

serve.ID.clear()
resets.clear()
e, port = server()
serve.SWITCH.update({259: 'reasoning', 260: 'text', 261: 'call', 262: 'text'})
m = json.loads(ask(port, '!think')[1])['choices'][0]['message']
check('thinking and text are kept apart', m['content'] == 'Here' and m.get('reasoning_content', m.get('reasoning')) == 'hm', m)
serve.SWITCH.clear()
serve.SWITCH.update({257: 'none', 258: 'none', 260: 'text', 262: 'reasoning', 261: 'call'})
serve.ID['<|message_model|>'] = 257
was, serve.CALL, serve.END_CALL = (serve.CALL, serve.END_CALL), 261, 258
m = json.loads(ask(port, '!marks', tools=[{'type': 'function', 'function': {'name': 'read', 'parameters': {}}}])[1])['choices'][0]['message']
f = (m.get('tool_calls') or [{'function': {}}])[0]['function']
check('an answer of several messages', m['content'] == 'Here:' and m.get('reasoning_content', m.get('reasoning')) == 'hm,' and f.get('name') == 'read' and json.loads(f['arguments']) == {'n': 3}, m)
serve.CALL, serve.END_CALL = was
serve.ID.clear()

calls = '<function=read>\n<parameter=path>\na.txt\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>'
tools = [{'type': 'function', 'function': {'name': 'read', 'parameters': {'properties': {'path': {'type': 'string'}, 'n': {'type': 'integer'}}}}}]
try:
    c = serve.parse_call(calls, tools)
    check('a tool call is read, numbers as numbers', c['name'] == 'read' and c['args'] == {'path': 'a.txt', 'n': 3}, c)
except Exception as x:
    check('a tool call is read', False, repr(x))
check('text is no loop', not serve.looping(list(range(300))) and serve.looping([1, 2, 3] * 100))
print(f'{bad} failed' if bad else 'all passed')
sys.exit(bad > 0)
