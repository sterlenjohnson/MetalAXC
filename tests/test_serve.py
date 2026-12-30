#!/usr/bin/env python3
"""tools/serve.py against a stand-in engine: no model, no GPU, a few seconds."""
import http.client
import json
import os
import shutil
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


servers = []


def server(listen='127.0.0.1', allowed_host=None, listen_host=None):
    e = serve.Engine(os.path.join(here, 'fake_engine.py'), 'none', 4096, os.path.join(tmp, 'err'), 2)
    sv = serve.Server(e, 'qwen4exp', vocab, log, 'fake')
    allowed_host = serve.validate_allowed_host(allowed_host)
    lh = serve.validate_listen_address(listen_host or listen)
    h = serve.ThreadingHTTPServer((listen, 0), type('H', (serve.Handler,), {'sv': sv, 'listen_host': lh, 'allowed_host': allowed_host}))
    h.daemon_threads = True
    threading.Thread(target=h.serve_forever, daemon=True).start()
    e.start()
    servers.append((e, h))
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

# ---- network opt-ins ------------------------------------------------------------
check('listen default is loopback', serve.validate_server_options(serve.DEFAULT_LISTEN, None) == ('127.0.0.1', None))
check('a private listen address is accepted', serve.validate_server_options('192.168.65.2', 'host.docker.internal') == ('192.168.65.2', 'host.docker.internal'))
try:
    serve.validate_server_options('192.168.65.2', None)
    check('non-loopback listen requires an allowed Host', False)
except ValueError:
    check('non-loopback listen requires an allowed Host', True)
for unsafe in ('0.0.0.0', '::', '255.255.255.255', '224.0.0.1', '8.8.8.8', 'localhost'):
    try:
        serve.validate_listen_address(unsafe)
        check(f'reject unsafe listen address {unsafe}', False)
    except ValueError:
        check(f'reject unsafe listen address {unsafe}', True)
for bad_host in ('', 'host.docker.internal:8090', ' host.docker.internal', 'host.docker.internal\n',
                 '0.0.0.0', '8.8.8.8', '224.0.0.1', '-bad.local', 'a..b', 'host.docker.internal..', 'user@host'):
    try:
        serve.validate_allowed_host(bad_host)
        check(f'reject invalid allowed host {bad_host!r}', False)
    except ValueError:
        check(f'reject invalid allowed host {bad_host!r}', True)
check('single trailing dot allowed host normalized', serve.validate_allowed_host('host.docker.internal.') == 'host.docker.internal')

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

c = http.client.HTTPConnection('127.0.0.1', port)
c.request('GET', '/health', headers={'Host': 'host.docker.internal'})
check('default Host refuses a container name', c.getresponse().status == 403)
c.close()

_, allowed_port = server(allowed_host='host.docker.internal')
c = http.client.HTTPConnection('127.0.0.1', allowed_port)
c.request('GET', '/health', headers={'Host': f'host.docker.internal:{allowed_port}'})
check('opted-in Host succeeds', c.getresponse().status == 200)
c.close()

c = http.client.HTTPConnection('127.0.0.1', allowed_port)
c.request('GET', '/health', headers={'Host': 'host.docker.internal', 'Origin': 'https://example.com'})
check('foreign Origin is refused with an opted-in Host', c.getresponse().status == 403)
c.close()
for origin in ('http://localhost:bad', 'http://evil@localhost', 'http://localhost/path',
               'http://localhost:', 'http://localhost?', 'http://localhost#'):
    c = http.client.HTTPConnection('127.0.0.1', allowed_port)
    c.request('GET', '/health', headers={'Host': f'host.docker.internal:{allowed_port}', 'Origin': origin})
    check(f'malformed local-looking Origin is refused: {origin}', c.getresponse().status == 403)
    c.close()
c = http.client.HTTPConnection('127.0.0.1', allowed_port)
c.request('GET', '/health', headers={'Host': f'host.docker.internal:{allowed_port}', 'Origin': 'http://localhost:8090'})
check('a well-formed local Origin remains allowed', c.getresponse().status == 200)
c.close()

_, private_port = server(allowed_host='host.docker.internal', listen_host='192.168.65.2')
c = http.client.HTTPConnection('127.0.0.1', private_port)
c.request('GET', '/health', headers={'Host': f'192.168.65.2:{private_port}'})
check('bound private listen IP is accepted as Host', c.getresponse().status == 200)
c.close()
c = http.client.HTTPConnection('127.0.0.1', private_port)
c.request('GET', '/health', headers={'Host': f'192.168.65.2:{private_port}', 'Origin': 'https://example.com'})
check('foreign Origin is still refused on bound private listen IP', c.getresponse().status == 403)
c.close()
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

# ---- regressions & new API checks ----
# 1. Ollama -nothink disables thinking
ol = serve.from_ollama({'model': 'fake-nothink', 'messages': [{'role': 'user', 'content': 'hi'}], 'options': {}}, True)
check('ollama -nothink disables thinking', ol['effort'] == 'off', ol['effort'])

# 2. Gemma 4 explicit thinking enable
was_eff = serve.EFFORT
serve.EFFORT = 'off'
check('gemma4 anthropic thinking enabled', serve.from_anthropic({'messages': [{'role': 'user', 'content': 'hi'}], 'thinking': {'type': 'enabled'}})['effort'] == 'high')
check('gemma4 ollama think true', serve.from_ollama({'messages': [{'role': 'user', 'content': 'hi'}], 'think': True}, True)['effort'] == 'high')
check('gemma4 openai enable_thinking true', serve.from_openai({'messages': [{'role': 'user', 'content': 'hi'}], 'chat_template_kwargs': {'enable_thinking': True}})['effort'] == 'high')
serve.EFFORT = was_eff

# 3. gemma_tool without parameters.type and gemma_args with whitespace after :
serve.ID.update({'<|tool>': 300, '<tool|>': 301, '<|"|>': 302})
gt = ''.join(x for x in serve.gemma_tool({'name': 'f', 'description': 'd', 'parameters': {'properties': {'x': {'type': 'string'}}}}) if isinstance(x, str))
check('gemma_tool closes braces without parameters.type', gt.count('{') == gt.count('}'), gt)
ga = serve.gemma_args('a: <|"|>hi<|"|>, b: [1, 2]}')
check('gemma_args parses whitespace after colon', ga == {'a': 'hi', 'b': [1, 2]}, ga)

# 4. Pictures sentinel injection sanitized & non-WebP RIFF rejected
check('sentinel mark sanitized from user text', serve.Pictures.MARK not in serve.text_of('hi ' + serve.Pictures.MARK + 'a' * 64 + serve.Pictures.MARK))
tmp_pics = serve.Pictures(256, 256)
try:
    tmp_pics.add(b'RIFF\x00\x00\x00\x00AVI LIST')
    check('non-WebP RIFF rejected', False)
except serve.Bad:
    check('non-WebP RIFF rejected', True)
tmp_pics.dir.cleanup()

# 5. HTTP Content-Length validation, chunked -> 411, malformed Host -> 403
c = http.client.HTTPConnection('127.0.0.1', port)
c.putrequest('POST', '/v1/chat/completions')
c.putheader('Content-Length', '-5')
c.endheaders()
check('negative Content-Length refused', c.getresponse().status == 400)
c.close()

c = http.client.HTTPConnection('127.0.0.1', port)
c.putrequest('POST', '/v1/chat/completions')
c.putheader('Transfer-Encoding', 'chunked')
c.endheaders()
check('chunked without Content-Length returns 411', c.getresponse().status == 411)
c.close()

c = http.client.HTTPConnection('127.0.0.1', port)
c.putrequest('POST', '/v1/chat/completions')
c.putheader('Transfer-Encoding', 'chunked')
c.putheader('Content-Length', '2')
c.endheaders()
check('Transfer-Encoding with Content-Length returns 400', c.getresponse().status == 400)
c.close()

# Deeply nested gemma_args must not hit RecursionError
check('deeply nested gemma_args bounded', isinstance(serve.gemma_args('a:' + '{b:' * 500 + '1' + '}' * 500 + '}'), dict))

# Pinned picture must not be evicted by newer pictures
pin_pics = serve.Pictures(256, 256)
pin_pics.KEPT = 2
k0 = pin_pics.add(b'\x89PNG\r\n\x1a\n' + b'0' * 16).strip(serve.Pictures.MARK)
pin_pics.pin([k0])
for j in range(1, 5):
    pin_pics.add(b'\x89PNG\r\n\x1a\n' + bytes([j]) * 16)
check('pinned picture survives eviction', k0 in pin_pics.files and os.path.exists(pin_pics.files[k0]))
pin_pics.unpin([k0])
pin_pics.add(b'\x89PNG\r\n\x1a\n' + b'9' * 16)
check('unpinned picture is evicted', k0 not in pin_pics.files)
pin_pics.dir.cleanup()

c = http.client.HTTPConnection('127.0.0.1', port)
c.putrequest('POST', '/v1/chat/completions')
c.putheader('Content-Length', str(70 * 1024 * 1024))
c.endheaders()
check('oversized Content-Length returns 413', c.getresponse().status == 413)
c.close()

c = http.client.HTTPConnection('127.0.0.1', port)
c.request('GET', '/health', headers={'Host': '[bad'})
check('malformed Host refused with 403', c.getresponse().status == 403)
c.close()

# 6. Sampling parameter validation
for bad_body in ({'temperature': -1}, {'temperature': True}, {'top_p': 0}, {'top_p': 1.5}, {'top_p': True},
                 {'top_k': -1}, {'temperature': float('nan')},
                 {'temperature': float('inf')}, {'top_p': float('inf')}, {'top_k': 2**32},
                 {'seed': -1}, {'seed': 2**64}, {'top_k': 1.5}, {'seed': 1.5}):
    try:
        serve.request([serve.msg('user', 'hi')], bad_body, 'off', 10)
        check(f'reject invalid {bad_body}', False)
    except serve.Bad:
        check(f'reject invalid {bad_body}', True)

for bad_max in (1.5, True):
    try:
        serve.request([serve.msg('user', 'hi')], {}, 'off', bad_max)
        check(f'reject fractional max_tokens {bad_max}', False)
    except serve.Bad:
        check(f'reject fractional max_tokens {bad_max}', True)
req = serve.request([serve.msg('user', 'hi')], {'top_k': 1.0, 'seed': 2.0}, 'off', 3.0)
check('integer-valued floats accepted', req['top_k'] == 1 and req['seed'] == 2 and req['max'] == 3)

# 7. Responses API deep-copy isolation
class DummySv:
    def __init__(self):
        self.responses = {'r1': [serve.msg('user', 'hi'), serve.msg('assistant', 'yo', calls=[])]}
        self.resp_lock = threading.Lock()
ds = DummySv()
req_r, hist_r = serve.from_responses({'previous_response_id': 'r1', 'input': [{'type': 'function_call', 'call_id': 'c1', 'name': 'f', 'arguments': '{}'}]}, ds)
check('responses previous_response_id isolated', ds.responses['r1'][1]['calls'] == [], ds.responses['r1'])

# 8. FORMATS includes qwen3, inkling2, nemotron_h, nemotron_h_moe
for arch in ('qwen3', 'inkling2', 'nemotron_h', 'nemotron_h_moe'):
    check(f'FORMATS has {arch}', arch in serve.FORMATS)

# 8b. serve.py allows --draft for inkling2 and inkling2_loop
with open(os.path.join(here, '..', 'tools', 'serve.py')) as _sf:
    _serve_src = _sf.read()
check('serve.py accepts --draft for inkling2 and inkling2_loop',
      "'inkling2'" in _serve_src and "'inkling2_loop'" in _serve_src and
      "if arch not in ('qwen35', 'qwen35moe', 'qwen4exp', 'inkling2', 'inkling2_loop'):" in _serve_src)

# 9. streams, event by event
serve.ID.clear()
serve.SWITCH.clear()
serve.SWITCH.update({259: 'reasoning', 260: 'text', 261: 'call', 262: 'text'})


def lines_of(path, body):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    c.request('POST', path, json.dumps(dict(body, stream=True)))
    out = c.getresponse().read().decode().split('\n')
    c.close()
    return out


def anthropic(**more):
    """The data of every event, by its type; the text put together."""
    got = [json.loads(x[6:]) for x in lines_of('/v1/messages', dict({'messages': [{'role': 'user', 'content': '!one'}], 'max_tokens': 100}, **more))
           if x.startswith('data: ')]
    return {x['type']: x for x in got}, ''.join(x['delta'].get('text', '') for x in got if x['type'] == 'content_block_delta')


ev, text = anthropic()
check('anthropic message_start has the input tokens', ev['message_start']['message']['usage']['input_tokens'] > 0, ev)
check('anthropic: no stop sequence, end_turn', text == 'ok one' and ev['message_delta']['delta'] == {'stop_reason': 'end_turn', 'stop_sequence': None}, (text, ev))
ev, text = anthropic(stop_sequences=['zzz', 'one'])
check('anthropic: ended by a stop sequence, which is named', text.strip() == 'ok' and ev['message_delta']['delta'] == {'stop_reason': 'stop_sequence', 'stop_sequence': 'one'}, (text, ev))

# 10. Ollama streams say something while they wait
for path, body, piece in (('/api/chat', {'messages': [{'role': 'user', 'content': '!one'}]}, lambda x: x['message']['content']),
                          ('/api/generate', {'prompt': '!one'}, lambda x: x['response'])):
    rows = [json.loads(x) for x in lines_of(path, dict(body, think=False)) if x]
    check(f'{path}: an empty piece while the prompt is read', piece(rows[0]) == '' and rows[0]['done'] is False, rows[:2])
    check(f'{path}: the pieces are the answer, the last is done', ''.join(map(piece, rows)) == 'ok one' and [x['done'] for x in rows] == [False] * (len(rows) - 1) + [True], rows)
rows = list(serve.out_ollama(iter([('wait', 0, 0)]), {}, 'fake', True))
check('also in the queue', [(k, x['done']) for k, x in rows] == [(None, False)], rows)
mark = serve.Pictures.MARK
got = serve.from_responses({'instructions': 'a' + mark, 'input': 'b' + mark}, ds)[0]
check('no picture mark from instructions or input', mark not in str([m['content'] for m in got['messages']]), got)

# 11. Mistral 5: marks as their names, text as it is
class Plain:
    encode = staticmethod(lambda t: [t] if t else [])


was = dict(serve.ID), serve.CALL, serve.THINK, serve.END_THINK
serve.ID.clear()
serve.ID.update({x: x for x in serve.MISTRAL})
serve.CALL, serve.THINK, serve.END_THINK = '[TOOL_CALLS]', '[THINK]', '[/THINK]'
call = {'id': 'c1', 'name': 'read', 'args': {'path': 'a'}}
req = {'messages': [serve.msg('system', 'S'), serve.msg('user', 'A'), serve.msg('user', 'B'), serve.msg('assistant', 'C ', calls=[call]), serve.msg('tool', 'R'), serve.msg('user', 'D')],
       'tools': tools, 'effort': 'xhigh'}
ids, head = serve.render_mistral5(Plain, req, {})
got = ''.join(ids)
settings = '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]'
check('mistral 5: system text, tools and settings before the first question', got.startswith('<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function"') and f'[/AVAILABLE_TOOLS]{settings}[INST]A\n\nB[/INST]' in got, got)
check('mistral 5: a call and its result', '[/INST]C[TOOL_CALLS]read[ARGS]{"path": "a"}</s>[TOOL_RESULTS]R[/TOOL_RESULTS][INST]D[/INST]' in got and got.count('MODEL_SETTINGS') == 2 and head == [], got)
ids, head = serve.render_mistral5(Plain, {'messages': [serve.msg('user', 'A')], 'tools': [], 'effort': 'off'}, {})
check('mistral 5: without thinking the answer starts after a finished thought', ''.join(ids).startswith('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]A[/INST][THINK]') and head[-1] == '[/THINK]' and ids[-len(head):] == head, ids)
c = serve.parse_call('read[ARGS]{"path": "a", "n": 3}', tools)
check('mistral 5: a call is read, half of one is none', c['name'] == 'read' and c['args'] == {'path': 'a', 'n': 3} and serve.parse_call('read[ARGS]{"path": "a', tools) is None, c)
serve.ID.clear()
serve.ID.update(was[0])
serve.CALL, serve.THINK, serve.END_THINK = was[1:]

# Clean up test servers and temp directory
for eng, srv in servers:
    srv.shutdown()
    srv.server_close()
    eng.stop()
shutil.rmtree(tmp, ignore_errors=True)

print(f'{bad} failed' if bad else 'all passed')
sys.exit(bad > 0)
