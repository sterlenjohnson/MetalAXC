#!/usr/bin/env python3
"""test_pictures.py MODEL.gguf MMPROJ.gguf [--bin FILE] [--port N]

Starts serve.py with a picture encoder and asks about pictures and a video it draws itself,
over all four APIs, twice in a conversation and in changed order; about a sentence spoken by
macOS too if the model hears (Gemma 4 12B). Needs the graphics card
(make run-locked). Standard library only.
"""
import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zlib

a = argparse.ArgumentParser()
a.add_argument('model')
a.add_argument('mmproj')
a.add_argument('--bin', default=os.path.join(os.path.dirname(__file__), '..', 'build', 'metalaxc'))
a.add_argument('--port', type=int, default=8097)
o = a.parse_args()
with open(o.mmproj, 'rb') as f:
    kinds = f.read(1 << 16)
GEMMA, HEARS, FILMS = b'gemma4' in kinds, b'gemma4ua' in kinds, b'inkling2v' not in kinds
bad = 0


def check(what, ok, got=''):
    global bad
    bad += not ok
    print(('ok   ' if ok else 'BAD  ') + what + ('' if ok else f': {got!r}'), flush=True)


def png(w, h, at):
    rows = b''.join(b'\0' + b''.join(bytes(at(x, y)) for x in range(w)) for y in range(h))
    part = lambda k, d: struct.pack('>I', len(d)) + k + d + struct.pack('>I', zlib.crc32(k + d))
    return base64.b64encode(b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + part(b'IDAT', zlib.compress(rows)) + part(b'IEND', b'')).decode()


def mov(shots, w, h, fps):
    """A QuickTime film of PNG pictures (base64), each made a JPEG by macOS's sips."""
    box = lambda k, *d: struct.pack('>I', 8 + sum(map(len, d))) + k + b''.join(d)
    full = lambda k, *d: box(k, b'\0' * 4, *d)
    u = lambda *v: struct.pack(f'>{len(v)}I', *v)
    jpeg = {}
    with tempfile.TemporaryDirectory() as t:
        for x in set(shots):
            with open(t + '/a.png', 'wb') as f:
                f.write(base64.b64decode(x))
            subprocess.run(['sips', '-s', 'format', 'jpeg', t + '/a.png', '--out', t + '/a.jpg'], check=True, stdout=subprocess.DEVNULL)
            jpeg[x] = open(t + '/a.jpg', 'rb').read()
    data = [jpeg[x] for x in shots]
    n, unit = len(data), u(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
    head = box(b'ftyp', b'qt  ', u(0x200), b'qt  ')
    entry = box(b'jpeg', b'\0' * 6, struct.pack('>H', 1), u(0, 0, 0x200, 0x200), struct.pack('>HH', w, h), u(0x480000, 0x480000, 0), struct.pack('>H', 1), b'\4jpeg'.ljust(32, b'\0'), struct.pack('>Hh', 24, -1))
    table = box(b'stbl', full(b'stsd', u(1), entry), full(b'stts', u(1, n, 100)), full(b'stsc', u(1, 1, n, 1)), full(b'stsz', u(0, n, *map(len, data))), full(b'stco', u(1, len(head) + 8)))
    media = box(b'mdia', full(b'mdhd', u(0, 0, 100 * fps, 100 * n, 0)), full(b'hdlr', b'mhlrvide', b'\0' * 13),
                box(b'minf', box(b'vmhd', u(1, 0, 0)), box(b'dinf', full(b'dref', u(1), box(b'url ', u(1)))), table))
    track = box(b'trak', box(b'tkhd', u(15, 0, 0, 1, 0, 100 * n, 0, 0, 0, 0), unit, u(w << 16, h << 16)), media)
    movie = box(b'moov', full(b'mvhd', u(0, 0, 100 * fps, 100 * n, 0x10000, 0x1000000, 0, 0), unit, b'\0' * 24, u(2)), track)
    return base64.b64encode(head + box(b'mdat', *data) + movie).decode()


def post(path, body):
    r = urllib.request.Request(f'http://127.0.0.1:{o.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        return json.load(urllib.request.urlopen(r, timeout=300))
    except urllib.error.HTTPError as e:
        return {'status': e.code, 'text': e.read().decode()}


white, red, blue, green = (255, 255, 255), (220, 20, 20), (20, 40, 220), (10, 160, 40)
disc = png(384, 320, lambda x, y: red if (x - 190) ** 2 + (y - 160) ** 2 < 100 ** 2 else white)
sides = png(512, 256, lambda x, y: blue if x < 256 else green)
plain = png(384, 320, lambda x, y: green)
url = lambda d: {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + d}}
text = lambda t: {'type': 'text', 'text': t}


def chat(messages, **more):
    r = post('/v1/chat/completions', dict({'messages': messages, 'temperature': 0, 'max_tokens': 60, 'reasoning_effort': 'none'}, **more))
    return (r['choices'][0]['message']['content'], r['usage'], r) if 'choices' in r else ('', {}, r)


log = tempfile.NamedTemporaryFile()
p = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'serve.py'), o.model, '--mmproj', o.mmproj, '--ctx', '16384',
                      '--port', str(o.port), '--bin', o.bin, '--engine-log', log.name], stdout=subprocess.PIPE, text=True)
try:
    print(p.stdout.readline().strip())
    q1 = [url(disc), text('Which shape is this, and which colour has it? Answer in a few words.')]
    t1, u1, r = chat([{'role': 'user', 'content': q1}])
    check('OpenAI chat: a red circle', 'red' in t1.lower() and 'circle' in t1.lower(), t1 or r)
    talk = [{'role': 'user', 'content': q1}, {'role': 'assistant', 'content': t1}, {'role': 'user', 'content': 'And which colour is the background? One word.'}]
    t, u, r = chat(talk)
    check('second question about the same picture', 'white' in t.lower(), t or r)
    t, u, r = chat([{'role': 'user', 'content': [url(sides), text('Which colour is the left half, and which the right half? Answer: left, right.')]}])
    check('another picture in the same place', 0 <= t.lower().find('blue') < t.lower().find('green'), t or r)
    t, u, r = chat([{'role': 'user', 'content': [text('First picture:'), url(sides), text('Second picture:'), url(disc), text('Which of the two pictures shows a circle, the first or the second? One word.')]}])
    check('two pictures in one question', 'second' in t.lower() or t.strip(' .') == '2', t or r)
    r = post('/v1/messages', {'max_tokens': 60, 'temperature': 0, 'messages': [{'role': 'user', 'content': [
        {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': disc}}, text('Which shape is this? One word.')]}]})
    check('Anthropic', 'circle' in json.dumps(r.get('content')).lower(), r)
    r = post('/v1/responses', {'temperature': 0, 'reasoning': {'effort': 'none'}, 'max_output_tokens': 60, 'input': [{'role': 'user', 'content': [
        {'type': 'input_image', 'image_url': 'data:image/png;base64,' + disc}, {'type': 'input_text', 'text': 'Which shape is this? One word.'}]}]})
    check('Responses', 'circle' in json.dumps(r.get('output')).lower(), r.get('output') or r)
    r = post('/api/chat', {'stream': False, 'think': False, 'options': {'temperature': 0}, 'messages': [{'role': 'user', 'content': 'Which shape is this? One word.', 'images': [disc]}]})
    check('Ollama', 'circle' in json.dumps(r.get('message')).lower(), r)
    film = [{'role': 'user', 'content': [{'type': 'video_url', 'video_url': {'url': 'data:video/quicktime;base64,' + mov([disc] * 12 + [plain] * 12, 384, 320, 4)}},
                                         text('This video starts with a circle and ends with one plain colour. Which colour has the circle, and which is the colour at the end? Answer: circle, end.')]}]
    if FILMS:
        t, u, r = chat(film)
        check('a video: red, then green', 0 <= t.lower().find('red') < t.lower().find('green'), t or r)
        t, u, r = chat(film + [{'role': 'assistant', 'content': t}, {'role': 'user', 'content': 'At about which second does the picture change? Answer with the number only.'}])
        check('when it changes', any(x in t for x in ('2.', '3', '4' if GEMMA else '3')), t or r)   # at 3; Gemma 4 12B says 00:04
    else:
        t, u, r = chat(film)
        check('a video is refused', r.get('status') == 400, r)
    if HEARS:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(['say', '-o', d + '/a.wav', '--data-format=LEI16@22050', 'The meeting is on Friday at nine, and the password is pineapple.'], check=True)
            wav = base64.b64encode(open(d + '/a.wav', 'rb').read()).decode()
        heard = [{'role': 'user', 'content': [text('Write down what is said in this recording.'), {'type': 'input_audio', 'input_audio': {'data': wav, 'format': 'wav'}}]}]
        t, u, r = chat(heard)
        check('a spoken sentence', 'pineapple' in t.lower() and 'friday' in t.lower(), t or r)
        t, u, r = chat(heard + [{'role': 'assistant', 'content': t}, {'role': 'user', 'content': 'On which day is the meeting? One word.'}])
        check('a question about it', 'friday' in t.lower(), t or r)
        t, u, r = chat([{'role': 'user', 'content': [url(sides), {'type': 'input_audio', 'input_audio': {'data': wav, 'format': 'wav'}}, text('Which two colours are in the picture, and what is the password in the recording?')]}])
        check('a picture and a sound', all(x in t.lower() for x in ('blue', 'green', 'pineapple')), t or r)
    t, u, r = chat([{'role': 'user', 'content': 'What is the capital of France? One word.'}])
    check('text alone afterwards', 'paris' in t.lower(), t or r)
    for what, u in (('a web address', 'https://example.com/a.png'), ('broken base64', 'data:image/png;base64,@@'), ('no picture', 'data:image/png;base64,' + base64.b64encode(b'hello').decode()),
                    ('a cut-off file', 'data:image/png;base64,' + base64.b64encode(base64.b64decode(disc)[:40]).decode())):
        t, _, r = chat([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': u}}, text('?')]}])
        check(f'{what} is refused', r.get('status') == 400, r)
    t, u, r = chat([{'role': 'user', 'content': q1}])
    check('the same answer as at first', t == t1, t or r)
    t, u, r = chat([{'role': 'user', 'content': q1}])
    check('and once more', t == t1, t or r)
    n = open(log.name).read().count('vision: picture of')
    check('each picture was encoded once', n == 2 + (24 if GEMMA else 6 if FILMS else 0), n)   # 2 pictures; 12 frames in pairs, or 24 frames
finally:
    p.terminate()
    p.wait(30)
print('all passed' if not bad else f'{bad} BAD')
sys.exit(bad > 0)
