#!/usr/bin/env python3
"""serve.py MODEL.gguf [--port 8090] [--listen ADDRESS] [--allow-host NAME] [--ctx 131072] [--slots N] [--loops N] [--draft FILE] [--mmproj FILE] [--log FILE]

Qwen4, Qwen3.5 and its relatives (Ornith 1.5, Bonsai 2) or Nemotron Dory 2 on MetalAXC behind the APIs that apps already speak, on this machine only:

  OpenAI chat        POST /v1/chat/completions     base URL http://127.0.0.1:8090/v1
  OpenAI Responses   POST /v1/responses            the same base URL
  Anthropic          POST /v1/messages             base URL http://127.0.0.1:8090
  Ollama             POST /api/chat, /api/generate host     http://127.0.0.1:8090

One engine process, one request at a time. --slots N keeps N conversations in
VRAM (Qwen4), --ctx tokens each: a request that continues one of them only reads
its new tokens, and requests of several agents take turns. After an error the
engine is started again, at most 3 times an hour; after a GPU reset it is not.
By default this is a localhost-only service. --listen and --allow-host are
explicit opt-ins for a container client; --listen accepts only a concrete
private IPv4 address and a non-loopback address requires --allow-host.
--draft FILE: a DFlash 2 drafter made for the
model (Qwen4, Qwen3.5 family); the same answers, sooner. --mmproj FILE: the model's
picture encoder (Qwen3.5 family); requests can then hold pictures, as data, not as
web addresses. Any API key is accepted. Standard library only.
"""
import argparse
import base64
import binascii
import codecs
import collections
import copy
import hashlib
import ipaddress
import json
import math
import os
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MARKS = ('<|im_start|>', '<|im_end|>', '<|endoftext|>', '<think>', '</think>', '<tool_call>', '</tool_call>')
GEMMA = ('<|turn>', '<turn|>', '<eos>', '<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>')   # Gemma 4's marks for the same things
INKLING = ('<|message_user|>', '<|message_model|>', '<|message_system|>', '<|message_tool|>', '<|content_text|>', '<|content_image|>', '<|content_thinking|>',
           '<|content_xml|>', '<|content_invoke_tool_json|>', '<|end_message|>', '<|content_model_end_sampling|>')   # Inkling 2: an answer is several messages
MISTRAL = ('<s>', '</s>', '[INST]', '[/INST]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]',
           '[TOOL_RESULTS]', '[/TOOL_RESULTS]', '[TOOL_CALLS]', '[ARGS]', '[THINK]', '[/THINK]')   # Mistral 5: a call ends where the next one or the answer's end begins
IM_START = IM_END = END_TEXT = THINK = END_THINK = CALL = END_CALL = None   # their token ids: read_vocab
SEE = []    # ids of the marks before and after a picture
HEAR = []   # the same for a sound
ID = {}     # marks: text -> id
SWITCH = {}   # token of an answer -> what follows it: reasoning, text, a call or nothing to show (none)
ENDS = ()   # tokens that end an answer
EFFORT = 'high'   # for requests that name none
ARCH = ''   # current loaded architecture
KEEP_THINKING = False   # Qwen3.5 family: the model's template shows it the reasoning of all its turns (Ornith), not only after the last question


class Bad(Exception):
    """The request is wrong; the client gets this text with status 400."""


class Pictures:
    """The pictures, videos and sounds of the latest requests, as files for the engine. In the text of a
    message one is MARK + its hash + MARK; Engine.encode puts its tokens there."""
    MARK, KEPT = '\ue0fe', 64

    def __init__(self, most, video):
        self.video = video   # most tokens of a video
        self.most, self.dir, self.files, self.lock = most, tempfile.TemporaryDirectory(prefix='metalaxc-'), collections.OrderedDict(), threading.Lock()
        self.pinned = collections.Counter()
        self.cut = re.compile(f'{self.MARK}([0-9a-f]{{64}}){self.MARK}')

    def pin(self, keys):
        with self.lock:
            for k in keys:
                self.pinned[k] += 1

    def unpin(self, keys):
        with self.lock:
            for k in keys:
                if self.pinned[k] <= 1:
                    self.pinned.pop(k, None)
                else:
                    self.pinned[k] -= 1
            self._evict_locked()

    def _evict_locked(self):
        if len(self.files) <= self.KEPT:
            return
        for k in list(self.files):
            if len(self.files) <= self.KEPT:
                break
            if not self.pinned.get(k):
                path = self.files.pop(k)
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def add(self, data):
        end = ''
        if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
            end = '.wav'
        elif data.startswith((b'ID3', b'\xff\xfb', b'\xff\xf3', b'\xff\xf2')):
            end = '.mp3'
        elif data.startswith(b'fLaC'):
            end = '.flac'
        elif data[:4] == b'FORM' and data[8:12] in (b'AIFF', b'AIFC'):
            end = '.aiff'
        elif data[4:11] == b'ftypM4A':
            end = '.m4a'
        elif data[4:8] in (b'ftyp', b'moov', b'mdat', b'wide', b'free') and data[8:12] not in (b'heic', b'heix', b'mif1', b'msf1', b'avif'):
            end = '.mov' if data[4:12] != b'ftyp' + data[8:12] or data[8:12] == b'qt  ' else '.mp4'
        elif not data.startswith((b'\x89PNG', b'\xff\xd8\xff', b'GIF8', b'BM', b'II*\0', b'MM\0*')) and not (data[:4] == b'RIFF' and data[8:12] == b'WEBP') and data[4:8] != b'ftyp':
            raise Bad('not a file this server can read (pictures: PNG, JPEG, WebP, GIF, HEIC, TIFF or BMP; videos: MP4 or MOV; sound: WAV, MP3, M4A, FLAC or AIFF)')
        key = hashlib.sha256(data).hexdigest()
        dest = os.path.join(self.dir.name, key + end)
        with self.lock:
            present = key in self.files
            if present:
                self.files.move_to_end(key)
        if not present:
            tmp = f'{dest}.{threading.get_ident()}.tmp'
            try:
                with open(tmp, 'wb') as f:
                    f.write(data)
                os.replace(tmp, dest)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            with self.lock:
                self.files[key] = dest
                self.files.move_to_end(key)
                self._evict_locked()
        return self.MARK + key + self.MARK


PICTURES = None   # with --mmproj


def picture(src):
    """The mark of a picture given as a data: address or as base64."""
    if PICTURES is None:
        raise Bad('this model reads text only here, not images or sound')   # or it was started without --mmproj
    if not isinstance(src, str):
        raise Bad('a picture without data')
    if src.startswith('data:'):
        src = src.partition(',')[2]
    elif re.match('[a-z]+://', src[:16]):
        raise Bad('send the picture itself (a data: address), this server does not fetch from the web')
    try:
        try:
            raw = base64.b64decode(src, validate=True)
        except binascii.Error:
            raw = base64.b64decode(''.join(src.split()), validate=True)
        return PICTURES.add(raw)
    except binascii.Error:
        raise Bad('the picture is not valid base64') from None


# ---- the model file: token texts ---------------------------------------------
def read_vocab(path):
    """The architecture and the bytes of every token; sets the ids of the marks."""
    global IM_START, IM_END, END_TEXT, THINK, END_THINK, CALL, END_CALL, KEEP_THINKING, ENDS, EFFORT, ARCH
    ID.clear()
    SWITCH.clear()
    EFFORT = 'high'
    arch = items = None
    template = b''
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    max_str = 64 * 1024 * 1024
    max_arr = 16_000_000
    unpack_u32 = struct.Struct('<I').unpack
    unpack_u64 = struct.Struct('<Q').unpack
    unpack_arr = struct.Struct('<IQ').unpack

    with open(path, 'rb', buffering=1024 * 1024) as f:
        f_read = f.read
        f_seek = f.seek
        file_size = os.fstat(f.fileno()).st_size

        def read_exact(n):
            b = f_read(n)
            if len(b) != n:
                raise SystemExit('truncated GGUF header in ' + path)
            return b

        def string():
            n = unpack_u64(read_exact(8))[0]
            if n > max_str or n > file_size:
                raise SystemExit('oversized GGUF string in ' + path)
            return read_exact(n)

        def skip_string():
            n = unpack_u64(read_exact(8))[0]
            if n > max_str or n > file_size:
                raise SystemExit('oversized GGUF string in ' + path)
            if n <= 65536:
                if len(f_read(n)) != n:
                    raise SystemExit('truncated GGUF header in ' + path)
            else:
                f_seek(n, 1)

        def skip_val(k, depth=0):
            if depth > 16:
                raise SystemExit('deeply nested GGUF array in ' + path)
            if k == 8:
                skip_string()
            elif k == 9:
                it, cnt = unpack_arr(read_exact(12))
                if cnt > max_arr:
                    raise SystemExit('oversized GGUF array in ' + path)
                if it == 8:
                    for _ in range(cnt):
                        skip_string()
                elif it == 9:
                    for _ in range(cnt):
                        skip_val(9, depth + 1)
                elif it in size:
                    f_seek(size[it] * cnt, 1)
                else:
                    raise SystemExit(f'unknown GGUF array type {it} in {path}')
            elif k in size:
                f_seek(size[k], 1)
            else:
                raise SystemExit(f'unknown GGUF value type {k} in {path}')

        hdr = read_exact(24)
        if hdr[:4] != b'GGUF':
            raise SystemExit('not a GGUF file: ' + path)
        ver = unpack_u32(hdr[4:8])[0]
        if ver not in (2, 3):
            raise SystemExit(f'unsupported GGUF version {ver} in {path}')
        _, n_keys = struct.unpack('<QQ', hdr[8:24])
        if n_keys > 1_000_000:
            raise SystemExit('too many GGUF keys in ' + path)
        for _ in range(n_keys):
            key, kind = string(), unpack_u32(read_exact(4))[0]
            if kind == 8:
                if key == b'general.architecture':
                    arch = string().decode('utf8', 'replace')
                elif key == b'tokenizer.chat_template':
                    template = string()
                else:
                    skip_string()
            elif kind == 9:
                item, n = unpack_arr(read_exact(12))
                if n > max_arr:
                    raise SystemExit('oversized GGUF array in ' + path)
                if item == 8 and key == b'tokenizer.ggml.tokens':
                    items = [string().decode('utf8', 'replace') for _ in range(n)]
                elif item == 8:
                    for _ in range(n):
                        skip_string()
                elif item == 9:
                    for _ in range(n):
                        skip_val(9, 1)
                elif item in size:
                    f_seek(size[item] * n, 1)
                else:
                    raise SystemExit(f'unknown GGUF array type {item} in {path}')
            elif kind in size:
                f_seek(size[kind], 1)
            else:
                raise SystemExit(f'unknown GGUF value type {kind} in {path}')
    if items is None:
        raise SystemExit('no tokens in ' + path)
    ARCH = arch or ''
    KEEP_THINKING = b'<think>' in template and b'> ns.last_query_index' not in template
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    byte = {chr(b): b for b in plain}
    byte.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)})
    if arch not in FORMATS:
        raise SystemExit(f'no chat format for {arch} here, only for ' + ', '.join(FORMATS))
    gemma = arch == 'gemma4'
    if gemma:
        hex_tok = re.compile(r'<0x[0-9A-F]{2}>')
        out = [bytes([int(t[3:5], 16)]) if len(t) == 6 and hex_tok.fullmatch(t) else t.replace('\u2581', ' ').encode() for t in items]
    else:
        # C-speed GPT-2 byte-level decode via str.translate + latin1 encoding; non-alphabet codepoints map >0xFF and fall back to utf8.
        trans_map = {ord(c): b for c, b in byte.items()}
        for bad_c in range(256):
            if chr(bad_c) not in byte:
                trans_map[bad_c] = 0x100
        trans = str.maketrans(trans_map)
        out = []
        append = out.append
        for t in items:
            try:
                append(t.translate(trans).encode('latin1'))
            except UnicodeEncodeError:
                append(t.encode())
    ink = arch.startswith('inkling2')
    mistral = arch == 'nemochonk'
    marks = GEMMA if gemma else INKLING if ink else MISTRAL if mistral else MARKS
    more = ('<bos>', '<|think|>', '<|tool>', '<tool|>', '<|"|>', '<|tool_response>', '<tool_response|>') if gemma else ()
    see = ('<|image>', '<image|>') if gemma else ('<|content_image|>', '<|end_message|>') if ink else ('<|vision_start|>', '<|vision_end|>')
    hear = ('<|audio>', '<audio|>') if gemma else ()
    want = frozenset((*marks, *more, '<|endoftext|>', *see, *hear))
    where = {}
    for i, t in enumerate(items):
        if t in want:
            where[t] = i
    lacks = [t for t in marks + more if t not in where and t != '<|endoftext|>']
    if lacks:
        raise SystemExit(f'the vocabulary has no {lacks[0]}')
    ID.update({t: where[t] for t in marks + more + ('<|endoftext|>',) if t in where})
    if ink:
        CALL, END_CALL = where['<|content_invoke_tool_json|>'], where['<|end_message|>']
        ends = ('<|content_model_end_sampling|>', '<|endoftext|>')
        SWITCH.update({where['<|message_model|>']: 'none', where['<|end_message|>']: 'none', where['<|content_text|>']: 'text', where['<|content_thinking|>']: 'reasoning', CALL: 'call'})
    elif mistral:
        THINK, END_THINK, CALL, END_CALL = where['[THINK]'], where['[/THINK]'], where['[TOOL_CALLS]'], None
        ends = ('</s>',)
        SWITCH.update({THINK: 'reasoning', END_THINK: 'text', CALL: 'call'})
    else:
        IM_START, IM_END, END_TEXT, THINK, END_THINK, CALL, END_CALL = (where.get(t) for t in marks)
        ends = (*marks[1:3], '<|tool_response>')
        SWITCH.update({THINK: 'reasoning', END_THINK: 'text', CALL: 'call', END_CALL: 'text'})
    ENDS = tuple(where[t] for t in ends if t in where)
    if gemma:
        EFFORT = 'off'   # as in its template: it thinks when asked to
    SEE[:] = [where[t] for t in see if t in where]
    HEAR[:] = [where[t] for t in hear if t in where]
    return arch, out


_GPU_RESETS_CACHE = (None, frozenset())


def gpu_resets():
    global _GPU_RESETS_CACHE
    d = '/Library/Logs/DiagnosticReports'
    try:
        mtime = os.stat(d).st_mtime_ns
        if mtime == _GPU_RESETS_CACHE[0]:
            return set(_GPU_RESETS_CACHE[1])
        got = frozenset(f for f in os.listdir(d) if f.endswith('.gpuRestart'))
        _GPU_RESETS_CACHE = (mtime, got)
        return set(got)
    except OSError:
        return set()


class Turns:
    """A lock that is handed over in the order of asking."""

    def __init__(self):
        self.cv, self.queue = threading.Condition(), collections.deque()   # queue[0] has it

    def ask(self):
        me = object()
        with self.cv:
            self.queue.append(me)
        return me

    def wait(self, me, timeout=None):
        with self.cv:
            return self.cv.wait_for(lambda: self.queue[0] is me, timeout)

    def leave(self, me):
        with self.cv:
            if me in self.queue:
                self.queue.remove(me)
                self.cv.notify_all()

    def waiting(self):
        return len(self.queue) - 1


# ---- the engine process --------------------------------------------------------
class Engine:
    RETRIES, WINDOW = 3, 3600   # starts after an error, within so many seconds

    def __init__(self, binary, model, ctx, err_path, slots=1):
        self.cmd, self.ctx, self.err_path, self.slots = [binary, 'serve', model], ctx, err_path, slots
        self.turns = Turns()
        self.p, self.starts, self.started_once = None, [], False
        self.down = None   # why the engine stays off
        self.ids = collections.OrderedDict()   # text -> token ids
        self.ids_bytes = 0
        self.resets = gpu_resets()
        threading.Thread(target=self.watch, daemon=True).start()

    def start(self):
        """Loads the model unless it is loaded; the caller has the turn."""
        if self.down:
            raise RuntimeError(self.down)
        if self.p is not None and self.p.poll() is None:
            return
        now = time.time()
        self.starts = [t for t in self.starts if now - t < self.WINDOW]
        if len(self.starts) > self.RETRIES:
            self.down = f'the engine failed {len(self.starts)} times within an hour and stays off. See {self.err_path}, then start serve.py again'
            raise RuntimeError(self.down)
        if self.started_once:
            n_try = max(len(self.starts), 1)
            print(f'serve: starting the engine again ({n_try} of {self.RETRIES})', file=sys.stderr, flush=True)
            time.sleep(15 * n_try)   # its memory goes back, and watch() hears of a GPU reset
            if self.down:
                raise RuntimeError(self.down)
        self.starts.append(time.time())
        self.started_once = True
        with open(self.err_path, 'a') as err_f:
            self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
                                      env=dict(os.environ, SG_CTX=str(self.ctx), SG_SLOTS=str(self.slots)))
        ctx = int(self.read('READY')[1])
        if ctx < self.ctx:
            print(f'serve: {ctx} tokens per conversation, more do not fit in VRAM', file=sys.stderr, flush=True)
            self.ctx = ctx

    def watch(self):
        """At the first GPU reset macOS reports the engine goes off for good: loading
        the model again on a GPU that hangs can take the Mac down."""
        while not self.down:
            time.sleep(1)
            if gpu_resets() - self.resets:
                self.down = 'macOS reset the GPU. The engine stays off, because loading it again could take the Mac down. Restart the Mac, then start serve.py again'
                print(f'serve: {self.down}', file=sys.stderr, flush=True)
                p = self.p
                if p is not None:
                    try:
                        p.kill()
                    except OSError:
                        pass

    def state(self):
        return 'off' if self.down else 'ready' if self.p is not None and self.p.poll() is None else 'not loaded'

    def stop(self):
        if self.p is not None:
            try:
                self.p.stdin.close()
                self.p.wait(20)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()
            self.p = None

    def send(self, data):
        try:
            self.p.stdin.write(data)
            self.p.stdin.flush()
        except OSError:
            self.fail(f'see {self.err_path}')

    def read(self, *kinds):
        line = self.p.stdout.readline().decode().split()
        if not line or line[0] == 'F' or line[0] not in kinds:
            self.fail(' '.join(line[1:] if line and line[0] == 'F' else line) or f'see {self.err_path}')
        return line

    def fail(self, why):
        p, self.p = self.p, None
        if p is not None:
            try:
                p.kill()
                p.wait()
            except OSError:
                pass
            for pipe in (p.stdin, p.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        time.sleep(1.5)   # a GPU reset shows up in watch()
        raise RuntimeError(self.down or f'the engine stopped ({why}). It starts again with the next request: send this one again')

    def picture(self, key):
        with PICTURES.lock:
            file = PICTURES.files.get(key)
        if file is None:
            raise Bad('too many pictures in one request')
        if file.endswith(('.mov', '.mp4')):
            self.send(f'M {PICTURES.video} {file}\n'.encode())
            at = self.read('M')[1:]
            if not at:
                raise Bad('a video cannot be read')
            if ARCH == 'gemma4':   # Gemma 4: single frames, each after its time
                return [t for k, s in enumerate(at) for t in (*self.encode(f'{" " if k else ""}{int(float(s)) // 60:02d}:{int(float(s)) % 60:02d} '), *self.rows(PICTURES.video, f'{key}@{k}', file))]
            return [t for k, s in enumerate(at) for t in (*self.encode(f'<{float(s):.1f} seconds>'), *self.rows(PICTURES.video, f'{key}@{k}', file))]
        if file.endswith(('.wav', '.mp3', '.flac', '.aiff', '.m4a')):
            return self.rows(0, key, file, HEAR)
        return self.rows(PICTURES.most, key, file)

    def rows(self, most, key, file, marks=SEE):
        if not marks:
            raise Bad('this model does not take sound')
        self.send(f'{"A" if marks is HEAR else "V"} {most} {key} {file}\n'.encode())
        first, w, h = map(int, self.read('S')[1:])
        if not first:
            raise Bad('a sound cannot be read, or this model takes none' if marks is HEAR else 'a picture cannot be read')
        return [marks[0], *range(first, first + w * h), marks[1]]

    def encode(self, text):
        if not text:
            return []
        if PICTURES is not None and PICTURES.MARK in text:
            return [t for i, part in enumerate(PICTURES.cut.split(text)) for t in (self.picture(part) if i % 2 else self.encode(part))]
        got = self.ids.get(text)
        if got is None:
            data = text.encode('utf8', 'replace')
            self.send(b'E %d\n' % len(data) + data)
            got = [int(x) for x in self.read('I')[2:]]
            if len(data) <= 4 * 1024 * 1024:   # do not bloat cache with multi-megabyte unique dumps
                self.ids[text] = got
                self.ids_bytes += len(text) + len(got) * 8
                while len(self.ids) > 4096 or self.ids_bytes > 64 * 1024 * 1024:
                    k, v = self.ids.popitem(last=False)
                    self.ids_bytes -= len(k) + len(v) * 8
        else:
            self.ids.move_to_end(text)
        return got

    SLICE = {'progress': 60, 'token': 20}   # seconds of reading or writing before another request gets its turn

    def share(self, me, ids, max_new, *how, seed):
        """generate() for the holder of turn `me[0]`. When other conversations wait it
        stops, lets them run and goes on where it was: there must be a slot for each."""
        out, first, spent = [], True, [0, 0]
        while True:
            it, cut, t = self.generate(ids if not out else ids + out, max_new and max_new - len(out), *how, seed + len(out)), False, time.time()
            try:
                for ev in it:
                    kind = ev[0]
                    if kind == 'end':
                        break
                    if kind == 'token':
                        out.append(ev[1])
                    if first or kind != 'start':
                        yield ev
                    first = False
                    if not cut and 0 < self.turns.waiting() < self.slots and kind in self.SLICE and time.time() - t > self.SLICE[kind]:
                        cut = True
                        self.send(b'X\n')
            finally:
                it.close()
            spent = [spent[0] + ev[4], spent[1] + ev[5]]
            why = 'stop' if out and out[-1] in ENDS else 'length' if max_new and len(out) >= max_new else ev[1]
            if not cut or why != 'cancel':
                yield 'end', why, ev[2], len(out), *spent
                return
            self.turns.leave(me[0])
            me[0] = self.turns.ask()
            while not self.turns.wait(me[0], 10):
                yield 'progress', len(ids)
            self.start()

    def generate(self, ids, max_new, temp, top_p, top_k, seed):
        """Yields ('start', n), ('progress', n), ('token', id), ('end', reason, pos, n, prompt_s, decode_s)."""
        self.send(('G %d %g %g %d %d %d %s\n' % (max_new, temp, top_p, top_k, seed, len(ids),
                                                  ' '.join(map(str, ids)))).encode())
        ended = False
        readline = self.p.stdout.readline
        try:
            while True:
                raw = readline()
                if len(raw) >= 3 and raw[0] == 84 and raw[1] == 32:   # b'T <id>\n' hot path
                    yield 'token', int(raw[2:])
                    continue
                r = raw.decode().split()
                if not r or r[0] == 'F' or r[0] not in ('R', 'P', 'T', 'D'):
                    self.fail(' '.join(r[1:] if r and r[0] == 'F' else r) or f'see {self.err_path}')
                if r[0] == 'T':
                    yield 'token', int(r[1])
                elif r[0] == 'D':
                    ended = True
                    yield 'end', r[1], int(r[2]), int(r[3]), float(r[4]), float(r[5])
                    return
                else:
                    if r[0] == 'R':
                        self.slot = int(r[3]) if len(r) > 3 else 0
                    yield ('start' if r[0] == 'R' else 'progress'), int(r[1])
        finally:
            if not ended and self.p is not None:   # the client went away
                self.send(b'X\n')
                while self.read('R', 'P', 'T', 'D')[0] != 'D':
                    pass


# ---- the chat format (the model's own template) ---------------------------------
TOOLS_HEAD = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
              'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
TOOLS_TAIL = '</tools>\n\nIf you choose to call a function, use exactly this format:\n'
TOOLS_FORM = ('\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n')


_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode


def dumps(x):
    return _JSON_ENCODE(x)


def call_text(name, args):
    return f'\n<function={name}>\n' + ''.join(
        f'<parameter={k}>\n{v if isinstance(v, str) else dumps(v)}\n</parameter>\n' for k, v in args.items()) + '</function>\n'


def turn_body_key(content, calls):
    return dumps([content.strip(), [[c['name'], c['args']] for c in calls]])


def turn_key(reasoning, content, calls):
    return (reasoning, turn_body_key(content, calls))


def lookup_said(said, reasoning, content, calls):
    body = turn_body_key(content, calls)
    raw = said.get((reasoning, body))
    if raw is None and not reasoning and (content.strip() or calls):
        raw = said.get((None, body))
    return raw


def order_tools(messages):
    """Tool results in the order of the calls they answer."""
    out, run, order = [], [], {}
    for m in messages + [None]:
        if m is not None and m['role'] == 'tool':
            run.append(m)
            continue
        if all(r.get('call_id') in order for r in run):
            run.sort(key=lambda r: order[r['call_id']])
        out += run
        run = []
        if m is not None:
            if m['role'] == 'assistant':
                order = {c['id']: i for i, c in enumerate(m['calls'])}
            out.append(m)
    return out


def render_qwen4(engine, req, said):
    enc = engine.encode
    ids = [IM_START] + enc(f'system\nReasoning effort is set to {req["effort"]}.' + ('\n\n' + TOOLS_HEAD if req['tools'] else ''))
    if req['tools']:
        ids += enc(''.join(dumps(t) + '\n' for t in req['tools']) + TOOLS_TAIL)
        ids += [CALL] + enc(TOOLS_FORM) + [END_CALL]
    ids += [IM_END] + enc('\n')
    for m in order_tools(req['messages']):
        ids += [IM_START]
        if m['role'] != 'assistant':
            ids += enc(m['role'] + '\n' + m['content'] + ('\n' if m['role'] == 'tool' else ''))
        else:
            ids += enc('assistant\n')
            reasoning = (m.get('reasoning') or '').strip()
            # the very tokens the model wrote, when this is an answer of ours
            raw = lookup_said(said, reasoning, m['content'], m['calls'])
            if raw is not None:
                ids += raw
            else:
                ids += [THINK] + enc(reasoning) + [END_THINK] + enc(m['content'].strip())
                for c in m['calls']:
                    ids += [CALL] + enc(call_text(c['name'], c['args'])) + [END_CALL]
        ids += [IM_END] + enc('\n')
    head = [THINK, END_THINK] if req['effort'] == 'off' else [THINK]
    return ids + [IM_START] + enc('assistant\n') + head, head


# Nemotron's template. Reasoning stays only in the turns after the last question.
DORY_CALLS = """

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


def jinja_str(v):
    return 'True' if v is True else 'False' if v is False else 'None' if v is None else str(v)


def extra_keys(d, handled):
    return ''.join(f'\n<{k}>{dumps(v) if isinstance(v, (dict, list)) else jinja_str(v)}</{k}>'
                   for k, v in d.items() if k not in handled) if isinstance(d, dict) else ''


def dory_tool(f):
    p = f.get('parameters')
    out = f'\n<function>\n<name>{f.get("name")}</name>'
    if f.get('description') is not None:
        out += f'\n<description>{f["description"].strip()}</description>'
    out += '\n<parameters>'
    for name, x in ((p.get('properties') or {}) if isinstance(p, dict) else {}).items():
        out += f'\n<parameter>\n<name>{name}</name>'
        if 'type' in x:
            out += f'\n<type>{jinja_str(x["type"])}</type>'
        if 'description' in x and x['description'] is not None:
            out += f'\n<description>{str(x["description"]).strip()}</description>'
        if 'enum' in x:
            out += f'\n<enum>{dumps(x["enum"])}</enum>'
        out += extra_keys(x, ('name', 'type', 'description', 'enum')) + '\n</parameter>'
    out += extra_keys(p, ('type', 'properties', 'required'))
    if isinstance(p, dict) and 'required' in p:
        out += f'\n<required>{dumps(p["required"])}</required>'
    return out + '\n</parameters>' + extra_keys(f, ('type', 'name', 'description', 'parameters')) + '\n</function>'


def call_rules(enc, text):
    """text, then how to write a call; the marks in it are tokens of their own."""
    a, b = DORY_CALLS.split('<tool_call>', 1)
    b, c = b.split('</tool_call>', 1)
    c, d = c.split('<tool_call></tool_call>', 1)
    return enc(text + a) + [CALL] + enc(b) + [END_CALL] + enc(c) + [CALL, END_CALL] + enc(d)


def render_dory2(engine, req, said):
    enc = engine.encode
    ms = order_tools(req['messages'])
    system = ''
    if ms[0]['role'] == 'system':
        system, ms = ms[0]['content'], ms[1:]
    ids = [IM_START]
    text = 'system\n' + system
    if req['tools']:
        text += ('\n\n' if system else '') + '# Tools\n\nYou have access to the following functions:\n\n<tools>'
        ids += call_rules(enc, text + ''.join(dory_tool(t['function']) for t in req['tools']) + '\n</tools>')
    else:
        ids += enc(text)
    ids += [IM_END] + enc('\n')
    last = max((i for i, m in enumerate(ms) if m['role'] == 'user'), default=-1)
    for i, m in enumerate(ms):
        if m['role'] == 'tool':
            first, end = i == 0 or ms[i - 1]['role'] != 'tool', i + 1 == len(ms) or ms[i + 1]['role'] != 'tool'
            ids += ([IM_START] if i > 0 and first else []) + enc(('user\n' if i > 0 and first else '') + '<tool_response>\n' + m['content'] + '\n</tool_response>\n')
            ids += [IM_END] + enc('\n') if end else []
            continue
        if m['role'] != 'assistant':
            text = m['content']
            if i == last and req['effort'] == 'low':
                text += '\n\n{reasoning effort: efficient}'
            ids += [IM_START] + enc(m['role'] + '\n' + text) + [IM_END] + enc('\n')
            continue
        ids += [IM_START] + enc('assistant\n')
        reasoning = (m.get('reasoning') or '').strip() if i >= last else ''
        raw = lookup_said(said, reasoning, m['content'], m['calls']) if i >= last else None
        if raw is not None:
            ids += raw
        else:
            text = m['content'].strip()
            ids += [THINK] + (enc('\n' + reasoning + '\n') if reasoning else []) + [END_THINK] + enc(text + ('\n' if m['calls'] else ''))
            for c in m['calls']:
                ids += [CALL] + enc(call_text(c['name'], c['args'])) + [END_CALL] + enc('\n')
        ids += [IM_END] + enc('\n')
    head = [THINK, END_THINK] if req['effort'] == 'off' else [THINK] + enc('\n')
    return ids + [IM_START] + enc('assistant\n') + head, head


def render_nemotron(engine, req, said):
    """Cascade 3 / Nemotron-H template: keeps reasoning in history, tool results use role 'tool'."""
    enc = engine.encode
    ms = order_tools(req['messages'])
    system = []
    while ms and ms[0]['role'] == 'system':
        system.append(ms.pop(0)['content'])
    system = '\n'.join(system)
    ids = []
    if system or req['tools']:
        ids = [IM_START]
        text = 'system\n' + system
        if req['tools']:
            text += ('\n\n' if system else '') + '# Tools\n\nYou have access to the following functions:\n\n<tools>'
            ids += call_rules(enc, text + ''.join(dory_tool(t['function']) for t in req['tools']) + '\n</tools>')
        else:
            ids += enc(text)
        ids += [IM_END] + enc('\n')
    for i, m in enumerate(ms):
        if m['role'] == 'tool':
            first, end = i == 0 or ms[i - 1]['role'] != 'tool', i + 1 == len(ms) or ms[i + 1]['role'] != 'tool'
            ids += ([IM_START] + enc('tool\n') if first else []) + enc('<tool_response>\n' + m['content'] + '\n</tool_response>\n')
            ids += [IM_END] + enc('\n') if end else []
            continue
        if m['role'] != 'assistant':
            ids += [IM_START] + enc(m['role'] + '\n' + m['content']) + [IM_END] + enc('\n')
            continue
        ids += [IM_START] + enc('assistant\n')
        reasoning = (m.get('reasoning') or '').strip()
        raw = lookup_said(said, reasoning, m['content'], m['calls'])
        if raw is not None:
            ids += raw
        else:
            text = m['content'].strip()
            ids += [THINK] + (enc(reasoning) if reasoning else []) + [END_THINK] + enc(text + ('\n' if m['calls'] else ''))
            for c in m['calls']:
                ids += [CALL] + enc(call_text(c['name'], c['args'])) + [END_CALL] + enc('\n')
        ids += [IM_END] + enc('\n')
    head = [THINK, END_THINK] if req['effort'] == 'off' else [THINK]
    return ids + [IM_START] + enc('assistant\n') + head, head


def render_qwen35(engine, req, said):
    enc = engine.encode
    ms = order_tools(req['messages'])
    system = []
    while ms and ms[0]['role'] == 'system':
        system.append(ms.pop(0)['content'].strip())
    system = '\n'.join(t for t in system if t)
    ids = []
    if req['tools']:
        text = 'system\n# Tools\n\nYou have access to the following functions:\n\n<tools>' + ''.join('\n' + dumps(t) for t in req['tools']) + '\n</tools>'
        ids = [IM_START] + call_rules(enc, text) + (enc('\n\n' + system) if system else []) + [IM_END] + enc('\n')
    elif system:
        ids = [IM_START] + enc('system\n' + system) + [IM_END] + enc('\n')
    last = max((i for i, m in enumerate(ms) if m['role'] == 'user'), default=-1)
    for i, m in enumerate(ms):
        if m['role'] == 'tool':
            first, end = i == 0 or ms[i - 1]['role'] != 'tool', i + 1 == len(ms) or ms[i + 1]['role'] != 'tool'
            ids += ([IM_START] + enc('user') if first else []) + enc('\n<tool_response>\n' + m['content'].strip() + '\n</tool_response>')
            ids += [IM_END] + enc('\n') if end else []
            continue
        if m['role'] != 'assistant':
            ids += [IM_START] + enc(m['role'] + '\n' + m['content'].strip()) + [IM_END] + enc('\n')
            continue
        ids += [IM_START] + enc('assistant\n')
        reasoning, text, raw, whole = (m.get('reasoning') or '').strip(), m['content'].strip(), None, KEEP_THINKING or i > last
        if whole:   # with its reasoning, and the very tokens the model wrote if it is an answer of ours
            raw = lookup_said(said, reasoning, m['content'], m['calls'])
        if raw is not None:
            ids += raw
        else:
            if whole:
                ids += [THINK] + enc('\n' + reasoning + '\n') + [END_THINK] + enc('\n\n')
            ids += enc(text) if text else []
            for k, c in enumerate(m['calls']):
                ids += (enc('\n' if k else '\n\n') if k or text else []) + [CALL] + enc(call_text(c['name'], c['args'])) + [END_CALL]
        ids += [IM_END] + enc('\n')
    head = [THINK] + enc('\n\n') + [END_THINK] + enc('\n\n') if req['effort'] == 'off' else [THINK] + enc('\n')
    return ids + [IM_START] + enc('assistant\n') + head, head


def gemma_value(v, quote=True):
    """A value in Gemma 4's own notation, as text and token ids."""
    q = ID['<|"|>']
    if v is None or isinstance(v, bool):
        return [{None: 'null', True: 'true', False: 'false'}[v]]
    if isinstance(v, str):
        return [q, v, q]
    if isinstance(v, dict):
        return ['{', *gemma_join([*([q, k, q] if quote else [k]), ':', *gemma_value(x, quote)] for k, x in by_key(v)), '}']
    if isinstance(v, (list, tuple)):
        return ['[', *gemma_join(gemma_value(x, quote) for x in v), ']']
    return [str(v)]


def by_key(d):
    return sorted(d.items(), key=lambda kv: kv[0].lower())


def gemma_join(items):
    return [p for i, x in enumerate(items) for p in ([','] if i else []) + list(x)]


def gemma_props(props, bare=False):
    q, out = ID['<|"|>'], []
    for k, v in by_key(props):
        if bare and k in ('description', 'type', 'properties', 'required', 'nullable') or not isinstance(v, dict):
            continue
        t = v.get('type')
        t = str(next((x for x in t if x != 'null'), 'string') if isinstance(t, list) else t or '').upper()
        has = [['description:', q, v['description'], q]] if v.get('description') else []
        if t == 'STRING' and v.get('enum'):
            has.append(['enum:', *gemma_value(v['enum'])])
        if t == 'ARRAY' and isinstance(v.get('items'), dict) and v['items']:
            one = []
            for name, x in by_key(v['items']):
                if x is None:
                    continue
                if name == 'properties':
                    one.append(['properties:{', *(gemma_props(x) if isinstance(x, dict) else []), '}'])
                elif name == 'required':
                    one.append(['required:[', *gemma_join([q, r, q] for r in x), ']'])
                elif name == 'type':
                    one.append(['type:', *gemma_value(x.upper() if isinstance(x, str) else [y.upper() for y in x])])
                else:
                    one.append([name + ':', *gemma_value(x)])
            has.append(['items:{', *gemma_join(one), '}'])
        if v.get('nullable'):
            has.append(['nullable:true'])
        if t == 'OBJECT':
            has.append(['properties:{', *(gemma_props(v['properties']) if isinstance(v.get('properties'), dict) else gemma_props(v, True)), '}'])
            if v.get('required'):
                has.append(['required:[', *gemma_join([q, r, q] for r in v['required']), ']'])
        out.append([k + ':{', *gemma_join(has + [['type:', q, t, q]]), '}'])
    return gemma_join(out)


def gemma_tool(f):
    q, p = ID['<|"|>'], f.get('parameters')
    out = ['declaration:' + f['name'] + '{description:', q, f.get('description') or '', q]
    if p:
        parts = []
        if p.get('properties'):
            parts.append(['properties:{', *gemma_props(p['properties']), '}'])
        if p.get('required'):
            parts.append(['required:[', *gemma_join([q, r, q] for r in p['required']), ']'])
        if p.get('type'):
            parts.append(['type:', q, p['type'].upper(), q])
        out += [',parameters:{', *gemma_join(parts), '}']
    return [ID['<|tool>'], *out, '}', ID['<tool|>']]


def render_gemma4(engine, req, said):
    q, ms, think = ID['<|"|>'], order_tools(req['messages']), req['effort'] != 'off'
    out = [ID['<bos>']]   # text and token ids; pieces of text that touch are one text for the tokenizer
    system = []
    while ms and ms[0]['role'] == 'system':
        system.append(ms.pop(0)['content'].strip())
    if think or req['tools'] or system:
        out += [IM_START, 'system\n', *([ID['<|think|>'], '\n'] if think else []), '\n'.join(t for t in system if t)]
        for t in req['tools']:
            out += gemma_tool(t['function'])
        out += [IM_END, '\n']
    last = max((i for i, m in enumerate(ms) if m['role'] == 'user'), default=-1)
    i, before, open_turn = 0, None, False
    while i < len(ms):
        m, k = ms[i], i + 1
        while k < len(ms) and ms[k]['role'] == 'tool':
            k += 1
        if m['role'] != 'assistant':
            text = [m['content'].strip()] if m['role'] != 'tool' else ['Result of a tool:\n' + m['content'].strip()]   # a result without its call
            out += [IM_START, ('user' if m['role'] == 'tool' else m['role']) + '\n', *text, IM_END, '\n']
            i, before, open_turn = i + 1, m['role'], False
            continue
        if before != 'assistant':
            out += [IM_START, 'model\n']
        reasoning, text, raw = (m.get('reasoning') or '').strip(), m['content'].strip(), None
        if i > last:   # its own tokens, if it is an answer of ours
            raw = lookup_said(said, reasoning, m['content'], m['calls'])
        if raw is not None:
            out += raw
            text = ''
        else:
            if reasoning and i > last:
                out += [THINK, 'thought\n' + reasoning + '\n', END_THINK]
            for c in m['calls']:
                out += [CALL, 'call:' + c['name'] + '{', *gemma_join([k2 + ':', *gemma_value(v, False)] for k2, v in by_key(c['args'])), '}', END_CALL]
        names = {c['id']: c['name'] for c in m['calls'] if c.get('id') is not None}
        answers = ms[i + 1:k] if m['calls'] else []
        for n, r in enumerate(answers):
            name = names.get(r.get('call_id')) or r.get('name') or (m['calls'][n]['name'] if n < len(m['calls']) else 'unknown')
            out += [ID['<|tool_response>'], 'response:' + name + '{value:', q, r['content'], q, '}', ID['<tool_response|>']]
        out.append(text)
        i, before = k if answers else i + 1, 'assistant'
        follows = next((x['role'] for x in ms[i:] if x['role'] != 'tool'), None)
        open_turn = bool(answers) and not text and follows is None
        if m['calls'] and not answers:
            out.append(ID['<|tool_response>'])
        elif not open_turn and not (follows == 'assistant'):
            out += [IM_END, '\n']
    head = [THINK, 'thought\n'] if think else [THINK, 'thought\n', END_THINK]
    if not open_turn:
        out += [IM_START, 'model\n']
        head = [] if think else head
    elif not think:
        head = []

    def ids(parts):
        done, buf = [], []
        for p in parts:
            if isinstance(p, str):
                if p:
                    buf.append(p)
                continue
            if buf:
                done.extend(engine.encode(''.join(buf)))
                buf.clear()
            done.append(p)
        if buf:
            done.extend(engine.encode(''.join(buf)))
        return done
    head = ids(head)
    return ids(out) + head, head


def render_inkling2(engine, req, said):
    enc, ms = engine.encode, order_tools(req['messages'])
    text, end = ID['<|content_text|>'], ID['<|end_message|>']
    short = {'ensure_ascii': False, 'separators': (',', ':')}
    ids, told = [], False
    if req['tools']:
        specs = [{'description': f.get('description') or '', 'name': f['name'], 'parameters': f.get('parameters') or {}, 'type': 'function'} for f in (t['function'] for t in req['tools'])]
        ids += [ID['<|message_system|>']] + enc('tool_declare') + [ID['<|content_xml|>']] + enc(json.dumps(specs, sort_keys=True, **short)) + [end]
    effort = [ID['<|message_system|>'], text] + enc('Thinking effort level: ' + {'off': '0', 'low': '0.2', 'high': '0.9', 'xhigh': '0.99'}[req['effort']]) + [end]
    names = {c['id']: c['name'] for m in ms for c in m.get('calls') or [] if c.get('id') is not None}
    last_calls = []
    tool_idx = 0
    for m in ms:
        if not told and m['role'] != 'system':
            ids, told = ids + effort, True
        if m['role'] != 'assistant':
            head = [ID[{'user': '<|message_user|>', 'system': '<|message_system|>', 'tool': '<|message_tool|>'}[m['role']]]]
            if m['role'] == 'tool':
                tname = names.get(m.get('call_id')) or m.get('name') or (last_calls[tool_idx]['name'] if tool_idx < len(last_calls) else '')
                tool_idx += 1
                head += enc(tname)
            parts = PICTURES.cut.split(m['content']) if PICTURES is not None else [m['content']]   # a picture is a message of its own
            for i, part in enumerate(parts):
                if i % 2:
                    ids += head + engine.picture(part)
                elif part or len(parts) == 1:
                    ids += head + [text] + enc(part) + [end]
            continue
        reasoning = (m.get('reasoning') or '').strip()
        raw = lookup_said(said, reasoning, m['content'], m['calls'])
        if raw is None:
            raw, me = [], [ID['<|message_model|>']]
            if reasoning:
                raw += me + [ID['<|content_thinking|>']] + enc(reasoning) + [end]
            if m['content'] or not (m['calls'] or reasoning):
                raw += me + [text] + enc(m['content']) + [end]
            for c in m['calls']:
                args = ','.join(json.dumps(k, ensure_ascii=False) + ':' + json.dumps(v, **short) for k, v in sorted(c['args'].items()))
                raw += me + enc(c['name']) + [CALL] + enc('{"name":' + json.dumps(c['name'], ensure_ascii=False) + ',"args":{' + args + '}}') + [end]
        ids += raw + [ID['<|content_model_end_sampling|>']]
        last_calls = m.get('calls') or []
        tool_idx = 0
    # its template lets it begin by itself, and then it thinks a little even at effort 0
    head = [] if req['effort'] != 'off' else [ID['<|message_model|>']] if req['tools'] else [ID['<|message_model|>'], text]
    return (ids if told else ids + effort) + head, head


def render_mistral5(engine, req, said):
    enc, ms = engine.encode, order_tools(req['messages'])

    def part(mark, text):
        return [ID['[' + mark + ']']] + enc(text) + [ID['[/' + mark + ']']]
    ids, first = [ID['<s>']], True
    for i, m in enumerate(ms):
        after = i > 0 and ms[i - 1]['role'] == m['role']
        end = i + 1 == len(ms) or ms[i + 1]['role'] != m['role']
        if m['role'] == 'system':
            ids += part('SYSTEM_PROMPT', m['content'])
        elif m['role'] == 'tool':
            ids += part('TOOL_RESULTS', m['content'])
        elif m['role'] == 'user':
            if first:
                first = False
                if req['tools']:
                    specs = [{'type': 'function', 'function': {'name': f['name'], 'description': f.get('description') or '', 'parameters': f.get('parameters') or {}}} for f in (t['function'] for t in req['tools'])]
                    ids += part('AVAILABLE_TOOLS', json.dumps(specs, ensure_ascii=False))
                ids += part('MODEL_SETTINGS', json.dumps({'reasoning_effort': {'off': 'low', 'low': 'low', 'high': 'high', 'xhigh': 'max'}[req['effort']]}))
            if after:
                continue   # went out with the first of them
            run = [m['content']]
            while i + len(run) < len(ms) and ms[i + len(run)]['role'] == 'user':
                run.append(ms[i + len(run)]['content'])
            ids += part('INST', '\n\n'.join(t for t in run if t))
        else:
            reasoning = (m.get('reasoning') or '').strip()
            raw = lookup_said(said, reasoning, m['content'], m['calls'])
            if raw is None:
                raw = part('THINK', reasoning) if reasoning else []
                raw += enc(m['content'] if reasoning else m['content'].rstrip(' '))
                for c in m['calls']:
                    raw += [CALL] + enc(c['name']) + [ID['[ARGS]']] + enc(json.dumps(c['args'], ensure_ascii=False))
            ids += raw + ([ID['</s>']] if end else [])
    # after an empty thought it often thinks aloud in the answer, after this one it answers
    head = [THINK] + enc('The request is clear. I will give the final answer now.') + [END_THINK] if req['effort'] == 'off' else []
    return ids + head, head


def gemma_args(text):
    """The arguments of a call in Gemma 4's notation: {key:<|"|>text<|"|>,n:3,list:[..]}"""
    at, Q, max_depth = 0, '<|"|>', 32

    def skip_ws():
        nonlocal at
        while at < len(text) and text[at] in ' \t\n\r':
            at += 1

    def value(ends, depth=0):
        nonlocal at
        skip_ws()
        if depth >= max_depth:
            at = len(text)
            return None
        if text.startswith(Q, at):
            end = text.find(Q, at + len(Q))
            end = len(text) if end < 0 else end
            v, at = text[at + len(Q):end], end + len(Q)
            return v
        if text[at:at + 1] == '{':
            at += 1
            return table(depth + 1)
        if text[at:at + 1] == '[':
            at += 1
            v = []
            while at < len(text) and text[at] != ']':
                v.append(value(',]', depth + 1))
                skip_ws()
                at += text[at:at + 1] == ','
            at += 1
            return v
        end = at
        while end < len(text) and text[end] not in ends:
            end += 1
        v, at = text[at:end].strip(), end
        try:
            return json.loads(v)
        except ValueError:
            return v

    def table(depth=0):
        nonlocal at
        v = {}
        if depth >= max_depth:
            at = len(text)
            return v
        while at < len(text) and text[at] != '}':
            skip_ws()
            if at >= len(text) or text[at] == '}':
                break
            if text.startswith(Q, at):
                k = value(':', depth + 1)
            else:
                end = text.find(':', at)
                if end < 0:
                    break
                k, at = text[at:end].strip(), end
            at += 1
            v[k] = value(',}', depth + 1)
            while at < len(text) and text[at] in ', \t\n\r':
                at += 1
        at += 1
        return v
    return table(0)


# architecture -> its format, model name (None: the file's), name for Ollama, temperature, top_p, top_k
FORMATS = {
    'qwen4exp': (render_qwen4, 'qwen4-35b-a3b', '35B', 0.7, 0.95, 20),
    'qwen3': (render_qwen35, None, '', 0.6, 0.95, 20),
    'qwen35': (render_qwen35, None, '', 0.6, 0.95, 20),
    'qwen35moe': (render_qwen35, None, '', 0.6, 0.95, 20),   # Qwen3.6 35B, the same format
    'gemma4': (render_gemma4, None, '', 1.0, 0.95, 64),
    'inkling2': (render_inkling2, None, '', 1.0, 1.0, 0),
    'inkling2_loop': (render_inkling2, None, '', 1.0, 1.0, 0),
    'nemochonk': (render_mistral5, None, '', 1.0, 1.0, 0),   # Mistral 5
    'dory2': (render_dory2, 'dory2-4b', '4B', 1.0, 0.95, 0),
    'nemotron_h': (render_nemotron, None, '', 0.6, 0.95, 0),
    'nemotron_h_moe': (render_nemotron, None, '', 0.6, 0.95, 0),
}


def looping(ids, n=256, period=8):
    """True when the last n tokens are one piece of at most `period` tokens over and over."""
    if len(ids) < n:
        return False
    t = ids[-n:]
    last = t[-1]
    return any(last == t[-1 - k] and t[k:] == t[:-k] for k in range(1, period + 1))


def parse_call(text, tools):
    if '[ARGS]' in ID:
        name, _, args = text.partition('[ARGS]')
        try:
            args = json.loads(args or '{}')
        except ValueError:
            return None
        return {'id': 'call_' + uuid.uuid4().hex[:24], 'name': name.strip(), 'args': args} if name.strip() and isinstance(args, dict) else None
    if '<|message_model|>' in ID:
        try:
            c = json.loads(text)
            if not isinstance(c, dict) or not isinstance(c.get('name'), str):
                return None
            args = c.get('args')
            return {'id': 'call_' + uuid.uuid4().hex[:24], 'name': c['name'], 'args': args if isinstance(args, dict) else {}}
        except (ValueError, KeyError, TypeError):
            return None
    m = re.match(r'\s*call:([^{\s]+)\{(.*)\}\s*$', text, re.S) if CALL == ID.get('<|tool_call>') else None
    if m is not None:
        return {'id': 'call_' + uuid.uuid4().hex[:24], 'name': m[1], 'args': gemma_args(m[2] + '}')}
    m = re.match(r'\s*<function=([^>\n]+)>\n?(.*?)(?:</function>)?\s*$', text, re.S)
    if m is None:
        return None
    name, props = m[1].strip(), {}
    for t in tools:
        if t['function'].get('name') == name:
            props = (t['function'].get('parameters') or {}).get('properties') or {}
    args = {}
    for k, v in re.findall(r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', m[2], re.S):
        kind = (props.get(k.strip()) or {}).get('type')
        if kind is not None and kind != 'string' and not (isinstance(kind, list) and 'string' in kind) or kind is None and k.strip() in props:
            try:
                v = json.loads(v)
            except ValueError:
                pass
        args[k.strip()] = v
    return {'id': 'call_' + uuid.uuid4().hex[:24], 'name': name, 'args': args}


class Server:
    def __init__(self, engine, arch, vocab, log, name):
        self.engine, self.arch, self.vocab, self.log, self.name = engine, arch, vocab, log, name
        self.format, _, self.size, self.temp, self.top_p, self.top_k = FORMATS[arch]
        self.said = collections.OrderedDict()      # an answer -> its tokens
        self.responses = collections.OrderedDict()  # Responses API: id -> messages so far
        self.resp_lock = threading.Lock()

    def remember(self, raw, reasoning, content, calls):
        body = turn_body_key(content, calls)
        for r in (reasoning.strip(), None):   # None: for clients that do not send the thinking back
            self.said[(r, body)] = raw
        while len(self.said) > 2048:
            self.said.popitem(last=False)

    def run(self, req, api):
        """Yields ('ready',), ('wait', n, total), ('reasoning', s), ('text', s), ('call', call), ('end', info)."""
        t_in = time.time()
        # one request at a time: clients give up when a queued one stays silent
        # (OpenCode after 300 s without response headers)
        me = [self.engine.turns.ask()]
        left = False
        pic_keys = [k for m in req['messages'] for k in (PICTURES.cut.findall(m.get('content') or '') if PICTURES is not None else ())]
        if PICTURES is not None and pic_keys:
            PICTURES.pin(pic_keys)
        try:
            while not self.engine.turns.wait(me[0], 10):
                yield 'wait', 0, 0
            self.engine.start()
            ids, head = self.format(self.engine, req, self.said)
            if len(ids) + 64 > self.engine.ctx:
                raise Bad(f'the request ({len(ids)} tokens) exceeds the available context size ({self.engine.ctx} tokens)')
            yield 'ready', len(ids)
            utf8 = codecs.getincrementaldecoder('utf8')('replace')
            mode = next((SWITCH[t] for t in reversed(head) if t in SWITCH), 'none' if 'none' in SWITCH.values() else 'text')
            title = ''   # Gemma 4 opens its thinking with this word
            said_parts = {'reasoning': [], 'text': []}
            head_len = len(head)
            raw, calls, call, held, start, n_think, stopped, matched_stop, clean = list(head), [], bytearray(), '', 0, 0, False, None, False
            stops = req['stop']
            keep = max(map(len, stops), default=1) - 1
            vocab = self.vocab
            it = self.engine.share(me, ids, req['max'], *(d if v is None else v for v, d in ((req['temp'], self.temp), (req['top_p'], self.top_p), (req['top_k'], self.top_k))), seed=req['seed'])
            end = None

            def say(piece, last=False):
                """The part of held + piece that can go out: no white space at the ends, no stop text."""
                nonlocal held, stopped, title, matched_stop
                held += piece
                if title and mode == 'reasoning':
                    if len(held) < len(title) and title.startswith(held) and not last:
                        return ''
                    held, title = held.removeprefix(title), ''
                if mode == 'text' and stops:
                    hits = [(i, s) for s in stops if (i := held.find(s)) >= 0]
                    if hits:
                        at, matched_stop = min(hits, key=lambda x: x[0])
                        held, stopped, last = held[:at], True, True
                if not said_parts[mode] and not stopped:
                    if stops and any(s.startswith(held) for s in stops if s) and not last:
                        return ''
                    held = held.lstrip()
                n = len(held.rstrip())
                if not last and mode == 'text':
                    n = min(n, len(held) - keep)
                out, held = held[:max(n, 0)], '' if last else held[max(n, 0):]
                if out:
                    said_parts[mode].append(out)
                return out
            try:
                for ev in it:
                    ev0 = ev[0]
                    if ev0 == 'token':
                        t = ev[1]
                        if t in ENDS:
                            continue
                        raw.append(t)
                        if len(raw) % 32 == 0 and len(raw) - head_len >= 256 and looping(raw[-256:]):
                            print('serve: the model repeats itself, answer ended', file=sys.stderr, flush=True)
                            if mode not in ('call', 'none'):
                                s = say(utf8.decode(b'', True), True)
                                if s:
                                    yield mode, s
                            stopped = True
                            break
                        n_think += mode == 'reasoning'
                        if mode == 'call' and t == (CALL if END_CALL is None else END_CALL):
                            c = parse_call(call.decode('utf8', 'replace'), req['tools'])
                            mode = 'text'
                            if c is not None:
                                calls.append(c)
                                yield 'call', c
                            else:   # not a call after all: show it
                                s = say((vocab[CALL] + bytes(call) + (b'' if END_CALL is None else vocab[END_CALL])).decode('utf8', 'replace'), True)
                                if s:
                                    yield mode, s
                                if stopped:
                                    break
                            mode = SWITCH[t]
                            call.clear()
                        elif t in SWITCH and mode != 'call':
                            s = say(utf8.decode(b'', True), True) if mode != 'none' else ''
                            if s:
                                yield mode, s
                            mode = SWITCH[t]
                            call.clear()
                            title = 'thought\n' if t == THINK and ID.get('<|channel>') == t else ''
                        elif mode == 'none':
                            pass
                        elif mode == 'call':
                            call.extend(vocab[t])
                        else:
                            tb = vocab[t]
                            piece = tb.decode('ascii') if not utf8.buffer and tb.isascii() else utf8.decode(tb)
                            s = say(piece)
                            if s:
                                yield mode, s
                            if stopped:
                                break
                    elif ev0 == 'end':
                        end = ev
                    else:
                        if ev0 == 'start':
                            start = ev[1]
                        yield 'wait', ev[1], len(ids)
                c = parse_call(call.decode('utf8', 'replace'), req['tools']) if mode == 'call' and END_CALL is None and end is not None and end[1] == 'stop' and not stopped else None
                if c is not None:
                    calls.append(c)
                    yield 'call', c
                elif mode == 'call' and call and not stopped:
                    mode = 'text'
                    s = say((vocab[CALL] + bytes(call)).decode('utf8', 'replace'), True)
                    if s:
                        yield mode, s
                    call.clear()
                elif mode not in ('call', 'none') and not stopped:
                    s = say(utf8.decode(b'', True), True)
                    if s:
                        yield mode, s
                clean = end is not None
            finally:
                it.close()
                if clean and (said_parts['reasoning'] or said_parts['text'] or calls):
                    self.remember(raw, ''.join(said_parts['reasoning']), ''.join(said_parts['text']), calls)
                self.engine.turns.leave(me[0])
                left = True
                e = end or ('end', 'stopped', 0, len(raw) - head_len, 0, 0)
                info = {'reason': 'calls' if calls and e[1] == 'stop' else 'stop' if stopped else e[1], 'prompt': len(ids),
                        'cached': start, 'out': e[3], 'thinking': n_think, 'prompt_s': e[4], 'decode_s': e[5], 'calls': len(calls),
                        'stop_sequence': matched_stop}
                if self.log:
                    row = dict(info, api=api, slot=getattr(self.engine, 'slot', 0), at=round(t_in, 2), wait_s=round(time.time() - t_in - e[4] - e[5], 2),
                               pp=round((len(ids) - start) / e[4], 1) if e[4] else None,
                               tg=round(e[3] / e[5], 1) if e[5] else None)
                    with open(self.log, 'a') as f:
                        f.write(json.dumps(row) + '\n')
            yield 'end', info
        finally:
            if not left:
                self.engine.turns.leave(me[0])
            if PICTURES is not None and pic_keys:
                PICTURES.unpin(pic_keys)


# ---- the APIs: request -> our form ----------------------------------------------
def plain(s):
    """A client's text without the character that marks our pictures."""
    return (s or '').replace(Pictures.MARK, '')


def text_of(content):
    if content is None:
        return ''
    if isinstance(content, str):
        return plain(content)
    out = ''
    for c in content:
        if isinstance(c, str):
            out += plain(c)
        elif c.get('type') in ('text', 'input_text', 'output_text'):
            out += plain(c.get('text'))
        elif c.get('type') in ('refusal',):
            out += plain(c.get('refusal'))
        elif c.get('type') in ('image_url', 'input_image'):   # OpenAI chat, Responses
            u = c.get('image_url')
            out += picture(u.get('url') if isinstance(u, dict) else u)
        elif c.get('type') in ('video_url', 'input_video'):
            u = c.get('video_url') or c.get('input_video') or c.get('data')
            out += picture((u.get('url') or u.get('data')) if isinstance(u, dict) else u)
        elif c.get('type') in ('input_audio', 'audio_url'):
            u = c.get('input_audio') or c.get('audio_url') or c.get('data')
            out += picture((u.get('data') or u.get('url')) if isinstance(u, dict) else u)
        elif c.get('type') == 'image':   # Anthropic
            u = c.get('source') or {}
            out += picture(u.get('data') if u.get('type') == 'base64' else u.get('url'))
        else:
            raise Bad(f'this server does not take {c.get("type")}, only text, pictures, videos and sound')
    return out


def args_of(a):
    if isinstance(a, str):
        try:
            a = json.loads(a or '{}')
        except ValueError:
            a = {'arguments': a}
    return a if isinstance(a, dict) else {'arguments': a}


def msg(role, content='', **more):
    if role == 'developer':
        role = 'system'
    if role not in ('system', 'user', 'assistant', 'tool'):
        raise Bad(f'unknown role {role}')
    return dict({'role': role, 'content': content}, **(dict({'calls': []}, **more) if role == 'assistant' else more))


def effort_of(e):
    return {None: EFFORT, 'none': 'off', 'off': 'off', 'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high'}.get(e, 'xhigh')


def effort_on(e):
    return effort_of(e) if e is not None else (EFFORT if EFFORT != 'off' else 'high')


def request(messages, body, effort, max_new, tools=(), stop=None, model=None):
    def num(key, default, kind=int):
        v = body.get(key)
        if v is None:
            return default
        if isinstance(v, bool) or (kind is int and isinstance(v, float) and not v.is_integer()):
            raise Bad(f'{key} must be an integer' if kind is int else f'{key} must be a number')
        try:
            x = kind(v)
        except (TypeError, ValueError, OverflowError):
            raise Bad(f'{key} must be a number')
        if kind is float and not math.isfinite(x):
            raise Bad(f'{key} must be finite')
        return x
    if not messages:
        raise Bad('no messages')
    mname = body.get('model') if model is None else model
    if str(mname).removesuffix(':latest').endswith('-nothink'):
        effort = 'off'
    temp = num('temperature', None, float)
    top_p = num('top_p', None, float)
    top_k = num('top_k', None, int)
    if isinstance(max_new, bool) or (isinstance(max_new, float) and not max_new.is_integer()):
        raise Bad('max_tokens must be an integer')
    try:
        max_i = int(max_new or 0)
    except (TypeError, ValueError, OverflowError):
        raise Bad('max_tokens must be an integer')
    if temp is not None and temp < 0:
        raise Bad('temperature must be >= 0')
    if top_p is not None and not (0 < top_p <= 1):
        raise Bad('top_p must be in (0, 1]')
    if top_k is not None and not (0 <= top_k <= 0xFFFFFFFF):
        raise Bad('top_k must be in [0, 2^32-1]')
    if not (0 <= max_i <= 0xFFFFFFFF):
        raise Bad('max_tokens must be in [0, 2^32-1]')
    seed = int(num('seed', time.time_ns() % 2**32))
    if not (0 <= seed <= 0xFFFFFFFFFFFFFFFF):
        raise Bad('seed must be in [0, 2^64-1]')
    stop = [stop] if isinstance(stop, str) else [s for s in stop or [] if s]
    return {'messages': messages, 'tools': list(tools), 'effort': effort, 'max': max_i, 'stop': stop,
            'temp': temp, 'top_p': top_p, 'top_k': top_k,   # None: the model's own
            'seed': seed}


def func_tools(tools):
    out = []
    for t in tools or []:
        if t.get('type', 'function') == 'function':
            f = t.get('function') or {k: v for k, v in t.items() if k in ('name', 'description', 'parameters')}
            out.append({'type': 'function', 'function': f})
    return out


def from_openai(b):
    ms = []
    for m in b.get('messages') or []:
        if m.get('role') == 'assistant':
            calls = [{'id': c.get('id'), 'name': c['function']['name'], 'args': args_of(c['function'].get('arguments'))}
                     for c in m.get('tool_calls') or []]
            ms.append(msg('assistant', text_of(m.get('content')), reasoning=m.get('reasoning_content') or m.get('reasoning'), calls=calls))
        elif m.get('role') == 'tool':
            ms.append(msg('tool', text_of(m.get('content')), call_id=m.get('tool_call_id')))
        else:
            ms.append(msg(m.get('role'), text_of(m.get('content'))))
    kw = b.get('chat_template_kwargs') or {}
    raw_eff = b.get('reasoning_effort') or kw.get('reasoning_effort')
    effort = effort_on(raw_eff) if kw.get('enable_thinking') is True else effort_of(raw_eff)
    if kw.get('enable_thinking') is False:
        effort = 'off'
    tools = [] if b.get('tool_choice') == 'none' else func_tools(b.get('tools'))
    return request(ms, b, effort, b.get('max_completion_tokens') or b.get('max_tokens'), tools, b.get('stop'))


def from_anthropic(b):
    ms = [msg('system', text_of(b['system']))] if b.get('system') else []
    for m in b.get('messages') or []:
        content = m.get('content')
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]
        text, think, calls = [], '', []
        for c in content or []:
            kind = c.get('type')
            if kind == 'tool_use':
                calls.append({'id': c.get('id'), 'name': c['name'], 'args': args_of(c.get('input'))})
            elif kind == 'thinking':
                think += c.get('thinking') or ''
            elif kind == 'redacted_thinking':
                pass
            elif kind == 'tool_result':
                ms.append(msg('tool', text_of(c.get('content')), call_id=c.get('tool_use_id')))
            else:
                text.append(c)
        if m.get('role') == 'assistant':
            ms.append(msg('assistant', text_of(text), reasoning=think, calls=calls))
        elif text:
            ms.append(msg(m.get('role'), text_of(text)))
    think = (b.get('thinking') or {}).get('type', 'disabled')
    raw_eff = (b.get('output_config') or {}).get('effort')
    effort = 'off' if think == 'disabled' else effort_on(raw_eff) if think == 'enabled' else effort_of(raw_eff)
    tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t.get('description', ''), 'parameters': t['input_schema']}}
             for t in b.get('tools') or [] if 'input_schema' in t]
    if (b.get('tool_choice') or {}).get('type') == 'none':
        tools = []
    return request(ms, b, effort, b.get('max_tokens'), tools, b.get('stop_sequences'))


def from_responses(b, server):
    ms = []
    if b.get('previous_response_id'):
        with server.resp_lock:
            prev = server.responses.get(b['previous_response_id'])
        if prev is None:
            raise Bad('previous_response_id is not known here (only the latest are kept)')
        ms = copy.deepcopy(prev)
    items = b.get('input') or []
    if isinstance(items, str):
        items = [{'role': 'user', 'content': items}]

    def turn():   # one assistant message for its reasoning, text and calls
        if not ms or ms[-1]['role'] != 'assistant':
            ms.append(msg('assistant', reasoning=''))
        return ms[-1]
    for i in items:
        kind = i.get('type', 'message')
        if kind == 'function_call':
            turn()['calls'].append({'id': i.get('call_id'), 'name': i['name'], 'args': args_of(i.get('arguments'))})
        elif kind == 'function_call_output':
            ms.append(msg('tool', text_of(i.get('output')), call_id=i.get('call_id')))
        elif kind == 'reasoning':
            t = turn()
            t['reasoning'] += ''.join(p.get('text') or '' for p in (i.get('content') or i.get('summary') or []))
        elif kind == 'message' and i.get('role') == 'assistant':
            turn()['content'] += text_of(i.get('content'))
        elif kind == 'message':
            ms.append(msg(i.get('role'), text_of(i.get('content'))))
        else:
            raise Bad(f'input items of type {kind} are not supported')
    history = ms
    if b.get('instructions'):
        ms = [msg('system', text_of(b['instructions']))] + ms
    tools = [] if b.get('tool_choice') == 'none' else func_tools(b.get('tools'))
    return request(ms, b, effort_of((b.get('reasoning') or {}).get('effort')), b.get('max_output_tokens'), tools), history


def from_ollama(b, chat):
    if chat:
        ms = []
        for m in b.get('messages') or []:
            seen = ''.join(picture(i) for i in m.get('images') or [])
            content = plain(m.get('content'))
            if m.get('role') == 'assistant':
                calls = [{'id': c.get('id'), 'name': c['function']['name'], 'args': args_of(c['function'].get('arguments'))}
                         for c in m.get('tool_calls') or []]
                ms.append(msg('assistant', content, reasoning=m.get('thinking'), calls=calls))
            elif m.get('role') == 'tool':
                ms.append(msg('tool', seen + content, call_id=m.get('tool_call_id'), name=m.get('tool_name')))
            else:
                ms.append(msg(m.get('role'), seen + content))
    else:
        seen = ''.join(picture(i) for i in b.get('images') or [])
        prompt = plain(b.get('prompt'))
        ms = ([msg('system', plain(b['system']))] if b.get('system') else []) + [msg('user', seen + prompt)]
    o = b.get('options') or {}
    think = b.get('think')
    if think is False:
        effort = 'off'
    elif think is True:
        effort = effort_on(None)
    else:
        effort = effort_of(think if isinstance(think, str) else None)
    n = o.get('num_predict')
    return request(ms, o, effort, n if n and n > 0 else 0, func_tools(b.get('tools')), o.get('stop'), model=b.get('model'))


# ---- the APIs: our events -> answer -----------------------------------------------
def rates(i):
    return {'prompt_n': i['prompt'] - i['cached'], 'cache_n': i['cached'], 'prompt_ms': round(i['prompt_s'] * 1e3, 1),
            'prompt_per_second': round((i['prompt'] - i['cached']) / i['prompt_s'], 1) if i['prompt_s'] else 0,
            'predicted_n': i['out'], 'predicted_ms': round(i['decode_s'] * 1e3, 1),
            'predicted_per_second': round(i['out'] / i['decode_s'], 1) if i['decode_s'] else 0}


def out_openai(events, body, name, stream=True):
    rid, made = 'chatcmpl-' + uuid.uuid4().hex, int(time.time())
    model_name = body.get('model') or name
    base = {'id': rid, 'created': made, 'model': model_name}
    chunk = lambda delta, fin=None: dict(base, object='chat.completion.chunk', choices=[{'index': 0, 'delta': delta, 'finish_reason': fin}])
    if stream:
        hdr = dumps(base)[:-1]
        pfx_text = f'data: {hdr}, "object": "chat.completion.chunk", "choices": [{{"index": 0, "delta": {{"content": '.encode()
        pfx_reas = f'data: {hdr}, "object": "chat.completion.chunk", "choices": [{{"index": 0, "delta": {{"reasoning_content": '.encode()
        sfx = b'}, "finish_reason": null}]}\n\n'
    text_parts, think_parts, calls, n = [], [], [], 0
    for e in events:
        if e[0] == 'text':
            text_parts.append(e[1])
            yield ('raw', pfx_text + _JSON_ENCODE(e[1]).encode() + sfx) if stream else ('tick', None)
        elif e[0] == 'reasoning':
            think_parts.append(e[1])
            yield ('raw', pfx_reas + _JSON_ENCODE(e[1]).encode() + sfx) if stream else ('tick', None)
        elif e[0] == 'ready':
            if stream:
                yield None, chunk({'role': 'assistant', 'content': ''})
        elif e[0] == 'call':
            c = {'id': e[1]['id'], 'type': 'function', 'function': {'name': e[1]['name'], 'arguments': dumps(e[1]['args'])}}
            calls.append(c)
            if stream:
                yield None, chunk({'tool_calls': [dict(c, index=n)]})
            n += 1
        elif e[0] == 'wait':
            yield 'wait', e
        else:
            i = e[1]
            fin = {'calls': 'tool_calls', 'length': 'length'}.get(i['reason'], 'stop')
            usage = {'prompt_tokens': i['prompt'], 'completion_tokens': i['out'], 'total_tokens': i['prompt'] + i['out'],
                     'prompt_tokens_details': {'cached_tokens': i['cached']}, 'completion_tokens_details': {'reasoning_tokens': i['thinking']}}
            if stream:
                yield None, chunk({}, fin)
                yield None, dict(base, object='chat.completion.chunk', choices=[], usage=usage, timings=rates(i))
            else:
                text, think = ''.join(text_parts), ''.join(think_parts)
                m = {'role': 'assistant', 'content': text or None}
                if think:
                    m['reasoning_content'] = think
                if calls:
                    m['tool_calls'] = calls
                yield 'full', dict(base, object='chat.completion', choices=[{'index': 0, 'message': m, 'finish_reason': fin}],
                                   usage=usage, timings=rates(i))


def out_anthropic(events, body, name, stream=True):
    base = {'id': 'msg_' + uuid.uuid4().hex, 'type': 'message', 'role': 'assistant', 'model': body.get('model') or name,
            'stop_reason': None, 'stop_sequence': None}
    blocks, block_parts, kind = [], [], None
    delta_pfx = b''

    def close():
        if kind in ('thinking', 'text'):
            blocks[-1][kind] = ''.join(block_parts)
            block_parts.clear()
        if not stream:
            return
        if kind == 'thinking':
            yield 'content_block_delta', {'index': len(blocks) - 1, 'delta': {'type': 'signature_delta', 'signature': 'local'}}
        if kind is not None:
            yield 'content_block_stop', {'index': len(blocks) - 1}
    for e in events:
        if e[0] == 'ready':
            if stream:
                in_tok = e[1] if len(e) > 1 else 0
                yield 'message_start', {'message': dict(base, content=[], usage={'input_tokens': in_tok, 'output_tokens': 0})}
        elif e[0] == 'wait':
            yield 'ping', {}
        elif e[0] in ('reasoning', 'text'):
            want = 'thinking' if e[0] == 'reasoning' else 'text'
            if kind != want:
                yield from close()
                kind = want
                blocks.append({'type': want, want: '', **({'signature': 'local'} if want == 'thinking' else {})})
                if stream:
                    idx = len(blocks) - 1
                    yield 'content_block_start', {'index': idx, 'content_block': dict(blocks[-1], **({'signature': ''} if want == 'thinking' else {}))}
                    delta_pfx = f'event: content_block_delta\ndata: {{"index": {idx}, "delta": {{"type": "{want}_delta", "{want}": '.encode()
            block_parts.append(e[1])
            yield ('raw', delta_pfx + _JSON_ENCODE(e[1]).encode() + b'}, "type": "content_block_delta"}\n\n') if stream else ('tick', None)
        elif e[0] == 'call':
            yield from close()
            kind = 'tool_use'
            blocks.append({'type': 'tool_use', 'id': 'toolu_' + e[1]['id'][5:], 'name': e[1]['name'], 'input': e[1]['args']})
            if stream:
                yield 'content_block_start', {'index': len(blocks) - 1, 'content_block': dict(blocks[-1], input={})}
                yield 'content_block_delta', {'index': len(blocks) - 1, 'delta': {'type': 'input_json_delta', 'partial_json': dumps(e[1]['args'])}}
        else:
            i = e[1]
            yield from close()
            stop_seq = i.get('stop_sequence')
            why = 'stop_sequence' if stop_seq is not None else {'calls': 'tool_use', 'length': 'max_tokens'}.get(i['reason'], 'end_turn')
            usage = {'input_tokens': i['prompt'] - i['cached'], 'cache_read_input_tokens': i['cached'], 'cache_creation_input_tokens': 0,
                     'output_tokens': i['out']}
            if stream:
                yield 'message_delta', {'delta': {'stop_reason': why, 'stop_sequence': stop_seq}, 'usage': usage}
                yield 'message_stop', {}
            else:
                yield 'full', dict(base, content=blocks, stop_reason=why, stop_sequence=stop_seq, usage=usage)


def out_responses(events, body, name, server, history, stream=True):
    rid = 'resp_' + uuid.uuid4().hex
    base = {'id': rid, 'object': 'response', 'created_at': int(time.time()), 'model': body.get('model') or name, 'error': None,
            'incomplete_details': None, 'instructions': body.get('instructions'), 'metadata': body.get('metadata') or {},
            'parallel_tool_calls': True, 'tools': body.get('tools') or [], 'tool_choice': body.get('tool_choice') or 'auto'}
    items, item_parts, kind, seq = [], [], None, 0
    text_parts = {'reasoning': [], 'text': []}
    calls = []
    delta_pfx = b''
    delta_sfx = b''

    def ev(t, **kw):
        nonlocal seq
        seq += 1
        return t, dict(kw, sequence_number=seq - 1)

    def close():
        at = len(items) - 1
        if kind is None:
            return
        it = items[at]
        if kind in ('reasoning', 'text'):
            part = it['content'][0]
            part['text'] = ''.join(item_parts)
            item_parts.clear()
            if stream:
                name_ = 'reasoning_text' if kind == 'reasoning' else 'output_text'
                yield ev(f'response.{name_}.done', item_id=it['id'], output_index=at, content_index=0, text=part['text'])
                yield ev('response.content_part.done', item_id=it['id'], output_index=at, content_index=0, part=part)
        it['status'] = 'completed'
        if stream:
            yield ev('response.output_item.done', output_index=at, item=it)
    for e in events:
        if e[0] == 'ready':
            if stream:
                yield ev('response.created', response=dict(base, status='in_progress', output=[], usage=None))
                yield ev('response.in_progress', response=dict(base, status='in_progress', output=[], usage=None))
        elif e[0] == 'wait':
            yield 'wait', e
        elif e[0] in ('reasoning', 'text'):
            if kind != e[0]:
                yield from close()
                kind = e[0]
                it = {'id': 'rs_' + uuid.uuid4().hex, 'type': 'reasoning', 'summary': []} if kind == 'reasoning' else \
                     {'id': 'msg_' + uuid.uuid4().hex, 'type': 'message', 'role': 'assistant'}
                items.append(dict(it, status='in_progress', content=[]))
                idx = len(items) - 1
                part = {'type': 'reasoning_text', 'text': ''} if kind == 'reasoning' else {'type': 'output_text', 'text': '', 'annotations': []}
                if stream:
                    yield ev('response.output_item.added', output_index=idx, item=dict(items[-1]))
                    yield ev('response.content_part.added', item_id=it['id'], output_index=idx, content_index=0, part=dict(part))
                    ev_name = 'response.reasoning_text.delta' if kind == 'reasoning' else 'response.output_text.delta'
                    delta_pfx = f'event: {ev_name}\ndata: {{"item_id": "{it["id"]}", "output_index": {idx}, "content_index": 0, "delta": '.encode()
                    delta_sfx = f', "type": "{ev_name}"}}\n\n'.encode()
                items[-1]['content'] = [part]
            item_parts.append(e[1])
            text_parts[kind].append(e[1])
            if stream:
                s_num = seq
                seq += 1
                yield 'raw', delta_pfx + _JSON_ENCODE(e[1]).encode() + f', "sequence_number": {s_num}'.encode() + delta_sfx
            else:
                yield 'tick', None
        elif e[0] == 'call':
            yield from close()
            kind = 'call'
            calls.append(e[1])
            it = {'id': 'fc_' + uuid.uuid4().hex, 'type': 'function_call', 'call_id': e[1]['id'], 'name': e[1]['name'],
                  'arguments': '', 'status': 'in_progress'}
            items.append(it)
            if stream:
                yield ev('response.output_item.added', output_index=len(items) - 1, item=dict(it))
            it['arguments'] = dumps(e[1]['args'])
            if stream:
                yield ev('response.function_call_arguments.delta', item_id=it['id'], output_index=len(items) - 1, delta=it['arguments'])
                yield ev('response.function_call_arguments.done', item_id=it['id'], output_index=len(items) - 1, arguments=it['arguments'])
        else:
            i = e[1]
            yield from close()
            cut = i['reason'] == 'length'
            usage = {'input_tokens': i['prompt'], 'input_tokens_details': {'cached_tokens': i['cached']}, 'output_tokens': i['out'],
                     'output_tokens_details': {'reasoning_tokens': i['thinking']}, 'total_tokens': i['prompt'] + i['out']}
            done = dict(base, status='incomplete' if cut else 'completed', output=items, usage=usage)
            if cut:
                done['incomplete_details'] = {'reason': 'max_output_tokens'}
            if body.get('store') is not False:
                with server.resp_lock:
                    server.responses[rid] = history + [msg('assistant', ''.join(text_parts['text']), reasoning=''.join(text_parts['reasoning']), calls=calls)]
                    while len(server.responses) > 64:
                        server.responses.popitem(last=False)
            if stream:
                yield ev('response.incomplete' if cut else 'response.completed', response=done)
            else:
                yield 'full', done


def out_ollama(events, body, name, chat, stream=True):
    model_name = body.get('model') or name
    ts_sec, ts_str = -1, ''

    def now_iso():
        nonlocal ts_sec, ts_str
        s = int(time.time())
        if s != ts_sec:
            ts_sec = s
            ts_str = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(s))
        return ts_str

    def row(piece=None, **kw):
        r = {'model': model_name, 'created_at': now_iso()}
        if chat:
            r['message'] = dict({'role': 'assistant', 'content': ''}, **(piece or {}))
        else:
            r['response'] = (piece or {}).get('content', '')
            if (piece or {}).get('thinking'):
                r['thinking'] = piece['thinking']
        return dict(r, **dict({'done': False}, **kw))
    text_parts, think_parts, calls = [], [], []
    for e in events:
        if e[0] == 'reasoning':
            think_parts.append(e[1])
            yield (None, row({'thinking': e[1]})) if stream else ('tick', None)
        elif e[0] == 'text':
            text_parts.append(e[1])
            yield (None, row({'content': e[1]})) if stream else ('tick', None)
        elif e[0] == 'call':
            c = {'function': {'name': e[1]['name'], 'arguments': e[1]['args']}}
            calls.append(c)
            if stream:
                yield None, row({'tool_calls': [c]})
        elif e[0] == 'wait':   # these lines have no comments: an empty piece tells the client we are alive
            yield (None, row()) if stream else ('wait', e)
        elif e[0] == 'end':
            i = e[1]
            ns = lambda s: int(s * 1e9)
            end = {'done': True, 'done_reason': 'length' if i['reason'] == 'length' else 'stop',
                   'total_duration': ns(i['prompt_s'] + i['decode_s']), 'load_duration': 0, 'prompt_eval_count': i['prompt'],
                   'prompt_eval_duration': ns(i['prompt_s']), 'eval_count': i['out'], 'eval_duration': ns(i['decode_s'])}
            if stream:
                yield None, row(**end)
            else:
                whole = {'content': ''.join(text_parts)}
                think = ''.join(think_parts)
                if think:
                    whole['thinking'] = think
                if calls:
                    whole['tool_calls'] = calls
                yield 'full', row(whole, **end)


# ---- HTTP -------------------------------------------------------------------------
DEFAULT_LISTEN = '127.0.0.1'
LOCAL = ('127.0.0.1', 'localhost', '::1')


def _is_private_or_loopback_ipv4(ip):
    """Whether an IP object is a concrete private or loopback IPv4 address."""
    return (ip.version == 4 and not ip.is_unspecified and not ip.is_multicast and
            not ip.is_reserved and not ip.is_link_local and (ip.is_loopback or ip.is_private))


def _strip_single_trailing_dot(name):
    return name[:-1] if name.endswith('.') else name


def validate_listen_address(address):
    """Return a safe, concrete IPv4 listen address.

    Binding to a wildcard or public address would silently change this server
    from a local service into a network service, so the opt-in address is
    limited to a specific private or loopback address.
    """
    try:
        ip = ipaddress.ip_address(address)
    except (TypeError, ValueError):
        raise ValueError('--listen must be a concrete private IPv4 address, not a hostname or wildcard') from None
    if not _is_private_or_loopback_ipv4(ip):
        raise ValueError('--listen must be a concrete private IPv4 address, not a wildcard, public, multicast or reserved address')
    return str(ip)


def validate_allowed_host(host):
    """Return a normalized request Host name, or None when it is unset."""
    if host is None:
        return None
    if not isinstance(host, str) or not host or host != host.strip() or ':' in host:
        raise ValueError('--allow-host must be a hostname without a port')
    if any(ord(c) < 33 or ord(c) > 126 for c in host):
        raise ValueError('--allow-host must be a hostname without whitespace or control characters')
    parsed = None
    try:
        parsed = urlsplit('//' + host)
        name = parsed.hostname
    except ValueError:
        name = None
    name = _strip_single_trailing_dot(name).lower() if name else None
    labels = name.split('.') if name else []
    if (not name or parsed is None or len(name) > 253 or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment or
            any(not label or len(label) > 63 or label[0] == '-' or label[-1] == '-' or not re.fullmatch(r'[A-Za-z0-9-]+', label)
                for label in labels)):
        raise ValueError('--allow-host must be a hostname without a port')
    try:
        host_ip = ipaddress.ip_address(name)
    except ValueError:
        host_ip = None
    if host_ip is not None and not _is_private_or_loopback_ipv4(host_ip):
        raise ValueError('--allow-host must not be a wildcard, public, multicast or reserved address')
    return name


def validate_server_options(listen, allowed_host):
    """Validate the network opt-ins before the model or engine is loaded."""
    listen = validate_listen_address(listen)
    allowed_host = validate_allowed_host(allowed_host)
    if not ipaddress.ip_address(listen).is_loopback and allowed_host is None:
        raise ValueError('--allow-host is required when --listen is not loopback')
    return listen, allowed_host


def request_host_name(host):
    """Extract a normalized name from an HTTP Host header."""
    try:
        parsed = urlsplit('//' + host)
        parsed.port  # Force malformed ports to fail rather than matching by name.
        name = parsed.hostname
    except (AttributeError, ValueError):
        raise ValueError('invalid Host') from None
    if not name or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        raise ValueError('invalid Host')
    return _strip_single_trailing_dot(name).lower()


def origin_allowed(origin):
    """Whether an Origin is empty or a well-formed local browser origin."""
    if not origin:
        return True
    if '?' in origin or '#' in origin:
        return False
    try:
        parsed = urlsplit(origin)
        port = parsed.port  # A malformed port must not hide behind a local hostname.
        name = parsed.hostname
    except (AttributeError, ValueError):
        return False
    hostport = parsed.netloc.rsplit(']', 1)[-1]
    if ':' in hostport and port is None:
        return False
    return (parsed.scheme in ('http', 'https') and name in LOCAL and
            not parsed.username and not parsed.password and not parsed.path and
            not parsed.query and not parsed.fragment)


class Handler(BaseHTTPRequestHandler):
    server_version = 'MetalAXC'
    timeout = 60
    disable_nagle_algorithm = True
    sv = None
    listen_host = DEFAULT_LISTEN
    allowed_host = None

    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def refuse(self, code, text):
        path = urlsplit(self.path).path
        kind = 'invalid_request_error' if code < 500 else 'api_error'
        if path.startswith('/api/'):
            self.reply(code, {'error': text})
        elif path.startswith('/v1/messages'):
            self.reply(code, {'type': 'error', 'error': {'type': kind, 'message': text}})
        else:
            self.reply(code, {'error': {'message': text, 'type': kind, 'code': code}})

    def allowed(self):
        """Web pages must not reach the model: Origin stays local; Host may be opted in."""
        origin, host = self.headers.get('Origin'), self.headers.get('Host') or ''
        try:
            host_name = request_host_name(host)
            host_ok = (host_name in LOCAL or
                       (self.listen_host is not None and host_name == self.listen_host) or
                       (self.allowed_host is not None and host_name == self.allowed_host))
            ok = origin_allowed(origin) and host_ok
        except ValueError:
            ok = False
        if not ok:
            self.refuse(403, 'only programs on this machine')
            return False
        return True

    def gone(self, poller=None):
        """The client has closed the connection."""
        try:
            if poller is None:
                poller = select.poll()
                poller.register(self.connection, select.POLLIN)
            return bool(poller.poll(0)) and not self.connection.recv(1, socket.MSG_PEEK)
        except (OSError, ValueError):
            return True

    def do_GET(self):
        if not self.allowed():
            return
        path, name, ctx = urlsplit(self.path).path.rstrip('/'), self.sv.name, self.sv.engine.ctx
        details = {'format': 'gguf', 'family': self.sv.arch, 'families': [self.sv.arch], 'parameter_size': self.sv.size, 'quantization_level': ''}
        listed = {'name': name, 'model': name, 'modified_at': '2026-12-23T00:00:00Z', 'size': 0, 'digest': '', 'details': details}
        if path in ('', '/health', '/v1/health'):
            state = self.sv.engine.state()
            self.reply(503 if state == 'off' else 200, {'status': 'ok' if state != 'off' else 'off', 'engine': state, 'why': self.sv.engine.down or '',
                                                        'context': ctx, 'conversations': self.sv.engine.slots})
        elif path == '/v1/models':
            self.reply(200, {'object': 'list', 'data': [{'id': n, 'object': 'model', 'created': 0, 'owned_by': 'local', 'type': 'model',
                                                         'display_name': n, 'context_length': ctx} for n in (name, name + '-nothink')], 'has_more': False})
        elif path == '/api/tags':
            self.reply(200, {'models': [listed, dict(listed, name=name + '-nothink', model=name + '-nothink')]})
        elif path == '/api/ps':
            self.reply(200, {'models': [dict(listed, context_length=ctx)]})
        elif path == '/api/version':
            self.reply(200, {'version': '0.12.0'})
        else:
            self.refuse(404, 'not found')

    def do_HEAD(self):
        if not self.allowed():
            return
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path.rstrip('/')
        sv, started = self.sv, False
        try:
            te = (self.headers.get('Transfer-Encoding') or '').lower()
            cl_hdr = self.headers.get('Content-Length')
            if te and cl_hdr is not None:
                return self.refuse(400, 'Transfer-Encoding and Content-Length cannot both be sent')
            if 'chunked' in te and cl_hdr is None:
                return self.refuse(411, 'Content-Length is required')
            try:
                cl = int(cl_hdr or 0)
            except ValueError:
                return self.refuse(400, 'invalid Content-Length')
            if cl < 0:
                return self.refuse(400, 'invalid Content-Length')
            if cl > 64 * 1024 * 1024:
                return self.refuse(413, 'request body too large')
            try:
                b = json.loads(self.rfile.read(cl) or b'{}')
                if not isinstance(b, dict):
                    raise ValueError
            except ValueError:
                raise Bad('the body is not a JSON object') from None
            stream, form = bool(b.get('stream')), 'sse'
            if path in ('/v1/chat/completions', '/chat/completions'):
                out = out_openai(sv.run(from_openai(b), 'openai'), b, sv.name, stream)
            elif path in ('/v1/responses', '/responses'):
                req, history = from_responses(b, sv)
                out = out_responses(sv.run(req, 'responses'), b, sv.name, sv, history, stream)
            elif path == '/v1/messages':
                out = out_anthropic(sv.run(from_anthropic(b), 'anthropic'), b, sv.name, stream)
            elif path == '/v1/messages/count_tokens':
                req_ct = from_anthropic(b)
                me = sv.engine.turns.ask()
                try:
                    sv.engine.turns.wait(me)
                    sv.engine.start()
                    return self.reply(200, {'input_tokens': len(sv.format(sv.engine, req_ct, sv.said)[0])})
                finally:
                    sv.engine.turns.leave(me)
            elif path in ('/api/chat', '/api/generate'):
                chat, form, stream = path == '/api/chat', 'lines', b.get('stream') is not False
                if not (b.get('messages') if chat else b.get('prompt')):   # Ollama: only load the model
                    return self.reply(200, {'model': sv.name, 'created_at': '2026-12-23T00:00:00Z', 'done': True, 'done_reason': 'load',
                                            **({'message': {'role': 'assistant', 'content': ''}} if chat else {'response': ''})})
                out = out_ollama(sv.run(from_ollama(b, chat), 'ollama'), b, sv.name, chat, stream)
            elif path == '/api/show':
                return self.reply(200, {'details': {'format': 'gguf', 'family': sv.arch, 'parameter_size': sv.size, 'quantization_level': ''},
                                        'model_info': {'general.architecture': sv.arch, sv.arch + '.context_length': sv.engine.ctx},
                                        'capabilities': ['completion', 'tools', 'thinking'] + (['vision'] if PICTURES else []), 'template': '', 'parameters': ''})
            else:
                return self.refuse(404, 'not found')
            poller = None
            last_poll = 0.0
            tick_n = 0
            if not stream:
                try:
                    poller = select.poll()
                    poller.register(self.connection, select.POLLIN)
                except (OSError, ValueError):
                    poller = None
            try:
                for kind, data in out:
                    if kind == 'full':
                        if not stream:
                            self.reply(200, data)
                        continue
                    if not stream:
                        tick_n += 1
                        if kind in ('wait', 'ping') or (tick_n & 15) == 0:
                            now_m = time.monotonic()
                            if kind in ('wait', 'ping') or now_m - last_poll >= 0.05:
                                last_poll = now_m
                                if self.gone(poller):
                                    raise BrokenPipeError
                        continue
                    if not started:   # only now: errors before this get their own status
                        started = True
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream' if form == 'sse' else 'application/x-ndjson')
                        self.send_header('Cache-Control', 'no-cache')
                        self.send_header('Connection', 'close')
                        self.end_headers()
                    if kind == 'raw':
                        self.wfile.write(data)
                        self.wfile.flush()
                        continue
                    if kind == 'wait':
                        line = f': reading the prompt, {data[1]} of {data[2]} tokens\n\n' if data[2] else ': waiting for another request\n\n'
                    elif form == 'lines':
                        line = dumps(data) + '\n'
                    elif kind is None:
                        line = f'data: {dumps(data)}\n\n'
                    else:
                        line = f'event: {kind}\ndata: {dumps(dict(data, type=kind))}\n\n'
                    self.wfile.write(line.encode())
                    self.wfile.flush()
                if started and path.endswith('/chat/completions'):
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
            finally:
                out.close()
                self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Bad as e:
            if not started:
                return self.refuse(400, str(e))
            err_kind = 'invalid_request_error'
            try:
                if form == 'lines':
                    msg_b = (dumps({'error': str(e)}) + '\n').encode()
                elif path.endswith('/chat/completions'):
                    msg_b = f'data: {dumps({"error": {"message": str(e), "type": err_kind, "code": 400}})}\n\n'.encode()
                else:
                    err = {'type': 'error', 'error': {'type': err_kind, 'message': str(e)}}
                    msg_b = f'event: error\ndata: {dumps(err)}\n\n'.encode()
                self.wfile.write(msg_b)
                self.wfile.flush()
            except OSError:
                self.close_connection = True
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            if started:
                raise
            self.refuse(400, f'the request is not in the expected form: {type(e).__name__} {e}')
        except RuntimeError as e:
            print(f'serve: {e}', file=sys.stderr, flush=True)
            if not started:
                return self.refuse(503, str(e))
            err = {'type': 'error', 'error': {'type': 'api_error', 'message': str(e)}}   # never a silent end
            try:
                self.wfile.write((f'event: error\ndata: {dumps(err)}\n\n' if form == 'sse' else dumps({'error': str(e)}) + '\n').encode())
                self.wfile.flush()
            except OSError:
                self.close_connection = True


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('model')
    a.add_argument('--port', type=int, default=8090)
    a.add_argument('--listen', default=DEFAULT_LISTEN, help='specific private IPv4 address to listen on; no wildcard addresses (default: 127.0.0.1)')
    a.add_argument('--allow-host', help='additional HTTP Host name for container clients; required with a non-loopback --listen')
    a.add_argument('--ctx', type=int, default=131072, help='tokens per conversation')
    a.add_argument('--slots', type=int, default=1, help='conversations kept at once (Qwen4), for several agents; slots x ctx <= 131072 fits in 8 GB')
    a.add_argument('--name', help='what the model is called in the APIs')
    a.add_argument('--loops', type=int, default=2, help='Dory 2: passes through the middle layers, 1 (fastest) to 4 (most accurate); 2 is what NVIDIA suggests to start with')
    a.add_argument('--draft', help='Qwen4, Qwen3.5 family, or Inkling 2: a DFlash/DFlash 2/DSpark drafter (GGUF) made for this model')
    a.add_argument('--mmproj', help='Qwen4, the Qwen3.5 family, Gemma 4 and Inkling 2: the model\'s encoder for pictures, and for sound if it has one (GGUF, "mmproj"); it takes about 0.35 GB of VRAM while it reads a picture')
    a.add_argument('--image-tokens', type=int, help='most tokens a picture is read with, 64 to 2304 (Gemma 4: 70 to 512); one is 32 x 32 pixels (Gemma 4: 48 x 48)')
    a.add_argument('--video-tokens', type=int, default=4096, help='most tokens a video is read with, 128 to 24576; two frames take at least 64 (Gemma 4: 32 frames of 70)')
    a.add_argument('--temp', type=float, help='temperature for apps that send none (default: what the model recommends)')
    a.add_argument('--bin', default=os.path.join(here, 'build', 'metalaxc'))
    a.add_argument('--log', help='one JSON line per request: tokens, seconds, tok/s')
    a.add_argument('--engine-log', default=os.path.join(here, 'build', 'serve.log'))
    o = a.parse_args()
    try:
        listen, allowed_host = validate_server_options(o.listen, o.allow_host)
    except ValueError as e:
        a.error(str(e))
    arch, vocab = read_vocab(o.model)
    o.name = o.name or FORMATS[arch][1] or re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(o.model)).lower()
    if arch == 'dory2':
        os.environ['GX_LOOPS'] = str(o.loops)
    if o.draft:
        if arch not in ('qwen35', 'qwen35moe', 'qwen4exp', 'inkling2', 'inkling2_loop'):
            a.error('--draft needs Qwen4, Inkling 2, or a model of the Qwen3.5 family')
        os.environ['SG_DRAFT' if arch != 'qwen4exp' else 'SG_DFLASH'] = o.draft
    if o.mmproj:
        global PICTURES
        if arch not in ('qwen35', 'qwen35moe', 'qwen4exp', 'gemma4', 'inkling2', 'inkling2_loop') or len(SEE) != 2:
            a.error('--mmproj needs Qwen4, Gemma 4, Inkling 2 or a model of the Qwen3.5 family')
        if o.image_tokens is None:
            o.image_tokens = 280 if arch == 'gemma4' else 1024   # Gemma's own default
        if not 64 <= o.image_tokens <= 2304:
            a.error('--image-tokens must be 64 to 2304')
        if not 128 <= o.video_tokens <= 24576:
            a.error('--video-tokens must be 128 to 24576')
        PICTURES = Pictures(o.image_tokens, o.video_tokens)
        os.environ['SG_MMPROJ'] = o.mmproj
    if o.slots > 1 and arch != 'qwen4exp':
        a.error('--slots needs a Qwen4 model')
    engine = Engine(o.bin, o.model, o.ctx, o.engine_log, o.slots)
    Handler.sv = Server(engine, arch, vocab, o.log, o.name)
    Handler.listen_host = listen
    Handler.allowed_host = allowed_host
    if o.temp is not None:
        Handler.sv.temp = o.temp
    http = ThreadingHTTPServer((listen, o.port), Handler)   # taken before the model is loaded
    http.daemon_threads = True
    t = time.time()
    try:
        engine.start()
        print(f'ready in {time.time() - t:.1f} s: http://{listen}:{o.port} ({o.name}, {o.slots} x {engine.ctx} tokens)', flush=True)
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()


if __name__ == '__main__':
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
