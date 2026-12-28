#!/usr/bin/env python3
"""Opt-in multi-turn regression for host-chunk give-back during decode.

Run with a real model and a healthy GPU:
    make test-missing-chunk MODEL=/path/to/model.gguf
Exit 77 means the test was not run because MODEL was not supplied.
"""
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import urllib.request


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('MODEL')
    if not model or not os.path.isfile(model):
        print('SKIP missing-chunk regression: supply MODEL')
        return 77

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, '..'))
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()

    env = os.environ.copy()
    env['SG_RAM_DROP'] = '4'
    env['SG_RAM_KEEP'] = '0'
    proc = None
    with tempfile.TemporaryDirectory(prefix='sengine-missing-chunk-') as tmp:
        engine_log = os.path.join(tmp, 'engine.log')
        requests_log = os.path.join(tmp, 'requests.jsonl')
        cmd = [sys.executable, os.path.join(root, 'tools', 'serve.py'), model,
               '--port', str(port), '--ctx', '65536', '--slots', '2',
               '--engine-log', engine_log, '--log', requests_log]
        try:
            proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, start_new_session=True)
            ready = False
            for _ in range(90):
                if proc.poll() is not None:
                    break
                if select.select([proc.stdout], [], [], 1)[0]:
                    line = proc.stdout.readline()
                    if line.startswith('ready'):
                        ready = True
                        break
            if not ready:
                raise RuntimeError('server did not become ready')

            def post(text):
                body = json.dumps({'messages': [{'role': 'user', 'content': text}],
                                   'temperature': 0, 'max_tokens': 32,
                                   'reasoning_effort': 'none'}).encode()
                request = urllib.request.Request(
                    f'http://127.0.0.1:{port}/v1/chat/completions', body,
                    {'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    return json.loads(response.read())

            answers = []
            for word in ('alpha', 'beta', 'gamma', 'delta'):
                result = post(f'Say {word} and nothing else.')
                content = result['choices'][0]['message'].get('content') or ''
                if not content:
                    raise RuntimeError(f'empty answer for {word}')
                answers.append(content)

            proc.terminate()
            proc.wait(timeout=15)
            proc = None
            with open(engine_log, errors='replace') as f:
                log = f.read()
            if 'decode without' not in log or '0 layers left' not in log:
                raise RuntimeError('host-chunk give-back path was not exercised')
            for bad in ('non-finite router', 'is in a chunk that was given back', 'experts are damaged'):
                if bad in log:
                    raise RuntimeError(f'missing-chunk error in engine log: {bad}')
            with open(requests_log) as f:
                records = [json.loads(line) for line in f if line.strip()]
            if len(records) < 4:
                raise RuntimeError(f'expected four completed turns, got {len(records)}')
            print('missing-chunk regression: OK (4 turns)')
            return 0
        except Exception as exc:
            print(f'missing-chunk regression: FAIL: {exc}', file=sys.stderr)
            if os.path.exists(engine_log):
                with open(engine_log, errors='replace') as f:
                    print(''.join(f.readlines()[-30:]), file=sys.stderr)
            return 1
        finally:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)


if __name__ == '__main__':
    sys.exit(main())
