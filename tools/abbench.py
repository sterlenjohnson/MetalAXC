#!/usr/bin/env python3
"""Compare two builds or settings of MetalAXC on one model: A B B A, each run from cool.

    tools/abbench.py MODEL.gguf [--a "BIN VAR=VALUE .. [ARGS]"] [--b "BIN VAR=VALUE .. [ARGS]"]
        [--prompt 2000] [--gen 128] [--text FILE] [--draft FILE] [--order ABBA] [--out DIR] [--hot SECONDS]

BIN is build/metalaxc if left out; ARGS go to it (--tile 512). The prompt is the first --prompt tokens of --text (a
manual page that every Mac has). Prints tok/s, clock, watts and joules a token of every
run, then B against A, and says whether both wrote the same text. Read the text: it is in
--out, with the logs. A run that was clamped is done again, twice at most. The engine's
pacing is off (SG_PACE=0) unless a side sets SG_PACE; the clock shows heat instead.
--hot 240 compares them on a hot Mac instead: side A runs for that long first, then the
order follows without a break, and clamped runs count. Use long runs (--prompt 12000 --gen 400).
Needs pgctl (PowerGovernor); raises the fans while it runs and gives them back.
Exit status: 0, 1 a run failed, 75 the Mac did not cool down or stay unclamped.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = '/private/tmp/sengine-gpu.lock'   # one GPU program at a time


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout


_RE_GPU = re.compile(r'"(Core Clock\(MHz\)|Total Power\(W\)|Temperature\(C\)|GPU Activity\(%\))"=(\d+)')


def gpu():
    """clock MHz, watts, C and busy % of the discrete GPU (the one that draws the most)"""
    s = out('ioreg', '-rc', 'IOAccelerator', '-l')
    vals = {'Core Clock(MHz)': 0, 'Total Power(W)': 0, 'Temperature(C)': 0, 'GPU Activity(%)': 0}
    for k, v in _RE_GPU.findall(s):
        iv = int(v)
        if iv > vals[k]:
            vals[k] = iv
    return vals['Core Clock(MHz)'], vals['Total Power(W)'], vals['Temperature(C)'], vals['GPU Activity(%)']


def speed_limit():
    m = re.search(r'CPU_Speed_Limit\s*=\s*(\d+)', out('pmset', '-g', 'therm'))
    return int(m[1]) if m else 100


def low_power():
    return re.search(r'lowpowermode\s+1', out('pmset', '-g')) is not None


def levels():
    """macOS's heat levels of CPU, GPU and I/O"""
    return tuple(int(x) for x in out('sysctl', '-n', *(f'machdep.xcpm.{k}_thermal_level' for k in ('cpu', 'gpu', 'io'))).split()) or (0, 0, 0)


def level():
    return levels()[0]


def wait_cool(celsius, most):
    """until GPU, CPU heat level and clamps are all back; False after `most` seconds"""
    end = time.time() + most
    while time.time() < end:
        if gpu()[2] <= celsius and level() <= 100 and speed_limit() == 100 and not low_power():
            return True
        time.sleep(3)
    return False


class Watch(threading.Thread):
    """a sample a second: time, GPU clock, watts, C, busy %, CPU watts, heat level of CPU, GPU, I/O, CPU limit %, low power mode"""

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.done, self.limit, self.lpm = [], threading.Event(), 100, False

    def run(self):
        while not self.done.is_set():
            t = time.time()
            try:
                cpu = json.loads(out('pgctl', 'telemetry')).get('cpuWatts', 0)
                self.rows.append((t, *gpu(), cpu, *levels(), speed_limit(), low_power()))
                self.limit = min(self.limit, self.rows[-1][9])
                self.lpm = self.lpm or self.rows[-1][10]
            except (ValueError, OSError, subprocess.SubprocessError) as e:
                print('sample failed:', e, file=sys.stderr)
            self.done.wait(max(0, 1 - (time.time() - t)))

    def part(self, t0, t1):
        """means of the samples in t0..t1: MHz, GPU W, CPU W (the nearest one if none)"""
        r = [x for x in self.rows if t0 <= x[0] <= t1] or sorted(self.rows, key=lambda x: abs(x[0] - (t0 + t1) / 2))[:1]
        return tuple(statistics.mean(x[i] for x in r) for i in (1, 2, 5)) if r else (0, 0, 0)


def command(side, a, ids, tok_out):
    words = shlex.split(side)
    env = dict(w.split('=', 1) for w in words if '=' in w)
    rest = [w for w in words if '=' not in w]
    exe = os.path.abspath(rest[0]) if rest else os.path.join(HERE, 'build', 'metalaxc')
    if a.qwen4:
        env = {'SG_VRAM_GIB': '7.0', 'SG_ONECB': '1', 'SG_PREFILL_TILE': '1', 'SG_FREE_RUN': '1', 'SG_TOKENS_OUT': tok_out,
               **({'SG_DFLASH': a.draft, 'SG_DFLASH_SPEC': '1'} if a.draft else {}), **env}
        cmd = [exe, 'metal-slabs', a.model, '--prompt-ids', ids, '--gen', str(a.gen)]
    else:
        cmd = [exe, 'run', a.model, '--warm', '--prompt-ids', ids, '--gen', str(a.gen)] + (['--draft', a.draft] if a.draft else [])
    return ['lockf', LOCK] + cmd + rest[1:], {**os.environ, 'SG_PACE': '0', **env}


def speeds(log, a):
    """(prompt s, writing s) from the engine's own lines"""
    if a.qwen4:
        p, d = re.search(r'gen: prefill ([\d.]+) s', log), re.search(r'decode wall ([\d.]+) s', log)
        s = re.search(r'dflash: \d+ tokens in ([\d.]+) s', log)
        d = s or d
        return (float(p[1]), float(d[1])) if p and d else None
    m = re.search(r'genx: prompt \d+ tokens ([\d.]+) s .*?, \d+ tokens ([\d.]+) s', log)
    return (float(m[1]), float(m[2])) if m else None


def one(name, side, a, ids, k):
    base = os.path.join(a.out, f'{k}{name}')
    if not a.hot and not wait_cool(a.cool, a.wait):
        print(f'still {gpu()[2]} C, heat level {level()} after {a.wait} s', file=sys.stderr)
        sys.exit(75)
    cmd, env = command(side, a, ids, base + '.ids')
    w = Watch()
    w.start()
    with open(base + '.log', 'w') as f:
        rc = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    w.done.set()
    w.join()
    log = open(base + '.log', errors='replace').read()
    t = speeds(log, a)
    if rc or t is None:
        print(f'{name}: exit {rc}, see {base}.log\n' + '\n'.join(log.splitlines()[-5:]), file=sys.stderr)
        sys.exit(1)
    if not a.qwen4:
        with open(base + '.ids', 'w') as f:
            f.write('\n'.join(re.search(r'genx: ids (.*)', log)[1].split()) + '\n')
    if a.gen:
        with open(base + '.txt', 'w') as f:
            f.write(out(sys.executable, os.path.join(HERE, 'tools', 'detok.py'), a.model, base + '.ids'))
    end = max((r[0] for r in w.rows if r[4] > 50), default=time.time())   # the last busy sample
    pm, pw, pc = w.part(end - t[1] - t[0], end - t[1])
    dm, dw, dc = w.part(end - t[1], end)
    r = {'side': name, 'read': a.prompt / t[0], 'write': a.gen / t[1] if a.gen else 0, 'read_mhz': pm, 'write_mhz': dm,
         'read_w': pw, 'write_w': dw, 'read_cpu_w': pc, 'write_cpu_w': dc,
         'read_j': (pw + pc) * t[0] / a.prompt, 'write_j': (dw + dc) * t[1] / a.gen if a.gen else 0,
         'peak_c': max((x[3] for x in w.rows), default=0), 'level': max((x[6] for x in w.rows), default=0), 'limit': w.limit,
         'text': hashlib.md5(open(base + '.ids', 'rb').read()).hexdigest()[:8]}
    r['bad'] = '' if a.hot else ', '.join(x for x, y in (('low power mode', w.lpm), (f'CPU limited to {w.limit} %', w.limit < 90)) if y)
    print(f"{name}  read {r['read']:7.1f} tok/s {pm:5.0f} MHz {pw:3.0f}+{pc:2.0f} W {r['read_j']:6.3f} J | write {r['write']:6.2f} tok/s "
          f"{dm:5.0f} MHz {dw:3.0f}+{dc:2.0f} W {r['write_j']:5.2f} J | {r['peak_c']} C, text {r['text']}{'  DISCARDED: ' + r['bad'] if r['bad'] else ''}", flush=True)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model')
    p.add_argument('--a', default='')
    p.add_argument('--b', default='')
    p.add_argument('--prompt', type=int, default=2000)
    p.add_argument('--gen', type=int, default=128)
    p.add_argument('--text', default='/usr/share/man/man1/zshmisc.1')
    p.add_argument('--draft')
    p.add_argument('--order', default='ABBA')
    p.add_argument('--cool', type=int, default=64, help='start a run at this GPU temperature or below')
    p.add_argument('--wait', type=int, default=300, help='seconds to wait for that')
    p.add_argument('--hot', type=int, default=0, metavar='SECONDS', help='heat up with side A for this long, then run without cooling')
    p.add_argument('--out', default='/private/tmp/abbench')
    a = p.parse_args()
    a.model = os.path.abspath(a.model)
    a.draft = a.draft and os.path.abspath(a.draft)
    os.makedirs(a.out, exist_ok=True)
    exe = os.path.join(HERE, 'build', 'metalaxc')
    a.qwen4 = 'qwen4exp' in out(exe, 'info', a.model)
    ids = re.search(r'^tokens \(\d+\): (.*)', out(exe, 'tok', a.model, '--file', a.text), re.M)
    ids = ids[1].split() if ids else []
    if len(ids) < a.prompt:
        sys.exit(f'{a.text} has only {len(ids)} tokens, --text needs {a.prompt}')
    ids = ' '.join(ids[:a.prompt])
    good = {'A': [], 'B': []}
    try:
        end = time.time() + a.hot
        while time.time() < end:
            print('heating: ', end='')
            one('A', a.a, a, ids, 'heat')
        for k, name in enumerate(a.order):
            for again in range(3):
                subprocess.run(['pgctl', 'announce', '600'], stdout=subprocess.DEVNULL)
                r = one(name, a.a if name == 'A' else a.b, a, ids, k)
                if not r['bad']:
                    good[name].append(r)
                    break
            else:
                sys.exit(75)
    finally:
        subprocess.run(['pgctl', 'announce', 'off'], stdout=subprocess.DEVNULL)
    with open(os.path.join(a.out, 'runs.json'), 'w') as f:
        json.dump(good, f, indent=1)
    if good['A'] and good['B']:
        line = []
        for key, what in (('read', 'reading'), ('write', 'writing'), ('read_j', 'J a prompt token'), ('write_j', 'J a written token')):
            x, y = (statistics.mean(r[key] for r in good[s]) for s in 'AB')
            if x:
                line.append(f'{what} {x:.4g} -> {y:.4g} ({100 * (y / x - 1):+.1f} %)')
        print('B against A:', ', '.join(line))
        for s in 'AB':
            if len({r['text'] for r in good[s]}) > 1:
                print(f'{s} wrote different texts from run to run')
        print('texts:', 'the same' if len({r['text'] for s in 'AB' for r in good[s]}) == 1 else 'different, compare them', 'in', a.out)


if __name__ == '__main__':
    main()
