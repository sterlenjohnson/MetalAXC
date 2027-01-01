#!/usr/bin/env python3
"""doctor.py [MODEL.gguf]: can this Mac run MetalAXC, and is it in shape to? Changes nothing."""
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(here, 'tools'))
import serve  # noqa: E402

bad = 0


def sh(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ''


def say(kind, what):
    global bad
    bad += kind == 'NO'
    print(f'{kind:5} {what}')


gpus = re.findall(r'Chipset Model: (.+)', sh('system_profiler', 'SPDisplaysDataType'))
if any('5600M' in g for g in gpus):
    say('ok', 'GPU: Radeon Pro 5600M')
elif any('Radeon' in g or 'AMD' in g for g in gpus):
    say('?', f"GPU: {', '.join(gpus)}. Only the Radeon Pro 5600M (8 GB) is tested; others may be slow, run out of memory or give wrong answers")
else:
    say('NO', f"GPU: {', '.join(gpus) or 'none found'}. MetalAXC needs a discrete AMD GPU; on Apple silicon use llama.cpp or MLX")
say('ok' if platform.machine() == 'x86_64' else 'NO', f'processor: {platform.machine()}, macOS {platform.mac_ver()[0]}')
ram = int(sh('sysctl', '-n', 'hw.memsize') or 0) >> 30
free = int(sh('sysctl', '-n', 'kern.memorystatus_level') or 0)
say('ok' if ram >= 16 else 'NO', f'memory: {ram} GB')
say('ok' if free >= 50 else '?', f'free now: {free}%' + ('' if free >= 50 else '. Qwen4 wants about half of it: close other apps first'))
exe = os.path.join(here, 'build', 'metalaxc')
say('ok' if os.access(exe, os.X_OK) else 'NO', 'engine built' if os.access(exe, os.X_OK) else 'engine not built: run make')
now = time.time()
d = '/Library/Logs/DiagnosticReports'
boot_s = int((re.findall(r'sec = (\d+)', sh('sysctl', '-n', 'kern.boottime')) or [0])[0])
since = []
for f in serve.gpu_resets():
    try:
        mt = os.path.getmtime(os.path.join(d, f))
    except OSError:
        continue
    if boot_s and mt >= boot_s:
        since.append(f)
if since:
    say('?', f'macOS reset the GPU {len(since)} times since the last start of this Mac: restart it before a long run')
else:
    say('ok', 'no GPU reset since this Mac was started')
heat = int(sh('sysctl', '-n', 'machdep.xcpm.cpu_thermal_level') or 0)
say('ok' if heat <= 100 else '?', f'heat level {heat}' + ('' if heat <= 100 else ' (over 100 macOS lowers the clocks): the first minute will be slow'))
with socket.socket() as s:
    used = s.connect_ex(('127.0.0.1', 8090)) == 0
say('?' if used else 'ok', 'port 8090 ' + ('is in use: serve.py may be running already' if used else 'is free'))
CLI_ONLY = {'gpt-oss', 'olmoe', 'lfm2', 'lfm2moe'}
for m in sys.argv[1:]:
    try:
        arch = serve.read_vocab(m)[0]
        size = sum(os.path.getsize(os.path.join(os.path.dirname(m) or '.', f)) for f in os.listdir(os.path.dirname(m) or '.')
                   if f == os.path.basename(m) or re.sub(r'-\d+-of-', '-of-', f) == re.sub(r'-\d+-of-', '-of-', os.path.basename(m))) / 1e9
        say('ok', f'model: {arch}, {size:.1f} GB' + (' (experimental)' if arch == 'dory2' else ''))
    except SystemExit as e:
        msg = str(e)
        hit = next((a for a in CLI_ONLY if f'no chat format for {a} ' in msg), None)
        if hit:
            say('ok', f'model: {hit} (CLI only: metalaxc run)')
        else:
            say('NO', f'model {m}: {e}')
    except (OSError, Exception) as e:
        say('NO', f'model {m}: {e}')
disk_free = shutil.disk_usage(here).free
say('ok' if disk_free > 20e9 else '?', f'disk: {disk_free / 1e9:.0f} GB free')
print('not ready' if bad else 'ready')
sys.exit(bad > 0)
