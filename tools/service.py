#!/usr/bin/env python3
"""service.py start MODEL.gguf [serve.py options] | stop | status

Runs tools/serve.py in the background as a launchd agent of this user, from now
on until `stop` or the next login. It does not start at login and launchd does
not start it again by itself: serve.py recovers from errors, and after a GPU
reset nothing should.
"""
import os
import plistlib
import subprocess
import sys
import time
import urllib.request

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL, home = 'local.metalaxc.serve', os.path.expanduser('~')
PLIST, LOG = os.path.join(here, 'build', LABEL + '.plist'), os.path.join(here, 'build', 'service.log')
where = f'gui/{os.getuid()}'


def ctl(*a):
    return subprocess.run(['launchctl', *a], capture_output=True, text=True)


do = sys.argv[1] if len(sys.argv) > 1 else ''
if do == 'start' and len(sys.argv) > 2:
    if ctl('print', f'{where}/{LABEL}').returncode == 0:
        sys.exit('it runs already: service.py stop first')
    os.makedirs(os.path.dirname(PLIST), exist_ok=True)
    model, rest = os.path.abspath(sys.argv[2]), list(sys.argv[3:])
    if not os.path.exists(model):
        sys.exit(f'{model} does not exist')
    path_flags = {'--mmproj', '--draft', '--bin', '--log', '--engine-log'}
    for i in range(len(rest) - 1):
        if rest[i] in path_flags:
            rest[i + 1] = os.path.abspath(rest[i + 1])
    env = {k: v for k, v in os.environ.items() if k.startswith(('SG_', 'GX_'))}
    plist_data = {
        'Label': LABEL,
        'ProgramArguments': [sys.executable, os.path.join(here, 'tools', 'serve.py'), model, *rest],
        'RunAtLoad': True,
        'KeepAlive': False,
        'ProcessType': 'Interactive',
        'WorkingDirectory': here,
        'StandardOutPath': LOG,
        'StandardErrorPath': LOG,
    }
    if env:
        plist_data['EnvironmentVariables'] = env
    with open(PLIST, 'wb') as f:
        plistlib.dump(plist_data, f)
    r = ctl('bootstrap', where, PLIST)
    if r.returncode:
        sys.exit(r.stderr.strip())
    at = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    tail = ''
    for tick in range(480):
        time.sleep(0.25)
        if os.path.exists(LOG):
            with open(LOG) as f:
                sz = os.path.getsize(LOG)
                if at > sz:
                    at = 0
                f.seek(at)
                chunk = f.read()
                at = f.tell()
            if chunk:
                tail = (tail + chunk)[-4096:]
                if 'ready in' in tail:
                    sys.exit(print(tail.strip().splitlines()[-1]))
        if tick % 4 == 3 and ctl('print', f'{where}/{LABEL}').stdout.find('state = running') < 0:
            ctl('bootout', f'{where}/{LABEL}')
            sys.exit(f'it did not start, see {LOG}:\n{tail[-800:]}')
    sys.exit(f'not ready after 2 minutes, see {LOG}')
elif do == 'stop':
    r = ctl('bootout', f'{where}/{LABEL}')
    print('stopped' if r.returncode in (0, 36) else 'it was not running')
elif do == 'status':
    runs = 'state = running' in ctl('print', f'{where}/{LABEL}').stdout
    print('running' if runs else 'not running')
    if runs:
        host, port = '127.0.0.1', 8090
        try:
            with open(PLIST, 'rb') as f:
                args = plistlib.load(f).get('ProgramArguments') or []
            if '--listen' in args:
                host = args[args.index('--listen') + 1]
            if '--port' in args:
                port = int(args[args.index('--port') + 1])
        except (OSError, ValueError, IndexError, plistlib.InvalidFileException):
            pass
        try:
            print(urllib.request.urlopen(f'http://{host}:{port}/health', timeout=5).read().decode())
        except OSError as e:
            print(getattr(e, 'read', lambda: str(e).encode())().decode())
else:
    sys.exit(__doc__)
