#!/usr/bin/env python3
"""polystrata_check.py: is PolyStrata's fast prompt on the Radeon Pro 5600M (gfx1011) also right?

Run it in Linux. Its 8-bit prompt kernel is switched on for gfx1011, but the list I8M_DOT4 in
engine/src/kernels/cuda/i8_mma.cuh that gives the kernel its body does not name gfx1011, so the
products of the experts may be left out. polystrata-i8m-gfx1011.patch adds it.

  polystrata_check.py OLD_STRATA NEW_STRATA --ids FILE -- ENGINE ARGUMENTS
    OLD_STRATA, NEW_STRATA  the engine's binary without and with the patch
    --ids FILE              token ids of a text, commas or spaces, 2,600 or more
    ENGINE ARGUMENTS        as in your usual command, without the prompt, --prefill, --spec, --max-new

Quality: the logits after a prompt, read (a) by each build's prompt path, (b) with its 8-bit kernel
off (STRATA_PF_I8MMA=0), against (c) the prompt read one token at a time. KL in nats; a right prompt
path is near 0.01, a prompt read without its experts is far above 0.1.
Speed: the prompt of 2,048 tokens, old new new old, after cooling to 60 C.
"""
import argparse, glob, math, os, re, struct, subprocess, sys, tempfile, time

QUALITY = [(0, 300), (700, 400), (1500, 500), (2100, 500)]     # first token, tokens


def edge():
    t = [int(open(f).read()) // 1000 for f in glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input')]
    return max(t, default=0)


def cool(limit=60, wait=420):
    end = time.time() + wait
    while edge() > limit and time.time() < end:
        time.sleep(3)


def run(binary, ids, args, new, prefill, env=None):
    """the last row of logits (new == 1) and the output"""
    with tempfile.TemporaryDirectory() as d:
        with open(d + '/ids', 'w') as f:
            f.write(','.join(map(str, ids)))
        cmd = [binary, *args, '--tokens-file', d + '/ids', '--max-new', str(new), '--greedy']
        cmd += ['--prefill', prefill] if prefill else []
        cmd += ['--dump-logits', d + '/x'] if new == 1 else []
        r = subprocess.run(cmd, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            sys.exit(f'{" ".join(cmd)}\nstopped with {r.returncode}:\n{r.stdout[-2000:]}')
        if new != 1:
            return None, r.stdout
        with open(d + '/x', 'rb') as f:
            n = struct.unpack('<ii', f.read(8))[0]
            f.seek(-4 * n, 2)                                  # the file has one row per token it stepped through
            return struct.unpack(f'<{n}f', f.read()), r.stdout


def kl(ref, x):
    def logp(v):
        m = max(v)
        s = math.log(sum(math.exp(a - m) for a in v)) + m
        return [a - s for a in v]
    p, q = logp(ref), logp(x)
    return sum(math.exp(a) * (a - b) for a, b in zip(p, q))


def main():
    if '--' not in sys.argv or len(sys.argv) < 5:
        sys.exit(__doc__)
    at = sys.argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('old'), ap.add_argument('new'), ap.add_argument('--ids', required=True)
    a, args = ap.parse_args(sys.argv[1:at]), sys.argv[at + 1:]
    ids = [int(t) for t in re.split(r'[,\s]+', open(a.ids).read().strip())]
    if len(ids) < 2600:
        sys.exit('the text needs 2,600 tokens')
    ways = [('old build', a.old, None), ('old build, 8-bit kernel off', a.old, {'STRATA_PF_I8MMA': '0'}), ('new build', a.new, None)]
    sums, same = [0.0] * len(ways), [0] * len(ways)
    for p0, n in QUALITY:
        ref, _ = run(a.old, ids[p0:p0 + n], args, 1, None)
        best = max(range(len(ref)), key=ref.__getitem__)
        for i, (name, binary, env) in enumerate(ways):
            x, _ = run(binary, ids[p0:p0 + n], args, 1, 'auto', env)
            sums[i] += kl(ref, x) / len(QUALITY)
            same[i] += max(range(len(x)), key=x.__getitem__) == best
    print('quality of the prompt path against one token at a time')
    for i, w in enumerate(ways):
        print(f'  {w[0]:30} KL {sums[i]:8.4f}   same next token {same[i]} of {len(QUALITY)}')
    print('speed, 2,048 tokens read and 128 written: the engine\'s own lines')
    for name, binary, _ in (ways[0], ways[2], ways[2], ways[0]):
        cool()
        t = edge()
        _, out = run(binary, ids[:2048], args, 128, 'auto')
        print(f'  {name} (from {t} C)')
        print('\n'.join('    ' + l.strip()[:150] for l in out.splitlines() if re.search(r'tok(en)?s?/s', l)))


main()
