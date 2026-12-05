#!/usr/bin/env python3
"""Tables + SVG charts from results.csv. Usage: report.py OUTDIR
Every stage gets one table: config x prompt label -> prefill range, decode range, paused seconds, peak junction, avg GPU W."""
import csv, sys, os, collections
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
R = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.csv'))))
def f(x):
    try: return float(x)
    except Exception: return None
def rng(v, nd=1):
    v = [x for x in v if x is not None]
    if not v: return '-'
    lo, hi = min(v), max(v)
    return f'{lo:.{nd}f}' if abs(hi - lo) < 10 ** -nd else f'{lo:.{nd}f}-{hi:.{nd}f}'
def md_table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'
LORDER = ['2k', '8k', '16k', '32k', '64k', '100k', '128k', '3 prompts x256']
stages = collections.OrderedDict()
for r in R:
    if r['label'].startswith('ppl:') or r['label'] == 'code_pass' or r['stage'] in ('code', 'F-probe', 'F2-kv', 'BW-quant') and r['label'] != '2k' and r['label'] != '8k': continue
    if r['label'].startswith('d2k_'): r = dict(r, label='3 prompts x256')
    stages.setdefault(r['stage'], collections.OrderedDict()).setdefault(r['tag'], []).append(r)
md = []
for st, tags in stages.items():
    rows = []
    for tag, rs in tags.items():
        labs = [l for l in LORDER if any(x['label'] == l for x in rs)] or sorted({x['label'] for x in rs})
        for l in labs:
            v = [x for x in rs if x['label'] == l and x['ok'] == '1']
            bad = [x for x in rs if x['label'] == l and x['ok'] != '1']
            if not v:
                rows.append([tag, l, 'FAILED', (bad[0]['note'] if bad else '')[:50], '', '', '', '', '']); continue
            rows.append([tag, l, int(f(v[0]['prompt_n']) or 0), rng([f(x['pp']) for x in v], 0), rng([f(x['tg']) for x in v], 1), len(v),
                         rng([f(x.get('paused_s')) for x in v], 0), max(f(x['jct_c']) or 0 for x in v), max(f(x['vram_mib']) or 0 for x in v)])
        for x in rs:
            if x['label'] == 'load' and x['ok'] != '1': rows.append([tag, 'load', 'FAILED', x['note'][:50], '', '', '', '', ''])
    md.append(f'### {st}\n\n' + md_table(['config', 'prompt', 'tokens', 'prefill tok/s', 'decode tok/s', 'reps', 'paused s', 'peak jct C', 'VRAM MiB'], rows))
# perplexity + code checks
pp = collections.OrderedDict()
for r in R:
    if r['label'].startswith('ppl:'):
        base, corp = r['tag'].rsplit('_', 1)
        pp.setdefault(base, {})[corp] = f"{r['tg']} {r['note']}" if r['ok'] == '1' else 'FAILED'
code = {r['tag'].replace('_result', ''): r['tg'] for r in R if r['label'] == 'code_pass'}
if pp or code:
    keys = list(pp) + [k for k in code if k not in pp]
    md.append('### quality\n\n' + md_table(['config', 'ppl prose', 'ppl docs', 'ppl code', 'code check'], [[k] + [pp.get(k, {}).get(c, '-') for c in ('prose', 'docs', 'code')] + [code.get(k, '-')] for k in keys]))
open(os.path.join(OUT, 'tables.md'), 'w').write('\n'.join(md))

def svg_chart(path, title, series, ylabel):
    W, H, L, B, T, Rr = 640, 360, 60, 50, 40, 20
    xs = {c: i for i, c in enumerate(LORDER[:7])}
    vals = [y for s in series.values() for _, y in s]
    if not vals: return
    ymax = max(vals) * 1.1
    px = lambda c: L + (W - L - Rr) * xs[c] / (len(xs) - 1); py = lambda y: H - B - (H - B - T) * y / ymax
    cols = ['#1f4fa3', '#c4531b', '#2a8a4a', '#8a2a7a', '#777']
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12"><rect width="{W}" height="{H}" fill="white"/><text x="{W/2}" y="22" text-anchor="middle" font-size="14">{title}</text>']
    for i in range(6):
        y = ymax * i / 5; s.append(f'<line x1="{L}" x2="{W-Rr}" y1="{py(y)}" y2="{py(y)}" stroke="#ddd"/><text x="{L-6}" y="{py(y)+4}" text-anchor="end">{y:.0f}</text>')
    for c in xs: s.append(f'<text x="{px(c)}" y="{H-B+18}" text-anchor="middle">{c}</text>')
    s.append(f'<text x="14" y="{H/2}" transform="rotate(-90 14 {H/2})" text-anchor="middle">{ylabel}</text><text x="{W/2}" y="{H-8}" text-anchor="middle">prompt length</text>')
    for k, (name, pts) in enumerate(series.items()):
        col = cols[k % len(cols)]; pts = sorted(pts, key=lambda p: xs[p[0]])
        s.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (col, ' '.join(f'{px(c)},{py(y)}' for c, y in pts)))
        for c, y in pts: s.append(f'<circle cx="{px(c)}" cy="{py(y)}" r="3" fill="{col}"/>')
        s.append(f'<rect x="{W-230}" y="{36+16*k}" width="10" height="10" fill="{col}"/><text x="{W-215}" y="{45+16*k}">{name}</text>')
    s.append('</svg>'); open(path, 'w').write('\n'.join(s))
LAD = [x for x in sys.argv[2:]]  # name=tag pairs for the ladder charts
if LAD:
    for metric, col, ylab in [('prefill', 'pp', 'prefill tok/s'), ('decode', 'tg', 'decode tok/s')]:
        ser = {}
        for nt in LAD:
            name, tags = nt.split('='); tags = tags.split('+')
            pts = []
            for c in LORDER[:7]:
                v = [f(r[col]) for r in R if r['tag'] in tags and r['label'] == c and r['ok'] == '1']
                if v: pts.append((c, sum(v) / len(v)))
            ser[name] = pts
        svg_chart(os.path.join(OUT, f'ladder_{metric}.svg'), f'{ylab} vs prompt length (50 W, thermal governor)', ser, ylab)
print('wrote', OUT)
