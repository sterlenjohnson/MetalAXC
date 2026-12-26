#!/usr/bin/env python3
"""Build tables + SVG charts from results.csv. Usage: report.py OUTDIR"""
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
    return f'{lo:.{nd}f}' if abs(hi - lo) < 10 ** -nd else f'{lo:.{nd}f} to {hi:.{nd}f}'
def pick(stage=None, tag=None, label=None, engine=None):
    return [r for r in R if r['ok'] == '1' and (stage is None or r['stage'] == stage) and (tag is None or r['tag'] == tag) and (label is None or r['label'] == label)]
CTX = ['2k', '8k', '16k', '32k', '64k']
def ladder(tag):
    rows = []
    for c in CTX:
        v = pick(tag=tag, label=c)
        if v: rows.append((c, rng([f(r['pp']) for r in v], 0), rng([f(r['tg']) for r in v], 1), len(v), max(f(r['vram_mib']) or 0 for r in v), max(f(r['jct_c']) or 0 for r in v), int(float(v[0]['prompt_n']))))
    return rows
def md_table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'
def svg_chart(path, title, series, ylabel):
    W, H, L, B, T, Rr = 640, 360, 60, 50, 40, 20
    xs = {c: i for i, c in enumerate(CTX + ['128k'])}
    vals = [y for s in series.values() for _, y in s]
    if not vals: return
    ymax = max(vals) * 1.1
    px = lambda c: L + (W - L - Rr) * xs[c] / (len(xs) - 1); py = lambda y: H - B - (H - B - T) * y / ymax
    cols = ['#1f4fa3', '#c4531b', '#2a8a4a', '#8a2a7a', '#777']
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12"><rect width="{W}" height="{H}" fill="white"/><text x="{W/2}" y="22" text-anchor="middle" font-size="14">{title}</text>']
    for i in range(6):
        y = ymax * i / 5; s.append(f'<line x1="{L}" x2="{W-Rr}" y1="{py(y)}" y2="{py(y)}" stroke="#ddd"/><text x="{L-6}" y="{py(y)+4}" text-anchor="end">{y:.0f}</text>')
    for c in xs: s.append(f'<text x="{px(c)}" y="{H-B+18}" text-anchor="middle">{c}</text>')
    s.append(f'<text x="14" y="{H/2}" transform="rotate(-90 14 {H/2})" text-anchor="middle">{ylabel}</text><text x="{W/2}" y="{H-8}" text-anchor="middle">prompt length (tokens, approx)</text>')
    for k, (name, pts) in enumerate(series.items()):
        col = cols[k % len(cols)]; pts = sorted(pts, key=lambda p: xs[p[0]])
        s.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (col, ' '.join(f'{px(c)},{py(y)}' for c, y in pts)))
        for c, y in pts: s.append(f'<circle cx="{px(c)}" cy="{py(y)}" r="3" fill="{col}"/>')
        s.append(f'<rect x="{W-210}" y="{36+16*k}" width="10" height="10" fill="{col}"/><text x="{W-195}" y="{45+16*k}">{name}</text>')
    s.append('</svg>'); open(path, 'w').write('\n'.join(s))
# prior-session 128k points (MTP file, same flags)
PRIOR = {'qwen': ('130.2', '17.01'), 'flint': ('84.7', '12.89')}
md = []
for model, tag, label in [('Qwen3.6-35B IQ3_XXS', 'A_qwen_iq3_fork', 'qwen'), ('Flint 40B IQ3_XXS', 'A_flint_iq3_fork', 'flint')]:
    rows = ladder(tag)
    t = md_table(['prompt', 'prompt tokens', 'prefill tok/s', 'decode tok/s', 'reps', 'VRAM MiB', 'junction C'], [(c, n, p, d, k, v, j) for c, p, d, k, v, j, n in rows])
    t += f'| 128k (prior session, MTP file, same flags) | ~126000 | {PRIOR[label][0]} | {PRIOR[label][1]} | 1 | - | 88 |\n'
    md.append(f'### {model}, fork Vulkan, ladder\n\n' + t)
open(os.path.join(OUT, 'tables_ladder.md'), 'w').write('\n'.join(md))
for metric, col, ylab in [('prefill', 'pp', 'prefill tok/s'), ('decode', 'tg', 'decode tok/s')]:
    ser = {}
    for name, tag in [('Qwen IQ3_XXS', 'A_qwen_iq3_fork'), ('Flint IQ3_XXS', 'A_flint_iq3_fork')]:
        pts = []
        for c in CTX:
            v = [f(r[col]) for r in pick(tag=tag, label=c)]
            if v: pts.append((c, sum(v) / len(v)))
        pts.append(('128k', float(PRIOR['qwen' if 'Qwen' in name else 'flint'][0 if col == 'pp' else 1])))
        ser[name] = pts
    svg_chart(os.path.join(OUT, f'ladder_{metric}.svg'), f'{ylab} vs prompt length (fork, 35 W cap)', ser, ylab)

# ---- quants (stage B + ladder refs) ----
def blk(tag, labs=('2k','8k','32k')):
    out=[]
    for l in labs:
        v=pick(tag=tag,label=l)
        out.append((rng([f(r['pp']) for r in v],0), rng([f(r['tg']) for r in v],1)) if v else ('-','-'))
    return out
rows=[]
for name,tags in [('Qwen IQ3_XXS n26 (ladder)',['A_qwen_iq3_fork']),('Qwen IQ2_M n22',['B_qwen_iq2m_n22']),('Qwen IQ2_M n24',['B_qwen_iq2m_n24']),('Qwen IQ2_M n26',['B_qwen_iq2m_n26']),
                  ('Flint IQ3_XXS n30 (ladder)',['A_flint_iq3_fork']),('Flint IQ2_XXS n26',['B_flint_iq2xxs_n26']),('Flint IQ2_XXS n28',['B_flint_iq2xxs_n28']),('Flint IQ2_XXS n30',['B_flint_iq2xxs_n30'])]:
    b=blk(tags[0]); vr=max([f(r['vram_mib']) or 0 for r in pick(tag=tags[0])] or [0])
    rows.append([name]+[x for p in b for x in p]+[int(vr)])
open(os.path.join(OUT,'tables_quants.md'),'w').write(md_table(['config','2k pp','2k tg','8k pp','8k tg','32k pp','32k tg','VRAM MiB'],rows))
# ---- perplexity ----
pp={}
for r in R:
    if r['stage']=='P-ppl' and r['ok']=='1':
        t=r['tag'].split('_'); pp[('_'.join(t[1:3]),t[3])]=(r['tg'],r['note'])
rows=[]
for m in ['qwen_iq3','qwen_iq2m','flint_iq3','flint_iq2xxs']:
    rows.append([m]+[f"{pp[(m,c)][0]} {pp[(m,c)][1]}" if (m,c) in pp else '-' for c in ('prose','docs','code')])
code={}
for r in R:
    if r['label']=='code_pass': code[r['tag'].replace('_result','')]=r['tg']
t=md_table(['model','prose','docs','code'],rows)+'\ncode pass/fail (3 tasks): '+', '.join(f"{k}={v}" for k,v in sorted(code.items()))+'\n'
open(os.path.join(OUT,'tables_ppl.md'),'w').write(t)
# ---- knobs ----
order=[]; g=collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    if r['stage']=='C-knob':
        if r['note'] not in order: order.append(r['note'])
        if r['ok']=='1': g[r['note']][r['label']].append((f(r['pp']),f(r['tg'])))
rows=[]
for n in order:
    cells=[]
    for l in ('2k','8k'):
        v=g[n].get(l,[])
        cells+= [rng([x[0] for x in v],0), rng([x[1] for x in v],1)] if v else ['FAILED','-']
    rows.append([n]+cells)
open(os.path.join(OUT,'tables_knobs.md'),'w').write(md_table(['knob','2k pp','2k tg','8k pp','8k tg'],rows))
# ---- engines ----
rows=[]
for name,tags in [('fork (ladder, Qwen IQ3 n26)',['A_qwen_iq3_fork']),('upstream (Qwen IQ3 n26)',['E_qwen_iq3_upstream']),('Avalon HIP n20 (Qwen IQ3)',['D_qwen_iq3_avalon_n20']),('Avalon HIP n26',['D_qwen_iq3_avalon_n26']),('Avalon HIP n30',['D_qwen_iq3_avalon_n30']),
                  ('fork (ladder, Flint IQ3 n30)',['A_flint_iq3_fork']),('upstream (Flint IQ3 n30)',['E_flint_iq3_upstream']),('Avalon (Flint)',['D_flint_iq3_avalon'])]:
    b=blk(tags[0],('2k','8k','16k','32k')); rows.append([name]+[x for p in b for x in p])
open(os.path.join(OUT,'tables_engines.md'),'w').write(md_table(['engine/config','2k pp','2k tg','8k pp','8k tg','16k pp','16k tg','32k pp','32k tg'],rows))
print('wrote', OUT)
