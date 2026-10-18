#!/usr/bin/env python3
# Parses llama-completion -v logs into one fact row per run and prints a summary table.
# Usage: python3 -I track.py [--results4 PATH] [--csv OUT] [LOGDIR ...]
#   default LOGDIR: ~/lin_work/arena_ctx/logs; each dir is scanned for *.log and *.RECOVERED.txt.
#   --results4 PATH  merge rows by tag from a results4.csv (its values win where present).
#   --csv OUT        also write the fact rows to OUT.
# samp_ms_per_tok = common_perf_print "sampling time" (ms) / decode runs ("eval time", not prompt).
# cpu_throttled   = samp_ms_per_tok > 1.0   (normal ~0.5 ms/tok, CPU-thermal-throttled ~2.1).
# Parameters (ncm, arena, kv, ub, t) are taken from <dir>/../results.csv when present.
import argparse
import csv
import glob
import os
import re
import statistics

DEFAULT = [os.path.expanduser('~/lin_work/arena_ctx/logs')]
NUM = r'([\d.]+)'


def sec(ts):
    m = re.match(r'^(\d+)\.(\d+)\.(\d+)\.(\d+) ', ts)
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000 + int(m.group(4)) / 1e6


def last(L, pat):
    m = None
    for l in L:
        mm = re.search(pat, l)
        if mm:
            m = mm
    return m


def f(x):
    return float(x) if x is not None else None


def samp_per_tok(samp_ms, decode_tokens):
    if samp_ms is None or not decode_tokens:
        return None
    return round(samp_ms / decode_tokens, 3)


def parse_log(path):
    txt = open(path, errors='replace').read().replace('\r', '\n')
    L = txt.split('\n')
    r = {}
    if not any('llama_' in l or 'common_perf_print' in l for l in L):
        return None  # not a llama run (e.g. harness log)
    m = last(L, r'n_ctx\s*= (\d+)'); r['ctx'] = int(m.group(1)) if m else None
    m = last(L, r'n_ubatch\s*= (\d+)'); r['ub'] = int(m.group(1)) if m else None
    m = last(L, r'n_threads = (\d+) \(n_threads_batch'); r['threads'] = int(m.group(1)) if m else None
    m = last(L, r'K \((\w+)\):\s*' + NUM + r' MiB, V \((\w+)\):\s*' + NUM + r' MiB')
    if m:
        r['kv'] = m.group(1); r['kv_MiB'] = f(m.group(2)) + f(m.group(4))
    m = last(L, r'llama_memory_recurrent:\s+Vulkan0 RS buffer size =\s+' + NUM); r['rs_MiB'] = f(m.group(1)) if m else None
    m = last(L, r'load_tensors:\s+Vulkan0 model buffer size =\s+' + NUM); r['vk0_model_MiB'] = f(m.group(1)) if m else None
    m = last(L, r'load_tensors:\s+Vulkan_Host model buffer size =\s+' + NUM); r['vkhost_model_MiB'] = f(m.group(1)) if m else None
    cm = [float(x) for x in re.findall(r'load_tensors:\s+CPU_Mapped model buffer size =\s+' + NUM, txt)]
    r['cpu_mapped_MiB'] = round(sum(cm), 2) if cm else None
    m = last(L, r'MoE cache size =\s+' + NUM + r' MiB for ' + NUM + r' MiB of host experts')
    if m:
        r['moe_cache_MiB'] = f(m.group(1))
    m = last(L, r'impl: (\d+) layers, iq3_s:\s+(\d+) slots'); r['host_layers'] = int(m.group(1)) if m else None
    m = last(L, r'sched_reserve:\s+Vulkan0 compute buffer size =\s+' + NUM); r['compute_vk0_MiB'] = f(m.group(1)) if m else None
    m = last(L, r'sched_reserve: Vulkan_Host compute buffer size =\s+' + NUM); r['compute_vkhost_MiB'] = f(m.group(1)) if m else None
    m = last(L, r'graph \(pp bs=\d+, tg bs=\d+\): nodes = (\d+) / (\d+), splits = (\d+) / (\d+)')
    if m:
        r['pp_nodes'] = int(m.group(1)); r['pp_splits_reserve'] = int(m.group(3)); r['tg_splits_reserve'] = int(m.group(4))
    start = 0
    for i, l in enumerate(L):
        if 'llama threadpool init' in l:
            start = i
    seq = [int(mm.group(1)) for l in L[start:] for mm in [re.search(r'sched_graph_realloc: graph reallocation: nodes = \d+ \(changed = \d+\), splits = (\d+)', l)] if mm]
    r['n_splits_prompt'] = seq[0] if seq else None
    r['n_splits_decode'] = seq[-1] if seq else None
    m = last(L, r'load time =\s+' + NUM + r' ms'); r['load_ms'] = f(m.group(1)) if m else None
    m = last(L, r'prompt eval time =\s+' + NUM + r' ms /\s+(\d+) tokens \(\s+' + NUM + r' ms per token,\s+' + NUM + r' tokens per second\)')
    if m:
        r['prompt_ms'] = f(m.group(1)); r['prompt_tokens'] = int(m.group(2)); r['pp_tps'] = f(m.group(4))
    m = last(L, r'eval time =\s+' + NUM + r' ms /\s+(\d+) runs\s+\(\s+' + NUM + r' ms per token,\s+' + NUM + r' tokens per second\)')
    if m:
        r['decode_ms'] = f(m.group(1)); r['decode_tokens'] = int(m.group(2)); r['decode_tps'] = f(m.group(4))
    m = last(L, r'sampling time =\s+' + NUM + r' ms')
    r['samp_ms_per_tok'] = samp_per_tok(f(m.group(1)) if m else None, r.get('decode_tokens'))
    m = last(L, r'llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+), hit rate = ' + NUM + r'%, uploaded = ' + NUM + r' MiB')
    if m:
        r['small_hits'] = int(m.group(1)); r['small_miss'] = int(m.group(2)); r['hit_pct'] = f(m.group(3)); r['upload_MiB'] = f(m.group(4))
    m = last(L, r'llama_moe_cache: large batches: (\d+) experts copied from the cache, ' + NUM + r' MiB')
    if m:
        r['large_copied_MiB'] = f(m.group(2))
    m = last(L, r'need to reduce device memory by ' + NUM + r' MiB'); r['fit_reduce_MiB'] = f(m.group(1)) if m else None
    m = last(L, r'projected to use ' + NUM + r' MiB of device memory vs\. ' + NUM); r['fit_projected_MiB'] = f(m.group(1)) if m else None
    off = last(L, r'offloaded \d+/\d+ layers'); ctx = last(L, r'llama_context: constructing')
    r['offload_to_ctx_s'] = None
    if off and ctx:
        so = [sec(l) for l in L if re.search(r'offloaded \d+/\d+ layers', l)][-1]
        sc = [sec(l) for l in L if 'llama_context: constructing' in l][-1]
        if so is not None and sc is not None:
            r['offload_to_ctx_s'] = round(sc - so, 1)
    r['n_err'] = sum(1 for l in L if re.search(r'^\S* ?E ', l))
    r['device_lost'] = int(any('device lost' in l for l in L))
    r['abort'] = int(any('GGML_ASSERT' in l or 'ggml_abort' in l for l in L))
    r['fit_success'] = int(any('successfully fit params' in l for l in L))
    r['mmap_load'] = int(any('load_mode = mmap' in l for l in L))
    return r


def parse_recovered(path):
    txt = open(path, errors='replace').read()
    r = {}
    m = re.search(r'MoE cache size =\s+' + NUM + r' MiB', txt); r['moe_cache_MiB'] = f(m.group(1)) if m else None
    m = re.search(r'load time =\s+' + NUM + r' ms', txt); r['load_ms'] = f(m.group(1)) if m else None
    m = re.search(r'prompt eval time =\s+' + NUM + r' ms /\s+(\d+) tokens.*?' + NUM + r' tokens per second', txt, re.S)
    if m:
        r['prompt_ms'] = f(m.group(1)); r['prompt_tokens'] = int(m.group(2)); r['pp_tps'] = f(m.group(3))
    m = re.search(r'eval time =\s+' + NUM + r' ms /\s+(\d+) runs.*?' + NUM + r' tokens per second', txt, re.S)
    if m:
        r['decode_ms'] = f(m.group(1)); r['decode_tokens'] = int(m.group(2)); r['decode_tps'] = f(m.group(3))
    m = last(txt.split('\n'), r'sampling time =\s+' + NUM + r' ms')
    r['samp_ms_per_tok'] = samp_per_tok(f(m.group(1)) if m else None, r.get('decode_tokens'))
    m = re.search(r'ubatch <= 8: hits = (\d+), misses = (\d+), hit rate = ' + NUM + r'%, uploaded = ' + NUM + r' MiB', txt)
    if m:
        r['small_hits'] = int(m.group(1)); r['small_miss'] = int(m.group(2)); r['hit_pct'] = f(m.group(3)); r['upload_MiB'] = f(m.group(4))
    return r


def params_from_csv(logdir):
    """Return {tag: row} from results.csv next to the log dir (or in it)."""
    out = {}
    for cand in [os.path.join(logdir, '..', 'results.csv'), os.path.join(logdir, 'results.csv')]:
        if os.path.exists(cand):
            for row in csv.reader(open(cand, errors='replace')):
                if row and not row[0].startswith('tag'):
                    out[row[0]] = row
    return out


def ncm_from_tag(tag):
    m = re.search(r'n(\d+)', tag)
    return int(m.group(1)) if m else None


def arena_from_tag(tag):
    m = re.search(r'\.m(\d+)', tag)
    return int(m.group(1)) if m else None


def build(dirs):
    rows = []
    for d in dirs:
        csvp = params_from_csv(d)
        for path in sorted(glob.glob(os.path.join(d, '*.log')) + glob.glob(os.path.join(d, '*.RECOVERED.txt'))):
            base = os.path.basename(path)
            if base.endswith('.RECOVERED.txt'):
                tag = base[:-len('.RECOVERED.txt')] + '(RECOVERED)'
                r = parse_recovered(path); r['src'] = 'recovered'
            else:
                tag = base[:-4]
                r = parse_log(path)
                if r is None:
                    continue
                r['src'] = 'log'
            row = {'tag': tag, 'src': r.pop('src'), 'dir': d}
            p = csvp.get(tag.replace('(RECOVERED)', ''))
            if p:
                row['status'] = p[8]; row['load_mode'] = p[3]
            else:
                row['status'] = 'no-results-row'
            row.update(r)
            row['ncm'] = ncm_from_tag(tag)
            row['arena_mib'] = arena_from_tag(tag)
            if p:
                # results.csv is authoritative for the harness parameters
                m = re.search(r'\d+', p[4] or ''); row['ncm'] = int(m.group(0)) if m else row['ncm']
                m = re.search(r'\d+', p[2] or ''); row['arena_mib'] = int(m.group(0)) if m else row['arena_mib']
                if row.get('ctx') is None: row['ctx'] = int(p[1])
                if row.get('kv') is None: row['kv'] = p[7]
            if row.get('ncm') is None:
                row['ncm'] = row.get('host_layers')  # log: "impl: N layers" == ncm
            if row.get('ctx') is None and row['src'] == 'recovered':
                sib = [x for x in rows if x['tag'] == tag.replace('(RECOVERED)', '') and x['dir'] == d]
                if sib:
                    for k in ('ctx', 'kv', 'ub', 'threads', 'kv_MiB', 'vk0_model_MiB', 'vkhost_model_MiB', 'compute_vk0_MiB',
                              'compute_vkhost_MiB', 'rs_MiB', 'host_layers', 'n_splits_prompt', 'n_splits_decode', 'load_mode'):
                        if row.get(k) is None and sib[0].get(k) is not None:
                            row[k] = sib[0][k]
            # derived
            if row.get('ttft_s') is None and row.get('load_ms') is not None and row.get('prompt_ms') is not None:
                row['ttft_s'] = round((row['load_ms'] + row['prompt_ms']) / 1000, 2)
            if row.get('decode_tokens') and row.get('upload_MiB') is not None:
                row['upload_MiB_per_decode_tok'] = round(row['upload_MiB'] / row['decode_tokens'], 2)
            if row.get('decode_ms') and row.get('upload_MiB') is not None:
                row['upload_rate_MiB_s'] = round(row['upload_MiB'] / (row['decode_ms'] / 1000), 1)
            rows.append(row)
    return rows


# results4.csv columns -> fact columns, for the metrics results4 is authoritative for
R4_METRICS = {'pp_tps': 'pp_tps', 'decode_tps': 'tg_tps', 'ttft_s': 'ttft_s', 'samp_ms_per_tok': 'samp_ms_per_tok'}


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def digits(s):
    m = re.search(r'\d+', s or '')
    return int(m.group(0)) if m else None


def load_results4(path):
    with open(path, newline='', errors='replace') as fh:
        return {row['tag']: row for row in csv.DictReader(fh) if row.get('tag')}


def merge_results4(rows, r4, path):
    """Merge results4 rows by tag; results4 values win. Tags without a log become results4-only rows."""
    for tag, x in r4.items():
        target = next((r for r in rows if r['tag'] == tag and r['src'] == 'log'), None)
        if target is None:
            target = {'tag': tag, 'src': 'results4', 'dir': os.path.dirname(path), 'status': x.get('status'),
                      'ctx': digits(x.get('ctx')), 'kv': x.get('kv'), 'arena_mib': digits(x.get('arena_mib')),
                      'ncm': digits(x.get('ncm')), 'threads': digits(x.get('threads')), 'ub': digits(x.get('ub'))}
            rows.append(target)
        for key, col in R4_METRICS.items():
            v = num(x.get(col))
            if v is not None:
                target[key] = v
        m = re.match(r'\s*([\d.]+)%', x.get('moe_hit_rate') or '')
        if m and target.get('hit_pct') is None:
            target['hit_pct'] = float(m.group(1))


def finalize(rows):
    for r in rows:
        s = r.get('samp_ms_per_tok')
        r['cpu_throttled'] = None if s is None else int(s > 1.0)


COLS = ['tag', 'src', 'status', 'ctx', 'kv', 'ncm', 'arena_mib', 'host_layers', 'threads', 'ub', 'load_mode', 'mmap_load',
        'load_ms', 'prompt_tokens', 'prompt_ms', 'ttft_s', 'pp_tps', 'decode_tokens', 'decode_ms', 'decode_tps',
        'samp_ms_per_tok', 'cpu_throttled',
        'n_splits_prompt', 'n_splits_decode', 'pp_splits_reserve', 'tg_splits_reserve',
        'vk0_model_MiB', 'vkhost_model_MiB', 'cpu_mapped_MiB', 'kv_MiB', 'rs_MiB', 'moe_cache_MiB',
        'compute_vk0_MiB', 'compute_vkhost_MiB', 'hit_pct', 'small_hits', 'small_miss', 'upload_MiB',
        'upload_MiB_per_decode_tok', 'upload_rate_MiB_s', 'large_copied_MiB', 'fit_projected_MiB', 'fit_reduce_MiB',
        'fit_success', 'offload_to_ctx_s', 'n_err', 'device_lost', 'abort', 'dir']


def sortkey(r):
    return (r.get('ctx') or 0, r['tag'])


def group_key(r):
    return (r.get('ctx') or 0, str(r.get('kv') or ''), r.get('arena_mib') or 0)


def fmt(v, spec=''):
    if v is None or v == '':
        return '-'
    return format(v, spec) if spec else str(v)


HDR = ['tag', 'ctx', 'kv', 'arena', 'ncm', 't', 'pp_tps', 'decode_tps', 'ttft_s', 'hit%', 'samp_ms', 'throttled']


def summary(rows):
    table = []
    for r in sorted(rows, key=sortkey):
        table.append([r['tag'], fmt(r.get('ctx')), fmt(r.get('kv')), fmt(r.get('arena_mib')), fmt(r.get('ncm')),
                      fmt(r.get('threads')), fmt(r.get('pp_tps'), '.2f'), fmt(r.get('decode_tps'), '.2f'),
                      fmt(r.get('ttft_s'), '.2f'), fmt(r.get('hit_pct'), '.1f'), fmt(r.get('samp_ms_per_tok'), '.2f'),
                      '*' if r.get('cpu_throttled') == 1 else ''])
    widths = [max(len(str(x)) for x in col) for col in zip(HDR, *table)] if table else [len(h) for h in HDR]
    print(' | '.join(h.ljust(w) for h, w in zip(HDR, widths)))
    print('-+-'.join('-' * w for w in widths))
    for row in table:
        print(' | '.join(str(v).ljust(w) for v, w in zip(row, widths)))
    print('* = CPU-throttled (samp_ms_per_tok > 1.0)')


def footer(rows):
    ok, groups = {}, {}
    for r in rows:
        k = group_key(r)
        groups.setdefault(k, []).append(r)
        if r.get('cpu_throttled') == 0 and r.get('decode_tps') is not None:
            ok.setdefault(k, []).append(r['decode_tps'])
    print('\nmedian decode_tps of non-throttled rows, per (ctx, kv, arena):')
    for k in sorted(groups, key=lambda k: (k[0], k[1], k[2])):
        vals = ok.get(k)
        n_thr = sum(1 for r in groups[k] if r.get('cpu_throttled') == 1)
        if vals:
            print(f'  ctx={k[0]} kv={k[1]} arena={k[2]}: {statistics.median(vals):.2f} tok/s '
                  f'(n={len(vals)}, throttled excluded={n_thr})')
        else:
            print(f'  ctx={k[0]} kv={k[1]} arena={k[2]}: no non-throttled decode rows (throttled={n_thr})')


def main():
    ap = argparse.ArgumentParser(description='Parse llama-completion -v logs into fact rows and a summary table.')
    ap.add_argument('dirs', nargs='*', help='log directories (default: ~/lin_work/arena_ctx/logs)')
    ap.add_argument('--results4', metavar='PATH', help='merge by tag from this results4.csv (its values win)')
    ap.add_argument('--csv', metavar='OUT', help='also write the fact rows to OUT')
    a = ap.parse_args()

    rows = build(a.dirs or DEFAULT)
    if a.results4:
        merge_results4(rows, load_results4(a.results4), a.results4)
    finalize(rows)
    summary(rows)
    footer(rows)
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, extrasaction='ignore')
            w.writeheader()
            for r in sorted(rows, key=sortkey):
                w.writerow(r)
        print(f'\nwrote {a.csv} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
