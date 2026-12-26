#!/usr/bin/env python3
"""Campaign harness (2026-11-16): one GPU queue (flock), idle check, page-cache drop, cool-down, thermal governor
(SIGSTOP the server at GOV_HI, SIGCONT at GOV_LO - this boot cannot lower the 50 W cap), kill watchdog, repeated requests, CSV."""
import os, sys, json, time, fcntl, signal, subprocess, threading, glob, urllib.request, csv, hashlib, importlib.util
CAMP = os.path.dirname(os.path.abspath(__file__))
LOCK = '/tmp/claude-1000/gpu.lock'
H = [h for h in glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*') if os.path.exists(h + '/temp2_input')][0]
DEV = os.path.dirname(os.path.dirname(H))
HOME = os.path.expanduser('~')
RESULTS = os.path.join(CAMP, 'results.csv')
FIELDS = ['ts','stage','tag','engine','model','ctx_alloc','label','rep','prompt_n','pp','tg','gen_n','wall_s','vram_mib','jct_c','ok','paused_s','jct_avg','gpu_w','note','args']
def rd(p):
    try: return int(open(p).read())
    except Exception: return 0
def fadvise(path):
    try:
        fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    except Exception: pass
def set_cap(w=35):
    s = importlib.util.spec_from_file_location('scf', HOME + '/Projects/intel-mac-llama/engine/linux/smc_cap_follow.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.find_gpu()
    if m.cap_min() <= w <= m.cap_max() and m.read_cap() != w: m.set_cap(w)
    return m.read_cap()
def cool(maxwait=900):
    t0 = time.time()
    while time.time() - t0 < maxwait:
        if rd(H + '/temp1_input') // 1000 <= 65 and rd(H + '/temp2_input') // 1000 <= 68: return
        time.sleep(10)
def busy():
    for p in glob.glob('/proc/[0-9]*/comm'):
        try:
            if open(p).read().strip() in ('llama-server', 'llama-perplexity', 'inferssd-server', 'llama-cli', 'llama-bench'): return p
        except Exception: pass
    return None
def append(rows):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS); 
        if new: w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in FIELDS})
def deadline():
    return int(open(os.path.join(CAMP, 'deadline.epoch')).read())
def port_for(tag): return 20000 + int(hashlib.md5(tag.encode()).hexdigest(), 16) % 9000
GOV_HI = int(os.environ.get("GOV_HI", 95)); GOV_LO = int(os.environ.get("GOV_LO", 88))   # 12-07: 95/88 with fans on (was 85/78; 93/83 without fans overshot to 104-105 C)
class Watch:
    """peak junction/VRAM, kill at jmax, and a duty-cycle governor: pause the server process group at GOV_HI, resume at GOV_LO"""
    def __init__(self, proc, jmax, gov=True):
        self.proc, self.jmax, self.j, self.v, self.stop, self.killed, self.gov = proc, jmax, 0, 0, False, False, gov
        self.paused = 0.0; self.t_pause = None; self.jsum = 0; self.n = 0; self.wsum = 0
    def mark(self): self.j = 0; self.paused = 0.0; self.jsum = 0; self.n = 0; self.wsum = 0
    def cur_paused(self): return self.paused + (time.time() - self.t_pause if self.t_pause else 0)
    def run(self):
        while not self.stop:
            j = rd(H + '/temp2_input') // 1000
            self.j = max(self.j, j); self.v = max(self.v, rd(DEV + '/mem_info_vram_used') >> 20)
            self.jsum += j; self.n += 1; self.wsum += rd(H + '/power1_average') / 1e6
            if j >= self.jmax and not self.killed:
                self.killed = True
                try: os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception: pass
            elif self.gov and not self.killed:
                try:
                    if self.t_pause is None and j >= GOV_HI: os.killpg(self.proc.pid, signal.SIGSTOP); self.t_pause = time.time()
                    elif self.t_pause is not None and j <= GOV_LO: os.killpg(self.proc.pid, signal.SIGCONT); self.paused += time.time() - self.t_pause; self.t_pause = None
                except Exception: pass
            time.sleep(0.5)
def session(stage, tag, engine, argv, env, model, ctx, reqs, jmax=int(os.environ.get("JMAX", 102)), note='', cap=50, ready=900, gov=True, body_extra=None, prep=None):
    """reqs: list of (label, promptfile, npred, reps). One server, many requests."""
    if time.time() > deadline() - 1800 and not os.environ.get('CAMP_FORCE'):
        print('PAST experiment cutoff, skipping', tag); return []
    with open(LOCK, 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for _ in range(30):  # a just-killed server can take a few seconds to be reaped
            b = busy()
            if not b: break
            time.sleep(2)
        if b: print('BUSY', b); return []
        for sh in ([model] + glob.glob(model.replace('-00001-of-', '-0000*-of-'))): fadvise(sh)
        set_cap(cap); cool()
        port = port_for(tag); log = os.path.join(CAMP, 'logs', tag + '.log'); os.makedirs(os.path.dirname(log), exist_ok=True)
        full = [a.replace('@PORT@', str(port)) for a in argv]
        e = dict(os.environ); e.update(env)
        srv = subprocess.Popen(full, env=e, stdout=open(log, 'w'), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        w = Watch(srv, jmax, gov); th = threading.Thread(target=w.run, daemon=True); th.start()
        rows = []; base = dict(ts=time.strftime('%F %T'), stage=stage, tag=tag, engine=engine, model=os.path.basename(model), ctx_alloc=ctx, args=' '.join(a for a in argv if a != '@PORT@')[:300])
        try:
            t0 = time.time(); okh = False
            while time.time() - t0 < ready:
                if srv.poll() is not None: break
                try:
                    if b'ok' in urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3).read(): okh = True; break
                except Exception: pass
                time.sleep(3)
            if not okh: rows.append(dict(base, label='load', ok=0, note='server failed to start ' + note)); raise RuntimeError('no start')
            if prep: prep(port)
            for label, pf, npred, reps in reqs:
                prompt = open(pf).read()
                for r in range(reps):
                    if time.time() > deadline() - 900 and not os.environ.get('CAMP_FORCE'): break
                    t1 = time.time(); w.mark()
                    try:
                        body = json.dumps({'prompt': prompt, 'n_predict': npred, 'cache_prompt': False, 'ignore_eos': True, 'temperature': 0, **(body_extra or {})}).encode()
                        d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body, {'Content-Type': 'application/json'}), timeout=5400))
                        t = d['timings']
                        with open(os.path.join(CAMP, 'logs', 'marks.csv'), 'a') as mk:
                            mk.write(f"{tag},{label},{r + 1},{t1:.2f},{t['prompt_ms']:.0f},{t['predicted_ms']:.0f},{t.get('draft_n', '')},{t.get('draft_n_accepted', '')}\n")
                        rows.append(dict(base, text=d.get('content',''), label=label, rep=r + 1, prompt_n=t['prompt_n'], pp=round(t['prompt_per_second'], 1), tg=round(t['predicted_per_second'], 2), gen_n=t['predicted_n'], wall_s=round(time.time() - t1), vram_mib=w.v, jct_c=w.j, ok=1, paused_s=round(w.cur_paused()), jct_avg=round(w.jsum / max(w.n, 1)), gpu_w=round(w.wsum / max(w.n, 1)), note=note))
                    except Exception as ex:
                        rows.append(dict(base, label=label, rep=r + 1, ok=0, vram_mib=w.v, jct_c=w.j, note=('watchdog ' if w.killed else '') + str(ex)[:80])); raise
        except Exception as ex:
            pass
        finally:
            w.stop = True
            try: os.killpg(srv.pid, signal.SIGKILL)
            except Exception: pass
            try: srv.wait(timeout=30)
            except Exception: pass
            append(rows)
        for r in rows: print(tag, r['label'], r.get('rep'), 'pp', r.get('pp'), 'tg', r.get('tg'), 'vram', r.get('vram_mib'), 'jct', r.get('jct_c'), 'paused', r.get('paused_s'), 'W', r.get('gpu_w'), 'ok', r['ok'], r.get('note', '')[:60], flush=True)
        return rows

def ppl(stage, tag, binp, model, corpus, env, ncmoe, chunks=16, extra=(), cap=50, cache=None):
    """teacher-forced perplexity, ctx 512, under the GPU lock"""
    if time.time() > deadline() - 1800 and not os.environ.get('CAMP_FORCE'): return None
    with open(LOCK, 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if busy(): print('BUSY'); return None
        fadvise(model); set_cap(cap); cool(300)
        argv = [binp, '-m', model, '-f', corpus, '--chunks', str(chunks), '-c', '512', '-b', '512', '-ub', '512', '-ngl', '99', '-fa', '1', '--n-cpu-moe', str(ncmoe), '--load-mode', 'none', '-t', '8'] + list(extra)
        if cache: argv += ['--moe-cache-mib', str(cache)]
        e = dict(os.environ); e.update(env)
        log = os.path.join(CAMP, 'logs', tag + '.log'); t0 = time.time()
        p = subprocess.Popen(argv, env=e, stdout=open(log, 'w'), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        w = Watch(p, 103); threading.Thread(target=w.run, daemon=True).start()
        try: p.wait(timeout=1500)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
        w.stop = True
        import re
        m = re.findall(r'Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)', open(log, errors='ignore').read())
        r = dict(ts=time.strftime('%F %T'), stage=stage, tag=tag, engine=os.path.basename(os.path.dirname(os.path.dirname(binp))), model=os.path.basename(model), label='ppl:' + os.path.basename(corpus), tg=(m[-1][0] if m else ''), note=('+/-' + m[-1][1] if m else 'FAILED'), ok=int(bool(m)), wall_s=round(time.time() - t0), args=' '.join(argv[1:])[:300])
        append([r]); print(tag, r['label'], 'PPL', r['tg'], r['note'], flush=True); return r
