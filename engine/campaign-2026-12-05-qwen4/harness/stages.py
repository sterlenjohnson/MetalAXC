#!/usr/bin/env python3
"""2026-12-05 campaign: Qwen4-35B-A3B on the 5600M. python3 stages.py <stage> [args]"""
import re
import sys, os, json, subprocess, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camp import *
C = CAMP; M = HOME + '/models/'
Q4 = {'iq2xs': M + 'qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf', 'ink': M + 'inkling2/Inkling-2-Mini-UD-IQ2_XXS.gguf'}
QW36 = M + 'Qwen3.6-35B-A3B-UD-IQ2_M.gguf'
BIN = {'up': HOME + '/llama.cpp-q4/build/bin/', 'up1116': HOME + '/llama.cpp-up1116/build/bin/',
       'av': HOME + '/avalon-q4/build-gfx1010/bin/', 'upf': HOME + '/llama.cpp-q4f/build/bin/', 'ups': HOME + '/llama.cpp-q4s/build/bin/',
       'upd': HOME + '/llama.cpp-q4d/build/bin/', 'upm': HOME + '/llama.cpp-q4m/build/bin/', 'upk': HOME + '/llama.cpp-q4k/build/bin/', 'ups2': HOME + '/llama.cpp-q4s2/build/bin/',
       'uph': HOME + '/llama.cpp-q4h/build/bin/', 'uph11': HOME + '/llama.cpp-q4h/build/bin/',
       'uph12': HOME + '/llama.cpp-q4h2/build/bin/', 'upv': HOME + '/llama.cpp-q4v/build/bin/'}
VK = {'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM': '1', 'GGML_VK_VISIBLE_DEVICES': '1'}
HIP = {'HSA_OVERRIDE_GFX_VERSION': '10.1.0'}
ENV = {'up': VK, 'up1116': VK, 'av': HIP, 'upf': VK, 'ups': VK, 'upd': VK, 'upm': VK, 'uph': HIP, 'uph11': {}, 'uph12': {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}, 'upv': VK, 'upk': VK, 'ups2': VK}
P = lambda n: f'{C}/{n}.txt'

def args(eng, model, ctx=131072, ub=1024, t=8, ncmoe=26, cache=None, kv='q4_0', lm='none', extra=()):
    a = [BIN[eng] + 'llama-server', '-m', model, '-ngl', '99', '-fa', '1', '-ctk', kv, '-ctv', kv, '-c', str(ctx), '-b', str(ub), '-ub', str(ub),
         '-t', str(t), '--host', '127.0.0.1', '--port', '@PORT@', '--n-cpu-moe', str(ncmoe), '-np', '1']
    if lm: a += ['--load-mode', lm]
    if cache: a += ['--moe-cache-mib', str(cache)]
    return a + list(extra)
R2 = [('2k', P('p2k'), 64, 2)]
R28 = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 2)]
RD = [('d2k_a', P('d2k_a'), 256, 1), ('d2k_b', P('d2k_b'), 256, 1), ('d2k_c', P('d2k_c'), 256, 1)]
def q4(stage, tag, eng='up', reqs=R28, q='iq2xs', env=None, note='', gov=True, prep=None, **kw):
    e = dict(ENV[eng]); e.update(env or {}); e = {k: v for k, v in e.items() if v is not None}   # None unsets a default
    m = Q4[q]
    return session(stage, tag, eng, args(eng, m, **kw), e, m, kw.get('ctx', 131072), reqs, note=note or tag, gov=gov, prep=prep)

# ---- quality: code check + perplexity + probe
CASES = [("def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n", "assert [is_prime(x) for x in (0,1,2,3,4,17,18,97)] == [False,False,True,True,False,True,False,True]"),
         ("def fib(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number with fib(0)=0, fib(1)=1.\"\"\"\n", "assert [fib(i) for i in range(10)] == [0,1,1,2,3,5,8,13,21,34]"),
         ("def reverse_words(s: str) -> str:\n    \"\"\"Reverse the order of the words in s, separated by single spaces.\"\"\"\n", "assert reverse_words('a bc def') == 'def bc a' and reverse_words('x') == 'x'"),
         ("def gcd(a: int, b: int) -> int:\n    \"\"\"Return the greatest common divisor of a and b using Euclid's algorithm.\"\"\"\n", "assert gcd(12, 18) == 6 and gcd(7, 13) == 1 and gcd(0, 5) == 5"),
         ("def is_palindrome(s: str) -> bool:\n    \"\"\"Return True if s reads the same forwards and backwards, ignoring case.\"\"\"\n", "assert is_palindrome('Level') and not is_palindrome('abc') and is_palindrome('')"),
         ("def flatten(xs: list) -> list:\n    \"\"\"Flatten a list of lists by one level.\"\"\"\n", "assert flatten([[1, 2], [3], []]) == [1, 2, 3]")]
def codecheck(tag, eng, ncmoe, q='iq2xs', extra=(), cache=None, kv='q4_0', env=None):
    n = len(CASES); m = Q4[q]
    for i, (pr, test) in enumerate(CASES): open(f'{C}/code_{i}.txt', 'w').write(pr)
    e = dict(ENV[eng]); e.update(env or {})
    rows = session('code', tag, eng, args(eng, m, ctx=4096, ub=512, ncmoe=ncmoe, cache=cache, extra=extra, kv=kv), e, m, 4096,
                   [(f'code{i}', f'{C}/code_{i}.txt', 160, 1) for i in range(n)], body_extra={'ignore_eos': False})
    ok = 0
    for i, r in enumerate(rows):
        txt = r.get('text', '') if r.get('ok') else ''
        open(f'{C}/logs/{tag}_gen{i}.txt', 'w').write(txt)
        body = txt.split('\n\n\n')[0].split('\ndef ')[0].split('\nif __name__')[0].split('\nprint(')[0].split('\n```')[0].split('\n#')[0]
        src = CASES[i][0] + body + '\n' + CASES[i][1] + '\n'
        try: ok += subprocess.run(['python3', '-I', '-c', src], capture_output=True, timeout=10).returncode == 0
        except Exception: pass
    append([dict(ts=time.strftime('%F %T'), stage='code', tag=tag + '_result', engine=eng, model=os.path.basename(m), label='code_pass', tg=f'{ok}/{n}', ok=1)])
    print(tag, 'code pass', f'{ok}/{n}', flush=True)
def ppl3(stage, tag, eng, ncmoe, q='iq2xs', cache=None, extra=(), chunks=16, corpora=('prose', 'docs', 'code'), env=None):
    e = dict(ENV[eng]); e.update(env or {})
    for c in corpora:
        ppl(stage, f'{tag}_{c}', BIN[eng] + 'llama-perplexity', Q4[q], f'{C}/ppl_{c}.txt', e, ncmoe, chunks=chunks, cache=cache, extra=extra)
PROBES = ["def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n    if n < ",
          "The year was 19", "x = [1, 2, 3]\ny = x[0] + ", "The capital of France is"]
def probe(tag):
    def run(port):
        out = []
        for p in PROBES:
            body = json.dumps({'prompt': p, 'n_predict': 12, 'n_probs': 5, 'temperature': 0, 'cache_prompt': False}).encode()
            d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body, {'Content-Type': 'application/json'}), timeout=600))
            out.append({'prompt': p, 'content': d.get('content'), 'probs': d.get('completion_probabilities')})
            print('PROBE', repr(p[-30:]), '->', repr(d.get('content')), flush=True)
        chat = json.dumps({'messages': [{'role': 'user', 'content': 'Write a Python function is_prime(n) that returns True if n is prime. Code only.'}],
                           'max_tokens': 400, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}).encode()
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', chat, {'Content-Type': 'application/json'}), timeout=900))
            out.append({'chat': d['choices'][0]['message']}); print('CHAT', repr(d['choices'][0]['message'].get('content', ''))[:400], flush=True)
        except Exception as ex: out.append({'chat_error': str(ex)[:200]}); print('CHAT ERR', ex, flush=True)
        json.dump(out, open(f'{C}/logs/{tag}_probe.json', 'w'), indent=1)
    return run

def stage_S0():
    """smoke: loads on Vulkan? correct output? VRAM at a conservative n-cpu-moe; short context"""
    nc = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    q4('S0-smoke', f'S0_up_n{nc}', ctx=8192, ncmoe=nc, reqs=R2, prep=probe(f'S0_up_n{nc}'))
def stage_FIT():
    """find the smallest n-cpu-moe that fits at 131072 context (VRAM <= ~7.9 GB, no spill collapse)"""
    for nc in [int(x) for x in sys.argv[2:]]:
        q4('FIT', f'FIT_up_n{nc}', ncmoe=nc, reqs=R2)
AVENV = {'GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB': '128'}
def avs(stage, tag, extra, reqs, ctx=131072, ub=1024, ncmoe=None, env=None, prep=None, lm='none'):
    """Avalon HIP: ncmoe=None leaves placement to its --fit (default on) and its expert cache"""
    m = Q4['iq2xs']
    a = [BIN['av'] + 'llama-server', '-m', m, '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-c', str(ctx), '-b', str(ub), '-ub', str(ub),
         '-t', '8', '--host', '127.0.0.1', '--port', '@PORT@', '-np', '1']
    if lm: a += ['--load-mode', lm]
    if ncmoe is not None: a += ['-ngl', '99', '--n-cpu-moe', str(ncmoe)]
    e = dict(HIP); e.update(env or {})
    return session(stage, tag, 'av', a + list(extra), e, m, ctx, reqs, note=tag, prep=prep)
def stage_AV():
    """Avalon (HIP gfx1010): smoke + its Qwen4 expert cache vs plain n-cpu-moe"""
    nc = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    R = R2 + RD[:1]
    avs('AV-avalon', f'AV_n{nc}_cacheoff', ['--moe-cache', 'off'], R, ncmoe=nc, prep=probe(f'AV_n{nc}_cacheoff'))
    avs('AV-avalon', 'AV_fit_cacheauto', [], R, env=AVENV)
    avs('AV-avalon', f'AV_n{nc}_cacheon', ['--moe-cache', 'on'], R, ncmoe=nc, env=AVENV)
def stage_UB():
    """upstream: micro-batch sweep at the fitted n-cpu-moe (prefill = fewer expert uploads per token)"""
    nc = int(sys.argv[2])
    for ub in (512, 2048, 1024):
        q4('UB', f'UB_upf_n{nc}_ub{ub}', eng='upf', ncmoe=nc, ub=ub, reqs=R28)
def stage_MC():
    """upstream expert cache: honest decode (3 distinct prompts) with 0 / 448 / 640 MiB"""
    nc = int(sys.argv[2]); ub = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
    for c in (0, 448, 640):
        q4('MC', f'MC_upf_n{nc}_ub{ub}_c{c}', eng='upf', ncmoe=nc, ub=ub, cache=c, reqs=RD + R2)


def stage_PROF():
    """Vulkan per-op timings during decode (perf logger) and the CPU-layer slope: n-cpu-moe 24 vs 40 (all experts on CPU)"""
    q4('PROF', 'PROF_up_n24_vkperf', ctx=8192, ncmoe=24, reqs=[('2k', P('p2k'), 48, 1)], env={'GGML_VK_PERF_LOGGER': '1', 'GGML_VK_PERF_LOGGER_FREQUENCY': '10'}, gov=True)
    q4('PROF', 'PROF_up_n40', ctx=8192, ncmoe=40, reqs=R2)
    q4('PROF', 'PROF_up_n24_t6', ctx=8192, ncmoe=24, t=6, reqs=R2)
    q4('PROF', 'PROF_up_n24_t16', ctx=8192, ncmoe=24, t=16, reqs=R2)
def stage_FU():
    """fusion A/B, same session, interleaved: master vs master + #33710 + #33412 (generated epilogue fusion)"""
    nc = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    for eng in ('up', 'upf', 'up', 'upf'):
        q4('FU-fusion', f'FU_{eng}_n{nc}_' + time.strftime('%H%M'), eng=eng, ncmoe=nc, reqs=RD + R2)
def stage_FUQ():
    """fusion quality: probe + code check + perplexity on both engines"""
    for eng in ('upf', 'up'):
        session('FUQ', f'FUQ_{eng}_probe', eng, args(eng, Q4['iq2xs'], ctx=4096, ub=512, ncmoe=24), ENV[eng], Q4['iq2xs'], 4096, [], prep=probe(f'FUQ_{eng}'))
        codecheck(f'FUQ_{eng}', eng, 24)
        ppl3('FUQ-ppl', f'FUQ_{eng}', eng, 24, chunks=8)
def stage_CX():
    """trade context for GPU expert layers (KV is small on Qwen4: 10 attention layers)"""
    for ctx, nc in ((65536, 22), (32768, 22), (32768, 21)):
        q4('CX', f'CX_upf_c{ctx}_n{nc}', eng='upf', ctx=ctx, ncmoe=nc, reqs=RD + R2)
def stage_SUB():
    """Vulkan nodes per submit (default 100): smaller = GPU starts earlier, bigger = fewer submits"""
    for n in (30, 300):
        q4('SUB', f'SUB_upf_n24_nps{n}', eng='upf', ncmoe=24, reqs=RD + R2, env={'GGML_VK_MAX_NODES_PER_SUBMIT': str(n)})
    q4('SUB', 'SUB_upf_n24_nps100', eng='upf', ncmoe=24, reqs=RD + R2)
S = HOME + '/models/qwen4/strata/'
def strata_run(tag, tokfile, extra=(), max_new=64, ctx=8192, env=None, timeout=1500, build='build-q4lite-hip', hip=None):
    """Strata one-shot generate under the GPU lock with the thermal watch; returns the log text"""
    argv = [HOME + '/strata-q4/' + build + '/strata', '--pack', S + 'pack', '--native', S + 'qwen4-iq2xs-trunk40.gguf',
            '--native-dense-gguf', S + 'qwen4-iq2xs-trunk40.gguf', '--ple-gguf', Q4['iq2xs'].replace('00001-of', '00002-of'),
            '--expert-profile', S + 'expert-profile.bin', '--expert-cache', 'auto', '--prefill', '1024', '--max-context', str(ctx),
            '--kv', 'int8', '--vram-reserve-mib', '256', '--max-new', str(max_new), '--spec', '2', '--tokens-file', tokfile] + list(extra)
    e = dict(os.environ); e.update(hip or HIP); e['STRATA_NO_ARENA_THP'] = '1'; e.update(env or {})
    with open(LOCK, 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if busy(): print('BUSY'); return ''
        for sh in (S + 'qwen4-iq2xs-trunk40.gguf', Q4['iq2xs'].replace('00001-of', '00002-of')): fadvise(sh)
        cool()
        log = os.path.join(C, 'logs', tag + '.log'); t0 = time.time()
        p = subprocess.Popen(argv, env=e, stdout=open(log, 'w'), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        w = Watch(p, 103); threading.Thread(target=w.run, daemon=True).start()
        try: p.wait(timeout=timeout)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
        w.stop = True
        txt = open(log, errors='ignore').read()
        append([dict(ts=time.strftime('%F %T'), stage='ST-strata', tag=tag, engine='strata', model='trunk40', label=os.path.basename(tokfile), wall_s=round(time.time() - t0),
                     vram_mib=w.v, jct_c=w.j, paused_s=round(w.cur_paused()), ok=int(p.returncode == 0), note=('watchdog ' if w.killed else '') + f'rc={p.returncode}', args=' '.join(argv[1:])[:300])])
        print(tag, 'rc', p.returncode, 'vram', w.v, 'jct', w.j, 'paused', round(w.cur_paused()), 'wall', round(time.time() - t0), flush=True)
        return txt
def stage_ST():
    """Strata (HIP gfx1010, q4_lite geometry): smoke on the 2k prompt"""
    strata_run('ST_smoke_p2k', f'{C}/tok_p2k.txt')
def stage_CX2():
    """32k context buys GPU expert layers: n20 / n19 (VRAM at n22 was 7204)"""
    for nc in (20, 19):
        q4('CX', f'CX_upf_c32768_n{nc}_ub2048', eng='upf', ctx=32768, ncmoe=nc, ub=2048, reqs=RD + R2)
def stage_TH():
    """CPU threads vs shared-heatpipe heat: distinct prompts, 256 tokens each, t 6/8/7"""
    for t in (6, 8, 7):
        q4('TH', f'TH_upf_n24_ub2048_t{t}', eng='upf', ncmoe=24, ub=2048, t=t, reqs=RD + R2)
LAD = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 2), ('16k', P('p16k'), 64, 2), ('32k', P('p32k'), 64, 1), ('64k', P('p64k'), 64, 1)]
def ok_label(rows, lab): return any(r.get('label') == lab and r.get('ok') == 1 for r in rows)
def stage_L():
    """performance over context, recommended config; 100k and 128k in fresh sessions with fallbacks"""
    nc = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    q4('L-ladder', f'L_upf_n{nc}_ub2048', eng='upf', ncmoe=nc, ub=2048, reqs=LAD)
    q4('L-ladder', f'L_upf_n{nc}_ub2048_c100k', eng='upf', ncmoe=nc, ub=2048, ctx=102400, reqs=[('100k', P('p100k'), 64, 1)])
    r = q4('L-ladder', f'L_upf_n{nc}_ub2048_128k', eng='upf', ncmoe=nc, ub=2048, reqs=[('128k', P('p124k'), 64, 1)])
    if not ok_label(r, '128k'):
        q4('L-ladder', f'L_upf_n{nc}_ub1024_128k', eng='upf', ncmoe=nc, ub=1024, reqs=[('128k', P('p124k'), 64, 1)])
def stage_L0():
    """baseline ladder: master build, ub 1024 (the out-of-the-box config), 2k-32k"""
    q4('L-ladder', 'L_up_n24_ub1024', eng='up', ncmoe=24, ub=1024, reqs=LAD[:4])
def stage_SUB2():
    """nodes per submit 30 vs 100, interleaved twice, ub 2048"""
    for n in (30, 100, 30, 100):
        q4('SUB2', f'SUB2_upf_n24_ub2048_nps{n}_' + time.strftime('%H%M'), eng='upf', ncmoe=24, ub=2048, reqs=RD + R2,
           env={'GGML_VK_MAX_NODES_PER_SUBMIT': str(n)})
def tele(tag):
    """prep hook: start telemetry.py on the running server (it exits with the server)"""
    def run(port):
        pid = subprocess.run(['pgrep', '-n', '-x', 'llama-server'], capture_output=True, text=True).stdout.strip()
        if pid: subprocess.Popen(['python3', '-I', f'{C}/telemetry.py', pid, f'{C}/logs/{tag}_tele.csv', '4'])
    return run
def stage_TEL():
    """telemetry of the recommended config: honest decode prompts, 2k, 8k, 32k"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)]
    q4('TEL', 'TEL_upf_n24_ub2048', eng='upf', ncmoe=24, ub=2048, reqs=R, prep=tele('TEL_upf_n24_ub2048'))
SPEC_PROMPTS = [
    ('edit', 'Here is some Python code:\n\n```python\n' + open(f'{C}/spec_code.txt').read() + '\n```\n\nReturn the same code unchanged except: rename the function `cool` to `wait_cool`. Output only the full code.'),
    ('summary', 'Summarize this text in about 150 words:\n\n' + open(f'{C}/d2k_a.txt').read()[:6000]),
    ('prose', 'Explain in about 200 words how a laptop heat pipe moves heat from the GPU to the fins.'),
]
def spec_prep(tag):
    """prep hook: chat requests (thinking off, temperature 0, 256 tokens), timings + draft stats into results.csv"""
    def run(port):
        rows = []
        for lab, msg in SPEC_PROMPTS:
            for rep in range(2):
                t1 = time.time()
                body = json.dumps({'messages': [{'role': 'user', 'content': msg}], 'max_tokens': 256, 'temperature': 0,
                                   'chat_template_kwargs': {'enable_thinking': False}}).encode()
                try:
                    d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'}), timeout=1800))
                    t = d.get('timings', {})
                    note = f"draft {t.get('draft_n', 0)} accepted {t.get('draft_n_accepted', 0)}"
                    rows.append(dict(ts=time.strftime('%F %T'), stage='SPEC', tag=tag, engine='upf', label=lab, rep=rep + 1, prompt_n=t.get('prompt_n'),
                                     pp=round(t.get('prompt_per_second', 0), 1), tg=round(t.get('predicted_per_second', 0), 2), gen_n=t.get('predicted_n'),
                                     wall_s=round(time.time() - t1), ok=1, note=note))
                    open(f'{C}/logs/{tag}_{lab}{rep}.txt', 'w').write(d['choices'][0]['message'].get('content', ''))
                    print(tag, lab, rep + 1, 'tg', rows[-1]['tg'], note, flush=True)
                except Exception as ex:
                    rows.append(dict(ts=time.strftime('%F %T'), stage='SPEC', tag=tag, label=lab, rep=rep + 1, ok=0, note=str(ex)[:80])); print(tag, lab, 'ERR', ex, flush=True)
        append(rows)
    return run
SPEC_CFG = {'none': [], 'ngram-simple': ['--spec-type', 'ngram-simple'], 'ngram-mod': ['--spec-type', 'ngram-mod'],
            'mtp1': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '1'], 'mtp2': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'],
            'mtp3': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3'], 'suffix': ['--spec-type', 'ngram-suffix'], 'suffix+mtp2': ['--spec-type', 'ngram-suffix,draft-mtp', '--spec-draft-n-max', '2']}
def stage_SPEC():
    """speculative decoding on the 5600M: none / n-gram lookup / MTP (/ ngram-suffix with the PR build)"""
    for name in (sys.argv[2:] or ('none', 'ngram-simple', 'ngram-mod', 'suffix', 'mtp1', 'mtp2', 'mtp3', 'none')):
        eng = 'ups' if name.startswith('suffix') else 'upf'
        tag = f'SPEC_{eng}_{name}_' + ('high_' if open(DEV + '/power_dpm_force_performance_level').read().strip() == 'high' else '') + time.strftime('%H%M')
        q4('SPEC', tag, eng=eng, ncmoe=25, ub=1024, ctx=32768, reqs=[], extra=['--jinja'] + SPEC_CFG[name], prep=spec_prep(tag))
GPU_ID = '1002:7360-106B:021E-0000:03:00.0'
def lact(command, a):
    out = subprocess.run(['ncat', '-U', '/run/lactd.sock'], input=json.dumps({'command': command, 'args': a}) + '\n', capture_output=True, text=True, timeout=5)
    return out.stdout.strip()
def confirm():
    time.sleep(0.6); lact('confirm_pending_config', {'command': 'confirm'}); time.sleep(0.6)
def restore_gpu():
    """back to the boot state: perf level auto, profile 0, all DPM states enabled"""
    lact('set_enabled_power_states', {'id': GPU_ID, 'kind': 'core_clock', 'states': [0, 1]}); confirm()
    lact('set_enabled_power_states', {'id': GPU_ID, 'kind': 'memory_clock', 'states': [0, 1, 2, 3]}); confirm()
    lact('set_performance_level', {'id': GPU_ID, 'performance_level': 'manual'}); confirm()
    lact('set_power_profile_mode', {'id': GPU_ID, 'index': 0, 'custom_heuristics': []}); confirm()
    lact('set_power_profile_mode', {'id': GPU_ID, 'index': None, 'custom_heuristics': []}); confirm()
    lact('set_performance_level', {'id': GPU_ID, 'performance_level': 'auto'}); confirm()
    print('restored', [l for l in open(DEV + '/pp_power_profile_mode').read().splitlines() if '*' in l], open(DEV + '/power_dpm_force_performance_level').read().strip(), flush=True)
def memstates(states):
    lact('set_performance_level', {'id': GPU_ID, 'performance_level': 'manual'}); confirm()
    r = lact('set_enabled_power_states', {'id': GPU_ID, 'kind': 'memory_clock', 'states': states}); confirm()
    print('mclk', states, r[:120], open(DEV + '/pp_dpm_mclk').read().replace(chr(10), ' '), flush=True)
def perflevel(lv):
    lact('set_performance_level', {'id': GPU_ID, 'performance_level': lv}); confirm()
    print('perf level', open(DEV + '/power_dpm_force_performance_level').read().strip(), flush=True)
def stage_CLK():
    """GPU clock levers seen in telemetry (HBM drops to 316 MHz while busy; uploads never use the DMA engine)"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    def run(name, env=None):
        tag = f'CLK_upf_{name}_' + time.strftime('%H%M')
        q4('CLK', tag, eng='upf', ncmoe=24, ub=2048, reqs=R, env=env, prep=tele(tag))
    try:
        run('auto')
        memstates([3]); run('mclk770')
        restore_gpu(); perflevel('high'); run('perfhigh')
        restore_gpu(); run('xferq', env={'GGML_VK_ASYNC_USE_TRANSFER_QUEUE': '1'})
        run('auto')
    finally:
        restore_gpu()
def stage_SPEC2():
    """combined drafter, and the drafters with GPU performance level high"""
    try:
        sys.argv[2:] = ['suffix+mtp2']; stage_SPEC()
        perflevel('high'); sys.argv[2:] = ['none', 'mtp2', 'suffix+mtp2']; stage_SPEC()
    finally:
        restore_gpu()
DFM = M + 'qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf'
DF = lambda n, *more: ['-md', DFM, '-ngld', '99', '--spec-type', ','.join(more + ('draft-dflash2',)), '--spec-draft-n-max', str(n)]
SPEC_CFG.update({'df3': DF(3), 'df5': DF(5), 'df7': DF(7), 'suffix+df5': DF(5, 'ngram-suffix'), 'suffix+df3': DF(3, 'ngram-suffix')})
def spec_run(names, eng, ncmoe=26, env=None, label='', q='iq2xs', ub=1024):
    for name in names:
        tag = f'SPEC_{eng}_{name}{label}_' + ('high_' if open(DEV + '/power_dpm_force_performance_level').read().strip() == 'high' else '') + time.strftime('%H%M')
        q4('SPEC', tag, eng=eng, q=q, ncmoe=ncmoe, ub=ub, ctx=32768, reqs=[], env=env, extra=['--jinja'] + SPEC_CFG[name], prep=spec_prep(tag))
def stage_DF():
    """DFlash2 (RadixArk Qwen4 drafter, Q8_0) on PR #33695, against none and MTP-2 on the same build, n-cpu-moe 26 for the drafter's VRAM"""
    spec_run(sys.argv[2:] or ('none', 'mtp2', 'df3', 'df5', 'df7', 'suffix+df5', 'none'), 'upd')
def stage_MOE():
    """Vulkan MoE PRs #33745 (fused gate+up / down+sum) + #33170 (topk_moe): decode-only A/B, upd vs upm, alternating"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    for rep in range(2):
        for eng in ('upd', 'upm'):
            q4('MOE', f'MOE_{eng}_r{rep}_' + time.strftime('%H%M'), eng=eng, ncmoe=24, ub=2048, reqs=R)
def stage_MOEQ():
    """quality of the MoE fusion build"""
    ppl3('MOEQ', 'MOEQ_upm', 'upm', 24); codecheck('MOEQ_upm_code', 'upm', 24)
def stage_DEN():
    """density gate (#27332) for draft-verify batches > 8 tokens: suffix drafter with and without GGML_VK_MMVID_DENSITY"""
    for rep in range(2):
        spec_run(['suffix'], 'upm', ncmoe=25)
        spec_run(['suffix'], 'upm', ncmoe=25, env={'GGML_VK_MMVID_DENSITY': '1'}, label='den')
def stage_RADV():
    """RADV knobs on the best build: wave32 compute (RADV_PERFTEST=cswave32) vs default, decode-only, alternating"""
    R = RD + [('2k', P('p2k'), 64, 1)]
    eng = sys.argv[2] if len(sys.argv) > 2 else 'upm'
    for rep in range(2):
        q4('RADV', f'RADV_{eng}_def_r{rep}_' + time.strftime('%H%M'), eng=eng, ncmoe=24, ub=2048, reqs=R)
        q4('RADV', f'RADV_{eng}_cs32_r{rep}_' + time.strftime('%H%M'), eng=eng, ncmoe=24, ub=2048, reqs=R, env={'RADV_PERFTEST': 'cswave32'})
def stage_BUILD():
    """build a worktree between measurements (never during one): BUILD:q4m"""
    d = HOME + '/llama.cpp-' + sys.argv[2]
    r = subprocess.run(f'cmake --build {d}/build -j8 --target llama-server llama-perplexity >> {d}/build.log 2>&1', shell=True)
    print('BUILD', d, 'rc', r.returncode, flush=True)
def stage_KV():
    """KV cache type at long prefill (only 10 attention layers, so f16 KV is cheap): q4_0 vs q8_0 vs f16, 32k context"""
    R = [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)]
    eng = sys.argv[2] if len(sys.argv) > 2 else 'upm'
    for kv in ('q4_0', 'q8_0', 'f16', 'q4_0'):
        q4('KV', f'KV_{eng}_{kv}_' + time.strftime('%H%M'), eng=eng, ncmoe=24, ub=2048, ctx=40960, kv=kv, reqs=R)
SPEC_CFG.update({'df5p3': DF(5) + ['--spec-draft-p-min', '0.3'], 'df5p6': DF(5) + ['--spec-draft-p-min', '0.6'],
                 'df7p6': DF(7) + ['--spec-draft-p-min', '0.6'], 'mtp+df5p6': DF(5, 'draft-mtp') + ['--spec-draft-p-min', '0.6']})
def stage_DF2():
    """DFlash2 with the selector cutoff (--spec-draft-p-min) so prose drafts stop early; MTP chained in front"""
    spec_run(sys.argv[2:] or ('df5p3', 'df5p6', 'df7p6', 'mtp+df5p6', 'mtp2'), 'upd')
def stage_KV2():
    """confirm KV type at 64k context: warm-up request first, then 8k and 32k"""
    R = [('warm', P('p2k'), 16, 1), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)]
    for kv in ('f16', 'q8_0', 'q4_0', 'q8_0', 'f16'):
        q4('KV2', f'KV2_upm_{kv}_' + time.strftime('%H%M'), eng='upm', ncmoe=24, ub=2048, ctx=65536, kv=kv, reqs=R)
IDS = M + 'inkling2/dspark-Inkling-2-Mini-Q8_0.gguf'
SPEC_CFG.update({'ds3': ['-md', IDS, '-ngld', '99', '--spec-type', 'draft-dspark', '--spec-draft-n-max', '3'],
                 'ds5p6': ['-md', IDS, '-ngld', '99', '--spec-type', 'draft-dspark', '--spec-draft-n-max', '5', '--spec-draft-p-min', '0.6'],
                 'ink_suffix': ['--spec-type', 'ngram-suffix']})
def stage_INKFIT():
    """Inkling 2 Mini IQ2_XXS: how few expert layers on CPU fit 8 GB (24 layers; 32k ctx, ub 1024), decode + prefill each"""
    for n in sys.argv[2:] or ('2', '4', '6', '9'):
        q4('INK', f'INK_upm_n{n}_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=int(n), ub=1024, ctx=32768, reqs=RD + R28)
def stage_INKSPEC():
    """Inkling chat prompts: none / DSpark drafter / suffix, at the best n-cpu-moe (argv[2])"""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    spec_run(('none', 'ds3', 'ds5p6', 'ink_suffix'), 'upm', ncmoe=n, q='ink', label=f'_ink_n{n}')
def stage_INKCX():
    """Inkling context ladder at the best n (argv[2]): 2k 8k 32k 64k"""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    R = [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1), ('64k', P('p64k'), 64, 1)]
    q4('INKCX', f'INKCX_upm_n{n}_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=n, ub=1024, ctx=73728, reqs=R)
def stage_INKQ():
    """Inkling quality next to Qwen4: perplexity on the same three corpora + code check"""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    ppl3('INKQ', f'INKQ_upm_n{n}', 'upm', n, q='ink'); codecheck(f'INKQ_upm_n{n}_code', 'upm', n, q='ink')
MODELCFG = {'iq2xs': dict(ncmoe=24, ub=2048, kv='q8_0'), 'ink': dict(ncmoe=4, ub=1024, kv='q4_0')}
def stage_HIPB():
    """backend A/B, both models, 32k context: Vulkan (upm) vs HIP gfx1010 override (uph) vs HIP native gfx1011 (uph11)"""
    engs = sys.argv[2].split(',') if len(sys.argv) > 2 else ['upm', 'uph', 'uph12']
    for q in ('ink', 'iq2xs'):
        for eng in engs:
            q4('HIPB', f'HIPB_{q}_{eng}_' + time.strftime('%H%M'), eng=eng, q=q, ctx=32768, reqs=RD + R28, **MODELCFG[q])
def stage_HIGH():
    """GPU perf level high (LACT) for both models on the given engine, against auto in the same session"""
    eng = sys.argv[2] if len(sys.argv) > 2 else 'upm'
    try:
        for lv in ('auto', 'high', 'auto', 'high'):
            perflevel(lv)
            for q in ('ink', 'iq2xs'):
                q4('HIGH', f'HIGH_{q}_{eng}_{lv}_' + time.strftime('%H%M'), eng=eng, q=q, ctx=32768, reqs=RD + [('8k', P('p8k'), 64, 1)], **MODELCFG[q])
    finally:
        restore_gpu()
def stage_OMB():
    """idea 1: GGML_OP_OFFLOAD_MIN_BATCH (default 32) so verify batches / short tails stop uploading CPU experts over PCIe"""
    for mb in ('32', '128', '32', '128'):
        spec_run(('suffix',), 'upd', ncmoe=24, env={'GGML_OP_OFFLOAD_MIN_BATCH': mb}, label=f'_omb{mb}')
        q4('OMB', f'OMB_upd_{mb}_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=2048, reqs=[('2k', P('p2k'), 64, 2)], env={'GGML_OP_OFFLOAD_MIN_BATCH': mb})
OV2 = ['--override-kv', 'inkling2_loop.loop.count=int:2']
def stage_LOOP():
    """idea 2: Inkling with 2 loop passes instead of 3 (quality-gated)"""
    for n in (4, 2):
        q4('LOOP', f'LOOP_upm_n{n}_l2_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=n, ub=1024, ctx=32768, reqs=RD + R28, extra=OV2)
    ppl3('LOOPQ', 'LOOPQ_upm_n4_l2', 'upm', 4, q='ink', extra=OV2); codecheck('LOOPQ_upm_n4_l2_code', 'upm', 4, q='ink', extra=OV2)
SPEC_CFG['mtp2ot'] = SPEC_CFG['mtp2'] + ['-ot', r'blk\.40\.ffn_(gate|up|down)_exps=CPU']
def stage_MTPOT():
    """idea 3: MTP block experts on CPU, fewer CPU expert layers"""
    spec_run(('mtp2',), 'upd', ncmoe=25); spec_run(('mtp2ot',), 'upd', ncmoe=23); spec_run(('mtp2ot',), 'upd', ncmoe=22)
    q4('MTPOT', 'MTPOT_131k_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=2048, reqs=R28, extra=['--jinja'] + SPEC_CFG['mtp2ot'])
def stage_OTL():
    """idea 4: choose CPU expert layers by tensor size (-ot) instead of the first N"""
    q4('OTL', 'OTL_ink_5_18_19_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=0, ub=1024, ctx=32768, reqs=RD + R28, extra=['-ot', r'blk\.(5|18|19)\.ffn_(gate_up|down)_exps=CPU'])
    q4('OTL', 'OTL_ink_18_19_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=0, ub=1024, ctx=16384, reqs=RD + R28, extra=['-ot', r'blk\.(18|19)\.ffn_(gate_up|down)_exps=CPU'])
    q4('OTL', 'OTL_ink_n4_ref_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=4, ub=1024, ctx=32768, reqs=RD + R28)
    q4('OTL', 'OTL_q4_18_39_' + time.strftime('%H%M'), eng='upm', ncmoe=0, ub=2048, reqs=RD + R28, extra=['-ot', r'blk\.(1[89]|[23][0-9])\.ffn_(gate|up|down)_exps=CPU'])
    q4('OTL', 'OTL_q4_n24_ref_' + time.strftime('%H%M'), eng='upm', ncmoe=24, ub=2048, reqs=RD + R28)
def stage_EXP6():
    """idea 5: 6 routed experts instead of 8, both models, quality-gated"""
    for q, key, n, ub in (('iq2xs', 'qwen4exp', 24, 2048), ('ink', 'inkling2_loop', 4, 1024)):
        ov = ['--override-kv', f'{key}.expert_used_count=int:6']
        q4('EXP6', f'EXP6_{q}_' + time.strftime('%H%M'), eng='upm', q=q, ncmoe=n, ub=ub, ctx=32768, reqs=RD + R28, extra=ov)
        ppl3('EXP6Q', f'EXP6Q_{q}', 'upm', n, q=q, extra=ov); codecheck(f'EXP6Q_{q}_code', 'upm', n, q=q, extra=ov)
SPEC_CFG['df5p6'] = DF(5) + ['--spec-draft-p-min', '0.6']
SPEC_CFG['df5p6s'] = SPEC_CFG['df5p6'] + ['--spec-draft-n-ubatch', '16', '-ctkd', 'q8_0', '-ctvd', 'q8_0']
def stage_DFS():
    """idea 9: slimmer DFlash2 context so it fits at n25"""
    spec_run(('df5p6',), 'upd', ncmoe=26); spec_run(('df5p6s',), 'upd', ncmoe=25); spec_run(('df5p6s',), 'upd', ncmoe=24)
def stage_INKLV():
    """verbose load of Inkling n4 on Vulkan: which expert tensors land on CPU (NVFP4 fallback check, issue #33326)"""
    q4('INKLV', 'INKLV_upm_n4_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=4, ub=1024, ctx=32768, reqs=[('2k', P('p2k'), 16, 1)], extra=['-lv', '4'])
def stage_VTILE():
    """Vulkan prefill: #33784 large tile extended to RDNA1 (GGML_VK_RDNA1_LARGE_TILE=1) + #30738, both models, q4_0 KV (what #30738 targets)"""
    for rep in range(1):
        for q in ('ink', 'iq2xs'):
            q4('VTILE', f'VTILE_{q}_upm_r{rep}_' + time.strftime('%H%M'), eng='upm', q=q, ctx=32768, reqs=R28, **MODELCFG[q])
            q4('VTILE', f'VTILE_{q}_upv_r{rep}_' + time.strftime('%H%M'), eng='upv', q=q, ctx=32768, reqs=R28, **MODELCFG[q])
            q4('VTILE', f'VTILE_{q}_upvL_r{rep}_' + time.strftime('%H%M'), eng='upv', q=q, ctx=32768, reqs=R28, env={'GGML_VK_RDNA1_LARGE_TILE': '1'}, **MODELCFG[q])
def stage_HIPB2():
    """HIP needs VRAM headroom (pool grows, CUBLAS_STATUS_ALLOC_FAILED): sweep CPU expert layers on HIP gfx1012, gfx1010 at the winner, Vulkan reference"""
    R = RD + R28
    for n, ub in ((26, 1024), (25, 2048), (26, 2048)):
        q4('HIPB2', f'HIPB2_iq2xs_uph12_n{n}_ub{ub}_' + time.strftime('%H%M'), eng='uph12', ctx=32768, kv='q8_0', ncmoe=n, ub=ub, reqs=R)
    q4('HIPB2', 'HIPB2_iq2xs_upm_n24_' + time.strftime('%H%M'), eng='upm', ctx=32768, kv='q8_0', ncmoe=24, ub=2048, reqs=R)
    for n in (6, 8):
        q4('HIPB2', f'HIPB2_ink_uph12_n{n}_' + time.strftime('%H%M'), eng='uph12', q='ink', ctx=32768, kv='q4_0', ncmoe=n, ub=1024, reqs=R)
    q4('HIPB2', 'HIPB2_iq2xs_uph_n26_' + time.strftime('%H%M'), eng='uph', ctx=32768, kv='q8_0', ncmoe=26, ub=1024, reqs=R)
def stage_HIPQ():
    """quality of HIP gfx1012 native-dot build (Qwen4 n26, Inkling n8): perplexity on 3 corpora + code check"""
    ppl3('HIPQ', 'HIPQ_iq2xs_uph12', 'uph12', 26); codecheck('HIPQ_iq2xs_uph12_code', 'uph12', 26)
    ppl3('HIPQ', 'HIPQ_ink_uph12', 'uph12', 8, q='ink'); codecheck('HIPQ_ink_uph12_code', 'uph12', 8, q='ink')
def stage_HIPK():
    """HIP gfx1012 knobs at the HIPB2 setting (argv: n ub): pool cap, graphs off, f16 KV; Inkling n4/n5 with pool cap + small rocBLAS workspace"""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 26; ub = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
    R = RD + R28
    cfgs = [('base', {}, 'q8_0'), ('pool1k', {'GGML_CUDA_POOL_MAX_MIB': '1024'}, 'q8_0'), ('nograph', {'GGML_CUDA_DISABLE_GRAPHS': '1'}, 'q8_0'),
            ('f16kv', {'GGML_CUDA_POOL_MAX_MIB': '1024'}, 'f16'), ('base', {}, 'q8_0')]
    for name, env, kv in cfgs:
        q4('HIPK', f'HIPK_iq2xs_uph12_n{n}_{name}_' + time.strftime('%H%M'), eng='uph12', ctx=32768, kv=kv, ncmoe=n, ub=ub, reqs=R, env=env)
    small = {'GGML_CUDA_POOL_MAX_MIB': '512', 'ROCBLAS_DEVICE_MEMORY_SIZE': '67108864'}
    for ni in (5, 4):
        q4('HIPK', f'HIPK_ink_uph12_n{ni}_small_' + time.strftime('%H%M'), eng='uph12', q='ink', ctx=32768, kv='q4_0', ncmoe=ni, ub=1024, reqs=R, env=small)
def stage_PLV():
    """sustained throughput under the thermal governor: GPU perf levels x backend (Qwen4); compare wall-clock tokens/s incl. pauses"""
    cfg = {'upm': dict(ncmoe=24, ub=2048), 'uph12': dict(ncmoe=26, ub=2048)}
    try:
        for lv in ('profile_standard', 'auto', 'high', 'low'):
            perflevel(lv)
            print('sclk', open(DEV + '/pp_dpm_sclk').read().replace(chr(10), ' '), flush=True)
            for eng in ('upm', 'uph12'):
                q4('PLV', f'PLV_iq2xs_{eng}_{lv}_' + time.strftime('%H%M'), eng=eng, ctx=32768, kv='q8_0', reqs=RD + R28, **cfg[eng])
    finally:
        restore_gpu()
def stage_BEST():
    """final context ladder, best settings, perf level high: Qwen4 Vulkan (upd, n24 ub2048 q8_0 KV up to 64k, q4_0 beyond), Inkling Vulkan n4"""
    R = lambda ks: [(k, P('p' + k), 64, 1) for k in ks]
    try:
        perflevel('high')
        q4('BEST', 'BEST_iq2xs_upd_64k_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=2048, ctx=73728, kv='q8_0', reqs=RD + R(['2k', '8k', '16k', '32k', '64k']))
        q4('BEST', 'BEST_iq2xs_upd_128k_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=1024, ctx=131072, kv='q4_0', reqs=R(['100k', '124k']))
        q4('BEST', 'BEST_ink_upm_64k_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=6, ub=1024, ctx=73728, kv='q4_0', reqs=RD + R(['2k', '8k', '16k', '32k', '64k']))
        q4('BEST', 'BEST_ink_upm_128k_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=8, ub=1024, ctx=131072, kv='q4_0', reqs=R(['100k', '124k']))
    finally:
        restore_gpu()
def stage_BEST2():
    """Qwen4 32k/64k rerun with ub1024 (ub2048 device-lost at 32k under perf level high)"""
    R = lambda ks: [(k, P('p' + k), 64, 1) for k in ks]
    try:
        perflevel('high')
        q4('BEST', 'BEST2_iq2xs_upd_64k_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=1024, ctx=73728, kv='q8_0', reqs=R(['2k', '32k', '64k']))
    finally:
        restore_gpu()
KVS = {'k8v8': ('q8_0', 'q8_0'), 'k8v4': ('q8_0', 'q4_0'), 'k4v4': ('q4_0', 'q4_0'), 'f16': ('f16', 'f16')}
def stage_KV3():
    """K q8_0 / V q4_0 vs q8/q8 vs q4/q4, both models, 64k context, perf level high, 2 reps (ub 1024: ub 2048 device-lost at 32k)"""
    R = [('warm', P('p2k'), 16, 1), ('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name in (('k8v8', 'k8v4', 'k4v4') if rep == 1 else ('k4v4', 'k8v4', 'k8v8')):
                k, v = KVS[name]
                q4('KV3', f'KV3_iq2xs_{name}_r{rep}_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=1024, ctx=65536, kv=k, extra=['-ctv', v], reqs=R)
                q4('KV3', f'KV3_ink_{name}_r{rep}_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=6, ub=1024, ctx=65536, kv=k, extra=['-ctv', v], reqs=R)
    finally:
        restore_gpu()
def stage_KV3Q():
    """quality of KV types: 2048-token perplexity windows (8 chunks), prose/docs/code, f16 reference; code check"""
    for q, eng, n in (('iq2xs', 'upd', 24), ('ink', 'upm', 4)):
        for name in ('f16', 'k8v8', 'k8v4', 'k4v4'):
            k, v = KVS[name]
            ppl3('KV3Q', f'KV3Q_{q}_{name}', eng, n, q=q, chunks=8, extra=['-c', '2048', '-b', '2048', '-ctk', k, '-ctv', v])
        for name in ('k8v4', 'k4v4'):
            k, v = KVS[name]
            codecheck(f'KV3C_{q}_{name}', eng, n, q=q, kv=k, extra=['-ctv', v])
def stage_MCS():
    """expert cache with misses computed on the CPU (--moe-cache-cpu-share) vs plain, both models, perf level high, ABC order twice (CBA second)"""
    R = [('warm', P('p2k'), 16, 1), ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)]
    cfgs = {'plain': (None, []), 'c448s1': (448, ['--moe-cache-cpu-share', '1.0']), 'c448s05': (448, ['--moe-cache-cpu-share', '0.5'])}
    try:
        perflevel('high')
        for rep, order in ((1, ('plain', 'c448s1', 'c448s05')), (2, ('c448s05', 'c448s1', 'plain'))):
            for name in order:
                cache, ex = cfgs[name]
                q4('MCS', f'MCS_iq2xs_{name}_r{rep}_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=1024, ctx=32768, kv='q8_0', cache=cache, extra=ex, reqs=R)
                q4('MCS', f'MCS_ink_{name}_r{rep}_' + time.strftime('%H%M'), eng='upm', q='ink', ncmoe=8, ub=1024, ctx=32768, kv='q4_0', cache=cache, extra=ex, reqs=R)
    finally:
        restore_gpu()
def stage_MCSP():
    """replacement for MCS plain Qwen4 round 1 (server killed by operator cleanup)"""
    R = [('warm', P('p2k'), 16, 1), ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)]
    try:
        perflevel('high')
        q4('MCS', 'MCS_iq2xs_plain_r1b_' + time.strftime('%H%M'), eng='upd', ncmoe=24, ub=1024, ctx=32768, kv='q8_0', reqs=R)
    finally:
        restore_gpu()
# ---- expert cache x KV type x adaptive (per-layer) KV sweep on q4k (LLAMA_KV_EDGE patch)
EDGE = {'LLAMA_KV_EDGE': '1:q8_0/q8_0'}
SWEEP = {
    # name: (KV k, KV v, moe cache MiB, cpu share, env)
    'base':      ('q8_0', 'q8_0', None, None, {}),
    'k8v4':      ('q8_0', 'q4_0', None, None, {}),
    'k4v4':      ('q4_0', 'q4_0', None, None, {}),
    'ak4v4':     ('q4_0', 'q4_0', None, None, EDGE),
    'c448':      ('q8_0', 'q8_0', 448, '1.0', {}),
    'c768':      ('q8_0', 'q8_0', 768, '1.0', {}),
    'ak4v4c768': ('q4_0', 'q4_0', 768, '1.0', EDGE),
    'ak4v4c1024':('q4_0', 'q4_0', 1024, '1.0', EDGE),
}
def sweep_one(q, name, rep, R):
    k, v, cache, share, env = SWEEP[name]
    ex = ['-ctv', v] + (['--moe-cache-cpu-share', share] if share else [])
    if q == 'iq2xs':
        q4('SWEEP', f'SW_iq2xs_{name}_r{rep}_' + time.strftime('%H%M'), eng='upk', ncmoe=24, ub=1024, ctx=32768, kv=k, cache=cache, extra=ex, env=env, reqs=R)
    else:
        # Inkling at n6 is already ~8 GB, so it runs at n8 with the cache scaled to what fits
        ic = {None: None, 448: 256, 768: 448, 1024: 576}[cache]
        q4('SWEEP', f'SW_ink_{name}_r{rep}_' + time.strftime('%H%M'), eng='upk', q='ink', ncmoe=8, ub=1024, ctx=32768, kv=k, cache=ic, extra=ex, env=env, reqs=R)
def stage_SWEEP():
    """expert cache size x KV types x adaptive per-layer KV, both models, perf level high, 2 rounds (second reversed)"""
    R = [('warm', P('p2k'), 16, 1), ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)]
    names = list(SWEEP)
    try:
        perflevel('high')
        for rep, order in ((1, names), (2, names[::-1])):
            for name in order:
                for q in ('iq2xs', 'ink'):
                    sweep_one(q, name, rep, R)
    finally:
        restore_gpu()
def stage_AKVQ():
    """quality of adaptive KV (q4_0 bulk, first+last KV layer q8_0) on q4k, same windows as KV3Q; code check"""
    k, v = 'q4_0', 'q4_0'
    for q, n in (('iq2xs', 24), ('ink', 4)):
        ppl3('AKVQ', f'AKVQ_{q}_ak4v4', 'upk', n, q=q, chunks=8, env=EDGE, extra=['-c', '2048', '-b', '2048', '-ctk', k, '-ctv', v])
        codecheck(f'AKVC_{q}_ak4v4', 'upk', n, q=q, kv=k, extra=['-ctv', v], env=EDGE)
def stage_SWI32():
    """Inkling 32k point for every SWEEP config (its tokenizer makes the 32k prompt 33.4k tokens, over the 32768 context): ctx 36864, one round"""
    R = [('warm', P('p2k'), 16, 1), ('32k', P('p32k'), 64, 1)]
    try:
        perflevel('high')
        for name in SWEEP:
            k, v, cache, share, env = SWEEP[name]
            ex = ['-ctv', v] + (['--moe-cache-cpu-share', share] if share else [])
            ic = {None: None, 448: 256, 768: 448, 1024: 576}[cache]
            q4('SWEEP', f'SWI32_ink_{name}_' + time.strftime('%H%M'), eng='upk', q='ink', ncmoe=8, ub=1024, ctx=36864, kv=k, cache=ic, extra=ex, env=env, reqs=R)
    finally:
        restore_gpu()
def stage_LONG():
    """64k and 128k points for the KV / adaptive KV / expert-cache configs, perf level high, one run each (long prefills)"""
    W = ('warm', P('p2k'), 16, 1)
    def run(q, name, ctx, n, cache, req):
        k, v, _, share, env = SWEEP[name]
        ex = ['-ctv', v] + (['--moe-cache-cpu-share', '1.0'] if cache else [])
        tag = f'LONG_{q}_{name}_n{n}' + (f'_c{cache}' if cache else '') + f'_{ctx // 1024}k_' + time.strftime('%H%M')
        q4('LONG', tag, eng='upk', q=q, ncmoe=n, ub=1024, ctx=ctx, kv=k, cache=cache, extra=ex, env=env, reqs=[W, (req, P('p' + req), 64, 1)])
    try:
        perflevel('high')
        # 64k context (73728)
        for name, cache in (('base', None), ('k8v4', None), ('k4v4', None), ('ak4v4', None), ('ak4v4', 768)):
            run('iq2xs', name, 73728, 24, cache, '64k')
        for name, n in (('base', 8), ('k4v4', 8), ('ak4v4', 8), ('k4v4', 6)):
            run('ink', name, 73728, n, None, '64k')
        # 128k context (131072): q4 KV lets Qwen4 stay at n24; q8/q8 needs n26
        for name, n in (('k4v4', 24), ('ak4v4', 24), ('k8v4', 24), ('base', 26)):
            run('iq2xs', name, 131072, n, None, '124k')
        # Inkling prefilled at 38-40 tok/s at 100k with n8 (spill signature): try n10
        for name, n in (('k4v4', 10), ('ak4v4', 10)):
            run('ink', name, 131072, n, None, '100k')
    finally:
        restore_gpu()
def stage_LONGR():
    """rerun LONG points that followed a device-lost (GPU stayed slow) and retry the device-lost ones with one more CPU expert layer"""
    W = ('warm', P('p2k'), 16, 1)
    def run(q, name, ctx, n, req):
        k, v, _, _, env = SWEEP[name]
        time.sleep(120)
        tag = f'LONGR_{q}_{name}_n{n}_{ctx // 1024}k_' + time.strftime('%H%M')
        q4('LONGR', tag, eng='upk', q=q, ncmoe=n, ub=1024, ctx=ctx, kv=k, extra=['-ctv', v], env=env, reqs=[W, (req, P('p' + req), 64, 1)])
    try:
        perflevel('high')
        run('ink', 'base', 73728, 8, '64k')
        run('iq2xs', 'k8v4', 131072, 24, '124k')
        run('iq2xs', 'ak4v4', 131072, 25, '124k')
        run('iq2xs', 'base', 131072, 27, '124k')
    finally:
        restore_gpu()
def stage_GCACHE():
    """GPU as an expert cache: move more expert layers to host RAM and give the freed VRAM to --moe-cache-mib (misses on the CPU, share 1.0).
    Experts are ~240 MiB/layer (Qwen4) and ~300 MiB/layer (Inkling); sizes keep VRAM near 7.75 GB (device lost above ~8.05 GB)."""
    W = ('warm', P('p2k'), 16, 1)
    SHORT = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)]
    def run(q, kvn, ctx, n, cache, reqs, rep=''):
        k, v, _, _, env = SWEEP[kvn]
        ex = ['-ctv', v] + (['--moe-cache-cpu-share', '1.0'] if cache else [])
        tag = f'GC_{q}_{kvn}_n{n}_c{cache or 0}_{ctx // 1024}k{rep}_' + time.strftime('%H%M')
        q4('GCACHE', tag, eng='upk', q=q, ncmoe=n, ub=1024, ctx=ctx, kv=k, cache=cache, extra=ex, env=env, reqs=reqs)
    QS = [(24, 1024), (28, 1950), (32, 2900), (40, 4800)]
    IS = [(8, 256), (12, 1400), (16, 2600), (24, 4900)]
    try:
        perflevel('high')
        for rep, order in (('_r1', 1), ('_r2', -1)):
            for n, c in QS[::order]:
                run('iq2xs', 'ak4v4', 32768, n, c, SHORT, rep)
            for n, c in IS[::order]:
                run('ink', 'ak4v4', 32768, n, c, SHORT, rep)
        # long context: shrink the cache instead of moving layers
        run('iq2xs', 'k4v4', 73728, 28, 1250, [W, ('64k', P('p64k'), 64, 1)])
        run('iq2xs', 'k4v4', 131072, 28, 650, [W, ('124k', P('p124k'), 64, 1)])
        run('ink', 'k4v4', 73728, 12, 1000, [W, ('64k', P('p64k'), 64, 1)])
    finally:
        restore_gpu()
def stage_STBUILD12():
    """build Strata for gfx1012 (Navi 12 native v_dot4_i32_i8, the RX 6800/6900 sdot4 path) between measurements"""
    d = HOME + '/strata-q4/build-gfx1012-hip'
    r = subprocess.run(f'cmake --build {d} -j8 --target strata >> {d}.log 2>&1', shell=True)
    print('BUILD', d, 'rc', r.returncode, flush=True)
def strata_stats(txt):
    g = lambda pat: (re.findall(pat, txt) or [None])[-1]
    return dict(pp=g(r'prefill\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+)'), tg=g(r'decode\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+)'),
                wait=g(r'wait for rings ([\d.]+)'), acc=g(r'drafts accepted (\d+ of \d+)'))
def stage_ST12():
    """Strata on the RX 6800/6900 (RDNA2) path: gfx1012 build with native sdot4 vs the gfx1010 byte-wise build, then the RDNA2 switches; perf high"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    RD2 = {'STRATA_HIP_PROMPT_F16': '1', 'STRATA_ATTN_PRE75': '1', 'STRATA_HIP_RDNA2_MOE': '1', 'STRATA_HIP_RDNA2_GEMM': '1'}
    cfgs = [('g1010', 'build-q4lite-hip', HIP, {}), ('g1012', 'build-gfx1012-hip', H12, {}), ('g1012rd2', 'build-gfx1012-hip', H12, RD2)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, b, h, env in (cfgs if rep == 1 else cfgs[::-1]):
                txt = strata_run(f'ST12_{name}_p2k_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build=b, hip=h, env=env, max_new=128)
                st = strata_stats(txt)
                print('ST12', name, rep, st, 'out', (re.findall(r'output\s*:\s*([\d ]{0,80})', txt) or [''])[-1], flush=True)
    finally:
        restore_gpu()
def stage_STDIAG():
    """why Strata is slower than llama.cpp: GPU section profile of the verify window + prefill timing, gfx1010 byte-wise build vs gfx1012 native sdot4"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    PROF = {'STRATA_VERIFY_PROFILE': '1', 'STRATA_PREFILL_TIMING': '1'}
    cfgs = [('g1010', 'build-q4lite-hip', HIP), ('g1012', 'build-gfx1012-hip', H12)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, b, h in (cfgs if rep == 1 else cfgs[::-1]):
                if not os.path.exists(HOME + '/strata-q4/' + b + '/strata'): print('STDIAG missing', b, flush=True); continue
                for pname, env in (('plain', {}), ('f16', {'STRATA_HIP_PROMPT_F16': '1'}), ('prof', PROF)):
                    if rep == 2 and pname == 'prof': continue
                    txt = strata_run(f'STD_{name}_{pname}_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build=b, hip=h, env=env, max_new=128)
                    print('STDIAG', name, pname, rep, strata_stats(txt), 'out', (re.findall(r'output\s*:\s*([\d ]{0,80})', txt) or [''])[-1], flush=True)
    finally:
        restore_gpu()
def stage_STND():
    """Strata drafts without wasted compute: with no MTP loaded the CLI loop verified --spec rows of stale drafts every round;
    STRATA_NODRAFT_T1=1 (our opt-in patch) gives one-token windows that suffix drafts can still widen"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    T1 = {'STRATA_NODRAFT_T1': '1'}
    cfgs = [('g1012_default', H12, {}, []), ('g1012_t1_suffix', H12, T1, []), ('g1012_t1_nosuffix', H12, T1, ['--suffix-draft', '0'])]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, h, env, ex in (cfgs if rep == 1 else cfgs[::-1]):
                txt = strata_run(f'STND_{name}_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build='build-gfx1012-hip', hip=h, env=env, extra=ex, max_new=128)
                print('STND', name, rep, strata_stats(txt), (re.findall(r'speculation\s+(.*)', txt) or [''])[-1], '|', (re.findall(r'suffix drafts\s+(.*)', txt) or [''])[-1],
                      '| out', (re.findall(r'output\s*:\s*([\d ]{0,80})', txt) or [''])[-1], flush=True)
    finally:
        restore_gpu()
def stage_STPROF():
    """Strata with one-token windows (STRATA_NODRAFT_T1=1, suffix kept): GPU section profile, then STRATA_HC_PERSIST=1 against it"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    T1 = {'STRATA_NODRAFT_T1': '1'}
    def one(name, env, rep):
        txt = strata_run(f'STP_{name}_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build='build-gfx1012-hip', hip=H12, env=dict(T1, **env), max_new=128)
        print('STP', name, rep, strata_stats(txt), '|', (re.findall(r'GPU stages \(ms/window\)(.*)', txt) or [''])[-1][:900], flush=True)
    try:
        perflevel('high')
        one('prof', {'STRATA_VERIFY_PROFILE': '1'}, 1)
        for rep in (1, 2):
            for name, env in ((('t1', {}), ('hcp', {'STRATA_HC_PERSIST': '1'})) if rep == 1 else (('hcp', {'STRATA_HC_PERSIST': '1'}), ('t1', {}))):
                one(name, env, rep)
    finally:
        restore_gpu()
def stage_STP2():
    """Strata, one-token windows: where the QSA layers' waitA (GPU waiting for the host's plan, ~25 of 61 ms/window) comes from"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    E = {'STRATA_NODRAFT_T1': '1', 'STRATA_VERIFY_PROFILE': '1'}
    def one(name, ex, rep):
        txt = strata_run(f'STP2_{name}_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build='build-gfx1012-hip', hip=H12, env=E, extra=ex, max_new=128)
        pr = (re.findall(r'GPU stages \(ms/window\)(.*)', txt) or [''])[-1]
        g = lambda k: (re.findall(k, pr) or ['?'])
        print('STP2', name, rep, strata_stats(txt), 'waitA', g(r'waitA ([\d.]+)'), 'hits', g(r'VRAM hits ([\d.]+)'), 'total', g(r'total ([\d.]+)'), flush=True)
    cfgs = [('base', []), ('pw6', ['--pool-workers', '6']), ('pcie0', ['--pcie-frac', '0'])]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, ex in (cfgs if rep == 1 else cfgs[::-1]):
                one(name, ex, rep)
    finally:
        restore_gpu()
def stage_STPL():
    """patched Strata (one-token windows + suffix): GPU performance level high / auto / low against the heat-guard freezes"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    E = {'STRATA_NODRAFT_T1': '1', 'STRATA_VERIFY_PROFILE': '1'}
    try:
        for rep in (1, 2):
            for lv in (('high', 'auto', 'low') if rep == 1 else ('low', 'auto', 'high')):
                perflevel(lv)
                txt = strata_run(f'STPL_{lv}_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build='build-gfx1012-hip', hip=H12, env=E, max_new=128)
                pr = (re.findall(r'GPU stages \(ms/window\)(.*)', txt) or [''])[-1]
                print('STPL', lv, rep, strata_stats(txt), 'waitA', re.findall(r'waitA ([\d.]+)', pr), 'total', re.findall(r'total ([\d.]+)', pr), flush=True)
    finally:
        restore_gpu()
def stage_STI8():
    """patched Strata prefill: STRATA_EXPERT_I8=1 (our int8 dot kernels for the prompt experts, the RX 6000 default) vs dequant + rocBLAS FP16"""
    H12 = {'HSA_OVERRIDE_GFX_VERSION': '10.1.2'}
    E = {'STRATA_NODRAFT_T1': '1', 'STRATA_PREFILL_TIMING': '1'}
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, env in ((('fp16', {}), ('i8', {'STRATA_EXPERT_I8': '1'})) if rep == 1 else (('i8', {'STRATA_EXPERT_I8': '1'}), ('fp16', {}))):
                txt = strata_run(f'STI8_{name}_r{rep}_' + time.strftime('%H%M'), f'{C}/tok_p2k.txt', build='build-gfx1012-hip', hip=H12, env=dict(E, **env), max_new=128)
                pt = (re.findall(r'prefill timing: \d+ tokens, GPU timeline.*', txt) or [''])[-1]
                print('STI8', name, rep, strata_stats(txt), '|', pt[:700], '| out', (re.findall(r'output\s*:\s*([\d ]{0,60})', txt) or [''])[-1], flush=True)
    finally:
        restore_gpu()
def stage_SPEED():
    """speed before long context: q4s2 = q4k + #32946 (CPU MUL_MAT_ID rows over all threads) + #33327 (Vulkan MoE cache split groups,
    so caches above the max allocation can work); adaptive q4 KV, 32k ctx, short requests, 2 rounds"""
    W = ('warm', P('p2k'), 16, 1)
    SHORT = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    def run(eng, q, n, c, rep):
        ex = ['-ctv', v] + (['--moe-cache-cpu-share', '1.0'] if c else [])
        q4('SPEED', f'SP_{q}_{eng}_n{n}_c{c or 0}_r{rep}_' + time.strftime('%H%M'), eng=eng, q=q, ncmoe=n, ub=1024, ctx=32768, kv=k, cache=c, extra=ex, env=env, reqs=SHORT)
    cfgs = [('upk', 'iq2xs', 24, 1024), ('ups2', 'iq2xs', 24, 1024), ('ups2', 'iq2xs', 32, 2900), ('ups2', 'iq2xs', 40, 4500),
            ('upk', 'ink', 8, 256), ('ups2', 'ink', 8, 256)]
    try:
        perflevel('high')
        run('ups2', 'iq2xs', 40, 7680, 0)   # the literal 7.5 GB cache asked for (8 GB card, ~2.9 GB of non-expert weights + KV): expected not to fit
        for rep in (1, 2):
            for c in (cfgs if rep == 1 else cfgs[::-1]):
                run(*c, rep)
    finally:
        restore_gpu()
def stage_MOE40():
    """all experts on the CPU (--n-cpu-moe 40, -ngl 99), the GPU only as the expert cache: the literal 7.5 GB cache, then caches sized
    for ~7.5 GB and ~7.2 GB of total VRAM; q4s2 (#33327 split groups), adaptive q4 KV, 32k ctx, 2 rounds"""
    W = ('warm', P('p2k'), 16, 1)
    SHORT = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    def run(c, rep):
        q4('MOE40', f'M40_iq2xs_n40_c{c}_r{rep}_' + time.strftime('%H%M'), eng='ups2', q='iq2xs', ncmoe=40, ub=1024, ctx=32768, kv=k, cache=c,
           extra=['-ctv', v, '--moe-cache-cpu-share', '1.0'], env=env, reqs=SHORT)
    try:
        perflevel('high')
        run(7680, 1)
        for rep in (1, 2):
            for c in ((4500, 4200) if rep == 1 else (4200, 4500)):
                time.sleep(60)   # a device lost leaves the GPU slow for the next run
                run(c, rep)
    finally:
        restore_gpu()
def stage_M40B():
    """GPU as the expert cache, made to load: --no-host keeps the host experts in plain RAM (pinned Vulkan_Host buffers of 10 GB
    exceeded the 8.3 GB GTT -> 'Not enough memory for command submission'); q4s2, adaptive q4 KV, 32k ctx, 2 rounds"""
    W = ('warm', P('p2k'), 16, 1)
    SHORT = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    def run(q, n, c, nohost, rep):
        ex = ['-ctv', v, '--moe-cache-cpu-share', '1.0'] + (['--no-host'] if nohost else [])
        q4('M40B', f'M40B_{q}_n{n}_c{c}' + ('_nohost' if nohost else '') + f'_r{rep}_' + time.strftime('%H%M'), eng='ups2', q=q, ncmoe=n, ub=1024, ctx=32768,
           kv=k, cache=c, extra=ex, env=env, reqs=SHORT)
    cfgs = [('iq2xs', 24, 1024, False), ('iq2xs', 24, 1024, True), ('iq2xs', 40, 4500, True), ('iq2xs', 40, 5600, True), ('ink', 24, 4500, True)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for c in (cfgs if rep == 1 else cfgs[::-1]):
                run(*c, rep)
    finally:
        restore_gpu()
def stage_EVICT():
    """is the GPU expert cache evicted to system RAM? 4 Hz VRAM/GTT telemetry + the cache's own hit/miss/upload log (-lv 4):
    all 40 expert layers on the CPU + 4500 MiB cache (--no-host) against the static split (n24 + 1024 MiB, pinned host)"""
    W = ('warm', P('p2k'), 16, 1)
    R = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1), ('d2k_a', P('d2k_a'), 256, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    try:
        perflevel('high')
        for n, c, nh in ((40, 4500, True), (24, 1024, False)):
            tag = f'EV_iq2xs_n{n}_c{c}' + ('_nohost' if nh else '') + '_' + time.strftime('%H%M')
            q4('EVICT', tag, eng='ups2', q='iq2xs', ncmoe=n, ub=1024, ctx=32768, kv=k, cache=c,
               extra=['-ctv', v, '--moe-cache-cpu-share', '1.0', '-lv', '4'] + (['--no-host'] if nh else []), env=env, reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_EVICT2():
    """the cache in system RAM came from GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1? same all-on-CPU run without it, and the static split without it"""
    W = ('warm', P('p2k'), 16, 1)
    R = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1), ('d2k_a', P('d2k_a'), 256, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    e2 = dict(env, GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=None)
    try:
        perflevel('high')
        for n, c, nh in ((40, 4500, True), (40, 5600, True), (24, 1024, False)):
            tag = f'EV2_iq2xs_n{n}_c{c}' + ('_nohost' if nh else '') + '_hvv_' + time.strftime('%H%M')
            q4('EVICT2', tag, eng='ups2', q='iq2xs', ncmoe=n, ub=1024, ctx=32768, kv=k, cache=c,
               extra=['-ctv', v, '--moe-cache-cpu-share', '1.0'] + (['--no-host'] if nh else []), env=e2, reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_EVICT3():
    """largest all-on-CPU cache that stays fully in VRAM (GTT ~0): 3500 / 4000 MiB, default env, telemetry"""
    W = ('warm', P('p2k'), 16, 1)
    R = [W, ('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1), ('d2k_a', P('d2k_a'), 256, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    try:
        perflevel('high')
        for c in (3500, 4000):
            tag = f'EV3_iq2xs_n40_c{c}_nohost_' + time.strftime('%H%M')
            q4('EVICT3', tag, eng='ups2', q='iq2xs', ncmoe=40, ub=1024, ctx=32768, kv=k, cache=c,
               extra=['-ctv', v, '--moe-cache-cpu-share', '1.0', '--no-host'], env=env, reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_FLAGS():
    """untested llama.cpp flags on the best short-context setup (q4s2, n24 + 1024 MiB cache, adaptive q4 KV, 32k ctx), 2 rounds:
    CPU wait polling, thread priority, pinning to the 8 physical cores, 16 prompt threads, and MTP 2 (blk.40 nextn; cache 512 to make room)"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    k, v, _, _, env = SWEEP['ak4v4']
    base = ['-ctv', v, '--moe-cache-cpu-share', '1.0']
    cfgs = [('base', 1024, []), ('poll0', 1024, ['--poll', '0']), ('poll100', 1024, ['--poll', '100']), ('prio2', 1024, ['--prio', '2']),
            ('pin', 1024, ['-Cr', '0-7', '--cpu-strict', '1']), ('tb16', 1024, ['-tb', '16']),
            ('mtp2', 512, ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'])]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, c, ex in (cfgs if rep == 1 else cfgs[::-1]):
                q4('FLAGS', f'FL_iq2xs_{name}_r{rep}_' + time.strftime('%H%M'), eng='ups2', q='iq2xs', ncmoe=24, ub=1024, ctx=32768, kv=k, cache=c,
                   extra=base + ex, env=env, reqs=R)
    finally:
        restore_gpu()
# ---- 9-hour continuation (12-06 21:55 -> 12-07 06:55): speed first on the new best (q4s2, adaptive q4 KV, expert cache) ----
BEST_K, BEST_V, _, _, BEST_ENV = SWEEP['ak4v4']
def best(tag, stage, q='iq2xs', n=24, c=1024, ub=1024, ctx=32768, extra=(), reqs=None, prep=None, env=None):
    ex = ['-ctv', BEST_V] + (['--moe-cache-cpu-share', '1.0'] if c else []) + list(extra)
    q4(stage, tag, eng='ups2', q=q, ncmoe=n, ub=ub, ctx=ctx, kv=BEST_K, cache=c, extra=ex, env=dict(BEST_ENV, **(env or {})),
       reqs=RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)] if reqs is None else reqs, prep=prep)
def stage_SPLIT():
    """VRAM between static GPU expert layers and the cache: n22 c512 / n23 c768 / n24 c1024 / n25 c1280, 2 rounds"""
    cfgs = [(22, 512), (23, 768), (24, 1024), (25, 1280)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for n, c in (cfgs if rep == 1 else cfgs[::-1]):
                best(f'SPL_iq2xs_n{n}_c{c}_r{rep}_' + time.strftime('%H%M'), 'SPLIT', n=n, c=c)
    finally:
        restore_gpu()
def stage_DRAFT():
    """drafters on the new best setup, chat prompts (edit / summary / prose x2, 256 tokens, temp 0): none, suffix, MTP 2, DFlash2 (p-min 0.6), suffix+DFlash2"""
    cfgs = [('none', 1024), ('suffix', 1024), ('mtp2', 512), ('df5p6', 512), ('suffix+df5p6', 512)]
    if 'suffix+df5p6' not in SPEC_CFG: SPEC_CFG['suffix+df5p6'] = DF(5, 'ngram-suffix') + ['--spec-draft-p-min', '0.6']
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, c in (cfgs if rep == 1 else cfgs[::-1]):
                tag = f'DR_iq2xs_{name}_c{c}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'DRAFT', c=c, extra=['--jinja'] + SPEC_CFG[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_UB2():
    """-ub 2048 at 32k context on the new best (cache 768 to make room for the bigger compute buffer) vs -ub 1024, 2 rounds"""
    cfgs = [(1024, 768), (2048, 768), (2048, 512)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for ub, c in (cfgs if rep == 1 else cfgs[::-1]):
                best(f'UB_iq2xs_ub{ub}_c{c}_r{rep}_' + time.strftime('%H%M'), 'UB2', c=c, ub=ub)
    finally:
        restore_gpu()
def stage_INKD():
    """Inkling chat drafters on its best (n8 + 256 MiB, adaptive q4 KV): none vs suffix"""
    try:
        perflevel('high')
        for rep in (1, 2):
            for name in (('none', 'suffix') if rep == 1 else ('suffix', 'none')):
                tag = f'IKD_ink_{name}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'INKD', q='ink', n=8, c=256, extra=['--jinja'] + SPEC_CFG[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_R2D():
    """round 2: best chat drafter (suffix + DFlash2 p-min 0.6) with -ub 2048 (cache 256) vs -ub 1024 (cache 512), 2 rounds"""
    if 'suffix+df5p6' not in SPEC_CFG: SPEC_CFG['suffix+df5p6'] = DF(5, 'ngram-suffix') + ['--spec-draft-p-min', '0.6']
    cfgs = [(1024, 512), (2048, 256)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for ub, c in (cfgs if rep == 1 else cfgs[::-1]):
                tag = f'R2D_iq2xs_sdf_ub{ub}_c{c}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'R2D', c=c, ub=ub, extra=['--jinja'] + SPEC_CFG['suffix+df5p6'], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_R2I():
    """round 2: Inkling -ub 2048 vs 1024 (n8 + 256 MiB cache, adaptive q4 KV), 2 rounds"""
    cfgs = [(1024, 256), (2048, 256), (2048, 0)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for ub, c in (cfgs if rep == 1 else cfgs[::-1]):
                best(f'R2I_ink_ub{ub}_c{c}_r{rep}_' + time.strftime('%H%M'), 'R2I', q='ink', n=8, c=c, ub=ub)
    finally:
        restore_gpu()
def stage_R2L():
    """round 2: context ladder 2k-32k of the new best (Qwen4 n24 ub2048 c512, Inkling n8 ub best), fresh server per point"""
    L = [('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 2), ('16k', P('p16k'), 64, 1), ('32k', P('p32k'), 64, 1)]
    try:
        perflevel('high')
        best('R2L_iq2xs_ub2048_c512_' + time.strftime('%H%M'), 'R2L', c=512, ub=2048, reqs=L)
        time.sleep(120)
        best('R2L_ink_ub1024_c256_' + time.strftime('%H%M'), 'R2L', q='ink', n=8, c=256, ub=1024, reqs=L)
    finally:
        restore_gpu()
def stage_R2X():
    """round 2: 64k with the faster prompt batch: Qwen4 n24 -ub 2048 no cache vs -ub 1024 no cache (adaptive q4 KV), fresh server each"""
    L = [('warm', P('p2k'), 16, 1), ('64k', P('p64k'), 64, 1)]
    try:
        perflevel('high')
        for ub in (2048, 1024):
            best(f'R2X_iq2xs_64k_ub{ub}_c0_' + time.strftime('%H%M'), 'R2X', c=0, ub=ub, ctx=72 * 1024, reqs=L)
            time.sleep(120)
    finally:
        restore_gpu()
def stage_GOVLO():
    """heat governor resume point (harness only; the 93 C pause point is unchanged): resume at 83 (default) vs 88 vs 91,
    Qwen4 best (n24 ub2048 c512, adaptive q4 KV), 3 chat replies of 256 tokens + 2k + 8k, 2 rounds, 2 min rest before each"""
    import camp
    try:
        perflevel('high')
        for rep in (1, 2):
            for lo in ((83, 88, 91) if rep == 1 else (91, 88, 83)):
                camp.GOV_LO = lo; time.sleep(120)
                best(f'GOV_iq2xs_lo{lo}_r{rep}_' + time.strftime('%H%M'), 'GOVLO', c=512, ub=2048)
    finally:
        camp.GOV_LO = 83; restore_gpu()
def stage_R2LI():
    """Inkling 32k point of the ladder (its tokenizer makes the 32k prompt 33.4k tokens, so allocate 40k)"""
    try:
        perflevel('high')
        best('R2L_ink_ub1024_c256_32k_' + time.strftime('%H%M'), 'R2L', q='ink', n=8, c=256, ub=1024, ctx=40960, reqs=[('32k', P('p32k'), 64, 1)])
    finally:
        restore_gpu()
def stage_PLV():
    """decode-heavy sustained throughput, perf level auto vs high: Qwen4 best, 3 chat replies (256 tok) + 2k + 8k, 2 rounds, 2 min rest"""
    try:
        for rep in (1, 2):
            for lv in (('high', 'auto') if rep == 1 else ('auto', 'high')):
                perflevel(lv); time.sleep(120)
                tag = f'PLV_iq2xs_{lv}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'PLV', c=512, ub=2048, prep=tele(tag))
    finally:
        restore_gpu()
def stage_H2H():
    """same-session old best vs new best, 2 rounds, 2 min rest before each; workload = 3 chat replies (256 tok) + 2k + 8k.
    Qwen4 old: q4d n24 ub2048 q8_0 KV 16k ctx; new: q4s2 n24 ub2048 c512 adaptive q4 KV 32k ctx.
    Inkling old: q4m -ot layers 5,18,19 q4_0 KV 32k; new: q4s2 n8 c256 ub1024 adaptive q4 KV 32k."""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    OT = ['-ot', 'blk\\.(5|18|19)\\.ffn_(gate_up|down)_exps=CPU']
    runs = [('q4old', lambda tag: q4('H2H', tag, eng='upd', ncmoe=24, ub=2048, ctx=16384, kv='q8_0', reqs=R)),
            ('q4new', lambda tag: best(tag, 'H2H', c=512, ub=2048)),
            ('inkold', lambda tag: q4('H2H', tag, eng='upm', q='ink', ncmoe=0, ub=1024, ctx=32768, kv='q4_0', extra=OT, reqs=R)),
            ('inknew', lambda tag: best(tag, 'H2H', q='ink', n=8, c=256, ub=1024))]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, fn in (runs if rep == 1 else runs[::-1]):
                time.sleep(120); fn(f'H2H_{name}_r{rep}_' + time.strftime('%H%M'))
    finally:
        restore_gpu()
def stage_ISO():
    """which part of the new best costs decode: all 32k ctx, 2 rounds, 2 min rest; same workload as H2H.
    Qwen4 q4s2 n24 ub2048: q8 KV no cache / adaptive q4 no cache / adaptive q4 + c512 / q8 KV + c512.
    Inkling q4s2 -ot 5,18,19 ub1024: q4_0 KV / adaptive q4 KV."""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    OT = ['-ot', 'blk\\.(5|18|19)\\.ffn_(gate_up|down)_exps=CPU']
    def qw(kv, c):
        def f(tag):
            if kv == 'ak4': best(tag, 'ISO', c=c, ub=2048)
            else: q4('ISO', tag, eng='ups2', ncmoe=24, ub=2048, ctx=32768, kv='q8_0', cache=c, extra=(['--moe-cache-cpu-share', '1.0'] if c else []), reqs=R)
        return f
    def ik(kv):
        def f(tag):
            if kv == 'ak4': q4('ISO', tag, eng='ups2', q='ink', ncmoe=0, ub=1024, ctx=32768, kv=BEST_K, extra=['-ctv', BEST_V] + OT, env=BEST_ENV, reqs=R)
            else: q4('ISO', tag, eng='ups2', q='ink', ncmoe=0, ub=1024, ctx=32768, kv='q4_0', extra=OT, reqs=R)
        return f
    runs = [('q4_q8_c0', qw('q8', 0)), ('q4_ak4_c0', qw('ak4', 0)), ('q4_ak4_c512', qw('ak4', 512)), ('q4_q8_c512', qw('q8', 512)),
            ('ink_ot_q4', ik('q4')), ('ink_ot_ak4', ik('ak4'))]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, fn in (runs if rep == 1 else runs[::-1]):
                time.sleep(120); fn(f'ISO_{name}_r{rep}_' + time.strftime('%H%M'))
    finally:
        restore_gpu()
def stage_LC64():
    """64k: does GPU-as-cache (n28 + 1250 MiB) beat the static split (n24, no cache)? 256-token decode to average over pauses, ub 1024, 2 rounds"""
    R = [('warm', P('p2k'), 16, 1), ('64k', P('p64k'), 256, 1)]
    k, v, _, _, env = SWEEP['k4v4']
    runs = [('n24_c0', lambda tag: q4('LC64', tag, eng='ups2', ncmoe=24, ub=1024, ctx=73728, kv=k, extra=['-ctv', v], env=env, reqs=R)),
            ('n28_c1250', lambda tag: q4('LC64', tag, eng='ups2', ncmoe=28, ub=1024, ctx=73728, kv=k, cache=1250, extra=['-ctv', v, '--moe-cache-cpu-share', '1.0'], env=env, reqs=R))]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, fn in (runs if rep == 1 else runs[::-1]):
                time.sleep(120); fn(f'LC64_iq2xs_{name}_r{rep}_' + time.strftime('%H%M'))
    finally:
        restore_gpu()
Q4['gsq2s'] = M + 'qwen4gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf'   # ISTA-DASLab GSQ-RCO IQ2_S, n-gram table Q8_0 as file 2
def stage_GSQ():
    """ISTA-DASLab GSQ-RCO IQ2_S (2.75 bpw, 11.88 GB on GPU) vs Unsloth UD-IQ2_XS, both with the Q8_0 n-gram table as file 2.
    Best short-context setup (q4s2, ub2048, 32k, adaptive q4 KV, no cache); IQ2_S needs ~2 more CPU expert layers for the same VRAM.
    Speed: 2 rounds, 2 min rest before each, chat replies + 2k + 8k. Then quality: ppl prose/docs/code (8 chunks) + code check."""
    runs = [('iq2xs_n24', 'iq2xs', 24), ('gsq2s_n26', 'gsq2s', 26), ('gsq2s_n25', 'gsq2s', 25)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, q, n in (runs if rep == 1 else runs[::-1]):
                time.sleep(120); best(f'GSQ_{name}_r{rep}_' + time.strftime('%H%M'), 'GSQ', q=q, n=n, c=0, ub=2048)
    finally:
        restore_gpu()
    for q, n in (('gsq2s', 26), ('iq2xs', 24)):
        ppl3('GSQQ', f'GSQQ_{q}_ak4v4', 'upk', n, q=q, chunks=8, env=EDGE, extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
        codecheck(f'GSQC_{q}_ak4v4', 'upk', n, q=q, kv='q4_0', extra=['-ctv', 'q4_0'], env=EDGE)
def stage_GSQ2():
    """GSQ IQ2_S at the matched split: its GPU part is 12.32 GB vs UD-IQ2_XS 12.63 GB (file is bigger only from the BF16 token embedding,
    which stays in RAM), and its first layers are the small low-bit ones. n24 and n23 for both, 2 rounds, 2 min rest."""
    runs = [('iq2xs_n24', 'iq2xs', 24), ('gsq2s_n24', 'gsq2s', 24), ('gsq2s_n23', 'gsq2s', 23), ('iq2xs_n23', 'iq2xs', 23)]
    try:
        perflevel('high')
        for rep in (1, 2):
            for name, q, n in (runs if rep == 1 else runs[::-1]):
                time.sleep(120); best(f'GSQ2_{name}_r{rep}_' + time.strftime('%H%M'), 'GSQ2', q=q, n=n, c=0, ub=2048)
    finally:
        restore_gpu()
def cool(target=62, maxwait=900):
    """rest until the GPU junction is at or below target C (max maxwait s), so every run starts from the same temperature"""
    t0 = time.time()
    while time.time() - t0 < maxwait:
        j = int(open(H + '/temp2_input').read()) // 1000
        if j <= target: break
        time.sleep(10)
    time.sleep(30)
    print('cooled to', int(open(H + '/temp2_input').read()) // 1000, 'C after', round(time.time() - t0), 's', flush=True)
def stage_GSQ3():
    """GSQ2 again with a temperature-based rest (junction <= 62 C) instead of a fixed 2 minutes: n24 and n23 for both, 2 rounds"""
    runs = [('iq2xs_n24', 'iq2xs', 24), ('gsq2s_n24', 'gsq2s', 24), ('gsq2s_n23', 'gsq2s', 23), ('iq2xs_n23', 'iq2xs', 23)]
    try:
        for rep in (1, 2):
            for name, q, n in (runs if rep == 1 else runs[::-1]):
                restore_gpu(); cool(); perflevel('high')
                best(f'GSQ3_{name}_r{rep}_' + time.strftime('%H%M'), 'GSQ3', q=q, n=n, c=0, ub=2048)
    finally:
        restore_gpu()
def stage_WATT():
    """lower GPU power below the fixed 50 W cap with clock levers (no root): perf high / auto / auto + POWER_SAVING profile /
    HBM capped at 680 MHz / perf low (300 MHz shader). Qwen4 UD-IQ2_XS best short setup, cool-down rest, governor 85/78."""
    def setp(name):
        restore_gpu()
        if name == 'high': perflevel('high')
        elif name == 'powersave':
            lact('set_performance_level', {'id': GPU_ID, 'performance_level': 'manual'}); confirm()
            lact('set_power_profile_mode', {'id': GPU_ID, 'index': 2, 'custom_heuristics': []}); confirm()
            print('profile', [l for l in open(DEV + '/pp_power_profile_mode').read().splitlines() if '*' in l], flush=True)
        elif name == 'mclk680': memstates([0, 1, 2])
        elif name == 'low': perflevel('low')
    order = ['high', 'auto', 'powersave', 'mclk680', 'low', 'low', 'high']
    try:
        for i, name in enumerate(order):
            restore_gpu(); cool(); setp(name)
            tag = f'WATT_{name}_{i}_' + time.strftime('%H%M')
            best(tag, 'WATT', c=0, ub=2048, prep=tele(tag))
    finally:
        restore_gpu()
def stage_CPUQ():
    """CPU heat on the shared heatpipe: GNOME Power Saver (TuneD mbp-quiet via thermal-profile: RAPL PL1/PL2 20/30 W, no turbo, TCC 10)
    with GPU perf high and low, 2 rounds; compare with WATT (Balanced: PL1/PL2 35/60 W, turbo). Cool-down rest, governor 85/78."""
    tp = open('/etc/tuned/active_profile').read().strip()
    print('TuneD', tp, 'RAPL PL1', int(open('/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw').read()) // 10**6, 'W', flush=True)
    try:
        for rep in (1, 2):
            for lv in (('high', 'low') if rep == 1 else ('low', 'high')):
                restore_gpu(); cool(); perflevel(lv)
                tag = f'CPUQ_{tp}_{lv}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'CPUQ', c=0, ub=2048, prep=tele(tag))
    finally:
        restore_gpu()
def stage_FANS():
    """fans working (t2smc loaded, t2fan-gpu mode=full): same workload as WATT/GSQ3, governor 85/78, cool-down rest.
    Qwen4 UD-IQ2_XS perf high x2 and perf auto, Inkling -ot 5,18,19 perf high x2."""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    OT = ['-ot', 'blk\\.(5|18|19)\\.ffn_(gate_up|down)_exps=CPU']
    def ink(tag): q4('FANS', tag, eng='ups2', q='ink', ncmoe=0, ub=1024, ctx=32768, kv=BEST_K, extra=['-ctv', BEST_V] + OT, env=BEST_ENV, reqs=R, prep=tele(tag))
    def qw(tag): best(tag, 'FANS', c=0, ub=2048, prep=tele(tag))
    runs = [('q4_high', 'high', qw), ('ink_high', 'high', ink), ('q4_auto', 'auto', qw), ('q4_high', 'high', qw), ('ink_high', 'high', ink)]
    try:
        for i, (name, lv, fn) in enumerate(runs):
            restore_gpu(); cool(); perflevel(lv)
            fn(f'FANS_{name}_{i}_' + time.strftime('%H%M'))
    finally:
        restore_gpu()
def stage_FANS2():
    """FANS repeats skipped by the deadline: Qwen4 perf high, Inkling perf high (fans on, governor 85/78, cool-down rest)"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    OT = ['-ot', 'blk\\.(5|18|19)\\.ffn_(gate_up|down)_exps=CPU']
    try:
        restore_gpu(); cool(); perflevel('high'); tag = 'FANS_q4_high_3_' + time.strftime('%H%M'); best(tag, 'FANS', c=0, ub=2048, prep=tele(tag))
        restore_gpu(); cool(); perflevel('high'); tag = 'FANS_ink_high_4_' + time.strftime('%H%M')
        q4('FANS', tag, eng='ups2', q='ink', ncmoe=0, ub=1024, ctx=32768, kv=BEST_K, extra=['-ctv', BEST_V] + OT, env=BEST_ENV, reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
Q4['bon25'] = M + 'bonsai25/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf'   # Prism ML Ternary Bonsai 2.5 27B, Q2_0 (stock llama.cpp), MTP head included
def bon_smoke(tag):
    def prep(port):
        body = json.dumps({'messages': [{'role': 'system', 'content': 'You are a helpful assistant'},
                                        {'role': 'user', 'content': 'Write a Python function that returns the n-th Fibonacci number, then say in one sentence what it does.'}],
                           'max_tokens': 700, 'temperature': 0, 'chat_template_kwargs': {'reasoning_effort': 'medium'}}).encode()
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'}), timeout=900))
            m = d['choices'][0]['message']; t = d.get('timings', {})
            print('SMOKE', tag, 'reasoning', len(m.get('reasoning_content') or ''), 'chars; answer:', (m.get('content') or '')[:600].replace(chr(10), ' | '), 'tg', t.get('predicted_per_second'), flush=True)
        except Exception as e:
            print('SMOKE', tag, 'ERR', e, flush=True)
    return prep
def stage_BON():
    """Ternary Bonsai 2.5 27B Q2_0 (dense, qwen35 hybrid attention, Hadamard-rotated ternary) on q4s2 Vulkan, all 65 layers on GPU.
    Fit at 16k ctx, q4 KV, ub 512; chat smoke (reasoning medium); speed RD + 2k + 8k; fans on, governor 85/78, cool-down rest."""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for i, (ub, ctx) in enumerate(((512, 16384), (512, 16384))):
            restore_gpu(); cool(); perflevel('high')
            tag = f'BON_q2_ub{ub}_c{ctx // 1024}k_{i}_' + time.strftime('%H%M')
            q4('BON', tag, eng='ups2', q='bon25', ncmoe=0, ub=ub, ctx=ctx, kv='q4_0', reqs=R, prep=bon_smoke(tag) if i == 0 else tele(tag))
    finally:
        restore_gpu()
def stage_BONM():
    """Bonsai 2.5 27B: built-in MTP draft head (draft-mtp n 2 / 3) vs none on the chat prompts (thinking off, 256 tokens), 8k ctx, q4 KV,
    fans on, governor 85/78, cool-down rest before each, 2 rounds"""
    cfgs = ['none', 'mtp2', 'mtp3']
    try:
        for rep in (1, 2):
            for name in (cfgs if rep == 1 else cfgs[::-1]):
                restore_gpu(); cool(); perflevel('high')
                tag = f'BONM_{name}_r{rep}_' + time.strftime('%H%M')
                q4('BONM', tag, eng='ups2', q='bon25', ncmoe=0, ub=512, ctx=8192, kv='q4_0', extra=['--jinja'] + SPEC_CFG[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_FSPEC():
    """drafters on the fans-on best config (kernel 7.3.4, macsmc fans full, perf high, governor 85/78, cool-down rest), chat prompts x2,
    2 rounds in alternating order: none n24 ub2048 / MTP 2 n26 / MTP 2 with the MTP block's experts on CPU n24 / suffix + MTP 2 n26"""
    cfgs = [('none', 24, 2048), ('mtp2', 26, 1024), ('mtp2ot', 24, 1024), ('suffix+mtp2', 26, 1024)]
    try:
        for rep in (1, 2):
            for name, n, ub in (cfgs if rep == 1 else cfgs[::-1]):
                restore_gpu(); cool(); perflevel('high')
                tag = f'FSPEC_{name}_n{n}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'FSPEC', n=n, c=0, ub=ub, extra=['--jinja'] + SPEC_CFG[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
RENV = {'default': {}, 'force_mmvq': {'GGML_VK_FORCE_MMVQ': '1'}, 'no_mmvq': {'GGML_VK_DISABLE_MMVQ': '1'},
        'no_intdot': {'GGML_VK_DISABLE_INTEGER_DOT_PRODUCT': '1'}, 'no_fusion': {'GGML_VK_DISABLE_FUSION': '1'},
        'no_graphopt': {'GGML_VK_DISABLE_GRAPH_OPTIMIZE': '1'}}
def stage_RENV():
    """RDNA guide ideas, no-code A/B on the fans-on best config (n24 ub2048 32k q4 KV, perf high, no drafter, decode prompts only):
    mat-vec path (MMVQ int-dot vs dequant), int-dot off, fusion off (how much fusion is worth), graph reorder off. 2 rounds alternating."""
    names = list(sys.argv[2:] or RENV)
    try:
        for rep in (1, 2):
            for name in (names if rep == 1 else names[::-1]):
                restore_gpu(); cool(); perflevel('high')
                tag = f'RENV_{name}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'RENV', c=0, ub=2048, env=RENV[name], reqs=RD, prep=tele(tag))
    finally:
        restore_gpu()
BIN['q4r'] = HOME + '/llama.cpp-q4r/build/bin/'; ENV['q4r'] = VK   # q4-rdna1-tune: q4s2 + env-gated mat-vec tuning (GGML_VK_MMV_*)
def stage_BUILDR():
    """build ~/llama.cpp-q4r (same flags as q4s2), serialized in the GPU queue so compile heat does not skew a run"""
    L = '/home/sterl/lin_work'
    cfg = ['cmake', '-S', HOME + '/llama.cpp-q4r', '-B', HOME + '/llama.cpp-q4r/build', '-DCMAKE_BUILD_TYPE=Release', '-DGGML_VULKAN=ON', '-DGGML_CCACHE=ON',
           '-DBUILD_SHARED_LIBS=ON', '-DLLAMA_BUILD_TESTS=ON', f'-DGGML_VULKAN_SHADERC_GLSLC={L}/sysroot/usr/bin/glslc', f'-DGGML_VULKAN_SHADERC_INCLUDE_DIR={L}/shaderc-dev/usr/include',
           '-DGGML_VULKAN_SHADERC_LIBRARY=/usr/lib64/libshaderc_shared.so.1', f'-DVulkan_GLSLC_EXECUTABLE={L}/sysroot/usr/bin/glslc', f'-DVulkan_INCLUDE_DIR={L}/sysroot/usr/include', '-DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1', f'-DSPIRV-Headers_DIR={L}/sysroot/usr/share/cmake/SPIRV-Headers']
    for c in (cfg, ['cmake', '--build', HOME + '/llama.cpp-q4r/build', '-j8', '--target', 'llama-server', 'llama-perplexity', 'test-backend-ops']):
        r = subprocess.run(c, capture_output=True, text=True)
        print('BUILDR', c[1], 'rc', r.returncode, (r.stdout + r.stderr)[-1500:] if r.returncode else '', flush=True)
        if r.returncode: return
def vkprof(stage, tag, eng='ups2', env=None, ub=2048, q='iq2xs', n=24, extra=()):
    """one perf-logger run: 2k prompt then 48 decoded tokens, 32k q4 KV; per-op times in the log"""
    e = dict(BEST_ENV, GGML_VK_PERF_LOGGER='1', GGML_VK_PERF_LOGGER_FREQUENCY='8', **(env or {}))
    q4(stage, tag, eng=eng, q=q, ncmoe=n, ub=ub, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V] + list(extra), env=e, reqs=[('2k', P('p2k'), 48, 1)])
RTUNE = {'base': {}, 'large_wg': {'GGML_VK_MMV_LARGE_WG': '1'}, 'wave64': {'GGML_VK_MMV_WAVE': '64'},
         'kq1': {'GGML_VK_MMV_RM_KQ': '1'}, 'kq4': {'GGML_VK_MMV_RM_KQ': '4'}, 'kq8': {'GGML_VK_MMV_RM_KQ': '8'},
         'iq2': {'GGML_VK_MMV_RM_IQ': '2'}, 'iq8': {'GGML_VK_MMV_RM_IQ': '8'},
         'std2': {'GGML_VK_MMV_RM_STDQ': '2'}, 'std4': {'GGML_VK_MMV_RM_STDQ': '4'},
         'kqint2': {'GGML_VK_MMV_RM_KQ_INT': '2'}, 'stdint2': {'GGML_VK_MMV_RM_STDQ_INT': '2'}, 'stdint4': {'GGML_VK_MMV_RM_STDQ_INT': '4'},
         'hcgate': {'GGML_VK_HC_POST_GATE_FIRST': '1'}, 'base2': {}}
def stage_PROF2():
    """per-op decode profile of the current best build (q4s2) - baseline for the fusion work"""
    try:
        restore_gpu(); cool(); perflevel('high'); vkprof('PROF2', 'PROF2_ups2_' + time.strftime('%H%M'))
    finally:
        restore_gpu()
def stage_RTUNE():
    """mat-vec tuning knobs on q4r, perf-logger runs (per-kernel times, not tok/s): wave size, large workgroups, rows per workgroup"""
    names = list(sys.argv[2:] or RTUNE)
    if not os.path.exists(BIN['q4r'] + 'llama-server'):
        print('RTUNE: no q4r build, skipped', flush=True); return
    try:
        for name in names:
            restore_gpu(); cool(); perflevel('high')
            vkprof('RTUNE', f'RTUNE_{name}_' + time.strftime('%H%M'), eng='q4r', env=RTUNE[name])
    finally:
        restore_gpu()
HCG = {'off': {}, 'on': {'GGML_VK_HC_POST_GATE_FIRST': '1'}}
def stage_HCGQ():
    """quality of GGML_VK_HC_POST_GATE_FIRST (sigmoid*2 computed inside the HC_POST shader): ppl 3 corpora + code check, off vs on, q4r"""
    for name, env in HCG.items():
        e = dict(EDGE, **env)
        ppl3('HCGQ', f'HCGQ_{name}', 'q4r', 24, chunks=8, env=e, extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
        codecheck(f'HCGC_{name}', 'q4r', 24, kv='q4_0', extra=['-ctv', 'q4_0'], env=e)
def stage_HCG():
    """end-to-end decode/prefill, HC_POST gate fusion off/on/on/off on q4r, fans-on best config, cool-down rest"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            tag = f'HCG_{name}_{i}_' + time.strftime('%H%M')
            q4('HCG', tag, eng='q4r', q='iq2xs', ncmoe=24, ub=2048, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V],
               env=dict(BEST_ENV, **HCG[name]), reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_STIME():
    """where a decode token's wall time goes on the host: GGML_SCHED_TIMING (q4r patch) per graph = CPU expert splits vs Vulkan submit vs waits"""
    try:
        restore_gpu(); cool(); perflevel('high')
        tag = 'STIME_q4r_n24_' + time.strftime('%H%M')
        q4('STIME', tag, eng='q4r', q='iq2xs', ncmoe=24, ub=2048, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V],
           env=dict(BEST_ENV, GGML_SCHED_TIMING='16'), reqs=RD, prep=tele(tag))
    finally:
        restore_gpu()
CPUX = {'base': [], 'poll0': ['--poll', '0'], 'poll100': ['--poll', '100'], 'pin8': ['-C', 'FF', '--cpu-strict', '1'],
        'tb16': ['-tb', '16'], 'tb12': ['-tb', '12'], 'prio2': ['--prio', '2']}
def stage_CPUX():
    """CPU-side knobs for the 24 CPU expert layers (q4s2 best config + HC_POST off): polling, pinning to the 8 physical cores (CPUs 0-7,
    siblings 8-15), batch threads for prefill, priority. Decode prompts + 2k + 8k, 2 rounds alternating, cool-down rest."""
    names = list(sys.argv[2:] or CPUX)
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name in (names if rep == 1 else names[::-1]):
                restore_gpu(); cool(); perflevel('high')
                tag = f'CPUX_{name}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'CPUX', c=0, ub=2048, extra=CPUX[name], reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
TTH = {'t8': [], 't12': ['-t', '12'], 't16': ['-t', '16'], 't8pin': ['-C', 'FF', '--cpu-strict', '1']}
def stage_TTH():
    """decode threads: IQ3_XXS down gains 13% from hyperthreads in the kernel bench (16.7 -> 18.9 GB/s); -t 12 / 16 vs 8 (+ pinned 8), 2 rounds"""
    names = list(sys.argv[2:] or TTH)
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name in (names if rep == 1 else names[::-1]):
                restore_gpu(); cool(); perflevel('high')
                tag = f'TTH_{name}_r{rep}_' + time.strftime('%H%M')
                best(tag, 'TTH', c=0, ub=2048, extra=TTH[name], reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
Q4['q2kxl'] = M + 'qwen4/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'   # 12-08: experts IQ3_XXS gate/up + IQ3_S/IQ4_XS down; shard 2 = GSQ Q8_0 n-gram table (symlink)
def stage_Q2K():
    """UD-Q2_K_XL on the fans-on best config (q4s2, ub2048, 32k, adaptive q4 KV, pinned 8 threads): fit at n-cpu-moe 30 / 29 / 28
    (VRAM, decode, 2k/8k prefill), then quality (ppl 3 corpora, code check) at n30"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    PIN = ['-C', 'FF', '--cpu-strict', '1', '--no-host']   # --no-host: 9.7 GB of CPU experts exceed the 7.9 GB GTT pinned-host limit
    try:
        for n in (30, 29, 28):
            restore_gpu(); cool(); perflevel('high')
            tag = f'Q2K_n{n}_' + time.strftime('%H%M')
            q4('Q2K', tag, eng='ups2', q='q2kxl', ncmoe=n, ub=2048, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V] + PIN, env=BEST_ENV, reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
    ppl3('Q2KQ', 'Q2KQ_n30', 'ups2', 30, q='q2kxl', chunks=8, env=EDGE, extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0', '--no-host'])
    codecheck('Q2KC_n30', 'ups2', 30, q='q2kxl', kv='q4_0', extra=['-ctv', 'q4_0', '--no-host'], env=EDGE)
def stage_PROF3():
    """per-op decode profile of UD-Q2_K_XL on q4r (n-cpu-moe from argv, default 30)"""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    try:
        restore_gpu(); cool(); perflevel('high'); vkprof('PROF3', f'PROF3_q2kxl_n{n}_' + time.strftime('%H%M'), eng='q4r', q='q2kxl', n=n, extra=['--no-host'])
    finally:
        restore_gpu()
FSUB = {'base': {}, 'fs16': {'GGML_VK_FIRST_SUBMIT_NODES': '16'}, 'fs48': {'GGML_VK_FIRST_SUBMIT_NODES': '48'}}
def stage_FSUB():
    """early first submit per Vulkan split (q4r GGML_VK_FIRST_SUBMIT_NODES): GPU starts while the rest of the split is recorded.
    UD-Q2_K_XL, pinned 8 threads, n-cpu-moe from argv (default 30), 2 rounds in mirrored order"""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    names = list(FSUB)
    try:
        for rep in (1, 2):
            for name in (names if rep == 1 else names[::-1]):
                restore_gpu(); cool(); perflevel('high')
                tag = f'FSUB_{name}_r{rep}_' + time.strftime('%H%M')
                q4('FSUB', tag, eng='q4r', q='q2kxl', ncmoe=n, ub=2048, ctx=32768, kv=BEST_K, cache=0,
                   extra=['-ctv', BEST_V, '-C', 'FF', '--cpu-strict', '1', '--no-host'], env=dict(BEST_ENV, **FSUB[name]), reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
SMK = {'off': {}, 'on': {'GGML_VK_MMV_SMALLK': '1'}}
def stage_SMK():
    """q6_K small-k mat-vec row split (q4r GGML_VK_MMV_SMALLK, hc up m=8192 k=256): per-kernel profile off/on, ppl 3 corpora + code check,
    then end-to-end decode/prefill off/on/on/off, IQ2_XS best config with pinned threads"""
    try:
        for name in ('off', 'on'):
            restore_gpu(); cool(); perflevel('high'); vkprof('SMK', f'SMKP_{name}_' + time.strftime('%H%M'), eng='q4r', env=SMK[name])
    finally:
        restore_gpu()
    for name, env in SMK.items():
        ppl3('SMKQ', f'SMKQ_{name}', 'q4r', 24, chunks=8, env=dict(EDGE, **env), extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
        codecheck(f'SMKC_{name}', 'q4r', 24, kv='q4_0', extra=['-ctv', 'q4_0'], env=dict(EDGE, **env))
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            tag = f'SMK_{name}_{i}_' + time.strftime('%H%M')
            q4('SMK', tag, eng='q4r', q='iq2xs', ncmoe=24, ub=2048, ctx=32768, kv=BEST_K, cache=0,
               extra=['-ctv', BEST_V, '-C', 'FF', '--cpu-strict', '1'], env=dict(BEST_ENV, **SMK[name]), reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_RTIME():
    """host time inside the Vulkan graph_compute (q4r GGML_VK_REC_TIMING) next to GGML_SCHED_TIMING, decode on the IQ2_XS best config"""
    try:
        restore_gpu(); cool(); perflevel('high')
        tag = 'RTIME_q4r_n24_' + time.strftime('%H%M')
        q4('RTIME', tag, eng='q4r', q='iq2xs', ncmoe=24, ub=2048, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V, '-C', 'FF', '--cpu-strict', '1'],
           env=dict(BEST_ENV, GGML_SCHED_TIMING='64', GGML_VK_REC_TIMING='64', GGML_VK_MMV_SMALLK='1'), reqs=RD, prep=tele(tag))
    finally:
        restore_gpu()
RPL = {'off': {}, 'on': {'GGML_VK_GRAPH_REPLAY': '1', 'GGML_VK_GRAPH_REPLAY_STATS': '1'}}
def stage_RPL():
    """Vulkan command-buffer replay for unchanged split graphs (q4r GGML_VK_GRAPH_REPLAY), off/on/on/off, IQ2_XS best config + pinned + SMALLK,
    with GGML_SCHED_TIMING / GGML_VK_REC_TIMING in the logs"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            tag = f'RPL_{name}_{i}_' + time.strftime('%H%M')
            q4('RPL', tag, eng='q4r', q='iq2xs', ncmoe=24, ub=2048, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V, '-C', 'FF', '--cpu-strict', '1'],
               env=dict(BEST_ENV, GGML_VK_MMV_SMALLK='1', GGML_SCHED_TIMING='128', GGML_VK_REC_TIMING='512', **RPL[name]), reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_RPLS():
    """graph replay with the suffix + MTP 2 drafters (n26 ub1024, chat prompts x2), off/on/on/off, q4r + pinned + SMALLK"""
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            tag = f'RPLS_{name}_{i}_' + time.strftime('%H%M')
            q4('RPLS', tag, eng='q4r', q='iq2xs', ncmoe=26, ub=1024, ctx=32768, kv=BEST_K, cache=0,
               extra=['-ctv', BEST_V, '--jinja', '-C', 'FF', '--cpu-strict', '1'] + SPEC_CFG['suffix+mtp2'],
               env=dict(BEST_ENV, GGML_VK_MMV_SMALLK='1', **RPL[name]), reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_RPLQ():
    """quality with graph replay on (it should be bit-exact): ppl 3 corpora + code check"""
    e = dict(EDGE, GGML_VK_GRAPH_REPLAY='1', GGML_VK_MMV_SMALLK='1')
    ppl3('RPLQ', 'RPLQ_on', 'q4r', 24, chunks=8, env=e, extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
    codecheck('RPLC_on', 'q4r', 24, kv='q4_0', extra=['-ctv', 'q4_0'], env=e)
AGET = {'off': {}, 'on': {'GGML_SCHED_ASYNC_GET': '1'}}
def stage_AGET():
    """scheduler async device->host input reads (q4r GGML_SCHED_ASYNC_GET), off/on/on/off, replay on, IQ2_XS best config + pinned + SMALLK, timers in logs"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            tag = f'AGET_{name}_{i}_' + time.strftime('%H%M')
            q4('AGET', tag, eng='q4r', q='iq2xs', ncmoe=24, ub=2048, ctx=32768, kv=BEST_K, cache=0, extra=['-ctv', BEST_V, '-C', 'FF', '--cpu-strict', '1'],
               env=dict(BEST_ENV, GGML_VK_MMV_SMALLK='1', GGML_SCHED_TIMING='128', **RPL['on'], **AGET[name]), reqs=R, prep=tele(tag))
    finally:
        restore_gpu()
def stage_AGETQ():
    """quality with replay + async input reads + SMALLK on: ppl 3 corpora + code check"""
    e = dict(EDGE, GGML_VK_GRAPH_REPLAY='1', GGML_SCHED_ASYNC_GET='1', GGML_VK_MMV_SMALLK='1')
    ppl3('AGETQ', 'AGETQ_on', 'q4r', 24, chunks=8, env=e, extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
    codecheck('AGETC_on', 'q4r', 24, kv='q4_0', extra=['-ctv', 'q4_0'], env=e)
def stage_AGETS():
    """async device->host split inputs with the suffix + MTP 2 drafters (n26 ub1024, chat prompts x2), replay on, async off/on/on/off"""
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            tag = f'AGETS_{name}_{i}_' + time.strftime('%H%M')
            q4('AGETS', tag, eng='q4r', q='iq2xs', ncmoe=26, ub=1024, ctx=32768, kv=BEST_K, cache=0,
               extra=['-ctv', BEST_V, '--jinja', '-C', 'FF', '--cpu-strict', '1'] + SPEC_CFG['suffix+mtp2'],
               env=dict(BEST_ENV, GGML_VK_MMV_SMALLK='1', **RPL['on'], **AGET[name]), reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
# ---- 2026-12-08 "do them all" round: q4r + SMALLK + replay + async-get is the Dec-08 best config
BEST9 = dict(BEST_ENV, GGML_VK_MMV_SMALLK='1', GGML_VK_GRAPH_REPLAY='1', GGML_VK_GRAPH_REPLAY_STATS='1', GGML_SCHED_ASYNC_GET='1')
def q9(stage, tag, **kw):
    kw.setdefault('eng', 'q4r'); kw.setdefault('ncmoe', 24); kw.setdefault('ub', 2048); kw.setdefault('ctx', 32768)
    kw.setdefault('kv', 'q4_0'); kw.setdefault('cache', 0)
    kw.setdefault('extra', ['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1'])
    e = dict(BEST9); e.update(kw.pop('env', {}) or {}); kw['env'] = e
    return q4(stage, tag, **kw)
def stage_ALLBASE():
    """sanity: Dec-08 best config reproduced (fans on, perf high)"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLBASE', 'ALLBASE_q4r_best_' + time.strftime('%H%M'), reqs=R, prep=tele('ALLBASE_q4r_best'))
    finally:
        restore_gpu()
def stage_ALLFIT():
    """#4/#5 screens at ctx 131072: n23/n22 fit (idea 4), ub2048@128k-class depth device-lost vs nodes-per-submit 30 (idea 5)"""
    try:
        for name, n, ub, env, reqs in (
            ('n23', 23, 2048, None, [('2k', P('p2k'), 64, 2)]),
            ('n22', 22, 2048, None, [('2k', P('p2k'), 64, 2)]),
            ('n24ub2048d8k', 24, 2048, None, [('8k', P('p8k'), 64, 1)]),
            ('n24ub2048nps30d8k', 24, 2048, {'GGML_VK_MAX_NODES_PER_SUBMIT': '30'}, [('8k', P('p8k'), 64, 1)]),
        ):
            restore_gpu(); cool(); perflevel('high')
            q9('ALLFIT', f'ALLFIT_{name}_' + time.strftime('%H%M'), ncmoe=n, ub=ub, ctx=131072, env=env, reqs=reqs, prep=tele(f'ALLFIT_{name}'))
    finally:
        restore_gpu()
def stage_ALLPROF():
    """#1 histogram: per-op decode profile + dispatch counts on the Dec-08 best config (q4r, replay+async+SMALLK)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        e = {k: v for k, v in BEST9.items() if k not in BEST_ENV}
        vkprof('ALLPROF', 'ALLPROF_q4r_best9_' + time.strftime('%H%M'), eng='q4r', env=e, extra=['-C', 'FF', '--cpu-strict', '1'])
    finally:
        restore_gpu()
DF5 = ['--spec-type', 'draft-dflash2', '-md', HOME + '/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf', '-ngld', '99', '--spec-draft-n-max', '5', '--spec-draft-p-min', '0.6']
def stage_ALLRPLD():
    """#3: graph-replay stats (log lines) for plain decode vs suffix+mtp2 vs dflash2 on q4r; replay coverage per path"""
    try:
        for name, extra, reqs, prep in (
            ('plain', [], RD, None),
            ('sufmtp2', ['--jinja'] + SPEC_CFG['suffix+mtp2'], [], 'spec'),
            ('df5p6', ['--jinja'] + DF5, [], 'spec'),
        ):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLRPLD_{name}_' + time.strftime('%H%M')
            q9('ALLRPLD', tag, ncmoe=26, ub=1024, extra=['-ctv', 'q4_0', '--cpu-strict', '0'] + extra,
               reqs=reqs, prep=(spec_prep(tag) if prep == 'spec' else tele(tag)))
            lg = open(f'{C}/logs/{tag}.log', errors='ignore').read()
            for line in lg.splitlines():
                if 'VK_GRAPH_REPLAY replays' in line: print('REPLAYSTATS', name, line.strip()[-160:], flush=True)
    finally:
        restore_gpu()
def stage_ALLCAP():
    """#8: cap ladder 35/40/50 W (session cap=) on 32k prefill + decode, fans on, perf high; cap restored to 50 after"""
    R = [('32k', P('p32k'), 64, 1)]
    try:
        for w in (35, 40, 50):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLCAP_{w}w_' + time.strftime('%H%M')
            e = dict(os.environ); e.update(ENV['q4r']); e.update(BEST9)
            av = args('q4r', Q4['iq2xs'], ctx=32768, ub=2048, ncmoe=24, kv='q4_0', cache=0,
                      extra=['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1'])
            session('ALLCAP', tag, 'q4r', av, e, Q4['iq2xs'], 32768, R, note=tag, cap=w)
    finally:
        restore_gpu(); set_cap(50)
def stage_ALLCACHE():
    """#9: prompt-cache reuse measurements - same 8k prompt twice (cache_prompt=true), then shared-prefix variant (--cache-reuse 256)"""
    def prepf(port):
        prompt = open(P('p8k')).read()
        for lab, body_txt in (('cold', prompt), ('warm_same', prompt), ('warm_prefix', prompt[:len(prompt) // 2] + '\nThe topic shifts here. Summarize the above.')):
            for i in range(2 if lab == 'cold' else 1):
                b = json.dumps({'prompt': body_txt, 'n_predict': 16, 'temperature': 0, 'cache_prompt': True}).encode()
                t0 = time.time()
                d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', b, {'Content-Type': 'application/json'}), timeout=900))
                t = d['timings']
                print(f'CACHE {lab} rep{i} prompt_ms={t["prompt_ms"]:.0f} pp={t["prompt_per_second"]:.1f} prompt_n={t["prompt_n"]} tg={t["predicted_per_second"]:.1f} wall={time.time()-t0:.1f}', flush=True)
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCACHE', 'ALLCACHE_q4r_' + time.strftime('%H%M'), extra=['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1', '--cache-reuse', '256'],
           reqs=[], prep=prepf)
    finally:
        restore_gpu()
# ---- all9 round 2: mixed-Q2KCPU model (#2) and MTP+external-draft combo on q4x (#6)
Q4['q2kcpu'] = M + 'qwen4q2k/Qwen4-35B-A3B-MIX-Q2KCPU-00001-of-00002.gguf'
BIN['q4x'] = HOME + '/llama.cpp-q4x/build/bin/'; ENV['q4x'] = VK   # q4r + PR27897 (separate MTP/external draft contexts)
def stage_ALLQ2KQ():
    """#2 quality gate: perplexity (3 corpora) + code check of the mixed Q2_K-CPU-layers file vs UD-IQ2_XS numbers on record"""
    for name, (q, n) in {'mix': ('q2kcpu', 24), 'orig': ('iq2xs', 24)}.items():
        ppl3('ALLQ2KQ', f'ALLQ2KQ_{name}', 'q4r', n, q=q, chunks=8, env=dict(EDGE), extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
        codecheck(f'ALLQ2KC_{name}', 'q4r', n, q=q, kv='q4_0', extra=['-ctv', 'q4_0'], env=dict(EDGE))
def stage_ALLQ2K():
    """#2 speed: mixed file vs original, Dec-08 best config, off/on order mirrored, 2 rounds alternating"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name, q in ((('mix', 'q2kcpu'), ('orig', 'iq2xs')) if rep == 1 else (('orig', 'iq2xs'), ('mix', 'q2kcpu'))):
                restore_gpu(); cool(); perflevel('high')
                q9('ALLQ2K', f'ALLQ2K_{name}_r{rep}_' + time.strftime('%H%M'), q=q, reqs=R, prep=tele(f'ALLQ2K_{name}'))
    finally:
        restore_gpu()
def stage_ALLCOMBO():
    """#6: MTP + external DFlash2 contexts preserved (PR27897 on q4x): mtp2 alone, df5p6 alone, combo n3, combo n5; chat prompts"""
    CFGS = {'mtp2': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'],
            'df5p6': DF5,
            'combo3': ['--spec-type', 'draft-mtp,draft-dflash2', '-md', HOME + '/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf', '-ngld', '99', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.6'],
            'combo5': ['--spec-type', 'draft-mtp,draft-dflash2', '-md', HOME + '/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf', '-ngld', '99', '--spec-draft-n-max', '5', '--spec-draft-p-min', '0.6']}
    try:
        for name in ('mtp2', 'df5p6', 'combo3', 'combo5', 'combo3'):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLCOMBO_{name}_' + time.strftime('%H%M')
            q9('ALLCOMBO', tag, eng='q4x', ncmoe=26, ub=1024, extra=['-ctv', 'q4_0', '--jinja'] + CFGS[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_ALLUB64():
    """#5 decisive: ub2048 vs ub1024 at a 64k prompt, ctx 131072, n24 - does the depth device-lost reproduce at half depth?"""
    try:
        for ub in (2048, 1024):
            restore_gpu(); cool(); perflevel('high')
            q9('ALLUB64', f'ALLUB64_ub{ub}_' + time.strftime('%H%M'), ncmoe=24, ub=ub, ctx=131072,
               reqs=[('64k', P('p64k'), 32, 1)], prep=tele(f'ALLUB64_ub{ub}'))
    finally:
        restore_gpu()
def stage_ALLFIT2():
    """#4 variant: n23 at ctx 131072 with ub1024 (smaller compute buffer than the ub2048 screen that spilled)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLFIT2', 'ALLFIT2_n23ub1024_' + time.strftime('%H%M'), ncmoe=23, ub=1024, ctx=131072,
           reqs=[('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 1)], prep=tele('ALLFIT2_n23ub1024'))
    finally:
        restore_gpu()
def stage_ALLUB64B():
    """#5 decisive follow-up: 64k prompt ctx131072 with (a) graph replay OFF ub2048, (b) replay ON ub256 - ring-timeout culprit isolation"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLUB64B', 'ALLUB64B_noreplay_ub2048_' + time.strftime('%H%M'), ncmoe=24, ub=2048, ctx=131072,
           env={'GGML_VK_GRAPH_REPLAY': None}, reqs=[('64k', P('p64k'), 32, 1)], prep=tele('ALLUB64B_noreplay'))
        restore_gpu(); cool(); perflevel('high')
        q9('ALLUB64B', 'ALLUB64B_replay_ub256_' + time.strftime('%H%M'), ncmoe=24, ub=256, ctx=131072,
           reqs=[('64k', P('p64k'), 32, 1)], prep=tele('ALLUB64B_ub256'))
    finally:
        restore_gpu()
def stage_ALLRPLD2():
    """#3 follow-up: per-path recording time with REC_TIMING/SCHED_TIMING (prints during run, survives SIGKILL): plain vs mtp2 vs df5p6"""
    TIM = {'GGML_SCHED_TIMING': '128', 'GGML_VK_REC_TIMING': '512'}
    try:
        for name, extra, reqs, prep in (
            ('plain', [], RD, 'tele'),
            ('mtp2', ['--jinja', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'], [], 'spec'),
            ('df5p6', ['--jinja'] + DF5, [], 'spec'),
        ):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLRPLD2_{name}_' + time.strftime('%H%M')
            q9('ALLRPLD2', tag, ncmoe=26, ub=1024, extra=['-ctv', 'q4_0'] + extra, env=TIM,
               reqs=reqs, prep=(spec_prep(tag) if prep == 'spec' else tele(tag)))
    finally:
        restore_gpu()
def stage_ALLHCG9():
    """#1 follow-up: HC_POST gate-first fusion (q4r env) on the Dec-08 best config (replay+async on), off/on/on/off"""
    R = RD + [('2k', P('p2k'), 64, 1)]
    try:
        for i, name in enumerate(('off', 'on', 'on', 'off')):
            restore_gpu(); cool(); perflevel('high')
            e = {'GGML_VK_HC_POST_GATE_FIRST': '1'} if name == 'on' else {'GGML_VK_HC_POST_GATE_FIRST': None}
            q9('ALLHCG9', f'ALLHCG9_{name}_{i}_' + time.strftime('%H%M'), env=e, reqs=R, prep=tele(f'ALLHCG9_{name}'))
    finally:
        restore_gpu()
def stage_ALLCACHE2():
    """#9 persistence: warm the slot cache, save it via the slots API, restart the server (new session), load it back, re-request"""
    SLOTDIR = '/tmp/opencode/slots'; os.makedirs(SLOTDIR, exist_ok=True)
    prompt = open(P('p8k')).read()
    def req(port, lab):
        b = json.dumps({'prompt': prompt, 'n_predict': 16, 'temperature': 0, 'cache_prompt': True}).encode()
        t0 = time.time()
        d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', b, {'Content-Type': 'application/json'}), timeout=900))
        t = d['timings']
        print(f'CACHE2 {lab} prompt_ms={t["prompt_ms"]:.0f} prompt_n={t["prompt_n"]} tg={t["predicted_per_second"]:.1f} wall={time.time()-t0:.1f}', flush=True)
    def slot_api(port, action):
        try:
            body = json.dumps({'filename': 'cache.bin'}).encode()
            r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/slots/0?action={action}', body, {'Content-Type': 'application/json'}), timeout=300)
            print(f'CACHE2 slot {action} ->', r.read()[:200], flush=True)
        except Exception as ex:
            print(f'CACHE2 slot {action} ERR', ex, flush=True)
    def prep_save(port):
        req(port, 'save-session cold'); slot_api(port, 'save')
    def prep_load(port):
        slot_api(port, 'restore'); req(port, 'load-session warm')
    EX = ['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1', '--cache-reuse', '256', '--slot-save-path', SLOTDIR]
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCACHE2', 'ALLCACHE2_save_' + time.strftime('%H%M'), extra=EX, reqs=[], prep=prep_save)
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCACHE2', 'ALLCACHE2_load_' + time.strftime('%H%M'), extra=EX, reqs=[], prep=prep_load)
    finally:
        restore_gpu()
NEWMTP = HOME + '/models/qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf'
def stage_ALLNEWMTP():
    """Dec-07 updated MTP head as external draft (-md mtp-Q8_0) vs built-in head, q4r then q4x arms via argv[2]=eng"""
    eng = sys.argv[2] if len(sys.argv) > 2 else 'q4r'
    CFGS = {'builtin2': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'],
            'builtin3': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3'],
            'new2': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '-md', NEWMTP, '-ngld', '99'],
            'new3': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '-md', NEWMTP, '-ngld', '99']}
    try:
        for name in ('builtin2', 'new2', 'new3', 'builtin3'):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLNEWMTP_{eng}_{name}_' + time.strftime('%H%M')
            q9('ALLNEWMTP', tag, eng=eng, ncmoe=26, ub=1024, extra=['-ctv', 'q4_0', '--jinja'] + CFGS[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_ALLGRAFT():
    """post-graft built-in MTP (updated head in the UD-IQ2_XS shard): builtin n-max 2 and 3, q4r, chat prompts"""
    try:
        for name, n in (('b2', 2), ('b3', 3), ('b2r2', 2)):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLGRAFT_{name}_' + time.strftime('%H%M')
            q9('ALLGRAFT', tag, eng='q4r', ncmoe=26, ub=1024,
               extra=['-ctv', 'q4_0', '--jinja', '--spec-type', 'draft-mtp', '--spec-draft-n-max', str(n)], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_ALLDEPTH():
    """#1/#5 follow-up: (a) 64k prompt ub2048 with LLAMA_KV_EDGE OFF (isolate EDGE vs kernel ring timeout),
    (b) 128k-class prompt (p124k) ub256 ctx131072 completion (the depth recipe at full depth)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLDEPTH', 'ALLDEPTH_noedge_ub2048_64k_' + time.strftime('%H%M'), ncmoe=24, ub=2048, ctx=131072,
           env={'LLAMA_KV_EDGE': None}, reqs=[('64k', P('p64k'), 32, 1)], prep=tele('ALLDEPTH_noedge'))
        restore_gpu(); cool(); perflevel('high')
        q9('ALLDEPTH', 'ALLDEPTH_ub256_124k_' + time.strftime('%H%M'), ncmoe=24, ub=256, ctx=131072,
           reqs=[('124k', P('p124k'), 32, 1)], prep=tele('ALLDEPTH_ub256_124k'))
    finally:
        restore_gpu()
Q4['q2kv2'] = M + 'qwen4q2k2/Qwen4-35B-A3B-MIX2-Q2KCPU.gguf'   # imatrix-weighted requant, blk0-23 exps -> Q2_K (2026-12-08)
def stage_ALLQ2KV2Q():
    """#2 v2 quality gate: perplexity (3 corpora) + code check, imatrix mixed file vs original (UD shard2 PLE)"""
    for name, (q, n) in {'mix2': ('q2kv2', 24), 'orig': ('iq2xs', 24)}.items():
        ppl3('ALLQ2KV2Q', f'ALLQ2KV2Q_{name}', 'q4r', n, q=q, chunks=8, env=dict(EDGE), extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
        codecheck(f'ALLQ2KV2C_{name}', 'q4r', n, q=q, kv='q4_0', extra=['-ctv', 'q4_0'], env=dict(EDGE))
def stage_ALLQ2KV2():
    """#2 v2 speed (only if the gate passes): imatrix mixed vs original, Dec-08 best config, mirrored 2 rounds"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name, q in ((('mix2', 'q2kv2'), ('orig', 'iq2xs')) if rep == 1 else (('orig', 'iq2xs'), ('mix2', 'q2kv2'))):
                restore_gpu(); cool(); perflevel('high')
                q9('ALLQ2KV2', f'ALLQ2KV2_{name}_r{rep}_' + time.strftime('%H%M'), q=q, reqs=R, prep=tele(f'ALLQ2KV2_{name}'))
    finally:
        restore_gpu()
Q4['q2kv3'] = M + 'qwen4q2k3/Qwen4-35B-A3B-MIX3-Q2KCPU-00001-of-00002.gguf'   # splice + imatrix-weighted Q2_K, blk0-23 exps only
def stage_ALLQ2KV3Q():
    """#2 v3 gate: imatrix-weighted splice file quality (orig comparators: ALLPLE today 5.6763/3.2843/1.5436, code 6/6)"""
    ppl3('ALLQ2KV3Q', 'ALLQ2KV3Q_mix3', 'q4r', 24, q='q2kv3', chunks=8, env=dict(EDGE), extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
    codecheck('ALLQ2KV3C_mix3', 'q4r', 24, q='q2kv3', kv='q4_0', extra=['-ctv', 'q4_0'], env=dict(EDGE))
def stage_ALLQ2KV3():
    """#2 v3 speed (only if gate passes): splice+imatrix mixed vs original, mirrored 2 rounds"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name, q in ((('mix3', 'q2kv3'), ('orig', 'iq2xs')) if rep == 1 else (('orig', 'iq2xs'), ('mix3', 'q2kv3'))):
                restore_gpu(); cool(); perflevel('high')
                q9('ALLQ2KV3', f'ALLQ2KV3_{name}_r{rep}_' + time.strftime('%H%M'), q=q, reqs=R, prep=tele(f'ALLQ2KV3_{name}'))
    finally:
        restore_gpu()
BIN['q4base'] = HOME + '/llama.cpp-q4base/build/bin/'; ENV['q4base'] = VK   # rebased onto current master: PR33412 + suffix + our tuning/replay/KV_EDGE + PR27897 + combo fix
def stage_ALLBASE2():
    """rebased-tree sanity: plain decode/prefill on the Dec-08 best config (expect ~ALLBASE numbers)"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLBASE2', 'ALLBASE2_q4base_' + time.strftime('%H%M'), eng='q4base', reqs=R, prep=tele('ALLBASE2_q4base'))
    finally:
        restore_gpu()
def stage_ALLCOMBO2():
    """combo fix validation on q4base: mtp2 / df5p6 / combo3 / combo5 chat A/B (combo arms previously HTTP 500)"""
    CFGS = {'mtp2': ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'],
            'df5p6': DF5,
            'combo3': ['--spec-type', 'draft-mtp,draft-dflash2', '-md', HOME + '/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf', '-ngld', '99', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.6'],
            'combo5': ['--spec-type', 'draft-mtp,draft-dflash2', '-md', HOME + '/models/qwen4/Qwen4-35B-A3B-DFlash2-Q8_0.gguf', '-ngld', '99', '--spec-draft-n-max', '5', '--spec-draft-p-min', '0.6']}
    try:
        for name in ('mtp2', 'df5p6', 'combo3', 'combo5'):
            restore_gpu(); cool(); perflevel('high')
            tag = f'ALLCOMBO2_{name}_' + time.strftime('%H%M')
            q9('ALLCOMBO2', tag, eng='q4base', ncmoe=26, ub=1024, extra=['-ctv', 'q4_0', '--jinja'] + CFGS[name], reqs=[], prep=spec_prep(tag))
    finally:
        restore_gpu()
def stage_ALLBASE2B():
    """q4base prefill regression isolation: same session config as ALLBASE2 but graph replay OFF (and stats off)"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLBASE2B', 'ALLBASE2B_q4base_noreplay_' + time.strftime('%H%M'), eng='q4base',
           env={'GGML_VK_GRAPH_REPLAY': None, 'GGML_VK_GRAPH_REPLAY_STATS': None}, reqs=R, prep=tele('ALLBASE2B'))
    finally:
        restore_gpu()
def stage_ALLDEPTH2():
    """128k-class prompt (p124k) ub2048 EDGE-off completion test on q4r (recipe extrapolation check)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLDEPTH2', 'ALLDEPTH2_noedge_ub2048_124k_' + time.strftime('%H%M'), ncmoe=24, ub=2048, ctx=131072,
           env={'LLAMA_KV_EDGE': None}, reqs=[('124k', P('p124k'), 32, 1)], prep=tele('ALLDEPTH2'))
    finally:
        restore_gpu()
def stage_ALLQ8KV():
    """q8_0 KV (no EDGE) at ctx131072: fit screen n27 ub1024 on 8k, then 32k prefill if it runs"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLQ8KV', 'ALLQ8KV_q8_n27_' + time.strftime('%H%M'), ncmoe=27, ub=1024, ctx=131072, kv='q8_0',
           env={'LLAMA_KV_EDGE': None}, extra=['-ctv', 'q8_0', '-C', 'FF', '--cpu-strict', '1'],
           reqs=[('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)], prep=tele('ALLQ8KV'))
    finally:
        restore_gpu()
Q4['tq2cpu'] = M + 'qwen4tq2/Qwen4-35B-A3B-MIX4-TQ2CPU-00001-of-00002.gguf'   # splice + imatrix-weighted TQ2_0, blk0-23 exps only (outside-box candidate)
def stage_ALLTQ2Q():
    """v4 (TQ2_0 CPU experts) quality gate: PPL+code vs original, same session (gate ~+1.5% PPL, code 6/6)"""
    for name, q in (('mix4', 'tq2cpu'), ('orig', 'iq2xs')):
        ppl3(f'ALLTQ2Q_{name}', f'ALLTQ2Q_{name}', 'q4r', 24, q=q, chunks=8, env=dict(EDGE), extra=['-c', '2048', '-b', '2048', '-ctk', 'q4_0', '-ctv', 'q4_0'])
        codecheck(f'ALLTQ2QC_{name}', 'q4r', 24, q=q, kv='q4_0', extra=['-ctv', 'q4_0'], env=dict(EDGE))
def stage_ALLTQ2():
    """v4 speed (only if gate passes): TQ2_0 splice vs adopted v3 (Q2_K), mirrored 2 rounds"""
    R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name, q in ((('mix4', 'tq2cpu'), ('mix3', 'q2kv3')) if rep == 1 else (('mix3', 'q2kv3'), ('mix4', 'tq2cpu'))):
                restore_gpu(); cool(); perflevel('high')
                q9('ALLTQ2', f'ALLTQ2_{name}_r{rep}_' + time.strftime('%H%M'), q=q, reqs=R, prep=tele(f'ALLTQ2_{name}'))
    finally:
        restore_gpu()
def stage_ALLBASE2C():
    """q4base replay on/off prefill isolation, mirrored, 2k/8k prompts only (no decode warmup), cooled each arm"""
    R = [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for rep in (1, 2):
            for name, env in ((('on', {}), ('off', {'GGML_VK_GRAPH_REPLAY': None, 'GGML_VK_GRAPH_REPLAY_STATS': None})) if rep == 1 else
                              (('off', {'GGML_VK_GRAPH_REPLAY': None, 'GGML_VK_GRAPH_REPLAY_STATS': None}), ('on', {}))):
                restore_gpu(); cool(); perflevel('high')
                q9('ALLBASE2C', f'ALLBASE2C_{name}_r{rep}_' + time.strftime('%H%M'), eng='q4base', env=env, reqs=R, prep=tele(f'ALLBASE2C_{name}'))
    finally:
        restore_gpu()
UP_R = RD + [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1), ('32k', P('p32k'), 64, 1)]
def stage_ALLUP0():
    """rebased q4base (upstream 3a4d30417, hc port dropped) plain sanity + 32k prefill anchor"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLUP0', 'ALLUP0_q4base_rb_' + time.strftime('%H%M'), eng='q4base', reqs=UP_R, prep=tele('ALLUP0'))
    finally:
        restore_gpu()
def stage_ALLUPFA():
    """rebased q4base + PR34153 (scalar FA discrete RDNA) + PR28507 (FA shmem staging RDNA): same reqs as ALLUP0"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLUPFA', 'ALLUPFA_q4base_fa_' + time.strftime('%H%M'), eng='q4base', reqs=UP_R, prep=tele('ALLUPFA'))
    finally:
        restore_gpu()
def stage_ALLUPLOAD():
    """rebased q4base + FA PRs + PR34104 (LOAD_VEC_A=8 IQ3 packed16): same reqs as ALLUP0"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLUPLOAD', 'ALLUPLOAD_q4base_ld_' + time.strftime('%H%M'), eng='q4base', reqs=UP_R, prep=tele('ALLUPLOAD'))
    finally:
        restore_gpu()
def stage_ALLMOE2():
    """moe-cache retest on rebased tree (new in-graph impl #33963): cache off/on interleaved, 2k/8k"""
    R = [('2k', P('p2k'), 64, 1), ('8k', P('p8k'), 64, 1)]
    try:
        for name, extra in (('off1', []), ('c512a', ['--moe-cache-mib', '512']), ('c512b', ['--moe-cache-mib', '512']), ('off2', [])):
            restore_gpu(); cool(); perflevel('high')
            q9('ALLMOE2', f'ALLMOE2_{name}_' + time.strftime('%H%M'), eng='q4base',
               extra=['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1'] + extra, reqs=R, prep=tele(f'ALLMOE2_{name}'))
    finally:
        restore_gpu()
def stage_ALLCM0():
    """AMDVLK ICD (LLPC) + KHR coopmat on 5600M (RDNA1): same reqs as ALLUP0. Single-ICD enumeration -> device 0."""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCM0', 'ALLCM0_amdvlk_cm_' + time.strftime('%H%M'), eng='q4base',
           env={'VK_ICD_FILENAMES': HOME + '/amdvlk-probe/amd_icd64.json', 'GGML_VK_VISIBLE_DEVICES': '0',
                'DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1': '1'},
           reqs=UP_R, prep=tele('ALLCM0'))
    finally:
        restore_gpu()
def stage_ALLCM1():
    """AMDVLK with coopmat DISABLED (scalar path): isolates LLPC-generally-slow vs coopmat-kernels-slow"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCM1', 'ALLCM1_amdvlk_nocoop_' + time.strftime('%H%M'), eng='q4base',
           env={'VK_ICD_FILENAMES': HOME + '/amdvlk-probe/amd_icd64.json', 'GGML_VK_VISIBLE_DEVICES': '0',
                'DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1': '1', 'GGML_VK_DISABLE_COOPMAT': '1'},
           reqs=UP_R, prep=tele('ALLCM1'))
    finally:
        restore_gpu()
CMV = {'VK_ICD_FILENAMES': HOME + '/amdvlk-probe/amd_icd64.json', 'GGML_VK_VISIBLE_DEVICES': '0',
       'DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1': '1'}
def stage_ALLCM2P():
    """per-op profile under AMDVLK coopmat ON (2k prompt + 48 decode, perf logger)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        vkprof('ALLCM2P', 'ALLCM2P_amdvlk_cm_' + time.strftime('%H%M'), eng='q4base', env=dict(CMV))
    finally:
        restore_gpu()
def stage_ALLCM3P():
    """per-op profile under AMDVLK coopmat OFF"""
    try:
        restore_gpu(); cool(); perflevel('high')
        vkprof('ALLCM3P', 'ALLCM3P_amdvlk_scalar_' + time.strftime('%H%M'), eng='q4base',
               env=dict(CMV, GGML_VK_DISABLE_COOPMAT='1'))
    finally:
        restore_gpu()
def stage_ALLCM4P():
    """per-op profile under RADV (reference for the AMDVLK coopmat campaign)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        vkprof('ALLCM4P', 'ALLCM4P_radv_' + time.strftime('%H%M'), eng='q4base')
    finally:
        restore_gpu()
def stage_ALLCM5():
    """AMDVLK split path: scalar MUL_MAT/MUL_MAT_ID + coopmat FLASH_ATTN (GGML_VK_DISABLE_COOPMAT_MM=1)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCM5', 'ALLCM5_amdvlk_split_' + time.strftime('%H%M'), eng='q4base',
           env=dict(CMV, GGML_VK_DISABLE_COOPMAT_MM='1'),
           reqs=UP_R, prep=tele('ALLCM5'))
    finally:
        restore_gpu()
def stage_ALLCM6():
    """AMDVLK split path + EDGE off (depth-stability test vs ALLCM5's 32k device-lost)"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCM6', 'ALLCM6_amdvlk_split_noedge_' + time.strftime('%H%M'), eng='q4base',
           env=dict(CMV, GGML_VK_DISABLE_COOPMAT_MM='1', LLAMA_KV_EDGE=None),
           reqs=UP_R, prep=tele('ALLCM6'))
    finally:
        restore_gpu()
def stage_ALLCM7():
    """AMDVLK split path + EDGE off + ub1024"""
    try:
        restore_gpu(); cool(); perflevel('high')
        q9('ALLCM7', 'ALLCM7_amdvlk_split_noedge_ub1024_' + time.strftime('%H%M'), eng='q4base', ub=1024,
           env=dict(CMV, GGML_VK_DISABLE_COOPMAT_MM='1', LLAMA_KV_EDGE=None),
           reqs=UP_R, prep=tele('ALLCM7'))
    finally:
        restore_gpu()
def stage_ALLCPUT():
    """CPU thread-count A/B end-to-end: -t 8 (mask FF, 1 thread/physical core) vs -t 16 (mask FFFF), mirrored"""
    R = RD + [('8k', P('p8k'), 64, 1)]
    try:
        for name, t, extra in (
            ('t8a', 8, ['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1']),
            ('t16a', 16, ['-ctv', 'q4_0', '-C', 'FFFF', '--cpu-strict', '1']),
            ('t16b', 16, ['-ctv', 'q4_0', '-C', 'FFFF', '--cpu-strict', '1']),
            ('t8b', 8, ['-ctv', 'q4_0', '-C', 'FF', '--cpu-strict', '1']),
        ):
            restore_gpu(); cool(); perflevel('high')
            q9('ALLCPUT', f'ALLCPUT_{name}_' + time.strftime('%H%M'), eng='q4base', t=t, extra=extra,
               reqs=R, prep=tele(f'ALLCPUT_{name}'))
    finally:
        restore_gpu()
if __name__ == '__main__':
    globals()['stage_' + sys.argv[1]]()
