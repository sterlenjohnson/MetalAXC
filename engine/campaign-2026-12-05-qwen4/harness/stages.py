#!/usr/bin/env python3
"""2026-12-05 campaign: Qwen4-35B-A3B on the 5600M. python3 stages.py <stage> [args]"""
import sys, os, json, subprocess, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camp import *
C = CAMP; M = HOME + '/models/'
Q4 = {'iq2xs': M + 'qwen4/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf'}
QW36 = M + 'Qwen3.6-35B-A3B-UD-IQ2_M.gguf'
BIN = {'up': HOME + '/llama.cpp-q4/build/bin/', 'up1116': HOME + '/llama.cpp-up1116/build/bin/',
       'av': HOME + '/avalon-q4/build-gfx1010/bin/', 'upf': HOME + '/llama.cpp-q4f/build/bin/', 'ups': HOME + '/llama.cpp-q4s/build/bin/'}
VK = {'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM': '1', 'GGML_VK_VISIBLE_DEVICES': '1'}
HIP = {'HSA_OVERRIDE_GFX_VERSION': '10.1.0'}
ENV = {'up': VK, 'up1116': VK, 'av': HIP, 'upf': VK, 'ups': VK}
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
    e = dict(ENV[eng]); e.update(env or {})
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
    nc = int(sys.argv[2]); ub = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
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
def strata_run(tag, tokfile, extra=(), max_new=64, ctx=8192, env=None, timeout=1500):
    """Strata one-shot generate under the GPU lock with the thermal watch; returns the log text"""
    argv = [HOME + '/strata-q4/build-q4lite-hip/strata', '--pack', S + 'pack', '--native', S + 'qwen4-iq2xs-trunk40.gguf',
            '--native-dense-gguf', S + 'qwen4-iq2xs-trunk40.gguf', '--ple-gguf', Q4['iq2xs'].replace('00001-of', '00002-of'),
            '--expert-profile', S + 'expert-profile.bin', '--expert-cache', 'auto', '--prefill', '1024', '--max-context', str(ctx),
            '--kv', 'int8', '--vram-reserve-mib', '256', '--max-new', str(max_new), '--spec', '2', '--tokens-file', tokfile] + list(extra)
    e = dict(os.environ); e.update(HIP); e['STRATA_NO_ARENA_THP'] = '1'; e.update(env or {})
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
if __name__ == '__main__':
    globals()['stage_' + sys.argv[1]]()
