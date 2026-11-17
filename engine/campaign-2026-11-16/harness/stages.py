#!/usr/bin/env python3
"""2026-11-16 campaign stages. python3 stages.py <stage> [args]"""
import sys, os, json, subprocess, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camp import *
C = CAMP; M = HOME + '/models/'
QW = {'iq3': M + 'Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf', 'iq2m': M + 'Qwen3.6-35B-A3B-UD-IQ2_M.gguf'}
FL = {'iq3': M + 'flint/flint-UD-IQ3_XXS.gguf', 'iq2xxs': M + 'flint/flint-UD-IQ2_XXS.gguf', 'bw_iq2xxs': M + 'flint/bartowski/RecursiveSI_flint-IQ2_XXS.gguf'}
BIN = {'fork': HOME + '/llama.cpp/build-vulkan/bin/', 'camp3': HOME + '/llama.cpp-camp3/build/bin/', 'up': HOME + '/llama.cpp-up1116/build/bin/', 'upnl': HOME + '/llama.cpp-up1116/build/bin/'}
# upnl = upstream with a CPU backend built -DGGML_LLAMAFILE=OFF, swapped in through LD_LIBRARY_PATH (binary uses RUNPATH)
ENGENV = {'upnl': {'LD_LIBRARY_PATH': HOME + '/llama.cpp-up1116/build-nolf/bin'}}
def venv(eng): e = dict(VK); e.update(ENGENV.get(eng, {})); return e
VK = {'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM': '1', 'GGML_VK_VISIBLE_DEVICES': '1'}
P = lambda n: f'{C}/{n}.txt'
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
def profile(index):
    """amdgpu power profile mode through LACT (no root); needs perf level manual"""
    lact('set_performance_level', {'id': GPU_ID, 'performance_level': 'manual'}); confirm()
    r = lact('set_power_profile_mode', {'id': GPU_ID, 'index': index, 'custom_heuristics': []}); confirm()
    act = [l for l in open(DEV + '/pp_power_profile_mode').read().splitlines() if '*' in l]
    print('profile', index, r[:80], act, flush=True)
def args(eng, model, ctx=131072, ub=1024, t=8, ncmoe=26, cache=640, kv='q4_0', extra=()):
    a = [BIN[eng] + 'llama-server', '-m', model, '-ngl', '99', '-fa', '1', '-ctk', kv, '-ctv', kv, '-c', str(ctx), '-b', str(ub), '-ub', str(ub), '-t', str(t), '--host', '127.0.0.1', '--port', '@PORT@', '--n-cpu-moe', str(ncmoe), '--load-mode', 'none']
    if cache: a += ['--moe-cache-mib', str(cache)]
    return a + list(extra)
R28 = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 3)]
R2 = [('2k', P('p2k'), 64, 3)]
def qwen(stage, tag, eng='fork', reqs=R28, env=None, note='', gov=True, **kw):
    e = dict(VK); e.update(env or {})
    kw.setdefault('ncmoe', 22)
    return session(stage, tag, eng, args(eng, QW['iq2m'], **kw), e, QW['iq2m'], kw.get('ctx', 131072), reqs, note=note or tag, gov=gov)
def flint(stage, tag, eng='fork', reqs=R28, env=None, note='', q='iq2xxs', gov=True, **kw):
    e = dict(VK); e.update(env or {})
    kw.setdefault('ncmoe', 26); kw.setdefault('cache', 0)
    return session(stage, tag, eng, args(eng, FL[q], **kw), e, FL[q], kw.get('ctx', 131072), reqs, note=note or tag, gov=gov)

def stage_T():
    """thermal levers at the stuck 50 W cap: governor alone vs amdgpu power profiles"""
    R = [('8k', P('p8k'), 64, 3)]
    try:
        qwen('T-thermal', 'T_gov_only', reqs=R)
        for idx, nm in ((2, 'powersave'), (5, 'compute'), (3, 'video')):
            profile(idx); qwen('T-thermal', f'T_profile_{nm}', reqs=R)
        restore_gpu(); memstates([0, 1, 2]); qwen('T-thermal', 'T_mclk_max680', reqs=R)
    finally:
        restore_gpu()

# ---- code check (raw completion + chat) and perplexity
CASES = [("def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n", "assert [is_prime(x) for x in (0,1,2,3,4,17,18,97)] == [False,False,True,True,False,True,False,True]"),
         ("def fib(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number with fib(0)=0, fib(1)=1.\"\"\"\n", "assert [fib(i) for i in range(10)] == [0,1,1,2,3,5,8,13,21,34]"),
         ("def reverse_words(s: str) -> str:\n    \"\"\"Reverse the order of the words in s, separated by single spaces.\"\"\"\n", "assert reverse_words('a bc def') == 'def bc a' and reverse_words('x') == 'x'"),
         ("def gcd(a: int, b: int) -> int:\n    \"\"\"Return the greatest common divisor of a and b using Euclid's algorithm.\"\"\"\n", "assert gcd(12, 18) == 6 and gcd(7, 13) == 1 and gcd(0, 5) == 5"),
         ("def is_palindrome(s: str) -> bool:\n    \"\"\"Return True if s reads the same forwards and backwards, ignoring case.\"\"\"\n", "assert is_palindrome('Level') and not is_palindrome('abc') and is_palindrome('')"),
         ("def flatten(xs: list) -> list:\n    \"\"\"Flatten a list of lists by one level.\"\"\"\n", "assert flatten([[1, 2], [3], []]) == [1, 2, 3]")]
def codecheck(tag, eng, model, ncmoe, env=VK, extra=(), cache=None, kv='q4_0'):
    n = len(CASES)
    for i, (pr, test) in enumerate(CASES): open(f'{C}/code_{i}.txt', 'w').write(pr)
    a = args(eng, model, ctx=4096, ub=512, ncmoe=ncmoe, cache=cache, extra=extra, kv=kv)
    rows = session('code', tag, eng, a, env, model, 4096, [(f'code{i}', f'{C}/code_{i}.txt', 160, 1) for i in range(n)], body_extra={'ignore_eos': False})
    ok = 0
    for i, r in enumerate(rows):
        txt = r.get('text', '') if r.get('ok') else ''
        open(f'{C}/logs/{tag}_gen{i}.txt', 'w').write(txt)
        body = txt.split('\n\n\n')[0].split('\ndef ')[0].split('\nif __name__')[0].split('\nprint(')[0].split('\n```')[0].split('\n#')[0]
        src = CASES[i][0] + body + '\n' + CASES[i][1] + '\n'
        try: ok += subprocess.run(['python3', '-I', '-c', src], capture_output=True, timeout=10).returncode == 0
        except Exception: pass
    append([dict(ts=time.strftime('%F %T'), stage='code', tag=tag + '_result', engine=eng, model=os.path.basename(model), label='code_pass', tg=f'{ok}/{n}', ok=1)])
    print(tag, 'code pass', f'{ok}/{n}', flush=True)
def ppl3(stage, tag, eng, model, ncmoe, cache=None, env=VK, extra=(), chunks=16, corpora=('prose', 'docs', 'code')):
    for c in corpora:
        ppl(stage, f'{tag}_{c}', BIN[eng] + 'llama-perplexity', model, f'{C}/ppl_{c}.txt', env, ncmoe, chunks=chunks, cache=cache, extra=extra)

def stage_F():
    """Flint quality: fork (Oct-21 arch code) vs upstream head (has the SWA rope fix, #31683)"""
    for eng in sys.argv[2:] or ('fork', 'up'):
        for q in ('iq2xxs', 'iq3'):
            codecheck(f'F_flint_{q}_{eng}', eng, FL[q], 30)
            ppl3('F-ppl', f'F_flint_{q}_{eng}', eng, FL[q], 30)
def stage_E():
    """engines, matched flags: fork vs camp3 (fork + small PRs) vs upstream head"""
    for eng in sys.argv[2:] or ('fork', 'camp3', 'up'):
        qwen('E-engine', f'E_qwen_{eng}', eng)
        flint('E-engine', f'E_flint_{eng}', eng)
PROBES = ["def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n    if n < ",
          "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n    if n <",
          "The year was 19", "x = [1, 2, 3]\ny = x[0] + ",
          "The capital of France is"]
def probe(tag):
    """top-8 next-token probabilities after short prompts, saved as JSON (temperature 0, raw completion)"""
    def run(port):
        out = []
        for p in PROBES:
            body = json.dumps({'prompt': p, 'n_predict': 6, 'n_probs': 8, 'temperature': 0, 'cache_prompt': False}).encode()
            d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body, {'Content-Type': 'application/json'}), timeout=600))
            out.append({'prompt': p, 'content': d.get('content'), 'probs': d.get('completion_probabilities')})
        chat = json.dumps({'messages': [{'role': 'user', 'content': 'Write a Python function is_prime(n) that returns True if n is prime. Code only.'}], 'max_tokens': 200, 'temperature': 0}).encode()
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', chat, {'Content-Type': 'application/json'}), timeout=900))
            out.append({'chat': d['choices'][0]['message']})
        except Exception as ex: out.append({'chat_error': str(ex)[:200]})
        json.dump(out, open(f'{C}/logs/{tag}_probe.json', 'w'), indent=1)
    return run
def stage_F():
    """Flint quality: fork (Oct-21 arch code) vs upstream head; code check, perplexity, next-token probe"""
    for eng in sys.argv[2:] or ('upnl', 'up', 'fork'):
        for q in ('iq2xxs', 'iq3'):
            m = FL[q]
            session('F-probe', f'F_flint_{q}_{eng}_probe', eng, args(eng, m, ctx=4096, ub=512, ncmoe=30, cache=None), venv(eng), m, 4096, [], prep=probe(f'F_flint_{q}_{eng}'))
            codecheck(f'F_flint_{q}_{eng}', eng, m, 30, env=venv(eng))
            ppl3('F-ppl', f'F_flint_{q}_{eng}', eng, m, 30, env=venv(eng))
    for eng in ('fork',):
        m = QW['iq2m']
        session('F-probe', f'F_qwen_iq2m_{eng}_probe', eng, args(eng, m, ctx=4096, ub=512, ncmoe=26, cache=None), VK, m, 4096, [], prep=probe(f'F_qwen_iq2m_{eng}'))
def stage_X():
    """upstream head: moe-cache cpu share (#30966, merged 11-07)"""
    for sh in ('0.5', '0.95'):
        qwen('X-cpushare', f'X_qwen_up_share{sh}', 'up', extra=['--moe-cache-cpu-share', sh], reqs=[('2k', P('p2k'), 128, 3)])
    for sh in ('0.5', '0.95'):
        flint('X-cpushare', f'X_flint_up_share{sh}', 'up', cache=640, extra=['--moe-cache-cpu-share', sh], reqs=[('2k', P('p2k'), 128, 3)])
    flint('X-cpushare', 'X_flint_up_cache640', 'up', cache=640, reqs=[('2k', P('p2k'), 128, 3)])
def stage_U():
    """bigger micro-batch: fewer expert uploads per prompt token"""
    for ub in (2048,):
        qwen('U-ubatch', f'U_qwen_ub{ub}', ub=ub, reqs=R28)
        flint('U-ubatch', f'U_flint_ub{ub}', ub=ub, reqs=R28)
    qwen('U-ubatch', 'U_qwen_ub512', ub=512, reqs=R28)
def stage_K():
    """trade context for GPU expert layers: 32k context lets more expert layers stay on the GPU"""
    for nc in (20, 18, 16):
        qwen('K-ctx32k', f'K_qwen_c32k_n{nc}', ctx=32768, ncmoe=nc, reqs=R28)
    for nc in (24, 22, 20):
        flint('K-ctx32k', f'K_flint_c32k_n{nc}', ctx=32768, ncmoe=nc, reqs=R28)
def stage_F2():
    """is the Flint corruption the q4_0 KV cache? probe + code check with f16 and q8_0 KV"""
    m = FL['iq2xxs']
    for kv in ('f16', 'q8_0'):
        session('F2-kv', f'F2_flint_iq2xxs_up_kv{kv}_probe', 'up', args('up', m, ctx=4096, ub=512, ncmoe=30, cache=None, kv=kv), VK, m, 4096, [], prep=probe(f'F2_flint_iq2xxs_up_kv{kv}'))
        codecheck(f'F2_flint_iq2xxs_up_kv{kv}', 'up', m, 30, kv=kv)
    m = FL['iq3']
    session('F2-kv', 'F2_flint_iq3_up_kvf16_probe', 'up', args('up', m, ctx=4096, ub=512, ncmoe=30, cache=None, kv='f16'), VK, m, 4096, [], prep=probe('F2_flint_iq3_up_kvf16'))
    codecheck('F2_flint_iq3_up_kvf16', 'up', m, 30, kv='f16')
def stage_BW():
    """same-size Flint quant from a different quantizer (bartowski IQ2_XXS): quality, then speed"""
    m = FL['bw_iq2xxs']
    session('BW-quant', 'BW_flint_bw_iq2xxs_up_probe', 'up', args('up', m, ctx=4096, ub=512, ncmoe=30, cache=None), VK, m, 4096, [], prep=probe('BW_flint_bw_iq2xxs_up'))
    codecheck('BW_flint_bw_iq2xxs_up', 'up', m, 30)
    ppl3('BW-ppl', 'BW_flint_bw_iq2xxs_up', 'up', m, 30)
    ppl3('BW-ppl', 'BW_flint_iq2xxs_up', 'up', FL['iq2xxs'], 30)
    flint('BW-quant', 'BW_flint_bw_iq2xxs_n26', 'up', q='bw_iq2xxs')
def stage_X0():
    """same-session baselines for stage X (n_predict 128), and share 0.25"""
    qwen('X-cpushare', 'X_qwen_up_base', 'up', reqs=[('2k', P('p2k'), 128, 3)])
    qwen('X-cpushare', 'X_qwen_up_share0.25', 'up', extra=['--moe-cache-cpu-share', '0.25'], reqs=[('2k', P('p2k'), 128, 3)])
    qwen('X-cpushare', 'X_qwen_up_base_b', 'up', reqs=[('2k', P('p2k'), 128, 3)])
R2832 = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 3), ('32k', P('p32k'), 64, 1)]
def stage_XF():
    """Flint expert cache: matched 64-token requests, 2k/8k/32k, cache sizes, both engines"""
    flint('XF-flintcache', 'XF_flint_up_cache0', 'up', cache=0, reqs=R2832)
    for c in (640, 448, 256):
        flint('XF-flintcache', f'XF_flint_up_cache{c}', 'up', cache=c, reqs=R2832)
    flint('XF-flintcache', 'XF_flint_fork_cache640', 'fork', cache=640, reqs=R2832)
RD = [('d2k_a', P('d2k_a'), 256, 1), ('d2k_b', P('d2k_b'), 256, 1), ('d2k_c', P('d2k_c'), 256, 1)]
def stage_XD():
    """expert cache, honest decode: three different prompts (prose, prose, code), 256 tokens each, no repeats"""
    for c in (0, 448, 640):
        flint('XD-cachedecode', f'XD_flint_up_cache{c}', 'up', cache=c, reqs=RD)
    for c in (0, 640):
        qwen('XD-cachedecode', f'XD_qwen_up_cache{c}', 'up', cache=c, reqs=RD)
def stage_C():
    """combinations: bigger micro-batch for prefill + expert cache for decode, honest distinct-prompt decode"""
    R = R2832 + RD
    flint('C-combo', 'C_flint_up_ub2048_cache256', 'up', ub=2048, cache=256, reqs=R)
    qwen('C-combo', 'C_qwen_up_ub2048_cache640', 'up', ub=2048, cache=640, reqs=R)
    qwen('C-combo', 'C_qwen_up_ub2048_cache448', 'up', ub=2048, cache=448, reqs=R)
def stage_C2():
    """Flint at -ub 2048: cache 0 vs 256, distinct prompts first on a cool card, then a repeat of the cache-0 arm"""
    for c in (0, 256, 0):
        flint('C2-flintub', f'C2_flint_up_ub2048_cache{c}', 'up', ub=2048, cache=c, reqs=RD)
LAD = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 2), ('16k', P('p16k'), 64, 2), ('32k', P('p32k'), 64, 1), ('64k', P('p64k'), 64, 1)]
L128 = [('128k', P('p124k'), 64, 1)]
def ok128(rows): return any(r.get('label') == '128k' and r.get('ok') == 1 for r in rows)
def stage_L():
    """performance over context for the recommended configs; 128k gets its own fresh session; fall back if it fails"""
    which = sys.argv[2:] or ('qwen', 'flint')
    if 'qwen' in which:
        qwen('L-ladder', 'L_qwen_up_ub2048_c640', 'up', ub=2048, cache=640, reqs=LAD)
        if not ok128(qwen('L-ladder', 'L_qwen_up_ub2048_c640_128k', 'up', ub=2048, cache=640, reqs=L128)):
            if not ok128(qwen('L-ladder', 'L_qwen_up_ub2048_c448_128k', 'up', ub=2048, cache=448, reqs=L128)):
                qwen('L-ladder', 'L_qwen_up_ub1024_c640_128k', 'up', ub=1024, cache=640, reqs=L128)
    if 'flint' in which:
        flint('L-ladder', 'L_flint_up_ub2048_c0', 'up', ub=2048, cache=0, reqs=LAD)
        if not ok128(flint('L-ladder', 'L_flint_up_ub2048_c0_128k', 'up', ub=2048, cache=0, reqs=L128)):
            flint('L-ladder', 'L_flint_up_ub1024_c0_128k', 'up', ub=1024, cache=0, reqs=L128)
def stage_N():
    """one server slot (-np 1) to free VRAM: does ub2048 + cache640 then survive the 124k prompt?"""
    qwen('L-ladder', 'L_qwen_up_ub2048_c640_np1_128k', 'up', ub=2048, cache=640, extra=['-np', '1'], reqs=L128)
def stage_Q128():
    """full-128k config for Qwen: ub1024 + cache640 on upstream"""
    qwen('L-ladder', 'L_qwen_up_ub1024_c640_128k', 'up', ub=1024, cache=640, reqs=L128)
def stage_V100():
    """ub2048 with the context capped at 102400: does a ~98k prompt survive?"""
    R = [('100k', P('p100k'), 64, 1)]
    qwen('L-ladder', 'L_qwen_up_ub2048_c640_ctx100k', 'up', ub=2048, cache=640, ctx=102400, reqs=R)
    flint('L-ladder', 'L_flint_up_ub2048_c0_ctx100k', 'up', ub=2048, cache=0, ctx=102400, reqs=R)
def stage_QQ():
    """quality of the Qwen recommendation: fork vs upstream (ub2048 batches in perplexity), 6-task code check"""
    m = QW['iq2m']
    codecheck('QQ_qwen_iq2m_up', 'up', m, 26, cache=640)
    codecheck('QQ_qwen_iq2m_fork', 'fork', m, 26, cache=640)
    for eng in ('up', 'fork'):
        ppl3('QQ-ppl', f'QQ_qwen_iq2m_{eng}', eng, m, 26, cache=640, chunks=8)
def stage_M():
    """Flint middle ground: -ub 1536 + cache 448 (prefill and decode gains together?)"""
    flint('M-flintmid', 'M_flint_up_ub1536_cache448', 'up', ub=1536, cache=448, reqs=RD + R28)
def stage_Q3():
    """Qwen IQ3_XXS with the 11-16 findings: upstream, n26, cache 640; ub 1024 vs ub 2048; honest decode first"""
    m = QW['iq3']; e = dict(VK)
    R = RD + R28 + [('32k', P('p32k'), 64, 1)]
    for ub in (1024, 2048):
        session('Q3-iq3', f'Q3_qwen_iq3_up_n26_ub{ub}', 'up', args('up', m, ub=ub, ncmoe=26, cache=640), e, m, 131072, R, note=f'iq3 n26 ub{ub}')
def stage_Q3C():
    """same-session IQ2_M control for stage Q3 (same requests, upstream, n22, cache 640, ub 1024)"""
    R = RD + R28 + [('32k', P('p32k'), 64, 1)]
    qwen('Q3-iq3', 'Q3_qwen_iq2m_up_n22_ub1024_control', 'up', ub=1024, cache=640, reqs=R)
if __name__ == '__main__':
    globals()['stage_' + sys.argv[1]]()
