#!/usr/bin/env python3
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camp import *
C = CAMP; M = HOME + '/models/'
QW = {'iq3': M + 'Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf', 'iq2m': M + 'Qwen3.6-35B-A3B-UD-IQ2_M.gguf', 'iq3mtp': M + 'Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf'}
FL = {'iq3': M + 'flint/flint-UD-IQ3_XXS.gguf', 'iq2xxs': M + 'flint/flint-UD-IQ2_XXS.gguf'}
FORK = HOME + '/llama.cpp/build-vulkan/bin/llama-server'
UP = C + '/../cmp/upstream-base/build/bin/llama-server'
AVA = HOME + '/Projects/Avalon/build-gfx1010/bin/llama-server'
VK = {'GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM': '1', 'GGML_VK_VISIBLE_DEVICES': '1'}
P = lambda n: f'{C}/{n}.txt'
LADDER = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 3), ('16k', P('p16k'), 64, 2), ('32k', P('p32k'), 64, 2), ('64k', P('p64k'), 64, 1)]
def args(binp, model, ctx=131072, ub=1024, t=8, ncmoe=26, cache=640, kv='q4_0', extra=()):
    a = [binp, '-m', model, '-ngl', '99', '-fa', '1', '-ctk', kv, '-ctv', kv, '-c', str(ctx), '-b', str(ub), '-ub', str(ub), '-t', str(t), '--host', '127.0.0.1', '--port', '@PORT@', '--n-cpu-moe', str(ncmoe), '--load-mode', 'none']
    if cache: a += ['--moe-cache-mib', str(cache)]
    return a + list(extra)
def stage_A():
    session('A-ladder', 'A_qwen_iq3_fork', 'fork', args(FORK, QW['iq3']), VK, QW['iq3'], 131072, LADDER)
    session('A-ladder', 'A_flint_iq3_fork', 'fork', args(FORK, FL['iq3'], ncmoe=30, cache=0), VK, FL['iq3'], 131072, LADDER)

CASES = [("def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n", "assert [is_prime(x) for x in (0,1,2,3,4,17,18,97)] == [False,False,True,True,False,True,False,True]"),
         ("def fib(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number with fib(0)=0, fib(1)=1.\"\"\"\n", "assert [fib(i) for i in range(10)] == [0,1,1,2,3,5,8,13,21,34]"),
         ("def reverse_words(s: str) -> str:\n    \"\"\"Reverse the order of the words in s, separated by single spaces.\"\"\"\n", "assert reverse_words('a bc def') == 'def bc a' and reverse_words('x') == 'x'")]
def codecheck(tag, binp, model, ncmoe, env, extra=(), cache=None):
    import subprocess as sp
    for i, (pr, test) in enumerate(CASES):
        pf = f'{C}/code_{i}.txt'; open(pf, 'w').write(pr)
    a = args(binp, model, ctx=4096, ub=512, ncmoe=ncmoe, cache=cache, extra=extra)
    rows = session('code', tag, 'codecheck', a, env, model, 4096, [(f'code{i}', f'{C}/code_{i}.txt', 160, 1) for i in range(3)])
    ok = 0
    for i, r in enumerate(rows):
        txt = r.get('text', '') if r.get('ok') else ''
        open(f'{C}/logs/{tag}_gen{i}.txt', 'w').write(txt)
        body = txt.split('\n\n\n')[0].split('\ndef ')[0].split('\nif __name__')[0].split('\nprint(')[0]
        src = CASES[i][0] + body + '\n' + CASES[i][1] + '\n'
        try: ok += sp.run(['python3', '-I', '-c', src], capture_output=True, timeout=10).returncode == 0
        except Exception: pass
    append([dict(ts=time.strftime('%F %T'), stage='code', tag=tag + '_result', model=os.path.basename(model), label='code_pass', tg=f'{ok}/3', ok=1)])
    print(tag, 'code pass', f'{ok}/3', flush=True)
def stage_Q():
    for nm, binp, model, nc, cache in [('qwen_iq3', FORK, QW['iq3'], 26, 640), ('qwen_iq2m', FORK, QW['iq2m'], 26, 640), ('flint_iq3', FORK, FL['iq3'], 30, None), ('flint_iq2xxs', FORK, FL['iq2xxs'], 30, None)]:
        for c in ('prose', 'docs', 'code'):
            ppl('Q-ppl', f'Q_{nm}_{c}', binp, model, f'{C}/ppl_{c}.txt', VK, nc, cache=cache)
        codecheck(f'Q_{nm}', binp, model, nc, VK, cache=cache)
PPLB = HOME + '/llama.cpp/build-vulkan/bin/llama-perplexity'
def stage_P():
    for nm, model, nc, cache in [('qwen_iq3', QW['iq3'], 26, 640), ('qwen_iq2m', QW['iq2m'], 26, 640), ('flint_iq3', FL['iq3'], 30, None), ('flint_iq2xxs', FL['iq2xxs'], 30, None)]:
        for c in ('prose', 'docs', 'code'):
            ppl('P-ppl', f'P_{nm}_{c}', PPLB, model, f'{C}/ppl_{c}.txt', VK, nc, cache=cache)
def stage_F():
    for nm, model, nc, cache in [('flint_iq3', FL['iq3'], 30, None), ('flint_iq2xxs', FL['iq2xxs'], 30, None)]:
        codecheck(f'F_{nm}', FORK, model, nc, VK, cache=cache)
def stage_V():
    # is Flint IQ3_XXS's high perplexity a fork-kernel bug? same text, kernels toggled one at a time
    f = FL['iq3']
    for nm, env in [('mmvq_off', {'GGML_VK_DISABLE_MMVQ': '1'}), ('fa_wide_off', {'GGML_VK_DISABLE_FA_WIDE': '1'}), ('p021_off', {'GGML_VK_DISABLE_P021_MR': '1'}), ('allfork_off', {'GGML_VK_DISABLE_MMVQ': '1', 'GGML_VK_DISABLE_FA_WIDE': '1', 'GGML_VK_DISABLE_P021_MR': '1', 'GGML_VK_DISABLE_FA_GQA': '1', 'GGML_VK_DISABLE_Q1_0_MMVQ': '1', 'GGML_VK_DISABLE_Q2_0_MMVQ_T': '1', 'GGML_VK_DISABLE_Q4_0_MMVQ_T': '1'})]:
        e = dict(VK); e.update(env)
        ppl('V-validate', f'V_flint_iq3_prose_{nm}', PPLB, f, f'{C}/ppl_prose.txt', e, 30)
    ppl('V-validate', 'V_flint_iq3_prose_ub256', PPLB, f, f'{C}/ppl_prose.txt', VK, 30, extra=['-ub', '256', '-b', '256'])
def stage_W():
    # GPU vs CPU-only reference on the same 4 chunks of prose, both Flint quants
    for nm, model in [('iq3', FL['iq3']), ('iq2xxs', FL['iq2xxs'])]:
        ppl('W-cpuref', f'W_flint_{nm}_gpu4', PPLB, model, f'{C}/ppl_prose.txt', VK, 30, chunks=4)
        ppl('W-cpuref', f'W_flint_{nm}_cpu4', PPLB, model, f'{C}/ppl_prose.txt', dict(VK, GGML_VK_VISIBLE_DEVICES='99'), 30, chunks=4, extra=['-ngl', '0', '--load-mode', 'mmap'])
def stage_G():
    R = [('128k', P('p124k'), 64, 1)]
    session('G-128k', 'G_qwen_iq2m_n22_128k', 'fork', args(FORK, QW['iq2m'], ncmoe=22), VK, QW['iq2m'], 131072, R, note='ncmoe22')
    session('G-128k', 'G_flint_iq2xxs_n26_128k', 'fork', args(FORK, FL['iq2xxs'], ncmoe=26, cache=0), VK, FL['iq2xxs'], 131072, R, note='ncmoe26')
def stage_B():
    R = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 3), ('32k', P('p32k'), 64, 1)]
    for nc in (22, 24, 26):
        session('B-quant', f'B_qwen_iq2m_n{nc}', 'fork', args(FORK, QW['iq2m'], ncmoe=nc), VK, QW['iq2m'], 131072, R, note=f'ncmoe{nc}')
    for nc in (26, 28, 30):
        session('B-quant', f'B_flint_iq2xxs_n{nc}', 'fork', args(FORK, FL['iq2xxs'], ncmoe=nc, cache=0), VK, FL['iq2xxs'], 131072, R, note=f'ncmoe{nc}')
def stage_E():
    R = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 3), ('32k', P('p32k'), 64, 1)]
    session('E-upstream', 'E_qwen_iq3_upstream', 'upstream', args(UP, QW['iq3']), VK, QW['iq3'], 131072, R)
    session('E-upstream', 'E_flint_iq3_upstream', 'upstream', args(UP, FL['iq3'], ncmoe=30, cache=0), VK, FL['iq3'], 131072, R)
def stage_D():
    AV = {'HSA_OVERRIDE_GFX_VERSION': '10.1.0'}
    R = [('2k', P('p2k'), 64, 3), ('8k', P('p8k'), 64, 2), ('16k', P('p16k'), 64, 1)]
    for nc in (20, 26, 30):
        a = [AVA, '-m', QW['iq3'], '-ngl', '99', '-fa', '1', '-ctk', 'q4_0', '-ctv', 'q4_0', '-c', '32768', '-t', '8', '--host', '127.0.0.1', '--port', '@PORT@', '--moe-cache', 'off', '-ncmoe', str(nc)]
        session('D-avalon', f'D_qwen_iq3_avalon_n{nc}', 'avalon', a, AV, QW['iq3'], 32768, R, note=f'ncmoe{nc}')
    a = [AVA, '-m', FL['iq3'], '-ngl', '99', '-fa', '1', '-c', '8192', '-t', '8', '--host', '127.0.0.1', '--port', '@PORT@', '--moe-cache', 'off', '-ncmoe', '30']
    session('D-avalon', 'D_flint_iq3_avalon', 'avalon', a, AV, FL['iq3'], 8192, [('2k', P('p2k'), 32, 1)], note='expect: arch flint unsupported')
def stage_C():
    R = [('2k', P('p2k'), 64, 2), ('8k', P('p8k'), 64, 3)]
    m = QW['iq3']
    def run(name, env=None, **kw):
        extra = kw.pop('extra', ())
        e = dict(VK); e.update(env or {})
        session('C-knob', f'C_{name}', 'fork', args(FORK, m, extra=extra, **kw), e, m, 131072, R, note=name)
    run('base0')
    for t in (6, 12): run(f't{t}', t=t)
    run('t8_tb16', extra=['-tb', '16'])
    run('cpu_range0-7_strict', extra=['--cpu-range', '0-7', '--cpu-strict', '1'])
    run('prio2', extra=['--prio', '2'])
    run('nogttspill', env={'RADV_PERFTEST': 'nogttspill'})
    for b in (128, 512, 2048): run(f'offload_min_batch{b}', env={'GGML_OP_OFFLOAD_MIN_BATCH': str(b)})
    run('kv_q8', kv='q8_0')
    run('ncmoe24', ncmoe=24); run('ncmoe28', ncmoe=28); run('cache0', cache=0); run('cache860', cache=860)
    for v in ('GGML_VK_DISABLE_P021_MR', 'GGML_VK_DISABLE_FA_WIDE', 'GGML_VK_DISABLE_FA_GQA', 'GGML_VK_DISABLE_MMVQ'): run('abl_' + v[14:], env={v: '1'})
    run('ngram_mod', extra=['--spec-type', 'ngram-mod'])
    run('base1')
if __name__ == '__main__':
    globals()['stage_' + sys.argv[1]](*sys.argv[2:])
