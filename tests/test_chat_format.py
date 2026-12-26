"""The server's chat format for Gemma 4 or Inkling 2 against the template in the model file (needs jinja2, no GPU):
uv run --no-project --with jinja2 python tests/test_chat_format.py MODEL.gguf"""
import itertools
import json
import os
import struct
import sys

import jinja2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import serve


def template(path):
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, 'rb') as f:
        def s():
            return f.read(struct.unpack('<Q', f.read(8))[0])
        f.read(8)
        for _ in range(struct.unpack('<QQ', f.read(16))[1]):
            key, kind = s(), struct.unpack('<I', f.read(4))[0]
            if kind == 8:
                v = s()
                if key == b'tokenizer.chat_template':
                    return v.decode()
            elif kind == 9:
                item, n = struct.unpack('<IQ', f.read(12))
                for _ in range(n if item == 8 else 0):
                    s()
                f.seek(0 if item == 8 else size[item] * n, 1)
            else:
                f.seek(size[kind], 1)


class Text:   # stands for the engine: a text is one "token"
    def encode(self, t):
        return [t] if t else []


arch, vocab = serve.read_vocab(sys.argv[1])
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
env.filters['tojson'] = lambda x, **kw: json.dumps(x, **dict({'ensure_ascii': False}, **kw))   # as in transformers
want = env.from_string(template(sys.argv[1]).replace('{%- generation -%}', '').replace('{%- endgeneration -%}', ''))
gemma = arch == 'gemma4'
render = serve.FORMATS[arch][0]
tools = [{'type': 'function', 'function': {'name': 'weather', 'description': 'The weather in a city', 'parameters': {
            'type': 'object', 'required': ['city', 'unit'], 'properties': {
                'city': {'type': 'string', 'description': 'Its name'}, 'unit': {'type': 'string', 'enum': ['C', 'F']},
                'days': {'type': 'array', 'description': 'Which', 'items': {'type': 'integer', 'minimum': 1}},
                'Where': {'type': 'object', 'properties': {'lat': {'type': 'number', 'nullable': True}, 'lon': {'type': 'number'}}, 'required': ['lat']},
                'rows': {'type': 'array', 'items': {'type': 'object', 'required': ['a'], 'properties': {'a': {'type': 'boolean'}}}}}}}},
         {'type': 'function', 'function': {'name': 'now', 'description': 'The time'}}]
call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'weather', 'arguments': {'city': 'Bern', 'unit': 'C', 'days': [1, 2], 'Where': {'lat': 46.9, 'x': None}, 'ok': True}}},
        {'id': 'c2', 'type': 'function', 'function': {'name': 'now', 'arguments': {}}}]
S, U, A = {'role': 'system', 'content': ' Be brief. '}, {'role': 'user', 'content': ' Hello\n'}, {'role': 'assistant', 'content': 'Hi there.'}
C = {'role': 'assistant', 'content': '', 'tool_calls': call}
R = [{'role': 'tool', 'tool_call_id': 'c1', 'content': '{"t": 3}'}, {'role': 'tool', 'tool_call_id': 'c2', 'content': 'noon'}]
talks = {'question': [U], 'system': [S, U], 'second question': [U, A, U], 'with thinking': [U, dict(A, reasoning_content='Hm.'), U],
         'tool results': [U, C, *R], 'results in the other order': [U, C, R[1], R[0]], 'thinking and results': [S, U, dict(C, reasoning_content='Look it up.'), *R],
         'after the results': [U, C, *R, A, U], 'two rounds': [U, C, *R, dict(C, tool_calls=[dict(c, id=c['id'] + 'b') for c in call]), *(dict(r, tool_call_id=r['tool_call_id'] + 'b') for r in R)]}
bad = 0
for (name, ms), think, tl in itertools.product(talks.items(), (False, True), (None, tools)):
    how = {'tools': tl, 'enable_thinking': think, 'reasoning_effort': 'high' if think else 'none', 'add_generation_prompt': True, 'bos_token': '<bos>'}
    exp = want.render(messages=ms, **how)
    body = {'messages': ms, 'tools': tl, 'chat_template_kwargs': {'enable_thinking': think}, 'reasoning_effort': 'high' if think else None}
    ids, head = render(Text(), serve.from_openai(body), {})
    got = ''.join(t if isinstance(t, str) else vocab[t].decode() for t in (ids if gemma else ids[:len(ids) - len(head)]))   # Inkling's template leaves the start of the answer to the model
    if name == 'results in the other order':   # the server puts them in the order of the calls
        exp = want.render(messages=[U, C, *R], **how)
    if got != exp:
        bad += 1
        i = next((i for i, (a, b) in enumerate(zip(got, exp)) if a != b), min(len(got), len(exp)))
        print(f'BAD  {name}, thinking {think}, tools {bool(tl)}\n  got  ..{got[max(0, i - 60):i + 80]!r}\n  want ..{exp[max(0, i - 60):i + 80]!r}')
q = '<|"|>'
args = {'city': 'Bern, {old}', 'days': [1, 2], 'where': {'lat': 46.9, 'name': 'a:b'}, 'ok': True, 'none': None}
said = f'call:weather{{city:{q}Bern, {{old}}{q},days:[1,2],where:{{lat:46.9,name:{q}a:b{q}}},ok:true,none:null}}' if gemma else json.dumps({'name': 'weather', 'args': args})
got = serve.parse_call(said, tools)
if got is None or got['name'] != 'weather' or got['args'] != args:
    bad += 1
    print('BAD  reading a call:', got)
print(f'{bad} BAD' if bad else 'all passed')
sys.exit(bad > 0)
