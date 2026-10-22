#!/usr/bin/env python3
"""Measure the MTP draft's effect on Gemma 4 12B, through the server.

The server is the only harness in this tree that wires the gemma4-assistant
context correctly (common/speculative.cpp sets ctx_other and the MTP context
type); the examples/speculative path does not.

It prints the server's own timings, which carry the speculative accounting:
how many tokens were drafted, how many were accepted, and the predicted and
realised ms per token.

    python3 engine/linux/gemma_mtp_probe.py <prompt.txt> [n_predict] [port]
"""
import json
import sys
import time
import urllib.request

path = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/sterl/lin_work/arena_ctx/prompts/p2000.txt"
n_predict = int(sys.argv[2]) if len(sys.argv) > 2 else 128
port = sys.argv[3] if len(sys.argv) > 3 else "8099"

prompt = open(path).read()
body = json.dumps({
    "prompt": prompt,
    "n_predict": n_predict,
    "temperature": 0.0,
    "seed": 1,
    "stream": False,
    "cache_prompt": True,
}).encode()

req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    out = json.load(r)
wall = time.time() - t0

tim = out.get("timings", {})
print(f"  prompt {len(prompt)} chars, n_predict {n_predict}, wall {wall:.1f} s")
for k in ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms",
          "predicted_per_second", "n_drafted", "n_draft_accepted", "n_draft_total",
          "draft_accept_rate", "cache_n", "cache_reused"):
    if k in tim:
        print(f"    {k:22} {tim[k]}")
print(f"    {'stopped_eos':22} {out.get('stopped_eos', out.get('stopped_limit', '?'))}")
print(f"    {'tokens_evaluated':22} {out.get('tokens_evaluated', '?')}")
