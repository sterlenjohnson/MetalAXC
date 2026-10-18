#!/usr/bin/env python3
"""Replay the hub's recorded IPv6-RPC split with this box as the node.

Run this ON THE HUB, not here: the hub publishes the container's port and owns
`nvidia-smi`, while the node side is this directory's `./rpc_server_v6.sh` bound to
the wired ULA. The node's GPU is sampled over `ssh macfedora`.

    python3 rpc_replay.py short 10464   # 3x 128-token ignore_eos (median)
    python3 rpc_replay.py long 10464    # one 13,213-token prompt

The container must already be up with the recorded settings (100k ctx, `-ts 36,64`,
`-ub 128`, q4_0 K/V plus q4_0 draft KV, `--spec-type draft-mtp --spec-draft-n-max 1`,
`-np 1`, `-t 4`, `ngl 99`, `--device RPC0,CUDA0`). Driving the port directly bypasses
the hub's idle bookkeeping, so relaunch the backend for each window.

Method as recorded: a direct run against llama-server's `/completion` with
`n_predict=128`, `ignore_eos`, `cache_prompt=false`. Prompts are natural prose --
repetitive filler inflates draft-MTP acceptance and with it the decode rate -- and the
long prompt is trimmed by `/tokenize` to exactly 13,213 tokens.
"""
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

PHASE = sys.argv[1]
PORT = int(sys.argv[2])
OUT = sys.argv[3] if len(sys.argv) > 3 else f"rpc_replay_{PHASE}.json"
TARGET_TOKENS = 13213
BASE = f"http://127.0.0.1:{PORT}"

SHORT_PROMPT = (
    "Explain how a reverse proxy routes requests to backends behind it. Cover "
    "connection reuse, health checks, retries, and what happens when a backend "
    "fails mid-response. Write several paragraphs of continuous prose."
)

PROSE_SOURCES = [
    "/home/sterl/Downloads/llamahub/AGENTS.md",
    "/home/sterl/Downloads/llamahub/CONTEXT.md",
    "/home/sterl/Downloads/llamahub/docs/ref/routing.md",
    "/home/sterl/Downloads/llamahub/docs/ref/vram.md",
    "/home/sterl/Downloads/llamahub/docs/ref/builds.md",
    "/home/sterl/Downloads/llamahub/docs/agents/agent-guide.md",
]

vram_samples = []
hub_busy = []
node_vram = []
node_busy = []
stop = threading.Event()


def _digits(text):
    return int("".join(ch for ch in text if ch.isdigit()) or 0)


def sample_loop():
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.replace("%", " ")
            parts = [_digits(p) for p in out.split(",")]
            vram_samples.append(parts[0])
            hub_busy.append(parts[1])
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["ssh", "macfedora",
                 'source ~/Projects/intel-mac-llama/engine/linux/gpu_sysfs.sh 2>/dev/null; '
                 'find_amd_gpu; echo "$(( $(cat $GPU_DEV/mem_info_vram_used) / 1048576 )) '
                 '$(cat $GPU_DEV/gpu_busy_percent)"'],
                capture_output=True, text=True, timeout=25,
            ).stdout.strip().splitlines()
            if out:
                parts = [_digits(p) for p in out[-1].split()]
                node_vram.append(parts[0])
                node_busy.append(parts[1])
        except Exception:
            pass
        stop.wait(5)


def post(path, body, timeout=7200):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ntok(text):
    return len(post("/tokenize", {"content": text})["tokens"])


def build_long():
    text = ""
    for path in PROSE_SOURCES:
        with open(path) as fh:
            text += fh.read() + "\n\n"
        if len(text) > 90000:
            break
    n = ntok(text)
    while n > TARGET_TOKENS:
        text = text[: int(len(text) * TARGET_TOKENS / n) - 1]
        n = ntok(text)
    while n < TARGET_TOKENS:
        text += "\n"
        n = ntok(text)
    return text, n


def run(prompt, label):
    t0 = time.time()
    r = post("/completion", {
        "prompt": prompt,
        "n_predict": 128,
        "ignore_eos": True,
        "cache_prompt": False,
    })
    tm = r["timings"]
    print(
        f"  {label}: prompt_n={tm['prompt_n']} prefill={tm['prompt_per_second']:.2f} tok/s "
        f"({tm['prompt_ms']:.0f} ms) decode={tm['predicted_per_second']:.2f} tok/s "
        f"draft={tm.get('draft_n_accepted', 0)}/{tm.get('draft_n', 0)} "
        f"[{time.time() - t0:.0f}s]",
        flush=True,
    )
    return tm


threading.Thread(target=sample_loop, daemon=True).start()

if PHASE == "short":
    prompt, token_count, reps = SHORT_PROMPT, ntok(SHORT_PROMPT), 3
else:
    print("building 13,213-token prose prompt...", flush=True)
    prompt, token_count = build_long()
    reps = 2
    print(f"long prompt: {token_count} tokens", flush=True)

runs = [run(prompt, f"{PHASE} {i + 1}/{reps}") for i in range(reps)]

stop.set()
time.sleep(0.3)

draft_n = sum(t.get("draft_n", 0) for t in runs)
draft_acc = sum(t.get("draft_n_accepted", 0) for t in runs)
decodes = [t["predicted_per_second"] for t in runs]
prefills = [t["prompt_per_second"] for t in runs]

result = {
    "phase": PHASE,
    "port": PORT,
    "harness": "native /completion, n_predict=128, ignore_eos=true, cache_prompt=false, llama-server default sampling",
    "promptTokens": runs[0]["prompt_n"],
    "runs": len(runs),
    "decodeTps": round(statistics.median(decodes), 2),
    "decodeTpsAll": [round(d, 2) for d in decodes],
    "stepTimeSec": round(statistics.median((1 + t.get("draft_n_accepted", 0) / t["draft_n"]) /
                                           t["predicted_per_second"] for t in runs if t.get("draft_n")), 4),
    "prefillTps": round(statistics.median(prefills), 2),
    "prefillTpsAll": [round(p, 2) for p in prefills],
    "prefillMs": [round(t["prompt_ms"], 1) for t in runs],
    "decodeMs": [round(t["predicted_ms"], 1) for t in runs],
    "mtpAccept": round(draft_acc / draft_n, 3) if draft_n else None,
    "mtpDraftN": draft_n,
    "mtpAcceptedN": draft_acc,
    "hubVramMiBPeak": max(vram_samples) if vram_samples else None,
    "hubVramMiBLast": vram_samples[-1] if vram_samples else None,
    "hubBusyPctPeak": max(hub_busy) if hub_busy else None,
    "hubBusyPctMean": round(statistics.mean(hub_busy), 1) if hub_busy else None,
    "nodeVramMiBPeak": max(node_vram) if node_vram else None,
    "nodeBusyPctPeak": max(node_busy) if node_busy else None,
    "nodeBusyPctMean": round(statistics.mean(node_busy), 1) if node_busy else None,
    "timings": runs,
}
with open(OUT, "w") as fh:
    json.dump(result, fh, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "timings"}, indent=2), flush=True)
