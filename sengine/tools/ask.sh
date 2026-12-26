#!/bin/zsh
# ask.sh MODEL.gguf QUESTION [TOKENS]: one question to Qwen4, answer and timing.
# Settings from the environment (SG_CTX, SG_SESSION, ...) are passed on.
set -eo pipefail
[[ $# -ge 2 ]] || { echo "usage: $0 MODEL.gguf QUESTION [TOKENS]" >&2; exit 2 }
MODEL="${1:a}"
QUESTION="$2"
n=${3:-200}
cd ${0:a:h}/..
T=$(mktemp -d); trap 'rm -f "$T"/{q,ids,log}; rmdir "$T"' EXIT
printf '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' "$QUESTION" > "$T/q"
ids=$(./build/metalaxc tok "$MODEL" --file "$T/q" --special | sed -n 's/^tokens ([0-9]*): //p')
[[ -n "$ids" ]] || { echo "failed to tokenize prompt" >&2; exit 1 }
env SG_VRAM_GIB=${SG_VRAM_GIB:-7.0} SG_ONECB=1 SG_PREFILL_TILE=1 SG_FREE_RUN=1 SG_TOKENS_OUT="$T/ids" \
    ./build/metalaxc metal-slabs "$MODEL" --prompt-ids "$ids" --gen "$n" > "$T/log" 2>&1 || { tail -10 "$T/log" >&2; exit 1 }
[[ -s "$T/ids" ]] || { tail -10 "$T/log" >&2; exit 1 }
python3 tools/detok.py "$MODEL" "$T/ids"
grep -aoE 'gen: prefill [0-9.]+ s|decode wall [0-9.]+ s' "$T/log" >&2
