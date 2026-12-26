#!/bin/zsh
# ask.sh MODEL.gguf QUESTION [TOKENS]: one question to Qwen4, answer and timing.
# Settings from the environment (SG_CTX, SG_SESSION, ...) are passed on.
set -e
cd ${0:a:h}/..
T=$(mktemp -d); trap 'rm -f "$T"/{q,ids,log}; rmdir "$T"' EXIT
printf '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' "$2" > "$T/q"
ids=$(./build/metalaxc tok "$1" --file "$T/q" --special | sed -n 's/^tokens ([0-9]*): //p')
n=${3:-200}
# --gen wants as many reference tokens; SG_FREE_RUN ignores them. The run then
# reports a mismatch and exits with 1, so the token file tells whether it worked.
env SG_VRAM_GIB=${SG_VRAM_GIB:-7.0} SG_ONECB=1 SG_PREFILL_TILE=1 SG_FREE_RUN=1 SG_TOKENS_OUT="$T/ids" \
    ./build/metalaxc metal-slabs "$1" --prompt-ids "$ids" --gen $n --oracle "$(printf '220 %.0s' {1..$n})" > "$T/log" 2>&1 || true
[[ -s "$T/ids" ]] || { tail -5 "$T/log"; exit 1 }
python3 tools/detok.py "$1" "$T/ids"
grep -aoE 'gen: prefill [0-9.]+ s|decode wall [0-9.]+ s' "$T/log" >&2
