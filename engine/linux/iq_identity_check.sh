#!/usr/bin/env bash
# The 35B's greedy text, with the ported IQ2_S/IQ3_S int8 mat-vecs in and out.
#
# The port replaces the trellis types' float dequant-mat-vec with an integer one
# (engine/strata-vulkan/llamacpp-iq2s-iq3s-q8_1-mmvq.patch).  A change in the
# arithmetic is a change in the model, so the gate is not a speed number: it is
# that the greedy text is the same either way.  GGML_VK_DISABLE_MMVQ=1 forces the
# float path, which is what the port replaced.
#
#   ./iq_identity_check.sh [model] [tokens]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
MODEL=${1:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
N=${2:-48}
BIN=${BIN:-$HOME/llama.cpp/build-vulkan/bin/llama-completion}
PROMPT=${PROMPT:-"The 5600M is a 2019 MacBook Pro GPU with 8 GB of HBM2 and a single"}

find_amd_gpu >/dev/null 2>&1
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

run() {   # $1 = label, $2 = extra env
    local label=$1; shift
    env "$@" "$BIN" -m "$MODEL" -p "$PROMPT" -n "$N" --temp 0 --seed 1 \
        -c 2048 -b 512 -ub 512 -t 8 --n-cpu-moe 26 --load-mode none --moe-cache-mib 640 \
        -ctk q8_0 -ctv q8_0 -fa 1 --no-display-prompt -no-cnv 2>/dev/null \
        | tr -s ' \n' ' ' > "/tmp/opencode/iqid-$label.txt"
    echo "   $label: $(wc -c < "/tmp/opencode/iqid-$label.txt") bytes"
}

gpu_cool_to "$COOL_C"
echo "== the 35B's greedy text, the ported int8 mat-vecs in and out"
run ported DUMMY=1
gpu_cool_to "$COOL_C"
run float  GGML_VK_DISABLE_MMVQ=1

if cmp -s /tmp/opencode/iqid-ported.txt /tmp/opencode/iqid-float.txt; then
    echo "   IDENTICAL"
    exit 0
fi
echo "   DIFFERENT:"
diff <(fold -w 80 /tmp/opencode/iqid-ported.txt) <(fold -w 80 /tmp/opencode/iqid-float.txt) | head -20
exit 1
