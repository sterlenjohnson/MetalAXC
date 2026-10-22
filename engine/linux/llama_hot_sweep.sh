#!/usr/bin/env bash
# Sweep the hot fraction of the MoE cache: how much of each layer's share of the
# slots is protected by the expert profile.
#
# The profile names the experts the routing touches most (Strata's ranking).
# Protecting them keeps the hit rate up; protecting too many leaves no room for
# the experts the routing touches cold, and the hit rate falls BELOW the plain
# LRU's.  The fraction is the knob in between.
#
#   llama_hot_sweep.sh [profile.bin] [frac ...]
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

PROFILE=${1:-/tmp/opencode/profile596_gpu.bin}
shift || true
FRACS=${*:-"0 1/4 1/3 1/2 2/3 3/4 1"}

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
PROMPT=${PROMPT:-$S/prompts/p31000.txt}
CTX=${CTX:-131072}
NEW=${NEW:-128}
UB=${UB:-1024}
AR=${AR:-640}
JCT_MAX=${JCT_MAX:-100}

echo "profile: $PROFILE"
for frac in $FRACS; do
    tag="hotsweep.$(echo "$frac" | tr '/' '_')"
    gpu_cool_to 65
    for i in $(seq 1 90); do
        j=$(gpu_junction_c); e=$(gpu_edge_c)
        if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
        sleep 5
    done
    log=/tmp/opencode/$tag.log
    GGML_MOE_HOT_FRACTION="$frac" timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 \
        -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$NEW" --temp 0 --ignore-eos -t 8 \
        -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none --moe-cache-mib "$AR" \
        --moe-cache-profile "$PROFILE" -f "$PROMPT" --no-display-prompt -no-cnv -v \
        > "$log" 2>&1
    hr=$(grep -a 'ubatch <= 8' "$log" | tail -1 | grep -oE 'hit rate = [0-9.]+%' | sed 's/.*= //')
    up=$(grep -a 'ubatch <= 8' "$log" | tail -1 | grep -oE 'uploaded = [0-9.]+' | sed 's/.*= //')
    tg=$(grep -a 'eval time =' "$log" | tail -1 | grep -oE '[0-9.]+ tokens per second' | awk '{print $1}')
    pp=$(grep -a 'prompt eval time =' "$log" | tail -1 | grep -oE '[0-9.]+ tokens per second' | awk '{print $1}')
    printf "  frac %-6s hit %-8s uploaded %-12s pp %-10s tg %s\n" "$frac" "${hr:-?}" "${up:-?}" "${pp:-?}" "${tg:-?}"
done
