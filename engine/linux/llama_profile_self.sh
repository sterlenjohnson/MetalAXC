#!/usr/bin/env bash
# The profile test that settles it: a FOREIGN profile against a SELF profile.
#
# The Strata profile ranks experts by how often a different trace routed to
# them.  Protecting those pairs in a cache that is filled by THIS prompt's
# routing takes slots away from the experts the live prompt wants, so the hit
# rate falls as the protection grows (measured: 56.34% at no protection down
# to 50.46% at three quarters).
#
# The control is a profile saved from THIS workload: llama.cpp's own
# --moe-cache-profile-save writes exactly the STRP format the reader wants.
# If the mechanism is the ranking's mismatch, the self profile must beat the
# foreign one at the same protection.
#
#   llama_profile_self.sh <tag> <prompt> <ctx> [new]
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

TAG=${1:-selfprof}
PROMPT=${2:-$S/prompts/p31000.txt}
CTX=${3:-131072}
NEW=${4:-128}
UB=${UB:-1024}
AR=${AR:-640}
JCT_MAX=${JCT_MAX:-100}
FRAC=${FRAC:-1/2}

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
FOREIGN=${FOREIGN:-/tmp/opencode/profile596_gpu.bin}
SELF=/tmp/opencode/$TAG.self.bin

run() {
    local name="$1"; shift
    local tag="$TAG.$name"
    gpu_cool_to 65
    for i in $(seq 1 90); do
        j=$(gpu_junction_c); e=$(gpu_edge_c)
        if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
        sleep 5
    done
    local log=/tmp/opencode/$tag.log
    GGML_MOE_HOT_FRACTION="$FRAC" timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 \
        -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$NEW" --temp 0 --ignore-eos -t 8 \
        -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none --moe-cache-mib "$AR" \
        "$@" -f "$PROMPT" --no-display-prompt -no-cnv -v > "$log" 2>&1
    local hr up tg pp
    hr=$(grep -a 'ubatch <= 8' "$log" | tail -1 | grep -oE 'hit rate = [0-9.]+%' | sed 's/.*= //')
    up=$(grep -a 'ubatch <= 8' "$log" | tail -1 | grep -oE 'uploaded = [0-9.]+' | sed 's/.*= //')
    tg=$(grep -a 'eval time =' "$log" | tail -1 | grep -oE '[0-9.]+ tokens per second' | awk '{print $1}')
    pp=$(grep -a 'prompt eval time =' "$log" | tail -1 | grep -oE '[0-9.]+ tokens per second' | awk '{print $1}')
    printf "  %-10s hit %-8s up %-10s pp %-8s tg %s\n" "$name" "${hr:-?}" "${up:-?}" "${pp:-?}" "${tg:-?}"
}

echo "== $TAG  frac=$FRAC  foreign=$FOREIGN"
run lru
run foreign --moe-cache-profile "$FOREIGN"
# save this workload's own ranking while doing it
run save --moe-cache-profile-save "$SELF"
echo "  saved profile: $SELF ($(stat -c%s "$SELF" 2>/dev/null || echo missing) bytes)"
# and replay it
run self --moe-cache-profile "$SELF"
