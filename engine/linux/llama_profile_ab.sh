#!/usr/bin/env bash
# llama.cpp A/B: the plain LRU MoE cache against a profile-ranked one.
#
# The transfer from Strata: Strata keeps its VRAM expert tier ranked by
# routing frequency over a whole trace, and its own comment records why that
# matters - "a profile ranked by routing frequency over a whole trace is what
# the plan's h = 0.6447 refers to, and compulsory-miss measured 0.4864 because
# it fills with whatever the prompt touched FIRST".
#
# llama.cpp's MoE cache is a plain LRU: it admits whatever the prompt touched
# first and evicts the least recently used, so it lands in the same
# compulsory-miss regime - and the record measures its host hit rate at
# 55.57% at 32k, which is the same number.
#
# The fork's --moe-cache-profile reads a STRP profile and marks the listed
# pairs as hot, so they survive eviction.  The profile has to be pruned to the
# cache's slot count first (engine/linux/prune_expert_profile.py): the shipped
# Strata profile ranks every expert in the model, and marking all of them hot
# makes the protection degenerate back to the LRU.
#
#   llama_profile_ab.sh <tag> <prompt> <ctx> [new] [profile.bin]
#
# With no profile given, the second arm is skipped.
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

TAG=${1:-profab}
PROMPT=${2:-$S/prompts/p31000.txt}
CTX=${3:-131072}
NEW=${4:-128}
PROFILE=${5:-}
UB=${UB:-1024}
AR=${AR:-640}
JCT_MAX=${JCT_MAX:-100}

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}

lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$1}}" >/dev/null; sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null; sleep 1
}
set_cap 40

run_one() {
    local mode="$1"
    local tag="$TAG.$mode"
    local prof=""
    [ "$mode" = "profile" ] && prof="--moe-cache-profile $PROFILE"

    gpu_cool_to 65
    for i in $(seq 1 90); do
        j=$(gpu_junction_c); e=$(gpu_edge_c)
        if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
        sleep 5
    done
    echo "== $tag  mode=$mode  start edge $(gpu_edge_c) C jct $(gpu_junction_c) C  profile=${PROFILE:-none}"

    LOG=/tmp/opencode/$tag.log
    SMP=/tmp/opencode/$tag.smp
    : > "$SMP"
    ( while :; do
        echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw temp1_input) $(hw freq1_input) $(hw power1_average 2>/dev/null) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo) $(cat /sys/class/hwmon/hwmon1/smc_plimit_raw 2>/dev/null)" >> "$SMP"
        sleep 1
      done ) 2>/dev/null &
    sp=$!

    timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$NEW" \
        --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
        --moe-cache-mib "$AR" $prof -f "$PROMPT" --no-display-prompt -no-cnv -v \
        > "$LOG" 2>&1 &
    bp=$!
    bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 & wp=$!
    wait "$bp"; rc=$?
    kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait 2>/dev/null

    echo "-- $tag rc=$rc"
    grep -aE "prompt eval time|eval time =|load time" "$LOG" | tail -3
    grep -aE "hit rate|cached layers" "$LOG" | tail -3
}

run_one lru
[ -n "$PROFILE" ] && run_one profile
set_cap 40
echo "== done"
