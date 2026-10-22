#!/usr/bin/env bash
# llama.cpp A/B: a FIXED dGPU cap against the SMC's own dGPU request.
#
# The Strata work found that the SMC publishes a dGPU power step and that
# t2-zone-power can translate it into a cap.  On this box the daemon runs in
# FIXED mode (--dgpu-cap-w 40), so the SMC's request is never honoured: during
# the 128k llama.cpp run the SMC held step 15 for 565 s and the cap never
# moved, and 442 s later the SMC started cutting the CPU instead - straight
# into llama.cpp's 26 CPU-side expert layers.
#
# This harness runs the same prompt twice, back to back, with the cap written
# two ways:
#   fixed  the cap stays where it is
#   smc    the cap follows the SMC's step (engine/linux/smc_cap_follow.py),
#          bounded by --floor and --ceil
#
# Every core's clock is sampled, not just core 0: the old sampler read the
# first core of /proc/cpuinfo, which showed 800 MHz whenever that core was
# idle and read like a throttle that was not there.
#
#   llama_smc_ab.sh <tag> <prompt> <ctx> [new] [floor_w] [ceil_w]
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

TAG=${1:-smcab}
PROMPT=${2:-$S/prompts/p31000.txt}
CTX=${3:-131072}
NEW=${4:-128}
FLOOR=${5:-30}
CEIL=${6:-40}
UB=${UB:-1024}
AR=${AR:-640}
JCT_MAX=${JCT_MAX:-100}

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}

lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$1}}" >/dev/null
    sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null
    sleep 1
}

run_one() {
    local mode="$1"
    local tag="$TAG.$mode"
    set_cap "$CEIL"
    echo "== $tag  mode=$mode  cap starts at $CEIL W (floor $FLOOR W)"
    gpu_cool_to 65
    for i in $(seq 1 90); do
        j=$(gpu_junction_c); e=$(gpu_edge_c)
        if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
        sleep 5
    done
    echo "   start edge $(gpu_edge_c) C jct $(gpu_junction_c) C  vulkan $(amd_vulkan_index)  bin $(sha256sum "$BIN" | cut -c1-12)"

    LOG=/tmp/opencode/$tag.log
    SMP=/tmp/opencode/$tag.smp
    : > "$SMP"
    ( while :; do
        echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw temp1_input) $(hw temp3_input) $(hw freq1_input) $(hw power1_average 2>/dev/null) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo) $(cat /sys/class/hwmon/hwmon1/smc_plimit_raw 2>/dev/null)" >> "$SMP"
        sleep 1
      done ) 2>/dev/null &    sp=$!

    # the SMC follower, for the "smc" mode
    local fp=""
    if [ "$mode" = "smc" ]; then
        python3 "$HERE/smc_cap_follow.py" --watch --floor "$FLOOR" --ceil "$CEIL" \
            > /tmp/opencode/$tag.follow.log 2>&1 &
        fp=$!
        sleep 2
    fi

    timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$NEW" \
        --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
        --moe-cache-mib "$AR" -f "$PROMPT" --no-display-prompt -no-cnv -v \
        > "$LOG" 2>&1 &
    bp=$!

    bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 & wp=$!
    wait "$bp"; rc=$?
    kill "$wp" 2>/dev/null; kill $sp 2>/dev/null
    [ -n "$fp" ] && kill "$fp" 2>/dev/null
    wait 2>/dev/null

    echo "-- $tag rc=$rc"
    grep -aE "prompt eval time|eval time =|load time" "$LOG" | tail -3
    echo "   telemetry $SMP"
    if [ -s /tmp/opencode/$tag.follow.log ]; then
        echo "   follower:"; sed 's/^/     /' /tmp/opencode/$tag.follow.log | tail -8
    fi
}

run_one fixed
run_one smc
set_cap "$CEIL"
echo "== done, cap back at $(cat "$GPU_HWMON/power1_cap")"
