#!/usr/bin/env bash
# llama.cpp run with a per-phase, all-core telemetry tap.
#
# The Strata work measured the GPU's junction against time, but the old sampler
# read the CPU's clock from /proc/cpuinfo's FIRST core only - so an idle core
# 0 looked like an 800 MHz throttle.  This samples every core every second and
# timestamps the engine's log lines, so the load, the prefill and the decode can
# be told apart and each phase gets its own CPU clock, GPU power, GPU clock and
# junction.
#
#   llama_phase.sh <tag> <prompt> <ctx> [new] [cap_w]
#
# cap_w: the dGPU power cap for the run, written through LACT's socket (no
# root).  Set CAP_W=none to leave the cap alone.
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

TAG=${1:-lphase}
PROMPT=${2:-$S/prompts/p31000.txt}
CTX=${3:-131072}
NEW=${4:-128}
CAP_W=${5:-none}
UB=${UB:-1024}
AR=${AR:-640}
JCT_MAX=${JCT_MAX:-100}

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}

# ---- the cap, through LACT (no root) -------------------------------------
lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    local w=$1
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$w}}" >/dev/null
    sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null
    sleep 1
}
if [ "$CAP_W" != "none" ]; then set_cap "$CAP_W"; fi
echo "== $TAG  prompt=$(basename "$PROMPT") ctx=$CTX new=$NEW ub=$UB arena=$AR cap=$(cat "$GPU_HWMON/power1_cap")"

# ---- cool to the rule: edge 65 C, junction 68 C --------------------------
gpu_cool_to 65
for i in $(seq 1 80); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
    sleep 5
done
echo "   start edge $(gpu_edge_c) C jct $(gpu_junction_c) C   vulkan $(amd_vulkan_index)  bin $(sha256sum "$BIN" | cut -c1-12)"

LOG=/tmp/opencode/$TAG.log
SMP=/tmp/opencode/$TAG.smp
TL=/tmp/opencode/$TAG.times
: > "$SMP"; : > "$TL"

# the telemetry: epoch loadavg jct edge sclk mclk watts cpu0..cpu15
( while :; do
    echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw temp1_input) $(hw temp3_input) $(hw freq1_input) $(hw freq2_input) $(hw power1_average 2>/dev/null) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo)" >> "$SMP"
    sleep 1
  done ) 2>/dev/null &
sp=$!

# the log tailer: timestamp each engine line, so the phases can be cut out
( while :; do
    tail -n +1 -F "$LOG" 2>/dev/null | while IFS= read -r l; do
        echo "$(date +%s) $l"
    done
  done ) 2>/dev/null > "$TL" &
tp=$!

timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$NEW" \
    --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
    --moe-cache-mib "$AR" -f "$PROMPT" --no-display-prompt -no-cnv -v \
    > "$LOG" 2>&1 &
bp=$!

bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 & wp=$!
wait "$bp"; rc=$?
kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; kill $tp" 2>/dev/null
pkill -f "tail -n +1 -F $LOG" 2>/dev/null
wait 2>/dev/null

echo "-- rc=$rc"
grep -aE "prompt eval time|eval time|total time" "$LOG" | tail -4
echo "   telemetry: $SMP   log times: $TL"
