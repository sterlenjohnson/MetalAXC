#!/usr/bin/env bash
# Gemma 4 12B on the 5600M: a run with the per-phase telemetry tap.
#
# Gemma 4 12B is 48 layers in a 5:1 local:global pattern: 40 sliding-window
# layers (a 1024-token window, 8 KV heads of 256) and 8 global layers (32 query
# heads, 1 KV head of 512) that carry the whole history.  The SWA is what makes
# 128k possible at all - without it the 40 local layers alone would want 20 GiB
# of KV.
#
# The VRAM budget at 131072 is the whole game: the model is 6390 MiB, the
# global layers' q4_0 KV is ~570 MiB and the SWA layers' ~170 MiB, and the
# compute buffer is what is left over.  The sweep in engine/linux/
# gemma_fit_sweep.sh found q4_0 KV with -ub 768 fits (8132 MiB projected
# against 8173 MiB free).
#
#   gemma_phase.sh <tag> <prompt> <ctx> [new] [extra flags...]
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

TAG=${1:-gemma}
PROMPT=${2:-$S/prompts/p2000.txt}
CTX=${3:-131072}
NEW=${4:-128}
shift 4 2>/dev/null || shift $#
EXTRA=("$@")

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf}
UB=${UB:-768}
CTK=${CTK:-q4_0}
JCT_MAX=${JCT_MAX:-100}
CAP_W=${CAP_W:-40}
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}

lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$1}}" >/dev/null; sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null; sleep 1
}
set_cap "$CAP_W"

gpu_cool_to 65
for i in $(seq 1 90); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
    sleep 5
done
echo "== $TAG  ctx=$CTX new=$NEW ub=$UB ctk=$CTK cap=${CAP_W}W  start edge $(gpu_edge_c) C jct $(gpu_junction_c) C"

LOG=/tmp/opencode/$TAG.log
SMP=/tmp/opencode/$TAG.smp
: > "$SMP"
( while :; do
    echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw temp1_input) $(hw temp3_input) $(hw freq1_input) $(hw power1_average 2>/dev/null) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo) $(cat /sys/class/hwmon/hwmon1/smc_plimit_raw 2>/dev/null)" >> "$SMP"
    sleep 1
  done ) 2>/dev/null &
sp=$!

# The SMC-following cap: the daemon runs in fixed mode, so the SMC's own dGPU
# request is ignored and the junction runs away.  Following it holds the card
# at equilibrium - the same transfer the 128k 35B run needed.
fp=""
if [ "${SMC_CAP:-0}" = "1" ]; then
    python3 "$HERE/smc_cap_follow.py" --watch --floor "${SMC_FLOOR:-30}" --ceil "$CAP_W" \
        > /tmp/opencode/$TAG.follow.log 2>&1 &
    fp=$!
    sleep 2
fi

timeout 7200 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk "$CTK" -ctv "$CTK" -c "$CTX" -n "$NEW" \
    --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" "${EXTRA[@]}" \
    -f "$PROMPT" --no-display-prompt -no-cnv -v > "$LOG" 2>&1 &
bp=$!
bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 & wp=$!
wait "$bp"; rc=$?
kill "$wp" 2>/dev/null; kill $sp 2>/dev/null
[ -n "$fp" ] && kill "$fp" 2>/dev/null
wait 2>/dev/null

echo "-- $TAG rc=$rc"
grep -aE "prompt eval time|eval time =|load time" "$LOG" | tail -3
grep -aE "Vulkan0 KV buffer size|Vulkan0 model buffer size|Vulkan0 compute buffer size" "$LOG" | tail -4
echo "   telemetry $SMP"
[ -s /tmp/opencode/$TAG.follow.log ] && { echo "   the cap moved:"; sed 's/^/     /' /tmp/opencode/$TAG.follow.log | tail -6; }
