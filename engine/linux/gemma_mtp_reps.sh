#!/usr/bin/env bash
# The interleaved MTP A/B: no draft against the MTP head, alternating arms.
#
# One run per arm is not evidence on this box (the spread is 1.5 to 1.7 times),
# and the MTP's decode gain measured +11.6% at 2k and +13.2% at 32k - both
# under the 20% threshold, so both need the repeats before they are quoted.
#
# The arms are INTERLEAVED (A, B, A, B, ...) so a change in the machine's state
# cannot favour one of them, and each arm gets its own server because the MTP
# head and the target together take 7950 MiB of the card's 8173 - they cannot
# run at the same time, they time-slice the GPU.
#
# The prompt is short on purpose: the MTP's own layers run on every prefill
# token, so a long prompt would let the prefill tax swamp the decode gain the
# A/B is measuring.
#
#   gemma_mtp_reps.sh [reps] [prompt] [n_predict] [cap_w]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
# MANDATORY: without this the model lands in host-visible memory and the
# measurement is of the GTT path, not the card - 4x to 20x slower, and the
# numbers look like a plausible but wrong result.
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"
REPS=${1:-3}
PROMPT=${2:-$HOME/lin_work/arena_ctx/prompts/p2000.txt}
NP=${3:-512}
CAP_W=${4:-35}
PORT_A=8098
PORT_B=8099

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-server}
M=${MODEL:-$HOME/models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf}
MTP=${MTP:-/tmp/opencode/mtp-gemma-4-12b-it-Q8_0.gguf}
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}

lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$1}}" >/dev/null; sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null; sleep 1
}
stop_servers() { pkill -f 'llama-server.*gemma-4-12B' 2>/dev/null; sleep 6; }

start_server() {
    local port=$1; shift
    setsid nohup "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -np 1 \
        -t 8 -b 768 -ub 768 "$@" --host 127.0.0.1 --port "$port" \
        > /tmp/opencode/g4rep.$port.log 2>&1 < /dev/null &
    disown
    for i in $(seq 1 60); do
        sleep 2
        curl -s -m 2 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok && return 0
    done
    return 1
}

set_cap "$CAP_W"
echo "== the interleaved MTP A/B: $REPS reps, $(basename "$PROMPT"), $NP tokens, ${CAP_W} W"

# the model must be in VRAM, not in host-visible memory: if it is in GTT the
# whole measurement is of the wrong path, so check it before the first arm
start_server $PORT_A
if [ "$(cat /sys/class/drm/card2/device/mem_info_vram_used)" -lt 4000000000 ]; then
    echo "!! the model is not in VRAM (only $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1024/1024 )) MiB held) - the numbers would be the GTT path"
    stop_servers
    exit 1
fi
echo "   the model is on the card: $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1024/1024 )) MiB of VRAM"
stop_servers

for rep in $(seq 1 "$REPS"); do
    for arm in A B; do
        stop_servers
        if [ "$arm" = A ]; then
            echo "-- rep $rep  A: no draft"
            start_server $PORT_A
            python3 "$HERE/gemma_mtp_probe.py" "$PROMPT" "$NP" $PORT_A | sed 's/^/   /'
            grep -aE 'slot print_timing' /tmp/opencode/g4rep.$PORT_A.log | tail -2 | sed 's/^/   /'
        else
            echo "-- rep $rep  B: with the MTP head"
            start_server $PORT_B --model-draft "$MTP" --spec-type draft-mtp -ngld 99
            python3 "$HERE/gemma_mtp_probe.py" "$PROMPT" "$NP" $PORT_B | sed 's/^/   /'
            grep -aE 'slot print_timing|draft acceptance' /tmp/opencode/g4rep.$PORT_B.log | tail -2 | sed 's/^/   /'
        fi
    done
done

stop_servers
set_cap "$CAP_W"
echo "== the MTP A/B is done"
