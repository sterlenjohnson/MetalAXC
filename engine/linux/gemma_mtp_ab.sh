#!/usr/bin/env bash
# Gemma 4 12B: the MTP draft head against no draft, one server at a time.
#
# The gemma4-assistant head can only be driven through the server: it is the
# only path in this tree that sets ctx_other and the MTP context type (common/
# speculative.cpp).  The server and the MTP head together take 7950 MiB of the
# card's 8173 MiB, so the two arms CANNOT run at the same time - they time-slice
# the GPU and the measurement is meaningless.  Hence one server per arm.
#
# The arms are otherwise identical: the same prompt, the same context, the same
# ubatch, the same cap, the same prompt-cache setting.
#
#   gemma_mtp_ab.sh <prompt.txt> [n_predict] [cap_w]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

PROMPT=${1:-$HOME/lin_work/arena_ctx/prompts/p31000.txt}
NP=${2:-128}
CAP_W=${3:-35}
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

start_server() {   # $1 = port, $2... = extra flags
    local port=$1; shift
    setsid nohup "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -np 1 \
        -t 8 -b 768 -ub 768 "$@" --host 127.0.0.1 --port "$port" \
        > /tmp/opencode/g4srv.$port.log 2>&1 < /dev/null &
    disown
    for i in $(seq 1 60); do
        sleep 2
        if curl -s -m 2 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok; then
            echo "   the server on $port is up"
            return 0
        fi
    done
    echo "   the server on $port did NOT come up"
    return 1
}

set_cap "$CAP_W"
echo "== the MTP A/B  prompt=$(basename "$PROMPT")  n_predict=$NP  cap=${CAP_W}W"

stop_servers
echo "-- arm A: no draft"
start_server $PORT_A
python3 "$HERE/gemma_mtp_probe.py" "$PROMPT" "$NP" $PORT_A
grep -aE 'slot print_timing' /tmp/opencode/g4srv.$PORT_A.log | tail -3 | sed 's/^/   /'

stop_servers
echo "-- arm B: with the MTP head"
start_server $PORT_B --model-draft "$MTP" --spec-type draft-mtp -ngld 99
python3 "$HERE/gemma_mtp_probe.py" "$PROMPT" "$NP" $PORT_B
grep -aE 'slot print_timing' /tmp/opencode/g4srv.$PORT_B.log | tail -3 | sed 's/^/   /'

stop_servers
set_cap "$CAP_W"
echo "== done"
