#!/usr/bin/env bash
# Dory 1.0 4B (Q5_K_M) on the 5600M: the loop count and the KV mode, at two depths.
#
#   dory_loops.sh [reps]
#
# Arms rotate inside each rep.  Every run takes the shared GPU lock, cools to the record's gate first and is
# watched on both the junction (100 C) and the HBM2 (92 C).  Rows go to data/dory_loops.csv.
#   l1       dory.num_loops=1
#   l2pl     2 loops, per_loop KV     l2ll   2 loops, last_loop KV
#   l4pl     4 loops, per_loop KV     l4ll   4 loops, last_loop KV
# last_loop changes the model's predictions (the card says so), so quality is NOT held constant across KV modes.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
# the AMD index, retried: a lookup that comes back empty must never fall through to "every device" (the iGPU is
# Vulkan0 then, and a run on it hangs i915 or crawls at 12 tok/s while looking like a result)
idx=""
for _t in 1 2 3 4 5 6; do idx=$(amd_vulkan_index); [ -n "$idx" ] && break; sleep 5; done
[ -n "$idx" ] || { echo "no AMD Vulkan device found; refusing to run on the iGPU" >&2; exit 1; }
export GGML_VK_VISIBLE_DEVICES="$idx"
REPS=${1:-2}
BIN=${BIN:-$HOME/llama.cpp/build-dory/bin/llama-completion}
M=${MODEL:-$HOME/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf}
P=${PROMPTS:-$HOME/lin_work/arena_ctx/prompts}
GPU_LOCK=${GPU_LOCK:-/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-9f76-45d0-9c2f-139c477b720c/scratchpad/gpu.lock}
CSV=${CSV:-$HERE/data/dory_loops.csv}
WORK=${WORK:-${TMPDIR:-/tmp}/dory_loops}
mkdir -p "$WORK"
# CAP_W: hold the dGPU power cap for the whole run (LACT, no root); the starting cap is restored on exit
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}
lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() { lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$1}}" >/dev/null; sleep 1
            lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null; sleep 1; }
START_CAP=$(awk -v u="$(hw power1_cap)" 'BEGIN{printf "%d", u/1000000}')
if [ -n "${CAP_W:-}" ]; then trap 'set_cap "$START_CAP"' EXIT; set_cap "$CAP_W"; fi
[ -s "$CSV" ] || echo "rep,arm,depth,cap_w,kv,ub,prompt_tokens,prefill_tps,decode_tps,jct_peak_c,mem_peak_c,vram_peak_mib,cpu_mhz_decode,rc,note" > "$CSV"

run() {
    local rep=$1 arm=$2 depth=$3 loops mode ctx pf
    case $arm in l1) loops=1; mode=per_loop;; l2pl) loops=2; mode=per_loop;; l2ll) loops=2; mode=last_loop;;
                 l4pl) loops=4; mode=per_loop;; l4ll) loops=4; mode=last_loop;; l3pl) loops=3; mode=per_loop;; l3ll) loops=3; mode=last_loop;; esac
    case $depth in 2k) pf=$P/p2000.txt; ctx=4096;; 32k) pf=$P/p31000.txt; ctx=34816;; 128k) pf=$P/p124000.txt; ctx=131072;; 256k) pf=$P/p256000.txt; ctx=262144;; esac
    local tag=${arm}_${depth}_r$rep
    local LOG=$WORK/$tag.log SMP=$WORK/$tag.smp
    : > "$SMP"
    gpu_cool_to 65
    for _ in $(seq 1 80); do
        awk -v j="$(gpu_junction_c)" -v e="$(gpu_edge_c)" 'BEGIN{exit !(j<=68 && e<=65)}' && break; sleep 5
    done
    ( while :; do echo "$(date +%s) $(hw temp2_input) $(hw temp3_input) $(cat $GPU_DEV/mem_info_vram_used 2>/dev/null) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo)" >> "$SMP"; sleep 1; done ) 2>/dev/null &
    local sp=$!
    timeout ${RUN_TIMEOUT:-3000} "$BIN" -m "$M" -ngl 99 -fa 1 -ctk "${KVT:-f16}" -ctv "${KVT:-f16}" -t 4 -b "${UB:-1024}" -ub "${UB:-1024}" -c "$ctx" -n 128 --temp 0 --ignore-eos \
        --override-kv "dory.num_loops=int:$loops,dory.recurrent_kv_cache_mode=str:$mode" \
        -f "$pf" --no-display-prompt -no-cnv > /dev/null 2> "$LOG" &
    local bp=$!
    ( while kill -0 "$bp" 2>/dev/null; do
        j=$(hw temp2_input); m=$(hw temp3_input)
        if [ "${j:-0}" -gt 100000 ] || [ "${m:-0}" -gt 92000 ]; then echo WATCHDOG >> "$LOG"; kill -TERM "$bp" 2>/dev/null; break; fi
        sleep 1; done ) &
    local wp=$!
    wait "$bp"; local rc=$?
    kill "$wp" "$sp" 2>/dev/null; wait 2>/dev/null
    local ptps dtps ptok note=""
    ptps=$(grep -a "prompt eval time" "$LOG" | tail -1 | sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p')
    ptok=$(grep -a "prompt eval time" "$LOG" | tail -1 | sed -n 's/.*ms \/ *\([0-9]*\) tokens.*/\1/p')
    dtps=$(grep -a "eval time" "$LOG" | grep -av "prompt eval" | tail -1 | sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p')
    grep -aq WATCHDOG "$LOG" && note=watchdog
    grep -aqi "out of memory\|ErrorOutOfDeviceMemory\|failed to allocate" "$LOG" && note="${note}oom"
    local jpk mpk vpk cpud
    jpk=$(awk '{if($2>m)m=$2}END{printf "%.1f", m/1000}' "$SMP"); mpk=$(awk '{if($3>m)m=$3}END{printf "%.1f", m/1000}' "$SMP")
    vpk=$(awk '{if($4>m)m=$4}END{printf "%d", m/1048576}' "$SMP")
    cpud=$(awk '{n=0;t=0;for(i=5;i<=NF;i++){t+=$i;n++} if(n){a+=t/n;c++}}END{if(c)printf "%.0f",a/c}' "$SMP")
    [ "${vpk:-0}" -lt 1000 ] && note="${note}nogpu"
    echo "$rep,$arm,$depth,${CAP_W:-$START_CAP},${KVT:-f16},${UB:-1024},${ptok:-},${ptps:-},${dtps:-},$jpk,$mpk,$vpk,${cpud:-},$rc,$note" | tee -a "$CSV"
}

ARMS=(${ARMS_LIST:-l1 l2pl l2ll l4pl l4ll})
DEPTHS=${DEPTHS_LIST:-2k 32k}
for rep in $(seq 1 "$REPS"); do
  for depth in $DEPTHS; do
    for k in $(seq 0 $(( ${#ARMS[@]} - 1 ))); do
        arm=${ARMS[$(( (k + rep - 1) % ${#ARMS[@]} ))]}
        ( flock 9; run "$rep" "$arm" "$depth" ) 9>"$GPU_LOCK"
    done
  done
done
echo "done: $CSV"
