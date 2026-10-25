#!/usr/bin/env bash
# Two thermal levers on the 35B at depth, interleaved and cooled.
#
#   thermal_levers_35b.sh [reps] [prompt] [ctx] [new]
#
# The heat limiter is one shared heat pipe (Events 22, 26, 27).  Prefill depends on the
# dGPU cap and decode barely does (Event 25), and the CPU is idle for 99.9% of the prefill
# (Event 34) yet its threads still run.  So two knobs are priced here, alone and together:
#
#   base   cap held at WORK_W throughout, -t 8                     (the record's recipe)
#   tb2    same, but the prefill uses -tb 2 (decode keeps -t 8)
#   dcap   WORK_W for the prefill, DEC_W once the first token is out
#   both   tb2 + dcap
#
# Arms rotate inside each rep so drift falls on every arm alike.  Every GPU run takes the
# shared lock.  The cap is restored on exit.  Rows go to data/thermal_levers_35b.csv.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

REPS=${1:-3}
PROMPT=${2:-$HOME/lin_work/arena_ctx/prompts/p31000.txt}
CTX=${3:-32768}
NEW=${4:-128}
WORK_W=${WORK_W:-40}
DEC_W=${DEC_W:-25}
UB=${UB:-1024}
AR=${AR:-640}
JCT_MAX=${JCT_MAX:-100}
MEM_MAX=${MEM_MAX:-92}      # temp3_crit is 94 C; stop two degrees under it
ID=${ID:-1002:7360-106B:021E-0000:03:00.0}
BIN=${BIN:-$HOME/llama.cpp/build-vulkan/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
GPU_LOCK=${GPU_LOCK:-/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-9f76-45d0-9c2f-139c477b720c/scratchpad/gpu.lock}
CSV=${CSV:-$HERE/data/thermal_levers_35b.csv}
WORK=${WORK:-${TMPDIR:-/tmp}/thermal_levers}
mkdir -p "$WORK" "$(dirname "$GPU_LOCK")"

lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$ID\",\"cap\":$1}}" >/dev/null
    sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null
    sleep 1
}
cap_w() { awk -v u="$(hw power1_cap)" 'BEGIN{printf "%d", u/1000000}'; }

START_CAP=$(cap_w)
trap 'set_cap "$START_CAP"' EXIT
[ -s "$CSV" ] || echo "rep,arm,work_w,dec_w,tb,prefill_tps,decode_tps,jct_peak_c,mem_peak_c,cpu_mhz_prefill,cpu_mhz_decode,prefill_s,rc,note" > "$CSV"

run_arm() {
    local rep=$1 arm=$2 tb dw
    case $arm in base) tb=8; dw=$WORK_W;; tb2) tb=2; dw=$WORK_W;; dcap) tb=8; dw=$DEC_W;; both) tb=2; dw=$DEC_W;; esac
    local tag=${arm}_r$rep
    local OUT=$WORK/$tag.out LOG=$WORK/$tag.log SMP=$WORK/$tag.smp
    : > "$OUT"; : > "$LOG"; : > "$SMP"

    set_cap "$WORK_W"
    gpu_cool_to 65
    for _ in $(seq 1 80); do
        awk -v j="$(gpu_junction_c)" -v e="$(gpu_edge_c)" 'BEGIN{exit !(j<=68 && e<=65)}' && break
        sleep 5
    done
    echo "== $tag  cap ${WORK_W}->${dw} W  -tb $tb  start jct $(gpu_junction_c) C mem $(awk -v m="$(hw temp3_input)" 'BEGIN{print m/1000}') C"

    # telemetry: epoch jct mem watts then per-core MHz
    ( while :; do
        echo "$(date +%s) $(hw temp2_input) $(hw temp3_input) $(hw power1_average) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo)" >> "$SMP"
        sleep 1
      done ) 2>/dev/null &
    local sp=$!

    timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$NEW" \
        --temp 0 --ignore-eos -t 8 -tb "$tb" -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
        --moe-cache-mib "$AR" -f "$PROMPT" --no-display-prompt -no-cnv \
        > "$OUT" 2> "$LOG" &
    local bp=$!

    # a watchdog on BOTH sensors: the junction (100 C) and the HBM2 (temp3, crit 94 C)
    ( while kill -0 "$bp" 2>/dev/null; do
        j=$(hw temp2_input); m=$(hw temp3_input)
        if [ "${j:-0}" -gt $((JCT_MAX*1000)) ] || [ "${m:-0}" -gt $((MEM_MAX*1000)) ]; then
            echo "WATCHDOG jct=$j mem=$m" >> "$LOG"
            pkill -TERM -P "$bp" 2>/dev/null; kill -TERM "$bp" 2>/dev/null; sleep 3; kill -KILL "$bp" 2>/dev/null
            break
        fi
        sleep 1
      done ) &
    local wp=$!

    # the phase switch: generated text reaching stdout means the prefill is over
    local t0 tsw=0 switched=0
    t0=$(date +%s)
    while kill -0 "$bp" 2>/dev/null; do
        if [ $switched -eq 0 ] && [ -s "$OUT" ]; then
            tsw=$(date +%s); switched=1
            [ "$dw" != "$WORK_W" ] && set_cap "$dw"
        fi
        sleep 1
    done
    wait "$bp"; local rc=$?
    kill "$wp" "$sp" 2>/dev/null; wait 2>/dev/null
    [ $switched -eq 0 ] && tsw=$(date +%s)

    local ptps dtps note=""
    ptps=$(grep -a "prompt eval time" "$LOG" | tail -1 | sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p')
    dtps=$(grep -a "eval time" "$LOG" | grep -av "prompt eval" | tail -1 | sed -n 's/.*, *\([0-9.]*\) tokens per second.*/\1/p')
    grep -aq WATCHDOG "$LOG" && note="watchdog"
    local jpk mpk cpup cpud
    jpk=$(awk '{if($2>m)m=$2}END{printf "%.1f", m/1000}' "$SMP")
    mpk=$(awk '{if($3>m)m=$3}END{printf "%.1f", m/1000}' "$SMP")
    cpup=$(awk -v s="$tsw" '$1<=s{n=0;t=0;for(i=5;i<=NF;i++){t+=$i;n++} if(n){a+=t/n;c++}}END{if(c)printf "%.0f",a/c}' "$SMP")
    cpud=$(awk -v s="$tsw" '$1>s{n=0;t=0;for(i=5;i<=NF;i++){t+=$i;n++} if(n){a+=t/n;c++}}END{if(c)printf "%.0f",a/c}' "$SMP")
    echo "$rep,$arm,$WORK_W,$dw,$tb,${ptps:-},${dtps:-},$jpk,$mpk,${cpup:-},${cpud:-},$((tsw-t0)),$rc,$note" | tee -a "$CSV"
}

ARMS=(base tb2 dcap both)
for rep in $(seq 1 "$REPS"); do
    # rotate the arm order each rep so no arm always runs first or on the hottest chassis
    for k in 0 1 2 3; do
        arm=${ARMS[$(( (k + rep - 1) % 4 ))]}
        ( flock 9; run_arm "$rep" "$arm" ) 9>"$GPU_LOCK"
    done
done
echo "done: $CSV"
