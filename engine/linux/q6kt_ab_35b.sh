#!/usr/bin/env bash
# Event 54's A/B: the q6_Kt integer-dot MMVQ (quantized-Y, Event 8 lane-per-block reuse
# pattern) against the shipped decode path, at the 2k ladder depth.  The 2k protocol is the
# ladder's: 128k ctx, q4_0 KV, FA, ncm 26, arena 640, -b/-ub 1024, -t 8, watchdog 100 C.
#
# Arms (the arm is proven by the startup policy line "GGML_VK_ENABLE_Q6K_MMVQ_T set"; a run
# whose line does not match its arm is flagged arm-mismatch - Event 51's trap):
#   plain  (no env)                         int-k generic mul_mat_vecq Q6_K q8_1 kernel
#   kt     GGML_VK_ENABLE_Q6K_MMVQ_T=1      pipeline_mmvq_q6_kt_f32 (16 lanes/block,
#                                           q8_1 B registers reused across rows)
# After the reps, a greedy-text check: both arms generate 48 tokens at temp 0 on p2000 and
# the outputs are compared byte-for-byte (quantized-Y shifts greedy text only through
# activation-quantization noise; a divergence beyond a few chars means the kernel is wrong).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

BIN=${BIN:-$HOME/llama.cpp/build-vulkan/bin/llama-completion}
M=${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
P=$HOME/lin_work/arena_ctx
UB=${UB:-1024}
AR=${AR:-640}
REPS=${REPS:-2}
PROMPT=${PROMPT:-p2000.txt}
JCT_MAX=${JCT_MAX:-100}
CSV=${CSV:-$HERE/data/q6kt_ab_2k.csv}
[ -s "$CSV" ] || echo "rep,arm,kt_env,prefill_tok_s,decode_tok_s,mem_peak_c,watts_peak_w,rc,note" > "$CSV"

run_one() {
  local rep=$1 arm=$2 kt
  case $arm in
    plain) kt= ;;
    kt)    kt=1 ;;
  esac
  gpu_cool_to 65
  for i in $(seq 1 80); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
    sleep 5
  done
  local log=/tmp/opencode/q6kt_ab.$arm.$rep.log smp=/tmp/opencode/q6kt_ab.$arm.$rep.smp
  : > "$smp"
  ( while :; do
      echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
      sleep 1
    done ) 2>/dev/null &
  local sp=$!
  if [ -n "$kt" ]; then
    GGML_VK_ENABLE_Q6K_MMVQ_T=1 timeout 1800 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -n 128 \
      --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" -f "$P/prompts/$PROMPT" --no-display-prompt -no-cnv -v \
      > "$log" 2>&1 &
  else
    env -u GGML_VK_ENABLE_Q6K_MMVQ_T timeout 1800 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -n 128 \
      --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" -f "$P/prompts/$PROMPT" --no-display-prompt -no-cnv -v \
      > "$log" 2>&1 &
  fi
  local bp=$!
  bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 &
  local wp=$!
  wait "$bp"; local rc=$?
  kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local pp=$(grep -a "prompt eval time" "$log" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local tg=$(grep -a "eval time" "$log" | grep -av "prompt eval" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local mem=$(awk 'NF>=6{if($3+0>m)m=$3+0}END{printf "%.1f", m/1000}' "$smp")
  local watts=$(awk 'NF>=6 && $6 ~ /^[0-9]+$/{if($6+0>w)w=$6+0}END{printf "%.1f", w/1000000}' "$smp")
  local hasline=$(grep -qa "GGML_VK_ENABLE_Q6K_MMVQ_T set" "$log" && echo y || echo n)
  local note=arm-mismatch
  if [ "$arm" = kt ] && [ "$hasline" = y ]; then note=ok; fi
  if [ "$arm" = plain ] && [ "$hasline" = n ]; then note=ok; fi
  echo "$rep,$arm,${kt:-0},${pp:-},${tg:-},${mem:-},${watts:-},$rc,$note" | tee -a "$CSV"
}

for rep in $(seq 1 $REPS); do
  if [ $((rep % 2)) -eq 1 ]; then
    run_one $rep plain; run_one $rep kt
  else
    run_one $rep kt; run_one $rep plain
  fi
done

# greedy-text check, 48 tokens, cooled, temp 0
greedy() {
  local arm=$1 kt
  case $arm in plain) kt= ;; kt) kt=1 ;; esac
  if [ -n "$kt" ]; then
    GGML_VK_ENABLE_Q6K_MMVQ_T=1 timeout 1200 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 \
      -c 131072 -n 48 --temp 0 --ignore-eos -t 8 -b 1024 -ub 1024 --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" -f "$P/prompts/$PROMPT" --no-display-prompt -no-cnv 2>/dev/null
  else
    env -u GGML_VK_ENABLE_Q6K_MMVQ_T timeout 1200 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 \
      -c 131072 -n 48 --temp 0 --ignore-eos -t 8 -b 1024 -ub 1024 --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" -f "$P/prompts/$PROMPT" --no-display-prompt -no-cnv 2>/dev/null
  fi | sed -e '/^$/d' -e '/eval time/d' -e '/prompt eval/d' -e '/^slot/d' | md5sum
}
gpu_cool_to 65
g1=$(greedy plain); g2=$(greedy kt)
echo "greedy md5 plain=$g1 kt=$g2 $([ "$g1" = "$g2" ] && echo SAME || echo DIFF)" | tee -a "$CSV"
echo "done: $CSV"
