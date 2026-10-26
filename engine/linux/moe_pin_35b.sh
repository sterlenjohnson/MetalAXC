#!/usr/bin/env bash
# Event 55's A/B: live-profile pinning against the plain SLRU at the 32k ladder depth.
# The profile is a STRP ranking captured from a 32k DECODE trace (2048 tokens, p31000 -
# the counts are the decode working set, not prefill noise).  The loader applies the
# Event 28 subset rule through the per-layer slot quotas.
# Arms (proof: the pinned log carries "loaded profile ... ranked pairs", the plain log
# must not - a run whose line does not match its arm is flagged arm-mismatch):
#   plain   (no profile)                          the shipped SLRU
#   pinned  --moe-cache-profile $PROF             live-trace hot pinning
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
exec 200>/tmp/opencode/gpu.lock
flock -x 200
idx=$(amd_vulkan_index); [ -n "$idx" ] && export GGML_VK_VISIBLE_DEVICES="$idx"

BIN=${BIN:-$HOME/llama.cpp/build-vulkan/bin/llama-completion}
M=${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
P=$HOME/lin_work/arena_ctx
UB=${UB:-1024}
AR=${AR:-640}
REPS=${REPS:-2}
JCT_MAX=${JCT_MAX:-100}
PROF=${PROF:-/tmp/opencode/q36_strp.bin}
CSV=${CSV:-$HERE/data/moe_pin_32k.csv}
[ -s "$CSV" ] || echo "rep,arm,hit_rate_pct,uploaded_mib,prefill_tok_s,decode_tok_s,mem_peak_c,watts_peak_w,rc,note" > "$CSV"

run_one() {
  local rep=$1 arm=$2 prof_flag=()
  case $arm in
    plain) ;;
    pinned) prof_flag=(--moe-cache-profile "$PROF") ;;
  esac
  gpu_cool_to 62
  for i in $(seq 1 100); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=66 && e<=63)}'; then break; fi
    sleep 5
  done
  local log=/tmp/opencode/moe_pin.$arm.$rep.log smp=/tmp/opencode/moe_pin.$arm.$rep.smp
  : > "$smp"
  ( while :; do
      echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
      sleep 1
    done ) 2>/dev/null &
  local sp=$!
  LLAMA_MOE_CACHE_STATS_WINDOW=64 \
    timeout 3600 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -n 128 \
      --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" "${prof_flag[@]}" -f "$P/prompts/p31000.txt" --no-display-prompt -no-cnv -v \
      > "$log" 2>&1 &
  local bp=$!
  bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 &
  local wp=$!
  wait "$bp"; local rc=$?
  kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local pp=$(grep -a "prompt eval time" "$log" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local tg=$(grep -a "eval time" "$log" | grep -av "prompt eval" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local hit=$(grep -a "ubatch <= 8: hits" "$log" | tail -1 | grep -oaE "hit rate = [0-9.]+" | grep -oE "[0-9.]+")
  local up=$(grep -a "ubatch <= 8: hits" "$log" | tail -1 | grep -oaE "uploaded = [0-9.]+" | grep -oE "[0-9.]+")
  local mem=$(awk 'NF>=6{if($3+0>m)m=$3+0}END{printf "%.1f", m/1000}' "$smp")
  local watts=$(awk 'NF>=6 && $6 ~ /^[0-9]+$/{if($6+0>w)w=$6+0}END{printf "%.1f", w/1000000}' "$smp")
  local hasline=$(grep -qa "loaded profile" "$log" && echo y || echo n)
  local note=arm-mismatch
  if [ "$arm" = pinned ] && [ "$hasline" = y ]; then note=ok; fi
  if [ "$arm" = plain ] && [ "$hasline" = n ]; then note=ok; fi
  echo "$rep,$arm,${hit:-},${up:-},${pp:-},${tg:-},${mem:-},${watts:-},$rc,$note" | tee -a "$CSV"
}

for rep in $(seq 1 $REPS); do
  if [ $((rep % 2)) -eq 1 ]; then
    run_one $rep plain; run_one $rep pinned
  else
    run_one $rep pinned; run_one $rep plain
  fi
done

# greedy-text check, 48 tokens, cooled, temp 0: slot placement must not change the math
greedy() {
  local arm=$1 prof_flag=()
  case $arm in plain) ;; pinned) prof_flag=(--moe-cache-profile "$PROF") ;; esac
  timeout 1200 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 \
    -c 131072 -n 48 --temp 0 --ignore-eos -t 8 -b 1024 -ub 1024 --n-cpu-moe 26 --load-mode none \
    --moe-cache-mib "$AR" "${prof_flag[@]}" -f "$P/prompts/p31000.txt" --no-display-prompt -no-cnv 2>/dev/null \
    | sed -e '/^$/d' -e '/eval time/d' -e '/prompt eval/d' -e '/^slot/d' | md5sum
}
gpu_cool_to 65
g1=$(greedy plain); g2=$(greedy pinned)
echo "greedy md5 plain=$g1 pinned=$g2 $([ "$g1" = "$g2" ] && echo SAME || echo DIFF)" | tee -a "$CSV"
echo "done: $CSV"
