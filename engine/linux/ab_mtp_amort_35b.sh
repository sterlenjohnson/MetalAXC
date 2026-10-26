#!/usr/bin/env bash
# Event 62's harness: MTP upload-amortization price at 2k depth, arena 768.
# Mechanism: an accepted MTP pass generates mean_len tokens per decode plan, and the
# expert uploads for a pass cover the whole pass - at 0.923 acceptance and mean length
# 2.85 the upload bytes per GENERATED token should fall far below the nomtp rate.
# The 128k-reserve protocol cannot seat the MTP draft KV clone (+720 MiB), so the
# protocol is Event 30's: ctx 2048, ub 512 (Law 2 kept), llama-cli, n 128.
# Arms (proof: the mtp log carries the draft-mtp init line; the nomtp log must not):
#   nomtp   (no spec flags)
#   mtp-n2  --spec-type draft-mtp --spec-draft-n-max 2
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
exec 200>/tmp/opencode/gpu.lock
flock -x 200
idx=$(amd_vulkan_index); [ -n "$idx" ] && export GGML_VK_VISIBLE_DEVICES="$idx"

BIN=${BIN:-$HOME/llama.cpp/build-vulkan/bin/llama-cli}
M=${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
P=$HOME/lin_work/arena_ctx
CTX=${CTX:-2048}
UB=${UB:-512}
AR=${AR:-768}
N=${N:-128}
REPS=${REPS:-2}
JCT_MAX=${JCT_MAX:-100}
CSV=${CSV:-$HERE/data/mtp_amort_2k.csv}
[ -s "$CSV" ] || echo "rep,arm,rc,hit_rate_pct,uploaded_mib,prefill_tok_s,decode_tok_s,accepted_pct,mean_len,jct_peak_c,note" > "$CSV"

run_one() {
  local rep=$1 arm=$2 spec=()
  case $arm in
    nomtp) ;;
    mtp-n2) spec=(--spec-type draft-mtp --spec-draft-n-max 2) ;;
  esac
  gpu_cool_to 62
  for i in $(seq 1 100); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=66 && e<=63)}'; then break; fi
    sleep 5
  done
  local log=/tmp/opencode/mtpab.$arm.$rep.log smp=/tmp/opencode/mtpab.$arm.$rep.smp
  : > "$smp"
  ( while :; do
      echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
      sleep 1
    done ) 2>/dev/null &
  local sp=$!
  LLAMA_MOE_CACHE_STATS_WINDOW=64 \
    timeout 2400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c "$CTX" -n "$N" \
      --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" "${spec[@]}" -f "$P/prompts/p2000.txt" --no-display-prompt -v \
      > "$log" 2>&1 &
  local bp=$!
  bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 &
  local wp=$!
  wait "$bp"; local rc=$?
  kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local pp=$(grep -a "prompt eval time" "$log" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local tg=$(grep -a "eval time" "$log" | grep -av "prompt eval" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local hit=$(grep -a "ubatch <= 8: hits" "$log" | tail -1 | grep -oaE "hit rate = [0-9.]+%?" | grep -oE "[0-9.]+")
  local up=$(grep -a "ubatch <= 8: hits" "$log" | tail -1 | grep -oaE "uploaded = [0-9.]+ " | grep -oE "[0-9.]+")
  local ac=$(grep -a "draft acceptance" "$log" | tail -1 | grep -oaE "acceptance = [0-9.]+" | grep -oE "[0-9.]+")
  local ml=$(grep -a "draft acceptance" "$log" | tail -1 | grep -oaE "mean len =  [0-9.]+" | grep -oE "[0-9.]+")
  local jt=$(awk 'NF>=6{if($3+0>m)m=$3+0}END{printf "%.1f", m/1000}' "$smp")
  local hasline=$(grep -qa "draft-mtp" "$log" && echo y || echo n)
  local note=arm-mismatch
  if [ "$arm" = mtp-n2 ] && [ "$hasline" = y ]; then note=ok; fi
  if [ "$arm" = nomtp ] && [ "$hasline" = n ]; then note=ok; fi
  echo "$rep,$arm,$rc,${hit:-},${up:-},${pp:-},${tg:-},${ac:-},${ml:-},${jt:-},$note" | tee -a "$CSV"
}

for rep in $(seq 1 $REPS); do
  if [ $((rep % 2)) -eq 1 ]; then run_one $rep nomtp; run_one $rep mtp-n2;
  else run_one $rep mtp-n2; run_one $rep nomtp; fi
done
echo "done: $CSV"
