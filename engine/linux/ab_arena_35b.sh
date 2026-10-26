#!/usr/bin/env bash
# Event 60's harness: arena-size ladder at 32k on the plain SLRU (no profile).
# Event 14 measured the hits side at 128k (59.5% at 640, 62.6% at 768, Event 28's
# curve to 68.6% at 1024, saturating at 1152); the token channel at 32k is the
# unpriced byte-side lever: each hit is zero upload and the decode is upload-bound.
# Arms are --moe-cache-mib values; proof is the cache init line budget = N.0 MiB
# (inverse-checked: a log whose budget does not match its arm is arm-mismatch).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
exec 200>/tmp/opencode/gpu.lock
flock -x 200
idx=$(amd_vulkan_index); [ -n "$idx" ] && export GGML_VK_VISIBLE_DEVICES="$idx"

BIN=${BIN:-$HOME/llama.cpp/build-vulkan/bin/llama-completion}
KVTYPE=${KVTYPE:-q4_0}
LOGTAG=${LOGTAG:-arena}
M=${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
P=$HOME/lin_work/arena_ctx
PROMPT=${PROMPT:-p31000}
CTX=${CTX:-131072}
UB=${UB:-1024}
ARMS=${ARMS:-"640 768 1024"}
REPS=${REPS:-2}
JCT_MAX=${JCT_MAX:-100}
CSV=${CSV:-$HERE/data/arena_ladder_32k.csv}
[ -s "$CSV" ] || echo "rep,arena,rc,hit_rate_pct,uploaded_mib,prefill_tok_s,decode_tok_s,jct_peak_c,note" > "$CSV"

run_one() {
  local rep=$1 ar=$2
  gpu_cool_to 62
  for i in $(seq 1 100); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=66 && e<=63)}'; then break; fi
    sleep 5
  done
  local log=/tmp/opencode/${LOGTAG}.$ar.${CTX}.$rep.log smp=/tmp/opencode/${LOGTAG}.$ar.${CTX}.$rep.smp
  : > "$smp"
  ( while :; do
      echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
      sleep 1
    done ) 2>/dev/null &
  local sp=$!
  LLAMA_MOE_CACHE_STATS_WINDOW=64 \
    timeout 3600 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk "$KVTYPE" -ctv "${KVTYPEV:-$KVTYPE}" -c "$CTX" -n 128 \
      --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$ar" -f "$P/prompts/$PROMPT.txt" --no-display-prompt -no-cnv -v \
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
  local jt=$(awk 'NF>=6{if($3+0>m)m=$3+0}END{printf "%.1f", m/1000}' "$smp")
  local bud=$(grep -a "llama_moe_cache: budget" "$log" | head -1 | grep -oaE "budget = [0-9.]+" | grep -oE "[0-9.]+")
  local note=arm-mismatch
  awk -v b="$bud" -v a="$ar" 'BEGIN{exit !(b+0==a+0 && b!="")}' && note=ok
  echo "$rep,$ar,$rc,${hit:-},${up:-},${pp:-},${tg:-},${jt:-},$note" | tee -a "$CSV"
}

for rep in $(seq 1 $REPS); do
  if [ $((rep % 2)) -eq 1 ]; then order="$ARMS"; else order=$(echo "$ARMS" | tr ' ' '\n' | tac | tr '\n' ' '); fi
  for ar in $order; do run_one "$rep" "$ar"; done
done
echo "done: $CSV"
