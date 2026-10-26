#!/usr/bin/env bash
# Event 57's harness: prefill ubatch sweep at the 32k depth with the shipped ladder
# config (arena 640, ncm 26).  Prefill is upload-DMA-bound (pcie_prefill_35b.csv:
# 5900.9 kiB/token at ub 1024 = 86% of the pinned ceiling); the upload union per batch
# grows sublinearly with ub, so bytes/token should fall and prefill should rise.
# The Event 14/16 grid mapped the wall at 128k (ub 1024 died at arena >= 896); the
# 32k point with arena 640 is unmeasured.  Arms = -ub = -b (Law 2: prefill ubatch must
# equal decode ubatch; the Event 13 dynamic-path collapse is the caution).  ub 8192 is
# the wall probe: a run that cannot start answers the space question in the rc column.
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
UBS=${UBS:-"1024 2048 3072 8192"}
CTX=${CTX:-131072}
AR=${AR:-640}
REPS=${REPS:-2}
JCT_MAX=${JCT_MAX:-100}
CSV=${CSV:-$HERE/data/ub_prefill_32k.csv}
[ -s "$CSV" ] || echo "rep,ub,rc,prefill_tok_s,decode_tok_s,vram_peak_mib,jct_peak_c,note" > "$CSV"

run_one() {
  local rep=$1 ub=$2
  gpu_cool_to 62
  for i in $(seq 1 100); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=66 && e<=63)}'; then break; fi
    sleep 5
  done
  local log=/tmp/opencode/ubprefill.$ub.$rep.log smp=/tmp/opencode/ubprefill.$ub.$rep.smp
  : > "$smp"
  ( while :; do
      echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
      sleep 1
    done ) 2>/dev/null &
  local sp=$!
  timeout 2400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c "$CTX" -n 16 \
    --temp 0 --ignore-eos -t 8 -b "$ub" -ub "$ub" --n-cpu-moe 26 --load-mode none \
    --moe-cache-mib "$AR" -f "$P/prompts/p31000.txt" --no-display-prompt -no-cnv -v \
    > "$log" 2>&1 &
  local bp=$!
  bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 &
  local wp=$!
  wait "$bp"; local rc=$?
  kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local pp=$(grep -a "prompt eval time" "$log" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local tg=$(grep -a "eval time" "$log" | grep -av "prompt eval" | grep -oaE ", *[0-9.]+ tokens per second" | head -1 | grep -oE "[0-9.]+")
  local vr=$(grep -a "max used" "$log" | tail -1 | grep -oaE "[0-9.]+ MiB" | head -1 | grep -oE "[0-9.]+")
  local jt=$(awk 'NF>=6{if($3+0>m)m=$3+0}END{printf "%.1f", m/1000}' "$smp")
  local note=ok; [ "$rc" = 0 ] || note=start-fail
  echo "$rep,$ub,${rc},${pp:-},${tg:-},${vr:-},${jt:-},$note" | tee -a "$CSV"
}

for rep in $(seq 1 $REPS); do
  if [ $((rep % 2)) -eq 1 ]; then order="$UBS"; else order=$(echo "$UBS" | tr ' ' '\n' | tac | tr '\n' ' '); fi
  for ub in $order; do run_one "$rep" "$ub"; done
done
echo "done: $CSV"
