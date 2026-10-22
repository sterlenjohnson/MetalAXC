#!/usr/bin/env bash
# The depth ladder for the 35B: 2k -> 32k -> 64k -> 128k at 128k context.
#
# The prompts are the kit's: p2000 (2001 tokens), p31000 (32367), p62000
# (63094) and p124000 (126013).  Flash attention keeps prefill near-linear in
# depth, so the ladder measures what the depth actually costs: the attention
# pass, the falling host-cache hit rate, and the junction plateau.
#
#   depth_ladder_35b.sh [ub] [arena]
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
UB=${1:-1024}
AR=${2:-768}
JCT_MAX=${JCT_MAX:-100}

echo "vulkan index $(amd_vulkan_index)  bin sha $(sha256sum "$BIN" | cut -c1-12)  ub=$UB arena=$AR"

for d in "2k $S/prompts/p2000.txt" "32k $S/prompts/p31000.txt" \
         "64k $S/prompts/p62000.txt" "128k $S/prompts/p124000.txt"; do
  set -- $d
  tag="depth.$1"
  echo "######## $1  ($2)"
  gpu_cool_to 65
  for i in $(seq 1 80); do
    j=$(gpu_junction_c); e=$(gpu_edge_c)
    if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
    sleep 5
  done
  log="/tmp/opencode/$tag.log"; smp="/tmp/opencode/$tag.smp"; : > "$smp"
  ( while :; do
      echo "$(date +%s) $(awk '{print $1}' /proc/loadavg) $(hw temp2_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
      sleep 1
    done ) 2>/dev/null &
  sp=$!
  timeout 5400 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -n 128 \
      --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
      --moe-cache-mib "$AR" -f "$2" --no-display-prompt -no-cnv -v \
      > "$log" 2>&1 &
  bp=$!
  bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 & wp=$!
  wait "$bp"; rc=$?
  kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  pp=$(grep -oE '[0-9.]+ tokens per second' "$log" | head -1)
  tg=$(grep -E ' runs ' "$log" | grep -oE '[0-9.]+ tokens per second' | head -1)
  hit=$(grep -oE 'hit rate = [0-9.]+%' "$log" | head -1)
  jct=$(awk 'BEGIN{m=0}{if($3>m)m=$3} END{printf "%.0f", m/1000}' "$smp")
  echo "  $tag rc=$rc  pp=$pp tg=$tg  $hit  jct=$jct C"
done
