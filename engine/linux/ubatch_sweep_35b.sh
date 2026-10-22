#!/usr/bin/env bash
# The ubatch x arena grid for the 35B at 128k context.
#
# Prefill scales almost linearly with -ub, but the compute buffer grows with the
# ubatch, so the expert arena has to shrink to keep it inside VRAM, and past a
# boundary the run does not start at all ("Not enough memory for command
# submission").  The grid maps both the gain and the wall.
#
# Caps: the daemon's mode decides the dGPU cap (ceil35 / ceil40 / ceil45) and
# the CPU floor; the junction watchdog stops a run that saturates the card.
# Rules: AC, lid open, one process, cooled to edge <= 65 C and junction <= 68 C
# before each run.
#
#   ubatch_sweep_35b.sh [reps]
set -u
S=$HOME/lin_work/arena_ctx
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
REPS=${1:-2}
JCT_MAX=${JCT_MAX:-100}
PROMPT=${PROMPT:-$S/prompts/p2000.txt}

echo "vulkan index $(amd_vulkan_index)  bin sha $(sha256sum "$BIN" | cut -c1-12)"
echo "dGPU cap $(cat "$GPU_DEV"/device/hwmon/hwmon6/power1_cap 2>/dev/null)"

for pair in "512 1024" "512 896" "768 768" "1024 768" "1024 640" \
            "1024 896" "1024 1152" "1280 640" "1280 512" "1536 512"; do
  set -- $pair; UB=$1; AR=$2
  echo "######## ub=$UB arena=$AR"
  for rep in $(seq 1 "$REPS"); do
    gpu_cool_to 65
    for i in $(seq 1 80); do
      j=$(gpu_junction_c); e=$(gpu_edge_c)
      if awk -v j="$j" -v e="$e" 'BEGIN{exit !(j<=68 && e<=65)}'; then break; fi
      sleep 5
    done
    tag="ub${UB}.ar${AR}.r${rep}"
    log="/tmp/opencode/$tag.log"; smp="/tmp/opencode/$tag.smp"; : > "$smp"
    ( while :; do
        echo "$(date +%s) $(hw temp2_input) $(hw temp3_input) $(hw freq1_input) $(awk -F: '/cpu MHz/{print $2; exit}' /proc/cpuinfo) $(hw power1_average 2>/dev/null)" >> "$smp"
        sleep 1
      done ) 2>/dev/null &
    sp=$!
    timeout 1200 "$BIN" -m "$M" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -n 128 \
        --temp 0 --ignore-eos -t 8 -b "$UB" -ub "$UB" --n-cpu-moe 26 --load-mode none \
        --moe-cache-mib "$AR" -f "$PROMPT" --no-display-prompt -no-cnv -v \
        > "$log" 2>&1 &
    bp=$!
    bash "$HERE/junction_watch.sh" "$bp" "$JCT_MAX" 2 & wp=$!
    wait "$bp"; rc=$?
    kill "$wp" 2>/dev/null; kill $sp 2>/dev/null; wait $sp 2>/dev/null
    if [ $rc -ne 0 ]; then
      echo "  $tag rc=$rc FAILED: $(grep -m1 -oiE 'not enough memory[^|]*|failed to allocate[^|]*|out of memory|device lost|assertion[^|]*' "$log" | head -1)"
      break
    fi
    pp=$(grep -oE '[0-9.]+ tokens per second' "$log" | head -1)
    tg=$(grep -E ' runs ' "$log" | grep -oE '[0-9.]+ tokens per second' | head -1)
    hit=$(grep -oE 'hit rate = [0-9.]+%' "$log" | head -1)
    jct=$(awk 'BEGIN{m=0}{if($2>m)m=$2} END{printf "%.0f", m/1000}' "$smp")
    echo "  $tag  pp=$pp tg=$tg  $hit  jct=$jct C"
  done
done
