#!/usr/bin/env bash
# Where does the long-context KV cache actually land, and what does the wall look like?
#
# OLMoE: 16 layers, 16 KV heads, head_dim 128, f16 cache -> 256 KiB/token.
#   16k f16 = 4096 MiB KV + 4014 MiB model = 8110 MiB  vs ~7126 MiB usable (8176 - 1050 desktop)
#   16k q8  = 2048 MiB KV + 4014 MiB model = 6062 MiB  -> fits
# So the 16k f16 row should not fit, yet the earlier sweeps ran it. Sample VRAM and GTT during the
# run to see whether it spills, and whether the run-to-run spread is thermal or allocation.
set -u
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
B="$HOME/llama.cpp/build-vulkan/bin/llama-bench"
M="${M:-$HOME/models/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf}"
D=/sys/class/drm/card2/device
vram() { echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))"; }
gtt()  { echo "$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
temp() { cat /sys/class/hwmon/hwmon3/temp1_input 2>/dev/null | awk '{print int($1/1000)}'; }

sample() { # label depth fa kv...
  local label="$1" d="$2" fa="$3" kv="$4"; shift 4
  local extra=(); [ "$kv" = q8_0 ] && extra=(-ctk q8_0 -ctv q8_0)
  echo "=== $label: depth=$d fa=$fa kv=$kv ==="
  echo "  before: vram=$(vram) MiB gtt=$(gtt) MiB temp=$(temp) C"
  "$B" -m "$M" -ngl 99 -t 2 -b 512 -ub 512 -r 1 -p 0 -n 64 -d "$d" -fa "$fa" "${extra[@]}" \
      > "$HOME/lin_work/.wall_$label.log" 2>&1 &
  local pid=$! peak_v=0 peak_g=0 peak_t=0 v g t
  while kill -0 $pid 2>/dev/null; do
    v=$(vram); g=$(gtt); t=$(temp 2>/dev/null || echo 0)
    [ "$v" -gt "$peak_v" ] && peak_v=$v
    [ "$g" -gt "$peak_g" ] && peak_g=$g
    [ "$t" -gt "$peak_t" ] && peak_t=$t
    sleep 1
  done
  wait $pid
  local r; r=$(grep '±' "$HOME/lin_work/.wall_$label.log" | tail -1 | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}')
  echo "  peak:   vram=$peak_v MiB gtt=$peak_g MiB temp=${peak_t} C   decode=${r:-FAIL}"
  echo "  after:  vram=$(vram) MiB gtt=$(gtt) MiB temp=$(temp) C"
}

sample 16k-f16 16384 1 f16
sample 16k-q8  16384 1 q8_0
sample 8k-f16   8192 1 f16
sample 16k-f16-cold 16384 0 f16
echo "WALL DIAG DONE"
