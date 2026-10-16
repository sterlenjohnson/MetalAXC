#!/usr/bin/env bash
# Where does the long-context KV cache actually land, and what does the wall look like?
#
# OLMoE: 16 layers x 16 KV heads x 128 x 2 (K,V) x 2 B = 128 KiB/token at f16.
#   16k f16 = 2048 MiB KV + 4014 MiB model = 6062 MiB  -> fits in ~7126 MiB usable (8176 - 1050 desktop, default GPU mode; ~7.7 GiB after the mode switch)
#   16k q8  = ~1088 MiB KV + 4014 MiB model = ~5100 MiB -> fits
# Both 16k rows should fit. The bimodal 16k runs in earlier sweeps were thermal (GPU at 95-98 C), not a
# fit failure. Sample VRAM and GTT during the run to see whether it spills, and whether the spread is thermal.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
M="${M:-$HOME/models/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf}"
D="$GPU_DEV"
vram() { echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))"; }
gtt()  { echo "$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
temp() { hw temp1_input | awk '{print int($1/1000)}'; }

rate() { awk -F'|' -v t="$2" '/±/ { n=$(NF-2); gsub(/^ +| +$/,"",n); if (n == t) { c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c; exit } }' "$1"; }
mkdir -p "$HOME/lin_work"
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
  local r; r=$(rate "$HOME/lin_work/.wall_$label.log" "tg64 @ d$d")
  echo "  peak:   vram=$peak_v MiB gtt=$peak_g MiB temp=${peak_t} C   decode=${r:-FAIL}"
  echo "  after:  vram=$(vram) MiB gtt=$(gtt) MiB temp=$(temp) C"
}

sample 16k-f16 16384 1 f16
sample 16k-q8  16384 1 q8_0
sample 8k-f16   8192 1 f16
sample 16k-f16-cold 16384 0 f16
echo "WALL DIAG DONE"
