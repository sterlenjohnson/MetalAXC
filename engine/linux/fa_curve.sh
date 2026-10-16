#!/usr/bin/env bash
# Which decode path wins with context on RADV: non-FA (p021, now fixed) or FA?
# Same protocol as the crash curve. FA is the only path that also allows a quantized V cache.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
OUT="$HOME/lin_work/fa_curve_linux.csv"
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "model,config,depth,rate_tok_s" > "$OUT"
M="${M:-OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf}"
DEPTHS=(512 2048 4096 8192 16384)
rate() { awk -F'|' -v t="$2" '/±/ { n=$(NF-2); gsub(/^ +| +$/,"",n); if (n == t) { c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c; exit } }' "$1"; }
gpu() { local D="$GPU_DEV"; echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))/$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
cool() { local i t; for i in $(seq 1 12); do t=$(hw temp1_input | awk '{print int($1/1000)}'); [ -z "$t" ] && return; [ "$t" -le "$COOL_C" ] && return; sleep 5; done; }

run() { # config depth extra-args...
  local cfg="$1" d="$2"; shift 2
  cool
  local log="$HOME/lin_work/.fa_$cfg.$d.log"
  timeout 1800 "$B" -m "$HOME/models/$M" -ngl 99 -t 2 -b 512 -ub 512 -r 1 -p 0 -n 64 -d "$d" "$@" > "$log" 2>&1
  local r; r=$(rate "$log" "tg64 @ d$d")
  printf '  %-12s d=%-6s decode=%-8s %s\n' "$cfg" "$d" "${r:-FAIL}" "$(gpu)"
  printf '"%s","%s",%s,"%s"\n' "$(basename "$M")" "$cfg" "$d" "${r:-}" >> "$OUT"
}

for d in "${DEPTHS[@]}"; do
  run fa0-f16 "$d" -fa 0
  run fa1-f16 "$d" -fa 1
  run fa1-q8 "$d" -fa 1 -ctk q8_0 -ctv q8_0
done
echo "FA CURVE DONE"
