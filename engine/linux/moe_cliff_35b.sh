#!/usr/bin/env bash
# 35B: find the VRAM cliff. With --n-cpu-moe N, the GPU is asked to hold (40-N) layers of expert
# tensors. Past the point where that stops fitting, RADV overcommits into GTT and every expert read
# crosses PCIe -- so *fewer* CPU layers can be slower, not faster. Sample VRAM and GTT during the run
# to see which side of the cliff each setting is on.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
OUT="${OUT:-$HOME/lin_work/cliff35.csv}"
D="$GPU_DEV"
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "n_cpu_moe,pp512,tg64,vram_peak_mib,gtt_peak_mib,vram_before_mib,temp_peak_c" > "$OUT"
vram() { echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))"; }
gtt()  { echo "$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
temp() { hw temp1_input | awk '{print int($1/1000)}'; }
cool() { local i t; for i in $(seq 1 24); do t=$(temp); [ -z "$t" ] && return; [ "$t" -le "$COOL_C" ] && return; sleep 5; done; }
rate() { awk -F'|' -v t="$2" '/±/ { n=$(NF-2); gsub(/^ +| +$/,"",n); if (n == t) { c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c; exit } }' "$1"; }

sample() { # n
  local n="$1"; cool
  local before; before=$(vram)
  local log="$HOME/lin_work/.cliff35.$n.log"
  "$B" -m "$M" -ngl 99 -t 2 -b 512 -ub 512 -r 1 --n-cpu-moe "$n" -fa 1 \
       -ctk q8_0 -ctv q8_0 -p 512 -n 64 > "$log" 2>&1 &
  local pid=$! pv=0 pg=0 pt=0 v g t
  while kill -0 $pid 2>/dev/null; do
    v=$(vram); g=$(gtt); t=$(temp 2>/dev/null || echo 0)
    [ "$v" -gt "$pv" ] && pv=$v
    [ "$g" -gt "$pg" ] && pg=$g
    [ "$t" -gt "$pt" ] && pt=$t
    sleep 1
  done
  wait $pid
  pp=$(rate "$log" pp512); tg=$(rate "$log" tg64)
  printf '  n-cpu-moe=%-3s pp512=%-8s tg64=%-8s vram_peak=%-6s gtt_peak=%-6s (before %s) temp=%s C\n' \
     "$n" "${pp:-FAIL}" "${tg:-FAIL}" "$pv" "$pg" "$before" "$pt"
  printf '%s,%s,%s,%s,%s,%s,%s\n' "$n" "${pp:-}" "${tg:-}" "$pv" "$pg" "$before" "$pt" >> "$OUT"
}

echo "=== 35B VRAM cliff (t=2, -fa 1 q8 KV, p512/n64) ==="
for n in 32 28 24 20 16 12 8; do sample "$n"; done
echo "CLIFF DONE"
