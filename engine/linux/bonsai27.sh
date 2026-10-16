#!/usr/bin/env bash
# Ternary Bonsai 27B on RADV.
#
# The Prism "PQ2_0" file packs one f16 scale per 128 weights (17 B/64-block average) and only loads
# on PrismML's fork. Upstream llama.cpp supports the g64 pack instead (18 B/64-block, QK2_0=64,
# ggml-common.h:187), which is Ternary-Bonsai-27B-Q2_g64.gguf. Using the upstream pack means this
# runs on the patched upstream build, with the p021 fix and the placement fix intact.
#
# macOS reference for this model: pp512 4.00 / tg128 10.58 (engine/RESULTS.md).
set -u
B="${B:-$HOME/llama.cpp/build-vulkan/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Ternary-Bonsai-27B-Q2_g64.gguf}"
OUT="${OUT:-$HOME/lin_work/bonsai27.csv}"
[ -s "$OUT" ] || echo "config,fa,kv,pp512,tg128,vram_peak_mib,gtt_peak_mib" > "$OUT"
D=/sys/class/drm/card2/device
vram() { echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))"; }
gtt()  { echo "$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
temp() { cat /sys/class/hwmon/hwmon3/temp1_input 2>/dev/null | awk '{print int($1/1000)}'; }
cool() { local i t; for i in $(seq 1 24); do t=$(temp); [ -z "$t" ] && return; [ "$t" -le 75 ] && return; sleep 5; done; }
rate() { grep '±' "$1" | sed -n "$2p" | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}'; }

run() { # label fa kv extra...
  local label="$1" fa="$2" kv="$3"; shift 3
  cool
  local extra=(); [ "$kv" = q8_0 ] && extra=(-ctk q8_0 -ctv q8_0)
  local log="$HOME/lin_work/.b27_$label.log"
  "$B" -m "$M" -ngl 99 -t 2 -b 512 -ub 512 -r 1 -p 512 -n 128 -fa "$fa" "${extra[@]}" "$@" > "$log" 2>&1 &
  local pid=$! pv=0 pg=0 v g
  while kill -0 $pid 2>/dev/null; do
    v=$(vram); g=$(gtt)
    [ "$v" -gt "$pv" ] && pv=$v
    [ "$g" -gt "$pg" ] && pg=$g
    sleep 1
  done
  wait $pid
  local pp tg
  pp=$(rate "$log" 1); tg=$(rate "$log" 2)
  if [ -z "${pp:-}" ]; then
    printf '  %-18s FAILED TO RUN -- %s\n' "$label" "$(grep -iE 'error|fail|unknown|not supported' "$log" | head -1)"
  else
    printf '  %-18s fa=%s kv=%-4s pp512=%-8s tg128=%-8s vram_peak=%s gtt_peak=%s\n' \
       "$label" "$fa" "$kv" "$pp" "$tg" "$pv" "$pg"
  fi
  printf '%s,%s,%s,%s,%s,%s,%s\n' "$label" "$fa" "$kv" "${pp:-}" "${tg:-}" "$pv" "$pg" >> "$OUT"
}

echo "=== Ternary Bonsai 27B Q2_0 (g64) ==="
echo "--- macOS reference: pp512 4.00 / tg128 10.58 ---"
run protocol-fa0   0 f16
run tuned-fa1-q8   1 q8_0
echo "BONSAI27 DONE"
