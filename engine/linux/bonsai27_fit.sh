#!/usr/bin/env bash
# Bonsai 27B: stop the spill.
#
# 7.06 GiB dense model into ~7.7 GiB usable, so it is right at the wall: the first run peaked at
# 8072 MiB of 8176 *and* spilled ~510 MiB into GTT. The cache is not the problem (only 16 of 64
# layers are full attention -> 64 KiB/token), so the overflow is the compute/scratch buffers, which
# scale with -ub. Shrink -ub, or pull a layer off the GPU, and see which gets the model fully resident.
set -u
B="${B:-$HOME/llama.cpp/build-vulkan/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Ternary-Bonsai-27B-Q2_g64.gguf}"
OUT="${OUT:-$HOME/lin_work/bonsai27_fit.csv}"
D=/sys/class/drm/card2/device
[ -s "$OUT" ] || echo "label,ngl,ub,fa,kv,pp512,tg128,vram_peak,gtt_peak" > "$OUT"
vram() { echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))"; }
gtt()  { echo "$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
temp() { cat /sys/class/hwmon/hwmon3/temp1_input 2>/dev/null | awk '{print int($1/1000)}'; }
cool() { local i t; for i in $(seq 1 24); do t=$(temp); [ -z "$t" ] && return; [ "$t" -le 75 ] && return; sleep 5; done; }
rate() { grep '±' "$1" | sed -n "$2p" | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}'; }

run() { # label ngl ub fa kv
  local label="$1" ngl="$2" ub="$3" fa="$4" kv="$5"
  cool
  local extra=(); [ "$kv" = q8_0 ] && extra=(-ctk q8_0 -ctv q8_0)
  local log="$HOME/lin_work/.b27f_$label.log"
  "$B" -m "$M" -ngl "$ngl" -t 2 -b 512 -ub "$ub" -r 1 -p 512 -n 128 -fa "$fa" "${extra[@]}" > "$log" 2>&1 &
  local pid=$! pv=0 pg=0 v g
  while kill -0 $pid 2>/dev/null; do
    v=$(vram); g=$(gtt)
    [ "$v" -gt "$pv" ] && pv=$v
    [ "$g" -gt "$pg" ] && pg=$g
    sleep 1
  done
  wait $pid
  local pp tg; pp=$(rate "$log" 1); tg=$(rate "$log" 2)
  printf '  %-16s ngl=%-3s ub=%-4s fa=%s kv=%-4s pp512=%-8s tg128=%-8s vram=%s gtt=%s\n' \
     "$label" "$ngl" "$ub" "$fa" "$kv" "${pp:-FAIL}" "${tg:-FAIL}" "$pv" "$pg"
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$label" "$ngl" "$ub" "$fa" "$kv" "${pp:-}" "${tg:-}" "$pv" "$pg" >> "$OUT"
}

echo "=== Bonsai 27B fit tuning (usable VRAM ~7.7 GiB) ==="
run ub512      99 512  0 f16
run ub256      99 256  0 f16
run ub128      99 128  0 f16
run ub128-ngl62 62 128 0 f16
run ub128-fa1q8 99 128 1 q8_0
echo "BONSAI27 FIT DONE"
