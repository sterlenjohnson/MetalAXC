#!/usr/bin/env bash
# 35B: does the CPU thread count actually change decode speed, or was that thermal ordering?
#
# The first pass ran t=2 then t=4 then t=6 then t=8 back-to-back and looked monotonic (11.18, 9.16,
# 10.60, 8.76). But each run is hotter than the last and this GPU sags hard at 95 C, so that ordering
# is not evidence. This interleaves the configurations across repetitions and waits for cooldown.
set -u
B="${B:-$HOME/llama.cpp/build-vulkan/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
OUT="${OUT:-$HOME/lin_work/threads35.csv}"
REPS="${REPS:-3}"
D=/sys/class/drm/card2/device
[ -s "$OUT" ] || echo "rep,threads,pp512,tg64,temp_c,vram_before_mib,gtt_before_mib" > "$OUT"

temp() { cat /sys/class/hwmon/hwmon3/temp1_input 2>/dev/null | awk '{print int($1/1000)}'; }
vram() { echo "$(( $(cat $D/mem_info_vram_used)/1024/1024 ))"; }
gtt()  { echo "$(( $(cat $D/mem_info_gtt_used)/1024/1024 ))"; }
cool() { local i t; for i in $(seq 1 24); do t=$(temp); [ -z "$t" ] && return; [ "$t" -le 72 ] && return; sleep 5; done; }
rate() { grep '±' "$1" | sed -n "$2p" | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}'; }

echo "=== 35B threads, interleaved x$REPS (n-cpu-moe 20, -fa 1 q8 KV) ==="
for rep in $(seq 1 "$REPS"); do
  for t in 2 4 8; do
    cool
    local_before=$(temp); vram_before=$(vram); gtt_before=$(gtt)
    log="$HOME/lin_work/.th35.$rep.$t.log"
    timeout 3600 "$B" -m "$M" -ngl 99 -t "$t" -b 512 -ub 512 -r 1 \
          --n-cpu-moe 20 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 > "$log" 2>&1
    pp=$(rate "$log" 1); tg=$(rate "$log" 2)
    printf '  rep%s t=%-2s (start %s C, vram %s MiB, gtt %s MiB) pp512=%-8s tg64=%-8s\n' \
      "$rep" "$t" "${local_before:-?}" "$vram_before" "$gtt_before" "${pp:-FAIL}" "${tg:-FAIL}"
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$rep" "$t" "${pp:-}" "${tg:-}" "${local_before:-}" "$vram_before" "$gtt_before" >> "$OUT"
  done
done
echo "THREADS DONE"
