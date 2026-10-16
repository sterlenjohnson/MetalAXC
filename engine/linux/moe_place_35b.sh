#!/usr/bin/env bash
# 35B MoE: find the fastest decode on this box, one variable at a time.
#
# The 35B is 14.07 GB and the card has ~6.7 GB usable (8.18 minus the ~1.4 GB desktop tax), so a large
# part of the experts has to live in host RAM. Two things then decide decode speed:
#   1. how many CPU threads run the offloaded expert matmuls (the comparison runs used -t 2 to match
#      the macOS protocol; that is not the fastest setting for a model with half its experts on CPU);
#   2. how many expert layers are resident (--n-cpu-moe N).
# Then a quantized KV cache (which needs FA) can buy one more resident layer.
set -u
B="${B:-$HOME/llama.cpp/build-vulkan/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
OUT="${OUT:-$HOME/lin_work/moe35_sweep.csv}"
[ -s "$OUT" ] || echo "kind,n_cpu_moe,threads,fa,kv,pp512,tg64,model_mib,kv_mib,compute_mib" > "$OUT"

cool() { local i t; for i in $(seq 1 12); do t=$(cat /sys/class/hwmon/hwmon3/temp1_input 2>/dev/null | awk '{print int($1/1000)}'); [ -z "$t" ] && return; [ "$t" -le 80 ] && return; sleep 5; done; }
rate() { grep '±' "$1" | sed -n "$2p" | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}'; }
mib() { grep -oE "$1 buffer size = [0-9.]+ MiB" "$2" | tail -1 | grep -oE '[0-9.]+' || echo ""; }

run() { # kind n threads fa kv...
  local kind="$1" n="$2" th="$3" fa="$4" kv="$5"; shift 5
  cool
  local log="$HOME/lin_work/.moe35_$kind.$n.$th.$fa.$kv.log"
  timeout 3600 "$B" -m "$M" -ngl 99 -t "$th" -b 512 -ub 512 -r 1 \
        --n-cpu-moe "$n" -fa "$fa" "$@" -p 512 -n 64 > "$log" 2>&1
  local pp tg
  pp=$(rate "$log" 1); tg=$(rate "$log" 2)
  printf '  %-9s n=%-3s t=%-3s fa=%s kv=%-4s pp512=%-8s tg64=%-8s model=%-8s kv=%-7s compute=%s\n' \
     "$kind" "$n" "$th" "$fa" "$kv" "${pp:-FAIL}" "${tg:-FAIL}" "$(mib Vulkan0 "$log")" "$(mib 'Vulkan0 KV' "$log")" "$(mib 'Vulkan0 compute' "$log")"
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$kind" "$n" "$th" "$fa" "$kv" "${pp:-}" "${tg:-}" \
     "$(mib Vulkan0 "$log")" "$(mib 'Vulkan0 KV' "$log")" "$(mib 'Vulkan0 compute' "$log")" >> "$OUT"
}

KVARGS=(-ctk q8_0 -ctv q8_0)
echo "=== 1. CPU threads for the offloaded experts (n-cpu-moe 20, -fa 1 q8) ==="
for th in 2 4 6 8 12 16; do run threads 20 "$th" 1 q8_0 "${KVARGS[@]}"; done

echo "=== 2. expert placement at the best thread count (see above) ==="
for n in 28 24 20 16 12 8 4; do run place "$n" 8 1 q8_0 "${KVARGS[@]}"; done

echo "=== 3. KV type at the best placement ==="
run kv 20 8 1 f16
run kv 20 8 0 f16
echo "MOE35 SWEEP DONE"
