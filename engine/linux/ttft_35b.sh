#!/usr/bin/env bash
# TTFT on the 35B: how fast can it eat a real prompt? Prefill throughput vs -ub / -b, depth 0.
#
# llama-bench resets the cache between the pp and tg phases, so -p measures a cold prompt (the TTFT
# case). The comparison run used -b 512 -ub 512 for protocol parity; for a MoE with half its experts
# on the CPU the batch/ub split decides how well those matmuls amortise.
set -u
B="${B:-$HOME/llama.cpp/build-vulkan/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
T="${T:-8}"
OUT="${OUT:-$HOME/lin_work/ttft35.csv}"
[ -s "$OUT" ] || echo "prompt,ub,fa,n_cpu_moe,pp_tok_s,ttft_s" > "$OUT"

cool() { local i t; for i in $(seq 1 12); do t=$(cat /sys/class/hwmon/hwmon3/temp1_input 2>/dev/null | awk '{print int($1/1000)}'); [ -z "$t" ] && return; [ "$t" -le 80 ] && return; sleep 5; done; }
pp() { grep '±' "$1" | sed -n '1p' | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}'; }

run() { # prompt ub fa
  local p="$1" ub="$2" fa="$3"
  cool
  local log="$HOME/lin_work/.ttft35.$p.$ub.$fa.log"
  timeout 3600 "$B" -m "$M" -ngl 99 -t "$T" -b 512 -ub "$ub" -r 1 \
        --n-cpu-moe 20 -fa "$fa" -p "$p" -n 32 > "$log" 2>&1
  local r; r=$(pp "$log")
  local ttft; ttft=$(awk -v p="$p" -v r="${r:-0}" 'BEGIN{ if (r+0>0) printf "%.1f", p/r; else print "" }')
  printf '  prompt=%-6s ub=%-5s fa=%s  prefill=%-9s TTFT=%ss\n' "$p" "$ub" "$fa" "${r:-FAIL}" "${ttft:-FAIL}"
  printf '%s,%s,%s,20,%s,%s\n' "$p" "$ub" "$fa" "${r:-}" "${ttft:-}" >> "$OUT"
}

echo "=== 35B TTFT: prefill vs -ub (t=$T, --n-cpu-moe 20, fa 1) ==="
for ub in 512 1024 2048 4096; do run 2048 "$ub" 1; done
echo "=== short prompt for reference ==="
run 512 1024 1
echo "=== fa 0 at the best-looking ub ==="
run 2048 1024 0
echo "TTFT DONE"
