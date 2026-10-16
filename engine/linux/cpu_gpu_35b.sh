#!/usr/bin/env bash
# Where does 35B decode time actually go: GPU or host CPU?
#
# --n-cpu-moe 20 puts half the expert tensors in host RAM, and those matmuls run on the CPU. If the
# CPU is a large share, the lever is expert placement / threads; if it is small, the lever is the
# Vulkan expert GEMV instead. Sample both sides for one 35B decode run.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
NCM="${NCM:-20}"; T="${T:-2}"; D="${D:-8}"
D2="$GPU_DEV"

mkdir -p "$HOME/lin_work"
echo "=== 35B decode, --n-cpu-moe $NCM -t $T, sampling CPU time vs GPU busy ==="
# decode at depth $D (default 8): -p 512 -n 256 so the decode phase is long enough to sample
"$B" -m "$M" -ngl 99 -t "$T" -b 512 -ub 512 -r 1 --n-cpu-moe "$NCM" -fa 1 \
     -ctk q8_0 -ctv q8_0 -p 512 -n 256 -d "$D" > "$HOME/lin_work/.cpu_gpu.log" 2>&1 &
pid=$!

# wait for the model to load and the first graph to run
for i in $(seq 1 120); do
  if grep -q 'build:' "$HOME/lin_work/.cpu_gpu.log" 2>/dev/null; then break; fi
  sleep 2
done
echo "  (log tail before sampling:)"; grep -E 'llama_|load|offload' "$HOME/lin_work/.cpu_gpu.log" | tail -3

cpu_prev=0; t_prev=$(date +%s%N); n=0
while kill -0 $pid 2>/dev/null; do
  # CPU time of the benchmark process tree
  cpu_now=0
  for p in $(pgrep -P $pid 2>/dev/null) $pid; do
    [ -r /proc/$p/stat ] || continue
    read -r _ _ _ _ _ _ _ _ _ _ _ _ _ ut st _ < /proc/$p/stat 2>/dev/null || continue
    cpu_now=$(( cpu_now + ut + st ))
  done
  t_now=$(date +%s%N)
  busy=$(cat $D2/gpu_busy_percent 2>/dev/null || echo 0)
  sclk=$(gpu_sclk_mhz)   # freq1_input from hwmon, Hz -> MHz
  [ -n "$sclk" ] || sclk=$(awk '/[0-9] *[Mm][Hh][Zz] *\*/ { match($0, /[0-9]+ *[Mm][Hh][Zz]/); t=substr($0,RSTART,RLENGTH); gsub(/[^0-9]/,"",t); print t; exit }' "$D2/pp_dpm_sclk" 2>/dev/null)   # the line marked *
  if [ "$cpu_now" -gt 0 ]; then
    dt_ms=$(( (t_now - t_prev) / 1000000 )); dcpu=$(( cpu_now - cpu_prev ))
    # %CPU across all cores = cpu ticks (10ms) / wall ms
    pcpu=$(( dcpu * 10 * 100 / (dt_ms > 0 ? dt_ms : 1) ))
    printf '  cpu=%3s%%  gpu_busy=%s%%  sclk=%sMHz\n' "$pcpu" "$busy" "$sclk"
    cpu_prev=$cpu_now; n=$((n+1))
  fi
  t_prev=$t_now
  [ "$n" -ge 20 ] && break
  sleep 1
done
wait $pid
grep '±' "$HOME/lin_work/.cpu_gpu.log" | sed 's/^/  /'
echo "CPU/GPU BALANCE DONE"
