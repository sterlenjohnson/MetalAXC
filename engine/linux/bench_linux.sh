#!/usr/bin/env bash
# Prefill/decode benchmark with amdgpu telemetry, same protocol as the macOS runs in engine/RESULTS.md:
# -ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2, GPU cooled before each run, order mirrored
# (A B C D, then D C B A) so warm-up drift does not favour one model.
# Output: results/linux_bench_<stamp>.csv (one row per run) and results/env_<stamp>.txt.
set -u
SP=""
trap '[ -n "$SP" ] && kill $SP 2>/dev/null' EXIT
trap 'exit 130' INT TERM HUP
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"

BENCH="${LLAMA_BENCH:-$LLAMA_BUILD/bin/llama-bench}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
OUT="${OUT:-$HERE/results}"
mkdir -p "$OUT"
STAMP=$(date +%Y%m%dT%H%M%S)

MODELS=(
  "olmoe|OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
  "lfm8b|LFM2.5-8B-A1B-Q5_K_M.gguf"
  "lfm24b|LFM2.5-24B-A2B-UD-IQ2_XXS.gguf"
  "ornith|ornith-1.0-9b-Q4_K_M.gguf"
)

[ -x "$BENCH" ] || { echo "llama-bench not found at $BENCH (set LLAMA_BENCH)"; exit 1; }
if ! find_amd_gpu; then echo "warning: no discrete AMD GPU in sysfs; telemetry columns will be blank" >&2; fi
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
# Memory placement (REQUIRED): without this, RADV resolves the backend's preferred
# DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type to GTT (system RAM) and streams every weight over
# PCIe -> decode collapses (~171 -> 8 tok/s on OLMoE). Forces DEVICE_LOCAL = VRAM. See README.md.
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM="${GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:-1}"

{
  echo "date: $(date -Is)"; echo "kernel: $(uname -r)"
  echo "GGML_VK_VISIBLE_DEVICES=${GGML_VK_VISIBLE_DEVICES:-unset}"
  echo "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=${GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:-unset}"
  vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|driverInfo|apiVersion"
  echo "perf level: $(cat "${GPU_DEV:-/dev/null}/power_dpm_force_performance_level" 2>/dev/null)"
  echo "power cap (uW): $(hw power1_cap) min $(hw power1_cap_min) max $(hw power1_cap_max)"
  echo "llama.cpp: $(git -C "$(dirname "$BENCH")/../.." rev-parse --short HEAD 2>/dev/null)"
} > "$OUT/env_$STAMP.txt"

CSV="$OUT/linux_bench_$STAMP.csv"
echo "pass,label,model,pp512_mean_tok_s,tg128_mean_tok_s,mean_W,max_edge_C,max_junction_C,mean_sclk_MHz,mean_mclk_MHz,max_fan_rpm,mean_busy_pct" > "$CSV"

summarize() { # bench_csv samples_csv -> "pp,tg,meanW,maxEdge,maxJunction,sclk,mclk,fan,busy"
  # pp/tg are llama-bench avg_ts: already the mean over the -r 3 repetitions (stddev_ts is in the CSV too).
  python3 -I - "$1" "$2" <<'EOF'
import csv, sys, statistics as s
def num(x):
    try: return float(x)
    except Exception: return None
rows = list(csv.DictReader(open(sys.argv[1])))
pp = [float(r["avg_ts"]) for r in rows if int(r["n_prompt"]) > 0 and int(r["n_gen"]) == 0]
tg = [float(r["avg_ts"]) for r in rows if int(r["n_gen"]) > 0 and int(r["n_prompt"]) == 0]
smp = list(csv.DictReader(open(sys.argv[2])))
def col(k):
    return [v for v in (num(r.get(k)) for r in smp) if v is not None]
# Averages use only samples taken while the GPU was busy, so model loading and idle gaps do not dilute them.
busy = [r for r in smp if (num(r.get("busyPct")) or 0) >= 80] or smp
def bcol(k):
    return [v for v in (num(r.get(k)) for r in busy) if v is not None]
def mean(k):
    c = bcol(k); return "%.1f" % s.mean(c) if c else ""
def mx(k):
    c = col(k); return "%.1f" % max(c) if c else ""
print(",".join([ "%.2f" % pp[0] if pp else "", "%.2f" % tg[0] if tg else "",
                 mean("watts"), mx("edgeC"), mx("junctionC"), mean("sclkMHz"), mean("mclkMHz"), mx("fanRPM"), mean("busyPct") ]))
EOF
}

ORDER=("${MODELS[@]}")
for ((i=${#MODELS[@]}-1; i>=0; i--)); do ORDER+=("${MODELS[$i]}"); done

pass=0
for entry in "${ORDER[@]}"; do
  pass=$((pass+1)); label="${entry%%|*}"; file="${entry#*|}"
  model="$MODELS_DIR/$file"
  [ -f "$model" ] || { echo "skip $label: $model missing"; continue; }
  gpu_cool_to "$COOL_C"
  S="$OUT/samples_${STAMP}_${pass}_$label.csv"; B="$OUT/bench_${STAMP}_${pass}_$label.csv"
  echo "$GPU_SAMPLE_HEADER" > "$S"
  ( while :; do gpu_sample >> "$S"; sleep 0.5; done ) & SP=$!
  "$BENCH" -m "$model" -ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 3 -t 2 -o csv > "$B" 2> "$OUT/bench_${STAMP}_${pass}_$label.err"
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""
  line=$(summarize "$B" "$S" 2>/dev/null) || line=",,,,,,,,"
  [ -n "$line" ] || line=",,,,,,,,"
  echo "$pass,$label,$file,$line" | tee -a "$CSV"
done
echo "wrote $CSV and $OUT/env_$STAMP.txt"
