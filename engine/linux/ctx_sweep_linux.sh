#!/usr/bin/env bash
# Linux/RADV loaded-context sweep: prefill + decode-at-depth at 16k/32k/64k.
#
# Brought back from ~/lin_work; its output is data/ctx_sweep_linux.csv. Like ctx_curve_linux.sh it
# predates the p021 patch in the build (so its decode rows are upstream dispatch order) and ran with
# CPU-only fan control.
#
# Mirrors the repo's ctx_sweep.sh method:
#   prefill          : llama-bench -p L -n 0 -d 0
#   decode at depth L: llama-bench -p 0 -n 64 -d L
# "No spill": VRAM-placement fix is on, so an overflow FAILS allocation rather than
# spilling to GTT. We record peak VRAM and peak GTT and stop a model at the first
# depth that fails, so we never report a spilled number.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
OUT="${OUT:-$HOME/lin_work/ctx_sweep_linux.csv}"
MON="$HOME/lin_work/.ctx_mon"
LOG="$HOME/lin_work/.ctx_run.log"
RUN_TIMEOUT="${RUN_TIMEOUT:-3000}"
[ -s "$OUT" ] || echo "model,ctx,test,rate_tok_s,peak_vram_mib,peak_gtt_mib,status" > "$OUT"

vram() { echo $(( $(cat "$GPU_DEV/mem_info_vram_used")/1024/1024 )); }
gtt()  { echo $(( $(cat "$GPU_DEV/mem_info_gtt_used")/1024/1024 )); }
gtemp() { echo $(( $(hw temp1_input)/1000 )); }

cool() { gpu_cool_to "$COOL_C"; }

already() { grep -q "^\"$1\",$2,$3," "$OUT" 2>/dev/null; }

# bench <file> <label> <ctx> <test> <args...>
bench() {
  local file="$1" label="$2" ctx="$3" test="$4"; shift 4
  cool
  : > "$MON"
  ( while :; do echo "$(vram) $(gtt)" >> "$MON"; sleep 2; done ) 2>/dev/null &
  local mon=$!
  timeout "$RUN_TIMEOUT" "$B" -m "$HOME/models/$file" -ngl 99 -fa 0 -b 512 -ub 512 -t 2 -r 1 \
      "$@" > "$LOG" 2>&1
  local rc=$?
  kill "$mon" 2>/dev/null; wait "$mon" 2>/dev/null
  local pv pg rate status
  pv=$(awk '{if($1>m)m=$1} END{print m+0}' "$MON")
  pg=$(awk '{if($2>m)m=$2} END{print m+0}' "$MON")
  # NOTE: a depth run is labelled "tg64 @ d512"; /tg[0-9]+ *|/ misses it. Parse the t/s column.
  rate=$(grep '±' "$LOG" 2>/dev/null | tail -1 | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}')
  if [ "$rc" -eq 124 ]; then status="timeout"
  elif [ -z "$rate" ]; then status="FIT-FAIL: $(grep -iE 'error|out of|failed|alloc|unsupported' "$LOG" | head -1 | cut -c1-70 | tr ',' ';')"
  else status="ok"; fi
  printf '"%s",%s,%s,%s,%s,%s,"%s"\n' "$label" "$ctx" "$test" "${rate:-}" "$pv" "$pg" "$status" >> "$OUT"
  echo "  $label ctx=$ctx $test -> rate=${rate:-none} vram=${pv}MiB gtt=${pg}MiB : $status"
  [ "$status" = "ok" ]
}

MODELS=(
  "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf|OLMoE-1B-7B"
  "LFM2.5-8B-A1B-Q5_K_M.gguf|LFM2.5-8B-A1B"
  "ornith-1.0-9b-Q4_K_M.gguf|Ornith-9B"
  "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf|Gemma4-12B"
  "Bonsai-8B-Q1_0.gguf|Bonsai-8B"
)
DEPTHS=(16384 32768 65536)

for entry in "${MODELS[@]}"; do
  file="${entry%%|*}"; label="${entry##*|}"
  echo "=== $label ==="
  [ -f "$HOME/models/$file" ] || { echo "  missing $file"; continue; }
  for L in "${DEPTHS[@]}"; do
    ok=1
    already "$label" "$L" prefill    || { bench "$file" "$label" "$L" prefill -p "$L" -n 0 -d 0 || ok=0; }
    [ "$ok" -eq 1 ] && { already "$label" "$L" decode || { bench "$file" "$label" "$L" decode -p 0 -n 64 -d "$L" || ok=0; }; }
    if [ "$ok" -eq 0 ]; then echo "  -> $label stops at ctx=$L (does not fit / failed)"; break; fi
  done
done
echo "CTX SWEEP DONE"
