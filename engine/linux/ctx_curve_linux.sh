#!/usr/bin/env bash
# Linux/RADV context curve for the "context speed crash" comparison vs macOS.
#
# Brought back from ~/lin_work; its output is data/ctx_curve_linux.csv. Because it rewrites the whole
# CSV and skips rows that already exist, run it with OUT= pointing at a scratch file if you only want
# new rows. The committed run predates the p021 patch in the build, so its `f16` decode column is
# *upstream* dispatch order and is several times slow at depth; the chart's f16 decode series come
# from data/p021_ab.csv instead (f16 prefill and peak VRAM here are unaffected). It also ran with
# CPU-only fan control and the desktop holding ~1.4 GB, and cooled to 80 C, so its decode numbers are
# not comparable to a post-switch, post-fan run.
#
# Two configs per model, depths ascending, stop at the first depth that does not fit:
#   f16 : -fa 0                      (the repo's standing protocol)
#   q8  : -fa 1 -ctk q8_0 -ctv q8_0  (quantized V REQUIRES FA; the only way past the wall)
# prefill     : llama-bench -p L -n 0
# decode@depth: llama-bench -p 0 -n 64 -d L
# Placement fix on, so an overflow fails allocation instead of silently spilling to GTT.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
OUT="${OUT:-$HOME/lin_work/ctx_curve_linux.csv}"
MON="$HOME/lin_work/.curve_mon"
LOG="$HOME/lin_work/.curve_run.log"
RUN_TIMEOUT="${RUN_TIMEOUT:-2400}"
[ -s "$OUT" ] || echo "model,config,ctx,test,rate_tok_s,peak_vram_mib,peak_gtt_mib,status" > "$OUT"

vram() { echo $(( $(cat "$GPU_DEV/mem_info_vram_used")/1024/1024 )); }
gtt()  { echo $(( $(cat "$GPU_DEV/mem_info_gtt_used")/1024/1024 )); }
gtemp() { hw temp1_input | awk '{print int($1/1000)}'; }

cool() { gpu_cool_to "$COOL_C"; }

already() { grep -q "^\"$1\",$2,$3,$4," "$OUT" 2>/dev/null; }

bench() {
  local file="$1" label="$2" cfg="$3" ctx="$4" test="$5"; shift 5
  cool
  : > "$MON"
  ( while :; do echo "$(vram) $(gtt)" >> "$MON"; sleep 2; done ) 2>/dev/null &
  local mon=$!
  timeout "$RUN_TIMEOUT" "$B" -m "$HOME/models/$file" -ngl 99 -b 512 -ub 512 -t 2 -r 1 \
      "$@" > "$LOG" 2>&1
  local rc=$?
  kill "$mon" 2>/dev/null; wait "$mon" 2>/dev/null
  local pv pg rate status
  pv=$(awk '{if($1>m)m=$1} END{print m+0}' "$MON")
  pg=$(awk '{if($2>m)m=$2} END{print m+0}' "$MON")
  # NOTE: the depth test label is "tg64 @ d512", not "tg64", so a pattern like
  # /tg[0-9]+ *|/ silently misses every decode-at-depth row. Parse the t/s column
  # of the last table row instead (the column before the trailing '|', with '+/-').
  rate=$(grep '±' "$LOG" 2>/dev/null | tail -1 | awk -F'|' '{c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c}')
  if [ "$rc" -eq 124 ]; then status="timeout"
  elif [ -z "$rate" ]; then status="FIT-FAIL"
  else status="ok"; fi
  printf '"%s","%s",%s,%s,%s,%s,%s,"%s"\n' "$label" "$cfg" "$ctx" "$test" "${rate:-}" "$pv" "$pg" "$status" >> "$OUT"
  echo "  $label [$cfg] ctx=$ctx $test -> rate=${rate:-none} vram=${pv} gtt=${pg} : $status"
  [ "$status" = "ok" ]
}

MODELS=(
  "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf|OLMoE-1B-7B"
  "LFM2.5-8B-A1B-Q5_K_M.gguf|LFM2.5-8B-A1B"
)
DEPTHS=(512 2048 4096 8192 16384 32768)

run_config() { # file label cfg cfgargs...
  local file="$1" label="$2" cfg="$3"; shift 3
  for L in "${DEPTHS[@]}"; do
    ok=1
    already "$label" "$cfg" "$L" prefill || { bench "$file" "$label" "$cfg" "$L" prefill -p "$L" -n 0 "$@" || ok=0; }
    [ "$ok" -eq 1 ] && { already "$label" "$cfg" "$L" decode || { bench "$file" "$label" "$cfg" "$L" decode -p 0 -n 64 -d "$L" "$@" || ok=0; }; }
    if [ "$ok" -eq 0 ]; then echo "  -> $label [$cfg] stops at ctx=$L"; break; fi
  done
}

for entry in "${MODELS[@]}"; do
  file="${entry%%|*}"; label="${entry##*|}"
  [ -f "$HOME/models/$file" ] || { echo "missing $file"; continue; }
  echo "=== $label [f16, fa 0] ==="
  run_config "$file" "$label" f16 -fa 0
  echo "=== $label [q8_0 KV, fa 1] ==="
  run_config "$file" "$label" q8 -fa 1 -ctk q8_0 -ctv q8_0
done
echo "CTX CURVE DONE"
