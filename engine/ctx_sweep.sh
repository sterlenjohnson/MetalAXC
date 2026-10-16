#!/usr/bin/env bash
# Context-length sweep: prefill speed from an empty context, time to first token, decode speed at depth, peak VRAM.
# For each model and context length L:
#   A: llama-bench -p L -n 0 -d 0      -> prefill tok/s for an L-token prompt (basis of TTFT)
#   B: llama-bench -p 0 -n 64 -d L     -> decode tok/s with L tokens already in the cache
# TTFT_s = L / prefill_tok_s + 1 / decode_tok_s_at_L   (the first generated token costs one decode step at depth L).
# Writes engine/ctx_sweep/results.csv, one row per (model, L). Needs pgctl (PowerGovernor) for GPU temperature and VRAM.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="$HERE/ctx_sweep"; mkdir -p "$OUT"
LC="${LLAMA_DIR:-$HOME/llama.cpp}"
BIN_MAIN="$LC/frozen-bin/llama-bench"
BIN_PRISM="$HOME/llama-prism-intdot/build/bin/llama-bench"
MAX_PREFILL_S="${MAX_PREFILL_S:-600}"     # do not try longer contexts once a prefill took longer than this
RUN_TIMEOUT="${RUN_TIMEOUT:-1800}"

# label|binary|model file|context lengths
MODELS=(
  "OLMoE-1B-7B Q4_K_M (MoE)|$BIN_MAIN|OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf|512 2048 4096"
  "LFM2.5-8B-A1B Q5_K_M (MoE)|$BIN_MAIN|LFM2.5-8B-A1B-Q5_K_M.gguf|512 2048 8192 16384 32768"
  "LFM2.5-24B-A2B IQ2_XXS (MoE)|$BIN_MAIN|LFM2.5-24B-A2B-UD-IQ2_XXS.gguf|512 2048 8192 16384 32768"
  "Gemma 4 e4b QAT|$BIN_MAIN|gemma-4-e4b-it-qat-UD-Q4_K_XL.gguf|512 2048 8192 16384 32768"
  "Gemma 4 12B QAT|$BIN_MAIN|gemma-4-12b-it-qat-UD-Q4_K_XL.gguf|512 2048 8192 16384"
  "Qwen3-4B Q4_K_M|$BIN_MAIN|Qwen3-4B-Q4_K_M.gguf|512 2048 8192 16384 32768"
  "Ornith 1.0 9B Q4_K_M (Qwen3.5)|$BIN_MAIN|ornith-1.0-9b-Q4_K_M.gguf|512 2048 8192 16384"
  "Bonsai 8B Q1_0|$BIN_MAIN|Bonsai-8B-Q1_0.gguf|512 2048 8192 16384"
  "Ternary Bonsai 4B Q2_0 (Prism build)|$BIN_PRISM|Ternary-Bonsai-4B-Q2_0.gguf|512 2048 8192 16384"
)
ONLY="${ONLY:-}"      # substring filter on the label, for reruns
SKIP="${SKIP:-}"      # substring of labels to skip

gpu_temp() { ~/.local/bin/pgctl telemetry 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);print(int(max(x["celsius"] for x in d["temperatures"] if x["name"]=="GPU")))' 2>/dev/null; }
cool() { local i g; for i in $(seq 1 60); do g=$(gpu_temp); [ -z "$g" ] && return; [ "$g" -le 60 ] && return; sleep 10; done; }
vram_gib() { ~/.local/bin/pgctl telemetry 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);g=[x for x in d["gpus"] if not x["integrated"]][0];print("%.3f"%(g["vramUsedBytes"]/2**30))' 2>/dev/null; }

# run_bench BIN MODEL ARGS... -> prints "rate,peakVRAM,seconds,status"
run_bench() {
  local bin="$1" model="$2"; shift 2
  local csv="$OUT/.run.csv" err="$OUT/.run.err" vf="$OUT/.vram"; : > "$vf"
  ( while :; do v=$(vram_gib); [ -n "$v" ] && echo "$v" >> "$vf"; sleep 4; done ) >/dev/null 2>&1 & local sp=$!
  local t0=$SECONDS
  "$bin" -m "$model" -ngl 99 -fa 0 -b 512 -ub 512 -t 2 -r 1 "$@" -o csv > "$csv" 2> "$err" & local bp=$!
  ( for ((i=0; i<RUN_TIMEOUT; i++)); do sleep 1; kill -0 $bp 2>/dev/null || exit 0; done; kill $bp 2>/dev/null ) >/dev/null 2>&1 & local wd=$!
  wait $bp; local rc=$?; kill $wd $sp 2>/dev/null; wait $wd $sp 2>/dev/null
  local dt=$((SECONDS-t0))
  local peak; peak=$(sort -n "$vf" | tail -1)
  local rate; rate=$(python3 -I - "$csv" <<'EOF'
import csv, sys
try: rows = list(csv.DictReader(open(sys.argv[1])))
except Exception: rows = []
print(rows[-1]["avg_ts"] if rows and rows[-1].get("avg_ts") else "")
EOF
)
  local status=ok; [ -z "$rate" ] && status="fail($rc): $(grep -iE 'error|out of|failed|alloc' "$err" | head -1 | cut -c1-90 | tr ',' ';')"
  echo "$rate,${peak:-},$dt,$status"
}

CSV="$OUT/results.csv"
[ -s "$CSV" ] || echo "model,ctx,prefill_tok_s,ttft_s,decode_tok_s_at_depth,peak_vram_gib,prefill_wall_s,decode_wall_s,status" > "$CSV"

for entry in "${MODELS[@]}"; do
  IFS='|' read -r label bin file ctxs <<<"$entry"
  [ -n "$ONLY" ] && [[ "$label" != *"$ONLY"* ]] && continue
  [ -n "$SKIP" ] && [[ "$label" == *"$SKIP"* ]] && continue
  model="$LC/models/$file"; [ -f "$model" ] || { echo "skip $label: missing"; continue; }
  slow=0
  for L in $ctxs; do
    if [ $slow -eq 1 ]; then echo "\"$label\",$L,,,,,,,skipped (a shorter prefill took over ${MAX_PREFILL_S}s)" >> "$CSV"; continue; fi
    cool; IFS=',' read -r pp v1 t1 s1 <<<"$(run_bench "$bin" "$model" -p "$L" -n 0 -d 0)"
    if [ "$s1" != ok ]; then echo "\"$label\",$L,,,,$v1,$t1,,prefill $s1" >> "$CSV"; slow=1; continue; fi
    [ "$t1" -gt "$MAX_PREFILL_S" ] && slow=1
    cool; IFS=',' read -r tg v2 t2 s2 <<<"$(run_bench "$bin" "$model" -p 0 -n 64 -d "$L")"
    peakv=$(printf "%s\n%s\n" "$v1" "$v2" | sort -n | tail -1)
    if [ "$s2" != ok ]; then echo "\"$label\",$L,$pp,,,$peakv,$t1,$t2,decode $s2" >> "$CSV"; continue; fi
    ttft=$(python3 -I -c "print('%.2f' % ($L/$pp + 1/$tg))")
    echo "\"$label\",$L,$pp,$ttft,$tg,$peakv,$t1,$t2,ok" | tee -a "$CSV"
  done
done
echo done > "$OUT/DONE"
