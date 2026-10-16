#!/usr/bin/env bash
# Largest context that fits in VRAM per cache setting, without filling the context.
# For each model, cache configuration and allocated context size: start llama-server with that context, wait for it to load,
# read VRAM from PowerGovernor telemetry, run one short greedy generation, record tokens/s. Allocation failures and
# near-full VRAM show up as a load failure or a collapse in generation speed even with an almost empty cache.
# A context size is "healthy" when it loads and generates at >= 85% of that configuration's speed at the smallest context.
# Writes engine/fit_finder/results.csv. Uses ports 8097.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="$HERE/fit_finder"; mkdir -p "$OUT"
LC="${LLAMA_DIR:-$HOME/llama.cpp}"
SRV="${SRV:-$LC/build-intdot-vulkan/bin/llama-server}"
PORT=8097
CTXS="${CTXS:-8192 16384 32768 65536 131072}"

# label|file
MODELS=(
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf"
  "Ornith 1.0 9B Q4_K_M|ornith-1.0-9b-Q4_K_M.gguf"
  "Gemma 4 e4b QAT|gemma-4-e4b-it-qat-UD-Q4_K_XL.gguf"
  "Qwen3-4B Q4_K_M|Qwen3-4B-Q4_K_M.gguf"
  "LFM2.5-24B-A2B IQ2_XXS|LFM2.5-24B-A2B-UD-IQ2_XXS.gguf"
)
# label|server flags
CONFIGS=(
  "fa off, ub 512 (current)|-fa off -ub 512"
  "fa off, ub 128|-fa off -ub 128"
  "fa on, f16 cache|-fa on -ub 512"
  "fa on, q8_0 cache|-fa on -ub 512 -ctk q8_0 -ctv q8_0"
  "fa on, q4_0 cache|-fa on -ub 512 -ctk q4_0 -ctv q4_0"
)
ONLY="${ONLY:-}"
CFG_ONLY="${CFG_ONLY:-}"   # substring filter on the cache setting label, e.g. "fa off"

gpu_temp() { ~/.local/bin/pgctl telemetry 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);print(int(max(x["celsius"] for x in d["temperatures"] if x["name"]=="GPU")))' 2>/dev/null; }
cool() { local i g; for i in $(seq 1 40); do g=$(gpu_temp); [ -z "$g" ] && return; [ "$g" -le 60 ] && return; sleep 10; done; }
vram() { ~/.local/bin/pgctl telemetry 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);g=[x for x in d["gpus"] if not x["integrated"]][0];print("%.2f"%(g["vramUsedBytes"]/2**30))' 2>/dev/null; }

CSV="$OUT/results.csv"
[ -s "$CSV" ] || echo "model,config,ctx,loaded,vram_gib,gen_tok_s,healthy,note" > "$CSV"

for m in "${MODELS[@]}"; do
  IFS='|' read -r mlabel mfile <<<"$m"
  [ -n "$ONLY" ] && [[ "$mlabel" != *"$ONLY"* ]] && continue
  model="$LC/models/$mfile"; [ -f "$model" ] || { echo "skip $mlabel (missing)"; continue; }
  for c in "${CONFIGS[@]}"; do
    IFS='|' read -r clabel cflags <<<"$c"
    [ -n "$CFG_ONLY" ] && [[ "$clabel" != *"$CFG_ONLY"* ]] && continue
    base=""; stop=0
    for ctx in $CTXS; do
      [ $stop -eq 1 ] && break
      cool
      log="$OUT/.srv.log"; : > "$log"
      "$SRV" -m "$model" -ngl 99 -c "$ctx" -np 1 -t 2 --no-warmup --no-webui --host 127.0.0.1 --port $PORT $cflags > "$log" 2>&1 &
      sp=$!
      ok=0
      for i in $(seq 1 120); do
        curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && { ok=1; break; }
        kill -0 $sp 2>/dev/null || break
        sleep 2
      done
      if [ $ok -eq 0 ]; then
        note=$(grep -iE "error|failed|out of|alloc|abort|assert" "$log" | head -1 | cut -c1-80 | tr ',' ';')
        echo "\"$mlabel\",\"$clabel\",$ctx,no,,,no,${note:-did not start}" | tee -a "$CSV"
        kill $sp 2>/dev/null; wait $sp 2>/dev/null; stop=1; continue
      fi
      v=$(vram)
      tps=$(curl -s -m 180 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
            -d '{"prompt":"The three most important things to know about the history of computing are","n_predict":64,"temperature":0,"cache_prompt":false}' \
            | python3 -I -c 'import json,sys;d=json.load(sys.stdin);print("%.1f"%d["timings"]["predicted_per_second"])' 2>/dev/null)
      v2=$(vram); vmax=$(printf "%s\n%s\n" "${v:-0}" "${v2:-0}" | sort -n | tail -1)
      kill $sp 2>/dev/null; wait $sp 2>/dev/null
      [ -z "$base" ] && base="$tps"
      healthy=$(python3 -I -c "
b='${base:-0}'; t='${tps:-0}'
print('yes' if t and b and float(t) >= 0.85*float(b) else 'no')")
      echo "\"$mlabel\",\"$clabel\",$ctx,yes,$vmax,${tps:-},$healthy," | tee -a "$CSV"
      [ "$healthy" = no ] && stop=1
    done
  done
done
echo done > "$OUT/DONE"
