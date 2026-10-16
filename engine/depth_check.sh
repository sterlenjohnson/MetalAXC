#!/usr/bin/env bash
# Real long-context check: start llama-server with a given context and cache setting, send ONE long prompt (wikitext, ~80-90% of
# the context) with a 64-token generation, and record from that single request:
#   prefill tok/s, TTFT (prefill time + one decode step), decode tok/s at that depth, and peak VRAM during the request.
# Writes engine/depth_check/results.csv. One request per row, so a 64K row costs one 64K prefill.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="$HERE/depth_check"; mkdir -p "$OUT"
LC="${LLAMA_DIR:-$HOME/llama.cpp}"
SRV="${SRV:-$LC/build-intdot-vulkan/bin/llama-server}"
TEXT="${TEXT:-$LC/eval/wikitext-2-raw/wiki.test.raw}"
PORT=8098
# label|model file|config label|server flags|allocated context
CHECKS=(
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf|fa off, ub 128|-fa off -ub 128|32768"
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf|fa on, q8_0 cache|-fa on -ub 512 -ctk q8_0 -ctv q8_0|32768"
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf|fa on, f16 cache|-fa on -ub 512|32768"
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf|fa off, ub 128|-fa off -ub 128|65536"
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf|fa on, q8_0 cache|-fa on -ub 512 -ctk q8_0 -ctv q8_0|65536"
  "LFM2.5-8B-A1B Q5_K_M|LFM2.5-8B-A1B-Q5_K_M.gguf|fa on, q8_0 cache|-fa on -ub 512 -ctk q8_0 -ctv q8_0|131072"
)
if [ -n "${CHECKS_FILE:-}" ]; then   # bash 3.2 (macOS) has no mapfile
  CHECKS=(); while IFS= read -r line; do [ -n "$line" ] && CHECKS+=("$line"); done < "$CHECKS_FILE"
fi
ONLY="${ONLY:-}"

gpu_temp() { ~/.local/bin/pgctl telemetry 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);print(int(max(x["celsius"] for x in d["temperatures"] if x["name"]=="GPU")))' 2>/dev/null; }
cool() { local i g; for i in $(seq 1 40); do g=$(gpu_temp); [ -z "$g" ] && return; [ "$g" -le 60 ] && return; sleep 10; done; }
vram() { ~/.local/bin/pgctl telemetry 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);g=[x for x in d["gpus"] if not x["integrated"]][0];print("%.2f"%(g["vramUsedBytes"]/2**30))' 2>/dev/null; }

CSV="$OUT/results.csv"
[ -s "$CSV" ] || echo "model,config,ctx,prompt_tokens,prefill_tok_s,ttft_s,decode_tok_s_at_depth,peak_vram_gib,status" > "$CSV"

for c in "${CHECKS[@]}"; do
  IFS='|' read -r mlabel mfile clabel cflags ctx <<<"$c"
  [ -n "$ONLY" ] && [[ "$mlabel $clabel $ctx" != *"$ONLY"* ]] && continue
  model="$LC/models/$mfile"; [ -f "$model" ] || { echo "skip $mlabel (missing)"; continue; }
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
    echo "\"$mlabel\",\"$clabel\",$ctx,,,,,,did not start" | tee -a "$CSV"; kill $sp 2>/dev/null; wait $sp 2>/dev/null; continue
  fi
  vf="$OUT/.vram"; : > "$vf"
  ( while :; do v=$(vram); [ -n "$v" ] && echo "$v" >> "$vf"; sleep 10; done ) >/dev/null 2>&1 & vp=$!
  row=$(python3 -I - "$TEXT" "$ctx" "$PORT" <<'EOF'
import json, sys, urllib.request
text_path, ctx, port = sys.argv[1], int(sys.argv[2]), sys.argv[3]
raw = open(text_path, errors="replace").read()
chars = int(ctx * 3.2)                      # ~80-90% of the context at 3.5-4 chars per token
while len(raw) < chars: raw += raw
body = json.dumps({"prompt": raw[:chars], "n_predict": 64, "temperature": 0, "cache_prompt": False}).encode()
req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body, headers={"Content-Type": "application/json"})
try:
    d = json.load(urllib.request.urlopen(req, timeout=7200))
    t = d["timings"]
    pn, pms, pps, dps = t["prompt_n"], t["prompt_ms"], t["prompt_per_second"], t["predicted_per_second"]
    ttft = pms / 1000.0 + (1.0 / dps if dps else 0)
    print("%d,%.1f,%.1f,%.1f,ok" % (pn, pps, ttft, dps))
except Exception as e:
    print(",,,,request failed: %s" % str(e)[:60].replace(",", ";"))
EOF
)
  kill $vp 2>/dev/null; wait $vp 2>/dev/null
  peak=$(sort -n "$vf" | tail -1)
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  IFS=',' read -r pn pps ttft dps st <<<"$row"
  echo "\"$mlabel\",\"$clabel\",$ctx,${pn:-},${pps:-},${ttft:-},${dps:-},${peak:-},${st:-$row}" | tee -a "$CSV"
done
echo done > "$OUT/DONE"
