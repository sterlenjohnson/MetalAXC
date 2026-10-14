#!/usr/bin/env bash
# Strata-style tiered MoE placement sweep for Qwen3.6-35B-A3B on the 5600M (8 GB VRAM / 16 GB RAM).
# Tiers: VRAM = attention + shared + first-unoffloaded experts; RAM/SSD = experts of the first N layers,
# served by the mmap page cache (no --no-mmap / --mlock, so cold experts can fall back to SSD).
# Every step is gated on swap + memory pressure; the sweep aborts rather than let the machine thrash.
set -euo pipefail

BIN="${BIN:-$HOME/llama.cpp/build-prism-vulkan/bin/llama-bench}"
MODEL="${1:-$HOME/llama.cpp/models/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf}"
NS="${NS:-40 36 32 28 24}"          # --n-cpu-moe values, most CPU-side first (safest)
SWAP_LIMIT_MB="${SWAP_LIMIT_MB:-6000}"
MIN_FREE_PCT="${MIN_FREE_PCT:-25}"
COOLDOWN="${COOLDOWN:-20}"

swap_used_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1; }
free_pct()     { memory_pressure | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p'; }

gate() {
  local s f; s=$(swap_used_mb); f=$(free_pct)
  echo "  [gate] swap=${s}MB free=${f}%"
  if (( s > SWAP_LIMIT_MB || f < MIN_FREE_PCT )); then
    echo "ABORT: memory too tight (swap>${SWAP_LIMIT_MB}MB or free<${MIN_FREE_PCT}%)" >&2; exit 2
  fi
}

[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }
for n in $NS; do
  echo "== --n-cpu-moe $n"
  gate
  perl -e 'alarm 600; exec @ARGV' -- "$BIN" -m "$MODEL" --device Vulkan0 -ngl 99 -sm none -mg 0 -fa off -t 8 \
    -ncmoe "$n" -p 128 -n 32 -r 1 --no-warmup || echo "  run failed/timed out (n=$n)"
  gate
  sleep "$COOLDOWN"
done
