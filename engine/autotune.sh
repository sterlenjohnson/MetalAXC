#!/usr/bin/env bash
# Per-hardware autotuner for llama.cpp on the 2019 16" MBP (i9-9880H + Radeon Pro 5600M, MoltenVK).
# Strata-style idea: don't ship one generic flag set -- measure the knobs that exist on THIS
# machine, interleaved (ABAB) so thermal drift hits every config equally, and emit a profile.
#
# Usage: ./autotune.sh MODEL.gguf [ROUNDS=2]
# Env:   BENCH=path/to/llama-bench   CONFIGS_FILE=optional file of "label|ENV=.. ENV=..|extra flags"
# VRAM-only by design: always --device Vulkan0 -ngl 99; aborts if swap is nearly exhausted.
set -euo pipefail

MODEL="${1:?usage: autotune.sh MODEL.gguf [ROUNDS]}"
ROUNDS="${2:-2}"
BENCH="${BENCH:-$HOME/llama.cpp/build-prism-vulkan/bin/llama-bench}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json}"
OUT_DIR="$(cd "$(dirname "$0")" && pwd)/results"; mkdir -p "$OUT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"; NAME="$(basename "$MODEL" .gguf)"
RAW="$OUT_DIR/autotune-$NAME-$STAMP.jsonl"
COOL_TARGET="${COOL_TARGET:-60}"

# label | env assignments | extra llama-bench flags
DEFAULT_CONFIGS=$'baseline||\nargbuf0|MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0|\nub96||-ub 96\nub256||-b 256 -ub 256\nargbuf0+ub96|MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0|-ub 96\nnohost||--no-host 0\nt6||-t 6\nt4||-t 4'
CONFIGS="$DEFAULT_CONFIGS"; [[ -n "${CONFIGS_FILE:-}" ]] && CONFIGS="$(cat "$CONFIGS_FILE")"

swap_used_pct() { sysctl -n vm.swapusage | awk '{gsub("M","",$3); gsub("M","",$6); printf "%d", ($6/$3)*100}'; }
gpu_level() { sysctl -n machdep.xcpm.gpu_thermal_level; }
cool_down() { local n=0; while (( $(gpu_level) > COOL_TARGET )); do sleep 5; n=$((n+1)); if (( n > 72 )); then echo "cooldown timeout" >&2; return 0; fi; done; return 0; }

(( $(swap_used_pct) > 97 )) && { echo "swap >97% used; aborting (VRAM-only/memory-pressure rule)" >&2; exit 2; }
pmset -g batt | grep -q 'AC Power' || echo "WARNING: not on AC power; results will be throttled" >&2

COMMON=(-m "$MODEL" --device Vulkan0 -ngl 99 -sm none -mg 0 -fa 0 -t 8 -b 128 -ub 128 -p 512 -n 64 -r 3 -o json)

for round in $(seq 1 "$ROUNDS"); do
  while IFS='|' read -r label envs extra; do
    [[ -z "$label" ]] && continue
    cool_down
    echo ">> round $round  $label  (gpu_thermal=$(gpu_level))" >&2
    # later flags override earlier ones in llama-bench's parser; run in a subshell for env isolation
    ( [[ -n "$envs" ]] && export $envs; "$BENCH" "${COMMON[@]}" $extra 2>/dev/null </dev/null ) \
      | jq -c --arg label "$label" --argjson round "$round" \
          '.[] | {label:$label, round:$round, n_prompt, n_gen, avg_ts, samples_ts}' >> "$RAW" || echo "   (failed: $label)" >&2
  done <<< "$CONFIGS"
done

echo; echo "== $NAME  ($ROUNDS rounds, p512/n64, 3 reps each, median of all samples) =="
python3 - "$RAW" <<'PY'
import sys, json, statistics as st, collections
rows = collections.defaultdict(lambda: {"pp": [], "tg": []})
order = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r["label"] not in order: order.append(r["label"])
    rows[r["label"]]["pp" if r["n_gen"] == 0 else "tg"] += r["samples_ts"]
base = rows["baseline"]
print(f'{"config":16} {"pp tok/s":>9} {"vs base":>8} {"tg tok/s":>9} {"vs base":>8}')
for k in order:
    pp, tg = st.median(rows[k]["pp"]), st.median(rows[k]["tg"])
    print(f'{k:16} {pp:9.2f} {pp/st.median(base["pp"])-1:+8.1%} {tg:9.2f} {tg/st.median(base["tg"])-1:+8.1%}')
PY
