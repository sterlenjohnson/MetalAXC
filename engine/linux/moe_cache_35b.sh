#!/usr/bin/env bash
# 35B: does the MoE expert cache (--moe-cache-mib, upstream #29887) still lose at -t 8?
#
# The Linux verdict so far is net-negative: --cpu-moe 14.84 -> --cpu-moe --moe-cache-mib 3072 10.06
# (-32% decode, -61% prefill). But that was measured at -t 2, where the CPU-side expert compute is the
# critical path. At -t 8 the same host work runs ~1.6x faster (threads_35b.sh), so the trade the cache
# makes (host fetch vs VRAM + upload) has moved under it: a cache that only pays while the CPU is
# starved is not worth carrying on a box where the CPU can be given 8 threads.
#
# --cpu-moe, not --n-cpu-moe 20: the cache needs free VRAM to hold experts, and at --n-cpu-moe 20 the
# 35B already occupies ~7.6 GiB of the 8 GiB card, leaving no room for a 3 GiB cache.
#
# llama-cli/llama-completion only -- llama-bench has no --moe-cache-mib. llama-cli's --perf reads ~14%
# lower than llama-bench (see data/README.md), so compare within this file, not against bench rows.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
BIN="${BIN:-$LLAMA_BUILD/bin/llama-cli}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
PROMPT="${PROMPT:-Write a detailed, step-by-step explanation of how a modern CPU executes a single instruction, covering fetch, decode, execute, and writeback.}"
CTX="${CTX:-2048}"
N="${N:-128}"
CACHE="${CACHE:-3072}"
REPS="${REPS:-2}"
THREADS="${THREADS:-8 2}"
OUT="${OUT:-$HOME/lin_work/moe_cache_35b.csv}"
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "model,threads,moe_cache_mib,rep,pp_tok_s,decode_tok_s,note" > "$OUT"

xx() { hw temp1_input | awk '{print int($1/1000)}'; }
cool() { local i t; for i in $(seq 1 24); do t=$(xx); [ -z "$t" ] && return; [ "$t" -le "$COOL_C" ] && return; sleep 5; done; }

rp=""
run() { # label threads extra-args...
  local label="$1" t="$2"; shift 2
  cool
  local raw="$HOME/lin_work/.moec_${label}_t${t}.raw"
  timeout 3600 "$BIN" -m "$M" -ngl 99 -fa 1 -t "$t" -b 512 -ub 512 --temp 0 \
        --cpu-moe --perf -n "$N" -st -c "$CTX" -p "$PROMPT" "$@" > "$raw" 2>&1 </dev/null
  local pp tg note mib
  pp=$(grep -oE 'Prompt:[[:space:]]*[0-9.]+ t/s' "$raw" | tail -1 | grep -oE '[0-9.]+')
  tg=$(grep -oE 'Generation:[[:space:]]*[0-9.]+ t/s' "$raw" | tail -1 | grep -oE '[0-9.]+')
  note=$(grep -iE 'cache' "$raw" | tail -2 | tr '\n' ';' | tr -d '"')
  mib=0; [ "$label" = cache ] && mib="$CACHE"
  printf '  rep%s t=%-2s %-6s pp=%-8s decode=%-8s %s\n' "$rp" "$t" "$label" "${pp:-FAIL}" "${tg:-FAIL}" "$note"
  printf '"%s","%s","%s","%s","%s","%s","%s"\n' \
     "$(basename "$M")" "$t" "$mib" "$rp" "${pp:-}" "${tg:-}" "$note" >> "$OUT"
}

echo "=== 35B MoE expert cache: --cpu-moe vs --cpu-moe --moe-cache-mib $CACHE, t in {$THREADS}, x$REPS ==="
for rp in $(seq 1 "$REPS"); do
  for t in $THREADS; do
    run base  "$t"
    run cache "$t" --moe-cache-mib "$CACHE"
  done
done
echo "MOE CACHE 35B DONE"
