#!/usr/bin/env bash
# Strata-style profiling: measure the per-kernel breakdown on this exact GPU, then specialize
# the top cost. The Vulkan backend prints per-op avg/total microseconds and GFLOPS/s when
# GGML_VK_PERF_LOGGER is set.
#
# Usage: ./prof_linux.sh [tag] [model-file] [depth] [extra llama-bench args...]
#   ./prof_linux.sh olmoe-d0 OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf 0
#   ./prof_linux.sh olmoe-d8192 OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf 8192
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
B="${B:-$LLAMA_BUILD/bin/llama-bench}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_PERF_LOGGER=1
export GGML_VK_PERF_LOGGER_FREQUENCY=1
TAG="${1:?tag}"; MODEL="${2:?model file}"; DEPTH="${3:-0}"; shift 3 || true
DIR="$HOME/lin_work/profile"; mkdir -p "$DIR"
RAW="$DIR/$TAG.raw"

timeout 1800 "$B" -m "$HOME/models/$MODEL" -ngl 99 -fa 0 -t 2 -b 512 -ub 512 -r 1 \
    -p 0 -n 64 -d "$DEPTH" "$@" > "$RAW" 2>&1
echo "  raw -> $RAW ($(wc -l < "$RAW") lines)"

# last "Vulkan Timings" block = steady state
awk '/^Vulkan Timings:/{n++} {buf[n]=buf[n] $0 "\n"} END{printf "%s", buf[n]}' "$RAW" \
  | grep -E '^[A-Z_]+|Total time' \
  | sort -t= -k2 -rn 2>/dev/null > "$DIR/$TAG.timings" || true
echo "  --- top ops by total time ---"
grep '=' "$DIR/$TAG.timings" | awk -F'us = ' '{split($2,a," "); print a[1], $0}' | sort -rn | head -12 \
  | sed 's/^[0-9.]* //'