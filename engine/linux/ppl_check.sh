#!/usr/bin/env bash
# Correctness gate: perplexity on Linux/RADV must match the macOS/MoltenVK value for the same model and settings.
# A speed number is only meaningful next to a matching perplexity (one macOS setting reported 500 tok/s with perplexity 50304).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
PPL="${LLAMA_PERPLEXITY:-$HOME/llama.cpp/build/bin/llama-perplexity}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
TEXT="$MODELS_DIR/eval/wiki.test.raw"
TOL_PCT="${TOL_PCT:-1.5}"
find_amd_gpu >/dev/null 2>&1
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
# REQUIRED memory placement: without this the model lands in GTT (system RAM) over PCIe. See README.md.
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM="${GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:-1}"

# file|chunks|macOS reference (wikitext-2, ctx 512, -b 512 -ub 512 -fa 0)
CHECKS=(
  "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf|3|9.1635"
  "LFM2.5-24B-A2B-UD-IQ2_XXS.gguf|3|14.2268"
  "ornith-1.0-9b-Q4_K_M.gguf|3|7.5853"
  "LFM2.5-8B-A1B-Q5_K_M.gguf|6|25.5055"
)
rc=0
for c in "${CHECKS[@]}"; do
  IFS='|' read -r file chunks ref <<<"$c"
  [ -f "$MODELS_DIR/$file" ] || { echo "skip $file (missing)"; continue; }
  gpu_cool_to 60
  got=$("$PPL" -m "$MODELS_DIR/$file" -f "$TEXT" -ngl 99 -fa 0 -c 512 -b 512 -ub 512 --chunks "$chunks" 2>&1 | sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p')
  if [ -z "$got" ]; then echo "FAIL $file: no perplexity printed"; rc=1; continue; fi
  verdict=$(awk -v g="$got" -v r="$ref" -v t="$TOL_PCT" 'BEGIN{d=(g-r)/r*100; if(d<0)d=-d; printf "%s (%.2f%% off)", (d<=t?"OK":"MISMATCH"), d}')
  echo "$file: linux $got vs macOS $ref -> $verdict"
  case "$verdict" in OK*) ;; *) rc=1;; esac
done
exit $rc
