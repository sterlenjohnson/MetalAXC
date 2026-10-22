#!/usr/bin/env bash
# What fits in the card for Gemma 4 12B at 128k: the KV type and the ubatch.
#
# Gemma 4 12B is 48 layers in a 5:1 local:global pattern - 40 sliding-window
# layers (a 1024-token window, 8 KV heads of 256) and 8 global layers (32 query
# heads, 1 KV head of 512) that carry the whole history.  The SWA is why 128k
# is possible at all: without it the local layers alone would want 20 GiB.
#
# What is left to fit is the global layers' KV (the whole history, 8 layers x
# 1 head x 512 dim x 131072 tokens x K and V) plus the compute buffer.
#
#   gemma_fit_sweep.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no AMD GPU"; exit 1; }
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
export GGML_VK_VISIBLE_DEVICES="$(amd_vulkan_index)"

BIN=${BIN:-$HOME/llama.cpp-ctx/build/bin/llama-completion}
M=${MODEL:-$HOME/models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf}
PROMPT=${PROMPT:-$HOME/lin_work/arena_ctx/prompts/p2000.txt}
CTX=${CTX:-131072}

num() { grep -aoE "$1" | tail -1 | grep -oE '[0-9.]+' | head -1; }

printf "%-8s %-6s %-10s %-12s %-12s %s\n" ctk ub compute_MiB KV_MiB model_MiB fit
for ctk in q8_0 q4_0; do
    for ub in 1024 768 512 256; do
        log=/tmp/opencode/g4fit.$ctk.$ub.log
        timeout 300 "$BIN" -m "$M" -fa 1 -ctk "$ctk" -ctv "$ctk" -c "$CTX" -n 1 \
            --temp 0 -t 8 -b "$ub" -ub "$ub" -f "$PROMPT" --no-display-prompt -no-cnv -v \
            > "$log" 2>&1
        comp=$(num 'Vulkan0 compute buffer size = *[0-9.]+ MiB')
        kv=$(grep -aoE 'Vulkan0 KV buffer size = *[0-9.]+ MiB' "$log" | tail -2 | grep -oE '[0-9.]+' | paste -sd+ | bc 2>/dev/null)
        mod=$(num 'Vulkan0 model buffer size = *[0-9.]+ MiB')
        fit=$(grep -aoE 'projected to use [0-9]+ MiB of device memory vs. [0-9]+ MiB of free device memory' "$log" | head -1)
        need=$(grep -aoE 'need to reduce device memory by [0-9]+ MiB' "$log" | head -1)
        [ -z "$fit" ] && fit="$need"
        printf "%-8s %-6s %-10s %-12s %-12s %s\n" "$ctk" "$ub" "${comp:-?}" "${kv:-?}" "${mod:-?}" "${fit:-?}"
    done
done
