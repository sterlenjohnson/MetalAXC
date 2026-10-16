#!/usr/bin/env bash
# MTP (self-speculative NextN heads) A/B on Linux/RADV.
#
# macOS's run of this was a 9x LOSS (0.51 tok/s) because the 35B MoE keeps its experts on the CPU
# and MTP pays the PCIe expert fetch twice. UnbiasedStrata reports the opposite when experts are
# resident ("the draft head is worth a third of the decode speed"). This model is a dense 4B that
# is fully VRAM-resident, so it is the best case for MTP on this hardware.
#
# Model: unsloth/Qwen3.5-4B-MTP-GGUF (MTP/NextN head embedded at blk.32.nextn.*).
# Flags: -fa 1 (q8 V needs FA, and FA is required for this head's KV layout).
#
# Parser note: llama-cli --perf prints "[ Prompt: P t/s | Generation: G t/s ]", NOT "N tokens per
# second". The first version of this script grepped the wrong string and reported every run FAIL.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
BIN="${BIN:-$LLAMA_BUILD/bin/llama-cli}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.5-4B-MTP-Q4_K_M.gguf}"
PROMPT="${PROMPT:-Write a detailed, step-by-step explanation of how a modern CPU executes a single instruction, covering fetch, decode, execute, and writeback.}"
CTX="${CTX:-2048}"
N="${N:-128}"
OUT="$HOME/lin_work/mtp_test.csv"
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "model,config,pp_tok_s,decode_tok_s,draft_n,accept_note" > "$OUT"

cool() { local i t; for i in $(seq 1 12); do t=$(hw temp1_input | awk '{print int($1/1000)}'); [ -z "$t" ] && return; [ "$t" -le "$COOL_C" ] && return; sleep 5; done; }

run() { # label extra-args...
  local label="$1"; shift
  cool
  local raw="$HOME/lin_work/.mtp_$label.raw"
  timeout 1800 "$BIN" -m "$M" -ngl 99 -fa 1 -t 2 -b 512 -ub 512 --temp 0 \
        --perf -n "$N" -st -c "$CTX" -p "$PROMPT" "$@" > "$raw" 2>&1 </dev/null
  local pp tg note
  pp=$(grep -oE 'Prompt:[[:space:]]*[0-9.]+ t/s' "$raw" | tail -1 | grep -oE '[0-9.]+')
  tg=$(grep -oE 'Generation:[[:space:]]*[0-9.]+ t/s' "$raw" | tail -1 | grep -oE '[0-9.]+')
  note=$(grep -iE 'draft|accept' "$raw" | tail -2 | tr '\n' ';' | tr -d '"')
  local dn=0 prev="" a; for a in "$@"; do [ "$prev" = --spec-draft-n-max ] && dn="$a"; prev="$a"; done
  printf '  %-12s pp=%-8s decode=%-8s %s\n' "$label" "${pp:-FAIL}" "${tg:-FAIL}" "$note"
  printf '"%s","%s","%s","%s","%s","%s"\n' \
     "$(basename "$M")" "$label" "${pp:-}" "${tg:-}" "$dn" "$note" >> "$OUT"
}

echo "=== MTP A/B: $(basename "$M")  ctx=$CTX n=$N ==="
run baseline
run mtp-n1 --spec-type draft-mtp --spec-draft-n-max 1
run mtp-n2 --spec-type draft-mtp --spec-draft-n-max 2
run mtp-n3 --spec-type draft-mtp --spec-draft-n-max 3
echo "MTP TEST DONE"
