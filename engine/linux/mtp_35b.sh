#!/usr/bin/env bash
# Does MTP help the 35B MoE on Linux, where macOS lost 9x?
#
# macOS saw 0.51 tok/s with MTP on this model (a 9x loss). The reason given was that the experts
# live on the CPU and a draft pass pays the PCIe/RAM expert fetch twice. Strata/UnbiasedStrata
# predicts MTP pays only when the experts are resident. This is the direct A/B on the exact model
# they serve, on the placement that is fastest here (--n-cpu-moe 20 = 9.50 tok/s without MTP).
#
# Model must be the MTP twin (embedded blk.<N>.nextn.* head); the plain UD-IQ3_XXS has none.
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
NCM="${NCM:-20}"
T="${T:-2}"
OUT="${OUT:-$HOME/lin_work/mtp_35b.csv}"
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "model,n_cpu_moe,config,pp_tok_s,decode_tok_s,draft_n,note" > "$OUT"

cool() { local i t; for i in $(seq 1 12); do t=$(hw temp1_input | awk '{print int($1/1000)}'); [ -z "$t" ] && return; [ "$t" -le "$COOL_C" ] && return; sleep 5; done; }

run() { # label extra-args...
  local label="$1"; shift
  cool
  local raw="$HOME/lin_work/.mtp35_$label.raw"
  timeout 3600 "$BIN" -m "$M" -ngl 99 -fa 1 -t "$T" -b 512 -ub 512 --temp 0 \
        --n-cpu-moe "$NCM" --perf -n "$N" -st -c "$CTX" -p "$PROMPT" "$@" > "$raw" 2>&1 </dev/null
  local pp tg note
  pp=$(grep -oE 'Prompt:[[:space:]]*[0-9.]+ t/s' "$raw" | tail -1 | grep -oE '[0-9.]+')
  tg=$(grep -oE 'Generation:[[:space:]]*[0-9.]+ t/s' "$raw" | tail -1 | grep -oE '[0-9.]+')
  note=$(grep -iE 'draft|accept' "$raw" | tail -2 | tr '\n' ';' | tr -d '"')
  local dn=0 prev="" a; for a in "$@"; do [ "$prev" = --spec-draft-n-max ] && dn="$a"; prev="$a"; done
  printf '  %-12s pp=%-8s decode=%-8s %s\n' "$label" "${pp:-FAIL}" "${tg:-FAIL}" "$note"
  printf '"%s","%s","%s","%s","%s","%s","%s"\n' \
     "$(basename "$M")" "$NCM" "$label" "${pp:-}" "${tg:-}" "$dn" "$note" >> "$OUT"
}

echo "=== MTP on the 35B: $(basename "$M")  ctx=$CTX n=$N --n-cpu-moe $NCM ==="
run baseline
run mtp-n1 --spec-type draft-mtp --spec-draft-n-max 1
run mtp-n2 --spec-type draft-mtp --spec-draft-n-max 2
run mtp-n3 --spec-type draft-mtp --spec-draft-n-max 3
echo "MTP 35B TEST DONE"
