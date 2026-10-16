#!/usr/bin/env bash
# External draft-model speculative decoding on the 35B, on RADV.
#
# The question: macOS found draft speculation net-negative and MTP net-negative for this model, and
# the repo recorded that as architectural ("verifying N candidates touches the union of experts
# across those positions, so the per-verify expert fetch grows with depth"). Does Linux change it?
# mtp_35b.sh already reproduced the MTP loss. This is the other variant: a separate smaller draft.
#
# The draft must share the target's tokenizer. Measured from the GGUF metadata:
#   Qwen3.6-35B-A3B-MTP   qwen35moe  248320 tokens  md5 de29070d1778   target
#   Qwen3.5-4B-MTP        qwen35     248320 tokens  md5 de29070d1778   <- usable draft
#   Ternary Bonsai 27B    qwen35     248320 tokens  md5 de29070d1778   <- would also be usable
#   Ternary Bonsai 4B/1.7B  qwen3    151669 tokens  md5 ffb84062616a   <- NOT usable
# So Qwen3.5-4B is the only draft model here, for all three of these targets.
#
# The draft is ~2.6 GB and therefore competes with the resident expert layers for the same 8 GB.
# Straight A/B would confound two effects, so:
#
#   baseline-best    --n-cpu-moe 20   the post-switch optimum (11.75 tok/s in test A)
#   baseline-ncmD    --n-cpu-moe 30   the placement the GPU draft forces, no draft: isolates the
#                                     VRAM cost of admitting the draft at all
#   dgpu-n*          --n-cpu-moe 30 + draft on Vulkan0
#   igpu-n*          --n-cpu-moe 20 + draft on Vulkan1 (uma: the draft lives in system RAM and
#                                     costs no VRAM, so the experts stay resident)
#
# GGML_VK_VISIBLE_DEVICES is deliberately NOT set: it would hide the iGPU. The target is pinned with
# -dev Vulkan0 instead (same effect for the target, and ggml's numbering, not vulkaninfo's).
#
# macOS reference, same model: 139 -> 65-85 tok/s with a draft (dual RTX 3090, so not a Mac
# artifact), and 0.51 vs ~4.5 tok/s for MTP here.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
BIN="${BIN:-$LLAMA_BUILD/bin/llama-cli}"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
M="${M:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}"
DRAFT="${DRAFT:-$HOME/models/Qwen3.5-4B-MTP-Q4_K_M.gguf}"
PROMPT="${PROMPT:-Write a detailed, step-by-step explanation of how a modern CPU executes a single instruction, covering fetch, decode, execute, and writeback.}"
CTX="${CTX:-2048}"
N="${N:-128}"
NCM_BEST="${NCM_BEST:-20}"
NCM_DRAFT="${NCM_DRAFT:-30}"
OUT="${OUT:-$HOME/lin_work/draft_35b.csv}"
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT" ] || echo "target,draft,draft_dev,n_cpu_moe,config,spec_n_max,pp_tok_s,decode_tok_s,vram_peak_mib,gtt_peak_mib,temp_peak_c,note" > "$OUT"

[ -f "$M" ] || { echo "missing target $M" >&2; exit 1; }
[ -f "$DRAFT" ] || { echo "missing draft $DRAFT" >&2; exit 1; }

run() { # label draft_dev ncm spec_n_max extra...
  local label="$1" ddev="$2" ncm="$3" smax="$4"; shift 4
  gpu_cool_to "$COOL_C"
  # -lv 3 so the draft's acceptance counters are logged (they are INFO level).
  local args=(-m "$M" -dev Vulkan0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -t 2 -b 512 -ub 512
              --temp 0 --n-cpu-moe "$ncm" --perf -n "$N" -c "$CTX" -p "$PROMPT" -lv 3)
  if [ -n "$ddev" ]; then
    args+=(-md "$DRAFT" -devd "$ddev" -ngld 99 --spec-type draft-simple --spec-draft-n-max "$smax")
  fi
  local log="$HOME/lin_work/.draft35_$label.log"
  ( "$BIN" "${args[@]}" "$@" > "$log" 2>&1 </dev/null ) & local pid=$!
  local pv=0 pg=0 pt=0 v g t
  while kill -0 "$pid" 2>/dev/null; do
    v=$(gpu_vram_mib); g=$(gpu_gtt_mib); t=$(gpu_edge_c | cut -d. -f1)
    [ "${v:-0}" -gt "$pv" ] && pv=$v
    [ "${g:-0}" -gt "$pg" ] && pg=$g
    [ "${t:-0}" -gt "$pt" ] && pt=$t
    sleep 1
  done
  wait "$pid"
  local pp tg note
  pp=$(grep -oE 'Prompt:[[:space:]]*[0-9.]+ t/s' "$log" | tail -1 | grep -oE '[0-9.]+')
  tg=$(grep -oE 'Generation:[[:space:]]*[0-9.]+ t/s' "$log" | tail -1 | grep -oE '[0-9.]+')
  note=$(grep -oE 'draft acceptance = [0-9.]+ *\( *[0-9]+ accepted / *[0-9]+ generated\), mean len = *[0-9.]+' "$log" \
         | tail -1 | tr -s ' ')
  printf '  %-18s dev=%-8s ncm=%-3s pp=%-8s decode=%-8s vram=%s gtt=%s %s\n' \
     "$label" "${ddev:-none}" "$ncm" "${pp:-FAIL}" "${tg:-FAIL}" "$pv" "$pg" "$note"
  printf '"%s","%s","%s","%s","%s","%s","%s","%s","%s","%s","%s","%s"\n' \
     "$(basename "$M")" "$(basename "$DRAFT")" "${ddev:-none}" "$ncm" "$label" "${smax:-0}" \
     "${pp:-}" "${tg:-}" "$pv" "$pg" "$pt" "$note" >> "$OUT"
}

echo "=== draft-model speculation on the 35B ==="
echo "--- target: $(basename "$M") ---"
echo "--- draft:  $(basename "$DRAFT") ---"

# MODE=ab: the matrix runs each config once, and single runs of this model on this box swing
# 1.5-1.7x, so the first pass can only say "loss" or "no loss", not "how much". The A/B mode
# interleaves the pairs on the same placement and repeats, which is the only way to size an effect
# between 10% and 2x here (same reason threads_35b.sh interleaves).
if [ "${MODE:-matrix}" = ab ]; then
  A_NCM="${A_NCM:-$NCM_DRAFT}"
  REPS="${REPS:-3}"
  SPEC_N="${SPEC_N:-2}"
  echo "=== interleaved A/B, r=$REPS: only the draft differs (ncm $A_NCM) ==="
  for r in $(seq 1 "$REPS"); do
    run "ab-nodraft.r$r"    ""      "$A_NCM"    0
    run "ab-draft-n$SPEC_N.r$r" Vulkan0 "$A_NCM" "$SPEC_N"
    run "ab-nodraft20.r$r"  ""      "$NCM_BEST" 0   # llama-cli ranks ncm20 below ncm30; re-check
  done
  echo "DRAFT 35B AB DONE"
  exit 0
fi

run baseline-best  ""      "$NCM_BEST"   0
run baseline-ncmD  ""      "$NCM_DRAFT"  0
for smax in 1 2 3 4; do
  run "dgpu-n$smax"  Vulkan0 "$NCM_DRAFT" "$smax"
done
for smax in 2 3 4; do
  run "igpu-n$smax"  Vulkan1 "$NCM_BEST"  "$smax"
done
echo "DRAFT 35B TEST DONE"
