#!/usr/bin/env bash
# A/B for the IQ2_XXS int8 MMVQ prototype.
#
# TEST HARNESS ONLY -- with the patch not applied, both arms are byte-identical and this measures
# nothing. The ON/OFF split is purely the env gate below. Apply
# ../patches/iq2xxs_mmvq_rejected.patch (or its successor) and rebuild first.
#
# Only n=1 (decode) reaches this kernel: ggml_vk_should_use_mmvq() returns true at k>=2048 on AMD,
# which makes the backend quantize activations to q8_1 and select mul_mat_vec_iq2_xxs_q8_1_f32.
# GGML_VK_DISABLE_IQ2_XXS_MMVQ=1 forces the upstream float DMMV path (dmmv == nullptr -> F32 kernel).
# Interleaved ON/OFF x reps, GPU cooled before every run -- back-to-back passes invert this box's sign.
# -t 8 is the GPU-sensitive config (at -t 2 the host side starves: see threads_35b.sh); -t 2 is the
# RESULTS.md protocol, kept so the number is comparable with the macOS table.
# Output: one row per run, CSV (default $HOME/lin_work/iq2xxs_ab.csv).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"

BENCH="${LLAMA_BENCH:-$LLAMA_BUILD/bin/llama-bench}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
MODEL="$MODELS_DIR/LFM2.5-24B-A2B-UD-IQ2_XXS.gguf"
CSV="${CSV:-$HOME/lin_work/iq2xxs_ab.csv}"
REPS="${REPS:-3}"
THREADS="${THREADS:-8 2}"

[ -x "$BENCH" ] || { echo "llama-bench not found at $BENCH"; exit 1; }
[ -f "$MODEL" ] || { echo "model missing: $MODEL"; exit 1; }
find_amd_gpu >/dev/null 2>&1
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM="${GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:-1}"

echo "rep,threads,mode,pp512,tg128,start_edge_C" > "$CSV"
for ((rep=1; rep<=REPS; rep++)); do
  for t in $THREADS; do
    for mode in ON OFF; do
      gpu_cool_to "$COOL_C"
      e=$(gpu_edge_c 2>/dev/null || echo "")
      if [ "$mode" = ON ]; then unset GGML_VK_DISABLE_IQ2_XXS_MMVQ
      else export GGML_VK_DISABLE_IQ2_XXS_MMVQ=1; fi
      raw=$(mktemp "${TMPDIR:-/tmp}/iq2ab.XXXXXX")
      "$BENCH" -m "$MODEL" -ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -r 1 -t "$t" -o csv > "$raw" 2>/dev/null
      line=$(python3 -I - "$raw" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
pp = [r["avg_ts"] for r in rows if int(r["n_prompt"]) > 0 and int(r["n_gen"]) == 0]
tg = [r["avg_ts"] for r in rows if int(r["n_gen"]) > 0 and int(r["n_prompt"]) == 0]
print("%s,%s" % (pp[0] if pp else "", tg[0] if tg else ""))
EOF
)
      rm -f "$raw"
      echo "$rep,$t,$mode,$line,$e" | tee -a "$CSV"
    done
  done
done
echo "wrote $CSV"
