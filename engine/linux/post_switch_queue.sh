#!/usr/bin/env bash
# Re-measures what the GPU-mode switch (desktop VRAM ~1.0-1.4 GB -> ~350-485 MiB) should have changed,
# plus three open questions from the README. Every run waits for COOL_C and records VRAM/GTT peaks and
# the hottest edge temperature seen, so thermal and fit effects can be told apart.
#
#   A  35B --n-cpu-moe cliff, two interleaved passes (ascending then descending), plus --fit-target
#   B  LFM2.5-24B IQ2_XXS perplexity gate (1.57% over): default vs int-dot off vs MMVQ off
#   C  long-context fit with the freed VRAM: OLMoE and LFM2.5-8B at d16384/d32768, -fa 1 q8 KV
#   D  Bonsai 27B -ub 512 vs 256: does the freed VRAM end the GTT-scratch bimodality?
#   E  untested env switches on Ornith 9B decode: GGML_VK_ENABLE_MEMORY_PRIORITY, GGML_VK_FORCE_MMVQ
#   F  Ternary Bonsai 1.7B / 4B (g64) at the macOS sweep flags, the 4B ubatch cliff, 1.7B FA at depth
#   G  GPT-OSS 20B at the macOS sweep and batching flags, then --n-cpu-moe 12..9 with the freed VRAM
#   H  OLMoE FA decode at depth with q4_0 vs q8_0 KV, plus perplexity per cache format at -c 4096
#
# Usage: ./post_switch_queue.sh [A B C D E F G H]   (default: all). Output: $OUT (CSV) and per-run logs.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"
find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

BENCH="${LLAMA_BENCH:-$LLAMA_BUILD/bin/llama-bench}"
PPL="${LLAMA_PERPLEXITY:-$LLAMA_BUILD/bin/llama-perplexity}"
MD="${MODELS_DIR:-$HOME/models}"
TEXT="${TEXT:-$MD/eval/wiki.test.raw}"
WORK="${WORK:-$HOME/lin_work/post_switch}"
OUT="${OUT:-$WORK/results.csv}"
mkdir -p "$WORK"
[ -s "$OUT" ] || echo "test,label,env,pp,tg,ppl,vram_before_mib,vram_peak_mib,gtt_peak_mib,temp_peak_c,llama_sha" > "$OUT"
SHA=$(llama_build_commit || echo unknown)

vram() { echo "$(( $(cat "$GPU_DEV/mem_info_vram_used")/1024/1024 ))"; }
gtt()  { echo "$(( $(cat "$GPU_DEV/mem_info_gtt_used")/1024/1024 ))"; }
temp() { hw temp1_input | awk '{print int($1/1000)}'; }
rate() { awk -F'|' -v t="$2" '/±/ { n=$(NF-2); gsub(/^ +| +$/,"",n); if (n == t) { c=$(NF-1); gsub(/ /,"",c); sub(/±.*/,"",c); print c; exit } }' "$1"; }

# run TEST LABEL "ENV=1 ..." PP_LABEL TG_LABEL -- command...
# Runs the command under the given env with cooldown and sysfs sampling, appends one CSV row.
run() {
  local test="$1" label="$2" envs="$3" ppl_lab="$4" tgl="$5"; shift 6
  gpu_cool_to "$COOL_C"
  local before; before=$(vram)
  local log="$WORK/$test.$label.log"
  env $envs "$@" > "$log" 2>&1 &
  local pid=$! pv=0 pg=0 pt=0 v g t
  while kill -0 "$pid" 2>/dev/null; do
    v=$(vram); g=$(gtt); t=$(temp); t=${t:-0}
    [ "$v" -gt "$pv" ] && pv=$v; [ "$g" -gt "$pg" ] && pg=$g; [ "$t" -gt "$pt" ] && pt=$t
    sleep 1
  done
  wait "$pid"
  local pp="" tg="" ppl=""
  [ -n "$ppl_lab" ] && pp=$(rate "$log" "$ppl_lab")
  [ -n "$tgl" ] && tg=$(rate "$log" "$tgl")
  ppl=$(sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p' "$log")
  printf '%-6s %-22s %-40s pp=%-8s tg=%-7s ppl=%-8s vram %s->%s gtt %s temp %sC\n' \
    "$test" "$label" "${envs:--}" "${pp:-}" "${tg:-}" "${ppl:-}" "$before" "$pv" "$pg" "$pt"
  echo "$test,$label,\"$envs\",$pp,$tg,$ppl,$before,$pv,$pg,$pt,$SHA" >> "$OUT"
}

test_A() {  # 35B expert placement after the switch; -fa 1 q8 KV, -t 2 (the README's best config)
  local M="$MD/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf"
  local common=(-m "$M" -ngl 99 -t 2 -b 512 -ub 512 -r 1 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64)
  local n
  for n in 24 22 20 18 16 14; do run A "ncmoe$n.p1" "" pp512 tg64 -- "$BENCH" "${common[@]}" --n-cpu-moe "$n"; done
  for n in 14 16 18 20 22 24; do run A "ncmoe$n.p2" "" pp512 tg64 -- "$BENCH" "${common[@]}" --n-cpu-moe "$n"; done
  run A fitt256 "" pp512 tg64 -- "$BENCH" "${common[@]}" -fitt 256
}

test_B() {  # the one perplexity over the 1.5% gate: 14.4496 vs macOS 14.2268
  # --chunks MUST match the reference. macOS 14.2268 is a 3-chunk number, and this model's PPL is
  # very sensitive to how much text is averaged (3 chunks 14.4496, 20 chunks 17.6500), so a 20-chunk
  # run here answers a different question and cannot pass or fail the gate.
  local M="$MD/LFM2.5-24B-A2B-UD-IQ2_XXS.gguf"
  local p=(-m "$M" -f "$TEXT" -ngl 99 -fa 0 -c 512 -b 512 -ub 512 --chunks 3)
  run B default "" "" "" -- "$PPL" "${p[@]}"
  run B no-intdot "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1" "" "" -- "$PPL" "${p[@]}"
  run B no-mmvq "GGML_VK_DISABLE_MMVQ=1" "" "" -- "$PPL" "${p[@]}"
}

test_C() {  # long context with ~0.6-1.0 GB more free VRAM
  local m d
  for m in OLMoE-1B-7B-0924-Instruct-Q4_K_M LFM2.5-8B-A1B-Q5_K_M; do
    for d in 16384 32768; do
      run C "$m.d$d" "" "" "tg64 @ d$d" -- "$BENCH" -m "$MD/$m.gguf" -ngl 99 -t 2 -r 1 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d "$d"
    done
  done
}

test_D() {  # README: -ub 512 bimodal (10.6/17.8), -ub 128-256 ~18.3, ~477 MiB scratch in GTT
  local M="$MD/Ternary-Bonsai-27B-Q2_g64.gguf" ub r
  for r in 1 2; do
    for ub in 512 256; do
      run D "ub$ub.r$r" "" pp512 tg128 -- "$BENCH" -m "$M" -ngl 99 -t 2 -b 512 -ub "$ub" -r 1 -fa 0 -p 512 -n 128
    done
  done
}

test_E() {  # env switches never measured here; interleaved base/new/new/base
  local M="$MD/ornith-1.0-9b-Q4_K_M.gguf" e
  local b=(-m "$M" -ngl 99 -t 2 -b 512 -ub 512 -r 1 -fa 1 -p 512 -n 128)
  for e in GGML_VK_ENABLE_MEMORY_PRIORITY=1 GGML_VK_FORCE_MMVQ=1; do
    run E base1 "" pp512 tg128 -- "$BENCH" "${b[@]}"
    run E "${e%%=*}.1" "$e" pp512 tg128 -- "$BENCH" "${b[@]}"
    run E "${e%%=*}.2" "$e" pp512 tg128 -- "$BENCH" "${b[@]}"
    run E base2 "" pp512 tg128 -- "$BENCH" "${b[@]}"
  done
}

test_F() {  # Ternary Bonsai 1.7B / 4B. Upstream needs the g64 pack; macOS (Prism) ran the g128 Q2_0 pack.
  local m M d fa ub
  for m in Ternary-Bonsai-1.7B-Q2_0_g64 Ternary-Bonsai-4B-Q2_0_g64; do
    M="$MD/$m.gguf"; [ -f "$M" ] || { echo "skip $m (missing)"; continue; }
    # this kit's protocol (macOS has no row at these flags for these models)
    run F "$m.protocol" "" pp512 tg128 -- "$BENCH" -m "$M" -ngl 99 -fa 0 -p 512 -n 128 -b 512 -ub 512 -t 2 -r 1
    # macOS cross-model sweep flags: 1.7B 33.82/47.08 (2026-08-19), 4B 24.57/32.69 (2026-09-08)
    run F "$m.sweep" "" "pp128 @ d4096" "tg32 @ d4096" -- "$BENCH" -m "$M" -ngl 99 -fa 0 -p 128 -n 32 -d 4096 -r 3 -t 8 -b 128 -ub 128
  done
  # 4B prefill against ubatch: macOS pp512 was 210 at -ub 32 and 25 at -ub 512 (small-tile cliff)
  M="$MD/Ternary-Bonsai-4B-Q2_0_g64.gguf"
  if [ -f "$M" ]; then
    for ub in 32 128 512; do run F "4B.ub$ub" "" pp512 "" -- "$BENCH" -m "$M" -ngl 99 -fa 0 -p 512 -n 0 -b 512 -ub "$ub" -t 2 -r 1; done
  fi
  # 1.7B FA at depth: macOS FA off/on 50.33/44.44 @4k, 49.33/34.01 @8k, 45.67/22.29 @16k (-n 16, b/ub 128, t8)
  M="$MD/Ternary-Bonsai-1.7B-Q2_0_g64.gguf"
  if [ -f "$M" ]; then
    for d in 4096 8192 16384; do for fa in 0 1; do
      run F "1.7B.d$d.fa$fa" "" "" "tg16 @ d$d" -- "$BENCH" -m "$M" -ngl 99 -fa "$fa" -p 0 -n 16 -d "$d" -b 128 -ub 128 -t 8 -r 1
    done; done
  fi
}

test_G() {  # GPT-OSS 20B Q4_K_M (unsloth), 11.6 GB; ~404 MiB per expert layer, 24 layers
  local M="$MD/gpt-oss-20b-Q4_K_M.gguf" n
  [ -f "$M" ] || { echo "skip gpt-oss (missing)"; return; }
  # macOS sweep flags: 19.50 / 13.65 (2026-09-08)
  run G sweep.ncmoe12 "" "pp128 @ d4096" "tg32 @ d4096" -- "$BENCH" -m "$M" -ngl 99 -fa 0 -p 128 -n 32 -d 4096 -r 3 -t 8 -b 128 -ub 128 --n-cpu-moe 12
  # macOS batching matrix flags: 34.95 / 13.76 (f16, fa off, 512/512); 19.31 / 5.21 with FA + q8 KV
  run G batch.f16 "" pp512 tg16 -- "$BENCH" -m "$M" -ngl 99 -fa 0 -p 512 -n 16 -t 8 -b 512 -ub 512 -r 1 --n-cpu-moe 12
  run G batch.fa1q8 "" pp512 tg16 -- "$BENCH" -m "$M" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 16 -t 8 -b 512 -ub 512 -r 1 --n-cpu-moe 12
  # placement with the freed VRAM: macOS could not go below 12 (8 stalled at 0.22 tok/s)
  for n in 12 11 10 9; do
    run G "ncmoe$n.t2" "" pp512 tg64 -- "$BENCH" -m "$M" -ngl 99 -fa 0 -p 512 -n 64 -t 2 -b 512 -ub 512 -r 1 --n-cpu-moe "$n"
  done
}

test_H() {  # decode at depth: FA with q4_0 KV halves the cache bytes again vs q8_0 (the term that grows with depth)
  local M="$MD/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf" kv d
  for d in 4096 8192 16384; do for kv in q8_0 q4_0 q8_0; do   # q8 bracketed on both sides to catch drift
    run H "d$d.$kv" "" "" "tg64 @ d$d" -- "$BENCH" -m "$M" -ngl 99 -t 2 -r 1 -fa 1 -ctk "$kv" -ctv "$kv" -p 0 -n 64 -d "$d"
  done; done
  # quality cost of the cache format: perplexity at a long context
  for kv in f16 q8_0 q4_0; do
    run H "ppl.c4096.$kv" "" "" "" -- "$PPL" -m "$M" -f "$TEXT" -ngl 99 -fa 1 -ctk "$kv" -ctv "$kv" -c 4096 -b 512 -ub 512 --chunks 8
  done
}

echo "llama.cpp $SHA, $(vram) MiB VRAM used at start, COOL_C=$COOL_C, out=$OUT"
for t in ${@:-A B C D E F G H}; do echo "=== test $t ==="; "test_$t"; done
echo "QUEUE DONE"
