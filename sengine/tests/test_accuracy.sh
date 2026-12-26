#!/bin/zsh
# test_accuracy.sh MODEL.gguf [DRAFTER.gguf]: Qwen4's decode against the CPU's fp32
# logits saved in tests/qwen4_ref.txt (Qwen4-35B-A3B UD-IQ2_XS; other files differ
# more). Under a minute; needs the GPU to itself. With a drafter the drafted steps
# are checked too, four given tokens a step. Settings for one run: SG_XDOT=0 etc.
# A new reference (10 minutes, all cores):
#   SG_DUMP_LOGITS=x.f32 build/metalaxc ppl MODEL --file TEXT --single
#   build/logits_ref save N_VOCAB IDS x.f32 tests/qwen4_ref.txt
cd ${0:A:h}/..
[[ -r $1 ]] || { echo "usage: $0 MODEL.gguf [DRAFTER.gguf]"; exit 2 }
tmp=$(mktemp -d) || exit 2
trap 'rm -rf $tmp' EXIT
ids=(${=$(sed -n 2p tests/qwen4_ref.txt)})
n=$(( $#ids - 31 ))   # the first 32 are the prompt; the last row needs a token after it, 0
bad=0
run() {   # NAME LIMIT VAR=.. ..: one run and its distance
    local name=$1 limit=$2; shift 2
    printf '%-14s ' $name
    env SG_VRAM_GIB=${SG_VRAM_GIB:-7.0} SG_ONECB=1 SG_PREFILL_TILE=1 SG_DUMP_LOGITS=$tmp/x.f32 "$@" \
        lockf /private/tmp/sengine-gpu.lock ./build/metalaxc metal-slabs $model --prompt-ids "$ids[1,32]" --oracle "$ids[33,-1] 0" --gen $n > $tmp/log 2>&1
    [[ $(stat -f %z $tmp/x.f32 2>/dev/null) == $(( n * 4 * $(sed -n '1s/ .*//p' tests/qwen4_ref.txt) )) ]] || { echo "FAIL: the run stopped early"; tail -5 $tmp/log; bad=1; return }
    ./build/logits_ref check tests/qwen4_ref.txt $tmp/x.f32 $limit || bad=1
    rm -f $tmp/x.f32
}
model=$1
run plain ${KL_LIMIT:-0.01}
[[ -n $2 ]] && run "drafted steps" ${KL_LIMIT:-0.01} SG_DFLASH=$2 SG_DFLASH_SPEC=1
exit $bad
