#!/usr/bin/env bash
# Safe, repeatable llama.cpp checks for Intel Macs.
# No model is downloaded by this script.
set -u

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

usage() {
    cat <<'EOF'
Usage:
  ./run_benchmark.sh [MODEL.gguf]

Environment:
  LLAMA_MODEL       GGUF path (or pass it as the first argument)
  BACKEND           cpu (default), vulkan, metal, or all
  LLAMA_BENCH       llama-bench executable (default: PATH lookup)
  LLAMA_COMPLETION  llama-completion/llama-cli executable for smoke test
  THREADS           generation threads (default: 8)
  THREADS_BATCH     batch/prompt-processing threads (default: THREADS)
  PROMPT_TOKENS     prompt tokens for llama-bench (default: 128)
  GEN_TOKENS        generated tokens for llama-bench (default: 32)
  BATCH             logical batch size (default: 128)
  UBATCH            physical batch size (default: 128)
  FLASH_ATTN        flash attention flag, 0 or 1 (default: 0)
  CONTEXT           context size for the smoke test (default: 2048)
  REPS              benchmark repetitions (default: 1)
  RUN_SMOKE         set to 1 to run a deterministic output smoke test
  ALLOW_METAL       set to 1 to run Metal (off by default; see README)
  METAL_SAFE        set to 1 to disable discrete-AMD Metal concurrency (default: 1)
  COOLDOWN_SECONDS  pause between backends in BACKEND=all (default: 15)
  METAL_DEVICE      Metal device name (default: MTL0)
  VULKAN_DEVICE     Vulkan device name (default: Vulkan0)
  VULKAN_ICD        optional MoltenVK ICD JSON path
  RESULTS_DIR       output directory (default: ./results)

Examples:
  ./run_benchmark.sh "$HOME/Models/Qwen2.5-7B-Q4_K_M.gguf"
  BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
  BACKEND=all RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
  BACKEND=metal ALLOW_METAL=1 RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

MODEL="${LLAMA_MODEL:-${1:-}}"
BACKEND="${BACKEND:-cpu}"
THREADS="${THREADS:-8}"
THREADS_BATCH="${THREADS_BATCH:-$THREADS}"
PROMPT_TOKENS="${PROMPT_TOKENS:-128}"
GEN_TOKENS="${GEN_TOKENS:-32}"
BATCH="${BATCH:-128}"
UBATCH="${UBATCH:-128}"
FLASH_ATTN="${FLASH_ATTN:-0}"
CONTEXT="${CONTEXT:-2048}"
REPS="${REPS:-1}"
RUN_SMOKE="${RUN_SMOKE:-0}"
ALLOW_METAL="${ALLOW_METAL:-0}"
METAL_SAFE="${METAL_SAFE:-1}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-15}"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results}"

if [[ ! "$COOLDOWN_SECONDS" =~ ^[0-9]+$ ]]; then
    echo "COOLDOWN_SECONDS must be a non-negative integer: $COOLDOWN_SECONDS" >&2
    exit 2
fi

case "$FLASH_ATTN" in
    0) FLASH_ATTN_SMOKE=off ;;
    1) FLASH_ATTN_SMOKE=on ;;
    *)
        echo "FLASH_ATTN must be 0 or 1: $FLASH_ATTN" >&2
        exit 2
        ;;
esac

find_model() {
    local candidate
    [[ -n "$MODEL" && -f "$MODEL" ]] && return 0
    if [[ -z "$MODEL" ]]; then
        # Only choose completed GGUF files.  *.downloadInProgress is intentionally excluded.
        for candidate in "$HOME"/Library/Caches/llama.cpp/*.gguf; do
            if [[ -f "$candidate" ]]; then
                MODEL="$candidate"
                return 0
            fi
        done
    fi
    return 1
}

redact() {
    # Do not put a local username or home path into saved logs.
    sed -E "s#${HOME//\//\\/}#\$HOME#g; s#/Users/[^/ ]+#\$HOME#g"
}

run_capture() {
    # Run a command, redact paths in the displayed/saved output, and preserve status.
    local tmp status
    tmp=$(mktemp)
    "$@" >"$tmp" 2>&1
    status=$?
    redact <"$tmp"
    rm -f "$tmp"
    return "$status"
}

snapshot() {
    local label="$1"
    printf '\n[%s]\n' "$label"
    if command -v sysctl >/dev/null 2>&1; then
        printf 'thermal_levels(cpu gpu io): '
        sysctl -n machdep.xcpm.cpu_thermal_level machdep.xcpm.gpu_thermal_level \
            machdep.xcpm.io_thermal_level 2>/dev/null | tr '\n' ' '
        printf '\n'
    fi
    if command -v ioreg >/dev/null 2>&1; then
        # AppleSmartBattery Temperature is reported in centi-degrees C.
        ioreg -r -c AppleSmartBattery -w 0 2>/dev/null |
            grep -E '"Temperature"|"CurrentCapacity"|"Cycle Count"|"ExternalConnected"' |
            grep -v 'Serial' | head -12 || true
    fi
    if command -v pmset >/dev/null 2>&1; then
        local therm_file therm_pid
        therm_file=$(mktemp)
        (pmset -g thermlog >"$therm_file" 2>&1) &
        therm_pid=$!
        sleep 1
        kill "$therm_pid" 2>/dev/null || true
        wait "$therm_pid" 2>/dev/null || true
        grep -E 'No thermal|No performance|CPU_Speed_Limit|GPU_Speed_Limit|CPU_Scheduler_Limit' \
            "$therm_file" | tail -12 || true
        rm -f "$therm_file"
    fi
}

if ! find_model; then
    echo "No GGUF model found. Pass a path or set LLAMA_MODEL." >&2
    usage >&2
    exit 2
fi

if [[ ! -r "$MODEL" ]]; then
    printf 'Model is not readable: %s\n' "$MODEL" | redact >&2
    exit 2
fi

LLAMA_BENCH="${LLAMA_BENCH:-$(command -v llama-bench 2>/dev/null || true)}"
LLAMA_COMPLETION="${LLAMA_COMPLETION:-$(command -v llama-completion 2>/dev/null || command -v llama-cli 2>/dev/null || true)}"
if [[ -z "$LLAMA_BENCH" || ! -x "$LLAMA_BENCH" ]]; then
    echo "llama-bench was not found. Set LLAMA_BENCH=/path/to/llama-bench." >&2
    exit 2
fi

mkdir -p "$RESULTS_DIR"
STAMP=$(date +%Y%m%d-%H%M%S)
OUT="$RESULTS_DIR/llama-$STAMP.log"
# Keep a copy while also showing the report to the terminal.
exec > >(tee "$OUT") 2>&1

printf '%s\n' 'Intel Mac llama.cpp benchmark'
printf 'model: %s\n' "$MODEL" | redact
printf 'model_size: '
stat -f '%z bytes' "$MODEL" 2>/dev/null || wc -c <"$MODEL"
printf 'started: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

printf '\n[hardware]\n'
printf 'architecture: '; uname -m
printf 'kernel: '; uname -sr
if command -v system_profiler >/dev/null 2>&1; then
    system_profiler SPHardwareDataType SPDisplaysDataType 2>/dev/null |
        grep -E 'Model Name|Model Identifier|Processor Name|Processor Speed|Total Number of Cores|Memory:|Chipset Model|VRAM \(Total\)|Metal Support' |
        grep -v -E 'Serial|UUID|Activation' || true
fi
# Automatically use the Homebrew MoltenVK ICD when it exists, unless the caller supplied one.
if [[ -z "${VULKAN_ICD:-}" && -f /usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ]]; then
    VULKAN_ICD=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
fi
if [[ -n "${VULKAN_ICD:-}" && -f "$VULKAN_ICD" ]]; then
    export VK_ICD_FILENAMES="$VULKAN_ICD"
fi

printf '\n[llama.cpp]\n'
if [[ -n "$LLAMA_COMPLETION" && -x "$LLAMA_COMPLETION" ]]; then
    run_capture "$LLAMA_COMPLETION" --version || true
else
    echo "version: llama-completion/llama-cli not found; using $LLAMA_BENCH"
fi
printf '\n[devices]\n'
run_capture "$LLAMA_BENCH" --list-devices || true

snapshot before

run_bench() {
    local name="$1" device="$2" ngl="$3" json status
    json=$(mktemp)
    printf '\n[%s benchmark]\n' "$name"
    if [[ "$name" == "vulkan" && -n "${VULKAN_ICD:-}" ]]; then
        export VK_ICD_FILENAMES="$VULKAN_ICD"
        printf 'VK_ICD_FILENAMES=%s\n' "$VULKAN_ICD" | redact
    fi
    "$LLAMA_BENCH" -m "$MODEL" -p "$PROMPT_TOKENS" -n "$GEN_TOKENS" \
        -r "$REPS" -t "$THREADS" -b "$BATCH" -ub "$UBATCH" \
        --device "$device" -ngl "$ngl" -fa "$FLASH_ATTN" --no-warmup -o json >"$json" 2>&1
    status=$?
    redact <"$json"
    rm -f "$json"
    printf 'benchmark_exit=%s\n' "$status"
    return "$status"
}

run_smoke() {
    local name="$1" device="$2" ngl="$3" output status
    local gpu_args=()
    if [[ "$name" != "cpu" ]]; then
        gpu_args=(-sm none -mg 0)
    fi
    [[ "$RUN_SMOKE" == "1" ]] || return 0
    [[ -n "$LLAMA_COMPLETION" && -x "$LLAMA_COMPLETION" ]] || {
        echo 'smoke test skipped: set LLAMA_COMPLETION to llama-completion or llama-cli'
        return 0
    }
    printf '\n[%s smoke test]\n' "$name"
    output=$(mktemp)
    if [[ "$name" == "vulkan" && -n "${VULKAN_ICD:-}" ]]; then
        export VK_ICD_FILENAMES="$VULKAN_ICD"
    fi
    # llama-completion exits after -n tokens.  llama-cli also accepts these flags
    # on current releases; older releases may simply omit the optional flags.
    # Use a natural prompt and inspect only text after the prompt.  This is a
    # deliberately small heuristic: it catches the non-letter garbage seen on
    # the discrete-AMD Metal path without assuming every GGUF answers identically.
    local smoke_prompt='In one sentence, explain why quantization helps local language models.'
    local response
    if [[ "$name" == "cpu" ]]; then
        "$LLAMA_COMPLETION" -m "$MODEL" --device "$device" -ngl "$ngl" \
            -t "$THREADS" -tb "$THREADS_BATCH" -c "$CONTEXT" -n 16 -s 42 \
            --temp 0 --no-conversation --no-perf -fa "$FLASH_ATTN_SMOKE" \
            -p "$smoke_prompt" >"$output" 2>&1
    else
        "$LLAMA_COMPLETION" -m "$MODEL" --device "$device" -ngl "$ngl" \
            "${gpu_args[@]}" -t "$THREADS" -tb "$THREADS_BATCH" \
            -c "$CONTEXT" -n 16 -s 42 \
            --temp 0 --no-conversation --no-perf -fa "$FLASH_ATTN_SMOKE" \
            -p "$smoke_prompt" >"$output" 2>&1
    fi
    status=$?
    redact <"$output"
    response=$(awk -v prompt="$smoke_prompt" '
        seen { print; exit }
        {
            pos = index($0, prompt)
            if (pos) {
                rest = substr($0, pos + length(prompt))
                if (rest ~ /[^[:space:]]/) { print rest; exit }
                seen = 1
            }
        }
    ' "$output" | tr -d '\r')
    # Trim leading whitespace before checking the first generated character.
    response="${response#"${response%%[![:space:]]*}"}"
    if [[ "$response" =~ ^[[:alpha:]] ]] && [[ "${#response}" -ge 8 ]]; then
        echo 'smoke_result=PASS (sentence-like text observed after prompt)'
    else
        echo 'smoke_result=FAIL (sentence-like text was not observed after prompt; inspect output above)'
        status=1
    fi
    rm -f "$output"
    return "$status"
}

run_backend() {
    local name="$1" device ngl status=0
    case "$name" in
        cpu) device=none; ngl=0 ;;
        vulkan) device="${VULKAN_DEVICE:-Vulkan0}"; ngl=99 ;;
        metal) device="${METAL_DEVICE:-MTL0}"; ngl=99 ;;
        *) echo "unknown backend: $name" >&2; return 2 ;;
    esac
    if [[ "$name" == "metal" && "$ALLOW_METAL" != "1" ]]; then
        echo
        echo '[metal] skipped: Metal is disabled by default because discrete AMD correctness must be verified.'
        echo '        Set ALLOW_METAL=1 only for an exploratory test.'
        return 0
    fi
    if [[ "$name" == "metal" ]]; then
        if [[ "$METAL_SAFE" == "1" ]]; then
            export GGML_METAL_CONCURRENCY_DISABLE=1
            echo '[metal] GGML_METAL_CONCURRENCY_DISABLE=1 (discrete-AMD safety workaround)'
        else
            unset GGML_METAL_CONCURRENCY_DISABLE
            echo '[metal] default concurrency enabled (expected to fail smoke on this dGPU)'
        fi
    fi
    run_bench "$name" "$device" "$ngl" || status=$?
    run_smoke "$name" "$device" "$ngl" || status=$?
    return "$status"
}

status=0
case "$BACKEND" in
    cpu|vulkan|metal)
        run_backend "$BACKEND" || status=$?
        ;;
    all)
        run_backend cpu || status=$?
        if [[ ! "$COOLDOWN_SECONDS" =~ ^0+$ ]]; then
            echo "cooldown: ${COOLDOWN_SECONDS}s before the next backend"
            sleep "$COOLDOWN_SECONDS"
        fi
        # Do not assume a Vulkan SDK is installed; the check still gives a useful CPU result.
        if "$LLAMA_BENCH" --list-devices 2>&1 | grep -q 'Vulkan'; then
            run_backend vulkan || status=$?
        else
            echo '[vulkan] skipped: no Vulkan device in llama.cpp build'
        fi
        if [[ "$ALLOW_METAL" == "1" && ! "$COOLDOWN_SECONDS" =~ ^0+$ ]]; then
            echo "cooldown: ${COOLDOWN_SECONDS}s before Metal"
            sleep "$COOLDOWN_SECONDS"
        fi
        run_backend metal || status=$?
        ;;
    *)
        echo "BACKEND must be cpu, vulkan, metal, or all." >&2
        status=2
        ;;
esac

snapshot after
printf '\nfinished: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
printf 'saved_log: %s\n' "$OUT" | redact
exit "$status"
