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
  COOLDOWN_SECONDS  fixed pause between backends in BACKEND=all (default: 15)
  COOLDOWN_TEMP_C   wait until the CPU is at or below this before a sustained
                    run; needs PowerGovernor. 0 disables (default: 70)
  COOLDOWN_MAX_SECONDS  ceiling on a temperature-gated wait (default: 180)
  COOLDOWN_POLL_SECONDS interval between temperature reads (default: 5)
  POWER_GOVERNOR    PowerGovernor executable (default: the installed .app, then PATH)
  POWER_PROFILE     cool, balanced, or performance to hold for the run and then
                    restore. Unset (default) means the harness only reads.
  METAL_DEVICE      Metal device name (default: MTL0)
  VULKAN_DEVICE     Vulkan device name (default: Vulkan0)
  VULKAN_ICD        optional MoltenVK ICD JSON path
  MVK_ARG_BUFFERS   MoltenVK Metal argument buffers, 0 or 1 (default: 0).
                    0 is the measured-faster default on the 5600M; see README.
  RESULTS_DIR       output directory (default: ./results)

Examples:
  ./run_benchmark.sh "$HOME/Models/Qwen2.5-7B-Q4_K_M.gguf"
  POWER_PROFILE=cool BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
  BACKEND=vulkan RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
  BACKEND=all RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
  BACKEND=metal ALLOW_METAL=1 RUN_SMOKE=1 ./run_benchmark.sh "$MODEL"
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

load_config() {
    # The single writer for the env contract: defaults, validation, and tool
    # discovery. Returns nonzero (with a stderr message) on an invalid config
    # so callers and tests can assert the contract.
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
    # Thermal gating is read-only: it needs PowerGovernor to report a CPU
    # temperature and does nothing at all without it, so a fresh clone behaves
    # exactly as before. 70C is comfortably above this machine's idle.
    COOLDOWN_TEMP_C="${COOLDOWN_TEMP_C:-70}"
    COOLDOWN_MAX_SECONDS="${COOLDOWN_MAX_SECONDS:-180}"
    COOLDOWN_POLL_SECONDS="${COOLDOWN_POLL_SECONDS:-5}"
    POWER_GOVERNOR="${POWER_GOVERNOR:-$(pg_discover)}"
    POWER_PROFILE="${POWER_PROFILE:-}"
    PG_TIMEOUT="${PG_TIMEOUT:-20}"
    # Default OFF: disabling MoltenVK's Metal argument buffers measures 63-80%
    # faster prompt processing on this discrete AMD GPU with bit-identical
    # output. See README "MoltenVK argument buffers" and RESULTS.md.
    MVK_ARG_BUFFERS="${MVK_ARG_BUFFERS:-0}"
    RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results}"

    if [[ ! "$COOLDOWN_SECONDS" =~ ^[0-9]+$ ]]; then
        echo "COOLDOWN_SECONDS must be a non-negative integer: $COOLDOWN_SECONDS" >&2
        return 2
    fi

    local seconds
    for seconds in COOLDOWN_TEMP_C COOLDOWN_MAX_SECONDS COOLDOWN_POLL_SECONDS PG_TIMEOUT; do
        eval "local value=\${$seconds}"
        if [[ ! "$value" =~ ^[0-9]+$ ]]; then
            echo "$seconds must be a non-negative integer: $value" >&2
            return 2
        fi
    done

    if [[ "$COOLDOWN_POLL_SECONDS" == "0" && "$COOLDOWN_TEMP_C" != "0" ]]; then
        echo "COOLDOWN_POLL_SECONDS must be positive when COOLDOWN_TEMP_C gating is on." >&2
        return 2
    fi

    case "$POWER_PROFILE" in
        ''|cool|balanced|performance) ;;
        *)
            echo "POWER_PROFILE must be cool, balanced, or performance: $POWER_PROFILE" >&2
            return 2
            ;;
    esac

    # Asking for a profile the harness has no way to set is a config error, not
    # something to discover halfway through a benchmark.
    if [[ -n "$POWER_PROFILE" ]] && ! pg_available; then
        echo "POWER_PROFILE=$POWER_PROFILE needs PowerGovernor. Set POWER_GOVERNOR=/path/to/PowerGovernor." >&2
        return 2
    fi

    case "$MVK_ARG_BUFFERS" in
        0|1) ;;
        *)
            echo "MVK_ARG_BUFFERS must be 0 or 1: $MVK_ARG_BUFFERS" >&2
            return 2
            ;;
    esac

    case "$FLASH_ATTN" in
        0) FLASH_ATTN_SMOKE=off ;;
        1) FLASH_ATTN_SMOKE=on ;;
        *)
            echo "FLASH_ATTN must be 0 or 1: $FLASH_ATTN" >&2
            return 2
            ;;
    esac

    LLAMA_BENCH="${LLAMA_BENCH:-$(command -v llama-bench 2>/dev/null || true)}"
    LLAMA_COMPLETION="${LLAMA_COMPLETION:-$(command -v llama-completion 2>/dev/null || command -v llama-cli 2>/dev/null || true)}"
    if [[ -z "$LLAMA_BENCH" || ! -x "$LLAMA_BENCH" ]]; then
        echo "llama-bench was not found. Set LLAMA_BENCH=/path/to/llama-bench." >&2
        return 2
    fi
    return 0
}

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

# --- logging seam ------------------------------------------------------------
# Output funnel: every emitted line passes through redact() here, so callers
# never pipe to redact themselves. Interface:
#   log msg           -> redacted message to stdout (redirect with >&2)
#   report_file path  -> redacted contents of a file to stdout
#   run_capture cmd   -> run a command, redact its output, return its status
# redact() is internal to this seam.
log() {
    printf '%s\n' "$*" | redact
}

report_file() {
    redact <"$1"
}

# --- power governor seam -----------------------------------------------------
# Thermal telemetry and opt-in power-profile control, backed by the PowerGovernor
# app (github: ChargeGuard) and its read-only command-line diagnostics. This is
# the only place that knows PowerGovernor exists; callers ask for a temperature
# or a pause, never for a report line. Interface:
#   pg_discover           -> path to a PowerGovernor executable, or empty
#   pg_available          -> 0 when POWER_GOVERNOR is usable
#   pg_cpu_temp           -> CPU temperature in degrees C, or empty
#   pg_snapshot           -> thermal/power lines for snapshot()
#   pg_apply_profile      -> holds POWER_PROFILE for the run (opt-in)
#   pg_restore_profile    -> puts the profile back
#   thermal_pause label   -> fixed pause, then wait for the machine to cool
#   thermal_gate label    -> wait for the machine to cool, with no fixed pause
# Every invocation is time-bounded. A PowerGovernor build older than its
# control surface does not reject an unknown verb: it falls through and launches
# the menu-bar app instead of answering, which would otherwise hang a benchmark
# forever.
pg_discover() {
    local candidate
    for candidate in \
        "$HOME/Applications/PowerGovernor.app/Contents/MacOS/PowerGovernor" \
        "/Applications/PowerGovernor.app/Contents/MacOS/PowerGovernor"
    do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    command -v PowerGovernor 2>/dev/null || true
}

pg_available() {
    [[ -n "${POWER_GOVERNOR:-}" && -x "${POWER_GOVERNOR:-}" ]]
}

pg_run() {
    # PowerGovernor with a hard time bound; macOS ships no timeout(1). Prints
    # whatever was produced and returns 124 when the bound was hit.
    local out job watcher status
    out=$(mktemp)
    "$POWER_GOVERNOR" "$@" >"$out" 2>&1 &
    job=$!
    { sleep "$PG_TIMEOUT"; kill -9 "$job"; } >/dev/null 2>&1 &
    watcher=$!
    wait "$job" 2>/dev/null
    status=$?
    { kill "$watcher"; wait "$watcher"; } >/dev/null 2>&1
    cat "$out"
    rm -f "$out"
    # 137 is SIGKILL, i.e. the watcher fired.
    [[ "$status" == "137" ]] && return 124
    return "$status"
}

pg_cpu_temp() {
    # The CPU field of PowerGovernor's `temps=` line, e.g. `temps=CPU:56.8, GPU:54.9`.
    # Empty when PowerGovernor is absent, too old to print the line, or the SMC
    # did not report that sensor -- callers treat empty as "no reading", never
    # as a cold machine.
    pg_available || return 0
    pg_run --hardware-status 2>/dev/null | awk '
        /^temps=/ {
            sub(/^temps=/, "")
            n = split($0, sensors, ", ")
            for (i = 1; i <= n; i++) {
                if (sensors[i] ~ /^CPU:/) {
                    sub(/^CPU:/, "", sensors[i])
                    print sensors[i]
                    exit
                }
            }
        }
    '
}

pg_hotter_than() {
    # Float comparison; bash has no arithmetic for the decimals SMC reports.
    awk -v have="$1" -v want="$2" 'BEGIN { exit !(have > want) }'
}

pg_snapshot() {
    # Fans, temperatures, package watts, and per-GPU activity/VRAM, recorded
    # alongside the kernel thermal levels so a saved log says whether a slow
    # run was a throttled one.
    pg_available || return 0
    local report
    report=$(pg_run --hardware-status 2>/dev/null) || {
        log 'power_governor: no answer within PG_TIMEOUT; skipped'
        return 0
    }
    log "power_governor: $POWER_GOVERNOR"
    printf '%s\n' "$report" | grep -E '^(fans|temps|cpuWatts|gpus|powerLimits)=' | redact || true
}

pg_current_profile() {
    pg_run --status 2>/dev/null | awk -F= '/^acProfile=/ { print $2; exit }'
}

pg_apply_profile() {
    # Opt-in: nothing here runs unless POWER_PROFILE was set.
    [[ -n "$POWER_PROFILE" ]] || return 0
    local before
    before=$(pg_current_profile)
    if [[ -z "$before" ]]; then
        echo "POWER_PROFILE=$POWER_PROFILE was requested, but the current profile could not be read." >&2
        echo "  PowerGovernor --status did not answer; a build older than its control surface" >&2
        echo "  launches the menu-bar app instead. Refusing to change a setting the harness" >&2
        echo "  would then be unable to put back." >&2
        return 2
    fi
    PG_PROFILE_RESTORE="$before"
    if [[ "$before" == "$POWER_PROFILE" ]]; then
        log "power_profile: already $POWER_PROFILE"
        PG_PROFILE_RESTORE=""
        return 0
    fi
    if ! pg_run --profile "$POWER_PROFILE" >/dev/null; then
        echo "power_profile: PowerGovernor refused --profile $POWER_PROFILE" >&2
        PG_PROFILE_RESTORE=""
        return 2
    fi
    log "power_profile: $before -> $POWER_PROFILE (restored on exit)"
    return 0
}

pg_restore_profile() {
    [[ -n "${PG_PROFILE_RESTORE:-}" ]] || return 0
    local previous="$PG_PROFILE_RESTORE"
    # Cleared first: an interrupted restore must not be retried by a second
    # signal into the same trap.
    PG_PROFILE_RESTORE=""
    if pg_run --profile "$previous" >/dev/null; then
        log "power_profile: restored to $previous"
    else
        log "power_profile: could not restore $previous -- set it from the PowerGovernor menu" >&2
    fi
}

thermal_gate() {
    # Wait for the machine to actually shed the heat of the last run. A fixed
    # sleep only guesses at this; the guess is wrong in both directions, which
    # is what makes back-to-back backend results hard to compare. Bounded by
    # COOLDOWN_MAX_SECONDS so a warm room cannot stall the harness, and a
    # no-op whenever no temperature can be read.
    local label="$1" waited="${2:-0}" temp
    [[ "$COOLDOWN_TEMP_C" == "0" ]] && return 0
    pg_available || return 0
    temp=$(pg_cpu_temp)
    if [[ -z "$temp" ]]; then
        log "cooldown: no CPU temperature reported; not waiting on one before $label"
        return 0
    fi
    while pg_hotter_than "$temp" "$COOLDOWN_TEMP_C"; do
        if [[ "$waited" -ge "$COOLDOWN_MAX_SECONDS" ]]; then
            echo "cooldown: CPU still ${temp}C after ${waited}s (target ${COOLDOWN_TEMP_C}C); starting $label anyway"
            return 0
        fi
        echo "cooldown: CPU ${temp}C above ${COOLDOWN_TEMP_C}C, waiting before $label (${waited}s elapsed)"
        sleep "$COOLDOWN_POLL_SECONDS"
        waited=$(( waited + COOLDOWN_POLL_SECONDS ))
        temp=$(pg_cpu_temp)
        if [[ -z "$temp" ]]; then
            log "cooldown: temperature reads stopped; starting $label"
            return 0
        fi
    done
    echo "cooldown: CPU ${temp}C at or below ${COOLDOWN_TEMP_C}C after ${waited}s"
    return 0
}

thermal_pause() {
    # The between-backend pause: the fixed sleep is the floor, the temperature
    # gate decides whether it was enough.
    local label="$1" waited=0
    if [[ ! "$COOLDOWN_SECONDS" =~ ^0+$ ]]; then
        echo "cooldown: ${COOLDOWN_SECONDS}s before $label"
        sleep "$COOLDOWN_SECONDS"
        waited="$COOLDOWN_SECONDS"
    fi
    thermal_gate "$label" "$waited"
}

# --- backend module ----------------------------------------------------------
# Deepened module: backend identity (device/ngl), per-backend environment
# quirks, and the "all" dispatch live behind one seam. Interface:
#   run_backend name    -> drives cpu | vulkan | metal | all
#   backend_config name -> writes BC_DEVICE / BC_NGL for the resolved name
# Everything else is internal and not part of the interface.
backend_config() {
    # Resolve a backend name to its {device, ngl}, written to BC_DEVICE /
    # BC_NGL (kept as plain scalars so the module runs on macOS system bash 3.2,
    # which lacks namerefs and associative arrays). Returns 2 on unknown name.
    case "$1" in
        cpu)    BC_DEVICE=none; BC_NGL=0 ;;
        vulkan) BC_DEVICE="${VULKAN_DEVICE:-Vulkan0}"; BC_NGL=99 ;;
        metal)  BC_DEVICE="${METAL_DEVICE:-MTL0}"; BC_NGL=99 ;;
        *) return 2 ;;
    esac
    return 0
}

backend_ensure_env() {
    # Apply per-backend environment quirks. Owned here so the logic does not
    # leak into callers or the prologue.
    local name="$1"
    if [[ "$name" == "vulkan" ]]; then
        if [[ -z "${VULKAN_ICD:-}" && -f /usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ]]; then
            VULKAN_ICD=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
        fi
        if [[ -n "${VULKAN_ICD:-}" && -f "$VULKAN_ICD" ]]; then
            export VK_ICD_FILENAMES="$VULKAN_ICD"
        fi
        # MoltenVK's Metal argument buffers (default-on since MoltenVK 1.2.11)
        # are a measured regression for llama.cpp's batch-GEMM prompt path on
        # this discrete AMD GPU. Disabling costs one slower first sample per
        # process, then holds a large steady-state prompt-processing win.
        if [[ "${MVK_ARG_BUFFERS:-0}" == "0" ]]; then
            export MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0
        else
            unset MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS
        fi
    elif [[ "$name" == "metal" ]]; then
        if [[ "$METAL_SAFE" == "1" ]]; then
            export GGML_METAL_CONCURRENCY_DISABLE=1
        else
            unset GGML_METAL_CONCURRENCY_DISABLE
        fi
    fi
}

run_bench() {
    local name="$1" device="$2" ngl="$3" json status
    # bash 3.2 (the only bash on macOS) treats "${empty[@]}" as an unbound
    # variable under `set -u`, which killed the cpu leg before llama-bench ran.
    # ${extra[@]+...} expands to nothing when the array is empty.
    local extra=()
    # Pin every tensor (including the large token-embd tensor) to the GPU so the
    # run is genuinely GPU-only and not silently falling back to CPU. See RESULTS.md.
    if [[ "$name" != "cpu" ]]; then
        extra+=( -sm none -mg 0 -ot "token_embd.weight=$device" )
    fi
    json=$(mktemp)
    printf '\n[%s benchmark]\n' "$name"
    if [[ "$name" == "vulkan" && -n "${VK_ICD_FILENAMES:-}" ]]; then
        log "VK_ICD_FILENAMES=$VK_ICD_FILENAMES"
    fi
    "$LLAMA_BENCH" -m "$MODEL" -p "$PROMPT_TOKENS" -n "$GEN_TOKENS" \
        -r "$REPS" -t "$THREADS" -b "$BATCH" -ub "$UBATCH" \
        --device "$device" -ngl "$ngl" -fa "$FLASH_ATTN" --no-warmup -o json ${extra[@]+"${extra[@]}"} >"$json" 2>&1
    status=$?
    report_file "$json"
    rm -f "$json"
    printf 'benchmark_exit=%s\n' "$status"
    return "$status"
}

build_completion_args() {
    # Build the llama-completion invocation for a backend into COMPLETION_ARGS
    # (indexed array). The only per-backend difference is the gpu args, folded
    # in here so run_smoke calls this once instead of duplicating the line.
    local name="$1" device="$2" ngl="$3" prompt="$4"
    COMPLETION_ARGS=( -m "$MODEL" --device "$device" -ngl "$ngl" )
    if [[ "$name" != "cpu" ]]; then
        COMPLETION_ARGS+=( -sm none -mg 0 )
    fi
    COMPLETION_ARGS+=(
        -t "$THREADS" -tb "$THREADS_BATCH"
        -c "$CONTEXT" -n 16 -s 42
        --temp 0 --no-conversation --no-perf -fa "$FLASH_ATTN_SMOKE"
        -p "$prompt"
    )
}

run_smoke() {
    local name="$1" device="$2" ngl="$3" output status
    [[ "$RUN_SMOKE" == "1" ]] || return 0
    [[ -n "$LLAMA_COMPLETION" && -x "$LLAMA_COMPLETION" ]] || {
        log 'smoke test skipped: set LLAMA_COMPLETION to llama-completion or llama-cli'
        return 0
    }
    printf '\n[%s smoke test]\n' "$name"
    output=$(mktemp)
    # llama-completion exits after -n tokens.  llama-cli also accepts these flags
    # on current releases; older releases may simply omit the optional flags.
    # Use a natural prompt and inspect only text after the prompt.  This is a
    # deliberately small heuristic: it catches the non-letter garbage seen on
    # the discrete-AMD Metal path without assuming every GGUF answers identically.
    local smoke_prompt='In one sentence, explain why quantization helps local language models.'
    local response
    build_completion_args "$name" "$device" "$ngl" "$smoke_prompt"
    "$LLAMA_COMPLETION" "${COMPLETION_ARGS[@]}" >"$output" 2>&1
    status=$?
    report_file "$output"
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

run_all_backends() {
    local status=0
    run_backend cpu || status=$?
    thermal_pause "the next backend"
    # Do not assume a Vulkan SDK is installed; the check still gives a useful CPU result.
    if "$LLAMA_BENCH" --list-devices 2>&1 | grep -q 'Vulkan'; then
        run_backend vulkan || status=$?
    else
        echo '[vulkan] skipped: no Vulkan device in llama.cpp build'
    fi
    if [[ "$ALLOW_METAL" == "1" ]]; then
        thermal_pause "Metal"
    fi
    run_backend metal || status=$?
    return "$status"
}

run_backend() {
    local name="$1"
    if [[ "$name" == "all" ]]; then
        run_all_backends
        return $?
    fi
    if ! backend_config "$name"; then
        echo "BACKEND must be cpu, vulkan, metal, or all." >&2
        return 2
    fi
    if [[ "$name" == "metal" && "$ALLOW_METAL" != "1" ]]; then
        echo
        echo '[metal] skipped: Metal is disabled by default because discrete AMD correctness must be verified.'
        echo '        Set ALLOW_METAL=1 only for an exploratory test.'
        return 0
    fi
    backend_ensure_env "$name"
    local status=0
    run_bench "$name" "$BC_DEVICE" "$BC_NGL" || status=$?
    run_smoke "$name" "$BC_DEVICE" "$BC_NGL" || status=$?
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
    pg_snapshot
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

main() {
    load_config "$@" || exit $?

    if ! find_model; then
        echo "No GGUF model found. Pass a path or set LLAMA_MODEL." >&2
        usage >&2
        exit 2
    fi

    if [[ ! -r "$MODEL" ]]; then
        log "Model is not readable: $MODEL" >&2
        exit 2
    fi

    mkdir -p "$RESULTS_DIR"
    STAMP=$(date +%Y%m%d-%H%M%S)
    OUT="$RESULTS_DIR/llama-$STAMP.log"
    # Keep a copy while also showing the report to the terminal.
    exec > >(tee "$OUT") 2>&1

    printf '%s\n' 'Intel Mac llama.cpp benchmark'
    log "model: $MODEL"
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
    backend_ensure_env vulkan
    if [[ -n "${VK_ICD_FILENAMES:-}" ]]; then
        log "VK_ICD_FILENAMES=$VK_ICD_FILENAMES"
    fi

    printf '\n[llama.cpp]\n'
    if [[ -n "$LLAMA_COMPLETION" && -x "$LLAMA_COMPLETION" ]]; then
        run_capture "$LLAMA_COMPLETION" --version || true
    else
        echo "version: llama-completion/llama-cli not found; using $LLAMA_BENCH"
    fi
    printf '\n[devices]\n'
    run_capture "$LLAMA_BENCH" --list-devices || true

    # Held for the run and handed back on the way out, including on ^C, so an
    # interrupted benchmark does not leave the machine clamped.
    if [[ -n "$POWER_PROFILE" ]]; then
        pg_apply_profile || exit $?
        trap 'pg_restore_profile' EXIT
        trap 'exit 130' INT TERM
    fi

    snapshot before

    # Start from a comparable thermal baseline instead of inheriting whatever
    # the machine was doing a moment ago.
    thermal_gate "$BACKEND"

    local status=0
    run_backend "$BACKEND" || status=$?

    snapshot after
    printf '\nfinished: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    log "saved_log: $OUT"
    exit "$status"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
