#!/usr/bin/env bash
# Zero-dependency tests for load_config in run_benchmark.sh.
# Stubs llama-bench/llama-cli on PATH and asserts the env contract:
# defaults, overrides, validation failures, and tool discovery.
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"

STUB_DIR=$(mktemp -d)
cat > "$STUB_DIR/llama-bench" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
cat > "$STUB_DIR/llama-cli" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$STUB_DIR/llama-bench" "$STUB_DIR/llama-cli"
PATH="$STUB_DIR:$PATH"

# Source the harness for its function definitions without running main.
source "$SCRIPT_DIR/run_benchmark.sh"

fail=0
assert() {
    local desc="$1" cond="$2"
    if eval "$cond"; then
        echo "PASS: $desc"
    else
        echo "FAIL: $desc"
        fail=1
    fi
}

# --- defaults when env is unset -------------------------------------------
load_config
assert "default BACKEND is cpu"        '[[ "$BACKEND" == "cpu" ]]'
assert "default THREADS is 8"          '[[ "$THREADS" == "8" ]]'
assert "default METAL_SAFE is 1"       '[[ "$METAL_SAFE" == "1" ]]'
assert "default COOLDOWN_SECONDS is 15" '[[ "$COOLDOWN_SECONDS" == "15" ]]'
assert "default RESULTS_DIR under SCRIPT_DIR" '[[ "$RESULTS_DIR" == "$SCRIPT_DIR/results" ]]'
assert "FLASH_ATTN_SMOKE off by default" '[[ "$FLASH_ATTN_SMOKE" == "off" ]]'
assert "MVK_ARG_BUFFERS defaults to 0" '[[ "$MVK_ARG_BUFFERS" == "0" ]]'
assert "default COOLDOWN_TEMP_C is 70" '[[ "$COOLDOWN_TEMP_C" == "70" ]]'
assert "default COOLDOWN_MAX_SECONDS is 180" '[[ "$COOLDOWN_MAX_SECONDS" == "180" ]]'
assert "POWER_PROFILE is unset by default (the harness only reads)" '[[ -z "$POWER_PROFILE" ]]'
assert "LLAMA_BENCH discovered on PATH" '[[ "$LLAMA_BENCH" == "$STUB_DIR/llama-bench" ]]'
assert "LLAMA_COMPLETION discovered on PATH" '[[ "$LLAMA_COMPLETION" == "$STUB_DIR/llama-cli" ]]'

# --- env overrides honored (set persistently; a temporary VAR=val prefix is
#     reverted after the call, so it would not survive into the assert) ------
BACKEND=vulkan
THREADS=4
load_config
assert "BACKEND override honored" '[[ "$BACKEND" == "vulkan" ]]'
assert "THREADS override honored" '[[ "$THREADS" == "4" ]]'

# --- validation failures return nonzero -----------------------------------
COOLDOWN_SECONDS=abc load_config; rc=$?
assert "non-integer COOLDOWN rejected" '[[ $rc -eq 2 ]]'

FLASH_ATTN=2 load_config; rc=$?
assert "invalid FLASH_ATTN rejected"   '[[ $rc -eq 2 ]]'

MVK_ARG_BUFFERS=2 load_config; rc=$?
assert "invalid MVK_ARG_BUFFERS rejected" '[[ $rc -eq 2 ]]'

# --- missing llama-bench rejected (must unset so the discovery fallback runs)
unset LLAMA_BENCH LLAMA_COMPLETION
PATH=/usr/bin:/bin load_config; rc=$?
assert "missing llama-bench rejected"  '[[ $rc -eq 2 ]]'

rm -rf "$STUB_DIR"
if [[ "$fail" -eq 0 ]]; then
    echo "all config tests passed"
    exit 0
else
    echo "config tests FAILED"
    exit 1
fi
