#!/usr/bin/env bash
# Zero-dependency tests for the backend module in run_benchmark.sh.
# Stubs llama-bench/llama-completion on PATH and asserts the registry,
# the metal skip, and the vulkan-presence gate. Run with: bash test_backend.sh
set -u

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# Stub binaries must exist on PATH BEFORE sourcing the harness, because the
# harness resolves LLAMA_BENCH / LLAMA_COMPLETION at load time.
STUB_DIR=$(mktemp -d)
cat > "$STUB_DIR/llama-bench" <<'EOF'
#!/usr/bin/env bash
if [[ "$1" == "--list-devices" ]]; then
    if [[ -n "${STUB_HAS_VULKAN:-}" ]]; then
        echo "Vulkan0: Vulkan"
    else
        echo "none"
    fi
    exit 0
fi
echo "stub llama-bench: $*"
exit 0
EOF
cat > "$STUB_DIR/llama-completion" <<'EOF'
#!/usr/bin/env bash
echo "stub llama-completion: $*"
exit 0
EOF
chmod +x "$STUB_DIR/llama-bench" "$STUB_DIR/llama-completion"
PATH="$STUB_DIR:$PATH"

# Source the harness for its function definitions without running main.
source "$SCRIPT_DIR/run_benchmark.sh"

# main() normally discovers these; set them to the stubs so run_bench can run
# when the backend module is exercised directly.
LLAMA_BENCH="$STUB_DIR/llama-bench"
LLAMA_COMPLETION="$STUB_DIR/llama-cli"

# load_config is the single writer of the env contract; call it explicitly
# because sourcing the harness does not run main().
load_config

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

# --- registry: backend_config writes BC_DEVICE / BC_NGL -------------------
backend_config cpu
assert "cpu device is none"        '[[ "$BC_DEVICE" == "none" ]]'
assert "cpu ngl is 0"              '[[ "$BC_NGL" == "0" ]]'

backend_config vulkan
assert "vulkan device defaults to Vulkan0" '[[ "$BC_DEVICE" == "Vulkan0" ]]'
assert "vulkan ngl is 99"          '[[ "$BC_NGL" == "99" ]]'

backend_config metal
assert "metal device defaults to MTL0"     '[[ "$BC_DEVICE" == "MTL0" ]]'
assert "metal ngl is 99"           '[[ "$BC_NGL" == "99" ]]'

# VULKAN_DEVICE / METAL_DEVICE overrides flow through the registry.
VULKAN_DEVICE=CustomV; backend_config vulkan
assert "VULKAN_DEVICE override is honoured" '[[ "$BC_DEVICE" == "CustomV" ]]'
METAL_DEVICE=CustomM; backend_config metal
assert "METAL_DEVICE override is honoured" '[[ "$BC_DEVICE" == "CustomM" ]]'

# Unknown backend is rejected with status 2.
backend_config bogus; rc=$?
assert "unknown backend returns 2" '[[ $rc -eq 2 ]]'

# --- vulkan leg disables MoltenVK argument buffers by default --------------
unset MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS
MVK_ARG_BUFFERS=0 backend_ensure_env vulkan
assert "vulkan disables Metal argument buffers by default" \
    '[[ "${MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS:-unset}" == "0" ]]'

MVK_ARG_BUFFERS=1 backend_ensure_env vulkan
assert "MVK_ARG_BUFFERS=1 leaves argument buffers at the MoltenVK default" \
    '[[ "${MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS:-unset}" == "unset" ]]'

# The cpu leg must not touch the MoltenVK setting at all.
unset MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS
MVK_ARG_BUFFERS=0 backend_ensure_env cpu
assert "cpu leg does not set the MoltenVK argument-buffer variable" \
    '[[ "${MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS:-unset}" == "unset" ]]'

# --- metal skip when ALLOW_METAL is unset ----------------------------------
ALLOW_METAL=0
out=$(run_backend metal)
assert "metal skipped when ALLOW_METAL is unset" '[[ "$out" == *"[metal] skipped"* ]]'

# --- vulkan-presence gate inside run_all_backends --------------------------
# No Vulkan device reported -> vulkan leg is skipped. (export, because a
# temporary VAR=val assignment is not propagated into a command substitution.)
export STUB_HAS_VULKAN=
out=$(run_all_backends)
assert "all skips vulkan when no Vulkan device present" '[[ "$out" == *"[vulkan] skipped"* ]]'

# Vulkan device reported -> vulkan leg runs (stub executes).
export STUB_HAS_VULKAN=1
out=$(run_all_backends)
assert "all runs vulkan when a Vulkan device is present" '[[ "$out" != *"[vulkan] skipped"* ]]'
export STUB_HAS_VULKAN=

# --- unknown backend via run_backend ---------------------------------------
out=$(run_backend bogus 2>&1); rc=$?
assert "run_backend rejects unknown backend with 2" '[[ $rc -eq 2 && "$out" == *"BACKEND must be"* ]]'

rm -rf "$STUB_DIR"
if [[ "$fail" -eq 0 ]]; then
    echo "all backend tests passed"
    exit 0
else
    echo "backend tests FAILED"
    exit 1
fi
