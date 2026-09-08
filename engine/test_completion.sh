#!/usr/bin/env bash
# Zero-dependency tests for build_completion_args in run_benchmark.sh.
# Asserts the completion invocation is built once, with the per-backend
# gpu args folded in (cpu omits them; vulkan/metal add -sm none -mg 0).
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

source "$SCRIPT_DIR/run_benchmark.sh"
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

prompt='Why does quantization help?'

# cpu: no gpu args, ngl 0, flash attention off.
build_completion_args cpu none 0 "$prompt"
assert "cpu omits -sm none" '[[ "${COMPLETION_ARGS[*]}" != *"-sm none"* ]]'
assert "cpu uses ngl 0"     '[[ "${COMPLETION_ARGS[*]}" == *"-ngl 0"* ]]'
assert "cpu carries prompt"  '[[ "${COMPLETION_ARGS[*]}" == *"-p $prompt"* ]]'
assert "cpu sets -fa off"    '[[ "${COMPLETION_ARGS[*]}" == *"-fa off"* ]]'

# vulkan: gpu args present, ngl 99.
build_completion_args vulkan Vulkan0 99 "$prompt"
assert "vulkan adds -sm none -mg 0" '[[ "${COMPLETION_ARGS[*]}" == *"-sm none"*"-mg 0"* ]]'
assert "vulkan uses ngl 99"         '[[ "${COMPLETION_ARGS[*]}" == *"-ngl 99"* ]]'

# metal: gpu args present too.
build_completion_args metal MTL0 99 "$prompt"
assert "metal adds -sm none -mg 0"  '[[ "${COMPLETION_ARGS[*]}" == *"-sm none"*"-mg 0"* ]]'

rm -rf "$STUB_DIR"
if [[ "$fail" -eq 0 ]]; then
    echo "all completion-args tests passed"
    exit 0
else
    echo "completion-args tests FAILED"
    exit 1
fi
