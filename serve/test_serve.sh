#!/usr/bin/env bash
# Zero-dependency tests for serve-llama.sh. Stub llama-server/ip on PATH; DRY_RUN
# only, so no server is ever started. Run with: bash test_serve.sh
set -u
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/bin"
printf '#!/usr/bin/env bash\necho "STUB llama-server $*"\n' > "$TMP/bin/llama-server"
cat > "$TMP/bin/ip" <<'S'
#!/usr/bin/env bash
[[ "$*" == *"dev wlan0"* ]] && echo "3: wlan0    inet 192.168.1.50/24 brd 192.168.1.255 scope global wlan0"
exit 0
S
chmod +x "$TMP/bin/"*; PATH="$TMP/bin:$PATH"
touch "$TMP/model.gguf"
KEY=0123456789abcdef0123456789abcdef0123

PASS=0 FAIL=0
assert() { # name, condition-rc
    if [[ $2 -eq 0 ]]; then PASS=$((PASS+1)); echo "ok   $1"; else FAIL=$((FAIL+1)); echo "FAIL $1"; fi
}
mkenv() { # file, lines...
    local f=$1; shift; printf '%s\n' "$@" > "$f"; chmod "${MODE:-600}" "$f"
}
run() { # env-file; extra env via caller
    env -i PATH="$PATH" HOME="$TMP" TMPDIR="$TMP" DRY_RUN=1 LLAMA_ENV_FILE="$1" "${@:2}" \
        bash "$HERE/serve-llama.sh" 2>&1
}
BASE=("LLAMA_MODEL=$TMP/model.gguf" "LLAMA_BIND_ADDR=192.168.1.50")

mkenv "$TMP/ok.env" "LLAMA_API_KEY=$KEY" "${BASE[@]}"
out=$(run "$TMP/ok.env"); rc=$?
assert "valid config starts (dry-run)" $rc
[[ $out == *"--host 192.168.1.50"* ]]; assert "binds the given LAN address" $?
[[ $out == *"--device Vulkan0"* && $out == *"-ngl 99"* && $out == *"--no-mmap"* ]]; assert "VRAM envelope flags present" $?
[[ $out != *"$KEY"* ]]; assert "key not in argv" $?
[[ $out == *"--api-key-file"* ]]; assert "key passed via file" $?

mkenv "$TMP/nokey.env" "${BASE[@]}"
out=$(run "$TMP/nokey.env"); rc=$?
[[ $rc -ne 0 && $out == *"LLAMA_API_KEY missing"* ]]; assert "refuses without key" $?

mkenv "$TMP/empty.env" "LLAMA_API_KEY=" "${BASE[@]}"
run "$TMP/empty.env" >/dev/null; [[ $? -ne 0 ]]; assert "refuses empty key" $?

mkenv "$TMP/short.env" "LLAMA_API_KEY=abc" "${BASE[@]}"
run "$TMP/short.env" >/dev/null; [[ $? -ne 0 ]]; assert "refuses short key" $?

MODE=644 mkenv "$TMP/open.env" "LLAMA_API_KEY=$KEY" "${BASE[@]}"
out=$(run "$TMP/open.env"); [[ $? -ne 0 && $out == *"must be 0600"* ]]; assert "refuses world-readable env file" $?

run "$TMP/missing.env" >/dev/null; [[ $? -ne 0 ]]; assert "refuses missing env file" $?

mkenv "$TMP/wild.env" "LLAMA_API_KEY=$KEY" "LLAMA_MODEL=$TMP/model.gguf" "LLAMA_BIND_ADDR=0.0.0.0"
out=$(run "$TMP/wild.env"); [[ $? -ne 0 && $out == *"refusing to bind 0.0.0.0"* ]]; assert "refuses 0.0.0.0 by default" $?
out=$(run "$TMP/wild.env" LLAMA_ALLOW_WILDCARD=1); [[ $? -eq 0 && $out == *"--host 0.0.0.0"* ]]; assert "0.0.0.0 only with explicit override" $?

mkenv "$TMP/nobind.env" "LLAMA_API_KEY=$KEY" "LLAMA_MODEL=$TMP/model.gguf"
run "$TMP/nobind.env" >/dev/null; [[ $? -ne 0 ]]; assert "refuses when no bind configured" $?

mkenv "$TMP/iface.env" "LLAMA_API_KEY=$KEY" "LLAMA_MODEL=$TMP/model.gguf" "LLAMA_BIND_IFACE=wlan0"
out=$(run "$TMP/iface.env"); [[ $out == *"--host 192.168.1.50"* ]]; assert "interface name resolves to its IPv4" $?
mkenv "$TMP/badif.env" "LLAMA_API_KEY=$KEY" "LLAMA_MODEL=$TMP/model.gguf" "LLAMA_BIND_IFACE=nope0"
run "$TMP/badif.env" >/dev/null; [[ $? -ne 0 ]]; assert "refuses unknown interface" $?

mkenv "$TMP/ctx.env" "LLAMA_API_KEY=$KEY" "${BASE[@]}" "LLAMA_CTX=32768"
run "$TMP/ctx.env" >/dev/null; [[ $? -ne 0 ]]; assert "refuses ctx beyond VRAM envelope" $?

echo "passed=$PASS failed=$FAIL"; [[ $FAIL -eq 0 ]]
