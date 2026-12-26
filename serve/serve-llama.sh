#!/usr/bin/env bash
# Launch llama-server on Vulkan0 inside the VRAM envelope, bound to a LAN
# address, with a mandatory API key. Refuses to start without a key.
# Sourceable for tests (main only runs when executed). DRY_RUN=1 prints the command.
set -u

# Parse KEY=VALUE lines without sourcing (the file is data, not code).
read_env_file() {
    local f=$1 line k v
    while IFS= read -r line || [[ -n $line ]]; do
        [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
        k=${line%%=*}; v=${line#*=}
        k=${k//[[:space:]]/}
        v=${v#\"}; v=${v%\"}; v=${v#\'}; v=${v%\'}
        [[ $k =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
        # Real environment wins over the file.
        [[ -z ${!k:-} ]] && printf -v "$k" '%s' "$v" && export "${k?}"
    done < "$f"
}

die() { echo "serve-llama: $*" >&2; return 1; }

# Resolve the env file, verify it is private. Sets ENV_FILE.
locate_env_file() {
    ENV_FILE=${LLAMA_ENV_FILE:-}
    if [[ -z $ENV_FILE && -n ${CREDENTIALS_DIRECTORY:-} && -f $CREDENTIALS_DIRECTORY/serve.env ]]; then
        ENV_FILE=$CREDENTIALS_DIRECTORY/serve.env   # systemd LoadCredential: already private
        return 0
    fi
    ENV_FILE=${ENV_FILE:-/etc/llama-serve/serve.env}
    [[ -f $ENV_FILE ]] || die "env file $ENV_FILE not found (must define LLAMA_API_KEY)" || return 1
    local mode owner
    mode=$(stat -c %a "$ENV_FILE") owner=$(stat -c %u "$ENV_FILE")
    [[ $mode == 600 || $mode == 400 ]] || die "$ENV_FILE mode is $mode, must be 0600 or 0400" || return 1
    [[ $owner == 0 || $owner == "$(id -u)" ]] || die "$ENV_FILE must be owned by root or the invoking user" || return 1
}

# Resolve bind address. Sets BIND_ADDR. Never wildcard unless explicitly allowed.
resolve_bind() {
    BIND_ADDR=${LLAMA_BIND_ADDR:-}
    if [[ -z $BIND_ADDR && -n ${LLAMA_BIND_IFACE:-} ]]; then
        BIND_ADDR=$(ip -4 -o addr show dev "$LLAMA_BIND_IFACE" 2>/dev/null | awk '{sub(/\/.*/,"",$4); print $4; exit}')
        [[ -n $BIND_ADDR ]] || die "no IPv4 address on interface $LLAMA_BIND_IFACE" || return 1
    fi
    [[ -n $BIND_ADDR ]] || die "set LLAMA_BIND_IFACE or LLAMA_BIND_ADDR (no default: refusing to guess)" || return 1
    [[ $BIND_ADDR =~ ^[0-9]+(\.[0-9]+){3}$ ]] || die "bind address '$BIND_ADDR' is not an IPv4 address" || return 1
    if [[ $BIND_ADDR == 0.0.0.0 && ${LLAMA_ALLOW_WILDCARD:-0} != 1 ]]; then
        die "refusing to bind 0.0.0.0 (set LLAMA_ALLOW_WILDCARD=1 to override; WAN-facing interfaces would be exposed)" || return 1
    fi
}

check_key() {
    local k=${LLAMA_API_KEY:-}
    [[ -n $k ]] || die "LLAMA_API_KEY missing or empty in $ENV_FILE; refusing to start" || return 1
    (( ${#k} >= 32 )) || die "LLAMA_API_KEY shorter than 32 chars (try: openssl rand -hex 24)" || return 1
}

check_ctx() {
    CTX=${LLAMA_CTX:-8192}
    [[ $CTX =~ ^[0-9]+$ ]] || die "LLAMA_CTX must be an integer" || return 1
    if (( CTX > 8192 )) && [[ ${LLAMA_ALLOW_BIG_CTX:-0} != 1 ]]; then
        die "LLAMA_CTX=$CTX exceeds the 8192 VRAM envelope (LLAMA_ALLOW_BIG_CTX=1 to override)" || return 1
    fi
}

main() {
    locate_env_file || return 1
    read_env_file "$ENV_FILE"
    check_key || return 1
    resolve_bind || return 1
    check_ctx || return 1
    local bin=${LLAMA_SERVER_BIN:-llama-server} model=${LLAMA_MODEL:-} port=${LLAMA_PORT:-8080}
    [[ -n $model ]] || die "LLAMA_MODEL not set" || return 1
    [[ -f $model || ${DRY_RUN:-0} == 1 ]] || die "model $model not found" || return 1

    # Key goes via a private file so it never appears in argv / ps.
    local keyfile
    keyfile=$(mktemp "${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/llama-key.XXXXXX") || return 1
    chmod 600 "$keyfile"; printf '%s' "$LLAMA_API_KEY" > "$keyfile"
    trap 'rm -f "$keyfile"' EXIT

    # VRAM envelope: full offload, single device, no host-RAM spill, bounded ctx, one slot.
    local -a cmd=("$bin" -m "$model" --host "$BIND_ADDR" --port "$port"
        --api-key-file "$keyfile" --device Vulkan0 -ngl 99 -sm none -mg 0
        -fa off -c "$CTX" -np 1 --no-mmap --jinja)
    if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; return 0; fi
    echo "serve-llama: listening on $BIND_ADDR:$port (key required)" >&2
    "${cmd[@]}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; exit $?; fi
