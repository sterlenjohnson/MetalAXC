#!/usr/bin/env bash
# Node-side RPC worker for the hub/node A/B replay, over IPv6.
#
# The hub dials this box on the wired ULA (0.30 ms RTT) rather than WiFi (2.4 ms), so the
# worker binds the ULA instead of 127.0.0.1. The transport is dual-stack
# (patches/rpc-ipv6-dualstack.patch): one socket serves IPv6 and IPv4-mapped clients, and
# "-H ::", "-H fd00::1" and "-H [fd00::1]" all bind.
#
# The worker owns the 5600M for the whole replay, so it is started under the shared GPU
# flock (data/README.md) and after the edge temperature has fallen to COOL_C.
#
#   ./rpc_server_v6.sh                      # this box's ULA, port 50053, Vulkan0
#   BIND=:: ./rpc_server_v6.sh              # dual-stack wildcard (accepts IPv4 too)
#   BIND='[fd00::1]' PORT=50060 ./rpc_server_v6.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/gpu_sysfs.sh"    # LLAMA_BUILD, COOL_C, find_amd_gpu, amd_vulkan_index, gpu_cool_to

BIN="${BIN:-$LLAMA_BUILD/bin/ggml-rpc-server}"
PORT="${PORT:-50053}"
DEV="${DEV:-Vulkan0}"          # ggml index, not vulkaninfo's (gpu_sysfs.sh sets GGML_VK_VISIBLE_DEVICES)
GPU_LOCK="${GPU_LOCK:-/tmp/claude-1000/-home-sterl-Projects-intel-mac-llama/65e22639-9f76-45d0-9c2f-139c477b720c/scratchpad/gpu.lock}"

# default to this box's ULA, falling back to the dual-stack wildcard when there is none
detect_ula() { ip -6 addr show scope global 2>/dev/null | awk '/inet6 fd/{print $2}' | cut -d/ -f1 | head -1; }
if [ -z "${BIND:-}" ]; then
  BIND="$(detect_ula)"
  [ -n "$BIND" ] || { echo "no ULA found, binding the dual-stack wildcard" >&2; BIND="::"; }
fi

find_amd_gpu || { echo "no discrete AMD GPU in sysfs" >&2; exit 1; }
IDX=$(amd_vulkan_index); [ -n "${IDX:-}" ] && export GGML_VK_VISIBLE_DEVICES="$IDX"
export GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

echo "rpc worker: bin=$BIN bind=$BIND port=$PORT dev=$DEV lock=$GPU_LOCK" >&2
exec flock "$GPU_LOCK" bash -c '
  source "$1"; find_amd_gpu; gpu_cool_to "$2" >&2
  echo "rpc worker: GPU cool, listening on $4 port $5 as $6" >&2
  exec "$3" -H "$4" -p "$5" -d "$6"' _ "$HERE/gpu_sysfs.sh" "$COOL_C" "$BIN" "$BIND" "$PORT" "$DEV"
