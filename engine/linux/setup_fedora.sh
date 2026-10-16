#!/usr/bin/env bash
# Builds upstream llama.cpp with Vulkan (Mesa RADV) on Fedora and prints what the GPU exposes.
# Run as your normal user; it uses sudo only for dnf. Check the package names if dnf complains.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

sudo dnf install -y git cmake gcc-c++ make python3 python3-pip \
  vulkan-loader-devel vulkan-headers vulkan-tools mesa-vulkan-drivers glslc spirv-tools libcurl-devel

python3 -m pip install --user -U "huggingface_hub[cli]"

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
[ -d "$LLAMA_DIR/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
cd "$LLAMA_DIR"
[ -n "${LLAMA_REF:-}" ] && git checkout "$LLAMA_REF"   # optional: pin a commit for repeatable results
# build-vulkan is the default LLAMA_BUILD the other scripts read; set LLAMA_BUILD too if LLAMA_DIR is elsewhere.
cmake -B build-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build-vulkan --config Release -j"$(nproc)" --target llama-bench llama-perplexity llama-quantize llama-server

echo
echo "== kernel / Mesa / devices (paste this back with your results) =="
uname -r
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|driverInfo|apiVersion" || echo "vulkaninfo found no devices"
echo
echo "== amdgpu sysfs (read-only) =="
source "$HERE/gpu_sysfs.sh"
if find_amd_gpu; then
  echo "device: $GPU_DEV"; echo "hwmon:  $GPU_HWMON"
  for f in power1_cap power1_cap_min power1_cap_max power1_average power1_input temp1_input temp2_input temp3_input freq1_input freq2_input fan1_input; do
    printf "  %-16s %s\n" "$f" "$(hw $f)"
  done
  printf "  %-16s %s\n" "perf level" "$(cat "$GPU_DEV/power_dpm_force_performance_level" 2>/dev/null)"
  echo "  sclk levels:"; sed 's/^/    /' "$GPU_DEV/pp_dpm_sclk" 2>/dev/null || true
  echo "  mclk levels:"; sed 's/^/    /' "$GPU_DEV/pp_dpm_mclk" 2>/dev/null || true
  echo "  pp_od_clk_voltage present: $([ -r "$GPU_DEV/pp_od_clk_voltage" ] && echo yes || echo no)"
else
  echo "No discrete AMD GPU found in sysfs. Is amdgpu bound to the 5600M? (lspci -k | grep -A3 VGA)"
fi
