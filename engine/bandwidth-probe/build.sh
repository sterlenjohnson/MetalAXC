#!/usr/bin/env bash
# Builds vk_bw (does NOT run it). Run with:
#   VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ./vk_bw
set -euo pipefail
cd "$(dirname "$0")"

for mode in stream fill trivial; do
    MODE=$(echo "$mode" | tr '[:lower:]' '[:upper:]')
    glslc -O --target-env=vulkan1.1 -fshader-stage=compute "-DMODE_${MODE}" \
        vk_bw.comp -o "vk_bw_${mode}.spv"
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.1 "vk_bw_${mode}.spv"
    fi
done

clang++ -std=c++17 -O2 -Wall -I/usr/local/include vk_bw.cpp -o vk_bw \
    /usr/local/lib/libvulkan.dylib -Wl,-rpath,/usr/local/lib

echo "built: $(pwd)/vk_bw (+ vk_bw_{stream,fill,trivial}.spv)"
