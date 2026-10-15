#!/usr/bin/env bash
# Builds qmv_vk and its 8 SPIR-V modules (does NOT run anything on the GPU). Run with:
#   VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ./qmv_vk --check
#   VK_ICD_FILENAMES=/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json ./qmv_vk > qmv_vk.csv
set -euo pipefail
cd "$(dirname "$0")"

# name : defines
modules=(
    "q4k_A_sg:-DFMT_Q4K -DFAM_A -DUSE_SG -DUSE16"
    "q4k_A_sm:-DFMT_Q4K -DFAM_A -DUSE16"
    "q4k_B:-DFMT_Q4K -DFAM_B"
    "q4k_C:-DFMT_Q4K -DFAM_C"
    "q80_A_sg:-DFMT_Q80 -DFAM_A -DUSE_SG -DUSE16"
    "q80_A_sm:-DFMT_Q80 -DFAM_A -DUSE16"
    "q80_B:-DFMT_Q80 -DFAM_B -DUSE16"
    "q80_C:-DFMT_Q80 -DFAM_C"
)
for m in "${modules[@]}"; do
    name=${m%%:*}
    defs=${m#*:}
    # shellcheck disable=SC2086
    glslc -O --target-env=vulkan1.1 -fshader-stage=compute $defs qmv_vk.comp -o "qmv_${name}.spv"
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.1 "qmv_${name}.spv"
    fi
done

clang++ -std=c++17 -O2 -Wall -I/usr/local/include qmv_vk.cpp -o qmv_vk \
    /usr/local/lib/libvulkan.dylib -Wl,-rpath,/usr/local/lib

echo "built: $(pwd)/qmv_vk (+ qmv_*.spv)"
