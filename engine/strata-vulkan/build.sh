#!/bin/sh
# build.sh - compile the ported compute shaders and the parity runner.
#
# This box has no Vulkan SDK (and no passwordless sudo to install one); the headers and the shader
# compiler come from the sysroot prepared for the llama.cpp Vulkan work, which is also the toolchain
# that produced the shaders the driver here is known to accept.
#
#   sh build.sh
#   out: build/*.spv, build/mmvq_parity
set -e

ROOT=$(cd "$(dirname "$0")" && pwd)
SYSROOT=${SYSROOT:-$HOME/lin_work/sysroot}
VKSHADERS=${VKSHADERS:-$HOME/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders}
GLSLC=${GLSLC:-$SYSROOT/usr/bin/glslc}
CXX=${CXX:-clang++}
OUT=${OUT:-$ROOT/build}

if [ ! -x "$GLSLC" ] && [ -z "$GLSLC_OVERRIDE" ]; then
    echo "glslc not found at $GLSLC (set GLSLC=/path/to/glslc)" >&2
    exit 1
fi

mkdir -p "$OUT"

for shader in "$ROOT"/shaders/*.comp; do
    name=$(basename "$shader" .comp)
    case "$name" in
        mmvq_*)
            "$GLSLC" --target-env=vulkan1.2 -O "$shader" -o "$OUT/$name.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -DROWS=2 "$shader" -o "$OUT/${name}_r2.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -DROWS=4 "$shader" -o "$OUT/${name}_r4.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -DDEBUG_DUMP=1 "$shader" -o "$OUT/${name}_dbg.spv"
            echo "  shader $name.spv + _r2, _r4, _dbg"
            ;;
        grouped_gu)
            "$GLSLC" --target-env=vulkan1.2 -O -I"$VKSHADERS" -DTYPE=22 "$shader" -o "$OUT/grouped_gu_type22.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -I"$VKSHADERS" -DTYPE=21 "$shader" -o "$OUT/grouped_gu_type21.spv"
            echo "  shader grouped_gu_type22.spv, grouped_gu_type21.spv"
            ;;
        grouped_down)
            "$GLSLC" --target-env=vulkan1.2 -O -I"$VKSHADERS" -DD_TYPE=21 -DENTRIES=1 "$shader" -o "$OUT/grouped_down_type21_entries1.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -I"$VKSHADERS" -DD_TYPE=21 -DENTRIES=4 "$shader" -o "$OUT/grouped_down_type21_entries4.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -I"$VKSHADERS" -DD_TYPE=23 -DENTRIES=1 "$shader" -o "$OUT/grouped_down_type23_entries1.spv"
            "$GLSLC" --target-env=vulkan1.2 -O -I"$VKSHADERS" -DD_TYPE=23 -DENTRIES=4 "$shader" -o "$OUT/grouped_down_type23_entries4.spv"
            echo "  shader grouped_down_type21/23 entries1/4"
            ;;
        swiglu_q8_1)
            "$GLSLC" --target-env=vulkan1.2 -O "$shader" -o "$OUT/swiglu_q8_1.spv"
            echo "  shader swiglu_q8_1.spv"
            ;;
        *)
            "$GLSLC" --target-env=vulkan1.2 -O "$shader" -o "$OUT/$name.spv"
            echo "  shader $name.spv"
            ;;
    esac
done

# The loader is present system-wide; the headers are not.  Link the versioned soname so no dev
# package is needed.
if [ -e /usr/lib64/libvulkan.so.1 ]; then
    VK_LIB="-L/usr/lib64 -l:libvulkan.so.1"
else
    VK_LIB="-L$SYSROOT/usr/lib64 -Wl,-rpath,$SYSROOT/usr/lib64 -l:libvulkan.so.1"
fi

# shellcheck disable=SC2086
"$CXX" -std=c++17 -O2 -Wall -Wextra -I"$SYSROOT/usr/include" "$ROOT/src/parity_mmvq.cpp" \
    -o "$OUT/mmvq_parity" $VK_LIB
echo "  runner $OUT/mmvq_parity"

# shellcheck disable=SC2086
"$CXX" -std=c++17 -O2 -Wall -Wextra -I"$SYSROOT/usr/include" "$ROOT/src/grouped_parity.cpp" \
    -o "$OUT/grouped_parity" $VK_LIB
echo "  runner $OUT/grouped_parity"
