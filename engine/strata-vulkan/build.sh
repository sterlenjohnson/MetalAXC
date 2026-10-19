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
    "$GLSLC" --target-env=vulkan1.2 -O "$shader" -o "$OUT/$name.spv"
    echo "  shader $name.spv"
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
