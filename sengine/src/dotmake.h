#ifndef SG_DOTMAKE_H
#define SG_DOTMAKE_H
#import <Metal/Metal.h>
#include <stdint.h>
// mm_dot (grouped: mm_dotg) from sengine.metal with the GPU's own 8-bit dot
// product, checked against the CPU. nil: not possible here, use another kernel.
id<MTLComputePipelineState> sg_dot_make(id<MTLDevice> dev, id<MTLLibrary> lib, bool grouped);
// a kernel of ours, patched; it must hold exactly want dot products (dotpatch.h).
// Not checked: the caller compares its results. nil: why says what failed.
id<MTLComputePipelineState> sg_dot_load(id<MTLDevice> dev, id<MTLFunction> fn, uint32_t want, uint32_t perms, char *why, size_t why_n);
#endif
