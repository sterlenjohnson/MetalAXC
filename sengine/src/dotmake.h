#ifndef SG_DOTMAKE_H
#define SG_DOTMAKE_H
#import <Metal/Metal.h>
// mm_dot (grouped: mm_dotg) from sengine.metal with the GPU's own 8-bit dot
// product, checked against the CPU. nil: not possible here, use another kernel.
id<MTLComputePipelineState> sg_dot_make(id<MTLDevice> dev, id<MTLLibrary> lib, bool grouped);
#endif
