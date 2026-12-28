#ifndef SENGINE_METAL_PROF_H
#define SENGINE_METAL_PROF_H

// Per-dispatch GPU profiler, active only with SG_PROF_DISPATCH=1.
// Objective-C only (takes Metal objects).

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>

// Installs the encoder hooks; returns false (and does nothing) when the env
// var is unset or the device cannot sample at dispatch boundaries.
bool sg_prof_init(id<MTLDevice> dev, id<MTLCommandQueue> q);
// Names a pipeline for the report (its function name).
void sg_prof_name(id<MTLComputePipelineState> ps, const char *name);
// Opens a sampling window; sg_prof_end resolves it and prints the table,
// normalized per position. Call end only after the window's command buffers
// have completed.
// True inside a sampling window; sg_prof_tag names the next dispatch.
bool sg_prof_on(void);
void sg_prof_tag(const char *tag);
void sg_prof_begin(void);
void sg_prof_end(id<MTLDevice> dev, uint32_t n_positions);

#endif
