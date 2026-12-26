#ifndef SENGINE_METAL_BACKEND_H
#define SENGINE_METAL_BACKEND_H

#include "model.h"

// Validates the M4 Metal kernels (dequant_to_f32 + matvec) against the CPU
// oracle on real tensor slices of the loaded model. Returns 0 on success.
int sg_metal_test(sg_model *m);

// HBM residency proof: live private VRAM slabs + wired host pool, read-only
// float4 reduction at the head and at the tail of the last slab. The footprint
// is parameterized so the whole M6 budget can be held at once. Returns 0 if
// the tail sustains HBM-class bandwidth.
int sg_metal_bw(double vram_gib, double host_gib);

// M6 slab layout proof: hold the full VRAM + wired host budget, carve the
// expert arena into size classes, round-trip a real expert record per class.
int sg_metal_slabs(sg_model *m, uint32_t headroom_mb, bool wave_test, uint32_t n_gen,
                   const uint32_t *oracle, uint32_t ub, const uint32_t *prompt,
                   uint32_t n_prompt);

// Keeps the model loaded and answers requests from stdin (tools/serve.py; the
// protocol is at ml_serve in metal_backend.m).
int sg_metal_serve(sg_model *m);

// Dual-queue overlap probe: blit (SDMA) vs compute (VALU) concurrency with
// MTLEvent, from the wired no-copy host buffer, at 128 MiB and 1 MiB.
int sg_metal_overlap(void);

#endif
