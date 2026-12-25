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

// KV cache quantization format for full-attention layers.
typedef enum {
    SG_KV_AUTO = 0,   // F32 for ctx <= 2048, Q8_0 for ctx > 2048
    SG_KV_F32  = 1,   // 4.00 B/elem (5.00 GiB @ 128k)
    SG_KV_F16  = 2,   // 2.00 B/elem (2.50 GiB @ 128k)
    SG_KV_Q8_0 = 3,   // 1.06 B/elem (1.33 GiB @ 128k)
    SG_KV_Q5_0 = 4,   // 0.69 B/elem (0.86 GiB @ 128k)
    SG_KV_Q4_0 = 5,   // 0.56 B/elem (0.70 GiB @ 128k)
} sg_kv_type;

// M6 slab layout proof: hold the full VRAM + wired host budget, carve the
// expert arena into size classes, round-trip a real expert record per class.
// ctx_len (0 = default 80) sets the allocated KV/indexer capacity; kv_type
// selects the KV storage format (AUTO picks F32 <= 2048, Q8_0 > 2048);
// fill_kv pre-fills synthetic KV+indexer entries up to position fill_kv for
// long-context (e.g. 128k) decode benchmarks.
int sg_metal_slabs(sg_model *m, uint32_t headroom_mb, bool wave_test, uint32_t n_gen,
                   const uint32_t *oracle, uint32_t ub, const uint32_t *prompt,
                   uint32_t n_prompt, uint32_t ctx_len, uint32_t fill_kv,
                   sg_kv_type kv_type);

// Dual-queue overlap probe: blit (SDMA) vs compute (VALU) concurrency with
// MTLEvent, from the wired no-copy host buffer, at 128 MiB and 1 MiB.
int sg_metal_overlap(void);

#endif
