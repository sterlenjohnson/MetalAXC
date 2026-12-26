#ifndef SENGINE_SLAB_H
#define SENGINE_SLAB_H

// Bump allocator over one contiguous region with explicit alignment.
//
// Load-time weights and the fixed expert-cache slots are both carved from
// slabs with this: a slab knows its region and how much of it is used, and
// hands out aligned offsets. It never frees - the cache manages slot reuse
// on top of fixed-size slots that are carved once at startup.

#include <stdbool.h>
#include <stdint.h>

// Every sub-allocation in the GPU slabs is 256-byte aligned.
#define SG_SLAB_ALIGN 256

typedef struct {
    uint8_t *base;   // host pointer for shared slabs, NULL for GPU-private
    uint64_t size;   // bytes
    uint64_t used;
} sg_slab;

static inline uint64_t sg_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

// Reserves `bytes` at the next offset aligned to `align` (a power of two).
// Returns false when the slab is full; the slab is left untouched then.
bool sg_slab_take(sg_slab *s, uint64_t bytes, uint64_t align, uint64_t *off);

static inline uint64_t sg_slab_remaining(const sg_slab *s) {
    return s->size - s->used;
}

#endif
