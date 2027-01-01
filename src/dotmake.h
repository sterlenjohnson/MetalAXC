#ifndef SG_DOTMAKE_H
#define SG_DOTMAKE_H
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>
// mm_dot (grouped: mm_dotg) from sengine.metal with the GPU's own 8-bit dot
// product, checked against the CPU. nil: not possible here, use another kernel.
id<MTLComputePipelineState> sg_dot_make(id<MTLDevice> dev, id<MTLLibrary> lib, bool grouped);
// a kernel of ours, patched; it must hold exactly want dot products (dotpatch.h).
// Not checked: the caller compares its results. nil: why says what failed.
id<MTLComputePipelineState> sg_dot_load(id<MTLDevice> dev, id<MTLFunction> fn, uint32_t want, uint32_t perms, char *why, size_t why_n);
// Where the packed int8 is: rows in panels of 64 (dot_row, dot_scale in sengine.metal).
static inline uint32_t sg_dot_rows(uint32_t n) { return (n + 63) & ~63u; }
static inline size_t sg_dot_at(uint32_t row, size_t r, uint32_t b, uint32_t k) { return (r & ~(size_t)63) * row + b * 2048 + (r & 63) * 32 + k; }   // byte k of block b
static inline size_t sg_dot_scale(uint32_t srow, size_t r, uint32_t b) { return (r & ~(size_t)63) * srow + b * 64 + (r & 63); }
static inline float sg_dot_even(float s) { uint32_t u; memcpy(&u, &s, 4); u &= ~3u; memcpy(&s, &u, 4); return s; }   // a weight's scale: two spare bits
// 64-bit FNV-1a hash of an embedded MSL source string, used to stamp fn.label for the dotmake disk cache.
static inline uint64_t sg_dot_fnv64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; p != NULL && *p; p++) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h;
}
#endif
