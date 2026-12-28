#include "slab.h"

bool sg_slab_take(sg_slab *s, uint64_t bytes, uint64_t align, uint64_t *off) {
    if (align == 0 || (align & (align - 1)) != 0) {
        return false;   // not a power of two
    }
    const uint64_t start = sg_align_up(s->used, align);
    if (start < s->used || start > s->size || bytes > s->size - start) {
        return false;
    }
    if (off != 0) {
        *off = start;
    }
    s->used = start + bytes;
    return true;
}
