#ifndef SENGINE_GX_FORMAT_H
#define SENGINE_GX_FORMAT_H
// Row layout of quantized matrices on the general graph backend (genx).
//
// ggml blocks put a 2-byte scale in front of 16..256 packed weights, so most
// words sit at odd 2-byte offsets. Rows are uploaded through a staging copy
// anyway, so each row is rewritten as separate aligned arrays over chunks of
// 32 weights:   [A: main bits][B: extra bits][S: small scales][D: fp16 scales]
// The values are the same bits; sg_dequant_row on the original row is the
// reference (tests/bench_genx).
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t type, n_in;
    uint32_t off_b, off_s, off_d;   // byte offsets of the arrays in a row
    uint32_t row_bytes;             // multiple of 16
} gx_layout;

// false: the type has no genx layout, or n_in is not a multiple of its block
bool gx_layout_of(uint32_t type, uint32_t n_in, gx_layout *l);
// one ggml row -> one genx row; dst has l->row_bytes bytes
void gx_repack_row(const gx_layout *l, const uint8_t *src, uint8_t *dst);
// n weights of a PTQ1_0 row as PQ2_0 blocks (34 bytes per 128 weights)
void gx_ptq1_to_pq2(const uint8_t *src, uint8_t *dst, uint32_t n);
#endif
