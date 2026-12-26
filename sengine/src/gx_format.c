#include "gx_format.h"
#include <string.h>

// bytes per 32-weight chunk of A, B, S; bytes of D per superblock of `sb`
// weights; ggml block size and bytes
typedef struct { uint32_t type, a, b, s, d, sb, bs, bb; } gx_fmt;
static const gx_fmt FMT[] = {
    {  0, 128, 0, 0, 0, 256,   1,   4 },   // F32
    {  2,  16, 0, 0, 2,  32,  32,  18 },   // Q4_0
    {  6,  16, 4, 0, 2,  32,  32,  22 },   // Q5_0
    {  8,  32, 0, 0, 2,  32,  32,  34 },   // Q8_0
    { 12,  16, 0, 2, 4, 256, 256, 144 },   // Q4_K
    { 13,  16, 4, 2, 4, 256, 256, 176 },   // Q5_K
    { 14,  16, 8, 2, 2, 256, 256, 210 },   // Q6_K
    { 16,   4, 4, 0, 2, 256, 256,  66 },   // IQ2_XXS
    { 17,   8, 0, 1, 2, 256, 256,  74 },   // IQ2_XS
    { 18,   8, 4, 0, 2, 256, 256,  98 },   // IQ3_XXS
    { 19,   4, 0, 2, 2, 256, 256,  50 },   // IQ1_S
    { 20,  16, 0, 0, 2,  32,  32,  18 },   // IQ4_NL
    { 22,   4, 4, 2, 2, 256, 256,  82 },   // IQ2_S
    { 23,  16, 0, 1, 2, 256, 256, 136 },   // IQ4_XS
    { 39,  16, 0, 1, 0,  32,  32,  17 },   // MXFP4
    { 40,  16, 0, 2, 0,  64,  64,  36 },   // NVFP4
    { 41,   4, 0, 0, 2, 128, 128,  18 },   // Q1_0
    { 42,   8, 0, 0, 2,  64,  64,  18 },   // Q2_0
    { 142,  8, 0, 0, 2, 128, 128,  34 },   // PQ2_0: Q2_0 with 128 weights per scale
};

static const gx_fmt *fmt_of(uint32_t type) {
    for (uint32_t i = 0; i < sizeof(FMT) / sizeof(FMT[0]); i++) if (FMT[i].type == type) return &FMT[i];
    return 0;
}

bool gx_layout_of(uint32_t type, uint32_t n_in, gx_layout *l) {
    const gx_fmt *f = fmt_of(type);
    if (f == 0 || n_in == 0 || n_in % 32 != 0 || n_in % f->bs != 0) return false;
    const uint32_t nc = n_in / 32, nd = (n_in + f->sb - 1) / f->sb;
    l->type = type; l->n_in = n_in;
    l->off_b = nc * f->a;
    l->off_s = l->off_b + nc * f->b;
    l->off_d = (l->off_s + nc * f->s + 3) & ~3u;
    l->row_bytes = (l->off_d + (f->d ? nd * f->d : 0) + 15) & ~15u;
    return true;
}

static uint8_t bits(const uint8_t *q, uint32_t i, uint32_t n) {   // n-bit field i, n divides 8
    return (uint8_t)((q[i * n / 8] >> (i * n % 8)) & ((1u << n) - 1));
}

// Spread 16 or 32 n-bit fields into words: field i of a word goes to byte i%4,
// bit n*(i/4). Built as whole words: clang 21 -O2 miscompiled the in-place
// byte |= form of this loop (tests/bench_genx catches it).
static uint32_t spread(const uint8_t *v, uint32_t cnt, uint32_t n) {
    uint32_t w = 0;
    for (uint32_t i = 0; i < cnt; i++) w |= (uint32_t)v[i] << (8 * (i % 4) + n * (i / 4));
    return w;
}

void gx_repack_row(const gx_layout *l, const uint8_t *src, uint8_t *dst) {
    const gx_fmt *f = fmt_of(l->type);
    if (l->type == 0) { memcpy(dst, src, (size_t)l->n_in * 4); return; }
    memset(dst, 0, l->row_bytes);
    uint8_t *A = dst, *B = dst + l->off_b, *S = dst + l->off_s, *D = dst + l->off_d;
    for (uint32_t b = 0; b < l->n_in / f->bs; b++, src += f->bb) {
        const uint8_t *p = src;
        const uint32_t cpb = f->bs / 32;
        uint8_t *a = A + (size_t)b * cpb * f->a, *bb = B + (size_t)b * cpb * f->b, *s = S + (size_t)b * cpb * f->s;
        uint8_t *d = D + (size_t)b * f->d;
        switch (l->type) {
        case 2: case 20: case 8:
            memcpy(d, p, 2); memcpy(a, p + 2, f->bb - 2);
            break;
        case 6: {   // the high bits as in Q5_K
            memcpy(d, p, 2); memcpy(a, p + 6, 16);
            uint8_t v[32];
            for (uint32_t i = 0; i < 32; i++) v[i] = bits(p + 2, i, 1);
            const uint32_t w = spread(v, 32, 1);
            memcpy(bb, &w, 4);
            break;
        }
        case 41:   // weight 4g+t of a chunk: byte t, bit g
            memcpy(d, p, 2);
            for (uint32_t c = 0; c < 4; c++) {
                uint8_t v[32];
                for (uint32_t i = 0; i < 32; i++) v[i] = bits(p + 2, 32 * c + i, 1);
                const uint32_t w = spread(v, 32, 1);
                memcpy(a + 4 * c, &w, 4);
            }
            break;
        case 42: case 142:   // weight 16u+4g+t: word u, byte t, bits 2g
            memcpy(d, p, 2);
            for (uint32_t c = 0; c < f->bs / 16; c++) {
                uint8_t v[16];
                for (uint32_t i = 0; i < 16; i++) v[i] = bits(p + 2, 16 * c + i, 2);
                const uint32_t w = spread(v, 16, 2);
                memcpy(a + 4 * c, &w, 4);
            }
            break;
        case 12: case 13: {
            memcpy(d, p, 4);
            const uint8_t *sc = p + 4, *qh = p + 16, *qs = p + (l->type == 12 ? 16 : 48);
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t k = c & 3;
                s[2 * c]     = c < 4 ? sc[k] & 63     : (uint8_t)((sc[k + 8] & 15) | ((sc[k] >> 6) << 4));
                s[2 * c + 1] = c < 4 ? sc[k + 4] & 63 : (uint8_t)((sc[k + 8] >> 4) | ((sc[k + 4] >> 6) << 4));
                const uint8_t *q = qs + c / 2 * 32;
                const uint32_t sh = (c & 1) * 4;
                for (uint32_t i = 0; i < 16; i++)
                    a[16 * c + i] = (uint8_t)(((q[i] >> sh) & 15) | (((q[i + 16] >> sh) & 15) << 4));
                if (l->type == 13) {
                    uint8_t v[32];
                    for (uint32_t i = 0; i < 32; i++) v[i] = (qh[i] >> c) & 1;
                    const uint32_t w = spread(v, 32, 1);
                    memcpy(bb + 4 * c, &w, 4);
                }
            }
            break;
        }
        case 14: {
            memcpy(d, p + 208, 2); memcpy(s, p + 192, 16);
            for (uint32_t c = 0; c < 8; c++) {
                const uint8_t *ql = p + c / 4 * 64 + (c & 1) * 32, *qh = p + 128 + c / 4 * 32;
                const uint32_t sh = (c & 2) * 2, hs = 2 * (c & 3);
                for (uint32_t i = 0; i < 16; i++)
                    a[16 * c + i] = (uint8_t)(((ql[i] >> sh) & 15) | (((ql[i + 16] >> sh) & 15) << 4));
                for (uint32_t u = 0; u < 2; u++) {
                    uint8_t v[16];
                    for (uint32_t i = 0; i < 16; i++) v[i] = (qh[16 * u + i] >> hs) & 3;
                    const uint32_t w = spread(v, 16, 2);
                    memcpy(bb + 8 * c + 4 * u, &w, 4);
                }
            }
            break;
        }
        case 16:
            memcpy(d, p, 2);
            for (uint32_t c = 0; c < 8; c++) { memcpy(a + 4 * c, p + 2 + 8 * c, 4); memcpy(bb + 4 * c, p + 6 + 8 * c, 4); }
            break;
        case 17: memcpy(d, p, 2); memcpy(a, p + 2, 64); memcpy(s, p + 66, 8); break;
        case 18: memcpy(d, p, 2); memcpy(a, p + 2, 64); memcpy(bb, p + 66, 32); break;
        case 22:   // d, qs[32], signs[32], qh[8], scales[8]
            memcpy(d, p, 2); memcpy(a, p + 2, 32); memcpy(bb, p + 34, 32);
            for (uint32_t c = 0; c < 8; c++) { s[2 * c] = p[66 + c]; s[2 * c + 1] = p[74 + c]; }
            break;
        case 19: memcpy(d, p, 2); memcpy(a, p + 2, 32); memcpy(s, p + 34, 16); break;
        case 39: s[0] = p[0]; memcpy(a, p + 1, 16); break;
        case 40:   // a scale for each half chunk; weight i of a chunk: byte i%16, low digit first
            for (uint32_t c = 0; c < 2; c++) {
                const uint8_t *q0 = p + 4 + 16 * c, *q1 = q0 + 8;
                for (uint32_t h = 0; h < 2; h++) s[2 * c + h] = p[2 * c + h] == 0x7F ? 0 : p[2 * c + h];
                for (uint32_t i = 0; i < 8; i++) {
                    a[16 * c + i]     = (uint8_t)((q0[i] & 15) | ((q1[i] & 15) << 4));
                    a[16 * c + 8 + i] = (uint8_t)((q0[i] >> 4) | (q1[i] & 0xF0));
                }
            }
            break;
        case 23: {
            memcpy(d, p, 2); memcpy(a, p + 8, 128);
            uint16_t sh; memcpy(&sh, p + 2, 2);
            for (uint32_t c = 0; c < 8; c++)
                s[c] = (uint8_t)(int8_t)((int)(((p[4 + c / 2] >> (4 * (c % 2))) & 15) | (((sh >> (2 * c)) & 3) << 4)) - 32);
            break;
        }
        }
    }
}

// PTQ1_0 (5 ternary digits per byte, 128 weights, 28 bytes) -> PQ2_0 (34 bytes)
void gx_ptq1_to_pq2(const uint8_t *src, uint8_t *dst, uint32_t n) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    for (uint32_t b = 0; b < n / 128; b++, src += 28, dst += 34) {
        uint8_t v[128];
        uint32_t o = 0;
        for (uint32_t j = 0, c = 16; j < 24; j += c, c = 8)
            for (uint32_t t = 0; t < 5; t++)
                for (uint32_t m = 0; m < c; m++) v[o++] = (uint8_t)(((uint32_t)(uint8_t)(src[j + m] * pow3[t]) * 3) >> 8);
        for (uint32_t t = 0; t < 4; t++)
            for (uint32_t h = 0; h < 2; h++) v[o++] = (uint8_t)(((uint32_t)(uint8_t)(src[24 + h] * pow3[t]) * 3) >> 8);
        memcpy(dst, src + 26, 2);
        for (uint32_t i = 0; i < 32; i++)
            dst[2 + i] = (uint8_t)(v[4 * i] | (v[4 * i + 1] << 2) | (v[4 * i + 2] << 4) | (v[4 * i + 3] << 6));
    }
}
