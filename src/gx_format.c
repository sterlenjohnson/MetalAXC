#include "gx_format.h"
#include <string.h>
#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#endif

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

// Spread 32 1-bit fields packed in u32 x: bit i goes to byte i%4, bit i/4.
static inline uint32_t spread1_u32(uint32_t x) {
#ifdef __BMI2__
    return _pext_u32(x, 0x11111111u) |
           (_pext_u32(x, 0x22222222u) << 8) |
           (_pext_u32(x, 0x44444444u) << 16) |
           (_pext_u32(x, 0x88888888u) << 24);
#else
    uint32_t w = 0;
    for (uint32_t i = 0; i < 32; i++) w |= ((x >> i) & 1u) << (8 * (i & 3u) + (i >> 2));
    return w;
#endif
}

// Spread 16 2-bit fields packed in u32 x: field i goes to byte i%4, bits 2*(i/4).
static inline uint32_t spread2_u32(uint32_t x) {
#ifdef __BMI2__
    return _pext_u32(x, 0x03030303u) |
           (_pext_u32(x, 0x0C0C0C0Cu) << 8) |
           (_pext_u32(x, 0x30303030u) << 16) |
           (_pext_u32(x, 0xC0C0C0C0u) << 24);
#else
    uint32_t w = 0;
    for (uint32_t i = 0; i < 16; i++) w |= ((x >> (2 * i)) & 3u) << (8 * (i & 3u) + 2 * (i >> 2));
    return w;
#endif
}

static inline void pack_nibbles16(const uint8_t *q, uint32_t sh, uint8_t *dst) {
#ifdef __AVX2__
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_loadu_si128((const __m128i *)q);
    __m128i hi = _mm_loadu_si128((const __m128i *)(q + 16));
    if (sh) {
        lo = _mm_srli_epi16(lo, 4);
        hi = _mm_srli_epi16(hi, 4);
    }
    lo = _mm_and_si128(lo, mask);
    hi = _mm_slli_epi16(_mm_and_si128(hi, mask), 4);
    _mm_storeu_si128((__m128i *)dst, _mm_or_si128(lo, hi));
#else
    for (uint32_t i = 0; i < 16; i++)
        dst[i] = (uint8_t)(((q[i] >> sh) & 15) | (((q[i + 16] >> sh) & 15) << 4));
#endif
}

void gx_repack_row(const gx_layout *l, const uint8_t *src, uint8_t *dst) {
    const uint32_t type = l->type;
    if (type == 0) { memcpy(dst, src, (size_t)l->n_in * 4); return; }
    const gx_fmt *f = fmt_of(type);
    const uint32_t nc = l->n_in / 32, nd = (l->n_in + f->sb - 1) / f->sb;
    // Zero only the tiny alignment gaps (0-3 B before D, 0-15 B after D) instead of the entire row.
    const uint32_t s_end = l->off_s + nc * f->s;
    if (l->off_d > s_end) memset(dst + s_end, 0, l->off_d - s_end);
    const uint32_t d_end = l->off_d + (f->d ? nd * f->d : 0);
    if (l->row_bytes > d_end) memset(dst + d_end, 0, l->row_bytes - d_end);

    uint8_t *A = dst, *B = dst + l->off_b, *S = dst + l->off_s, *D = dst + l->off_d;
    const uint32_t nb = l->n_in / f->bs;
    switch (type) {
    case 2: case 20:
        for (uint32_t b = 0; b < nb; b++, src += 18, A += 16, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 2, 16);
        }
        break;
    case 8:
        for (uint32_t b = 0; b < nb; b++, src += 34, A += 32, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 2, 32);
        }
        break;
    case 6:
        for (uint32_t b = 0; b < nb; b++, src += 22, A += 16, B += 4, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 6, 16);
            uint32_t qh; memcpy(&qh, src + 2, 4);
            const uint32_t w = spread1_u32(qh);
            memcpy(B, &w, 4);
        }
        break;
    case 41:
        for (uint32_t b = 0; b < nb; b++, src += 18, A += 16, D += 2) {
            memcpy(D, src, 2);
            for (uint32_t c = 0; c < 4; c++) {
                uint32_t qh; memcpy(&qh, src + 2 + 4 * c, 4);
                const uint32_t w = spread1_u32(qh);
                memcpy(A + 4 * c, &w, 4);
            }
        }
        break;
    case 42:
        for (uint32_t b = 0; b < nb; b++, src += 18, A += 16, D += 2) {
            memcpy(D, src, 2);
            for (uint32_t c = 0; c < 4; c++) {
                uint32_t qh; memcpy(&qh, src + 2 + 4 * c, 4);
                const uint32_t w = spread2_u32(qh);
                memcpy(A + 4 * c, &w, 4);
            }
        }
        break;
    case 142:
        for (uint32_t b = 0; b < nb; b++, src += 34, A += 32, D += 2) {
            memcpy(D, src, 2);
            for (uint32_t c = 0; c < 8; c++) {
                uint32_t qh; memcpy(&qh, src + 2 + 4 * c, 4);
                const uint32_t w = spread2_u32(qh);
                memcpy(A + 4 * c, &w, 4);
            }
        }
        break;
    case 12:
        for (uint32_t b = 0; b < nb; b++, src += 144, A += 128, S += 16, D += 4) {
            memcpy(D, src, 4);
            const uint8_t *sc = src + 4, *qs = src + 16;
            for (uint32_t c = 0; c < 4; c++) {
                S[2 * c]     = sc[c] & 63;
                S[2 * c + 1] = sc[c + 4] & 63;
                S[8 + 2 * c]     = (uint8_t)((sc[c + 8] & 15) | ((sc[c] >> 6) << 4));
                S[8 + 2 * c + 1] = (uint8_t)((sc[c + 8] >> 4) | ((sc[c + 4] >> 6) << 4));
            }
            for (uint32_t c = 0; c < 8; c++) pack_nibbles16(qs + (c >> 1) * 32, (c & 1) * 4, A + 16 * c);
        }
        break;
    case 13:
        for (uint32_t b = 0; b < nb; b++, src += 176, A += 128, B += 32, S += 16, D += 4) {
            memcpy(D, src, 4);
            const uint8_t *sc = src + 4, *qh = src + 16, *qs = src + 48;
            for (uint32_t c = 0; c < 4; c++) {
                S[2 * c]     = sc[c] & 63;
                S[2 * c + 1] = sc[c + 4] & 63;
                S[8 + 2 * c]     = (uint8_t)((sc[c + 8] & 15) | ((sc[c] >> 6) << 4));
                S[8 + 2 * c + 1] = (uint8_t)((sc[c + 8] >> 4) | ((sc[c + 4] >> 6) << 4));
            }
            for (uint32_t c = 0; c < 8; c++) pack_nibbles16(qs + (c >> 1) * 32, (c & 1) * 4, A + 16 * c);
#ifdef __AVX2__
            __m256i qv = _mm256_loadu_si256((const __m256i *)qh);
            for (int c = 7; c >= 0; c--) {
                const uint32_t mask = (uint32_t)_mm256_movemask_epi8(qv);
                const uint32_t w = spread1_u32(mask);
                memcpy(B + 4 * c, &w, 4);
                qv = _mm256_add_epi8(qv, qv);
            }
#else
            for (uint32_t c = 0; c < 8; c++) {
                uint32_t mask = 0;
                for (uint32_t i = 0; i < 32; i++) mask |= (uint32_t)((qh[i] >> c) & 1u) << i;
                const uint32_t w = spread1_u32(mask);
                memcpy(B + 4 * c, &w, 4);
            }
#endif
        }
        break;
    case 14:
        for (uint32_t b = 0; b < nb; b++, src += 210, A += 128, B += 64, S += 16, D += 2) {
            memcpy(D, src + 208, 2); memcpy(S, src + 192, 16);
            for (uint32_t c = 0; c < 8; c++) {
                const uint8_t *ql = src + (c >> 2) * 64 + (c & 1) * 32;
                const uint8_t *qh = src + 128 + (c >> 2) * 32;
                pack_nibbles16(ql, (c & 2) * 2, A + 16 * c);
                const uint32_t hs = 2 * (c & 3);
                for (uint32_t u = 0; u < 2; u++) {
                    const uint8_t *qu = qh + 16 * u;
                    uint32_t packed = 0;
                    for (uint32_t i = 0; i < 16; i++) packed |= (uint32_t)((qu[i] >> hs) & 3u) << (2 * i);
                    const uint32_t w = spread2_u32(packed);
                    memcpy(B + 8 * c + 4 * u, &w, 4);
                }
            }
        }
        break;
    case 16:
        for (uint32_t b = 0; b < nb; b++, src += 66, A += 32, B += 32, D += 2) {
            memcpy(D, src, 2);
            for (uint32_t c = 0; c < 8; c++) { memcpy(A + 4 * c, src + 2 + 8 * c, 4); memcpy(B + 4 * c, src + 6 + 8 * c, 4); }
        }
        break;
    case 17:
        for (uint32_t b = 0; b < nb; b++, src += 74, A += 64, S += 8, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 2, 64); memcpy(S, src + 66, 8);
        }
        break;
    case 18:
        for (uint32_t b = 0; b < nb; b++, src += 98, A += 64, B += 32, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 2, 64); memcpy(B, src + 66, 32);
        }
        break;
    case 22:
        for (uint32_t b = 0; b < nb; b++, src += 82, A += 32, B += 32, S += 16, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 2, 32); memcpy(B, src + 34, 32);
            for (uint32_t c = 0; c < 8; c++) { S[2 * c] = src[66 + c]; S[2 * c + 1] = src[74 + c]; }
        }
        break;
    case 19:
        for (uint32_t b = 0; b < nb; b++, src += 50, A += 32, S += 16, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 2, 32); memcpy(S, src + 34, 16);
        }
        break;
    case 39:
        for (uint32_t b = 0; b < nb; b++, src += 17, A += 16, S += 1) {
            S[0] = src[0]; memcpy(A, src + 1, 16);
        }
        break;
    case 40:
        for (uint32_t b = 0; b < nb; b++, src += 36, A += 32, S += 4) {
            for (uint32_t c = 0; c < 2; c++) {
                const uint8_t *q0 = src + 4 + 16 * c, *q1 = q0 + 8;
                for (uint32_t h = 0; h < 2; h++) S[2 * c + h] = src[2 * c + h] == 0x7F ? 0 : src[2 * c + h];
                for (uint32_t i = 0; i < 8; i++) {
                    A[16 * c + i]     = (uint8_t)((q0[i] & 15) | ((q1[i] & 15) << 4));
                    A[16 * c + 8 + i] = (uint8_t)((q0[i] >> 4) | (q1[i] & 0xF0));
                }
            }
        }
        break;
    case 23:
        for (uint32_t b = 0; b < nb; b++, src += 136, A += 128, S += 8, D += 2) {
            memcpy(D, src, 2); memcpy(A, src + 8, 128);
            uint16_t sh; memcpy(&sh, src + 2, 2);
            for (uint32_t c = 0; c < 8; c++)
                S[c] = (uint8_t)(int8_t)((int)(((src[4 + c / 2] >> (4 * (c % 2))) & 15) | (((sh >> (2 * c)) & 3) << 4)) - 32);
        }
        break;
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
