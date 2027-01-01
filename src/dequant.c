// Reference dequantization of packed ggml rows into float32.
//
// Ported from llama.cpp's ggml reference implementation:
//   ggml/src/ggml-common.h  (block layouts and lookup tables)
//   ggml/src/ggml-quants.c  (dequantize_row_* routines)
//   ggml/src/ggml-impl.h    (fp16 -> fp32 conversion)
//
// Copyright (c) 2023-2025 The ggml authors
// SPDX-License-Identifier: MIT
//
// The lookup tables are copied verbatim from ggml-common.h; do not edit them
// by hand. Block layouts use plain fixed-width fields so their size and
// layout match the reference structs exactly (checked with _Static_assert).

#include "dequant.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <math.h>
#include "quant_tables.h"

#include <stddef.h>
#include <string.h>

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_0 32
#define QK4_NL 32

// ---------------------------------------------------------------------------
// Block layouts (ggml-common.h)
// ---------------------------------------------------------------------------

typedef struct {
    uint16_t d;           // delta
    int8_t   qs[QK8_0];   // quants
} block_q8_0;
_Static_assert(sizeof(block_q8_0) == sizeof(uint16_t) + QK8_0, "wrong q8_0 block size/padding");

typedef struct {
    uint16_t d;                     // super-block scale for quantized scales
    uint16_t dmin;                  // super-block scale for quantized mins
    uint8_t  scales[K_SCALE_SIZE];   // scales and mins, quantized with 6 bits
    uint8_t  qs[QK_K/2];             // 4-bit quants
} block_q4_K;
_Static_assert(sizeof(block_q4_K) == 2*sizeof(uint16_t) + K_SCALE_SIZE + QK_K/2, "wrong q4_K block size/padding");

typedef struct {
    uint16_t d;                     // super-block scale for quantized scales
    uint16_t dmin;                  // super-block scale for quantized mins
    uint8_t  scales[K_SCALE_SIZE];   // scales and mins, quantized with 6 bits
    uint8_t  qh[QK_K/8];             // quants, high bit
    uint8_t  qs[QK_K/2];             // quants, low 4 bits
} block_q5_K;
_Static_assert(sizeof(block_q5_K) == 2*sizeof(uint16_t) + K_SCALE_SIZE + QK_K/2 + QK_K/8, "wrong q5_K block size/padding");

typedef struct {
    uint8_t  ql[QK_K/2];      // quants, lower 4 bits
    uint8_t  qh[QK_K/4];      // quants, upper 2 bits
    int8_t   scales[QK_K/16]; // scales, quantized with 8 bits
    uint16_t d;              // super-block scale
} block_q6_K;
_Static_assert(sizeof(block_q6_K) == sizeof(uint16_t) + QK_K/16 + 3*QK_K/4, "wrong q6_K block size/padding");

typedef struct {
    uint16_t d;
    uint16_t qs[QK_K/8];
    uint8_t  scales[QK_K/32];
} block_iq2_xs;
_Static_assert(sizeof(block_iq2_xs) == sizeof(uint16_t) + QK_K/8*sizeof(uint16_t) + QK_K/32, "wrong iq2_xs block size/padding");

typedef struct {
    uint16_t d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  scales[QK_K/32];
} block_iq2_s;
_Static_assert(sizeof(block_iq2_s) == sizeof(uint16_t) + QK_K/4 + QK_K/16, "wrong iq2_s block size/padding");

typedef struct {
    uint16_t d;
    uint8_t  qs[3*QK_K/8];
} block_iq3_xxs;
_Static_assert(sizeof(block_iq3_xxs) == sizeof(uint16_t) + 3*(QK_K/8), "wrong iq3_xxs block size/padding");

typedef struct {
    uint16_t d;
    uint8_t  qs[QK4_NL/2];
} block_iq4_nl;
_Static_assert(sizeof(block_iq4_nl) == sizeof(uint16_t) + QK4_NL/2, "wrong iq4_nl block size/padding");

// ---------------------------------------------------------------------------
// Lookup tables, copied exactly from ggml-common.h
// ---------------------------------------------------------------------------







// ---------------------------------------------------------------------------
// fp16 / bf16 -> fp32 (ggml-impl.h)
// ---------------------------------------------------------------------------

#ifndef __F16C__
static inline uint32_t sg_fp32_to_bits(float f) {
    union {
        float    as_value;
        uint32_t as_bits;
    } fp32;
    fp32.as_value = f;
    return fp32.as_bits;
}

static inline float sg_fp32_from_bits(uint32_t w) {
    union {
        uint32_t as_bits;
        float    as_value;
    } fp32;
    fp32.as_bits = w;
    return fp32.as_value;
}
#endif

static inline float sg_fp16_to_fp32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = sg_fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = sg_fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? sg_fp32_to_bits(denormalized_value) : sg_fp32_to_bits(normalized_value));
    return sg_fp32_from_bits(result);
#endif
}

static inline float sg_bf16_to_fp32(uint16_t h) {
    union {
        float    f;
        uint32_t i;
    } u;
    u.i = (uint32_t) h << 16;
    return u.f;
}

// ---------------------------------------------------------------------------
// Dequantization routines (ggml-quants.c)
// ---------------------------------------------------------------------------

#ifdef __AVX2__
static inline __m256 dq_sign_mask8(uint32_t s) {
    const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i v = _mm256_sllv_epi32(_mm256_set1_epi32((int)s), sh);
    return _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32((int)0x80000000u)));
}

static inline void dq_store_i8x16_scaled(float *restrict y, __m128i v16, __m256 vd) {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
    _mm256_storeu_ps(y,     _mm256_mul_ps(vd, f0));
    _mm256_storeu_ps(y + 8, _mm256_mul_ps(vd, f1));
}
#endif

static void dequant_row_q8_0(const block_q8_0 *restrict x, float *restrict y, uint64_t nb) {
    for (uint64_t i = 0; i < nb; i++) {
        const float d = sg_fp16_to_fp32(x[i].d);
#ifdef __AVX2__
        const __m256 vd = _mm256_set1_ps(d);
        const __m128i q0 = _mm_loadu_si128((const __m128i *)x[i].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *)(x[i].qs + 16));
        dq_store_i8x16_scaled(y + i * QK8_0,      q0, vd);
        dq_store_i8x16_scaled(y + i * QK8_0 + 16, q1, vd);
#else
        for (int j = 0; j < QK8_0; ++j) {
            y[i*QK8_0 + j] = x[i].qs[j]*d;
        }
#endif
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

#ifdef __AVX2__
static inline void dq_store_u8x16_mul_sub(float *restrict y, __m128i v16, __m256 vd, __m256 vm) {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v16));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v16, 8)));
    _mm256_storeu_ps(y,     _mm256_sub_ps(_mm256_mul_ps(vd, f0), vm));
    _mm256_storeu_ps(y + 8, _mm256_sub_ps(_mm256_mul_ps(vd, f1), vm));
}
#endif

static void dequant_row_q4_K(const block_q4_K *restrict x, float *restrict y, uint64_t nb) {
#ifdef __AVX2__
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *q = x[i].qs;

        const float d   = sg_fp16_to_fp32(x[i].d);
        const float min = sg_fp16_to_fp32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
#ifdef __AVX2__
            const __m256 vd1 = _mm256_set1_ps(d1), vm1 = _mm256_set1_ps(m1);
            const __m256 vd2 = _mm256_set1_ps(d2), vm2 = _mm256_set1_ps(m2);
            const __m128i q0 = _mm_loadu_si128((const __m128i *)q);
            const __m128i q1 = _mm_loadu_si128((const __m128i *)(q + 16));
            dq_store_u8x16_mul_sub(y +  0, _mm_and_si128(q0, m0f), vd1, vm1);
            dq_store_u8x16_mul_sub(y + 16, _mm_and_si128(q1, m0f), vd1, vm1);
            dq_store_u8x16_mul_sub(y + 32, _mm_and_si128(_mm_srli_epi16(q0, 4), m0f), vd2, vm2);
            dq_store_u8x16_mul_sub(y + 48, _mm_and_si128(_mm_srli_epi16(q1, 4), m0f), vd2, vm2);
            y += 64;
#else
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
#endif
            q += 32; is += 2;
        }
    }
}

static void dequant_row_q5_K(const block_q5_K *restrict x, float *restrict y, uint64_t nb) {
#ifdef __AVX2__
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i c16 = _mm_set1_epi8(16);
    const __m128i z16 = _mm_setzero_si128();
#endif
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;

        const float d   = sg_fp16_to_fp32(x[i].d);
        const float min = sg_fp16_to_fp32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
#ifdef __AVX2__
        const __m128i qh0 = _mm_loadu_si128((const __m128i *)qh);
        const __m128i qh1 = _mm_loadu_si128((const __m128i *)(qh + 16));
#endif
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
#ifdef __AVX2__
            const __m256 vd1 = _mm256_set1_ps(d1), vm1 = _mm256_set1_ps(m1);
            const __m256 vd2 = _mm256_set1_ps(d2), vm2 = _mm256_set1_ps(m2);
            const __m128i vu1 = _mm_set1_epi8((char)u1), vu2 = _mm_set1_epi8((char)u2);
            const __m128i q0 = _mm_loadu_si128((const __m128i *)ql);
            const __m128i q1 = _mm_loadu_si128((const __m128i *)(ql + 16));
            const __m128i hb1_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), z16), c16);
            const __m128i hb1_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), z16), c16);
            const __m128i hb2_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), z16), c16);
            const __m128i hb2_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), z16), c16);
            dq_store_u8x16_mul_sub(y +  0, _mm_or_si128(_mm_and_si128(q0, m0f), hb1_0), vd1, vm1);
            dq_store_u8x16_mul_sub(y + 16, _mm_or_si128(_mm_and_si128(q1, m0f), hb1_1), vd1, vm1);
            dq_store_u8x16_mul_sub(y + 32, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, 4), m0f), hb2_0), vd2, vm2);
            dq_store_u8x16_mul_sub(y + 48, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, 4), m0f), hb2_1), vd2, vm2);
            y += 64;
#else
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
#endif
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

static void dequant_row_q6_K(const block_q6_K *restrict x, float *restrict y, uint64_t nb) {
    for (uint64_t i = 0; i < nb; i++) {
        const float d = sg_fp16_to_fp32(x[i].d);

        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;

        for (int n = 0; n < QK_K; n += 128) {
#ifdef __AVX2__
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i m03 = _mm_set1_epi8(0x03);
            const __m128i c32 = _mm_set1_epi8(32);
            for (int is = 0; is < 2; is++) {
                const int l0 = is * 16;
                const __m128i ql0 = _mm_loadu_si128((const __m128i *)(ql + l0));
                const __m128i ql1 = _mm_loadu_si128((const __m128i *)(ql + l0 + 32));
                const __m128i qhv = _mm_loadu_si128((const __m128i *)(qh + l0));

                const __m128i h1 = _mm_slli_epi16(_mm_and_si128(qhv, m03), 4);
                const __m128i h2 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m03), 4);
                const __m128i h3 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m03), 4);
                const __m128i h4 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m03), 4);

                const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, m0f), h1), c32);
                const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, m0f), h2), c32);
                const __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f), h3), c32);
                const __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f), h4), c32);

                dq_store_i8x16_scaled(y + l0 +  0, q1, _mm256_set1_ps(d * sc[is + 0]));
                dq_store_i8x16_scaled(y + l0 + 32, q2, _mm256_set1_ps(d * sc[is + 2]));
                dq_store_i8x16_scaled(y + l0 + 64, q3, _mm256_set1_ps(d * sc[is + 4]));
                dq_store_i8x16_scaled(y + l0 + 96, q4, _mm256_set1_ps(d * sc[is + 6]));
            }
#else
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
#endif
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void dequant_row_iq2_xs(const block_iq2_xs *restrict x, float *restrict y, uint64_t nb) {
    float db[2];

    for (uint64_t i = 0; i < nb; i++) {
        const float d = sg_fp16_to_fp32(x[i].d);

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t qs = x[i].qs[4*ib32 + l];
                const uint8_t  signs = ksigns_iq2xs[qs >> 9];
#ifdef __AVX2__
                const __m256 gv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)iq2xs_grid[qs & 511])));
                const __m256 rv = _mm256_xor_ps(_mm256_mul_ps(_mm256_set1_ps(db[l/2]), gv), dq_sign_mask8(signs));
                _mm256_storeu_ps(y, rv);
#else
                const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (qs & 511));
                for (int j = 0; j < 8; ++j) {
                    y[j] = db[l/2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
#endif
                y += 8;
            }
        }
    }
}

static void dequant_row_iq2_s(const block_iq2_s *restrict x, float *restrict y, uint64_t nb) {
    float db[2];

    for (uint64_t i = 0; i < nb; i++) {
        const float d = sg_fp16_to_fp32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *signs = qs + QK_K/8;

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l/2];
                const uint32_t idx = (uint32_t)(qs[l] | (qh[ib32] << (8-2*l) & 0x300));
#ifdef __AVX2__
                const __m256 gv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)iq2s_grid[idx])));
                const __m256 rv = _mm256_xor_ps(_mm256_mul_ps(_mm256_set1_ps(dl), gv), dq_sign_mask8(signs[l]));
                _mm256_storeu_ps(y, rv);
#else
                const uint8_t *grid = (const uint8_t *)(iq2s_grid + idx);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                }
#endif
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

static void dequant_row_iq3_xxs(const block_iq3_xxs *restrict x, float *restrict y, uint64_t nb) {
    uint32_t aux32;

    for (uint64_t i = 0; i < nb; i++) {
        const float d = sg_fp16_to_fp32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *scales_and_signs = qs + QK_K/4;

        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, scales_and_signs + 4*ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
#ifdef __AVX2__
            const __m256 vdb = _mm256_set1_ps(db);
#endif
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
#ifdef __AVX2__
                const uint64_t g64 = (uint64_t)iq3xxs_grid[qs[2*l+0]] | ((uint64_t)iq3xxs_grid[qs[2*l+1]] << 32);
                const __m256 gv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g64)));
                _mm256_storeu_ps(y, _mm256_xor_ps(_mm256_mul_ps(vdb, gv), dq_sign_mask8(signs)));
#else
                const uint8_t *grid1 = (const uint8_t *)(iq3xxs_grid + qs[2*l+0]);
                const uint8_t *grid2 = (const uint8_t *)(iq3xxs_grid + qs[2*l+1]);
                for (int j = 0; j < 4; ++j) {
                    y[j+0] = db * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    y[j+4] = db * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
#endif
                y += 8;
            }
            qs += 8;
        }
    }
}

static void dequant_row_iq4_nl(const block_iq4_nl *restrict x, float *restrict y, uint64_t nb) {
#ifdef __AVX2__
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *qs = x[i].qs;

        const float d = sg_fp16_to_fp32(x[i].d);
#ifdef __AVX2__
        const __m256 vd = _mm256_set1_ps(d);
        const __m128i qv = _mm_loadu_si128((const __m128i *)qs);
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qv, m0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qv, 4), m0f));
        dq_store_i8x16_scaled(y,      lo, vd);
        dq_store_i8x16_scaled(y + 16, hi, vd);
#else
        for (int j = 0; j < QK4_NL/2; ++j) {
            y[j+       0] = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j+QK4_NL/2] = d * kvalues_iq4nl[qs[j] >>  4];
        }
#endif
        y  += QK4_NL;
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// IQ1_S: fp16 scale, 32 low index bytes, 8 x u16 (4 x 3 high index bits, 3-bit
// scale, sign of the offset 1/8) for 256 weights.
static void dequant_row_iq1_s(const uint8_t *p, float *y, uint64_t nb) {
    for (uint64_t b = 0; b < nb; b++, p += 50) {
        uint16_t dh;
        memcpy(&dh, p, 2);
        const float d = sg_fp16_to_fp32(dh);
        for (int i = 0; i < 8; i++) {
            uint16_t h;
            memcpy(&h, p + 34 + 2 * i, 2);
            const float dl = d * (float)(2 * ((h >> 12) & 7) + 1), delta = h & 0x8000 ? -0.125f : 0.125f;
            for (int l = 0; l < 4; l++) {
                const uint16_t g = iq1s_grid2[p[2 + 4 * i + l] | (((h >> (3 * l)) & 7) << 8)];
                for (int j = 0; j < 8; j++) *y++ = dl * ((float)((g >> (2 * j)) & 3) - 1.0f + delta);
            }
        }
    }
}
// IQ1_M: 32 low index bytes, 16 bytes of 2 x (3 high index bits, sign of the offset
// 1/8), 4 x u16 (4 x 3-bit scales, a quarter of the fp16 scale) for 256 weights.
static void dequant_row_iq1_m(const uint8_t *p, float *y, uint64_t nb) {
    for (uint64_t b = 0; b < nb; b++, p += 56) {
        uint16_t sc[4];
        memcpy(sc, p + 48, 8);
        const float d = sg_fp16_to_fp32((uint16_t)(sc[0] >> 12 | (sc[1] >> 12) << 4 | (sc[2] >> 12) << 8 | (sc[3] >> 12) << 12));
        for (int i = 0; i < 32; i++) {   // 8 weights each, two of them a scale
            const int h = p[32 + i / 2] >> (4 * (i & 1)), q = i / 4;
            const float dl = d * (float)(2 * ((sc[q / 2] >> (6 * (q & 1) + 3 * ((i >> 1) & 1))) & 7) + 1), delta = h & 8 ? -0.125f : 0.125f;
            const uint16_t g = iq1s_grid2[p[i] | (h & 7) << 8];
            for (int j = 0; j < 8; j++) *y++ = dl * ((float)((g >> (2 * j)) & 3) - 1.0f + delta);
        }
    }
}
// IQ3_S: fp16 scale, 64 low index bytes, 8 bytes of high index bits, 32 of signs, 4 of scales.
static void dequant_row_iq3_s(const uint8_t *restrict p, float *restrict y, uint64_t nb) {
    for (uint64_t b = 0; b < nb; b++, p += 110) {
        uint16_t dh;
        memcpy(&dh, p, 2);
        const float d = sg_fp16_to_fp32(dh);
        for (int i = 0; i < 64; i += 2) {   // 8 weights (2 x 4) share a scale and sign byte
            const int sc = (p[106 + i / 16] >> (4 * ((i >> 3) & 1))) & 15;
            const float db = d * (float)(1 + 2 * sc);
            const uint8_t sb = p[74 + i / 2];
            const uint32_t g0 = iq3s_grid[p[2 + i]     | ((p[66 + i / 8] >> (i & 7)) & 1) << 8];
            const uint32_t g1 = iq3s_grid[p[2 + i + 1] | ((p[66 + (i + 1) / 8] >> ((i + 1) & 7)) & 1) << 8];
#ifdef __AVX2__
            const uint64_t g64 = (uint64_t)g0 | ((uint64_t)g1 << 32);
            const __m256 gv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g64)));
            _mm256_storeu_ps(y, _mm256_xor_ps(_mm256_mul_ps(_mm256_set1_ps(db), gv), dq_sign_mask8(sb)));
            y += 8;
#else
            for (int j = 0; j < 4; j++) *y++ = db * (float)((g0 >> (8 * j)) & 255) * (sb & (1 << j) ? -1.0f : 1.0f);
            for (int j = 0; j < 4; j++) *y++ = db * (float)((g1 >> (8 * j)) & 255) * (sb & (1 << (j + 4)) ? -1.0f : 1.0f);
#endif
        }
    }
}
// 4-bit floats of the Open Compute formats, as twice their value (kvalues_mxfp4),
// so the scales are decoded as half of theirs. MXFP4: a power of two for 32
// weights. NVFP4: 4 scales with 4 exponent and 3 mantissa bits for 4 x 16.
static inline float e8m0_half(uint8_t x) {
    uint32_t bits = x >= 2 ? ((uint32_t)(x - 1) << 23) : (x == 1 ? 0x00400000u : 0x00200000u);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static inline float ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 15u, m = x & 7u;
    if (e == 0) return (float)m * 0x1.0p-10f;
    const uint32_t bits = ((e + 119u) << 23) | (m << 20);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static void dequant_row_q5_0(const uint8_t *restrict p, float *restrict y, uint64_t nb) {   // scale, 32 high bits, 32 x 4 low bits
    for (uint64_t b = 0; b < nb; b++, p += 22, y += 32) {
        uint16_t dh;
        uint32_t h;
        memcpy(&dh, p, 2); memcpy(&h, p + 2, 4);
        const float d = sg_fp16_to_fp32(dh);
        for (int j = 0; j < 32; j++) y[j] = d * (float)((int)((p[6 + j % 16] >> (j / 16 * 4)) & 15) + (int)((h >> j) & 1) * 16 - 16);
    }
}
static void dequant_row_mxfp4(const uint8_t *restrict p, float *restrict y, uint64_t nb) {
#ifdef __AVX2__
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (uint64_t b = 0; b < nb; b++, p += 17, y += 32) {
        const float d = e8m0_half(p[0]);
#ifdef __AVX2__
        const __m256 vd = _mm256_set1_ps(d);
        const __m128i qv = _mm_loadu_si128((const __m128i *)(p + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qv, m0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qv, 4), m0f));
        dq_store_i8x16_scaled(y,      lo, vd);
        dq_store_i8x16_scaled(y + 16, hi, vd);
#else
        for (int j = 0; j < 16; j++) { y[j] = d * (float)kvalues_mxfp4[p[1 + j] & 15]; y[j + 16] = d * (float)kvalues_mxfp4[p[1 + j] >> 4]; }
#endif
    }
}
static void dequant_row_nvfp4(const uint8_t *restrict p, float *restrict y, uint64_t nb) {
#ifdef __AVX2__
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (uint64_t b = 0; b < nb; b++, p += 36)
        for (int s = 0; s < 4; s++, y += 16) {
            const float d = ue4m3_half(p[s]);
            const uint8_t *q = p + 4 + 8 * s;
#ifdef __AVX2__
            const __m256 vd = _mm256_set1_ps(d);
            const __m128i qv = _mm_loadl_epi64((const __m128i *)q);
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qv, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qv, 4), m0f));
            _mm256_storeu_ps(y,     _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
            _mm256_storeu_ps(y + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
#else
            for (int j = 0; j < 8; j++) { y[j] = d * (float)kvalues_mxfp4[q[j] & 15]; y[j + 8] = d * (float)kvalues_mxfp4[q[j] >> 4]; }
#endif
        }
}

// Formats used only by the general graph backend (genx).
static bool dequant_row_small(uint32_t type, const uint8_t *p, float *y, uint64_t n) {
    const uint32_t bs = type == SG_GGML_TYPE_Q4_0 ? 32 : type == SG_GGML_TYPE_Q2_0 ? 64 :
                        type == SG_GGML_TYPE_Q1_0 || type == SG_GGML_TYPE_PTQ1_0 || type == SG_GGML_TYPE_PQ2_0 ? 128 : 256;
    const uint32_t bb = type == SG_GGML_TYPE_IQ2_XXS ? 66 : type == SG_GGML_TYPE_IQ4_XS ? 136 :
                        type == SG_GGML_TYPE_PTQ1_0 ? 28 : type == SG_GGML_TYPE_PQ2_0 ? 34 : 18;
    if (n % bs != 0) return false;
    for (uint64_t b = 0; b < n / bs; b++, p += bb, y += bs) {
        uint16_t dh;
        memcpy(&dh, type == SG_GGML_TYPE_PTQ1_0 ? p + 26 : p, 2);
        const float d = sg_fp16_to_fp32(dh);
        const uint8_t *q = p + 2;
        switch (type) {
        case SG_GGML_TYPE_Q4_0: {
#ifdef __AVX2__
            const __m256 vd = _mm256_set1_ps(d);
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i c8 = _mm_set1_epi8(8);
            const __m128i qv = _mm_loadu_si128((const __m128i *)q);
            const __m128i lo = _mm_sub_epi8(_mm_and_si128(qv, m0f), c8);
            const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qv, 4), m0f), c8);
            dq_store_i8x16_scaled(y,      lo, vd);
            dq_store_i8x16_scaled(y + 16, hi, vd);
#else
            for (int j = 0; j < 16; j++) {
                y[j] = d * (float)((q[j] & 15) - 8);
                y[j + 16] = d * (float)((q[j] >> 4) - 8);
            }
#endif
            break;
        }
        case SG_GGML_TYPE_Q1_0:
            for (int j = 0; j < 128; j++) y[j] = (q[j / 8] >> (j % 8)) & 1 ? d : -d;
            break;
        case SG_GGML_TYPE_Q2_0: case SG_GGML_TYPE_PQ2_0:
            for (uint32_t j = 0; j < bs; j++) y[j] = d * (float)(((q[j / 4] >> (2 * (j % 4))) & 3) - 1);
            break;
        case SG_GGML_TYPE_PTQ1_0: {   // stages of 16 and 8 bytes, 5 trits each; then 2 bytes of 4
            static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
            float *o = y;
            for (uint32_t j = 0, c = 16; j < 24; j += c, c = 8)
                for (int t = 0; t < 5; t++)
                    for (uint32_t m = 0; m < c; m++)
                        *o++ = d * (float)(((uint8_t)(p[j + m] * pow3[t]) * 3 >> 8) - 1);
            for (int t = 0; t < 4; t++)
                for (int h = 0; h < 2; h++) *o++ = d * (float)(((uint8_t)(p[24 + h] * pow3[t]) * 3 >> 8) - 1);
            break;
        }
        case SG_GGML_TYPE_IQ2_XXS:
            for (int i = 0; i < 8; i++) {
                uint32_t s;
                memcpy(&s, q + 8 * i + 4, 4);
                const float db = d * (0.5f + (float)(s >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint64_t g = iq2xxs_grid[q[8 * i + l]];
                    const uint8_t sg = ksigns_iq2xs[(s >> (7 * l)) & 127];
                    for (int j = 0; j < 8; j++)
                        y[32 * i + 8 * l + j] = db * (float)((g >> (8 * j)) & 255) * (sg & (1 << j) ? -1.0f : 1.0f);
                }
            }
            break;
        case SG_GGML_TYPE_IQ4_XS: {   // d, scales_h u16, scales_l[4], qs[128]
            uint16_t sh;
            memcpy(&sh, p + 2, 2);
#ifdef __AVX2__
            const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
            const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
            for (int i = 0; i < 8; i++) {
                const int ls = ((p[4 + i / 2] >> (4 * (i % 2))) & 15) | (((sh >> (2 * i)) & 3) << 4);
                const float dl = d * (float)(ls - 32);
#ifdef __AVX2__
                const __m256 vdl = _mm256_set1_ps(dl);
                const __m128i qv = _mm_loadu_si128((const __m128i *)(p + 8 + 16 * i));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qv, m0f));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qv, 4), m0f));
                dq_store_i8x16_scaled(y + 32 * i,      lo, vdl);
                dq_store_i8x16_scaled(y + 32 * i + 16, hi, vdl);
#else
                for (int j = 0; j < 16; j++) {
                    y[32 * i + j] = dl * (float)kvalues_iq4nl[p[8 + 16 * i + j] & 15];
                    y[32 * i + j + 16] = dl * (float)kvalues_iq4nl[p[8 + 16 * i + j] >> 4];
                }
#endif
            }
            break;
        }
        default: return false;
        }
    }
    return true;
}

bool sg_dequant_row(uint32_t type, const void *src, float *dst, uint64_t n) {
    if (n > 0 && (src == NULL || dst == NULL)) {
        return false;
    }

    switch (type) {
    case SG_GGML_TYPE_F32:
        if (n > 0) {
            memcpy(dst, src, (size_t) n * sizeof(float));
        }
        return true;
    case SG_GGML_TYPE_F16: {
        const uint8_t *p = (const uint8_t *)src;
        uint64_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p + i * 2))));
        }
#endif
        for (; i < n; i++) {
            uint16_t h;
            memcpy(&h, p + i * 2, 2);
            dst[i] = sg_fp16_to_fp32(h);
        }
        return true;
    }
    case SG_GGML_TYPE_BF16: {
        const uint8_t *p = (const uint8_t *)src;
        uint64_t i = 0;
#ifdef __AVX2__
        for (; i + 8 <= n; i += 8) {
            const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + i * 2))), 16);
            _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
        }
#endif
        for (; i < n; i++) {
            uint16_t h;
            memcpy(&h, p + i * 2, 2);
            dst[i] = sg_bf16_to_fp32(h);
        }
        return true;
    }
    case SG_GGML_TYPE_Q8_0:
        if (n % QK8_0) return false;
        dequant_row_q8_0(src, dst, n / QK8_0);
        return true;
    case SG_GGML_TYPE_Q4_K:
        if (n % QK_K) return false;
        dequant_row_q4_K(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_Q5_K:
        if (n % QK_K) return false;
        dequant_row_q5_K(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_Q6_K:
        if (n % QK_K) return false;
        dequant_row_q6_K(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_IQ2_XS:
        if (n % QK_K) return false;
        dequant_row_iq2_xs(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_IQ2_S:
        if (n % QK_K) return false;
        dequant_row_iq2_s(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_IQ3_XXS:
        if (n % QK_K) return false;
        dequant_row_iq3_xxs(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_IQ4_NL:
        if (n % QK4_NL) return false;
        dequant_row_iq4_nl(src, dst, n / QK4_NL);
        return true;
    case SG_GGML_TYPE_IQ1_S:
        if (n % QK_K) return false;
        dequant_row_iq1_s(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_IQ1_M:
        if (n % QK_K) return false;
        dequant_row_iq1_m(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_IQ3_S:
        if (n % QK_K) return false;
        dequant_row_iq3_s(src, dst, n / QK_K);
        return true;
    case SG_GGML_TYPE_Q5_0:
        if (n % 32) return false;
        dequant_row_q5_0(src, dst, n / 32);
        return true;
    case SG_GGML_TYPE_MXFP4:
        if (n % 32) return false;
        dequant_row_mxfp4(src, dst, n / 32);
        return true;
    case SG_GGML_TYPE_NVFP4:
        if (n % 64) return false;
        dequant_row_nvfp4(src, dst, n / 64);
        return true;
    case SG_GGML_TYPE_Q4_0: case SG_GGML_TYPE_IQ2_XXS: case SG_GGML_TYPE_IQ4_XS:
    case SG_GGML_TYPE_Q1_0: case SG_GGML_TYPE_Q2_0: case SG_GGML_TYPE_PTQ1_0:
    case SG_GGML_TYPE_PQ2_0:
        return dequant_row_small(type, src, dst, n);
    default:
        return false;
    }
}
