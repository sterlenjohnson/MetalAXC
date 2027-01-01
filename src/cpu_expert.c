// CPU routed experts. See cpu_expert.h.

#include "cpu_expert.h"

#include "cpu.h"
#include "cpu_budget.h"
#include "dequant.h"
#include "quant_tables.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define QK 256

static inline float fp16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Register-only sign-bit mask: bit j of s lands in bit 31 of lane j (no 8 KiB LUT or pthread_once).
static inline __m256 grid8(uint64_t bytes, uint32_t s) {
    const __m256 g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)bytes)));
    const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i sm = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int)s), sh),
                                        _mm256_set1_epi32((int)0x80000000u));
    return _mm256_xor_ps(g, _mm256_castsi256_ps(sm));
}

static float dot_iq2_xs(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 74, x += QK) {
        const float d = fp16(p) * 0.25f;
        const uint16_t *qs = (const uint16_t *)(const void *)(p + 2);
        const uint8_t *sc = p + 2 + QK / 4;
        for (uint32_t ib = 0; ib < 8; ib++) {
            uint16_t q0, q1, q2, q3;
            memcpy(&q0, qs + 4 * ib + 0, 2);
            memcpy(&q1, qs + 4 * ib + 1, 2);
            memcpy(&q2, qs + 4 * ib + 2, 2);
            memcpy(&q3, qs + 4 * ib + 3, 2);
            const float *xx = x + 32 * ib;
            __m256 t0 = _mm256_mul_ps(grid8(iq2xs_grid[q0 & 511], ksigns_iq2xs[q0 >> 9]), _mm256_loadu_ps(xx));
            t0 = _mm256_fmadd_ps(grid8(iq2xs_grid[q1 & 511], ksigns_iq2xs[q1 >> 9]), _mm256_loadu_ps(xx + 8), t0);
            __m256 t1 = _mm256_mul_ps(grid8(iq2xs_grid[q2 & 511], ksigns_iq2xs[q2 >> 9]), _mm256_loadu_ps(xx + 16));
            t1 = _mm256_fmadd_ps(grid8(iq2xs_grid[q3 & 511], ksigns_iq2xs[q3 >> 9]), _mm256_loadu_ps(xx + 24), t1);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf))), t0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] >> 4))), t1, acc1);
        }
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

static float dot_iq2_s(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 82, x += QK) {
        const float d = fp16(p) * 0.25f;
        const uint8_t *qs = p + 2, *qh = p + 2 + QK / 4, *sc = qh + QK / 32;
        const uint8_t *signs = qs + QK / 8;
        for (uint32_t ib = 0; ib < 8; ib++) {
            const uint32_t hi = qh[ib];
            const uint32_t g0 = qs[4 * ib + 0] | ((hi << 8) & 0x300);
            const uint32_t g1 = qs[4 * ib + 1] | ((hi << 6) & 0x300);
            const uint32_t g2 = qs[4 * ib + 2] | ((hi << 4) & 0x300);
            const uint32_t g3 = qs[4 * ib + 3] | ((hi << 2) & 0x300);
            const float *xx = x + 32 * ib;
            __m256 t0 = _mm256_mul_ps(grid8(iq2s_grid[g0], signs[4 * ib + 0]), _mm256_loadu_ps(xx));
            t0 = _mm256_fmadd_ps(grid8(iq2s_grid[g1], signs[4 * ib + 1]), _mm256_loadu_ps(xx + 8), t0);
            __m256 t1 = _mm256_mul_ps(grid8(iq2s_grid[g2], signs[4 * ib + 2]), _mm256_loadu_ps(xx + 16));
            t1 = _mm256_fmadd_ps(grid8(iq2s_grid[g3], signs[4 * ib + 3]), _mm256_loadu_ps(xx + 24), t1);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf))), t0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] >> 4))), t1, acc1);
        }
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

static float dot_iq3_xxs(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 98, x += QK) {
        const float d = fp16(p) * 0.5f;
        const uint8_t *qs = p + 2, *ss = p + 2 + QK / 4;
        for (uint32_t ib = 0; ib < 8; ib++) {
            uint32_t aux;
            memcpy(&aux, ss + 4 * ib, 4);
            __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
            for (uint32_t l = 0; l < 4; l += 2) {
                const uint64_t g0 = (uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l]] |
                                    ((uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l + 1]] << 32);
                const uint64_t g1 = (uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l + 2]] |
                                    ((uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l + 3]] << 32);
                t0 = _mm256_fmadd_ps(grid8(g0, ksigns_iq2xs[(aux >> (7 * l)) & 127]),
                                     _mm256_loadu_ps(x + 32 * ib + 8 * l), t0);
                t1 = _mm256_fmadd_ps(grid8(g1, ksigns_iq2xs[(aux >> (7 * (l + 1))) & 127]),
                                     _mm256_loadu_ps(x + 32 * ib + 8 * (l + 1)), t1);
            }
            const __m256 sv = _mm256_set1_ps(d * (0.5f + (float)(aux >> 28)));
            acc0 = _mm256_fmadd_ps(sv, t0, acc0);
            acc1 = _mm256_fmadd_ps(sv, t1, acc1);
        }
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

static float dot_q8_0(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 34, x += 32) {
        const __m256 vd = _mm256_set1_ps(fp16(p));
        const __m128i q0 = _mm_loadu_si128((const __m128i *)(p + 2));
        const __m128i q1 = _mm_loadu_si128((const __m128i *)(p + 18));
        __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(x));
        t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(x + 8), t0);
        __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(x + 16));
        t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(x + 24), t1);
        acc0 = _mm256_fmadd_ps(vd, t0, acc0);
        acc1 = _mm256_fmadd_ps(vd, t1, acc1);
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

static float dot_iq4_nl(const uint8_t *p, const float *x, uint32_t nb) {
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 18, x += 32) {
        const __m256 vd = _mm256_set1_ps(fp16(p));
        const __m128i qv = _mm_loadu_si128((const __m128i *)(p + 2));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qv, m0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qv, 4), m0f));
        __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(x));
        t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(x + 8), t0);
        __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(x + 16));
        t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(x + 24), t1);
        acc0 = _mm256_fmadd_ps(vd, t0, acc0);
        acc1 = _mm256_fmadd_ps(vd, t1, acc1);
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

static float dot_q4_k(const uint8_t *p, const float *x, uint32_t nb) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 144, x += QK) {
        const float d = fp16(p), dm = fp16(p + 2);
        const uint8_t *sc = p + 4, *qs = p + 16;
        for (int g = 0; g < 4; g++, qs += 32) {
            const int is0 = 2 * g, is1 = is0 + 1;
            const uint8_t s0 = is0 < 4 ? (sc[is0] & 63) : ((sc[is0 + 4] & 0xF) | ((sc[is0 - 4] >> 6) << 4));
            const uint8_t m0 = is0 < 4 ? (sc[is0 + 4] & 63) : ((sc[is0 + 4] >> 4) | ((sc[is0] >> 6) << 4));
            const uint8_t s1 = is1 < 4 ? (sc[is1] & 63) : ((sc[is1 + 4] & 0xF) | ((sc[is1 - 4] >> 6) << 4));
            const uint8_t m1 = is1 < 4 ? (sc[is1 + 4] & 63) : ((sc[is1 + 4] >> 4) | ((sc[is1] >> 6) << 4));
            const __m256 d0 = _mm256_set1_ps(d * s0), vm0 = _mm256_set1_ps(dm * m0);
            const __m256 d1 = _mm256_set1_ps(d * s1), vm1 = _mm256_set1_ps(dm * m1);
            const float *xx = x + g * 64;
            __m256 t0 = _mm256_setzero_ps(), sx0 = _mm256_setzero_ps();
            __m256 t1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();
            for (int k = 0; k < 2; k++) {
                const __m128i qv = _mm_loadu_si128((const __m128i *)(qs + 16 * k));
                const __m128i lo = _mm_and_si128(qv, m0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), m0f);
                const __m256 xa0 = _mm256_loadu_ps(xx + 16 * k),     xa1 = _mm256_loadu_ps(xx + 16 * k + 8);
                const __m256 xb0 = _mm256_loadu_ps(xx + 32 + 16 * k), xb1 = _mm256_loadu_ps(xx + 32 + 16 * k + 8);
                t0  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), xa0, t0);
                t0  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), xa1, t0);
                sx0 = _mm256_add_ps(sx0, _mm256_add_ps(xa0, xa1));
                t1  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), xb0, t1);
                t1  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), xb1, t1);
                sx1 = _mm256_add_ps(sx1, _mm256_add_ps(xb0, xb1));
            }
            acc0 = _mm256_fnmadd_ps(vm0, sx0, _mm256_fmadd_ps(d0, t0, acc0));
            acc1 = _mm256_fnmadd_ps(vm1, sx1, _mm256_fmadd_ps(d1, t1, acc1));
        }
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

static float dot_q6_k(const uint8_t *p, const float *x, uint32_t nb) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i c32 = _mm_set1_epi8(32);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 210, x += QK) {
        const float d = fp16(p + 208);
        const uint8_t *ql = p, *qh = p + 128;
        const int8_t *sc = (const int8_t *)(p + 192);
        for (int n = 0; n < 2; n++, ql += 64, qh += 32, sc += 8) {
            const float *xx = x + n * 128;
            for (int is = 0; is < 2; is++) {
                const int l0 = is * 16;
                const __m128i ql0 = _mm_loadu_si128((const __m128i *)(ql + l0));
                const __m128i ql1 = _mm_loadu_si128((const __m128i *)(ql + l0 + 32));
                const __m128i qhv = _mm_loadu_si128((const __m128i *)(qh + l0));
                const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, m0f), _mm_slli_epi16(_mm_and_si128(qhv, m03), 4)), c32);
                const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m03), 4)), c32);
                const __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m03), 4)), c32);
                const __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m03), 4)), c32);
                __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xx + l0));
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xx + l0 + 8), t1);
                __m256 t2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), _mm256_loadu_ps(xx + l0 + 32));
                t2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))), _mm256_loadu_ps(xx + l0 + 40), t2);
                __m256 t3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), _mm256_loadu_ps(xx + l0 + 64));
                t3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8))), _mm256_loadu_ps(xx + l0 + 72), t3);
                __m256 t4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4)), _mm256_loadu_ps(xx + l0 + 96));
                t4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q4, 8))), _mm256_loadu_ps(xx + l0 + 104), t4);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[is + 0]), t1, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[is + 2]), t2, acc1);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[is + 4]), t3, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[is + 6]), t4, acc1);
            }
        }
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

// Keep 32 KiB fallback stack frame out of sg_cpu_row_dot's fast path (avoids ___chkstk_darwin per row).
static __attribute__((noinline)) bool row_dot_fallback(uint32_t type, const uint8_t *row, const float *x, uint32_t n_in, float *out) {
    float buf[8192];
    if (n_in > 8192 || !sg_dequant_row(type, row, buf, n_in)) return false;
    *out = sg_dot(buf, x, n_in);
    return true;
}

bool sg_cpu_row_dot(uint32_t type, const uint8_t *row, const float *x, uint32_t n_in, float *out) {
    if (n_in % QK == 0) {
        if (type == SG_GGML_TYPE_IQ2_XS) { *out = dot_iq2_xs(row, x, n_in / QK); return true; }
        if (type == 22)                  { *out = dot_iq2_s(row, x, n_in / QK); return true; }
        if (type == 18)                  { *out = dot_iq3_xxs(row, x, n_in / QK); return true; }
        if (type == SG_GGML_TYPE_Q4_K)   { *out = dot_q4_k(row, x, n_in / QK); return true; }
        if (type == SG_GGML_TYPE_Q6_K)   { *out = dot_q6_k(row, x, n_in / QK); return true; }
    }
    if (n_in % 32 == 0) {
        if (type == SG_GGML_TYPE_Q8_0)   { *out = dot_q8_0(row, x, n_in / 32); return true; }
        if (type == SG_GGML_TYPE_IQ4_NL) { *out = dot_iq4_nl(row, x, n_in / 32); return true; }
    }
    return row_dot_fallback(type, row, x, n_in, out);
}

#define ROWS_PER_TASK 64

bool sg_cpu_experts(uint32_t n, const uint8_t *const (*w)[3], const sg_expert_geom *g,
                    const float *x, float *out, float *scratch) {
    const uint32_t ff = g->n_ff, ne = g->n_embd;
    __block _Atomic bool ok = true;
    // Pair gate and up rows in each task so x stays hot in L1D across both projections.
    const uint32_t t1 = (ff + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    sg_cpu_apply(SG_CPU_PHASE_DECODE, (size_t)n * t1, ^(size_t task) {
        const uint32_t e = (uint32_t)(task / t1), r0 = (uint32_t)(task % t1) * ROWS_PER_TASK;
        const uint32_t r1 = r0 + ROWS_PER_TASK < ff ? r0 + ROWS_PER_TASK : ff;
        float *gu = scratch + (size_t)e * 2 * ff;
        for (uint32_t row = r0; row < r1; row++) {
            if (!sg_cpu_row_dot(g->type[0], w[e][0] + (uint64_t)row * g->row_bytes[0], x, ne, &gu[row]) ||
                !sg_cpu_row_dot(g->type[1], w[e][1] + (uint64_t)row * g->row_bytes[1], x, ne, &gu[ff + row]))
                atomic_store_explicit(&ok, false, memory_order_relaxed);
        }
        // Vectorized SiLU(gate) * up in-place while gu[r0..r1) is hot in L1.
        const int cnt = (int)(r1 - r0);
        if (cnt > 0) {
            float neg[ROWS_PER_TASK], ex[ROWS_PER_TASK];
            vDSP_vneg(gu + r0, 1, neg, 1, (vDSP_Length)cnt);
            vvexpf(ex, neg, &cnt);
            for (int i = 0; i < cnt; i++) {
                gu[r0 + (uint32_t)i] = (gu[r0 + (uint32_t)i] / (1.0f + ex[i])) * gu[ff + r0 + (uint32_t)i];
            }
        }
    });
    if (!atomic_load(&ok)) return false;
    const uint32_t t2 = (ne + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    sg_cpu_apply(SG_CPU_PHASE_DECODE, (size_t)n * t2, ^(size_t task) {
        const uint32_t e = (uint32_t)(task / t2), r0 = (uint32_t)(task % t2) * ROWS_PER_TASK;
        for (uint32_t r = r0; r < r0 + ROWS_PER_TASK && r < ne; r++) {
            if (!sg_cpu_row_dot(g->type[2], w[e][2] + (uint64_t)r * g->row_bytes[2],
                                scratch + (size_t)e * 2 * ff, ff, &out[(size_t)e * ne + r]))
                atomic_store_explicit(&ok, false, memory_order_relaxed);
        }
    });
    return atomic_load(&ok);
}

// ---- bench: metalaxc cpu-expert-bench MODEL ---------------------------------

#include "model.h"
#include <stdio.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

int sg_cpu_expert_bench(const sg_model *m) {
    static const uint32_t LAYERS[] = { 0, 24 };
    static const char *const PJ[3] = { "gate", "up", "down" };
    int fails = 0;
    for (uint32_t li = 0; li < 2; li++) {
        const uint32_t il = LAYERS[li];
        const sg_gguf_tensor_info *t[3];
        sg_expert_geom g;
        for (int pj = 0; pj < 3; pj++) {
            t[pj] = sg_model_findf(m, "blk.%u.ffn_%s_exps.weight", il, PJ[pj]);
            if (t[pj] == NULL) { printf("cpu-expert: no %s in layer %u\n", PJ[pj], il); return 1; }
            g.type[pj] = t[pj]->type;
            g.row_bytes[pj] = sg_gguf_tensor_nbytes(t[pj]) / (t[pj]->dims[1] * t[pj]->dims[2]);
        }
        g.n_embd = (uint32_t)t[0]->dims[0];
        g.n_ff = (uint32_t)t[0]->dims[1];
        enum { NE = 8 };
        const uint8_t *w[NE][3];
        for (uint32_t e = 0; e < NE; e++)
            for (int pj = 0; pj < 3; pj++)
                w[e][pj] = (const uint8_t *)sg_gguf_tensor_data(m->g, t[pj]) +
                           (uint64_t)(e * 37 % t[pj]->dims[2]) * t[pj]->dims[1] * g.row_bytes[pj];
        float *x = malloc(g.n_embd * sizeof(float));
        uint32_t seed = 12345;
        for (uint32_t i = 0; i < g.n_embd; i++) {
            seed = seed * 1664525u + 1013904223u;
            x[i] = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 2.0f;
        }
        float *out = malloc((size_t)NE * g.n_embd * sizeof(float));
        float *scr = malloc((size_t)NE * 2 * g.n_ff * sizeof(float));
        if (x == NULL || out == NULL || scr == NULL) {
            free(x); free(out); free(scr);
            printf("cpu-expert: out of memory\n");
            return 1;
        }
        // oracle: scalar dequant + dot for expert 0
        {
            float *gu = malloc(2 * g.n_ff * sizeof(float)), *ref = malloc(g.n_embd * sizeof(float));
            if (gu == NULL || ref == NULL) {
                free(gu); free(ref); free(x); free(out); free(scr);
                printf("cpu-expert: out of memory\n");
                return 1;
            }
            for (int pj = 0; pj < 2; pj++) {
                sg_matrix mm = { w[0][pj], g.type[pj], g.n_embd, g.n_ff, g.row_bytes[pj] };
                sg_mv(&mm, x, gu + pj * g.n_ff);
            }
            for (uint32_t i = 0; i < g.n_ff; i++) gu[i] = gu[i] / (1.0f + expf(-gu[i])) * gu[g.n_ff + i];
            sg_matrix md = { w[0][2], g.type[2], g.n_ff, g.n_embd, g.row_bytes[2] };
            sg_mv(&md, gu, ref);
            sg_cpu_experts(1, (const uint8_t *const (*)[3])w, &g, x, out, scr);
            double md_ = 0, mx = 0;
            for (uint32_t i = 0; i < g.n_embd; i++) {
                md_ = fmax(md_, fabs((double)out[i] - ref[i]));
                mx = fmax(mx, fabs((double)ref[i]));
            }
            printf("cpu-expert layer %u types %u/%u/%u: max|d| %.3g (max|ref| %.3g) %s\n", il,
                   g.type[0], g.type[1], g.type[2], md_, mx, md_ <= 1e-4 * fmax(1.0, mx) ? "OK" : "FAIL");
            if (md_ > 1e-4 * fmax(1.0, mx)) fails++;
            free(gu); free(ref);
        }
        static const uint32_t NS[] = { 1, 2, 4, 8 };
        for (int ni = 0; ni < 4; ni++) {
            double best = 1e9;
            for (int rep = 0; rep < 20; rep++) {
                const double t0 = now();
                sg_cpu_experts(NS[ni], (const uint8_t *const (*)[3])w, &g, x, out, scr);
                const double dt = now() - t0;
                if (rep > 2 && dt < best) best = dt;
            }
            const double bytes = (double)NS[ni] * ((double)g.n_ff * (g.row_bytes[0] + g.row_bytes[1]) + (double)g.n_embd * g.row_bytes[2]);
            printf("cpu-expert layer %u: %u experts %8.1f us  (%.1f us/expert, %.1f GB/s)\n",
                   il, NS[ni], best * 1e6, best * 1e6 / NS[ni], bytes / best / 1e9);
        }
        free(x); free(out); free(scr);
    }
    return fails;
}
