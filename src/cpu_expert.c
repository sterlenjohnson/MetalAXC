// CPU routed experts. See cpu_expert.h.

#include "cpu_expert.h"

#include "cpu.h"
#include "cpu_budget.h"
#include "dequant.h"
#include "quant_tables.h"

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

// 8 unsigned bytes -> 8 floats, negated where bit j of s is set
static inline __m256 grid8(uint64_t bytes, uint32_t s) {
    const __m256 g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)bytes)));
    const __m256i bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i m = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)s), bits), bits);
    return _mm256_xor_ps(g, _mm256_castsi256_ps(_mm256_slli_epi32(m, 31)));
}

static float dot_iq2_xs(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 74, x += QK) {
        const float d = fp16(p);
        const uint16_t *qs = (const uint16_t *)(const void *)(p + 2);
        const uint8_t *sc = p + 2 + QK / 4;
        for (uint32_t ib = 0; ib < 8; ib++) {
            __m256 t[2];
            for (uint32_t h = 0; h < 2; h++) {
                uint16_t q0, q1;
                memcpy(&q0, qs + 4 * ib + 2 * h, 2);
                memcpy(&q1, qs + 4 * ib + 2 * h + 1, 2);
                const float *xx = x + 32 * ib + 16 * h;
                t[h] = _mm256_mul_ps(grid8(iq2xs_grid[q0 & 511], ksigns_iq2xs[q0 >> 9]), _mm256_loadu_ps(xx));
                t[h] = _mm256_fmadd_ps(grid8(iq2xs_grid[q1 & 511], ksigns_iq2xs[q1 >> 9]), _mm256_loadu_ps(xx + 8), t[h]);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f), t[0], acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f), t[1], acc);
        }
    }
    return hsum(acc);
}

static float dot_iq2_s(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 82, x += QK) {
        const float d = fp16(p);
        const uint8_t *qs = p + 2, *qh = p + 2 + QK / 4, *sc = qh + QK / 32;
        const uint8_t *signs = qs + QK / 8;
        for (uint32_t ib = 0; ib < 8; ib++) {
            __m256 t[2];
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t l0 = 2 * h, l1 = 2 * h + 1;
                const uint32_t g0 = qs[4 * ib + l0] | ((qh[ib] << (8 - 2 * l0)) & 0x300);
                const uint32_t g1 = qs[4 * ib + l1] | ((qh[ib] << (8 - 2 * l1)) & 0x300);
                const float *xx = x + 32 * ib + 16 * h;
                t[h] = _mm256_mul_ps(grid8(iq2s_grid[g0], signs[4 * ib + l0]), _mm256_loadu_ps(xx));
                t[h] = _mm256_fmadd_ps(grid8(iq2s_grid[g1], signs[4 * ib + l1]), _mm256_loadu_ps(xx + 8), t[h]);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f), t[0], acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f), t[1], acc);
        }
    }
    return hsum(acc);
}

static float dot_iq3_xxs(const uint8_t *p, const float *x, uint32_t nb) {
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++, p += 98, x += QK) {
        const float d = fp16(p);
        const uint8_t *qs = p + 2, *ss = p + 2 + QK / 4;
        for (uint32_t ib = 0; ib < 8; ib++) {
            uint32_t aux;
            memcpy(&aux, ss + 4 * ib, 4);
            __m256 t = _mm256_setzero_ps();
            for (uint32_t l = 0; l < 4; l++) {
                const uint64_t g = (uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l]] |
                                   ((uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l + 1]] << 32);
                t = _mm256_fmadd_ps(grid8(g, ksigns_iq2xs[(aux >> (7 * l)) & 127]),
                                    _mm256_loadu_ps(x + 32 * ib + 8 * l), t);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (0.5f + (float)(aux >> 28)) * 0.5f), t, acc);
        }
    }
    return hsum(acc);
}

bool sg_cpu_row_dot(uint32_t type, const uint8_t *row, const float *x, uint32_t n_in, float *out) {
    if (n_in % QK == 0) {
        if (type == SG_GGML_TYPE_IQ2_XS) { *out = dot_iq2_xs(row, x, n_in / QK); return true; }
        if (type == 22)                  { *out = dot_iq2_s(row, x, n_in / QK); return true; }
        if (type == 18)                  { *out = dot_iq3_xxs(row, x, n_in / QK); return true; }
    }
    float buf[8192];
    if (n_in > 8192 || !sg_dequant_row(type, row, buf, n_in)) return false;
    *out = sg_dot(buf, x, n_in);
    return true;
}

#define ROWS_PER_TASK 64

bool sg_cpu_experts(uint32_t n, const uint8_t *const (*w)[3], const sg_expert_geom *g,
                    const float *x, float *out, float *scratch) {
    const uint32_t ff = g->n_ff, ne = g->n_embd;
    __block _Atomic bool ok = true;
    // gate and up: n experts x 2 projections x ff rows
    const uint32_t t1 = (2 * ff + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    sg_cpu_apply(SG_CPU_PHASE_DECODE, (size_t)n * t1, ^(size_t task) {
        const uint32_t e = (uint32_t)(task / t1), r0 = (uint32_t)(task % t1) * ROWS_PER_TASK;
        for (uint32_t r = r0; r < r0 + ROWS_PER_TASK && r < 2 * ff; r++) {
            const uint32_t pj = r < ff ? 0 : 1, row = r % ff;
            if (!sg_cpu_row_dot(g->type[pj], w[e][pj] + (uint64_t)row * g->row_bytes[pj], x, ne,
                                &scratch[(size_t)e * 2 * ff + r]))
                atomic_store_explicit(&ok, false, memory_order_relaxed);
        }
    });
    if (!atomic_load(&ok)) return false;
    for (uint32_t e = 0; e < n; e++) {
        float *gu = scratch + (size_t)e * 2 * ff;
        for (uint32_t i = 0; i < ff; i++) gu[i] = gu[i] / (1.0f + expf(-gu[i])) * gu[ff + i];
    }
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
