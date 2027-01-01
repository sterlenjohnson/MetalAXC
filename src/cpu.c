// Scalar float kernels. See cpu.h.

#include "cpu.h"

#include <dispatch/dispatch.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>

static bool mv_rows(const sg_matrix *m, const float *x, float *y, uint32_t from, uint32_t to) {
    float stk[8192];
    float *row = m->n_in <= 8192 ? stk : malloc((size_t)m->n_in * sizeof(float));
    if (row == NULL) {
        return false;
    }
    const uint8_t *w = m->data;
    bool ok = true;
    for (uint32_t o = from; o < to && ok; o++) {
        ok = sg_dequant_row(m->type, w + (size_t)o * m->row_bytes, row, m->n_in);
        if (ok) y[o] = sg_dot(row, x, m->n_in);
    }
    if (row != stk) free(row);
    return ok;
}

// Rows are independent, so large matrices are shared out to the cores: same bits.
bool sg_mv(const sg_matrix *m, const float *x, float *y) {
    enum { PART = 64 };
    if (m->n_out <= PART || (uint64_t)m->n_in * m->n_out < 1u << 18) {
        return mv_rows(m, x, y, 0, m->n_out);
    }
    __block _Atomic bool ok = true;
    dispatch_apply((m->n_out + PART - 1) / PART, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const uint32_t from = (uint32_t)i * PART, to = m->n_out - from < PART ? m->n_out : from + PART;
        if (!mv_rows(m, x, y, from, to)) atomic_store_explicit(&ok, false, memory_order_relaxed);
    });
    return atomic_load(&ok);
}

void sg_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    const float sum = sg_dot(x, x, n);
    const float scale = 1.0f / sqrtf(sum / (float)n + eps);
    uint32_t i = 0;
#ifdef __AVX2__
    const __m256 vs = _mm256_set1_ps(scale);
    if (w != NULL) {
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs), _mm256_loadu_ps(w + i)));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
        }
    }
#endif
    for (; i < n; i++) {
        out[i] = x[i] * scale * (w ? w[i] : 1.0f);
    }
}

void sg_grouped_rmsnorm(float *out, const float *x, const float *w,
                        uint32_t n, uint32_t hc, float eps) {
    for (uint32_t s = 0; s < hc; s++) {
        sg_rmsnorm(out + (size_t)s * n, x + (size_t)s * n, w ? w + (size_t)s * n : NULL, n, eps);
    }
}

void sg_l2norm(float *out, const float *x, uint32_t n, float eps) {
    const float sum = sg_dot(x, x, n);
    // 1 / sqrt(sum + eps), as llama.cpp's build_gdn_l2_norm; ggml's L2_NORM
    // (1 / max(norm, eps)) differs when a head's norm is small
    const float scale = 1.0f / sqrtf(sum + eps);
    uint32_t i = 0;
#ifdef __AVX2__
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
#endif
    for (; i < n; i++) {
        out[i] = x[i] * scale;
    }
}

void sg_softmax(float *x, uint32_t n) {
    if (n == 0) return;
    float mx = x[0];
    uint32_t i = 1;
#ifdef __AVX2__
    if (n >= 8) {
        __m256 vm = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= n; i += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + i));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        mx = _mm_cvtss_f32(m4);
    }
#endif
    for (; i < n; i++) {
        if (x[i] > mx) mx = x[i];
    }
    float sum = 0.0f;
    for (i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    i = 0;
#ifdef __AVX2__
    const __m256 vi = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vi));
    }
#endif
    for (; i < n; i++) {
        x[i] *= inv;
    }
}

void sg_silu(float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        x[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

void sg_sigmoid(float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        x[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

void sg_softplus(float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        // log(1 + exp(x)), stable for large x
        x[i] = x[i] > 20.0f ? x[i] : log1pf(expf(x[i]));
    }
}

float sg_dot(const float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    float s = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    const __m256 sum8 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));
    sum4 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    sum4 = _mm_add_ss(sum4, _mm_movehdup_ps(sum4));
    s = _mm_cvtss_f32(sum4);
#endif
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

void sg_axpy(float *y, const float *x, float a, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        y[i] += a * x[i];
    }
}

void sg_add(float *y, const float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        y[i] += x[i];
    }
}

void sg_scale(float *x, float s, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        x[i] *= s;
    }
}
