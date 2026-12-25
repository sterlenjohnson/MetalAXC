// Scalar float kernels. See cpu.h.

#include "cpu.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

bool sg_mv(const sg_matrix *m, const float *x, float *y) {
    float stack_row[8192];
    float *heap_row = NULL;
    float *row = stack_row;
    if (m->n_in > sizeof(stack_row) / sizeof(stack_row[0])) {
        heap_row = malloc((size_t)m->n_in * sizeof(float));
        if (heap_row == NULL) {
            return false;
        }
        row = heap_row;
    }
    const uint8_t *w = m->data;
    for (uint32_t o = 0; o < m->n_out; o++) {
        if (!sg_dequant_row(m->type, w + (size_t)o * m->row_bytes, row, m->n_in)) {
            free(heap_row);
            return false;
        }
        y[o] = sg_dot(row, x, m->n_in);
    }
    free(heap_row);
    return true;
}

void sg_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        sum += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(sum / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * scale * (w ? w[i] : 1.0f);
    }
}

void sg_grouped_rmsnorm(float *out, const float *x, const float *w,
                        uint32_t n, uint32_t hc, float eps) {
    for (uint32_t s = 0; s < hc; s++) {
        const float *xs = x + (size_t)s * n;
        float *os = out + (size_t)s * n;
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; i++) {
            sum += xs[i] * xs[i];
        }
        const float scale = 1.0f / sqrtf(sum / (float)n + eps);
        for (uint32_t i = 0; i < n; i++) {
            os[i] = xs[i] * scale * (w ? w[(size_t)s * n + i] : 1.0f);
        }
    }
}

void sg_l2norm(float *out, const float *x, uint32_t n, float eps) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        sum += x[i] * x[i];
    }
    // matches ggml's L2_NORM: 1 / max(sqrt(sum), eps)
    const float scale = 1.0f / fmaxf(sqrtf(sum), eps);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * scale;
    }
}

void sg_softmax(float *x, uint32_t n) {
    float mx = x[0];
    for (uint32_t i = 1; i < n; i++) {
        if (x[i] > mx) mx = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) {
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
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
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
