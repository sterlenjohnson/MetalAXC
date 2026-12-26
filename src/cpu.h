#ifndef SENGINE_CPU_H
#define SENGINE_CPU_H

// Scalar float kernels: the correctness oracle for the Metal backend.
// Plain C, no dependencies.

#include "dequant.h"

#include <stdint.h>

// A packed weight matrix as one logical [n_in, n_out] view. row_bytes is the
// stride between output rows; the dequantizer knows each type's block layout.
typedef struct {
    const void *data;
    uint32_t    type;
    uint32_t    n_in;
    uint32_t    n_out;
    uint64_t    row_bytes;
} sg_matrix;

// y[o] = dot(dequant(row o), x). Returns false on an unsupported type.
bool sg_mv(const sg_matrix *m, const float *x, float *y);

void sg_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps);
// RMSNorm per hyper-connection stream: x is [n, hc] stream-major, w is [n, hc].
void sg_grouped_rmsnorm(float *out, const float *x, const float *w,
                        uint32_t n, uint32_t hc, float eps);
void sg_l2norm(float *out, const float *x, uint32_t n, float eps);
void sg_softmax(float *x, uint32_t n);

void sg_silu(float *x, uint32_t n);
void sg_sigmoid(float *x, uint32_t n);
void sg_softplus(float *x, uint32_t n);

float sg_dot(const float *a, const float *b, uint32_t n);
void  sg_axpy(float *y, const float *x, float a, uint32_t n);
void  sg_add(float *y, const float *x, uint32_t n);
void  sg_scale(float *x, float s, uint32_t n);

#endif
