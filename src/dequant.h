#ifndef SENGINE_DEQUANT_H
#define SENGINE_DEQUANT_H

// Reference dequantization of packed ggml rows into float32.
//
// Type ids mirror enum ggml_type in ggml.h so they can be compared with
// sg_gguf_tensor_info.type directly.

#include <stdbool.h>
#include <stdint.h>

#define SG_GGML_TYPE_F32     0
#define SG_GGML_TYPE_F16     1
#define SG_GGML_TYPE_Q4_0    2
#define SG_GGML_TYPE_Q5_0    6
#define SG_GGML_TYPE_Q8_0    8
#define SG_GGML_TYPE_Q4_K   12
#define SG_GGML_TYPE_Q5_K   13
#define SG_GGML_TYPE_Q6_K   14
#define SG_GGML_TYPE_IQ2_XXS 16
#define SG_GGML_TYPE_IQ2_XS 17
#define SG_GGML_TYPE_IQ3_XXS 18
#define SG_GGML_TYPE_IQ1_S  19
#define SG_GGML_TYPE_IQ4_NL 20
#define SG_GGML_TYPE_IQ2_S  22
#define SG_GGML_TYPE_IQ4_XS 23
#define SG_GGML_TYPE_IQ3_S  21
#define SG_GGML_TYPE_IQ1_M  29
#define SG_GGML_TYPE_BF16   30
#define SG_GGML_TYPE_MXFP4  39
#define SG_GGML_TYPE_NVFP4  40
#define SG_GGML_TYPE_Q1_0   41
#define SG_GGML_TYPE_Q2_0   42
#define SG_GGML_TYPE_PQ2_0  142
#define SG_GGML_TYPE_PTQ1_0 143

// Dequantizes n elements from one packed row into dst as floats.
// src holds the packed blocks back to back; n must be a multiple of the
// type's block size. Returns false for unsupported types or a bad n.
bool sg_dequant_row(uint32_t type, const void *src, float *dst, uint64_t n);

#endif
