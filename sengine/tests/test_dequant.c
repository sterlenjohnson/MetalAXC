// Oracle test for sg_dequant_row.
//
// For every supported type: build a row of blocks from a deterministic PRNG
// (plus all-zero and all-0xFF edge blocks), dequantize it with the engine and
// with ggml's own reference routine from the prebuilt libraries, and require
// bit-exact float equality (memcmp).

#include "dequant.h"

#include "ggml-quants.h"
#include "ggml.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// ggml oracle wrappers (typed prototypes -> generic signature)
// ---------------------------------------------------------------------------

typedef void (*dequant_fn)(const void *src, float *dst, int64_t n);

static void oracle_f32(const void *src, float *dst, int64_t n) {
    memcpy(dst, src, (size_t) n * sizeof(float));
}

static void oracle_f16(const void *src, float *dst, int64_t n) {
    ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, n);
}

static void oracle_bf16(const void *src, float *dst, int64_t n) {
    ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, n);
}

static void oracle_q8_0(const void *src, float *dst, int64_t n) {
    dequantize_row_q8_0((const block_q8_0 *) src, dst, n);
}

static void oracle_q4_K(const void *src, float *dst, int64_t n) {
    dequantize_row_q4_K((const block_q4_K *) src, dst, n);
}

static void oracle_q5_K(const void *src, float *dst, int64_t n) {
    dequantize_row_q5_K((const block_q5_K *) src, dst, n);
}

static void oracle_q6_K(const void *src, float *dst, int64_t n) {
    dequantize_row_q6_K((const block_q6_K *) src, dst, n);
}

static void oracle_iq2_xs(const void *src, float *dst, int64_t n) {
    dequantize_row_iq2_xs((const block_iq2_xs *) src, dst, n);
}

static void oracle_iq2_s(const void *src, float *dst, int64_t n) {
    dequantize_row_iq2_s((const block_iq2_s *) src, dst, n);
}

static void oracle_iq2_xxs(const void *src, float *dst, int64_t n) {
    dequantize_row_iq2_xxs((const block_iq2_xxs *) src, dst, n);
}

static void oracle_iq3_s(const void *src, float *dst, int64_t n) {
    dequantize_row_iq3_s((const block_iq3_s *) src, dst, n);
}

static void oracle_iq1_m(const void *src, float *dst, int64_t n) {
    dequantize_row_iq1_m((const block_iq1_m *) src, dst, n);
}

static void oracle_iq4_xs(const void *src, float *dst, int64_t n) {
    dequantize_row_iq4_xs((const block_iq4_xs *) src, dst, n);
}

static void oracle_iq3_xxs(const void *src, float *dst, int64_t n) {
    dequantize_row_iq3_xxs((const block_iq3_xxs *) src, dst, n);
}

static void oracle_iq4_nl(const void *src, float *dst, int64_t n) {
    dequantize_row_iq4_nl((const block_iq4_nl *) src, dst, n);
}

// ---------------------------------------------------------------------------
// Test driver
// ---------------------------------------------------------------------------

#define RANDOM_BLOCKS 6
#define EDGE_BLOCKS   2
#define ROUNDS        4

typedef struct {
    uint32_t    type;
    const char *name;
    uint64_t    block;        // elements per block
    size_t      block_bytes;  // packed bytes per block
    uint64_t    nblocks;
    dequant_fn  oracle;
} type_case;

static const type_case cases[] = {
    { SG_GGML_TYPE_F32,     "F32",    1, sizeof(float),          1024, oracle_f32     },
    { SG_GGML_TYPE_F16,     "F16",    1, sizeof(uint16_t),       1024, oracle_f16     },
    { SG_GGML_TYPE_BF16,    "BF16",   1, sizeof(uint16_t),       1024, oracle_bf16    },
    { SG_GGML_TYPE_Q8_0,    "Q8_0",   32, sizeof(block_q8_0),     8,    oracle_q8_0    },
    { SG_GGML_TYPE_Q4_K,    "Q4_K",   256, sizeof(block_q4_K),    8,    oracle_q4_K    },
    { SG_GGML_TYPE_Q5_K,    "Q5_K",   256, sizeof(block_q5_K),    8,    oracle_q5_K    },
    { SG_GGML_TYPE_Q6_K,    "Q6_K",   256, sizeof(block_q6_K),    8,    oracle_q6_K    },
    { SG_GGML_TYPE_IQ2_XS,  "IQ2_XS", 256, sizeof(block_iq2_xs),  8,    oracle_iq2_xs  },
    { SG_GGML_TYPE_IQ2_S,   "IQ2_S",  256, sizeof(block_iq2_s),   8,    oracle_iq2_s   },
    { SG_GGML_TYPE_IQ2_XXS, "IQ2_XXS", 256, sizeof(block_iq2_xxs), 8, oracle_iq2_xxs },
    { SG_GGML_TYPE_IQ3_S, "IQ3_S", 256, sizeof(block_iq3_s), 8, oracle_iq3_s },
    { SG_GGML_TYPE_IQ1_M, "IQ1_M", 256, sizeof(block_iq1_m), 8, oracle_iq1_m },
    { SG_GGML_TYPE_IQ4_XS, "IQ4_XS", 256, sizeof(block_iq4_xs), 8, oracle_iq4_xs },
    { SG_GGML_TYPE_IQ3_XXS, "IQ3_XXS", 256, sizeof(block_iq3_xxs), 8,   oracle_iq3_xxs },
    { SG_GGML_TYPE_IQ4_NL,  "IQ4_NL", 32, sizeof(block_iq4_nl),   8,    oracle_iq4_nl  },
};

static uint64_t rng_state = UINT64_C(0x5eed5eed5eed5eed);

static uint64_t rng_next(void) {
    uint64_t z = (rng_state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void fill_random(uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (i % 8 == 0) {
            const uint64_t r = rng_next();
            for (size_t j = 0; j < 8 && i + j < n; j++) {
                p[i + j] = (uint8_t) (r >> (8 * j));
            }
        }
    }
}

static int run_case(const type_case *tc) {
    const uint64_t n = tc->nblocks * tc->block;
    const size_t   src_bytes = (size_t) tc->nblocks * tc->block_bytes;

    uint8_t *src = malloc(src_bytes);
    float   *got = malloc((size_t) n * sizeof(float));
    float   *ref = malloc((size_t) n * sizeof(float));
    if (src == NULL || got == NULL || ref == NULL) {
        fprintf(stderr, "%s: out of memory\n", tc->name);
        free(src); free(got); free(ref);
        return 1;
    }

    for (int round = 0; round < ROUNDS; round++) {
        for (uint64_t b = 0; b < tc->nblocks; b++) {
            uint8_t *p = src + (size_t) b * tc->block_bytes;
            if (b < RANDOM_BLOCKS) {
                fill_random(p, tc->block_bytes);
            } else if (b == RANDOM_BLOCKS) {
                memset(p, 0x00, tc->block_bytes);
            } else {
                memset(p, 0xFF, tc->block_bytes);
            }
        }

        const int ok = sg_dequant_row(tc->type, src, got, n);
        if (!ok) {
            fprintf(stderr, "%s: sg_dequant_row returned false\n", tc->name);
            free(src); free(got); free(ref);
            return 1;
        }
        tc->oracle(src, ref, (int64_t) n);

        if (memcmp(got, ref, (size_t) n * sizeof(float)) != 0) {
            bool bad = false;
            for (uint64_t i = 0; i < n; i++) {
                if (memcmp(&got[i], &ref[i], sizeof(float)) != 0 && !(isnan(got[i]) && isnan(ref[i]))) {   // a NaN's sign is the compiler's choice
                    bad = true;
                    uint32_t gb, rb;
                    memcpy(&gb, &got[i], sizeof(gb));
                    memcpy(&rb, &ref[i], sizeof(rb));
                    fprintf(stderr,
                            "%s: round %d, mismatch at element %" PRIu64 " (block %" PRIu64 "): "
                            "got 0x%08" PRIx32 " (%.9g), ref 0x%08" PRIx32 " (%.9g)\n",
                            tc->name, round, i, i / tc->block, gb, (double) got[i], rb, (double) ref[i]);
                    break;
                }
            }
            if (bad) { free(src); free(got); free(ref); return 1; }
        }
    }

    printf("%s: %" PRIu64 " blocks OK\n", tc->name, (uint64_t) ROUNDS * tc->nblocks);

    free(src);
    free(got);
    free(ref);
    return 0;
}

static int check_error_paths(void) {
    float   dst[8];
    uint8_t src[256];

    memset(src, 0, sizeof(src));
    if (sg_dequant_row(999, src, dst, 8)) {
        fprintf(stderr, "unsupported type was accepted\n");
        return 1;
    }
    if (sg_dequant_row(SG_GGML_TYPE_Q4_K, src, dst, 255)) {
        fprintf(stderr, "bad n (not a multiple of the block size) was accepted\n");
        return 1;
    }
    printf("error paths OK\n");
    return 0;
}

int main(void) {
    int failures = 0;

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        failures += run_case(&cases[i]);
    }
    failures += check_error_paths();

    if (failures) {
        printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    printf("all %zu types OK\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
