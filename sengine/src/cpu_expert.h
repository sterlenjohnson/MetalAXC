#ifndef SENGINE_CPU_EXPERT_H
#define SENGINE_CPU_EXPERT_H

// Routed experts computed on the CPU, for experts that are not in VRAM:
// gate and up matvecs, silu(gate) * up, then down, for several experts at
// once, rows spread over all cores. AVX2 + FMA fused dequant-dot for IQ2_XS,
// IQ2_S and IQ3_XXS; other types fall back to the scalar dequantizer.

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t type[3];        // gate, up, down
    uint32_t n_embd, n_ff;   // gate/up: n_embd -> n_ff, down: n_ff -> n_embd
    uint64_t row_bytes[3];
} sg_expert_geom;

// out[i * n_embd ..] = down_i(silu(gate_i(x)) * up_i(x)) for expert i, whose
// three weight matrices start at w[i][0..2]. scratch holds n * 2 * n_ff
// floats. Not weighted by routing; the caller combines.
bool sg_cpu_experts(uint32_t n, const uint8_t *const (*w)[3], const sg_expert_geom *g,
                    const float *x, float *out, float *scratch);

// One row's dot product, for tests: false on an unsupported type.
bool sg_cpu_row_dot(uint32_t type, const uint8_t *row, const float *x, uint32_t n_in, float *out);

#include "model.h"
// metalaxc cpu-expert-bench: oracle check and timing on real expert weights.
int sg_cpu_expert_bench(const sg_model *m);

#endif
