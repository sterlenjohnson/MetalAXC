#ifndef SENGINE_FORWARD_H
#define SENGINE_FORWARD_H

// CPU reference forward pass, built up layer by layer.

#include "model.h"

#include <stdbool.h>
#include <stddef.h>

typedef struct sg_forward sg_forward;

sg_forward *sg_forward_init(sg_model *m, char *err, size_t errlen);
void         sg_forward_free(sg_forward *f);

// Hyper-connection mixer: x is [n_embd, hc]. Writes mixed [n_embd] and,
// when inject is non-NULL, inject [hc].
bool sg_hc_mix(sg_forward *f, uint32_t il, const char *kind,
               const float *x, float *mixed, float *inject);

// Hyper-connection combine: res_hc[j + s*n_embd] += block_out[j] * w[s],
// w[s] = 2 * sigmoid(inject[s] / hc).
void sg_hc_combine(const sg_forward *f, float *res_hc, const float *block_out,
                   const float *inject);

// GDN-style linear attention token mixer on the current f->mixed vector:
// conv1d + gated delta rule + gated norm + output projection. Requires the
// SSM state of layer il to be initialized (done lazily).
bool sg_ssm_layer(sg_forward *f, uint32_t il);

// MoE FFN on the current f->mixed vector: router top-k, 8 expert MLPs,
// shared expert with its sigmoid gate. Writes the result back to f->mixed.
bool sg_ffn_layer(sg_forward *f, uint32_t il);

// Full-attention token mixer (GQA + QSA indexer + iMRoPE) at position pos.
bool sg_attn_layer(sg_forward *f, uint32_t il, uint32_t pos);

// PLE n-gram hash injection at layer il, added to the residual streams.
bool sg_ple_layer(sg_forward *f, uint32_t il, uint32_t token);

// Runs the whole model for one token at position pos; logits land in
// sg_forward_logits().
bool sg_forward_token(sg_forward *f, uint32_t token, uint32_t pos);
const float *sg_forward_logits(const sg_forward *f);
uint32_t sg_sample_greedy(const sg_forward *f);

// Clears all sequence state (KV caches, SSM states, conv history, PLE token
// history) while keeping loaded weights. For perplexity chunks and new chats.
void sg_forward_reset(sg_forward *f);

// Debug: run layer il's full pipeline on token's embedding at position pos
// and print statistics. Exercises dequant + matvec on real weights.
bool sg_probe_hc(sg_forward *f, uint32_t il, uint32_t token, uint32_t pos);

// Debug: same pipeline, stateful, no prints; optionally copies the residual
// after the token mixer and after the FFN block. Call positions in order.
bool sg_probe_layer_io(sg_forward *f, uint32_t il, uint32_t token, uint32_t pos,
                       float *res_attn, float *res_ffn);

#endif
