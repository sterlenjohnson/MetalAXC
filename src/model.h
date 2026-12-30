#ifndef SENGINE_MODEL_H
#define SENGINE_MODEL_H

// qwen4exp hyperparameters and tensor access, read from GGUF metadata.

#include "gguf.h"
#include "cpu.h"

#include <stdbool.h>
#include <stdint.h>

#define SG_MAX_LAYERS    64
#define SG_MAX_PLE_HEADS 64
#define SG_EXPERT_STRIDE 256u

static inline size_t sg_expert_index(uint32_t layer, uint32_t expert) {
    return (size_t)layer * SG_EXPERT_STRIDE + expert;
}

typedef struct {
    uint32_t n_layer;       // trunk layers (block_count - nextn_predict_layers)
    uint32_t n_layer_all;   // including the MTP block
    uint32_t n_embd;
    uint32_t n_vocab;

    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
    uint32_t n_rot;
    uint32_t rope_sections[4];
    float    rope_freq_base;
    float    eps;

    uint32_t n_expert;      // Metal store/kernels require exactly 256 (see sg_model_routing_shape_ok)
    uint32_t n_expert_used;
    uint32_t n_ff_exp;
    uint32_t n_ff_shexp;

    uint32_t n_hc;          // hyper-connection streams
    uint32_t n_hc_lr;       // low-rank width of the HC mixers
    uint32_t n_embd_out;    // n_hc * n_embd

    // linear attention (GDN-style SSM)
    uint32_t ssm_d_conv;
    uint32_t ssm_d_inner;
    uint32_t ssm_d_state;
    uint32_t ssm_dt_rank;
    uint32_t ssm_n_group;
    uint32_t ssm_d_key;     // d_state * n_group
    uint32_t ssm_d_value;   // d_state * dt_rank
    uint32_t ssm_conv_dim;  // 2*d_key + d_value

    // QSA indexer
    uint32_t indexer_n_head;
    uint32_t indexer_head_size;
    uint32_t indexer_top_k;

    bool     is_recr[SG_MAX_LAYERS];
    uint32_t compress_ratio[SG_MAX_LAYERS];

    // PLE n-gram embeddings
    bool     has_ple;
    uint32_t ple_layer;
    uint32_t ple_ngram;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_n_heads;
    uint32_t ple_head_dim;
    uint32_t ple_conv_kernel;
    uint32_t ple_eos_token;
    uint32_t ple_image_token;
    uint64_t ple_head_offsets[SG_MAX_PLE_HEADS];
    uint64_t ple_head_vocab[SG_MAX_PLE_HEADS];
    uint64_t ple_layer_multipliers[8];
} sg_hparams;

typedef struct {
    sg_gguf   *g;
    sg_hparams hp;
} sg_model;

bool sg_model_init(sg_model *m, sg_gguf *g, char *err, size_t errlen);
bool sg_model_routing_shape_ok(const sg_hparams *h);

const sg_gguf_tensor_info *sg_model_find(const sg_model *m, const char *name);
const sg_gguf_tensor_info *sg_model_findf(const sg_model *m, const char *fmt, ...);

// One logical [n_in, n_rows] matrix view starting at output row row0 of t.
// Lets a fused storage like hc_*_down_inject [hc_dim, hc_lr + hc] be sliced.
bool sg_model_matrix_at(const sg_model *m, const sg_gguf_tensor_info *t,
                        uint32_t row0, uint32_t n_rows, sg_matrix *out);
bool sg_model_matrix(const sg_model *m, const char *name, sg_matrix *out);
// Dequantizes a 1-D tensor (a norm weight) into dst.
bool sg_model_vector(const sg_model *m, const sg_gguf_tensor_info *t, float *dst);

// Verifies that every tensor the qwen4exp graph needs is present.
bool sg_model_check(const sg_model *m, char *err, size_t errlen);

#endif
