// qwen4exp hyperparameters and tensor access. See model.h.

#include "model.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

// ---- metadata helpers ----------------------------------------------------

static const sg_gguf_value *find_v(const sg_gguf *g, const char *key) {
    return sg_gguf_find(g, key);
}

static bool scalar_u64(const sg_gguf_value *v, uint64_t *out) {
    if (v == NULL || out == NULL) return false;
    switch (v->type) {
    case SG_GGUF_TYPE_UINT8:   *out = v->v.u8;  return true;
    case SG_GGUF_TYPE_INT8:    if (v->v.i8 < 0) return false; *out = (uint64_t)v->v.i8;  return true;
    case SG_GGUF_TYPE_UINT16:  *out = v->v.u16; return true;
    case SG_GGUF_TYPE_INT16:   if (v->v.i16 < 0) return false; *out = (uint64_t)v->v.i16; return true;
    case SG_GGUF_TYPE_UINT32:  *out = v->v.u32; return true;
    case SG_GGUF_TYPE_INT32:   if (v->v.i32 < 0) return false; *out = (uint64_t)(int64_t)v->v.i32; return true;
    case SG_GGUF_TYPE_UINT64:  *out = v->v.u64; return true;
    case SG_GGUF_TYPE_INT64:   if (v->v.i64 < 0) return false; *out = (uint64_t)v->v.i64; return true;
    default: return false;
    }
}

static bool scalar_f64(const sg_gguf_value *v, double *out) {
    if (v == NULL) return false;
    switch (v->type) {
    case SG_GGUF_TYPE_FLOAT32: *out = v->v.f32; return true;
    case SG_GGUF_TYPE_FLOAT64: *out = v->v.f64; return true;
    case SG_GGUF_TYPE_UINT32:  *out = v->v.u32; return true;
    case SG_GGUF_TYPE_INT32:   *out = v->v.i32; return true;
    default: return false;
    }
}

static bool need_u32(const sg_gguf *g, const char *key, uint32_t *out, char *err, size_t errlen) {
    uint64_t v = 0;
    if (!scalar_u64(find_v(g, key), &v)) {
        snprintf(err, errlen, "missing or non-integer metadata %s", key);
        return false;
    }
    if (v > UINT32_MAX) {
        snprintf(err, errlen, "metadata %s is greater than UINT32_MAX", key);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

// Missing optional values leave out unchanged; present invalid values are errors.
static bool opt_u32(const sg_gguf *g, const char *key, uint32_t *out, char *err, size_t errlen) {
    const sg_gguf_value *value = find_v(g, key);
    if (value == NULL) return true;
    uint64_t v = 0;
    if (!scalar_u64(value, &v) || v > UINT32_MAX) {
        snprintf(err, errlen, "invalid optional integer metadata %s", key);
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool need_f32(const sg_gguf *g, const char *key, float *out, char *err, size_t errlen) {
    double v = 0;
    if (!scalar_f64(find_v(g, key), &v)) {
        snprintf(err, errlen, "missing or non-numeric metadata %s", key);
        return false;
    }
    const float f = (float)v;
    if (!isfinite(v) || !isfinite(f)) {
        snprintf(err, errlen, "non-finite metadata %s", key);
        return false;
    }
    *out = f;
    return true;
}

// Returns an array of any integer element type, or NULL.
static const sg_gguf_value *arr_int(const sg_gguf *g, const char *key) {
    const sg_gguf_value *v = find_v(g, key);
    if (v == NULL || v->type != SG_GGUF_TYPE_ARRAY) {
        return NULL;
    }
    switch (v->v.arr.type) {
    case SG_GGUF_TYPE_UINT8:  case SG_GGUF_TYPE_INT8:
    case SG_GGUF_TYPE_UINT16: case SG_GGUF_TYPE_INT16:
    case SG_GGUF_TYPE_UINT32: case SG_GGUF_TYPE_INT32:
    case SG_GGUF_TYPE_UINT64: case SG_GGUF_TYPE_INT64:
        return v;
    default:
        return NULL;
    }
}

static bool arr_u64(const sg_gguf_value *arr, uint64_t i, uint64_t *out) {
    if (arr == NULL || out == NULL || i >= arr->v.arr.n) return false;
    return scalar_u64(&arr->v.arr.items[i], out);
}

static bool mul_u32(uint32_t a, uint32_t b, uint32_t *out) {
    return !__builtin_mul_overflow(a, b, out) && *out != 0;
}

static bool add_u32(uint32_t a, uint32_t b, uint32_t *out) {
    return !__builtin_add_overflow(a, b, out) && *out != 0;
}

// ---- init ----------------------------------------------------------------

bool sg_model_init(sg_model *m, sg_gguf *g, char *err, size_t errlen) {
    if (m == NULL || g == NULL) {
        snprintf(err, errlen, "model and GGUF pointers are required");
        return false;
    }
    memset(m, 0, sizeof(*m));
    m->g = g;
    sg_hparams *h = &m->hp;

    if (!need_u32(g, "qwen4exp.block_count", &h->n_layer_all, err, errlen)) return false;
    if (h->n_layer_all == 0 || h->n_layer_all > SG_MAX_LAYERS) {
        snprintf(err, errlen, "block_count %u out of range (max %d)", h->n_layer_all, SG_MAX_LAYERS);
        return false;
    }
    uint32_t nextn = 0;
    if (!opt_u32(g, "qwen4exp.nextn_predict_layers", &nextn, err, errlen)) return false;
    if (nextn >= h->n_layer_all) {
        snprintf(err, errlen, "nextn_predict_layers %u >= block_count", nextn);
        return false;
    }
    h->n_layer = h->n_layer_all - nextn;

    if (!need_u32(g, "qwen4exp.embedding_length", &h->n_embd, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.attention.head_count", &h->n_head, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.attention.head_count_kv", &h->n_head_kv, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.attention.key_length", &h->n_embd_head_k, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.attention.value_length", &h->n_embd_head_v, err, errlen)) return false;
    if (h->n_head == 0 || h->n_head_kv == 0 || h->n_embd_head_k == 0 || h->n_embd_head_v == 0) {
        snprintf(err, errlen, "attention head counts and dimensions must be nonzero");
        return false;
    }
    if (!need_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", &h->eps, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.rope.dimension_count", &h->n_rot, err, errlen)) return false;
    if (!need_f32(g, "qwen4exp.rope.freq_base", &h->rope_freq_base, err, errlen)) return false;

    const sg_gguf_value *sections = arr_int(g, "qwen4exp.rope.dimension_sections");
    if (sections == NULL || sections->v.arr.n < 4) {
        snprintf(err, errlen, "missing qwen4exp.rope.dimension_sections");
        return false;
    }
    for (int i = 0; i < 4; i++) {
        uint64_t v = 0;
        if (!arr_u64(sections, (uint64_t)i, &v) || v > UINT32_MAX) {
            snprintf(err, errlen, "invalid qwen4exp.rope.dimension_sections entry %d", i);
            return false;
        }
        h->rope_sections[i] = (uint32_t)v;
    }

    if (!need_u32(g, "qwen4exp.expert_count", &h->n_expert, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.expert_used_count", &h->n_expert_used, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.expert_feed_forward_length", &h->n_ff_exp, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.expert_shared_feed_forward_length", &h->n_ff_shexp, err, errlen)) return false;
    if (h->n_ff_exp == 0 || h->n_ff_shexp == 0) {
        snprintf(err, errlen, "expert feed-forward dimensions must be nonzero");
        return false;
    }

    if (!need_u32(g, "qwen4exp.hyper_connection.count", &h->n_hc, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.hyper_connection.low_rank", &h->n_hc_lr, err, errlen)) return false;
    if (h->n_hc_lr == 0 || !mul_u32(h->n_hc, h->n_embd, &h->n_embd_out)) {
        snprintf(err, errlen, "hyper-connection output dimension overflow or zero");
        return false;
    }

    if (!need_u32(g, "qwen4exp.ssm.conv_kernel", &h->ssm_d_conv, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.ssm.inner_size", &h->ssm_d_inner, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.ssm.state_size", &h->ssm_d_state, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.ssm.time_step_rank", &h->ssm_dt_rank, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.ssm.group_count", &h->ssm_n_group, err, errlen)) return false;
    uint32_t double_key = 0;
    if (!mul_u32(h->ssm_d_state, h->ssm_n_group, &h->ssm_d_key) ||
        !mul_u32(h->ssm_d_state, h->ssm_dt_rank, &h->ssm_d_value) ||
        !mul_u32(2, h->ssm_d_key, &double_key) ||
        !add_u32(double_key, h->ssm_d_value, &h->ssm_conv_dim)) {
        snprintf(err, errlen, "SSM derived dimension overflow or zero");
        return false;
    }

    if (!need_u32(g, "qwen4exp.attention.indexer.head_count", &h->indexer_n_head, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.attention.indexer.key_length", &h->indexer_head_size, err, errlen)) return false;
    if (!need_u32(g, "qwen4exp.attention.indexer.top_k", &h->indexer_top_k, err, errlen)) return false;

    const sg_gguf_value *recr = find_v(g, "qwen4exp.attention.recurrent_layers");
    if (recr != NULL) {
        if (recr->type != SG_GGUF_TYPE_ARRAY || recr->v.arr.type != SG_GGUF_TYPE_BOOL ||
            recr->v.arr.n < h->n_layer_all) {
            snprintf(err, errlen, "qwen4exp.attention.recurrent_layers malformed");
            return false;
        }
        for (uint32_t i = 0; i < h->n_layer_all; i++) {
            h->is_recr[i] = recr->v.arr.items[i].v.b;
        }
    } else {
        uint32_t interval = 4;
        if (!opt_u32(g, "qwen4exp.full_attention_interval", &interval, err, errlen)) return false;
        if (interval == 0) interval = 4;
        for (uint32_t i = 0; i < h->n_layer_all; i++) {
            h->is_recr[i] = i < h->n_layer && (i + 1) % interval != 0;
        }
    }

    const sg_gguf_value *ratios = arr_int(g, "qwen4exp.attention.compress_ratios");
    if (ratios == NULL && find_v(g, "qwen4exp.attention.compress_ratios") != NULL) {
        snprintf(err, errlen, "qwen4exp.attention.compress_ratios malformed");
        return false;
    }
    if (ratios != NULL) {
        if (ratios->v.arr.n < h->n_layer_all) {
            snprintf(err, errlen, "qwen4exp.attention.compress_ratios is shorter than block_count");
            return false;
        }
        for (uint32_t i = 0; i < h->n_layer_all; i++) {
            uint64_t v = 0;
            if (!arr_u64(ratios, i, &v) || v > UINT32_MAX) {
                snprintf(err, errlen, "invalid compression ratio at layer %u", i);
                return false;
            }
            h->compress_ratio[i] = (uint32_t)v;
        }
    }

    // PLE
    const sg_gguf_value *ple_layers = arr_int(g, "qwen4exp.ple.layers");
    if (ple_layers == NULL && find_v(g, "qwen4exp.ple.layers") != NULL) {
        snprintf(err, errlen, "qwen4exp.ple.layers is not an integer array");
        return false;
    }
    if (ple_layers != NULL && ple_layers->v.arr.n > 0) {
        uint64_t layer = 0;
        if (!arr_u64(ple_layers, 0, &layer) || layer >= h->n_layer_all || layer > UINT32_MAX) {
            snprintf(err, errlen, "PLE layer is outside the model");
            return false;
        }
        h->has_ple   = true;
        h->ple_layer = (uint32_t)layer;
        if (!need_u32(g, "qwen4exp.ple.ngram_size", &h->ple_ngram, err, errlen)) return false;
        if (!need_u32(g, "qwen4exp.ple.heads_per_ngram", &h->ple_heads_per_ngram, err, errlen)) return false;
        if (!need_u32(g, "qwen4exp.ple.conv_kernel", &h->ple_conv_kernel, err, errlen)) return false;
        if (!need_u32(g, "qwen4exp.embedding_length_per_layer_input", &h->ple_head_dim, err, errlen)) return false;
        if (!need_u32(g, "qwen4exp.ple.eos_token_id", &h->ple_eos_token, err, errlen)) return false;
        if (!opt_u32(g, "qwen4exp.ple.image_token_id", &h->ple_image_token, err, errlen)) return false;
        if (h->ple_ngram < 2 || h->ple_ngram > 8 || h->ple_heads_per_ngram == 0) {
            snprintf(err, errlen, "PLE n-gram size or head multiplier out of range");
            return false;
        }
        if (!mul_u32(h->ple_ngram - 1, h->ple_heads_per_ngram, &h->ple_n_heads) ||
            h->ple_n_heads > SG_MAX_PLE_HEADS) {
            snprintf(err, errlen, "PLE head count overflow or out of range");
            return false;
        }
        if (h->ple_conv_kernel == 0 || h->ple_head_dim == 0) {
            snprintf(err, errlen, "PLE convolution kernel and head dimension must be nonzero");
            return false;
        }
        const sg_gguf_value *off = arr_int(g, "qwen4exp.ple.head_offsets");
        const sg_gguf_value *vsz = arr_int(g, "qwen4exp.ple.head_vocab_sizes");
        const sg_gguf_value *mul = arr_int(g, "qwen4exp.ple.layer_multipliers");
        if (off == NULL || vsz == NULL || mul == NULL ||
            off->v.arr.n < h->ple_n_heads || vsz->v.arr.n < h->ple_n_heads ||
            mul->v.arr.n < h->ple_ngram) {
            snprintf(err, errlen, "PLE metadata incomplete or not an integer array");
            return false;
        }
        for (uint32_t i = 0; i < h->ple_n_heads; i++) {
            uint64_t offset = 0, vocab = 0;
            if (!arr_u64(off, i, &offset) || !arr_u64(vsz, i, &vocab) || vocab == 0 ||
                offset > UINT64_MAX - (vocab - 1)) {
                snprintf(err, errlen, "invalid PLE head %u vocabulary or offset", i);
                return false;
            }
            h->ple_head_offsets[i] = offset;
            h->ple_head_vocab[i]   = vocab;
        }
        for (uint32_t i = 0; i < h->ple_ngram; i++) {
            uint64_t v = 0;
            if (!arr_u64(mul, i, &v)) {
                snprintf(err, errlen, "invalid PLE layer multiplier %u", i);
                return false;
            }
            h->ple_layer_multipliers[i] = v;
        }
    } else if (sg_gguf_find_tensor(g, "per_layer_token_embd.weight") != NULL) {
        // never silently run without a component the weights expect
        snprintf(err, errlen, "per_layer_token_embd.weight present but PLE metadata missing");
        return false;
    }

    // vocab from the embedding tensor
    const sg_gguf_tensor_info *te = sg_gguf_find_tensor(g, "token_embd.weight");
    if (te == NULL || te->n_dims < 2 || te->n_dims > SG_GGUF_MAX_DIMS ||
        te->dims[0] == 0 || te->dims[0] > UINT32_MAX || te->dims[1] == 0 || te->dims[1] > UINT32_MAX) {
        snprintf(err, errlen, "token_embd.weight missing or has an invalid vocabulary dimension");
        return false;
    }
    h->n_vocab = (uint32_t)te->dims[1];

    return true;
}

bool sg_model_routing_shape_ok(const sg_hparams *h) {
    return h != NULL && h->n_expert == SG_EXPERT_STRIDE && h->n_expert_used > 0 &&
           h->n_expert_used <= 8 && h->n_expert_used <= h->n_expert;
}

// ---- tensor access -------------------------------------------------------

const sg_gguf_tensor_info *sg_model_find(const sg_model *m, const char *name) {
    return sg_gguf_find_tensor(m->g, name);
}

const sg_gguf_tensor_info *sg_model_findf(const sg_model *m, const char *fmt, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    return sg_gguf_find_tensor(m->g, name);
}

bool sg_model_matrix_at(const sg_model *m, const sg_gguf_tensor_info *t,
                        uint32_t row0, uint32_t n_rows, sg_matrix *out) {
    if (m == NULL || out == NULL || t == NULL || t->n_dims < 2 || t->n_dims > SG_GGUF_MAX_DIMS ||
        t->dims[0] == 0 || t->dims[0] > UINT32_MAX || n_rows == 0) {
        return false;
    }
    uint32_t block = 0, bytes = 0;
    if (!sg_ggml_type_traits(t->type, &block, &bytes) || block == 0 || t->dims[0] % block != 0) {
        return false;
    }
    // rows = everything after ne0: 2-D [ne0, ne1] or expert stacks [ne0, ne1, n_expert]
    uint64_t total_rows = 1;
    for (uint32_t d = 1; d < t->n_dims; d++) {
        if (t->dims[d] == 0 || __builtin_mul_overflow(total_rows, t->dims[d], &total_rows)) {
            return false;
        }
    }
    if ((uint64_t)row0 > total_rows || (uint64_t)n_rows > total_rows - row0) {
        return false;
    }
    const uint64_t nbytes = sg_gguf_tensor_nbytes(t);
    if (nbytes == 0 || nbytes == UINT64_MAX || nbytes % total_rows != 0) {
        return false;
    }
    const uint64_t row_bytes = nbytes / total_rows;
    if (row_bytes == 0) return false;
    const uint8_t *data = sg_gguf_tensor_data(m->g, t);
    if (data == NULL) {
        return false;
    }
    out->data      = data + (size_t)row0 * row_bytes;
    out->type      = t->type;
    out->n_in      = (uint32_t)t->dims[0];
    out->n_out     = n_rows;
    out->row_bytes = row_bytes;
    return true;
}

bool sg_model_matrix(const sg_model *m, const char *name, sg_matrix *out) {
    if (m == NULL) return false;
    const sg_gguf_tensor_info *t = sg_model_find(m, name);
    return t != NULL && t->n_dims >= 2 && t->dims[1] <= UINT32_MAX &&
           sg_model_matrix_at(m, t, 0, (uint32_t)t->dims[1], out);
}

bool sg_model_vector(const sg_model *m, const sg_gguf_tensor_info *t, float *dst) {
    if (m == NULL || t == NULL || dst == NULL) return false;
    const uint64_t n = sg_gguf_tensor_nelements(t);
    if (n == 0 || n == UINT64_MAX) return false;
    const void *data = sg_gguf_tensor_data(m->g, t);
    return data != NULL && sg_dequant_row(t->type, data, dst, n);
}

// ---- architecture check --------------------------------------------------

static const char *const COMMON_SUFFIX[] = {
    "hc_attn_norm.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_up.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_up.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
};

static const char *const ATTN_SUFFIX[] = {
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
};

static const char *const SSM_SUFFIX[] = {
    "attn_qkv_gate.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_beta_alpha.weight",
    "ssm_norm.weight",
    "ssm_out.weight",
};

static const char *const PLE_SUFFIX[] = {
    "ple_key.weight",
    "ple_value.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_norm_conv.weight",
    "ple_conv1d.weight",
};

static const char *const MTP_SUFFIX[] = {
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_up.weight",
};

static bool check_list(const sg_model *m, uint32_t il, const char *const *list, size_t n,
                       uint32_t *missing) {
    bool ok = true;
    for (size_t i = 0; i < n; i++) {
        if (sg_model_findf(m, "blk.%u.%s", il, list[i]) == NULL) {
            fprintf(stderr, "  missing blk.%u.%s\n", il, list[i]);
            (*missing)++;
            ok = false;
        }
    }
    return ok;
}

bool sg_model_check(const sg_model *m, char *err, size_t errlen) {
    const sg_hparams *h = &m->hp;
    uint32_t missing = 0;

    static const char *const GLOBAL[] = {
        "token_embd.weight", "output.weight",
        "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
    };
    for (size_t i = 0; i < sizeof(GLOBAL) / sizeof(GLOBAL[0]); i++) {
        if (sg_model_find(m, GLOBAL[i]) == NULL) {
            fprintf(stderr, "  missing %s\n", GLOBAL[i]);
            missing++;
        }
    }
    if (h->has_ple && sg_model_find(m, "per_layer_token_embd.weight") == NULL) {
        fprintf(stderr, "  missing per_layer_token_embd.weight\n");
        missing++;
    }

    for (uint32_t il = 0; il < h->n_layer_all; il++) {
        check_list(m, il, COMMON_SUFFIX, sizeof(COMMON_SUFFIX) / sizeof(COMMON_SUFFIX[0]), &missing);
        if (h->is_recr[il]) {
            check_list(m, il, SSM_SUFFIX, sizeof(SSM_SUFFIX) / sizeof(SSM_SUFFIX[0]), &missing);
        } else {
            check_list(m, il, ATTN_SUFFIX, sizeof(ATTN_SUFFIX) / sizeof(ATTN_SUFFIX[0]), &missing);
        }
        if (h->has_ple && il == h->ple_layer) {
            check_list(m, il, PLE_SUFFIX, sizeof(PLE_SUFFIX) / sizeof(PLE_SUFFIX[0]), &missing);
        }
        if (il >= h->n_layer) {
            check_list(m, il, MTP_SUFFIX, sizeof(MTP_SUFFIX) / sizeof(MTP_SUFFIX[0]), &missing);
        }
    }

    if (missing != 0) {
        snprintf(err, errlen, "%u expected tensors missing", missing);
        return false;
    }
    return true;
}
