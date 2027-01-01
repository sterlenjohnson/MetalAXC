// DFlash and DFlash 2 drafters, see dflash.h. Kernels: dflash.metal on top of genx.metal.
#import <Foundation/Foundation.h>
#include "dflash.h"
#include "cpu.h"
#include "dequant.h"
#include "dotmake.h"
#include "dflash_source.h"
#include "gguf.h"
#include "gx_format.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t n_in, n_out, T, xs, ys, row_bytes, off_b, off_s, off_d, flags; } df_mat;   // gx_mat
typedef struct { uint32_t n, T, xs, ys, nh, nkv, W, pos0, nctx, side, add, half_out, hd; float eps, freq; } df_args;
typedef struct { uint32_t n, R, n_vocab, lim, slot, blk_row, frnn_row, flags; float cap; } df_mk_args;
typedef struct { uint32_t id; float prob; } df_mk_out;
typedef struct { uint32_t type; NSUInteger off; df_mat m; } df_w;
typedef struct {
    NSUInteger attn_norm, ffn_norm, q_norm, k_norm, attn_conv, ffn_conv;
    bool has_q_norm, has_k_norm, has_ctx_mix;
    NSUInteger ctx_mix, ctx_norm, k_ctx_norm;
    df_w q, k, v, o, gate, up, down, ap, fp, k_ctx, v_ctx;
} df_layer;
typedef struct { float v; uint32_t id; } df_cand;
#define DF_LAYERS 16
#define DF_SEGS 32u   // most segments the keys of a head are cut into
#define DF_FRNN_ROWS 64u
enum { K_RMS, K_PACK, K_CONV, K_QK, K_ATTN4, K_ATTN8, K_MERGE4, K_MERGE8, K_TOP, K_COPY, K_TAP, K_BEST,
       K_CTX_MIX, K_MK_PREP, K_MK_ACT, K_MK_BEST, K_MK_PICK, K_N };
static const char *K_NAME[K_N] = { "df_rms", "df_pack", "df_conv", "df_qk", "df_attn4", "df_attn8", "df_merge4", "df_merge8",
                                   "df_top", "df_copy", "df_tap", "df_best",
                                   "df_ctx_mix", "df_markov_prep", "df_markov_rnn_act", "df_markov_best", "df_markov_pick" };

struct df_model {
    sg_gguf *g;
    uint32_t n, n_ff, n_layer, nh, nkv, hd, W, W_full, block, mask, n_tap, tap[DF_MAX_TAPS], rank, top_k, n_vocab;
    uint32_t first, first_full, next, last_pos, tap_rows, qd, lim;   // qd: width of all query heads
    bool v1, dspark, ctx_mix, is_rnn, has_f_rnn, has_mask_embd, has_tok_norm, has_w2_b, has_conf, has_conf_b;
    bool sample_from_anchor, block_uniform, residual, in_vram, packed;
    uint32_t causal, swa_mask, no_rope;   // bits: per-layer flags
    uint64_t types;   // bits: weight formats in the file
    df_fast_mv fast; df_fast_pack fast_pack;
    __strong id<MTLComputePipelineState> own[3][64], own_pack;   // df_fast8: 1, 2, 4 rows a group
    float cap;        // logits are squashed into (-cap, cap) before the selector's part (or after Markov bias for f_rnn); 0: not
    float eps, freq, rope[68];   // rope: what each rotary frequency is multiplied by, then the size of the result
    NSUInteger rope_off;
    NSUInteger ring_off[DF_LAYERS];
    df_layer L[DF_LAYERS];
    df_w fc, gate, mw2, m_joint;
    NSUInteger enc_norm, out_norm, tok_norm, mask_embd, mw1, m_ctx_mix, m_ctx_norm, mw2_b, m_joint_b, m_conf_w, m_conf_b;
    const sg_gguf_tensor_info *prev, *succ;
    const uint8_t *prev_data, *succ_data;
    uint64_t prev_rb, succ_rb;
    uint64_t vram;
    __strong id<MTLLibrary> lib;
    __strong id<MTLDevice> dev;
    __strong id<MTLComputePipelineState> ps[K_N], mv[64], mv1[64], mv3[64], mm[64];
    __strong id<MTLBuffer> wt, kr, vr, tapb, embd, h, a, p, x, y, z, q, dyn, hid, logits, cand, gsel, ctx, part, z8;
    __strong id<MTLBuffer> frnn, m_bias, m_state, m_vec, m_part, m_prev, m_out;
};

static bool df_fail(const char *what, const char *why) { fprintf(stderr, "dflash: %s: %s\n", what, why ? why : "failed"); return false; }
static MTLSize sz(NSUInteger a, NSUInteger b, NSUInteger c) { return MTLSizeMake(a, b, c); }

static id<MTLComputePipelineState> df_ps(df_model *d, const char *name, uint32_t type) {
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    const uint32_t R = 4;
    [cv setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
    [cv setConstantValue:&R type:MTLDataTypeUInt atIndex:1];
    NSError *e = nil;
    id<MTLFunction> f = [d->lib newFunctionWithName:@(name) constantValues:cv error:&e];
    id<MTLComputePipelineState> ps = f == nil ? nil : [d->dev newComputePipelineStateWithFunction:f error:&e];
    if (ps == nil) df_fail(name, e.localizedDescription.UTF8String);
    else if (ps.threadExecutionWidth != 32) { df_fail(name, "needs a SIMD width of 32"); ps = nil; }
    return ps;
}
static bool df_mv_ps(df_model *d, uint32_t type) {
    d->mv[type] = df_ps(d, "df_mv", type);
    d->mv1[type] = df_ps(d, "df_mv1", type);
    d->mv3[type] = df_ps(d, "df_mv3", type);
    return d->mv[type] != nil && d->mv1[type] != nil && d->mv3[type] != nil;
}
static bool df_u32(const sg_gguf *g, const char *key, uint32_t *v) {
    const sg_gguf_value *x = sg_gguf_find(g, key);
    if (x == NULL || (x->type != SG_GGUF_TYPE_UINT32 && x->type != SG_GGUF_TYPE_INT32)) return df_fail(key, "missing");
    *v = x->v.u32;
    return true;
}

// weights: f32 tensors as they are, matrices in the genx row layout
typedef struct { df_model *d; uint8_t *base; uint64_t used, cap; bool ok; } df_load;
static const sg_gguf_tensor_info *df_info(df_load *l, const char *name, uint64_t n0, uint64_t n1) {
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(l->d->g, name);
    if (t == NULL || t->dims[0] != n0 || sg_gguf_tensor_nelements(t) != n0 * n1) { l->ok = df_fail(name, "missing or of another shape"); return NULL; }
    return t;
}
// 0 in *v when the file does not have the key
static void df_opt(const sg_gguf *g, const char *key, uint32_t *v) {
    const sg_gguf_value *x = sg_gguf_find(g, key);
    *v = x != NULL && (x->type == SG_GGUF_TYPE_UINT32 || x->type == SG_GGUF_TYPE_INT32) ? x->v.u32 : 0;
}
static bool df_bool(const sg_gguf *g, const char *key, bool def) {
    const sg_gguf_value *x = sg_gguf_find(g, key);
    return x != NULL && x->type == SG_GGUF_TYPE_BOOL ? x->v.b : def;
}
static NSUInteger df_put(df_load *l, uint64_t bytes, uint8_t **p) {
    const uint64_t at = l->used;
    l->used += (bytes + 255) & ~255ull;
    *p = l->base != NULL && l->used <= l->cap ? l->base + at : NULL;
    return at;
}
static NSUInteger df_vec_n(df_load *l, const char *name, uint64_t n, bool required, bool *present) {
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(l->d->g, name);
    if (present != NULL) *present = false;
    if (t == NULL) {
        if (required) l->ok = df_fail(name, "missing");
        return 0;
    }
    if (t->dims[0] != n || sg_gguf_tensor_nelements(t) != n) {
        l->ok = df_fail(name, "of another shape");
        return 0;
    }
    if (present != NULL) *present = true;
    uint8_t *p;
    const NSUInteger at = df_put(l, n * 4, &p);
    if (p != NULL) {
        const uint8_t *src = sg_gguf_tensor_data(l->d->g, t);
        if (src == NULL) { l->ok = df_fail(name, "no data"); return 0; }
        if (t->type == SG_GGML_TYPE_F32) memcpy(p, src, n * 4);
        else if (!sg_dequant_row(t->type, src, (float *)p, (uint32_t)n)) {
            l->ok = df_fail(name, "cannot dequantize");
            return 0;
        }
    }
    return at;
}
static NSUInteger df_vec(df_load *l, const char *name, uint64_t n) {
    return df_vec_n(l, name, n, true, NULL);
}
static NSUInteger df_rows_f32(df_load *l, const char *name, uint64_t n0, uint64_t n1) {
    const sg_gguf_tensor_info *t = df_info(l, name, n0, n1);
    if (t == NULL) return 0;
    uint8_t *p;
    const NSUInteger at = df_put(l, n0 * n1 * 4, &p);
    if (p != NULL) {
        const uint8_t *src = sg_gguf_tensor_data(l->d->g, t);
        if (src == NULL) { l->ok = df_fail(name, "no data"); return 0; }
        if (t->type == SG_GGML_TYPE_F32) memcpy(p, src, n0 * n1 * 4);
        else {
            const uint64_t rb = sg_gguf_tensor_nbytes(t) / n1;
            for (uint64_t r = 0; r < n1; r++) {
                if (!sg_dequant_row(t->type, src + r * rb, (float *)p + r * n0, (uint32_t)n0)) {
                    l->ok = df_fail(name, "cannot dequantize");
                    return 0;
                }
            }
        }
    }
    return at;
}
// The first n1 rows as fp16: a table that is read by row, not multiplied with.
static NSUInteger df_rows_f16(df_load *l, const char *name, uint32_t n0, uint32_t n1) {
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(l->d->g, name);
    if (t == NULL || t->dims[0] != n0 || t->dims[1] < n1 || n0 > 1024) { l->ok = df_fail(name, "missing or of another shape"); return 0; }
    uint8_t *p;
    const NSUInteger at = df_put(l, (uint64_t)n0 * n1 * 2, &p);
    if (p != NULL) {
        const uint8_t *src = sg_gguf_tensor_data(l->d->g, t);
        if (src == NULL) { l->ok = df_fail(name, "no data"); return 0; }
        const uint64_t rb = sg_gguf_tensor_nbytes(t) / t->dims[1];
        __fp16 *dst = (__fp16 *)p;
        __block atomic_bool bad = false;
        const size_t chunks = n1 < 64 ? n1 : 64;
        const size_t step = (n1 + chunks - 1) / chunks;
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            float v[1024];
            const size_t r0 = c * step, r1 = r0 + step < n1 ? r0 + step : n1;
            for (size_t r = r0; r < r1; r++) {
                if (!sg_dequant_row(t->type, src + r * rb, v, n0)) { atomic_store_explicit(&bad, true, memory_order_relaxed); return; }
                for (uint32_t i = 0; i < n0; i++) dst[r * n0 + i] = (__fp16)v[i];
            }
        });
        if (atomic_load(&bad)) { l->ok = df_fail(name, "cannot dequantize"); return 0; }
    }
    return at;
}
static NSUInteger df_base(df_load *l, const char *name, uint64_t n) {
    const sg_gguf_tensor_info *t = df_info(l, name, n, 4);
    if (t == NULL) return 0;
    if (t->type != SG_GGML_TYPE_F32) { l->ok = df_fail(name, "not f32"); return 0; }
    const void *src = sg_gguf_tensor_data(l->d->g, t);
    if (src == NULL) { l->ok = df_fail(name, "tensor data out of bounds"); return 0; }
    uint8_t *p;
    const NSUInteger at = df_put(l, n * 16, &p);
    if (p != NULL) memcpy(p, src, n * 16);
    return at;
}
// A row of fp16 or bf16 as Q8_0; other files have these matrices in 4 bits.
static void df_q8_row(uint32_t src_type, const uint8_t *src, uint8_t *dst, uint32_t n) {
    for (uint32_t b = 0; b < n / 32; b++, src += 64, dst += 34) {
        float v[32], m = 0;
        sg_dequant_row(src_type, src, v, 32);
        for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
        const __fp16 d = (__fp16)(m / 127);
        memcpy(dst, &d, 2);
        const float s = d;
        for (int i = 0; i < 32; i++) ((int8_t *)dst)[2 + i] = (int8_t)(s > 0 ? fmaxf(-127, fminf(127, rintf(v[i] / s))) : 0);
    }
}
static df_w df_matrix_ex(df_load *l, const char *name, uint32_t n_in, uint32_t n_out, bool allow_trim) {
    df_w w = { 0 };
    const sg_gguf_tensor_info *t;
    if (allow_trim) {
        t = sg_gguf_find_tensor(l->d->g, name);
        if (t == NULL || t->dims[0] != n_in || t->dims[1] < n_out) {
            l->ok = df_fail(name, "missing or of another shape");
            return w;
        }
    } else {
        t = df_info(l, name, n_in, n_out);
    }
    gx_layout lay;
    if (t == NULL) return w;
    const uint32_t src_type = t->type;
    const bool f16 = (src_type == SG_GGML_TYPE_F16 || src_type == SG_GGML_TYPE_BF16);
    const uint32_t type = f16 ? SG_GGML_TYPE_Q8_0 : src_type;
    if (type >= 64 || !gx_layout_of(type, n_in, &lay)) { l->ok = df_fail(name, "weight format not supported"); return w; }
    w.type = type;
    l->d->types |= 1ull << type;
    w.m = (df_mat){ n_in, n_out, 0, 0, 0, lay.row_bytes, lay.off_b, lay.off_s, lay.off_d, 0 };
    uint8_t *p;
    w.off = df_put(l, (uint64_t)lay.row_bytes * n_out, &p);
    if (p != NULL) {
        const uint8_t *src = sg_gguf_tensor_data(l->d->g, t);
        const uint64_t rows = allow_trim ? t->dims[1] : n_out;
        if (src == NULL || rows == 0 || (f16 && (n_in % 32 != 0))) {
            l->ok = df_fail(name, "invalid tensor data or row width");
            return w;
        }
        const uint64_t rb = sg_gguf_tensor_nbytes(t) / rows;
        const size_t q_bytes = (size_t)(n_in / 32) * 34;
        __block _Atomic bool oom = false;
        const size_t chunks = n_out < 64 ? n_out : 64;
        const size_t step = (n_out + chunks - 1) / chunks;
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            const size_t r0 = c * step, r1 = r0 + step < n_out ? r0 + step : n_out;
            uint8_t *q = f16 ? malloc(q_bytes) : NULL;
            if (f16 && q == NULL) { atomic_store_explicit(&oom, true, memory_order_relaxed); return; }
            for (size_t r = r0; r < r1; r++) {
                if (!f16) {
                    gx_repack_row(&lay, src + r * rb, p + r * lay.row_bytes);
                } else {
                    df_q8_row(src_type, src + r * rb, q, n_in);
                    gx_repack_row(&lay, q, p + r * lay.row_bytes);
                }
            }
            free(q);
        });
        if (atomic_load(&oom)) { l->ok = df_fail(name, "out of memory"); return w; }
        if (l->d->mv[w.type] == nil && !df_mv_ps(l->d, w.type)) l->ok = false;
        if (l->d->mm[w.type] == nil) l->d->mm[w.type] = df_ps(l->d, "gx_mm_l", w.type);
        if (l->d->mm[w.type] == nil) l->ok = false;
    }
    return w;
}
static df_w df_matrix(df_load *l, const char *name, uint32_t n_in, uint32_t n_out) {
    return df_matrix_ex(l, name, n_in, n_out, false);
}
static void df_weights(df_load *l) {
    df_model *d = l->d;
    const uint32_t n = d->n, kvd = d->nkv * d->hd, nd = n / 16 * 4;
    char s[96];
#define N(...) (snprintf(s, sizeof(s), __VA_ARGS__), s)
    l->used = 0;
    {
        uint8_t *rp = NULL;
        d->rope_off = df_put(l, sizeof(d->rope), &rp);
        if (rp != NULL) memcpy(rp, d->rope, sizeof(d->rope));
    }
    if (!d->ctx_mix) {
        d->fc = df_matrix(l, "fc.weight", n * d->n_tap, n);
        d->enc_norm = df_vec(l, "enc.output_norm.weight", n);
    }
    if (!d->v1 && !d->dspark) d->gate = df_matrix(l, "selector_hidden.weight", n, d->rank);
    d->out_norm = df_vec(l, "output_norm.weight", n);
    if (d->has_tok_norm) d->tok_norm = df_vec(l, "token_embd_norm.weight", n);
    if (d->has_mask_embd) d->mask_embd = df_rows_f32(l, "mask_embd.weight", n, d->block - 1);
    if (d->dspark) {
        d->mw1 = df_rows_f16(l, "markov_w1.weight", d->rank, d->n_vocab);
        d->mw2 = df_matrix_ex(l, "markov_w2.weight", d->rank, d->n_vocab, true);
        if (d->has_w2_b) d->mw2_b = df_vec(l, "markov_w2.bias", d->n_vocab);
        if (d->is_rnn) {
            const uint32_t n_joint = (d->has_f_rnn ? 2 * n : n) + 2 * d->rank;
            d->m_joint = df_matrix(l, "joint_proj.weight", n_joint, 3 * d->rank);
            d->m_joint_b = df_vec(l, "joint_proj.bias", 3 * d->rank);
        }
        if (d->has_f_rnn) {
            d->m_ctx_mix = df_vec(l, "markov_ctx_mix.weight", d->n_tap);
            d->m_ctx_norm = df_vec(l, "markov_ctx_norm.weight", n);
        }
        if (d->has_conf) {
            d->m_conf_w = df_vec(l, "conf_proj.weight", n + d->rank);
            d->m_conf_b = df_vec_n(l, "conf_proj.bias", 1, false, &d->has_conf_b);
        }
    }
    for (uint32_t i = 0; i < d->n_layer; i++) {
        df_layer *L = &d->L[i];
        L->attn_norm = df_vec(l, N("blk.%u.attn_norm.weight", i), n);
        L->ffn_norm = df_vec(l, N("blk.%u.ffn_norm.weight", i), n);
        L->q_norm = df_vec_n(l, N("blk.%u.attn_q_norm.weight", i), d->hd, !d->dspark, &L->has_q_norm);
        L->k_norm = df_vec_n(l, N("blk.%u.attn_k_norm.weight", i), d->hd, !d->dspark, &L->has_k_norm);
        if (!d->v1 && !d->dspark) {
            L->attn_conv = df_base(l, N("blk.%u.attn_conv_base", i), n);
            L->ffn_conv = df_base(l, N("blk.%u.ffn_conv_base", i), n);
            L->ap = df_matrix(l, N("blk.%u.attn_conv_proj.weight", i), n, nd);
            L->fp = df_matrix(l, N("blk.%u.ffn_conv_proj.weight", i), n, nd);
        }
        L->q = df_matrix(l, N("blk.%u.attn_q.weight", i), n, d->qd);
        L->k = df_matrix(l, N("blk.%u.attn_k.weight", i), n, kvd);
        L->v = df_matrix(l, N("blk.%u.attn_v.weight", i), n, kvd);
        L->o = df_matrix(l, N("blk.%u.attn_output.weight", i), d->qd, n);
        L->gate = df_matrix(l, N("blk.%u.ffn_gate.weight", i), n, d->n_ff);
        L->up = df_matrix(l, N("blk.%u.ffn_up.weight", i), n, d->n_ff);
        L->down = df_matrix(l, N("blk.%u.ffn_down.weight", i), d->n_ff, n);
        if (d->ctx_mix) {
            L->has_ctx_mix = true;
            L->ctx_mix = df_vec(l, N("blk.%u.ctx_mix.weight", i), d->n_tap);
            L->ctx_norm = df_vec(l, N("blk.%u.ctx_norm.weight", i), n);
            L->k_ctx = df_matrix(l, N("blk.%u.attn_k_ctx.weight", i), n, kvd);
            L->v_ctx = df_matrix(l, N("blk.%u.attn_v_ctx.weight", i), n, kvd);
            L->k_ctx_norm = df_vec(l, N("blk.%u.attn_k_ctx_norm.weight", i), d->hd);
        }
    }
#undef N
}

static bool df_params(df_model *d, uint32_t n_embd, uint32_t n_vocab) {
    const sg_gguf *g = d->g;
    uint32_t hd = 0, ck = 0, cg = 0;
    if (!df_u32(g, "dflash.embedding_length", &d->n) || !df_u32(g, "dflash.feed_forward_length", &d->n_ff) ||
        !df_u32(g, "dflash.block_count", &d->n_layer) || !df_u32(g, "dflash.attention.head_count", &d->nh) ||
        !df_u32(g, "dflash.attention.head_count_kv", &d->nkv) || !df_u32(g, "dflash.attention.key_length", &hd) ||
        !df_u32(g, "dflash.block_size", &d->block)) return false;
    d->hd = hd;
    d->dspark = sg_gguf_find_tensor(g, "markov_w1.weight") != NULL;
    d->has_mask_embd = sg_gguf_find_tensor(g, "mask_embd.weight") != NULL;
    if (d->has_mask_embd) df_opt(g, "tokenizer.ggml.mask_token_id", &d->mask);
    else if (!df_u32(g, "tokenizer.ggml.mask_token_id", &d->mask)) return false;
    df_opt(g, "dflash.attention.sliding_window", &d->W);
    if (sg_gguf_find(g, "dflash.hyper_connection.count") != NULL || sg_gguf_find(g, "dflash.attention.kv_lora_rank") != NULL)
        return df_fail("drafter", "unsupported DFlash backbone");
    d->v1 = !d->dspark && sg_gguf_find_tensor(g, "selector_hidden.weight") == NULL;
    if (d->dspark) {
        if (sg_gguf_find_tensor(g, "d2t") != NULL) return df_fail("d2t", "reduced draft vocab not supported");
        d->ctx_mix = sg_gguf_find_tensor(g, "blk.0.ctx_mix.weight") != NULL;
        d->is_rnn = sg_gguf_find_tensor(g, "joint_proj.weight") != NULL;
        d->has_f_rnn = df_bool(g, "dflash.has_markov_context", false);
        if (!d->has_f_rnn && sg_gguf_find_tensor(g, "markov_ctx_norm.weight") != NULL)
            return df_fail("markov_ctx_norm.weight", "present without dflash.has_markov_context");
        if (d->has_f_rnn && !d->is_rnn)
            return df_fail("dflash.has_markov_context", "requires joint_proj.weight");
        d->sample_from_anchor = df_bool(g, "dflash.sample_from_anchor", true);
        d->has_tok_norm = sg_gguf_find_tensor(g, "token_embd_norm.weight") != NULL;
        d->has_w2_b = sg_gguf_find_tensor(g, "markov_w2.bias") != NULL;
        d->has_conf = sg_gguf_find_tensor(g, "conf_proj.weight") != NULL;
        if (d->has_f_rnn && (!d->ctx_mix || d->sample_from_anchor || d->has_conf))
            return df_fail("dspark", "invalid f_rnn configuration");
        const sg_gguf_tensor_info *w1 = sg_gguf_find_tensor(g, "markov_w1.weight");
        if (w1 == NULL || w1->dims[0] < 32 || w1->dims[0] > 1024 || w1->dims[0] % 32 != 0 || w1->dims[1] < n_vocab)
            return df_fail("markov_w1.weight", "invalid shape");
        d->rank = (uint32_t)w1->dims[0];
        d->top_k = 16; ck = 2; cg = 16;
        if (d->W == 0) d->W = 2048;
    } else if (d->v1) {
        if (sg_gguf_find_tensor(g, "blk.0.attn_conv_base") != NULL)
            return df_fail("drafter", "neither DFlash nor DFlash 2");
        d->top_k = 16; ck = 2; cg = 16;
        if (d->W == 0) d->W = 2048;
    } else if (!df_u32(g, "dflash.attention.sliding_window", &d->W) || !df_u32(g, "dflash.conv_kernel_size", &ck) || !df_u32(g, "dflash.conv_group_size", &cg) ||
               !df_u32(g, "dflash.selector_rank", &d->rank) || !df_u32(g, "dflash.selector_top_k", &d->top_k)) return false;
    const sg_gguf_value *v = sg_gguf_find(g, "dflash.target_layers"), *c = sg_gguf_find(g, "dflash.attention.causal"),
                        *e = sg_gguf_find(g, "dflash.attention.layer_norm_rms_epsilon"), *r = sg_gguf_find(g, "dflash.rope.freq_base"),
                        *f = sg_gguf_find(g, "dflash.target_feature"), *f2 = sg_gguf_find(g, "dflash.target_feature_tap");
    if (v == NULL || v->type != SG_GGUF_TYPE_ARRAY || v->v.arr.n == 0 || v->v.arr.n > DF_MAX_TAPS ||
        (v->v.arr.type != SG_GGUF_TYPE_UINT32 && v->v.arr.type != SG_GGUF_TYPE_INT32))
        return df_fail("dflash.target_layers", "missing or wrong element type");
    if (e == NULL || e->type != SG_GGUF_TYPE_FLOAT32 || r == NULL || r->type != SG_GGUF_TYPE_FLOAT32)
        return df_fail("norm epsilon or rope base", "missing");
    d->n_tap = (uint32_t)v->v.arr.n;
    for (uint32_t i = 0; i < d->n_tap; i++) {
        if (v->v.arr.type == SG_GGUF_TYPE_INT32) {
            if (v->v.arr.items[i].v.i32 < 0) return df_fail("dflash.target_layers", "negative layer index");
            d->tap[i] = (uint32_t)v->v.arr.items[i].v.i32;
        } else {
            d->tap[i] = v->v.arr.items[i].v.u32;
        }
    }
    d->eps = e->v.f32;
    const sg_gguf_value *sc = sg_gguf_find(g, "dflash.final_logit_softcapping"), *sa = sg_gguf_find(g, "dflash.selector_softcap_after_correction");
    if (sc != NULL && sc->type == SG_GGUF_TYPE_FLOAT32) d->cap = sc->v.f32;
    if (!d->dspark && !d->v1 && sa != NULL && sa->type == SG_GGUF_TYPE_BOOL && sa->v.b) return df_fail("softcap after the selector", "not supported");
    d->freq = r->v.f32;
    if (!isfinite(d->eps) || !(d->eps > 0.0f) || !isfinite(d->freq) || !(d->freq > 1.0f))
        return df_fail("norm epsilon or rope base", "invalid value");
#define IS(x, s) ((x) != NULL && (x)->type == SG_GGUF_TYPE_STRING && (x)->v.str.len == strlen(s) && memcmp((x)->v.str.data, s, strlen(s)) == 0)
    d->residual = f == NULL && f2 == NULL;
    if (!d->residual && !IS(f, "hc_mixed") && !IS(f2, "attn_input")) return df_fail("target feature", "only a layer's input or its attention input (hc_mixed) is supported");
    const sg_gguf_value *ys = sg_gguf_find(g, "dflash.rope.scaling.type");
    for (int i = 0; i < 64; i++) d->rope[i] = 1.0f;
    d->rope[64] = 1.0f;
    if (ys != NULL && !IS(ys, "none")) {   // YaRN: slow dims turn slower, all grow by one factor
        const sg_gguf_value *sf = sg_gguf_find(g, "dflash.rope.scaling.factor");
        uint32_t orig = 0;
        if (!IS(ys, "yarn") || sf == NULL || sf->type != SG_GGUF_TYPE_FLOAT32 || !(sf->v.f32 >= 1.0f)) return df_fail("dflash.rope.scaling", "only YaRN is supported");
        if (!df_u32(g, "dflash.rope.scaling.original_context_length", &orig) || orig == 0) return df_fail("dflash.rope.scaling.original_context_length", "invalid");
        const char *other[] = { "attn_factor", "yarn_log_multiplier", "yarn_ext_factor", "yarn_attn_factor", "yarn_beta_fast", "yarn_beta_slow" };
        for (size_t i = 0; i < sizeof(other) / sizeof(other[0]); i++) {
            char key[80];
            snprintf(key, sizeof(key), "dflash.rope.scaling.%s", other[i]);
            if (sg_gguf_find(g, key) != NULL) return df_fail(key, "not supported");
        }
#define CORR(turns) ((float)d->hd * logf((float)orig / ((turns) * 2.0f * (float)M_PI)) / (2.0f * logf(d->freq)))
        const float lo = fmaxf(0.0f, floorf(CORR(32.0f))), hi = fminf((float)(d->hd - 1), ceilf(CORR(1.0f)));
#undef CORR
        for (uint32_t i = 0; i < d->hd / 2; i++) {
            const float keep = 1.0f - fminf(1.0f, fmaxf(0.0f, ((float)i - lo) / fmaxf(0.001f, hi - lo)));
            d->rope[i] = (1.0f - keep) / sf->v.f32 + keep;
        }
        d->rope[64] = 0.1f * logf(sf->v.f32) + 1.0f;
    }
#undef IS
    if (c != NULL && c->type == SG_GGUF_TYPE_BOOL && c->v.b) d->causal = ~0u;
    if (c != NULL && c->type == SG_GGUF_TYPE_ARRAY) {   // one a layer
        if (c->v.arr.type != SG_GGUF_TYPE_BOOL) return df_fail("dflash.attention.causal", "expected bool array");
        for (uint64_t i = 0; i < c->v.arr.n && i < DF_LAYERS; i++) if (c->v.arr.items[i].v.b) d->causal |= 1u << i;
    }
    d->swa_mask = ~0u;
    const sg_gguf_value *swp = sg_gguf_find(g, "dflash.attention.sliding_window_pattern");
    if (swp != NULL && swp->type == SG_GGUF_TYPE_ARRAY) {
        if (swp->v.arr.type != SG_GGUF_TYPE_BOOL) return df_fail("dflash.attention.sliding_window_pattern", "expected bool array");
        d->swa_mask = 0;
        for (uint64_t i = 0; i < swp->v.arr.n && i < d->n_layer && i < 32; i++)
            if (swp->v.arr.items[i].v.b) d->swa_mask |= 1u << i;
    }
    d->W_full = d->W > 8192 ? d->W : 8192;
    d->block_uniform = d->has_mask_embd && d->swa_mask != 0;
    const sg_gguf_value *rp = sg_gguf_find(g, "dflash.attention.rope_pattern");
    if (rp != NULL && rp->type == SG_GGUF_TYPE_ARRAY) {
        if (rp->v.arr.type != SG_GGUF_TYPE_BOOL) return df_fail("dflash.attention.rope_pattern", "expected bool array");
        for (uint64_t i = 0; i < rp->v.arr.n && i < d->n_layer && i < 32; i++)
            if (!rp->v.arr.items[i].v.b) d->no_rope |= 1u << i;
    }
    if (d->nh == 0 || d->nh > 1024 || d->n_layer == 0 || d->n_ff == 0 || (!d->has_mask_embd && d->mask >= n_vocab))
        return df_fail("shape", "invalid dimensions or mask token");
    d->qd = d->nh * d->hd;
    // embeddings and an output matrix of its own (output.weight, d2t) are copies of the trunk's: not used
    // a layer without a sliding window is run with W_full (default >= 8192)
    if (d->n != n_embd || d->n % 128 != 0 || (d->hd != 64 && d->hd != 128) || d->nkv == 0 || d->nh % d->nkv != 0 ||
        d->n_layer > DF_LAYERS || d->block < 2 || d->block > DF_MAX_BLOCK || d->W < 2 ||
        (!d->v1 && !d->dspark && (ck != 2 || cg != 16 || d->top_k != 16 || d->rank > 1024 || d->W % 4 != 0)))
        return df_fail("shape", "not one this engine runs");
    if (d->v1 || d->dspark) return true;
    d->prev = sg_gguf_find_tensor(g, "selector_predecessor.weight");
    d->succ = sg_gguf_find_tensor(g, "selector_successor.weight");
    if (d->prev == NULL || d->succ == NULL || d->prev->dims[0] != d->rank || d->succ->dims[0] != d->rank ||
        d->prev->dims[1] != n_vocab || d->succ->dims[1] != n_vocab) return df_fail("selector tables", "missing or for another vocabulary");
    d->prev_data = sg_gguf_tensor_data(g, d->prev);
    d->succ_data = sg_gguf_tensor_data(g, d->succ);
    d->prev_rb = sg_gguf_tensor_nbytes(d->prev) / n_vocab;
    d->succ_rb = sg_gguf_tensor_nbytes(d->succ) / n_vocab;
    return true;
}

static void df_cleanup_partial(df_model *d) {
    if (d == NULL) return;
    if (d->g != NULL) sg_gguf_close(d->g);
    d->dev = nil; d->lib = nil;
    for (int i = 0; i < K_N; i++) d->ps[i] = nil;
    for (int i = 0; i < 64; i++) {
        d->mv[i] = nil; d->mv1[i] = nil; d->mv3[i] = nil; d->mm[i] = nil;
        for (int k = 0; k < 3; k++) d->own[k][i] = nil;
    }
    d->own_pack = nil;
    d->wt = d->kr = d->vr = d->tapb = d->embd = d->h = d->a = d->p = d->x = d->y = d->z = d->q = nil;
    d->dyn = d->hid = d->logits = d->cand = d->gsel = d->ctx = d->part = d->z8 = nil;
    d->frnn = d->m_bias = d->m_state = d->m_vec = d->m_part = d->m_prev = d->m_out = nil;
    free(d);
}

static id<MTLBuffer> df_buf(df_model *d, uint64_t floats, bool host) {
    if (floats == 0 || floats > (UINT64_MAX / 4)) return nil;
    if (!host) d->vram += floats * 4;
    return [d->dev newBufferWithLength:floats * 4 options:host ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
}

df_model *df_open(id<MTLDevice> dev, id<MTLCommandQueue> q, const char *path, uint32_t n_embd, uint32_t n_vocab, uint32_t tap_rows) {
    char err[256] = "";
    df_model *d = (df_model *)calloc(1, sizeof(*d));
    if (d == NULL) return NULL;
    d->dev = dev;
    d->n_vocab = d->lim = n_vocab;
    d->tap_rows = tap_rows;
    d->g = sg_gguf_open(path, err, sizeof(err));
    if (d->g == NULL) { df_fail(path, err); df_cleanup_partial(d); return NULL; }
    if (!df_params(d, n_embd, n_vocab)) { df_cleanup_partial(d); return NULL; }
    MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
    NSError *e = nil;
    d->lib = [dev newLibraryWithSource:@(DF_MSL_SOURCE) options:o error:&e];
    if (d->lib == nil) { df_fail("kernels", e.localizedDescription.UTF8String); df_cleanup_partial(d); return NULL; }
    __block _Atomic bool ps_bad = false;
    dispatch_apply(K_N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { @autoreleasepool {
        if ((d->ps[i] = df_ps(d, K_NAME[i], 0)) == nil) atomic_store_explicit(&ps_bad, true, memory_order_relaxed);
    } });
    if (atomic_load(&ps_bad)) { df_cleanup_partial(d); return NULL; }
    df_load l = { d, NULL, 0, 0, true };
    df_weights(&l);   // sizes
    if (!l.ok) { df_cleanup_partial(d); return NULL; }
    id<MTLBuffer> st = [dev newBufferWithLength:l.used options:MTLResourceStorageModeShared];
    d->wt = [dev newBufferWithLength:l.used options:MTLResourceStorageModePrivate];
    if (st == nil || d->wt == nil) { df_fail("weights", "out of memory"); df_cleanup_partial(d); return NULL; }
    d->vram = l.cap = l.used;
    l.base = (uint8_t *)st.contents;
    df_weights(&l);
    if (!l.ok) { df_cleanup_partial(d); return NULL; }
    const uint32_t n = d->n, B = d->block > DF_FEW ? d->block : DF_FEW, C = 256;   // C: context rows a pass
    const uint32_t kvd = d->nkv * d->hd;
    const uint64_t n_joint = d->is_rnn ? ((uint64_t)(d->has_f_rnn ? 2 : 1) * n + 2ull * d->rank) : 0;
    uint64_t p_wide = (uint64_t)n * d->n_tap > d->n_ff ? (uint64_t)n * d->n_tap : (uint64_t)d->n_ff;
    if (d->qd > p_wide) p_wide = d->qd;
    if (kvd > p_wide) p_wide = kvd;
    if (n_joint > p_wide) p_wide = n_joint;
    uint64_t y_wide = d->n_ff > d->qd ? d->n_ff : d->qd;
    if (kvd > y_wide) y_wide = kvd;
    if (3ull * d->rank > y_wide) y_wide = 3ull * d->rank;
    const uint64_t ctx_wide = kvd > n ? kvd : n;
    uint64_t ring = 0;   // fp16, in floats
    for (uint32_t i = 0; i < d->n_layer; i++) {
        const uint32_t wl = (d->swa_mask >> i & 1) ? d->W : d->W_full;
        d->ring_off[i] = (NSUInteger)(ring * 4);
        ring += (uint64_t)(wl + B) * d->nkv * (d->hd / 2);
    }
    d->kr = df_buf(d, ring, false); d->vr = df_buf(d, ring, false);
    d->tapb = df_buf(d, (uint64_t)tap_rows * d->n_tap * n, false);
    d->embd = df_buf(d, (uint64_t)B * n, true); d->h = df_buf(d, (uint64_t)B * n, false); d->hid = df_buf(d, (uint64_t)B * n, false);
    d->a = df_buf(d, (uint64_t)B * n, false); d->p = df_buf(d, (uint64_t)B * p_wide, false);
    d->y = df_buf(d, (uint64_t)B * y_wide, false); d->z = df_buf(d, (uint64_t)B * d->n_ff, false); d->q = df_buf(d, (uint64_t)B * d->qd, false);
    d->dyn = df_buf(d, (uint64_t)B * n, false); d->ctx = df_buf(d, 3ull * C * ctx_wide, false);
    d->part = df_buf(d, (uint64_t)d->nh * DF_SEGS * ((B + 7) / 8) * (8 * 32 + 4) * 4, false);
    const uint32_t l_rows = (d->dspark && d->sample_from_anchor) ? B : B - 1;
    d->logits = df_buf(d, (uint64_t)l_rows * n_vocab, false);
    d->cand = df_buf(d, d->dspark ? 1 : (uint64_t)(B - 1) * ((n_vocab + 2047) / 2048) * 32, true);
    d->gsel = df_buf(d, (uint64_t)B * (d->rank ? d->rank : 1), true);
    if (d->dspark) {
        if (d->has_f_rnn) d->frnn = df_buf(d, (uint64_t)DF_FRNN_ROWS * n, false);
        d->m_bias = df_buf(d, n_vocab, false);
        d->m_state = df_buf(d, d->rank, false);
        d->m_vec = df_buf(d, d->rank, false);
        d->m_part = df_buf(d, (uint64_t)((n_vocab + 2047) / 2048) * 4, false);
        d->m_prev = df_buf(d, 1, true);
        d->m_out = df_buf(d, (uint64_t)B * 2, true);
        if (d->m_bias == nil || d->m_state == nil || d->m_vec == nil || d->m_part == nil ||
            d->m_prev == nil || d->m_out == nil || (d->has_f_rnn && d->frnn == nil)) {
            df_fail("dspark buffers", "out of memory");
            df_cleanup_partial(d);
            return NULL;
        }
    }
    if (d->kr == nil || d->vr == nil || d->tapb == nil || d->embd == nil || d->h == nil || d->hid == nil ||
        d->a == nil || d->p == nil || d->y == nil || d->z == nil || d->q == nil || d->dyn == nil ||
        d->ctx == nil || d->part == nil || d->logits == nil || d->cand == nil || d->gsel == nil) {
        df_fail("buffers", "out of memory");
        df_cleanup_partial(d);
        return NULL;
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:st sourceOffset:0 toBuffer:d->wt destinationOffset:0 size:l.used];
    if (d->frnn != nil) [b fillBuffer:d->frnn range:NSMakeRange(0, d->frnn.length) value:0];
    [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        df_fail("upload", cb.error.localizedDescription.UTF8String);
        df_cleanup_partial(d);
        return NULL;
    }
    // Warm selector tables only after open succeeds so d->g cannot be unmapped under the async touch.
    if (!d->v1 && !d->dspark && (getenv("SG_DFLASH_TOUCH") == NULL || atoi(getenv("SG_DFLASH_TOUCH")) != 0)) {
        const sg_gguf_tensor_info *tab[2] = { d->prev, d->succ };
        for (int i = 0; i < 2; i++) {
            const uint8_t *p = sg_gguf_tensor_data(d->g, tab[i]);
            const uint64_t nb = sg_gguf_tensor_nbytes(tab[i]);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                volatile uint8_t x = 0;
                for (uint64_t off = 0; p != NULL && off < nb; off += 4096) x = (uint8_t)(x ^ p[off]);
            });
        }
    }
    return d;
}

uint32_t df_block(const df_model *d) { return d->block; }
uint32_t df_mask(const df_model *d) { return d->mask; }
uint32_t df_window(const df_model *d) { return d->W; }
uint64_t df_vram(const df_model *d) { return d->vram; }
id<MTLBuffer> df_hidden(const df_model *d) { return d->hid; }
id<MTLBuffer> df_logits(const df_model *d) { return d->logits; }
uint64_t df_types(const df_model *d) { return d->types; }
void df_limit(df_model *d, uint32_t n) {
    d->lim = n < d->n_vocab ? n : d->n_vocab;
    if (d->dspark) d->mw2.m.n_out = d->lim;
}
void df_anchor(df_model *d, uint32_t last) {
    if (d->m_prev != nil) *(uint32_t *)d->m_prev.contents = last;
}
void df_fast(df_model *d, df_fast_mv mv, df_fast_pack pack) {
    const uint32_t n = d->n, kvd = d->nkv * d->hd;
    const uint32_t n_joint = d->is_rnn ? ((d->has_f_rnn ? 2 * n : n) + 2 * d->rank) : 0;
    uint32_t w = n * d->n_tap > d->n_ff ? n * d->n_tap : d->n_ff;
    if (d->qd > w) w = d->qd;
    if (kvd > w) w = kvd;
    if (n_joint > w) w = n_joint;
    d->z8 = df_buf(d, (uint64_t)w / 32 * 12 * (d->block > DF_FEW ? d->block : DF_FEW), false);
    d->fast = d->z8 != nil ? mv : NULL; d->fast_pack = pack;
}
static const uint32_t DF_C[3] = { 1, 2, 4 };
static int df_kind(uint32_t T) { return T == 1 ? 0 : T == 2 ? 1 : 2; }
static uint64_t df_src_hash(void) {
    static uint64_t h;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ h = sg_dot_fnv64(DF_MSL_SOURCE); });
    return h;
}
// against df_mv, which is not patched
static bool df_fast8_check(df_model *d, id<MTLCommandQueue> cq, id<MTLComputePipelineState> ps, uint32_t type, int k) {
    enum { NI = 2048, NR = 12, NT = 4 };
    gx_layout l;
    if (!gx_layout_of(type, NI, &l)) return false;
    const uint32_t T = DF_C[k];
    id<MTLBuffer> w = [d->dev newBufferWithLength:(NSUInteger)l.row_bytes * NR options:0], x = [d->dev newBufferWithLength:NI * NT * 2 options:0],
                  z = [d->dev newBufferWithLength:NI / 32 * 48 * NT options:0], y = [d->dev newBufferWithLength:NR * NT * 8 options:0];
    if (w == nil || x == nil || z == nil || y == nil) return false;
    uint8_t *W = w.contents; __fp16 *X = x.contents;
    arc4random_buf(W, w.length);
    for (uint32_t i = 0; i < NR; i++)
        for (uint32_t o = l.off_d; o + 2 <= l.row_bytes; o += 2) {
            const __fp16 v = (__fp16)((float)(1 + arc4random_uniform(1000)) * 1e-4f);
            memcpy(W + i * l.row_bytes + o, &v, 2);
        }
    for (uint32_t t = 0; t < NT; t++) for (uint32_t i = 0; i < NI; i++)   // whole numbers up to 127 a run: 8 bits lose nothing
        X[i / 4 * 16 + t * 4 + i % 4] = (__fp16)((i % 16 == 0 ? 127.0f : (float)arc4random_uniform(255) - 127.0f) / (float)(1u << (i / 16 + t) % 6));
    const df_mat m = { NI, NR, T, NI, NR, l.row_bytes, l.off_b, l.off_s, l.off_d, 0 };
    const uint32_t a[2] = { NI, NI / 32 };
    id<MTLCommandBuffer> cb = [cq commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:d->own_pack];
    [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:z offset:0 atIndex:1]; [enc setBytes:a length:8 atIndex:2];
    [enc dispatchThreads:sz(NI / 32, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    [enc setComputePipelineState:ps];
    [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:z offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2]; [enc setBytes:&m length:sizeof(m) atIndex:3];
    [enc dispatchThreadgroups:sz(NR / 4, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    [enc setComputePipelineState:d->mv[type]];
    [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:NR * NT * 4 atIndex:2];
    [enc dispatchThreadgroups:sz(1, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    const float *Y = y.contents;
    float big = 0;
    for (uint32_t i = 0; i < NR * T; i++) big = fmaxf(big, fabsf(Y[NR * NT + i]));
    for (uint32_t i = 0; i < NR * T; i++) if (!(fabsf(Y[i] - Y[NR * NT + i]) <= 1e-4f * big)) return false;
    return big > 0;
}
static id<MTLComputePipelineState> __strong (*g_own)[64];
static id<MTLComputePipelineState> own_mv(uint32_t type, uint32_t T, uint32_t *C) {
    if (T > 4 || type >= 64) return nil;
    const int k = df_kind(T);
    *C = DF_C[k];
    return g_own[k][type];
}
static id<MTLComputePipelineState> g_own_pack;
static void own_pack(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> p, id<MTLBuffer> z, uint32_t n_in, uint32_t rows) {
    const uint32_t a[2] = { n_in, n_in / 32 };
    [enc setComputePipelineState:g_own_pack];
    [enc setBuffer:p offset:0 atIndex:0]; [enc setBuffer:z offset:0 atIndex:1]; [enc setBytes:a length:8 atIndex:2];
    [enc dispatchThreads:sz(n_in / 32, rows, 1) threadsPerThreadgroup:sz(32, 1, 1)];
}
void df_fast8(df_model *d, uint32_t head_type) {
    NSError *e = nil;
    id<MTLFunction> f = [d->lib newFunctionWithName:@"gx_mvd_xp" constantValues:[MTLFunctionConstantValues new] error:&e];
    d->own_pack = f == nil ? nil : [d->dev newComputePipelineStateWithFunction:f error:&e];
    if (d->own_pack == nil) { df_fail("gx_mvd_xp", e.localizedDescription.UTF8String); return; }
    const uint64_t types = d->types | (head_type < 64 ? 1ull << head_type : 0);
    const uint64_t shash = df_src_hash();
    dispatch_apply(3 * 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t q) { @autoreleasepool {
        const size_t k = q / 64;
        const uint32_t type = q % 64;
        if (!(types >> type & 1) || type < 2 || type == 20 || type == 23 || type == 39 || type == 40) return;   // not float, not weights through a table
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
        char why[160] = "";
        id<MTLFunction> fn = [d->lib newFunctionWithName:@[ @"gx_mvd", @"gx_mvd2", @"gx_mvd4" ][k] constantValues:cv error:NULL];
        if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|t=%u", (unsigned long long)shash, type];
        d->own[k][type] = sg_dot_load(d->dev, fn, 32 * DF_C[k], 0, why, sizeof(why));
        if (d->own[k][type] == nil) fprintf(stderr, "dflash: no 8-bit kernel for %s, %u rows (%s)\n", sg_ggml_type_name(type), DF_C[k], why);
    } });
    id<MTLCommandQueue> cq = [d->dev newCommandQueue];
    for (int k = 0; k < 3; k++) for (uint32_t t = 0; t < 64; t++) {
        if (d->own[k][t] == nil || ((d->mv[t] != nil || df_mv_ps(d, t)) && df_fast8_check(d, cq, d->own[k][t], t, k))) continue;
        fprintf(stderr, "dflash: no 8-bit kernel for %s, %u rows (wrong results)\n", sg_ggml_type_name(t), DF_C[k]);
        d->own[k][t] = nil;
    }
    g_own = d->own; g_own_pack = d->own_pack;
    df_fast(d, own_mv, own_pack);
}
void df_rewind(df_model *d, uint32_t pos) {   // rows go up to next; the ring still holds the W before it
    if (pos >= d->next) return;
    if (d->next - d->first > d->W) d->first = d->next - d->W;
    if (d->first > pos) d->first = pos;
    if (d->next - d->first_full > d->W_full) d->first_full = d->next - d->W_full;
    if (d->first_full > pos) d->first_full = pos;
    d->next = pos;
}
bool df_residual(const df_model *d) { return d->residual; }
bool df_is_dspark(const df_model *d) { return d->dspark; }
bool df_sample_from_anchor(const df_model *d) { return d->dspark ? d->sample_from_anchor : false; }
bool df_has_mask_embd(const df_model *d) { return d->has_mask_embd; }
id<MTLBuffer> df_rows(df_model *d) { d->in_vram = true; return d->h; }
float *df_embd(df_model *d) { return (float *)d->embd.contents; }
void df_reset(df_model *d) { d->first = d->first_full = d->next = 0; }
df_mark df_get(const df_model *d) { return (df_mark){ d->first, d->first_full, d->next }; }
void df_set(df_model *d, df_mark m) { d->first = m.first; d->first_full = m.first_full; d->next = m.next; }
int df_tap(const df_model *d, uint32_t il) {
    for (uint32_t i = 0; i < d->n_tap; i++) if (d->tap[i] == il) return (int)i;
    return -1;
}

// ---- encoding ---------------------------------------------------------------
#define BUF(b, o, i) [enc setBuffer:(b) offset:(o) atIndex:(i)]
#define ARGS(a, i) [enc setBytes:&(a) length:sizeof(a) atIndex:(i)]
static void e_mvb(df_model *d, id<MTLComputeCommandEncoder> enc, const df_w *w, id<MTLBuffer> wt, id<MTLBuffer> p, id<MTLBuffer> y, uint32_t ys, uint32_t T) {
    df_mat m = w->m;
    m.T = T; m.ys = ys;
    uint32_t C = 0;
    id<MTLComputePipelineState> fast = d->fast != NULL && T <= DF_MAX_BLOCK && m.n_in % 32 == 0 ? d->fast(w->type, T, &C) : nil;
    if (fast != nil) {
        if (!d->packed) d->fast_pack(enc, p, d->z8, m.n_in, T);
        d->packed = true;
        [enc setComputePipelineState:fast];
        BUF(wt, w->off, 0); BUF(d->z8, 0, 1); BUF(y, 0, 2); ARGS(m, 3);
        [enc dispatchThreadgroups:sz((m.n_out + 3) / 4, (T + C - 1) / C, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        return;
    }
    [enc setComputePipelineState:T == 1 ? d->mv1[w->type] : T <= 3 ? d->mv3[w->type] : d->mv[w->type]];
    BUF(wt, w->off, 0); BUF(p, 0, 1); BUF(y, 0, 2); ARGS(m, 3);
    [enc dispatchThreadgroups:sz((m.n_out + 11) / 12, (T + 3) / 4, 1) threadsPerThreadgroup:sz(32, 1, 1)];
}
static void e_mv(df_model *d, id<MTLComputeCommandEncoder> enc, const df_w *w, id<MTLBuffer> p, id<MTLBuffer> y, uint32_t ys, uint32_t T) {
    e_mvb(d, enc, w, d->wt, p, y, ys, T);
}
static void e_mm(df_model *d, id<MTLComputeCommandEncoder> enc, const df_w *w, id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo, uint32_t ys, uint32_t T) {
    df_mat m = w->m;
    m.T = T; m.xs = m.n_in; m.ys = ys;
    [enc setComputePipelineState:d->mm[w->type]];
    BUF(d->wt, w->off, 0); BUF(x, xo, 1); BUF(y, yo, 2); ARGS(m, 3);
    [enc dispatchThreadgroups:sz((m.n_out + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:sz(128, 1, 1)];
}
static df_args args(const df_model *d, uint32_t T) {
    return (df_args){ .n = d->n, .T = T, .xs = d->n, .ys = d->n, .nh = d->nh, .nkv = d->nkv, .W = d->W, .hd = d->hd, .eps = d->eps, .freq = d->freq };
}
static uint32_t layer_W(const df_model *d, uint32_t i) {
    return (d->swa_mask >> i & 1) ? d->W : d->W_full;
}
static void e_rms(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, NSUInteger xo, NSUInteger w, id<MTLBuffer> y, NSUInteger yo, id<MTLBuffer> p, NSUInteger po, uint32_t T) {
    const df_args a = args(d, T);
    d->packed = false; [enc setComputePipelineState:d->ps[K_RMS]];
    BUF(x, xo, 0); BUF(d->wt, w, 1); BUF(y, yo, 2); BUF(p, po, 3); ARGS(a, 4);
    [enc dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
}
static void e_conv(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, NSUInteger base, uint32_t side, uint32_t T) {
    df_args a = args(d, T);
    a.side = side;
    const bool no_conv = d->v1 || d->dspark;
    a.add = no_conv;   // the residual only; side 0 was packed by df_rms
    if (no_conv && side == 0) return;
    if (side == 0) d->packed = false;
    [enc setComputePipelineState:d->ps[K_CONV]];
    BUF(x, 0, 0); BUF(d->dyn, 0, 1); BUF(d->wt, base, 2); BUF(d->p, 0, 3); BUF(d->h, 0, 4); ARGS(a, 5);
    [enc dispatchThreads:sz(d->n / 4, T, 1) threadsPerThreadgroup:sz(64, 1, 1)];
}
static void e_ctx_mix(df_model *d, id<MTLComputeCommandEncoder> enc, NSUInteger tap_off, NSUInteger mix_off, NSUInteger norm_off,
                      id<MTLBuffer> y, NSUInteger yo, uint32_t ys, uint32_t W, uint32_t pos0, bool pack, bool ring, uint32_t T) {
    df_args a = args(d, T);
    a.side = d->n_tap; a.ys = ys; a.W = W; a.pos0 = pos0; a.add = pack; a.half_out = ring;
    if (pack) d->packed = false;
    [enc setComputePipelineState:d->ps[K_CTX_MIX]];
    BUF(d->tapb, tap_off, 0); BUF(d->wt, mix_off, 1); BUF(d->wt, norm_off, 2); BUF(y, yo, 3); BUF(d->p, 0, 4); ARGS(a, 5);
    [enc dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
}
// heads of rows: optional norm + optional rope, or a copy into a ring; at: ring row of the first one, 0: pos % wl
static void e_qk(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, NSUInteger xo, const NSUInteger *w, bool do_rope, id<MTLBuffer> y, int layer, uint32_t at, uint32_t pos, uint32_t T) {
    // layer: whose part of the ring, -1: y is a plain buffer
    const bool ring = layer >= 0;
    const uint32_t wl = ring ? layer_W(d, (uint32_t)layer) : d->W;
    df_args a = args(d, T);
    a.nh = ring ? d->nkv : d->nh;
    a.xs = a.nh * d->hd;
    a.W = wl; a.ys = at; a.pos0 = pos; a.half_out = ring;
    a.add = w != NULL ? (do_rope ? 0u : 3u) : (do_rope ? 2u : 1u);
    [enc setComputePipelineState:d->ps[K_QK]];
    BUF(x, xo, 0); BUF(d->wt, w != NULL ? *w : 0, 1); BUF(y, ring ? d->ring_off[layer] : 0, 2); ARGS(a, 3); BUF(d->wt, d->rope_off, 4);
    [enc dispatchThreadgroups:sz(a.nh, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
}

void df_tap_rows(df_model *d, id<MTLComputeCommandEncoder> enc, int col, id<MTLBuffer> x, uint32_t stride, uint32_t T) {
    if (T > d->tap_rows) return;
    const uint32_t a[4] = { stride / 4, d->n_tap * d->n / 4, (uint32_t)col * d->n / 4, 0 };
    [enc setComputePipelineState:d->ps[K_TAP]];
    BUF(x, 0, 0); BUF(d->tapb, 0, 1); ARGS(a, 2);
    [enc dispatchThreads:sz(d->n / 4, T, 1) threadsPerThreadgroup:sz(64, 1, 1)];
}

void df_inject(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t row, uint32_t pos, uint32_t T) {
    bool has_global = false;
    for (uint32_t i = 0; i < d->n_layer; i++) if (!(d->swa_mask >> i & 1)) has_global = true;
    const uint32_t max_W = has_global ? d->W_full : d->W;
    if (pos != d->next) d->first = d->first_full = pos;   // a gap: older rows are at the wrong distance
    d->next = pos + T;
    if (T > max_W) { row += T - max_W; pos += T - max_W; T = max_W; d->first_full = pos; }
    if (d->next - d->first > d->W) d->first = d->next - d->W;
    if (d->next - d->first_full > d->W_full) d->first_full = d->next - d->W_full;
    const uint32_t n = d->n, kvd = d->nkv * d->hd;
    const NSUInteger rb = (NSUInteger)d->n_tap * n * 4, C = 256;
    if (d->ctx_mix && d->has_f_rnn) {
        const uint32_t fn = T < DF_FRNN_ROWS ? T : DF_FRNN_ROWS;
        e_ctx_mix(d, enc, (row + T - fn) * rb, d->m_ctx_mix, d->m_ctx_norm, d->frnn, 0, n, DF_FRNN_ROWS, pos + T - fn, false, true, fn);
    }
    if (T <= DF_FEW) {
        if (d->ctx_mix) {
            for (uint32_t i = 0; i < d->n_layer; i++) {
                const df_layer *L = &d->L[i];
                const uint32_t wl = layer_W(d, i);
                const uint32_t skip = T > wl ? T - wl : 0;
                const uint32_t tl = T - skip;
                const bool rope = !(d->no_rope >> i & 1);
                e_ctx_mix(d, enc, (row + skip) * rb, L->ctx_mix, L->ctx_norm, d->a, 0, n, wl, pos + skip, true, false, tl);
                e_mv(d, enc, &L->k_ctx, d->p, d->y, kvd, tl);
                e_qk(d, enc, d->y, 0, &L->k_ctx_norm, rope, d->kr, (int)i, 0, pos + skip, tl);
                e_mv(d, enc, &L->v_ctx, d->p, d->y, kvd, tl);
                e_qk(d, enc, d->y, 0, NULL, false, d->vr, (int)i, 0, pos + skip, tl);
            }
            return;
        }
        df_args a = args(d, T);
        a.n = a.xs = d->n_tap * n;
        d->packed = false; [enc setComputePipelineState:d->ps[K_PACK]];
        BUF(d->tapb, row * rb, 0); BUF(d->tapb, 0, 1); BUF(d->p, 0, 2); ARGS(a, 3);
        [enc dispatchThreads:sz(a.n / 4, T, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        e_mv(d, enc, &d->fc, d->p, d->y, n, T);
        e_rms(d, enc, d->y, 0, d->enc_norm, d->a, 0, d->p, 0, T);
        for (uint32_t i = 0; i < d->n_layer; i++) {
            const uint32_t wl = layer_W(d, i);
            const uint32_t skip = T > wl ? T - wl : 0;
            const uint32_t tl = T - skip;
            const bool rope = !(d->no_rope >> i & 1);
            e_mv(d, enc, &d->L[i].k, d->p, d->y, kvd, tl);
            e_qk(d, enc, d->y, 0, d->L[i].has_k_norm ? &d->L[i].k_norm : NULL, rope, d->kr, (int)i, 0, pos + skip, tl);
            e_mv(d, enc, &d->L[i].v, d->p, d->y, kvd, tl);
            e_qk(d, enc, d->y, 0, NULL, false, d->vr, (int)i, 0, pos + skip, tl);
        }
        return;
    }
    if (d->ctx_mix) {
        const NSUInteger o1 = C * n * 4;
        for (uint32_t i = 0; i < d->n_layer; i++) {
            const df_layer *L = &d->L[i];
            const uint32_t wl = layer_W(d, i);
            const uint32_t ts = T > wl ? T - wl : 0;
            const bool rope = !(d->no_rope >> i & 1);
            for (uint32_t t = ts; t < T; t += C) {
                const uint32_t tn = T - t < C ? T - t : (uint32_t)C;
                e_ctx_mix(d, enc, (row + t) * rb, L->ctx_mix, L->ctx_norm, d->ctx, o1, n, wl, pos + t, false, false, tn);
                e_mm(d, enc, &L->k_ctx, d->ctx, o1, d->ctx, 0, kvd, tn);
                e_qk(d, enc, d->ctx, 0, &L->k_ctx_norm, rope, d->kr, (int)i, 0, pos + t, tn);
                e_mm(d, enc, &L->v_ctx, d->ctx, o1, d->ctx, 0, kvd, tn);
                e_qk(d, enc, d->ctx, 0, NULL, false, d->vr, (int)i, 0, pos + t, tn);
            }
        }
        return;
    }
    for (uint32_t t = 0; t < T; t += C) {
        const uint32_t tn = T - t < C ? T - t : (uint32_t)C;
        const NSUInteger o1 = C * n * 4, o2 = 2 * o1;
        e_mm(d, enc, &d->fc, d->tapb, (row + t) * rb, d->ctx, 0, n, tn);
        e_rms(d, enc, d->ctx, 0, d->enc_norm, d->ctx, o1, d->ctx, o2, tn);
        for (uint32_t i = 0; i < d->n_layer; i++) {
            const uint32_t wl = layer_W(d, i);
            const uint32_t ts = T > wl ? T - wl : 0;
            if (t + tn <= ts) continue;
            const uint32_t skip = t < ts ? ts - t : 0;
            const uint32_t tl = tn - skip;
            const bool rope = !(d->no_rope >> i & 1);
            e_mm(d, enc, &d->L[i].k, d->ctx, o1 + (NSUInteger)skip * n * 4, d->ctx, 0, kvd, tl);
            e_qk(d, enc, d->ctx, 0, d->L[i].has_k_norm ? &d->L[i].k_norm : NULL, rope, d->kr, (int)i, 0, pos + t + skip, tl);
            e_mm(d, enc, &d->L[i].v, d->ctx, o1 + (NSUInteger)skip * n * 4, d->ctx, 0, kvd, tl);
            e_qk(d, enc, d->ctx, 0, NULL, false, d->vr, (int)i, 0, pos + t + skip, tl);
        }
    }
}

void df_draft(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t pos, uint32_t T) {
    const uint32_t n = d->n, kvd = d->nkv * d->hd;
    d->last_pos = pos;
    if (T > d->block) T = d->block;
    if (!d->in_vram) {
        [enc setComputePipelineState:d->ps[K_COPY]];   // embeddings into VRAM
        BUF(d->embd, 0, 0); BUF(d->h, 0, 1);
        [enc dispatchThreads:sz((NSUInteger)n / 4 * T, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
    }
    if (d->has_mask_embd) {
        if (d->has_tok_norm) e_rms(d, enc, d->h, 0, d->tok_norm, d->h, 0, d->p, 0, 1);
        if (T > 1) {
            [enc setComputePipelineState:d->ps[K_COPY]];
            BUF(d->wt, d->mask_embd, 0); BUF(d->h, (NSUInteger)n * 4, 1);
            [enc dispatchThreads:sz((NSUInteger)n / 4 * (T - 1), 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
        }
    } else if (d->has_tok_norm) {
        e_rms(d, enc, d->h, 0, d->tok_norm, d->h, 0, d->p, 0, T);
    }
    const bool no_conv = d->v1 || d->dspark;
    for (uint32_t i = 0; i < d->n_layer; i++) {
        const df_layer *L = &d->L[i];
        const uint32_t wl = layer_W(d, i);
        const bool is_swa = (d->swa_mask >> i & 1) != 0;
        const bool rope = !(d->no_rope >> i & 1);
        const uint32_t have = d->next == pos ? pos - (is_swa ? d->first : d->first_full) : 0;
        e_rms(d, enc, d->h, 0, L->attn_norm, d->a, 0, d->p, 0, T);
        if (!no_conv) e_mv(d, enc, &L->ap, d->p, d->dyn, L->ap.m.n_out, T);
        e_conv(d, enc, d->a, L->attn_conv, 0, T);
        e_mv(d, enc, &L->q, d->p, d->y, d->qd, T);
        e_qk(d, enc, d->y, 0, L->has_q_norm ? &L->q_norm : NULL, rope, d->q, -1, 0, pos, T);
        e_mv(d, enc, &L->k, d->p, d->y, kvd, T);
        e_qk(d, enc, d->y, 0, L->has_k_norm ? &L->k_norm : NULL, rope, d->kr, (int)i, wl, pos, T);
        e_mv(d, enc, &L->v, d->p, d->y, kvd, T);
        e_qk(d, enc, d->y, 0, NULL, false, d->vr, (int)i, wl, pos, T);
        df_args a = args(d, T);
        a.pos0 = pos;
        a.W = wl;
        a.n = d->qd;
        const bool ctx_all = !is_swa || d->block_uniform;
        a.add = (!(d->causal >> i & 1) ? 1u : 0u) | (ctx_all ? 2u : 0u);
        a.nctx = have < wl - 1 ? have : wl - 1;
        // segments of about 64 keys, 4 .. DF_SEGS a head: a short window gains nothing from more
        a.side = (a.nctx + T) / 64;
        a.side = a.side < 4 ? 4 : a.side > DF_SEGS ? DF_SEGS : a.side;
        [enc setComputePipelineState:d->ps[T <= 4 ? K_ATTN4 : K_ATTN8]];
        BUF(d->q, 0, 0); BUF(d->kr, d->ring_off[i], 1); BUF(d->vr, d->ring_off[i], 2); BUF(d->part, 0, 3); ARGS(a, 4);
        [enc dispatchThreadgroups:sz(d->nh, a.side, (T + 7) / 8) threadsPerThreadgroup:sz(32, 1, 1)];
        d->packed = false; [enc setComputePipelineState:d->ps[T <= 4 ? K_MERGE4 : K_MERGE8]];
        BUF(d->part, 0, 0); BUF(d->p, 0, 1); ARGS(a, 2);
        [enc dispatchThreadgroups:sz(d->nh, (T + 7) / 8, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        e_mv(d, enc, &L->o, d->p, d->a, n, T);
        e_conv(d, enc, d->a, L->attn_conv, 1, T);
        e_rms(d, enc, d->h, 0, L->ffn_norm, d->a, 0, d->p, 0, T);
        if (!no_conv) e_mv(d, enc, &L->fp, d->p, d->dyn, L->fp.m.n_out, T);
        e_conv(d, enc, d->a, L->ffn_conv, 0, T);
        e_mv(d, enc, &L->gate, d->p, d->y, d->n_ff, T);
        e_mv(d, enc, &L->up, d->p, d->z, d->n_ff, T);
        a = args(d, T);
        a.n = a.xs = d->n_ff;
        a.side = 1;
        d->packed = false; [enc setComputePipelineState:d->ps[K_PACK]];
        BUF(d->y, 0, 0); BUF(d->z, 0, 1); BUF(d->p, 0, 2); ARGS(a, 3);
        [enc dispatchThreads:sz(d->n_ff / 4, T, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        e_mv(d, enc, &L->down, d->p, d->a, n, T);
        e_conv(d, enc, d->a, L->ffn_conv, 1, T);
    }
    e_rms(d, enc, d->h, 0, d->out_norm, d->hid, 0, d->p, 0, T);
    if (!no_conv) e_mv(d, enc, &d->gate, d->p, d->gsel, d->rank, T);
}

bool df_head(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger off, uint32_t type, uint64_t row_bytes, uint32_t T) {
    const uint32_t t0 = type - 200;   // sengine.metal's repacked types share the genx row layout
    gx_layout l;
    if (type < 200 || t0 >= 64 || !gx_layout_of(t0, d->n, &l) || l.row_bytes != row_bytes || (d->mv[t0] == nil && !df_mv_ps(d, t0))) return false;
    const uint32_t rows = d->dspark && d->sample_from_anchor ? T : T - 1;
    const NSUInteger ho = d->dspark && d->sample_from_anchor ? 0 : (NSUInteger)d->n * 4;
    df_args a = args(d, rows);
    d->packed = false; [enc setComputePipelineState:d->ps[K_PACK]];
    BUF(d->hid, ho, 0); BUF(d->hid, 0, 1); BUF(d->p, 0, 2); ARGS(a, 3);
    [enc dispatchThreads:sz(d->n / 4, rows, 1) threadsPerThreadgroup:sz(64, 1, 1)];
    const df_w h = { t0, off, { d->n, d->n_vocab, 0, 0, 0, l.row_bytes, l.off_b, l.off_s, l.off_d, 0 } };
    e_mvb(d, enc, &h, w, d->p, d->logits, d->n_vocab, rows);
    return true;
}

void df_top(df_model *d, id<MTLComputeCommandEncoder> enc, uint32_t T) {
    if (d->dspark) {
        const uint32_t nd = d->sample_from_anchor ? T : (T > 0 ? T - 1 : 0);
        const uint32_t R = d->rank, n = d->n;
        const uint32_t n_in = d->is_rnn ? ((d->has_f_rnn ? 2 * n : n) + 2 * R) : R;
        const uint32_t frnn_row = d->last_pos > 0 ? (d->last_pos - 1) % DF_FRNN_ROWS : 0;
        const uint32_t flags = (d->is_rnn ? 1u : 0u) | (d->has_f_rnn ? 2u : 0u) |
                               (d->has_w2_b ? 4u : 0u) | (d->has_conf ? 8u : 0u) |
                               (d->has_conf_b ? 16u : 0u);
        const float cap = d->has_f_rnn ? d->cap : 0.0f;
        const uint32_t nb = (d->lim + 2047) / 2048;
        for (uint32_t s = 0; s < nd; s++) {
            const uint32_t blk_row = (d->sample_from_anchor ? 0 : 1) + s;
            const df_mk_args ma = { n, R, d->n_vocab, d->lim, s, blk_row, frnn_row, flags, cap };
            [enc setComputePipelineState:d->ps[K_MK_PREP]];
            BUF(d->wt, d->mw1, 0); BUF(d->m_state, 0, 1); BUF(d->hid, 0, 2);
            BUF(d->frnn != nil ? d->frnn : d->hid, 0, 3); BUF(d->m_prev, 0, 4);
            BUF(d->m_vec, 0, 5); BUF(d->p, 0, 6); ARGS(ma, 7);
            [enc dispatchThreads:sz(n_in / 4, 1, 1) threadsPerThreadgroup:sz(64, 1, 1)];
            if (d->is_rnn) {
                d->packed = false;
                e_mv(d, enc, &d->m_joint, d->p, d->y, 3 * R, 1);
                [enc setComputePipelineState:d->ps[K_MK_ACT]];
                BUF(d->y, 0, 0); BUF(d->wt, d->m_joint_b, 1); BUF(d->m_state, 0, 2);
                BUF(d->m_vec, 0, 3); BUF(d->p, 0, 4); ARGS(ma, 5);
                [enc dispatchThreads:sz(R / 4, 1, 1) threadsPerThreadgroup:sz(64, 1, 1)];
            }
            d->packed = false;
            e_mv(d, enc, &d->mw2, d->p, d->m_bias, d->lim, 1);
            [enc setComputePipelineState:d->ps[K_MK_BEST]];
            BUF(d->logits, (NSUInteger)s * d->n_vocab * 4, 0); BUF(d->m_bias, 0, 1);
            BUF(d->wt, d->has_w2_b ? d->mw2_b : 0, 2); BUF(d->m_part, 0, 3); ARGS(ma, 4);
            [enc dispatchThreadgroups:sz(nb, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
            [enc setComputePipelineState:d->ps[K_MK_PICK]];
            BUF(d->m_part, 0, 0); BUF(d->wt, d->has_conf ? d->m_conf_w : 0, 1);
            BUF(d->wt, d->has_conf_b ? d->m_conf_b : 0, 2); BUF(d->hid, 0, 3);
            BUF(d->m_vec, 0, 4); BUF(d->m_prev, 0, 5); BUF(d->m_out, 0, 6); ARGS(ma, 7);
            [enc dispatchThreadgroups:sz(1, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        }
        return;
    }
    const uint32_t a[2] = { d->lim, d->n_vocab };
    [enc setComputePipelineState:d->ps[K_TOP]];
    BUF(d->logits, 0, 0); BUF(d->cand, 0, 1); ARGS(a, 2);
    [enc dispatchThreadgroups:sz((d->lim + 2047) / 2048, T - 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
}

typedef struct { float v, v2; uint32_t id, pad; } df_two;
size_t df_best_bytes(uint32_t n_vocab) { return (size_t)(n_vocab + 2047) / 2048 * sizeof(df_two); }
void df_best(df_model *d, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> logits, id<MTLBuffer> out, uint32_t T) {
    const uint32_t a[2] = { d->n_vocab, d->n_vocab };
    [enc setComputePipelineState:d->ps[K_BEST]];
    BUF(logits, 0, 0); BUF(out, 0, 1); ARGS(a, 2);
    [enc dispatchThreadgroups:sz((d->n_vocab + 2047) / 2048, T, 1) threadsPerThreadgroup:sz(256, 1, 1)];
}
uint32_t df_best_of(const df_model *d, id<MTLBuffer> out, uint32_t row, float *gap) {
    const uint32_t nb = (d->n_vocab + 2047) / 2048;
    const df_two *c = (const df_two *)out.contents + (size_t)row * nb;
    uint32_t b = 0;
    for (uint32_t i = 1; i < nb; i++) if (c[i].v > c[b].v) b = i;
    float second = c[b].v2;
    for (uint32_t i = 0; i < nb; i++) if (i != b && c[i].v > second) second = c[i].v;
    *gap = c[b].v - second;
    return c[b].id;
}

// The selector scores a candidate by its logit plus <successor, predecessor of
// the token before it * gate>. The walk is greedy, so only the rows on its path
// are read: the tables stay in the file mapping.
static bool df_row_fast(const uint8_t *p, uint32_t type, uint64_t rb, uint32_t n_vocab, uint32_t rank, uint32_t id, float *out) {
    return p != NULL && id < n_vocab && sg_dequant_row(type, p + (uint64_t)id * rb, out, rank);
}
bool df_pick(df_model *d, uint32_t last, uint32_t T, uint32_t *out, float *prob) {
    if (d->dspark) {
        const uint32_t nd = d->sample_from_anchor ? T : (T > 0 ? T - 1 : 0);
        const df_mk_out *mo = (const df_mk_out *)d->m_out.contents;
        for (uint32_t s = 0; s < nd; s++) {
            out[s] = mo[s].id;
            if (prob != NULL) prob[s] = mo[s].prob;
        }
        return true;
    }
    const uint32_t nb = (d->lim + 2047) / 2048, K = d->top_k, R = d->rank;
    const df_cand *all = (const df_cand *)d->cand.contents;
    const float *gate = (const float *)d->gsel.contents;
    float pr[1024], su[1024];
    if (R > 1024) return false;
    for (uint32_t t = 1; t < T; t++) {
        df_cand top[16];
        uint32_t m = 0;
        for (uint32_t i = 0; i < nb * 16; i++) {
            const df_cand c = all[(size_t)(t - 1) * nb * 16 + i];
            if (m == K && !(c.v > top[K - 1].v)) continue;
            uint32_t j = m < K ? m++ : K - 1;
            for (; j > 0 && top[j - 1].v < c.v; j--) top[j] = top[j - 1];
            top[j] = c;
        }
        if (!d->v1 && !df_row_fast(d->prev_data, d->prev->type, d->prev_rb, d->n_vocab, R, last, pr)) return false;
        const float *gt = gate + (size_t)t * R;
        for (uint32_t r = 0; r < R; r++) pr[r] *= gt[r];
        float s[16], z = 0.0f;
        uint32_t best = 0;
        for (uint32_t j = 0; j < m; j++) {
            if (!d->v1 && !df_row_fast(d->succ_data, d->succ->type, d->succ_rb, d->n_vocab, R, top[j].id, su)) return false;
            s[j] = (d->cap > 0.0f ? d->cap * tanhf(top[j].v / d->cap) : top[j].v) + (d->v1 ? 0.0f : sg_dot(pr, su, R));
            if (s[j] > s[best]) best = j;
        }
        for (uint32_t j = 0; j < m; j++) z += expf(s[j] - s[best]);
        last = out[t - 1] = top[best].id;
        if (prob != NULL) prob[t - 1] = 1.0f / z;
    }
    return true;
}
