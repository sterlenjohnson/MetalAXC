// CPU reference forward pass. See forward.h.

#include "forward.h"
#include "cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The fused hc_*_down_inject tensor is [hc_dim, hc_lr + hc]. The tensor name
// says down first, inject last; if generation proves incoherent, swap these.
#define HC_DOWN_ROW0   0u
#define HC_INJECT_ROW0(h) ((h)->n_hc_lr)

// Persistent per-layer state, allocated on first use.
typedef struct {
    bool   ready;
    float *conv_w;     // [4 * ssm_conv_dim]
    float *a;          // [n_v_heads]
    float *dt;         // [n_v_heads]
    float *norm;       // [n_state]
    float *conv_state; // [conv_dim * 3]  (channel-major: [c*3 + t], oldest first)
    float *ssm_state;  // [n_state * n_state * n_v_heads]  rows transposed
} sg_layer_state;

// Reference context window for the attention cache.
#define SG_REF_CTX 8192

// Persistent per-layer attention state, allocated on first use.
typedef struct {
    bool   ready;
    float *k;         // [SG_REF_CTX * kv_dim]
    float *v;         // [SG_REF_CTX * kv_dim]
    float *idx_raw;   // [SG_REF_CTX * idx_dim]
    float *idx_pool;  // [SG_REF_CTX / ratio + 1][idx_dim]
    float *q_norm;    // [head_dim]
    float *k_norm;    // [head_dim]
    float *iq_norm;   // [idx_dim]
    float *ik_norm;   // [idx_dim]
} sg_attn_state;

struct sg_forward {
    sg_model *m;

    float *xn;      // [n_embd_out]  grouped-normed streams
    float *gate;    // [n_embd_out]  up-projection gate
    float *lo;      // [n_hc_lr]     low-rank bottleneck
    float *w;       // [n_embd_out]  norm gammas
    float *res;     // [n_embd_out]  residual streams
    float *embd;    // [n_embd]
    float *mixed;   // [n_embd]
    float *inject;  // [n_hc]

    // SSM scratch
    float *qkvz;    // [conv_dim + n_value]   fused qkv | z
    float *ba;      // [2 * n_v_heads]        fused beta | alpha
    float *gates;   // [2 * n_v_heads]        beta (sigmoided) | g
    float *conv;    // [conv_dim]
    float *q;       // [n_key]
    float *k;       // [n_key]
    float *v;       // [n_value]
    float *attn;    // [n_value]
    float *normed;  // [n_value]
    float *tmp;     // [n_value]
    float *delta;   // [n_state]
    float *out;     // [n_embd]

    // MoE scratch
    float    *logits;    // [n_expert]
    uint32_t *topk;      // [n_expert_used]
    float    *topk_p;    // [n_expert_used]
    float    *moe_out;   // [n_embd]
    float    *h1;        // [max ff]
    float    *h2;        // [max ff]
    float    *shexp_w;   // [n_embd] shared-expert gate vector

    // attention scratch
    float    *qfull;     // [n_head * 2 * head_k]  fused q | gate
    float    *knew;      // [n_head_kv * head_k]
    float    *vnew;      // [n_head_kv * head_v]
    float    *qn;        // [n_head * head_k]     normed q
    float    *kn;        // [n_head_kv * head_k]  normed k
    float    *gatev;     // [n_head * head_v]
    float    *aout;      // [n_head * head_v]
    float    *scores;    // [SG_REF_CTX]
    bool     *sel;       // [SG_REF_CTX]
    uint32_t *sel_idx;   // [SG_REF_CTX]
    uint32_t *sel_pool;  // [indexer_top_k]
    float    *pool_score;// [SG_REF_CTX + 1]
    float    *idx_q;     // [indexer_n_head * idx_dim]
    float    *idx_raw;   // [idx_dim]
    float    *pooled_new; // [idx_dim]

    // PLE scratch
    float    *ple_emb;      // [ple_n_heads * ple_head_dim]
    float    *ple_key;      // [n_embd_out]
    float    *ple_val;      // [n_embd]
    float    *ple_q;        // [n_embd_out]
    float    *ple_gated;    // [n_embd_out]
    float    *ple_norm_k;   // [n_embd_out]
    float    *ple_norm_q;   // [n_embd_out]
    float    *ple_norm_c;   // [n_embd_out]
    float    *ple_conv_w;   // [4 * n_embd_out]
    float    *ple_hist;     // [(ple_conv_kernel-1) * ple_ngram * n_embd_out]
    float    *ple_conv;     // [n_embd_out]
    float    *ple_s;        // [n_hc]
    int64_t   prev_tok[8];   // token history, oldest first

    float    *final;        // [n_embd] final HC head output
    float    *out_logits;   // [n_vocab]

    sg_layer_state layer[SG_MAX_LAYERS];
    sg_attn_state  attn_state[SG_MAX_LAYERS];
};

static bool alloc_f32(float **p, size_t n) {
    *p = calloc(n ? n : 1, sizeof(float));
    return *p != NULL;
}

static bool trace_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("SG_TRACE") != NULL;
    return on != 0;
}

static size_t ple_hist_slots(const sg_hparams *h) {
    if (h->ple_conv_kernel > 1 && h->ple_ngram > 0) {
        return (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram;
    }
    return 1;
}

static void trace_vec(const char *name, const float *x, uint32_t n);

sg_forward *sg_forward_init(sg_model *m, char *err, size_t errlen) {
    const sg_hparams *h = &m->hp;
    sg_forward *f = calloc(1, sizeof(*f));
    if (f == NULL) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    f->m = m;
    for (uint32_t i = 0; i < 8; i++) {
        f->prev_tok[i] = -1;
    }
    bool ok =
        alloc_f32(&f->xn, h->n_embd_out) &&
        alloc_f32(&f->gate, h->n_embd_out) &&
        alloc_f32(&f->lo, h->n_hc_lr) &&
        alloc_f32(&f->w, h->n_embd_out) &&
        alloc_f32(&f->res, h->n_embd_out) &&
        alloc_f32(&f->embd, h->n_embd) &&
        alloc_f32(&f->mixed, h->n_embd) &&
        alloc_f32(&f->inject, h->n_hc) &&
        alloc_f32(&f->qkvz, h->ssm_conv_dim + h->ssm_d_value) &&
        alloc_f32(&f->ba, 2 * h->ssm_dt_rank) &&
        alloc_f32(&f->gates, 2 * h->ssm_dt_rank) &&
        alloc_f32(&f->conv, h->ssm_conv_dim) &&
        alloc_f32(&f->q, h->ssm_d_key) &&
        alloc_f32(&f->k, h->ssm_d_key) &&
        alloc_f32(&f->v, h->ssm_d_value) &&
        alloc_f32(&f->attn, h->ssm_d_value) &&
        alloc_f32(&f->normed, h->ssm_d_value) &&
        alloc_f32(&f->tmp, h->ssm_d_value) &&
        alloc_f32(&f->delta, h->ssm_d_state) &&
        alloc_f32(&f->out, h->n_embd) &&
        alloc_f32(&f->logits, h->n_expert) &&
        alloc_f32(&f->topk_p, h->n_expert_used) &&
        alloc_f32(&f->moe_out, h->n_embd) &&
        alloc_f32(&f->h1, h->n_ff_exp > h->n_ff_shexp ? h->n_ff_exp : h->n_ff_shexp) &&
        alloc_f32(&f->h2, h->n_ff_exp > h->n_ff_shexp ? h->n_ff_exp : h->n_ff_shexp) &&
        alloc_f32(&f->shexp_w, h->n_embd) &&
        alloc_f32(&f->qfull, h->n_head * 2 * h->n_embd_head_k) &&
        alloc_f32(&f->knew, h->n_head_kv * h->n_embd_head_k) &&
        alloc_f32(&f->vnew, h->n_head_kv * h->n_embd_head_v) &&
        alloc_f32(&f->qn, h->n_head * h->n_embd_head_k) &&
        alloc_f32(&f->kn, h->n_head_kv * h->n_embd_head_k) &&
        alloc_f32(&f->gatev, h->n_head * h->n_embd_head_v) &&
        alloc_f32(&f->aout, h->n_head * h->n_embd_head_v) &&
        alloc_f32(&f->scores, SG_REF_CTX) &&
        alloc_f32(&f->pool_score, SG_REF_CTX + 1) &&
        alloc_f32(&f->idx_q, h->indexer_n_head * h->indexer_head_size) &&
        alloc_f32(&f->idx_raw, h->indexer_head_size) &&
        alloc_f32(&f->pooled_new, h->indexer_head_size) &&
        alloc_f32(&f->ple_emb, (h->ple_n_heads ? h->ple_n_heads : 1) * (h->ple_head_dim ? h->ple_head_dim : 1)) &&
        alloc_f32(&f->ple_key, h->n_embd_out) &&
        alloc_f32(&f->ple_val, h->n_embd) &&
        alloc_f32(&f->ple_q, h->n_embd_out) &&
        alloc_f32(&f->ple_gated, h->n_embd_out) &&
        alloc_f32(&f->ple_norm_k, h->n_embd_out) &&
        alloc_f32(&f->ple_norm_q, h->n_embd_out) &&
        alloc_f32(&f->ple_norm_c, h->n_embd_out) &&
        alloc_f32(&f->ple_conv_w, (size_t)(h->ple_conv_kernel ? h->ple_conv_kernel : 4) * h->n_embd_out) &&
        alloc_f32(&f->ple_hist, ple_hist_slots(h) * h->n_embd_out) &&
        alloc_f32(&f->ple_conv, h->n_embd_out) &&
        alloc_f32(&f->ple_s, h->n_hc) &&
        alloc_f32(&f->final, h->n_embd) &&
        alloc_f32(&f->out_logits, h->n_vocab);
    f->topk     = calloc(h->n_expert_used ? h->n_expert_used : 1, sizeof(uint32_t));
    f->sel      = calloc(SG_REF_CTX, sizeof(bool));
    f->sel_idx  = calloc(SG_REF_CTX, sizeof(uint32_t));
    f->sel_pool = calloc(h->indexer_top_k ? h->indexer_top_k : 1, sizeof(uint32_t));
    ok = ok && f->topk != NULL && f->sel != NULL && f->sel_idx != NULL && f->sel_pool != NULL;
    if (!ok) {
        snprintf(err, errlen, "out of memory");
        sg_forward_free(f);
        return NULL;
    }
    return f;
}

void sg_forward_free(sg_forward *f) {
    if (f == NULL) return;
    for (uint32_t i = 0; i < SG_MAX_LAYERS; i++) {
        free(f->layer[i].conv_w);
        free(f->layer[i].a);
        free(f->layer[i].dt);
        free(f->layer[i].norm);
        free(f->layer[i].conv_state);
        free(f->layer[i].ssm_state);
        free(f->attn_state[i].k);
        free(f->attn_state[i].v);
        free(f->attn_state[i].idx_raw);
        free(f->attn_state[i].idx_pool);
        free(f->attn_state[i].q_norm);
        free(f->attn_state[i].k_norm);
        free(f->attn_state[i].iq_norm);
        free(f->attn_state[i].ik_norm);
    }
    free(f->xn);
    free(f->gate);
    free(f->lo);
    free(f->w);
    free(f->res);
    free(f->embd);
    free(f->mixed);
    free(f->inject);
    free(f->qkvz);
    free(f->ba);
    free(f->gates);
    free(f->conv);
    free(f->q);
    free(f->k);
    free(f->v);
    free(f->attn);
    free(f->normed);
    free(f->tmp);
    free(f->delta);
    free(f->out);
    free(f->logits);
    free(f->topk);
    free(f->topk_p);
    free(f->moe_out);
    free(f->h1);
    free(f->h2);
    free(f->shexp_w);
    free(f->qfull);
    free(f->knew);
    free(f->vnew);
    free(f->qn);
    free(f->kn);
    free(f->gatev);
    free(f->aout);
    free(f->scores);
    free(f->sel);
    free(f->sel_idx);
    free(f->sel_pool);
    free(f->pool_score);
    free(f->idx_q);
    free(f->idx_raw);
    free(f->pooled_new);
    free(f->ple_emb);
    free(f->ple_key);
    free(f->ple_val);
    free(f->ple_q);
    free(f->ple_gated);
    free(f->ple_norm_k);
    free(f->ple_norm_q);
    free(f->ple_norm_c);
    free(f->ple_conv_w);
    free(f->ple_hist);
    free(f->ple_conv);
    free(f->ple_s);
    free(f->final);
    free(f->out_logits);
    free(f);
}

// ---- hyper-connections ---------------------------------------------------

static bool hc_mix_tensors(sg_forward *f, const sg_gguf_tensor_info *tn,
                           const sg_gguf_tensor_info *td, const sg_gguf_tensor_info *tu,
                           uint32_t down_row0, const float *x, float *mixed, float *inject);

bool sg_hc_mix(sg_forward *f, uint32_t il, const char *kind,
               const float *x, float *mixed, float *inject) {
    const sg_gguf_tensor_info *tn = sg_model_findf(f->m, "blk.%u.%s_norm.weight", il, kind);
    const sg_gguf_tensor_info *td = sg_model_findf(f->m, "blk.%u.%s_down_inject.weight", il, kind);
    const sg_gguf_tensor_info *tu = sg_model_findf(f->m, "blk.%u.%s_up.weight", il, kind);
    if (tn == NULL || td == NULL || tu == NULL) {
        return false;
    }
    return hc_mix_tensors(f, tn, td, tu, HC_DOWN_ROW0, x, mixed, inject);
}

static bool hc_mix_tensors(sg_forward *f, const sg_gguf_tensor_info *tn,
                           const sg_gguf_tensor_info *td, const sg_gguf_tensor_info *tu,
                           uint32_t down_row0, const float *x, float *mixed, float *inject) {
    const sg_hparams *h = &f->m->hp;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, lr = h->n_hc_lr;
    if (!sg_model_vector(f->m, tn, f->w)) {
        return false;
    }
    sg_grouped_rmsnorm(f->xn, x, f->w, n, hc, h->eps);

    sg_matrix down, inject_m, up;
    if (!sg_model_matrix_at(f->m, td, down_row0, lr, &down) ||
        !sg_model_matrix_at(f->m, tu, 0, hcd, &up)) {
        return false;
    }
    if (inject != NULL && !sg_model_matrix_at(f->m, td, HC_INJECT_ROW0(h), hc, &inject_m)) {
        return false;
    }

    if (!sg_mv(&down, f->xn, f->lo)) {
        return false;
    }
    sg_scale(f->lo, 1.0f / (float)hc, lr);
    sg_silu(f->lo, lr);
    trace_vec("lo_silu", f->lo, lr);

    if (!sg_mv(&up, f->lo, f->gate)) {
        return false;
    }
    trace_vec("hc_gate", f->gate, hcd);
    trace_vec("hc_norm", f->xn, hcd);

    // mixed = mean over streams of xn * sigmoid(gate)
    for (uint32_t j = 0; j < n; j++) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; s++) {
            const uint32_t i = j + s * n;
            acc += f->xn[i] * (1.0f / (1.0f + expf(-f->gate[i])));
        }
        mixed[j] = acc / (float)hc;
    }
    trace_vec("hc_mixed", mixed, n);

    if (inject != NULL && !sg_mv(&inject_m, f->xn, inject)) {
        return false;
    }
    if (inject != NULL && trace_on()) {
        trace_vec("hc_inject", inject, hc);
        // fused-split check: evaluate the other candidate slice too
        sg_matrix alt;
        const uint32_t alt_row0 = HC_INJECT_ROW0(h) == 0 ? h->n_hc_lr : 0;
        if (sg_model_matrix_at(f->m, td, alt_row0, hc, &alt) && sg_mv(&alt, f->xn, f->tmp)) {
            trace_vec("hc_inject_alt", f->tmp, hc);
        }
    }
    return true;
}

void sg_hc_combine(const sg_forward *f, float *res_hc, const float *block_out,
                   const float *inject) {
    const sg_hparams *h = &f->m->hp;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    for (uint32_t s = 0; s < hc; s++) {
        const float w = 2.0f / (1.0f + expf(-inject[s] / (float)hc));
        for (uint32_t j = 0; j < n; j++) {
            res_hc[j + (size_t)s * n] += block_out[j] * w;
        }
    }
}

// ---- trace ---------------------------------------------------------------

// SG_TRACE=1 prints component RMS to stderr in the same spirit as the
// upstream oracle dump.
static void trace_vec(const char *name, const float *x, uint32_t n) {
    if (!trace_on()) return;
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) s += (double)x[i] * x[i];
    fprintf(stderr, "TRACE %-24s n=%-5u rms=%.6g v0=%.4g v1=%.4g v2=%.4g v3=%.4g\n",
            name, n, sqrt(s / n), (double)x[0], (double)x[1], (double)x[2], (double)x[3]);
    if (strcmp(name, "lo_silu") == 0 || strcmp(name, "hc_mixed") == 0 || strcmp(name, "hc_gate") == 0 ||
        strcmp(name, "qkv_mixed") == 0 || strcmp(name, "res_after_ffn") == 0 ||
        strcmp(name, "ple_emb") == 0 || strcmp(name, "Qcur") == 0 || strcmp(name, "Kcur") == 0 ||
        strcmp(name, "Vcur") == 0 || strcmp(name, "kqv") == 0 || strcmp(name, "attn_gated") == 0 ||
        strcmp(name, "gate_sigmoid") == 0) {
        fprintf(stderr, "FULL %s", name);
        for (uint32_t i = 0; i < n; i++) fprintf(stderr, " %.9g", (double)x[i]);
        fprintf(stderr, "\n");
    }
}

// ---- SSM (GDN) token mixer ----------------------------------------------

static bool layer_ssm_state(sg_forward *f, uint32_t il) {
    sg_layer_state *ls = &f->layer[il];
    if (ls->ready) {
        return true;
    }
    const sg_hparams *h = &f->m->hp;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank, conv_dim = h->ssm_conv_dim;

    if (!alloc_f32(&ls->conv_w, (size_t)4 * conv_dim) ||
        !alloc_f32(&ls->a, n_v) ||
        !alloc_f32(&ls->dt, n_v) ||
        !alloc_f32(&ls->norm, head) ||
        !alloc_f32(&ls->conv_state, (size_t)3 * conv_dim) ||
        !alloc_f32(&ls->ssm_state, (size_t)head * head * n_v)) {
        return false;
    }
    if (!sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ssm_conv1d.weight", il), ls->conv_w) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ssm_a", il), ls->a) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ssm_dt.bias", il), ls->dt) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ssm_norm.weight", il), ls->norm)) {
        return false;
    }
    ls->ready = true;
    return true;
}

bool sg_ssm_layer(sg_forward *f, uint32_t il) {
    const sg_hparams *h = &f->m->hp;
    if (il >= h->n_layer_all || !h->is_recr[il] || !layer_ssm_state(f, il)) {
        return false;
    }
    sg_layer_state *ls = &f->layer[il];
    const uint32_t head = h->ssm_d_state;
    const uint32_t n_v = h->ssm_dt_rank;      // value heads
    const uint32_t n_k = h->ssm_n_group;       // key heads
    const uint32_t key_dim = h->ssm_d_key;
    const uint32_t value_dim = h->ssm_d_value;
    const uint32_t conv_dim = h->ssm_conv_dim;

    // fused qkv | z
    sg_matrix wqkv;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.attn_qkv_gate.weight", il),
                            0, conv_dim + value_dim, &wqkv) ||
        !sg_mv(&wqkv, f->mixed, f->qkvz)) {
        return false;
    }
    const float *z = f->qkvz + conv_dim;
    trace_vec("qkv_mixed", f->qkvz, conv_dim);
    trace_vec("z", z, value_dim);

    // fused beta | alpha, then the gate math
    sg_matrix wba;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ssm_beta_alpha.weight", il),
                            0, 2 * n_v, &wba) ||
        !sg_mv(&wba, f->mixed, f->ba)) {
        return false;
    }
    for (uint32_t hh = 0; hh < n_v; hh++) {
        f->gates[hh]        = 1.0f / (1.0f + expf(-f->ba[hh]));
        const float x       = f->ba[n_v + hh] + ls->dt[hh];
        const float sp      = x > 20.0f ? x : log1pf(expf(x));
        f->gates[n_v + hh]   = ls->a[hh] * sp;
    }

    // causal conv (kernel 4) with the rolling history, then SiLU
    const float *x = f->qkvz;
    for (uint32_t c = 0; c < conv_dim; c++) {
        const float *wc = ls->conv_w + (size_t)c * 4;
        float *hist = ls->conv_state + (size_t)c * 3;
        const float acc = wc[0] * hist[0] + wc[1] * hist[1] + wc[2] * hist[2] + wc[3] * x[c];
        hist[0] = hist[1];
        hist[1] = hist[2];
        hist[2] = x[c];
        f->conv[c] = acc;
    }
    sg_silu(f->conv, conv_dim);
    trace_vec("conv_silu", f->conv, conv_dim);

    memcpy(f->q, f->conv,                   (size_t)key_dim * sizeof(float));
    memcpy(f->k, f->conv + key_dim,         (size_t)key_dim * sizeof(float));
    memcpy(f->v, f->conv + 2 * key_dim,     (size_t)value_dim * sizeof(float));

    for (uint32_t hh = 0; hh < n_k; hh++) {
        sg_l2norm(f->q + (size_t)hh * head, f->q + (size_t)hh * head, head, h->eps);
        sg_l2norm(f->k + (size_t)hh * head, f->k + (size_t)hh * head, head, h->eps);
    }

    // gated delta rule; state rows are transposed so each row is contiguous
    const float scale = 1.0f / sqrtf((float)head);
    for (uint32_t hh = 0; hh < n_v; hh++) {
        float *M = ls->ssm_state + (size_t)hh * head * head;
        const float *kd = f->k + (size_t)(hh % n_k) * head;
        const float *qd = f->q + (size_t)(hh % n_k) * head;
        const float *vd = f->v + (size_t)hh * head;
        const float decay = expf(f->gates[n_v + hh]);
        const float beta  = f->gates[hh];

        for (size_t i = 0; i < (size_t)head * head; i++) {
            M[i] *= decay;
        }
        for (uint32_t j = 0; j < head; j++) {
            const float s = sg_dot(M + (size_t)j * head, kd, head);
            f->delta[j] = (vd[j] - s) * beta;
        }
        for (uint32_t j = 0; j < head; j++) {
            sg_axpy(M + (size_t)j * head, kd, f->delta[j], head);
        }
        for (uint32_t j = 0; j < head; j++) {
            f->attn[(size_t)hh * head + j] = sg_dot(M + (size_t)j * head, qd, head) * scale;
        }
    }
    trace_vec("gdn_out", f->attn, value_dim);

    // gated norm per value head, then the output projection
    for (uint32_t hh = 0; hh < n_v; hh++) {
        sg_rmsnorm(f->tmp, f->attn + (size_t)hh * head, ls->norm, head, h->eps);
        for (uint32_t j = 0; j < head; j++) {
            const uint32_t i = hh * head + j;
            f->normed[i] = f->tmp[j] * (1.0f / (1.0f + expf(-z[i])));
        }
    }
    sg_matrix wo;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ssm_out.weight", il),
                            0, h->n_embd, &wo) ||
        !sg_mv(&wo, f->normed, f->out)) {
        return false;
    }
    memcpy(f->mixed, f->out, h->n_embd * sizeof(float));
    trace_vec("ssm_out", f->mixed, h->n_embd);
    return true;
}

// ---- MoE FFN -------------------------------------------------------------

bool sg_ffn_layer(sg_forward *f, uint32_t il) {
    const sg_hparams *h = &f->m->hp;
    const uint32_t n = h->n_embd, k = h->n_expert_used, ne = h->n_expert;

    sg_matrix w_in;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ffn_gate_inp.weight", il), 0, ne, &w_in) ||
        !sg_mv(&w_in, f->mixed, f->logits)) {
        return false;
    }

    // top-k by logit, then softmax over the selection
    for (uint32_t i = 0; i < k; i++) {
        uint32_t best = 0;
        float best_v = -INFINITY;
        for (uint32_t e = 0; e < ne; e++) {
            bool used = false;
            for (uint32_t j = 0; j < i; j++) {
                if (f->topk[j] == e) { used = true; break; }
            }
            if (!used && f->logits[e] > best_v) {
                best_v = f->logits[e];
                best = e;
            }
        }
        f->topk[i]   = best;
        f->topk_p[i] = best_v;
    }
    sg_softmax(f->topk_p, k);

    const sg_gguf_tensor_info *tg = sg_model_findf(f->m, "blk.%u.ffn_gate_exps.weight", il);
    const sg_gguf_tensor_info *tu = sg_model_findf(f->m, "blk.%u.ffn_up_exps.weight", il);
    const sg_gguf_tensor_info *td = sg_model_findf(f->m, "blk.%u.ffn_down_exps.weight", il);
    if (tg == NULL || tu == NULL || td == NULL) {
        return false;
    }

    memset(f->moe_out, 0, n * sizeof(float));
    for (uint32_t i = 0; i < k; i++) {
        const uint32_t e = f->topk[i];
        sg_matrix wg, wu, wd;
        if (!sg_model_matrix_at(f->m, tg, e * h->n_ff_exp, h->n_ff_exp, &wg) ||
            !sg_model_matrix_at(f->m, tu, e * h->n_ff_exp, h->n_ff_exp, &wu) ||
            !sg_model_matrix_at(f->m, td, e * n, n, &wd) ||
            !sg_mv(&wg, f->mixed, f->h1) ||
            !sg_mv(&wu, f->mixed, f->h2)) {
            return false;
        }
        sg_silu(f->h1, h->n_ff_exp);
        for (uint32_t j = 0; j < h->n_ff_exp; j++) {
            f->h1[j] *= f->h2[j];
        }
        if (!sg_mv(&wd, f->h1, f->out)) {
            return false;
        }
        sg_axpy(f->moe_out, f->out, f->topk_p[i], n);
    }

    // shared expert with its own sigmoid gate
    sg_matrix wsg, wsu, wsd;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ffn_gate_shexp.weight", il), 0, h->n_ff_shexp, &wsg) ||
        !sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ffn_up_shexp.weight", il), 0, h->n_ff_shexp, &wsu) ||
        !sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ffn_down_shexp.weight", il), 0, n, &wsd) ||
        !sg_mv(&wsg, f->mixed, f->h1) ||
        !sg_mv(&wsu, f->mixed, f->h2)) {
        return false;
    }
    sg_silu(f->h1, h->n_ff_shexp);
    for (uint32_t j = 0; j < h->n_ff_shexp; j++) {
        f->h1[j] *= f->h2[j];
    }
    if (!sg_mv(&wsd, f->h1, f->out) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ffn_gate_inp_shexp.weight", il), f->shexp_w)) {
        return false;
    }
    const float shared_gate = 1.0f / (1.0f + expf(-sg_dot(f->mixed, f->shexp_w, n)));
    sg_axpy(f->moe_out, f->out, shared_gate, n);

    memcpy(f->mixed, f->moe_out, n * sizeof(float));
    return true;
}

// ---- full attention (QSA) ------------------------------------------------

// NEOX rope: rotate pairs (p, p + n_rot/2) for the first n_rot dims of each
// head. For text all M-RoPE positions are equal, so the section split only
// picks which position each pair uses - and they are all the same.
static void rope_neox(float *x, uint32_t n_heads, uint32_t head_dim, uint32_t n_rot,
                      uint32_t pos, float freq_base) {
    const uint32_t half = n_rot / 2;
    for (uint32_t hh = 0; hh < n_heads; hh++) {
        float *xh = x + (size_t)hh * head_dim;
        for (uint32_t p = 0; p < half; p++) {
            const float theta = (float)pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = xh[p], x1 = xh[p + half];
            xh[p]        = x0 * c - x1 * s;
            xh[p + half] = x0 * s + x1 * c;
        }
    }
}

static bool layer_attn_state(sg_forward *f, uint32_t il) {
    sg_attn_state *as = &f->attn_state[il];
    if (as->ready) {
        return true;
    }
    const sg_hparams *h = &f->m->hp;
    const uint32_t hd = h->n_embd_head_k;
    const uint32_t kv_dim = h->n_head_kv * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[il] ? h->compress_ratio[il] : 1;
    const size_t n_pool = SG_REF_CTX / ratio + 1;

    if (!alloc_f32(&as->k, (size_t)SG_REF_CTX * kv_dim) ||
        !alloc_f32(&as->v, (size_t)SG_REF_CTX * kv_dim) ||
        !alloc_f32(&as->idx_raw, (size_t)SG_REF_CTX * idx_dim) ||
        !alloc_f32(&as->idx_pool, n_pool * idx_dim) ||
        !alloc_f32(&as->q_norm, hd) ||
        !alloc_f32(&as->k_norm, hd) ||
        !alloc_f32(&as->iq_norm, idx_dim) ||
        !alloc_f32(&as->ik_norm, idx_dim)) {
        return false;
    }
    if (!sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.attn_q_norm.weight", il), as->q_norm) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.attn_k_norm.weight", il), as->k_norm)) {
        return false;
    }
    if (h->compress_ratio[il] > 0) {
        if (!sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.indexer.q_norm.weight", il), as->iq_norm) ||
            !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.indexer.k_norm.weight", il), as->ik_norm)) {
            return false;
        }
    }
    as->ready = true;
    return true;
}

bool sg_attn_layer(sg_forward *f, uint32_t il, uint32_t pos) {
    const sg_hparams *h = &f->m->hp;
    if (pos >= SG_REF_CTX || !layer_attn_state(f, il)) {
        return false;
    }
    sg_attn_state *as = &f->attn_state[il];
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t kv_dim = nkv * hd, n_q = nh * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[il];
    const float scale = 1.0f / sqrtf((float)hd);

    // q | gate, k, v
    sg_matrix wq, wk, wv;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.attn_q.weight", il), 0, nh * 2 * hd, &wq) ||
        !sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.attn_k.weight", il), 0, kv_dim, &wk) ||
        !sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.attn_v.weight", il), 0, kv_dim, &wv) ||
        !sg_mv(&wq, f->mixed, f->qfull) ||
        !sg_mv(&wk, f->mixed, f->knew) ||
        !sg_mv(&wv, f->mixed, f->vnew)) {
        return false;
    }

    for (uint32_t hh = 0; hh < nh; hh++) {
        const float *src = f->qfull + (size_t)hh * 2 * hd;
        sg_rmsnorm(f->qn + (size_t)hh * hd, src, as->q_norm, hd, h->eps);
        memcpy(f->gatev + (size_t)hh * hd, src + hd, hd * sizeof(float));
    }
    for (uint32_t hh = 0; hh < nkv; hh++) {
        sg_rmsnorm(f->kn + (size_t)hh * hd, f->knew + (size_t)hh * hd, as->k_norm, hd, h->eps);
    }
    rope_neox(f->qn, nh, hd, h->n_rot, pos, h->rope_freq_base);
    rope_neox(f->kn, nkv, hd, h->n_rot, pos, h->rope_freq_base);
    trace_vec("Qcur", f->qn, n_q);
    trace_vec("Kcur", f->kn, kv_dim);
    trace_vec("Vcur", f->vnew, kv_dim);

    memcpy(as->k + (size_t)pos * kv_dim, f->kn, kv_dim * sizeof(float));
    memcpy(as->v + (size_t)pos * kv_dim, f->vnew, kv_dim * sizeof(float));

    // ---- QSA selection ----
    memset(f->sel, 0, (size_t)(pos + 1) * sizeof(bool));
    if (ratio > 0) {
        sg_matrix wiq, wik;
        if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.indexer.q_proj.weight", il),
                                0, h->indexer_n_head * idx_dim, &wiq) ||
            !sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.indexer.k_proj.weight", il),
                                0, idx_dim, &wik) ||
            !sg_mv(&wiq, f->mixed, f->idx_q) ||
            !sg_mv(&wik, f->mixed, f->idx_raw)) {
            return false;
        }
        // raw keys are stored un-normed and un-rotated: pooling precedes both
        memcpy(as->idx_raw + (size_t)pos * idx_dim, f->idx_raw, idx_dim * sizeof(float));
        for (uint32_t hh = 0; hh < h->indexer_n_head; hh++) {
            sg_rmsnorm(f->idx_q + (size_t)hh * idx_dim, f->idx_q + (size_t)hh * idx_dim,
                       as->iq_norm, idx_dim, h->eps);
        }
        rope_neox(f->idx_q, h->indexer_n_head, idx_dim, h->n_rot, pos, h->rope_freq_base);

        const uint32_t block = pos / ratio;
        // a block's pooled key is ready when the next block starts
        if (pos % ratio == 0 && pos > 0) {
            float *acc = f->pooled_new;
            memset(acc, 0, idx_dim * sizeof(float));
            for (uint32_t i = 0; i < ratio; i++) {
                sg_add(acc, as->idx_raw + (size_t)(pos - ratio + i) * idx_dim, idx_dim);
            }
            sg_scale(acc, 1.0f / (float)ratio, idx_dim);
            sg_rmsnorm(acc, acc, as->ik_norm, idx_dim, h->eps);
            rope_neox(acc, 1, idx_dim, h->n_rot, pos - ratio, h->rope_freq_base);
            memcpy(as->idx_pool + (size_t)(block - 1) * idx_dim, acc, idx_dim * sizeof(float));
        }

        const uint32_t n_pool = block;   // completed blocks
        uint32_t n_top = h->indexer_top_k / ratio;
        if (n_top > n_pool) n_top = n_pool;

        for (uint32_t p = 0; p < n_pool; p++) {
            float s = 0.0f;
            for (uint32_t hh = 0; hh < h->indexer_n_head; hh++) {
                const float d = sg_dot(f->idx_q + (size_t)hh * idx_dim,
                                      as->idx_pool + (size_t)p * idx_dim, idx_dim);
                s += fmaxf(d, 0.0f);
            }
            f->pool_score[p] = s * (1.0f / sqrtf((float)idx_dim));
        }
        for (uint32_t i = 0; i < n_top; i++) {
            uint32_t best = 0;
            float best_v = -INFINITY;
            for (uint32_t p = 0; p < n_pool; p++) {
                bool used = false;
                for (uint32_t j = 0; j < i; j++) {
                    if (f->sel_pool[j] == p) { used = true; break; }
                }
                if (!used && f->pool_score[p] > best_v) { best_v = f->pool_score[p]; best = p; }
            }
            f->sel_pool[i] = best;
            for (uint32_t c = 0; c < ratio; c++) {
                f->sel[best * ratio + c] = true;
            }
        }
        // tail: the incomplete block, current cell included
        for (uint32_t j = block * ratio; j <= pos; j++) {
            f->sel[j] = true;
        }
    } else {
        for (uint32_t j = 0; j <= pos; j++) {
            f->sel[j] = true;
        }
    }

    // ---- attention ----
    memset(f->aout, 0, n_q * sizeof(float));
    for (uint32_t hh = 0; hh < nh; hh++) {
        // GQA: q heads are grouped, n_head / n_head_kv consecutive heads per kv head
        const uint32_t kvh = hh * nkv / nh;
        const float *q = f->qn + (size_t)hh * hd;
        uint32_t n = 0;
        for (uint32_t j = 0; j <= pos; j++) {
            if (f->sel[j]) {
                f->sel_idx[n++] = j;
            }
        }
        float mx = -INFINITY;
        for (uint32_t i = 0; i < n; i++) {
            const float s = sg_dot(q, as->k + (size_t)f->sel_idx[i] * kv_dim + (size_t)kvh * hd, hd) * scale;
            f->scores[i] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; i++) {
            f->scores[i] = expf(f->scores[i] - mx);
            sum += f->scores[i];
        }
        for (uint32_t i = 0; i < n; i++) {
            const float p = f->scores[i] / sum;
            sg_axpy(f->aout + (size_t)hh * hd,
                    as->v + (size_t)f->sel_idx[i] * kv_dim + (size_t)kvh * hd, p, hd);
        }
    }
    trace_vec("kqv", f->aout, n_q);
    for (uint32_t i = 0; i < n_q; i++) {
        f->gatev[i] = 1.0f / (1.0f + expf(-f->gatev[i]));
    }
    trace_vec("gate_sigmoid", f->gatev, n_q);
    for (uint32_t i = 0; i < n_q; i++) {
        f->aout[i] *= f->gatev[i];
    }
    trace_vec("attn_gated", f->aout, n_q);
    sg_matrix wo;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.attn_output.weight", il),
                            0, h->n_embd, &wo) ||
        !sg_mv(&wo, f->aout, f->out)) {
        return false;
    }
    memcpy(f->mixed, f->out, h->n_embd * sizeof(float));
    return true;
}

// ---- PLE -----------------------------------------------------------------

bool sg_ple_layer(sg_forward *f, uint32_t il, uint32_t token) {
    const sg_hparams *h = &f->m->hp;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t hd = h->ple_head_dim;

    // n-gram context: current token, then predecessors; EOS cuts the window
    uint32_t ctx[8];
    ctx[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < h->ple_ngram; s++) {
        const int64_t prev = cut ? -1 : f->prev_tok[s - 1];
        cut = cut || prev < 0 || prev == (int64_t)h->ple_eos_token;
        ctx[s] = cut ? h->ple_eos_token : (uint32_t)prev;
    }
    for (uint32_t s = 7; s > 0; s--) {
        f->prev_tok[s] = f->prev_tok[s - 1];
    }
    f->prev_tok[0] = token;

    // gather one row per head from the big table
    const sg_gguf_tensor_info *tt = sg_model_find(f->m, "per_layer_token_embd.weight");
    if (tt == NULL || tt->n_dims < 2) {
        return false;
    }
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(tt) / tt->dims[1];
    const uint8_t *tab = sg_gguf_tensor_data(f->m->g, tt);
    uint32_t hi = 0;
    for (uint32_t ng = 2; ng <= h->ple_ngram; ng++) {
        uint64_t mixed = (uint64_t)ctx[0] * h->ple_layer_multipliers[0];
        for (uint32_t j = 1; j < ng; j++) {
            mixed ^= (uint64_t)ctx[j] * h->ple_layer_multipliers[j];
        }
        for (uint32_t g = 0; g < h->ple_heads_per_ngram; g++, hi++) {
            const uint64_t row = mixed % h->ple_head_vocab[hi] + h->ple_head_offsets[hi];
            if (!sg_dequant_row(tt->type, tab + (size_t)row * row_bytes,
                                f->ple_emb + (size_t)hi * hd, hd)) {
                return false;
            }
        }
    }

    trace_vec("ple_emb", f->ple_emb, h->ple_n_heads * hd);
    sg_matrix wk, wv;
    if (!sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ple_key.weight", il), 0, hcd, &wk) ||
        !sg_model_matrix_at(f->m, sg_model_findf(f->m, "blk.%u.ple_value.weight", il), 0, n, &wv) ||
        !sg_mv(&wk, f->ple_emb, f->ple_key) ||
        !sg_mv(&wv, f->ple_emb, f->ple_val)) {
        return false;
    }

    if (!sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ple_norm_key.weight", il), f->ple_norm_k) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ple_norm_query.weight", il), f->ple_norm_q) ||
        !sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ple_norm_conv.weight", il), f->ple_norm_c)) {
        return false;
    }
    sg_grouped_rmsnorm(f->ple_key, f->ple_key, f->ple_norm_k, n, hc, h->eps);
    sg_grouped_rmsnorm(f->ple_q, f->res, f->ple_norm_q, n, hc, h->eps);

    // per-stream signed-sqrt gate
    const float inv = 1.0f / sqrtf((float)n);
    for (uint32_t s = 0; s < hc; s++) {
        float d = 0.0f;
        for (uint32_t j = 0; j < n; j++) {
            d += f->ple_key[j + (size_t)s * n] * f->ple_q[j + (size_t)s * n];
        }
        d *= inv;
        const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
        const float sgn = d > 0.0f ? 1.0f : d < 0.0f ? -1.0f : 0.0f;
        f->ple_s[s] = 1.0f / (1.0f + expf(-sgn * mag));
    }
    for (uint32_t s = 0; s < hc; s++) {
        for (uint32_t j = 0; j < n; j++) {
            f->ple_gated[j + (size_t)s * n] = f->ple_val[j] * f->ple_s[s];
        }
    }

    sg_grouped_rmsnorm(f->ple_key, f->ple_gated, f->ple_norm_c, n, hc, h->eps);

    // dilated depthwise causal conv over the normalized streams
    if (!sg_model_vector(f->m, sg_model_findf(f->m, "blk.%u.ple_conv1d.weight", il), f->ple_conv_w)) {
        return false;
    }
    const uint32_t hist = (h->ple_conv_kernel - 1) * h->ple_ngram;
    for (uint32_t c = 0; c < hcd; c++) {
        const float *wc = f->ple_conv_w + (size_t)c * h->ple_conv_kernel;
        float *hst = f->ple_hist + (size_t)c * hist;
        float acc = 0.0f;
        for (uint32_t kk = 0; kk < h->ple_conv_kernel; kk++) {
            const uint32_t back = (h->ple_conv_kernel - 1 - kk) * h->ple_ngram;
            acc += wc[kk] * (back == 0 ? f->ple_key[c] : hst[hist - back]);
        }
        memmove(hst, hst + 1, (hist - 1) * sizeof(float));
        hst[hist - 1] = f->ple_key[c];
        f->ple_conv[c] = acc;
    }
    sg_silu(f->ple_conv, hcd);

    for (uint32_t i = 0; i < hcd; i++) {
        f->res[i] += f->ple_gated[i] + f->ple_conv[i];
    }
    return true;
}

// ---- full token forward --------------------------------------------------

static float vec_rms(const float *x, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        s += (double)x[i] * x[i];
    }
    return (float)sqrt(s / n);
}

bool sg_forward_token(sg_forward *f, uint32_t token, uint32_t pos) {
    const sg_hparams *h = &f->m->hp;

    const sg_gguf_tensor_info *te = sg_model_find(f->m, "token_embd.weight");
    if (te == NULL || te->n_dims < 2 || token >= te->dims[1]) {
        return false;
    }
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *data = sg_gguf_tensor_data(f->m->g, te);
    if (data == NULL ||
        !sg_dequant_row(te->type, data + (size_t)token * row_bytes, f->embd, h->n_embd)) {
        return false;
    }
    for (uint32_t s = 0; s < h->n_hc; s++) {
        memcpy(f->res + (size_t)s * h->n_embd, f->embd, h->n_embd * sizeof(float));
    }

    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (h->has_ple && il == h->ple_layer && !sg_ple_layer(f, il, token)) {
            fprintf(stderr, "forward: ple failed at layer %u\n", il);
            return false;
        }
        if (!sg_hc_mix(f, il, "hc_attn", f->res, f->mixed, f->inject)) {
            fprintf(stderr, "forward: attn hc mix failed at layer %u\n", il);
            return false;
        }
        if (h->is_recr[il]) {
            if (!sg_ssm_layer(f, il)) {
                fprintf(stderr, "forward: ssm failed at layer %u\n", il);
                return false;
            }
        } else {
            if (!sg_attn_layer(f, il, pos)) {
                fprintf(stderr, "forward: attention failed at layer %u\n", il);
                return false;
            }
        }
        sg_hc_combine(f, f->res, f->mixed, f->inject);

        if (!sg_hc_mix(f, il, "hc_ffn", f->res, f->mixed, f->inject)) {
            fprintf(stderr, "forward: ffn hc mix failed at layer %u\n", il);
            return false;
        }
        if (!sg_ffn_layer(f, il)) {
            fprintf(stderr, "forward: moe failed at layer %u\n", il);
            return false;
        }
        sg_hc_combine(f, f->res, f->mixed, f->inject);
        if (trace_on()) {
            fprintf(stderr, "layer %2u res rms %.4g\n", il, (double)vec_rms(f->res, h->n_embd_out));
            trace_vec("res_after_ffn", f->res, h->n_embd_out);
        }
    }
    if (trace_on()) {
        fprintf(stderr, "final res rms %.4g\n", (double)vec_rms(f->res, h->n_embd_out));
    }

    // the final hyper-connection mixer carries the output norm
    if (!hc_mix_tensors(f,
            sg_model_find(f->m, "output_hc_norm.weight"),
            sg_model_find(f->m, "output_hc_down.weight"),
            sg_model_find(f->m, "output_hc_up.weight"),
            0, f->res, f->final, NULL)) {
        fprintf(stderr, "forward: final hc head failed\n");
        return false;
    }
    sg_matrix wo;
    if (!sg_model_matrix_at(f->m, sg_model_find(f->m, "output.weight"), 0, h->n_vocab, &wo)) {
        fprintf(stderr, "forward: output matrix view failed\n");
        return false;
    }
    if (!sg_mv(&wo, f->final, f->out_logits)) {
        fprintf(stderr, "forward: output matvec failed (type %u)\n", wo.type);
        return false;
    }
    return true;
}

void sg_forward_reset(sg_forward *f) {
    const sg_hparams *h = &f->m->hp;
    for (uint32_t i = 0; i < SG_MAX_LAYERS; i++) {
        sg_layer_state *ls = &f->layer[i];
        if (ls->ready) {
            memset(ls->conv_state, 0, (size_t)3 * h->ssm_conv_dim * sizeof(float));
            memset(ls->ssm_state, 0,
                   (size_t)h->ssm_d_state * h->ssm_d_state * h->ssm_dt_rank * sizeof(float));
        }
        sg_attn_state *as = &f->attn_state[i];
        if (as->ready) {
            const uint32_t ratio = h->compress_ratio[i] ? h->compress_ratio[i] : 1;
            const size_t n_pool = SG_REF_CTX / ratio + 1;
            memset(as->k, 0, (size_t)SG_REF_CTX * h->n_head_kv * h->n_embd_head_k * sizeof(float));
            memset(as->v, 0, (size_t)SG_REF_CTX * h->n_head_kv * h->n_embd_head_v * sizeof(float));
            memset(as->idx_raw, 0, (size_t)SG_REF_CTX * h->indexer_head_size * sizeof(float));
            memset(as->idx_pool, 0, n_pool * h->indexer_head_size * sizeof(float));
        }
    }
    memset(f->ple_hist, 0, ple_hist_slots(h) * h->n_embd_out * sizeof(float));
    for (uint32_t i = 0; i < 8; i++) {
        f->prev_tok[i] = -1;
    }
}

const float *sg_forward_logits(const sg_forward *f) {
    return f->out_logits;
}

uint32_t sg_sample_greedy(const sg_forward *f) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < f->m->hp.n_vocab; i++) {
        if (f->out_logits[i] > f->out_logits[best]) {
            best = i;
        }
    }
    return best;
}

// ---- probe ---------------------------------------------------------------

static void stats(const char *name, const float *x, uint32_t n) {
    float mn = x[0], mx = x[0];
    double sum = 0.0, sq = 0.0;
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n; i++) {
        const float v = x[i];
        if (!isfinite(v)) { bad++; continue; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
        sq += (double)v * v;
    }
    printf("%-18s n=%-5u min=%-.4g max=%-.4g mean=%-.4g rms=%-.4g nonfinite=%u\n",
           name, n, (double)mn, (double)mx, sum / n, sqrt(sq / n), bad);
}

bool sg_probe_layer_io(sg_forward *f, uint32_t il, uint32_t token, uint32_t pos,
                       float *res_attn, float *res_ffn) {
    const sg_hparams *h = &f->m->hp;
    const uint32_t n = h->n_embd, hc = h->n_hc;

    const sg_gguf_tensor_info *te = sg_model_find(f->m, "token_embd.weight");
    if (te == NULL || te->n_dims < 2 || token >= te->dims[1]) {
        return false;
    }
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *data = sg_gguf_tensor_data(f->m->g, te);
    if (data == NULL ||
        !sg_dequant_row(te->type, data + (size_t)token * row_bytes, f->embd, n)) {
        return false;
    }
    for (uint32_t s = 0; s < hc; s++) {
        memcpy(f->res + (size_t)s * n, f->embd, n * sizeof(float));
    }

    if (h->has_ple && il == h->ple_layer && !sg_ple_layer(f, il, token)) {
        return false;
    }
    if (!sg_hc_mix(f, il, "hc_attn", f->res, f->mixed, f->inject)) {
        return false;
    }
    if (h->is_recr[il]) {
        if (!sg_ssm_layer(f, il)) return false;
    } else {
        if (!sg_attn_layer(f, il, pos)) return false;
    }
    sg_hc_combine(f, f->res, f->mixed, f->inject);
    if (res_attn != NULL) {
        memcpy(res_attn, f->res, (size_t)h->n_embd_out * sizeof(float));
    }
    if (!sg_hc_mix(f, il, "hc_ffn", f->res, f->mixed, f->inject)) {
        return false;
    }
    if (!sg_ffn_layer(f, il)) {
        return false;
    }
    sg_hc_combine(f, f->res, f->mixed, f->inject);
    if (res_ffn != NULL) {
        memcpy(res_ffn, f->res, (size_t)h->n_embd_out * sizeof(float));
    }
    return true;
}

bool sg_probe_hc(sg_forward *f, uint32_t il, uint32_t token, uint32_t pos) {
    const sg_hparams *h = &f->m->hp;
    const uint32_t n = h->n_embd, hc = h->n_hc;

    const sg_gguf_tensor_info *te = sg_model_find(f->m, "token_embd.weight");
    if (te == NULL || te->n_dims < 2 || token >= te->dims[1]) {
        fprintf(stderr, "probe: bad token %u\n", token);
        return false;
    }
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *data = sg_gguf_tensor_data(f->m->g, te);
    if (data == NULL || !sg_dequant_row(te->type, data + (size_t)token * row_bytes, f->embd, n)) {
        fprintf(stderr, "probe: cannot read token embedding\n");
        return false;
    }
    for (uint32_t s = 0; s < hc; s++) {
        memcpy(f->res + (size_t)s * n, f->embd, n * sizeof(float));
    }
    stats("embd", f->embd, n);

    if (!sg_hc_mix(f, il, "hc_attn", f->res, f->mixed, f->inject)) {
        fprintf(stderr, "probe: hc_attn mix failed\n");
        return false;
    }
    stats("attn mixed", f->mixed, n);
    stats("attn inject", f->inject, hc);

    if (h->is_recr[il]) {
        if (!sg_ssm_layer(f, il)) {
            fprintf(stderr, "probe: ssm layer failed\n");
            return false;
        }
        stats("after ssm", f->mixed, n);
    } else {
        if (!sg_attn_layer(f, il, pos)) {
            fprintf(stderr, "probe: attention layer failed\n");
            return false;
        }
        stats("after attn", f->mixed, n);
    }

    sg_hc_combine(f, f->res, f->mixed, f->inject);
    stats("res after attn", f->res, h->n_embd_out);

    if (!sg_hc_mix(f, il, "hc_ffn", f->res, f->mixed, f->inject)) {
        fprintf(stderr, "probe: hc_ffn mix failed\n");
        return false;
    }
    stats("ffn mixed", f->mixed, n);
    stats("ffn inject", f->inject, hc);
    if (!sg_ffn_layer(f, il)) {
        fprintf(stderr, "probe: moe layer failed\n");
        return false;
    }
    stats("after moe", f->mixed, n);
    sg_hc_combine(f, f->res, f->mixed, f->inject);
    stats("res after ffn", f->res, h->n_embd_out);
    return true;
}
