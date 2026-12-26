// End-to-end Metal test for DSpark (Inkling 2 Mini ctx_mix + f_rnn + RNN Markov head,
// plus optional real LFM2.5-8B-A1B-DSpark-Q4_K_M.gguf smoke check).
// Builds a synthetic Inkling 2 Mini DSpark GGUF in /tmp and compares Metal output
// against an independent double-precision CPU reference of llama-dflash2 dspark.cpp.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "dflash.h"
#include "gguf.h"
#include "gguf_writer.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;
#define CHECK(cond, ...) do {                                   \
    if (!(cond)) {                                              \
        failures++;                                             \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);    \
        fprintf(stderr, __VA_ARGS__);                           \
        fprintf(stderr, "\n");                                  \
    }                                                           \
} while (0)

// ---- deterministic PRNG & CPU reference helpers ------------------------------
static uint64_t rng_s = 0x123456789abcdef0ull;
static float frand(float scale) {
    rng_s = rng_s * 6364136223846793005ull + 1442695040888963407ull;
    int32_t v = (int32_t)(rng_s >> 40) - (1 << 23);
    return (float)v / (float)(1 << 23) * scale;
}
static float *mk_rand(size_t n, float scale) {
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = frand(scale);
    return p;
}
static float *mk_ones(size_t n, float lo, float hi) {
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = lo + (hi - lo) * ((float)(i % 17) / 16.0f);
    return p;
}
static float *mk_softmax(size_t n) {
    float *p = mk_rand(n, 1.0f);
    double m = -1e30, s = 0;
    for (size_t i = 0; i < n; i++) if (p[i] > m) m = p[i];
    for (size_t i = 0; i < n; i++) s += exp((double)p[i] - m);
    for (size_t i = 0; i < n; i++) p[i] = (float)(exp((double)p[i] - m) / s);
    return p;
}

static void ref_rms(const double *x, const float *w, double *y, uint32_t n, double eps) {
    double s = 0;
    for (uint32_t i = 0; i < n; i++) s += x[i] * x[i];
    double inv = 1.0 / sqrt(s / (double)n + eps);
    for (uint32_t i = 0; i < n; i++) y[i] = x[i] * inv * (double)w[i];
}
static void ref_mv(const float *W, const double *x, double *y, uint32_t n_in, uint32_t n_out) {
    for (uint32_t r = 0; r < n_out; r++) {
        double s = 0;
        const float *wr = W + (size_t)r * n_in;
        for (uint32_t c = 0; c < n_in; c++) s += (double)wr[c] * x[c];
        y[r] = s;
    }
}
static void ref_rope(double *v, uint32_t hd, uint32_t pos, double freq) {
    uint32_t half = hd / 2;
    for (uint32_t l = 0; l < half; l++) {
        double th = (double)pos * pow(freq, -(double)l / (double)half);
        double c = cos(th), sn = sin(th);
        double a = v[l], b = v[l + half];
        v[l] = a * c - b * sn;
        v[l + half] = b * c + a * sn;
    }
}
static void ref_mix(const float *tap, uint32_t row, uint32_t n_tap, uint32_t n, const float *mix, const float *nw, double *out, double eps) {
    double tmp[256];
    for (uint32_t i = 0; i < n; i++) {
        double s = 0;
        for (uint32_t c = 0; c < n_tap; c++) s += (double)mix[c] * (double)tap[((size_t)row * n_tap + c) * n + i];
        tmp[i] = s;
    }
    ref_rms(tmp, nw, out, n, eps);
}

static void test_synthetic_inkling2_dspark(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    const uint32_t n = 128, n_ff = 256, n_layer = 2, nh = 2, nkv = 1, hd = 128;
    const uint32_t block = 4, n_vocab = 64, R = 32, n_tap = 3, W = 9;
    const uint32_t qd = nh * hd, kvd = nkv * hd;
    const uint32_t n_joint = 2 * n + 2 * R;
    const float eps = 1e-6f, freq = 10000.0f, cap = 30.0f;
    const uint32_t tap_ids[3] = { 0, 12, 48 };
    const bool swa_pat[2] = { true, false };

    float *tok_norm = mk_ones(n, 0.8f, 1.2f);
    float *out_norm = mk_ones(n, 0.8f, 1.2f);
    float *mask_embd = mk_rand((size_t)(block - 1) * n, 0.25f);
    float *mw1 = mk_rand((size_t)n_vocab * R, 0.3f);
    float *mw2 = mk_rand((size_t)n_vocab * R, 0.3f);
    float *mw2_b = mk_rand(n_vocab, 0.2f);
    float *joint_w = mk_rand((size_t)(3 * R) * n_joint, 0.08f);
    float *joint_b = mk_rand(3 * R, 0.1f);
    float *m_ctx_mix = mk_softmax(n_tap);
    float *m_ctx_norm = mk_ones(n, 0.8f, 1.2f);

    typedef struct {
        float *attn_norm, *ffn_norm, *q_norm, *k_norm;
        float *q, *k, *v, *o, *gate, *up, *down;
        float *ctx_mix, *ctx_norm, *k_ctx, *v_ctx, *k_ctx_norm;
    } lyr;
    lyr L[2];
    for (uint32_t i = 0; i < n_layer; i++) {
        L[i].attn_norm = mk_ones(n, 0.8f, 1.2f);
        L[i].ffn_norm = mk_ones(n, 0.8f, 1.2f);
        L[i].q_norm = mk_ones(hd, 0.8f, 1.2f);
        L[i].k_norm = mk_ones(hd, 0.8f, 1.2f);
        L[i].q = mk_rand((size_t)qd * n, 0.1f);
        L[i].k = mk_rand((size_t)kvd * n, 0.1f);
        L[i].v = mk_rand((size_t)kvd * n, 0.1f);
        L[i].o = mk_rand((size_t)n * qd, 0.1f);
        L[i].gate = mk_rand((size_t)n_ff * n, 0.1f);
        L[i].up = mk_rand((size_t)n_ff * n, 0.1f);
        L[i].down = mk_rand((size_t)n * n_ff, 0.1f);
        L[i].ctx_mix = mk_softmax(n_tap);
        L[i].ctx_norm = mk_ones(n, 0.8f, 1.2f);
        L[i].k_ctx = mk_rand((size_t)kvd * n, 0.1f);
        L[i].v_ctx = mk_rand((size_t)kvd * n, 0.1f);
        L[i].k_ctx_norm = mk_ones(hd, 0.8f, 1.2f);
    }

    char path[] = "/tmp/test_dspark_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp");
    close(fd);

    gg_writer gw = { 0 };
    gw_kv_str(&gw, "general.architecture", "dflash");
    gw_kv_u32(&gw, "dflash.embedding_length", n);
    gw_kv_u32(&gw, "dflash.feed_forward_length", n_ff);
    gw_kv_u32(&gw, "dflash.block_count", n_layer);
    gw_kv_u32(&gw, "dflash.attention.head_count", nh);
    gw_kv_u32(&gw, "dflash.attention.head_count_kv", nkv);
    gw_kv_u32(&gw, "dflash.attention.key_length", hd);
    gw_kv_u32(&gw, "dflash.attention.value_length", hd);
    gw_kv_u32(&gw, "dflash.block_size", block);
    gw_kv_u32(&gw, "dflash.attention.sliding_window", W);
    gw_kv_bool_arr(&gw, "dflash.attention.sliding_window_pattern", swa_pat, n_layer);
    gw_kv_u32_arr(&gw, "dflash.target_layers", tap_ids, n_tap);
    gw_kv_f32(&gw, "dflash.attention.layer_norm_rms_epsilon", eps);
    gw_kv_f32(&gw, "dflash.rope.freq_base", freq);
    gw_kv_f32(&gw, "dflash.final_logit_softcapping", cap);
    gw_kv_bool(&gw, "dflash.sample_from_anchor", false);
    gw_kv_bool(&gw, "dflash.has_confidence_head", false);
    gw_kv_bool(&gw, "dflash.has_markov_context", true);

    gw_tensor(&gw, "token_embd_norm.weight", 0, n, 1, tok_norm, n * 4);
    gw_tensor(&gw, "output_norm.weight", 0, n, 1, out_norm, n * 4);
    gw_tensor(&gw, "mask_embd.weight", 0, n, block - 1, mask_embd, (size_t)(block - 1) * n * 4);
    gw_tensor(&gw, "markov_w1.weight", 0, R, n_vocab, mw1, (size_t)n_vocab * R * 4);
    gw_tensor(&gw, "markov_w2.weight", 0, R, n_vocab, mw2, (size_t)n_vocab * R * 4);
    gw_tensor(&gw, "markov_w2.bias", 0, n_vocab, 1, mw2_b, n_vocab * 4);
    gw_tensor(&gw, "joint_proj.weight", 0, n_joint, 3 * R, joint_w, (size_t)(3 * R) * n_joint * 4);
    gw_tensor(&gw, "joint_proj.bias", 0, 3 * R, 1, joint_b, 3 * R * 4);
    gw_tensor(&gw, "markov_ctx_mix.weight", 0, n_tap, 1, m_ctx_mix, n_tap * 4);
    gw_tensor(&gw, "markov_ctx_norm.weight", 0, n, 1, m_ctx_norm, n * 4);
    for (uint32_t i = 0; i < n_layer; i++) {
        char nm[96];
#define T(fmt, d0, d1, ptr) do { snprintf(nm, sizeof(nm), fmt, i); gw_tensor(&gw, nm, 0, (d0), (d1), (ptr), (uint64_t)(d0) * (d1) * 4); } while (0)
        T("blk.%u.attn_norm.weight", n, 1, L[i].attn_norm);
        T("blk.%u.ffn_norm.weight", n, 1, L[i].ffn_norm);
        T("blk.%u.attn_q_norm.weight", hd, 1, L[i].q_norm);
        T("blk.%u.attn_k_norm.weight", hd, 1, L[i].k_norm);
        T("blk.%u.attn_q.weight", n, qd, L[i].q);
        T("blk.%u.attn_k.weight", n, kvd, L[i].k);
        T("blk.%u.attn_v.weight", n, kvd, L[i].v);
        T("blk.%u.attn_output.weight", qd, n, L[i].o);
        T("blk.%u.ffn_gate.weight", n, n_ff, L[i].gate);
        T("blk.%u.ffn_up.weight", n, n_ff, L[i].up);
        T("blk.%u.ffn_down.weight", n_ff, n, L[i].down);
        T("blk.%u.ctx_mix.weight", n_tap, 1, L[i].ctx_mix);
        T("blk.%u.ctx_norm.weight", n, 1, L[i].ctx_norm);
        T("blk.%u.attn_k_ctx.weight", n, kvd, L[i].k_ctx);
        T("blk.%u.attn_v_ctx.weight", n, kvd, L[i].v_ctx);
        T("blk.%u.attn_k_ctx_norm.weight", hd, 1, L[i].k_ctx_norm);
#undef T
    }
    CHECK(gw_write(&gw, path), "write synthetic gguf");

    df_model *d = df_open(dev, q, path, n, n_vocab, 16);
    CHECK(d != NULL, "df_open synthetic inkling2 dspark");
    if (d != NULL) {
        CHECK(df_is_dspark(d), "df_is_dspark == true");
        CHECK(!df_sample_from_anchor(d), "df_sample_from_anchor == false");
        CHECK(df_has_mask_embd(d), "df_has_mask_embd == true");
        CHECK(df_block(d) == block, "df_block == %u", block);
        CHECK(df_window(d) == W, "df_window == %u (non-mult-of-4)", W);
        CHECK(df_tap(d, 0) == 0 && df_tap(d, 12) == 1 && df_tap(d, 48) == 2 && df_tap(d, 5) == -1, "df_tap");

        // Context of 12 positions (> W=9 so layer 0 drops old ctx while layer 1 keeps all 12!)
        const uint32_t n_ctx = 12;
        float *taps = mk_rand((size_t)n_ctx * n_tap * n, 0.4f);
        float *anchor_emb = mk_rand(n, 0.4f);
        float *base_logits = mk_rand((size_t)(block - 1) * n_vocab, 2.5f);
        const uint32_t anchor_tok = 7;

        id<MTLBuffer> tb[3];
        for (uint32_t c = 0; c < n_tap; c++) {
            float *col = malloc((size_t)n_ctx * n * 4);
            for (uint32_t t = 0; t < n_ctx; t++)
                memcpy(col + (size_t)t * n, taps + ((size_t)t * n_tap + c) * n, n * 4);
            tb[c] = [dev newBufferWithBytes:col length:(size_t)n_ctx * n * 4 options:MTLResourceStorageModeShared];
            free(col);
        }
        memcpy(df_embd(d), anchor_emb, n * 4);
        memset(df_embd(d) + n, 0, (size_t)(block - 1) * n * 4);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t c = 0; c < n_tap; c++) df_tap_rows(d, enc, (int)c, tb[c], n, n_ctx);
        df_inject(d, enc, 0, 0, n_ctx);
        df_draft(d, enc, n_ctx, block);
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        id<MTLBuffer> lb_src = [dev newBufferWithBytes:base_logits length:(size_t)(block - 1) * n_vocab * 4 options:MTLResourceStorageModeShared];
        [bl copyFromBuffer:lb_src sourceOffset:0 toBuffer:df_logits(d) destinationOffset:0 size:(size_t)(block - 1) * n_vocab * 4];
        [bl endEncoding];
        enc = [cb computeCommandEncoder];
        df_anchor(d, anchor_tok);
        df_top(d, enc, block);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU cb failed: %s", cb.error.localizedDescription.UTF8String);

        uint32_t got_ids[4] = { 0 };
        float got_prob[4] = { 0 };
        CHECK(df_pick(d, anchor_tok, block, got_ids, got_prob), "df_pick");

        // ---- Independent CPU double reference ----
        double ref_K[2][n_ctx + block][kvd];
        double ref_V[2][n_ctx + block][kvd];
        double ref_frnn[n];
        ref_mix(taps, n_ctx - 1, n_tap, n, m_ctx_mix, m_ctx_norm, ref_frnn, eps);
        for (uint32_t i = 0; i < n_layer; i++) {
            for (uint32_t t = 0; t < n_ctx; t++) {
                double cm[n];
                ref_mix(taps, t, n_tap, n, L[i].ctx_mix, L[i].ctx_norm, cm, eps);
                ref_mv(L[i].k_ctx, cm, ref_K[i][t], n, kvd);
                ref_mv(L[i].v_ctx, cm, ref_V[i][t], n, kvd);
                ref_rms(ref_K[i][t], L[i].k_ctx_norm, ref_K[i][t], hd, eps);
                ref_rope(ref_K[i][t], hd, t, freq);
            }
        }
        double h[block][n];
        {
            double ae[n];
            for (uint32_t j = 0; j < n; j++) ae[j] = anchor_emb[j];
            ref_rms(ae, tok_norm, h[0], n, eps);
            for (uint32_t t = 1; t < block; t++)
                for (uint32_t j = 0; j < n; j++) h[t][j] = mask_embd[(t - 1) * n + j];
        }
        for (uint32_t i = 0; i < n_layer; i++) {
            double Q[block][qd];
            for (uint32_t t = 0; t < block; t++) {
                double a[n];
                ref_rms(h[t], L[i].attn_norm, a, n, eps);
                ref_mv(L[i].q, a, Q[t], n, qd);
                ref_mv(L[i].k, a, ref_K[i][n_ctx + t], n, kvd);
                ref_mv(L[i].v, a, ref_V[i][n_ctx + t], n, kvd);
                for (uint32_t hq = 0; hq < nh; hq++) {
                    ref_rms(Q[t] + hq * hd, L[i].q_norm, Q[t] + hq * hd, hd, eps);
                    ref_rope(Q[t] + hq * hd, hd, n_ctx + t, freq);
                }
                ref_rms(ref_K[i][n_ctx + t], L[i].k_norm, ref_K[i][n_ctx + t], hd, eps);
                ref_rope(ref_K[i][n_ctx + t], hd, n_ctx + t, freq);
            }
            const uint32_t nctx_eff = swa_pat[i] ? (W - 1) : n_ctx;
            const uint32_t k0 = n_ctx - nctx_eff;
            for (uint32_t t = 0; t < block; t++) {
                double ctx_out[qd];
                for (uint32_t hq = 0; hq < nh; hq++) {
                    double mx = -1e30, scores[n_ctx + block];
                    for (uint32_t k = k0; k < n_ctx + block; k++) {
                        double dot = 0;
                        for (uint32_t j = 0; j < hd; j++) dot += Q[t][hq * hd + j] * ref_K[i][k][j];
                        scores[k] = dot / sqrt((double)hd);
                        if (scores[k] > mx) mx = scores[k];
                    }
                    double z = 0;
                    for (uint32_t j = 0; j < hd; j++) ctx_out[hq * hd + j] = 0;
                    for (uint32_t k = k0; k < n_ctx + block; k++) {
                        double e = exp(scores[k] - mx);
                        z += e;
                        for (uint32_t j = 0; j < hd; j++) ctx_out[hq * hd + j] += e * ref_V[i][k][j];
                    }
                    for (uint32_t j = 0; j < hd; j++) ctx_out[hq * hd + j] /= z;
                }
                double ao[n];
                ref_mv(L[i].o, ctx_out, ao, qd, n);
                for (uint32_t j = 0; j < n; j++) h[t][j] += ao[j];
                double fn[n], fg[n_ff], fu[n_ff], fact[n_ff], fo[n];
                ref_rms(h[t], L[i].ffn_norm, fn, n, eps);
                ref_mv(L[i].gate, fn, fg, n, n_ff);
                ref_mv(L[i].up, fn, fu, n, n_ff);
                for (uint32_t j = 0; j < n_ff; j++) fact[j] = (fg[j] / (1.0 + exp(-fg[j]))) * fu[j];
                ref_mv(L[i].down, fact, fo, n_ff, n);
                for (uint32_t j = 0; j < n; j++) h[t][j] += fo[j];
            }
        }
        double hid[block][n];
        for (uint32_t t = 0; t < block; t++) ref_rms(h[t], out_norm, hid[t], n, eps);

        double state[R];
        memset(state, 0, sizeof(state));
        uint32_t prev = anchor_tok;
        for (uint32_t s = 0; s < block - 1; s++) {
            double jn[2 * n + 2 * R], jo[3 * R], mk[R], bias[n_vocab], col[n_vocab];
            for (uint32_t j = 0; j < R; j++) jn[j] = state[j];
            for (uint32_t j = 0; j < R; j++) jn[R + j] = mw1[prev * R + j];
            for (uint32_t j = 0; j < n; j++) jn[2 * R + j] = hid[s + 1][j];
            for (uint32_t j = 0; j < n; j++) jn[2 * R + n + j] = ref_frnn[j];
            ref_mv(joint_w, jn, jo, n_joint, 3 * R);
            for (uint32_t j = 0; j < 3 * R; j++) jo[j] += joint_b[j];
            for (uint32_t j = 0; j < R; j++) {
                double g = 1.0 / (1.0 + exp(-jo[j]));
                double c = tanh(jo[R + j]);
                state[j] = c + g * (state[j] - c);
                mk[j] = tanh(jo[2 * R + j]);
            }
            ref_mv(mw2, mk, bias, R, n_vocab);
            uint32_t best = 0;
            double mx = -1e30, second = -1e30;
            for (uint32_t v = 0; v < n_vocab; v++) {
                double val = (double)base_logits[s * n_vocab + v] + bias[v] + (double)mw2_b[v];
                val = (double)cap * tanh(val / (double)cap);
                col[v] = val;
                if (val > mx) { second = mx; mx = val; best = v; }
                else if (val > second) { second = val; }
            }
            double Z = 0;
            for (uint32_t v = 0; v < n_vocab; v++) Z += exp(col[v] - mx);
            float exp_prob = (float)(1.0 / Z);
            CHECK(got_ids[s] == best, "slot %u id mismatch: got %u (col=%.5f prob=%.5f) want %u (col=%.5f second=%.5f prob=%.5f)",
                  s, got_ids[s], col[got_ids[s]], got_prob[s], best, mx, second, exp_prob);
            CHECK(fabsf(got_prob[s] - exp_prob) < 0.02f, "slot %u prob mismatch: got %.5f want %.5f", s, got_prob[s], exp_prob);
            prev = best;
        }
        free(taps); free(anchor_emb); free(base_logits);

        // Drafts encoded ahead for several outcomes: df_set must bring back both windows, the
        // one of the layers without a sliding window too. Encoded only, never committed.
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        df_reset(d);
        df_inject(d, enc, 0, 0, 8192);   // that window is full
        const df_mark m0 = df_get(d);
        df_inject(d, enc, 0, 8192, 5);
        const df_mark m1 = df_get(d);
        CHECK(m0.first_full == 0 && m1.first_full == 5 && m1.next == 8197, "the full window moves on: %u, %u", m0.first_full, m1.first_full);
        df_set(d, m0);
        const df_mark m2 = df_get(d);
        CHECK(m2.first == m0.first && m2.first_full == m0.first_full && m2.next == m0.next, "df_set restores the mark");
        [enc endEncoding];
    }
    unlink(path);
}

static void test_real_lfm8_dspark(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    NSString *p = [@"~/models/drafters/lfm8/LFM2.5-8B-A1B-DSpark-Q4_K_M.gguf" stringByExpandingTildeInPath];
    if (access(p.UTF8String, R_OK) != 0) { printf("test_dspark: SKIPPED the LFM8 part, no %s\n", p.UTF8String); return; }
    df_model *d = df_open(dev, q, p.UTF8String, 2048, 128000, 8);
    CHECK(d != NULL, "df_open LFM2.5-8B-A1B-DSpark-Q4_K_M.gguf");
    if (d == NULL) return;
    CHECK(df_is_dspark(d), "lfm8 df_is_dspark");
    CHECK(df_sample_from_anchor(d), "lfm8 df_sample_from_anchor == true");
    CHECK(!df_has_mask_embd(d), "lfm8 df_has_mask_embd == false");

    id<MTLBuffer> x = [dev newBufferWithLength:4 * 2048 * 4 options:MTLResourceStorageModeShared];
    float *xp = (float *)x.contents;
    for (int i = 0; i < 4 * 2048; i++) xp[i] = 0.01f * (float)((i % 29) - 14);
    float *emb = df_embd(d);
    for (uint32_t t = 0; t < df_block(d); t++)
        for (uint32_t j = 0; j < 2048; j++) emb[t * 2048 + j] = 0.02f * (float)(((t * 7 + j) % 19) - 9);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int c = 0; c < 5; c++) df_tap_rows(d, enc, c, x, 2048, 4);
    df_inject(d, enc, 0, 0, 4);
    df_draft(d, enc, 4, 4);
    [enc endEncoding];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:df_logits(d) range:NSMakeRange(0, 4 * 128000 * 4) value:0];
    [bl endEncoding];
    enc = [cb computeCommandEncoder];
    df_anchor(d, 42);
    df_top(d, enc, 4);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "lfm8 GPU cb failed: %s", cb.error.localizedDescription.UTF8String);

    uint32_t ids[4] = { 0 };
    float probs[4] = { 0 };
    CHECK(df_pick(d, 42, 4, ids, probs), "lfm8 df_pick");
    for (int i = 0; i < 4; i++) {
        CHECK(ids[i] < 128000, "lfm8 id[%d]=%u out of range", i, ids[i]);
        CHECK(isfinite(probs[i]) && probs[i] >= 0.0f && probs[i] <= 1.0f, "lfm8 prob[%d]=%f invalid", i, probs[i]);
    }
}

int main(void) { @autoreleasepool {
    id<MTLDevice> dev = nil;
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) dev = d;
    if (dev == nil) { printf("test_dspark: SKIPPED, no discrete GPU\n"); return 77; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    test_synthetic_inkling2_dspark(dev, q);
    test_real_lfm8_dspark(dev, q);
    if (failures) { fprintf(stderr, "test_dspark: %d failure(s)\n", failures); return 1; }
    printf("test_dspark: OK\n");
    return 0;
} }
