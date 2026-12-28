// The Qwen4 backend's calls into a DSpark drafter (ml_df_encode, ml_df_embed,
// ml_df_run): the chain of drafts must start at the token the caller gave, and
// every draft must see the logits of its own row, with either output kernel.
// Both kinds of drafter: one whose first draft comes from the token's own row,
// one that starts at the first mask. The drafter is a small random file made here.
#include "metal_backend.m"
#include "gguf_writer.h"

static int failures;
#define CHECK(cond, ...) do {                                   \
    if (!(cond)) {                                              \
        failures++;                                             \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);    \
        fprintf(stderr, __VA_ARGS__);                           \
        fprintf(stderr, "\n");                                  \
    }                                                           \
} while (0)

enum { N = 128, FF = 256, VOCAB = 64, R = 32, HD = 64, NH = 2, TAPS = 2, BLOCK = 6, STEPS = 12 };

static float *rnd(size_t n, float scale) {
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = ((float)arc4random_uniform(20001) / 10000.0f - 1.0f) * scale;
    return p;
}
static float *ones(size_t n) {
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = 1.0f;
    return p;
}

typedef struct { float *w1, *w2, *head; } weights;
static weights write_drafter(const char *path, bool anchor) {
    weights w = { rnd(VOCAB * R, 1.0f), rnd(VOCAB * R, 1.0f), rnd(VOCAB * N, 0.1f) };
    gg_writer g = { 0 };
    const uint32_t taps[TAPS] = { 0, 1 };
    gw_kv_str(&g, "general.architecture", "dflash");
    gw_kv_u32(&g, "dflash.embedding_length", N);
    gw_kv_u32(&g, "dflash.feed_forward_length", FF);
    gw_kv_u32(&g, "dflash.block_count", 1);
    gw_kv_u32(&g, "dflash.attention.head_count", NH);
    gw_kv_u32(&g, "dflash.attention.head_count_kv", NH);
    gw_kv_u32(&g, "dflash.attention.key_length", HD);
    gw_kv_u32(&g, "dflash.block_size", BLOCK);
    gw_kv_u32(&g, "tokenizer.ggml.mask_token_id", VOCAB - 1);
    gw_kv_u32_arr(&g, "dflash.target_layers", taps, TAPS);
    gw_kv_f32(&g, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gw_kv_f32(&g, "dflash.rope.freq_base", 10000.0f);
    gw_kv_bool(&g, "dflash.sample_from_anchor", anchor);
#define T(name, d0, d1, p) gw_tensor(&g, name, 0, d0, d1, p, (uint64_t)(d0) * (d1) * 4)
    T("token_embd.weight", N, VOCAB, rnd(VOCAB * N, 1.0f));   // the trunk's table, read from the same file
    T("output_norm.weight", N, 1, ones(N));
    T("enc.output_norm.weight", N, 1, ones(N));
    T("fc.weight", N * TAPS, N, rnd(N * TAPS * N, 0.1f));
    T("markov_w1.weight", R, VOCAB, w.w1);
    T("markov_w2.weight", R, VOCAB, w.w2);
    T("blk.0.attn_norm.weight", N, 1, ones(N));
    T("blk.0.ffn_norm.weight", N, 1, ones(N));
    T("blk.0.attn_q.weight", N, NH * HD, rnd(N * NH * HD, 0.1f));
    T("blk.0.attn_k.weight", N, NH * HD, rnd(N * NH * HD, 0.1f));
    T("blk.0.attn_v.weight", N, NH * HD, rnd(N * NH * HD, 0.1f));
    T("blk.0.attn_output.weight", NH * HD, N, rnd(N * NH * HD, 0.1f));
    T("blk.0.ffn_gate.weight", N, FF, rnd(N * FF, 0.1f));
    T("blk.0.ffn_up.weight", N, FF, rnd(N * FF, 0.1f));
    T("blk.0.ffn_down.weight", FF, N, rnd(N * FF, 0.1f));
#undef T
    CHECK(gw_write(&g, path), "write %s", path);
    return w;
}

// The drafts after token `prev` for the hidden rows hid, in double precision.
static void reference(const weights *w, const float *hid, uint32_t row0, uint32_t prev, uint32_t *id, double *prob) {
    for (uint32_t s = 0; s < g_df_n; s++) {
        double v[VOCAB], z = 0;
        uint32_t best = 0;
        for (uint32_t t = 0; t < VOCAB; t++) {
            v[t] = 0;
            for (uint32_t i = 0; i < N; i++) v[t] += (double)w->head[t * N + i] * hid[(row0 + s) * N + i];
            for (uint32_t r = 0; r < R; r++) v[t] += (double)w->w2[t * R + r] * w->w1[prev * R + r];
            if (v[t] > v[best]) best = t;
        }
        for (uint32_t t = 0; t < VOCAB; t++) z += exp(v[t] - v[best]);
        id[s] = prev = best;
        prob[s] = 1 / z;
    }
}

static void run(ml_ctx *C, bool anchor, bool own_head) {
    const char *what = own_head ? "df_head" : "ml_mm";
    char path[] = "/tmp/test_draft_XXXXXX", err[256] = "";
    const int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp");
    close(fd);
    const weights w = write_drafter(path, anchor);
    sg_model m = { .g = sg_gguf_open(path, err, sizeof(err)) };
    m.hp.n_embd = N; m.hp.n_vocab = VOCAB;
    C->m = &m; C->h = &m.hp;
    CHECK(m.g != NULL, "%s", err);
    g_df = df_open(C->dev, C->queue, path, N, VOCAB, 8);
    CHECK(g_df != NULL, "df_open");
    unlink(path);
    if (m.g == NULL || g_df == NULL) return;
    CHECK(df_sample_from_anchor(g_df) == anchor, "kind of drafter");

    ml_out_head H = { 0 };
    if (own_head) {   // repacked rows
        gx_layout lay;
        CHECK(gx_layout_of(SG_GGML_TYPE_F32, N, &lay), "layout");
        H.lm_head = (ml_mat){ [C->dev newBufferWithLength:lay.row_bytes * VOCAB options:MTLResourceStorageModeShared], 0, 200 + SG_GGML_TYPE_F32, N, VOCAB, lay.row_bytes };
        for (uint32_t t = 0; t < VOCAB; t++) gx_repack_row(&lay, (const uint8_t *)(w.head + t * N), (uint8_t *)H.lm_head.buf.contents + t * lay.row_bytes);
    } else H.lm_head = (ml_mat){ [C->dev newBufferWithBytes:w.head length:VOCAB * N * 4 options:MTLResourceStorageModeShared], 0, SG_GGML_TYPE_F32, N, VOCAB, N * 4 };

    id<MTLBuffer> back = [C->dev newBufferWithLength:BLOCK * N * 4 options:MTLResourceStorageModeShared];
    uint32_t told = 0, last = 0;   // told: steps whose first draft depends on the token
    for (uint32_t pos = 0; pos < STEPS; pos++) {
        float *x = rnd(N, 1.0f);
        id<MTLBuffer> xb = [C->dev newBufferWithBytes:x length:N * 4 options:MTLResourceStorageModeShared];
        free(x);
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int c = 0; c < TAPS; c++) df_tap_rows(g_df, enc, c, xb, N, 1);
        [enc endEncoding]; [cb commit];

        const uint32_t token = arc4random_uniform(VOCAB);
        uint32_t got[DF_MAX_BLOCK] = { 0 }, want[DF_MAX_BLOCK], other[DF_MAX_BLOCK];
        float p[DF_MAX_BLOCK] = { 0 };
        double q[DF_MAX_BLOCK], q2[DF_MAX_BLOCK];
        CHECK(ml_df_run(C, &H, token, 1, pos, got, p), "ml_df_run");
        cb = [C->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:df_hidden(g_df) sourceOffset:0 toBuffer:back destinationOffset:0 size:(g_df_n + 1) * N * 4];
        [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        reference(&w, back.contents, anchor ? 0 : 1, token, want, q);
        reference(&w, back.contents, anchor ? 0 : 1, last, other, q2);
        told += want[0] != other[0];
        for (uint32_t s = 0; s < g_df_n; s++)
            CHECK(got[s] == want[s] && fabs(p[s] - q[s]) < 0.01, "%s, first draft from %s, step %u draft %u: token %u (%.4f), want %u (%.4f)",
                  what, anchor ? "the token" : "a mask", pos, s, got[s], (double)p[s], want[s], q[s]);
        last = got[g_df_n - 1];
    }
    CHECK(told > 0, "no step would have shown a wrong first token");
}

int main(void) { @autoreleasepool {
    static ml_ctx C;
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) C.dev = d;
    if (C.dev == nil) { printf("test_draft_backend: SKIPPED, no discrete GPU\n"); return 77; }
    C.queue = [C.dev newCommandQueue];
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.fastMathEnabled = NO;
    NSError *err = nil;
    C.lib = [C.dev newLibraryWithSource:@(SG_MSL_SOURCE) options:o error:&err];
    C.mmq = C.lib == nil ? nil : ml_pipe(C.dev, C.lib, @"mm_q", &err);
    if (C.mmq == nil) { fprintf(stderr, "kernels: %s\n", err.localizedDescription.UTF8String); return 1; }
    for (int k = 0; k < 4; k++) run(&C, k & 1, k & 2);
    if (failures) { fprintf(stderr, "test_draft_backend: %d failure(s)\n", failures); return 1; }
    printf("test_draft_backend: OK\n");
    return 0;
} }
