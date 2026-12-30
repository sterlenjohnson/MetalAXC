// Host-only unit tests for core C modules: slab, cpu, dequant, gguf, tokenizer.
// No model file and no GPU required.

#include "cpu.h"
#include "cpu_budget.h"
#include "dequant.h"
#include "gguf.h"
#include "gguf_writer.h"
#include "lookup.h"
#include "model.h"
#include "serve_io.h"
#include "slab.h"
#include "tokenizer.h"

#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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

// ---- slab ------------------------------------------------------------------

static void test_slab(void) {
    sg_slab s = { NULL, 1024, 0 };
    uint64_t off = 999;

    // Non-power-of-two alignments must be rejected without modifying slab.
    CHECK(!sg_slab_take(&s, 16, 0, &off), "align 0 rejected");
    CHECK(!sg_slab_take(&s, 16, 3, &off), "align 3 rejected");
    CHECK(s.used == 0, "slab untouched on bad align");

    CHECK(sg_slab_take(&s, 100, 256, &off) && off == 0, "first alloc at 0");
    CHECK(sg_slab_take(&s, 64, 256, &off) && off == 256, "second alloc aligned to 256");
    CHECK(sg_slab_remaining(&s) == 1024 - 320, "remaining accurate");

    // Overflow must fail without mutating s.used.
    const uint64_t used_before = s.used;
    CHECK(!sg_slab_take(&s, 800, 256, &off), "overflow rejected");
    CHECK(s.used == used_before, "slab untouched on overflow");
}

// ---- cpu & dequant ---------------------------------------------------------

static void test_cpu_and_dequant(void) {
    // Test sg_mv on both stack-buffer path (n_in <= 8192) and heap-fallback path (n_in > 8192).
    const uint32_t dims[2] = { 128, 9000 };
    for (int di = 0; di < 2; di++) {
        const uint32_t n_in = dims[di], n_out = 3;
        float *w = malloc((size_t)n_in * n_out * sizeof(float));
        float *x = malloc((size_t)n_in * sizeof(float));
        float y[3] = { 0 };
        for (uint32_t i = 0; i < n_in; i++) x[i] = (float)((int)(i % 7) - 3) * 0.25f;
        for (uint32_t o = 0; o < n_out; o++) {
            for (uint32_t i = 0; i < n_in; i++) {
                w[(size_t)o * n_in + i] = (float)(o + 1) * 0.1f * (float)((int)(i % 5) - 2);
            }
        }
        sg_matrix m = { w, SG_GGML_TYPE_F32, n_in, n_out, (uint64_t)n_in * sizeof(float) };
        CHECK(sg_mv(&m, x, y), "sg_mv n_in=%u", n_in);
        for (uint32_t o = 0; o < n_out; o++) {
            const float ref = sg_dot(w + (size_t)o * n_in, x, n_in);
            CHECK(fabsf(y[o] - ref) <= 1e-5f, "sg_mv[%u] n_in=%u: got=%g ref=%g",
                  o, n_in, (double)y[o], (double)ref);
        }
        free(w);
        free(x);
    }

    // RMSNorm, grouped RMSNorm, L2Norm, Softmax, SiLU, Sigmoid, Softplus.
    float x[8] = { 1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.5f, 2.0f };
    float w[8] = { 1, 1, 1, 1, 2, 2, 2, 2 };
    float out[8] = { 0 };
    sg_grouped_rmsnorm(out, x, w, 4, 2, 1e-6f);
    float rms0 = 0.0f;
    for (int i = 0; i < 4; i++) rms0 += out[i] * out[i];
    CHECK(fabsf(rms0 / 4.0f - 1.0f) < 1e-4f, "grouped_rmsnorm stream 0 unit rms");
    float rms1 = 0.0f;
    for (int i = 4; i < 8; i++) rms1 += out[i] * out[i];
    CHECK(fabsf(rms1 / 4.0f - 4.0f) < 1e-4f, "grouped_rmsnorm stream 1 w=2 rms");

    sg_l2norm(out, x, 4, 1e-6f);
    float norm2 = 0.0f;
    for (int i = 0; i < 4; i++) norm2 += out[i] * out[i];
    CHECK(fabsf(norm2 - 1.0f) < 1e-5f, "l2norm unit norm");

    float sm[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    sg_softmax(sm, 4);
    float ssum = sm[0] + sm[1] + sm[2] + sm[3];
    CHECK(fabsf(ssum - 1.0f) < 1e-6f && sm[3] > sm[2] && sm[2] > sm[1], "softmax");

    float sp[2] = { 25.0f, 0.0f };
    sg_softplus(sp, 2);
    CHECK(fabsf(sp[0] - 25.0f) < 1e-6f && fabsf(sp[1] - logf(2.0f)) < 1e-6f, "softplus");

    // Dequant all 11 supported types on zero blocks + error checks.
    static const struct { uint32_t type; uint32_t block; uint32_t bytes; } QTYPES[] = {
        { SG_GGML_TYPE_F32,     1,   4 },
        { SG_GGML_TYPE_F16,     1,   2 },
        { SG_GGML_TYPE_BF16,    1,   2 },
        { SG_GGML_TYPE_Q8_0,   32,  34 },
        { SG_GGML_TYPE_Q4_K,  256, 144 },
        { SG_GGML_TYPE_Q5_K,  256, 176 },
        { SG_GGML_TYPE_Q6_K,  256, 210 },
        { SG_GGML_TYPE_IQ2_XS,256,  74 },
        { SG_GGML_TYPE_IQ2_S, 256,  82 },
        { SG_GGML_TYPE_IQ3_XXS,256, 98 },
        { SG_GGML_TYPE_IQ4_NL, 32,  18 },
    };
    uint8_t zsrc[256] = { 0 };
    float zdst[256];
    for (size_t i = 0; i < sizeof(QTYPES) / sizeof(QTYPES[0]); i++) {
        memset(zdst, 0x55, sizeof(zdst));
        CHECK(sg_dequant_row(QTYPES[i].type, zsrc, zdst, QTYPES[i].block),
              "dequant zero block type %u", QTYPES[i].type);
        for (uint32_t j = 0; j < QTYPES[i].block; j++) {
            CHECK(zdst[j] == 0.0f, "dequant zero type %u idx %u = %g",
                  QTYPES[i].type, j, (double)zdst[j]);
        }
    }
    CHECK(!sg_dequant_row(999, zsrc, zdst, 32), "dequant rejects unknown type");
    CHECK(!sg_dequant_row(SG_GGML_TYPE_Q6_K, zsrc, zdst, 32), "dequant rejects partial block");
    CHECK(!sg_dequant_row(SG_GGML_TYPE_F32, NULL, zdst, 4), "dequant rejects NULL src");
}

// ---- synthetic GGUF writer helpers -----------------------------------------

static void wr_u32(FILE *f, uint32_t v) {
    uint8_t b[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    fwrite(b, 1, 4, f);
}

static void wr_u64(FILE *f, uint64_t v) {
    wr_u32(f, (uint32_t)v);
    wr_u32(f, (uint32_t)(v >> 32));
}

static void wr_str(FILE *f, const char *s, size_t n) {
    wr_u64(f, (uint64_t)n);
    if (n > 0) fwrite(s, 1, n, f);
}

static void wr_cstr(FILE *f, const char *s) {
    wr_str(f, s, strlen(s));
}

// ---- GGUF + tokenizer roundtrip & edge cases -------------------------------

static void test_gguf_and_tokenizer(void) {
    char path[] = "/tmp/sg_core_test_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); failures++; return; }
    FILE *f = fdopen(fd, "wb");

    // Build a valid GPT-2 byte-level BPE vocab:
    //  - 256 single-byte tokens (0..255)
    //  - 3 merged tokens: "he" (256), "ll" (257), "hello" (258) -> wait: "he"+"ll"="hell" (258), "hell"+"o"="hello" (259)
    //  - 2 special tokens: "<|eos|>" (type 3, CONTROL) and "<|user|>" (type 4, USER_DEFINED)
    //  - 1 token with truncated UTF-8 lead byte (0xE0) to test decode OOB fix!
    uint32_t b2u[256];
    int next = 0;
    for (int b = 0; b < 256; b++) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        b2u[b] = printable ? (uint32_t)b : (uint32_t)(256 + next++);
    }

    const uint32_t n_vocab = 267;
    const uint32_t n_merges = 4;
    const uint32_t n_tensors = 2;
    const uint32_t n_kv = 4;

    // Header: GGUF v3
    wr_u32(f, 0x46554747u);
    wr_u32(f, 3);
    wr_u64(f, n_tensors);
    wr_u64(f, n_kv);

    // KV 0: general.alignment = 32
    wr_cstr(f, "general.alignment");
    wr_u32(f, SG_GGUF_TYPE_UINT32);
    wr_u32(f, 32);

    // KV 1: tokenizer.ggml.tokens
    wr_cstr(f, "tokenizer.ggml.tokens");
    wr_u32(f, SG_GGUF_TYPE_ARRAY);
    wr_u32(f, SG_GGUF_TYPE_STRING);
    wr_u64(f, n_vocab);
    for (int b = 0; b < 256; b++) {
        uint32_t cp = b2u[b];
        char buf[4];
        size_t len = 0;
        if (cp < 0x80) { buf[0] = (char)cp; len = 1; }
        else { buf[0] = (char)(0xC0 | (cp >> 6)); buf[1] = (char)(0x80 | (cp & 0x3F)); len = 2; }
        wr_str(f, buf, len);
    }
    wr_cstr(f, "he");        // 256
    wr_cstr(f, "ll");        // 257
    wr_cstr(f, "hell");      // 258
    wr_cstr(f, "hello");     // 259
    wr_cstr(f, "<|eos|>");   // 260 (CONTROL)
    wr_cstr(f, "<|user|>");  // 261 (USER_DEFINED)
    {
        const char bad_utf8[1] = { (char)0xE0 };   // 262: truncated 3-byte UTF-8 sequence
        wr_str(f, bad_utf8, 1);
    }
    {
        const char multi[] = { (char)0xC3, (char)0xA9, (char)0xC3, (char)0xA9 }; // 263: two code points
        const char overlong[] = { (char)0xC1, (char)0x81 };                       // 264: overlong 'A'
        const char surrogate[] = { (char)0xED, (char)0xA0, (char)0x80 };          // 265: surrogate
        const char too_large[] = { (char)0xF4, (char)0x90, (char)0x80, (char)0x80 }; // 266: above U+10FFFF
        wr_str(f, multi, sizeof(multi));
        wr_str(f, overlong, sizeof(overlong));
        wr_str(f, surrogate, sizeof(surrogate));
        wr_str(f, too_large, sizeof(too_large));
    }

    // KV 2: tokenizer.ggml.token_type
    wr_cstr(f, "tokenizer.ggml.token_type");
    wr_u32(f, SG_GGUF_TYPE_ARRAY);
    wr_u32(f, SG_GGUF_TYPE_INT32);
    wr_u64(f, n_vocab);
    for (uint32_t i = 0; i < 260; i++) wr_u32(f, 1);
    wr_u32(f, 3);   // <|eos|> CONTROL
    wr_u32(f, 4);   // <|user|> USER_DEFINED
    wr_u32(f, 1);   // bad_utf8 NORMAL
    wr_u32(f, 1);   // multi-codepoint token NORMAL
    wr_u32(f, 1);   // overlong token NORMAL
    wr_u32(f, 1);   // surrogate token NORMAL
    wr_u32(f, 1);   // out-of-range token NORMAL

    // KV 3: tokenizer.ggml.merges
    wr_cstr(f, "tokenizer.ggml.merges");
    wr_u32(f, SG_GGUF_TYPE_ARRAY);
    wr_u32(f, SG_GGUF_TYPE_STRING);
    wr_u64(f, n_merges);
    wr_cstr(f, "h e");
    wr_cstr(f, "l l");
    wr_cstr(f, "he ll");
    wr_cstr(f, "hell o");

    // Tensor 0: "alpha.weight" [4] F32 at offset 0
    wr_cstr(f, "alpha.weight");
    wr_u32(f, 1);
    wr_u64(f, 4);
    wr_u32(f, SG_GGML_TYPE_F32);
    wr_u64(f, 0);

    // Tensor 1: "beta.weight" [4] F32 at offset 32
    wr_cstr(f, "beta.weight");
    wr_u32(f, 1);
    wr_u64(f, 4);
    wr_u32(f, SG_GGML_TYPE_F32);
    wr_u64(f, 32);

    // Align to 32 bytes then write tensor payload
    long pos = ftell(f);
    while (pos % 32 != 0) { fputc(0, f); pos++; }
    const float t0[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float t1[4] = { 5.0f, 6.0f, 7.0f, 8.0f };
    fwrite(t0, sizeof(float), 4, f);
    for (int i = 0; i < 16; i++) fputc(0, f);
    fwrite(t1, sizeof(float), 4, f);
    fclose(f);

    char err[256];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    CHECK(g != NULL, "sg_gguf_open failed: %s", err);
    if (g != NULL) {
        CHECK(sg_gguf_n_tensors(g) == 2, "n_tensors == 2");
        const sg_gguf_tensor_info *ta = sg_gguf_find_tensor(g, "alpha.weight");
        const sg_gguf_tensor_info *tb = sg_gguf_find_tensor(g, "beta.weight");
        const sg_gguf_tensor_info *tc = sg_gguf_find_tensor(g, "missing.weight");
        CHECK(ta != NULL && tb != NULL && tc == NULL, "tensor lookup");
        if (ta != NULL && tb != NULL) {
            const float *da = sg_gguf_tensor_data(g, ta);
            const float *db = sg_gguf_tensor_data(g, tb);
            CHECK(da != NULL && da[0] == 1.0f && da[3] == 4.0f, "tensor alpha data");
            CHECK(db != NULL && db[0] == 5.0f && db[3] == 8.0f, "tensor beta data");
        }

        // Tensor shape and size validation is part of the public reader/model API.
        {
            sg_model model = { .g = g };
            sg_gguf_tensor_info valid = *ta;
            valid.n_dims = 2;
            valid.dims[0] = 4;
            valid.dims[1] = 1;
            CHECK(sg_gguf_tensor_nelements(&valid) == 4, "valid tensor element count");
            CHECK(sg_gguf_tensor_nbytes(&valid) == 16, "valid tensor byte count");

            sg_matrix mat = { 0 };
            float dst[4] = { 0 };
            CHECK(sg_model_matrix_at(&model, &valid, 0, 1, &mat) && mat.n_in == 4 && mat.row_bytes == 16,
                  "valid matrix view");
            CHECK(sg_model_vector(&model, &valid, dst) && dst[0] == 1.0f && dst[3] == 4.0f,
                  "valid vector view");

            sg_gguf_tensor_info bad = valid;
            bad.n_dims = 0;
            CHECK(sg_gguf_tensor_nelements(&bad) == UINT64_MAX, "zero-rank tensor rejected");
            CHECK(sg_gguf_tensor_nbytes(&bad) == UINT64_MAX, "zero-rank byte count rejected");
            CHECK(!sg_model_vector(&model, &bad, dst), "zero-rank vector rejected");

            bad = valid;
            bad.dims[0] = 0;
            CHECK(sg_gguf_tensor_nelements(&bad) == UINT64_MAX, "zero dimension rejected");
            CHECK(!sg_model_vector(&model, &bad, dst), "zero-dimension vector rejected");

            bad = valid;
            bad.dims[0] = UINT64_MAX;
            bad.dims[1] = 2;
            CHECK(sg_gguf_tensor_nelements(&bad) == UINT64_MAX, "overflowing element count rejected");
            CHECK(sg_gguf_tensor_nbytes(&bad) == UINT64_MAX, "overflowing byte count rejected");
            CHECK(!sg_model_matrix_at(&model, &bad, 0, 1, &mat), "overflowing matrix rejected");
            CHECK(!sg_model_vector(&model, &bad, dst), "overflowing vector rejected");

            bad = valid;
            bad.type = SG_GGML_TYPE_Q8_0;
            bad.dims[0] = 31;
            CHECK(sg_gguf_tensor_nbytes(&bad) == UINT64_MAX, "partial quantization block rejected");
            CHECK(!sg_model_vector(&model, &bad, dst), "partial-block vector rejected");

            bad = valid;
            bad.type = 999;
            CHECK(sg_gguf_tensor_data(g, &bad) == NULL, "unknown tensor type has no data pointer");
        }

        sg_tokenizer *tok = sg_tokenizer_init(g, err, sizeof(err));
        CHECK(tok != NULL, "sg_tokenizer_init failed: %s", err);
        if (tok != NULL) {
            // BPE merge: "hello" should collapse to single token 259.
            size_t n = 0;
            uint32_t *ids = sg_tokenizer_encode(tok, "hello", 5, false, &n);
            CHECK(n == 1 && ids != NULL && ids[0] == 259, "hello merged to 259 (n=%zu)", n);
            free(ids);

            // Roundtrip on mixed ASCII + UTF-8 + contractions + punctuation + whitespace
            const char *sample = "hello, world! It's 2026 — café\n  tabs\t\n";
            ids = sg_tokenizer_encode(tok, sample, strlen(sample), false, &n);
            size_t dlen = 0;
            char *dec = sg_tokenizer_decode(tok, ids, n, false, &dlen);
            CHECK(dlen == strlen(sample) && memcmp(dec, sample, dlen) == 0,
                  "tokenizer roundtrip mismatch");
            free(dec);
            free(ids);

            // Special token handling: USER_DEFINED matches even with parse_special=false,
            // CONTROL matches only with parse_special=true.
            const char *sp = "<|user|>hello<|eos|>";
            ids = sg_tokenizer_encode(tok, sp, strlen(sp), true, &n);
            CHECK(n == 3 && ids[0] == 261 && ids[1] == 259 && ids[2] == 260,
                  "parse_special=true tokens (n=%zu)", n);
            free(ids);

            ids = sg_tokenizer_encode(tok, sp, strlen(sp), false, &n);
            CHECK(ids != NULL && n > 3 && ids[0] == 261 && ids[1] == 259,
                  "parse_special=false keeps USER_DEFINED only (n=%zu)", n);
            free(ids);

            // Truncated UTF-8 token (262) must decode safely without reading OOB.
            const uint32_t bad_id = 262;
            dec = sg_tokenizer_decode(tok, &bad_id, 1, true, &dlen);
            CHECK(dec != NULL && dlen == 1 && (uint8_t)dec[0] == 0xE0,
                  "truncated utf8 token decoded safely (len=%zu)", dlen);
            free(dec);

            const uint32_t multi_id = 263, overlong_id = 264;
            dec = sg_tokenizer_decode(tok, &multi_id, 1, true, &dlen);
            CHECK(dec != NULL && dlen == 2 && (uint8_t)dec[0] == 0xE9 && (uint8_t)dec[1] == 0xE9,
                  "multi-codepoint token decoded safely (len=%zu)", dlen);
            free(dec);
            dec = sg_tokenizer_decode(tok, &overlong_id, 1, true, &dlen);
            CHECK(dec != NULL && dlen == 2 && (uint8_t)dec[0] == 0xC1 && (uint8_t)dec[1] == 0x81,
                  "overlong UTF-8 remains invalid bytes (len=%zu)", dlen);
            free(dec);

            const uint32_t surrogate_id = 265, too_large_id = 266;
            dec = sg_tokenizer_decode(tok, &surrogate_id, 1, true, &dlen);
            CHECK(dec != NULL && dlen == 3 && (uint8_t)dec[0] == 0xED && (uint8_t)dec[2] == 0x80,
                  "surrogate UTF-8 remains invalid bytes (len=%zu)", dlen);
            free(dec);
            dec = sg_tokenizer_decode(tok, &too_large_id, 1, true, &dlen);
            CHECK(dec != NULL && dlen == 4 && (uint8_t)dec[0] == 0xF4 && (uint8_t)dec[3] == 0x80,
                  "out-of-range UTF-8 remains invalid bytes (len=%zu)", dlen);
            free(dec);

            sg_tokenizer_free(tok);
        }
        sg_gguf_close(g);
    }

    // Corrupt GGUF with absurd kv count must fail cleanly (not OOM/crash).
    f = fopen(path, "wb");
    wr_u32(f, 0x46554747u);
    wr_u32(f, 3);
    wr_u64(f, 1);
    wr_u64(f, 0xFFFFFFFFull);
    fclose(f);
    CHECK(sg_gguf_open(path, err, sizeof(err)) == NULL, "corrupt kv count rejected");
    CHECK(strstr(err, "absurd kv count") != NULL, "kv count error: %s", err);

    f = fopen(path, "wb");
    wr_u32(f, 0x46554747u);
    wr_u32(f, 3);
    wr_u64(f, 0xFFFFFFFFull);
    wr_u64(f, 0);
    fclose(f);
    CHECK(sg_gguf_open(path, err, sizeof(err)) == NULL && strstr(err, "absurd tensor count") != NULL,
          "corrupt tensor count rejected: %s", err);

    unlink(path);
}

// One shard of a model: a tensor of 4 floats, all of them v.
static void write_shard(const char *path, const char *name, float v) {
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "create %s", path);
    if (f == NULL) return;
    wr_u32(f, 0x46554747u);
    wr_u32(f, 3);
    wr_u64(f, 1);
    wr_u64(f, 0);
    wr_cstr(f, name);
    wr_u32(f, 1);
    wr_u64(f, 4);
    wr_u32(f, SG_GGML_TYPE_F32);
    wr_u64(f, 0);
    while (ftell(f) % 32 != 0) fputc(0, f);
    for (int i = 0; i < 4; i++) fwrite(&v, sizeof(v), 1, f);
    fclose(f);
}

typedef enum {
    MF_VALID, MF_NEGATIVE, MF_OVERSIZE, MF_DERIVED_OVERFLOW, MF_ROPE_NEGATIVE,
    MF_RATIO_OVERSIZE, MF_PLE_LAYER, MF_PLE_WRONG_TYPE, MF_PLE_HEAD_OVERFLOW, MF_PLE_NGRAM_ZERO,
    MF_ZERO_HEAD
} model_fixture_kind;

static void fixture_ple(gg_writer *w, model_fixture_kind kind) {
    uint32_t layers[1] = { kind == MF_PLE_LAYER ? 1 : 0 };
    gw_kv_u32_arr(w, "qwen4exp.ple.layers", layers, 1);
    uint32_t ngram = kind == MF_PLE_HEAD_OVERFLOW ? 4 : 2;
    uint32_t heads = kind == MF_PLE_HEAD_OVERFLOW ? 0x55555556u : 1;
    if (kind == MF_PLE_NGRAM_ZERO) ngram = 0;
    gw_kv_u32(w, "qwen4exp.ple.ngram_size", ngram);
    gw_kv_u32(w, "qwen4exp.ple.heads_per_ngram", heads);
    gw_kv_u32(w, "qwen4exp.ple.conv_kernel", 4);
    gw_kv_u32(w, "qwen4exp.embedding_length_per_layer_input", 4);
    gw_kv_u32(w, "qwen4exp.ple.eos_token_id", 0);
    uint32_t offsets[2] = { 0, 0 }, vocab[2] = { 1, 1 }, mul[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    if (kind == MF_PLE_WRONG_TYPE) {
        float bad_offsets[2] = { 0, 0 };
        gw_kv_f32_arr(w, "qwen4exp.ple.head_offsets", bad_offsets, 2);
    } else {
        gw_kv_u32_arr(w, "qwen4exp.ple.head_offsets", offsets, 2);
    }
    gw_kv_u32_arr(w, "qwen4exp.ple.head_vocab_sizes", vocab, 2);
    gw_kv_u32_arr(w, "qwen4exp.ple.layer_multipliers", mul, 8);
}

static bool write_model_fixture(const char *path, model_fixture_kind kind) {
    gg_writer w = { 0 };
    float data[32] = { 0 };
    gw_kv_u32(&w, "qwen4exp.block_count", 1);
    if (kind == MF_NEGATIVE) gw_kv_i32(&w, "qwen4exp.embedding_length", -1);
    else if (kind == MF_OVERSIZE) gw_kv_u64(&w, "qwen4exp.embedding_length", UINT64_MAX);
    else gw_kv_u32(&w, "qwen4exp.embedding_length", kind == MF_DERIVED_OVERFLOW ? 65536 : 4);
    gw_kv_u32(&w, "qwen4exp.attention.head_count", kind == MF_ZERO_HEAD ? 0 : 1);
    gw_kv_u32(&w, "qwen4exp.attention.head_count_kv", 1);
    gw_kv_u32(&w, "qwen4exp.attention.key_length", 4);
    gw_kv_u32(&w, "qwen4exp.attention.value_length", 4);
    gw_kv_f32(&w, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-5f);
    gw_kv_u32(&w, "qwen4exp.rope.dimension_count", 4);
    gw_kv_f32(&w, "qwen4exp.rope.freq_base", 10000.0f);
    if (kind == MF_ROPE_NEGATIVE) {
        int32_t sections[4] = { -1, 2, 0, 0 };
        gw_kv_i32_arr(&w, "qwen4exp.rope.dimension_sections", sections, 4);
    } else {
        uint32_t sections[4] = { 2, 2, 0, 0 };
        gw_kv_u32_arr(&w, "qwen4exp.rope.dimension_sections", sections, 4);
    }
    gw_kv_u32(&w, "qwen4exp.expert_count", 256);
    gw_kv_u32(&w, "qwen4exp.expert_used_count", 1);
    gw_kv_u32(&w, "qwen4exp.expert_feed_forward_length", 4);
    gw_kv_u32(&w, "qwen4exp.expert_shared_feed_forward_length", 4);
    gw_kv_u32(&w, "qwen4exp.hyper_connection.count", kind == MF_DERIVED_OVERFLOW ? 65536 : 1);
    gw_kv_u32(&w, "qwen4exp.hyper_connection.low_rank", 1);
    gw_kv_u32(&w, "qwen4exp.ssm.conv_kernel", 4);
    gw_kv_u32(&w, "qwen4exp.ssm.inner_size", 4);
    gw_kv_u32(&w, "qwen4exp.ssm.state_size", 4);
    gw_kv_u32(&w, "qwen4exp.ssm.time_step_rank", 1);
    gw_kv_u32(&w, "qwen4exp.ssm.group_count", 1);
    gw_kv_u32(&w, "qwen4exp.attention.indexer.head_count", 1);
    gw_kv_u32(&w, "qwen4exp.attention.indexer.key_length", 4);
    gw_kv_u32(&w, "qwen4exp.attention.indexer.top_k", 1);
    if (kind == MF_RATIO_OVERSIZE) {
        uint64_t ratios[1] = { UINT64_MAX };
        gw_kv_u64_arr(&w, "qwen4exp.attention.compress_ratios", ratios, 1);
    }
    if (kind == MF_PLE_LAYER || kind == MF_PLE_WRONG_TYPE || kind == MF_PLE_HEAD_OVERFLOW || kind == MF_PLE_NGRAM_ZERO)
        fixture_ple(&w, kind);
    gw_tensor(&w, "token_embd.weight", SG_GGML_TYPE_F32, 4, 8, data, sizeof(data));
    return gw_write(&w, path);
}

static void test_model_metadata(void) {
    static const struct { model_fixture_kind kind; const char *name; bool valid; } cases[] = {
        { MF_VALID, "valid metadata", true },
        { MF_NEGATIVE, "negative scalar", false },
        { MF_OVERSIZE, "overflowing scalar", false },
        { MF_DERIVED_OVERFLOW, "overflowing derived dimension", false },
        { MF_ROPE_NEGATIVE, "negative RoPE section", false },
        { MF_RATIO_OVERSIZE, "overflowing compression ratio", false },
        { MF_PLE_LAYER, "PLE layer outside model", false },
        { MF_PLE_WRONG_TYPE, "non-integer PLE array", false },
        { MF_PLE_HEAD_OVERFLOW, "overflowing PLE head count", false },
        { MF_PLE_NGRAM_ZERO, "zero PLE n-gram", false },
        { MF_ZERO_HEAD, "zero attention head count", false },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char path[] = "/tmp/sg_model_fixture_XXXXXX";
        int fd = mkstemp(path);
        CHECK(fd >= 0, "create model fixture %s", cases[i].name);
        if (fd < 0) continue;
        close(fd);
        CHECK(write_model_fixture(path, cases[i].kind), "write model fixture %s", cases[i].name);
        char err[256] = "";
        sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
        CHECK(g != NULL, "open model fixture %s: %s", cases[i].name, err);
        if (g != NULL) {
            sg_model m;
            bool ok = sg_model_init(&m, g, err, sizeof(err));
            if (cases[i].valid) {
                CHECK(ok, "valid model rejected: %s", err);
                if (ok) CHECK(m.hp.n_embd_out == 4 && m.hp.ssm_conv_dim == 12 && m.hp.n_vocab == 8,
                              "valid derived dimensions");
            } else {
                CHECK(!ok, "invalid model accepted: %s", cases[i].name);
            }
            sg_gguf_close(g);
        }
        unlink(path);
    }
}

typedef enum { MT_BAD_ALIGNMENT, MT_TRUNCATED, MT_OVERFLOW, MT_UNKNOWN_TYPE, MT_OUT_OF_BOUNDS } malformed_tensor_kind;

static void write_malformed_tensor_fixture(const char *path, malformed_tensor_kind kind) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) return;
    wr_u32(f, 0x46554747u);
    wr_u32(f, 3);
    wr_u64(f, 1);
    wr_u64(f, 1);
    wr_cstr(f, "general.alignment");
    wr_u32(f, SG_GGUF_TYPE_UINT32);
    wr_u32(f, 32);
    wr_cstr(f, "bad.weight");
    wr_u32(f, kind == MT_OVERFLOW ? 2 : 1);
    if (kind == MT_OVERFLOW) {
        wr_u64(f, UINT64_MAX);
        wr_u64(f, 2);
    } else {
        wr_u64(f, kind == MT_TRUNCATED ? 1 : 4);
    }
    wr_u32(f, kind == MT_UNKNOWN_TYPE ? 999 : SG_GGML_TYPE_F32);
    wr_u64(f, kind == MT_BAD_ALIGNMENT ? 1 : kind == MT_OUT_OF_BOUNDS ? 1024 : 0);
    while (ftell(f) % 32 != 0) fputc(0, f);
    // One F32 element needs four bytes; the truncated fixture supplies only two.
    const size_t payload = kind == MT_TRUNCATED ? 2 : 32;
    for (size_t i = 0; i < payload; i++) fputc(0, f);
    fclose(f);
}

static void test_malformed_tensors(void) {
    static const struct { malformed_tensor_kind kind; const char *name; bool open_ok; } cases[] = {
        { MT_BAD_ALIGNMENT, "misaligned tensor offset", false },
        { MT_TRUNCATED, "truncated tensor data", true },
        { MT_OVERFLOW, "overflowing tensor dimensions", true },
        { MT_UNKNOWN_TYPE, "unknown tensor type", true },
        { MT_OUT_OF_BOUNDS, "tensor offset beyond file", true },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char path[] = "/tmp/sg_bad_tensor_XXXXXX";
        int fd = mkstemp(path);
        CHECK(fd >= 0, "create malformed fixture %s", cases[i].name);
        if (fd < 0) continue;
        close(fd);
        write_malformed_tensor_fixture(path, cases[i].kind);
        char err[256] = "";
        sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
        CHECK((g != NULL) == cases[i].open_ok, "unexpected open result for %s: %s", cases[i].name, err);
        if (g != NULL) {
            const sg_gguf_tensor_info *t = sg_gguf_tensor_at(g, 0);
            if (cases[i].kind == MT_TRUNCATED && t != NULL)
                CHECK(sg_gguf_tensor_nbytes(t) == 4, "truncated fixture requires four bytes");
            if (cases[i].kind == MT_OUT_OF_BOUNDS && t != NULL)
                CHECK(sg_gguf_tensor_file_offset(g, t) == UINT64_MAX, "out-of-bounds file offset rejected");
            CHECK(t != NULL && sg_gguf_tensor_data(g, t) == NULL, "invalid tensor data accepted: %s", cases[i].name);
            sg_gguf_close(g);
        }
        unlink(path);
    }
}

static void test_serve_protocol(void) {
    uint32_t ids[4] = { 0 };
    sg_sv_request req;
    char err[128];
    const char *valid = "G 10 0.7 0.9 5 42 3 1 2 3";
    CHECK(sg_sv_parse_g(valid, ids, 4, &req, err, sizeof(err)), "valid G request: %s", err);
    CHECK(req.max_new == 10 && req.temp == 0.7 && req.top_p == 0.9 && req.top_k == 5 &&
          req.seed == 42 && req.n_prompt == 3 && ids[0] == 1 && ids[1] == 2 && ids[2] == 3,
          "valid G fields and ids");
    const char *empty = "G 0 0 1 0 0 0";
    CHECK(sg_sv_parse_g(empty, ids, 4, &req, err, sizeof(err)) && req.n_prompt == 0,
          "empty prompt request parses for backend range check");
    const char *bad[] = {
        "G 10 nan 0.9 5 42 1 1", "G 10 1 nan 5 42 1 1",
        "G 10 inf 0.9 5 42 1 1", "G 10 1 inf 5 42 1 1",
        "G -1 1 1 5 42 1 1", "G 10 -1 1 5 42 1 1",
        "G 10 1 0 5 42 1 1", "G 10 1 1.1 5 42 1 1",
        "G 10 1 1 -1 42 1 1", "G 10 1 1 5 -1 1 1",
        "G 10 1 1 5 42 -1", "G 10 1 1 5 42 1",
        "G 10 1 1 5 42 1 1 2", "G 10 1 1 5 42 1 x",
        "G 10 1 1 5 42 1 1 junk", "G 10 1 1 5 42 2 1",
        "G 10 1 1 5 42 1 4294967296", "G 10 1 1 5 42 1 1 2 3",
        "G 4294967296 1 1 5 42 1 1", "G 10 1 1 4294967296 42 1 1",
        "G 10 1 1 5 18446744073709551616 1 1",
        "G 1.5 1 1 5 42 1 1", "G 10 1 1 1.5 42 1 1",
        "G 10 1 1 5 1.5 1 1", "G 10 1 1 5 42 1.5 1",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        CHECK(!sg_sv_parse_g(bad[i], ids, 4, &req, err, sizeof(err)), "invalid G accepted: %s", bad[i]);
    CHECK(!sg_sv_parse_g("G 10 1 1 5 42 2 1 2", ids, 1, &req, err, sizeof(err)) && req.n_prompt == 2,
          "prompt capacity overflow rejected with prompt count preserved");

    // E (encode) protocol parser: strict unsigned bounds and no trailing garbage.
    uint64_t elen = 0;
    CHECK(sg_sv_parse_e("E 0", 1024, &elen, err, sizeof(err)) && elen == 0, "E 0 accepted");
    CHECK(sg_sv_parse_e("E 1024", 1024, &elen, err, sizeof(err)) && elen == 1024, "E max accepted");
    const char *bad_e[] = { "E", "E ", "E -1", "E abc", "E 1025", "E 10 extra", "E10", "X 10", "E 1.5" };
    for (size_t i = 0; i < sizeof(bad_e) / sizeof(bad_e[0]); i++)
        CHECK(!sg_sv_parse_e(bad_e[i], 1024, &elen, err, sizeof(err)), "invalid E accepted: %s", bad_e[i]);

    // Large-vocab top_p / top_k sampling accuracy (histogram + radix fast paths).
    {
        const uint32_t V = 4096;
        float *big = malloc((size_t)V * sizeof(float));
        for (uint32_t i = 0; i < V; i++) big[i] = -10.0f;
        big[7] = 10.0f;
        big[999] = 9.8f;
        big[3500] = 9.6f;
        uint64_t r = 12345;
        bool ok_top = true;
        for (int i = 0; i < 100; i++) {
            const uint32_t tok = sg_sv_sample(big, V, 1.0, 0.90, 0, &r);
            if (tok != 7 && tok != 999 && tok != 3500) { ok_top = false; break; }
        }
        CHECK(ok_top, "large-vocab top_k=0 top_p=0.90 concentrates on top 3 tokens");
        CHECK(sg_sv_sample(big, V, 0.0, 0.95, 20, &r) == 7, "AVX2 greedy argmax finds peak");
        free(big);
    }

    float sample_lg[4] = { 1, 2, 3, 4 };
    uint64_t sample_rng = 1;
    CHECK(sg_sv_sample(sample_lg, 4, NAN, 1, 0, &sample_rng) == 3, "NaN temperature uses safe argmax");
    CHECK(sg_sv_sample(sample_lg, 4, 1, NAN, 0, &sample_rng) == 3, "NaN top_p uses safe argmax");
    CHECK(sg_sv_sample(sample_lg, 4, 1, 0, 0, &sample_rng) == 3, "zero top_p uses safe argmax");
    CHECK(sg_sv_sample(sample_lg, 4, -1, 1, 0, &sample_rng) == 3, "negative temperature uses safe argmax");
    float nonfinite_lg[4] = { NAN, 1, 2, 3 };
    CHECK(sg_sv_sample(nonfinite_lg, 4, 1, 1, 0, &sample_rng) == 3, "non-finite logits use finite argmax");
    CHECK(sg_sv_sample(NULL, 4, 1, 1, 0, &sample_rng) == 0, "NULL logits are safe");
    CHECK(sg_sv_sample(sample_lg, 4, 1, 1, 0, NULL) == 3, "NULL RNG uses safe argmax");
    float all_nonfinite[2] = { NAN, NAN };
    CHECK(sg_sv_sample(all_nonfinite, 2, 1, 1, 0, &sample_rng) == 0, "all non-finite logits are safe");
}

static void test_expert_index(void) {
    typedef struct { uint32_t layer, expert; } index_record;
    enum { N_LAYER = 3 };
    index_record records[N_LAYER * SG_EXPERT_STRIDE];
    for (uint32_t il = 0; il < N_LAYER; il++) {
        for (uint32_t e = 0; e < SG_EXPERT_STRIDE; e++) {
            records[sg_expert_index(il, e)] = (index_record){ il, e };
        }
    }
    for (uint32_t il = 0; il < N_LAYER; il++) {
        for (uint32_t e = 0; e < SG_EXPERT_STRIDE; e++) {
            const index_record *r = &records[sg_expert_index(il, e)];
            CHECK(r->layer == il && r->expert == e, "location index layer %u expert %u", il, e);
        }
    }
    CHECK(sg_expert_index(1, 0) == SG_EXPERT_STRIDE, "second layer starts at fixed stride");
    CHECK(sg_expert_index(2, SG_EXPERT_STRIDE - 1) == 2 * SG_EXPERT_STRIDE + SG_EXPERT_STRIDE - 1,
          "last location index");
}

static void test_routing_shape(void) {
    sg_hparams h = { 0 };
    CHECK(!sg_model_routing_shape_ok(NULL), "NULL routing shape rejected");
    CHECK(!sg_model_routing_shape_ok(&h), "zero experts rejected");
    h.n_expert = 256;
    h.n_expert_used = 1;
    CHECK(sg_model_routing_shape_ok(&h), "256 experts with one used accepted");
    h.n_expert_used = 8;
    CHECK(sg_model_routing_shape_ok(&h), "eight used experts accepted");
    h.n_expert_used = 0;
    CHECK(!sg_model_routing_shape_ok(&h), "zero used experts rejected");
    h.n_expert_used = 9;
    CHECK(!sg_model_routing_shape_ok(&h), "more than eight used experts rejected");
    h.n_expert = 128;
    h.n_expert_used = 1;
    CHECK(!sg_model_routing_shape_ok(&h), "non-256 expert count rejected");
}

static void test_sampler_and_safety(void) {
    // 1. sg_slab_take alignment wraparound must fail cleanly.
    sg_slab sl = { .size = 1024, .used = UINT64_MAX - 8 };
    uint64_t off = 99;
    CHECK(!sg_slab_take(&sl, 16, 16, &off), "slab alignment wraparound rejected");
    CHECK(sl.used == UINT64_MAX - 8 && off == 99, "slab state unchanged on wraparound");

    // 2. shards in a directory whose own name has -of- in it
    char err[256] = "", dir[] = "/tmp/sengine-1-of-2-XXXXXX", part[2][64];
    CHECK(mkdtemp(dir) != NULL, "mkdtemp");
    for (uint32_t i = 0; i < 2; i++) {
        snprintf(part[i], sizeof(part[i]), "%s/m-%05u-of-00002.gguf", dir, i + 1);
        write_shard(part[i], i == 0 ? "first.weight" : "second.weight", (float)(i + 1));
    }
    sg_gguf *g = sg_gguf_open(part[0], err, sizeof(err));
    CHECK(g != NULL, "two shards: %s", err);
    if (g != NULL) {
        const sg_gguf_tensor_info *a = sg_gguf_find_tensor(g, "first.weight"), *b = sg_gguf_find_tensor(g, "second.weight");
        CHECK(sg_gguf_n_tensors(g) == 2 && a != NULL && b != NULL, "the tensors of both shards");
        const float *fa = a ? sg_gguf_tensor_data(g, a) : NULL, *fb = b ? sg_gguf_tensor_data(g, b) : NULL;
        CHECK(fa != NULL && fa[0] == 1.0f && fb != NULL && fb[0] == 2.0f, "each from its own shard");
        sg_gguf_close(g);
    }

    // With the first shard gone the open fails before the second was tried, and
    // must close only what it opened: descriptor 0 is ours, whatever stdin was.
    unlink(part[0]);
    const int was = dup(0), null = open("/dev/null", O_RDONLY);
    CHECK(null == 0 || dup2(null, 0) == 0, "descriptor 0");
    CHECK(sg_gguf_open(part[0], err, sizeof(err)) == NULL && strstr(err, part[0]) != NULL, "missing shard: %s", err);
    CHECK(fcntl(0, F_GETFD) != -1, "descriptor 0 is still open");
    if (null > 0) close(null);
    if (was >= 0) { dup2(was, 0); close(was); } else close(0);
    unlink(part[1]);
    rmdir(dir);

    // 3. sg_sv_sample edge cases: n==0, rng==0, greedy, top_k==0 (>64), top_k==100.
    uint64_t rng = 0;
    float dummy = 1.0f;
    CHECK(sg_sv_sample(&dummy, 0, 1.0, 0.9, 0, &rng) == 0, "sample n==0 safe");

    float lg[128];
    for (uint32_t i = 0; i < 128; i++) lg[i] = (float)i * 0.01f; // max at 127
    CHECK(sg_sv_sample(lg, 128, 0.0, 1.0, 0, &rng) == 127, "greedy argmax");

    // With flat logits over 128 tokens and top_k==0, sampling must be able to pick indices < 64.
    for (uint32_t i = 0; i < 128; i++) lg[i] = 0.0f;
    rng = 0;
    bool saw_low = false, saw_high = false;
    for (int trial = 0; trial < 200; trial++) {
        const uint32_t tok = sg_sv_sample(lg, 128, 1.0, 1.0, 0, &rng);
        CHECK(tok < 128, "top_k=0 token in bounds");
        if (tok < 64) saw_low = true;
        else saw_high = true;
    }
    CHECK(saw_low && saw_high, "top_k=0 covers full vocab past 64");

    // With top_k==100 and flat logits, token 27..127 (or 0..99) should be sampled.
    saw_low = saw_high = false;
    for (int trial = 0; trial < 200; trial++) {
        const uint32_t tok = sg_sv_sample(lg, 128, 1.0, 1.0, 100, &rng);
        CHECK(tok < 128, "top_k=100 token in bounds");
        if (tok < 64) saw_low = true;
        else saw_high = true;
    }
    CHECK(saw_low && saw_high, "top_k=100 covers > 64");
}

// Drafts from the text: against a plain search for the longest earlier run.
static void test_lookup(void) {
    static lk_text l, k;
    uint32_t t[900], out[7], seed = 7;
    float p[7];
    for (int i = 0; i < 900; i++) { seed = seed * 1103515245u + 12345u; t[i] = i >= 500 && i < 700 ? t[i - 400] : (seed >> 16) % 6; }
    CHECK(lk_add(&l, t, 2) && lk_find(&l, 7, out, p) == 0, "two tokens: nothing to look up");
    lk_cut(&l, 0);
    for (uint32_t n = 0; n < 900; n++) {
        CHECK(lk_add(&l, t + n, 1) && l.n == n + 1, "add");
        const uint32_t got = lk_find(&l, 7, out, p);
        uint32_t best = 0, at = 0, tries = 0;
        for (uint32_t e = n; e-- > 0 && tries < 64;) {   // runs that end at e, from the latest on
            uint32_t len = 0;
            while (len < LK_LEN && len <= e && t[e - len] == t[n - len]) len++;
            tries += len >= LK_MIN;
            if (len > best) { best = len; at = e + 1; }
        }
        CHECK((got > 0) == (best >= LK_MIN), "found at %u", n);
        if (got == 0) continue;
        CHECK(l.len == best, "length of the run at %u: %u, %u", n, l.len, best);
        for (uint32_t i = 0; i < got && at + i <= n; i++) CHECK(out[i] == t[at + i], "draft %u at %u", i, n);
        for (uint32_t i = 0; i < got; i++) CHECK(p[i] > 0 && p[i] <= 1, "chance");
    }
    // cut and set leave the same state as a new text
    lk_cut(&l, 300);
    CHECK(lk_set(&l, t, 650) && lk_add(&k, t, 650), "set");
    CHECK(l.n == 650 && memcmp(l.head, k.head, sizeof(l.head)) == 0 && memcmp(l.prev, k.prev, 650 * 4) == 0, "cut undoes add");
    uint32_t a[7], b[7];
    float q[7];
    CHECK(lk_find(&l, 7, a, p) == 7 && lk_find(&k, 7, b, q) == 7 && memcmp(a, b, sizeof(a)) == 0, "same drafts");
    // a loop goes on with itself
    const uint32_t two[8] = { 1, 2, 1, 2, 1, 2, 1, 2 };
    lk_set(&k, two, 8);
    CHECK(lk_find(&k, 7, b, q) == 7 && b[0] == 1 && b[1] == 2 && b[6] == 1, "loop");
    const float before = q[0];
    for (int i = 0; i < 20; i++) lk_learn(&k, 1, 0);
    lk_find(&k, 1, b, q);
    CHECK(q[0] < before / 2, "wrong drafts lower the chance");
    lk_free(&l); lk_free(&k);
}

static void cpu_for_inc(void *ctx, size_t idx) {
    _Atomic uint32_t *seen = (_Atomic uint32_t *)ctx;
    atomic_fetch_add(&seen[idx], 1);
}

static void test_cpu_budget(void) {
    sg_cpu_target t = { 0 };
    CHECK(sg_cpu_parse_spec("4.5", &t) && t.active && t.threads == 5 &&
          fabs(t.duty - 0.9) < 1e-6 && fabs(t.eff_cpus - 4.5) < 1e-6, "parse 4.5 -> 5w @ 90%%");
    CHECK(sg_cpu_parse_spec("15.99", &t) && t.active && t.threads == 16 &&
          fabs(t.eff_cpus - 15.99) < 1e-6 && fabs(t.duty - 15.99 / 16.0) < 1e-6, "parse 15.99 -> 16w @ 99.94%%");
    CHECK(sg_cpu_parse_spec("0.01", &t) && t.active && t.threads == 1 &&
          fabs(t.eff_cpus - 0.01) < 1e-6 && fabs(t.duty - 0.01) < 1e-6, "parse 0.01 -> 1w @ 1%%");
    CHECK(sg_cpu_parse_spec("0.99", &t) && t.active && t.threads == 1 &&
          fabs(t.eff_cpus - 0.99) < 1e-6 && fabs(t.duty - 0.99) < 1e-6, "parse 0.99 -> 1w @ 99%%");
    CHECK(sg_cpu_parse_spec("8@50", &t) && t.active && t.threads == 8 &&
          fabs(t.duty - 0.5) < 1e-6 && fabs(t.eff_cpus - 4.0) < 1e-6, "parse 8@50 -> 8w @ 50%%");
    CHECK(sg_cpu_parse_spec("8@50%", &t) && t.active && t.threads == 8 &&
          fabs(t.duty - 0.5) < 1e-6, "parse 8@50%%");
    CHECK(sg_cpu_parse_spec("8@1%", &t) && t.active && t.threads == 8 &&
          fabs(t.duty - 0.01) < 1e-6 && fabs(t.eff_cpus - 0.08) < 1e-6, "parse 8@1%% -> 8w @ 1%%");
    CHECK(sg_cpu_parse_spec("8@0.01", &t) && t.active && t.threads == 8 &&
          fabs(t.duty - 0.01) < 1e-6, "parse 8@0.01");
    CHECK(sg_cpu_parse_spec("16@99%", &t) && t.active && t.threads == 16 &&
          fabs(t.duty - 0.99) < 1e-6 && fabs(t.eff_cpus - 15.84) < 1e-6, "parse 16@99%%");
    CHECK(sg_cpu_parse_spec("8@0.5", &t) && t.active && t.threads == 8 &&
          fabs(t.duty - 0.5) < 1e-6, "parse 8@0.5");
    CHECK(sg_cpu_parse_spec("0", &t) && !t.active, "parse 0 -> off");
    CHECK(sg_cpu_parse_spec("off", &t) && !t.active, "parse off -> off");
    const char *bad_specs[] = { "", "0@50", "17", "17@50", "8@101", "8@0.005", "0.005", "-1", "nan", "8@bad", "4.5x" };
    for (size_t i = 0; i < sizeof(bad_specs) / sizeof(bad_specs[0]); i++) {
        CHECK(!sg_cpu_parse_spec(bad_specs[i], &t), "reject invalid cpu spec %s", bad_specs[i]);
    }

    // Dynamic v2 context curve: cool 16t starts at 15.75t, prefill > decode, scales down with ctx.
    sg_cpu_dyn_state st = { 0 };
    sg_cpu_dyn_in in = {
        .phase = SG_CPU_PHASE_PREFILL, .style = SG_CPU_STYLE_THREADS,
        .active_ctx = 2048, .max_threads = 16, .min_cpus = 1.0,
        .gpu_temp_c = 60, .xcpm_cpu = 80, .xcpm_gpu = 80, .now_s = 10.0,
    };
    sg_cpu_target p_short = { 0 }, p_med = { 0 }, p_long = { 0 }, d_short = { 0 }, d_long = { 0 };
    sg_cpu_dynamic_compute(&in, &st, &p_short);
    CHECK(fabs(p_short.eff_cpus - 15.99) < 1e-6 && p_short.threads == 16, "cool 16t short prefill uses 15.99t");
    in.active_ctx = 16384; sg_cpu_dynamic_compute(&in, &st, &p_med);
    in.active_ctx = 65536; sg_cpu_dynamic_compute(&in, &st, &p_long);
    in.phase = SG_CPU_PHASE_DECODE; in.active_ctx = 2048; sg_cpu_dynamic_compute(&in, &st, &d_short);
    in.active_ctx = 65536; sg_cpu_dynamic_compute(&in, &st, &d_long);
    CHECK(p_short.eff_cpus > p_med.eff_cpus && p_med.eff_cpus > p_long.eff_cpus,
          "prefill scales down smoothly with context length");
    CHECK(p_short.eff_cpus > d_short.eff_cpus && p_long.eff_cpus > d_long.eff_cpus && d_short.eff_cpus > d_long.eff_cpus,
          "prefill > decode and decode scales down with context");

    // Asymmetric EMA: heating attacks quickly, cooling releases slowly.
    st = (sg_cpu_dyn_state){ 0 };
    in.phase = SG_CPU_PHASE_PREFILL; in.active_ctx = 16384;
    in.gpu_temp_c = 60; in.xcpm_cpu = 80; in.now_s = 10.0;
    sg_cpu_target cool0 = { 0 }, hot1 = { 0 }, cool_fast = { 0 }, cool_later = { 0 };
    sg_cpu_dynamic_compute(&in, &st, &cool0);
    in.gpu_temp_c = 82; in.xcpm_cpu = 140; in.now_s = 14.0;
    sg_cpu_dynamic_compute(&in, &st, &hot1);
    const double p_hot = st.pressure;
    CHECK(p_hot > 0.70 && hot1.eff_cpus < cool0.eff_cpus * 0.70, "hot spike attacks rapidly");
    in.gpu_temp_c = 60; in.xcpm_cpu = 80; in.now_s = 16.0;
    sg_cpu_dynamic_compute(&in, &st, &cool_fast);
    CHECK(st.pressure > p_hot * 0.75, "cooling releases slowly over 2s");
    in.now_s = 60.0;
    sg_cpu_dynamic_compute(&in, &st, &cool_later);
    CHECK(st.pressure < 0.15 && cool_later.eff_cpus > hot1.eff_cpus, "recovers smoothly after sustained cooling");

    // Duty style holds threads=max_threads (16) and varies duty %.
    st = (sg_cpu_dyn_state){ 0 };
    in.style = SG_CPU_STYLE_DUTY; in.max_threads = 16; in.active_ctx = 16384;
    in.gpu_temp_c = 74; in.xcpm_cpu = 120; in.now_s = 70.0;
    sg_cpu_target duty_t = { 0 };
    sg_cpu_dynamic_compute(&in, &st, &duty_t);
    CHECK(duty_t.threads == 16 && duty_t.duty < 0.70 && duty_t.duty > 0.25,
          "duty style keeps 16 threads and modulates duty smoothly");

    // Hybrid style: 16w@98.4% cool prefill, glides down to ~8w@50% hot prefill, 2-4w decode.
    st = (sg_cpu_dyn_state){ 0 };
    in.style = SG_CPU_STYLE_HYBRID; in.phase = SG_CPU_PHASE_PREFILL;
    in.active_ctx = 2048; in.gpu_temp_c = 60; in.xcpm_cpu = 80; in.now_s = 80.0;
    sg_cpu_target hyb_cool = { 0 }, hyb_hot = { 0 }, hyb_dec = { 0 };
    sg_cpu_dynamic_compute(&in, &st, &hyb_cool);
    CHECK(hyb_cool.threads == 16 && fabs(hyb_cool.eff_cpus - 15.99) < 1e-6, "hybrid cool prefill starts at 15.99t");
    in.active_ctx = 16384; in.gpu_temp_c = 84; in.xcpm_cpu = 150; in.now_s = 90.0;
    sg_cpu_dynamic_compute(&in, &st, &hyb_hot);
    CHECK(hyb_hot.threads <= 10 && hyb_hot.threads >= 8 && hyb_hot.duty <= 0.65,
          "hybrid hot prefill glides to ~8w @ ~37-55%%");
    in.phase = SG_CPU_PHASE_DECODE;
    sg_cpu_dynamic_compute(&in, &st, &hyb_dec);
    CHECK(hyb_dec.threads >= 1 && hyb_dec.threads <= 4 && hyb_dec.eff_cpus < hyb_hot.eff_cpus,
          "hybrid hot decode stays 1-4w");

    // 128k hot prefill keeps >= 2.99t staging floor and default thermal breath is opt-in (0.0).
    in.phase = SG_CPU_PHASE_PREFILL; in.active_ctx = 131072;
    in.gpu_temp_c = 84; in.xcpm_cpu = 150; in.now_s = 100.0;
    sg_cpu_target hyb_128k = { 0 };
    sg_cpu_dynamic_compute(&in, &st, &hyb_128k);
    CHECK(hyb_128k.eff_cpus >= 2.99 && hyb_128k.threads >= 8,
          "128k hot prefill retains >=2.99t staging floor");
    CHECK(sg_cpu_thermal_breath(5.0) == 0.0, "thermal breath off unless SG_CPU_BREATH set");

    // Every dynamic target stays strictly on the .01..99 fractional scale across temps/contexts/phases.
    bool all_frac = true;
    for (int temp = 55; temp <= 90; temp += 5) {
        for (uint32_t ctx = 1024; ctx <= 131072; ctx *= 4) {
            sg_cpu_dyn_state sw = { 0 };
            sg_cpu_dyn_in sin = {
                .phase = SG_CPU_PHASE_PREFILL, .style = SG_CPU_STYLE_HYBRID,
                .active_ctx = ctx, .max_threads = 16, .min_cpus = 0.01,
                .gpu_temp_c = temp, .xcpm_cpu = temp + 40, .xcpm_gpu = temp + 40, .now_s = 10.0,
            };
            for (int ph = 0; ph < 3; ph++) {
                sin.phase = (sg_cpu_phase)ph;
                sg_cpu_target out_t = { 0 };
                sg_cpu_dynamic_compute(&sin, &sw, &out_t);
                const int cents = (int)llround(out_t.eff_cpus * 100.0);
                const int rem = cents % 100;
                if (cents < 1 || cents > 1599 || rem < 1 || rem > 99 || out_t.duty < 0.01 - 1e-6 || out_t.duty >= 1.0) {
                    all_frac = false;
                }
            }
        }
    }
    CHECK(all_frac, "all dynamic targets stay strictly on .01..99 fractional scale");

    // Sub-core .01 floor is reachable when min_cpus=0.01 on 1t cap.
    sg_cpu_dyn_state st1 = { 0 };
    sg_cpu_dyn_in in1 = {
        .phase = SG_CPU_PHASE_DECODE, .style = SG_CPU_STYLE_THREADS,
        .active_ctx = 131072, .max_threads = 1, .min_cpus = 0.01,
        .gpu_temp_c = 90, .xcpm_cpu = 160, .xcpm_gpu = 160, .now_s = 10.0,
    };
    sg_cpu_target sub1 = { 0 };
    sg_cpu_dynamic_compute(&in1, &st1, &sub1);
    CHECK(sub1.threads == 1 && sub1.eff_cpus >= 0.01 && sub1.eff_cpus <= 0.99,
          "1t hot decode stays in .01..99 sub-core range");

    // Range parser & dynamic band glide (e.g. 7.01-7.99 / 7.01..7.99 / 7.x).
    double rlo = 0.0, rhi = 0.0;
    CHECK(sg_cpu_parse_range("7.01-7.99", &rlo, &rhi) && fabs(rlo - 7.01) < 1e-6 && fabs(rhi - 7.99) < 1e-6,
          "parse range 7.01-7.99");
    CHECK(sg_cpu_parse_range("7.01..7.99", &rlo, &rhi) && fabs(rlo - 7.01) < 1e-6 && fabs(rhi - 7.99) < 1e-6,
          "parse range 7.01..7.99");
    CHECK(sg_cpu_parse_range("7.x", &rlo, &rhi) && fabs(rlo - 7.01) < 1e-6 && fabs(rhi - 7.99) < 1e-6,
          "parse band shorthand 7.x -> 7.01..7.99");
    CHECK(sg_cpu_parse_range("0.x", &rlo, &rhi) && fabs(rlo - 0.01) < 1e-6 && fabs(rhi - 0.99) < 1e-6,
          "parse band shorthand 0.x -> 0.01..0.99");
    CHECK(!sg_cpu_parse_range("7.99-7.01", &rlo, &rhi) && !sg_cpu_parse_range("16.x", &rlo, &rhi) &&
          !sg_cpu_parse_range("7.5", &rlo, &rhi), "reject invalid ranges");

    sg_cpu_dyn_state stb = { 0 };
    sg_cpu_dyn_in inb = {
        .phase = SG_CPU_PHASE_PREFILL, .style = SG_CPU_STYLE_HYBRID,
        .active_ctx = 2048, .max_threads = 16, .min_cpus = 0.50,
        .gpu_temp_c = 58, .xcpm_cpu = 70, .xcpm_gpu = 70, .now_s = 10.0,
        .range_lo = 7.01, .range_hi = 7.99,
    };
    sg_cpu_target b_cool = { 0 }, b_mid = { 0 }, b_hot = { 0 };
    sg_cpu_dynamic_compute(&inb, &stb, &b_cool);
    CHECK(b_cool.threads == 8 && fabs(b_cool.eff_cpus - 7.99) < 1e-6, "7.01..7.99 cool/2k -> 7.99t (8w)");
    inb.active_ctx = 16384; inb.gpu_temp_c = 75; inb.xcpm_cpu = 120; inb.now_s = 30.0;
    sg_cpu_dynamic_compute(&inb, &stb, &b_mid);
    CHECK(b_mid.threads == 8 && b_mid.eff_cpus > 7.10 && b_mid.eff_cpus < 7.90,
          "7.01..7.99 warm/16k glides smoothly inside band");
    inb.active_ctx = 131072; inb.gpu_temp_c = 86; inb.xcpm_cpu = 155; inb.now_s = 60.0;
    sg_cpu_dynamic_compute(&inb, &stb, &b_hot);
    CHECK(b_hot.threads == 8 && fabs(b_hot.eff_cpus - 7.01) < 0.03,
          "7.01..7.99 hot/128k glides down to 7.01t (8w)");

    // sg_cpu_for and sg_cpu_for_io run every index exactly once.
    enum { N_ITEMS = 256 };
    _Atomic uint32_t seen[N_ITEMS];
    for (size_t i = 0; i < N_ITEMS; i++) atomic_init(&seen[i], 0);
    sg_cpu_for(SG_CPU_PHASE_PREFILL, N_ITEMS, cpu_for_inc, seen);
    bool all_once = true;
    for (size_t i = 0; i < N_ITEMS; i++) if (atomic_load(&seen[i]) != 1) all_once = false;
    CHECK(all_once, "sg_cpu_for executes every index once");

    for (size_t i = 0; i < N_ITEMS; i++) atomic_init(&seen[i], 0);
    sg_cpu_for_io(SG_CPU_PHASE_DECODE, N_ITEMS, cpu_for_inc, seen);
    all_once = true;
    for (size_t i = 0; i < N_ITEMS; i++) if (atomic_load(&seen[i]) != 1) all_once = false;
    CHECK(all_once, "sg_cpu_for_io executes every index once");
}

int main(void) {
    test_slab();
    test_cpu_and_dequant();
    test_gguf_and_tokenizer();
    test_model_metadata();
    test_malformed_tensors();
    test_serve_protocol();
    test_expert_index();
    test_routing_shape();
    test_sampler_and_safety();
    test_lookup();
    test_cpu_budget();
    if (failures == 0) printf("test_core: OK\n");
    return failures == 0 ? 0 : 1;
}
