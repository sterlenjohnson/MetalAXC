// Host-only unit tests for core C modules: slab, cpu, dequant, gguf, tokenizer.
// No model file and no GPU required.

#include "cpu.h"
#include "dequant.h"
#include "gguf.h"
#include "governor.h"
#include "slab.h"
#include "tokenizer.h"

#include <math.h>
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

    const uint32_t n_vocab = 263;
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

    // KV 2: tokenizer.ggml.token_type
    wr_cstr(f, "tokenizer.ggml.token_type");
    wr_u32(f, SG_GGUF_TYPE_ARRAY);
    wr_u32(f, SG_GGUF_TYPE_INT32);
    wr_u64(f, n_vocab);
    for (uint32_t i = 0; i < 260; i++) wr_u32(f, 1);
    wr_u32(f, 3);   // <|eos|> CONTROL
    wr_u32(f, 4);   // <|user|> USER_DEFINED
    wr_u32(f, 1);   // bad_utf8 NORMAL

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
        sg_gguf_shed_cache(g);   // must be safe on a live mapping
        const sg_gguf_tensor_info *ta = sg_gguf_find_tensor(g, "alpha.weight");
        const sg_gguf_tensor_info *tb = sg_gguf_find_tensor(g, "beta.weight");
        const sg_gguf_tensor_info *tc = sg_gguf_find_tensor(g, "missing.weight");
        CHECK(ta != NULL && tb != NULL && tc == NULL, "hash tensor lookup");
        if (ta != NULL && tb != NULL) {
            const float *da = sg_gguf_tensor_data(g, ta);
            const float *db = sg_gguf_tensor_data(g, tb);
            CHECK(da != NULL && da[0] == 1.0f && da[3] == 4.0f, "tensor alpha data");
            CHECK(db != NULL && db[0] == 5.0f && db[3] == 8.0f, "tensor beta data");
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

    unlink(path);
}

// ---- governor bridge & SHM ABI ---------------------------------------------

static void test_governor(void) {
    CHECK(sizeof(sg_gov_shm) == 216, "sg_gov_shm size == 216");

    char shm_path[] = "/tmp/sg_gov_test_XXXXXX";
    const int fd = mkstemp(shm_path);
    if (fd < 0) { perror("mkstemp"); failures++; return; }
    close(fd);
    unlink(shm_path);

    sg_gov *g = sg_gov_open(shm_path);
    CHECK(g != NULL, "sg_gov_open succeeded");
    if (g == NULL) return;

    const sg_gov_shm *ro = sg_gov_shm_ptr(g);
    CHECK(ro != NULL, "shm mapped");
    if (ro != NULL) {
        CHECK(ro->magic == SG_GOV_MAGIC, "shm magic");
        CHECK(ro->version == SG_GOV_VERSION, "shm version");
        CHECK(ro->size == sizeof(sg_gov_shm), "shm size");
        CHECK(ro->engine_pid == (uint32_t)getpid(), "engine_pid set");
    }

    // Without an external helper heartbeat, local fallback is active.
    CHECK(!sg_gov_external_alive(g), "no external governor yet");
    sg_gov_set_footprint(g, 5120, 4096, 4096);
    sg_gov_ctrl c0 = sg_gov_step(g, SG_GOV_PHASE_DECODE, 1, 100000, 1, 750,
                                 true, false, false, NULL);
    CHECK(!c0.external_attached, "step reports local mode");
    if (ro != NULL) {
        CHECK(ro->vram_budget_mb == 5120 && ro->host_wired_mb == 4096, "footprint exported");
        CHECK(ro->tokens_done == 1 && ro->tok_per_s_x100 == 1000, "rate exported (10.00 tok/s)");
        CHECK(ro->cache_hit_x10 == 750, "cache hit exported");
    }

    // Simulate an attached external Rust helper writing commands into shm.
    if (ro != NULL) {
        sg_gov_shm *rw = (sg_gov_shm *)(uintptr_t)ro;
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        const uint64_t now_ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
        __atomic_store_n(&rw->gov_pid, 42424u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->gov_state, (uint32_t)SG_GOV_STATE_HOT, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->gov_heartbeat_ns, now_ns, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_brake_us, 15000u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_ub_cap, 8u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_parallel_stage, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_cold_mode, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_max_vram_mb, 4096u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_max_host_mb, 3072u, __ATOMIC_RELEASE);
        __atomic_store_n(&rw->cmd_mem_trim_seq, 3ull, __ATOMIC_RELEASE);

        CHECK(sg_gov_external_alive(g), "external governor detected alive");

        // safe_budgets must respect external caps and never raise caller budgets.
        double vram = 6.5, host = 7.0;
        sg_gov_safe_budgets(g, &vram, &host);
        CHECK(vram <= 4.001 && host <= 3.001, "external caps applied (vram=%.2f host=%.2f)", vram, host);
        double small_vram = 2.0, small_host = 1.0;
        sg_gov_safe_budgets(g, &small_vram, &small_host);
        CHECK(small_vram <= 2.001 && small_host <= 1.001, "safe_budgets never raises");

        // Step reads external levers and acks mem_trim_seq (apply_brake=false skips sleep).
        sg_gov_ctrl c1 = sg_gov_step(g, SG_GOV_PHASE_DECODE, 2, 125000, 1, 680,
                                     false, true, false, NULL);
        CHECK(c1.external_attached, "external attached");
        CHECK(c1.state == SG_GOV_STATE_HOT, "state forwarded");
        CHECK(c1.brake_us == 15000u, "brake forwarded");
        CHECK(c1.ub_cap == 8u, "ub_cap forwarded");
        CHECK(c1.parallel_stage == 0, "parallel_stage forced serial");
        CHECK(c1.cold_mode == 1, "cold_mode forced on");
        CHECK(c1.trimmed, "trim acked");
        CHECK(__atomic_load_n(&ro->trim_ack_seq, __ATOMIC_ACQUIRE) == 3ull, "trim_ack_seq updated");

        // Second step without bumping cmd_mem_trim_seq must not re-trim.
        sg_gov_ctrl c2 = sg_gov_step(g, SG_GOV_PHASE_DECODE, 3, 125000, 1, 680,
                                     false, true, false, NULL);
        CHECK(!c2.trimmed, "no duplicate trim");

        // Stale heartbeat (> 3 s old) must drop back to local mode.
        __atomic_store_n(&rw->gov_heartbeat_ns,
                         now_ns > 5000000000ull ? now_ns - 5000000000ull : 1ull,
                         __ATOMIC_RELEASE);
        CHECK(!sg_gov_external_alive(g), "stale external governor ignored");
    }

    sg_gov_close(g);
    unlink(shm_path);
}

int main(void) {
    test_slab();
    test_cpu_and_dequant();
    test_gguf_and_tokenizer();
    test_governor();
    if (failures == 0) printf("test_core: OK\n");
    return failures == 0 ? 0 : 1;
}
