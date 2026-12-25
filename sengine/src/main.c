// sengine CLI. M0: `sengine info MODEL.gguf [--tensors]`.
// M1: `sengine tok MODEL.gguf --text "..." | --file FILE [--roundtrip]`.

#include "gguf.h"
#include "governor.h"
#include "model.h"
#include "forward.h"
#include "tokenizer.h"
#include "dequant.h"
#include "metal_probe.h"
#include "metal_backend.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int usage(void);

static double main_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *meta_type_name(uint32_t t) {
    switch (t) {
    case SG_GGUF_TYPE_UINT8:   return "u8";
    case SG_GGUF_TYPE_INT8:    return "i8";
    case SG_GGUF_TYPE_UINT16:  return "u16";
    case SG_GGUF_TYPE_INT16:   return "i16";
    case SG_GGUF_TYPE_UINT32:  return "u32";
    case SG_GGUF_TYPE_INT32:   return "i32";
    case SG_GGUF_TYPE_FLOAT32: return "f32";
    case SG_GGUF_TYPE_BOOL:    return "bool";
    case SG_GGUF_TYPE_STRING:  return "str";
    case SG_GGUF_TYPE_ARRAY:   return "arr";
    case SG_GGUF_TYPE_UINT64:  return "u64";
    case SG_GGUF_TYPE_INT64:   return "i64";
    case SG_GGUF_TYPE_FLOAT64: return "f64";
    default:                  return "?";
    }
}

static void print_value(const sg_gguf_value *v) {
    switch (v->type) {
    case SG_GGUF_TYPE_UINT8:   printf("%u", (unsigned)v->v.u8);  break;
    case SG_GGUF_TYPE_INT8:    printf("%d", (int)v->v.i8);       break;
    case SG_GGUF_TYPE_UINT16:  printf("%u", (unsigned)v->v.u16); break;
    case SG_GGUF_TYPE_INT16:   printf("%d", (int)v->v.i16);      break;
    case SG_GGUF_TYPE_UINT32:  printf("%u", v->v.u32);           break;
    case SG_GGUF_TYPE_INT32:   printf("%d", v->v.i32);           break;
    case SG_GGUF_TYPE_FLOAT32: printf("%g", (double)v->v.f32);   break;
    case SG_GGUF_TYPE_BOOL:    printf("%s", v->v.b ? "true" : "false"); break;
    case SG_GGUF_TYPE_UINT64:  printf("%" PRIu64, v->v.u64);     break;
    case SG_GGUF_TYPE_INT64:   printf("%" PRId64, v->v.i64);     break;
    case SG_GGUF_TYPE_FLOAT64: printf("%g", v->v.f64);           break;
    case SG_GGUF_TYPE_STRING:
        if (v->v.str.len <= 200) {
            printf("\"%.*s\"", (int)v->v.str.len, v->v.str.data);
        } else {
            printf("\"<%" PRIu64 " bytes>\"", v->v.str.len);
        }
        break;
    case SG_GGUF_TYPE_ARRAY: {
        const uint32_t et = v->v.arr.type;
        const uint64_t n  = v->v.arr.n;
        if (et == SG_GGUF_TYPE_STRING || et == SG_GGUF_TYPE_ARRAY || n > 16) {
            printf("<%" PRIu64 " x %s>", n, meta_type_name(et));
            break;
        }
        printf("(");
        for (uint64_t i = 0; i < n; i++) {
            if (i) printf(", ");
            print_value(&v->v.arr.items[i]);
        }
        printf(")");
        break;
    }
    default:
        printf("<bad type %u>", v->type);
        break;
    }
}

static int cmp_kv(const void *a, const void *b) {
    const sg_gguf_kv *x = *(const sg_gguf_kv *const *)a;
    const sg_gguf_kv *y = *(const sg_gguf_kv *const *)b;
    const uint64_t n = x->key.len < y->key.len ? x->key.len : y->key.len;
    const int c = memcmp(x->key.data, y->key.data, n);
    if (c != 0) return c;
    return x->key.len < y->key.len ? -1 : x->key.len > y->key.len ? 1 : 0;
}

// Space separated token ids, as used by --prompt-ids and --oracle.
static uint32_t *parse_ids(const char *s, size_t *n_out) {
    size_t cap = 64, n = 0;
    uint32_t *ids = malloc(cap * sizeof(uint32_t));
    if (ids == NULL) {
        *n_out = 0;
        return NULL;
    }
    const char *p = s;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p == '\0') break;
        char *end = NULL;
        const unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        if (n == cap) {
            cap *= 2;
            uint32_t *grown = realloc(ids, cap * sizeof(uint32_t));
            if (grown == NULL) {
                free(ids);
                *n_out = 0;
                return NULL;
            }
            ids = grown;
        }
        ids[n++] = (uint32_t)v;
        p = end;
    }
    *n_out = n;
    return ids;
}

static int cmd_info(const char *path, bool want_tensors) {
    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }

    printf("%s\n  gguf v%u, %" PRIu64 " tensors, %" PRIu64 " kv pairs, %u shards\n",
           path, sg_gguf_version(g), sg_gguf_n_tensors(g),
           sg_gguf_n_kv(g), sg_gguf_n_shards(g));

    const uint64_t nkv = sg_gguf_n_kv(g);
    const sg_gguf_kv **order = malloc((nkv ? nkv : 1) * sizeof(*order));
    if (order != NULL) {
        for (uint64_t i = 0; i < nkv; i++) {
            order[i] = sg_gguf_kv_at(g, i);
        }
        qsort(order, nkv, sizeof(*order), cmp_kv);
        printf("\n-- metadata --\n");
        for (uint64_t i = 0; i < nkv; i++) {
            printf("  %.*s = ", (int)order[i]->key.len, order[i]->key.data);
            print_value(&order[i]->value);
            printf("\n");
        }
        free(order);
    }

    // type histogram + totals
    typedef struct { uint64_t count, bytes, params; } type_sum;
    type_sum sums[64];
    memset(sums, 0, sizeof(sums));
    uint64_t total_bytes = 0, total_params = 0;
    for (uint64_t i = 0; i < sg_gguf_n_tensors(g); i++) {
        const sg_gguf_tensor_info *t = sg_gguf_tensor_at(g, i);
        const uint64_t bytes  = sg_gguf_tensor_nbytes(t);
        const uint64_t params = sg_gguf_tensor_nelements(t);
        if (t->type < 64) {
            sums[t->type].count  += 1;
            sums[t->type].bytes  += bytes;
            sums[t->type].params += params;
        }
        total_bytes  += bytes;
        total_params += params;
    }

    printf("\n-- tensor types --\n");
    for (uint32_t i = 0; i < 64; i++) {
        if (sums[i].count == 0) continue;
        printf("  %-8s %4" PRIu64 " tensors  %8.2f GiB  %10" PRIu64 " params\n",
               sg_ggml_type_name(i), sums[i].count,
               (double)sums[i].bytes / (1024.0 * 1024.0 * 1024.0), sums[i].params);
    }
    printf("  total    %4" PRIu64 " tensors  %8.2f GiB  %10" PRIu64 " params\n",
           sg_gguf_n_tensors(g), (double)total_bytes / (1024.0 * 1024.0 * 1024.0), total_params);

    if (want_tensors) {
        printf("\n-- tensors --\n");
        for (uint64_t i = 0; i < sg_gguf_n_tensors(g); i++) {
            const sg_gguf_tensor_info *t = sg_gguf_tensor_at(g, i);
            printf("  %.*s  [", (int)t->name.len, t->name.data);
            for (uint32_t d = 0; d < t->n_dims; d++) {
                printf("%s%" PRIu64, d ? ", " : "", t->dims[d]);
            }
            printf("]  %s  %.2f MiB  shard %u\n", sg_ggml_type_name(t->type),
                   (double)sg_gguf_tensor_nbytes(t) / (1024.0 * 1024.0), t->shard);
        }
    }

    sg_gguf_close(g);
    return 0;
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    const long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)sz + 1);
    if (buf == NULL || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[sz] = '\0';
    *len = (size_t)sz;
    return buf;
}

static int cmd_tok(const char *path, int argc, char **argv) {
    const char *text = NULL;
    const char *file = NULL;
    bool roundtrip = false;
    bool special = false;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) {
            text = argv[++i];
        } else if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            file = argv[++i];
        } else if (strcmp(argv[i], "--roundtrip") == 0) {
            roundtrip = true;
        } else if (strcmp(argv[i], "--special") == 0) {
            special = true;
        } else {
            return usage();
        }
    }

    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_tokenizer *t = sg_tokenizer_init(g, err, sizeof(err));
    if (t == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        sg_gguf_close(g);
        return 1;
    }

    char *owned = NULL;
    size_t len = 0;
    if (file != NULL) {
        owned = read_file(file, &len);
        if (owned == NULL) {
            fprintf(stderr, "sengine: cannot read %s\n", file);
            sg_tokenizer_free(t);
            sg_gguf_close(g);
            return 1;
        }
        text = owned;
    } else if (text != NULL) {
        len = strlen(text);
    } else {
        sg_tokenizer_free(t);
        sg_gguf_close(g);
        free(owned);
        return usage();
    }

    size_t n = 0;
    uint32_t *ids = sg_tokenizer_encode(t, text, len, special, &n);
    printf("tokens (%zu):", n);
    for (size_t i = 0; i < n; i++) {
        printf(" %u", ids[i]);
    }
    printf("\n");

    size_t dlen = 0;
    char *dec = sg_tokenizer_decode(t, ids, n, false, &dlen);
    printf("decoded (%zu bytes): %.*s\n", dlen, (int)dlen, dec);

    if (roundtrip) {
        const bool ok = dlen == len && memcmp(dec, text, len) == 0;
        printf("roundtrip: %s\n", ok ? "OK" : "MISMATCH");
        if (!ok) {
            size_t i = 0;
            while (i < dlen && i < len && dec[i] == text[i]) i++;
            printf("  first difference at byte %zu (in %zu, out %zu)\n", i, len, dlen);
        }
    }

    free(dec);
    free(ids);
    free(owned);
    sg_tokenizer_free(t);
    sg_gguf_close(g);
    return 0;
}

static int cmd_model(const char *path) {
    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_model m;
    if (!sg_model_init(&m, g, err, sizeof(err))) {
        fprintf(stderr, "sengine: %s\n", err);
        sg_gguf_close(g);
        return 1;
    }
    const sg_hparams *h = &m.hp;

    printf("qwen4exp: %u layers (%u trunk + %u MTP), embd %u, vocab %u\n",
           h->n_layer_all, h->n_layer, h->n_layer_all - h->n_layer, h->n_embd, h->n_vocab);
    printf("  attention: %u heads, %u kv, head dim %u/%u, rope %u sections (%u,%u,%u,%u) base %g\n",
           h->n_head, h->n_head_kv, h->n_embd_head_k, h->n_embd_head_v, h->n_rot,
           h->rope_sections[0], h->rope_sections[1], h->rope_sections[2], h->rope_sections[3],
           (double)h->rope_freq_base);
    printf("  moe: %u experts, %u used, ff %u, shared ff %u\n",
           h->n_expert, h->n_expert_used, h->n_ff_exp, h->n_ff_shexp);
    printf("  hyper-connections: %u streams, low rank %u, wide %u\n",
           h->n_hc, h->n_hc_lr, h->n_embd_out);
    printf("  ssm: conv %u, inner %u, state %u, dt rank %u, groups %u (key %u, value %u)\n",
           h->ssm_d_conv, h->ssm_d_inner, h->ssm_d_state, h->ssm_dt_rank, h->ssm_n_group,
           h->ssm_d_key, h->ssm_d_value);
    printf("  indexer: %u heads, key dim %u, top-k %u\n",
           h->indexer_n_head, h->indexer_head_size, h->indexer_top_k);
    uint32_t n_recr = 0, n_attn = 0;
    for (uint32_t i = 0; i < h->n_layer_all; i++) {
        if (h->is_recr[i]) n_recr++; else n_attn++;
    }
    printf("  mix: %u linear-attention, %u full-attention layers\n", n_recr, n_attn);

    // expert weight bytes per layer: dynamic quantization makes them differ
    {
        static const char *const EXP[] = {
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        };
        uint64_t tot = 0, mn = UINT64_MAX, mx = 0;
        printf("  expert weights per layer (MiB total / MiB per expert):\n");
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            uint64_t b = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(&m, "blk.%u.%s", il, EXP[t]);
                if (ti != NULL) b += sg_gguf_tensor_nbytes(ti);
            }
            if (b == 0) continue;
            if (b < mn) mn = b;
            if (b > mx) mx = b;
            tot += b;
            printf("    blk %2u: %8.2f / %5.3f\n", il, (double)b / 1048576.0,
                   (double)b / 1048576.0 / h->n_expert);
        }
        printf("    total %.3f GiB, per-expert min %.3f max %.3f MiB\n",
               (double)tot / 1073741824.0, (double)mn / 1048576.0 / h->n_expert,
               (double)mx / 1048576.0 / h->n_expert);
    }

    // context budget: full-attention KV + indexer cells + fixed SSM state
    {
        const double kv_tok   = (double)n_attn * h->n_head_kv * h->n_embd_head_k * 2 * 2; // K+V, f16
        const double idx_tok  = (double)n_attn * 2 * h->indexer_head_size * 2;            // raw|pooled, f16
        const double ssm_fix  = (double)n_recr *
            ((double)h->ssm_d_state * h->ssm_d_state * h->ssm_dt_rank * 4 +
             (double)(h->ssm_d_conv - 1) * h->ssm_conv_dim * 4);
        printf("  context: KV %+.1f KiB/token (+ indexer %.1f KiB), SSM state fixed %.1f MiB\n",
               kv_tok / 1024.0, idx_tok / 1024.0, ssm_fix / (1024.0 * 1024.0));
        const uint32_t ctxs[] = { 8192, 32768, 131072 };
        for (size_t i = 0; i < sizeof(ctxs) / sizeof(ctxs[0]); i++) {
            const double gib = ((kv_tok + idx_tok) * ctxs[i] + ssm_fix) / (1024.0 * 1024.0 * 1024.0);
            printf("    %6u tokens: %.2f GiB\n", ctxs[i], gib);
        }
    }
    if (h->has_ple) {
        printf("  ple: layer %u, ngram %u, %u heads of %u, conv %u\n",
               h->ple_layer, h->ple_ngram, h->ple_n_heads, h->ple_head_dim, h->ple_conv_kernel);
    }

    const bool ok = sg_model_check(&m, err, sizeof(err));
    printf("tensor check: %s%s%s\n", ok ? "OK" : "FAILED",
           ok ? "" : " - ", ok ? "" : err);

    sg_gguf_close(g);
    return ok ? 0 : 1;
}

static int cmd_metal_bw(int argc, char **argv) {
    double vram = 3.0, host = 2.0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--vram") == 0 && i + 1 < argc) {
            vram = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = strtod(argv[++i], NULL);
        } else {
            return usage();
        }
    }
    return sg_metal_bw(vram, host) == 0 ? 0 : 1;
}

static bool parse_kv_type(const char *s, sg_kv_type *out) {
    if (strcmp(s, "auto") == 0) { *out = SG_KV_AUTO; return true; }
    if (strcmp(s, "f32") == 0)  { *out = SG_KV_F32;  return true; }
    if (strcmp(s, "f16") == 0 || strcmp(s, "fp16") == 0) { *out = SG_KV_F16;  return true; }
    if (strcmp(s, "q8_0") == 0 || strcmp(s, "q8") == 0)  { *out = SG_KV_Q8_0; return true; }
    if (strcmp(s, "q5_0") == 0 || strcmp(s, "q5") == 0)  { *out = SG_KV_Q5_0; return true; }
    if (strcmp(s, "q4_0") == 0 || strcmp(s, "q4") == 0)  { *out = SG_KV_Q4_0; return true; }
    return false;
}

static int cmd_metal_slabs(const char *path, int argc, char **argv) {
    uint32_t headroom_mb = 0;
    bool wave_test = false;
    uint32_t n_gen = 0;
    uint32_t ub = 0;
    uint32_t ctx_len = 0;
    uint32_t fill_kv = 0;
    sg_kv_type kv_type = SG_KV_AUTO;
    const char *oracle_str = NULL;
    const char *prompt_str = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--headroom-mb") == 0 && i + 1 < argc) {
            headroom_mb = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--wave-test") == 0) {
            wave_test = true;
        } else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            n_gen = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) {
            oracle_str = argv[++i];
        } else if (strcmp(argv[i], "--ub") == 0 && i + 1 < argc) {
            ub = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            ctx_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--fill-kv") == 0 && i + 1 < argc) {
            fill_kv = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--kv-type") == 0 && i + 1 < argc) {
            if (!parse_kv_type(argv[++i], &kv_type)) {
                fprintf(stderr, "sengine: unknown --kv-type (expected auto|f32|f16|q8_0|q5_0|q4_0)\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) {
            prompt_str = argv[++i];
        } else {
            return usage();
        }
    }
    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_model m;
    if (!sg_model_init(&m, g, err, sizeof(err))) {
        fprintf(stderr, "sengine: %s\n", err);
        sg_gguf_close(g);
        return 1;
    }
    uint32_t *oracle = NULL;
    size_t n_oracle = 0;
    if (oracle_str != NULL) {
        oracle = parse_ids(oracle_str, &n_oracle);
        if (oracle == NULL) { sg_gguf_close(g); return usage(); }
    }
    uint32_t *prompt = NULL;
    size_t n_prompt = 0;
    if (prompt_str != NULL) {
        prompt = parse_ids(prompt_str, &n_prompt);
        if (prompt == NULL || n_prompt == 0) { free(oracle); free(prompt); sg_gguf_close(g); return usage(); }
    }
    const int rc = sg_metal_slabs(&m, headroom_mb, wave_test, n_gen,
                                  n_oracle == n_gen ? oracle : NULL, ub,
                                  n_prompt ? prompt : NULL, (uint32_t)n_prompt,
                                  ctx_len, fill_kv, kv_type);
    free(oracle);
    free(prompt);
    sg_gguf_close(g);
    return rc;
}

static int cmd_metal_overlap(void) {
    return sg_metal_overlap();
}

static int cmd_metal_test(const char *path) {
    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_model m;
    if (!sg_model_init(&m, g, err, sizeof(err))) {
        fprintf(stderr, "sengine: %s\n", err);
        sg_gguf_close(g);
        return 1;
    }
    const int rc = sg_metal_test(&m);
    sg_gguf_close(g);
    return rc;
}

static int cmd_probe(const char *path, int argc, char **argv) {
    uint32_t layer = 0, token = 0, pos = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) {
            layer = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) {
            token = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--pos") == 0 && i + 1 < argc) {
            pos = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else {
            return usage();
        }
    }
    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_model m;
    if (!sg_model_init(&m, g, err, sizeof(err))) {
        fprintf(stderr, "sengine: %s\n", err);
        sg_gguf_close(g);
        return 1;
    }
    if (layer >= m.hp.n_layer_all) {
        fprintf(stderr, "sengine: layer %u out of range\n", layer);
        sg_gguf_close(g);
        return 1;
    }
    sg_forward *f = sg_forward_init(&m, err, sizeof(err));
    if (f == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        sg_gguf_close(g);
        return 1;
    }
    const bool ok = sg_probe_hc(f, layer, token, pos);
    sg_forward_free(f);
    sg_gguf_close(g);
    return ok ? 0 : 1;
}

static void print_top5(FILE *out, const float *logits, uint32_t n_vocab,
                       const char *tag, uint32_t pos) {
    fprintf(out, "(%s %u) top:", tag, pos);
    uint32_t top[5] = {0};
    for (int r = 0; r < 5; r++) {
        uint32_t best = 0;
        float best_v = -INFINITY;
        for (uint32_t v = 0; v < n_vocab; v++) {
            bool used = false;
            for (int q = 0; q < r; q++) {
                if (top[q] == v) { used = true; break; }
            }
            if (!used && logits[v] > best_v) { best_v = logits[v]; best = v; }
        }
        top[r] = best;
        fprintf(out, " %u:%.4f", best, (double)best_v);
    }
    fprintf(out, "\n");
}

static int cmd_gen(const char *path, int argc, char **argv) {
    const char *prompt = NULL;
    const char *prompt_ids = NULL;
    uint32_t n_gen = 8;
    bool trace_logits = false, ids_out = false;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) {
            prompt_ids = argv[++i];
        } else if (strcmp(argv[i], "--ids") == 0) {
            ids_out = true;
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_gen = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--logits") == 0) {
            trace_logits = true;
        } else {
            return usage();
        }
    }
    if (prompt == NULL && prompt_ids == NULL) {
        return usage();
    }

    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_model m;
    sg_tokenizer *tok = NULL;
    sg_forward *f = NULL;
    // The CPU reference path does not allocate Metal's VRAM/wired pools.
    // sg_gov_step applies the brake; ub_cap, parallel_stage and cold_mode are
    // Metal-only controls and are intentionally not consumed here.
    sg_gov *gov = sg_gov_open(NULL);
    sg_gov_set_phase(gov, SG_GOV_PHASE_LOAD);
    int rc = 1;
    if (!sg_model_init(&m, g, err, sizeof(err))) {
        fprintf(stderr, "sengine: %s\n", err);
        goto done;
    }
    tok = sg_tokenizer_init(g, err, sizeof(err));
    f = sg_forward_init(&m, err, sizeof(err));
    if (tok == NULL || f == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        goto done;
    }
    // Zero footprint means "not applicable" for the CPU-only path; it does
    // not allocate the Metal VRAM or wired-host pools reported by metal-slabs.
    sg_gov_set_footprint(gov, 0, 0, 0);

    uint32_t eos = UINT32_MAX;
    const sg_gguf_value *ev = sg_gguf_find(g, "tokenizer.ggml.eos_token_id");
    if (ev != NULL && ev->type == SG_GGUF_TYPE_UINT32) {
        eos = ev->v.u32;
    }

    size_t n_ids = 0;
    uint32_t *ids = prompt_ids != NULL
                        ? parse_ids(prompt_ids, &n_ids)
                        : sg_tokenizer_encode(tok, prompt, strlen(prompt), false, &n_ids);
    if (ids == NULL || n_ids == 0) {
        fprintf(stderr, "sengine: empty prompt\n");
        free(ids);
        goto done;
    }

    uint32_t pos = 0;
    for (size_t i = 0; i < n_ids; i++) {
        const double t0 = main_now_s();
        if (!sg_forward_token(f, ids[i], pos++)) {
            fprintf(stderr, "sengine: forward failed\n");
            free(ids);
            goto done;
        }
        const uint32_t step_us = (uint32_t)((main_now_s() - t0) * 1e6);
        (void)sg_gov_step(gov, SG_GOV_PHASE_PREFILL, (uint64_t)(i + 1), step_us, 1, 0,
                          false, false, true, g);
        if (trace_logits) {
            print_top5(stderr, sg_forward_logits(f), m.hp.n_vocab, "prompt", pos - 1);
        }
    }
    free(ids);
    sg_gguf_shed_cache(g);

    for (uint32_t i = 0; i < n_gen; i++) {
        const double t0 = main_now_s();
        const uint32_t next = sg_sample_greedy(f);
        if (ids_out) {
            printf("%u ", next);   // a reference sequence: no EOS stop
            fflush(stdout);
        } else {
            print_top5(stderr, sg_forward_logits(f), m.hp.n_vocab, "gen", pos - 1);

            size_t dlen = 0;
            char *txt = sg_tokenizer_decode(tok, &next, 1, false, &dlen);
            fwrite(txt, 1, dlen, stdout);
            fflush(stdout);
            free(txt);

            if (next == eos) {
                break;
            }
        }
        if (i + 1 < n_gen && !sg_forward_token(f, next, pos++)) {
            fprintf(stderr, "sengine: forward failed\n");
            goto done;
        }
        const uint32_t step_us = (uint32_t)((main_now_s() - t0) * 1e6);
        (void)sg_gov_step(gov, SG_GOV_PHASE_DECODE, (uint64_t)(i + 1), step_us, 1, 0,
                          false, false, i + 1 < n_gen, g);
    }
    printf("\n");
    rc = 0;

done:
    sg_gov_set_phase(gov, SG_GOV_PHASE_IDLE);
    sg_gov_close(gov);
    sg_forward_free(f);
    sg_tokenizer_free(tok);
    sg_gguf_close(g);
    return rc;
}

// Dequantized values of a tensor, for debugging.
static int cmd_dump(const char *path, const char *name, uint32_t count) {
    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(g, name);
    if (t == NULL) {
        fprintf(stderr, "sengine: no tensor %s\n", name);
        sg_gguf_close(g);
        return 1;
    }
    uint64_t n = sg_gguf_tensor_nelements(t);
    if (count == 0 || count > n) count = (uint32_t)(n > 64 ? 64 : n);
    const void *data = sg_gguf_tensor_data(g, t);
    float *vals = malloc((size_t)count * sizeof(float));
    if (data == NULL || vals == NULL || !sg_dequant_row(t->type, data, vals, count)) {
        fprintf(stderr, "sengine: cannot dequantize %s (type %s)\n", name, sg_ggml_type_name(t->type));
        free(vals);
        sg_gguf_close(g);
        return 1;
    }
    printf("%s (%s, %" PRIu64 " elements):", name, sg_ggml_type_name(t->type), n);
    for (uint32_t i = 0; i < count; i++) {
        printf("%s%.6g", i ? ", " : " ", (double)vals[i]);
    }
    printf("\n");
    free(vals);
    sg_gguf_close(g);
    return 0;
}

// Perplexity with llama.cpp's accounting: chunks of n_ctx tokens, each chunk
// independent, scoring every token after the first of its chunk.
static int cmd_ppl(const char *path, int argc, char **argv) {
    const char *file = NULL;
    uint32_t n_ctx = 256;
    bool single = false;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            file = argv[++i];
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            n_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--single") == 0) {
            single = true;
        } else {
            return usage();
        }
    }
    if (file == NULL || n_ctx == 0) {
        return usage();
    }

    char err[512];
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        return 1;
    }
    sg_model m;
    sg_tokenizer *tok = NULL;
    sg_forward *f = NULL;
    // The CPU reference path does not allocate Metal's VRAM/wired pools.
    // sg_gov_step applies the brake; ub_cap, parallel_stage and cold_mode are
    // Metal-only controls and are intentionally not consumed here.
    sg_gov *gov = sg_gov_open(NULL);
    sg_gov_set_phase(gov, SG_GOV_PHASE_LOAD);
    char *text = NULL;
    uint32_t *ids = NULL;
    int rc = 1;

    if (!sg_model_init(&m, g, err, sizeof(err))) {
        fprintf(stderr, "sengine: %s\n", err);
        goto done;
    }
    tok = sg_tokenizer_init(g, err, sizeof(err));
    f = sg_forward_init(&m, err, sizeof(err));
    if (tok == NULL || f == NULL) {
        fprintf(stderr, "sengine: %s\n", err);
        goto done;
    }

    size_t len = 0;
    text = read_file(file, &len);
    if (text == NULL) {
        fprintf(stderr, "sengine: cannot read %s\n", file);
        goto done;
    }
    size_t n_tok = 0;
    ids = sg_tokenizer_encode(tok, text, len, false, &n_tok);
    if (single && n_tok > 0) {
        n_ctx = (uint32_t)n_tok;   // one continuous pass: context carries across positions
    }
    if (ids == NULL || n_tok < n_ctx) {
        fprintf(stderr, "sengine: %zu tokens, need at least %u\n", n_tok, n_ctx);
        goto done;
    }

    double nll = 0.0;
    uint64_t count = 0, chunks = 0;
    for (size_t start = 0; start + n_ctx <= n_tok; start += n_ctx) {
        sg_forward_reset(f);
        chunks++;
        for (uint32_t i = 0; i < n_ctx; i++) {
            const double t0 = main_now_s();
            if (!sg_forward_token(f, ids[start + i], i)) {
                fprintf(stderr, "sengine: forward failed\n");
                goto done;
            }
            const uint32_t step_us = (uint32_t)((main_now_s() - t0) * 1e6);
            (void)sg_gov_step(gov, SG_GOV_PHASE_DECODE, count + 1, step_us, 1, 0,
                              false, false, true, g);
            if (i + 1 < n_ctx) {
                const float *logits = sg_forward_logits(f);
                float mx = -INFINITY;
                for (uint32_t v = 0; v < m.hp.n_vocab; v++) {
                    if (logits[v] > mx) mx = logits[v];
                }
                double sum = 0.0;
                for (uint32_t v = 0; v < m.hp.n_vocab; v++) {
                    sum += exp((double)logits[v] - mx);
                }
                const double lse = (double)mx + log(sum);
                const double lp = lse - (double)logits[ids[start + i + 1]];
                fprintf(stderr, "LP %u %u %.6f\n", i, ids[start + i + 1], lp);
                nll += lp;
                count++;
            }
        }
        fprintf(stderr, "chunk %llu: running ppl %.5f\n",
                (unsigned long long)chunks, exp(nll / (double)count));
    }
    printf("chunks %llu, scored %llu tokens, PPL = %.6f\n",
           (unsigned long long)chunks, (unsigned long long)count, exp(nll / (double)count));
    rc = 0;

done:
    sg_gov_set_phase(gov, SG_GOV_PHASE_IDLE);
    sg_gov_close(gov);
    free(text);
    free(ids);
    sg_forward_free(f);
    sg_tokenizer_free(tok);
    sg_gguf_close(g);
    return rc;
}

static int usage(void) {
    fprintf(stderr,
            "usage: sengine <command> MODEL.gguf\n"
            "\n"
            "commands:\n"
            "  info MODEL.gguf [--tensors]          print metadata, type histogram and totals\n"
            "  model MODEL.gguf                    print qwen4exp hyperparameters and check tensors\n"
            "  probe MODEL.gguf --layer N --token T [--pos P]\n"
            "                                       run layer N on token T at position P\n"
            "  gen  MODEL.gguf --prompt TEXT -n N   greedy completion (CPU reference, slow)\n"
            "       [--prompt-ids \"1 2 3\"] [--ids]  raw token prompt / raw token output\n"
            "  ppl  MODEL.gguf --file F [--ctx N]   perplexity, llama.cpp chunk accounting\n"
            "  dump MODEL.gguf TENSOR [COUNT]      print dequantized values of a tensor\n"
            "  metal-test MODEL.gguf               validate the Metal kernels against the CPU oracle\n"
            "  metal-bw [--vram GiB] [--host GiB]   HBM residency / bandwidth probe\n"
            "  metal-slabs MODEL.gguf              M6 slab layout + expert round-trip\n"
            "       [--wave-test] [--gen N [--oracle \"ids\"] [--ub N]] [--prompt-ids \"ids\"]\n"
            "       [--ctx N] [--fill-kv P] [--kv-type auto|f32|f16|q8_0|q5_0|q4_0] [--headroom-mb M]\n"
            "  metal-overlap                       dual-queue blit/compute overlap probe\n"
            "  tok  MODEL.gguf --text TEXT          encode/decode TEXT\n"
            "  tok  MODEL.gguf --file FILE          encode/decode a file\n"
            "       [--roundtrip] [--special]      check decode(encode(x)) == x; parse special tokens\n");
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        return usage();
    }
    if (strcmp(argv[1], "metal-probe") == 0) {
        return sg_metal_probe() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "metal-bw") == 0) {
        return cmd_metal_bw(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "metal-slabs") == 0 && argc >= 3) {
        return cmd_metal_slabs(argv[2], argc - 3, argv + 3);
    }
    if (strcmp(argv[1], "metal-overlap") == 0) {
        return cmd_metal_overlap();
    }
    if (argc < 3) {
        return usage();
    }
    if (strcmp(argv[1], "info") == 0) {
        bool want_tensors = false;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--tensors") == 0) {
                want_tensors = true;
            } else {
                return usage();
            }
        }
        return cmd_info(argv[2], want_tensors);
    }
    if (strcmp(argv[1], "model") == 0) {
        if (argc != 3) {
            return usage();
        }
        return cmd_model(argv[2]);
    }
    if (strcmp(argv[1], "probe") == 0) {
        return cmd_probe(argv[2], argc - 3, argv + 3);
    }
    if (strcmp(argv[1], "gen") == 0) {
        return cmd_gen(argv[2], argc - 3, argv + 3);
    }
    if (strcmp(argv[1], "metal-test") == 0) {
        return argc == 3 ? cmd_metal_test(argv[2]) : usage();
    }
    if (strcmp(argv[1], "ppl") == 0) {
        return cmd_ppl(argv[2], argc - 3, argv + 3);
    }
    if (strcmp(argv[1], "dump") == 0) {
        if (argc < 4 || argc > 5) {
            return usage();
        }
        return cmd_dump(argv[2], argv[3], argc == 5 ? (uint32_t)strtoul(argv[4], NULL, 10) : 0);
    }
    if (strcmp(argv[1], "tok") == 0) {
        return cmd_tok(argv[2], argc - 3, argv + 3);
    }
    return usage();
}
