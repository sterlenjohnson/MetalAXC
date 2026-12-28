// A minimal GGUF writer for tests that make their own small files.
#ifndef TEST_GGUF_WRITER_H
#define TEST_GGUF_WRITER_H
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[96];
    uint32_t nd;
    uint64_t dims[4];
    uint32_t type;
    const void *data;
    uint64_t nbytes;
    uint64_t offset;
} gg_tens;

typedef struct {
    FILE *f;
    uint64_t nkv, nt;
    uint8_t *kv_buf;
    size_t kv_len, kv_cap;
    gg_tens tens[128];
} gg_writer;

static void gw_put(gg_writer *w, const void *p, size_t n) {
    if (w->kv_len + n > w->kv_cap) {
        w->kv_cap = (w->kv_cap + n) * 2 + 4096;
        w->kv_buf = realloc(w->kv_buf, w->kv_cap);
    }
    memcpy(w->kv_buf + w->kv_len, p, n);
    w->kv_len += n;
}
static void gw_str(gg_writer *w, const char *s) {
    uint64_t len = strlen(s);
    gw_put(w, &len, 8);
    gw_put(w, s, (size_t)len);
}
static inline void gw_kv_str(gg_writer *w, const char *k, const char *v) {
    uint32_t t = 8;
    gw_str(w, k); gw_put(w, &t, 4); gw_str(w, v); w->nkv++;
}
static void gw_kv_u32(gg_writer *w, const char *k, uint32_t v) {
    uint32_t t = 4;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &v, 4); w->nkv++;
}
static void gw_kv_u64(gg_writer *w, const char *k, uint64_t v) {
    uint32_t t = 10;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &v, 8); w->nkv++;
}
static void gw_kv_i32(gg_writer *w, const char *k, int32_t v) {
    uint32_t t = 5;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &v, 4); w->nkv++;
}
static void gw_kv_f32(gg_writer *w, const char *k, float v) {
    uint32_t t = 6;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &v, 4); w->nkv++;
}
static inline void gw_kv_bool(gg_writer *w, const char *k, bool v) {
    uint32_t t = 7;
    uint8_t b = v ? 1 : 0;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &b, 1); w->nkv++;
}
static void gw_kv_u32_arr(gg_writer *w, const char *k, const uint32_t *v, uint64_t n) {
    uint32_t t = 9, et = 4;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &et, 4); gw_put(w, &n, 8);
    gw_put(w, v, (size_t)n * 4); w->nkv++;
}
static void gw_kv_u64_arr(gg_writer *w, const char *k, const uint64_t *v, uint64_t n) {
    uint32_t t = 9, et = 10;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &et, 4); gw_put(w, &n, 8);
    gw_put(w, v, (size_t)n * 8); w->nkv++;
}
static void gw_kv_i32_arr(gg_writer *w, const char *k, const int32_t *v, uint64_t n) {
    uint32_t t = 9, et = 5;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &et, 4); gw_put(w, &n, 8);
    gw_put(w, v, (size_t)n * 4); w->nkv++;
}
static void gw_kv_f32_arr(gg_writer *w, const char *k, const float *v, uint64_t n) {
    uint32_t t = 9, et = 6;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &et, 4); gw_put(w, &n, 8);
    gw_put(w, v, (size_t)n * 4); w->nkv++;
}
static inline void gw_kv_bool_arr(gg_writer *w, const char *k, const bool *v, uint64_t n) {
    uint32_t t = 9, et = 7;
    gw_str(w, k); gw_put(w, &t, 4); gw_put(w, &et, 4); gw_put(w, &n, 8);
    for (uint64_t i = 0; i < n; i++) { uint8_t b = v[i] ? 1 : 0; gw_put(w, &b, 1); }
    w->nkv++;
}
static void gw_tensor(gg_writer *w, const char *name, uint32_t type, uint64_t d0, uint64_t d1, const void *data, uint64_t nbytes) {
    gg_tens *t = &w->tens[w->nt++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->nd = d1 > 1 ? 2 : 1;
    t->dims[0] = d0; t->dims[1] = d1;
    t->type = type; t->data = data; t->nbytes = nbytes;
}
static bool gw_write(gg_writer *w, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    fwrite("GGUF", 1, 4, f);
    uint32_t ver = 3;
    fwrite(&ver, 4, 1, f);
    fwrite(&w->nt, 8, 1, f);
    fwrite(&w->nkv, 8, 1, f);
    fwrite(w->kv_buf, 1, w->kv_len, f);
    uint64_t off = 0;
    for (uint64_t i = 0; i < w->nt; i++) {
        gg_tens *t = &w->tens[i];
        t->offset = off;
        off += (t->nbytes + 31) & ~31ull;
        uint64_t len = strlen(t->name);
        fwrite(&len, 8, 1, f);
        fwrite(t->name, 1, (size_t)len, f);
        fwrite(&t->nd, 4, 1, f);
        fwrite(t->dims, 8, t->nd, f);
        fwrite(&t->type, 4, 1, f);
        fwrite(&t->offset, 8, 1, f);
    }
    long pos = ftell(f);
    long pad = (32 - (pos & 31)) & 31;
    uint8_t z[32] = { 0 };
    if (pad) fwrite(z, 1, (size_t)pad, f);
    for (uint64_t i = 0; i < w->nt; i++) {
        gg_tens *t = &w->tens[i];
        fwrite(t->data, 1, (size_t)t->nbytes, f);
        uint64_t p = (32 - (t->nbytes & 31)) & 31;
        if (p) fwrite(z, 1, (size_t)p, f);
    }
    fclose(f);
    free(w->kv_buf);
    return true;
}
#endif
