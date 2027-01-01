#include "unified.h"

#include <Accelerate/Accelerate.h>
#include <AudioToolbox/AudioToolbox.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "cpu_budget.h"
#include "dequant.h"
#include "gguf.h"

#define LEAST 70u              // tokens of a picture, as Google trained it
#define MOST 1120u
#define SOUND_SECONDS 320u   // <= 8000 tokens at 25 tok/s, within see.c's 13-bit token offset (8191)

struct sg_unified {
    sg_gguf *g;
    uint32_t side, dim, wide, grid, chunk;   // side: pixels of a token's side; wide: of the picture rows; chunk: samples of a sound token
    bool     img_loaded, aud_loaded;
    float   *pn1_w, *pn1_b, *pe_w, *pe_b, *pn2_w, *pn2_b, *pos_w, *pn3_w, *pn3_b, *mm_w;
    float   *aud_w;
};

static double now_s(void) { struct timeval t; gettimeofday(&t, NULL); return (double)t.tv_sec + (double)t.tv_usec * 1e-6; }
static void die(const char *what, const char *why) { fprintf(stderr, "projector: %s: %s\n", what, why); exit(1); }

static float *tensor(const sg_unified *u, const char *name, uint64_t want) {
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(u->g, name);
    const uint64_t nb = t != NULL ? sg_gguf_tensor_nbytes(t) : UINT64_MAX;
    const uint8_t *src = t != NULL ? sg_gguf_tensor_data(u->g, t) : NULL;
    if (t == NULL || want == 0 || want > (SIZE_MAX / 4) || sg_gguf_tensor_nelements(t) != want ||
        t->dims[0] == 0 || (want % t->dims[0]) != 0 || nb == UINT64_MAX || src == NULL)
        die(name, "missing or of an unexpected size");
    float *f = malloc((size_t)want * 4);
    const uint64_t rows = want / t->dims[0], rb = nb / rows, n0 = t->dims[0];
    if (f == NULL) die(name, "out of memory");
    if (rows >= 256) {
        const size_t chunks = rows < 64 ? (size_t)rows : 64;
        const uint64_t step = (rows + chunks - 1) / chunks;
        __block _Atomic bool bad = false;
        sg_cpu_apply(SG_CPU_PHASE_LOAD, chunks, ^(size_t c) {
            const uint64_t y0 = (uint64_t)c * step, y1 = y0 + step < rows ? y0 + step : rows;
            for (uint64_t y = y0; y < y1; y++) {
                if (!sg_dequant_row(t->type, src + y * rb, f + y * n0, n0)) {
                    atomic_store_explicit(&bad, true, memory_order_relaxed);
                    return;
                }
            }
        });
        if (atomic_load(&bad)) die(name, "unsupported type");
    } else {
        for (uint64_t y = 0; y < rows; y++) {
            if (!sg_dequant_row(t->type, src + y * rb, f + y * n0, n0)) die(name, "unsupported type");
        }
    }
    return f;
}
static bool kind(const sg_gguf *g, const char *key, const char *want) {
    const sg_gguf_value *v = sg_gguf_find(g, key);
    return v != NULL && v->type == SG_GGUF_TYPE_STRING && v->v.str.len == strlen(want) && memcmp(v->v.str.data, want, v->v.str.len) == 0;
}
sg_unified *sg_unified_open(const char *path) {
    char err[256] = "";
    sg_gguf *g = sg_gguf_open(path, err, sizeof(err));
    if (g == NULL) die(path, err);
    if (!kind(g, "clip.vision.projector_type", "gemma4uv") || !kind(g, "clip.audio.projector_type", "gemma4ua")) { sg_gguf_close(g); return NULL; }
    const sg_gguf_tensor_info *e = sg_gguf_find_tensor(g, "v.patch_embd.weight"), *p = sg_gguf_find_tensor(g, "mm.input_projection.weight"), *a = sg_gguf_find_tensor(g, "mm.a.input_projection.weight"),
                              *at = sg_gguf_find_tensor(g, "v.position_embd.weight");
    if (e == NULL || p == NULL || a == NULL || at == NULL ||
        e->n_dims < 2 || p->n_dims < 2 || a->n_dims < 2 || at->n_dims < 2 ||
        e->dims[0] == 0 || e->dims[0] > UINT32_MAX || e->dims[1] == 0 || e->dims[1] > UINT32_MAX ||
        p->dims[1] == 0 || p->dims[1] > UINT32_MAX || at->dims[1] == 0 || at->dims[1] > UINT32_MAX ||
        a->dims[0] == 0 || a->dims[0] > UINT32_MAX)
        die(path, "tensors are missing or invalid");
    sg_unified *u = calloc(1, sizeof(*u));
    if (u == NULL) die(path, "out of memory");
    u->g = g; u->side = (uint32_t)lround(sqrt((double)e->dims[0] / 3)); u->wide = (uint32_t)e->dims[1]; u->dim = (uint32_t)p->dims[1]; u->grid = (uint32_t)at->dims[1]; u->chunk = (uint32_t)a->dims[0];
    if (u->side == 0 || (uint64_t)u->side * u->side * 3 != e->dims[0] || p->dims[0] != u->wide || a->dims[1] != u->dim || u->chunk == 0) die(path, "unexpected sizes");
    return u;
}
void sg_unified_close(sg_unified *u) {
    if (u == NULL) return;
    free(u->pn1_w); free(u->pn1_b); free(u->pe_w); free(u->pe_b);
    free(u->pn2_w); free(u->pn2_b); free(u->pos_w);
    free(u->pn3_w); free(u->pn3_b); free(u->mm_w);
    free(u->aud_w);
    sg_gguf_close(u->g);
    free(u);
}
// y = LayerNorm(y) * w + b, or y / rms(y)
static void layernorm(float *y, uint32_t n, uint32_t rows, const float *w, const float *b) {
    for (uint32_t r = 0; r < rows; r++, y += n) {
        float mean, var;
        vDSP_meanv(y, 1, &mean, n);
        mean = -mean; vDSP_vsadd(y, 1, &mean, y, 1, n);
        vDSP_measqv(y, 1, &var, n);
        const float s = 1.0f / sqrtf(var + 1e-5f);
        vDSP_vsmul(y, 1, &s, y, 1, n);
        vDSP_vma(y, 1, w, 1, b, 1, y, 1, n);
    }
}
static void rmsnorm(float *y, uint32_t n, uint32_t rows) {
    for (uint32_t r = 0; r < rows; r++, y += n) {
        float q;
        vDSP_measqv(y, 1, &q, n);
        q = 1.0f / sqrtf(q + 1e-6f); vDSP_vsmul(y, 1, &q, y, 1, n);
    }
}
static float *sgemm_cached(const float *w, const char *name, const float *x, uint32_t rows, uint32_t n, uint32_t m) {
    (void)name;
    if (rows == 0 || n == 0 || m == 0 || rows > INT_MAX || n > INT_MAX || m > INT_MAX) return NULL;
    const uint64_t elems = (uint64_t)rows * m;
    if (elems > SIZE_MAX / 4) return NULL;
    float *y = malloc((size_t)elems * 4);
    if (y == NULL) return NULL;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)m, (int)n, 1, x, (int)n, w, (int)n, 0, y, (int)m);
#pragma clang diagnostic pop
    return y;
}
static void ensure_img_weights(sg_unified *u) {
    if (u->img_loaded) return;
    const uint32_t p = u->side, in = p * p * 3, n = u->wide;
    u->pn1_w = tensor(u, "v.patch_norm.1.weight", in);
    u->pn1_b = tensor(u, "v.patch_norm.1.bias", in);
    u->pe_w  = tensor(u, "v.patch_embd.weight", (uint64_t)in * n);
    u->pe_b  = tensor(u, "v.patch_embd.bias", n);
    u->pn2_w = tensor(u, "v.patch_norm.2.weight", n);
    u->pn2_b = tensor(u, "v.patch_norm.2.bias", n);
    u->pos_w = tensor(u, "v.position_embd.weight", (uint64_t)n * u->grid * 2);
    u->pn3_w = tensor(u, "v.patch_norm.3.weight", n);
    u->pn3_b = tensor(u, "v.patch_norm.3.bias", n);
    u->mm_w  = tensor(u, "mm.input_projection.weight", (uint64_t)n * u->dim);
    u->img_loaded = true;
}
static bool from_pixels(sg_unified *u, uint8_t *px, uint32_t W, uint32_t H, double t0, sg_picture *out) {   // takes px
    if (px == NULL) return false;
    const uint32_t p = u->side, in = p * p * 3, n = u->wide;
    const double t1 = now_s();
    const uint32_t w = W / p, h = H / p, T = w * h;
    if (w > u->grid || h > u->grid) { free(px); return false; }
    ensure_img_weights(u);
    float *x = malloc((size_t)T * in * 4);
    if (x == NULL) { free(px); return false; }
    static float u8_lut[256];
    static bool lut_ready = false;
    if (!lut_ready) {
        for (int i = 0; i < 256; i++) u8_lut[i] = (float)i / 255.0f;
        lut_ready = true;
    }
    const size_t pp = (size_t)p * p;
    for (uint32_t ty = 0; ty < h; ty++) {
        for (uint32_t tx = 0; tx < w; tx++) {
            const size_t base = ((size_t)ty * w + tx) * in;
            float *xr = x + base, *xg = xr + pp, *xb = xg + pp;
            for (uint32_t j = 0; j < p; j++) {
                const uint8_t *row = px + (((size_t)ty * p + j) * W + (size_t)tx * p) * 3;
                float *dr = xr + (size_t)j * p, *dg = xg + (size_t)j * p, *db = xb + (size_t)j * p;
                for (uint32_t i = 0; i < p; i++, row += 3) {
                    dr[i] = u8_lut[row[0]];
                    dg[i] = u8_lut[row[1]];
                    db[i] = u8_lut[row[2]];
                }
            }
        }
    }
    free(px);
    layernorm(x, in, T, u->pn1_w, u->pn1_b);
    float *y = sgemm_cached(u->pe_w, "v.patch_embd.weight", x, T, in, n);
    free(x);
    if (y == NULL) return false;
    for (uint32_t t = 0; t < T; t++) vDSP_vadd(y + (size_t)t * n, 1, u->pe_b, 1, y + (size_t)t * n, 1, n);
    layernorm(y, n, T, u->pn2_w, u->pn2_b);
    for (uint32_t t = 0; t < T; t++) {
        float *r = y + (size_t)t * n;
        vDSP_vadd(r, 1, u->pos_w + (size_t)(t % w) * n, 1, r, 1, n);
        vDSP_vadd(r, 1, u->pos_w + ((size_t)u->grid + t / w) * n, 1, r, 1, n);
    }
    layernorm(y, n, T, u->pn3_w, u->pn3_b);
    rmsnorm(y, n, T);
    out->rows = sgemm_cached(u->mm_w, "mm.input_projection.weight", y, T, n, u->dim);
    free(y);
    if (out->rows == NULL) return false;
    out->w = w; out->h = h; out->n = T; out->dim = u->dim; out->prep_s = t1 - t0; out->encode_s = now_s() - t1;
    return true;
}
bool sg_unified_image(sg_unified *u, const char *path, uint32_t most, sg_picture *out) {
    const double t0 = now_s();
    uint32_t W = 0, H = 0;
    uint8_t *px = sg_vision_pixels(path, u->side, 0, most < LEAST ? LEAST : most > MOST ? MOST : most, &W, &H);
    return from_pixels(u, px, W, H, t0, out);
}
uint32_t sg_unified_video(const sg_unified *u, const char *path, uint32_t most, double *at, uint32_t room) { return sg_film(path, most, u->side, true, at, room); }
bool sg_unified_frame(sg_unified *u, const char *path, uint32_t most, uint32_t k, sg_picture *out) {
    const double t0 = now_s();
    uint32_t W = 0, H = 0;
    uint8_t *px = sg_film_frame(path, most, u->side, true, k, &W, &H);
    return from_pixels(u, px, W, H, t0, out);
}
bool sg_unified_sound(sg_unified *u, const char *path, sg_picture *out) {
    const double t0 = now_s();
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    ExtAudioFileRef f = NULL;
    const OSStatus open = url == NULL ? -1 : ExtAudioFileOpenURL(url, &f);
    if (url != NULL) CFRelease(url);
    if (open != noErr) return false;
    const AudioStreamBasicDescription want = { .mSampleRate = 16000, .mFormatID = kAudioFormatLinearPCM, .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagsNativeEndian,
                                               .mBytesPerPacket = 4, .mFramesPerPacket = 1, .mBytesPerFrame = 4, .mChannelsPerFrame = 1, .mBitsPerChannel = 32 };
    const size_t most = (size_t)SOUND_SECONDS * 16000;
    size_t n = 0, room = 0;
    float *x = NULL;
    bool ok = ExtAudioFileSetProperty(f, kExtAudioFileProperty_ClientDataFormat, sizeof(want), &want) == noErr;
    while (ok && n < most) {
        if (n + 65536 > room) {
            room = room ? 2 * room : 1 << 20;
            float *nx = realloc(x, room * 4);
            if (nx == NULL) { free(x); ExtAudioFileDispose(f); return false; }
            x = nx;
        }
        AudioBufferList b = { .mNumberBuffers = 1, .mBuffers = { { .mNumberChannels = 1, .mDataByteSize = 65536 * 4, .mData = x + n } } };
        UInt32 got = 65536;
        ok = ExtAudioFileRead(f, &got, &b) == noErr;
        if (got == 0) break;
        n += got;
    }
    ExtAudioFileDispose(f);
    if (!ok || n == 0) { free(x); return false; }
    const uint32_t T = (uint32_t)((n + u->chunk - 1) / u->chunk);
    const uint64_t total_f = (uint64_t)T * u->chunk;
    if (total_f > SIZE_MAX / 4) { free(x); return false; }
    if (total_f > room) {
        float *nx = realloc(x, (size_t)total_f * 4);
        if (nx == NULL) { free(x); return false; }
        x = nx;
    }
    memset(x + n, 0, (size_t)(total_f - n) * 4);
    const double t1 = now_s();
    if (!u->aud_loaded) {
        u->aud_w = tensor(u, "mm.a.input_projection.weight", (uint64_t)u->chunk * u->dim);
        u->aud_loaded = true;
    }
    rmsnorm(x, u->chunk, T);
    out->rows = sgemm_cached(u->aud_w, "mm.a.input_projection.weight", x, T, u->chunk, u->dim);
    free(x);
    if (out->rows == NULL) return false;
    out->w = T; out->h = 1; out->n = T; out->dim = u->dim; out->prep_s = t1 - t0; out->encode_s = now_s() - t1;
    return true;
}
