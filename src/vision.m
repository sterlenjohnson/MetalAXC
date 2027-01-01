// The picture encoders, all vision transformers over small patches of the picture:
// QWEN     Qwen3.5, Qwen3.6, Qwen4, Ornith 1.5 and Bonsai 2: 16 x 16 pixels, 2 x 2 patches make a token
// GEMMA    Gemma 4 26B: 16 x 16 pixels, the mean of 3 x 3 patches makes a token; norms without a mean, gated
// INKLING  Inkling 2: 20 x 20 pixels, 2 x 2 patches make a token; one more row that stands for the whole picture
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <AVFoundation/AVFoundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "dequant.h"
#include "gguf.h"
#include "vision.h"
#include "vision_source.h"

typedef struct { uint32_t n_in, xs, ws, ys, xz, wz, yz, n_out, rows; } vi_mm;
typedef struct { uint32_t n, xs, ys; float eps; } vi_norm;
typedef struct { uint32_t hd, nh, xs, qs, qz, vs, vz; float scale; } vi_split;
typedef struct { uint32_t n, s, z, pad; } vi_soft;
typedef struct { const sg_gguf_tensor_info *t; __strong id<MTLBuffer> w, b; NSUInteger at; uint32_t n_in, n_out, ws; float *times; } vi_w;   // times: a factor for each row of the result
enum { QKV, OUT, UP, DOWN, K, V, GATE, MATRICES };   // with K and V, QKV is Q alone
enum { N1W, N1B, N2W, N2B, N1P, N2P, QN, KN, VECTORS };   // P: the norm after the step
typedef struct { vi_w w[MATRICES]; __strong id<MTLBuffer> v[VECTORS]; } vi_layer;

enum { TO_HALF, TO_GELU, TO_ADD, TO_FLOAT, TO_TIMES, TO_GELU_ERF, MODES };
enum { QWEN, GEMMA, INKLING };
#define MAX_LAYERS 64
#define MAX_ROW 16384
// The matrices of the layers are read from the file while the encoder runs: two layers are in
// VRAM at a time, so between pictures the language model has the memory. The last two steps
// (mm.0 and mm.2) count as layers with one matrix.
struct sg_vision {
    sg_gguf *g;
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    id<MTLComputePipelineState> mul[MODES][2], norm[3], heads, soft, flat;
    uint32_t kind, merge, n, nh, hd, nl, patch, side, dim; float eps, mean[3], std[3];
    vi_w patches; id<MTLBuffer> pw, pb; const float *place; float *place_own, *cls, *bias, *scale, *last; uint64_t slot;   // slot: bytes of the largest layer
    vi_layer L[MAX_LAYERS + 2];
};

static double now_s(void) { struct timeval t; gettimeofday(&t, NULL); return (double)t.tv_sec + (double)t.tv_usec * 1e-6; }
static void die(const char *what, const char *why) { fprintf(stderr, "vision: %s: %s\n", what, why); exit(1); }
static uint32_t stride(uint32_t n) { return ((n + 3) & ~3u) + 20; }   // never a power of two

static double num(const sg_vision *v, const char *key, double dflt) {
    const sg_gguf_value *x = sg_gguf_find(v->g, key);
    if (x == NULL) { if (isnan(dflt)) die(key, "missing"); return dflt; }
    return x->type == SG_GGUF_TYPE_UINT32 ? x->v.u32 : x->type == SG_GGUF_TYPE_FLOAT32 ? (double)x->v.f32 : dflt;
}
static float *floats(const sg_vision *v, const char *name, uint64_t want) {
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(v->g, name);
    if (t == NULL) die(name, "tensor missing");
    const uint64_t n = sg_gguf_tensor_nelements(t);
    if (n != want) die(name, "unexpected size");
    const void *p = sg_gguf_tensor_data(v->g, t);
    float *f = malloc(n * 4);
    if (p == NULL || f == NULL || !sg_dequant_row(t->type, p, f, n)) die(name, "cannot read the tensor");
    return f;
}
static id<MTLBuffer> try_vram(const sg_vision *v, uint64_t n) {
    return [v->dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
}
static id<MTLBuffer> try_shared(const sg_vision *v, uint64_t n) {
    return [v->dev newBufferWithLength:n options:MTLResourceStorageModeShared];
}
static id<MTLBuffer> vram(const sg_vision *v, uint64_t n) {
    id<MTLBuffer> b = try_vram(v, n);
    if (b == nil) die("memory", "the graphics card is full");
    return b;
}
static id<MTLBuffer> shared(const sg_vision *v, uint64_t n) {
    id<MTLBuffer> b = try_shared(v, n);
    if (b == nil) die("memory", "no room");
    return b;
}
static id<MTLBuffer> moved(const sg_vision *v, id<MTLBuffer> s) {
    id<MTLBuffer> d = vram(v, s.length);
    id<MTLCommandBuffer> cb = [v->q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:s sourceOffset:0 toBuffer:d destinationOffset:0 size:s.length];
    [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return d;
}
static void to_half(const float *f, void *h, uint64_t n) {
    vImage_Buffer a = { (void *)(uintptr_t)f, 1, n, n * 4 }, b = { h, 1, n, n * 2 };
    vImageConvert_PlanarFtoPlanar16F(&a, &b, kvImageNoFlags);
}
static id<MTLBuffer> vec(const sg_vision *v, const char *name, uint32_t n) {
    float *f = floats(v, name, n);
    id<MTLBuffer> s = shared(v, ((uint64_t)n * 4 + 15) & ~15ull);
    memcpy(s.contents, f, (size_t)n * 4);
    free(f);
    return moved(v, s);
}
static vi_w weights(const sg_vision *v, const float *f, uint32_t n_in, uint32_t n_out, const char *bias) {   // bias NULL: none
    vi_w w = { .n_in = n_in, .n_out = n_out, .ws = stride(n_in) };
    if (n_in % 4 != 0 || n_out % 4 != 0) die("v.patch_embd.weight", "size is not a multiple of 4");
    id<MTLBuffer> s = shared(v, (uint64_t)w.ws * 2 * n_out);
    for (uint32_t i = 0; i < n_out; i++) to_half(f + (uint64_t)i * n_in, (uint8_t *)s.contents + (uint64_t)i * w.ws * 2, n_in);
    w.w = moved(v, s); if (bias != NULL) w.b = vec(v, bias, n_out);
    return w;
}
static vi_w later(const sg_vision *v, const char *base, uint32_t n_in, uint32_t n_out) {   // all but the matrix, which is checked
    char a[128], b[128];
    snprintf(a, sizeof(a), "%s.weight", base); snprintf(b, sizeof(b), "%s.bias", base);
    vi_w w = { .t = sg_gguf_find_tensor(v->g, a), .n_in = n_in, .n_out = n_out, .ws = stride(n_in) };
    if (w.t == NULL || sg_gguf_tensor_nelements(w.t) != (uint64_t)n_in * n_out || w.t->dims[0] != n_in || sg_gguf_tensor_data(v->g, w.t) == NULL) die(a, "missing or of an unexpected size");
    uint32_t bs = 1, bb = 0;
    if (!sg_ggml_type_traits(w.t->type, &bs, &bb) || bs == 0 || bs > 256) die(a, "unsupported type");
    if (n_in % bs != 0) die(a, "unexpected row length");
    if (n_in % 4 != 0 || n_out % 4 != 0) die(a, "size is not a multiple of 4");
    float probe[256];
    if (!sg_dequant_row(w.t->type, sg_gguf_tensor_data(v->g, w.t), probe, bs)) die(a, "unsupported type");
    if (v->kind == QWEN || sg_gguf_find_tensor(v->g, b) != NULL) w.b = vec(v, b, n_out);
    return w;
}
static uint64_t layer_bytes(const vi_layer *L) {
    uint64_t n = 0;
    for (int i = 0; i < MATRICES; i++) n += (uint64_t)L->w[i].ws * 2 * L->w[i].n_out;
    return n;
}
// the matrices of layer L into dst, one after the other
static void fetch(const sg_vision *v, vi_layer *L, id<MTLBuffer> st, id<MTLBuffer> dst, id<MTLCommandBuffer> cb) {
    uint64_t at = 0;
    for (int i = 0; i < MATRICES; i++) {
        vi_w *w = &L->w[i];
        if (w->t == NULL) continue;
        const uint8_t *src = sg_gguf_tensor_data(v->g, w->t);
        uint8_t *d = (uint8_t *)st.contents + at;
        const uint64_t rb = sg_gguf_tensor_nbytes(w->t) / w->n_out;
        const uint32_t n_in = w->n_in, ws = w->ws, n_out = w->n_out, type = w->t->type;
        const float *times = w->times;
        dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
            float *f = (type == SG_GGML_TYPE_F16 && times == NULL) ? NULL : malloc((size_t)n_in * sizeof(float));
            if (f == NULL && !(type == SG_GGML_TYPE_F16 && times == NULL)) return;
            for (uint64_t y = n_out * k / 16; y < n_out * (k + 1) / 16; y++) {
                if (type == SG_GGML_TYPE_F16 && times == NULL) memcpy(d + y * ws * 2, src + y * rb, (size_t)n_in * 2);
                else if (sg_dequant_row(type, src + y * rb, f, n_in)) {
                    if (times != NULL) vDSP_vsmul(f, 1, &times[y], f, 1, n_in);
                    to_half(f, d + y * ws * 2, n_in);
                }
            }
            free(f);
        });
        w->w = dst; w->at = at;
        at += (uint64_t)ws * 2 * n_out;
    }
    if (at == 0) return;
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:st sourceOffset:0 toBuffer:dst destinationOffset:0 size:at];
    [bl endEncoding];
}

sg_vision *sg_vision_open(const char *path) { @autoreleasepool {
    sg_vision *v = calloc(1, sizeof(*v));
    char err[256];
    if ((v->g = sg_gguf_open(path, err, sizeof(err))) == NULL) die(path, err);
    const sg_gguf_value *t = sg_gguf_find(v->g, "clip.projector_type");
    if (t == NULL) t = sg_gguf_find(v->g, "clip.vision.projector_type");
    static const char *const kinds[3] = { "qwen3vl_merger", "gemma4v", "inkling2v" };
    for (v->kind = 0; v->kind < 3; v->kind++) if (t != NULL && t->type == SG_GGUF_TYPE_STRING && t->v.str.len == strlen(kinds[v->kind]) && memcmp(t->v.str.data, kinds[v->kind], t->v.str.len) == 0) break;
    if (v->kind == 3) die(path, "only projectors of the types qwen3vl_merger, gemma4v and inkling2v are supported");
    const bool gemma = v->kind == GEMMA;
    v->merge = gemma ? 3 : 2;
    if (gemma && sg_gguf_find_tensor(v->g, "v.blk.0.attn_q.input_max") != NULL) die(path, "matrices with limits are not supported");
    v->n = (uint32_t)num(v, "clip.vision.embedding_length", NAN); v->nh = (uint32_t)num(v, "clip.vision.attention.head_count", NAN);
    v->nl = (uint32_t)num(v, "clip.vision.block_count", NAN); v->patch = (uint32_t)num(v, "clip.vision.patch_size", NAN);
    v->dim = (uint32_t)num(v, "clip.vision.projection_dim", NAN); v->eps = (float)num(v, "clip.vision.attention.layer_norm_epsilon", 1e-6);
    const uint32_t ff = (uint32_t)num(v, "clip.vision.feed_forward_length", NAN);
    if (v->nl == 0 || v->nl > MAX_LAYERS || v->nh == 0 || v->n % v->nh != 0 || v->n > MAX_ROW / 4 || ff > MAX_ROW || v->patch == 0 || v->patch > 64 || num(v, gemma ? "clip.vision.projector.scale_factor" : "clip.vision.spatial_merge_size", v->merge) != v->merge) die(path, "unexpected encoder size");
    v->hd = v->n / v->nh;
    if (v->hd % 4 != 0) die(path, "unexpected head size");
    for (int k = 0; k < 2; k++) {
        const sg_gguf_value *a = sg_gguf_find(v->g, k ? "clip.vision.image_std" : "clip.vision.image_mean");
        for (uint32_t i = 0; i < 3; i++) (k ? v->std : v->mean)[i] = a != NULL && a->type == SG_GGUF_TYPE_ARRAY && a->v.arr.n == 3 ? a->v.arr.items[i].v.f32 : 0.5f;
    }
    if (gemma) for (int i = 0; i < 3; i++) v->mean[i] = v->std[i] = 0.5f;   // the encoder itself takes 2 x - 1
    const sg_gguf_value *ds = sg_gguf_find(v->g, "clip.vision.is_deepstack_layers");
    if (ds != NULL && ds->type == SG_GGUF_TYPE_ARRAY) for (uint64_t i = 0; i < ds->v.arr.n; i++) if (ds->v.arr.items[i].v.b) die(path, "deepstack layers are not supported");

    const bool low = getenv("VI_INTEL") != NULL && atoi(getenv("VI_INTEL")) != 0;   // VI_INTEL=1: on the processor's own graphics
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (d.isLowPower == low) { v->dev = d; break; }
    if (v->dev == nil) v->dev = MTLCreateSystemDefaultDevice();
    v->q = [v->dev newCommandQueue];
    NSError *e = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
    id<MTLLibrary> lib = [v->dev newLibraryWithSource:[NSString stringWithUTF8String:VI_MSL_SOURCE] options:o error:&e];
    if (lib == nil) die("kernels", e.localizedDescription.UTF8String);
    id<MTLComputePipelineState> (^pipe)(NSString *, MTLFunctionConstantValues *) = ^(NSString *n, MTLFunctionConstantValues *c) {
        NSError *x = nil;
        id<MTLFunction> f = c == nil ? [lib newFunctionWithName:n] : [lib newFunctionWithName:n constantValues:c error:&x];
        id<MTLComputePipelineState> p = f == nil ? nil : [v->dev newComputePipelineStateWithFunction:f error:&x];
        if (p == nil) die(n.UTF8String, x.localizedDescription.UTF8String);
        return p;
    };
    MTLFunctionConstantValues *(^with)(uint32_t, bool, uint32_t) = ^(uint32_t mode, bool bias, uint32_t to) {
        MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
        const uint32_t pairs = v->kind;
        [c setConstantValue:&mode type:MTLDataTypeUInt atIndex:0]; [c setConstantValue:&bias type:MTLDataTypeBool atIndex:1];
        [c setConstantValue:&pairs type:MTLDataTypeUInt atIndex:2]; [c setConstantValue:&gemma type:MTLDataTypeBool atIndex:3]; [c setConstantValue:&to type:MTLDataTypeUInt atIndex:4];
        return c;
    };
    for (uint32_t m = 0; m < MODES; m++) for (int b = 0; b < 2; b++) v->mul[m][b] = pipe(@"vi_mul", with(m, b != 0, 0));
    for (uint32_t m = 0; m < 3; m++) v->norm[m] = pipe(@"vi_layernorm", with(0, false, m));
    v->heads = pipe(@"vi_heads", with(0, false, 0)); v->soft = pipe(@"vi_softmax", nil); v->flat = pipe(@"vi_flat", nil);

    // the patch filters as one matrix; Qwen has two, one for each of a pair of frames
    const uint32_t pp = v->patch * v->patch * 3;
    float *a = floats(v, "v.patch_embd.weight", (uint64_t)pp * v->n);
    if (v->kind == QWEN) {
        float *b = floats(v, "v.patch_embd.weight.1", (uint64_t)pp * v->n), *f = malloc((uint64_t)pp * 2 * v->n * 4);
        for (uint32_t i = 0; i < v->n; i++) { memcpy(f + (uint64_t)i * 2 * pp, a + (uint64_t)i * pp, pp * 4); memcpy(f + (uint64_t)(2 * i + 1) * pp, b + (uint64_t)i * pp, pp * 4); }
        v->patches = weights(v, f, 2 * pp, v->n, "v.patch_embd.bias");
        free(b); free(f);
    } else v->patches = weights(v, a, pp, v->n, NULL);
    free(a);
    const sg_gguf_tensor_info *pt = sg_gguf_find_tensor(v->g, "v.position_embd.weight");
    if (pt == NULL) die("v.position_embd.weight", "tensor missing");
    const uint64_t places = sg_gguf_tensor_nelements(pt) / v->n;
    v->side = gemma ? (uint32_t)(places / 2) : (uint32_t)lround(sqrt((double)places));   // Gemma: a table for the column, one for the row
    if ((gemma ? 2ull * v->side : (uint64_t)v->side * v->side) != places || v->side == 0) die("v.position_embd.weight", "unexpected size");
    if (pt->type == SG_GGML_TYPE_F32 && (v->place = sg_gguf_tensor_data(v->g, pt)) != NULL) v->place_own = NULL;   // read from the file as needed
    else v->place = v->place_own = floats(v, "v.position_embd.weight", places * v->n);
    for (uint32_t i = 0; i < v->nl; i++) @autoreleasepool {
        vi_layer *L = &v->L[i];
        char s[128];
#define N(x) (snprintf(s, sizeof(s), "v.blk.%u." x, i), s)
        if (v->kind == QWEN) L->w[QKV] = later(v, N("attn_qkv"), v->n, 3 * v->n);
        else { L->w[QKV] = later(v, N("attn_q"), v->n, v->n); L->w[K] = later(v, N("attn_k"), v->n, v->n); L->w[V] = later(v, N("attn_v"), v->n, v->n); }
        L->w[OUT] = later(v, N("attn_out"), v->n, v->n);
        L->w[UP] = later(v, N("ffn_up"), v->n, ff); L->w[DOWN] = later(v, N("ffn_down"), ff, v->n);
        L->v[N1W] = vec(v, N("ln1.weight"), v->n); L->v[N2W] = vec(v, N("ln2.weight"), v->n);
        if (gemma) {
            L->w[GATE] = later(v, N("ffn_gate"), v->n, ff);
            L->v[N1P] = vec(v, N("attn_post_norm.weight"), v->n); L->v[N2P] = vec(v, N("ffn_post_norm.weight"), v->n);
            L->v[QN] = vec(v, N("attn_q_norm.weight"), v->hd); L->v[KN] = vec(v, N("attn_k_norm.weight"), v->hd);
        } else { L->v[N1B] = vec(v, N("ln1.bias"), v->n); L->v[N2B] = vec(v, N("ln2.bias"), v->n); }
        if (v->kind == INKLING) for (int k = 0; k < 2; k++) {   // the scale of a step's result goes into its last matrix
            vi_w *w = &L->w[k ? DOWN : OUT];
            w->times = floats(v, k ? N("ls2.weight") : N("ls1.weight"), v->n);
            float *b = floats(v, k ? N("ffn_down.bias") : N("attn_out.bias"), v->n);
            vDSP_vmul(b, 1, w->times, 1, b, 1, v->n);
            id<MTLBuffer> h = shared(v, (uint64_t)v->n * 4);
            memcpy(h.contents, b, (size_t)v->n * 4); free(b);
            w->b = moved(v, h);
        }
#undef N
    }
    if (gemma) {
        v->bias = floats(v, "v.std_bias", v->n); v->scale = floats(v, "v.std_scale", v->n);
        float *f = floats(v, "mm.input_projection.weight", (uint64_t)v->n * v->dim);
        v->last = malloc((size_t)v->n * v->dim * 4);
        vDSP_mtrans(f, 1, v->last, 1, v->n, v->dim); free(f);   // a row for each number that goes in
    } else {
        const bool q = v->kind == QWEN;
        v->pw = vec(v, q ? "v.post_ln.weight" : "v.pre_ln.weight", v->n); v->pb = vec(v, q ? "v.post_ln.bias" : "v.pre_ln.bias", v->n);
        v->L[v->nl].w[0] = later(v, q ? "mm.0" : "mm.1", 4 * v->n, 4 * v->n); v->L[v->nl + 1].w[0] = later(v, "mm.2", 4 * v->n, v->dim);
        if (!q) {
            v->cls = floats(v, "v.class_embd", v->n);
            float *b = floats(v, "v.class_position_embd.weight", v->n);
            vDSP_vadd(v->cls, 1, b, 1, v->cls, 1, v->n); free(b);
        }
    }
    for (uint32_t i = 0; i < v->nl + 2; i++) v->slot = MAX(v->slot, layer_bytes(&v->L[i]));
    return v;
} }
#define SCORES (128ull << 20)
uint64_t sg_vision_bytes(const sg_vision *v) { return 2 * v->slot + SCORES + (128ull << 20); }
void sg_vision_close(sg_vision *v) {
    if (v == NULL) return;
    for (uint32_t i = 0; i < v->nl + 2; i++) {
        vi_layer *L = &v->L[i];
        for (int k = 0; k < MATRICES; k++) { L->w[k].w = L->w[k].b = nil; free(L->w[k].times); }
        for (int k = 0; k < VECTORS; k++) L->v[k] = nil;
    }
    v->patches.w = v->patches.b = v->pw = v->pb = nil;
    for (int m = 0; m < MODES; m++) v->mul[m][0] = v->mul[m][1] = nil;
    for (int m = 0; m < 3; m++) v->norm[m] = nil;
    v->heads = v->soft = v->flat = nil; v->q = nil; v->dev = nil;
    sg_gguf_close(v->g); free(v->place_own); free(v->cls); free(v->bias); free(v->scale); free(v->last); free(v);
}

// ---- pixels ----
static uint8_t *pixels(CGImageRef im, uint32_t *w, uint32_t *h) {   // RGB, 3 bytes per pixel; takes the image
    if (im == NULL) return NULL;
    const size_t W = CGImageGetWidth(im), H = CGImageGetHeight(im);
    // Cap at 64 MP (e.g. 8000x8000) to prevent PNG/JPEG decompression-bomb OOM on a 16 GB host.
    if (W == 0 || H == 0 || W > 16384 || H > 16384 || W * H > 64000000) { CGImageRelease(im); return NULL; }
    CGColorSpaceRef own = CGImageGetColorSpace(im);   // the file's own numbers, as in the models' training
    CGColorSpaceRef cs = own != NULL && CGColorSpaceGetModel(own) == kCGColorSpaceModelRGB && CGColorSpaceSupportsOutput(own) ? CGColorSpaceRetain(own) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    uint8_t *px = malloc(W * H * 4);
    CGContextRef c = px == NULL ? NULL : CGBitmapContextCreate(px, W, H, 8, W * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(cs);
    if (c == NULL) { CGImageRelease(im); free(px); return NULL; }
    CGContextSetRGBFillColor(c, 1, 1, 1, 1); CGContextFillRect(c, CGRectMake(0, 0, W, H));
    CGContextDrawImage(c, CGRectMake(0, 0, W, H), im);
    CGContextRelease(c); CGImageRelease(im);
    // In-place SIMD RGBA8888 -> RGB888 packing (row stride 4*W -> 3*W)
    uint8_t *rgb = malloc(W * H * 3);
    if (rgb != NULL) {
        vImage_Buffer src = { px, H, W, W * 4 }, dst = { rgb, H, W, W * 3 };
        if (vImageConvert_RGBA8888toRGB888(&src, &dst, kvImageNoFlags) == kvImageNoError) {
            free(px);
            *w = (uint32_t)W; *h = (uint32_t)H;
            return rgb;
        }
        free(rgb);
    }
    for (size_t i = 0; i < W * H; i++) { px[3 * i] = px[4 * i]; px[3 * i + 1] = px[4 * i + 1]; px[3 * i + 2] = px[4 * i + 2]; }
    *w = (uint32_t)W; *h = (uint32_t)H;
    return px;
}
static uint8_t *decode(const char *path, uint32_t *w, uint32_t *h) {   // turned upright
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    CGImageSourceRef src = url == NULL ? NULL : CGImageSourceCreateWithURL(url, NULL);
    if (url != NULL) CFRelease(url);
    if (src == NULL) return NULL;
    NSDictionary *p = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, NULL));
    CGImageRef im;
    if ([p[(id)kCGImagePropertyOrientation] intValue] > 1) {
        const int most = MAX([p[(id)kCGImagePropertyPixelWidth] intValue], [p[(id)kCGImagePropertyPixelHeight] intValue]);
        im = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)@{ (id)kCGImageSourceCreateThumbnailFromImageAlways: @YES, (id)kCGImageSourceCreateThumbnailWithTransform: @YES, (id)kCGImageSourceThumbnailMaxPixelSize: @(most) });
    } else im = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    return pixels(im, w, h);
}
// one direction of Pillow's bicubic resize: line i of the result from lines (or columns) of the source
static double cubic(double x) { x = fabs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0; }
static uint8_t *resize1(const uint8_t *s, uint32_t w, uint32_t h, uint32_t to, bool across) {
    if (to == 0) to = 1;
    const uint32_t from = across ? w : h, W = across ? to : w, H = across ? h : to;
    const double sc = (double)from / to, fs = sc < 1 ? 1 : sc, sup = 2 * fs;
    uint8_t *d = malloc((size_t)W * H * 3);
    const uint32_t cap = (uint32_t)ceil(sup) * 2 + 2;
    float *k = calloc((size_t)to * cap, 4); uint32_t *lo = malloc((size_t)to * 4), *cnt = malloc((size_t)to * 4);
    if (d == NULL || k == NULL || lo == NULL || cnt == NULL) {
        free(d); free(k); free(lo); free(cnt);
        return NULL;
    }
    for (uint32_t i = 0; i < to; i++) {
        const double mid = (i + 0.5) * sc;
        const int a = MAX(0, (int)(mid - sup + 0.5)), b = MIN((int)from, (int)(mid + sup + 0.5));
        double sum = 0;
        for (int j = a; j < b; j++) sum += cubic((j - mid + 0.5) / fs);
        for (int j = a; j < b; j++) k[(size_t)i * cap + (uint32_t)(j - a)] = (float)(cubic((j - mid + 0.5) / fs) / sum);
        lo[i] = (uint32_t)a; cnt[i] = (uint32_t)(b - a);
    }
    dispatch_apply(H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
        for (uint32_t x = 0; x < W; x++) {
            const uint32_t i = across ? x : (uint32_t)y;
            const float *kk = k + (size_t)i * cap;
            const uint8_t *p = across ? s + (y * w + lo[i]) * 3 : s + ((size_t)lo[i] * w + x) * 3;
            const size_t step = across ? 3 : (size_t)w * 3;
            float c[3] = { 0.5f, 0.5f, 0.5f };
            for (uint32_t j = 0; j < cnt[i]; j++, p += step) for (int z = 0; z < 3; z++) c[z] += kk[j] * p[z];
            for (int z = 0; z < 3; z++) d[(y * W + x) * 3 + (size_t)z] = (uint8_t)(c[z] < 0 ? 0 : c[z] > 255 ? 255 : c[z]);
        }
    });
    free(k); free(lo); free(cnt);
    return d;
}
// the size the picture is read at: both sides whole tokens, least to most tokens in all
static void fit(uint32_t w, uint32_t h, uint32_t f, uint32_t least, uint32_t most, uint32_t *W, uint32_t *H) {
    const double lo = (double)least * f * f, hi = (double)most * f * f;
    double a = MAX((double)f, nearbyint((double)w / f) * f), b = MAX((double)f, nearbyint((double)h / f) * f);
    if (a * b > hi) { const double z = sqrt((double)w * h / hi); a = MAX((double)f, floor(w / z / f) * f); b = MAX((double)f, floor(h / z / f) * f); }
    else if (a * b < lo) { const double z = sqrt(lo / ((double)w * h)); a = ceil(w * z / f) * f; b = ceil(h * z / f) * f; }
    if (a * b > hi) { if (a > b) a = MAX((double)f, floor(hi / b / f) * f); else b = MAX((double)f, floor(hi / a / f) * f); }   // very long pictures
    *W = (uint32_t)a; *H = (uint32_t)b;
}
// Gemma 4: as large as `most` tokens allow, small pictures too (get_aspect_ratio_preserving_size of its processor)
static void fill(uint32_t w, uint32_t h, uint32_t f, uint32_t most, uint32_t *W, uint32_t *H) {
    if (most == 0) most = 1;
    const double z = sqrt((double)most * f * f / ((double)w * h));
    uint32_t a = (uint32_t)floor(z * w / f), b = (uint32_t)floor(z * h / f);
    if (a == 0) { a = 1; b = MIN(MAX(1u, h / w), most); }
    else if (b == 0) { b = 1; a = MIN(MAX(1u, w / h), most); }
    *W = a * f; *H = b * f;
}

// ---- the encoder ----
static void mul(const sg_vision *v, id<MTLComputeCommandEncoder> E, int mode, id<MTLBuffer> x, uint32_t xs, uint32_t xz, const vi_w *w, uint32_t wz, id<MTLBuffer> y, NSUInteger yo, uint32_t ys, uint32_t yz, uint32_t T, uint32_t heads) {
    const vi_mm a = { w->n_in, xs, w->ws, ys, xz, wz, yz, (w->n_out + 3) & ~3u, T };
    [E setComputePipelineState:v->mul[mode][w->b != nil]];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w->w offset:w->at atIndex:1];
    [E setBuffer:y offset:yo atIndex:2]; [E setBuffer:y offset:yo atIndex:3];
    [E setBuffer:w->b != nil ? w->b : w->w offset:0 atIndex:4]; [E setBytes:&a length:sizeof(a) atIndex:5];
    [E dispatchThreadgroups:MTLSizeMake((w->n_out + 63) / 64, (T + 63) / 64, heads) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
static void norm(const sg_vision *v, id<MTLComputeCommandEncoder> E, int to, id<MTLBuffer> x, uint32_t xs, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y, uint32_t ys, uint32_t T) {
    const vi_norm a = { v->n, xs, ys, v->eps };
    [E setComputePipelineState:v->norm[to]];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w offset:0 atIndex:1]; [E setBuffer:b != nil ? b : w offset:0 atIndex:2]; [E setBuffer:y offset:0 atIndex:3]; [E setBuffer:y offset:0 atIndex:5];
    [E setBytes:&a length:sizeof(a) atIndex:4]; [E setThreadgroupMemoryLength:64 * 8 atIndex:0];
    [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
// px: the two frames of a step (the same one twice for a still), each W x H x 3, of which RW x RH are the picture
static bool encode(sg_vision *v, const uint8_t *const px[2], uint32_t W, uint32_t H, uint32_t RW, uint32_t RH, sg_picture *out) { @autoreleasepool {
    // The rows are the patches, for Inkling then the one that stands for them all, then up to three empty ones.
    const uint32_t p = v->patch, gw = W / p, gh = H / p, real = gw * gh, rows = real + (v->kind == INKLING), T = (rows + 3) & ~3u, n = v->n, pp = p * p * 3, xs = stride(n), hq = v->hd / 4, kind = v->kind;
    const int films = kind == QWEN ? 2 : 1;
    if (kind == GEMMA && (gw > v->side || gh > v->side)) return false;
    id<MTLBuffer> in = try_shared(v, (uint64_t)T * stride(2 * pp) * 2), place = try_shared(v, (uint64_t)T * xs * 4), turn = try_shared(v, (uint64_t)T * v->hd * 4);
    if (in == nil || place == nil || turn == nil) return false;
    const uint32_t is = stride((uint32_t)films * pp);
    float (*const lut)[256] = malloc(sizeof(float[3][256]));
    if (lut == NULL) return false;
    for (int c = 0; c < 3; c++) for (int i = 0; i < 256; i++) lut[c][i] = ((float)i / 255.0f - v->mean[c]) / v->std[c];
    double *const inv_freq = malloc((size_t)hq * sizeof(double));
    if (inv_freq == NULL) { free(lut); return false; }
    const double base_f = kind == GEMMA ? 100.0 : 10000.0;
    for (uint32_t i = 0; i < hq; i++) inv_freq[i] = pow(base_f, -(double)i / (double)hq);
    uint8_t *const ib = in.contents; float *const pb = place.contents, *const tb = turn.contents;
    __block _Atomic bool prep_oom = false;
    const size_t chunks = real < 32 ? real : 32;
    const size_t step = (real + chunks - 1) / chunks;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        float *f = malloc((size_t)films * pp * sizeof(float));
        if (f == NULL) { atomic_store_explicit(&prep_oom, true, memory_order_relaxed); return; }
        const size_t t0 = c * step, t1 = t0 + step < real ? t0 + step : real;
        for (size_t t = t0; t < t1; t++) {
            uint32_t x = (uint32_t)t % gw, y = (uint32_t)t / gw;
            if (kind != GEMMA) {   // 2 x 2 patches lie together
                const uint32_t b = (uint32_t)t / 4, bx = b % (gw / 2), by = b / (gw / 2);
                x = bx * 2 + ((uint32_t)t & 1); y = by * 2 + (((uint32_t)t >> 1) & 1);
            }
            for (int k = 0; k < films; k++) for (uint32_t ch = 0; ch < 3; ch++) for (uint32_t j = 0; j < p; j++) for (uint32_t i = 0; i < p; i++)
                f[(uint32_t)k * pp + (ch * p + j) * p + i] = x * p + i < RW && y * p + j < RH ? lut[ch][px[k][(((size_t)y * p + j) * W + x * p + i) * 3 + ch]] : (-1 / 255.0f - v->mean[ch]) / v->std[ch];
            to_half(f, ib + t * is * 2, (uint32_t)films * pp);
            if (kind == GEMMA) vDSP_vadd(v->place + (size_t)x * n, 1, v->place + ((size_t)v->side + y) * n, 1, pb + t * xs, 1, n);
            else {   // learned places on a side x side grid, stretched over the picture: from corner to corner, for Inkling from edge to edge
                const double most = v->side - 1;
                const double fx = kind == INKLING ? MIN(MAX((x + 0.5) * v->side / gw - 0.5, 0), most) : gw > 1 ? x * most / (gw - 1) : 0;
                const double fy = kind == INKLING ? MIN(MAX((y + 0.5) * v->side / gh - 0.5, 0), most) : gh > 1 ? y * most / (gh - 1) : 0;
                const uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy, x1 = MIN(x0 + 1, v->side - 1), y1 = MIN(y0 + 1, v->side - 1);
                const float u = (float)(fx - x0), w = (float)(fy - y0);
                const float *A = v->place + (size_t)(y0 * v->side + x0) * n, *B = v->place + (size_t)(y0 * v->side + x1) * n, *C = v->place + (size_t)(y1 * v->side + x0) * n, *D = v->place + (size_t)(y1 * v->side + x1) * n;
                for (uint32_t i = 0; i < n; i++) pb[t * xs + i] = (1 - w) * ((1 - u) * A[i] + u * B[i]) + w * ((1 - u) * C[i] + u * D[i]);
            }
            // one half of the pairs turns with the row, the other with the column; Qwen has the row first
            const uint32_t first = kind == QWEN ? y : kind == GEMMA ? x : x + 1, then = kind == QWEN ? x : kind == GEMMA ? y : y + 1;
            for (uint32_t i = 0; i < hq; i++) {
                const double a0 = first * inv_freq[i], a1 = then * inv_freq[i];
                tb[(t * 2 * hq + i) * 2] = (float)cos(a0); tb[(t * 2 * hq + i) * 2 + 1] = (float)sin(a0);
                tb[(t * 2 * hq + hq + i) * 2] = (float)cos(a1); tb[(t * 2 * hq + hq + i) * 2 + 1] = (float)sin(a1);
            }
        }
        free(f);
    });
    if (rows > real) {
        memcpy(pb + (size_t)real * xs, v->cls, (size_t)n * 4);
        for (uint32_t i = 0; i < 2 * hq; i++) tb[((size_t)real * 2 * hq + i) * 2] = 1;
    }
    free(inv_freq);
    free(lut);
    if (atomic_load(&prep_oom)) return false;

    const uint32_t ff = v->L[0].w[UP].n_out, qs = v->hd + 4, qz = qs * T, ss = stride(T), vz = ss * v->hd, tok = real / (v->merge * v->merge), hs = stride(ff);
    const uint32_t R = MIN(T, MAX(64u, (uint32_t)(SCORES / ((uint64_t)ss * 2 * v->nh)) & ~63u)), sz = ss * R;   // patches that look at once
    id<MTLBuffer> x = try_vram(v, (uint64_t)T * xs * 4), h = try_vram(v, (uint64_t)T * MAX(stride(3 * n), hs) * 2), nx = try_vram(v, (uint64_t)T * xs * 2);
    id<MTLBuffer> q = try_vram(v, (uint64_t)qz * v->nh * 2), k = try_vram(v, (uint64_t)qz * v->nh * 2), val = try_vram(v, (uint64_t)vz * v->nh * 2), s = try_vram(v, (uint64_t)sz * v->nh * 2);
    const uint32_t up4 = (tok + 3) & ~3u, ms = stride(4 * n), ds = (v->dim + 3) & ~3u;
    id<MTLBuffer> const none = nil, z = kind == GEMMA ? try_vram(v, (uint64_t)T * xs * 4) : none, m = kind == GEMMA ? none : try_vram(v, (uint64_t)up4 * MAX(ms, 4 * n) * 2),
                        flat = kind == GEMMA ? none : try_vram(v, (uint64_t)up4 * 4 * n * 2), y = try_shared(v, kind == GEMMA ? (uint64_t)T * xs * 4 : (uint64_t)up4 * ds * 4);
    id<MTLBuffer> const st0 = try_shared(v, v->slot), st1 = try_shared(v, v->slot), dst0 = try_vram(v, v->slot), dst1 = try_vram(v, v->slot);
    if (x == nil || h == nil || nx == nil || q == nil || k == nil || val == nil || s == nil || y == nil ||
        st0 == nil || st1 == nil || dst0 == nil || dst1 == nil ||
        (kind == GEMMA ? z == nil : (m == nil || flat == nil))) {
        fprintf(stderr, "vision: out of memory encoding image (%u x %u)\n", W, H);
        return false;
    }
    // Command buffer i has layer i; layer i + 2 goes where it was, so that one waits for it.
    __block struct { __strong id<MTLCommandBuffer> c[2]; } R2 = { { nil, nil } };
    __block bool bad = false;
    id<MTLCommandBuffer> (^next)(uint32_t) = ^id<MTLCommandBuffer>(uint32_t i) {
        if (R2.c[i % 2] != nil) { [R2.c[i % 2] waitUntilCompleted]; if (R2.c[i % 2].error != nil && !bad) { bad = true; fprintf(stderr, "vision: %s\n", R2.c[i % 2].error.localizedDescription.UTF8String); } }
        id<MTLCommandBuffer> c = [v->q commandBuffer];
        fetch(v, &v->L[i], i % 2 ? st1 : st0, i % 2 ? dst1 : dst0, c);
        return c;
    };
    id<MTLCommandBuffer> cb = next(0);
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:place sourceOffset:0 toBuffer:x destinationOffset:0 size:x.length]; [bl endEncoding];
    id<MTLComputeCommandEncoder> E = [cb computeCommandEncoder];
    mul(v, E, TO_ADD, in, is, 0, &v->patches, 0, x, 0, xs, 0, T, 1);
    if (kind == INKLING) norm(v, E, 2, x, xs, v->pw, v->pb, x, xs, T);
    for (uint32_t i = 0; i < v->nl; i++) {
        const vi_layer *L = &v->L[i];
        norm(v, E, 0, x, xs, L->v[N1W], L->v[N1B], nx, xs, T);
        mul(v, E, TO_HALF, nx, xs, 0, &L->w[QKV], 0, h, 0, stride(3 * n), 0, T, 1);
        for (uint32_t j = K; j <= V && kind != QWEN; j++) mul(v, E, TO_HALF, nx, xs, 0, &L->w[j], 0, h, (NSUInteger)(j - K + 1) * n * 2, stride(3 * n), 0, T, 1);
        const vi_split a = { v->hd, v->nh, stride(3 * n), qs, qz, ss, vz, kind == GEMMA ? 1 : 1 / sqrtf((float)v->hd) };
        [E setComputePipelineState:v->heads];
        [E setBuffer:h offset:0 atIndex:0]; [E setBuffer:turn offset:0 atIndex:1]; [E setBuffer:q offset:0 atIndex:2]; [E setBuffer:k offset:0 atIndex:3]; [E setBuffer:val offset:0 atIndex:4];
        [E setBytes:&a length:sizeof(a) atIndex:5];
        [E setBuffer:kind == GEMMA ? L->v[QN] : turn offset:0 atIndex:6]; [E setBuffer:kind == GEMMA ? L->v[KN] : turn offset:0 atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(v->nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        for (uint32_t r = 0; r < T; r += R) {
            const uint32_t t = MIN(R, T - r);
            const vi_mm sa = { v->hd, qs, qs, ss, qz, qz, sz, T, t }, va = { T, ss, ss, xs, sz, vz, v->hd, v->hd, t };
            const vi_soft f = { T, ss, sz, T - rows };
            [E setComputePipelineState:v->mul[TO_HALF][0]];
            [E setBuffer:q offset:(NSUInteger)r * qs * 2 atIndex:0]; [E setBuffer:k offset:0 atIndex:1];
            for (NSUInteger j = 2; j < 5; j++) [E setBuffer:s offset:0 atIndex:j];
            [E setBytes:&sa length:sizeof(sa) atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake((T + 63) / 64, (t + 63) / 64, v->nh) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [E setComputePipelineState:v->soft];
            [E setBuffer:s offset:0 atIndex:0]; [E setBytes:&f length:sizeof(f) atIndex:1]; [E setThreadgroupMemoryLength:64 * 4 atIndex:0];
            [E dispatchThreadgroups:MTLSizeMake(t, v->nh, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [E setComputePipelineState:v->mul[TO_HALF][0]];
            [E setBuffer:s offset:0 atIndex:0]; [E setBuffer:val offset:0 atIndex:1];
            for (NSUInteger j = 2; j < 4; j++) [E setBuffer:nx offset:(NSUInteger)r * xs * 2 atIndex:j];
            [E setBuffer:s offset:0 atIndex:4]; [E setBytes:&va length:sizeof(va) atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake((v->hd + 63) / 64, (t + 63) / 64, v->nh) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        const int add = kind == GEMMA ? TO_FLOAT : TO_ADD;
        id<MTLBuffer> const to = kind == GEMMA ? z : x;
        mul(v, E, add, nx, xs, 0, &L->w[OUT], 0, to, 0, xs, 0, T, 1);
        if (kind == GEMMA) norm(v, E, 1, z, xs, L->v[N1P], nil, x, xs, T);
        norm(v, E, 0, x, xs, L->v[N2W], L->v[N2B], nx, xs, T);
        mul(v, E, kind == INKLING ? TO_GELU_ERF : TO_GELU, nx, xs, 0, &L->w[kind == GEMMA ? GATE : UP], 0, h, 0, hs, 0, T, 1);
        if (kind == GEMMA) mul(v, E, TO_TIMES, nx, xs, 0, &L->w[UP], 0, h, 0, hs, 0, T, 1);
        mul(v, E, add, h, hs, 0, &L->w[DOWN], 0, to, 0, xs, 0, T, 1);
        if (kind == GEMMA) norm(v, E, 1, z, xs, L->v[N2P], nil, x, xs, T);
        [E endEncoding]; [cb commit]; R2.c[i % 2] = cb;
        cb = next(i + 1); E = [cb computeCommandEncoder];
    }
    if (kind == GEMMA) {   // the rest is little, and done by the processor
        [E endEncoding];
        id<MTLBlitCommandEncoder> back = [cb blitCommandEncoder];
        [back copyFromBuffer:x sourceOffset:0 toBuffer:y destinationOffset:0 size:x.length]; [back endEncoding];
    } else {
        if (kind == QWEN) norm(v, E, 0, x, xs, v->pw, v->pb, flat, n, T);   // no gaps: four rows are one row of the next matrix
        else {
            const vi_norm a = { n, xs, n, 0 };
            [E setComputePipelineState:v->flat]; [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:flat offset:0 atIndex:1]; [E setBytes:&a length:sizeof(a) atIndex:2];
            [E dispatchThreads:MTLSizeMake(n / 4, real, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        mul(v, E, kind == QWEN ? TO_GELU : TO_GELU_ERF, flat, 4 * n, 0, &v->L[v->nl].w[0], 0, m, 0, ms, 0, tok, 1);
        [E endEncoding]; [cb commit]; R2.c[v->nl % 2] = cb;
        cb = next(v->nl + 1); E = [cb computeCommandEncoder];
        mul(v, E, TO_FLOAT, m, ms, 0, &v->L[v->nl + 1].w[0], 0, y, 0, ds, 0, tok, 1);
        [E endEncoding];
    }
    [cb commit]; [cb waitUntilCompleted];
    for (int i = 0; i < 2; i++) { id<MTLCommandBuffer> c = i ? cb : R2.c[(kind == GEMMA ? v->nl - 1 : v->nl) % 2]; if (c.error != nil) { bad = true; fprintf(stderr, "vision: %s\n", c.error.localizedDescription.UTF8String); } }
    for (uint32_t i = 0; i < v->nl + 2; i++) for (int j = 0; j < MATRICES; j++) v->L[i].w[j].w = nil;
    if (bad) return false;
    out->w = gw / v->merge; out->h = gh / v->merge; out->n = tok; out->dim = v->dim;
    out->rows = malloc((size_t)tok * v->dim * 4);
    if (kind == GEMMA) {
        const float *const X = y.contents;
        float *P = calloc((size_t)tok * n, 4);
        for (uint32_t t = 0; t < real; t++) { float *r = P + (size_t)(t / gw / 3 * (gw / 3) + t % gw / 3) * n; vDSP_vadd(r, 1, X + (size_t)t * xs, 1, r, 1, n); }
        const float mean = sqrtf((float)n) / 9;
        for (uint32_t t = 0; t < tok; t++) {
            float *r = P + (size_t)t * n, ms2;
            for (uint32_t i = 0; i < n; i++) r[i] = (r[i] * mean - v->bias[i]) * v->scale[i];
            vDSP_measqv(r, 1, &ms2, n);
            const float s1 = 1 / sqrtf(ms2 + v->eps);
            vDSP_vsmul(r, 1, &s1, r, 1, n);
        }
        vDSP_mmul(P, 1, v->last, 1, out->rows, 1, tok, v->dim, n);
        free(P);
    } else for (uint32_t t = 0; t < tok; t++) memcpy(out->rows + (size_t)t * v->dim, (const float *)y.contents + (size_t)t * ds, v->dim * 4);
    return true;
} }
static uint8_t *resize(uint8_t *px, uint32_t w, uint32_t h, uint32_t W, uint32_t H) {   // takes px
    if (px != NULL && W != w) { uint8_t *z = resize1(px, w, h, W, true); free(px); px = z; }
    if (px != NULL && H != h) { uint8_t *z = resize1(px, W, h, H, false); free(px); px = z; }
    return px;
}
uint8_t *sg_vision_pixels(const char *path, uint32_t side, uint32_t least, uint32_t most, uint32_t *W, uint32_t *H) { @autoreleasepool {
    uint32_t w, h;
    uint8_t *px = decode(path, &w, &h);
    if (px == NULL) return NULL;
    if (least == 0) fill(w, h, side, most, W, H); else fit(w, h, side, least, most, W, H);
    return resize(px, w, h, *W, *H);
} }
bool sg_vision_image(sg_vision *v, const char *path, uint32_t most, sg_picture *out) {
    const double t0 = now_s();
    uint32_t W, H, RW, RH;
    const uint32_t side = v->merge * v->patch;
    uint8_t *px;
    if (v->kind != INKLING) { px = sg_vision_pixels(path, side, v->kind == GEMMA ? 0 : 64, MIN(most, v->kind == GEMMA ? 1120 : SG_VISION_MOST), &W, &H); RW = W; RH = H; }
    else if ((px = decode(path, &RW, &RH)) != NULL) {   // as it is, with an edge to the right and below, unless it is too large
        W = (RW + side - 1) / side; H = (RH + side - 1) / side;
        if ((uint64_t)W * H > MIN(most, SG_VISION_MOST)) { fit(RW, RH, side, 1, MIN(most, SG_VISION_MOST), &W, &H); px = resize(px, RW, RH, W, H); RW = W; RH = H; }
        else {
            W *= side; H *= side;
            uint8_t *z = calloc((size_t)W * H, 3);
            for (uint32_t i = 0; i < RH; i++) memcpy(z + (size_t)i * W * 3, px + (size_t)i * RW * 3, (size_t)RW * 3);
            free(px); px = z;
        }
    }
    if (px == NULL) return false;
    const double t1 = now_s();
    const char *seen = getenv("VI_PIXELS");   // for the tests: the pixels the encoder gets, as a PPM file
    if (seen != NULL) { FILE *f = fopen(seen, "wb"); if (f != NULL) { fprintf(f, "P6\n%u %u\n255\n", W, H); fwrite(px, 3, (size_t)W * H, f); fclose(f); } }
    const uint8_t *const two[2] = { px, px };
    const bool ok = encode(v, two, W, H, RW, RH, out);
    free(px);
    out->prep_s = t1 - t0; out->encode_s = now_s() - t1;
    return ok;
}

// ---- video ----
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"   // the calls that wait for their answer
static struct {   // the video last read: its frames of interest, their size
    NSString *name; AVAssetImageGenerator *gen; CMTime start; double fps;
    uint32_t most, side, frames, n, w, h, at[SG_VISION_FRAMES]; bool gemma;
} F;
static uint8_t *frame(uint32_t i, uint32_t *w, uint32_t *h) {
    const CMTime t = CMTimeAdd(F.start, CMTimeMakeWithSeconds(((double)i + 0.5) / F.fps, 90000));   // the middle of the time it is shown
    return pixels([F.gen copyCGImageAtTime:t actualTime:NULL error:NULL], w, h);
}
static bool film(const char *path, uint32_t most, uint32_t side, bool gemma) {
    NSString *name = [NSString stringWithUTF8String:path];
    if (name == nil) return false;
    if (F.gen != nil && F.most == most && F.side == side && F.gemma == gemma && [F.name isEqualToString:name]) return true;
    F.gen = nil;
    AVURLAsset *a = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:name] options:@{ AVURLAssetPreferPreciseDurationAndTimingKey: @YES }];
    AVAssetTrack *t = [a tracksWithMediaType:AVMediaTypeVideo].firstObject;
    if (t == nil || !(t.nominalFrameRate > 0)) return false;
    const double sec = CMTimeGetSeconds(t.timeRange.duration);
    if (!(sec > 0) || sec > 86400) return false;
    F.fps = t.nominalFrameRate; F.start = t.timeRange.start;
    F.frames = (uint32_t)MAX(1.0, nearbyint(sec * F.fps));
    uint32_t n;
    if (gemma) {   // 32 frames, 70 tokens each, whatever the length
        n = MIN(MIN(32u, F.frames), MAX(1u, most / 70));
        for (uint32_t i = 0; i < n; i++) F.at[i] = (uint32_t)((double)i * F.frames / n);
    } else {       // as the models were trained: 2 frames a second
        n = MIN(MAX((uint32_t)(sec * 2), 4u), SG_VISION_FRAMES);
        n = MIN(MIN(n, F.frames), MAX(2u, most / 64 * 2));   // and at least 64 tokens for a pair
        for (uint32_t i = 0; i < n; i++) F.at[i] = n > 1 ? (uint32_t)nearbyint((double)i * (F.frames - 1) / (n - 1)) : 0;
    }
    F.n = n;
    AVAssetImageGenerator *g = [AVAssetImageGenerator assetImageGeneratorWithAsset:a];
    g.appliesPreferredTrackTransform = YES; g.requestedTimeToleranceBefore = g.requestedTimeToleranceAfter = kCMTimeZero;
    F.gen = g;
    uint32_t w, h;
    uint8_t *px = frame(0, &w, &h);
    if (px == NULL) { F.gen = nil; return false; }
    free(px);
    if (gemma) fill(w, h, side, 70, &F.w, &F.h);
    else fit(w, h, side, 1, MIN(most / ((n + 1) / 2), SG_VISION_MOST), &F.w, &F.h);
    F.name = name; F.most = most; F.side = side; F.gemma = gemma;
    return true;
}
#pragma clang diagnostic pop
uint32_t sg_film(const char *path, uint32_t most, uint32_t side, bool gemma, double *at, uint32_t room) { @autoreleasepool {
    if (!film(path, most, side, gemma)) return 0;
    const uint32_t n = gemma ? F.n : (F.n + 1) / 2;
    const uint32_t ret = n < room ? n : room;
    for (uint32_t k = 0; k < ret; k++) at[k] = gemma ? F.at[k] / F.fps : (F.at[2 * k] + F.at[MIN(2 * k + 1, F.n - 1)]) / F.fps / 2;
    return ret;
} }
uint8_t *sg_film_frame(const char *path, uint32_t most, uint32_t side, bool gemma, uint32_t i, uint32_t *W, uint32_t *H) { @autoreleasepool {
    uint32_t w, h;
    if (!film(path, most, side, gemma) || i >= F.n) return NULL;
    uint8_t *px = frame(F.at[i], &w, &h);
    *W = F.w; *H = F.h;
    return px == NULL ? NULL : resize(px, w, h, F.w, F.h);
} }
uint32_t sg_vision_video(sg_vision *v, const char *path, uint32_t most, double *at, uint32_t room) {
    return v->kind == INKLING ? 0 : sg_film(path, most, v->merge * v->patch, v->kind == GEMMA, at, room);
}
bool sg_vision_pair(sg_vision *v, const char *path, uint32_t most, uint32_t k, sg_picture *out) {
    const double t0 = now_s();
    const bool gemma = v->kind == GEMMA;
    const uint32_t side = v->merge * v->patch;
    uint32_t W, H;
    uint8_t *px[2] = { sg_film_frame(path, most, side, gemma, gemma ? k : 2 * k, &W, &H), NULL };
    if (px[0] == NULL) return false;
    if (!gemma) px[1] = sg_film_frame(path, most, side, gemma, 2 * k + 1, &W, &H);
    const double t1 = now_s();
    const uint8_t *const two[2] = { px[0], px[1] != NULL ? px[1] : px[0] };   // a last frame without a partner stands for both
    const bool ok = encode(v, two, W, H, W, H, out);
    free(px[0]); free(px[1]);
    out->prep_s = t1 - t0; out->encode_s = now_s() - t1;
    return ok;
}

int sg_vision_main(int argc, char **argv) {
    uint32_t most = 1024; const char *to = NULL, *file[2] = { NULL, NULL }; int nf = 0, again = 1;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) most = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) to = argv[++i];
        else if (strcmp(argv[i], "--again") == 0 && i + 1 < argc) again = atoi(argv[++i]);
        else if (nf < 2) file[nf++] = argv[i];
    }
    if (nf != 2 || most < 64 || most > 65536) { fprintf(stderr, "usage: metalaxc see MMPROJ PICTURE|VIDEO [--max-tokens N] [--out ROWS.f32] [--again N]\n"); return 2; }
    const double t0 = now_s();
    sg_vision *v = sg_vision_open(file[0]);
    printf("vision: %u layers of %u, loaded in %.2f s\n", v->nl, v->n, now_s() - t0);
    double at[SG_VISION_FRAMES / 2], s1 = 0, s2 = 0;
    uint32_t sum = 0;
    const uint32_t pairs = sg_vision_video(v, file[1], most, at, SG_VISION_FRAMES / 2);
    for (uint32_t k = 0; k < pairs; k++) {
        sg_picture p;
        if (!sg_vision_pair(v, file[1], most, k, &p)) { fprintf(stderr, "vision: cannot read %s\n", file[1]); return 1; }
        printf("vision: %.1f s: %u x %u tokens, frames %.0f ms, encoder %.0f ms\n", at[k], p.w, p.h, p.prep_s * 1e3, p.encode_s * 1e3);
        s1 += p.prep_s; s2 += p.encode_s; sum += p.n;
        free(p.rows);
    }
    if (pairs > 0) { printf("vision: %u frames, %u tokens, frames %.2f s, encoder %.2f s\n", F.n, sum, s1, s2); sg_vision_close(v); return 0; }
    if (most > SG_VISION_MOST) most = SG_VISION_MOST;
    for (int i = 0; i < again; i++) {
        sg_picture p;
        if (!sg_vision_image(v, file[1], most, &p)) { fprintf(stderr, "vision: cannot read %s\n", file[1]); return 1; }
        printf("vision: %u x %u = %u tokens, pixels %.0f ms, encoder %.0f ms\n", p.w, p.h, p.n, p.prep_s * 1e3, p.encode_s * 1e3);
        if (to != NULL && i == 0) { FILE *f = fopen(to, "wb"); if (f == NULL || fwrite(p.rows, 4, (size_t)p.n * p.dim, f) != (size_t)p.n * p.dim) die(to, "cannot write"); fclose(f); }
        free(p.rows);
    }
    sg_vision_close(v);
    return 0;
}
