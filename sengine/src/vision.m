// Pictures for the Qwen family: Qwen3.5, Qwen3.6, Qwen4, Ornith 1.5 and Bonsai 2 share one encoder,
// a vision transformer over 16 x 16 pixel patches whose last step joins 2 x 2 patches into a token.
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <AVFoundation/AVFoundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "dequant.h"
#include "gguf.h"
#include "vision.h"
#include "vision_source.h"

typedef struct { uint32_t n_in, xs, ws, ys, xz, wz, yz; } vi_mm;
typedef struct { uint32_t n, xs, ys; float eps; } vi_norm;
typedef struct { uint32_t hd, nh, xs, qs, qz, vs, vz; float scale; } vi_split;
typedef struct { uint32_t n, s, z; } vi_soft;
typedef struct { const sg_gguf_tensor_info *t; __strong id<MTLBuffer> w, b; NSUInteger at; uint32_t n_in, n_out, ws; } vi_w;
typedef struct { vi_w w[4]; id<MTLBuffer> n1w, n1b, n2w, n2b; } vi_layer;   // w: QKV, OUT, UP, DOWN
enum { QKV, OUT, UP, DOWN };

enum { TO_HALF, TO_GELU, TO_ADD, TO_FLOAT };
#define MAX_LAYERS 64
#define MAX_ROW 16384
// The matrices of the layers are read from the file while the encoder runs: two layers are in
// VRAM at a time, so between pictures the language model has the memory. The last two steps
// (mm.0 and mm.2) count as layers with one matrix.
struct sg_vision {
    sg_gguf *g;
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    id<MTLComputePipelineState> mul[4][2], norm, heads, soft;
    uint32_t n, nh, hd, nl, patch, side, dim; float eps, mean[3], std[3];
    vi_w patches; id<MTLBuffer> pw, pb; float *place; uint64_t slot;   // slot: bytes of the largest layer
    NSString *film; AVAssetImageGenerator *gen; CMTime film_at; double fps; uint32_t film_most, frames, n_at, fw, fh; uint32_t at[SG_VISION_FRAMES];   // the video last read: its frames of interest, their size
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
static id<MTLBuffer> vram(const sg_vision *v, uint64_t n) {
    id<MTLBuffer> b = [v->dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
    if (b == nil) die("memory", "the graphics card is full");
    return b;
}
static id<MTLBuffer> shared(const sg_vision *v, uint64_t n) {
    id<MTLBuffer> b = [v->dev newBufferWithLength:n options:MTLResourceStorageModeShared];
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
static vi_w weights(const sg_vision *v, const float *f, uint32_t n_in, uint32_t n_out, const char *bias) {
    vi_w w = { .n_in = n_in, .n_out = n_out, .ws = stride(n_in) };
    if (n_in % 4 != 0 || n_out % 4 != 0) die(bias, "size is not a multiple of 4");
    id<MTLBuffer> s = shared(v, (uint64_t)w.ws * 2 * n_out);
    for (uint32_t i = 0; i < n_out; i++) to_half(f + (uint64_t)i * n_in, (uint8_t *)s.contents + (uint64_t)i * w.ws * 2, n_in);
    w.w = moved(v, s); w.b = vec(v, bias, n_out);
    return w;
}
static vi_w later(const sg_vision *v, const char *base, uint32_t n_in, uint32_t n_out) {   // all but the matrix, which is checked
    char a[128], b[128];
    snprintf(a, sizeof(a), "%s.weight", base); snprintf(b, sizeof(b), "%s.bias", base);
    vi_w w = { .t = sg_gguf_find_tensor(v->g, a), .n_in = n_in, .n_out = n_out, .ws = stride(n_in) };
    if (w.t == NULL || sg_gguf_tensor_nelements(w.t) != (uint64_t)n_in * n_out || w.t->dims[0] != n_in || sg_gguf_tensor_data(v->g, w.t) == NULL) die(a, "missing or of an unexpected size");
    if (n_in % 32 != 0 && w.t->type != SG_GGML_TYPE_F16 && w.t->type != SG_GGML_TYPE_F32 && w.t->type != SG_GGML_TYPE_BF16) die(a, "unexpected row length");
    if (n_in % 4 != 0 || n_out % 4 != 0) die(a, "size is not a multiple of 4");
    float probe[256];
    if (!sg_dequant_row(w.t->type, sg_gguf_tensor_data(v->g, w.t), probe, 32)) die(a, "unsupported type");
    w.b = vec(v, b, n_out);
    return w;
}
static uint64_t layer_bytes(const vi_layer *L) {
    uint64_t n = 0;
    for (int i = 0; i < 4; i++) n += (uint64_t)L->w[i].ws * 2 * L->w[i].n_out;
    return n;
}
// the matrices of layer L into dst, one after the other
static void fetch(const sg_vision *v, vi_layer *L, id<MTLBuffer> st, id<MTLBuffer> dst, id<MTLCommandBuffer> cb) {
    uint64_t at = 0;
    for (int i = 0; i < 4; i++) {
        vi_w *w = &L->w[i];
        if (w->t == NULL) continue;
        const uint8_t *src = sg_gguf_tensor_data(v->g, w->t);
        uint8_t *d = (uint8_t *)st.contents + at;
        const uint64_t rb = sg_gguf_tensor_nbytes(w->t) / w->n_out;
        const uint32_t n_in = w->n_in, ws = w->ws, n_out = w->n_out, type = w->t->type;
        dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
            float f[MAX_ROW];
            for (uint64_t y = n_out * k / 16; y < n_out * (k + 1) / 16; y++) {
                if (type == SG_GGML_TYPE_F16) memcpy(d + y * ws * 2, src + y * rb, (size_t)n_in * 2);
                else if (sg_dequant_row(type, src + y * rb, f, n_in)) to_half(f, d + y * ws * 2, n_in);
            }
        });
        w->w = dst; w->at = at;
        at += (uint64_t)ws * 2 * n_out;
    }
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
    if (t == NULL || t->type != SG_GGUF_TYPE_STRING || t->v.str.len != 14 || memcmp(t->v.str.data, "qwen3vl_merger", 14) != 0) die(path, "only projectors of the type qwen3vl_merger are supported");
    v->n = (uint32_t)num(v, "clip.vision.embedding_length", NAN); v->nh = (uint32_t)num(v, "clip.vision.attention.head_count", NAN);
    v->nl = (uint32_t)num(v, "clip.vision.block_count", NAN); v->patch = (uint32_t)num(v, "clip.vision.patch_size", NAN);
    v->dim = (uint32_t)num(v, "clip.vision.projection_dim", NAN); v->eps = (float)num(v, "clip.vision.attention.layer_norm_epsilon", 1e-6);
    const uint32_t ff = (uint32_t)num(v, "clip.vision.feed_forward_length", NAN);
    if (v->nl == 0 || v->nl > MAX_LAYERS || v->nh == 0 || v->n % v->nh != 0 || v->n > MAX_ROW / 4 || ff > MAX_ROW || v->patch == 0 || v->patch > 64 || num(v, "clip.vision.spatial_merge_size", 2) != 2) die(path, "unexpected encoder size");
    v->hd = v->n / v->nh;
    if (v->hd % 4 != 0) die(path, "unexpected head size");
    for (int k = 0; k < 2; k++) {
        const sg_gguf_value *a = sg_gguf_find(v->g, k ? "clip.vision.image_std" : "clip.vision.image_mean");
        for (uint32_t i = 0; i < 3; i++) (k ? v->std : v->mean)[i] = a != NULL && a->type == SG_GGUF_TYPE_ARRAY && a->v.arr.n == 3 ? a->v.arr.items[i].v.f32 : 0.5f;
    }
    const sg_gguf_value *ds = sg_gguf_find(v->g, "clip.vision.is_deepstack_layers");
    if (ds != NULL && ds->type == SG_GGUF_TYPE_ARRAY) for (uint64_t i = 0; i < ds->v.arr.n; i++) if (ds->v.arr.items[i].v.b) die(path, "deepstack layers are not supported");

    v->dev = MTLCreateSystemDefaultDevice(); v->q = [v->dev newCommandQueue];
    const bool low = getenv("VI_INTEL") != NULL && atoi(getenv("VI_INTEL")) != 0;   // VI_INTEL=1: on the processor's own graphics
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (d.isLowPower == low) { v->dev = d; v->q = [d newCommandQueue]; break; }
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
    for (uint32_t m = 0; m < 4; m++) for (int b = 0; b < 2; b++) {
        MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
        const bool on = b != 0;
        [c setConstantValue:&m type:MTLDataTypeUInt atIndex:0]; [c setConstantValue:&on type:MTLDataTypeBool atIndex:1];
        v->mul[m][b] = pipe(@"vi_mul", c);
    }
    v->norm = pipe(@"vi_layernorm", nil); v->heads = pipe(@"vi_heads", nil); v->soft = pipe(@"vi_softmax", nil);

    // the two patch filters, one for each of a pair of frames, as one matrix
    const uint32_t pp = v->patch * v->patch * 3;
    float *a = floats(v, "v.patch_embd.weight", (uint64_t)pp * v->n), *b = floats(v, "v.patch_embd.weight.1", (uint64_t)pp * v->n), *f = malloc((uint64_t)pp * 2 * v->n * 4);
    for (uint32_t i = 0; i < v->n; i++) { memcpy(f + (uint64_t)i * 2 * pp, a + (uint64_t)i * pp, pp * 4); memcpy(f + (uint64_t)(2 * i + 1) * pp, b + (uint64_t)i * pp, pp * 4); }
    v->patches = weights(v, f, 2 * pp, v->n, "v.patch_embd.bias");
    free(a); free(b); free(f);
    const sg_gguf_tensor_info *pt = sg_gguf_find_tensor(v->g, "v.position_embd.weight");
    if (pt == NULL) die("v.position_embd.weight", "tensor missing");
    v->side = (uint32_t)lround(sqrt((double)(sg_gguf_tensor_nelements(pt) / v->n)));
    v->place = floats(v, "v.position_embd.weight", (uint64_t)v->side * v->side * v->n);
    for (uint32_t i = 0; i < v->nl; i++) @autoreleasepool {
        vi_layer *L = &v->L[i];
        char s[128];
#define N(x) (snprintf(s, sizeof(s), "v.blk.%u." x, i), s)
        L->w[QKV] = later(v, N("attn_qkv"), v->n, 3 * v->n); L->w[OUT] = later(v, N("attn_out"), v->n, v->n);
        L->w[UP] = later(v, N("ffn_up"), v->n, ff); L->w[DOWN] = later(v, N("ffn_down"), ff, v->n);
        L->n1w = vec(v, N("ln1.weight"), v->n); L->n1b = vec(v, N("ln1.bias"), v->n);
        L->n2w = vec(v, N("ln2.weight"), v->n); L->n2b = vec(v, N("ln2.bias"), v->n);
#undef N
    }
    v->pw = vec(v, "v.post_ln.weight", v->n); v->pb = vec(v, "v.post_ln.bias", v->n);
    v->L[v->nl].w[0] = later(v, "mm.0", 4 * v->n, 4 * v->n); v->L[v->nl + 1].w[0] = later(v, "mm.2", 4 * v->n, v->dim);
    for (uint32_t i = 0; i < v->nl + 2; i++) v->slot = MAX(v->slot, layer_bytes(&v->L[i]));
    return v;
} }
#define SCORES (128ull << 20)
uint64_t sg_vision_bytes(const sg_vision *v) { return 2 * v->slot + SCORES + (128ull << 20); }
void sg_vision_close(sg_vision *v) {
    if (v == NULL) return;
    for (uint32_t i = 0; i < v->nl + 2; i++) { vi_layer *L = &v->L[i]; for (int k = 0; k < 4; k++) L->w[k].w = L->w[k].b = nil; L->n1w = L->n1b = L->n2w = L->n2b = nil; }
    v->patches.w = v->patches.b = v->pw = v->pb = nil;
    for (int m = 0; m < 4; m++) v->mul[m][0] = v->mul[m][1] = nil;
    v->norm = v->heads = v->soft = nil; v->gen = nil; v->film = nil; v->q = nil; v->dev = nil;
    sg_gguf_close(v->g); free(v->place); free(v);
}

// ---- pixels ----
static uint8_t *pixels(CGImageRef im, uint32_t *w, uint32_t *h) {   // RGB, 3 bytes per pixel; takes the image
    if (im == NULL) return NULL;
    const size_t W = CGImageGetWidth(im), H = CGImageGetHeight(im);
    if (W == 0 || H == 0 || W > 32768 || H > 32768 || W * H > 200000000) { CGImageRelease(im); return NULL; }
    CGColorSpaceRef own = CGImageGetColorSpace(im);   // the file's own numbers, as in the models' training
    CGColorSpaceRef cs = own != NULL && CGColorSpaceGetModel(own) == kCGColorSpaceModelRGB && CGColorSpaceSupportsOutput(own) ? CGColorSpaceRetain(own) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    uint8_t *px = malloc(W * H * 4);
    CGContextRef c = px == NULL ? NULL : CGBitmapContextCreate(px, W, H, 8, W * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(cs);
    if (c == NULL) { CGImageRelease(im); free(px); return NULL; }
    CGContextSetRGBFillColor(c, 1, 1, 1, 1); CGContextFillRect(c, CGRectMake(0, 0, W, H));
    CGContextDrawImage(c, CGRectMake(0, 0, W, H), im);
    CGContextRelease(c); CGImageRelease(im);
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
    const uint32_t from = across ? w : h, W = across ? to : w, H = across ? h : to;
    const double sc = (double)from / to, fs = sc < 1 ? 1 : sc, sup = 2 * fs;
    uint8_t *d = malloc((size_t)W * H * 3);
    const uint32_t cap = (uint32_t)ceil(sup) * 2 + 2;
    float *k = calloc((size_t)to * cap, 4); uint32_t *lo = malloc(to * 4), *cnt = malloc(to * 4);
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

// ---- the encoder ----
static void mul(const sg_vision *v, id<MTLComputeCommandEncoder> E, int mode, id<MTLBuffer> x, uint32_t xs, uint32_t xz, const vi_w *w, uint32_t wz, id<MTLBuffer> y, NSUInteger yo, uint32_t ys, uint32_t yz, uint32_t T, uint32_t heads) {
    const vi_mm a = { w->n_in, xs, w->ws, ys, xz, wz, yz };
    [E setComputePipelineState:v->mul[mode][w->b != nil]];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w->w offset:w->at atIndex:1];
    [E setBuffer:y offset:yo atIndex:2]; [E setBuffer:y offset:yo atIndex:3];
    [E setBuffer:w->b != nil ? w->b : w->w offset:0 atIndex:4]; [E setBytes:&a length:sizeof(a) atIndex:5];
    [E dispatchThreads:MTLSizeMake((w->n_out + 3) / 4, (T + 3) / 4, heads) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
}
static void norm(const sg_vision *v, id<MTLComputeCommandEncoder> E, id<MTLBuffer> x, uint32_t xs, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y, uint32_t ys, uint32_t T) {
    const vi_norm a = { v->n, xs, ys, v->eps };
    [E setComputePipelineState:v->norm];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w offset:0 atIndex:1]; [E setBuffer:b offset:0 atIndex:2]; [E setBuffer:y offset:0 atIndex:3];
    [E setBytes:&a length:sizeof(a) atIndex:4]; [E setThreadgroupMemoryLength:64 * 8 atIndex:0];
    [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
// px: the two frames of a step (the same one twice for a still), each W x H x 3
static bool encode(sg_vision *v, const uint8_t *const px[2], uint32_t W, uint32_t H, sg_picture *out) { @autoreleasepool {
    const uint32_t p = v->patch, gw = W / p, gh = H / p, T = gw * gh, n = v->n, pp = p * p * 3, xs = stride(n), hq = v->hd / 4;
    id<MTLBuffer> in = shared(v, (uint64_t)T * stride(2 * pp) * 2), place = shared(v, (uint64_t)T * xs * 4), turn = shared(v, (uint64_t)T * v->hd * 4);
    const uint32_t is = stride(2 * pp);
    float (*const lut)[256] = malloc(sizeof(float[3][256]));
    for (int c = 0; c < 3; c++) for (int i = 0; i < 256; i++) lut[c][i] = ((float)i / 255.0f - v->mean[c]) / v->std[c];
    uint8_t *const ib = in.contents; float *const pb = place.contents, *const tb = turn.contents;
    dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        const uint32_t b = (uint32_t)t / 4, bx = b % (gw / 2), by = b / (gw / 2), x = bx * 2 + ((uint32_t)t & 1), y = by * 2 + (((uint32_t)t >> 1) & 1);   // 2 x 2 patches lie together
        float f[2 * 64 * 64 * 3];
        for (int k = 0; k < 2; k++) for (uint32_t c = 0; c < 3; c++) for (uint32_t j = 0; j < p; j++) for (uint32_t i = 0; i < p; i++)
            f[(uint32_t)k * pp + (c * p + j) * p + i] = lut[c][px[k][(((size_t)y * p + j) * W + x * p + i) * 3 + c]];
        to_half(f, ib + t * is * 2, 2 * pp);
        // learned places on a side x side grid, stretched over the picture from corner to corner
        const double fx = gw > 1 ? (double)x * (v->side - 1) / (gw - 1) : 0, fy = gh > 1 ? (double)y * (v->side - 1) / (gh - 1) : 0;
        const uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy, x1 = MIN(x0 + 1, v->side - 1), y1 = MIN(y0 + 1, v->side - 1);
        const float u = (float)(fx - x0), w = (float)(fy - y0);
        const float *A = v->place + (size_t)(y0 * v->side + x0) * n, *B = v->place + (size_t)(y0 * v->side + x1) * n, *C = v->place + (size_t)(y1 * v->side + x0) * n, *D = v->place + (size_t)(y1 * v->side + x1) * n;
        for (uint32_t i = 0; i < n; i++) pb[t * xs + i] = (1 - w) * ((1 - u) * A[i] + u * B[i]) + w * ((1 - u) * C[i] + u * D[i]);
        for (uint32_t i = 0; i < 2 * hq; i++) {   // first half of the pairs turns with the row, the other with the column
            const double a = (i < hq ? y : x) * pow(10000.0, -(double)(i % hq) / hq);
            tb[(t * 2 * hq + i) * 2] = (float)cos(a); tb[(t * 2 * hq + i) * 2 + 1] = (float)sin(a);
        }
    });
    free(lut);

    const uint32_t ff = v->L[0].w[UP].n_out, qs = v->hd + 4, qz = qs * T, ss = stride(T), vz = ss * v->hd, tok = T / 4;
    const uint32_t R = MIN(T, MAX(32u, (uint32_t)(SCORES / ((uint64_t)ss * 2 * v->nh)) & ~31u)), sz = ss * R;   // patches that look at once
    id<MTLBuffer> x = vram(v, (uint64_t)T * xs * 4), h = vram(v, (uint64_t)T * MAX(stride(3 * n), stride(ff)) * 2), nx = vram(v, (uint64_t)T * xs * 2);
    id<MTLBuffer> q = vram(v, (uint64_t)qz * v->nh * 2), k = vram(v, (uint64_t)qz * v->nh * 2), val = vram(v, (uint64_t)vz * v->nh * 2), s = vram(v, (uint64_t)sz * v->nh * 2);
    const uint32_t up4 = (tok + 3) & ~3u, ms = stride(4 * n), ds = (v->dim + 3) & ~3u;
    id<MTLBuffer> m = vram(v, (uint64_t)up4 * MAX(ms, 4 * n) * 2), flat = vram(v, (uint64_t)up4 * 4 * n * 2), y = shared(v, (uint64_t)up4 * ds * 4);
    id<MTLBuffer> const st0 = shared(v, v->slot), st1 = shared(v, v->slot), dst0 = vram(v, v->slot), dst1 = vram(v, v->slot);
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
    for (uint32_t i = 0; i < v->nl; i++) {
        const vi_layer *L = &v->L[i];
        norm(v, E, x, xs, L->n1w, L->n1b, nx, xs, T);
        mul(v, E, TO_HALF, nx, xs, 0, &L->w[QKV], 0, h, 0, stride(3 * n), 0, T, 1);
        const vi_split a = { v->hd, v->nh, stride(3 * n), qs, qz, ss, vz, 1 / sqrtf((float)v->hd) };
        [E setComputePipelineState:v->heads];
        [E setBuffer:h offset:0 atIndex:0]; [E setBuffer:turn offset:0 atIndex:1]; [E setBuffer:q offset:0 atIndex:2]; [E setBuffer:k offset:0 atIndex:3]; [E setBuffer:val offset:0 atIndex:4];
        [E setBytes:&a length:sizeof(a) atIndex:5];
        [E dispatchThreads:MTLSizeMake(v->nh, T, 1) threadsPerThreadgroup:MTLSizeMake(v->nh, MAX(1u, 64 / v->nh), 1)];
        for (uint32_t r = 0; r < T; r += R) {
            const uint32_t t = MIN(R, T - r);
            const vi_mm sa = { v->hd, qs, qs, ss, qz, qz, sz }, va = { T, ss, ss, xs, sz, vz, v->hd };
            const vi_soft f = { T, ss, sz };
            [E setComputePipelineState:v->mul[TO_HALF][0]];
            [E setBuffer:q offset:(NSUInteger)r * qs * 2 atIndex:0]; [E setBuffer:k offset:0 atIndex:1];
            for (NSUInteger z = 2; z < 5; z++) [E setBuffer:s offset:0 atIndex:z];
            [E setBytes:&sa length:sizeof(sa) atIndex:5];
            [E dispatchThreads:MTLSizeMake(T / 4, t / 4, v->nh) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [E setComputePipelineState:v->soft];
            [E setBuffer:s offset:0 atIndex:0]; [E setBytes:&f length:sizeof(f) atIndex:1]; [E setThreadgroupMemoryLength:64 * 4 atIndex:0];
            [E dispatchThreadgroups:MTLSizeMake(t, v->nh, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [E setComputePipelineState:v->mul[TO_HALF][0]];
            [E setBuffer:s offset:0 atIndex:0]; [E setBuffer:val offset:0 atIndex:1];
            for (NSUInteger z = 2; z < 4; z++) [E setBuffer:nx offset:(NSUInteger)r * xs * 2 atIndex:z];
            [E setBuffer:s offset:0 atIndex:4]; [E setBytes:&va length:sizeof(va) atIndex:5];
            [E dispatchThreads:MTLSizeMake(v->hd / 4, t / 4, v->nh) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        mul(v, E, TO_ADD, nx, xs, 0, &L->w[OUT], 0, x, 0, xs, 0, T, 1);
        norm(v, E, x, xs, L->n2w, L->n2b, nx, xs, T);
        mul(v, E, TO_GELU, nx, xs, 0, &L->w[UP], 0, h, 0, stride(ff), 0, T, 1);
        mul(v, E, TO_ADD, h, stride(ff), 0, &L->w[DOWN], 0, x, 0, xs, 0, T, 1);
        [E endEncoding]; [cb commit]; R2.c[i % 2] = cb;
        cb = next(i + 1); E = [cb computeCommandEncoder];
    }
    norm(v, E, x, xs, v->pw, v->pb, flat, n, T);   // no gaps: four rows are one row of the next matrix
    mul(v, E, TO_GELU, flat, 4 * n, 0, &v->L[v->nl].w[0], 0, m, 0, ms, 0, tok, 1);
    [E endEncoding]; [cb commit]; R2.c[v->nl % 2] = cb;
    cb = next(v->nl + 1); E = [cb computeCommandEncoder];
    mul(v, E, TO_FLOAT, m, ms, 0, &v->L[v->nl + 1].w[0], 0, y, 0, ds, 0, tok, 1);
    [E endEncoding]; [cb commit]; [cb waitUntilCompleted];
    for (int i = 0; i < 2; i++) { id<MTLCommandBuffer> c = i ? cb : R2.c[v->nl % 2]; if (c.error != nil) { bad = true; fprintf(stderr, "vision: %s\n", c.error.localizedDescription.UTF8String); } }
    for (uint32_t i = 0; i < v->nl + 2; i++) for (int j = 0; j < 4; j++) v->L[i].w[j].w = nil;
    if (bad) return false;
    out->w = gw / 2; out->h = gh / 2; out->n = tok; out->dim = v->dim;
    out->rows = malloc((size_t)tok * v->dim * 4);
    for (uint32_t t = 0; t < tok; t++) memcpy(out->rows + (size_t)t * v->dim, (const float *)y.contents + (size_t)t * ds, v->dim * 4);
    return true;
} }
static uint8_t *resize(uint8_t *px, uint32_t w, uint32_t h, uint32_t W, uint32_t H) {   // takes px
    if (W != w) { uint8_t *z = resize1(px, w, h, W, true); free(px); px = z; }
    if (H != h) { uint8_t *z = resize1(px, W, h, H, false); free(px); px = z; }
    return px;
}
uint8_t *sg_vision_pixels(const char *path, uint32_t side, uint32_t least, uint32_t most, uint32_t *W, uint32_t *H) { @autoreleasepool {
    uint32_t w, h;
    uint8_t *px = decode(path, &w, &h);
    if (px == NULL) return NULL;
    fit(w, h, side, least, most, W, H);
    return resize(px, w, h, *W, *H);
} }
bool sg_vision_image(sg_vision *v, const char *path, uint32_t most, sg_picture *out) {
    const double t0 = now_s();
    uint32_t W, H;
    uint8_t *px = sg_vision_pixels(path, 2 * v->patch, 64, MIN(most, SG_VISION_MOST), &W, &H);
    if (px == NULL) return false;
    const double t1 = now_s();
    const char *seen = getenv("VI_PIXELS");   // for the tests: the pixels the encoder gets, as a PPM file
    if (seen != NULL) { FILE *f = fopen(seen, "wb"); if (f != NULL) { fprintf(f, "P6\n%u %u\n255\n", W, H); fwrite(px, 3, (size_t)W * H, f); fclose(f); } }
    const uint8_t *const two[2] = { px, px };
    const bool ok = encode(v, two, W, H, out);
    free(px);
    out->prep_s = t1 - t0; out->encode_s = now_s() - t1;
    return ok;
}

// ---- video ----
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"   // the calls that wait for their answer
static uint8_t *frame(const sg_vision *v, uint32_t i, uint32_t *w, uint32_t *h) {
    const CMTime t = CMTimeAdd(v->film_at, CMTimeMakeWithSeconds(((double)i + 0.5) / v->fps, 90000));   // the middle of the time it is shown
    return pixels([v->gen copyCGImageAtTime:t actualTime:NULL error:NULL], w, h);
}
static bool film(sg_vision *v, const char *path, uint32_t most) {
    NSString *name = [NSString stringWithUTF8String:path];
    if (name == nil) return false;
    if (v->gen != nil && v->film_most == most && [v->film isEqualToString:name]) return true;
    v->gen = nil;
    AVURLAsset *a = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:name] options:@{ AVURLAssetPreferPreciseDurationAndTimingKey: @YES }];
    AVAssetTrack *t = [a tracksWithMediaType:AVMediaTypeVideo].firstObject;
    if (t == nil || !(t.nominalFrameRate > 0)) return false;
    const double sec = CMTimeGetSeconds(t.timeRange.duration);
    if (!(sec > 0) || sec > 86400) return false;
    v->fps = t.nominalFrameRate; v->film_at = t.timeRange.start;
    v->frames = (uint32_t)MAX(1.0, nearbyint(sec * v->fps));
    uint32_t n = MIN(MAX((uint32_t)(sec * 2), 4u), SG_VISION_FRAMES);   // as the models were trained: 2 frames a second
    n = MIN(MIN(n, v->frames), MAX(2u, most / 64 * 2));                 // and at least 64 tokens for a pair
    v->n_at = n;
    for (uint32_t i = 0; i < n; i++) v->at[i] = n > 1 ? (uint32_t)nearbyint((double)i * (v->frames - 1) / (n - 1)) : 0;
    AVAssetImageGenerator *g = [AVAssetImageGenerator assetImageGeneratorWithAsset:a];
    g.appliesPreferredTrackTransform = YES; g.requestedTimeToleranceBefore = g.requestedTimeToleranceAfter = kCMTimeZero;
    v->gen = g;
    uint32_t w, h;
    uint8_t *px = frame(v, 0, &w, &h);
    if (px == NULL) { v->gen = nil; return false; }
    free(px);
    fit(w, h, 2 * v->patch, 1, MIN(most / ((n + 1) / 2), SG_VISION_MOST), &v->fw, &v->fh);
    v->film = name; v->film_most = most;
    return true;
}
#pragma clang diagnostic pop
uint32_t sg_vision_video(sg_vision *v, const char *path, uint32_t most, double *at, uint32_t room) { @autoreleasepool {
    if (!film(v, path, most)) return 0;
    const uint32_t n = (v->n_at + 1) / 2;
    for (uint32_t k = 0; k < n && k < room; k++) at[k] = (v->at[2 * k] + v->at[MIN(2 * k + 1, v->n_at - 1)]) / v->fps / 2;
    return n;
} }
bool sg_vision_pair(sg_vision *v, const char *path, uint32_t most, uint32_t k, sg_picture *out) { @autoreleasepool {
    const double t0 = now_s();
    if (!film(v, path, most) || k >= (v->n_at + 1) / 2) return false;
    uint8_t *px[2] = { NULL, NULL };
    for (uint32_t i = 0; i < 2; i++) {   // a last frame without a partner stands for both
        uint32_t w, h;
        if (2 * k + i < v->n_at && (px[i] = frame(v, v->at[2 * k + i], &w, &h)) != NULL) px[i] = resize(px[i], w, h, v->fw, v->fh);
    }
    if (px[0] == NULL) { free(px[1]); return false; }
    const double t1 = now_s();
    const uint8_t *const two[2] = { px[0], px[1] != NULL ? px[1] : px[0] };
    const bool ok = encode(v, two, v->fw, v->fh, out);
    free(px[0]); free(px[1]);
    out->prep_s = t1 - t0; out->encode_s = now_s() - t1;
    return ok;
} }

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
    if (pairs > 0) { printf("vision: %u frames, %u tokens, frames %.2f s, encoder %.2f s\n", v->n_at, sum, s1, s2); sg_vision_close(v); return 0; }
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
