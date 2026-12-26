// Pictures for the Qwen family: Qwen3.5, Qwen3.6, Qwen4, Ornith 1.5 and Bonsai 2 share one encoder,
// a vision transformer over 16 x 16 pixel patches whose last step joins 2 x 2 patches into a token.
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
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
typedef struct { id<MTLBuffer> w, b; uint32_t n_in, n_out, ws; } vi_w;
typedef struct { vi_w qkv, o, up, down; id<MTLBuffer> n1w, n1b, n2w, n2b; } vi_layer;

enum { TO_HALF, TO_GELU, TO_ADD, TO_FLOAT };
#define MAX_LAYERS 64
struct sg_vision {
    sg_gguf *g;
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    id<MTLComputePipelineState> mul[4][2], norm, heads, soft;
    uint64_t bytes; uint32_t n, nh, hd, nl, patch, side, dim; float eps, mean[3], std[3];
    vi_w patches, m0, m2; id<MTLBuffer> pw, pb; float *place;
    vi_layer L[MAX_LAYERS];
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
static id<MTLBuffer> moved(sg_vision *v, id<MTLBuffer> s) {
    v->bytes += s.length;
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
static id<MTLBuffer> vec(sg_vision *v, const char *name, uint32_t n) {
    float *f = floats(v, name, n);
    id<MTLBuffer> s = shared(v, ((uint64_t)n * 4 + 15) & ~15ull);
    memcpy(s.contents, f, (size_t)n * 4);
    free(f);
    return moved(v, s);
}
static vi_w weights(sg_vision *v, const float *f, uint32_t n_in, uint32_t n_out, const char *bias) {
    vi_w w = { .n_in = n_in, .n_out = n_out, .ws = stride(n_in) };
    if (n_in % 4 != 0 || n_out % 4 != 0) die(bias, "size is not a multiple of 4");
    id<MTLBuffer> s = shared(v, (uint64_t)w.ws * 2 * n_out);
    for (uint32_t i = 0; i < n_out; i++) to_half(f + (uint64_t)i * n_in, (uint8_t *)s.contents + (uint64_t)i * w.ws * 2, n_in);
    w.w = moved(v, s); w.b = vec(v, bias, n_out);
    return w;
}
static vi_w matrix(sg_vision *v, const char *base, uint32_t n_in, uint32_t n_out) {
    char a[128], b[128];
    snprintf(a, sizeof(a), "%s.weight", base); snprintf(b, sizeof(b), "%s.bias", base);
    float *f = floats(v, a, (uint64_t)n_in * n_out);
    const vi_w w = weights(v, f, n_in, n_out, b);
    free(f);
    return w;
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
    if (v->nl == 0 || v->nl > MAX_LAYERS || v->nh == 0 || v->n % v->nh != 0 || v->n > 8192 || v->patch == 0 || v->patch > 64 || num(v, "clip.vision.spatial_merge_size", 2) != 2) die(path, "unexpected encoder size");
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
        L->qkv = matrix(v, N("attn_qkv"), v->n, 3 * v->n); L->o = matrix(v, N("attn_out"), v->n, v->n);
        L->up = matrix(v, N("ffn_up"), v->n, ff); L->down = matrix(v, N("ffn_down"), ff, v->n);
        L->n1w = vec(v, N("ln1.weight"), v->n); L->n1b = vec(v, N("ln1.bias"), v->n);
        L->n2w = vec(v, N("ln2.weight"), v->n); L->n2b = vec(v, N("ln2.bias"), v->n);
#undef N
    }
    v->pw = vec(v, "v.post_ln.weight", v->n); v->pb = vec(v, "v.post_ln.bias", v->n);
    v->m0 = matrix(v, "mm.0", 4 * v->n, 4 * v->n); v->m2 = matrix(v, "mm.2", 4 * v->n, v->dim);
    return v;
} }
#define SCORES (128ull << 20)
uint64_t sg_vision_bytes(const sg_vision *v) { return v->bytes + SCORES + (256ull << 20); }
void sg_vision_close(sg_vision *v) {
    if (v == NULL) return;
    for (uint32_t i = 0; i < v->nl; i++) { vi_layer *L = &v->L[i]; L->qkv.w = L->qkv.b = L->o.w = L->o.b = L->up.w = L->up.b = L->down.w = L->down.b = L->n1w = L->n1b = L->n2w = L->n2b = nil; }
    v->patches.w = v->patches.b = v->m0.w = v->m0.b = v->m2.w = v->m2.b = v->pw = v->pb = nil;
    for (int m = 0; m < 4; m++) v->mul[m][0] = v->mul[m][1] = nil;
    v->norm = v->heads = v->soft = nil; v->q = nil; v->dev = nil;
    sg_gguf_close(v->g); free(v->place); free(v);
}

// ---- pixels ----
static uint8_t *decode(const char *path, uint32_t *w, uint32_t *h) {   // RGB, 3 bytes per pixel, turned upright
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
// the size the picture is read at: both sides whole tokens, 64 to max_tokens tokens in all
static void fit(uint32_t w, uint32_t h, uint32_t f, uint32_t most, uint32_t *W, uint32_t *H) {
    const double lo = 64.0 * f * f, hi = (double)most * f * f;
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
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w->w offset:0 atIndex:1];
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

    const uint32_t ff = v->L[0].up.n_out, qs = v->hd + 4, qz = qs * T, ss = stride(T), vz = ss * v->hd, tok = T / 4;
    const uint32_t R = MIN(T, MAX(32u, (uint32_t)(SCORES / ((uint64_t)ss * 2 * v->nh)) & ~31u)), sz = ss * R;   // patches that look at once
    id<MTLBuffer> x = vram(v, (uint64_t)T * xs * 4), h = vram(v, (uint64_t)T * MAX(stride(3 * n), stride(ff)) * 2), nx = vram(v, (uint64_t)T * xs * 2);
    id<MTLBuffer> q = vram(v, (uint64_t)qz * v->nh * 2), k = vram(v, (uint64_t)qz * v->nh * 2), val = vram(v, (uint64_t)vz * v->nh * 2), s = vram(v, (uint64_t)sz * v->nh * 2);
    const uint32_t up4 = (tok + 3) & ~3u, ms = stride(4 * n), ds = (v->dim + 3) & ~3u;
    id<MTLBuffer> m = vram(v, (uint64_t)up4 * MAX(ms, 4 * n) * 2), flat = vram(v, (uint64_t)up4 * 4 * n * 2), y = shared(v, (uint64_t)up4 * ds * 4);
    id<MTLCommandBuffer> cb = [v->q commandBuffer], last = nil;
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:place sourceOffset:0 toBuffer:x destinationOffset:0 size:x.length]; [bl endEncoding];
    id<MTLComputeCommandEncoder> E = [cb computeCommandEncoder];
    mul(v, E, TO_ADD, in, is, 0, &v->patches, 0, x, 0, xs, 0, T, 1);
    for (uint32_t i = 0; i < v->nl; i++) {
        const vi_layer *L = &v->L[i];
        norm(v, E, x, xs, L->n1w, L->n1b, nx, xs, T);
        mul(v, E, TO_HALF, nx, xs, 0, &L->qkv, 0, h, 0, stride(3 * n), 0, T, 1);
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
        mul(v, E, TO_ADD, nx, xs, 0, &L->o, 0, x, 0, xs, 0, T, 1);
        norm(v, E, x, xs, L->n2w, L->n2b, nx, xs, T);
        mul(v, E, TO_GELU, nx, xs, 0, &L->up, 0, h, 0, stride(ff), 0, T, 1);
        mul(v, E, TO_ADD, h, stride(ff), 0, &L->down, 0, x, 0, xs, 0, T, 1);
        if (i + 1 < v->nl) { [E endEncoding]; [cb commit]; last = cb; cb = [v->q commandBuffer]; E = [cb computeCommandEncoder]; }
    }
    norm(v, E, x, xs, v->pw, v->pb, flat, n, T);   // no gaps: four rows are one row of the next matrix
    mul(v, E, TO_GELU, flat, 4 * n, 0, &v->m0, 0, m, 0, ms, 0, tok, 1);
    mul(v, E, TO_FLOAT, m, ms, 0, &v->m2, 0, y, 0, ds, 0, tok, 1);
    [E endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error != nil || last.error != nil) { fprintf(stderr, "vision: %s\n", (cb.error != nil ? cb.error : last.error).localizedDescription.UTF8String); return false; }
    out->w = gw / 2; out->h = gh / 2; out->n = tok; out->dim = v->dim;
    out->rows = malloc((size_t)tok * v->dim * 4);
    for (uint32_t t = 0; t < tok; t++) memcpy(out->rows + (size_t)t * v->dim, (const float *)y.contents + (size_t)t * ds, v->dim * 4);
    return true;
} }
bool sg_vision_image(sg_vision *v, const char *path, uint32_t most, sg_picture *out) {
    const double t0 = now_s();
    uint32_t w, h, W, H;
    uint8_t *px = decode(path, &w, &h);
    if (px == NULL) return false;
    fit(w, h, 2 * v->patch, most, &W, &H);
    if (W != w) { uint8_t *z = resize1(px, w, h, W, true); free(px); px = z; }
    if (H != h) { uint8_t *z = resize1(px, W, h, H, false); free(px); px = z; }
    const double t1 = now_s();
    const char *seen = getenv("VI_PIXELS");   // for the tests: the pixels the encoder gets, as a PPM file
    if (seen != NULL) { FILE *f = fopen(seen, "wb"); if (f != NULL) { fprintf(f, "P6\n%u %u\n255\n", W, H); fwrite(px, 3, (size_t)W * H, f); fclose(f); } }
    const uint8_t *const two[2] = { px, px };
    const bool ok = encode(v, two, W, H, out);
    free(px);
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
    if (nf != 2 || most < 64 || most > SG_VISION_MOST) { fprintf(stderr, "usage: metalaxc see MMPROJ PICTURE [--max-tokens 64..2304] [--out ROWS.f32] [--again N]\n"); return 2; }
    const double t0 = now_s();
    sg_vision *v = sg_vision_open(file[0]);
    printf("vision: %u layers of %u, loaded in %.2f s\n", v->nl, v->n, now_s() - t0);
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
