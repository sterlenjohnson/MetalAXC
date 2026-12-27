#include "dattn.h"
#include "dotmake.h"
#include "dattn_source.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define THREADS 128   // of a group: bt / 4 * bk / 8
typedef struct { uint32_t hd, nh, first, rows, n, b, panels, flat, cw; float scale; } q8_args;   // da_q8_args

static id<MTLLibrary> g_lib;
static id<MTLComputePipelineState> g_ps[4][16], g_keys[2], g_queries;

static int size_of(uint32_t hd) { return hd == 64 ? 0 : hd == 128 ? 1 : hd == 256 ? 2 : hd == 512 ? 3 : -1; }
static uint32_t bt(uint32_t hd) { return hd <= 128 ? 64 : 32; }   // tokens and keys of a group, as in dattn.metal
static uint32_t bk(uint32_t hd) { return hd <= 128 ? 64 : 128; }
static uint32_t cw(uint32_t hd) { return hd <= 64 ? 8 : 16; }   // words of 4 dims with one scale
static uint32_t bytes(uint32_t hd) { return hd + hd / cw(hd); }   // of a row and its scales
static uint32_t first_key(const sg_dattn_args *a) { return a->win && a->pos0 + 1 > a->win ? a->pos0 + 1 - a->win : 0; }
static uint32_t panels(uint32_t n, uint32_t b) { return (n + b - 1) / b; }
size_t sg_dattn_keys(const sg_dattn_args *a) { return (size_t)panels(a->pos0 + a->T - first_key(a), bk(a->hd)) * bk(a->hd) * a->nkv * bytes(a->hd); }   // int8 rows, then their scales
size_t sg_dattn_queries(const sg_dattn_args *a) { return (size_t)panels(a->T, bt(a->hd)) * bt(a->hd) * a->nh * bytes(a->hd); }

static void encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> ps, const sg_dattn_args *a, uint32_t kind, sg_dattn_io io) {
    const uint32_t first = first_key(a), n = a->pos0 + a->T - first;
    const q8_args k = { a->hd, a->nkv, first, a->rows, n, bk(a->hd), panels(n, bk(a->hd)), 0, cw(a->hd), 1.0f }, q = { a->hd, a->nh, 0, 0, a->T, bt(a->hd), panels(a->T, bt(a->hd)), 1, cw(a->hd), a->scale };
    const uint32_t pn[4] = { first, q.panels, k.panels, 0 };
    const NSUInteger sk = sg_dattn_keys(a) / bytes(a->hd) * a->hd, sq = sg_dattn_queries(a) / bytes(a->hd) * a->hd;
    [e setComputePipelineState:g_keys[kind & SG_DA_Q8]];
    [e setBuffer:io.k offset:io.ko atIndex:0]; [e setBuffer:io.zk offset:0 atIndex:1]; [e setBuffer:io.zk offset:sk atIndex:2]; [e setBytes:&k length:sizeof(k) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(n, a->nkv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e setComputePipelineState:g_queries];
    [e setBuffer:io.q offset:0 atIndex:0]; [e setBuffer:io.zq offset:0 atIndex:1]; [e setBuffer:io.zq offset:sq atIndex:2]; [e setBytes:&q length:sizeof(q) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(a->T, a->nh, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e setComputePipelineState:ps];
    [e setBuffer:io.zq offset:0 atIndex:0]; [e setBuffer:io.zk offset:0 atIndex:1]; [e setBuffer:io.v offset:io.vo atIndex:2]; [e setBuffer:io.y offset:0 atIndex:3];
    [e setBytes:a length:sizeof(*a) atIndex:4];
    if (kind & SG_DA_SINK) [e setBuffer:io.sink offset:io.so atIndex:5];
    if (kind & SG_DA_REL) [e setBuffer:io.rel offset:0 atIndex:6];
    [e setBuffer:io.zq offset:sq atIndex:7]; [e setBuffer:io.zk offset:sk atIndex:8]; [e setBytes:pn length:sizeof(pn) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(a->nh, q.panels, 1) threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
}
void sg_dattn_encode(id<MTLComputeCommandEncoder> e, const sg_dattn_args *a, uint32_t kind, sg_dattn_io io) { encode(e, g_ps[size_of(a->hd)][kind], a, kind, io); }

// ---- the check: random rows against plain sums on the CPU, tiles and panels that are not full, a window in a ring that wraps
enum { FAR = 1024, NT = 70, NH = 4, NKV = 2, ROWS = 192 };
static float rnd(void) { return (float)(arc4random() % 2001) * 1e-3f - 1.0f; }
static float cell(const uint8_t *c, uint32_t kind, uint32_t kvd, uint32_t row, uint32_t i) {
    __fp16 d;
    if (!(kind & SG_DA_Q8)) { memcpy(&d, c + ((size_t)row * kvd + i) * 2, 2); return d; }
    const uint8_t *b = c + ((size_t)row * (kvd / 32) + i / 32) * 36;
    memcpy(&d, b, 2);
    return (float)d * (float)(int8_t)b[4 + i % 32];
}
static bool right(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> ps, uint32_t hd, uint32_t kind) {
    const uint32_t kvd = NKV * hd;
    const size_t row = kind & SG_DA_Q8 ? kvd / 32 * 36 : kvd * 2, out = (size_t)NT * NH * hd;
    const sg_dattn_args as[2] = { { hd, NH, NKV, 90, 0, 1.0f / sqrtf((float)hd), ROWS, NT, NH }, { hd, NH, NKV, 150, 100, 1.0f / sqrtf((float)hd), ROWS, NT, NH } };
    const size_t len[8] = { out * 4, ROWS * row, ROWS * row, out * 4, NT * NH * 4, NT * NH * FAR * 2, sg_dattn_keys(&as[0]) + sg_dattn_keys(&as[1]), sg_dattn_queries(&as[0]) };
    id<MTLBuffer> b[8];
    for (int i = 0; i < 8; i++) if ((b[i] = [dev newBufferWithLength:len[i] options:MTLResourceStorageModeShared]) == nil) return false;
    float *q = b[0].contents, *s = b[4].contents;
    __fp16 *r = b[5].contents;
    for (size_t i = 0; i < out; i++) q[i] = 4 * rnd();
    for (size_t i = 0; i < NT * NH; i++) s[i] = rnd();
    for (size_t i = 0; i < NT * NH * FAR; i++) r[i] = (__fp16)rnd();
    for (int w = 1; w < 3; w++) {
        uint8_t *c = b[w].contents;
        if (kind & SG_DA_Q8) for (size_t o = 0; o < ROWS * row; o += 36) { const __fp16 d = (__fp16)((2 + rnd()) * 4e-3f); arc4random_buf(c + o, 36); memcpy(c + o, &d, 2); }
        else for (size_t i = 0; i < ROWS * row / 2; i++) { const __fp16 d = (__fp16)rnd(); memcpy(c + i * 2, &d, 2); }
    }
    float *want = malloc(hd * sizeof(float)), *kv = malloc((size_t)2 * ROWS * kvd * sizeof(float));   // the keys, then the values
    bool ok = want != NULL && kv != NULL;
    for (uint32_t w = 0; ok && w < 2; w++) for (uint32_t i = 0; i < ROWS * kvd; i++) kv[(size_t)w * ROWS * kvd + i] = cell(b[1 + w].contents, kind, kvd, i / kvd, i % kvd);
    for (int c = 0; ok && c < 2; c++) {
        const sg_dattn_args *a = &as[c];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        encode(e, ps, a, kind, (sg_dattn_io){ b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 0, 0, 0 });
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        const float *y = b[3].contents;
        double off = 0, all = 0;
        for (uint32_t t = 0; t < NT; t++) for (uint32_t h = 0; h < NH; h++) {
            const uint32_t pos = a->pos0 + t, hi = kind & SG_DA_BOTH ? a->pos0 + NT : pos + 1, lo = a->win && pos + 1 > a->win ? pos + 1 - a->win : 0, kh = h / (NH / NKV) * hd;
            const size_t at = (size_t)t * NH + h;
            float l = kind & SG_DA_SINK ? expf(s[at]) : 0;
            memset(want, 0, hd * sizeof(float));
            for (uint32_t k = lo; k < hi; k++) {
                const float *key = kv + (size_t)(k % ROWS) * kvd + kh, *val = key + (size_t)ROWS * kvd;
                float d = 0;
                for (uint32_t i = 0; i < hd; i++) d += q[at * hd + i] * key[i];
                d *= a->scale;
                if (kind & SG_DA_REL && k <= pos && pos - k < FAR) d += (float)r[at * FAR + pos - k];
                const float p = expf(d);
                l += p;
                for (uint32_t i = 0; i < hd; i++) want[i] += p * val[i];
            }
            for (uint32_t i = 0; i < hd; i++) { const double w = (double)(want[i] / l), d = (double)y[at * hd + i] - w; off += d * d; all += w * w; }
        }
        if (getenv("SG_DATTN_CHECK") != NULL) fprintf(stderr, "8-bit attention, heads of %u, kind %u, case %d: error %.2e\n", hd, kind, c, sqrt(off / all));
        ok = ok && off <= 4e-4 * all;   // 2 % of the rms; false for a NaN
    }
    free(want); free(kv);
    return ok;
}
static id<MTLFunction> fn_of(NSString *name, uint32_t kind) {
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&kind type:MTLDataTypeUInt atIndex:0];
    return [g_lib newFunctionWithName:name constantValues:cv error:NULL];
}
bool sg_dattn_open(id<MTLDevice> dev, id<MTLCommandQueue> q, uint32_t hd, uint32_t kind) {
    static bool known[4][16];
    const int h = size_of(hd);
    if (h < 0 || kind > 15) return false;
    if (known[h][kind]) return g_ps[h][kind] != nil;
    known[h][kind] = true;
    if (getenv("SG_DATTN") != NULL && atoi(getenv("SG_DATTN")) == 0) return false;
    char why[300] = "no kernel for the rows";
    if (g_lib == nil) {
        NSError *err = nil;
        MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        g_lib = [dev newLibraryWithSource:@(DA_MSL_SOURCE) options:o error:&err];
        if (g_lib == nil) snprintf(why, sizeof(why), "%s", err.localizedDescription.UTF8String);
        for (uint32_t i = 0; g_lib != nil && i < 2; i++) g_keys[i] = [dev newComputePipelineStateWithFunction:fn_of(@"da_keys", i) error:NULL];
        if (g_lib != nil) g_queries = [dev newComputePipelineStateWithFunction:fn_of(@"da_queries", 0) error:NULL];
    }
    id<MTLComputePipelineState> ps = nil;
    if (g_keys[0] != nil && g_keys[1] != nil && g_queries != nil) ps = sg_dot_load(dev, fn_of([NSString stringWithFormat:@"da_attn_%u", hd], kind), 32 * cw(hd), 0, why, sizeof(why));
    if (ps != nil && (ps.maxTotalThreadsPerThreadgroup < THREADS || !right(dev, q, ps, hd, kind))) { ps = nil; snprintf(why, sizeof(why), "wrong results"); }
    if (ps == nil) fprintf(stderr, "no 8-bit attention for heads of %u (%s): the fp16 kernel instead\n", hd, why);
    g_ps[h][kind] = ps;
    return ps != nil;
}
