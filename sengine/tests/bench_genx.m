// genx matrix kernels on random weights: every format against the CPU
// dequantizer, then speed. GPU, no model file.   make bench-genx [ARGS="type..." or ARGS=index]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dequant.h"
#include "gguf.h"
#include "gx_format.h"

typedef struct { uint32_t n_in, n_out, T, xs, ys, row_bytes, off_b, off_s, off_d, flags; } gx_mat;
static id<MTLDevice> dev; static id<MTLLibrary> lib; static id<MTLCommandQueue> qu;

static id<MTLComputePipelineState> pipe_(const char *name, uint32_t type, uint32_t R) {
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&type type:MTLDataTypeUInt atIndex:0]; [cv setConstantValue:&R type:MTLDataTypeUInt atIndex:1];
    NSError *e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:@(name) constantValues:cv error:&e];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
    if (p == nil) { fprintf(stderr, "%s: %s\n", name, e.localizedDescription.UTF8String); exit(1); }
    return p;
}
static uint16_t rnd_half(void) {   // +-(0.01 .. 0.08): the exponent range real scales have
    const uint32_t r = arc4random();
    return (uint16_t)(((r & 1) << 15) | ((8 + (r >> 1) % 3) << 10) | ((r >> 8) & 1023));
}
// random blocks with sane scales; positions of the fp16 fields per format
static void rnd_rows(uint32_t type, uint8_t *p, size_t bytes) {
    if (type == 0) { for (size_t i = 0; i < bytes / 4; i++) ((float *)p)[i] = (float)arc4random() / 4294967296.0f - 0.5f; return; }
    arc4random_buf(p, bytes);
    uint32_t bs, bb; sg_ggml_type_traits(type, &bs, &bb);
    for (size_t o = 0; o + bb <= bytes; o += bb) {
        if (type == 39) { p[o] = (uint8_t)(110 + p[o] % 16); continue; }
        if (type == 40) { for (int i = 0; i < 4; i++) p[o + i] = (uint8_t)(p[o + i] % 16 ? 80 + p[o + i] % 40 : p[o + i] >> 4); continue; }
        const uint16_t a = rnd_half(), b = rnd_half();
        memcpy(p + o + (type == 14 ? 208 : 0), &a, 2);
        if (type == 12 || type == 13) memcpy(p + o + 2, &b, 2);
    }
}
static double run(id<MTLComputePipelineState> ps, NSArray<id<MTLBuffer>> *b, gx_mat a, MTLSize g, uint32_t th, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        id<MTLCommandBuffer> cb = [qu commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        for (uint32_t i = 0; i < 3; i++) [e setBuffer:b[i] offset:0 atIndex:i];
        [e setBytes:&a length:sizeof(a) atIndex:3];
        [e dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); exit(1); }
        best = fmin(best, cb.GPUEndTime - cb.GPUStartTime);
    }
    return best;
}
static id<MTLBuffer> priv(const void *src, size_t n) {
    id<MTLBuffer> p = [dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
    if (src == NULL) return p;
    id<MTLBuffer> s = [dev newBufferWithBytes:src length:n options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [qu commandBuffer]; id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:n];
    [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return p;
}
static id<MTLBuffer> back(id<MTLBuffer> p) {
    id<MTLBuffer> s = [dev newBufferWithLength:p.length options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [qu commandBuffer]; id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:p sourceOffset:0 toBuffer:s destinationOffset:0 size:p.length];
    [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return s;
}
static const struct { const char *n; uint32_t tr, tt, th; } MM[] = {
    { "gx_mm_l", 64, 64, 128 }, { "gx_mm_m", 32, 64, 64 }, { "gx_mm_s", 64, 16, 32 } };

// Mistral 5: scores of a small index, the 2048 best keys of each token, attention over them; against the CPU.
static float rndf(float a) { return ((float)arc4random() / 4294967296.0f * 2.0f - 1.0f) * a; }
static int desc(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? 1 : x > y ? -1 : 0; }
static void go(const char *name, uint32_t type, const void *a, NSUInteger an, const id<MTLBuffer> *b, int nb, MTLSize g, uint32_t th) {
    id<MTLCommandBuffer> cb = [qu commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe_(name, type, 8)];
    for (int i = 0; i < nb; i++) if (b[i] != nil) [e setBuffer:b[i] offset:0 atIndex:(NSUInteger)i];
    [e setBytes:a length:an atIndex:4];
    [e dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "%s: %s\n", name, cb.error.localizedDescription.UTF8String); exit(1); }
}
static int check_index(void) {
    enum { T = 13, P = 2700, TOP = 2048, HD = 256, NH = 16 };
    const uint32_t pos0 = P - T;
    const struct { uint32_t T, P, pos0, top, qs, wo; float s; } a = { T, P, pos0, TOP, 512, 0, 1.0f / sqrtf(512) };
    const struct { uint32_t T, pos0, top; float s; } sa = { T, pos0, TOP, 1.0f / 16 };
    float *q = malloc(T * 512 * 4), *w = malloc(T * 16), *d = malloc(T * NH * HD * 4); _Float16 *k = malloc(P * 256), *kv = malloc(2ul * P * HD);   // one head of keys for the 16 of the queries
    for (uint32_t i = 0; i < T * 512; i++) q[i] = rndf(4) + 0.5f;
    for (uint32_t i = 0; i < T * 4; i++) w[i] = rndf(1);
    for (uint32_t i = 0; i < P * 128; i++) k[i] = (_Float16)(rndf(2) + 0.1f);
    for (uint32_t i = 0; i < T * NH * HD; i++) d[i] = rndf(1);
    for (uint32_t i = 0; i < P * HD; i++) kv[i] = (_Float16)rndf(1);
    // scores: every key, the ones of later tokens included
    id<MTLBuffer> ys = priv(NULL, 4ul * T * P);
    go("gx_ix_score", 0, &a, sizeof(a), (id<MTLBuffer>[]){ priv(q, T * 2048), priv(k, P * 256), priv(w, T * 16), ys }, 4, MTLSizeMake((P + 63) / 64, (T + 7) / 8, 1), 64);
    const float *y = back(ys).contents;
    double e_s = 0, nrm = 0;
    for (uint32_t t = 0; t < T; t++) for (uint32_t p = 0; p < P; p++) {
        double s = 0;
        for (uint32_t h = 0; h < 4; h++) { double v = 0; for (uint32_t i = 0; i < 128; i++) v += (double)q[t * 512 + h * 128 + i] * k[p * 128 + i]; if (v > 0) s += v * w[t * 4 + h]; }
        s *= a.s; nrm += s * s;
        e_s = fmax(e_s, isfinite(y[t * P + p]) ? fabs(y[t * P + p] - s) : 1e9);
    }
    e_s /= sqrt(nrm / (T * P));
    // choice: rounded scores, so that many tie, also at the edge
    float *r = malloc(4ul * T * P);
    for (uint32_t i = 0; i < T * P; i++) r[i] = roundf(y[i] * 8) / 8;
    id<MTLBuffer> ids = priv(NULL, 4ul * T * TOP);
    go("gx_ix_select", 0, &a, sizeof(a), (id<MTLBuffer>[]){ priv(r, 4ul * T * P), ids }, 2, MTLSizeMake(T, 1, 1), 256);
    id<MTLBuffer> idb = back(ids);
    const uint32_t *sel = idb.contents;
    uint32_t wrong = 0;
    float *o = malloc(4ul * P);
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t n = pos0 + t + 1;
        memcpy(o, r + t * P, 4ul * n); qsort(o, n, 4, desc);
        uint32_t above = 0, got = 0;
        for (uint32_t i = 0; i < n; i++) above += o[i] > o[TOP - 1];
        for (uint32_t i = 0; i < TOP; i++) {
            const uint32_t v = sel[t * TOP + i];
            if (v >= n) { wrong++; continue; }
            float *s = r + t * P + v;
            if (isnan(*s) || *s < o[TOP - 1]) wrong++;   // chosen twice, or not among the best
            got += *s > o[TOP - 1]; *s = NAN;
        }
        wrong += got != above;
    }
    // attention over the chosen keys, with fp16 rows; the keys serve as values too
    id<MTLBuffer> kb = priv(kv, 2ul * P * HD), pr = priv(NULL, 4ul * T * TOP * NH), out = priv(NULL, 4ul * T * NH * HD);
    go("gx_sel_dot", 0, &sa, sizeof(sa), (id<MTLBuffer>[]){ priv(d, 4ul * T * NH * HD), kb, ids, pr }, 4, MTLSizeMake(TOP / 64, T, 1), 64);
    go("gx_sel_soft", 0, &sa, sizeof(sa), (id<MTLBuffer>[]){ nil, nil, nil, pr }, 4, MTLSizeMake(NH / 4, T, 1), 32);
    go("gx_sel_sum", 0, &sa, sizeof(sa), (id<MTLBuffer>[]){ nil, kb, ids, pr, nil, out }, 6, MTLSizeMake(HD / 4, T, 1), 32);
    const float *z = back(out).contents;
    double e_a = 0, na = 0, *l = malloc(8ul * TOP);
    for (uint32_t t = 0; t < T; t += 6) for (uint32_t h = 0; h < NH && wrong == 0; h++) {
        double mx = -1e30, sum = 0, v[HD] = { 0 };
        for (uint32_t j = 0; j < TOP; j++) {
            const _Float16 *x = kv + (size_t)sel[t * TOP + j] * HD; double s = 0;
            for (uint32_t i = 0; i < HD; i++) s += (double)d[(t * NH + h) * HD + i] * x[i];
            l[j] = s / 16; mx = fmax(mx, l[j]);
        }
        for (uint32_t j = 0; j < TOP; j++) sum += l[j] = exp(l[j] - mx);
        for (uint32_t j = 0; j < TOP; j++) { const _Float16 *x = kv + (size_t)sel[t * TOP + j] * HD; for (uint32_t i = 0; i < HD; i++) v[i] += l[j] / sum * x[i]; }
        for (uint32_t i = 0; i < HD; i++) { const float g = z[(t * NH + h) * HD + i]; e_a = fmax(e_a, isfinite(g) ? fabs(g - v[i]) : 1e9); na = fmax(na, fabs(v[i])); }
    }
    const bool ok = e_s < 1e-4 && wrong == 0 && e_a / na < 1e-3;
    printf("chosen keys: scores %.1e, choice %u wrong, attention %.1e%s\n", e_s, wrong, e_a / na, ok ? "" : "  WRONG");
    free(q); free(w); free(d); free(k); free(kv); free(r); free(o); free(l);
    return !ok;
}

int main(int argc, char **argv) { @autoreleasepool {
    if (argc < 2) { fprintf(stderr, "usage: bench_genx genx_inlined.metal [type...]\n"); return 2; }
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) dev = d;
    if (dev == nil) { fprintf(stderr, "no discrete GPU\n"); return 1; }
    NSError *err = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
    lib = [dev newLibraryWithSource:[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err] options:o error:&err];
    if (lib == nil) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
    qu = [dev newCommandQueue];
    static const uint32_t ALL[] = { 0, 2, 6, 8, 12, 13, 14, 16, 17, 18, 19, 20, 22, 23, 39, 40, 41, 42, 142 };
    int bad = argc == 2 || strcmp(argv[2], "index") == 0 ? check_index() : 0;
    printf("%-8s %9s %9s | %-27s | %s\n", "type", "err mv", "err mm", "mv GB/s (Gweights/s) R4 R8 R16", "mm GFLOP/s l m s");
    for (uint32_t ti = 0; ti < sizeof(ALL) / 4; ti++) {
        const uint32_t type = ALL[ti];
        bool want = argc == 2;
        for (int i = 2; i < argc; i++) want |= (uint32_t)atoi(argv[i]) == type;
        if (!want) continue;
        uint32_t bs, bb; sg_ggml_type_traits(type, &bs, &bb);
        double e_mv = 0, e_mm = 0;
        {   // correctness: 1280 x 200 (not a multiple of any tile), 150 tokens
            const uint32_t n = 1280, m = 200, T = 150;
            const size_t rb = n / bs * bb;
            gx_layout l; if (!gx_layout_of(type, n, &l)) { fprintf(stderr, "type %u: no layout\n", type); return 1; }
            uint8_t *raw = malloc(rb * m), *pk = malloc((size_t)l.row_bytes * m);
            float *f = malloc(4ul * n * m), *x = malloc(4ul * n * T);
            rnd_rows(type, raw, rb * m);
            for (uint32_t r = 0; r < m; r++) {
                if (!sg_dequant_row(type, raw + r * rb, f + (size_t)r * n, n)) { fprintf(stderr, "type %u: no dequant\n", type); return 1; }
                gx_repack_row(&l, raw + r * rb, pk + (size_t)r * l.row_bytes);
            }
            for (size_t i = 0; i < (size_t)n * T; i++) x[i] = (float)arc4random() / 4294967296.0f * 2.0f - 1.0f;
            gx_mat a = { n, m, T, n, m, l.row_bytes, l.off_b, l.off_s, l.off_d, 0 };
            NSArray *b = @[ priv(pk, (size_t)l.row_bytes * m), priv(x, 4ul * n * T), priv(NULL, 4ul * m * T) ];
            double *ref = malloc(8ul * m * T), nrm = 0;
            for (uint32_t t = 0; t < T; t++) for (uint32_t r = 0; r < m; r++) {
                double s = 0; for (uint32_t i = 0; i < n; i++) s += (double)f[(size_t)r * n + i] * x[(size_t)t * n + i];
                ref[t * m + r] = s; nrm += s * s;
            }
            nrm = sqrt(nrm / (m * T));
            for (uint32_t R = 4; R <= 16; R *= 2) {
                run(pipe_("gx_mv", type, R), b, a, MTLSizeMake((m + R - 1) / R, 1, 1), 32, 1);
                const float *y = back(b[2]).contents;
                for (uint32_t r = 0; r < m; r++) e_mv = fmax(e_mv, fabs(y[r] - ref[r]) / nrm);
            }
            for (int v = 0; v < 3; v++) {
                run(pipe_(MM[v].n, type, 8), b, a, MTLSizeMake((m + MM[v].tr - 1) / MM[v].tr, (T + MM[v].tt - 1) / MM[v].tt, 1), MM[v].th, 1);
                const float *y = back(b[2]).contents;
                for (uint32_t i = 0; i < m * T; i++) e_mm = fmax(e_mm, isfinite(y[i]) ? fabs(y[i] - ref[i]) / nrm : 1e9);
            }
            free(raw); free(pk); free(f); free(x); free(ref);
        }
        const bool ok = e_mv < 2e-5 && e_mm < 2e-2;
        bad += !ok;
        printf("%-8s %9.1e %9.1e |", sg_ggml_type_name(type), e_mv, e_mm);
        {   // speed: 4096 x 12288 (a feed-forward matrix), 512 tokens
            const uint32_t n = 4096, m = 12288, T = 512;
            const size_t rb = n / bs * bb;
            gx_layout l; gx_layout_of(type, n, &l);
            uint8_t *raw = malloc(rb * 256), *pk = malloc((size_t)l.row_bytes * m);
            rnd_rows(type, raw, rb * 256);
            for (uint32_t r = 0; r < m; r++) {
                if (r < 256) gx_repack_row(&l, raw + r * rb, pk + (size_t)r * l.row_bytes);
                else memcpy(pk + (size_t)r * l.row_bytes, pk + (size_t)(r % 256) * l.row_bytes, l.row_bytes);
            }
            float *x = malloc(4ul * n * T);
            for (size_t i = 0; i < (size_t)n * T; i++) x[i] = (float)arc4random() / 4294967296.0f * 2.0f - 1.0f;
            gx_mat a = { n, m, T, n, m, l.row_bytes, l.off_b, l.off_s, l.off_d, 0 };
            NSArray *b = @[ priv(pk, (size_t)l.row_bytes * m), priv(x, 4ul * n * T), priv(NULL, 4ul * m * T) ];
            free(raw); free(pk); free(x);
            for (uint32_t R = 4; R <= 16; R *= 2) {
                const double s = run(pipe_("gx_mv", type, R), b, a, MTLSizeMake((m + R - 1) / R, 1, 1), 32, 12);
                printf(" %4.0f (%4.0f)", (double)l.row_bytes * m / s / 1e9, (double)n * m / s / 1e9);
            }
            printf(" |");
            for (int v = 0; v < 3; v++) {
                const double s = run(pipe_(MM[v].n, type, 8), b, a, MTLSizeMake((m + MM[v].tr - 1) / MM[v].tr, (T + MM[v].tt - 1) / MM[v].tt, 1), MM[v].th, 3);
                printf(" %5.0f", 2.0 * n * m * T / s / 1e9);
            }
            printf("%s\n", ok ? "" : "  WRONG"); fflush(stdout);
        }
    }
    return bad != 0;
} }
