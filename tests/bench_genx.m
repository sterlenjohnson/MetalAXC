// genx matrix kernels on random weights: every format against the CPU
// dequantizer, then speed. GPU, no model file.   make bench-genx [ARGS="type..."]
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
    int bad = 0;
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
