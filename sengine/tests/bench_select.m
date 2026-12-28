// The QSA block selectors against each other and a CPU sort: GPU, no model file.
// usage: bench_select msl_source.metal T pos0 [T pos0]...   (make bench-select)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) { @autoreleasepool {
    if (argc < 4) { fprintf(stderr, "usage: bench_select msl_source.metal T pos0 [T pos0]...\n"); return 2; }
    id<MTLDevice> dev = nil;
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) dev = d;
    if (dev == nil) { fprintf(stderr, "no discrete GPU\n"); return 1; }
    NSError *err = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:o error:&err] : nil;
    if (lib == nil) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
    NSArray *names = @[ @"t_idx_select", @"t_idx_select_few" ];
    id<MTLCommandQueue> qu = [dev newCommandQueue];
    int bad = 0;
    for (int ai = 2; ai + 1 < argc; ai += 2) for (int kind = 0; kind < 4; kind++) {
        const uint32_t T = (uint32_t)atoi(argv[ai]), pos0 = (uint32_t)atoi(argv[ai + 1]);
        const struct { uint32_t pos0, ratio, n_top, stride, nh; } a = { pos0, 4, 512, (pos0 + T) / 4 + 1, 4 };
        const size_t len = (size_t)T * a.stride * 4, blen = (size_t)T * a.n_top * 4;
        id<MTLBuffer> s = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
        id<MTLBuffer> p = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
        float *f = s.contents;
        // 0: smooth runs plus noise, 1: mostly zeros, 2: few distinct values, 3: the best ones all in one place
        for (uint32_t t = 0; t < T; t++) for (uint32_t i = 0; i < a.stride; i++) {
            const float u = (float)arc4random() / 4294967296.0f;
            f[(size_t)t * a.stride + i] = kind == 0 ? fabsf(sinf(i * 0.01f + t)) + u : kind == 1 ? (u > 0.995f ? u : 0.0f)
                : kind == 2 ? floorf(u * 6.0f) : u + (i / 700 == 3 ? 2.0f : 0.0f);
        }
        id<MTLBuffer> rb[2];
        double best[2] = { 1e9, 1e9 };
        const int many = T < 16 ? 40 : 1;   // one alone is over before the GPU has clocked up
        for (int v = 0; v < 2; v++) {
            id<MTLComputePipelineState> ps =
                [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:names[(NSUInteger)v]] error:&err];
            if (ps == nil) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
            id<MTLBuffer> out = [dev newBufferWithLength:blen options:MTLResourceStorageModePrivate];
            rb[v] = [dev newBufferWithLength:blen options:MTLResourceStorageModeShared];
            for (int r = 0; r < 4; r++) {
                id<MTLCommandBuffer> cb = [qu commandBuffer];
                if (v == 0 && r == 0) {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:len];
                    [bl endEncoding];
                }
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:ps];
                [e setBuffer:p offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
                for (int i = 0; i < many; i++) {
                    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error != nil) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
                if (r > 0) best[v] = fmin(best[v], (cb.GPUEndTime - cb.GPUStartTime) / many);
            }
            id<MTLCommandBuffer> cb = [qu commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:out sourceOffset:0 toBuffer:rb[v] destinationOffset:0 size:blen];
            [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        // CPU: score descending, index ascending on ties, then in block order
        int wrong[2] = { 0, 0 };
        for (uint32_t t = 0; t < T; t += T > 64 ? 61 : 1) {
            const uint32_t n = (pos0 + t) / 4, k = n < a.n_top ? n : a.n_top;
            const float *sc = f + (size_t)t * a.stride;
            uint32_t *ix = malloc((n + 1) * 4);
            for (uint32_t i = 0; i < n; i++) ix[i] = i;
            qsort_b(ix, n, 4, ^int(const void *x, const void *y) {
                const uint32_t i = *(const uint32_t *)x, j = *(const uint32_t *)y;
                return sc[i] != sc[j] ? (sc[i] > sc[j] ? -1 : 1) : i < j ? -1 : i > j;
            });
            qsort_b(ix, k, 4, ^int(const void *x, const void *y) {
                const uint32_t i = *(const uint32_t *)x, j = *(const uint32_t *)y; return i < j ? -1 : i > j;
            });
            for (int v = 0; v < 2; v++) wrong[v] += memcmp(ix, (uint32_t *)rb[v].contents + (size_t)t * a.n_top, k * 4) != 0;
            free(ix);
        }
        printf("T %4u pos0 %6u data %d: every score %7.3f ms, sampled %6.3f ms%s\n", T, pos0, kind, best[0] * 1e3, best[1] * 1e3,
               wrong[0] + wrong[1] ? "  MISMATCH" : "");
        bad += wrong[0] + wrong[1];
    }
    return bad != 0;
} }
