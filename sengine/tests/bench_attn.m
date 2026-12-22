// Causal attention cores against each other on random data, no model needed.
// usage: bench_attn msl_source.metal T pos0 [T pos0]...   (make bench-attn)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) { @autoreleasepool {
    if (argc < 4) { fprintf(stderr, "usage: bench_attn msl_source.metal T pos0 [T pos0]...\n"); return 2; }
    const uint32_t hd = 256, nh = 16, nkv = 2, kvd = nkv * hd;
    const float scale = 1.0f / 16.0f;
    id<MTLDevice> dev = nil;
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) dev = d;
    if (dev == nil) { fprintf(stderr, "no discrete GPU\n"); return 1; }
    NSError *err = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
    // argv[1]: sengine.metal with quant_tables.h already inlined
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
    if (lib == nil) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
    NSArray *names = @[ @"t_attn_causal", @"t_attn_flash", @"t_attn_pair" ];
    id<MTLCommandQueue> qu = [dev newCommandQueue];
    int bad = 0;
    for (int ai = 2; ai + 1 < argc; ai += 2) {
        const uint32_t T = (uint32_t)atoi(argv[ai]), pos0 = (uint32_t)atoi(argv[ai + 1]), N = pos0 + T;
        const size_t len[3] = { (size_t)T * nh * hd * 4, (size_t)N * kvd * 4, (size_t)N * kvd * 4 };
        id<MTLBuffer> b[3];
        id<MTLCommandBuffer> cb = [qu commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (int i = 0; i < 3; i++) {
            id<MTLBuffer> s = [dev newBufferWithLength:len[i] options:MTLResourceStorageModeShared];
            float *p = s.contents;
            for (size_t j = 0; j < len[i] / 4; j++) p[j] = (float)arc4random() / 4294967296.0f * 4.0f - 2.0f;
            b[i] = [dev newBufferWithLength:len[i] options:MTLResourceStorageModePrivate];
            [bl copyFromBuffer:s sourceOffset:0 toBuffer:b[i] destinationOffset:0 size:len[i]];
        }
        [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        id<MTLBuffer> ref = nil;
        for (uint32_t v = 0; v < names.count; v++) {
            id<MTLComputePipelineState> ps =
                [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:names[v]] error:&err];
            if (ps == nil) { fprintf(stderr, "%s: %s\n", [names[v] UTF8String], err.localizedDescription.UTF8String); return 1; }
            id<MTLBuffer> out = [dev newBufferWithLength:len[0] options:MTLResourceStorageModePrivate];
            id<MTLBuffer> rb = [dev newBufferWithLength:len[0] options:MTLResourceStorageModeShared];
            double best = 1e9;
            for (int r = 0; r < 5; r++) {
                cb = [qu commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:ps];
                [e setBuffer:b[0] offset:0 atIndex:0]; [e setBuffer:b[1] offset:0 atIndex:1];
                [e setBuffer:b[2] offset:0 atIndex:2]; [e setBytes:&pos0 length:4 atIndex:3];
                [e setBuffer:out offset:0 atIndex:5];
                [e setBytes:&hd length:4 atIndex:6]; [e setBytes:&kvd length:4 atIndex:7];
                [e setBytes:&nkv length:4 atIndex:8]; [e setBytes:&nh length:4 atIndex:9];
                [e setBytes:&scale length:4 atIndex:10];
                const uint32_t sa[5] = { pos0, 4, 512, 0, 4 };   // unused by the unselected kernels
                [e setBuffer:b[0] offset:0 atIndex:11]; [e setBytes:sa length:20 atIndex:12]; [e setBytes:&sa[3] length:4 atIndex:13];
                [e dispatchThreadgroups:MTLSizeMake(v == 0 ? nh : nkv, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
                best = fmin(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            cb = [qu commandBuffer]; bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:out sourceOffset:0 toBuffer:rb destinationOffset:0 size:len[0]];
            [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (v == 0) ref = rb;
            const float *x = ref.contents, *y = rb.contents;
            double md = 0, mx = 0; int nan = 0;
            for (size_t j = 0; j < len[0] / 4; j++) {
                if (!isfinite(y[j])) { nan = 1; break; }
                md = fmax(md, fabs((double)x[j] - y[j])); mx = fmax(mx, fabs(x[j]));
            }
            const double fl = 4.0 * nh * hd * ((double)T * pos0 + (double)T * (T + 1) / 2);
            const int ok = !nan && md <= (v == 2 ? 4e-3 : 1e-4) * mx;   // t_attn_pair is fp16
            bad |= !ok;
            printf("T=%u pos0=%u %-14s maxthr %3lu  %8.3f ms %6.0f GFLOP/s  max|d| %.2e of %.2e %s\n", T, pos0,
                   [names[v] UTF8String], (unsigned long)ps.maxTotalThreadsPerThreadgroup, best * 1e3,
                   fl / best / 1e9, md, mx, ok ? "ok" : "MISMATCH");
        }
    }
    return bad;
} }
