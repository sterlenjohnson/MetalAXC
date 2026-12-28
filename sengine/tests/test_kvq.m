// Quantized KV rows on the GPU, against the same rule on the CPU: kvq_store's
// bytes, kvq_load, and attn_part + attn_merge in every row format against a
// plain CPU attention. Random data, no model file.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { KVD = 512, NH = 16, NKV = 2, HD = 256, ROWS = 2300 };
static float rnd(void) { return (float)rand() / (float)RAND_MAX * 2.0f - 1.0f; }

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) dev = d;
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(argc > 1 ? argv[1] : "build/sengine_inlined.metal")
                                                 encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.fastMathEnabled = NO;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
        if (lib == nil) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; }
        id<MTLComputePipelineState> (^pipe)(NSString *) = ^(NSString *n) {
            NSError *e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e];
            if (p == nil) { fprintf(stderr, "%s: %s\n", n.UTF8String, e.description.UTF8String); exit(1); }
            return p;
        };
        id<MTLComputePipelineState> st = pipe(@"kvq_store"), ld = pipe(@"kvq_load"), ap = pipe(@"attn_part"), am = pipe(@"attn_merge");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> (^buf)(size_t) = ^(size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
        id<MTLBuffer> x[2] = { buf(ROWS * KVD * 4), buf(ROWS * KVD * 4) }, y[2] = { buf(ROWS * KVD * 4), buf(ROWS * KVD * 4) };
        id<MTLBuffer> back = buf(ROWS * KVD * 4), qb = buf(NH * HD * 4), sel = buf(ROWS * 4), out = buf(NH * HD * 4), part = buf(16 * NH * 258 * 4);
        srand(7);
        for (int t = 0; t < 2; t++) for (int i = 0; i < ROWS * KVD; i++) ((float *)x[t].contents)[i] = rnd() * (1 + i % 5);
        for (int i = 0; i < NH * HD; i++) ((float *)qb.contents)[i] = rnd() * 2;
        const uint32_t n_sel = 2051, kvd = KVD, row0 = 0;
        for (uint32_t i = 0; i < n_sel; i++) ((uint32_t *)sel.contents)[i] = i < 1000 ? i : i + 200;
        int bad = 0;
        for (uint32_t fmt = 0; fmt <= 2; fmt++) {
            const uint32_t bb = fmt == 1 ? 18 : 36;
            __strong id<MTLBuffer> *kv = fmt ? y : x;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int t = 0; fmt && t < 2; t++) {
                [e setComputePipelineState:st];
                [e setBuffer:x[t] offset:0 atIndex:0]; [e setBuffer:y[t] offset:0 atIndex:1];
                [e setBytes:&kvd length:4 atIndex:2]; [e setBytes:&row0 length:4 atIndex:3]; [e setBytes:&fmt length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(KVD / 32, ROWS, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (fmt) {
                [e setComputePipelineState:ld];
                [e setBuffer:y[0] offset:0 atIndex:0]; [e setBuffer:back offset:0 atIndex:1];
                [e setBytes:&kvd length:4 atIndex:2]; [e setBytes:&fmt length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(KVD / 32, ROWS, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            const struct { uint32_t n_sel, kv_dim, nh, fmt; float scale; } a = { n_sel, KVD, NH, fmt, 1.0f / 16.0f };
            [e setComputePipelineState:ap];
            [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:kv[0] offset:0 atIndex:1]; [e setBuffer:kv[1] offset:0 atIndex:2];
            [e setBuffer:sel offset:0 atIndex:3]; [e setBuffer:part offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(NKV, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:am];
            [e setBuffer:part offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "%s\n", cb.error.description.UTF8String); return 1; }
            // the rows as the CPU decodes the stored bytes
            float *dec[2];
            double eq = 0, el = 0;
            for (int t = 0; t < 2; t++) {
                const float *xs = x[t].contents;
                dec[t] = malloc(ROWS * KVD * 4);
                for (int i = 0; i < ROWS * KVD; i++) {
                    if (!fmt) { dec[t][i] = xs[i]; continue; }
                    const uint8_t *b = (uint8_t *)y[t].contents + (size_t)(i / 32) * bb;
                    const float d = *(const __fp16 *)b;
                    const int c = i % 32;
                    dec[t][i] = fmt == 2 ? (int8_t)b[4 + c] * d : (((b[2 + c / 2] >> (c & 1 ? 4 : 0)) & 15) - 8) * d;
                    eq = fmax(eq, fabs(dec[t][i] - xs[i]) / fmax(fabsf(d), 1e-9));
                    if (t == 0) el = fmax(el, fabs(((float *)back.contents)[i] - dec[t][i]));
                }
            }
            // q4: no block may be further off than with the plain rule, step = max / 8
            double se = 0, sp = 0;
            int worse = 0;
            for (int t = 0; fmt == 1 && t < 2; t++) {
                const float *xs = x[t].contents;
                for (int i = 0; i < ROWS * KVD; i += 32) {
                    float mx = 0;
                    double e = 0, p = 0;
                    for (int j = i; j < i + 32; j++) mx = fmaxf(mx, fabsf(xs[j]));
                    const float d = (__fp16)(mx / 8);
                    for (int j = i; j < i + 32; j++) {
                        const float r = fminf(fmaxf(roundf(xs[j] / d), -8), 7) * d - xs[j], g = dec[t][j] - xs[j];
                        p += r * r; e += g * g;
                    }
                    worse += e > p * 1.0001;
                    se += e; sp += p;
                }
            }
            double ea = 0, *s = malloc(n_sel * sizeof(double));
            for (int h = 0; h < NH; h++) {
                const int off = h * NKV / NH * HD;
                double m = -1e300, l = 0;
                for (uint32_t i = 0; i < n_sel; i++) {
                    const float *k = dec[0] + (size_t)((uint32_t *)sel.contents)[i] * KVD + off;
                    s[i] = 0;
                    for (int d = 0; d < HD; d++) s[i] += ((float *)qb.contents)[h * HD + d] * (double)k[d];
                    s[i] /= 16; m = fmax(m, s[i]);
                }
                for (uint32_t i = 0; i < n_sel; i++) l += s[i] = exp(s[i] - m);
                for (int d = 0; d < HD; d++) {
                    double r = 0;
                    for (uint32_t i = 0; i < n_sel; i++) r += s[i] / l * dec[1][(size_t)((uint32_t *)sel.contents)[i] * KVD + off + d];
                    ea = fmax(ea, fabs(r - ((float *)out.contents)[h * HD + d]));
                }
            }
            const int ok = (fmt == 1 ? worse == 0 : eq <= 0.57) && el < 1e-6 && ea < 1e-4;
            printf("fmt %u: store error %.3f steps, load vs bytes %.1e, attention %.1e  %s\n", fmt, eq, el, ea, ok ? "ok" : "BAD");
            if (fmt == 1) printf("       rms error %.3f of the plain rule's, %d blocks worse\n", sqrt(se / sp), worse);
            bad += !ok;
            free(s); free(dec[0]); free(dec[1]);
        }
        return bad != 0;
    }
}
