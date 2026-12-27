// The 8-bit matrix product on random data: speed at the engine's layout, and the largest error
// against the CPU. GPU, no model file.
//   bench_dot FILE.metal KERNEL WANT THREADS ROWS TOKENS [n_in n_out T]...
// KERNEL makes ROWS x TOKENS outputs a group of THREADS and holds WANT multiply-adds, which
// src/dotpatch.c turns into dot products (0: any number is printed as a mistake).
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <math.h>
#include "dotmake.h"
#include "dotpatch.h"
typedef struct { uint32_t n_in, n_out, T, row, srow, y_stride, gather, pad; } dot_args;

static id<MTLBuffer> up(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLBuffer> h) {   // private, as in the engine
    id<MTLBuffer> g = [d newBufferWithLength:h.length options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromBuffer:h sourceOffset:0 toBuffer:g destinationOffset:0 size:h.length];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return g;
}

static double g_mhz, g_watt;
static uint32_t g_n;
static void sample(void) {   // the driver renews these about every second; the integrated GPU has none
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS) return;
    for (io_object_t o; (o = IOIteratorNext(it)); IOObjectRelease(o)) {
        NSDictionary *s = CFBridgingRelease(IORegistryEntryCreateCFProperty(o, CFSTR("PerformanceStatistics"), NULL, 0));
        if (s[@"Core Clock(MHz)"] == nil) continue;
        g_mhz += [s[@"Core Clock(MHz)"] doubleValue]; g_watt += [s[@"Total Power(W)"] doubleValue]; g_n++;
    }
    IOObjectRelease(it);
}

int main(int c, char **v) { @autoreleasepool {
    if (c < 7) { fprintf(stderr, "usage: bench_dot FILE.metal KERNEL WANT THREADS ROWS TOKENS [n_in n_out T]...\n"); return 2; }
    id<MTLDevice> d = nil;
    for (id<MTLDevice> x in MTLCopyAllDevices()) if (!x.isLowPower) d = x;
    if (d == nil) return 77;
    NSError *e = nil;
    MTLCompileOptions *op = [MTLCompileOptions new];
    op.fastMathEnabled = NO;
    id<MTLLibrary> l = [d newLibraryWithSource:[NSString stringWithContentsOfFile:@(v[1]) encoding:NSUTF8StringEncoding error:NULL] options:op error:&e];
    if (l == nil) { printf("%s\n", e.description.UTF8String); return 1; }
    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [l newFunctionWithName:@(v[2])];
    if (pd.computeFunction == nil) { printf("no kernel %s\n", v[2]); return 1; }
    NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"bench-dot-%@", [NSUUID UUID].UUIDString]]];
    id<MTLBinaryArchive> a = [d newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&e];
    if (![a addComputePipelineFunctionsWithDescriptor:pd error:&e] || ![a serializeToURL:url error:&e]) { printf("%s\n", e.description.UTF8String); return 1; }
    NSMutableData *code = [NSMutableData dataWithContentsOfURL:url];
    if (getenv("KEEP")) [code writeToFile:@(getenv("KEEP")) atomically:YES];
    char why[160] = "";
    const bool ok = sg_dot_patch(code.mutableBytes, code.length, (uint32_t)atoi(v[3]), 0, why, sizeof(why));
    if (ok) [code writeToURL:url atomically:YES];
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    bd.url = url;
    a = ok ? [d newBinaryArchiveWithDescriptor:bd error:&e] : nil;
    unlink(url.fileSystemRepresentation);
    if (a == nil) { printf("%s: not patched: %s\n", v[2], why); return 1; }
    pd.binaryArchives = @[ a ];
    id<MTLComputePipelineState> p = [d newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e];
    if (p == nil) { printf("%s\n", e.description.UTF8String); return 1; }
    if (getenv("SHOW")) printf("%s: %zu lanes, up to %zu threads\n", v[2], p.threadExecutionWidth, p.maxTotalThreadsPerThreadgroup);
    const uint32_t nt = (uint32_t)atoi(v[4]), R = (uint32_t)atoi(v[5]), K = (uint32_t)atoi(v[6]);
    static const uint32_t def[] = { 2560, 9728, 512, 2048, 2048, 2048, 512, 2048, 256 };
    const uint32_t n_dim = c > 7 ? (uint32_t)(c - 7) / 3 : 3;
    id<MTLCommandQueue> q = [d newCommandQueue];
    int bad = 0;
    for (uint32_t s = 0; s < n_dim; s++) {
        uint32_t D[3];
        for (int i = 0; i < 3; i++) D[i] = c > 7 ? (uint32_t)atoi(v[7 + 3 * s + i]) : def[3 * s + i];
        const uint32_t ni = D[0], no = D[1], T = D[2], nb = ni / 32;
        const dot_args A = { ni, no, T, ni + 32, nb + 12, no, 0, 0 };
        id<MTLBuffer> h[4], g[4];
        const size_t ln[4] = { (size_t)A.row * sg_dot_rows(no), (size_t)A.row * sg_dot_rows(T), (size_t)A.srow * sg_dot_rows(no) * 4, (size_t)A.srow * sg_dot_rows(T) * 4 };
        for (int i = 0; i < 4; i++) {
            h[i] = [d newBufferWithLength:ln[i] options:0];
            if (i < 2) { int8_t *b = h[i].contents; arc4random_buf(b, ln[i]); for (size_t k = 0; k < ln[i]; k++) if (b[k] == -128) b[k] = 127; }
            else for (size_t k = 0; k < ln[i] / 4; k++) ((float *)h[i].contents)[k] = sg_dot_even((float)(1 + arc4random() % 1000) * 1e-5f);
            g[i] = up(d, q, h[i]);
        }
        id<MTLBuffer> y = [d newBufferWithLength:(size_t)no * T * 4 options:MTLResourceStorageModePrivate], ys = [d newBufferWithLength:y.length options:0];
        const double work = (double)ni * no * T;
        const int n = (int)fmax(1, 1.5e11 / work);   // bursts of 30 ms: shorter ones run at a lower clock
        const MTLSize groups = MTLSizeMake((no + R - 1) / R, (T + K - 1) / K, 1);
        const double sec = getenv("SECS") ? atof(getenv("SECS")) : 1.5;
        double all = 0; uint32_t runs = 0;
        g_mhz = g_watt = 0; g_n = 0;
        for (const double t0 = CFAbsoluteTimeGetCurrent(); CFAbsoluteTimeGetCurrent() - t0 < sec; ) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setBuffer:g[0] offset:0 atIndex:0]; [en setBuffer:g[1] offset:0 atIndex:1]; [en setBuffer:y offset:0 atIndex:2];
            [en setBytes:&A length:sizeof(A) atIndex:3]; [en setBuffer:g[2] offset:0 atIndex:4]; [en setBuffer:g[3] offset:0 atIndex:5];
            for (int i = 0; i < n; i++) [en dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
            [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { printf("%s\n", cb.error.description.UTF8String); return 1; }
            if (CFAbsoluteTimeGetCurrent() - t0 < sec * 0.4) continue;   // the clock settles first
            sample();
            all += (cb.GPUEndTime - cb.GPUStartTime) / n; runs++;
        }
        const double rate = work * runs / all, mhz = g_mhz / g_n;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromBuffer:y sourceOffset:0 toBuffer:ys destinationOffset:0 size:y.length];
        [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double er = 0, mx = 0;
        const int8_t *W = h[0].contents, *X = h[1].contents;
        const float *sw = h[2].contents, *sx = h[3].contents, *Y = ys.contents;
        for (uint32_t i = 0; i < 4096; i++) {
            const size_t t = i * 977u % T, o = i * 3571u % no;
            double f = 0;
            for (uint32_t b = 0; b < nb; b++) {
                int m = 0;
                for (int k = 0; k < 32; k++) m += W[sg_dot_at(A.row, o, b, k)] * X[sg_dot_at(A.row, t, b, k)];
                f += (double)m * sw[sg_dot_scale(A.srow, o, b)] * sx[sg_dot_scale(A.srow, t, b)];
            }
            if (getenv("SHOW") && i < 24) printf("token %4zu row %4zu: %g, should be %g\n", t, o, (double)Y[t * no + o], f);
            er = fmax(er, fabs(Y[t * no + o] - f)); mx = fmax(mx, fabs(f));
        }
        const bool right = er < 1e-4 * mx;
        bad |= !right;
        printf("%-10s %5u x %5u x %4u  %5.2f TMAC/s at %4.0f MHz %3.0f W = %4.0f a clock  %s\n", v[2], ni, no, T, rate / 1e12, mhz, g_watt / g_n, rate / mhz / 1e6, right ? "right" : "WRONG RESULTS");
    }
    return bad;
} }
