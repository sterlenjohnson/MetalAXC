// Watts of the card by kind of work: arithmetic, its own memory, PCIe, waiting. GPU, no model file.
//   bench_joule [SECONDS a kind, default 6]
// Joules a unit are given over the idle draw, and with it. bench_dot has the 8-bit product (SECS=6).
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>

// the last line of f16 and f32 uses every lane: the compiler drops what is not used
static NSString *const src = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void f16(device half4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"    half4 a = half4(i & 7, i & 3, i >> 3 & 7, i >> 5 & 7), b = a + 1.0h, c = a + 2.0h, d = a + 3.0h; const half4 m = half4(0.5h), k = half4(0.25h);\n"
"    for (int n = 0; n < 1024; n++) { a = fma(a, m, k); b = fma(b, m, k); c = fma(c, m, k); d = fma(d, m, k); }\n"
"    a = a * b + c * d; if (a.x + a.y + a.z + a.w > 1000) y[i] = a; }\n"
"kernel void f32(device float4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"    float4 a = float4(i & 7, i & 3, i >> 3 & 7, i >> 5 & 7), b = a + 1.0f, c = a + 2.0f, d = a + 3.0f; const float4 m = float4(0.5f), k = float4(0.25f);\n"
"    for (int n = 0; n < 1024; n++) { a = fma(a, m, k); b = fma(b, m, k); c = fma(c, m, k); d = fma(d, m, k); }\n"
"    a = a * b + c * d; if (a.x + a.y + a.z + a.w > 1000) y[i] = a; }\n"
"kernel void one(device float4 *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"    float a = i; for (int n = 0; n < 20000000; n++) a = fma(a, 0.5f, 0.25f); if (a > 1000) y[i] = a; }\n"
"kernel void rd(device const uint4 *x [[buffer(0)]], device uint4 *y [[buffer(1)]], uint i [[thread_position_in_grid]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {\n"
"    uint4 s = 0; for (uint n = 0; n < 64; n++) s ^= x[g * 4096 + n * 64 + t]; if (all(s == uint4(1, 2, 3, 4))) y[i] = s; }\n";

static double g_mhz, g_watt, g_c;
static uint32_t g_n;
static void sample(void) {
    io_iterator_t it;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS) return;
    for (io_object_t o; (o = IOIteratorNext(it)); IOObjectRelease(o)) {
        NSDictionary *s = CFBridgingRelease(IORegistryEntryCreateCFProperty(o, CFSTR("PerformanceStatistics"), NULL, 0));
        if (s[@"Core Clock(MHz)"] == nil) continue;
        g_mhz += [s[@"Core Clock(MHz)"] doubleValue]; g_watt += [s[@"Total Power(W)"] doubleValue]; g_c = [s[@"Temperature(C)"] doubleValue]; g_n++;
    }
    IOObjectRelease(it);
}

int main(int argc, char **argv) { @autoreleasepool {
    const double sec = argc > 1 ? atof(argv[1]) : 6;
    id<MTLDevice> d = nil;
    for (id<MTLDevice> x in MTLCopyAllDevices()) if (!x.isLowPower) d = x;
    if (d == nil) return 77;
    NSError *e = nil;
    MTLCompileOptions *op = [MTLCompileOptions new];
    op.fastMathEnabled = NO;
    id<MTLLibrary> l = [d newLibraryWithSource:src options:op error:&e];
    if (l == nil) { printf("%s\n", e.description.UTF8String); return 1; }
    id<MTLCommandQueue> q = [d newCommandQueue];
    const size_t MB = 1 << 20, size = 512 * MB;
    id<MTLBuffer> host = [d newBufferWithLength:size options:MTLResourceStorageModeShared];   // system memory, read over PCIe
    memset(host.contents, 0x5a, size);
    id<MTLBuffer> card = [d newBufferWithLength:size options:MTLResourceStorageModePrivate], to = [d newBufferWithLength:size options:MTLResourceStorageModePrivate];
    id<MTLSharedEvent> ev = [d newSharedEvent];
    static const struct { const char *name, *fn, *unit; double per; uint32_t n; int src; } K[] = {   // per: units a dispatch; src 0 card, 1 host, 2 copy, 3 idle, 4 card held by an event, 5 a single group
        { "idle", NULL, "s", 0, 0, 3 }, { "card waiting inside a command buffer", NULL, "s", 0, 0, 4 },
        { "one thread group busy", "one", "s", 0, 1, 5 },
        { "fp32 multiply-adds, registers", "f32", "TMAC", (1 << 20) * 16384e-12, 1, 0 }, { "fp16 multiply-adds, registers", "f16", "TMAC", (1 << 20) * 16384e-12, 2, 0 },
        { "read the card's memory", "rd", "GB", 0.536870912, 20, 0 }, { "read system memory over PCIe", "rd", "GB", 0.536870912, 1, 1 },
        { "copy system memory to the card", NULL, "GB", 0.536870912, 1, 2 } };
    double idle = 0;
    uint64_t tick = 0;
    for (size_t k = 0; k < sizeof(K) / sizeof(K[0]); k++) {
        id<MTLComputePipelineState> p = K[k].fn ? [d newComputePipelineStateWithFunction:[l newFunctionWithName:@(K[k].fn)] error:&e] : nil;
        if (K[k].fn && p == nil) { printf("%s\n", e.description.UTF8String); return 1; }
        g_mhz = g_watt = 0; g_n = 0;
        double units = 0, busy = 0, last = 0;
        const double t0 = CFAbsoluteTimeGetCurrent();
        for (double t; (t = CFAbsoluteTimeGetCurrent() - t0) < sec; ) {
            const bool on = t > sec * 0.5;   // the driver's watts are about a second behind
            if (on && t - last > 0.25) { sample(); last = t; }
            if (K[k].src == 3) { [NSThread sleepForTimeInterval:0.05]; continue; }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (K[k].src == 4) {
                [cb encodeWaitForEvent:ev value:++tick]; [cb commit];
                [NSThread sleepForTimeInterval:0.05]; ev.signaledValue = tick; [cb waitUntilCompleted]; continue;
            }
            if (K[k].src == 2) {
                id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
                [b copyFromBuffer:host sourceOffset:0 toBuffer:to destinationOffset:0 size:size]; [b endEncoding];
            } else {
                id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
                [c setComputePipelineState:p]; [c setBuffer:K[k].src ? host : card offset:0 atIndex:0]; [c setBuffer:to offset:0 atIndex:1];
                for (uint32_t i = 0; i < K[k].n; i++) [c dispatchThreads:MTLSizeMake(K[k].src == 5 ? 64 : K[k].unit[0] == 'G' ? size / 1024 : 1 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [c endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { printf("%s\n", cb.error.description.UTF8String); return 1; }
            if (on) { units += K[k].per * K[k].n; busy += CFAbsoluteTimeGetCurrent() - t0 - t; }
        }
        const double w = g_n ? g_watt / g_n : 0;
        if (K[k].src == 3) idle = w;
        printf("%-38s %3.0f W %5.0f MHz %3.0f C", K[k].name, w, g_n ? g_mhz / g_n : 0, g_c);
        const double peak = K[k].unit[0] != 'T' ? 0 : 2560e6 * (K[k].n == 2 ? 2 : 1) * (g_mhz / g_n) / 1e12;   // lanes a clock, fp16 packs two
        if (peak > 0 && units / busy > 1.05 * peak) { printf("  %.2f TMAC/s is over the peak of %.2f: the compiler left work out\n", units / busy, peak); return 1; }
        if (units > 0) printf("  %8.2f %s/s  %7.3f J a %s over idle, %7.3f in all", units / busy, K[k].unit, (w - idle) * busy / units, K[k].unit, w * busy / units);
        printf("\n"); fflush(stdout);
    }
    return 0;
} }
