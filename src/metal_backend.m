// Metal host shim: device selection, metallib loading, and the M4 kernel test.
//
// The kernels are validated on real GGUF tensor slices (odd block indices
// included) against the CPU oracle, not on synthetic data:
//   dequant_to_f32: bit-exact vs sg_dequant_row
//   matvec:         cosine >= 0.999999, max|d| <= 1e-4 * max(1, max|y|)
// Cosine alone is not enough: a missed 0.5f/0.25f scale still gives cos 1.0,
// so the absolute and relative errors are asserted too.

#include <fcntl.h>
#include <mach/mach_time.h>
#include <immintrin.h>
#include <os/lock.h>
#include <stdatomic.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "pace.h"
#include "see.h"
#include "serve_io.h"
#include "metal_backend.h"
#include "tokenizer.h"
#include "gx_format.h"
#include "cpu.h"
#include "cpu_budget.h"
#include "cpu_expert.h"
#include "dequant.h"
#include "dflash.h"
#include "dattn.h"
#include "dotmake.h"
#include "forward.h"
#include "gguf.h"
#include "slab.h"
#include "stream.h"
#include <sys/sysctl.h>
#include "ple_cache.h"
#include "metal_prof.h"

#include <libgen.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

#include "msl_source.h"   // generated: the MSL source with quant_tables.h inlined

static id<MTLDevice> pick_device(void) {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    for (id<MTLDevice> d in devs) {
        if (d.isLowPower || d.hasUnifiedMemory) continue;   // the discrete 5600M, never the UHD 630
        if ([d.name rangeOfString:@"5600M"].location == NSNotFound)
            fprintf(stderr, "metalaxc: %s is not tested, only the Radeon Pro 5600M is. Check the answers.\n", d.name.UTF8String);
        return d;
    }
    fprintf(stderr, "metalaxc: no discrete AMD GPU found, MetalAXC cannot run on this Mac\n");
    exit(1);
}

static id<MTLLibrary> load_library(id<MTLDevice> dev, NSError **err) {
    char exe[PATH_MAX];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) == 0) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s", exe);
        char lib[PATH_MAX];
        snprintf(lib, sizeof(lib), "%s/metalaxc.metallib", dirname(dir));   // next to the binary, not cwd
        if (access(lib, R_OK) == 0) {
            return [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:lib]]
                                    error:err];
        }
    }
    // no precompiled library: compile the embedded source at runtime, with
    // fast-math disabled exactly as the offline flags would
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.fastMathEnabled = NO;
    return [dev newLibraryWithSource:[NSString stringWithUTF8String:SG_MSL_SOURCE]
                             options:opts
                               error:err];
}

static float frand(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)(*s >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
}

static const sg_gguf_tensor_info *find_type(const sg_gguf *g, uint32_t type, uint32_t min_dims) {
    for (uint64_t i = 0; i < sg_gguf_n_tensors(g); i++) {
        const sg_gguf_tensor_info *t = sg_gguf_tensor_at(g, i);
        if (t->type == type && t->n_dims >= min_dims) {
            return t;
        }
    }
    return NULL;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                            NSString *fn, NSError **err) {
    // Function constant 0 (mv_scalar): SG_MV_SCALAR=1 keeps the per-element
    // matvec decoders instead of the vectorized Q6_K / IQ2 ones.
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    bool scalar = getenv("SG_MV_SCALAR") != NULL;
    [cv setConstantValue:&scalar type:MTLDataTypeBool atIndex:0];
    bool q5a = getenv("SG_Q5A") == NULL || atoi(getenv("SG_Q5A")) != 0;
    [cv setConstantValue:&q5a type:MTLDataTypeBool atIndex:2];
    bool skipc = getenv("SG_SKIP_COLD") != NULL;
    [cv setConstantValue:&skipc type:MTLDataTypeBool atIndex:3];
    // SG_XR_STAGE=0: cold expert rows are read in the computing loop (one
    // dependent PCIe round trip per block) instead of staged in one burst
    bool stage = getenv("SG_XR_STAGE") == NULL || atoi(getenv("SG_XR_STAGE")) != 0;
    [cv setConstantValue:&stage type:MTLDataTypeBool atIndex:4];
    uint32_t mmexp = getenv("SG_MM_EXP") ? (uint32_t)atoi(getenv("SG_MM_EXP")) : 0;   // timing experiments
    [cv setConstantValue:&mmexp type:MTLDataTypeUInt atIndex:5];
    id<MTLFunction> f = [lib newFunctionWithName:fn constantValues:cv error:err];
    id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:err] : nil;
    sg_prof_name(ps, fn.UTF8String);
    return ps;
}

// matvec_r with mvr_n (function constant 1) rows per simdgroup.
static id<MTLComputePipelineState> pipeline_r(id<MTLDevice> dev, id<MTLLibrary> lib,
                                              NSString *fn, uint32_t rows, NSError **err) {
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    bool scalar = getenv("SG_MV_SCALAR") != NULL;
    [cv setConstantValue:&scalar type:MTLDataTypeBool atIndex:0];
    [cv setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
    id<MTLFunction> f = [lib newFunctionWithName:fn constantValues:cv error:err];
    id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:err] : nil;
    char nm[64];
    snprintf(nm, sizeof(nm), "%s%u", fn.UTF8String, rows);
    sg_prof_name(ps, nm);
    return ps;
}

// ---- HBM residency / bandwidth probe -------------------------------------

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double median_of(double *v, int n) {
    for (int i = 1; i < n; i++) {
        const double t = v[i];
        int j = i;
        while (j > 0 && v[j - 1] > t) { v[j] = v[j - 1]; j--; }
        v[j] = t;
    }
    return v[n / 2];
}

static void vm_stat_lines(const char *tag) {
    FILE *p = popen("/usr/bin/vm_stat", "r");
    if (p == NULL) return;
    printf("%s:\n", tag);
    char line[256];
    while (fgets(line, sizeof(line), p) != NULL) {
        if (strstr(line, "Swapouts") || strstr(line, "Pageouts") ||
            strstr(line, "compressor") || strstr(line, "Pages wired")) {
            printf("  %s", line);
        }
    }
    pclose(p);
}

#define BW_STRIDE 32768u
#define BW_WARMUP 2
#define BW_REPS   7

static double time_sum(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                       id<MTLBuffer> src, id<MTLBuffer> out, uint32_t n, uint64_t offset) {
    double times[BW_REPS];
    for (int r = -BW_WARMUP; r < BW_REPS; r++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:src offset:(NSUInteger)offset atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            const uint32_t stride = BW_STRIDE;
            [enc setBytes:&stride length:sizeof(stride) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(BW_STRIDE / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            const double t0 = now_s();
            [cb commit];
            [cb waitUntilCompleted];
            const double t1 = now_s();
            if (r >= 0) times[r] = t1 - t0;
        }
    }
    return median_of(times, BW_REPS);
}

static double time_copy(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                        id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n, uint64_t offset) {
    double times[BW_REPS];
    for (int r = -BW_WARMUP; r < BW_REPS; r++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:src offset:(NSUInteger)offset atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            const double t0 = now_s();
            [cb commit];
            [cb waitUntilCompleted];
            const double t1 = now_s();
            if (r >= 0) times[r] = t1 - t0;
        }
    }
    return median_of(times, BW_REPS);
}

int sg_metal_bw(double vram_gib, double host_gib) {
    @autoreleasepool {
        NSError *err = nil;
        id<MTLDevice> dev = pick_device();
        if (dev == nil) {
            printf("no Metal device\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLLibrary> lib = load_library(dev, &err);
        id<MTLComputePipelineState> fill_ps = pipeline(dev, lib, @"fill_f4", &err);
        id<MTLComputePipelineState> sum_ps  = pipeline(dev, lib, @"sum_f4", &err);
        id<MTLComputePipelineState> copy_ps = pipeline(dev, lib, @"copy_f4", &err);
        if (fill_ps == nil || sum_ps == nil || copy_ps == nil) {
            printf("pipeline failed: %s\n", [[err description] UTF8String]);
            return 1;
        }

        const size_t SLAB_MAX = 3ull << 30;   // under maxBufferLength (3.5 GiB)
        const size_t REGION = 128ull << 20;
        const uint32_t n_f4 = (uint32_t)(REGION / 16);

        printf("device: %s\n", [[dev name] UTF8String]);
        printf("currentAllocatedSize before: %.2f GiB\n",
               (double)dev.currentAllocatedSize / (1024.0 * 1024.0 * 1024.0));

        // VRAM slabs: split the target across buffers under maxBufferLength
        enum { MAX_SLABS = 8 };
        id<MTLBuffer> slabs[MAX_SLABS] = {nil};
        size_t slab_len[MAX_SLABS] = {0};
        uint32_t n_slabs = 0;
        size_t vram_left = (size_t)(vram_gib * (double)(1ull << 30));
        while (vram_left > 0 && n_slabs < MAX_SLABS) {
            const size_t sz = vram_left > SLAB_MAX ? SLAB_MAX : vram_left;
            id<MTLBuffer> b = [dev newBufferWithLength:sz
                                              options:MTLResourceStorageModePrivate |
                                                      MTLResourceHazardTrackingModeUntracked];
            if (b == nil) break;
            slabs[n_slabs] = b;
            slab_len[n_slabs] = sz;
            vram_left -= sz;
            n_slabs++;
        }
        id<MTLBuffer> dst = [dev newBufferWithLength:REGION
                                            options:MTLResourceStorageModePrivate |
                                                    MTLResourceHazardTrackingModeUntracked];
        id<MTLBuffer> out = [dev newBufferWithLength:BW_STRIDE * sizeof(float)
                                             options:MTLResourceStorageModeShared];
        if (n_slabs == 0 || dst == nil || out == nil) {
            printf("buffer allocation failed\n");
            return 1;
        }
        size_t vram_total = 0;
        for (uint32_t i = 0; i < n_slabs; i++) vram_total += slab_len[i];
        printf("vram slabs: %u buffers, %.2f GiB total\n", n_slabs,
               (double)vram_total / (1024.0 * 1024.0 * 1024.0));

        // host pool, kept alive simultaneously with the VRAM slab
        enum { MAX_WIRED = 40 };   // 40 x 256 MiB = 10 GiB
        void *wired[MAX_WIRED] = {0};
        const uint32_t want_wired = (uint32_t)(host_gib * 4.0);
        uint32_t n_wired = 0;
        for (; n_wired < want_wired && n_wired < MAX_WIRED; n_wired++) {
            void *p = NULL;
            if (posix_memalign(&p, 4096, 256ull << 20) != 0 || p == NULL) break;
            memset(p, 1, 256ull << 20);
            if (mlock(p, 256ull << 20) != 0) { free(p); break; }
            wired[n_wired] = p;
        }
        id<MTLBuffer> hostbuf = n_wired > 0
            ? [dev newBufferWithBytesNoCopy:wired[0] length:256ull << 20
                                    options:MTLResourceStorageModeShared deallocator:nil]
            : nil;
        printf("host pool held: %u x 256 MiB wired (%.1f GiB), noCopy buffer %s\n",
               n_wired, (double)n_wired / 4.0, hostbuf != nil ? "ok" : "n/a");

        // pre-touch every page of every private slab so lazy paging can't fake residency
        for (uint32_t sb = 0; sb < n_slabs; sb++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:fill_ps];
            [enc setBuffer:slabs[sb] offset:0 atIndex:0];
            for (uint64_t done = 0; done < slab_len[sb]; ) {
                const uint32_t n = (uint32_t)(((slab_len[sb] - done) / 16) > 0x40000000ull
                                             ? 0x40000000ull : (slab_len[sb] - done) / 16);
                [enc setBytes:&n length:sizeof(n) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                done += (uint64_t)n * 16;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        vm_stat_lines("vm_stat before");

        // read the head and tail of the LAST slab: the tail is the page most
        // likely to have been pushed out if the footprint does not fit
        id<MTLBuffer> last = slabs[n_slabs - 1];
        const size_t last_len = slab_len[n_slabs - 1];
        struct { const char *name; id<MTLBuffer> buf; uint64_t off; } CASES[] = {
            { "head",   slabs[0], 0 },
            { "tail",   last,     last_len - REGION },
            { "offset", last,     4096 },          // 256-byte aligned, non-zero
        };
        double tail_read = 0.0;
        for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) {
            const double t_read = time_sum(q, sum_ps, CASES[i].buf, out, n_f4, CASES[i].off);
            const double t_copy = time_copy(q, copy_ps, CASES[i].buf, dst, n_f4, CASES[i].off);
            const double read_gbs = (double)REGION / t_read / 1e9;
            const double copy_gbs = 2.0 * (double)REGION / t_copy / 1e9;
            if (strcmp(CASES[i].name, "tail") == 0) tail_read = read_gbs;
            printf("%-6s @ %6.3f GiB: read %.1f GB/s, copy %.1f GB/s (r+w)\n",
                   CASES[i].name, (double)CASES[i].off / (1024.0 * 1024.0 * 1024.0),
                   read_gbs, copy_gbs);
        }

        vm_stat_lines("vm_stat after");
        printf("currentAllocatedSize after:  %.2f GiB\n",
               (double)dev.currentAllocatedSize / (1024.0 * 1024.0 * 1024.0));

        // keep the host pool alive until after the measurements
        for (uint32_t i = 0; i < n_wired; i++) {
            munlock(wired[i], 256ull << 20);
            free(wired[i]);
        }
        return tail_read >= 200.0 ? 0 : 1;   // HBM-class vs PCIe (~6.9 GB/s)
    }
}

// ---- dual-queue overlap probe -------------------------------------------

static double time_block(int reps, void (^body)(void)) {
    double times[BW_REPS];
    for (int r = -BW_WARMUP; r < BW_REPS; r++) {
        @autoreleasepool {
            const double t0 = now_s();
            body();
            const double t1 = now_s();
            if (r >= 0) times[r] = t1 - t0;
        }
    }
    return median_of(times, BW_REPS);
}

int sg_metal_overlap(void) {
    @autoreleasepool {
        NSError *err = nil;
        id<MTLDevice> dev = pick_device();
        if (dev == nil) {
            printf("no Metal device\n");
            return 1;
        }
        id<MTLCommandQueue> qc = [dev newCommandQueue];   // compute
        id<MTLCommandQueue> qb = [dev newCommandQueue];   // blit / SDMA
        id<MTLLibrary> lib = load_library(dev, &err);
        id<MTLComputePipelineState> sum_ps = pipeline(dev, lib, @"sum_f4", &err);
        if (sum_ps == nil) {
            printf("pipeline failed: %s\n", [[err description] UTF8String]);
            return 1;
        }

        const size_t N  = 128ull << 20;
        const size_t N1 = 1ull << 20;
        const uint32_t n_f4  = (uint32_t)(N / 16);
        const uint32_t n1_f4 = (uint32_t)(N1 / 16);
        const uint32_t stride = BW_STRIDE;

        // blit source: wired no-copy host memory, not a fresh shared buffer
        void *hp = NULL;
        if (posix_memalign(&hp, 4096, N) != 0 || hp == NULL) {
            printf("host allocation failed\n");
            return 1;
        }
        memset(hp, 1, N);
        if (mlock(hp, N) != 0) {
            printf("mlock failed\n");
            return 1;
        }
        id<MTLBuffer> host = [dev newBufferWithBytesNoCopy:hp length:N
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        id<MTLBuffer> vram = [dev newBufferWithLength:N options:MTLResourceStorageModePrivate];
        id<MTLBuffer> comp = [dev newBufferWithLength:N options:MTLResourceStorageModePrivate];
        id<MTLBuffer> out  = [dev newBufferWithLength:BW_STRIDE * sizeof(float)
                                             options:MTLResourceStorageModeShared];
        id<MTLEvent> ev = [dev newEvent];
        if (host == nil || vram == nil || comp == nil || out == nil || ev == nil) {
            printf("buffer allocation failed\n");
            return 1;
        }
        {
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:comp destinationOffset:0 size:N];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        void (^enc_sum)(id<MTLComputeCommandEncoder>, id<MTLBuffer>, uint32_t, int) =
            ^(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint32_t n, int reps) {
                [enc setComputePipelineState:sum_ps];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                [enc setBytes:&n length:sizeof(n) atIndex:2];
                [enc setBytes:&stride length:sizeof(stride) atIndex:3];
                for (int i = 0; i < reps; i++) {
                    [enc dispatchThreadgroups:MTLSizeMake(BW_STRIDE / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };
        // coarse cases keep compute and blit comparable in duration (~18 ms)
        const int C_REPS = 30;

        printf("device: %s\n", [[dev name] UTF8String]);
        printf("coarse (%zu MiB), wired H2D source, disjoint compute buffer\n", N >> 20);

        const double t_blit = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        const double t_d2h = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:vram sourceOffset:0 toBuffer:host destinationOffset:0 size:N];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        // H2D and D2H at the same time: serialized or full duplex? Disjoint
        // host and device ranges so neither direction aliases the other.
        void *hp2 = NULL;
        id<MTLBuffer> vram2 = [dev newBufferWithLength:N options:MTLResourceStorageModePrivate];
        if (posix_memalign(&hp2, 4096, N) != 0 || hp2 == NULL || vram2 == nil) {
            printf("duplex buffers failed\n");
            return 1;
        }
        memset(hp2, 2, N);
        mlock(hp2, N);
        id<MTLBuffer> host2 = [dev newBufferWithBytesNoCopy:hp2 length:N
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
        const double t_dup_serial = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb = [qb commandBuffer];
            be = [cb blitCommandEncoder];
            [be copyFromBuffer:vram2 sourceOffset:0 toBuffer:host2 destinationOffset:0 size:N];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        const double t_dup_1q = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be copyFromBuffer:vram2 sourceOffset:0 toBuffer:host2 destinationOffset:0 size:N];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        const double t_dup_2q = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb1 = [qb commandBuffer];
            id<MTLCommandBuffer> cb2 = [qc commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            id<MTLBlitCommandEncoder> be2 = [cb2 blitCommandEncoder];
            [be2 copyFromBuffer:vram2 sourceOffset:0 toBuffer:host2 destinationOffset:0 size:N];
            [be2 endEncoding];
            [cb1 commit];
            [cb2 commit];
            [cb1 waitUntilCompleted];
            [cb2 waitUntilCompleted];
        });
        // 8 x 1 MiB each way: does overlap survive descriptor overhead at the
        // per-layer miss granularity the engine actually uses?
        const double t_fine_serial = time_block(BW_REPS, ^{
            for (int i = 0; i < 8; i++) {
                id<MTLCommandBuffer> cb = [qb commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:host sourceOffset:(NSUInteger)i * N1
                        toBuffer:vram destinationOffset:(NSUInteger)i * N1 size:N1];
                [be endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            for (int i = 0; i < 8; i++) {
                id<MTLCommandBuffer> cb = [qb commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:vram2 sourceOffset:(NSUInteger)i * N1
                        toBuffer:host2 destinationOffset:(NSUInteger)i * N1 size:N1];
                [be endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        });
        const double t_fine_duplex = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (int i = 0; i < 8; i++) {
                [be copyFromBuffer:host sourceOffset:(NSUInteger)i * N1
                        toBuffer:vram destinationOffset:(NSUInteger)i * N1 size:N1];
            }
            for (int i = 0; i < 8; i++) {
                [be copyFromBuffer:vram2 sourceOffset:(NSUInteger)i * N1
                        toBuffer:host2 destinationOffset:(NSUInteger)i * N1 size:N1];
            }
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        printf("    fine 8x1 MiB serial %6.3f ms, one encoder %6.3f ms (overlap %.0f%%)\n",
               t_fine_serial * 1e3, t_fine_duplex * 1e3,
               100.0 * (1.0 - t_fine_duplex / t_fine_serial));

        const double t_h2d_alone = t_blit, t_d2h_alone = t_d2h;
        printf("  H2D+D2H duplex\n");
        printf("    serial two waits    %7.1f ms  (sum %.1f ms)\n",
               t_dup_serial * 1e3, (t_h2d_alone + t_d2h_alone) * 1e3);
        printf("    one encoder         %7.1f ms  (overlap %.0f%%)\n", t_dup_1q * 1e3,
               100.0 * (1.0 - t_dup_1q / (t_h2d_alone + t_d2h_alone)));
        printf("    two queues          %7.1f ms  (overlap %.0f%%)\n", t_dup_2q * 1e3,
               100.0 * (1.0 - t_dup_2q / (t_h2d_alone + t_d2h_alone)));

        const double t_comp = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qc commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_sum(enc, comp, n_f4, C_REPS);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        const double t_serial = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_sum(enc, comp, n_f4, C_REPS);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        const double t_dual_bf = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb1 = [qb commandBuffer];
            id<MTLCommandBuffer> cb2 = [qc commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            enc_sum(enc, comp, n_f4, C_REPS);
            [enc endEncoding];
            [cb1 commit];
            [cb2 commit];          // both committed before either is waited on
            [cb1 waitUntilCompleted];
            [cb2 waitUntilCompleted];
        });
        const double t_dual_cf = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb1 = [qb commandBuffer];
            id<MTLCommandBuffer> cb2 = [qc commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            enc_sum(enc, comp, n_f4, C_REPS);
            [enc endEncoding];
            [cb2 commit];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            [cb2 waitUntilCompleted];
        });
        // dependent: compute reads the blit destination and waits on the event
        const double t_dual_dep = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb1 = [qb commandBuffer];
            id<MTLCommandBuffer> cb2 = [qc commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
            [be copyFromBuffer:host sourceOffset:0 toBuffer:vram destinationOffset:0 size:N];
            [be endEncoding];
            [cb1 encodeSignalEvent:ev value:1];
            [cb2 encodeWaitForEvent:ev value:1];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            enc_sum(enc, vram, n_f4, C_REPS);
            [enc endEncoding];
            [cb1 commit];
            [cb2 commit];
            [cb1 waitUntilCompleted];
            [cb2 waitUntilCompleted];
        });

        printf("  blit H2D alone        %7.1f ms  (%5.1f GB/s)\n", t_blit * 1e3, (double)N / t_blit / 1e9);
        printf("  blit D2H alone        %7.1f ms  (%5.1f GB/s)\n", t_d2h * 1e3, (double)N / t_d2h / 1e9);
        printf("  compute alone         %7.1f ms  (%5.1f GB/s)\n", t_comp * 1e3, (double)N / t_comp / 1e9);
        printf("  serial (1 queue)      %7.1f ms\n", t_serial * 1e3);
        printf("  dual, blit first      %7.1f ms  (sum %.1f, overlap %.0f%%)\n", t_dual_bf * 1e3,
               (t_blit + t_comp) * 1e3, 100.0 * (1.0 - t_dual_bf / (t_blit + t_comp)));
        printf("  dual, compute first   %7.1f ms  (sum %.1f, overlap %.0f%%)\n", t_dual_cf * 1e3,
               (t_blit + t_comp) * 1e3, 100.0 * (1.0 - t_dual_cf / (t_blit + t_comp)));
        printf("  dual, dependent+event %7.1f ms\n", t_dual_dep * 1e3);

        // ---- 1 MiB x 8: one encoder vs eight command buffers ----
        printf("fine (8 x 1 MiB, decode granularity)\n");
        const double t_f_serial = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb = [qb commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (int i = 0; i < 8; i++) {
                [be copyFromBuffer:host sourceOffset:(NSUInteger)i * N1 toBuffer:vram destinationOffset:(NSUInteger)i * N1 size:N1];
            }
            [be endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_sum(enc, comp, n1_f4, 1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        });
        const double t_f_batched = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb1 = [qb commandBuffer];
            id<MTLCommandBuffer> cb2 = [qc commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
            for (int i = 0; i < 8; i++) {
                [be copyFromBuffer:host sourceOffset:(NSUInteger)i * N1 toBuffer:vram destinationOffset:(NSUInteger)i * N1 size:N1];
            }
            [be endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            enc_sum(enc, comp, n1_f4, 1);
            [enc endEncoding];
            [cb1 commit];
            [cb2 commit];
            [cb1 waitUntilCompleted];
            [cb2 waitUntilCompleted];
        });
        const double t_f_separate = time_block(BW_REPS, ^{
            id<MTLCommandBuffer> cb2 = [qc commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            enc_sum(enc, comp, n1_f4, 1);
            [enc endEncoding];
            for (int i = 0; i < 8; i++) {
                id<MTLCommandBuffer> cb = [qb commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:host sourceOffset:(NSUInteger)i * N1 toBuffer:vram destinationOffset:(NSUInteger)i * N1 size:N1];
                [be endEncoding];
                [cb commit];
            }
            [cb2 commit];
            [cb2 waitUntilCompleted];
        });
        printf("  serial 1 queue        %7.3f ms\n", t_f_serial * 1e3);
        printf("  dual 1 blit encoder   %7.3f ms\n", t_f_batched * 1e3);
        printf("  dual 8 command bufs   %7.3f ms\n", t_f_separate * 1e3);

        munlock(hp, N);
        free(hp);
        return 0;
    }
}

// Runs a kernel of the form (x, y, n) over n elements, 32 threads per group.
static bool metal_unary(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                        const float *x, uint32_t n, float *y_out) {
    id<MTLBuffer> ib = [dev newBufferWithBytes:x length:n * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
    if (ib == nil || ob == nil) return false;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:ib offset:0 atIndex:0];
    [enc setBuffer:ob offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    memcpy(y_out, [ob contents], n * sizeof(float));
    return true;
}

static bool op_ok(const char *name, const float *ref, const float *got, uint32_t n) {
    float maxd = 0.0f, maxv = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        const float d = fabsf(ref[i] - got[i]);
        if (d > maxd) maxd = d;
        if (fabsf(ref[i]) > maxv) maxv = fabsf(ref[i]);
    }
    const float rel = maxd / (maxv > 1e-30f ? maxv : 1.0f);
    const bool ok = rel <= 1e-5f;
    printf("%-7s op:      n=%-5u max|d|=%.3g max|rel|=%.3g %s\n",
           name, n, (double)maxd, (double)rel, ok ? "OK" : "FAIL");
    return ok;
}

// Combined gate for stateful kernels: pass if max|d| <= atol or the relative
// error (against max|ref|) <= rtol. Near-zero elements trip a pure relative
// gate, so both are reported.
static bool op_ok_tol(const char *name, const float *ref, const float *got, uint32_t n,
                      float atol, float rtol) {
    float maxd = 0.0f, maxv = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        const float d = fabsf(ref[i] - got[i]);
        if (d > maxd) maxd = d;
        if (fabsf(ref[i]) > maxv) maxv = fabsf(ref[i]);
    }
    const float rel = maxd / (maxv > 1e-30f ? maxv : 1.0f);
    const bool ok = maxd <= atol || rel <= rtol;
    printf("%-7s op:      n=%-5u max|d|=%.3g max|rel|=%.3g %s\n",
           name, n, (double)maxd, (double)rel, ok ? "OK" : "FAIL");
    return ok;
}

// Sequential top-k reference (same rule as the kernel: max value, lowest index).
static void ref_router(const float *logits, uint32_t ne, uint32_t k, uint32_t *idx, float *prob) {
    bool used[1024] = {false};
    float sel[8];
    for (uint32_t r = 0; r < k; r++) {
        uint32_t best = 0;
        float bv = -INFINITY;
        for (uint32_t e = 0; e < ne; e++) {
            if (!used[e] && logits[e] > bv) { bv = logits[e]; best = e; }
        }
        used[best] = true;
        idx[r] = best;
        sel[r] = bv;
    }
    float mx = -INFINITY;
    for (uint32_t r = 0; r < k; r++) if (sel[r] > mx) mx = sel[r];
    float sum = 0.0f;
    for (uint32_t r = 0; r < k; r++) sum += expf(sel[r] - mx);
    for (uint32_t r = 0; r < k; r++) prob[r] = expf(sel[r] - mx) / sum;
}

// ---- Metal layer harness ---------------------------------------------------
// One full qwen4exp layer on Metal, compared against sg_probe_layer_io at every
// position. Weights are copied into shared buffers once per layer; conv/SSM/
// PLE state persists across positions exactly like the C forward.

// Positions the KV, indexer and selection buffers hold. A generation run sizes
// it to its own prompt + output (SG_CTX overrides), because every reserved
// position takes VRAM from the expert arena; other harnesses use the maximum.
#define ML_TILE_MAX 4096    // prompt tokens per tile (SG_TILE)
// The default limit. Tiles of 4096 halve the expert copies of an 8000-token
// prompt but save only 3% of its time, and sessions resume at tile starts.
#define ML_TILE_AUTO 2048
#define ML_SLOTS_MAX 4
#define ML_CTX_MAX 262144   // a bound for arrays; VRAM decides (the budget in sg_metal_slabs)
static uint32_t g_ctx = 32768;
static uint32_t g_slots = 1;   // serve: conversations kept at once, g_ctx positions each (SG_SLOTS)
static FILE *g_serve;   // sg_metal_serve: where the answers go
// Row formats of the decode KV (kv_elem in sengine.metal).
enum { ML_KV_F32 = 0, ML_KV_Q4 = 1, ML_KV_Q8 = 2 };
// SG_KV_TYPE=f32|q4|q8 (default q8, q4 past 64k positions); SG_KV_Q4=0/1 are the older f32/q4.
static uint32_t ml_kv_type(void) {
    const char *t = getenv("SG_KV_TYPE"), *o = getenv("SG_KV_Q4");
    if (t != NULL) {
        if (strcmp(t, "f32") == 0) return ML_KV_F32;
        if (strcmp(t, "q4") == 0) return ML_KV_Q4;
        if (strcmp(t, "q8") == 0) return ML_KV_Q8;
        fprintf(stderr, "SG_KV_TYPE=%s: use f32, q4 or q8\n", t);
        exit(1);
    }
    if (o != NULL) return atoi(o) == 0 ? ML_KV_F32 : ML_KV_Q4;
    // q8 rows past 64k positions push more experts to the host than one
    // submission can map (5.75 GiB)
    return g_ctx * g_slots > 65536 ? ML_KV_Q4 : ML_KV_Q8;
}
static size_t ml_kv_row_bytes(uint32_t fmt, uint32_t kv_dim) {
    return fmt == ML_KV_F32 ? (size_t)kv_dim * 4 : (size_t)kv_dim / 32 * (fmt == ML_KV_Q4 ? 18 : 36);
}
// KV only in VRAM, in the decode format, written by the prompt tiles too. Off
// (host f32 KV, staged per tile and mirrored for decode) when a path that needs
// host rows is selected; see ml_kv_dev_mode().
static bool g_kv_dev = false;
// Raw indexer keys are only needed until their block is pooled: a ring, row
// pos % ratio (the ratio is far below this).
#define ML_RAW_ROWS 64
static uint32_t ml_max_pools(const sg_hparams *h);

// The expert store lives further down (M6); the layer harness only needs the
// forward map entry points.
typedef struct ml_store ml_store;
#define ML_CACHE_BATCH 8
#define ML_MAX_CLS 16   // expert sizes a file can mix
#define ML_PROMO_MAX 320   // promotions per token (copy-list entries per phase)
typedef struct {
    uint32_t expert;
    uint32_t dest;
    int32_t victim;
} ml_swap_plan;
typedef struct {
    uint32_t cls, il, n_plan;
    ml_swap_plan plan[ML_CACHE_BATCH];
    // misses not admitted to VRAM (SG_COLD): computed straight from the Shared
    // stage buffer at record index n_plan + i, no arena write, no writeback
    uint32_t n_cold;
    uint32_t cold[ML_CACHE_BATCH];
} ml_cache_plan;
static bool ml_cache_plan_build(ml_store *S, uint32_t il, const uint32_t *experts,
                                uint32_t n, ml_cache_plan *P, bool allow_cold);
static void ml_cache_encode_blits(ml_store *S, const ml_cache_plan *P, id<MTLCommandBuffer> cb);
static void ml_cache_commit_plan(ml_store *S, ml_cache_plan *P);
static void ml_store_poison(ml_store *S, uint32_t il, const char *where);
static bool ml_cache_fetch(ml_store *S, id<MTLCommandQueue> q, uint32_t il, uint32_t e);
static bool ml_cache_fetch_many(ml_store *S, id<MTLCommandQueue> q, uint32_t il,
                                const uint32_t *experts, uint32_t n);
static void ml_cache_pin(ml_store *S, uint32_t il, uint32_t e);
static void ml_cache_unpin(ml_store *S, uint32_t il, uint32_t e);

typedef struct {
    id<MTLBuffer> buf;
    NSUInteger    off;       // byte offset of row 0 within buf
    uint32_t      type;
    uint32_t      n_in, n_out;
    uint64_t      row_bytes;
} ml_mat;

#define ML_ATTN_ROWS 4   // rows whose attention is split over threadgroups at once
typedef struct {
    id<MTLLibrary> lib;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    sg_model *m;
    const sg_hparams *h;
    id<MTLComputePipelineState> mv, silu, sigmoid, softmax, router, grms, rms, conv, gdn, gdn_bak, gdnp,
        pgate, hcmix, hccomb, l2n, ssmg, mulsig, silumul, rope, attn, pGather, sscal, axpy, axpyg, dot,
        qgnorm, mvm, gather, accum, vcopy, vcopy4, sw, mvg, axpys, acc8, dotsig, axpgc, ka,
        grms_tg, dotsig_tg, mvgx, acc8x, cpl, mvgxr, mvr4, capa, capm, mvgxr2, mvgxf, mvgxfl, mmq, gdnseq, gdnrow, gdnfew, convseq, convpar, convhs, mmqg, t_grms, t_ssil, t_hcmix, t_ssmg, t_l2n, t_mulsig, t_rmsmulsig, t_hccomb, t_topk, t_ffncomb, t_qgn, t_rope, t_rope3, t_attn, t_attn_flash, t_attn_pair, t_attn_psel, attn_part, attn_few, attn_fews, attn_merge, t_attn_fsel, t_ipool, t_ipool3, t_iscore, t_iscoremm, t_isel, t_iexp, t_pgate, mmqg32, mmq84, mmq88, mmqgb, mmqgp32, mmqgp16, mmqg44, mmqg82, mmqg84, mmqdb, mmqh, kvq, kvqd, t_grms4,
        mv2, sw2, mvr42;
    // decode-time QSA selection (one token at a time), Private
    id<MTLBuffer> attn_parts;   // attn_part -> attn_merge, Private, for ML_ATTN_ROWS rows
    id<MTLBuffer> dsel_score, dsel_blk, dsel_idx;
    bool dsel_on;
    // SG_ONECB: one command buffer per decode token. route_i/route_p hold every
    // layer's top-k (n_layer x k, Shared so the host reads them after the
    // token); xtab is the per-(layer, expert) GPU address of each record's home.
    id<MTLComputePipelineState> topkr, l2qk;  // router_topk_rank, l2norm_qk
    id<MTLComputePipelineState> gdnpre, ssmpost, acc8hc, smxdp;   // fused one-token decode kernels
    id<MTLComputePipelineState> mvq5;         // matvec_q5
    id<MTLComputePipelineState> mvrp[7][4];   // matvec_rp: types 208, 213, 214, 244, 245, 246, 252 x 1, 2, 4, 8 simdgroups
    bool onecb;
    bool ple_defer;           // ml_ple encodes only; the host rows are filled in before the commit
    bool pre_next;            // another plain decode token follows: build its command buffers early
    struct ml_prebuilt *pre;  // those buffers (SG_PREBUILD)
    bool free_run;            // the sampled token is the next input: its PLE rows are read at once
    bool best_ok;             // best holds the argmax of the logits just computed
    uint32_t best;
    id<MTLBuffer> route_i, route_p, xtab;
    id<MTLBuffer> route_i2, route_p2;   // SG_SPEC: the second token's routes
    // SG_PRED_STAT=1: layer l+1's router on layer l's FFN input, scored
    // against the real routes (how well a next-layer prefetch could do)
    id<MTLBuffer> pred_i, pred_p, pred_lg;
    uint64_t pred_n, pred_hit, pred_cold, pred_cold_hit;
    int pred_stat;
    // host chunks holding each expert class's records. One submission can make
    // only ~5 GiB of wired host memory resident (6 GiB fails kIOReturnNoMemory),
    // less than the 6.3 GiB pool, so the token is split at class boundaries and
    // each command buffer maps only its class's chunks. Exclusive swaps stay in
    // a class (a victim takes the promoted record's host hole), so a class's
    // records never leave its chunk set.
    uint64_t cls_chunks[ML_MAX_CLS];   // bitmask over host chunks
    uint64_t sub_mask[SG_MAX_LAYERS];   // the chunks of the submission a layer is in
    bool sub_new[SG_MAX_LAYERS];        // it starts one
    // between-token promotions (SG_ONECB_PROMOTE, default on): copy lists for
    // the three phases and the VRAM temp that breaks the host-hole cycle
    id<MTLBuffer> promo_ents, promo_temp;
    uint64_t promo_temp_bytes;
    uint32_t promo_n[3];
    bool promo_pending;
    // fused capture (SG_ONECB_CAPTURE, default on with promotions): cold
    // experts are copied into promo_temp by the expert kernel as it reads them
    bool capture;
    // ml_few_step's input to ml_promo_plan, in place of route_i and cap_buf:
    // k captured misses (or residents) a layer, and every routed expert to pin
    const uint32_t *few_ri, *few_pin;
    const uint64_t *few_cap;
    uint32_t few_n_pin;   // per layer
    id<MTLBuffer> cap_buf, cap_ctr, cap_zero, xd_x;   // xd_x: one token's activations in int8; n_layer x k addresses, byte counter, zeros
    bool cap_noreset;   // the second token of a pair keeps allocating capture space
    bool io_defer;              // hold the I/O-queue copies until the MTP draft is committed
    id<MTLCommandBuffer> io_cb; // ... held here
    bool pair_routes;           // route_i2 holds the last pass's second token
    // SG_CPU_PAR=1: the CPU computes up to cpu_max cold experts per layer in
    // parallel with the GPU (cap = 1 marks them); handshake by shared event
    bool cpu_par;
    uint32_t cpu_max;
    id<MTLSharedEvent> cpu_ev;
    uint64_t ev_base;
    id<MTLBuffer> cpu_out;          // k x n_embd, Shared: the CPU's expert outputs
    id<MTLBuffer> cpu_pref;         // n_layer x 256 bytes: cold experts the CPU may take
    bool cpu_admit;                 // SG_CPU_POLICY=all turns off: CPU takes any cold expert
    float *cpu_tmp, *cpu_scr;
    dispatch_queue_t cpu_q;
    double cpu_busy, cpu_wait;      // seconds the worker computed / waited
    double promo_time;              // SG_PROMO_TIME=1: GPU seconds of promotion copies
    // SG_PROMO_ASYNC (default on; 0 = off): host reads and victim writebacks run as blits on q_io
    // during the next token; the slot fills (temp -> slot) run at the start of
    // the token after. The temp buffer has two halves, by token parity.
    bool promo_async;
    uint32_t tok;                   // onecb tokens so far (temp half = tok & 1)
    id<MTLSharedEvent> dma_ev;
    uint64_t dma_seq;               // plans submitted; fills signal 2s+1, writebacks 2s+2
    id<MTLBuffer> ents3[2];         // slot-fill lists of the last two plans
    uint32_t n3[2];
    uint64_t wait3[2];              // event value the list waits for
    bool fills_last;                // the last plan's fills must land before the next token
    uint32_t pin3[ML_PROMO_MAX][2]; // slots the pending fill list writes (class, slot)
    uint32_t n_pin3;
    // incremental xtab sync: previous async overrides to restore
    uint32_t prev_ov_l[2 * ML_PROMO_MAX], prev_ov_e[2 * ML_PROMO_MAX];
    uint32_t prev_ov_n;
    bool     xtab_valid;
    uint64_t cpu_experts;
    id<MTLCommandQueue> q_io;   // second queue so staging blits overlap compute
    // Deferred FFN of the previous layer, drained inside the next mixer once
    // its command buffer is committed: the FFN buffer finishes before the
    // mixer starts (one serial queue), so the victim writeback memcpy in
    // ml_ffn_end runs while the GPU executes the mixer instead of after it.
    struct ml_ffn_pend *pend;
    bool pend_live, pend_ok;
    // M7/M8 profiling: seconds spent in the token mixer and in the FFN/MoE
    double prof_mix, prof_ffn, prof_prefill, prof_tile_ssm, prof_tile_attn, prof_tile_attn_t, prof_tile_ple_gather, prof_tile_stage_wait;
    double prof_plan, prof_enc, prof_wait, prof_commit;   // decode ffn breakdown
    double prof_gpu_ffn, prof_gpu_mix, prof_gpu_head;     // GPU busy time inside those waits
    double prof_gpu_mix_recr, prof_gpu_mix_attn;          // mixer GPU time by layer kind
    uint64_t prof_cbs_ffn, prof_cbs_mix;
    uint64_t dbg_calls;
    double prof_layer[SG_MAX_LAYERS];                     // per-layer decode wall time
    // clock keep-alive thread: a tiny long-running kernel on its own queue
    id<MTLCommandQueue> ka_queue;
    id<MTLBuffer> ka_sink;
    volatile int ka_run;
    pthread_t ka_thread;
} ml_ctx;

typedef struct {
    uint32_t il;
    bool is_recr;
    // 1-D weights
    id<MTLBuffer> hc_attn_norm, hc_ffn_norm, ssm_norm, conv_w, dt_b, ssm_a, shexp_inp;
    // packed weights; *di is the fused down|inject tensor, sliced per use
    ml_mat hc_attn_up, hc_attn_di, hc_ffn_up, hc_ffn_di;
    ml_mat qkv, ba, ssm_out, router, sg, su, sd, ge, ue, de;
    // expert cache mode: weights come from the store instead of ge/ue/de
    ml_store *store;
    sg_ple_cache *ple_cache;   // async row cache for the PLE table
    uint32_t wave;             // experts pinned per wave
    ml_mat geom[3];            // per-projection geometry inside a record
    uint64_t proj_off[3];
    // full attention weights
    ml_mat wq, wk, wv, wo, wiq, wik;
    id<MTLBuffer> q_norm, k_norm, iq_norm, ik_norm;
    // PLE weights (only meaningful on the PLE layer)
    ml_mat ple_k, ple_v;
    id<MTLBuffer> ple_norm_k, ple_norm_q, ple_norm_c, ple_conv_w;
    const uint8_t *ple_tab;
    uint64_t ple_row_bytes;
    uint32_t ple_type;
    const uint8_t *kv_valid; // rows attention may read (the MTP block's KV has holes); NULL = all
} ml_layer;

static bool ml_store_expert_mats(ml_store *S, ml_layer *L, uint32_t e, ml_mat out[3]);

typedef struct {
    // shared activations
    id<MTLBuffer> res, xn, lo, gate, inject, inj_buf, mixed, out, h1, h2, moe;
    NSUInteger inj_off;
    id<MTLBuffer> eh1, eh2, eout;   // grouped experts: 8 experts' outputs stacked
    id<MTLBuffer> qkvz, ba, gates, decay, beta, conv, q, k, attn, tmp, normed;
    id<MTLBuffer> logits, topk_i, topk_p, shared_gate;
    NSUInteger topk_off;            // byte offset of this layer's top-k in topk_i/topk_p
    // persistent state
    id<MTLBuffer> conv_state, ssm_state, ssm_bak;
    id<MTLBuffer> conv_new, ssm_new, ple_new;   // ml_t_ssm, ml_t_ple: the states after the tile (nil: in place)
    // PLE
    id<MTLBuffer> ple_emb, ple_key, ple_q, ple_val, ple_gated, ple_conv, ple_hist;
    // full attention
    id<MTLBuffer> qfull, qn, kn, vnew, gatev, idx_q, idx_raw, aout;
    id<MTLBuffer> kv, vv, idx_pool, sel_idx;
    // host-side QSA selection state (persists across positions)
    uint8_t *sel;
    float *idx_raw_h, *idx_pool_h, *pool_score_h;
    id<MTLBuffer> pool_dev;   // onecb decode: VRAM copy of idx_pool (nil: no GPU selection)
    uint32_t kv_fmt;   // format of the rows behind kv/vv: ML_KV_* (host rows are f32)
} ml_act;

// ARC does not manage object pointers stored in C structs, so buffers kept in
// the harness structs are held with a deliberate CFRetain. The test process is
// short-lived, so nothing is ever released.
static void ml_hold(id obj) {
    if (obj != nil) CFRetain((__bridge CFTypeRef)obj);
}

static id<MTLComputePipelineState> ml_pipe(id<MTLDevice> dev, id<MTLLibrary> lib,
                                           NSString *name, NSError **err) {
    id<MTLComputePipelineState> ps = pipeline(dev, lib, name, err);
    ml_hold(ps);
    return ps;
}

// The exact type set matvec/matvec_multi branch on. Anything else would fall
// through the kernel and produce zeros, so it is rejected at load.
static bool ml_type_ok(uint32_t t) {
    return t == 0 || t == 1 || t == 30 || t == 8 || t == 20 || t == 17 ||
           t == 12 || t == 13 || t == 14 || t == 22 || t == 18 || t == 16 || t == 21 || t == 23 || t == 29;
}

// Weight tensors are read by every token. On this machine a Shared buffer is
// host RAM (the GPU is discrete), so a Shared weight would cross PCIe on every
// matvec - ~2 GiB per token for the dense set. Weights live in Private buffers
// and are uploaded once through a shared staging buffer.
static id<MTLBuffer> ml_alloc_private(id<MTLDevice> dev, NSUInteger nbytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:nbytes
                                       options:MTLResourceStorageModePrivate |
                                               MTLResourceHazardTrackingModeUntracked];
    ml_hold(b);
    return b;
}

static bool ml_upload_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                              const void *src, NSUInteger nbytes, id<MTLBuffer> *out) {
    id<MTLBuffer> b = ml_alloc_private(dev, nbytes);
    if (b == nil) return false;
    // Through two pieces of staging that stay: a fresh Shared buffer per matrix
    // costs a page fault for every 4 KiB of it. One is filled while the GPU
    // copies the other. Setup runs on one thread.
    static id<MTLBuffer> st[2];
    const NSUInteger piece = 16u << 20;
    id<MTLCommandBuffer> cb[2] = { nil, nil };
    bool ok = true;
    for (NSUInteger at = 0, i = 0; at < nbytes; at += piece, i ^= 1) {
        const NSUInteger n = nbytes - at < piece ? nbytes - at : piece, part = 1u << 20;
        if (st[i] == nil) st[i] = [dev newBufferWithLength:piece options:MTLResourceStorageModeShared];
        if (st[i] == nil) return false;
        [cb[i] waitUntilCompleted];
        ok = ok && cb[i].status != MTLCommandBufferStatusError;
        uint8_t *const d = st[i].contents;
        const uint8_t *const s = (const uint8_t *)src + at;
        dispatch_apply((n + part - 1) / part, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
            memcpy(d + k * part, s + k * part, n - k * part < part ? n - k * part : part);
        });
        cb[i] = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb[i] blitCommandEncoder];
        [be copyFromBuffer:st[i] sourceOffset:0 toBuffer:b destinationOffset:at size:n];
        [be endEncoding];
        [cb[i] commit];
    }
    for (int i = 0; i < 2; i++) {
        [cb[i] waitUntilCompleted];
        ok = ok && cb[i].status != MTLCommandBufferStatusError;
    }
    if (!ok) {
        fprintf(stderr, "ml_upload_private: blit failed (%lu bytes)\n", (unsigned long)nbytes);
        return false;
    }
    *out = b;
    return true;
}

// Dense matrices with long rows are repacked at load (SG_REPACK=0 keeps the
// ggml rows): Q8_0 decodes 2x faster in the one-token kernels, and the prompt
// kernels read the rows as well (types 200 + ggml type, see rp_load in
// sengine.metal). Of the Q6_K matrices only the head gains; Q5_K blocks are
// aligned as they are (matvec_q5). Off without tile prefill and for speculative
// decoding, whose kernels were written for the ggml rows.
// SG_SMALL_FAST=0: the older top-k, l2norm and GDN step kernels and unpadded F32 rows
static bool ml_small_fast(void) {
    static int on = -1;
    if (on < 0) on = getenv("SG_SMALL_FAST") == NULL || atoi(getenv("SG_SMALL_FAST")) != 0;
    return on;
}
static bool ml_repack_on(void) {
    static int on = -1;
    if (on < 0) on = (getenv("SG_REPACK") == NULL || atoi(getenv("SG_REPACK")) != 0) &&
                     getenv("SG_PREFILL_TILE") != NULL && getenv("SG_ONECB") != NULL;
    return on;
}
// A repacked Q4_K, Q5_K, Q6_K or IQ4_NL row with the arrays of each 256 weights moved together
// (types 244, 245, 246, 252): main bits, high bits, small scales, fp16 scales.
static void ml_rp_blocks(const gx_layout *l, uint32_t blk, const uint8_t *s, uint8_t *d) {
    if (l->type == 20) {
        for (uint32_t b = 0; b < l->n_in / 256; b++, d += blk) {
            memcpy(d, s + b * 128, 128);
            memcpy(d + 128, s + l->off_d + b * 16, 16);
            if (blk > 144) memset(d + 144, 0, blk - 144);
        }
        return;
    }
    const uint32_t hb = l->type == 12 ? 0 : l->type == 13 ? 32 : 64;
    const uint32_t db = (l->type == 12 || l->type == 13) ? 4 : 2;
    for (uint32_t b = 0; b < l->n_in / 256; b++, d += blk) {
        memcpy(d, s + b * 128, 128);
        if (hb) memcpy(d + 128, s + l->off_b + b * hb, hb);
        memcpy(d + 128 + hb, s + l->off_s + b * 16, 16);
        memcpy(d + 144 + hb, s + l->off_d + b * db, db);
        memset(d + 144 + hb + db, 0, blk - 144 - hb - db);
    }
}
static bool ml_load(id<MTLDevice> dev, id<MTLCommandQueue> q, sg_model *m, const char *name,
                    uint32_t row0, uint32_t n_rows, ml_mat *out) {
    const sg_gguf_tensor_info *t = sg_model_find(m, name);
    sg_matrix v;
    if (t == NULL || !sg_model_matrix_at(m, t, row0, n_rows, &v)) {
        fprintf(stderr, "ml_load: %s rows %u+%u failed\n", name, row0, n_rows);
        return false;
    }
    uint8_t *nl = NULL;
    if (v.type == 23 && v.n_in % 256 == 0) {
        // IQ4_XS to IQ4_NL: the same codes, each 32 weights' scale as an fp16 of its own
        const uint32_t nb = v.n_in / 256;
        const uint64_t rb = v.row_bytes, rbo = (uint64_t)nb * 144;
        const uint8_t *src = v.data;
        if (posix_memalign((void **)&nl, 4096, (size_t)v.n_out * rbo) != 0) return false;
        const uint32_t nr = v.n_out;
        uint8_t *const to = nl;
        dispatch_apply((nr + 255) / 256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t g) {
            for (size_t r = g * 256; r < (g + 1) * 256 && r < nr; r++) {
                for (uint32_t b = 0; b < nb; b++) {
                    const uint8_t *p = src + r * rb + b * 136;
                    __fp16 d;
                    uint16_t sh;
                    memcpy(&d, p, 2); memcpy(&sh, p + 2, 2);
                    for (uint32_t i = 0; i < 8; i++) {
                        uint8_t *o = to + r * rbo + b * 144 + i * 18;
                        const __fp16 di = (__fp16)((float)d * (float)((((p[4 + i / 2] >> (4 * (i & 1))) & 15) | ((sh >> (2 * i)) & 3) << 4) - 32));
                        memcpy(o, &di, 2); memcpy(o + 2, p + 8 + 16 * i, 16);
                    }
                }
            }
        });
        v.type = 20; v.row_bytes = rbo; v.data = nl;
    }
    if (!ml_type_ok(v.type)) {
        fprintf(stderr, "ml_load: %s: matvec has no branch for type %u\n", name, v.type);
        return false;
    }
    id<MTLBuffer> b = nil;
    gx_layout l;
    // SG_REPACK_ALL: 2 (default) every Q6_K and Q5_K matrix, 1 only Q6_K, 0 only
    // the output matrix. A 3148-token prompt reads as fast as from the ggml
    // blocks (7.9 s both), plain decode is not slower.
    static int rp_all = -1;
    if (rp_all < 0) rp_all = getenv("SG_REPACK_ALL") != NULL ? atoi(getenv("SG_REPACK_ALL")) : 2;
    const bool rp_small = (v.type == 14 && rp_all >= 1) || ((v.type == 12 || v.type == 13 || v.type == 20) && rp_all >= 2);
    if (ml_repack_on() && (v.type == 8 || ((v.type == 12 || v.type == 13 || v.type == 14 || v.type == 20) && (v.n_out >= 65536 || rp_small))) && v.n_in % 256 == 0 &&
        (v.n_in >= 1024 || (v.type == 14 && rp_small) || (v.type == 8 && v.n_in >= 256 && rp_all >= 1)) && v.n_out % 4 == 0 && gx_layout_of(v.type, v.n_in, &l)) {
        uint8_t *tmp = NULL;
        if (posix_memalign((void **)&tmp, 4096, (size_t)v.n_out * (l.row_bytes + l.row_bytes / 8)) != 0) { free(nl); return false; }
        const uint8_t *src = v.data;
        const gx_layout *lp = &l;
        const uint64_t rb = v.row_bytes;
        const uint32_t nr = v.n_out;
        const uint32_t blk = v.n_out >= 65536 ? 0 : v.type == 12 ? 152 : v.type == 13 ? 184 : v.type == 14 ? 216 : v.type == 20 ? 144 : 0;   // RP_B4/B5/B6/B20
        const uint64_t rbo = blk ? (v.n_in / 256 * blk + 15) & ~15u : l.row_bytes;
        dispatch_apply((nr + 255) / 256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t g) {
            uint8_t *one = blk ? malloc(lp->row_bytes) : NULL;
            for (size_t r = g * 256; r < (g + 1) * 256 && r < nr; r++) {
                gx_repack_row(lp, src + r * rb, blk ? one : tmp + r * rbo);
                if (blk) ml_rp_blocks(lp, blk, one, tmp + r * rbo);
            }
            free(one);
        });
        const bool ok = ml_upload_private(dev, q, tmp, (NSUInteger)v.n_out * rbo, &b);
        free(tmp);
        free(nl);
        if (!ok) return false;
        *out = (ml_mat){ b, 0, (200 + v.type + (blk ? 32 : 0)) | (v.n_in / 256) << 8, v.n_in, v.n_out, rbo };
        return true;
    }
    if (ml_small_fast() && v.type == 0 && v.row_bytes % 4096 == 0 && v.n_out > 1) {
        // rows a power of two apart land on the same memory channels: pad them
        const uint64_t rb = v.row_bytes + 256;
        uint8_t *tmp = calloc(v.n_out, rb);
        if (tmp == NULL) return false;
        for (uint32_t r = 0; r < v.n_out; r++) memcpy(tmp + r * rb, (const uint8_t *)v.data + r * v.row_bytes, v.row_bytes);
        const bool ok = ml_upload_private(dev, q, tmp, (NSUInteger)(v.n_out * rb), &b);
        free(tmp);
        if (!ok) return false;
        *out = (ml_mat){ b, 0, v.type, v.n_in, v.n_out, rb };
        return true;
    }
    const bool up = ml_upload_private(dev, q, v.data, (NSUInteger)((size_t)v.n_out * v.row_bytes), &b);
    free(nl);
    if (!up) return false;
    out->buf = b;
    out->off = 0;
    out->type = v.type;
    out->n_in = v.n_in;
    out->n_out = v.n_out;
    out->row_bytes = v.row_bytes;
    return true;
}

static ml_mat ml_rows(const ml_mat *w, uint32_t row0, uint32_t n_rows) {
    ml_mat r = *w;
    r.off = w->off + (NSUInteger)row0 * (NSUInteger)w->row_bytes;
    r.n_out = n_rows;
    return r;
}

static id<MTLBuffer> ml_alloc(id<MTLDevice> dev, size_t n_floats) {
    id<MTLBuffer> b = [dev newBufferWithLength:n_floats * sizeof(float)
                                      options:MTLResourceStorageModeShared];
    ml_hold(b);
    return b;
}

static id<MTLBuffer> ml_alloc_bytes(id<MTLDevice> dev, size_t n_bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:n_bytes options:MTLResourceStorageModeShared];
    ml_hold(b);
    return b;
}

static id<MTLBuffer> ml_upload(id<MTLDevice> dev, const float *data, size_t n_floats) {
    id<MTLBuffer> b = [dev newBufferWithBytes:data length:n_floats * sizeof(float)
                                     options:MTLResourceStorageModeShared];
    ml_hold(b);
    return b;
}

// Copies a small Shared vector into VRAM. Shared memory is host RAM on this
// GPU: a prefill tile reads a norm weight once per token row, so a Shared
// weight crosses PCIe T times. SG_VEC_SHARED=1 keeps the Shared copies. Not
// for vectors the host reads (indexer k_norm).
static id<MTLBuffer> ml_vec_private(ml_ctx *C, id<MTLBuffer> b) {
    if (b == nil || getenv("SG_VEC_SHARED") != NULL) return b;
    id<MTLBuffer> p = [C->dev newBufferWithLength:b.length options:MTLResourceStorageModePrivate];
    if (p == nil) return b;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:b sourceOffset:0 toBuffer:p destinationOffset:0 size:b.length];
    [be endEncoding];
    [cb commit];   // FIFO on C->queue: completes before subsequent compute CBs; cb retains b until done
    CFRelease((__bridge CFTypeRef)b);   // balance ml_hold() from ml_upload / ml_alloc_bytes
    ml_hold(p);
    return p;
}

static id<MTLBuffer> ml_load_vec(id<MTLDevice> dev, sg_model *m, const char *name) {
    const sg_gguf_tensor_info *t = sg_model_find(m, name);
    if (t == NULL || t->n_dims < 1) {
        fprintf(stderr, "ml_load_vec: %s missing\n", name);
        return nil;
    }
    // same element count as sg_model_vector: the product of all dims
    uint64_t total = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) total *= t->dims[d];
    float *tmp = malloc((size_t)total * sizeof(float));
    id<MTLBuffer> b = nil;
    if (sg_model_vector(m, t, tmp)) {
        b = ml_upload(dev, tmp, (size_t)total);
    } else {
        fprintf(stderr, "ml_load_vec: %s dequant failed\n", name);
    }
    free(tmp);
    return b;
}

static void ml_mv(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                  const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff,
                  id<MTLBuffer> y, NSUInteger yoff) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBuffer:x offset:xoff atIndex:1];
    [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&w->type length:sizeof(w->type) atIndex:3];
    [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:4];
    [enc setBytes:&w->n_out length:sizeof(w->n_out) atIndex:5];
    [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(w->n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void ml_topk_go(id<MTLComputeCommandEncoder> enc, ml_ctx *C) {
    const uint32_t ne = C->h->n_expert;
    if (C->topkr != nil) {
        [enc setThreadgroupMemoryLength:ne * sizeof(float) atIndex:0];
        [enc setThreadgroupMemoryLength:32 * sizeof(float) atIndex:1];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(C->topkr != nil ? ne : 32, 1, 1)];
}

static id<MTLComputePipelineState> g_mmq84, g_mmq88;   // ml_mm reads the tile shape from these
static id<MTLComputePipelineState> g_mmqh;   // SG_MM_HP: the packed-fp16 tile for every dense mm_q
static id<MTLComputePipelineState> g_mmq, g_mmqsk, g_mmqskp, g_mmqpt, g_mmsum;   // split-K for short products
static id<MTLBuffer> g_mm_part;   // split-K partial sums
// Long products unpack their weights to fp16 once (mm_unp) and multiply from
// this scratch (mm_fp). It belongs to the prompt tile; nil: mm_qp unpacks per 64 tokens.
static id<MTLBuffer> g_mm_unp;
static id<MTLComputePipelineState> g_mmunp, g_mmfp;
// The same with int8 operands and the GPU's own 8-bit dot (SG_MM_DOT=0: off).
static id<MTLBuffer> g_dot_x;   // the activations of one product; the weights go to g_mm_unp
static id<MTLComputePipelineState> g_dotw, g_dotwg, g_dotx, g_dot, g_dotg;   // g_dot nil: no usable patch, fp16 it is
#define ML_DOT_X_BYTES ((NSUInteger)20 << 20)
typedef struct { uint32_t n_in, n_out, T, row, srow, y_stride, gather, pad; } ml_dot_args;   // dot_args in sengine.metal
#define ML_MM_UNP_BYTES ((NSUInteger)32 << 20)   // larger matrices go in slices of rows
// The expert prompt kernels compiled for one matrix type each: without the
// decoder's type tests they run 16-20% faster (the dense ones gained nothing).
// SG_MM_SPEC=0 uses the general ones.
#define ML_SPEC_MAX 24
static struct { void *from; uint32_t type; id<MTLComputePipelineState> to; } g_spec[ML_SPEC_MAX];
static uint32_t g_n_spec;
static id<MTLComputePipelineState> ml_spec_ps(id<MTLComputePipelineState> ps, uint32_t type) {
    for (uint32_t i = 0; i < g_n_spec; i++)
        if (g_spec[i].from == (__bridge void *)ps && g_spec[i].type == type && g_spec[i].to != nil) return g_spec[i].to;
    return ps;
}
#define ML_MM_PART_FLOATS (8u * 512u * 1024u)

// Prefill tiles: y[t] = W x[t] for T tokens through mm_q (rows of x and y at
// x_stride / y_stride floats; tok_idx != nil gathers x rows by index).
typedef struct {
    uint32_t type, n_in, n_out, T;
    uint32_t x_stride, y_stride, gather, pad;
    uint64_t row_bytes;
} ml_mm_args;   // mm_args in sengine.metal
// The kernels for few tokens, compiled for one weight type: mm_few for ggml
// blocks, the others for repacked rows. SG_MM_FEW: most tokens they take.
static uint32_t g_mm_few_max = 8;
static id<MTLLibrary> g_mm_lib;
static id<MTLComputePipelineState> ml_mm_few(uint32_t type, int kernel) {
    static NSString *const name[4] = { @"mm_few", @"mm_few_rp", @"mm_few_rp12", @"mm_few_rps" };
    static id<MTLComputePipelineState> p[4][256];
    static bool tried[4][256];
    if (tried[kernel][type]) return p[kernel][type];
    tried[kernel][type] = true;
    if (g_mm_lib == nil) return nil;
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&type type:MTLDataTypeUInt atIndex:23];
    NSError *err = nil;
    id<MTLFunction> f = [g_mm_lib newFunctionWithName:name[kernel] constantValues:cv error:&err];
    if (f != nil) p[kernel][type] = [g_mm_lib.device newComputePipelineStateWithFunction:f error:&err];
    if (p[kernel][type] == nil) fprintf(stderr, "%s, type %u: %s\n", name[kernel].UTF8String, type, err.localizedDescription.UTF8String);
    return p[kernel][type];
}
// d->T rows of activations -> int8 at the start of g_dot_x, their scales behind them
static bool g_dot_x_reuse;
static struct { void *enc, *x; NSUInteger xo; uint32_t xs, n_in, T; } g_dot_x_cur;
static void ml_dot_x(id<MTLComputeCommandEncoder> enc, const ml_dot_args *d, id<MTLBuffer> x, NSUInteger xoff, uint32_t x_stride) {
    if (g_dot_x_reuse && g_dot_x_cur.enc == (__bridge void *)enc && g_dot_x_cur.x == (__bridge void *)x &&
        g_dot_x_cur.xo == xoff && g_dot_x_cur.xs == x_stride && g_dot_x_cur.n_in == d->n_in && g_dot_x_cur.T == d->T && (d->gather & 2) == 0) {
        g_dot_x_reuse = false;
        return;
    }
    g_dot_x_reuse = false;
    [enc setComputePipelineState:g_dotx];
    [enc setBuffer:x offset:xoff atIndex:0];
    [enc setBuffer:g_dot_x offset:0 atIndex:1];
    [enc setBytes:&x_stride length:4 atIndex:2];
    [enc setBytes:d length:sizeof(*d) atIndex:3];
    [enc setBuffer:g_dot_x offset:(NSUInteger)d->row * sg_dot_rows(d->T) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(d->n_in / 32, d->T, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    if ((d->gather & 2) == 0) {
        g_dot_x_cur.enc = (__bridge void *)enc; g_dot_x_cur.x = (__bridge void *)x; g_dot_x_cur.xo = xoff;
        g_dot_x_cur.xs = x_stride; g_dot_x_cur.n_in = d->n_in; g_dot_x_cur.T = d->T;
    } else {
        g_dot_x_cur.x = NULL;
    }
}

// y = w x through int8. false: it does not fit, nothing was encoded.
static bool ml_mm_dot(id<MTLComputeCommandEncoder> enc, const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff, uint32_t x_stride,
                      id<MTLBuffer> y, NSUInteger yoff, uint32_t y_stride, uint32_t T, const ml_mm_args *a) {
    // neither the rows nor their scales a power of two apart: that halved the speed
    ml_dot_args d = { w->n_in, w->n_out, T, w->n_in + 32, w->n_in / 32 + 12, y_stride, 0, 0 };
    const NSUInteger per = d.row + (NSUInteger)d.srow * 4, xs = (NSUInteger)d.row * sg_dot_rows(T);
    if (per * sg_dot_rows(T) > g_dot_x.length || per * 64 > g_mm_unp.length) return false;
    const uint32_t fit = (uint32_t)(g_mm_unp.length / per) / 64 * 64, parts = (w->n_out + fit - 1) / fit;
    const uint32_t step = ((w->n_out + parts - 1) / parts + 63) & ~63u;
    ml_dot_x(enc, &d, x, xoff, x_stride);
    for (uint32_t r0 = 0; r0 < w->n_out; r0 += step) {
        d.n_out = w->n_out - r0 < step ? w->n_out - r0 : step;
        const NSUInteger ws = (NSUInteger)d.row * sg_dot_rows(d.n_out);
        [enc setComputePipelineState:g_dotw];
        [enc setBuffer:w->buf offset:w->off + (NSUInteger)r0 * w->row_bytes atIndex:0];
        [enc setBuffer:g_mm_unp offset:0 atIndex:1];
        [enc setBytes:a length:sizeof(*a) atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc setBuffer:g_mm_unp offset:ws atIndex:4];
        [enc dispatchThreads:MTLSizeMake(w->n_in / 32, d.n_out, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [enc setComputePipelineState:g_dot];
        [enc setBuffer:g_mm_unp offset:0 atIndex:0];
        [enc setBuffer:g_dot_x offset:0 atIndex:1];
        [enc setBuffer:y offset:yoff + (NSUInteger)r0 * 4 atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc setBuffer:g_mm_unp offset:ws atIndex:4];
        [enc setBuffer:g_dot_x offset:xs atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((d.n_out + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    return true;
}

// The kernel against the CPU on random int8 operands, tile edges included.
// grouped: two experts share the rows, the tokens come through a list.
static bool ml_dot_check(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> ps, bool grouped) {
    const ml_dot_args d = { 320, 136, 130, 352, 22, 140, grouped ? 3 : 0, 0 };
    const uint32_t wr = sg_dot_rows(d.n_out), xr = sg_dot_rows(d.T);
    const struct { uint64_t addr; uint32_t t0, cnt; } grp[2] = { { 0, 0, 37 }, { 0, 37, 93 } };
    uint32_t list[130];
    for (uint32_t t = 0; t < 130; t++) list[t] = grouped ? t * 7 % 130 : t;
    const uint32_t ng = grouped ? 2 : 1;
    id<MTLBuffer> w = [dev newBufferWithLength:d.row * wr * ng options:0], x = [dev newBufferWithLength:d.row * xr options:0];
    id<MTLBuffer> ws = [dev newBufferWithLength:d.srow * wr * 4 * ng options:0], xs = [dev newBufferWithLength:d.srow * xr * 4 options:0];
    id<MTLBuffer> y = [dev newBufferWithLength:d.y_stride * d.T * 4 options:0];
    if (w == nil || x == nil || ws == nil || xs == nil || y == nil) return false;
    int8_t *W = [w contents], *X = [x contents];
    float *SW = [ws contents], *SX = [xs contents], *Y = [y contents];
    for (size_t i = 0; i < w.length; i++) W[i] = (int8_t)((int)arc4random_uniform(255) - 127);
    for (size_t i = 0; i < x.length; i++) X[i] = (int8_t)((int)arc4random_uniform(255) - 127);
    for (size_t i = 0; i < ws.length / 4; i++) SW[i] = sg_dot_even((float)(1 + arc4random_uniform(1000)) * 1e-5f);
    for (size_t i = 0; i < xs.length / 4; i++) SX[i] = (float)(1 + arc4random_uniform(1000)) * 1e-5f;
    for (size_t i = 0; i < y.length / 4; i++) Y[i] = 12345.0f;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&d length:sizeof(d) atIndex:3];
    [enc setBuffer:ws offset:0 atIndex:4]; [enc setBuffer:xs offset:0 atIndex:5];
    if (grouped) { [enc setBytes:grp length:sizeof(grp) atIndex:6]; [enc setBytes:list length:sizeof(list) atIndex:7]; }
    [enc dispatchThreadgroups:grouped ? MTLSizeMake(2, 3, 2) : MTLSizeMake(3, 3, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    for (uint32_t t = 0; t < d.T; t++)
        for (uint32_t r = 0; r < d.y_stride; r++) {
            double f = 0, mag = 0;
            for (uint32_t b = 0; r < d.n_out && b < d.n_in / 32; b++) {
                int m = 0;
                const size_t rw = r + (grouped && t >= 37 ? wr : 0), tx = list[t];
                for (uint32_t k = 0; k < 32; k++) m += W[sg_dot_at(d.row, rw, b, k)] * X[grouped ? tx * d.row + b * 32 + k : sg_dot_at(d.row, tx, b, k)];
                const double v = (double)m * SW[sg_dot_scale(d.srow, rw, b)] * SX[grouped ? tx * d.srow + b : sg_dot_scale(d.srow, tx, b)];
                f += v; mag += fabs(v);
            }
            const float got = Y[t * d.y_stride + r];
            if (r >= d.n_out ? got != 12345.0f : !(fabs(got - f) <= 1e-5 * mag + 1e-7)) return false;   // untouched padding
        }
    return true;
}

static uint64_t sg_src_hash(void) {
    static uint64_t h;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ h = sg_dot_fnv64(SG_MSL_SOURCE); });
    return h;
}
static id<MTLCommandQueue> ml_check_queue(id<MTLDevice> dev) {
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static id<MTLDevice> q_dev;
    static id<MTLCommandQueue> q_cached;
    os_unfair_lock_lock(&lock);
    if (q_cached == nil || q_dev != dev) {
        q_dev = dev;
        q_cached = [dev newCommandQueue];
    }
    id<MTLCommandQueue> out = q_cached;
    os_unfair_lock_unlock(&lock);
    return out;
}

// mm_dot or mm_dotg, patched and checked; nil: not possible here.
id<MTLComputePipelineState> sg_dot_make(id<MTLDevice> dev, id<MTLLibrary> lib, bool grouped) {
    const double t0 = now_s();
    char why[160] = "";
    id<MTLFunction> fn = [lib newFunctionWithName:grouped ? @"mm_dotg" : @"mm_dot"];
    if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|g=%d", (unsigned long long)sg_src_hash(), (int)grouped];
    id<MTLComputePipelineState> ps = sg_dot_load(dev, fn, 512, 0, why, sizeof(why));
    if (ps != nil && (ps.maxTotalThreadsPerThreadgroup < 64 || !ml_dot_check(dev, ml_check_queue(dev), ps, grouped))) {
        ps = nil;
        snprintf(why, sizeof(why), "wrong results");
    }
    if (ps != nil) fprintf(stderr, "gen: native 8-bit %s kernel checked in %.2f s\n", grouped ? "expert" : "dot", now_s() - t0);
    else fprintf(stderr, "gen: no 8-bit %s kernel (%s): fp16 instead\n", grouped ? "expert" : "dot", why);
    return ps;
}

typedef struct {
    uint32_t type, n_in, n_out, x_stride;
    uint64_t row_bytes, proj_off;
} ml_xargs;   // mv_xargs in sengine.metal

// One token's experts in int8 (mv_xdot), a pipeline for each matrix type.
#define N_XD 7
static const uint32_t XD_TYPE[N_XD] = { 17, 22, 18, 16, 21, 23, 29 };
static uint32_t g_xd_types = 1u << 17 | 1u << 22 | 1u << 18;   // the ones this file's experts have
static id<MTLComputePipelineState> g_xd[N_XD], g_xdgu[N_XD], g_xd8[N_XD], g_fxd[N_XD], g_xdpack;   // g_fxd: few_xdot, for drafted steps
static dispatch_group_t g_xd_job;

// A random scale for a block of random bytes: those could be infinite.
static void ml_xd_scale(uint32_t type, uint8_t *p) {
    const __fp16 d = (__fp16)((float)(1 + arc4random_uniform(1000)) * 1e-4f);
    uint16_t v;
    memcpy(&v, &d, 2);
    if (type != 29) { memcpy(p, &v, 2); return; }
    for (int i = 0; i < 4; i++) p[49 + 2 * i] = (uint8_t)((p[49 + 2 * i] & 15) | ((v >> (4 * i)) & 15) << 4);   // IQ1_M
}
// The kernel against the CPU: random rows of two experts, the second one read
// from "host" memory with a capture, whose copy is compared too.
static bool ml_xd_check(id<MTLDevice> dev, id<MTLComputePipelineState> ps, uint32_t type) {
    enum { NI = 2048, NR = 12, AT = 64 };
    uint32_t bs, bb;
    if (!sg_ggml_type_traits(type, &bs, &bb) || bs != 256) return false;
    const uint32_t rb = NI / 256 * bb, rec = AT + rb * NR;
    const ml_xargs a = { type, NI, NR, NI, rb, AT };
    id<MTLBuffer> w = [dev newBufferWithLength:rec * 2 options:0], tmp = [dev newBufferWithLength:rec * 2 options:0], x = [dev newBufferWithLength:NI * 2 * 2 options:0],
                  y = [dev newBufferWithLength:NR * 2 * 4 options:0];
    if (w == nil || tmp == nil || x == nil || y == nil) return false;
    uint8_t *W = [w contents];
    arc4random_buf(W, w.length);
    for (uint32_t e = 0; e < 2; e++)
        for (uint32_t b = 0; b < NR * NI / 256; b++) {
            ml_xd_scale(type, W + e * rec + AT + b * bb);
        }
    struct { int8_t v[8]; float s; uint32_t z; } *X = [x contents];
    for (uint32_t i = 0; i < NI * 2 / 8; i++) {
        for (uint32_t k = 0; k < 8; k++) X[i].v[k] = (int8_t)((int)arc4random_uniform(255) - 127);
        X[i].s = (float)(1 + arc4random_uniform(1000)) * 1e-4f;
    }
    const uint64_t tab[2] = { w.gpuAddress + rec, w.gpuAddress }, cap[2] = { 0, tmp.gpuAddress + rec };
    const uint32_t topk[2] = { 1, 0 };   // the first routed expert is record 0
    id<MTLCommandBuffer> cb = [ml_check_queue(dev) commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc useResource:w usage:MTLResourceUsageRead];
    [enc setBytes:tab length:sizeof(tab) atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3]; [enc setBytes:topk length:sizeof(topk) atIndex:4]; [enc setBytes:cap length:sizeof(cap) atIndex:5];
    [enc setBuffer:tmp offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(2 * NR / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    if (memcmp((const uint8_t *)[tmp contents] + rec + AT, W + rec + AT, rb * NR) != 0) return false;
    float row[NI];
    for (uint32_t r = 0; r < NR * 2; r++) {
        if (!sg_dequant_row(type, W + r / NR * rec + AT + r % NR * rb, row, NI)) return false;
        double f = 0, mag = 0;
        for (uint32_t i = 0; i < NI; i++) {
            const double v = (double)row[i] * X[r / NR * (NI / 8) + i / 8].v[i % 8] * X[r / NR * (NI / 8) + i / 8].s;
            f += v; mag += fabs(v);
        }
        if (!(fabs(((const float *)[y contents])[r] - f) <= 1e-5 * mag + 1e-7)) return false;
    }
    return true;
}
typedef struct { uint32_t e, n, slot[4]; uint64_t cap; } ml_few_ent;   // few_ent
// few_xdot likewise: an entry for each number of slots, in VRAM, from the host
// with a capture, and from the host without one.
static bool ml_fxd_check(id<MTLDevice> dev, id<MTLComputePipelineState> ps, uint32_t type) {
    enum { NI = 2048, NR = 12, AT = 64, NE = 12, NS = 32 };
    uint32_t bs, bb;
    if (!sg_ggml_type_traits(type, &bs, &bb) || bs != 256) return false;
    const uint32_t rb = NI / 256 * bb, rec = AT + rb * NR;
    const struct { uint32_t n_in, n_out, rb, xs, xd, pad; uint64_t off; } a = { NI, NR, rb, NI, 8, 0, AT };   // 8 slots share an input
    id<MTLBuffer> w = [dev newBufferWithLength:rec * NE options:0], tmp = [dev newBufferWithLength:rec * NE options:0],
                  x = [dev newBufferWithLength:NS / 8 * NI * 2 options:0], y = [dev newBufferWithLength:NS * NR * 4 options:0];
    if (w == nil || tmp == nil || x == nil || y == nil) return false;
    uint8_t *W = [w contents];
    arc4random_buf(W, w.length);
    for (uint32_t e = 0; e < NE; e++)
        for (uint32_t b = 0; b < NR * NI / 256; b++) {
            ml_xd_scale(type, W + e * rec + AT + b * bb);
        }
    struct { int8_t v[8]; float s; uint32_t z; } *X = [x contents];
    for (uint32_t i = 0; i < NS / 8 * NI / 8; i++) {
        for (uint32_t k = 0; k < 8; k++) X[i].v[k] = (int8_t)((int)arc4random_uniform(255) - 127);
        X[i].s = (float)(1 + arc4random_uniform(1000)) * 1e-4f;
    }
    uint64_t tab[NE];
    ml_few_ent ent[NE];
    memset(ent, 0, sizeof(ent));
    for (uint32_t g = 0, at = 0; g < NE; g++) {
        tab[g] = w.gpuAddress + (uint64_t)(NE - 1 - g) * rec;
        ent[g].e = g; ent[g].n = 1 + g % 4;
        ent[g].cap = g < 4 ? 0 : g < 8 ? tmp.gpuAddress + (uint64_t)g * rec : 1;
        for (uint32_t c = 0; c < ent[g].n; c++, at++) ent[g].slot[c] = at * 9 % NS;   // 30 slots, no two the same
    }
    id<MTLCommandBuffer> cb = [ml_check_queue(dev) commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc useResource:w usage:MTLResourceUsageRead];
    [enc setBytes:tab length:sizeof(tab) atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3]; [enc setBytes:ent length:sizeof(ent) atIndex:4]; [enc setBuffer:tmp offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(NE * NR / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    float row[NI];
    for (uint32_t g = 0; g < NE; g++) {
        const uint8_t *we = W + (NE - 1 - g) * rec + AT;
        if (ent[g].cap > 1 && memcmp((const uint8_t *)[tmp contents] + g * rec + AT, we, rb * NR) != 0) return false;
        for (uint32_t r = 0; r < NR; r++) {
            if (!sg_dequant_row(type, we + r * rb, row, NI)) return false;
            for (uint32_t c = 0; c < ent[g].n; c++) {
                const uint32_t sl = ent[g].slot[c];
                double f = 0, mag = 0;
                for (uint32_t i = 0; i < NI; i++) {
                    const double v = (double)row[i] * X[sl / 8 * (NI / 8) + i / 8].v[i % 8] * X[sl / 8 * (NI / 8) + i / 8].s;
                    f += v; mag += fabs(v);
                }
                if (!(fabs(((const float *)[y contents])[sl * NR + r] - f) <= 1e-5 * mag + 1e-7)) return false;
            }
        }
    }
    return true;
}
static void ml_xd_start(id<MTLDevice> dev, id<MTLLibrary> lib) {
    // the timing experiments that change matvec_group_xr keep it
    if (g_xd_job != nil || (getenv("SG_XDOT") != NULL && atoi(getenv("SG_XDOT")) == 0) || getenv("SG_SKIP_COLD") != NULL ||
        getenv("SG_XR_STAGE") != NULL || getenv("SG_XF") != NULL || (getenv("SG_MVR") != NULL && atoi(getenv("SG_MVR")) == 0)) return;
    g_xd_job = dispatch_group_create();
    for (int i = 0; i < N_XD; i++) if (g_xd_types & 1u << XD_TYPE[i])
        dispatch_group_async(g_xd_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ @autoreleasepool {
            char why[160] = "";
            NSError *err = nil;
            MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
            [cv setConstantValue:&XD_TYPE[i] type:MTLDataTypeUInt atIndex:60];
            id<MTLFunction> fn = [lib newFunctionWithName:@"mv_xdot" constantValues:cv error:&err];
            if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|t=%u", (unsigned long long)sg_src_hash(), XD_TYPE[i]];
            id<MTLComputePipelineState> ps = sg_dot_load(dev, fn, 16, 0, why, sizeof(why));
            if (ps != nil && !ml_xd_check(dev, ps, XD_TYPE[i])) { ps = nil; snprintf(why, sizeof(why), "wrong results"); }
            if (ps == nil) fprintf(stderr, "gen: no 8-bit expert decode for type %u (%s)\n", XD_TYPE[i], why);
            else sg_prof_name(ps, "mv_xdot");
            ml_hold(ps);
            g_xd[i] = ps;
            {
                id<MTLFunction> fgu = [lib newFunctionWithName:@"mv_xdot_gu" constantValues:cv error:&err];
                if (fgu != nil) fgu.label = [NSString stringWithFormat:@"%016llx|gu|t=%u", (unsigned long long)sg_src_hash(), XD_TYPE[i]];
                char why_gu[160] = "";
                id<MTLComputePipelineState> pgu = sg_dot_load(dev, fgu, 32, 0, why_gu, sizeof(why_gu));
                if (pgu == nil) fprintf(stderr, "gen: no mv_xdot_gu for type %u (%s)\n", XD_TYPE[i], why_gu);
                else sg_prof_name(pgu, "mv_xdot_gu");
                ml_hold(pgu);
                g_xdgu[i] = pgu;
                id<MTLFunction> f8 = [lib newFunctionWithName:@"mv_xdot_8" constantValues:cv error:&err];
                if (f8 != nil) f8.label = [NSString stringWithFormat:@"%016llx|r8|t=%u", (unsigned long long)sg_src_hash(), XD_TYPE[i]];
                char why_8[160] = "";
                id<MTLComputePipelineState> p8 = sg_dot_load(dev, f8, 32, 0, why_8, sizeof(why_8));
                if (p8 == nil) fprintf(stderr, "gen: no mv_xdot_8 for type %u (%s)\n", XD_TYPE[i], why_8);
                else sg_prof_name(p8, "mv_xdot_8");
                ml_hold(p8);
                g_xd8[i] = p8;
            }
        } });
    // the drafted steps' kernel (SG_FEW_XDOT=0: few_x)
    if (getenv("SG_DFLASH") == NULL || (getenv("SG_FEW_XDOT") != NULL && atoi(getenv("SG_FEW_XDOT")) == 0)) return;
    for (int i = 0; i < N_XD; i++) if (g_xd_types & 1u << XD_TYPE[i])
        dispatch_group_async(g_xd_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ @autoreleasepool {
            char why[160] = "";
            NSError *err = nil;
            MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
            [cv setConstantValue:&XD_TYPE[i] type:MTLDataTypeUInt atIndex:60];
            id<MTLFunction> fn = [lib newFunctionWithName:@"few_xdot" constantValues:cv error:&err];
            if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|t=%u", (unsigned long long)sg_src_hash(), XD_TYPE[i]];
            id<MTLComputePipelineState> ps = sg_dot_load(dev, fn, 160, 0, why, sizeof(why));
            if (ps != nil && !ml_fxd_check(dev, ps, XD_TYPE[i])) { ps = nil; snprintf(why, sizeof(why), "wrong results"); }
            if (ps == nil) fprintf(stderr, "gen: no 8-bit expert decode in drafted steps for type %u (%s)\n", XD_TYPE[i], why);
            else sg_prof_name(ps, "few_xdot");
            ml_hold(ps);
            g_fxd[i] = ps;
        } });
}
// nil: this matrix goes through matvec_group_xr (few: few_x)
static id<MTLComputePipelineState> ml_xd_pipe(const ml_mat *w, uint64_t proj_off, bool few) {
    if (g_xdpack == nil || g_xd_job == nil) return nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ dispatch_group_wait(g_xd_job, DISPATCH_TIME_FOREVER); });
    if (w->n_in % 256 != 0 || w->n_out % 4 != 0 || proj_off % 16 != 0 || w->row_bytes % 4 != 0 || w->row_bytes > 1088) return nil;   // 4 rows: XR_STAGE = 4352
    for (int i = 0; i < N_XD; i++) if (w->type == XD_TYPE[i]) return few ? g_fxd[i] : g_xd[i];
    return nil;
}
static id<MTLComputePipelineState> ml_xd_gu_pipe(const ml_mat *wg, uint64_t off_g, const ml_mat *wu, uint64_t off_u) {
    if (g_xdpack == nil || g_xd_job == nil) return nil;
    if (wg->type != wu->type || wg->n_in != wu->n_in || wg->n_out != wu->n_out || wg->row_bytes != wu->row_bytes) return nil;
    if (wg->n_in % 256 != 0 || wg->n_out % 4 != 0 || off_g % 16 != 0 || off_u % 16 != 0 || wg->row_bytes % 4 != 0 || wg->row_bytes > 1088) return nil;
    for (int i = 0; i < N_XD; i++) if (wg->type == XD_TYPE[i]) return g_xdgu[i];
    return nil;
}
static id<MTLComputePipelineState> ml_xd_8_pipe(const ml_mat *w, uint64_t proj_off) {
    if (g_xdpack == nil || g_xd_job == nil) return nil;
    if (w->n_in % 256 != 0 || w->n_out % 8 != 0 || proj_off % 16 != 0 || w->row_bytes % 4 != 0 || w->row_bytes > 544) return nil;   // 8 rows: XR_STAGE = 4352
    for (int i = 0; i < N_XD; i++) if (w->type == XD_TYPE[i]) return g_xd8[i];
    return nil;
}
static void ml_xd_pack(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> z, uint32_t n) {
    [enc setComputePipelineState:g_xdpack];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:z offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// It takes 0.4 s, so it runs beside the model's loading; ml_dot_wait collects it.
static dispatch_group_t g_dot_job;
static id<MTLComputePipelineState> g_dot_new, g_dotg_new;
static void ml_dot_start(id<MTLDevice> dev, id<MTLLibrary> lib) {
    if (g_dot_job != nil || (getenv("SG_MM_DOT") != NULL && atoi(getenv("SG_MM_DOT")) == 0)) return;
    g_dot_job = dispatch_group_create();
    dispatch_group_async(g_dot_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool { g_dot_new = sg_dot_make(dev, lib, false); }
    });
    dispatch_group_async(g_dot_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool { id<MTLCommandQueue> q = ml_check_queue(dev); (void)sg_dattn_open(dev, q, 256, SG_DA_Q8); (void)sg_dfit_open(dev, q); }   // Qwen4's attention and block scores
    });
    if (g_dotwg == nil || (getenv("SG_MMQG_DOT") != NULL && atoi(getenv("SG_MMQG_DOT")) == 0)) return;
    dispatch_group_async(g_dot_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool { g_dotg_new = sg_dot_make(dev, lib, true); }
    });
}
static void ml_dot_wait(void) {
    if (g_dot_job == nil || g_dot != nil) return;
    dispatch_group_wait(g_dot_job, DISPATCH_TIME_FOREVER);
    if (g_dot_new == nil) return;
    ml_hold(g_dot_new);
    sg_prof_name(g_dot_new, "mm_dot");
    g_dot = g_dot_new;
    if (g_dotg_new == nil) return;
    ml_hold(g_dotg_new);
    sg_prof_name(g_dotg_new, "mm_dotg");
    g_dotg = g_dotg_new;
}

static bool ml_few_rpd(id<MTLComputeCommandEncoder> enc, const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff, uint32_t x_stride,
                       id<MTLBuffer> y, NSUInteger yoff, uint32_t y_stride, uint32_t T);
static void ml_mm(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, const ml_mat *w,
                  id<MTLBuffer> x, NSUInteger xoff, uint32_t x_stride,
                  id<MTLBuffer> y, NSUInteger yoff, uint32_t y_stride,
                  uint32_t T, id<MTLBuffer> tok_idx, NSUInteger toff) {
    // The packed-fp16 tile (mm_qp; SG_MM_HP=0 keeps f32) takes products with at
    // least 256 input columns and 512 output rows; smaller ones were slower in
    // fp16. Against llama.cpp over 1121 positions fp16 and f32 agree equally
    // (1079 and 1073 same top tokens, KL 0.0078). SG_MM_HP_MIN_OUT=0 or
    // SG_MM_HP_MIN_IN=0 disables that filter.
    static int hp_on = -1, hp_min_out = -1, hp_min_in = -1;
    if (hp_on < 0) hp_on = getenv("SG_MM_HP") == NULL || atoi(getenv("SG_MM_HP")) != 0;
    if (hp_min_out < 0) hp_min_out = getenv("SG_MM_HP_MIN_OUT") ? atoi(getenv("SG_MM_HP_MIN_OUT")) : 512;
    if (hp_min_in < 0) hp_min_in = getenv("SG_MM_HP_MIN_IN") ? atoi(getenv("SG_MM_HP_MIN_IN")) : 256;
    if (T <= g_mm_few_max && ps == g_mmq && tok_idx == nil && w->n_in % 256 == 0) {
        if (ml_few_rpd(enc, w, x, xoff, x_stride, y, yoff, y_stride, T)) return;
        const bool rp = (w->type & 0xff) >= 200;
        const int kernel = !rp ? 0 : w->n_in == 256 ? 3 : w->n_out >= 65536 ? 2 : 1;
        id<MTLComputePipelineState> fp = ml_mm_few(w->type & 0xff, kernel);
        if (fp != nil) {
            static const uint32_t rows[4] = { 4, 8, 12, 16 };   // a threadgroup
            const uint32_t R = rows[kernel];
            uint32_t G = 1;   // enough simdgroups to fill 40 CUs
            if (!rp) while (G < 8 && w->n_out / R * ((T + 3) / 4) * G < 1024 && w->n_in / 256 >= 2 * G) G *= 2;
            else if (kernel == 1) while (G < 4 && w->n_out / R * ((T + 3) / 4) * G < 128 && w->n_in / 512 >= 2 * G) G *= 2;
            const ml_mm_args a = { w->type, w->n_in, w->n_out, T, x_stride, y_stride, 0, 0, w->row_bytes };
            [enc setComputePipelineState:fp];
            [enc setBuffer:w->buf offset:w->off atIndex:0];
            [enc setBuffer:x offset:xoff atIndex:1];
            [enc setBuffer:y offset:yoff atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setThreadgroupMemoryLength:G * R * 16 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((w->n_out + R - 1) / R, (T + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(32 * G, 1, 1)];
            return;
        }
    }
    const uint32_t ngrid = ((w->n_out + 63) / 64) * ((T + 63) / 64);
    if (hp_on && ps == g_mmq && g_mmqh != nil && w->off % 8 == 0) {   // F16/BF16 rows are read as 8-byte vectors
        // a few rows past a multiple of 64 (hc down: 260) would cost a whole
        // column of tiles: they get narrow ones
        const uint32_t rem = w->n_out % 64;
        if (g_mmqpt != nil && g_mm_part != nil && w->n_in >= 2048 && w->n_out > 64 && rem > 0 && rem <= 16) {
            ml_mat m = *w, t = *w;
            m.n_out = w->n_out - rem;
            t.n_out = rem;
            t.off += (NSUInteger)m.n_out * w->row_bytes;
            ml_mm(enc, ps, &m, x, xoff, x_stride, y, yoff, y_stride, T, tok_idx, toff);
            ml_mm(enc, g_mmqpt, &t, x, xoff, x_stride, y, yoff + (NSUInteger)m.n_out * 4, y_stride, T, tok_idx, toff);
            return;
        }
        // tall and narrow products (n_in >= 2048) take it unless they are split over k below
        if ((w->n_out >= (uint32_t)hp_min_out && w->n_in >= (uint32_t)hp_min_in) || (w->n_in >= 2048 && ngrid >= 160)) ps = g_mmqh;
        else if (g_dot != nil && g_dot_x != nil && T >= 1024 && w->n_in >= 2048 && w->n_out >= 256) ps = g_mmqh;   // narrow, but fast enough in int8
    }
    const ml_mm_args a = { w->type, w->n_in, w->n_out, T, x_stride, y_stride, tok_idx != nil, 0, w->row_bytes };
    static int unp_min = -1;   // tokens from which unpacking once pays; SG_MM_UNP=0: never
    if (unp_min < 0) unp_min = getenv("SG_MM_UNP") ? atoi(getenv("SG_MM_UNP")) : 1024;
    const uint32_t zst = (w->n_in + 31) / 32 * 32 + 32;   // rows not a power of two apart
    if (ps == g_mmqh && g_mm_unp != nil && g_mmunp != nil && g_mmfp != nil && unp_min > 0 && T >= (uint32_t)unp_min &&
        tok_idx == nil && w->n_in % 32 == 0 && xoff % 16 == 0 && x_stride % 4 == 0) {
        if (g_dot != nil && g_dot_x != nil && g_dotw != nil && g_dotx != nil &&
            ml_mm_dot(enc, w, x, xoff, x_stride, y, yoff, y_stride, T, &a)) return;
        const uint32_t fit = (uint32_t)(g_mm_unp.length / ((NSUInteger)zst * 2)) / 64 * 64, parts = (w->n_out + fit - 1) / fit;
        const uint32_t step = ((w->n_out + parts - 1) / parts + 63) & ~63u;
        for (uint32_t r0 = 0; r0 < w->n_out; r0 += step) {
            ml_mm_args b = a;
            b.n_out = w->n_out - r0 < step ? w->n_out - r0 : step;
            [enc setComputePipelineState:g_mmunp];
            [enc setBuffer:w->buf offset:w->off + (NSUInteger)r0 * w->row_bytes atIndex:0];
            [enc setBuffer:g_mm_unp offset:0 atIndex:1];
            [enc setBytes:&b length:sizeof(b) atIndex:2];
            [enc setBytes:&zst length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(w->n_in / 16, b.n_out, 1) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
            [enc setComputePipelineState:g_mmfp];
            [enc setBuffer:g_mm_unp offset:0 atIndex:0];
            [enc setBuffer:x offset:xoff atIndex:1];
            [enc setBuffer:y offset:yoff + (NSUInteger)r0 * 4 atIndex:2];
            [enc setBytes:&b length:sizeof(b) atIndex:3];
            [enc setBytes:&zst length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((b.n_out + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        return;
    }
    [enc setComputePipelineState:ps];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBuffer:x offset:xoff atIndex:1];
    [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(tok_idx != nil ? tok_idx : x) offset:(tok_idx != nil ? toff : 0) atIndex:4];
    // Split-K when the 64x64 grid is too small to fill 40 CUs (8192 -> 260:
    // 30 threadgroups, 477 GFLOP/s). SG_MM_SPLITK=0 turns it off.
    static int sk_on = -1;
    if (sk_on < 0) sk_on = getenv("SG_MM_SPLITK") == NULL || atoi(getenv("SG_MM_SPLITK")) != 0;
    const bool tail = ps == g_mmqpt;   // ml_mm above checked its shape
    if (tail || (sk_on && ps == g_mmq && g_mmqsk != nil && g_mm_part != nil && ngrid < 160 && w->n_in >= 2048)) {
        uint32_t ns = (240 + ngrid - 1) / ngrid;
        if (ns > w->n_in / 512) ns = w->n_in / 512;
        if (ns > 8) ns = 8;
        const uint32_t slice = ((w->n_in + ns - 1) / ns + 255) / 256 * 256;
        ns = (w->n_in + slice - 1) / slice;
        if (ns >= 2 && (uint64_t)ns * T * w->n_out <= ML_MM_PART_FLOATS) {
            ml_mm_args b = a;
            b.pad = slice;
            static int skp_on = -1;   // SG_MM_SKP=0: fp32 slices
            if (skp_on < 0) skp_on = getenv("SG_MM_SKP") == NULL || atoi(getenv("SG_MM_SKP")) != 0;
            const bool skp = skp_on && g_mmqskp != nil && w->off % 8 == 0;
            [enc setComputePipelineState:tail ? g_mmqpt : skp ? g_mmqskp : g_mmqsk];
            [enc setBuffer:g_mm_part offset:0 atIndex:2];
            [enc setBytes:&b length:sizeof(b) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w->n_out + 63) / 64, (T + 63) / 64, ns)
                threadsPerThreadgroup:MTLSizeMake(tail ? 32 : skp ? 128 : 256, 1, 1)];
            [enc setComputePipelineState:g_mmsum];
            [enc setBuffer:g_mm_part offset:0 atIndex:0];
            [enc setBuffer:y offset:yoff atIndex:1];
            [enc setBytes:&w->n_out length:4 atIndex:2];
            [enc setBytes:&T length:4 atIndex:3];
            [enc setBytes:&ns length:4 atIndex:4];
            [enc setBytes:&y_stride length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(w->n_out, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            return;
        }
    }
    // tile shape from the pipeline: mm_q 64x64, mm_q84 128x64, mm_q88 128x128
    const NSUInteger tr = ps == g_mmq84 || ps == g_mmq88 ? 128 : 64, tt = ps == g_mmq88 ? 128 : 64;
    [enc dispatchThreadgroups:MTLSizeMake((w->n_out + tr - 1) / tr, (T + tt - 1) / tt, 1)
        threadsPerThreadgroup:MTLSizeMake(ps == g_mmqh ? 128 : 256, 1, 1)];
}

// Splits a matvec across G warps per output row when the matrix has too few
// rows to fill the GPU (measured on the 5600M: short matrices are latency
// bound, long ones are already bandwidth bound). G is capped by the number of
// quant blocks per row, since extra warps would have nothing to do.
static uint32_t ml_mv_split_g(uint32_t type, uint32_t n_in, uint32_t n_out) {
    const uint32_t blk = (type == 0 || type == 1 || type == 30) ? 32
                       : (type == 8) ? 32 : (type == 20) ? 32 : 256;
    const uint32_t nb = n_in / blk;
    uint32_t G;
    if (n_out <= 320) G = 8;
    else if (n_out <= 768) G = 4;
    else if (n_out <= 2560) G = n_in >= 1024 ? 4 : 2;
    else if (n_out <= 5120) G = 4;
    else G = 1;
    if (G > nb) G = nb;
    if (G > 16) G = 16;
    return G < 1 ? 1 : G;
}

// One token through the repacked matrices in int8 (mv_rpd). pack: x is rounded by
// a dispatch of its own, which pays from 4,096 rows on; nar: rows of 256 weights.
typedef struct { uint32_t type, G; bool pack, nar; } ml_rpd_kind;
#define N_RPD 13
static const ml_rpd_kind RPD[N_RPD] = {
    { 245, 1, true, false }, { 246, 1, true, false }, { 246, 1, false, true },
    { 208, 1, false, false }, { 208, 2, false, false }, { 208, 8, false, false }, { 208, 1, false, true },
    { 244, 1, true, false }, { 244, 2, true, false },
    { 252, 1, true, false }, { 252, 2, true, false },
    { 245, 2, true, false },
    { 214, 1, true, false }
};
static id<MTLComputePipelineState> g_rpd[N_RPD], g_rpdpack, g_mvf32, g_mvbf16;
static id<MTLBuffer> g_rpdx;
static dispatch_group_t g_rpd_job;
#define RPD_X 16384   // widest x, of one token
static id<MTLFunction> ml_rpd_fn(id<MTLLibrary> lib, NSString *name, const ml_rpd_kind *k) {
    const uint32_t four = 4;
    const bool inl = !k->pack;
    NSError *err = nil;
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&k->type type:MTLDataTypeUInt atIndex:20]; [cv setConstantValue:&four type:MTLDataTypeUInt atIndex:21];
    [cv setConstantValue:&k->G type:MTLDataTypeUInt atIndex:22];
    [cv setConstantValue:&inl type:MTLDataTypeBool atIndex:24]; [cv setConstantValue:&k->nar type:MTLDataTypeBool atIndex:25];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:cv error:&err];
    if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|t=%u|G=%u|i=%d|n=%d", (unsigned long long)sg_src_hash(), k->type, k->G, (int)inl, (int)k->nar];
    return fn;
}
static void ml_rpd_encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, const ml_rpd_kind *k, const ml_mat *w,
                          id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> y, NSUInteger yoff) {
    if (k->pack) {
        [enc setComputePipelineState:g_rpdpack];
        [enc setBuffer:x offset:xoff atIndex:0]; [enc setBuffer:g_rpdx offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(w->n_in / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc setComputePipelineState:ps];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    if (k->pack) [enc setBuffer:g_rpdx offset:0 atIndex:1]; else [enc setBuffer:x offset:xoff atIndex:1];
    [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:3]; [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:4];
    [enc setThreadgroupMemoryLength:128 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(w->n_out / (k->nar ? 16 : 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * k->G, 1, 1)];
}
static uint64_t ml_rp_rb(uint32_t type, uint32_t n_in) {
    const uint32_t nb = n_in / 256;
    if (type == 208) return (n_in / 32 * 34 + 15) & ~15u;
    if (type == 214) return (uint64_t)nb * 210;
    const uint32_t blk = type == 244 ? 152 : type == 245 ? 184 : type == 246 ? 216 : 144;
    return ((uint64_t)nb * blk + 15) & ~15u;
}
static void ml_rp_init_scales(uint32_t type, uint32_t n_in, uint64_t rb, uint32_t n_out, uint8_t *buf) {
    const uint32_t nb = n_in / 256;
    for (uint32_t r = 0; r < n_out; r++) {
        uint8_t *p = buf + r * rb;
        const uint32_t n = (type == 208 || type == 252) ? n_in / 32 : (type == 244 || type == 245) ? nb * 2 : nb;
        for (uint32_t i = 0; i < n; i++) {
            const __fp16 d = (__fp16)((float)(1 + arc4random_uniform(1000)) * 1e-4f);
            uint8_t *dst = type == 208 ? p + n_in + i * 2 :
                           type == 214 ? p + n_in / 32 * 26 + i * 2 :
                           type == 244 ? p + i / 2 * 152 + 144 + (i % 2) * 2 :
                           type == 245 ? p + i / 2 * 184 + 176 + (i % 2) * 2 :
                           type == 252 ? p + (i / 8) * 144 + 128 + (i % 8) * 2 :
                                         p + i * 216 + 208;
            memcpy(dst, &d, 2);
        }
    }
}
// The kernel against matvec_rp, which is not patched: random rows, and values that int8 holds exactly.
static bool ml_rpd_check(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLComputePipelineState> ps, const ml_rpd_kind *k) {
    const uint32_t n_in = k->nar ? 256 : k->G == 8 ? 8192 : k->G == 2 ? (k->type == 208 ? 2048 : 4096) : k->type == 208 ? 512 : 4096, n_out = 64, nb = n_in / 256;
    const uint64_t rb = ml_rp_rb(k->type, n_in);
    NSError *err = nil;
    const ml_rpd_kind plain = { k->type, k->G, false, false };
    id<MTLFunction> f = ml_rpd_fn(lib, @"matvec_rp", &plain);
    id<MTLComputePipelineState> old = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    id<MTLBuffer> wb = [dev newBufferWithLength:rb * n_out options:0], x = [dev newBufferWithLength:n_in * 4 options:0], z = [dev newBufferWithLength:n_in * 2 options:0], y = [dev newBufferWithLength:n_out * 8 options:0];
    if (old == nil || wb == nil || x == nil || z == nil || y == nil) return false;
    arc4random_buf(wb.contents, wb.length);
    ml_rp_init_scales(k->type, n_in, rb, n_out, wb.contents);
    float *X = x.contents, most = 0;
    for (uint32_t i = 0; i < n_in; i += 16) {
        const float s = 1.0f / (float)(1u << arc4random_uniform(6));
        for (uint32_t j = 0; j < 16; j++) X[i + j] = (float)((int)arc4random_uniform(255) - 127) * s;
        X[i + arc4random_uniform(16)] = 127 * s;
    }
    const ml_mat w = { wb, 0, k->type | nb << 8, n_in, n_out, rb };
    id<MTLCommandBuffer> cb = [ml_check_queue(dev) commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (k->pack) {
        [enc setComputePipelineState:g_rpdpack]; [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:z offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n_in / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    const ml_rpd_kind nopack = { k->type, k->G, false, k->nar };   // z is packed above, not in the buffer of the engine
    ml_rpd_encode(enc, ps, &nopack, &w, k->pack ? z : x, 0, y, 0);
    ml_rpd_encode(enc, old, &plain, &w, x, 0, y, n_out * 4);
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    const float *Y = y.contents;
    for (uint32_t i = 0; i < n_out; i++) most = fmaxf(most, fabsf(Y[n_out + i]));
    for (uint32_t i = 0; i < n_out; i++) if (!(fabsf(Y[i] - Y[n_out + i]) <= 2e-5f * most)) return false;
    return most > 0;
}
static void ml_rpd_start(id<MTLDevice> dev, id<MTLLibrary> lib) {
    if (g_rpd_job != nil || (getenv("SG_RPDOT") != NULL && atoi(getenv("SG_RPDOT")) == 0)) return;
    NSError *err = nil;
    g_mvf32 = ml_pipe(dev, lib, @"matvec_f32", &err);
    g_mvbf16 = ml_pipe(dev, lib, @"matvec_bf16", &err);
    if (!ml_repack_on()) return;
    g_rpdpack = ml_pipe(dev, lib, @"rpd_pack", &err);
    g_rpdx = [dev newBufferWithLength:RPD_X / 32 * 48 * 2 options:MTLResourceStorageModePrivate];
    if (g_rpdpack == nil || g_rpdx == nil) return;
    g_rpd_job = dispatch_group_create();
    for (int i = 0; i < N_RPD; i++)
        dispatch_group_async(g_rpd_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ @autoreleasepool {
            char why[160] = "";
            const uint32_t perms = RPD[i].type == 252 ? 64 : 0;
            id<MTLComputePipelineState> ps = sg_dot_load(dev, ml_rpd_fn(lib, @"mv_rpd", &RPD[i]), 32, perms, why, sizeof(why));
            if (ps != nil && !ml_rpd_check(dev, lib, ps, &RPD[i])) { ps = nil; snprintf(why, sizeof(why), "wrong results"); }
            if (ps == nil) fprintf(stderr, "gen: no 8-bit matvec for type %u, kind %d (%s)\n", RPD[i].type, i, why);
            else sg_prof_name(ps, "mv_rpd");
            ml_hold(ps);
            g_rpd[i] = ps;
        } });
}
// -1: this matrix keeps its float kernel
static int ml_rpd_pick(const ml_mat *w) {
    if (g_rpd_job == nil || w->n_out % 4 != 0 || w->n_in > RPD_X) return -1;
    const uint32_t t = w->type & 0xff;
    int i = -1;
    if (t == 245) i = w->n_out >= 4096 ? 0 : (w->n_in >= 4096 && w->n_out >= 1024) ? 11 : -1;
    else if (t == 244) i = w->n_out >= 4096 ? 7 : (w->n_in >= 2048 && w->n_out >= 512) ? 8 : -1;
    else if (t == 252) i = w->n_out >= 4096 ? 9 : (w->n_in >= 2048 && w->n_out >= 512) ? 10 : -1;
    else if (t == 246 && (w->n_out >= 4096 || w->n_in >= 4096) && w->n_in >= 1024) i = 1;
    else if (t == 214 && w->n_out >= 65536 && w->n_in >= 1024) i = 12;
    else if (t == 246 && w->n_in == 256 && w->n_out % 16 == 0) i = 2;
    else if (t == 208 && w->n_in == 256 && w->n_out % 16 == 0) i = 6;
    else if (t == 208 && w->n_out >= 128) i = w->n_in >= 8192 ? 5 : w->n_in >= 2048 && w->n_out <= 1024 ? 4 : 3;
    if (i < 0) return -1;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ dispatch_group_wait(g_rpd_job, DISPATCH_TIME_FOREVER); });
    return g_rpd[i] != nil ? i : -1;
}

// The 2 to 4 tokens of a drafted step in int8 (few_rpd), compiled when there is a drafter.
typedef struct { uint32_t type, T, G; bool nar; } ml_frd_kind;
static const ml_frd_kind FRD[] = {   // 4 tokens do more work a read: one simdgroup is enough on many rows
    { 244, 2, 2, false }, { 244, 3, 2, false }, { 244, 4, 1, false }, { 244, 4, 2, false },
    { 245, 2, 2, false }, { 245, 3, 2, false }, { 245, 4, 1, false }, { 245, 4, 2, false },
    { 246, 2, 2, false }, { 246, 3, 2, false }, { 246, 4, 1, false }, { 246, 4, 2, false },
    { 246, 2, 1, true }, { 246, 3, 1, true }, { 246, 4, 1, true },
    { 252, 2, 2, false }, { 252, 3, 2, false }, { 252, 4, 1, false }, { 252, 4, 2, false },
    { 208, 2, 1, false }, { 208, 3, 1, false }, { 208, 4, 1, false },
    { 208, 2, 2, false }, { 208, 3, 2, false }, { 208, 4, 2, false },
    { 208, 2, 1, true }, { 208, 3, 1, true }, { 208, 4, 1, true },
    { 214, 2, 2, false }, { 214, 3, 1, false }, { 214, 4, 1, false } };
#define N_FRD (sizeof(FRD) / sizeof(FRD[0]))
static id<MTLComputePipelineState> g_frd[N_FRD], g_frdx;
static id<MTLBuffer> g_mv2_y;   // [2 * max_n_out] Private scratch for ml_mv2 few_rpd(T=2)
static dispatch_group_t g_frd_job;
static id<MTLFunction> ml_frd_fn(id<MTLLibrary> lib, const ml_frd_kind *k) {
    const uint32_t four = 4;
    NSError *err = nil;
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&k->type type:MTLDataTypeUInt atIndex:20]; [cv setConstantValue:&four type:MTLDataTypeUInt atIndex:21];
    [cv setConstantValue:&k->G type:MTLDataTypeUInt atIndex:22]; [cv setConstantValue:&k->nar type:MTLDataTypeBool atIndex:25];
    [cv setConstantValue:&k->T type:MTLDataTypeUInt atIndex:26];
    id<MTLFunction> fn = [lib newFunctionWithName:@"few_rpd" constantValues:cv error:&err];
    if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|t=%u|G=%u|n=%d|T=%u", (unsigned long long)sg_src_hash(), k->type, k->G, (int)k->nar, k->T];
    return fn;
}
static void ml_frd_encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, const ml_frd_kind *k, const ml_mat *w, id<MTLBuffer> z,
                          id<MTLBuffer> x, NSUInteger xoff, uint32_t x_stride, id<MTLBuffer> y, NSUInteger yoff, uint32_t y_stride) {
    const uint32_t xa[2] = { x_stride / 4, w->n_in / 32 };
    [enc setComputePipelineState:g_frdx];
    [enc setBuffer:x offset:xoff atIndex:0]; [enc setBuffer:z offset:0 atIndex:1]; [enc setBytes:xa length:sizeof(xa) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(w->n_in / 32, k->T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    const ml_mm_args a = { w->type, w->n_in, w->n_out, k->T, x_stride, y_stride, 0, 0, w->row_bytes };
    [enc setComputePipelineState:ps];
    [enc setBuffer:w->buf offset:w->off atIndex:0]; [enc setBuffer:z offset:0 atIndex:1]; [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3]; [enc setThreadgroupMemoryLength:128 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(w->n_out / (k->nar ? 16 : 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * k->G, 1, 1)];
}
// against mm_few_rp, which is not patched
static bool ml_frd_check(id<MTLDevice> dev, id<MTLComputePipelineState> ps, const ml_frd_kind *k) {
    const uint32_t n_in = k->nar ? 256 : k->type == 208 ? (k->G == 1 ? 512 : 8192) : 4096, n_out = 64, nb = n_in / 256, T = k->T, xs = n_in + 32;
    const uint64_t rb = ml_rp_rb(k->type, n_in);
    id<MTLBuffer> wb = [dev newBufferWithLength:rb * n_out options:0], x = [dev newBufferWithLength:xs * T * 4 options:0], z = [dev newBufferWithLength:n_in / 32 * 48 * T options:0],
                  y = [dev newBufferWithLength:n_out * T * 8 options:0];
    id<MTLComputePipelineState> old = ml_mm_few(k->type, k->nar ? 3 : 1);
    if (old == nil || wb == nil || x == nil || z == nil || y == nil) return false;
    arc4random_buf(wb.contents, wb.length);
    ml_rp_init_scales(k->type, n_in, rb, n_out, wb.contents);
    float *X = x.contents, most = 0;
    for (uint32_t i = 0; i < xs * T; i += 16) {
        const float s = 1.0f / (float)(1u << arc4random_uniform(6));
        for (uint32_t j = 0; j < 16; j++) X[i + j] = (float)((int)arc4random_uniform(255) - 127) * s;
        X[i + arc4random_uniform(16)] = 127 * s;
    }
    const ml_mat w = { wb, 0, k->type | nb << 8, n_in, n_out, rb };
    const uint32_t R = k->nar ? 16 : 8;
    const ml_mm_args a = { w.type, n_in, n_out, T, xs, n_out, 0, 0, rb };
    id<MTLCommandBuffer> cb = [ml_check_queue(dev) commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    ml_frd_encode(enc, ps, k, &w, z, x, 0, xs, y, 0, n_out);
    [enc setComputePipelineState:old];
    [enc setBuffer:wb offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:y offset:n_out * T * 4 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3]; [enc setThreadgroupMemoryLength:R * 16 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_out / R, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    const float *Y = y.contents;
    for (uint32_t i = 0; i < n_out * T; i++) most = fmaxf(most, fabsf(Y[n_out * T + i]));
    for (uint32_t i = 0; i < n_out * T; i++) if (!(fabsf(Y[i] - Y[n_out * T + i]) <= 2e-5f * most)) return false;
    return most > 0;
}
static void ml_frd_start(id<MTLDevice> dev, id<MTLLibrary> lib) {
    const bool for_df = getenv("SG_DFLASH") != NULL, for_spec = getenv("SG_SPEC") != NULL;
    if (g_frd_job != nil || (!for_df && !for_spec) || !ml_repack_on() || g_rpdx == nil) return;
    if (getenv("SG_FEWDOT") != NULL && atoi(getenv("SG_FEWDOT")) == 0) return;   // 0: mm_few_rp for drafted steps
    NSError *err = nil;
    g_frdx = ml_pipe(dev, lib, @"few_rpx", &err);
    if (g_frdx == nil) return;
    static const uint32_t types[6] = { 208, 214, 244, 245, 246, 252 };   // compiled here: ml_mm_few is not for several threads
    for (int i = 0; i < 6; i++) ml_mm_few(types[i], 1);
    ml_mm_few(246, 3);
    ml_mm_few(208, 3);
    g_frd_job = dispatch_group_create();
    for (size_t i = 0; i < N_FRD; i++) {
        if (!for_df && FRD[i].T != 2) continue;
        dispatch_group_async(g_frd_job, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ @autoreleasepool {
            char why[160] = "";
            const uint32_t perms = FRD[i].type == 252 ? 64 : 0;
            id<MTLComputePipelineState> ps = sg_dot_load(dev, ml_frd_fn(lib, &FRD[i]), 32 * FRD[i].T, perms, why, sizeof(why));
            if (ps != nil && !ml_frd_check(dev, ps, &FRD[i])) { ps = nil; snprintf(why, sizeof(why), "wrong results"); }
            if (ps == nil) fprintf(stderr, "gen: no 8-bit kernel for %u tokens, type %u (%s)\n", FRD[i].T, FRD[i].type, why);
            else sg_prof_name(ps, "few_rpd");
            ml_hold(ps);
            g_frd[i] = ps;
        } });
    }
}
// y = w x for 1 to 4 tokens in int8; false: not this matrix, nothing was encoded
static bool ml_few_rpd(id<MTLComputeCommandEncoder> enc, const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff, uint32_t x_stride,
                       id<MTLBuffer> y, NSUInteger yoff, uint32_t y_stride, uint32_t T) {
    if (g_frd_job == nil || T > 4 || xoff % 16 != 0) return false;
    if (T == 1) {
        const int i = ml_rpd_pick(w);
        if (i >= 0) ml_rpd_encode(enc, g_rpd[i], &RPD[i], w, x, xoff, y, yoff);
        return i >= 0;
    }
    const uint32_t t = w->type & 0xff;
    const bool nar = (t == 246 || t == 208) && w->n_in == 256;
    if (w->n_out % (nar ? 16 : 4) != 0 || w->n_in * T > RPD_X * 2 || x_stride % 4 != 0 || w->n_out < 128 || (!nar && w->n_in < 512)) return false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ dispatch_group_wait(g_frd_job, DISPATCH_TIME_FOREVER); });
    const uint32_t G = nar || w->n_in < 2048 ? 1 : t == 214 ? (T == 2 ? 2 : 1) : T == 4 && t != 208 && w->n_out >= 2048 ? 1 : 2;
    for (size_t i = 0; i < N_FRD; i++) {
        if (FRD[i].type != t || FRD[i].T != T || FRD[i].G != G || FRD[i].nar != nar || g_frd[i] == nil) continue;
        ml_frd_encode(enc, g_frd[i], &FRD[i], w, g_rpdx, x, xoff, x_stride, y, yoff, y_stride);
        return true;
    }
    return false;
}

static void ml_mv_fast(ml_ctx *C, id<MTLComputeCommandEncoder> enc,
                       const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff,
                       id<MTLBuffer> y, NSUInteger yoff) {
    // the vectorized decoders read x as float4: keep it 16-byte aligned
    if (xoff % 16 != 0) {
        fprintf(stderr, "ml_mv_fast: x offset %lu not 16-byte aligned\n", (unsigned long)xoff);
        abort();
    }
    const uint32_t rt = w->type & 0xff;
    const int rpd = ml_rpd_pick(w);
    if (rpd >= 0) {
        if (sg_prof_on()) {
            char tag[64];
            snprintf(tag, sizeof(tag), "rpd %s %ux%u", sg_ggml_type_name(rt >= 244 ? rt - 232 : rt - 200), w->n_in, w->n_out);
            sg_prof_tag(tag);
        }
        ml_rpd_encode(enc, g_rpd[rpd], &RPD[rpd], w, x, xoff, y, yoff);
        return;
    }
    if (g_mvf32 != nil && w->type == 0 && w->n_in % 256 == 0 && w->n_in >= 512 && w->n_out % 4 == 0 && w->row_bytes % 16 == 0 && w->off % 16 == 0) {
        if (sg_prof_on()) {
            char tag[64];
            snprintf(tag, sizeof(tag), "f32 %ux%u", w->n_in, w->n_out);
            sg_prof_tag(tag);
        }
        [enc setComputePipelineState:g_mvf32];
        [enc setBuffer:w->buf offset:w->off atIndex:0]; [enc setBuffer:x offset:xoff atIndex:1]; [enc setBuffer:y offset:yoff atIndex:2];
        [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:3]; [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:4];
        [enc setThreadgroupMemoryLength:128 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(w->n_out / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (g_mvbf16 != nil && w->type == 30 && w->n_in % 256 == 0 && w->n_in >= 512 && w->n_out % 4 == 0 && w->row_bytes % 8 == 0 && w->off % 8 == 0) {
        if (sg_prof_on()) {
            char tag[64];
            snprintf(tag, sizeof(tag), "bf16 %ux%u", w->n_in, w->n_out);
            sg_prof_tag(tag);
        }
        [enc setComputePipelineState:g_mvbf16];
        [enc setBuffer:w->buf offset:w->off atIndex:0]; [enc setBuffer:x offset:xoff atIndex:1]; [enc setBuffer:y offset:yoff atIndex:2];
        [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:3]; [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:4];
        [enc setThreadgroupMemoryLength:128 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(w->n_out / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (w->type == 13 && C->mvq5 != nil && w->n_in % 256 == 0 && w->n_in >= 1024 && w->n_out % 4 == 0 && w->n_out >= 4096) {
        if (sg_prof_on()) {
            char tag[64];
            snprintf(tag, sizeof(tag), "q5 Q5_K %ux%u", w->n_in, w->n_out);
            sg_prof_tag(tag);
        }
        [enc setComputePipelineState:C->mvq5];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBuffer:x offset:xoff atIndex:1];
        [enc setBuffer:y offset:yoff atIndex:2];
        [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:3];
        [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(w->n_out / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    if (rt >= 200 && w->n_out % 4 == 0) {
        // enough simdgroups to fill 40 CUs, at least two chunks per lane
        uint32_t G = 1;
        while (G < 8 && w->n_out / 4 * G < 1024 && w->n_in / 32 / (32 * G) >= 2) G *= 2;
        const uint32_t ti = rt == 208 ? 0 : rt == 213 ? 1 : rt == 214 ? 2 : rt == 244 ? 3 : rt == 245 ? 4 : rt == 246 ? 5 : 6;
        const uint32_t gi = G == 1 ? 0 : G == 2 ? 1 : G == 4 ? 2 : 3;
        if (sg_prof_on()) {
            char tag[64];
            snprintf(tag, sizeof(tag), "rp%u %s %ux%u", G, sg_ggml_type_name(rt >= 244 ? rt - 232 : rt - 200), w->n_in, w->n_out);
            sg_prof_tag(tag);
        }
        [enc setComputePipelineState:C->mvrp[ti][gi]];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBuffer:x offset:xoff atIndex:1];
        [enc setBuffer:y offset:yoff atIndex:2];
        [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:3];
        [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:4];
        [enc setThreadgroupMemoryLength:128 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(w->n_out / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * G, 1, 1)];
        return;
    }
    // 4 rows per simdgroup for the vectorized formats on tall matrices and on
    // the 256-wide HC up-projections (SG_MVR_DENSE=0 disables): x is loaded
    // once per 4 rows. mvbench: Q6_K head 2970 -> 2306 us, attn_q 78 -> 54,
    // hc up 19.8 -> 11.4, ssm_out 45 -> 33; Q5_K gains nothing, so it keeps
    // the 1-row kernel.
    static int mvr_dense = -1;
    if (mvr_dense < 0) mvr_dense = getenv("SG_MVR_DENSE") == NULL || atoi(getenv("SG_MVR_DENSE")) != 0;
    const bool vec4 = w->type == 14 || w->type == 17 || w->type == 22 || w->type == 18;
    if (mvr_dense && vec4 && w->n_in % 256 == 0 && w->n_out % 4 == 0 &&
        (w->n_out >= 4096 || w->n_in == 256 || w->n_in >= 4096)) {
        if (sg_prof_on()) {
            char tag[64];
            snprintf(tag, sizeof(tag), "mvr4 %s %ux%u", sg_ggml_type_name(w->type), w->n_in, w->n_out);
            sg_prof_tag(tag);
        }
        [enc setComputePipelineState:C->mvr4];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBuffer:x offset:xoff atIndex:1];
        [enc setBuffer:y offset:yoff atIndex:2];
        [enc setBytes:&w->type length:sizeof(w->type) atIndex:3];
        [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:4];
        [enc setBytes:&w->n_out length:sizeof(w->n_out) atIndex:5];
        [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(w->n_out / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    const uint32_t G = ml_mv_split_g(w->type, w->n_in, w->n_out);
    if (sg_prof_on()) {
        char tag[64];
        snprintf(tag, sizeof(tag), "mv%s %s %ux%u", G <= 1 ? "" : "_sw",
                 sg_ggml_type_name(w->type), w->n_in, w->n_out);
        sg_prof_tag(tag);
    }
    if (G <= 1) {
        ml_mv(enc, C->mv, w, x, xoff, y, yoff);
        return;
    }
    [enc setComputePipelineState:C->sw];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBuffer:x offset:xoff atIndex:1];
    [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&w->type length:sizeof(w->type) atIndex:3];
    [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:4];
    [enc setBytes:&w->n_out length:sizeof(w->n_out) atIndex:5];
    [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:6];
    [enc setBytes:&G length:sizeof(G) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(w->n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * G, 1, 1)];
}

static void ml_vcopy_enc(id<MTLComputeCommandEncoder> enc, ml_ctx *C, id<MTLBuffer> src,
                         NSUInteger soff, id<MTLBuffer> dst, NSUInteger doff, uint32_t n_words);

// y = W x and y2 = W x2 in one dispatch (a speculative pair), same kernel
// choice as ml_mv_fast. SG_MV2=0 runs two ml_mv_fast instead.
static void ml_mv2(ml_ctx *C, id<MTLComputeCommandEncoder> enc, const ml_mat *w,
                   id<MTLBuffer> x, id<MTLBuffer> y, id<MTLBuffer> x2, id<MTLBuffer> y2) {
    static int on = -1;
    if (on < 0) on = getenv("SG_MV2") == NULL || atoi(getenv("SG_MV2")) != 0;
    if (on && (w->type & 0xff) >= 200 && g_frd_job != nil && g_rpdpack != nil && g_rpdx != nil) {
        const uint32_t t = w->type & 0xff;
        const bool nar = (t == 246 || t == 208) && w->n_in == 256;
        if (w->n_out % (nar ? 16 : 4) == 0 && w->n_in * 2 <= RPD_X * 2 && w->n_out >= 128 && (nar || w->n_in >= 512)) {
            static dispatch_once_t once2;
            dispatch_once(&once2, ^{ dispatch_group_wait(g_frd_job, DISPATCH_TIME_FOREVER); });
            const uint32_t G = nar || w->n_in < 2048 ? 1 : 2;
            size_t fi = N_FRD;
            for (size_t i = 0; i < N_FRD; i++)
                if (FRD[i].type == t && FRD[i].T == 2 && FRD[i].G == G && FRD[i].nar == nar && g_frd[i] != nil) { fi = i; break; }
            const NSUInteger ybytes = (NSUInteger)w->n_out * 2 * sizeof(float);
            if (fi < N_FRD && (g_mv2_y == nil || g_mv2_y.length < ybytes)) {
                g_mv2_y = [C->dev newBufferWithLength:ybytes options:MTLResourceStorageModePrivate];
                ml_hold(g_mv2_y);
            }
            if (fi < N_FRD && g_mv2_y != nil) {
                const uint32_t nc = w->n_in / 32;
                [enc setComputePipelineState:g_rpdpack];
                [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:g_rpdx offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:x2 offset:0 atIndex:0]; [enc setBuffer:g_rpdx offset:(NSUInteger)nc * 48 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                const ml_mm_args a = { w->type, w->n_in, w->n_out, 2, w->n_in, w->n_out, 0, 0, w->row_bytes };
                [enc setComputePipelineState:g_frd[fi]];
                [enc setBuffer:w->buf offset:w->off atIndex:0]; [enc setBuffer:g_rpdx offset:0 atIndex:1];
                [enc setBuffer:g_mv2_y offset:0 atIndex:2]; [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc setThreadgroupMemoryLength:128 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(w->n_out / (nar ? 16 : 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * G, 1, 1)];
                ml_vcopy_enc(enc, C, g_mv2_y, 0, y, 0, w->n_out);
                ml_vcopy_enc(enc, C, g_mv2_y, (NSUInteger)w->n_out * sizeof(float), y2, 0, w->n_out);
                return;
            }
        }
    }
    if (!on || (w->type & 0xff) >= 200) {
        ml_mv_fast(C, enc, w, x, 0, y, 0);
        ml_mv_fast(C, enc, w, x2, 0, y2, 0);
        return;
    }
    const bool vec4 = w->type == 14 || w->type == 17 || w->type == 22 || w->type == 18;
    const bool r4 = vec4 && w->n_in % 256 == 0 && w->n_out % 4 == 0 &&
                    (w->n_out >= 4096 || w->n_in == 256 || w->n_in >= 4096);
    const uint32_t G = r4 ? 1 : ml_mv_split_g(w->type, w->n_in, w->n_out);
    if (sg_prof_on()) {
        char tag[64];
        snprintf(tag, sizeof(tag), "%s %s %ux%u", r4 ? "mvr4x2" : G <= 1 ? "mvx2" : "mv_swx2",
                 sg_ggml_type_name(w->type), w->n_in, w->n_out);
        sg_prof_tag(tag);
    }
    [enc setComputePipelineState:r4 ? C->mvr42 : G <= 1 ? C->mv2 : C->sw2];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&w->type length:sizeof(w->type) atIndex:3];
    [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:4];
    [enc setBytes:&w->n_out length:sizeof(w->n_out) atIndex:5];
    [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:6];
    if (r4 || G <= 1) {
        [enc setBuffer:x2 offset:0 atIndex:7];
        [enc setBuffer:y2 offset:0 atIndex:8];
    } else {
        [enc setBytes:&G length:sizeof(G) atIndex:7];
        [enc setBuffer:x2 offset:0 atIndex:8];
        [enc setBuffer:y2 offset:0 atIndex:9];
    }
    [enc dispatchThreadgroups:MTLSizeMake(r4 ? w->n_out / 4 : w->n_out, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * G, 1, 1)];
}

// Prefill matvec: T <= 8 activation rows against one weight matrix.
static void ml_mv_multi(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                        const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff,
                        id<MTLBuffer> y, NSUInteger yoff, uint32_t T) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBuffer:x offset:xoff atIndex:1];
    [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&w->type length:sizeof(w->type) atIndex:3];
    [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:4];
    [enc setBytes:&w->n_out length:sizeof(w->n_out) atIndex:5];
    [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:6];
    [enc setBytes:&T length:sizeof(T) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(w->n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void ml_vcopy(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                    id<MTLBuffer> src, NSUInteger soff,
                    id<MTLBuffer> dst, NSUInteger doff, uint32_t n) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:src offset:soff atIndex:0];
    [enc setBuffer:dst offset:doff atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ml_un(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                  id<MTLBuffer> x, id<MTLBuffer> y, uint32_t n) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ml_grms(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                    id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y,
                    uint32_t n, uint32_t hc, float eps, id<MTLComputePipelineState> ps_tg) {
    const bool tg = ps_tg != nil && n % 4 == 0;
    [enc setComputePipelineState:tg ? ps_tg : ps];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&eps length:sizeof(eps) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg ? 256 : 32, 1, 1)];
}

// rows consecutive spans of `rowspan` elements, one simdgroup each
static void ml_rmsrows(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                       id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y,
                       uint32_t rowspan, uint32_t rows, float eps) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&rowspan length:sizeof(rowspan) atIndex:3];
    [enc setBytes:&eps length:sizeof(eps) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void ml_conv(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                    id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> hist, id<MTLBuffer> y,
                    uint32_t n_ch, uint32_t k, uint32_t dil) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:hist offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:&n_ch length:sizeof(n_ch) atIndex:4];
    [enc setBytes:&k length:sizeof(k) atIndex:5];
    [enc setBytes:&dil length:sizeof(dil) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((n_ch + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ml_gdn(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                   id<MTLBuffer> S, id<MTLBuffer> k, id<MTLBuffer> q,
                   id<MTLBuffer> v, NSUInteger voff, id<MTLBuffer> decay, id<MTLBuffer> beta,
                   id<MTLBuffer> out, uint32_t head, uint32_t n_k, float scale, uint32_t n_v) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:S offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:q offset:0 atIndex:2];
    [enc setBuffer:v offset:voff atIndex:3];
    [enc setBuffer:decay offset:0 atIndex:4];
    [enc setBuffer:beta offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    [enc setBytes:&head length:sizeof(head) atIndex:7];
    [enc setBytes:&n_k length:sizeof(n_k) atIndex:8];
    [enc setBytes:&scale length:sizeof(scale) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(head, 1, 1)];
}

typedef struct { float maxd, maxr; double min_cos; } ml_diff;

static void ml_diff_init(ml_diff *d) { d->maxd = 0.0f; d->maxr = 0.0f; d->min_cos = 1.0; }

static void ml_diff_acc(ml_diff *d, const float *ref, const float *got, uint32_t n) {
    float md = 0.0f, mv = 0.0f;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        const float diff = fabsf(ref[i] - got[i]);
        if (diff > md) md = diff;
        if (fabsf(ref[i]) > mv) mv = fabsf(ref[i]);
        ab += (double)ref[i] * got[i];
        aa += (double)ref[i] * ref[i];
        bb += (double)got[i] * got[i];
    }
    const float rel = md / (mv > 1e-30f ? mv : 1.0f);
    if (md > d->maxd) d->maxd = md;
    if (rel > d->maxr) d->maxr = rel;
    const double cos = ab / sqrt(aa * bb + 1e-30);
    if (cos < d->min_cos) d->min_cos = cos;
}

static bool ml_diff_ok(const char *name, const ml_diff *d, uint32_t n) {
    const bool ok = (d->maxd <= 1e-5f || d->maxr <= 1e-4f) && d->min_cos >= 0.99999;
    printf("%-7s layer:  n=%-5u max|d|=%.3g max|rel|=%.3g cos=%.9f %s\n", name, n,
           (double)d->maxd, (double)d->maxr, d->min_cos, ok ? "OK" : "FAIL");
    return ok;
}

// Creates every kernel pipeline the layer harness needs.
// The kernels and host tables bake in this model's routing shape: router_topk
// gives each of 32 lanes at most 8 logits and keeps 8 selections, the grouped
// expert args carry 8 offsets, and loc/counts tables are sized for 256 experts.
// A model outside that shape would make kernels return early (stale outputs)
// or overflow host arrays, so refuse it up front.
static bool ml_shape_ok(const sg_hparams *h) {
    if (!sg_model_routing_shape_ok(h)) {   // loc and the kernels use a 256-expert stride
        const uint32_t ne = h != NULL ? h->n_expert : 0, nu = h != NULL ? h->n_expert_used : 0;
        fprintf(stderr, "metal: unsupported routing shape %u experts / %u used "
                        "(need 256 experts, 1 to 8 used)\n", ne, nu);
        return false;
    }
    return true;
}

// Router indices come back from the GPU. A NaN logit makes router_topk emit
// 0xFFFFFFFF, which the host would use as a table index; reject it instead.
static bool ml_topk_ok(const uint32_t *topk, uint32_t n, uint32_t n_expert, uint32_t il) {
    for (uint32_t i = 0; i < n; i++) {
        if (topk[i] >= n_expert) {
            fprintf(stderr, "router: layer %u slot %u returned expert %u (>= %u) - "
                            "non-finite router logits?\n", il, i, topk[i], n_expert);
            return false;
        }
    }
    return true;
}

static bool ml_pipes_init(ml_ctx *C, id<MTLDevice> dev, id<MTLLibrary> lib) {
    if (!ml_shape_ok(C->h)) return false;
    typedef struct { id<MTLComputePipelineState> __strong *dst; __unsafe_unretained NSString *name; } ml_pjob;
    ml_pjob jobs[128];
    size_t nj = 0;
#define ADD_P(slot, nm) do { jobs[nj++] = (ml_pjob){ &(slot), (nm) }; } while (0)
    ADD_P(C->mv, @"matvec"); ADD_P(C->silu, @"silu"); ADD_P(C->sigmoid, @"sigmoid"); ADD_P(C->softmax, @"softmax_f32");
    ADD_P(C->router, @"router_topk"); ADD_P(C->grms, @"grouped_rmsnorm_w"); ADD_P(C->rms, @"rmsnorm_w");
    ADD_P(C->conv, @"conv1d_step"); ADD_P(C->gdn, @"gdn_delta_step");
    id<MTLComputePipelineState> gdn_sg = nil, gdn_s4 = nil, gdn_s4b = nil;
    ADD_P(gdn_sg, @"gdn_delta_step_sg"); ADD_P(gdn_s4, @"gdn_delta_step_sg4"); ADD_P(gdn_s4b, @"gdn_delta_step_sg4_bak");
    ADD_P(C->gdnp, @"gdn_params"); ADD_P(C->pgate, @"ple_gate"); ADD_P(C->hcmix, @"hc_mix_combine");
    ADD_P(C->hccomb, @"hc_combine"); ADD_P(C->l2n, @"l2norm");
    if (ml_small_fast()) {
        const uint32_t ne = C->h->n_expert, nu = C->h->n_expert_used;
        if (ne <= 256 && ne % 32 == 0 && nu <= 32) ADD_P(C->topkr, @"router_topk_rank");
        if (C->h->ssm_d_state % 128 == 0 && C->h->ssm_d_key == C->h->ssm_n_group * C->h->ssm_d_state) {
            ADD_P(C->l2qk, @"l2norm_qk");
            ADD_P(C->gdnpre, @"gdn_pre");
            ADD_P(C->ssmpost, @"ssm_post");
        }
        ADD_P(C->acc8hc, @"moe_accum8_hccomb");
        ADD_P(C->smxdp, @"silu_mul_xdpack");
    }
    ADD_P(C->ssmg, @"ssm_gates"); ADD_P(C->mulsig, @"mul_sigmoid"); ADD_P(C->silumul, @"silu_mul");
    ADD_P(C->rope, @"rope_neox"); ADD_P(C->attn, @"attn_sel"); ADD_P(C->sscal, @"scale_silu");
    ADD_P(C->axpy, @"axpy"); ADD_P(C->axpyg, @"axpy_gate"); ADD_P(C->dot, @"dot_f32");
    ADD_P(C->qgnorm, @"q_gate_norm"); ADD_P(C->mvm, @"matvec_multi"); ADD_P(C->gather, @"moe_gather");
    ADD_P(C->accum, @"moe_accum"); ADD_P(C->vcopy, @"vcopy"); ADD_P(C->vcopy4, @"vcopy4"); ADD_P(C->sw, @"matvec_sw");
    ADD_P(C->mvg, @"matvec_group"); ADD_P(C->axpys, @"axpy_set"); ADD_P(C->acc8, @"moe_accum8");
    ADD_P(C->dotsig, @"dot_sigmoid");
    const bool old_small = getenv("SG_OLD_SMALL") != NULL;
    if (!old_small) { ADD_P(C->grms_tg, @"grouped_rmsnorm_tg"); ADD_P(C->dotsig_tg, @"dot_sigmoid_tg"); }
    ADD_P(C->axpgc, @"axpyg_hccomb"); ADD_P(C->ka, @"keepalive"); ADD_P(C->mvgx, @"matvec_group_x");
    ADD_P(C->acc8x, @"moe_accum8_x"); ADD_P(C->cpl, @"copy_list"); ADD_P(C->mvgxr, @"matvec_group_xr");
    ADD_P(C->mvgxr2, @"matvec_group_xr2"); ADD_P(C->mvgxf, @"matvec_group_xf"); ADD_P(C->mvgxfl, @"matvec_group_xf_lut");
    ADD_P(C->mmq, @"mm_q"); ADD_P(C->gdnseq, @"gdn_seq");
    if (getenv("SG_GDN_ROW") == NULL || atoi(getenv("SG_GDN_ROW")) != 0) ADD_P(C->gdnrow, @"gdn_seq_rows");
    ADD_P(C->gdnfew, @"gdn_few"); ADD_P(C->convseq, @"conv1d_seq"); ADD_P(C->convpar, @"conv1d_silu_par"); ADD_P(C->convhs, @"conv1d_hist_save"); ADD_P(C->mmqg, @"mm_qg");
    ADD_P(C->t_grms, @"t_grms"); ADD_P(C->t_ssil, @"t_scale_silu"); ADD_P(C->t_hcmix, @"t_hcmix");
    ADD_P(C->t_ssmg, @"t_ssm_gates"); ADD_P(C->t_l2n, @"t_l2norm"); ADD_P(C->t_mulsig, @"t_mulsig"); ADD_P(C->t_rmsmulsig, @"t_rms_mulsig");
    ADD_P(C->t_hccomb, @"t_hccomb");
    ADD_P(C->t_topk, C->h->n_expert == 256 && C->h->n_expert_used <= 32 ? @"t_router_topk8" : @"t_router_topk");
    ADD_P(C->t_ffncomb, @"t_ffn_comb"); ADD_P(C->t_qgn, @"t_q_gate_norm"); ADD_P(C->t_rope, @"t_rope_neox");
    ADD_P(C->t_rope3, @"t_rope_neox3"); ADD_P(C->t_attn, @"t_attn_causal"); ADD_P(C->t_attn_flash, @"t_attn_flash");
    ADD_P(C->t_attn_pair, @"t_attn_pair"); ADD_P(C->t_attn_psel, @"t_attn_pair_sel");
    ADD_P(C->attn_part, @"attn_part"); ADD_P(C->attn_few, @"attn_part_few"); ADD_P(C->attn_fews, @"attn_part_few_sel");
    ADD_P(C->attn_merge, @"attn_merge"); ADD_P(C->t_attn_fsel, @"t_attn_flash_sel");
    ADD_P(C->t_ipool, @"t_idx_pool"); ADD_P(C->t_ipool3, @"t_idx_pool3"); ADD_P(C->t_iscore, @"t_idx_score");
    ADD_P(C->t_iscoremm, @"t_idx_score_mm");
    ADD_P(C->t_isel, getenv("SG_SEL_OLD") != NULL ? @"t_idx_select" : @"t_idx_select_few");
    ADD_P(C->t_iexp, @"t_sel_expand"); ADD_P(C->t_pgate, @"t_ple_gate");
    ADD_P(C->mmqg32, @"mm_qg32"); ADD_P(C->mmq84, @"mm_q84"); ADD_P(C->mmqgb, @"mm_qgb");
    if (getenv("SG_MMQG_HP") == NULL || atoi(getenv("SG_MMQG_HP")) != 0) {
        ADD_P(C->mmqgp32, @"mm_qgp32"); ADD_P(C->mmqgp16, @"mm_qgp16");
    }
    ADD_P(C->mmqg44, @"mm_qg44"); ADD_P(C->mmqg82, @"mm_qg82"); ADD_P(C->mmqg84, @"mm_qg84");
    ADD_P(C->t_grms4, @"t_grms4"); ADD_P(C->mmq88, @"mm_q88"); ADD_P(C->mmqdb, @"mm_qdb");
    ADD_P(C->mmqh, @"mm_qp"); ADD_P(C->kvq, @"kvq_store"); ADD_P(C->kvqd, @"kvq_load");
    ADD_P(g_mmqsk, @"mm_qsk"); ADD_P(g_mmqskp, @"mm_qskp"); ADD_P(g_mmqpt, @"mm_qpt");
    ADD_P(g_mmsum, @"mm_sum"); ADD_P(g_mmunp, @"mm_unp"); ADD_P(g_mmfp, @"mm_fp");
    ADD_P(g_dotw, @"dot_w"); ADD_P(g_dotwg, @"dot_wg"); ADD_P(g_dotx, @"dot_x"); ADD_P(g_xdpack, @"xd_pack");
    ADD_P(C->mv2, @"matvec2"); ADD_P(C->sw2, @"matvec_sw2"); ADD_P(C->capa, @"cap_alloc"); ADD_P(C->capm, @"cap_merge");
#undef ADD_P
    ml_pjob *const jp = jobs;
    dispatch_apply(nj, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { @autoreleasepool {
        NSError *le = nil;
        *jp[i].dst = ml_pipe(dev, lib, jp[i].name, &le);
    } });
    {
        const uint32_t head = C->h->ssm_d_state;
        const bool fits = gdn_sg != nil && gdn_sg.threadExecutionWidth == 32 && head % 32 == 0 &&
                          head <= 256 && head <= gdn_sg.maxTotalThreadsPerThreadgroup;
        if (fits && getenv("SG_GDN_ROW") == NULL) C->gdn = gdn_sg;
        fprintf(stderr, "gdn: %s kernel\n", C->gdn == gdn_sg ? "simdgroup-row" : "per-thread-row");
        if (C->gdn == gdn_sg && gdn_s4 != nil && gdn_s4.threadExecutionWidth == 32 && head % 128 == 0 &&
            head <= gdn_s4.maxTotalThreadsPerThreadgroup && ml_small_fast()) {
            C->gdn = gdn_s4;
            C->gdn_bak = gdn_s4b;
        }
    }
    if (C->topkr != nil && C->topkr.maxTotalThreadsPerThreadgroup < C->h->n_expert) C->topkr = nil;
    C->lib = lib;
    g_mmq84 = C->mmq84;
    g_mmqh = C->mmqh;
    g_mmq = C->mmq;
    g_mm_lib = lib;
    if (getenv("SG_MM_FEW") != NULL) g_mm_few_max = (uint32_t)atoi(getenv("SG_MM_FEW"));
    if (g_dotw != nil && g_dotx != nil) ml_dot_start(dev, lib);
    ml_xd_start(dev, lib);
    ml_rpd_start(dev, lib);
    ml_frd_start(dev, lib);
    if (g_mm_part == nil)
        g_mm_part = [dev newBufferWithLength:(NSUInteger)ML_MM_PART_FLOATS * sizeof(float)
                                     options:MTLResourceStorageModePrivate];
    g_mmq88 = C->mmq88;
    NSError *err = nil;
    C->mvr4  = pipeline_r(dev, lib, @"matvec_r", 4, &err);
    C->mvr42 = pipeline_r(dev, lib, @"matvec_r2", 4, &err);
    if (ml_repack_on()) {
        const uint32_t four = 4;
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&four type:MTLDataTypeUInt atIndex:21];
        id<MTLFunction> f = [lib newFunctionWithName:@"matvec_q5" constantValues:cv error:&err];
        C->mvq5 = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
        if (C->mvq5 == nil) fprintf(stderr, "matvec_q5: %s\n", err.description.UTF8String);
        else sg_prof_name(C->mvq5, "matvec_q5");
        __block _Atomic bool rp_bad = false;
        dispatch_apply(28, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) { @autoreleasepool {
            static const uint32_t RT[7] = { 208, 213, 214, 244, 245, 246, 252 };
            const int t = (int)(idx / 4), g = (int)(idx % 4);
            const uint32_t f4 = 4, G = 1u << g;
            NSError *le = nil;
            MTLFunctionConstantValues *rcv = [MTLFunctionConstantValues new];
            [rcv setConstantValue:&RT[t] type:MTLDataTypeUInt atIndex:20];
            [rcv setConstantValue:&f4 type:MTLDataTypeUInt atIndex:21];
            [rcv setConstantValue:&G type:MTLDataTypeUInt atIndex:22];
            id<MTLFunction> rf = [lib newFunctionWithName:@"matvec_rp" constantValues:rcv error:&le];
            id<MTLComputePipelineState> rps = rf ? [dev newComputePipelineStateWithFunction:rf error:&le] : nil;
            if (rps == nil) {
                fprintf(stderr, "matvec_rp: %s\n", le.description.UTF8String);
                atomic_store_explicit(&rp_bad, true, memory_order_relaxed);
                return;
            }
            sg_prof_name(rps, "matvec_rp");
            C->mvrp[t][g] = rps;
        } });
        if (atomic_load(&rp_bad)) return false;
    }
    if (C->mv == nil || C->silu == nil || C->sigmoid == nil || C->softmax == nil || C->router == nil ||
        C->grms == nil || C->rms == nil || C->conv == nil || C->gdn == nil || C->gdnp == nil ||
        C->pgate == nil || C->hcmix == nil || C->hccomb == nil || C->l2n == nil || C->ssmg == nil ||
        C->mulsig == nil || C->silumul == nil || C->rope == nil || C->attn == nil ||
        C->t_attn == nil || C->t_attn_flash == nil ||
        C->attn_part == nil || C->attn_few == nil || C->attn_fews == nil || C->attn_merge == nil || C->t_attn_fsel == nil || C->t_ipool == nil || C->t_ipool3 == nil || C->t_rope3 == nil || C->t_iscore == nil || C->t_isel == nil || C->t_iexp == nil || C->sscal == nil ||
        C->axpy == nil || C->axpyg == nil || C->dot == nil || C->qgnorm == nil ||
        C->mvm == nil || C->gather == nil || C->accum == nil || C->vcopy == nil ||
        C->sw == nil || C->mvg == nil || C->axpys == nil || C->acc8 == nil ||
        C->dotsig == nil || C->axpgc == nil || C->ka == nil || C->mvgx == nil || C->acc8x == nil || C->cpl == nil || C->mvgxr == nil || C->mvgxr2 == nil || C->mvr4 == nil || C->mv2 == nil || C->sw2 == nil || C->mvr42 == nil || C->capa == nil || C->capm == nil) {
        printf("pipeline failed: %s\n", [[err description] UTF8String]);
        return false;
    }
    return true;
}

// after the layers are loaded: the expert prompt kernels for the types in use
static void ml_spec_init(ml_ctx *C, const ml_layer *LS) {
    if (C->lib == nil || (getenv("SG_MM_SPEC") != NULL && atoi(getenv("SG_MM_SPEC")) == 0)) return;
    const double t0 = now_s();
    for (uint32_t il = 0; il < C->h->n_layer; il++)
        for (int p = 0; p < 3; p++)
            for (int k = 0; k < 3; k++) {
                void *from = (__bridge void *)(k == 2 ? g_dotwg : k ? C->mmqgp16 : C->mmqgp32);
                const uint32_t type = LS[il].geom[p].type;
                uint32_t i = 0;
                while (i < g_n_spec && (g_spec[i].from != from || g_spec[i].type != type)) i++;
                if (from == NULL || i < g_n_spec || i == ML_SPEC_MAX) continue;
                g_spec[i].from = from;
                g_spec[i].type = type;
                g_n_spec++;
            }
    dispatch_apply(g_n_spec, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        NSError *err = nil;
        NSString *fn = g_spec[i].from == (__bridge void *)g_dotwg ? @"dot_wg" : g_spec[i].from == (__bridge void *)C->mmqgp16 ? @"mm_qgp16" : @"mm_qgp32";
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&g_spec[i].type type:MTLDataTypeUInt atIndex:23];
        id<MTLFunction> f = [C->lib newFunctionWithName:fn constantValues:cv error:&err];
        g_spec[i].to = f ? [C->dev newComputePipelineStateWithFunction:f error:&err] : nil;
        if (g_spec[i].to == nil)
            fprintf(stderr, "%s type %u: %s\n", fn.UTF8String, g_spec[i].type, err.localizedDescription.UTF8String);
    });
    for (uint32_t i = 0; i < g_n_spec; i++)
        if (g_spec[i].to != nil) sg_prof_name(g_spec[i].to, g_spec[i].from == (__bridge void *)g_dotwg ? "dot_wg" : g_spec[i].from == (__bridge void *)C->mmqgp16 ? "mm_qgp16" : "mm_qgp32");
    printf("gen: %u expert prompt kernels compiled in %.2f s\n", g_n_spec, now_s() - t0);
}

static bool ml_layer_load(ml_ctx *C, ml_layer *L, uint32_t il, ml_store *store) {
    const sg_hparams *h = C->h;
    char nm[128];
    memset(L, 0, sizeof(*L));
    L->il = il;
    L->is_recr = h->is_recr[il];
    L->store = store;

#define ML_V(field, fmt) do { \
        snprintf(nm, sizeof(nm), fmt, il); \
        L->field = ml_load_vec(C->dev, C->m, nm); \
        if (L->field == nil) return false; \
        if (strcmp(#field, "ik_norm") != 0) L->field = ml_vec_private(C, L->field); \
    } while (0)
#define ML_M(field, fmt, row0, nrows) do { \
        snprintf(nm, sizeof(nm), fmt, il); \
        if (!ml_load(C->dev, C->queue, C->m, nm, (row0), (nrows), &L->field)) return false; \
    } while (0)

    ML_V(hc_attn_norm, "blk.%u.hc_attn_norm.weight");
    ML_V(hc_ffn_norm,  "blk.%u.hc_ffn_norm.weight");
    ML_M(hc_attn_up, "blk.%u.hc_attn_up.weight", 0, h->n_embd_out);
    ML_M(hc_attn_di, "blk.%u.hc_attn_down_inject.weight", 0, h->n_hc_lr + h->n_hc);
    ML_M(hc_ffn_up, "blk.%u.hc_ffn_up.weight", 0, h->n_embd_out);
    ML_M(hc_ffn_di, "blk.%u.hc_ffn_down_inject.weight", 0, h->n_hc_lr + h->n_hc);

    if (h->is_recr[il]) {
        ML_V(conv_w,   "blk.%u.ssm_conv1d.weight");
        ML_V(dt_b,     "blk.%u.ssm_dt.bias");
        ML_V(ssm_a,    "blk.%u.ssm_a");
        ML_V(ssm_norm, "blk.%u.ssm_norm.weight");
        ML_M(qkv,     "blk.%u.attn_qkv_gate.weight", 0, h->ssm_conv_dim + h->ssm_d_value);
        ML_M(ba,      "blk.%u.ssm_beta_alpha.weight", 0, 2 * h->ssm_dt_rank);
        ML_M(ssm_out, "blk.%u.ssm_out.weight", 0, h->n_embd);
    } else {
        const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
        ML_V(q_norm, "blk.%u.attn_q_norm.weight");
        ML_V(k_norm, "blk.%u.attn_k_norm.weight");
        ML_M(wq, "blk.%u.attn_q.weight", 0, nh * 2 * hd);
        ML_M(wk, "blk.%u.attn_k.weight", 0, nkv * hd);
        ML_M(wv, "blk.%u.attn_v.weight", 0, nkv * hd);
        ML_M(wo, "blk.%u.attn_output.weight", 0, h->n_embd);
        if (h->compress_ratio[il] > 0) {
            ML_M(wiq, "blk.%u.indexer.q_proj.weight", 0, h->indexer_n_head * h->indexer_head_size);
            ML_M(wik, "blk.%u.indexer.k_proj.weight", 0, h->indexer_head_size);
            ML_V(iq_norm, "blk.%u.indexer.q_norm.weight");
            ML_V(ik_norm, "blk.%u.indexer.k_norm.weight");
        }
    }

    // MoE
    ML_V(shexp_inp, "blk.%u.ffn_gate_inp_shexp.weight");
    ML_M(router, "blk.%u.ffn_gate_inp.weight", 0, h->n_expert);
    ML_M(sg, "blk.%u.ffn_gate_shexp.weight", 0, h->n_ff_shexp);
    ML_M(su, "blk.%u.ffn_up_shexp.weight", 0, h->n_ff_shexp);
    ML_M(sd, "blk.%u.ffn_down_shexp.weight", 0, h->n_embd);
    if (store != NULL) {
        // cache mode: only the per-projection geometry inside a record
        uint64_t off = 0;
        for (int t = 0; t < 3; t++) {
            const sg_gguf_tensor_info *ti =
                sg_model_findf(C->m, "blk.%u.%s", il,
                               t == 0 ? "ffn_gate_exps.weight"
                                      : t == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight");
            sg_matrix v;
            const uint32_t n_rows = t == 2 ? h->n_embd : h->n_ff_exp;
            if (ti == NULL || !sg_model_matrix_at(C->m, ti, 0, n_rows, &v)) return false;
            L->geom[t] = (ml_mat){ nil, 0, v.type, v.n_in, v.n_out, v.row_bytes };
            L->proj_off[t] = off;
            off += (uint64_t)v.n_out * v.row_bytes;
        }
    } else {
        ML_M(ge, "blk.%u.ffn_gate_exps.weight", 0, h->n_ff_exp * h->n_expert);
        ML_M(ue, "blk.%u.ffn_up_exps.weight", 0, h->n_ff_exp * h->n_expert);
        ML_M(de, "blk.%u.ffn_down_exps.weight", 0, h->n_embd * h->n_expert);
    }

    if (h->has_ple && il == h->ple_layer) {
        ML_V(ple_norm_k, "blk.%u.ple_norm_key.weight");
        ML_V(ple_norm_q, "blk.%u.ple_norm_query.weight");
        ML_V(ple_norm_c, "blk.%u.ple_norm_conv.weight");
        ML_V(ple_conv_w, "blk.%u.ple_conv1d.weight");
        ML_M(ple_k, "blk.%u.ple_key.weight", 0, h->n_embd_out);
        ML_M(ple_v, "blk.%u.ple_value.weight", 0, h->n_embd);
        const sg_gguf_tensor_info *tt = sg_model_find(C->m, "per_layer_token_embd.weight");
        if (tt == NULL || tt->n_dims < 2) return false;
        L->ple_tab = sg_gguf_tensor_data(C->m->g, tt);
        L->ple_row_bytes = sg_gguf_tensor_nbytes(tt) / tt->dims[1];
        L->ple_type = tt->type;
    }
#undef ML_V
#undef ML_M
    return true;
}

// A GPU-only activation buffer: Private (VRAM), zero-filled once. Small
// latency-bound kernels (norms, gates, conv step) cannot hide a PCIe round
// trip the way big matvecs do. SG_ACT_SHARED=1 restores Shared.
static id<MTLBuffer> ml_alloc0(id<MTLDevice> dev, size_t n_floats);
static uint64_t g_act_bytes;   // VRAM taken by ml_alloc_act so far
// Most prompt tokens per tile: SG_TILE, or the size of the equal tiles the
// prompt is cut into (at most ML_TILE_AUTO), so short prompts take less VRAM.
static uint32_t g_tile_auto = 1024;
static void ml_tile_size_for(uint32_t n_prompt) {
    const uint32_t nt = n_prompt ? (n_prompt + ML_TILE_AUTO - 1) / ML_TILE_AUTO : 1;
    g_tile_auto = ((n_prompt + nt - 1) / nt + 63) / 64 * 64;
    if (g_tile_auto < 64) g_tile_auto = 64;
}
static uint32_t ml_tile_cap(void) { return getenv("SG_TILE") ? (uint32_t)atoi(getenv("SG_TILE")) : g_tile_auto; }
static id<MTLBuffer> ml_alloc_act(ml_ctx *C, size_t n_floats) {
    static int shared = -1;
    if (shared < 0) {
        shared = getenv("SG_ACT_SHARED") != NULL;
        fprintf(stderr, "act: GPU-only activations in %s memory\n",
                shared ? "Shared (host, SG_ACT_SHARED)" : "Private (VRAM)");
    }
    if (shared) return ml_alloc0(C->dev, n_floats);
    const NSUInteger nbytes = (NSUInteger)(n_floats ? n_floats : 1) * sizeof(float);
    id<MTLBuffer> b = [C->dev newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
    if (b == nil) return nil;
    g_act_bytes += nbytes;
    ml_hold(b);
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b range:NSMakeRange(0, nbytes) value:0];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? nil : b;
}

static bool ml_act_init(ml_ctx *C, ml_act *A) {
    const sg_hparams *h = C->h;
    id<MTLDevice> dev = C->dev;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, lr = h->n_hc_lr;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank;
    const uint32_t conv_dim = h->ssm_conv_dim, value_dim = h->ssm_d_value;
    const uint32_t nff = h->n_ff_exp > h->n_ff_shexp ? h->n_ff_exp : h->n_ff_shexp;
    const uint32_t pn = h->ple_n_heads * h->ple_head_dim;

    A->topk_off  = 0;
    A->res       = ml_alloc(dev, hcd);
    A->xn        = ml_alloc_act(C, hcd);
    A->lo        = ml_alloc(dev, lr + hc);
    A->gate      = ml_alloc_act(C, hcd);
    A->inject    = ml_alloc(dev, hc);
    A->inj_buf   = A->inject;
    A->inj_off   = 0;
    A->ssm_bak   = nil;
    A->mixed     = ml_alloc(dev, n);
    A->out       = ml_alloc_act(C, n);
    A->h1        = ml_alloc_act(C, nff);
    A->h2        = ml_alloc_act(C, nff);
    A->eh1       = ml_alloc_act(C, 8 * h->n_ff_exp);
    A->eh2       = ml_alloc_act(C, 8 * h->n_ff_exp);
    A->eout      = ml_alloc_act(C, 8 * n);
    A->moe       = ml_alloc(dev, n);
    A->qkvz      = ml_alloc_act(C, conv_dim + value_dim);
    A->ba        = ml_alloc_act(C, 2 * n_v);
    A->gates     = ml_alloc_act(C, 2 * n_v);
    A->decay     = ml_alloc_act(C, n_v);
    A->beta      = ml_alloc_act(C, n_v);
    A->conv      = ml_alloc_act(C, conv_dim);
    A->q         = ml_alloc_act(C, h->ssm_d_key);
    A->k         = ml_alloc_act(C, h->ssm_d_key);
    A->attn      = ml_alloc_act(C, value_dim);
    A->tmp       = ml_alloc_act(C, value_dim);
    A->normed    = ml_alloc_act(C, value_dim);
    A->logits    = ml_alloc_act(C, h->n_expert);
    A->topk_i    = ml_alloc_bytes(dev, h->n_expert_used * sizeof(uint32_t));
    A->topk_p    = ml_alloc(dev, h->n_expert_used);
    A->shared_gate = ml_alloc_act(C, 1);
    A->conv_state = ml_alloc(dev, (size_t)3 * conv_dim);
    A->ssm_state  = ml_alloc(dev, (size_t)n_v * head * head);
    A->ple_emb   = ml_alloc(dev, pn);
    A->ple_key   = ml_alloc_act(C, hcd);
    A->ple_q     = ml_alloc_act(C, hcd);
    A->ple_val   = ml_alloc_act(C, n);
    A->ple_gated = ml_alloc_act(C, hcd);
    A->ple_conv  = ml_alloc_act(C, hcd);
    A->ple_hist  = ml_alloc(dev, (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * hcd);

    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t kv_dim = nkv * hd, idx_dim = h->indexer_head_size;
    A->qfull      = ml_alloc_act(C, nh * 2 * hd);
    A->qn         = ml_alloc_act(C, nh * hd);
    A->kn         = g_kv_dev ? ml_alloc_act(C, kv_dim) : ml_alloc(dev, kv_dim);
    A->vnew       = g_kv_dev ? ml_alloc_act(C, kv_dim) : ml_alloc(dev, kv_dim);
    A->gatev      = ml_alloc_act(C, nh * hd);
    A->idx_q      = g_kv_dev ? ml_alloc_act(C, h->indexer_n_head * idx_dim) : ml_alloc(dev, h->indexer_n_head * idx_dim);
    A->idx_raw    = g_kv_dev ? ml_alloc_act(C, idx_dim) : ml_alloc(dev, idx_dim);
    A->aout       = ml_alloc_act(C, nh * hd);
    A->kv         = ml_alloc(dev, (size_t)(g_kv_dev ? 1 : g_ctx) * kv_dim);   // the layers' own KV replaces it
    A->vv         = ml_alloc(dev, (size_t)(g_kv_dev ? 1 : g_ctx) * kv_dim);
    A->idx_pool   = ml_alloc(dev, ((size_t)ml_max_pools(h) + 8) * idx_dim);
    A->sel_idx    = ml_alloc_bytes(dev, g_ctx * sizeof(uint32_t));
    if (A->sel_idx != nil) {
        uint32_t *si = (uint32_t *)[A->sel_idx contents];
        for (uint32_t j = 0; j < g_ctx; j++) si[j] = j;
    }
    A->sel        = calloc(g_ctx, 1);
    A->idx_raw_h  = calloc((size_t)ML_RAW_ROWS * idx_dim, sizeof(float));
    A->idx_pool_h = calloc(((size_t)ml_max_pools(h) + 8) * idx_dim, sizeof(float));
    A->pool_score_h = calloc(g_ctx + 8, sizeof(float));

    return A->res != nil && A->xn != nil && A->lo != nil && A->gate != nil && A->inject != nil &&
           A->mixed != nil && A->out != nil && A->h1 != nil && A->h2 != nil && A->moe != nil &&
           A->qkvz != nil && A->ba != nil && A->gates != nil && A->decay != nil && A->beta != nil &&
           A->conv != nil && A->q != nil && A->k != nil && A->attn != nil && A->tmp != nil &&
           A->normed != nil && A->logits != nil && A->topk_i != nil && A->topk_p != nil &&
           A->shared_gate != nil && A->conv_state != nil && A->ssm_state != nil &&
           A->ple_emb != nil && A->ple_key != nil && A->ple_q != nil && A->ple_val != nil &&
           A->ple_gated != nil && A->ple_conv != nil && A->ple_hist != nil &&
           A->qfull != nil && A->qn != nil && A->kn != nil && A->vnew != nil && A->gatev != nil &&
           A->idx_q != nil && A->idx_raw != nil && A->aout != nil && A->kv != nil && A->vv != nil &&
           A->idx_pool != nil && A->sel_idx != nil &&
           A->sel != NULL && A->idx_raw_h != NULL && A->idx_pool_h != NULL && A->pool_score_h != NULL;
}

// res[j + s*n] += block[j] * 2*sigmoid(inject[s]/hc)
static void ml_hccomb(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                      id<MTLBuffer> res, id<MTLBuffer> block, id<MTLBuffer> inject, NSUInteger inj_off,
                      uint32_t n, uint32_t hc) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:res offset:0 atIndex:0];
    [enc setBuffer:block offset:0 atIndex:1];
    [enc setBuffer:inject offset:inj_off atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// SG_DFLASH=file: a DFlash 2 drafter (dflash.m) reads the attention input of a
// few layers.
static df_model *g_df;
static void ml_df_tap(id<MTLComputeCommandEncoder> enc, uint32_t il, id<MTLBuffer> x, uint32_t stride, uint32_t T) {
    const int c = g_df != NULL ? df_tap(g_df, il) : -1;
    if (c >= 0) df_tap_rows(g_df, enc, c, x, stride, T);
}

// One HC mixer: grouped rmsnorm, down|inject, scale+silu, up, stream mix.
static void ml_hc_mix(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                      id<MTLBuffer> res, id<MTLBuffer> norm_w,
                      const ml_mat *up, const ml_mat *di,
                      ml_act *A) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr;
    ml_grms(enc, C->grms, res, norm_w, A->xn, n, hc, h->eps, C->grms_tg);
    // When full di (lr+hc) takes the exact same mv_rpd kernel as down (lr), run one dispatch into
    // A->lo[0..lr+hc) so rows 0..lr-1 are bit-identical and inject rides along in the last threadgroup.
    const bool merge_di = (di->n_out == lr + hc) && ml_rpd_pick(di) >= 0;
    if (merge_di) {
        ml_mv_fast(C, enc, di, A->xn, 0, A->lo, 0);
        A->inj_buf = A->lo;
        A->inj_off = (NSUInteger)lr * sizeof(float);
    } else {
        ml_mat down = ml_rows(di, 0, lr);
        ml_mv_fast(C, enc, &down, A->xn, 0, A->lo, 0);
        A->inj_buf = A->inject;
        A->inj_off = 0;
    }
    {
        const float s = 1.0f / (float)hc;
        [enc setComputePipelineState:C->sscal];
        [enc setBuffer:A->lo offset:0 atIndex:0];
        [enc setBytes:&s length:sizeof(s) atIndex:1];
        [enc setBytes:&lr length:sizeof(lr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((lr + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_mv_fast(C, enc, up, A->lo, 0, A->gate, 0);
    {
        [enc setComputePipelineState:C->hcmix];
        [enc setBuffer:A->xn offset:0 atIndex:0];
        [enc setBuffer:A->gate offset:0 atIndex:1];
        [enc setBuffer:A->mixed offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (!merge_di) {
        ml_mat inj = ml_rows(di, lr, hc);
        ml_mv_fast(C, enc, &inj, A->xn, 0, A->inject, 0);
    }
}

// PLE at the PLE layer: rows gathered on the host (the 10.77 GiB table cannot
// be one buffer) exactly as sg_ple_layer does; the rest runs on the GPU.
static bool ml_ple_host(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t token, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t hd = h->ple_head_dim;

    // Prefetch uses the pre-shift history; the shift below belongs to the layer.
    if (L->ple_cache != NULL && !sg_ple_prefetch(L->ple_cache, h, token, prev_tok)) {
        return false;
    }
    uint32_t ctx[8];
    ctx[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < h->ple_ngram; s++) {
        const int64_t prev = cut ? -1 : prev_tok[s - 1];
        cut = cut || prev < 0 || prev == (int64_t)h->ple_eos_token;
        ctx[s] = cut ? h->ple_eos_token : (uint32_t)prev;
    }
    for (uint32_t s = 7; s > 0; s--) prev_tok[s] = prev_tok[s - 1];
    prev_tok[0] = token;

    float *rows_host = (float *)[A->ple_emb contents];
    if (rows_host == NULL) {
        return false;
    }
    if (L->ple_cache != NULL) {
        const uint8_t *rows[SG_MAX_PLE_HEADS];
        if (!sg_ple_wait(L->ple_cache, rows)) {
            return false;
        }
        for (uint32_t i = 0; i < h->ple_n_heads; i++) {
            if (!sg_dequant_row(L->ple_type, rows[i], rows_host + (size_t)i * hd, hd)) {
                return false;
            }
        }
    } else {
        uint32_t hi = 0;
        for (uint32_t ng = 2; ng <= h->ple_ngram; ng++) {
            uint64_t mixv = (uint64_t)ctx[0] * h->ple_layer_multipliers[0];
            for (uint32_t j = 1; j < ng; j++) mixv ^= (uint64_t)ctx[j] * h->ple_layer_multipliers[j];
            for (uint32_t g = 0; g < h->ple_heads_per_ngram; g++, hi++) {
                const uint64_t row = mixv % h->ple_head_vocab[hi] + h->ple_head_offsets[hi];
                if (!sg_dequant_row(L->ple_type, L->ple_tab + (size_t)row * L->ple_row_bytes,
                                    rows_host + (size_t)hi * hd, hd)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// The host gather, then the GPU part. With C->ple_defer the caller runs
// ml_ple_host itself before it commits the command buffer.
static bool ml_ple(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                   uint32_t token, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    if (!C->ple_defer && !ml_ple_host(C, L, A, token, prev_tok)) return false;
    ml_mv_fast(C, enc, &L->ple_k, A->ple_emb, 0, A->ple_key, 0);
    ml_mv_fast(C, enc, &L->ple_v, A->ple_emb, 0, A->ple_val, 0);
    ml_grms(enc, C->grms, A->ple_key, L->ple_norm_k, A->ple_key, n, hc, h->eps, C->grms_tg);
    ml_grms(enc, C->grms, A->res,     L->ple_norm_q, A->ple_q,   n, hc, h->eps, C->grms_tg);
    {
        const float inv = 1.0f / sqrtf((float)n);
        [enc setComputePipelineState:C->pgate];
        [enc setBuffer:A->ple_key offset:0 atIndex:0];
        [enc setBuffer:A->ple_q offset:0 atIndex:1];
        [enc setBuffer:A->ple_val offset:0 atIndex:2];
        [enc setBuffer:A->ple_gated offset:0 atIndex:3];
        [enc setBytes:&n length:sizeof(n) atIndex:4];
        [enc setBytes:&inv length:sizeof(inv) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_grms(enc, C->grms, A->ple_gated, L->ple_norm_c, A->ple_key, n, hc, h->eps, C->grms_tg);
    ml_conv(enc, C->conv, A->ple_key, L->ple_conv_w, A->ple_hist, A->ple_conv,
            hcd, h->ple_conv_kernel, h->ple_ngram);
    ml_un(enc, C->silu, A->ple_conv, A->ple_conv, hcd);
    {
        const float one = 1.0f;
        for (int t = 0; t < 2; t++) {
            id<MTLBuffer> src = t == 0 ? A->ple_gated : A->ple_conv;
            [enc setComputePipelineState:C->axpy];
            [enc setBuffer:A->res offset:0 atIndex:0];
            [enc setBuffer:src offset:0 atIndex:1];
            [enc setBytes:&one length:sizeof(one) atIndex:2];
            [enc setBytes:&hcd length:sizeof(hcd) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((hcd + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    return true;
}

// FFN prelude: HC ffn mix and the router top-k. Writes A->mixed, A->inject,
// A->logits and A->topk_{i,p}; the expert slices need topk on the host, so the
// caller waits before reading them.
static void ml_ffn_pre(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A) {
    const sg_hparams *h = C->h;
    ml_hc_mix(enc, C, A->res, L->hc_ffn_norm, &L->hc_ffn_up, &L->hc_ffn_di, A);
    ml_mv_fast(C, enc, &L->router, A->mixed, 0, A->logits, 0);
    {
        [enc setComputePipelineState:C->topkr != nil ? C->topkr : C->router];
        [enc setBuffer:A->logits offset:0 atIndex:0];
        [enc setBuffer:A->topk_i offset:A->topk_off atIndex:1];
        [enc setBuffer:A->topk_p offset:A->topk_off atIndex:2];
        [enc setBytes:&h->n_expert length:sizeof(h->n_expert) atIndex:3];
        [enc setBytes:&h->n_expert_used length:sizeof(h->n_expert_used) atIndex:4];
        ml_topk_go(enc, C);
    }
}

#define ML_HOST_CHUNK (256ull << 20)
#define ML_MAX_CHUNKS 64   // bits of a chunk mask
#define ML_SUB_CHUNKS 22   // host chunks one submission may use: probe shows 22-23 flat (~0.18 ms), cliff at 24+

typedef struct {
    uint32_t n_slots;
    uint32_t slot_bytes;
    uint64_t base;       // byte offset within the arena buffer
} ml_class;

typedef struct {
    uint8_t  tier;       // 0 host, 1 vram
    uint8_t  cls;
    uint32_t slot;       // vram slot within the class pool
    uint64_t host_off;   // byte offset in the host pool (tier 0)
} ml_loc;

typedef struct {
    uint16_t layer, expert;
} ml_owner;

typedef struct ml_store {
    id<MTLBuffer> arena;
    uint32_t n_cls;           // expert sizes in this file
    uint32_t max_rec;         // the largest
    ml_class cls[ML_MAX_CLS];
    uint32_t cls_used[ML_MAX_CLS];
    ml_owner *owner[ML_MAX_CLS];
    uint32_t limit[ML_MAX_CLS];        // slots participating in swaps (regime control)
    id<MTLBuffer> host_chunks[ML_MAX_CHUNKS];
    void *host_wired[ML_MAX_CHUNKS];
    bool host_track;
    uint32_t n_host_chunks;
    uint32_t n_load;         // layers whose experts are loaded: without the MTP block unless used
    uint64_t host_used;
    ml_loc *loc;
    uint32_t cls_of_layer[SG_MAX_LAYERS];
    // cache state: per-class slot table, host bounce, LRU generation
    struct ml_slot *slots[ML_MAX_CLS];
    id<MTLBuffer> bounce;       // staged victim while H2D reads the incoming host copy
    id<MTLBuffer> stage;        // small Shared source for H2D: blits from a large host
                               // buffer cost ~5 ms per submission on this driver, from
                               // a small one ~0.3 ms, so the CPU copies records here first
    id<MTLFence> fence;         // GPU-side ordering D2H -> H2D -> compute in one command buffer
    // M8 prefill staging: 2 x 16 host records so the next group uploads while
    // the compute queue consumes the current one. Prefill never evicts and
    // never writes back (zero D2H, decode cache untouched).
    id<MTLBuffer> ring;
    uint32_t ring_rec;
    // prefill accounting: token-expert assignments, expert groups, VRAM hits,
    // bytes staged H2D (never written back, never evicted)
    uint64_t pre_assign, pre_groups, pre_hits, pre_h2d;
    double stage_time;               // CPU time copying records into the staging buffer
    uint64_t sync_ssd_expert_reads;   // must stay 0: experts are RAM/VRAM resident
    // Set when a command buffer carrying cache blits fails. The cache is
    // exclusive: an in-place promote overwrites the victim's only VRAM copy, so
    // after a failed buffer the slot map can no longer be trusted either way
    // (committed or not). Every later plan is refused instead of computing on
    // records that may be half-copied.
    bool poisoned;
    // Frequency admission (SG_COLD=1): a decayed use count per (layer, expert),
    // bumped on every routing (prefill and decode). A decode miss is promoted
    // only if its count beats the coldest resident's; otherwise it runs cold
    // from the stage buffer. Victims are the lowest count, LRU on ties.
    bool cold_on;
    uint16_t *freq;               // n_layer * 256 (all blocks, MTP included)
    uint32_t n_layer;
    uint64_t visits, decay_every;
    float *pfreq;                 // n_layer * 256: uses in the prompt, the late ones weighing more (SG_SEED_HALF)
    uint32_t *usage;              // n_layer * 256: uses over this run plus the saved profile (SG_USAGE)
    uint64_t cold_runs, bytes_cold;
    uint64_t gen;
    uint64_t hits, misses, evictions, bytes_h2d, bytes_d2h;
    uint32_t miss_cls[ML_MAX_CLS];
    uint64_t h2d_cls[ML_MAX_CLS], d2h_cls[ML_MAX_CLS];
} ml_store;

typedef struct ml_slot {
    ml_owner own;              // valid when valid
    bool valid;
    bool pinned;
    uint64_t use_gen;
} ml_slot;


// ---- shared FFN tail -------------------------------------------------------
// The caller has already run the HC ffn mix and router (ml_ffn_pre) and waited:
// topk/probs are in A. Fetches, expert compute and the shared expert share one
// command buffer (blits first, then compute) and one wait per wave. The victim
// bounce writeback and slot-map update run after the wait.
//
// Deferred form: ml_ffn_begin encodes and commits the FFN command buffer but
// does not wait; the next command buffer's wait (the next layer's mixer) covers
// it, and ml_ffn_end then does the host-side plan commit. This keeps two command
// buffers in flight so the GPU does not idle between layers. Only used when a
// single wave covers every expert (decode).
typedef struct ml_ffn_pend {
    id<MTLCommandBuffer> cb;
    ml_cache_plan P;
    ml_layer *L;
} ml_ffn_pend;

static bool ml_ffn_begin(ml_ctx *C, ml_layer *L, ml_act *A, ml_ffn_pend *pd);
static bool ml_ffn_end(ml_ctx *C, ml_ffn_pend *pd);

// Call right after committing a mixer command buffer, before waiting on it.
static void ml_drain_pend(ml_ctx *C) {
    if (C->pend_live) {
        C->pend_ok = ml_ffn_end(C, C->pend);
        C->pend_live = false;
    }
}

static bool ml_ffn_compute(ml_ctx *C, ml_layer *L, ml_act *A) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const uint32_t *topk = (const uint32_t *)[A->topk_i contents];
    const float *probs = (const float *)[A->topk_p contents];
    const bool use_store = L->store != NULL;
    if (!ml_topk_ok(topk, h->n_expert_used, h->n_expert, L->il)) return false;
    memset([A->moe contents], 0, n * sizeof(float));   // once, accumulates across waves
    const uint32_t W = L->wave ? L->wave : h->n_expert_used;
    for (uint32_t w0 = 0; w0 < h->n_expert_used; w0 += W) {
        const uint32_t w1 = (w0 + W < h->n_expert_used) ? w0 + W : h->n_expert_used;
        const double tp0 = now_s();
        ml_cache_plan P;
        P.n_plan = 0;
        if (use_store && !ml_cache_plan_build(L->store, L->il, topk + w0, w1 - w0, &P, false)) {
            return false;
        }
        const double tp1 = now_s();
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        if (use_store) ml_cache_encode_blits(L->store, &P, cb);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (use_store && P.n_plan > 0) [enc waitForFence:L->store->fence];
        for (uint32_t i = w0; i < w1; i++) {
            ml_mat wg, wu, wd;
            if (use_store) {
                ml_store *S = L->store;
                const uint32_t c = P.cls;
                const uint64_t rec = S->cls[c].slot_bytes;
                const ml_loc *l = &S->loc[sg_expert_index(L->il, topk[i])];
                bool resident = l->tier == 1 && l->slot < S->cls[c].n_slots;
                uint32_t slot = l->slot;
                if (resident) {
                    const ml_slot *sl = &S->slots[c][slot];
                    resident = sl->valid && sl->own.layer == L->il && sl->own.expert == topk[i];
                }
                if (!resident) {
                    slot = UINT32_MAX;
                    for (uint32_t b = 0; b < P.n_plan; b++) {
                        if (P.plan[b].expert == topk[i]) { slot = P.plan[b].dest; break; }
                    }
                    if (slot == UINT32_MAX) return false;
                }
                for (int t = 0; t < 3; t++) {
                    ml_mat m = L->geom[t];
                    m.buf = S->arena;
                    m.off = (NSUInteger)S->cls[c].base + (NSUInteger)slot * rec +
                            L->proj_off[t];
                    if (t == 0) wg = m; else if (t == 1) wu = m; else wd = m;
                }
            } else {
                wg = ml_rows(&L->ge, topk[i] * h->n_ff_exp, h->n_ff_exp);
                wu = ml_rows(&L->ue, topk[i] * h->n_ff_exp, h->n_ff_exp);
                wd = ml_rows(&L->de, topk[i] * h->n_embd, h->n_embd);
            }
            ml_mv_fast(C, enc, &wg, A->mixed, 0, A->h1, 0);
            ml_mv_fast(C, enc, &wu, A->mixed, 0, A->h2, 0);
            ml_un(enc, C->silumul, A->h1, A->h2, h->n_ff_exp);
            ml_mv_fast(C, enc, &wd, A->h1, 0, A->out, 0);
            const float p = probs[i];
            [enc setComputePipelineState:C->axpy];
            [enc setBuffer:A->moe offset:0 atIndex:0];
            [enc setBuffer:A->out offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (w1 == h->n_expert_used) {
            // shared expert with its sigmoid gate, in the last wave's buffer
            ml_mv_fast(C, enc, &L->sg, A->mixed, 0, A->h1, 0);
            ml_mv_fast(C, enc, &L->su, A->mixed, 0, A->h2, 0);
            ml_un(enc, C->silumul, A->h1, A->h2, h->n_ff_shexp);
            ml_mv_fast(C, enc, &L->sd, A->h1, 0, A->out, 0);
            {
                const bool dtg = C->dotsig_tg != nil && n % 4 == 0;
                [enc setComputePipelineState:dtg ? C->dotsig_tg : C->dotsig];
                [enc setBuffer:A->mixed offset:0 atIndex:0];
                [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
                [enc setBuffer:A->shared_gate offset:0 atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(dtg ? 256 : 32, 1, 1)];
            }
            {
                [enc setComputePipelineState:C->axpgc];
                [enc setBuffer:A->moe offset:0 atIndex:0];
                [enc setBuffer:A->out offset:0 atIndex:1];
                [enc setBuffer:A->shared_gate offset:0 atIndex:2];
                [enc setBuffer:A->res offset:0 atIndex:3];
                [enc setBuffer:A->inj_buf offset:A->inj_off atIndex:4];
                [enc setBytes:&n length:sizeof(n) atIndex:5];
                [enc setBytes:&hc length:sizeof(hc) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        const double tp2 = now_s();
        [cb commit];
        [cb waitUntilCompleted];
        const double tp3 = now_s();
        if (cb.status == MTLCommandBufferStatusError) {
            if (use_store && P.n_plan > 0) ml_store_poison(L->store, L->il, "ffn command buffer");
            return false;
        }
        const double gpu = cb.GPUEndTime > cb.GPUStartTime
                               ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
        C->prof_gpu_ffn += gpu;
        C->prof_cbs_ffn++;
        if (getenv("SG_TRACE_FFN") != NULL && C->dbg_calls < 40) {
            fprintf(stderr, "trace ffn il=%u n_plan=%u wait=%.2f ms gpu=%.2f ms\n",
                    L->il, P.n_plan, (tp3 - tp2) * 1e3, gpu * 1e3);
        }
        C->dbg_calls++;
        if (use_store) ml_cache_commit_plan(L->store, &P);
        const double tp4 = now_s();
        C->prof_plan += tp1 - tp0;
        C->prof_enc += tp2 - tp1;
        C->prof_wait += tp3 - tp2;
        C->prof_commit += tp4 - tp3;
    }
    return true;
}

// Every routed expert of one wave in five dispatches: gate and up as one
// grouped matvec each (one threadgroup per (expert, row)), silu*mul, down as a
// grouped matvec with a per-expert input stride, then the weighted accumulate.
// w_off[e] is expert e's byte offset in the arena.
typedef struct {
    uint64_t off[8];
    uint32_t x_stride;
} ml_group_args;

// The experts of one routing, as up to two subsets that differ only in which
// buffer holds their records: VRAM-resident ones in the arena, cold ones in
// the Shared stage buffer. Subset k covers expert indices [e0, e0 + n) of
// eh1/eh2/eout, so the silu_mul and the weighted sum still run once over all
// of them, and the result is the same as with every record in one buffer.
typedef struct {
    id<MTLBuffer> buf;
    uint32_t e0, n;
    uint64_t off[3][8];   // gate, up, down record offsets within buf
} ml_exp_subset;

static void ml_enc_experts_group(ml_ctx *C, id<MTLComputeCommandEncoder> enc,
                                 ml_layer *L, ml_act *A, const ml_exp_subset *sub,
                                 uint32_t n_sub, const float *probs, uint32_t n_exp) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, ff = h->n_ff_exp;
    const char *gm = getenv("SG_GRP");   // diagnostic bisection of the grouped stages
    const int gmode = gm != NULL ? atoi(gm) : 4;
    if (gmode < 0) return;
    for (int pass = 0; pass < 3; pass++) {
        if (pass == 0 && gmode < 1) continue;
        if (pass == 1 && gmode < 2) continue;
        if (pass == 2 && gmode < 3) continue;
        const ml_mat *w = &L->geom[pass];
        for (uint32_t k = 0; k < n_sub; k++) {
            const ml_exp_subset *ss = &sub[k];
            if (ss->n == 0) continue;
            ml_group_args ga;
            memset(&ga, 0, sizeof(ga));
            for (uint32_t e = 0; e < ss->n; e++) ga.off[e] = ss->off[pass][e];
            ga.x_stride = pass == 2 ? ff : 0;
            // x: mixed for gate/up, this subset's rows of eh1 for down
            const NSUInteger xoff = pass == 2 ? (NSUInteger)ss->e0 * ff * sizeof(float) : 0;
            const NSUInteger yoff = (NSUInteger)ss->e0 * w->n_out * sizeof(float);
            [enc setComputePipelineState:C->mvg];
            [enc setBuffer:ss->buf offset:0 atIndex:0];
            [enc setBuffer:(pass == 2 ? A->eh1 : A->mixed) offset:xoff atIndex:1];
            [enc setBuffer:(pass == 0 ? A->eh1 : pass == 1 ? A->eh2 : A->eout) offset:yoff atIndex:2];
            [enc setBytes:&w->type length:sizeof(w->type) atIndex:3];
            [enc setBytes:&w->n_in length:sizeof(w->n_in) atIndex:4];
            [enc setBytes:&w->n_out length:sizeof(w->n_out) atIndex:5];
            [enc setBytes:&w->row_bytes length:sizeof(w->row_bytes) atIndex:6];
            [enc setBytes:&ga length:sizeof(ga) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(ss->n * w->n_out, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (pass == 1 && gmode >= 2) ml_un(enc, C->silumul, A->eh1, A->eh2, n_exp * ff);
    }
    if (gmode >= 4) {
        [enc setComputePipelineState:C->acc8];
        [enc setBuffer:A->moe offset:0 atIndex:0];
        [enc setBuffer:A->eout offset:0 atIndex:1];
        [enc setBytes:probs length:n_exp * sizeof(float) atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&n_exp length:sizeof(n_exp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// Encodes one full wave (all experts) into a fresh command buffer and commits
// it without waiting; ml_ffn_end finishes after the next wait has covered it.
static bool ml_ffn_begin(ml_ctx *C, ml_layer *L, ml_act *A, ml_ffn_pend *pd) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const uint32_t *topk = (const uint32_t *)[A->topk_i contents];
    const float *probs = (const float *)[A->topk_p contents];
    const bool use_store = L->store != NULL;
    const uint32_t W = L->wave ? L->wave : h->n_expert_used;
    if (W < h->n_expert_used) return false;   // deferred form is single-wave
    if (!use_store) return false;   // grouped form resolves slots from the store
    if (!ml_topk_ok(topk, h->n_expert_used, h->n_expert, L->il)) return false;
    const double tp0 = now_s();
    pd->P.n_plan = 0;
    if (use_store && !ml_cache_plan_build(L->store, L->il, topk, h->n_expert_used, &pd->P, true)) {
        return false;
    }
    const double tp1 = now_s();
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    if (use_store) ml_cache_encode_blits(L->store, &pd->P, cb);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (use_store && pd->P.n_plan > 0) [enc waitForFence:L->store->fence];
    {
        ml_store *S = L->store;
        const uint32_t c = pd->P.cls;
        const uint64_t rec = S->cls[c].slot_bytes;
        // subset 0: arena (resident + promoted), subset 1: stage (cold)
        ml_exp_subset sub[2];
        memset(sub, 0, sizeof(sub));
        sub[0].buf = S->arena;
        sub[1].buf = S->stage;
        float pr[2][8];
        for (uint32_t i = 0; i < h->n_expert_used; i++) {
            int32_t ci = -1;
            for (uint32_t b = 0; b < pd->P.n_cold; b++) {
                if (pd->P.cold[b] == topk[i]) ci = (int32_t)b;
            }
            if (ci >= 0) {
                const uint64_t base = (uint64_t)(pd->P.n_plan + (uint32_t)ci) * rec;
                ml_exp_subset *ss = &sub[1];
                for (int t = 0; t < 3; t++) ss->off[t][ss->n] = base + L->proj_off[t];
                pr[1][ss->n++] = probs[i];
                continue;
            }
            const ml_loc *l = &S->loc[sg_expert_index(L->il, topk[i])];
            bool resident = l->tier == 1 && l->slot < S->cls[c].n_slots;
            uint32_t slot = l->slot;
            if (resident) {
                const ml_slot *sl = &S->slots[c][slot];
                resident = sl->valid && sl->own.layer == L->il && sl->own.expert == topk[i];
            }
            if (!resident) {
                slot = UINT32_MAX;
                for (uint32_t b = 0; b < pd->P.n_plan; b++) {
                    if (pd->P.plan[b].expert == topk[i]) { slot = pd->P.plan[b].dest; break; }
                }
                if (slot == UINT32_MAX) {
                    // close the encoder: an open one on a dropped buffer asserts
                    [enc endEncoding];
                    return false;
                }
            }
            const uint64_t base = (uint64_t)S->cls[c].base + (uint64_t)slot * rec;
            ml_exp_subset *ss = &sub[0];
            for (int t = 0; t < 3; t++) ss->off[t][ss->n] = base + L->proj_off[t];
            pr[0][ss->n++] = probs[i];
        }
        sub[1].e0 = sub[0].n;
        float probs8[8];
        for (uint32_t i = 0; i < sub[0].n; i++) probs8[i] = pr[0][i];
        for (uint32_t i = 0; i < sub[1].n; i++) probs8[sub[0].n + i] = pr[1][i];
        ml_enc_experts_group(C, enc, L, A, sub, 2, probs8, h->n_expert_used);
    }
    // shared expert with its sigmoid gate
    ml_mv_fast(C, enc, &L->sg, A->mixed, 0, A->h1, 0);
    ml_mv_fast(C, enc, &L->su, A->mixed, 0, A->h2, 0);
    ml_un(enc, C->silumul, A->h1, A->h2, h->n_ff_shexp);
    ml_mv_fast(C, enc, &L->sd, A->h1, 0, A->out, 0);
    {
        const bool dtg = C->dotsig_tg != nil && n % 4 == 0;
        [enc setComputePipelineState:dtg ? C->dotsig_tg : C->dotsig];
        [enc setBuffer:A->mixed offset:0 atIndex:0];
        [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
        [enc setBuffer:A->shared_gate offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(dtg ? 256 : 32, 1, 1)];
    }
    {
        [enc setComputePipelineState:C->axpgc];
        [enc setBuffer:A->moe offset:0 atIndex:0];
        [enc setBuffer:A->out offset:0 atIndex:1];
        [enc setBuffer:A->shared_gate offset:0 atIndex:2];
        [enc setBuffer:A->res offset:0 atIndex:3];
        [enc setBuffer:A->inj_buf offset:A->inj_off atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        [enc setBytes:&hc length:sizeof(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
    pd->cb = cb;
    pd->L = L;
    C->prof_plan += tp1 - tp0;
    C->prof_enc += now_s() - tp1;
    [cb commit];
    return true;
}

// Waits for a deferred FFN command buffer (usually already complete, because
// the caller waited on a later buffer) and commits its cache plan on the host.
static bool ml_ffn_end(ml_ctx *C, ml_ffn_pend *pd) {
    const double t0 = now_s();
    [pd->cb waitUntilCompleted];
    const double t1 = now_s();
    if (pd->cb.GPUEndTime > pd->cb.GPUStartTime) {
        C->prof_gpu_ffn += pd->cb.GPUEndTime - pd->cb.GPUStartTime;
    }
    C->prof_cbs_ffn++;
    const bool ok = pd->cb.status != MTLCommandBufferStatusError;
    if (!ok) {
        fprintf(stderr, "ffn_end: layer %u command buffer error after %.2f s: %s\n",
                pd->L->il, t1 - t0, [[pd->cb error] description].UTF8String);
    }
    if (pd->L->store != NULL) {
        if (ok) ml_cache_commit_plan(pd->L->store, &pd->P);
        else if (pd->P.n_plan > 0) ml_store_poison(pd->L->store, pd->L->il, "deferred ffn command buffer");
    }
    C->prof_wait += t1 - t0;
    C->prof_commit += now_s() - t1;
    return ok;
}

// A prompt with pictures (see.h): the place (time, row, column) of every token of the
// context. A word has the same number three times, though not its index.
static bool g_see;
static id<MTLBuffer> g_place;   // [g_ctx + 64][4]
static uint32_t ml_place(uint32_t pos, uint32_t axis) { return g_see ? ((const uint32_t *)g_place.contents)[(size_t)pos * 4 + axis] : pos; }

// Host-side NEOX rope for the pooled indexer key (mirrors forward.c).
static void rope_host_one(float *x, uint32_t n_rot, uint32_t pos, float freq_base) {
    const uint32_t half = n_rot / 2;
    for (uint32_t p = 0; p < half; p++) {
        const float theta = (float)ml_place(pos, p % 3) * powf(freq_base, -2.0f * (float)p / (float)n_rot);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[p], x1 = x[p + half];
        x[p]        = x0 * c - x1 * s;
        x[p + half] = x0 * s + x1 * c;
    }
}

// Full-attention token mixer (mirrors sg_attn_layer): projections and norms on
// the GPU, QSA selection on the host, attention back on the GPU.
// Attention, first GPU half: HC mix, q/k/v (+ indexer q/k) projections, norms, rope.
static void ml_attn_post(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                         uint32_t pos);
static void ml_attn_enc_a(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                          uint32_t pos, id<MTLBuffer> idx_dst, NSUInteger idx_off) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t kv_dim = nkv * hd, n_q = nh * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    const float scale = 1.0f / sqrtf((float)hd);
    (void)n; (void)hc; (void)kv_dim; (void)n_q; (void)idx_dim; (void)ratio; (void)scale;
    ml_hc_mix(enc, C, A->res, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, A);
    ml_df_tap(enc, L->il, A->mixed, h->n_embd, 1);
    ml_mv_fast(C, enc, &L->wq, A->mixed, 0, A->qfull, 0);
    ml_mv_fast(C, enc, &L->wk, A->mixed, 0, A->kn, 0);
    ml_mv_fast(C, enc, &L->wv, A->mixed, 0, A->vnew, 0);
    if (ratio > 0) {
        ml_mv_fast(C, enc, &L->wiq, A->mixed, 0, A->idx_q, 0);
        ml_mv_fast(C, enc, &L->wik, A->mixed, 0, idx_dst != nil ? idx_dst : A->idx_raw, idx_dst != nil ? idx_off : 0);
    }
    ml_attn_post(enc, C, L, A, pos);
}
// After the attention projections: q/gate split and norms, rope, the
// indexer query's norm and rope.
static void ml_attn_post(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                         uint32_t pos) {
    const sg_hparams *h = C->h;
    const uint32_t place = ml_place(pos, 0);   // single tokens are words
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    // q | gate split with the q norm, then k norm
    {
        [enc setComputePipelineState:C->qgnorm];
        [enc setBuffer:A->qfull offset:0 atIndex:0];
        [enc setBuffer:L->q_norm offset:0 atIndex:1];
        [enc setBuffer:A->qn offset:0 atIndex:2];
        [enc setBuffer:A->gatev offset:0 atIndex:3];
        [enc setBytes:&hd length:sizeof(hd) atIndex:4];
        [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_rmsrows(enc, C->rms, A->kn, L->k_norm, A->kn, hd, nkv, h->eps);
    {
        const uint32_t nrot = h->n_rot;
        const float fb = h->rope_freq_base;
        [enc setComputePipelineState:C->rope];
        [enc setBuffer:A->qn offset:0 atIndex:0];
        [enc setBytes:&hd length:sizeof(hd) atIndex:1];
        [enc setBytes:&nrot length:sizeof(nrot) atIndex:2];
        [enc setBytes:&place length:sizeof(place) atIndex:3];
        [enc setBytes:&fb length:sizeof(fb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setBuffer:A->kn offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (ratio > 0) {
        ml_rmsrows(enc, C->rms, A->idx_q, L->iq_norm, A->idx_q, idx_dim, h->indexer_n_head, h->eps);
        const uint32_t nrot = h->n_rot;
        const float fb = h->rope_freq_base;
        [enc setComputePipelineState:C->rope];
        [enc setBuffer:A->idx_q offset:0 atIndex:0];
        [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:1];
        [enc setBytes:&nrot length:sizeof(nrot) atIndex:2];
        [enc setBytes:&place length:sizeof(place) atIndex:3];
        [enc setBytes:&fb length:sizeof(fb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(h->indexer_n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

// Attention, second GPU half: attention over sel_idx[0..n_sel), gate, output
// projection, HC combine and (optionally) the FFN prelude.
static void ml_attn_core(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                         uint32_t n_sel);
static void ml_attn_enc_b(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                          uint32_t n_sel, bool ffn_pre) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    ml_attn_core(enc, C, L, A, n_sel);
    ml_mv_fast(C, enc, &L->wo, A->aout, 0, A->out, 0);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->inj_buf, A->inj_off, n, hc);
    if (ffn_pre) ml_ffn_pre(enc, C, L, A);
}
// Attention over sel_idx[0..n_sel) and the output gate, into aout.
static void ml_attn_core(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                         uint32_t n_sel) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t kv_dim = nkv * hd, n_q = nh * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    const float scale = 1.0f / sqrtf((float)hd);
    (void)n; (void)hc; (void)kv_dim; (void)n_q; (void)idx_dim; (void)ratio; (void)scale;
    // SG_ATTN_SEG=0: the older attn_sel (one threadgroup per query head)
    static int seg = -1;
    if (seg < 0) seg = getenv("SG_ATTN_SEG") == NULL || atoi(getenv("SG_ATTN_SEG")) != 0;
    if (seg && C->attn_parts == nil && hd == 256 && nh == nkv * 8)
        C->attn_parts = ml_alloc_private(C->dev, (size_t)ML_ATTN_ROWS * 16 * nh * 260 * 4);   // ATTN_SEGS, ATTN_PART
    if (seg && C->attn_parts != nil) {
        const struct { uint32_t n_sel, kv_dim, nh, fmt; float scale; } a = { n_sel, kv_dim, nh, A->kv_fmt, scale };
        [enc setComputePipelineState:C->attn_part];
        [enc setBuffer:A->qn offset:0 atIndex:0];
        [enc setBuffer:A->kv offset:0 atIndex:1];
        [enc setBuffer:A->vv offset:0 atIndex:2];
        [enc setBuffer:A->sel_idx offset:0 atIndex:3];
        [enc setBuffer:C->attn_parts offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nkv, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:C->attn_merge];
        [enc setBuffer:C->attn_parts offset:0 atIndex:0];
        [enc setBuffer:A->aout offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [enc setComputePipelineState:C->attn];
        [enc setBuffer:A->qn offset:0 atIndex:0];
        [enc setBuffer:A->kv offset:0 atIndex:1];
        [enc setBuffer:A->vv offset:0 atIndex:2];
        [enc setBuffer:A->sel_idx offset:0 atIndex:3];
        [enc setBytes:&n_sel length:sizeof(n_sel) atIndex:4];
        [enc setBuffer:A->aout offset:0 atIndex:5];
        [enc setBytes:&hd length:sizeof(hd) atIndex:6];
        [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
        [enc setBytes:&nkv length:sizeof(nkv) atIndex:8];
        [enc setBytes:&nh length:sizeof(nh) atIndex:9];
        [enc setBytes:&scale length:sizeof(scale) atIndex:10];
        const uint32_t fmt = A->kv_fmt;
        [enc setBytes:&fmt length:sizeof(fmt) atIndex:11];
        // 8 warps per head: the key loops are split across them, and one warp
        // (nh threadgroups total) left the GPU almost idle.
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        [enc setComputePipelineState:C->mulsig];
        [enc setBuffer:A->aout offset:0 atIndex:0];
        [enc setBuffer:A->gatev offset:0 atIndex:1];
        [enc setBuffer:A->aout offset:0 atIndex:2];
        [enc setBytes:&n_q length:sizeof(n_q) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_q + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// Host side of the QSA indexer for one position: records the raw indexer key
// and, at the last position of a block, pools it into idx_pool. (The reference
// pools a block at the next position; nothing reads it in between, and decode
// needs it before the next token is encoded.)
static void ml_attn_pool_host(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t pos, const float *raw) {
    const sg_hparams *h = C->h;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    if (ratio == 0) return;
    memcpy(A->idx_raw_h + (size_t)(pos % ratio) * idx_dim, raw, (size_t)idx_dim * sizeof(float));
    const uint32_t block = pos / ratio, first = block * ratio;
    if ((pos + 1) % ratio == 0) {
        float *acc = A->idx_pool_h + (size_t)(ml_max_pools(h) + 4) * idx_dim;   // scratch tail
        memset(acc, 0, (size_t)idx_dim * sizeof(float));
        for (uint32_t i = 0; i < ratio; i++) {
            sg_add(acc, A->idx_raw_h + (size_t)i * idx_dim, idx_dim);
        }
        sg_scale(acc, 1.0f / (float)ratio, idx_dim);
        sg_rmsnorm(acc, acc, (const float *)[L->ik_norm contents], idx_dim, h->eps);
        rope_host_one(acc, h->n_rot, first, h->rope_freq_base);
        memcpy(A->idx_pool_h + (size_t)block * idx_dim, acc, (size_t)idx_dim * sizeof(float));
        memcpy((uint8_t *)[A->idx_pool contents] + (size_t)block * idx_dim * sizeof(float),
               acc, (size_t)idx_dim * sizeof(float));
    }
}

// True when the QSA indexer keeps every key at pos (n_pool <= top-k pools):
// attention then needs no host selection, so it can stay on the GPU.
static void ml_t_place(id<MTLComputeCommandEncoder> enc, uint32_t pos0) {   // for t_rope, t_rope3
    if (g_see) [enc setBuffer:g_place offset:(NSUInteger)pos0 * 16 atIndex:3];
    else [enc setBytes:&pos0 length:4 atIndex:3];
}
static bool ml_attn_selects_all(const sg_hparams *h, uint32_t il, uint32_t pos) {
    const uint32_t ratio = h->compress_ratio[il];
    if (ratio == 0) return true;
    return pos / ratio <= h->indexer_top_k / ratio;
}

// QSA selection on the GPU (tile prefill and onecb decode). The kernels are
// written for this model's shapes; SG_GPU_SEL=0 keeps the per-token host path.
typedef struct { uint32_t pos0, ratio, n_top, stride, nh; } ml_sel_args;   // sel_args
static bool ml_gpu_sel(const sg_hparams *h) {
    static int on = -1;
    if (on < 0) on = getenv("SG_GPU_SEL") == NULL || atoi(getenv("SG_GPU_SEL")) != 0;
    return on && h->indexer_head_size == 128 && h->indexer_n_head == 4 && h->n_rot == 64 &&
           h->n_embd_head_k == 256 && h->n_head == h->n_head_kv * 8;
}
// Whether decode can stay in one command buffer past top_k keys. The MTP
// drafter, speculative pairs and prefill-onecb append KV through their own
// paths, which do not maintain the VRAM copy of the pooled keys.
static bool ml_decode_gpu_sel(const sg_hparams *h) {
    const char *kd = getenv("SG_ONECB_KVDEV"), *po = getenv("SG_PREFILL_ONECB");
    return ml_gpu_sel(h) && getenv("SG_MTP") == NULL && getenv("SG_SPEC") == NULL &&
           (kd == NULL || atoi(kd) != 0) && (po == NULL || atoi(po) == 0);
}
static bool ml_kv_dev_mode(const sg_hparams *h) {
    const char *o = getenv("SG_ONECB"), *t = getenv("SG_PREFILL_TILE"), *f = getenv("SG_FLASH_ATTN");
    return ml_decode_gpu_sel(h) && o != NULL && atoi(o) != 0 && t != NULL && atoi(t) != 0 &&
           (f == NULL || atoi(f) != 0) && getenv("SG_TILE_ATTN_TOKEN") == NULL && getenv("SG_KV_HOST") == NULL;
}
static uint32_t ml_max_pools(const sg_hparams *h) {
    uint32_t m = 1;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint32_t r = h->compress_ratio[il];
        if (r > ML_RAW_ROWS) { fprintf(stderr, "indexer ratio %u > %u\n", r, ML_RAW_ROWS); abort(); }
        if (r > 0 && g_ctx / r + 1 > m) m = g_ctx / r + 1;
    }
    return m;
}
// Scores and block lists for T tokens starting at a->pos0.
static void ml_tp(id<MTLComputeCommandEncoder> enc, const char *label, double flop);
static void ml_sel_encode(id<MTLComputeCommandEncoder> enc, ml_ctx *C, id<MTLBuffer> iq, id<MTLBuffer> pool,
                          id<MTLBuffer> score, id<MTLBuffer> blk, const ml_sel_args *a, uint32_t T) {
    const uint32_t np = (a->pos0 + T - 1) / a->ratio;
    static int iscore_old = -1;
    if (iscore_old < 0) iscore_old = getenv("SG_ISCORE_OLD") != NULL;
    const bool mm = T >= 8 && C->t_iscoremm != nil && !iscore_old;
    const sg_dfit_args f = { a->pos0, a->ratio, a->stride, T };
    if (mm && T >= SG_DA_T && g_dot != nil && g_dot_x != nil && g_mm_unp != nil &&   // g_dot: ml_dot_wait is through
        sg_dfit_keys(&f) <= g_mm_unp.length && sg_dfit_queries(&f) <= g_dot_x.length && sg_dfit_open(C->dev, C->queue)) {
        sg_dfit_encode(enc, &f, iq, pool, score, g_mm_unp, g_dot_x);
    } else {
        [enc setComputePipelineState:mm ? C->t_iscoremm : C->t_iscore];
        [enc setBuffer:iq offset:0 atIndex:0]; [enc setBuffer:pool offset:0 atIndex:1];
        [enc setBuffer:score offset:0 atIndex:2]; [enc setBytes:a length:sizeof(*a) atIndex:3];
        [enc setBytes:&T length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((np + 63) / 64, mm ? (T + 15) / 16 : T, 1)
            threadsPerThreadgroup:MTLSizeMake(mm ? 128 : 256, 1, 1)];
    }
    if (mm) ml_tp(enc, "qsa score", 0);
    [enc setComputePipelineState:C->t_isel];
    [enc setBuffer:score offset:0 atIndex:0]; [enc setBuffer:blk offset:0 atIndex:1];
    [enc setBytes:a length:sizeof(*a) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Ranking for the host QSA top-k: score descending, pool index ascending on
// ties (the order the original linear scan produced, deterministically).
typedef struct { float s; uint32_t p; } sel_rank_t;
static sel_rank_t sel_rank[ML_CTX_MAX];   // host selection is single-threaded
static int cmp_sel_rank(const void *a, const void *b) {
    const sel_rank_t *x = a, *y = b;
    if (x->s != y->s) return x->s > y->s ? -1 : 1;
    return x->p < y->p ? -1 : x->p > y->p;
}

// SG_SEL_VERIFY=1: the GPU's block lists of a tile against the host selection.
// Scores round differently, so blocks at the cutoff may swap; the score gap of
// the worst swap says whether a difference is that or a bug.
static void ml_sel_verify(const sg_hparams *h, uint32_t il, const ml_act *A, uint32_t pos0, uint32_t T,
                          const float *iq, const uint32_t *blk) {
    const uint32_t ratio = h->compress_ratio[il], d = h->indexer_head_size, ntm = h->indexer_top_k / ratio;
    uint32_t diff = 0, total = 0, malformed = 0;
    double gap = 0;
    uint8_t *in = malloc(g_ctx / ratio + 1);
    for (uint32_t t = 0; t < T && in != NULL; t++) {
        const uint32_t np = (pos0 + t) / ratio, nt = ntm < np ? ntm : np;
        for (uint32_t p = 0; p < np; p++) {
            float s = 0.0f;
            for (uint32_t hh = 0; hh < h->indexer_n_head; hh++)
                s += fmaxf(sg_dot(iq + ((size_t)t * h->indexer_n_head + hh) * d, A->idx_pool_h + (size_t)p * d, d), 0.0f);
            sel_rank[p].s = s * (1.0f / sqrtf((float)d));
            sel_rank[p].p = p;
            A->pool_score_h[p] = sel_rank[p].s;
        }
        qsort(sel_rank, np, sizeof(sel_rank[0]), cmp_sel_rank);
        memset(in, 0, np + 1);
        for (uint32_t i = 0; i < nt; i++) in[sel_rank[i].p] = 1;
        const float cut = nt > 0 ? sel_rank[nt - 1].s : 0.0f;
        const uint32_t *bt = blk + (size_t)t * ntm;
        for (uint32_t i = 0; i < nt; i++) {
            if (bt[i] >= np || (i > 0 && bt[i] <= bt[i - 1])) { malformed++; continue; }
            total++;
            if (!in[bt[i]]) { diff++; gap = fmax(gap, (cut - A->pool_score_h[bt[i]]) / fmax(cut, 1e-9)); }
        }
    }
    free(in);
    fprintf(stderr, "sel-verify: layer %u pos %u+%u: %u of %u blocks differ, worst relative score gap %.1e, %u malformed\n",
            il, pos0, T, diff, total, gap, malformed);
}

static bool ml_attn(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t pos, bool ffn_pre) {
    const sg_hparams *h = C->h;
    const uint32_t hd = h->n_embd_head_k, nkv = h->n_head_kv;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];

    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    ml_attn_enc_a(enc, C, L, A, pos, nil, 0);
    [enc endEncoding];
    [cb commit];
    ml_drain_pend(C);
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    if (cb.GPUEndTime > cb.GPUStartTime) {
        C->prof_gpu_mix += cb.GPUEndTime - cb.GPUStartTime;
        C->prof_gpu_mix_attn += cb.GPUEndTime - cb.GPUStartTime;
    }
    C->prof_cbs_mix++;

    // ---- host: KV cache append and QSA selection ----
    memcpy((uint8_t *)[A->kv contents] + (size_t)pos * kv_dim * sizeof(float),
           [A->kn contents], (size_t)kv_dim * sizeof(float));
    memcpy((uint8_t *)[A->vv contents] + (size_t)pos * kv_dim * sizeof(float),
           [A->vnew contents], (size_t)kv_dim * sizeof(float));

    memset(A->sel, 0, pos + 1);
    if (ratio > 0) {
        ml_attn_pool_host(C, L, A, pos, (const float *)[A->idx_raw contents]);
        const uint32_t block = pos / ratio;
        const uint32_t n_pool = block;
        uint32_t n_top = h->indexer_top_k / ratio;
        if (n_top > n_pool) n_top = n_pool;
        const float *iq = (const float *)[A->idx_q contents];
        for (uint32_t p = 0; p < n_pool; p++) {
            float s = 0.0f;
            for (uint32_t hh = 0; hh < h->indexer_n_head; hh++) {
                s += fmaxf(sg_dot(iq + (size_t)hh * idx_dim,
                                  A->idx_pool_h + (size_t)p * idx_dim, idx_dim), 0.0f);
            }
            A->pool_score_h[p] = s * (1.0f / sqrtf((float)idx_dim));
        }
        static uint32_t sel_pool[ML_CTX_MAX];
        // top-n_top pools: rank (score desc, index asc), the same choice the
        // former quadratic scan made (n_top passes over n_pool, each skipping
        // the already-taken entries: O(n_top^2 * n_pool), seconds per position
        // per layer at long context)
        for (uint32_t p = 0; p < n_pool; p++) {
            sel_rank[p].s = A->pool_score_h[p];
            sel_rank[p].p = p;
        }
        qsort(sel_rank, n_pool, sizeof(sel_rank[0]), cmp_sel_rank);
        for (uint32_t i = 0; i < n_top; i++) {
            sel_pool[i] = sel_rank[i].p;
            const uint32_t best = sel_pool[i];
            for (uint32_t c = 0; c < ratio; c++) A->sel[best * ratio + c] = true;
        }
        for (uint32_t j = block * ratio; j <= pos; j++) A->sel[j] = true;
    } else {
        for (uint32_t j = 0; j <= pos; j++) A->sel[j] = true;
    }
    if (L->kv_valid != NULL)
        for (uint32_t j = 0; j <= pos; j++) if (!L->kv_valid[j]) A->sel[j] = false;
    uint32_t *sel_idx = (uint32_t *)[A->sel_idx contents];
    uint32_t n_sel = 0;
    for (uint32_t j = 0; j <= pos; j++) {
        if (A->sel[j]) sel_idx[n_sel++] = j;
    }

    // ---- attention over the selected keys, gate, output projection ----
    cb = [C->queue commandBuffer];
    enc = [cb computeCommandEncoder];
    ml_attn_enc_b(enc, C, L, A, n_sel, ffn_pre);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    if (cb.GPUEndTime > cb.GPUStartTime) {
        C->prof_gpu_mix += cb.GPUEndTime - cb.GPUStartTime;
        C->prof_gpu_mix_attn += cb.GPUEndTime - cb.GPUStartTime;
    }
    C->prof_cbs_mix++;
    return true;
}

// SSM token mixer (including PLE when this is the PLE layer) encoded into an
// existing compute encoder. No host round trip unless PLE needs its rows.
// The SSM mixer between its input projections (qkvz, ba) and ssm_out:
// gates, conv step, q/k norms and the GDN state step (the state-carrying
// part), then the output norm and gate.
static void ml_ssm_core(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A) {
    const sg_hparams *h = C->h;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank, n_k = h->ssm_n_group;
    const uint32_t key_dim = h->ssm_d_key, conv_dim = h->ssm_conv_dim;
    if (C->gdnpre != nil && conv_dim == (2 * n_k + n_v) * head) {
        const struct { uint32_t head, n_k, n_v; float eps; } pa = { head, n_k, n_v, h->eps };
        [enc setComputePipelineState:C->gdnpre];
        [enc setBuffer:A->qkvz offset:0 atIndex:0];
        [enc setBuffer:L->conv_w offset:0 atIndex:1];
        [enc setBuffer:A->conv_state offset:0 atIndex:2];
        [enc setBuffer:A->q offset:0 atIndex:3];
        [enc setBuffer:A->k offset:0 atIndex:4];
        [enc setBuffer:A->conv offset:0 atIndex:5];
        [enc setBuffer:A->ba offset:0 atIndex:6];
        [enc setBuffer:L->dt_b offset:0 atIndex:7];
        [enc setBuffer:L->ssm_a offset:0 atIndex:8];
        [enc setBuffer:A->decay offset:0 atIndex:9];
        [enc setBuffer:A->beta offset:0 atIndex:10];
        [enc setBytes:&pa length:sizeof(pa) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(2 * n_k + n_v + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        {
            [enc setComputePipelineState:C->ssmg];
            [enc setBuffer:A->ba offset:0 atIndex:0];
            [enc setBuffer:L->dt_b offset:0 atIndex:1];
            [enc setBuffer:L->ssm_a offset:0 atIndex:2];
            [enc setBuffer:A->gates offset:0 atIndex:3];
            [enc setBytes:&n_v length:sizeof(n_v) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_v + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        {
            [enc setComputePipelineState:C->gdnp];
            [enc setBuffer:A->gates offset:0 atIndex:0];
            [enc setBuffer:A->decay offset:0 atIndex:1];
            [enc setBuffer:A->beta offset:0 atIndex:2];
            [enc setBytes:&n_v length:sizeof(n_v) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_v + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ml_conv(enc, C->conv, A->qkvz, L->conv_w, A->conv_state, A->conv, conv_dim, 4, 1);
        ml_un(enc, C->silu, A->conv, A->conv, conv_dim);
        {
            const float eps = h->eps;
            if (C->l2qk != nil) {
                [enc setComputePipelineState:C->l2qk];
                [enc setBuffer:A->conv offset:0 atIndex:0];
                [enc setBuffer:A->q offset:0 atIndex:1];
                [enc setBytes:&head length:sizeof(head) atIndex:2];
                [enc setBytes:&eps length:sizeof(eps) atIndex:3];
                [enc setBuffer:A->k offset:0 atIndex:4];
                [enc setBytes:&n_k length:sizeof(n_k) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2 * n_k, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            for (int t = 0; t < 2 && C->l2qk == nil; t++) {
                [enc setComputePipelineState:C->l2n];
                [enc setBuffer:A->conv offset:t == 0 ? 0 : (NSUInteger)key_dim * sizeof(float) atIndex:0];
                [enc setBuffer:(t == 0 ? A->q : A->k) offset:0 atIndex:1];
                [enc setBytes:&head length:sizeof(head) atIndex:2];
                [enc setBytes:&eps length:sizeof(eps) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_k, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
    }
    if (A->ssm_bak != nil && C->gdn_bak != nil) {
        [enc setComputePipelineState:C->gdn_bak];
        [enc setBuffer:A->ssm_state offset:0 atIndex:0];
        [enc setBuffer:A->k offset:0 atIndex:1];
        [enc setBuffer:A->q offset:0 atIndex:2];
        [enc setBuffer:A->conv offset:(NSUInteger)2 * key_dim * sizeof(float) atIndex:3];
        [enc setBuffer:A->decay offset:0 atIndex:4];
        [enc setBuffer:A->beta offset:0 atIndex:5];
        [enc setBuffer:A->attn offset:0 atIndex:6];
        [enc setBytes:&head length:sizeof(head) atIndex:7];
        [enc setBytes:&n_k length:sizeof(n_k) atIndex:8];
        const float sc = 1.0f / sqrtf((float)head);
        [enc setBytes:&sc length:sizeof(sc) atIndex:9];
        [enc setBuffer:A->ssm_bak offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(head, 1, 1)];
    } else {
        ml_gdn(enc, C->gdn, A->ssm_state, A->k, A->q, A->conv, (NSUInteger)2 * key_dim * sizeof(float),
               A->decay, A->beta, A->attn, head, n_k, 1.0f / sqrtf((float)head), n_v);
    }
}
static void ml_ssm_post(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A) {
    const sg_hparams *h = C->h;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank;
    const uint32_t value_dim = h->ssm_d_value, conv_dim = h->ssm_conv_dim;
    if (C->ssmpost != nil && value_dim == n_v * head) {
        const float eps = h->eps;
        [enc setComputePipelineState:C->ssmpost];
        [enc setBuffer:A->attn offset:0 atIndex:0];
        [enc setBuffer:L->ssm_norm offset:0 atIndex:1];
        [enc setBuffer:A->qkvz offset:(NSUInteger)conv_dim * sizeof(float) atIndex:2];
        [enc setBuffer:A->normed offset:0 atIndex:3];
        [enc setBytes:&head length:sizeof(head) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    ml_rmsrows(enc, C->rms, A->attn, L->ssm_norm, A->tmp, head, n_v, h->eps);
    {
        [enc setComputePipelineState:C->mulsig];
        [enc setBuffer:A->tmp offset:0 atIndex:0];
        [enc setBuffer:A->qkvz offset:(NSUInteger)conv_dim * sizeof(float) atIndex:1];
        [enc setBuffer:A->normed offset:0 atIndex:2];
        [enc setBytes:&value_dim length:sizeof(value_dim) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((value_dim + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static bool ml_mix_ssm_encode(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L,
                              ml_act *A, uint32_t token, int64_t *prev_tok, bool ffn_pre) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;

    // PLE runs before the token-mixer mix and writes into res
    if (h->has_ple && L->il == h->ple_layer && !ml_ple(enc, C, L, A, token, prev_tok)) {
        return false;
    }

    // ---- HC attn mix ----
    ml_hc_mix(enc, C, A->res, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, A);
    ml_df_tap(enc, L->il, A->mixed, h->n_embd, 1);

    // ---- SSM token mixer ----
    ml_mv_fast(C, enc, &L->qkv, A->mixed, 0, A->qkvz, 0);
    ml_mv_fast(C, enc, &L->ba, A->mixed, 0, A->ba, 0);
    ml_ssm_core(enc, C, L, A);
    ml_ssm_post(enc, C, L, A);
    ml_mv_fast(C, enc, &L->ssm_out, A->normed, 0, A->out, 0);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->inj_buf, A->inj_off, n, hc);
    if (ffn_pre) ml_ffn_pre(enc, C, L, A);
    return true;
}

// ---- the speculative pair, layer pieces with shared weight reads ----------
static void ml_sscal_enc(id<MTLComputeCommandEncoder> enc, ml_ctx *C, id<MTLBuffer> b, float s, uint32_t n) {
    [enc setComputePipelineState:C->sscal];
    [enc setBuffer:b offset:0 atIndex:0];
    [enc setBytes:&s length:sizeof(s) atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static void ml_hcmix_enc(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_act *X) {
    const uint32_t n = C->h->n_embd, hc = C->h->n_hc;
    [enc setComputePipelineState:C->hcmix];
    [enc setBuffer:X->xn offset:0 atIndex:0];
    [enc setBuffer:X->gate offset:0 atIndex:1];
    [enc setBuffer:X->mixed offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}
// ml_hc_mix for both tokens (di == NULL: the output head's mixer, no inject)
static void ml_hc_mix2(id<MTLComputeCommandEncoder> enc, ml_ctx *C, id<MTLBuffer> norm_w,
                       const ml_mat *up, const ml_mat *di, const ml_mat *down_head, ml_act *A, ml_act *A2) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr;
    ml_grms(enc, C->grms, A->res, norm_w, A->xn, n, hc, h->eps, C->grms_tg);
    ml_grms(enc, C->grms, A2->res, norm_w, A2->xn, n, hc, h->eps, C->grms_tg);
    const bool merge_di = di != NULL && di->n_out == lr + hc && ml_rpd_pick(di) >= 0;
    if (merge_di) {
        ml_mv2(C, enc, di, A->xn, A->lo, A2->xn, A2->lo);
        A->inj_buf = A->lo; A->inj_off = (NSUInteger)lr * sizeof(float);
        A2->inj_buf = A2->lo; A2->inj_off = (NSUInteger)lr * sizeof(float);
    } else {
        ml_mat down = di != NULL ? ml_rows(di, 0, lr) : *down_head;
        ml_mv2(C, enc, &down, A->xn, A->lo, A2->xn, A2->lo);
        A->inj_buf = A->inject; A->inj_off = 0;
        A2->inj_buf = A2->inject; A2->inj_off = 0;
    }
    ml_sscal_enc(enc, C, A->lo, 1.0f / (float)hc, lr);
    ml_sscal_enc(enc, C, A2->lo, 1.0f / (float)hc, lr);
    ml_mv2(C, enc, up, A->lo, A->gate, A2->lo, A2->gate);
    ml_hcmix_enc(enc, C, A);
    ml_hcmix_enc(enc, C, A2);
    if (di != NULL && !merge_di) {
        ml_mat inj = ml_rows(di, lr, hc);
        ml_mv2(C, enc, &inj, A->xn, A->inject, A2->xn, A2->inject);
    }
}
static void ml_router_enc(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_act *X) {
    const sg_hparams *h = C->h;
    [enc setComputePipelineState:C->topkr != nil ? C->topkr : C->router];
    [enc setBuffer:X->logits offset:0 atIndex:0];
    [enc setBuffer:X->topk_i offset:X->topk_off atIndex:1];
    [enc setBuffer:X->topk_p offset:X->topk_off atIndex:2];
    [enc setBytes:&h->n_expert length:sizeof(h->n_expert) atIndex:3];
    [enc setBytes:&h->n_expert_used length:sizeof(h->n_expert_used) atIndex:4];
    ml_topk_go(enc, C);
}
static void ml_ffn_pre2(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A, ml_act *A2) {
    ml_hc_mix2(enc, C, L->hc_ffn_norm, &L->hc_ffn_up, &L->hc_ffn_di, NULL, A, A2);
    ml_mv2(C, enc, &L->router, A->mixed, A->logits, A2->mixed, A2->logits);
    ml_router_enc(enc, C, A);
    ml_router_enc(enc, C, A2);
}

// Token mixer of one position (attention or SSM including PLE). Updates A->res.
// Snapshots the post-mixer residual into res_attn_snap when non-NULL.
static bool ml_mix(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t token, uint32_t pos,
                   int64_t *prev_tok, float *res_attn_snap, bool ffn_pre) {
    const sg_hparams *h = C->h;
    const uint32_t hcd = h->n_embd_out;

    if (!L->is_recr) {
        if (h->has_ple && L->il == h->ple_layer) return false;   // PLE sits on an SSM layer
        if (!ml_attn(C, L, A, pos, ffn_pre)) return false;
    } else {
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!ml_mix_ssm_encode(enc, C, L, A, token, prev_tok, ffn_pre)) {
            [enc endEncoding];
            [cb commit];
            return false;
        }
        [enc endEncoding];
        [cb commit];
        ml_drain_pend(C);
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return false;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            C->prof_gpu_mix += cb.GPUEndTime - cb.GPUStartTime;
            C->prof_gpu_mix_recr += cb.GPUEndTime - cb.GPUStartTime;
        }
        C->prof_cbs_mix++;
    }

    if (res_attn_snap != NULL) {
        memcpy(res_attn_snap, [A->res contents], (size_t)hcd * sizeof(float));
    }
    return true;
}

// One position of one layer on Metal: token mixer then FFN/MoE.
static bool ml_step(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t token, uint32_t pos,
                    int64_t *prev_tok, float *res_attn_snap) {
    const double t_mix = now_s();
    if (!ml_mix(C, L, A, token, pos, prev_tok, res_attn_snap, true)) return false;
    const double t_ffn = now_s();
    C->prof_mix += t_ffn - t_mix;
    const bool ffn_ok = ml_ffn_compute(C, L, A);
    const double t_end = now_s();
    C->prof_ffn += t_end - t_ffn;
    if (L->il < SG_MAX_LAYERS) C->prof_layer[L->il] += t_end - t_mix;
    return ffn_ok;
}

// Runs layers {0, 1, 3} for 11 positions on the CPU and on Metal from identical
// inputs and compares the residual after the token mixer and after the FFN.
static int ml_layer_test(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                         id<MTLLibrary> lib, sg_model *m) {
    ml_ctx C;
    memset(&C, 0, sizeof(C));
    C.dev = dev;
    C.queue = queue;
    C.m = m;
    C.h = &m->hp;
    if (!ml_pipes_init(&C, dev, lib)) {
        printf("layer test: pipeline init failed\n");
        return 1;
    }

    ml_act A;
    if (!ml_act_init(&C, &A)) {
        printf("layer test: activation allocation failed\n");
        return 1;
    }
    char ebuf[256];
    sg_forward *fw = sg_forward_init(m, ebuf, sizeof(ebuf));
    if (fw == NULL) {
        printf("layer test: forward init failed: %s\n", ebuf);
        return 1;
    }

    const sg_hparams *h = &m->hp;
    const uint32_t hcd = h->n_embd_out, hc = h->n_hc, n = h->n_embd;
    const uint32_t N_POS = 11;
    uint32_t toks[16];
    for (uint32_t p = 0; p < N_POS; p++) toks[p] = (p * 7919u + 1234u) % h->n_vocab;

    float *embd = malloc(n * sizeof(float));
    float *res_host = malloc((size_t)hcd * sizeof(float));
    float *ra_host = malloc((size_t)hcd * sizeof(float));
    float *rf_host = malloc((size_t)hcd * sizeof(float));
    float *snap = malloc((size_t)hcd * sizeof(float));

    static const uint32_t LAYERS[] = { 0, 1, 3 };
    int failures = 0;
    for (size_t li = 0; li < sizeof(LAYERS) / sizeof(LAYERS[0]); li++) {
        const uint32_t il = LAYERS[li];
        ml_layer L;
        if (!ml_layer_load(&C, &L, il, NULL)) {
            printf("layer %u: weight load failed\n", il);
            failures++;
            continue;
        }
        sg_forward_reset(fw);
        memset([A.conv_state contents], 0, (size_t)3 * h->ssm_conv_dim * sizeof(float));
        memset([A.ssm_state contents], 0,
               (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state * sizeof(float));
        memset([A.ple_hist contents], 0,
               (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * hcd * sizeof(float));
        memset(A.sel, 0, g_ctx);
        memset(A.idx_raw_h, 0, (size_t)ML_RAW_ROWS * h->indexer_head_size * sizeof(float));
        memset(A.idx_pool_h, 0, ((size_t)ml_max_pools(h) + 8) * h->indexer_head_size * sizeof(float));
        memset([A.kv contents], 0, (size_t)g_ctx * h->n_head_kv * h->n_embd_head_k * sizeof(float));
        memset([A.vv contents], 0, (size_t)g_ctx * h->n_head_kv * h->n_embd_head_k * sizeof(float));
        int64_t prev_tok[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };

        ml_diff da, df;
        ml_diff_init(&da);
        ml_diff_init(&df);
        bool ok = true;
        for (uint32_t pos = 0; pos < N_POS && ok; pos++) {
            if (getenv("SG_LAYER_TRACE") != NULL) {
                fprintf(stderr, "layer %u pos %u\n", il, pos);
            }
            const sg_gguf_tensor_info *te = sg_model_find(m, "token_embd.weight");
            const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
            if (!sg_dequant_row(te->type, sg_gguf_tensor_data(m->g, te) +
                                (size_t)toks[pos] * row_bytes, embd, n)) {
                ok = false;
                break;
            }
            for (uint32_t s = 0; s < hc; s++) memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            memcpy([A.res contents], res_host, (size_t)hcd * sizeof(float));

            if (!sg_probe_layer_io(fw, il, toks[pos], pos, ra_host, rf_host)) {
                printf("layer %u pos %u: CPU probe failed\n", il, pos);
                ok = false;
                break;
            }
            if (!ml_step(&C, &L, &A, toks[pos], pos, prev_tok, snap)) {
                printf("layer %u pos %u: Metal step failed\n", il, pos);
                ok = false;
                break;
            }
            ml_diff_acc(&da, ra_host, snap, hcd);
            ml_diff_acc(&df, rf_host, (const float *)[A.res contents], hcd);
            if (getenv("SG_LAYER_TRACE") != NULL) {
                float md = 0.0f;
                for (uint32_t i = 0; i < hcd; i++) {
                    md = fmaxf(md, fabsf(ra_host[i] - snap[i]));
                }
                fprintf(stderr, "  pos %u attn max|d|=%.3g\n", pos, (double)md);
            }
        }
        char nm[16];
        snprintf(nm, sizeof(nm), "L%u.A", il);
        if (!ml_diff_ok(nm, &da, hcd)) failures++;
        snprintf(nm, sizeof(nm), "L%u.F", il);
        if (!ml_diff_ok(nm, &df, hcd)) failures++;
        if (!ok) failures++;
    }

    free(embd); free(res_host); free(ra_host); free(rf_host); free(snap);
    sg_forward_free(fw);
    return failures;
}

// ---- M6 expert store -------------------------------------------------------
// Holds the M6 budget at once (VRAM slabs + wired no-copy host pool), places
// every (layer, expert) record by size class, and loads them from the GGUF.
// Forward map loc[layer][expert], reverse map owner[class][slot], so a later
// eviction updates both sides in O(1).

static bool ml_parallel_copy(void) {
    static int on = -1;
    if (on < 0) on = getenv("SG_SERIAL_STAGE") == NULL;
    return on;
}

static uint8_t *ml_host_ptr(ml_store *S, uint64_t off) {
    if (off / ML_HOST_CHUNK >= S->n_host_chunks) {
        fprintf(stderr, "ml_host_ptr: off %llu (chunk %llu) >= %u chunks\n",
                (unsigned long long)off, (unsigned long long)(off / ML_HOST_CHUNK),
                S->n_host_chunks);
        abort();
    }
    if (S->host_wired[off / ML_HOST_CHUNK] == NULL) {
        fprintf(stderr, "host record %llu is in a chunk moved to VRAM\n", (unsigned long long)off);
        abort();
    }
    return (uint8_t *)S->host_wired[off / ML_HOST_CHUNK] + (off % ML_HOST_CHUNK);
}

// Appends a record to the host pool, starting a new chunk when it would
// straddle. Returns the byte offset.
static bool ml_host_take(ml_store *S, uint64_t bytes, uint64_t *off) {
    uint64_t o = sg_align_up(S->host_used, SG_SLAB_ALIGN);
    if (o / ML_HOST_CHUNK != (o + bytes - 1) / ML_HOST_CHUNK) {
        o = sg_align_up(o, ML_HOST_CHUNK);   // next chunk
    }
    if (o + bytes > (uint64_t)S->n_host_chunks * ML_HOST_CHUNK) {
        return false;
    }
    *off = o;
    S->host_used = o + bytes;
    return true;
}

// Expert views inside a resident slot: the record is [gate | up | down].
static bool ml_store_expert_mats(ml_store *S, ml_layer *L, uint32_t e, ml_mat out[3]) {
    const ml_loc *l = &S->loc[sg_expert_index(L->il, e)];
    if (l->tier != 1) return false;
    const uint64_t rec = S->cls[l->cls].slot_bytes;
    for (int t = 0; t < 3; t++) {
        out[t] = L->geom[t];
        out[t].buf = S->arena;
        out[t].off = (NSUInteger)S->cls[l->cls].base + (NSUInteger)l->slot * rec + L->proj_off[t];
    }
    return true;
}

// ---- M6 expert cache -------------------------------------------------------
// Exclusive swap-on-promote: a miss swaps the incoming host record with an
// LRU unpinned victim of the same class. The victim is staged through the host
// bounce buffer so H2D never reads a host range that D2H is about to overwrite.

// Batched fetch plan: hits are protected from victim selection; every miss
// either replaces an LRU victim in place or fills a free slot. The plan is
// built on the host, blits are encoded into the caller's command buffer (so
// decode can run fetch + expert compute under one wait), and the writebacks /
// map updates commit only after that command buffer completes.
static void ml_store_poison(ml_store *S, uint32_t il, const char *where) {
    if (!S->poisoned) {
        fprintf(stderr, "cache: %s failed at layer %u - expert cache poisoned, "
                        "refusing further plans\n", where, il);
    }
    S->poisoned = true;
}

// One routing of expert e at layer il; halves every count each decay_every.
static void ml_freq_bump(ml_store *S, uint32_t il, uint32_t e) {
    if (S->freq == NULL) return;
    uint16_t *f = &S->freq[sg_expert_index(il, e)];
    if (*f < UINT16_MAX) (*f)++;
    if (++S->visits % S->decay_every == 0) {
        for (size_t i = 0; i < (size_t)S->n_layer * 256; i++) S->freq[i] >>= 1;
    }
}

static uint32_t ml_freq_of(const ml_store *S, ml_owner o) {
    return S->freq != NULL ? S->freq[(size_t)o.layer * 256 + o.expert] : 0;
}

static bool ml_cache_plan_build(ml_store *S, uint32_t il, const uint32_t *experts,
                                uint32_t n, ml_cache_plan *P, bool allow_cold) {
    P->n_cold = 0;
    if (S->poisoned) {
        return false;
    }
    const bool cold = allow_cold && S->cold_on;
    for (uint32_t j = 0; j < n; j++) ml_freq_bump(S, il, experts[j]);
    if (n > ML_CACHE_BATCH) {
        fprintf(stderr, "cache: fetch batch %u > %u\n", n, (uint32_t)ML_CACHE_BATCH);
        return false;
    }
    const uint32_t c = S->cls_of_layer[il];
    const uint32_t span = S->limit[c] < S->cls[c].n_slots ? S->limit[c] : S->cls[c].n_slots;
    P->cls = c;
    P->il = il;
    P->n_plan = 0;
    uint32_t taken[ML_CACHE_BATCH * 2];
    uint32_t n_taken = 0;
    for (uint32_t j = 0; j < n; j++) {
        const uint32_t e = experts[j];
        ml_loc *l = &S->loc[sg_expert_index(il, e)];
        if (l->tier == 1 && l->slot < S->cls[c].n_slots) {
            ml_slot *sl = &S->slots[c][l->slot];
            if (sl->valid && sl->own.layer == il && sl->own.expert == e) {
                S->gen++;
                sl->use_gen = S->gen;
                S->hits++;
                bool dup = false;
                for (uint32_t k = 0; k < n_taken; k++) if (taken[k] == l->slot) dup = true;
                if (!dup) taken[n_taken++] = l->slot;
            }
        }
    }
    for (uint32_t j = 0; j < n; j++) {
        const uint32_t e = experts[j];
        ml_loc *l = &S->loc[sg_expert_index(il, e)];
        bool resident = false;
        if (l->tier == 1 && l->slot < S->cls[c].n_slots) {
            const ml_slot *sl = &S->slots[c][l->slot];
            resident = sl->valid && sl->own.layer == il && sl->own.expert == e;
        }
        if (resident) continue;
        for (uint32_t k = 0; k < P->n_plan; k++) {
            if (P->plan[k].expert == e) {
                fprintf(stderr, "cache: duplicate expert %u in fetch batch\n", e);
                return false;
            }
        }
        // the first free slot and the least recently used resident, in one
        // pass; the age test comes first because it rejects almost every slot
        uint64_t taken_bits[128] = { 0 };   // covers up to 8192 slots in O(1)
        const bool fast_bits = span <= 8192;
        if (fast_bits) {
            for (uint32_t k = 0; k < n_taken; k++) {
                const uint32_t tk = taken[k];
                if (tk < 8192) taken_bits[tk >> 6] |= 1ull << (tk & 63);
            }
        }
        int32_t free_slot = -1;
        int32_t victim = -1;
        uint64_t best = UINT64_MAX;
        uint32_t best_f = UINT32_MAX;
        for (uint32_t i = 0; i < span; i++) {
            const ml_slot *sl = &S->slots[c][i];
            if (sl->valid ? sl->pinned || (!cold && sl->use_gen >= best) : free_slot >= 0) continue;
            if (fast_bits) {
                if (taken_bits[i >> 6] & (1ull << (i & 63))) continue;
            } else {
                bool used = false;
                for (uint32_t k = 0; k < n_taken; k++) if (taken[k] == i) { used = true; break; }
                if (used) continue;
            }
            if (!sl->valid) {
                free_slot = (int32_t)i;
                continue;
            }
            const uint32_t f = cold ? ml_freq_of(S, sl->own) : 0;
            if (f < best_f || (f == best_f && sl->use_gen < best)) {
                best_f = f;
                best = sl->use_gen;
                victim = (int32_t)i;
            }
        }
        // a class with only its bounce slots (the MTP block) never caches:
        // every miss runs from host memory
        const bool bounce_only = allow_cold && S->cls[c].n_slots <= 2;
        if (bounce_only && P->n_cold < ML_CACHE_BATCH) {
            P->cold[P->n_cold++] = e;
            continue;
        }
        if (cold && victim >= 0 && P->n_cold < ML_CACHE_BATCH &&
            S->freq[sg_expert_index(il, e)] <= best_f) {
            // not hotter than the coldest resident: run it from host memory
            P->cold[P->n_cold++] = e;
            continue;
        }
        if (free_slot < 0 && victim < 0) {
            fprintf(stderr, "cache: nothing to fill or evict in class %u\n", c);
            return false;
        }
        ml_swap_plan p;
        p.expert = e;
        p.victim = victim;
        p.dest = (uint32_t)(free_slot >= 0 ? free_slot : victim);
        taken[n_taken++] = p.dest;
        // A free-slot fill still evicts a victim (into the incoming record's
        // host hole, since the host pool has no free list). That victim must
        // not be picked again by a later miss of this batch: a second eviction
        // of the same record would orphan the first host copy and use up the
        // spare slots for good. hits + dest + victim <= 2 * batch fits taken[].
        if (victim >= 0 && p.dest != (uint32_t)victim) taken[n_taken++] = (uint32_t)victim;
        P->plan[P->n_plan++] = p;
    }
    return true;
}

// The arena is Untracked, so order the blits explicitly with a fence: D2H
// (victims -> bounce) must finish before H2D overwrites an in-place slot, and
// H2D must finish before the compute encoder reads the new records.
static void ml_cache_encode_blits(ml_store *S, const ml_cache_plan *P, id<MTLCommandBuffer> cb) {
    if (P->n_plan == 0 && P->n_cold == 0) return;
    const uint32_t c = P->cls;
    const uint64_t rec = S->cls[c].slot_bytes;
    const uint64_t bounce_stride = S->max_rec;
    bool any_victim = false;
    for (uint32_t b = 0; b < P->n_plan; b++) if (P->plan[b].victim >= 0) any_victim = true;
    if (any_victim) {
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (uint32_t b = 0; b < P->n_plan; b++) {
            if (P->plan[b].victim < 0) continue;
            [be copyFromBuffer:S->arena
                   sourceOffset:(NSUInteger)S->cls[c].base +
                                (NSUInteger)P->plan[b].victim * rec
                     toBuffer:S->bounce
                destinationOffset:(NSUInteger)b * bounce_stride
                          size:(NSUInteger)rec];
        }
        [be updateFence:S->fence];
        [be endEncoding];
    }
    {
        // CPU copy into the small staging buffer: the driver charges a per
        // submission cost proportional to the size of the host buffer a blit
        // reads from, and the host pool is multi-GiB while stage is ~14 MiB.
        // One record (~1 MB) per GCD worker: a single thread copies at
        // ~7.7 GB/s on this CPU, well under DDR4's bandwidth.
        // SG_SERIAL_STAGE=1 keeps the single-threaded copy for A/B runs.
        // Cold records follow the promoted ones (stage index n_plan + i); the
        // expert kernels read those straight from stage.
        const double ts0 = now_s();
        uint8_t *st = (uint8_t *)[S->stage contents];
        const uint8_t *src[2 * ML_CACHE_BATCH];
        const uint32_t n_src = P->n_plan + P->n_cold;
        for (uint32_t b = 0; b < n_src; b++) {
            const uint32_t e = b < P->n_plan ? P->plan[b].expert : P->cold[b - P->n_plan];
            const ml_loc *l = &S->loc[sg_expert_index(P->il, e)];
            src[b] = ml_host_ptr(S, l->host_off);
        }
        if (ml_parallel_copy() && n_src > 1) {
            const uint8_t *const *srcp = src;   // blocks cannot capture arrays
            sg_cpu_apply(SG_CPU_PHASE_DECODE, n_src, ^(size_t b) {
                memcpy(st + b * rec, srcp[b], (size_t)rec);
            });
        } else {
            for (uint32_t b = 0; b < n_src; b++) memcpy(st + (size_t)b * rec, src[b], (size_t)rec);
        }
        S->stage_time += now_s() - ts0;
        S->cold_runs += P->n_cold;
        S->bytes_cold += (uint64_t)P->n_cold * rec;
        if (P->n_plan == 0) return;
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        if (any_victim) [be waitForFence:S->fence];
        for (uint32_t b = 0; b < P->n_plan; b++) {
            [be copyFromBuffer:S->stage sourceOffset:(NSUInteger)b * rec
                        toBuffer:S->arena
                destinationOffset:(NSUInteger)S->cls[c].base +
                                  (NSUInteger)P->plan[b].dest * rec
                          size:(NSUInteger)rec];
        }
        [be updateFence:S->fence];
        [be endEncoding];
    }
}

static void ml_cache_commit_plan(ml_store *S, ml_cache_plan *P) {
    if (P->n_plan == 0) return;
    const uint32_t c = P->cls;
    const uint64_t rec = S->cls[c].slot_bytes;
    const uint64_t bounce_stride = S->max_rec;
    // Victim writebacks first, in parallel: each goes bounce slot b -> the
    // incoming record's host hole, all distinct (victims are unique per plan).
    {
        uint8_t *dst[ML_CACHE_BATCH];
        uint32_t idx[ML_CACHE_BATCH], nw = 0;
        for (uint32_t b = 0; b < P->n_plan; b++) {
            if (P->plan[b].victim < 0) continue;
            const ml_loc *l = &S->loc[sg_expert_index(P->il, P->plan[b].expert)];
            dst[nw] = ml_host_ptr(S, l->host_off);
            idx[nw++] = b;
        }
        const uint8_t *bounce = (const uint8_t *)[S->bounce contents];
        if (ml_parallel_copy() && nw > 1) {
            uint8_t *const *dstp = dst;          // blocks cannot capture arrays
            const uint32_t *idxp = idx;
            sg_cpu_apply(SG_CPU_PHASE_DECODE, nw, ^(size_t i) {
                memcpy(dstp[i], bounce + (size_t)idxp[i] * bounce_stride, (size_t)rec);
            });
        } else {
            for (uint32_t i = 0; i < nw; i++) {
                memcpy(dst[i], bounce + (size_t)idx[i] * bounce_stride, (size_t)rec);
            }
        }
    }
    for (uint32_t b = 0; b < P->n_plan; b++) {
        const uint32_t e = P->plan[b].expert;
        ml_loc *l = &S->loc[sg_expert_index(P->il, e)];
        S->gen++;
        S->misses++;
        S->miss_cls[c]++;
        S->bytes_h2d += rec;
        S->h2d_cls[c] += rec;
        if (P->plan[b].victim >= 0) {
            ml_slot *vs = &S->slots[c][P->plan[b].victim];
            const ml_owner old = vs->own;
            ml_loc *vl = &S->loc[sg_expert_index(old.layer, old.expert)];
            vl->tier = 0;
            vl->host_off = l->host_off;
            if (P->plan[b].dest != (uint32_t)P->plan[b].victim) {
                // the victim's VRAM slot rotates back to the free pool
                S->slots[c][P->plan[b].victim].valid = false;
            }
            S->bytes_d2h += rec;
            S->d2h_cls[c] += rec;
            S->evictions++;
        }
        l->tier = 1;
        l->cls = (uint8_t)c;
        l->slot = P->plan[b].dest;
        S->slots[c][P->plan[b].dest] =
            (ml_slot){ { (uint16_t)P->il, (uint16_t)e }, true, false, S->gen };
    }
}

static bool ml_cache_fetch_many(ml_store *S, id<MTLCommandQueue> q, uint32_t il,
                                const uint32_t *experts, uint32_t count) {
    while (count > 0) {
        const uint32_t n = count > ML_CACHE_BATCH ? ML_CACHE_BATCH : count;
        ml_cache_plan P;
        if (!ml_cache_plan_build(S, il, experts, n, &P, false)) return false;
        if (P.n_plan > 0) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            ml_cache_encode_blits(S, &P, cb);
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                ml_store_poison(S, il, "fetch command buffer");
                return false;
            }
            ml_cache_commit_plan(S, &P);
        }
        experts += n;
        count -= n;
    }
    return true;
}

static bool ml_cache_fetch(ml_store *S, id<MTLCommandQueue> q, uint32_t il, uint32_t e) {
    return ml_cache_fetch_many(S, q, il, &e, 1);
}

static void ml_cache_pin(ml_store *S, uint32_t il, uint32_t e) {
    const ml_loc *l = &S->loc[sg_expert_index(il, e)];
    S->slots[l->cls][l->slot].pinned = true;
}

static void ml_cache_unpin(ml_store *S, uint32_t il, uint32_t e) {
    const ml_loc *l = &S->loc[sg_expert_index(il, e)];
    S->slots[l->cls][l->slot].pinned = false;
}

// ---- M8 grouped prefill ----------------------------------------------------
// A ubatch keeps per-token FFN intermediates in one place so a layer can route
// all its tokens together: an expert is fetched once and its projections run
// over the tokens that chose it with matvec_multi. Token mixers still run one
// token at a time until the batched mixer lands; the experts are the streamed
// part, so grouping them is what matters for PCIe.
#define ML_UB 32
#define ML_STAGE_BATCH 16

typedef struct {
    id<MTLBuffer> res;     // [ML_UB][n_hc*n_embd] residuals
    id<MTLBuffer> mixed;   // [ML_UB][n_embd]
    id<MTLBuffer> moe;     // [ML_UB][n_embd]
    id<MTLBuffer> inject;  // [ML_UB][n_hc]
    id<MTLBuffer> topk_i;  // [ML_UB][k]
    id<MTLBuffer> topk_p;  // [ML_UB][k]
    id<MTLBuffer> gx;      // [8][n_embd] gathered rows for one chunk
    id<MTLBuffer> h1;      // [ML_UB*k][n_ff_exp] packed expert gate
    id<MTLBuffer> h2;      // [ML_UB*k][n_ff_exp]
    id<MTLBuffer> out;     // [ML_UB*k][n_embd]
    id<MTLBuffer> so;      // [ML_UB][n_ff_shexp]
    id<MTLBuffer> su;      // [ML_UB][n_ff_shexp]
    id<MTLBuffer> sd;      // [ML_UB][n_embd]
    id<MTLBuffer> tok_idx; // [ML_UB*k] CSR token list
    id<MTLBuffer> weights; // [ML_UB*k] routing weights in CSR order
    id<MTLBuffer> preg;    // [ML_UB] shared-expert gates
} ml_batch;

static bool ml_batch_init(ml_ctx *C, ml_batch *B) {
    const sg_hparams *h = C->h;
    id<MTLDevice> dev = C->dev;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    const uint32_t items = ML_UB * k;
    memset(B, 0, sizeof(*B));
    B->res = ml_alloc(dev, (size_t)ML_UB * hcd);
    B->mixed = ml_alloc(dev, (size_t)ML_UB * n);
    B->moe = ml_alloc(dev, (size_t)ML_UB * n);
    B->inject = ml_alloc(dev, (size_t)ML_UB * hc);
    B->topk_i = ml_alloc_bytes(dev, (size_t)items * sizeof(uint32_t));
    B->topk_p = ml_alloc(dev, (size_t)items);
    B->gx = ml_alloc(dev, (size_t)8 * n);
    B->h1 = ml_alloc(dev, (size_t)items * h->n_ff_exp);
    B->h2 = ml_alloc(dev, (size_t)items * h->n_ff_exp);
    B->out = ml_alloc(dev, (size_t)items * n);
    B->so = ml_alloc(dev, (size_t)ML_UB * h->n_ff_shexp);
    B->su = ml_alloc(dev, (size_t)ML_UB * h->n_ff_shexp);
    B->sd = ml_alloc(dev, (size_t)ML_UB * n);
    B->tok_idx = ml_alloc_bytes(dev, (size_t)items * sizeof(uint32_t));
    B->weights = ml_alloc(dev, (size_t)items);
    B->preg = ml_alloc(dev, (size_t)ML_UB);
    return B->res != nil && B->mixed != nil && B->moe != nil && B->inject != nil &&
           B->topk_i != nil && B->topk_p != nil && B->gx != nil && B->h1 != nil &&
           B->h2 != nil && B->out != nil && B->so != nil && B->su != nil && B->sd != nil &&
           B->tok_idx != nil && B->weights != nil && B->preg != nil;
}

// Encodes one expert over its token range [j0, j0+cnt) in chunks of 8 (the
// matvec_multi width): gather the routed rows, gate/up, silu*mul, down, then
// accumulate the weighted result into each token's moe row. j0 and weights are
// indexed over the whole ubatch list, so a chunk writes its own packed slot.
static void ml_enc_expert(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_batch *B,
                          const ml_mat w[3], uint32_t j0, uint32_t cnt) {
    const uint32_t n = C->h->n_embd, ff = C->h->n_ff_exp;
    for (uint32_t c0 = 0; c0 < cnt; c0 += 8) {
        const uint32_t ct = cnt - c0 < 8 ? cnt - c0 : 8;
        const uint32_t jb = j0 + c0;
        const NSUInteger hoff = (NSUInteger)jb * ff * sizeof(float);
        const NSUInteger ooff = (NSUInteger)jb * n * sizeof(float);
        uint32_t m = ct * n;
        [enc setComputePipelineState:C->gather];
        [enc setBuffer:B->mixed offset:0 atIndex:0];
        [enc setBuffer:B->tok_idx offset:0 atIndex:1];
        [enc setBuffer:B->gx offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&jb length:sizeof(jb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_mv_multi(enc, C->mvm, &w[0], B->gx, 0, B->h1, hoff, ct);
        ml_mv_multi(enc, C->mvm, &w[1], B->gx, 0, B->h2, hoff, ct);
        m = ct * ff;
        [enc setComputePipelineState:C->silumul];
        [enc setBuffer:B->h1 offset:hoff atIndex:0];
        [enc setBuffer:B->h2 offset:hoff atIndex:1];
        [enc setBytes:&m length:sizeof(m) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_mv_multi(enc, C->mvm, &w[2], B->h1, hoff, B->out, ooff, ct);
        m = ct * n;
        [enc setComputePipelineState:C->accum];
        [enc setBuffer:B->moe offset:0 atIndex:0];
        [enc setBuffer:B->out offset:0 atIndex:1];
        [enc setBuffer:B->tok_idx offset:0 atIndex:2];
        [enc setBuffer:B->weights offset:0 atIndex:3];
        [enc setBytes:&n length:sizeof(n) atIndex:4];
        [enc setBytes:&jb length:sizeof(jb) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// Issues the host->ring blit for one staging batch; the caller waits.
// Grouped MoE over T tokens (T <= ML_UB). B->mixed/inject/topk must hold the
// per-token FFN prelude; writes the post-FFN residual into B->res[0..T).
// Hits, miss chunks (staged through the ring with GPU-side fences), the shared
// expert and the combine all run in one command buffer: one wait per layer.
// SG_TOPK_DUMP=file: every prefill routing decision as text rows
// "layer seq e0..e7 p0..p7" (seq counts the layer's tokens in prompt order),
// to compare the grouped and tile paths.
static void ml_topk_dump(uint32_t il, const uint32_t *tk, const float *tp, uint32_t T, uint32_t k) {
    static FILE *f = NULL;
    static uint32_t seq[64];
    if (getenv("SG_TOPK_DUMP") == NULL || il >= 64) return;
    if (f == NULL) f = fopen(getenv("SG_TOPK_DUMP"), "w");
    if (f == NULL) return;
    for (uint32_t t = 0; t < T; t++) {
        fprintf(f, "%u %u", il, seq[il]++);
        for (uint32_t r = 0; r < k; r++) fprintf(f, " %u", tk[t * k + r]);
        for (uint32_t r = 0; r < k; r++) fprintf(f, " %.9g", tp[t * k + r]);
        fputc('\n', f);
    }
    fflush(f);
}

static bool ml_ffn_batch(ml_ctx *C, ml_layer *L, ml_store *S, ml_batch *B, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    const uint32_t ne = h->n_expert, ffs = h->n_ff_shexp;
    const uint32_t m = T * k;
    const uint32_t c = S->cls_of_layer[L->il];
    const uint64_t rec = S->cls[c].slot_bytes;

    const uint32_t *tk = (const uint32_t *)[B->topk_i contents];
    const float *tp = (const float *)[B->topk_p contents];
    if (!ml_topk_ok(tk, m, ne, L->il)) return false;
    ml_topk_dump(L->il, tk, tp, T, k);
    for (uint32_t i = 0; i < m; i++) ml_freq_bump(S, L->il, tk[i]);   // prompt routing counts too
    uint32_t counts[256] = {0}, off[257], cur[256];
    for (uint32_t i = 0; i < m; i++) counts[tk[i]]++;
    off[0] = 0;
    for (uint32_t e = 0; e < ne; e++) {
        off[e + 1] = off[e] + counts[e];
        cur[e] = off[e];
    }
    uint32_t *tok_idx = (uint32_t *)[B->tok_idx contents];
    float *weights = (float *)[B->weights contents];
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t r = 0; r < k; r++) {
            const uint32_t e = tk[t * k + r], j = cur[e]++;
            tok_idx[j] = t;
            weights[j] = tp[t * k + r];
        }
    }
    memset([B->moe contents], 0, (size_t)T * n * sizeof(float));

    uint32_t miss[256], n_miss = 0, hit[256], n_hit = 0;
    for (uint32_t e = 0; e < ne; e++) {
        if (counts[e] == 0) continue;
        const ml_loc *l = &S->loc[sg_expert_index(L->il, e)];
        if (l->tier == 1) hit[n_hit++] = e; else miss[n_miss++] = e;
    }

    S->pre_assign += m;
    S->pre_groups += n_hit + n_miss;
    S->pre_hits += n_hit;
    S->pre_h2d += (uint64_t)n_miss * rec;

    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    if (n_hit > 0) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < n_hit; i++) {
            const uint32_t e = hit[i];
            const ml_loc *l = &S->loc[sg_expert_index(L->il, e)];
            ml_mat w[3];
            for (int t = 0; t < 3; t++) {
                w[t] = L->geom[t];
                w[t].buf = S->arena;
                w[t].off = (NSUInteger)S->cls[c].base + (NSUInteger)l->slot * rec + L->proj_off[t];
            }
            ml_enc_expert(enc, C, B, w, off[e], counts[e]);
        }
        [enc endEncoding];
    }
    for (uint32_t r0 = 0; r0 < n_miss; r0 += ML_STAGE_BATCH) {
        const uint32_t r1 = r0 + ML_STAGE_BATCH < n_miss ? r0 + ML_STAGE_BATCH : n_miss;
        {
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            if (r0 > 0) [be waitForFence:S->fence];
            for (uint32_t r = r0; r < r1; r++) {
                const ml_loc *l = &S->loc[sg_expert_index(L->il, miss[r])];
                const NSUInteger hoff = (NSUInteger)(l->host_off % ML_HOST_CHUNK);
                id<MTLBuffer> hsrc = S->host_chunks[l->host_off / ML_HOST_CHUNK];
                [be copyFromBuffer:hsrc sourceOffset:hoff toBuffer:S->ring
                    destinationOffset:(NSUInteger)(r - r0) * S->ring_rec
                              size:(NSUInteger)rec];
            }
            [be updateFence:S->fence];
            [be endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc waitForFence:S->fence];
            for (uint32_t r = r0; r < r1; r++) {
                const uint32_t e = miss[r];
                ml_mat w[3];
                for (int t = 0; t < 3; t++) {
                    w[t] = L->geom[t];
                    w[t].buf = S->ring;
                    w[t].off = (NSUInteger)(r - r0) * S->ring_rec + L->proj_off[t];
                }
                ml_enc_expert(enc, C, B, w, off[e], counts[e]);
            }
            [enc updateFence:S->fence];
            [enc endEncoding];
        }
    }

    // shared expert over every token, then the per-token combine
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (n_miss > 0) [enc waitForFence:S->fence];
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            const uint32_t ct = T - t0 < 8 ? T - t0 : 8;
            const NSUInteger xoff = (NSUInteger)t0 * n * sizeof(float);
            const NSUInteger yoff = (NSUInteger)t0 * ffs * sizeof(float);
            ml_mv_multi(enc, C->mvm, &L->sg, B->mixed, xoff, B->so, yoff, ct);
            ml_mv_multi(enc, C->mvm, &L->su, B->mixed, xoff, B->su, yoff, ct);
        }
        {
            uint32_t mm = T * ffs;
            [enc setComputePipelineState:C->silumul];
            [enc setBuffer:B->so offset:0 atIndex:0];
            [enc setBuffer:B->su offset:0 atIndex:1];
            [enc setBytes:&mm length:sizeof(mm) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((mm + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            const uint32_t ct = T - t0 < 8 ? T - t0 : 8;
            ml_mv_multi(enc, C->mvm, &L->sd, B->so, (NSUInteger)t0 * ffs * sizeof(float),
                        B->sd, (NSUInteger)t0 * n * sizeof(float), ct);
        }
        for (uint32_t t = 0; t < T; t++) {
            const NSUInteger n_off = (NSUInteger)t * n * sizeof(float);
            const NSUInteger p_off = (NSUInteger)t * sizeof(float);
            [enc setComputePipelineState:C->dot];
            [enc setBuffer:B->mixed offset:n_off atIndex:0];
            [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
            [enc setBuffer:B->preg offset:p_off atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            {
                uint32_t one = 1;
                [enc setComputePipelineState:C->sigmoid];
                [enc setBuffer:B->preg offset:p_off atIndex:0];
                [enc setBuffer:B->preg offset:p_off atIndex:1];
                [enc setBytes:&one length:sizeof(one) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            {
                const NSUInteger m_off = (NSUInteger)t * n * sizeof(float);
                [enc setComputePipelineState:C->axpyg];
                [enc setBuffer:B->moe offset:m_off atIndex:0];
                [enc setBuffer:B->sd offset:m_off atIndex:1];
                [enc setBuffer:B->preg offset:p_off atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc setComputePipelineState:C->hccomb];
            [enc setBuffer:B->res offset:(NSUInteger)t * hcd * sizeof(float) atIndex:0];
            [enc setBuffer:B->moe offset:(NSUInteger)t * n * sizeof(float) atIndex:1];
            [enc setBuffer:B->inject offset:(NSUInteger)t * hc * sizeof(float) atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((hc * n + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status != MTLCommandBufferStatusError;
}

// The three expert projections of one layer, in record order.
typedef struct {
    const uint8_t *data;
    uint32_t n_rows;
    uint64_t row_bytes, proj_bytes;
} ml_proj;

static bool ml_proj_get(sg_model *m, uint32_t il, int t, ml_proj *out) {
    static const char *const EXP[] = {
        "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    };
    const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
    if (ti == NULL) return false;
    out->data = sg_gguf_tensor_data(m->g, ti);
    out->n_rows = t == 2 ? m->hp.n_embd : m->hp.n_ff_exp;
    out->row_bytes = sg_gguf_tensor_nbytes(ti) / ((uint64_t)out->n_rows * m->hp.n_expert);
    out->proj_bytes = (uint64_t)out->n_rows * out->row_bytes;
    return true;
}

static int cmp_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

// Keyed CRC plus bijection: every (layer, expert) is found through loc[l][e]
// (never by scanning raw slots) and compared against the GGUF source; the
// maps must agree with each other and be injective.
// Reads a range of the mapped file on all cores: one thread's page faults keep
// a single request in flight at the SSD.
static void ml_prefault(const uint8_t *p, uint64_t n) {
    const uint64_t step = 1ull << 20;
    dispatch_apply((size_t)((n + step - 1) / step), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        volatile uint8_t sink = 0;
        const uint64_t a = i * step, b = a + step < n ? a + step : n;
        for (uint64_t o = a; o < b; o += 4096) sink ^= p[o];
        (void)sink;
    });
}

static uint32_t ml_store_check(ml_store *S, id<MTLCommandQueue> q, sg_model *m,
                               id<MTLBuffer> back, id<MTLBuffer> arena_b) {
    const sg_hparams *h = &m->hp;
    const uint32_t n_exp = h->n_expert;
    uint32_t bad = 0, bad_map = 0, bad_crc = 0;

    uint64_t *host_offs = malloc((size_t)h->n_layer_all * SG_EXPERT_STRIDE * sizeof(uint64_t));
    uint32_t n_host = 0;
    for (uint32_t il = 0; il < S->n_load; il++) {
        for (uint32_t e = 0; e < n_exp; e++) {
            const ml_loc *l = &S->loc[sg_expert_index(il, e)];
            if (l->tier == 1) {
                const ml_slot *sl = &S->slots[l->cls][l->slot];
                if (!sl->valid || sl->own.layer != il || sl->own.expert != e) bad_map++;
            } else {
                host_offs[n_host++] = l->host_off;
            }
        }
    }
    qsort(host_offs, n_host, sizeof(uint64_t), cmp_u64);
    for (uint32_t i = 1; i < n_host; i++) if (host_offs[i] == host_offs[i - 1]) bad_map++;
    free(host_offs);

    for (uint32_t il = 0; il < S->n_load; il++) {
        const ml_loc *l0 = S->loc + sg_expert_index(il, 0);
        for (int t = 0; t < 3; t++) {
            ml_proj pr;
            if (ml_proj_get(m, il, t, &pr)) ml_prefault(pr.data, pr.proj_bytes * n_exp);
        }
        for (uint32_t e = 0; e < n_exp; e++) {
            const ml_loc *l = &l0[e];
            const uint8_t *rec_src = NULL;
            if (l->tier == 0) rec_src = ml_host_ptr(S, l->host_off);
            else {
                const uint64_t rec = S->cls[l->cls].slot_bytes;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:arena_b sourceOffset:(NSUInteger)S->cls[l->cls].base +
                                                     (NSUInteger)l->slot * rec
                        toBuffer:back destinationOffset:0 size:(NSUInteger)rec];
                [be endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) { bad_crc++; continue; }
                rec_src = (const uint8_t *)[back contents];
            }
            uint64_t proj_off = 0;
            for (int t = 0; t < 3; t++) {
                ml_proj pr;
                if (!ml_proj_get(m, il, t, &pr)) { bad_crc++; continue; }
                if (memcmp(rec_src + proj_off, pr.data + (size_t)e * pr.proj_bytes,
                           pr.proj_bytes) != 0) {
                    bad_crc++;
                }
                proj_off += pr.proj_bytes;
            }
        }
    }
    printf("check: %u map errors, %u crc errors\n", bad_map, bad_crc);
    bad = bad_map + bad_crc;
    return bad;
}

// Resets the per-sequence Metal state between rollouts: conv rings, SSM
// state, PLE history, KV/indexer caches and the QSA host copies.
static void ml_state_reset(ml_act *A, const sg_hparams *h, int64_t *prev_tok) {
    memset([A->conv_state contents], 0, (size_t)3 * h->ssm_conv_dim * sizeof(float));
    memset([A->ssm_state contents], 0,
           (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state * sizeof(float));
    memset([A->ple_hist contents], 0,
           (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out * sizeof(float));
    memset(A->sel, 0, g_ctx);
    memset(A->idx_raw_h, 0, (size_t)ML_RAW_ROWS * h->indexer_head_size * sizeof(float));
    memset(A->idx_pool_h, 0, ((size_t)ml_max_pools(h) + 8) * h->indexer_head_size * sizeof(float));
    memset([A->kv contents], 0,
           (size_t)g_ctx * h->n_head_kv * h->n_embd_head_k * sizeof(float));
    memset([A->vv contents], 0,
           (size_t)g_ctx * h->n_head_kv * h->n_embd_head_k * sizeof(float));
    for (int i = 0; i < 8; i++) prev_tok[i] = -1;
}

// Layers 0/1/3 plus one class-1 layer, rolled out through the cache in three
// regimes. Each rollout compares the residual with the CPU reference and then
// checks the store maps.
static int ml_wave_test(ml_ctx *C, ml_store *S, id<MTLBuffer> back) {
    const sg_hparams *h = C->h;
    ml_act A;
    if (!ml_act_init(C, &A)) {
        printf("wave test: activation allocation failed\n");
        return 1;
    }
    char ebuf[256];
    sg_forward *fw = sg_forward_init(C->m, ebuf, sizeof(ebuf));
    if (fw == NULL) {
        printf("wave test: forward init failed: %s\n", ebuf);
        return 1;
    }
    sg_ple_cache *pc = sg_ple_cache_for_model(C->m, 4096, ebuf, sizeof(ebuf));
    if (pc == NULL) {
        printf("wave test: PLE cache failed: %s\n", ebuf);
        sg_forward_free(fw);
        return 1;
    }
    const uint32_t n = h->n_embd, hcd = h->n_embd_out;
    const uint32_t N_POS = 11;
    uint32_t toks[16];
    for (uint32_t p = 0; p < N_POS; p++) toks[p] = (p * 7919u + 1234u) % h->n_vocab;

    float *embd = malloc(n * sizeof(float));
    float *res_host = malloc((size_t)hcd * sizeof(float));
    float *ra = malloc((size_t)hcd * sizeof(float));
    float *rf = malloc((size_t)hcd * sizeof(float));
    float *snap = malloc((size_t)hcd * sizeof(float));

    // Warm and wave-3 rollouts through the store. Heavy swapping is covered
    // by the 4096-access exercise; here the point is the wave path and math.
    struct { uint32_t il, limit, wave; const char *name; } REG[] = {
        // First, while the pool is cold: a 4-slot span forces real eviction
        // on a Class 1 layer (no free slot -> the two-wait exchange).
        { 24, 4,          1, "L24.thr"  },
        { 0,  UINT32_MAX, 8, "L0.warm" },
        { 0,  UINT32_MAX, 3, "L0.wave3" },
        { 1,  UINT32_MAX, 3, "L1.wave3" },
        { 3,  UINT32_MAX, 3, "L3.wave3" },
        { 24, UINT32_MAX, 3, "L24.wave" },
    };
    int failures = 0;
    for (size_t r = 0; r < sizeof(REG) / sizeof(REG[0]); r++) {
        ml_layer L;
        if (!ml_layer_load(C, &L, REG[r].il, S)) {
            printf("%s: weight load failed\n", REG[r].name);
            failures++;
            continue;
        }
        L.wave = REG[r].wave;
        L.ple_cache = pc;
        for (uint32_t c = 0; c < S->n_cls; c++) {
            S->limit[c] = REG[r].limit == UINT32_MAX ? S->cls[c].n_slots : REG[r].limit;
        }
        sg_forward_reset(fw);
        int64_t prev_tok[8];
        ml_state_reset(&A, h, prev_tok);

        const uint64_t hits0 = S->hits, miss0 = S->misses, ev0 = S->evictions, d0 = S->bytes_d2h;
        ml_diff da, df;
        ml_diff_init(&da);
        ml_diff_init(&df);
        bool ok = true;
        for (uint32_t pos = 0; pos < N_POS && ok; pos++) {
            const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
            const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
            if (!sg_dequant_row(te->type, sg_gguf_tensor_data(C->m->g, te) +
                                (size_t)toks[pos] * row_bytes, embd, n)) { ok = false; break; }
            for (uint32_t s = 0; s < h->n_hc; s++) {
                memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            }
            memcpy([A.res contents], res_host, (size_t)hcd * sizeof(float));

            if (!sg_probe_layer_io(fw, REG[r].il, toks[pos], pos, ra, rf)) {
                printf("%s pos %u: CPU probe failed\n", REG[r].name, pos);
                ok = false;
                break;
            }
            if (!ml_step(C, &L, &A, toks[pos], pos, prev_tok, snap)) {
                printf("%s pos %u: Metal step failed\n", REG[r].name, pos);
                ok = false;
                break;
            }
            ml_diff_acc(&da, ra, snap, hcd);
            ml_diff_acc(&df, rf, (const float *)[A.res contents], hcd);
        }
        char nm[24];
        snprintf(nm, sizeof(nm), "%s.A", REG[r].name);
        if (!ml_diff_ok(nm, &da, hcd)) failures++;
        snprintf(nm, sizeof(nm), "%s.F", REG[r].name);
        if (!ml_diff_ok(nm, &df, hcd)) failures++;

        const uint32_t badc = ml_store_check(S, C->queue, C->m, back, S->arena);
        const uint64_t dh = S->hits - hits0, dm = S->misses - miss0, de = S->evictions - ev0;
        printf("%s: %llu hits %llu misses %llu evictions D2H %.2f GiB, store %u bad\n",
               REG[r].name, (unsigned long long)dh, (unsigned long long)dm,
               (unsigned long long)de, (double)(S->bytes_d2h - d0) / 1073741824.0, badc);
        if (badc != 0) failures++;
        if (REG[r].limit != UINT32_MAX && de == 0) {
            printf("%s: forced regime did not evict\n", REG[r].name);
            failures++;
        }
        if (!ok) failures++;
        for (uint32_t c = 0; c < S->n_cls; c++) S->limit[c] = S->cls[c].n_slots;
    }
    free(embd); free(res_host); free(ra); free(rf); free(snap);
    sg_ple_cache_free(pc);
    sg_forward_free(fw);
    return failures;
}
// ---- M7: full model loop ---------------------------------------------------
// Every layer is loaded once and stays resident; the per-layer sequence state
// (KV/indexer for attention layers, conv/SSM/PLE history for SSM layers) is
// swapped into the activation struct as the loop walks the layers. Experts
// come through the M6 store, so the loop exercises the cache under real reuse.

typedef struct {
    id<MTLBuffer> kv, vv, idx_pool, sel_idx;
    id<MTLBuffer> kv_dev, vv_dev;   // SG_ONECB: Private copies the GPU appends to
    id<MTLBuffer> pool_dev;        // and of the pooled indexer keys
    uint32_t kv_dev_fmt;           // their row format, ML_KV_*
    id<MTLBuffer> conv_state, ssm_state, ple_hist;
    id<MTLBuffer> conv_bak, ssm_bak, ple_bak;   // SG_SPEC: state after the first of two tokens
    id<MTLBuffer> conv_bak0, ssm_bak0, ple_bak0;   // SG_SPEC + missing host chunks: state before the first token
    uint8_t *sel;
    float *idx_raw_h, *idx_pool_h, *pool_score_h;
} ml_layer_state;

typedef struct {
    id<MTLBuffer> norm;
    ml_mat down, up, lm_head;
    id<MTLBuffer> logits;
} ml_out_head;

// The drafter takes in T tap rows (the trunk's positions pos ..). With H set it
// then drafts n tokens after a token that sits at position pos + T. Nothing in
// the buffer depends on that token: ml_df_embed writes its row before the commit.
static uint32_t g_df_n = 3;
static double g_df_gpu;   // GPU time of the last call
// How many of the block's rows df_head, df_top and df_pick take for g_df_n drafts:
// some drafters write one after the token itself too, the others start at the first mask.
static uint32_t ml_df_rows(void) { return df_sample_from_anchor(g_df) ? g_df_n : g_df_n + 1; }
static id<MTLCommandBuffer> ml_df_encode(ml_ctx *C, const ml_out_head *H, uint32_t T, uint32_t pos) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, nb = g_df_n + 1;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (T > 0) df_inject(g_df, enc, 0, pos, T);
    if (H != NULL) {
        df_draft(g_df, enc, pos + T, nb);
        const ml_mat *lm = &H->lm_head;
        static int df_mm = -1;
        if (df_mm < 0) df_mm = getenv("SG_DFLASH_MM") != NULL;
        if (df_mm || !df_head(g_df, enc, lm->buf, lm->off, lm->type & 0xff, lm->row_bytes, ml_df_rows()))
            ml_mm(enc, C->mmq, lm, df_hidden(g_df), df_sample_from_anchor(g_df) ? 0 : (NSUInteger)n * 4, n, df_logits(g_df), 0, h->n_vocab, g_df_n, nil, 0);
        df_top(g_df, enc, ml_df_rows());
    }
    [enc endEncoding];
    return cb;
}
// The block's embeddings: the token, then mask tokens, whose rows stay as they are.
// Also where the draft's chain of tokens starts, so call it before every commit of a draft.
static bool ml_df_embed(ml_ctx *C, uint32_t token) {
    static bool masks;
    const uint32_t n = C->h->n_embd;
    const sg_gguf_tensor_info *te = sg_gguf_find_tensor(C->m->g, "token_embd.weight");
    const uint8_t *tab = sg_gguf_tensor_data(C->m->g, te);
    const uint64_t rb = sg_gguf_tensor_nbytes(te) / C->h->n_vocab;
    float *e = df_embd(g_df);
    for (uint32_t t = 0; t < (masks ? 1 : g_df_n + 1); t++)
        if (!sg_dequant_row(te->type, tab + (t == 0 ? token : df_mask(g_df)) * rb, e + (size_t)t * n, n)) return false;
    masks = true;
    df_anchor(g_df, token);
    return true;
}
static bool ml_df_wait(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        printf("dflash: %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }
    g_df_gpu = cb.GPUEndTime - cb.GPUStartTime;
    return true;
}
static bool ml_df_run(ml_ctx *C, const ml_out_head *H, uint32_t token, uint32_t T, uint32_t pos, uint32_t *out, float *prob) {
    id<MTLCommandBuffer> cb = ml_df_encode(C, H, T, pos);
    if (H != NULL && !ml_df_embed(C, token)) return false;
    [cb commit];
    return ml_df_wait(cb) && (H == NULL || df_pick(g_df, token, ml_df_rows(), out, prob));
}

static id<MTLBuffer> ml_alloc0(id<MTLDevice> dev, size_t n_floats) {
    id<MTLBuffer> b = ml_alloc(dev, n_floats);
    if (b != nil) {
        memset([b contents], 0, n_floats * sizeof(float));
    }
    return b;
}

// Recurrent state that only the GPU touches (SSM state, conv rings, PLE
// history). A Shared buffer on this discrete GPU is host RAM, so every
// gdn_delta_step pass would read and write the 2 MiB/layer SSM state across
// PCIe (~240 MiB/token over 30 layers). Private keeps it in HBM; it is zeroed
// with a blit since its contents are not host-visible. Hazard tracking stays
// at the default, as with the Shared buffers, so storage mode is the only
// difference. SG_STATE_SHARED=1 restores the old placement for A/B runs.
static id<MTLBuffer> ml_alloc_state(ml_ctx *C, size_t n_floats) {
    static int shared = -1;
    if (shared < 0) {
        shared = getenv("SG_STATE_SHARED") != NULL;
        fprintf(stderr, "state: recurrent state in %s memory\n",
                shared ? "Shared (host, SG_STATE_SHARED)" : "Private (VRAM)");
    }
    if (shared) return ml_alloc0(C->dev, n_floats);
    const NSUInteger nbytes = (NSUInteger)n_floats * sizeof(float);
    id<MTLBuffer> b = [C->dev newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
    if (b == nil) return nil;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b range:NSMakeRange(0, nbytes) value:0];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return nil;
    ml_hold(b);
    return b;
}

static bool ml_state_init(ml_ctx *C, ml_layer_state *st, uint32_t il) {
    const sg_hparams *h = C->h;
    memset(st, 0, sizeof(*st));
    if (!h->is_recr[il]) {
        const uint32_t kv_dim = h->n_head_kv * h->n_embd_head_k;
        const uint32_t idx_dim = h->indexer_head_size;
        if (g_kv_dev) {
            st->kv_dev_fmt = ml_kv_type();
            const NSUInteger bytes = (NSUInteger)g_ctx * ml_kv_row_bytes(st->kv_dev_fmt, kv_dim);
            st->kv_dev = [C->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            st->vv_dev = [C->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            st->pool_dev = [C->dev newBufferWithLength:(NSUInteger)ml_max_pools(h) * idx_dim * 4
                                               options:MTLResourceStorageModePrivate];
            ml_hold(st->kv_dev); ml_hold(st->vv_dev); ml_hold(st->pool_dev);
        } else {
            st->kv = ml_alloc0(C->dev, (size_t)g_ctx * kv_dim);
            st->vv = ml_alloc0(C->dev, (size_t)g_ctx * kv_dim);
        }
        st->idx_pool = ml_alloc0(C->dev, ((size_t)ml_max_pools(h) + 8) * idx_dim);
        st->sel_idx = ml_alloc_bytes(C->dev, g_ctx * sizeof(uint32_t));
        if (st->sel_idx != nil) {
            uint32_t *si = (uint32_t *)[st->sel_idx contents];
            for (uint32_t j = 0; j < g_ctx; j++) si[j] = j;
        }
        st->sel = calloc(g_ctx, 1);
        st->idx_raw_h = calloc((size_t)ML_RAW_ROWS * idx_dim, sizeof(float));
        st->idx_pool_h = calloc(((size_t)ml_max_pools(h) + 8) * idx_dim, sizeof(float));
        st->pool_score_h = calloc(g_ctx + 8, sizeof(float));
        return (g_kv_dev ? st->kv_dev != nil && st->vv_dev != nil && st->pool_dev != nil
                         : st->kv != nil && st->vv != nil) && st->idx_pool != nil && st->sel_idx != nil &&
               st->sel != NULL && st->idx_raw_h != NULL && st->idx_pool_h != NULL &&
               st->pool_score_h != NULL;
    }
    st->conv_state = ml_alloc_state(C, (size_t)3 * h->ssm_conv_dim);
    st->ssm_state = ml_alloc_state(C, (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state);
    if (h->has_ple && il == h->ple_layer) {
        st->ple_hist = ml_alloc_state(C, (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out);
    }
    return st->conv_state != nil && st->ssm_state != nil &&
           (!h->has_ple || il != h->ple_layer || st->ple_hist != nil);
}

static void ml_state_use(ml_act *A, const ml_layer_state *st, bool attn) {
    if (attn) {
        A->kv_fmt = g_kv_dev ? st->kv_dev_fmt : ML_KV_F32;
        A->kv = g_kv_dev ? st->kv_dev : st->kv;
        A->vv = g_kv_dev ? st->vv_dev : st->vv;
        A->pool_dev = g_kv_dev ? st->pool_dev : nil;
        A->idx_pool = st->idx_pool;
        A->sel_idx = st->sel_idx;
        A->sel = st->sel;
        A->idx_raw_h = st->idx_raw_h;
        A->idx_pool_h = st->idx_pool_h;
        A->pool_score_h = st->pool_score_h;
    } else {
        A->conv_state = st->conv_state;
        A->ssm_state = st->ssm_state;
        if (st->ple_hist != nil) {
            A->ple_hist = st->ple_hist;
        }
    }
}

static bool ml_head_load(ml_ctx *C, ml_out_head *H) {
    const sg_hparams *h = C->h;
    H->norm = ml_vec_private(C, ml_load_vec(C->dev, C->m, "output_hc_norm.weight"));
    if (H->norm == nil ||
        !ml_load(C->dev, C->queue, C->m, "output_hc_down.weight", 0, h->n_hc_lr, &H->down) ||
        !ml_load(C->dev, C->queue, C->m, "output_hc_up.weight", 0, h->n_embd_out, &H->up) ||
        !ml_load(C->dev, C->queue, C->m, "output.weight", 0, h->n_vocab, &H->lm_head)) {
        return false;
    }
    H->logits = ml_alloc(C->dev, h->n_vocab);
    return H->logits != nil;
}

// The final hyper-connection mixer (no inject) then nothing: lm_head follows.
static void ml_hc_final(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                        ml_out_head *H, ml_act *A) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr;
    ml_grms(enc, C->grms, A->res, H->norm, A->xn, n, hc, h->eps, C->grms_tg);
    ml_mv_fast(C, enc, &H->down, A->xn, 0, A->lo, 0);
    {
        const float s = 1.0f / (float)hc;
        [enc setComputePipelineState:C->sscal];
        [enc setBuffer:A->lo offset:0 atIndex:0];
        [enc setBytes:&s length:sizeof(s) atIndex:1];
        [enc setBytes:&lr length:sizeof(lr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((lr + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_mv_fast(C, enc, &H->up, A->lo, 0, A->gate, 0);
    [enc setComputePipelineState:C->hcmix];
    [enc setBuffer:A->xn offset:0 atIndex:0];
    [enc setBuffer:A->gate offset:0 atIndex:1];
    [enc setBuffer:A->mixed offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// SG_TOKENS_OUT=file: every generated token, one per line, for comparing
// decode paths (stdout interleaves diagnostics with the token stream)
static void ml_tok_out(uint32_t t) {
    static FILE *f = NULL;
    static int init = 0;
    if (!init) {
        init = 1;
        if (getenv("SG_TOKENS_OUT") != NULL) f = fopen(getenv("SG_TOKENS_OUT"), "w");
    }
    if (f != NULL) {
        fprintf(f, "%u\n", t);
        fflush(f);
    }
}

// ---- MTP (nextn) draft block -----------------------------------------------
// The block after the trunk (blk n_layer) drafts the token after next from the
// trunk's final hyper-connection residual h (before the output mixer) and the
// embedding of the next token, as llama.cpp's qwen4exp graph_mtp:
//   res_s = eh_proj([rmsnorm(emb)*enorm ; rmsnorm(h_s)*hnorm_s]) per stream s
//   one attention + MoE layer with its own KV (rows = positions; row 0 unused)
//   nextn.hc_head_* mixer, then the shared output head.
typedef struct {
    bool on;
    ml_layer *L;
    ml_layer_state *ST;
    ml_mat eh_proj;
    const float *enorm, *hnorm;   // host copies (f32)
    ml_out_head H;                // nextn hc head + the shared lm_head
    id<MTLBuffer> xin;            // hc x 2n prologue input
    float *e, *hsave;
    uint8_t *valid;               // KV rows the block has written
    uint32_t sel_n;               // valid rows already listed in ST->sel_idx
    const sg_gguf_tensor_info *te;   // token_embd, for the draft's embedding
    const uint8_t *emb_tab;
    uint64_t emb_row_bytes;
    uint64_t chunk_mask;          // host chunks holding the block's expert records
    id<MTLBuffer> idx_dummy;
    uint64_t drafts, accepted;
} ml_mtp;

static bool ml_mtp_init(ml_ctx *C, ml_mtp *M, ml_layer *L, ml_layer_state *ST, ml_store *S,
                        const ml_out_head *Htrunk, sg_ple_cache *pc) {
    const sg_hparams *h = C->h;
    const uint32_t il = h->n_layer, n = h->n_embd;
    memset(M, 0, sizeof(*M));
    if (h->n_layer_all <= h->n_layer) return false;
    if (!ml_layer_load(C, L, il, S) || !ml_state_init(C, ST, il)) return false;
    L->ple_cache = pc;
    L->wave = h->n_expert_used;
    M->valid = calloc(g_ctx, 1);
    if (M->valid == NULL) return false;
    L->kv_valid = M->valid;
    M->te = sg_model_find(C->m, "token_embd.weight");
    if (M->te == NULL || M->te->dims[1] == 0) return false;
    M->emb_row_bytes = sg_gguf_tensor_nbytes(M->te) / M->te->dims[1];
    M->emb_tab = sg_gguf_tensor_data(C->m->g, M->te);
    char nm[96];
    snprintf(nm, sizeof(nm), "blk.%u.nextn.eh_proj.weight", il);
    if (!ml_load(C->dev, C->queue, C->m, nm, 0, n, &M->eh_proj)) return false;
    const char *vec[2] = { "enorm", "hnorm" };
    for (int i = 0; i < 2; i++) {
        snprintf(nm, sizeof(nm), "blk.%u.nextn.%s.weight", il, vec[i]);
        const sg_gguf_tensor_info *t = sg_model_find(C->m, nm);
        if (t == NULL || t->type != 0) return false;
        const float *d = sg_gguf_tensor_data(C->m->g, t);
        if (i == 0) M->enorm = d; else M->hnorm = d;
    }
    snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_norm.weight", il);
    M->H.norm = ml_vec_private(C, ml_load_vec(C->dev, C->m, nm));
    snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_down.weight", il);
    if (M->H.norm == nil || !ml_load(C->dev, C->queue, C->m, nm, 0, h->n_hc_lr, &M->H.down)) return false;
    snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_up.weight", il);
    if (!ml_load(C->dev, C->queue, C->m, nm, 0, h->n_embd_out, &M->H.up)) return false;
    M->H.lm_head = Htrunk->lm_head;
    M->H.logits = ml_alloc(C->dev, h->n_vocab);
    M->xin = ml_alloc(C->dev, (size_t)h->n_hc * 2 * n);
    M->e = malloc(n * sizeof(float));
    M->hsave = malloc((size_t)h->n_embd_out * sizeof(float));
    M->L = L;
    M->ST = ST;
    for (uint32_t e = 0; e < h->n_expert; e++) {
        const ml_loc *l = &S->loc[sg_expert_index(il, e)];
        if (l->tier == 0) M->chunk_mask |= 1ull << (l->host_off / ML_HOST_CHUNK);
    }
    M->idx_dummy = ml_alloc(C->dev, (size_t)h->n_layer_all * h->indexer_head_size);
    M->on = M->idx_dummy != nil && M->H.logits != nil && M->xin != nil && M->e != NULL && M->hsave != NULL;
    return M->on;
}

static uint32_t ml_argmax(const float *x, uint32_t n);

// One draft step: h (hc x n, stream-major) is the trunk residual at pos-1,
// token the token at pos. Leaves A's scratch and res overwritten; returns the
// draft for pos+1 in *draft.
static bool ml_mtp_step(ml_ctx *C, ml_mtp *M, ml_act *A, const float *hres, uint32_t token,
                        uint32_t pos, uint32_t *draft) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const sg_gguf_tensor_info *te = M->te;
    const uint64_t row_bytes = M->emb_row_bytes;
    const uint8_t *emb_tab = M->emb_tab;
    if (!sg_dequant_row(te->type, emb_tab + (size_t)token * row_bytes, M->e, n)) {
        fprintf(stderr, "mtp: embedding row failed\n");
        return false;
    }
    float *x = (float *)[M->xin contents];
    sg_rmsnorm(x, M->e, M->enorm, n, h->eps);
    for (uint32_t s = 1; s < hc; s++) memcpy(x + (size_t)s * 2 * n, x, n * sizeof(float));
    for (uint32_t s = 0; s < hc; s++) {
        sg_rmsnorm(x + (size_t)s * 2 * n + n, hres + (size_t)s * n, M->hnorm + (size_t)s * n, n, h->eps);
    }
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (uint32_t s = 0; s < hc; s++) {
        ml_mv_fast(C, enc, &M->eh_proj, M->xin, (NSUInteger)s * 2 * n * sizeof(float),
                   A->res, (NSUInteger)s * n * sizeof(float));
    }
    [enc endEncoding];
    [cb commit];   // FIFO: ml_mix's command buffers run behind it; checked below
    id<MTLCommandBuffer> eh_cb = cb;
    // the block itself through the per-layer host path
    int64_t ptmp[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    M->valid[pos] = 1;
    ml_state_use(A, M->ST, true);
    if (!ml_mix(C, M->L, A, token, pos, ptmp, NULL, true)) {
        fprintf(stderr, "mtp: attention failed\n");
        return false;
    }
    if (eh_cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "mtp: eh_proj failed: %s\n", [[eh_cb.error description] UTF8String]);
        return false;
    }
    ml_ffn_pend pd;
    if (!ml_ffn_begin(C, M->L, A, &pd)) { fprintf(stderr, "mtp: ffn begin failed\n"); return false; }
    if (!ml_ffn_end(C, &pd)) { fprintf(stderr, "mtp: ffn end failed\n"); return false; }
    cb = [C->queue commandBuffer];
    enc = [cb computeCommandEncoder];
    ml_hc_final(enc, C, &M->H, A);
    ml_mv_fast(C, enc, &M->H.lm_head, A->mixed, 0, M->H.logits, 0);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    const float *lg = (const float *)[M->H.logits contents];
    *draft = ml_argmax(lg, h->n_vocab);
    return true;
}

// Greedy tokens from the CPU reference, one forward per token. Runs before
// the expert store exists so the two never hold their state at the same time.
static bool ml_cpu_oracle(sg_model *m, const uint32_t *prompt, uint32_t n_prompt,
                          uint32_t n_gen, uint32_t *out) {
    char ebuf[256];
    sg_forward *fw = sg_forward_init(m, ebuf, sizeof(ebuf));
    if (fw == NULL) {
        printf("oracle: %s\n", ebuf);
        return false;
    }
    sg_forward_reset(fw);
    uint32_t pos = 0;
    bool ok = true;
    for (uint32_t p = 0; p < n_prompt && ok; p++) {
        ok = sg_forward_token(fw, prompt[p], pos++);
    }
    for (uint32_t i = 0; i < n_gen && ok; i++) {
        out[i] = sg_sample_greedy(fw);
        if (i + 1 < n_gen) {
            ok = sg_forward_token(fw, out[i], pos++);
        }
    }
    sg_forward_free(fw);
    if (!ok) {
        printf("oracle: CPU forward failed\n");
    }
    return ok;
}

// Prompt + n_gen greedy tokens on Metal, each position compared with the CPU
// oracle. Positions are teacher-forced: on a mismatch the oracle token is fed
// so later positions stay comparable.
// The PLE EOS sits mid-prompt so the n-gram history cut is exercised
// in the full loop, not just in the row-cache test.
static const uint32_t ML_GEN_PROMPT[] = { 9707, 1879, 248044, 11, 3 };
#define ML_GEN_PROMPT_N 5

// Prompt ubatch: layers outer, tokens inner, so one layer's experts are routed
// across every token of the ubatch before the next layer. Persistent state is
// per layer and each layer sees its tokens in position order, so the result is
// identical to running the tokens one at a time. Leaves the last token's final
// residual in A->res for the caller's output head.
static bool ml_prefill(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST,
                       ml_act *A, ml_batch *B, const uint32_t *tokens, uint32_t T,
                       uint32_t pos0, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *emb_tab = sg_gguf_tensor_data(C->m->g, te);
    float *embd = malloc(n * sizeof(float));
    float *bres = (float *)[B->res contents];
    float *bmix = (float *)[B->mixed contents];
    float *binj = (float *)[B->inject contents];
    bool ok = embd != NULL && T <= ML_UB;
    for (uint32_t t = 0; t < T && ok; t++) {
        if (!sg_dequant_row(te->type, emb_tab + (size_t)tokens[t] * row_bytes, embd, n)) {
            ok = false;
            break;
        }
        for (uint32_t s = 0; s < hc; s++) {
            memcpy(bres + (size_t)t * hcd + (size_t)s * n, embd, n * sizeof(float));
        }
    }
    for (uint32_t il = 0; il < h->n_layer && ok; il++) {
        ml_layer *L = &LS[il];
        ml_state_use(A, &ST[il], !h->is_recr[il]);
        const double tm = now_s();
        const bool ple_layer = h->has_ple && il == h->ple_layer;
        if (L->is_recr && !ple_layer) {
            // Pure SSM layer: every token's mixer + router runs GPU-side in one
            // command buffer; vcopy moves the per-token residual/ffn inputs
            // between the batch arrays and the shared scratch.
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t t = 0; t < T && ok; t++) {
                const NSUInteger roff = (NSUInteger)t * hcd * sizeof(float);
                ml_vcopy(enc, C->vcopy, B->res, roff, A->res, 0, hcd);
                ok = ml_mix_ssm_encode(enc, C, L, A, tokens[t], prev_tok, true);
                if (!ok) break;
                ml_vcopy(enc, C->vcopy, A->res, 0, B->res, roff, hcd);
                ml_vcopy(enc, C->vcopy, A->mixed, 0, B->mixed,
                         (NSUInteger)t * n * sizeof(float), n);
                ml_vcopy(enc, C->vcopy, A->inj_buf, A->inj_off, B->inject,
                         (NSUInteger)t * hc * sizeof(float), hc);
                ml_vcopy(enc, C->vcopy, A->topk_i, 0, B->topk_i,
                         (NSUInteger)t * k * sizeof(uint32_t), k);
                ml_vcopy(enc, C->vcopy, A->topk_p, 0, B->topk_p,
                         (NSUInteger)t * k * sizeof(float), k);
            }
            [enc endEncoding];
            [cb commit];
            if (ok) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) ok = false;
            }
        } else {
            for (uint32_t t = 0; t < T && ok; t++) {
                memcpy([A->res contents], bres + (size_t)t * hcd, (size_t)hcd * sizeof(float));
                ok = ml_mix(C, L, A, tokens[t], pos0 + t, prev_tok, NULL, true);
                if (!ok) break;
                const double tf = now_s();
                memcpy(bres + (size_t)t * hcd, [A->res contents], (size_t)hcd * sizeof(float));
                memcpy(bmix + (size_t)t * n, [A->mixed contents], n * sizeof(float));
                memcpy(binj + (size_t)t * hc, (const uint8_t *)[A->inj_buf contents] + A->inj_off, hc * sizeof(float));
                memcpy((uint32_t *)[B->topk_i contents] + (size_t)t * k,
                       [A->topk_i contents], k * sizeof(uint32_t));
                memcpy((float *)[B->topk_p contents] + (size_t)t * k,
                       [A->topk_p contents], k * sizeof(float));
                C->prof_ffn += now_s() - tf;
            }
        }
        C->prof_mix += now_s() - tm;
        if (!ok) break;
        const double tb = now_s();
        ok = ml_ffn_batch(C, L, S, B, T);
        C->prof_ffn += now_s() - tb;
    }
    if (ok) {
        memcpy([A->res contents], bres + (size_t)(T - 1) * hcd, (size_t)hcd * sizeof(float));
    }
    free(embd);
    return ok;
}

// SG_TILE_PROF=1: GPU timestamps at dispatch boundaries inside the tile
// path (the only per-dispatch counter this AMD GPU exposes to Metal). Each
// ml_tp(enc, label, flop) closes a segment since the previous mark.
#define ML_TP_MAX 8192
#define ML_TP_LAB 64
static struct {
    int on;
    id<MTLCounterSampleBuffer> sb;
    uint32_t n;
    int lab[ML_TP_MAX];
    double flop[ML_TP_MAX];
    const char *names[ML_TP_LAB];
    double t[ML_TP_LAB], f[ML_TP_LAB];
    uint32_t n_lab;
    double ns_per_tick;
} TP;

static void ml_tp_init(ml_ctx *C) {
    TP.on = getenv("SG_TILE_PROF") != NULL;
    if (!TP.on) return;
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> cs in C->dev.counterSets) if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts;
    d.storageMode = MTLStorageModeShared;
    d.sampleCount = ML_TP_MAX;
    NSError *err = nil;
    TP.sb = ts != nil ? [C->dev newCounterSampleBufferWithDescriptor:d error:&err] : nil;
    if (TP.sb == nil) { printf("tile-prof: no timestamp sample buffer\n"); TP.on = 0; return; }
    MTLTimestamp c0, g0, c1, g1;
    [C->dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    usleep(200000);
    [C->dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    TP.ns_per_tick = (double)(c1 - c0) / (double)(g1 - g0);
}

static void ml_tp(id<MTLComputeCommandEncoder> enc, const char *label, double flop) {
    if (!TP.on || TP.n >= ML_TP_MAX) return;
    int li = -1;
    if (label != NULL) {
        for (uint32_t i = 0; i < TP.n_lab; i++) if (strcmp(TP.names[i], label) == 0) li = (int)i;
        if (li < 0 && TP.n_lab < ML_TP_LAB) { li = (int)TP.n_lab; TP.names[TP.n_lab++] = label; }
    }
    TP.lab[TP.n] = li;
    TP.flop[TP.n] = flop;
    [enc sampleCountersInBuffer:TP.sb atSampleIndex:TP.n withBarrier:YES];
    TP.n++;
}

static void ml_tp_flush(void) {
    if (!TP.on || TP.n == 0) return;
    NSData *data = [TP.sb resolveCounterRange:NSMakeRange(0, TP.n)];
    const MTLCounterResultTimestamp *r = (const MTLCounterResultTimestamp *)data.bytes;
    for (uint32_t i = 1; i < TP.n && data != nil; i++) {
        if (TP.lab[i] < 0 || r[i].timestamp == MTLCounterErrorValue || r[i - 1].timestamp == MTLCounterErrorValue) continue;
        TP.t[TP.lab[i]] += (double)(r[i].timestamp - r[i - 1].timestamp) * TP.ns_per_tick * 1e-9;
        TP.f[TP.lab[i]] += TP.flop[i];
    }
    TP.n = 0;
}

static void ml_tp_report(double wall) {
    if (!TP.on) return;
    double tot = 0.0;
    for (uint32_t i = 0; i < TP.n_lab; i++) tot += TP.t[i];
    printf("tile-prof: GPU-timed kernels %.3f s of %.3f s wall (%.0f%%)\n", tot, wall, 100.0 * tot / wall);
    for (int pass = 0; pass < 1; pass++) {
        uint32_t order[ML_TP_LAB];
        for (uint32_t i = 0; i < TP.n_lab; i++) order[i] = i;
        for (uint32_t i = 0; i < TP.n_lab; i++)
            for (uint32_t j = i + 1; j < TP.n_lab; j++)
                if (TP.t[order[j]] > TP.t[order[i]]) { uint32_t x = order[i]; order[i] = order[j]; order[j] = x; }
        for (uint32_t i = 0; i < TP.n_lab; i++) {
            const uint32_t k = order[i];
            printf("tile-prof: %-18s %7.1f ms %5.1f%%", TP.names[k], TP.t[k] * 1e3, 100.0 * TP.t[k] / tot);
            if (TP.f[k] > 0) printf("  %7.0f GFLOP/s", TP.f[k] / TP.t[k] * 1e-9);
            printf("\n");
        }
    }
}

// ---- SG_PREFILL_TILE: large-tile prefill ----------------------------------
static bool ml_tile_warming;   // setup warm-up pass: no routing statistics
// The prompt runs in tiles of up to cap tokens. Pure SSM layers run the whole
// tile through one command buffer: projections as matrix-matrix products
// (mm_q, weights read once per 64 tokens), the conv and GDN recurrences as
// one dispatch each (state held in registers across the tile), small ops with
// a token grid dimension. Attention/PLE layers still run per token (ml_mix).
// The FFN groups the tile's routed tokens by expert and runs every active
// expert in one grouped dispatch per projection (mm_qg); non-resident experts
// are read in place from their host records, once per tile.
typedef struct {
    uint32_t cap;
    uint64_t act_bytes;            // VRAM of the buffers below
    id<MTLBuffer> res, xn, gate, di_a, di_f, mixed, qkvz, ba, decay, beta, conv, attn, tmp, normed, out, logits;
    id<MTLBuffer> h1, h2, eout, so, su, sd, preg;
    id<MTLBuffer> st_res, st_mixed, st_dif;          // Shared staging for per-token layers
    id<MTLBuffer> topk_i, topk_p, tok_idx, inv, grp; // Shared, host-written or host-read
    id<MTLBuffer> qfull, qn, gatev, kn, vnew, aout, kbuf, vbuf;   // attention (k/vbuf: g_ctx rows, VRAM)
    id<MTLBuffer> idxq, ipool, iscore, iblk;                      // QSA selection (nil when the run never selects)
    id<MTLBuffer> idxraw;                                         // Shared: indexer keys for host pooling
    id<MTLBuffer> ple_sh, ple_emb, pkey, pq, pval, pgated, pconv; // PLE (ple_sh Shared, host-gathered rows)
    // Cold-expert staging (SG_TILE_STAGE, default on): while layer L runs, a
    // blit on a second queue copies all of layer L+1's host-resident expert
    // records into stg[(L+1) & 1], so the expert GEMMs read VRAM only.
    id<MTLCommandQueue> stq;
    id<MTLBuffer> stg[2];
    uint32_t stg_cap;              // records per staging buffer
    bool stg_all;                  // that is enough for every layer
    uint64_t stg_rec;              // bytes per staging slot (largest class)
    int32_t stg_idx[2][256];       // staging slot of expert e, -1 = not staged
    int32_t stg_layer[2];          // layer held by each buffer, -1 = none
    bool seed;                     // this tile leaves the prompt's hot experts in VRAM (SG_SEED)
    id<MTLSharedEvent> seed_ev;    // layer il's FFN is done: value seed_v + il + 1
    uint64_t seed_v;
    id<MTLSharedEvent> seed_ev2;   // layer il's swaps have read stg: the same value
    uint64_t seed_wait[2];         // ... which a demand copy into stg[b] waits for, 0 = none
    id<MTLCommandBuffer> seed_cb;  // the last swap
    uint32_t seed_n;
    id<MTLCommandBuffer> stg_cb[2][64];   // chunked copies of each buffer (all waited)
    uint32_t stg_ncb[2];
    dispatch_group_t stg_late[2];  // the records of dropped host chunks, on their way from the SSD (ml_ram)
    id<MTLCommandBuffer> ffn_cb;   // committed FFN not yet waited (the next mixer queues behind it)
    uint32_t ffn_il;
    NSUInteger topk_off;   // where ml_t_ffn_pre writes its routes (ml_few_step: per layer)
} ml_tile;

typedef struct { uint64_t addr; uint32_t t0, cnt; } ml_mm_group;   // mm_group in sengine.metal

// The stages of a layer run one after another and none reads another's
// buffers, so they share them: per stage the largest goes into the first
// slot, the next into the second, ... Whole buffer objects are shared, which
// keeps Metal's hazard tracking between stages and command buffers.
#define ML_STAGES 5
#define ML_XN_PAD_MAX 512u   // see ml_xn_pad
// Floats from one row of a tile's B->mixed to the next (padded like B->xn).
static uint32_t ml_mixed_stride(uint32_t n) {
    static int pad = -1;
    if (pad < 0) pad = getenv("SG_MIX_PAD") ? atoi(getenv("SG_MIX_PAD")) & ~31 : 32;
    return n + (pad < 0 ? 0 : (uint32_t)pad > ML_XN_PAD_MAX ? ML_XN_PAD_MAX : (uint32_t)pad);
}
typedef struct { __strong id<MTLBuffer> *dst; size_t n; } ml_want;
typedef struct { ml_want w[ML_STAGES][8]; uint32_t n[ML_STAGES]; } ml_shares;
static void ml_share(ml_shares *Q, int stage, __strong id<MTLBuffer> *dst, size_t n_floats) {
    uint32_t k = Q->n[stage]++;
    for (; k > 0 && Q->w[stage][k - 1].n < n_floats; k--) Q->w[stage][k] = Q->w[stage][k - 1];
    Q->w[stage][k] = (ml_want){ dst, n_floats };
}
static bool ml_shares_alloc(ml_ctx *C, ml_shares *Q) {
    for (uint32_t k = 0; k < 8; k++) {
        size_t n = 0;
        for (int s = 0; s < ML_STAGES; s++) if (k < Q->n[s] && Q->w[s][k].n > n) n = Q->w[s][k].n;
        if (n == 0) continue;
        id<MTLBuffer> b = ml_alloc_act(C, n);
        if (b == nil) return false;
        for (int s = 0; s < ML_STAGES; s++) if (k < Q->n[s]) *Q->w[s][k].dst = b;
    }
    return true;
}

#define ML_FEW 4   // tokens in one decode step at most, see ml_few_encode
static bool ml_tile_init(ml_ctx *C, ml_tile *B, uint32_t cap) {
    const sg_hparams *h = C->h;
    const size_t T = cap, n = h->n_embd, hcd = h->n_embd_out, lrh = h->n_hc_lr + h->n_hc;
    const size_t nv = h->ssm_dt_rank, vd = h->ssm_d_value, cd = h->ssm_conv_dim, k = h->n_expert_used;
    memset(B, 0, sizeof(*B));
    const uint64_t act0 = g_act_bytes;
    ml_shares Q; memset(&Q, 0, sizeof(Q));   // stages: recurrent, attention, FFN, PLE, HC mix
    B->cap = cap;
    B->res = ml_alloc_act(C, T * hcd);   ml_share(&Q, 4, &B->xn, T * (hcd + ML_XN_PAD_MAX));   ml_share(&Q, 4, &B->gate, T * hcd);
    B->di_a = ml_alloc_act(C, T * lrh);  B->di_f = ml_alloc_act(C, T * lrh); B->mixed = ml_alloc_act(C, T * (n + ML_XN_PAD_MAX));
    ml_share(&Q, 0, &B->qkvz, T * (cd + vd)); ml_share(&Q, 0, &B->ba, T * 2 * nv);
    ml_share(&Q, 0, &B->decay, T * nv);  ml_share(&Q, 0, &B->beta, T * nv);  ml_share(&Q, 0, &B->conv, T * cd);
    ml_share(&Q, 0, &B->attn, T * vd);   ml_share(&Q, 0, &B->tmp, T * vd);   ml_share(&Q, 0, &B->normed, T * vd);
    B->out = ml_alloc_act(C, T * n);     B->logits = ml_alloc_act(C, T * h->n_expert);
    ml_share(&Q, 2, &B->h1, T * k * h->n_ff_exp); ml_share(&Q, 2, &B->h2, T * k * h->n_ff_exp);
    ml_share(&Q, 2, &B->eout, T * k * n);
    ml_share(&Q, 2, &B->so, T * h->n_ff_shexp); ml_share(&Q, 2, &B->su, T * h->n_ff_shexp);
    ml_share(&Q, 2, &B->sd, T * n);      B->preg = ml_alloc_act(C, T);
    B->st_res = ml_alloc(C->dev, T * hcd); B->st_mixed = ml_alloc(C->dev, T * n); B->st_dif = ml_alloc(C->dev, T * lrh);
    B->topk_i = ml_alloc_bytes(C->dev, T * k * 4); B->topk_p = ml_alloc(C->dev, T * k);
    B->tok_idx = ml_alloc_bytes(C->dev, T * k * 4); B->inv = ml_alloc_bytes(C->dev, T * k * 4);
    B->grp = ml_alloc_bytes(C->dev, 3 * 256 * sizeof(ml_mm_group));
    {
        const size_t hd = h->n_embd_head_k, nq = (size_t)h->n_head * hd, kvd = (size_t)h->n_head_kv * hd;
        ml_share(&Q, 1, &B->qfull, T * 2 * nq); ml_share(&Q, 1, &B->qn, T * nq); ml_share(&Q, 1, &B->gatev, T * nq);
        ml_share(&Q, 1, &B->kn, T * kvd); ml_share(&Q, 1, &B->vnew, T * kvd); ml_share(&Q, 1, &B->aout, T * nq);
        // the host-KV mode stages a layer's rows here
        B->kbuf = ml_alloc_act(C, (size_t)(g_kv_dev ? 1 : g_ctx) * kvd); B->vbuf = ml_alloc_act(C, (size_t)(g_kv_dev ? 1 : g_ctx) * kvd);
        B->idxraw = ml_alloc(C->dev, T * (h->indexer_head_size ? h->indexer_head_size : 1));
        if (h->has_ple) {
            const size_t pe = (size_t)h->ple_n_heads * h->ple_head_dim;
            B->ple_sh = ml_alloc(C->dev, T * pe); ml_share(&Q, 3, &B->ple_emb, T * pe);
            ml_share(&Q, 3, &B->pkey, T * hcd); ml_share(&Q, 3, &B->pq, T * hcd); ml_share(&Q, 3, &B->pval, T * n);
            ml_share(&Q, 3, &B->pgated, T * hcd); ml_share(&Q, 3, &B->pconv, T * hcd);
            if (B->ple_sh == nil) return false;
        }
        B->stg_layer[0] = B->stg_layer[1] = -1;
        if (getenv("SG_TILE_STAGE") == NULL || atoi(getenv("SG_TILE_STAGE")) != 0) {
            B->stq = C->q_io != nil ? C->q_io : [C->dev newCommandQueue];
            ml_hold(B->stq);
        }
        if (!ml_shares_alloc(C, &Q)) return false;
        if (B->kbuf == nil || B->vbuf == nil || B->idxraw == nil) return false;
        if (ml_gpu_sel(h) && g_ctx > h->indexer_top_k) {
            const size_t mp = ml_max_pools(h);
            const bool vf = getenv("SG_SEL_VERIFY") != NULL;   // the host reads these two back
            B->idxq = vf ? ml_alloc(C->dev, (size_t)T * 512) : ml_alloc_act(C, (size_t)T * 512);
            B->iblk = vf ? ml_alloc(C->dev, (size_t)T * h->indexer_top_k) : ml_alloc_act(C, (size_t)T * h->indexer_top_k);
            B->ipool = ml_alloc_act(C, g_kv_dev ? 128 : mp * 128);
            B->iscore = ml_alloc_act(C, (size_t)T * mp);
            if (B->idxq == nil || B->iblk == nil || B->ipool == nil || B->iscore == nil) return false;
        }
    }
    id<MTLBuffer> all[] = { B->res, B->xn, B->gate, B->di_a, B->di_f, B->mixed, B->qkvz, B->ba, B->decay, B->beta,
                            B->conv, B->attn, B->tmp, B->normed, B->out, B->logits, B->h1, B->h2, B->eout, B->so,
                            B->su, B->sd, B->preg, B->st_res, B->st_mixed, B->st_dif, B->topk_i, B->topk_p,
                            B->tok_idx, B->inv, B->grp };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) if (all[i] == nil) return false;
    if (cap >= 1024 && (getenv("SG_MM_UNP") == NULL || atoi(getenv("SG_MM_UNP")) != 0)) g_mm_unp = ml_alloc_act(C, ML_MM_UNP_BYTES / 4);
    ml_dot_wait();
    if (g_dot != nil && cap > ML_FEW) g_dot_x = ml_alloc_act(C, ML_DOT_X_BYTES / 4);   // a step of a few tokens never uses it
    B->act_bytes = g_act_bytes - act0;
    return h->ssm_d_state % 4 == 0 && h->ssm_d_state % 32 == 0 && h->ssm_d_state <= 256 &&
           h->n_expert <= 256 && h->n_expert_used <= 8 && (h->n_hc_lr + h->n_hc) % 4 == 0 &&
           h->n_embd % 32 == 0 && h->n_ff_exp % 32 == 0;
}

static double ml_mmf(const ml_mat *w, uint32_t T) { return 2.0 * w->n_in * w->n_out * T; }

// small-op dispatch: grid (ceil(nx/256), T) of 256 threads
static void ml_t_grid(id<MTLComputeCommandEncoder> enc, uint32_t nx, uint32_t T) {
    [enc dispatchThreadgroups:MTLSizeMake((nx + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Spare floats after each row of B->xn. hc down reads 64 of its 8192-float
// rows at once; exactly 32 KB apart they compete for the same cache sets
// (3000 tokens: 549 ms without padding, 361 with 32 floats, 361 with 160).
static uint32_t ml_xn_pad(void) {
    static int pad = -1;
    if (pad < 0) pad = getenv("SG_XN_PAD") ? atoi(getenv("SG_XN_PAD")) & ~31 : 32;
    return pad < 0 ? 0 : (uint32_t)pad > ML_XN_PAD_MAX ? ML_XN_PAD_MAX : (uint32_t)pad;
}
static void ml_t_grms(id<MTLComputeCommandEncoder> enc, ml_ctx *C, id<MTLBuffer> x, id<MTLBuffer> w,
                      id<MTLBuffer> y, uint32_t T, uint32_t pad) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const float eps = h->eps;
    // SG_GRMS_OLD=1: one simdgroup per row (the decode kernel's summation order)
    static int v4 = -1;
    if (v4 < 0) v4 = getenv("SG_GRMS_OLD") == NULL && C->t_grms4 != nil && n % 4 == 0 && n <= 4096;
    [enc setComputePipelineState:v4 ? C->t_grms4 : C->t_grms];
    [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&n length:4 atIndex:3]; [enc setBytes:&eps length:4 atIndex:4]; [enc setBytes:&hc length:4 atIndex:5];
    [enc setBytes:&pad length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(hc, T, 1) threadsPerThreadgroup:MTLSizeMake(v4 ? 256 : 32, 1, 1)];
}

// HC mix for the tile: grms, down|inject in one product (di rows [T][lr+hc]),
// scale_silu on the low-rank part, up, mix. Writes B->mixed; inject stays in di.
static void ml_t_hc_mix(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_tile *B, id<MTLBuffer> norm_w,
                        const ml_mat *up, const ml_mat *di, id<MTLBuffer> dib, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr, hcd = h->n_embd_out, lrh = lr + hc;
    static int grms2 = -1, skip_hcgrms = -1;
    if (grms2 < 0) { grms2 = getenv("SG_GRMS2") != NULL; skip_hcgrms = getenv("SG_SKIP_HCGRMS") != NULL; }
    if (grms2) {   // diagnostic: separates command buffer start from the norm
        ml_t_grms(enc, C, B->res, norm_w, B->xn, T, ml_xn_pad());
        ml_tp(enc, "s: hc grms (1st run)", 0);
    }
    if (!skip_hcgrms)   // timing experiment only: wrong output
        ml_t_grms(enc, C, B->res, norm_w, B->xn, T, ml_xn_pad());
    ml_tp(enc, "s: hc grms", 0);
    ml_mm(enc, C->mmq, di, B->xn, 0, hcd + ml_xn_pad(), dib, 0, lrh, T, nil, 0);
    ml_tp(enc, "mm hc down", ml_mmf(di, T));
    {
        const float s = 1.0f / (float)hc;
        [enc setComputePipelineState:C->t_ssil];
        [enc setBuffer:dib offset:0 atIndex:0]; [enc setBytes:&s length:4 atIndex:1];
        [enc setBytes:&lr length:4 atIndex:2]; [enc setBytes:&lrh length:4 atIndex:3];
        ml_t_grid(enc, lr, T);
    }
    ml_mat upl = *up;
    upl.n_in = lr;
    ml_tp(enc, "s: scale_silu", 0);
    ml_mm(enc, C->mmq, &upl, dib, 0, lrh, B->gate, 0, hcd, T, nil, 0);
    ml_tp(enc, "mm hc up", ml_mmf(&upl, T));
    [enc setComputePipelineState:C->t_hcmix];
    [enc setBuffer:B->xn offset:0 atIndex:0]; [enc setBuffer:B->gate offset:0 atIndex:1];
    [enc setBuffer:B->mixed offset:0 atIndex:2];
    const uint32_t pad = ml_xn_pad();
    [enc setBytes:&n length:4 atIndex:3]; [enc setBytes:&hc length:4 atIndex:4]; [enc setBytes:&pad length:4 atIndex:5];
    const uint32_t ms = ml_mixed_stride(n);
    [enc setBytes:&ms length:4 atIndex:6];
    ml_t_grid(enc, n / 4, T);
    ml_tp(enc, "s: hcmix", 0);
}

static void ml_t_ffn_pre(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_tile *B, uint32_t T) {
    const sg_hparams *h = C->h;
    ml_t_hc_mix(enc, C, B, L->hc_ffn_norm, &L->hc_ffn_up, &L->hc_ffn_di, B->di_f, T);
    ml_mm(enc, C->mmq, &L->router, B->mixed, 0, ml_mixed_stride(h->n_embd), B->logits, 0, h->n_expert, T, nil, 0);
    ml_tp(enc, "mm router", ml_mmf(&L->router, T));
    [enc setComputePipelineState:C->t_topk];
    [enc setBuffer:B->logits offset:0 atIndex:0]; [enc setBuffer:B->topk_i offset:B->topk_off atIndex:1];
    [enc setBuffer:B->topk_p offset:B->topk_off atIndex:2];
    [enc setBytes:&h->n_expert length:4 atIndex:3]; [enc setBytes:&h->n_expert_used length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ml_tp(enc, "s: topk", 0);
}

// One pure SSM layer's token mixer + FFN prelude for the whole tile.
static void ml_t_ssm(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A, ml_tile *B, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr, lrh = lr + hc;
    const uint32_t head = h->ssm_d_state, nv = h->ssm_dt_rank, nk = h->ssm_n_group;
    const uint32_t kd = h->ssm_d_key, cd = h->ssm_conv_dim, vd = h->ssm_d_value, qd = cd + vd;
    const float eps = h->eps;
    ml_t_hc_mix(enc, C, B, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, B->di_a, T);
    ml_df_tap(enc, L->il, B->mixed, ml_mixed_stride(n), T);
    ml_mm(enc, C->mmq, &L->qkv, B->mixed, 0, ml_mixed_stride(n), B->qkvz, 0, qd, T, nil, 0);
    ml_tp(enc, "mm ssm qkv", ml_mmf(&L->qkv, T));
    g_dot_x_reuse = true;
    ml_mm(enc, C->mmq, &L->ba, B->mixed, 0, ml_mixed_stride(n), B->ba, 0, 2 * nv, T, nil, 0);
    g_dot_x_reuse = false;
    ml_tp(enc, "mm ssm ba", ml_mmf(&L->ba, T));
    [enc setComputePipelineState:C->t_ssmg];
    [enc setBuffer:B->ba offset:0 atIndex:0]; [enc setBuffer:L->dt_b offset:0 atIndex:1];
    [enc setBuffer:L->ssm_a offset:0 atIndex:2]; [enc setBuffer:B->decay offset:0 atIndex:3];
    [enc setBuffer:B->beta offset:0 atIndex:4]; [enc setBytes:&nv length:4 atIndex:5];
    ml_t_grid(enc, nv, T);
    ml_tp(enc, "s: ssm gates", 0);
    if (T > 64 && C->convpar != nil && C->convhs != nil) {
        [enc setComputePipelineState:C->convpar];
        [enc setBuffer:B->qkvz offset:0 atIndex:0]; [enc setBuffer:L->conv_w offset:0 atIndex:1];
        [enc setBuffer:A->conv_state offset:0 atIndex:2]; [enc setBuffer:B->conv offset:0 atIndex:3];
        [enc setBytes:&cd length:4 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
        [enc setBytes:&qd length:4 atIndex:6]; [enc setBytes:&cd length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((cd + 255) / 256, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:C->convhs];
        [enc setBuffer:B->qkvz offset:0 atIndex:0];
        [enc setBuffer:(A->conv_new != nil ? A->conv_new : A->conv_state) offset:0 atIndex:1];
        [enc setBytes:&cd length:4 atIndex:2]; [enc setBytes:&T length:4 atIndex:3]; [enc setBytes:&qd length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((cd + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_tp(enc, "conv seq", 0);
    } else {
        const uint32_t kc = 4;
        [enc setComputePipelineState:C->convseq];
        [enc setBuffer:B->qkvz offset:0 atIndex:0]; [enc setBuffer:L->conv_w offset:0 atIndex:1];
        [enc setBuffer:A->conv_state offset:0 atIndex:2]; [enc setBuffer:B->conv offset:0 atIndex:3];
        [enc setBytes:&cd length:4 atIndex:4]; [enc setBytes:&kc length:4 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
        [enc setBytes:&qd length:4 atIndex:7]; [enc setBytes:&cd length:4 atIndex:8];
        const uint32_t dil1 = 1;
        [enc setBytes:&dil1 length:4 atIndex:9];
        [enc setBuffer:(A->conv_new != nil ? A->conv_new : A->conv_state) offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((cd + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_tp(enc, "conv seq", 0);
        ml_un(enc, C->silu, B->conv, B->conv, T * cd);
    }
    [enc setComputePipelineState:C->t_l2n];
    [enc setBuffer:B->conv offset:0 atIndex:0]; [enc setBytes:&head length:4 atIndex:1];
    [enc setBytes:&eps length:4 atIndex:2]; [enc setBytes:&cd length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2 * nk, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ml_tp(enc, "s: silu+l2norm", 0);
    {
        const struct { uint32_t head, n_k, n_v, T, k_stride, q_stride, v_stride, d_stride, o_stride; float scale; }
            ga = { head, nk, nv, T, cd, cd, cd, nv, vd, 1.0f / sqrtf((float)head) };
        const bool rowk = C->gdnrow != nil && head == 128, few = T <= 8 && C->gdnfew != nil && head == 128;
        [enc setComputePipelineState:few ? C->gdnfew : rowk ? C->gdnrow : C->gdnseq];
        if (few) [enc setBuffer:(A->ssm_new != nil ? A->ssm_new : A->ssm_state) offset:0 atIndex:8];
        [enc setBuffer:A->ssm_state offset:0 atIndex:0];
        [enc setBuffer:B->conv offset:(NSUInteger)kd * 4 atIndex:1];
        [enc setBuffer:B->conv offset:0 atIndex:2];
        [enc setBuffer:B->conv offset:(NSUInteger)2 * kd * 4 atIndex:3];
        [enc setBuffer:B->decay offset:0 atIndex:4]; [enc setBuffer:B->beta offset:0 atIndex:5];
        [enc setBuffer:B->attn offset:0 atIndex:6]; [enc setBytes:&ga length:sizeof(ga) atIndex:7];
        if (few) [enc dispatchThreadgroups:MTLSizeMake(nv * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else [enc dispatchThreadgroups:MTLSizeMake(rowk ? nv * 16 : (nv * head + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(rowk ? 32 : 256, 1, 1)];
        ml_tp(enc, "gdn seq", 4.0 * nv * head * head * T);
    }
    if (head == 128 && C->t_rmsmulsig != nil) {
        [enc setComputePipelineState:C->t_rmsmulsig];
        [enc setBuffer:B->attn offset:0 atIndex:0]; [enc setBuffer:L->ssm_norm offset:0 atIndex:1];
        [enc setBuffer:B->qkvz offset:(NSUInteger)cd * 4 atIndex:2]; [enc setBuffer:B->normed offset:0 atIndex:3];
        [enc setBytes:&nv length:4 atIndex:4]; [enc setBytes:&qd length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        ml_rmsrows(enc, C->rms, B->attn, L->ssm_norm, B->tmp, head, T * nv, eps);
        [enc setComputePipelineState:C->t_mulsig];
        [enc setBuffer:B->tmp offset:0 atIndex:0]; [enc setBuffer:B->qkvz offset:(NSUInteger)cd * 4 atIndex:1];
        [enc setBuffer:B->normed offset:0 atIndex:2]; [enc setBytes:&vd length:4 atIndex:3]; [enc setBytes:&qd length:4 atIndex:4];
        ml_t_grid(enc, vd, T);
    }
    ml_tp(enc, "s: rms+mulsig", 0);
    ml_mm(enc, C->mmq, &L->ssm_out, B->normed, 0, vd, B->out, 0, n, T, nil, 0);
    ml_tp(enc, "mm ssm out", ml_mmf(&L->ssm_out, T));
    [enc setComputePipelineState:C->t_hccomb];
    [enc setBuffer:B->res offset:0 atIndex:0]; [enc setBuffer:B->out offset:0 atIndex:1];
    [enc setBuffer:B->di_a offset:(NSUInteger)lr * 4 atIndex:2];
    [enc setBytes:&n length:4 atIndex:3]; [enc setBytes:&hc length:4 atIndex:4]; [enc setBytes:&lrh length:4 atIndex:5];
    ml_t_grid(enc, n / 4, T);
    ml_t_ffn_pre(enc, C, L, B, T);
}

// Attention layers run as a tile when the layer's KV has no holes: over every
// key while the QSA indexer keeps them all, else over the GPU's selection.
static bool ml_t_attn_ok(ml_ctx *C, ml_layer *L, uint32_t pos0, uint32_t T) {
    const sg_hparams *h = C->h;
    static int attn_tok = -1;
    if (attn_tok < 0) attn_tok = getenv("SG_TILE_ATTN_TOKEN") != NULL;
    if (L->kv_valid != NULL || pos0 + T > g_ctx || attn_tok) return false;
    if (ml_attn_selects_all(h, L->il, pos0 + T - 1)) return pos0 + T <= 4096;   // t_attn_causal's scores[]
    return ml_gpu_sel(h);
}

// The tile's attention over every key with 8-bit scores (dattn.h), out of the scratch of the matrix products. false: not done
static bool ml_t_dattn(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_tile *B, ml_act *A, const sg_dattn_args *a, bool can) {
    if (!can || a->T < SG_DA_T || g_dot == nil || g_dot_x == nil || g_mm_unp == nil) return false;   // g_dot: ml_dot_wait is through
    if (sg_dattn_keys(a) > g_mm_unp.length || sg_dattn_queries(a) > g_dot_x.length || !sg_dattn_open(C->dev, C->queue, a->hd, SG_DA_Q8)) return false;
    ml_tp(enc, "small ops", 0);
    sg_dattn_encode(enc, a, SG_DA_Q8, (sg_dattn_io){ B->qn, A->kv, A->vv, B->aout, nil, nil, g_mm_unp, g_dot_x, 0, 0, 0 });
    return true;
}

// One full-attention layer's mixer + FFN prelude for the tile. K/V rows for
// [0, pos0+T) are assembled in VRAM (earlier rows from the host cache, the
// tile's own rows from the projections); the tile's rows are also appended
// to the host cache for decode.
static void ml_t_attn(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A, ml_tile *B,
                      uint32_t T, uint32_t pos0) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr, lrh = lr + hc;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t kvd = nkv * hd, nq = nh * hd, idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    const float eps = h->eps, scale = 1.0f / sqrtf((float)hd), fb = h->rope_freq_base;
    const uint32_t nrot = h->n_rot;
    ml_t_hc_mix(enc, C, B, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, B->di_a, T);
    ml_df_tap(enc, L->il, B->mixed, ml_mixed_stride(n), T);
    ml_mm(enc, C->mmq, &L->wq, B->mixed, 0, ml_mixed_stride(n), B->qfull, 0, 2 * nq, T, nil, 0);
    ml_tp(enc, "mm attn q", ml_mmf(&L->wq, T));
    g_dot_x_reuse = true;
    ml_mm(enc, C->mmq, &L->wk, B->mixed, 0, ml_mixed_stride(n), B->kn, 0, kvd, T, nil, 0);
    g_dot_x_reuse = true;
    ml_mm(enc, C->mmq, &L->wv, B->mixed, 0, ml_mixed_stride(n), B->vnew, 0, kvd, T, nil, 0);
    ml_tp(enc, "mm attn k v", ml_mmf(&L->wk, T) + ml_mmf(&L->wv, T));
    if (ratio > 0) { g_dot_x_reuse = true; ml_mm(enc, C->mmq, &L->wik, B->mixed, 0, ml_mixed_stride(n), B->idxraw, 0, idx_dim, T, nil, 0); }
    const bool sel = !ml_attn_selects_all(h, L->il, pos0 + T - 1);
    ml_sel_args sa = { pos0, ratio, ratio ? h->indexer_top_k / ratio : 0, ml_max_pools(h), h->indexer_n_head };
    if (sel) { g_dot_x_reuse = true; ml_mm(enc, C->mmq, &L->wiq, B->mixed, 0, ml_mixed_stride(n), B->idxq, 0, 4 * idx_dim, T, nil, 0); }
    g_dot_x_reuse = false;
    ml_tp(enc, "mm attn indexer", ratio > 0 ? ml_mmf(&L->wik, T) : 0);
    [enc setComputePipelineState:C->t_qgn];
    [enc setBuffer:B->qfull offset:0 atIndex:0]; [enc setBuffer:L->q_norm offset:0 atIndex:1];
    [enc setBuffer:B->qn offset:0 atIndex:2]; [enc setBuffer:B->gatev offset:0 atIndex:3];
    [enc setBytes:&hd length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5]; [enc setBytes:&nh length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ml_rmsrows(enc, C->rms, B->kn, L->k_norm, B->kn, hd, T * nkv, eps);
    for (int qk = 0; qk < 2; qk++) {
        const uint32_t heads = qk == 0 ? nh : nkv;
        [enc setComputePipelineState:g_see ? C->t_rope3 : C->t_rope];
        [enc setBuffer:(qk == 0 ? B->qn : B->kn) offset:0 atIndex:0];
        [enc setBytes:&hd length:4 atIndex:1]; [enc setBytes:&nrot length:4 atIndex:2];
        ml_t_place(enc, pos0); [enc setBytes:&fb length:4 atIndex:4];
        [enc setBytes:&heads length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    id<MTLBuffer> ipool = g_kv_dev ? A->pool_dev : B->ipool;
    if (sel || (g_kv_dev && ratio > 0)) {
        // the blocks this tile finishes; the earlier ones are in pool_dev, or
        // come from the host. A plain-token -> drafted-step transition may not
        // yet have copied the block that ended at pos0.
        const uint32_t b0 = pos0 / ratio, nb = (pos0 + T) / ratio - b0;
        if (g_kv_dev && ratio > 0 && pos0 > 0 && pos0 % ratio == 0) {
            ml_vcopy(enc, C->vcopy, A->idx_pool, (NSUInteger)(b0 - 1) * idx_dim * sizeof(float),
                     ipool, (NSUInteger)(b0 - 1) * idx_dim * sizeof(float), idx_dim);
        }
        if (!g_kv_dev && b0 > 0) ml_vcopy(enc, C->vcopy, A->idx_pool, 0, ipool, 0, b0 * idx_dim);
        if (nb > 0) {
            const NSUInteger prev_len = (NSUInteger)ratio * idx_dim * 4;
            [enc setComputePipelineState:g_see ? C->t_ipool3 : C->t_ipool];
            if (g_see) [enc setBuffer:g_place offset:0 atIndex:8];
            [enc setBuffer:B->idxraw offset:0 atIndex:0];
            if (prev_len <= 4096) {
                [enc setBytes:A->idx_raw_h length:prev_len atIndex:1];
            } else {
                id<MTLBuffer> prev = [C->dev newBufferWithBytes:A->idx_raw_h   // the rows of block b0 before pos0
                                                         length:prev_len
                                                        options:MTLResourceStorageModeShared];
                [enc setBuffer:prev offset:0 atIndex:1];
            }
            [enc setBuffer:L->ik_norm offset:0 atIndex:2]; [enc setBuffer:ipool offset:0 atIndex:3];
            [enc setBytes:&sa length:sizeof(sa) atIndex:4]; [enc setBytes:&nrot length:4 atIndex:5];
            [enc setBytes:&fb length:4 atIndex:6]; [enc setBytes:&eps length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    if (sel) {
        const uint32_t nih = h->indexer_n_head;
        ml_rmsrows(enc, C->rms, B->idxq, L->iq_norm, B->idxq, idx_dim, T * nih, eps);
        [enc setComputePipelineState:g_see ? C->t_rope3 : C->t_rope];
        [enc setBuffer:B->idxq offset:0 atIndex:0];
        [enc setBytes:&idx_dim length:4 atIndex:1]; [enc setBytes:&nrot length:4 atIndex:2];
        ml_t_place(enc, pos0); [enc setBytes:&fb length:4 atIndex:4];
        [enc setBytes:&nih length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nih, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ml_sel_encode(enc, C, B->idxq, ipool, B->iscore, B->iblk, &sa, T);
        ml_tp(enc, "qsa select", 0);
    }
    const uint32_t fmt = g_kv_dev ? A->kv_fmt : ML_KV_F32;
    const NSUInteger ro = (NSUInteger)pos0 * kvd * 4;
    if (g_kv_dev) {
        for (int t = 0; t < 2; t++) {
            id<MTLBuffer> src = t == 0 ? B->kn : B->vnew, dst = t == 0 ? A->kv : A->vv;
            if (fmt == ML_KV_F32) { ml_vcopy(enc, C->vcopy, src, 0, dst, ro, T * kvd); continue; }
            [enc setComputePipelineState:C->kvq];
            [enc setBuffer:src offset:0 atIndex:0]; [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&kvd length:4 atIndex:2]; [enc setBytes:&pos0 length:4 atIndex:3];
            [enc setBytes:&fmt length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kvd / 32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else {
        if (pos0 > 0) {
            ml_vcopy(enc, C->vcopy, A->kv, 0, B->kbuf, 0, pos0 * kvd);
            ml_vcopy(enc, C->vcopy, A->vv, 0, B->vbuf, 0, pos0 * kvd);
        }
        ml_vcopy(enc, C->vcopy, B->kn, 0, B->kbuf, ro, T * kvd);
        ml_vcopy(enc, C->vcopy, B->vnew, 0, B->vbuf, ro, T * kvd);
        ml_vcopy(enc, C->vcopy, B->kn, 0, A->kv, ro, T * kvd);
        ml_vcopy(enc, C->vcopy, B->vnew, 0, A->vv, ro, T * kvd);
    }
    // t_attn_flash is specialized to this shape; SG_FLASH_ATTN=0 keeps the old core
    static int flash = -1;
    if (flash < 0) flash = getenv("SG_FLASH_ATTN") == NULL || atoi(getenv("SG_FLASH_ATTN")) != 0;
    const bool use_flash = sel || (flash && hd == 256 && nh == nkv * 8);
    // the fp16 per-pair core, 2.4x t_attn_flash (make bench-attn); SG_PAIR_ATTN=0 keeps fp32
    static int pair = -1;
    if (pair < 0) pair = (getenv("SG_PAIR_ATTN") == NULL || atoi(getenv("SG_PAIR_ATTN")) != 0) &&
                         C->t_attn_pair != nil && C->t_attn_psel != nil;
    const bool use_pair = pair && use_flash && hd == 256 && nh == nkv * 8;
    // a few rows far into the text: every row's keys are split over 16 threadgroups
    // a KV head, as for a plain token (SG_ATTN_FEW=0: one threadgroup)
    static int split = -1;
    if (split < 0) split = getenv("SG_ATTN_FEW") == NULL || atoi(getenv("SG_ATTN_FEW")) != 0;
    if (split && g_kv_dev && T <= ML_ATTN_ROWS && pos0 >= 256 && hd == 256 && nh == nkv * 8 && C->attn_parts == nil)
        C->attn_parts = ml_alloc_private(C->dev, (size_t)ML_ATTN_ROWS * 16 * nh * 260 * 4);
    if (split && g_kv_dev && T <= ML_ATTN_ROWS && pos0 >= 256 && hd == 256 && nh == nkv * 8 && C->attn_parts != nil) {
        const struct { uint32_t n_sel, kv_dim, nh, fmt; float scale; } a = { 0, kvd, nh, fmt, scale };
        [enc setComputePipelineState:sel ? C->attn_fews : C->attn_few];
        [enc setBuffer:B->qn offset:0 atIndex:0]; [enc setBuffer:A->kv offset:0 atIndex:1]; [enc setBuffer:A->vv offset:0 atIndex:2];
        [enc setBuffer:(sel ? B->iblk : B->qn) offset:0 atIndex:3]; [enc setBuffer:C->attn_parts offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5]; [enc setBytes:&sa length:sizeof(sa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nkv, 16, T) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:C->attn_merge];
        [enc setBuffer:C->attn_parts offset:0 atIndex:0]; [enc setBuffer:B->aout offset:0 atIndex:1]; [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nh * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (ml_t_dattn(enc, C, B, A, &(sg_dattn_args){ hd, nh, nkv, pos0, 0, scale, g_ctx, T, 0 }, use_pair && !sel && fmt == ML_KV_Q8)) {
} else {
    [enc setComputePipelineState:use_pair ? (sel ? C->t_attn_psel : C->t_attn_pair)
                                          : sel ? C->t_attn_fsel : use_flash ? C->t_attn_flash : C->t_attn];
    [enc setBuffer:(sel ? B->iblk : B->qn) offset:0 atIndex:11]; [enc setBytes:&sa length:sizeof(sa) atIndex:12];
    [enc setBuffer:B->qn offset:0 atIndex:0]; [enc setBuffer:(g_kv_dev ? A->kv : B->kbuf) offset:0 atIndex:1];
    [enc setBytes:&fmt length:4 atIndex:13];
    [enc setBuffer:(g_kv_dev ? A->vv : B->vbuf) offset:0 atIndex:2]; [enc setBytes:&pos0 length:4 atIndex:3];
    [enc setBuffer:B->aout offset:0 atIndex:5]; [enc setBytes:&hd length:4 atIndex:6];
    [enc setBytes:&kvd length:4 atIndex:7]; [enc setBytes:&nkv length:4 atIndex:8];
    [enc setBytes:&nh length:4 atIndex:9]; [enc setBytes:&scale length:4 atIndex:10];
    ml_tp(enc, "small ops", 0);
    [enc dispatchThreadgroups:MTLSizeMake(use_flash ? nkv : nh, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_tp(enc, "attn core", 4.0 * nh * hd * ((double)T * pos0 + (double)T * (T + 1) / 2));
    [enc setComputePipelineState:C->mulsig];
    {
        const uint32_t m = T * nq;
        [enc setBuffer:B->aout offset:0 atIndex:0]; [enc setBuffer:B->gatev offset:0 atIndex:1];
        [enc setBuffer:B->aout offset:0 atIndex:2]; [enc setBytes:&m length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_tp(enc, "small ops", 0);
    ml_mm(enc, C->mmq, &L->wo, B->aout, 0, nq, B->out, 0, n, T, nil, 0);
    ml_tp(enc, "mm attn o", ml_mmf(&L->wo, T));
    [enc setComputePipelineState:C->t_hccomb];
    [enc setBuffer:B->res offset:0 atIndex:0]; [enc setBuffer:B->out offset:0 atIndex:1];
    [enc setBuffer:B->di_a offset:(NSUInteger)lr * 4 atIndex:2];
    [enc setBytes:&n length:4 atIndex:3]; [enc setBytes:&hc length:4 atIndex:4]; [enc setBytes:&lrh length:4 atIndex:5];
    ml_t_grid(enc, n / 4, T);
    ml_t_ffn_pre(enc, C, L, B, T);
}

// PLE rows for the whole tile: the n-gram contexts advance token by token
// (prev_tok is shifted exactly as ml_ple does), then all T * n_heads rows are
// read and dequantized (sg_ple_gather): random 4 KiB reads across a table of 11
// to 38 GiB, so concurrency is what hides SSD latency.
static bool ml_t_ple_gather(ml_ctx *C, ml_layer *L, ml_tile *B, const uint32_t *tokens, uint32_t T,
                            int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t hd = h->ple_head_dim, nhd = h->ple_n_heads;
    uint64_t *rows = malloc((size_t)T * nhd * sizeof(uint64_t));
    if (rows == NULL || L->ple_tab == NULL) { free(rows); return false; }
    for (uint32_t t = 0; t < T; t++) {
        uint32_t ctx[8];
        ctx[0] = tokens[t];
        bool cut = false;
        for (uint32_t s = 1; s < h->ple_ngram; s++) {
            const int64_t prev = cut ? -1 : prev_tok[s - 1];
            cut = cut || prev < 0 || prev == (int64_t)h->ple_eos_token;
            ctx[s] = cut ? h->ple_eos_token : (uint32_t)prev;
        }
        for (uint32_t s = 7; s > 0; s--) prev_tok[s] = prev_tok[s - 1];
        prev_tok[0] = tokens[t];
        uint32_t hi = 0;
        for (uint32_t ng = 2; ng <= h->ple_ngram; ng++) {
            uint64_t mixv = (uint64_t)ctx[0] * h->ple_layer_multipliers[0];
            for (uint32_t j = 1; j < ng; j++) mixv ^= (uint64_t)ctx[j] * h->ple_layer_multipliers[j];
            for (uint32_t g = 0; g < h->ple_heads_per_ngram; g++, hi++)
                rows[(size_t)t * nhd + hi] = mixv % h->ple_head_vocab[hi] + h->ple_head_offsets[hi];
        }
    }
    const bool ok = sg_ple_gather(C->m, rows, (size_t)T * nhd, (float *)[B->ple_sh contents], hd);
    free(rows);
    return ok;
}

// PLE for the tile (writes into B->res), before the layer's SSM mixer.
static void ml_t_ple(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_tile *B, ml_act *A, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t pe = h->ple_n_heads * h->ple_head_dim;
    ml_vcopy(enc, C->vcopy, B->ple_sh, 0, B->ple_emb, 0, T * pe);
    ml_tp(enc, "small ops", 0);
    ml_mm(enc, C->mmq, &L->ple_k, B->ple_emb, 0, pe, B->pkey, 0, hcd, T, nil, 0);
    ml_mm(enc, C->mmq, &L->ple_v, B->ple_emb, 0, pe, B->pval, 0, n, T, nil, 0);
    ml_tp(enc, "mm ple", ml_mmf(&L->ple_k, T) + ml_mmf(&L->ple_v, T));
    ml_t_grms(enc, C, B->pkey, L->ple_norm_k, B->pkey, T, 0);
    ml_t_grms(enc, C, B->res, L->ple_norm_q, B->pq, T, 0);
    {
        const float inv = 1.0f / sqrtf((float)n);
        [enc setComputePipelineState:C->t_pgate];
        [enc setBuffer:B->pkey offset:0 atIndex:0]; [enc setBuffer:B->pq offset:0 atIndex:1];
        [enc setBuffer:B->pval offset:0 atIndex:2]; [enc setBuffer:B->pgated offset:0 atIndex:3];
        [enc setBytes:&n length:4 atIndex:4]; [enc setBytes:&inv length:4 atIndex:5]; [enc setBytes:&hc length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(hc, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_t_grms(enc, C, B->pgated, L->ple_norm_c, B->pkey, T, 0);
    {
        const uint32_t kc = h->ple_conv_kernel, dil = h->ple_ngram;
        [enc setComputePipelineState:C->convseq];
        [enc setBuffer:B->pkey offset:0 atIndex:0]; [enc setBuffer:L->ple_conv_w offset:0 atIndex:1];
        [enc setBuffer:A->ple_hist offset:0 atIndex:2]; [enc setBuffer:B->pconv offset:0 atIndex:3];
        [enc setBytes:&hcd length:4 atIndex:4]; [enc setBytes:&kc length:4 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
        [enc setBytes:&hcd length:4 atIndex:7]; [enc setBytes:&hcd length:4 atIndex:8]; [enc setBytes:&dil length:4 atIndex:9];
        [enc setBuffer:(A->ple_new != nil ? A->ple_new : A->ple_hist) offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((hcd + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_un(enc, C->silu, B->pconv, B->pconv, T * hcd);
    const float one = 1.0f;
    const uint32_t m = T * hcd;
    for (int t = 0; t < 2; t++) {
        [enc setComputePipelineState:C->axpy];
        [enc setBuffer:B->res offset:0 atIndex:0];
        [enc setBuffer:(t == 0 ? B->pgated : B->pconv) offset:0 atIndex:1];
        [enc setBytes:&one length:4 atIndex:2]; [enc setBytes:&m length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_tp(enc, "ple small ops", 0);
}

// Sizes the staging buffers for the largest per-layer count of host records.
static void ml_t_stage_init(ml_ctx *C, ml_store *S, ml_tile *B) {
    if (B->stq == nil || B->stg[0] != nil) return;
    const sg_hparams *h = C->h;
    uint32_t maxcold = 0;
    uint64_t rec = 0;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        uint32_t cold = 0;
        for (uint32_t e = 0; e < h->n_expert; e++) cold += S->loc[sg_expert_index(il, e)].tier != 1;
        if (cold > maxcold) maxcold = cold;
        const uint64_t r = S->cls[S->cls_of_layer[il]].slot_bytes;
        if (r > rec) rec = r;
    }
    const uint32_t cap = getenv("SG_TILE_STAGE_CAP") ? (uint32_t)atoi(getenv("SG_TILE_STAGE_CAP")) : maxcold;
    B->stg_cap = cap < maxcold ? cap : maxcold;
    B->stg_all = B->stg_cap == maxcold;
    B->stg_rec = (rec + 255) & ~255ull;
    for (int i = 0; i < 2 && B->stg_cap > 0; i++) {
        B->stg[i] = [C->dev newBufferWithLength:(NSUInteger)B->stg_cap * B->stg_rec options:MTLResourceStorageModePrivate];
        if (B->stg[i] == nil) { B->stq = nil; return; }
        ml_hold(B->stg[i]);
    }
    printf("tile: staging 2 x %u records (%.0f MiB each) for host-resident experts\n", B->stg_cap,
           B->stg_cap * B->stg_rec / 1048576.0);
}

// ---- RAM for other apps -----------------------------------------------------
// The experts that are not in VRAM take ~5 GiB of wired RAM. While a prompt is
// read each of them is needed once a tile, one layer after the other, and the
// SSD holds them all: when memory runs short whole host chunks are given back
// and their records come from the file, a layer ahead of the GPU. When there is
// room again they return. Decode reads host records in place, so for it the
// missing chunks are filled with the least used records, see ml_ram_redo; with
// drafts, MTP or a self-test all return before the last tile. Another app fills
// memory faster than a tile takes, so the check runs at every layer; chunks
// come back between tiles only.
// SG_RAM_KEEP=1: never give any back. SG_RAM_DROP=n: always n chunks (for tests).
#define ML_RAM_BATCH 8u    // records read together
#define ML_RAM_SLOTS 4u    // batches between the SSD and the GPU
#define ML_RAM_DEC_MAX 12u // most chunks missing in decode: past this most tokens run twice
static struct {
    sg_stream *files;
    bool gone[ML_MAX_CHUNKS];
    uint64_t pin_mask;              // host chunks that must not be dropped (e.g. MTP block experts)
    uint32_t n_gone, peak;
    uint32_t base;                  // chunks never loaded: the experts do not fit in VRAM and RAM
    dispatch_queue_t q;             // one reader job at a time
    id<MTLBuffer> bounce;           // ML_RAM_SLOTS batches
    id<MTLCommandBuffer> cb[ML_RAM_SLOTS];
    _Atomic bool failed;
    bool may_go;                    // inside a tile: not in warm-up and in the last one
    bool dec;                       // decode copes with missing records (ml_ram_redo)
    uint32_t want;                  // decode: chunks to be without from the next token on
    uint32_t *stamp, tok;           // decode token that last used each record, 0 = none
    uint64_t n_redo, n_load, n_hole;   // decode: tokens run again, records read for them, tokens with chunks missing
    double t_redo;
    id<MTLBuffer> res, res2;        // decode: every layer's input (ml_ram_keep / spec redo)
    double t_last;                  // time of the last change
    uint64_t bytes;                 // read again from the SSD
    double t_wait;                  // the GPU's wait for them
} g_ram;

static bool ml_rec_read(const ml_ctx *C, uint32_t il, uint32_t e, uint8_t *dst) {
    static const char *const EXP[] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
    for (int t = 0; t < 3; t++) {
        const sg_gguf_tensor_info *ti = sg_model_findf(C->m, "blk.%u.%s", il, EXP[t]);
        if (ti == NULL) return false;
        const uint64_t n = sg_gguf_tensor_nbytes(ti) / C->h->n_expert;
        if (!sg_stream_read(g_ram.files, ti, e * n, dst, (size_t)n)) return false;
        dst += n;
    }
    return true;
}

// Copies the listed records (expert, place in the staging buffer) of layer il.
static void ml_ram_stage(ml_ctx *C, ml_store *S, ml_tile *B, int b, uint32_t il, const uint16_t *list, uint32_t n) {
    uint16_t *l = malloc(n * 2 * sizeof(*l));
    if (l == NULL) { g_ram.failed = true; return; }
    memcpy(l, list, n * 2 * sizeof(*l));
    const uint64_t rec = S->cls[S->cls_of_layer[il]].slot_bytes, st = B->stg_rec;
    id<MTLBuffer> to = B->stg[b];
    id<MTLCommandQueue> q = B->stq;
    g_ram.bytes += n * rec;
    dispatch_group_async(B->stg_late[b], g_ram.q, ^{
        @autoreleasepool {
            id<MTLCommandBuffer> last = nil;
            for (uint32_t i = 0, slot = 0; i < n && !g_ram.failed; i += ML_RAM_BATCH, slot = (slot + 1) % ML_RAM_SLOTS) {
                const uint32_t k = n - i < ML_RAM_BATCH ? n - i : ML_RAM_BATCH;
                const NSUInteger at = (NSUInteger)slot * ML_RAM_BATCH * st;
                [g_ram.cb[slot] waitUntilCompleted];
                uint8_t *const p = (uint8_t *)[g_ram.bounce contents] + at;
                sg_cpu_apply_io(SG_CPU_PHASE_PREFILL, k, ^(size_t j) {
                    if (!ml_rec_read(C, il, l[(i + j) * 2], p + j * st)) g_ram.failed = true;
                });
                last = [q commandBuffer];
                id<MTLBlitCommandEncoder> be = [last blitCommandEncoder];
                for (uint32_t j = 0; j < k; j++)
                    [be copyFromBuffer:g_ram.bounce sourceOffset:at + j * st toBuffer:to destinationOffset:(NSUInteger)l[(i + j) * 2 + 1] * st size:(NSUInteger)rec];
                [be endEncoding];
                [last commit];
                g_ram.cb[slot] = last;
            }
            for (uint32_t i = 0; i < ML_RAM_SLOTS; i++) {
                [g_ram.cb[i] waitUntilCompleted];
                if (g_ram.cb[i].status == MTLCommandBufferStatusError) g_ram.failed = true;
                g_ram.cb[i] = nil;
            }
            free(l);
        }
    });
}

// A short tile's experts that are not in memory (expert, staging slot), now.
static bool ml_t_from_file(ml_ctx *C, ml_store *S, ml_tile *B, int b, uint32_t il, const uint16_t *list, uint32_t n) {
    const uint32_t most = ML_RAM_BATCH * ML_RAM_SLOTS;
    const uint64_t rec = S->cls[S->cls_of_layer[il]].slot_bytes, st = B->stg_rec;
    uint8_t *const p = [g_ram.bounce contents];
    const double t0 = now_s();
    __block _Atomic bool ok = true;
    for (uint32_t i = 0; i < n && ok; i += most) @autoreleasepool {
        const uint32_t k = n - i < most ? n - i : most;
        sg_cpu_apply_io(SG_CPU_PHASE_PREFILL, k, ^(size_t j) {
            if (!ml_rec_read(C, il, list[(i + j) * 2], p + j * st)) ok = false;
        });
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        if (B->seed && B->seed_wait[b] > 0) [cb encodeWaitForEvent:B->seed_ev2 value:B->seed_wait[b]];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (uint32_t j = 0; j < k; j++)
            [be copyFromBuffer:g_ram.bounce sourceOffset:j * st toBuffer:B->stg[b] destinationOffset:(NSUInteger)list[(i + j) * 2 + 1] * st size:(NSUInteger)rec];
        [be endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) ok = false;
    }
    g_ram.bytes += n * rec;
    g_ram.t_wait += now_s() - t0;
    if (!ok) fprintf(stderr, "tile: layer %u: reading experts from the file failed\n", il);
    return ok;
}

// Waits for the copies into staging buffer b.
static bool ml_t_stage_wait(ml_tile *B, int b) {
    bool ok = true;
    if (B->stg_late[b] != nil) {
        const double t0 = now_s();
        dispatch_group_wait(B->stg_late[b], DISPATCH_TIME_FOREVER);
        g_ram.t_wait += now_s() - t0;
        ok = !g_ram.failed;
    }
    for (uint32_t i = 0; i < B->stg_ncb[b]; i++) {
        [B->stg_cb[b][i] waitUntilCompleted];
        if (B->stg_cb[b][i].status == MTLCommandBufferStatusError) ok = false;
    }
    return ok;
}

static bool ml_ram_back(ml_ctx *C, ml_store *S, uint32_t c) {
    const uint64_t need = sg_align_up(S->host_used, 16384), at = (uint64_t)c * ML_HOST_CHUNK;
    const size_t len = (size_t)(need - at < ML_HOST_CHUNK ? need - at : ML_HOST_CHUNK);
    void *p = NULL;
    if (posix_memalign(&p, 16384, len) != 0) return false;
    // not fatal: unwired it only is slower when memory is that short
    const bool wired = mlock(p, len) == 0;
    const uint32_t ne = C->h->n_expert, total = S->n_load * ne;
    uint32_t *l = malloc(total * sizeof(*l)), n = 0;
    if (l == NULL) { free(p); return false; }
    for (uint32_t i = 0; i < total; i++)
        if (S->loc[i].tier == 0 && S->loc[i].host_off / ML_HOST_CHUNK == c) l[n++] = i;
    __block _Atomic bool ok = true;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        if (!ml_rec_read(C, l[i] / ne, l[i] % ne, (uint8_t *)p + S->loc[l[i]].host_off % ML_HOST_CHUNK)) ok = false;
    });
    free(l);
    id<MTLBuffer> b = ok ? [C->dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared |
                            (S->host_track ? MTLResourceHazardTrackingModeTracked : MTLResourceHazardTrackingModeUntracked) deallocator:nil] : nil;
    if (b == nil) { if (wired) munlock(p, len); free(p); return false; }
    S->host_wired[c] = p;
    S->host_chunks[c] = b;
    g_ram.gone[c] = false;
    g_ram.n_gone--;
    return true;
}

static void ml_ram_drop(ml_store *S, uint32_t c) {
    const size_t len = S->host_chunks[c].length;
    S->host_chunks[c] = nil;
    munlock(S->host_wired[c], len);
    madvise(S->host_wired[c], len, MADV_FREE);
    free(S->host_wired[c]);
    S->host_wired[c] = NULL;
    g_ram.gone[c] = true;
    if (++g_ram.n_gone > g_ram.peak) g_ram.peak = g_ram.n_gone;
}

// The part of its host records that the worst off size class would keep without
// chunk `less` and those in `not`: in RAM or VRAM (*have), and in RAM, where a
// record read again can take another one's place (*room).
static void ml_ram_left(const ml_ctx *C, const ml_store *S, const bool *not, uint32_t less, double *have, double *room) {
    static uint32_t n[ML_MAX_CHUNKS][ML_MAX_CLS];   // records only trade places within their class
    static bool known = false;
    if (!known) {
        for (uint32_t i = 0; i < S->n_load * C->h->n_expert; i++)
            if (S->loc[i].tier == 0) n[S->loc[i].host_off / ML_HOST_CHUNK][S->cls_of_layer[i / SG_EXPERT_STRIDE]]++;
        known = true;
    }
    *have = *room = 1;
    for (uint32_t k = 0; k < S->n_cls; k++) {
        uint32_t all = 0, h = 0, r = 0;
        for (uint32_t c = 0; c < S->n_host_chunks; c++) {
            all += n[c][k];
            if (g_ram.gone[c] || c == less || (not != NULL && not[c])) continue;
            h += n[c][k];
            if (S->host_wired[c] != NULL) r += n[c][k];
        }
        if (all == 0) continue;
        *have = fmin(*have, (double)h / all);
        *room = fmin(*room, (double)r / all);
    }
}
#define ML_RAM_ROOM 0.2

// The next chunk to give back: the one that leaves every size class the largest
// part of its own, so that each keeps room for the records decode needs. -1: none.
static int32_t ml_ram_pick(const ml_ctx *C, const ml_store *S, const bool *not) {
    int32_t best = -1;
    double most = 0;
    for (uint32_t c = 0; c < S->n_host_chunks; c++) {
        if (g_ram.gone[c] || not[c] || S->host_wired[c] == NULL || (g_ram.pin_mask & (1ull << c))) continue;
        double have, room;
        ml_ram_left(C, S, not, c, &have, &room);
        if (room >= ML_RAM_ROOM && have >= most) { best = (int32_t)c; most = have; }
    }
    return best;
}

// How many chunks should be missing, from the free memory macOS reports.
// Below 28% free: back to 32%. The pressure level stays up long after the
// memory is back, so only its last step (4) counts.
static uint32_t ml_ram_want(double chunk_pct, bool may_return, int fixed, int *avail, int *level) {
    const uint32_t was = g_ram.n_gone;
    *level = 1;
    *avail = 100;
    size_t sz = sizeof(int);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", level, &sz, NULL, 0) != 0) *level = 1;
    sz = sizeof(int);
    if (sysctlbyname("kern.memorystatus_level", avail, &sz, NULL, 0) != 0) *avail = 100;
    if (fixed >= 0) return (uint32_t)fixed;
    if (*avail < 28) return was + (uint32_t)((32 - *avail) / chunk_pct + 1);
    if (*level >= 4) return was + 4;
    if (may_return && was > 0 && *avail > 36) return was - (uint32_t)fmin(was, (*avail - 34) / chunk_pct);
    return was;
}

// Chunks decode leaves out however much memory is free: with more than
// ML_MAP_CHUNKS mapped by a token's submissions the driver maps them anew for
// each, 300 ms a token. SG_RAM_DROP sets the number itself.
#define ML_MAP_CHUNKS 25u
static uint32_t ml_ram_floor(const ml_store *S) {
    if (g_ram.base > 0) return g_ram.base;
    return getenv("SG_RAM_DROP") == NULL && S->n_host_chunks > ML_MAP_CHUNKS ? S->n_host_chunks - ML_MAP_CHUNKS : 0;
}

static bool ml_ram_env(const ml_store *S, int *fixed, double *chunk_pct) {
    uint64_t phys = 0;
    size_t n = sizeof(phys);
    *fixed = getenv("SG_RAM_DROP") != NULL ? atoi(getenv("SG_RAM_DROP")) : -1;
    *chunk_pct = sysctlbyname("hw.memsize", &phys, &n, NULL, 0) == 0 && phys > 0 ? 100.0 * (double)ML_HOST_CHUNK / (double)phys : 1.5;
    if (getenv("SG_RAM_KEEP") == NULL || atoi(getenv("SG_RAM_KEEP")) == 0) return true;
    if (ml_ram_floor(S) == 0) return false;
    *fixed = 0;   // nothing goes for other apps: all of them back for a prompt
    return true;
}

// `left`: tiles to go, this one included, before a tile; 0 inside one, where
// chunks only go. False: records are lost.
static bool ml_ram_adapt(ml_ctx *C, ml_store *S, ml_tile *B, uint32_t left) {
    static int keep = -1, fixed = -1;
    static bool pinned[ML_MAX_CHUNKS];
    static double chunk_pct = 1.5;   // of the machine's memory
    if (keep < 0) {
        keep = !ml_ram_env(S, &fixed, &chunk_pct);
        // Only staged records may go: a short staging buffer leaves some to be
        // read in place, and so are those of the MTP block.
        if (!B->stg_all) keep = 1;
        for (uint32_t i = C->h->n_layer * C->h->n_expert; i < S->n_load * C->h->n_expert; i++)
            if (S->loc[i].tier == 0) pinned[S->loc[i].host_off / ML_HOST_CHUNK] = true;
    }
    if (g_ram.base > 0 && (keep || B->stq == nil || B->stg[0] == nil)) {
        fprintf(stderr, "ram: experts that stay on the SSD need the full staging buffers\n");
        return false;
    }
    if (keep || B->stq == nil || B->stg[0] == nil) return true;
    if (left > 0) g_ram.may_go = left > 1;
    else if (!g_ram.may_go) return true;
    const double t0 = now_s();
    // the free memory macOS reports follows a change with a delay
    if (left != 1 && fixed < 0 && t0 - g_ram.t_last < 0.5) return true;
    int level, avail;
    const uint32_t was = g_ram.n_gone;
    uint32_t want = ml_ram_want(chunk_pct, left != 0, fixed, &avail, &level);
    if (left == 1) want = g_ram.dec ? (want < ML_RAM_DEC_MAX ? want : ML_RAM_DEC_MAX) : 0;
    if (want < g_ram.base) want = g_ram.base;
    if (left == 1 && want > was) want = was;
    if (want > S->n_host_chunks) want = S->n_host_chunks;
    // chunks that decode went without are missing here too: their records need the reader
    if ((want > was || (was > 0 && want > 0)) && g_ram.bounce == nil) {
        if (g_ram.files == NULL) g_ram.files = sg_stream_open(C->m->g, false);
        g_ram.bounce = [C->dev newBufferWithLength:(NSUInteger)ML_RAM_SLOTS * ML_RAM_BATCH * B->stg_rec options:MTLResourceStorageModeShared];
        if (g_ram.q == nil) g_ram.q = dispatch_queue_create("metalaxc.ram", DISPATCH_QUEUE_SERIAL);
        for (int b = 0; b < 2; b++) if (B->stg_late[b] == nil) B->stg_late[b] = dispatch_group_create();
        if (g_ram.files == NULL || g_ram.bounce == nil) { keep = 1; return was == 0; }
    }
    if (want == was || (left == 0 && want < was)) return true;
    // no copy may still read a chunk that goes
    for (int b = 0; b < 2; b++) {
        if (!ml_t_stage_wait(B, b)) { g_ram.failed = true; return false; }
        for (uint32_t i = 0; i < 64; i++) B->stg_cb[b][i] = nil;
        B->stg_ncb[b] = 0;
    }
    for (int32_t c; g_ram.n_gone < want && (c = ml_ram_pick(C, S, pinned)) >= 0;) ml_ram_drop(S, (uint32_t)c);
    for (uint32_t c = 0; c < S->n_host_chunks && g_ram.n_gone > want; c++) if (g_ram.gone[c] && !ml_ram_back(C, S, c)) return false;
    if (g_ram.n_gone == was) return true;   // the rest is pinned
    g_ram.t_last = now_s();
    printf("ram: %d%% free, pressure %d: %u of %u host chunks given back (was %u) in %.2f s\n", avail, level, g_ram.n_gone, S->n_host_chunks, was, g_ram.t_last - t0);
    fflush(stdout);
    return true;
}

// Tiles of at least this many tokens stage a layer's whole host part ahead.
static uint32_t ml_t_stage_min(void) {
    static int v = -1;
    if (v < 0) v = getenv("SG_TILE_STAGE_MIN") ? atoi(getenv("SG_TILE_STAGE_MIN")) : 64;
    return (uint32_t)v;
}

// Starts copying layer il's host records into stg[il & 1] on the staging queue.
static void ml_t_stage(ml_ctx *C, ml_store *S, ml_tile *B, uint32_t il, uint32_t T) {
    // a short tile uses few experts: ml_t_ffn copies those once the routing is known
    if (B->stq == nil || B->stg[0] == nil || il >= C->h->n_layer || T < ml_t_stage_min()) return;
    const int b = il & 1;
    (void)ml_t_stage_wait(B, b);   // previous user
    (void)ml_ram_adapt(C, S, B, 0);   // a failed copy also fails the next wait
    B->stg_ncb[b] = 0;
    const uint64_t rec = S->cls[S->cls_of_layer[il]].slot_bytes;
    // small command buffers (SG_TILE_STAGE_CHUNK records each) so the compute
    // queue's command buffers can be scheduled between them
    static uint32_t chunk = 0;
    if (chunk == 0) {
        const char *e = getenv("SG_TILE_STAGE_CHUNK");
        const int v = e ? atoi(e) : 8;
        chunk = v > 0 ? (uint32_t)v : 8;
    }
    id<MTLCommandBuffer> cb = nil;
    id<MTLBlitCommandEncoder> be = nil;
    uint32_t j = 0, n_late = 0;
    uint16_t late[256 * 2];
    for (uint32_t e = 0; e < C->h->n_expert; e++) {
        const ml_loc *l = &S->loc[sg_expert_index(il, e)];
        B->stg_idx[b][e] = -1;
        if (l->tier == 1 || j >= B->stg_cap) continue;
        if (ml_tile_warming && g_ram.gone[l->host_off / ML_HOST_CHUNK]) continue;
        if (g_ram.gone[l->host_off / ML_HOST_CHUNK]) {
            late[n_late * 2] = (uint16_t)e;
            late[n_late++ * 2 + 1] = (uint16_t)j;
            B->stg_idx[b][e] = (int32_t)j++;
            continue;
        }
        if (be == nil) { cb = [B->stq commandBuffer]; be = [cb blitCommandEncoder]; }
        [be copyFromBuffer:S->host_chunks[l->host_off / ML_HOST_CHUNK]
              sourceOffset:(NSUInteger)(l->host_off % ML_HOST_CHUNK)
                  toBuffer:B->stg[b] destinationOffset:(NSUInteger)j * B->stg_rec size:(NSUInteger)rec];
        B->stg_idx[b][e] = (int32_t)j++;
        if (j % (chunk ? chunk : 1) == 0 || B->stg_ncb[b] == 63) {
            if (B->stg_ncb[b] < 63 || j >= B->stg_cap) {
                [be endEncoding]; [cb commit];
                B->stg_cb[b][B->stg_ncb[b]++] = cb;
                be = nil;
            }
        }
    }
    if (be != nil) { [be endEncoding]; [cb commit]; B->stg_cb[b][B->stg_ncb[b]++] = cb; }
    if (n_late > 0) ml_ram_stage(C, S, B, b, il, late, n_late);
    B->stg_layer[b] = (int32_t)il;
}

static void ml_mmg(id<MTLComputeCommandEncoder> enc, ml_ctx *C, const ml_mat *geom, id<MTLBuffer> grp,
                   NSUInteger goff, uint32_t ng, uint32_t maxcnt, id<MTLBuffer> x, uint32_t x_stride,
                   id<MTLBuffer> y, uint32_t y_stride, bool gather, id<MTLBuffer> tok_idx) {
    const ml_mm_args a = { geom->type, geom->n_in, geom->n_out, 0, x_stride, y_stride, gather, 0, geom->row_bytes };
    // SG_MMQG_TT: token tile of the grouped expert GEMM (16 or 32), or a
    // 128x16 register-block variant: 44 (4x4, 128 threads), 82 (8x2, 128),
    // 84 (8x4, 64)
    static int tt = -1;
    if (tt < 0) tt = getenv("SG_MMQG_TT") ? atoi(getenv("SG_MMQG_TT")) : 16;
    id<MTLComputePipelineState> alt = tt == 44 ? C->mmqg44 : tt == 82 ? C->mmqg82 : tt == 84 ? C->mmqg84 : nil;
    if (alt != nil) {
        const uint32_t nthreads = tt == 84 ? 64 : 128;
        [enc setComputePipelineState:alt];
        [enc setBuffer:grp offset:goff atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:tok_idx offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((geom->n_out + 127) / 128, (maxcnt + 15) / 16, ng)
            threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
        return;
    }
    if (tt == 32 && C->mmqg32 != nil) {
        [enc setComputePipelineState:C->mmqg32];
        [enc setBuffer:grp offset:goff atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:tok_idx offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((geom->n_out + 63) / 64, (maxcnt + 31) / 32, ng)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const bool hp = C->mmqgp16 != nil;
    [enc setComputePipelineState:ml_spec_ps(hp ? C->mmqgp16 : C->mmqg, geom->type)];
    [enc setBuffer:grp offset:goff atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:tok_idx offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((geom->n_out + 127) / 128, (maxcnt + 15) / 16, ng)
        threadsPerThreadgroup:MTLSizeMake(hp ? 64 : 256, 1, 1)];
}

// SG_SEED: decode starts with the experts the prompt used most. Which ones are
// resident at load says nothing about the text, so the first decoded tokens
// miss 3-5 times as often as later ones. In the prompt's last tile every cold
// expert the text uses passes through stg anyway (a full tile stages them all,
// a short one copies those it routes to): once the layer's FFN is
// done, the hot ones are copied from there over the least used residents of
// the same layer, whose records go to the hosts' holes first (the store is
// exclusive). All of it runs on the staging queue behind the compute.
static void ml_t_seed_layer(ml_ctx *C, ml_store *S, ml_tile *B, uint32_t il) {
    const int sb = il & 1;
    if (!B->seed || B->stg_layer[sb] != (int32_t)il) return;
    const uint32_t c = S->cls_of_layer[il], ne = C->h->n_expert;
    const uint64_t rec = S->cls[c].slot_bytes;
    const float *f = S->pfreq + (size_t)il * 256;
    ml_loc *loc = S->loc + sg_expert_index(il, 0);
    id<MTLCommandBuffer> cb = nil;
    id<MTLBlitCommandEncoder> out = nil;
    uint32_t in_e[256], n = 0;
    bool used[256] = { false };
    for (;;) {
        int32_t hot = -1, cold = -1;   // hottest staged host record, least used resident
        for (uint32_t e = 0; e < ne; e++) {
            if (used[e]) continue;
            if (loc[e].tier != 1) {
                if (B->stg_idx[sb][e] >= 0 && (hot < 0 || f[e] > f[hot])) hot = (int32_t)e;
            } else if (!S->slots[c][loc[e].slot].pinned && (cold < 0 || f[e] < f[cold])) cold = (int32_t)e;
        }
        if (hot < 0 || cold < 0 || f[hot] <= f[cold]) break;
        used[hot] = used[cold] = true;
        if (cb == nil) {
            cb = [B->stq commandBuffer];
            [cb encodeWaitForEvent:B->seed_ev value:B->seed_v + il + 1];
            out = [cb blitCommandEncoder];
        }
        const uint64_t hole = loc[hot].host_off;
        const uint32_t slot = loc[cold].slot;
        if (!g_ram.gone[hole / ML_HOST_CHUNK])   // else the model file is its home
        [out copyFromBuffer:S->arena sourceOffset:(NSUInteger)(S->cls[c].base + (uint64_t)slot * rec)
                   toBuffer:S->host_chunks[hole / ML_HOST_CHUNK] destinationOffset:(NSUInteger)(hole % ML_HOST_CHUNK)
                       size:(NSUInteger)rec];
        loc[cold].tier = 0;
        loc[cold].host_off = hole;
        loc[hot].tier = 1;
        loc[hot].cls = (uint8_t)c;
        loc[hot].slot = slot;
        S->slots[c][slot].own = (ml_owner){ (uint16_t)il, (uint16_t)hot };
        in_e[n++] = (uint32_t)hot;
        S->bytes_d2h += rec;
    }
    if (cb == nil) return;
    [out updateFence:S->fence];
    [out endEncoding];
    id<MTLBlitCommandEncoder> in = [cb blitCommandEncoder];
    [in waitForFence:S->fence];
    for (uint32_t i = 0; i < n; i++) {
        [in copyFromBuffer:B->stg[sb] sourceOffset:(NSUInteger)B->stg_idx[sb][in_e[i]] * B->stg_rec
                  toBuffer:S->arena
         destinationOffset:(NSUInteger)(S->cls[c].base + (uint64_t)loc[in_e[i]].slot * rec) size:(NSUInteger)rec];
    }
    [in updateFence:S->fence];
    [in endEncoding];
    B->seed_wait[sb] = B->seed_v + il + 1;
    [cb encodeSignalEvent:B->seed_ev2 value:B->seed_wait[sb]];
    [cb commit];
    B->seed_cb = cb;
    B->seed_n += n;
}

// Waits for the swaps and orders the residents for the decode's LRU: the less
// the prompt used an expert, the sooner it is evicted.
static bool ml_t_seed_finish(ml_ctx *C, ml_store *S, ml_tile *B) {
    if (!B->seed) return true;
    B->seed = false;
    B->seed_wait[0] = B->seed_wait[1] = 0;   // the queue below is waited for
    B->seed_v += C->h->n_layer + 1;
    if (B->seed_cb != nil) {
        [B->seed_cb waitUntilCompleted];   // the staging queue runs them in order
        const bool ok = B->seed_cb.status != MTLCommandBufferStatusError;
        B->seed_cb = nil;
        if (!ok) { S->poisoned = true; return false; }
    }
    typedef struct { float f; uint32_t c, i; } ent;
    uint32_t total = 0;
    for (uint32_t c = 0; c < S->n_cls; c++) total += S->cls[c].n_slots;
    ent *v = malloc((total ? total : 1) * sizeof(ent));
    if (v == NULL) return false;
    uint32_t n = 0;
    for (uint32_t c = 0; c < S->n_cls; c++)
        for (uint32_t i = 0; i < S->cls[c].n_slots; i++)
            if (S->slots[c][i].valid) {
                const ml_owner o = S->slots[c][i].own;
                v[n++] = (ent){ S->pfreq[(size_t)o.layer * 256 + o.expert], c, i };
            }
    qsort_b(v, n, sizeof(ent), ^int(const void *a, const void *b) {
        const ent *x = a, *y = b;
        if (x->f != y->f) return x->f < y->f ? -1 : 1;
        if (x->c != y->c) return x->c < y->c ? -1 : 1;
        return x->i < y->i ? -1 : x->i > y->i;
    });
    for (uint32_t i = 0; i < n; i++) S->slots[v[i].c][v[i].i].use_gen = ++S->gen;
    free(v);
    printf("tile: %u experts swapped into VRAM for decode\n", B->seed_n);
    B->seed_n = 0;
    return true;
}

// Completes the pending FFN command buffer (if any).
static bool ml_t_ffn_wait(ml_ctx *C, ml_tile *B) {
    id<MTLCommandBuffer> cb = B->ffn_cb;
    if (cb == nil) return true;
    B->ffn_cb = nil;
    [cb waitUntilCompleted];
    ml_tp_flush();
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "tile: ffn layer %u failed: %s\n", B->ffn_il, cb.error.localizedDescription.UTF8String);
        return false;
    }
    C->prof_gpu_ffn += cb.GPUEndTime - cb.GPUStartTime;
    return true;
}

static void ml_mmg_big(id<MTLComputeCommandEncoder> enc, ml_ctx *C, const ml_mat *geom, id<MTLBuffer> grp,
                       NSUInteger goff, uint32_t ng, uint32_t maxcnt, id<MTLBuffer> x, uint32_t x_stride,
                       id<MTLBuffer> y, uint32_t y_stride, bool gather, id<MTLBuffer> tok_idx) {
    const ml_mm_args a = { geom->type, geom->n_in, geom->n_out, 0, x_stride, y_stride, gather, 0, geom->row_bytes };
    [enc setComputePipelineState:ml_spec_ps(C->mmqgp32 != nil ? C->mmqgp32 : C->mmqgb, geom->type)];
    [enc setBuffer:grp offset:goff atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:tok_idx offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((geom->n_out + 127) / 128, (maxcnt + 31) / 32, ng)
        threadsPerThreadgroup:MTLSizeMake(C->mmqgp32 != nil ? 128 : 256, 1, 1)];
}

// The same through int8: a batch of experts is unpacked, then multiplied.
// rows: rows of x (all of them are converted, unless fresh_x is false: the last
// call had the same x). false: it does not fit, nothing was encoded.
static bool ml_mmg_dot(id<MTLComputeCommandEncoder> enc, const ml_mat *geom, id<MTLBuffer> grp, NSUInteger goff, uint32_t ng,
                       id<MTLBuffer> x, uint32_t x_stride, uint32_t rows, bool fresh_x,
                       id<MTLBuffer> y, uint32_t y_stride, bool gather, id<MTLBuffer> tok_idx) {
    if (g_dotg == nil || g_dot_x == nil || g_mm_unp == nil || geom->n_in % 32 != 0 || x_stride % 4 != 0) return false;
    const ml_mm_args a = { geom->type, geom->n_in, geom->n_out, 0, x_stride, y_stride, gather, 0, geom->row_bytes };
    const ml_dot_args d = { geom->n_in, geom->n_out, rows, geom->n_in + 32, geom->n_in / 32 + 12, y_stride, (gather ? 1u : 0u) | 2u, 0 };
    const NSUInteger per = d.row + (NSUInteger)d.srow * 4;
    const uint32_t batch = (uint32_t)(g_mm_unp.length / (per * sg_dot_rows(d.n_out)));
    if (per * sg_dot_rows(rows) > g_dot_x.length || batch == 0) return false;
    if (fresh_x) ml_dot_x(enc, &d, x, 0, x_stride);
    const NSUInteger ws = (NSUInteger)d.row * sg_dot_rows(d.n_out) * batch;
    const ml_mm_group *g = (const ml_mm_group *)((const char *)[grp contents] + goff);
    for (uint32_t i = 0; i < ng; i += batch) {
        const uint32_t n = ng - i < batch ? ng - i : batch;
        uint32_t most = 0;
        for (uint32_t j = i; j < i + n; j++) if (g[j].cnt > most) most = g[j].cnt;
        [enc setComputePipelineState:ml_spec_ps(g_dotwg, geom->type)];
        [enc setBuffer:grp offset:goff + i * sizeof(ml_mm_group) atIndex:0];
        [enc setBuffer:g_mm_unp offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc setBuffer:g_mm_unp offset:ws atIndex:4];
        [enc dispatchThreads:MTLSizeMake(d.n_in / 32, d.n_out, n) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [enc setComputePipelineState:g_dotg];
        [enc setBuffer:g_mm_unp offset:0 atIndex:0];
        [enc setBuffer:g_dot_x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc setBuffer:g_mm_unp offset:ws atIndex:4];
        [enc setBuffer:g_dot_x offset:(NSUInteger)d.row * sg_dot_rows(rows) atIndex:5];
        [enc setBuffer:grp offset:goff + i * sizeof(ml_mm_group) atIndex:6];
        [enc setBuffer:tok_idx offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((d.n_out + 127) / 128, (most + 31) / 32, n) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    return true;
}

// Grouped MoE + shared expert + combine for the tile; B->mixed, B->di_f
// (inject at +lr) and B->topk hold the FFN prelude. Updates B->res.
static bool ml_t_ffn(ml_ctx *C, ml_layer *L, ml_store *S, ml_tile *B, uint32_t T, bool staged) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    const uint32_t ne = h->n_expert, ffs = h->n_ff_shexp, ff = h->n_ff_exp, lrh = h->n_hc_lr + hc;
    const uint32_t m = T * k;
    const uint32_t c = S->cls_of_layer[L->il];
    const uint64_t rec = S->cls[c].slot_bytes;
    const uint32_t *tk = (const uint32_t *)[B->topk_i contents];
    if (!ml_topk_ok(tk, m, ne, L->il)) return false;
    if (!ml_tile_warming) {
        ml_topk_dump(L->il, tk, (const float *)[B->topk_p contents], T, k);
        for (uint32_t i = 0; i < m; i++) ml_freq_bump(S, L->il, tk[i]);
    }
    uint32_t counts[256] = {0}, off[257], cur[256];
    for (uint32_t i = 0; i < m; i++) counts[tk[i]]++;
    // The end of a prompt (the question) says more about what decode will use
    // than its bulk: a use counts 0.01 plus a share that halves every
    // SG_SEED_HALF tokens before the end (default 100; 0: every use counts 1).
    static float half = -1.0f;
    if (half < 0.0f) half = getenv("SG_SEED_HALF") != NULL ? (float)fabs(atof(getenv("SG_SEED_HALF"))) : 100.0f;
    float *pf = S->pfreq + (size_t)L->il * 256;
    for (uint32_t e = 0; e < ne && !ml_tile_warming; e++) pf[e] *= half > 0.0f ? exp2f(-(float)T / half) : 0.5f;
    for (uint32_t t = 0; t < T && !ml_tile_warming; t++) {
        const float w = half > 0.0f ? 0.01f + exp2f(-(float)(T - 1 - t) / half) : 1.0f;
        for (uint32_t r = 0; r < k; r++) pf[tk[t * k + r]] += w;
    }
    for (uint32_t e = 0; e < ne && !ml_tile_warming; e++) {
        S->usage[sg_expert_index(L->il, e)] += counts[e];
    }
    off[0] = 0;
    for (uint32_t e = 0; e < ne; e++) { off[e + 1] = off[e] + counts[e]; cur[e] = off[e]; }
    uint32_t *tok_idx = (uint32_t *)[B->tok_idx contents], *inv = (uint32_t *)[B->inv contents];
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t r = 0; r < k; r++) {
            const uint32_t e = tk[t * k + r], j = cur[e]++;
            tok_idx[j] = t;
            inv[t * k + r] = j;
        }
    }
    ml_mm_group *g = (ml_mm_group *)[B->grp contents];
    uint32_t ng = 0, maxcnt = 0, n_hit = 0;
    uint64_t chunks = 0;
    // SG_MMQG_SPLIT (default 1): experts with > 16 tokens go to mm_qgb
    // (128x32 tiles) so their rows are dequantized once; the rest use mm_qg
    static int split = -1;
    if (split < 0) split = (getenv("SG_MMQG_SPLIT") == NULL || atoi(getenv("SG_MMQG_SPLIT")) != 0) && C->mmqgb != nil;
    uint32_t ng_s = 0, maxcnt_s = 0, maxcnt_b = 0, n_big = 0;
    for (uint32_t e = 0; e < ne && split; e++) if (counts[e] > 16) n_big++;
    const int sb = L->il & 1;
    const bool staged_l = B->stq != nil && B->stg_layer[sb] == (int32_t)L->il;
    if (staged_l) {
        const double tw = now_s();
        if (!ml_t_stage_wait(B, sb)) return false;
        C->prof_tile_stage_wait += now_s() - tw;
    }
    // Not staged ahead: copy the host records this tile uses into VRAM first.
    // Reading a grid-coded record in place is 40x slower than its copy.
    static int demand = -1;
    if (demand < 0) demand = getenv("SG_TILE_DEMAND") == NULL || atoi(getenv("SG_TILE_DEMAND")) != 0;
    const bool dem = demand && !staged_l && B->stq != nil && B->stg[sb] != nil;
    for (uint32_t e = 0; e < ne && g_ram.n_gone > 0; e++) {
        const ml_loc *l = &S->loc[sg_expert_index(L->il, e)];
        if (counts[e] == 0 || l->tier == 1 || (staged_l && B->stg_idx[sb][e] >= 0) || !g_ram.gone[l->host_off / ML_HOST_CHUNK]) continue;
        if (ml_tile_warming || (dem && g_ram.bounce != nil && B->stg_all)) continue;
        fprintf(stderr, "tile: layer %u expert %u is in a chunk that was given back\n", L->il, e);
        return false;
    }
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    if (dem) {
        B->stg_layer[sb] = -1;
        if (B->seed) {
            for (uint32_t e = 0; e < ne; e++) B->stg_idx[sb][e] = -1;
            if (B->seed_wait[sb] > 0) [cb encodeWaitForEvent:B->seed_ev2 value:B->seed_wait[sb]];
        }
    }
    id<MTLBlitCommandEncoder> be = nil;
    uint32_t n_dem = 0, n_file = 0;
    uint16_t from_file[256 * 2];   // expert, staging slot
    for (uint32_t e = 0; e < ne; e++) {
        if (counts[e] == 0) continue;
        const ml_loc *l = &S->loc[sg_expert_index(L->il, e)];
        uint64_t base;
        if (l->tier == 1) {
            base = S->arena.gpuAddress + S->cls[c].base + (uint64_t)l->slot * rec;
            n_hit++;
        } else if (staged_l && B->stg_idx[sb][e] >= 0) {
            base = B->stg[sb].gpuAddress + (uint64_t)B->stg_idx[sb][e] * B->stg_rec;
        } else if (ml_tile_warming && g_ram.gone[l->host_off / ML_HOST_CHUNK]) {
            base = S->arena.gpuAddress + S->cls[c].base;   // any expert will do
        } else if (dem && n_dem < B->stg_cap) {
            if (g_ram.gone[l->host_off / ML_HOST_CHUNK]) {
                from_file[n_file * 2] = (uint16_t)e;
                from_file[n_file++ * 2 + 1] = (uint16_t)n_dem;
            } else {
            if (be == nil) be = [cb blitCommandEncoder];
            [be copyFromBuffer:S->host_chunks[l->host_off / ML_HOST_CHUNK]
                  sourceOffset:(NSUInteger)(l->host_off % ML_HOST_CHUNK)
                      toBuffer:B->stg[sb] destinationOffset:(NSUInteger)n_dem * B->stg_rec size:(NSUInteger)rec];
            }
            if (B->seed) B->stg_idx[sb][e] = (int32_t)n_dem;
            base = B->stg[sb].gpuAddress + (uint64_t)n_dem++ * B->stg_rec;
        } else if (getenv("SG_TILE_FAKE_HOT") != NULL) {
            // timing experiment only (wrong output): a resident record stands in for every host record
            base = S->arena.gpuAddress + S->cls[c].base + (uint64_t)(e % 64) * rec;
        } else {
            base = S->host_chunks[l->host_off / ML_HOST_CHUNK].gpuAddress + l->host_off % ML_HOST_CHUNK;
            chunks |= 1ull << (l->host_off / ML_HOST_CHUNK);
        }
        // slot: small groups fill [0, ...) from the front, big ones [256 - n_big, 256)
        const bool big = split && counts[e] > 16;
        const uint32_t slot = big ? 256 - n_big + (ng - ng_s) : ng_s;
        for (int p = 0; p < 3; p++) {
            g[p * 256 + slot] = (ml_mm_group){ base + L->proj_off[p], off[e], counts[e] };
        }
        if (counts[e] > maxcnt) maxcnt = counts[e];
        if (big) { if (counts[e] > maxcnt_b) maxcnt_b = counts[e]; }
        else { ng_s++; if (counts[e] > maxcnt_s) maxcnt_s = counts[e]; }
        ng++;
    }
    // the int8 path dispatches a batch for its longest token list: like with like
    for (int p = 0; p < 3 && split; p++)
        qsort_b(g + p * 256 + 256 - n_big, n_big, sizeof(*g), ^int(const void *a, const void *b) {
            const ml_mm_group *u = a, *v = b;
            return u->cnt != v->cnt ? (u->cnt > v->cnt ? -1 : 1) : (u->t0 > v->t0) - (u->t0 < v->t0);
        });
    if (!ml_tile_warming) {
        S->pre_assign += m;
        S->pre_groups += ng;
        S->pre_hits += n_hit;
        S->pre_h2d += (uint64_t)(ng - n_hit) * rec;
    }

    if (be != nil) [be endEncoding];
    if (n_file > 0 && !ml_t_from_file(C, S, B, sb, L->il, from_file, n_file)) return false;
    if (dem && B->seed) B->stg_layer[sb] = (int32_t)L->il;   // for ml_t_seed_layer
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc useResource:S->arena usage:MTLResourceUsageRead];
    if (staged_l || n_dem > 0) [enc useResource:B->stg[sb] usage:MTLResourceUsageRead];
    for (uint32_t ci = 0; ci < S->n_host_chunks; ci++) {
        if (chunks & (1ull << ci)) [enc useResource:S->host_chunks[ci] usage:MTLResourceUsageRead];
    }
    if (staged) {
        ml_vcopy(enc, C->vcopy, B->st_res, 0, B->res, 0, T * hcd);
        for (uint32_t t = 0; t < T; t++)
            ml_vcopy(enc, C->vcopy, B->st_mixed, (NSUInteger)t * n * 4, B->mixed, (NSUInteger)t * ml_mixed_stride(n) * 4, n);
        ml_vcopy(enc, C->vcopy, B->st_dif, 0, B->di_f, 0, T * lrh);
    }
    const NSUInteger gs = 256 * sizeof(ml_mm_group);
    const double ef = 2.0 * n * ff * m;   // useful flops of one expert projection over all routed rows
    ml_tp(enc, NULL, 0);
    const uint32_t ng_b = ng - ng_s;
    const NSUInteger bo = (NSUInteger)(256 - ng_b) * sizeof(ml_mm_group);
    if (!split) { ng_s = ng; maxcnt_s = maxcnt; }
    for (int p = 0; p < 3; p++) {
        id<MTLBuffer> xin = p == 2 ? B->h1 : B->mixed, yout = p == 0 ? B->h1 : p == 1 ? B->h2 : B->eout;
        const uint32_t xs = p == 2 ? ff : ml_mixed_stride(n), ys = p == 2 ? n : ff;
        if (ng_s > 0) ml_mmg(enc, C, &L->geom[p], B->grp, p * gs, ng_s, maxcnt_s, xin, xs, yout, ys, p != 2, B->tok_idx);
        if (split && ng_b > 0 && !ml_mmg_dot(enc, &L->geom[p], B->grp, p * gs + bo, ng_b, xin, xs, p == 2 ? m : T, p != 1, yout, ys, p != 2, B->tok_idx))
            ml_mmg_big(enc, C, &L->geom[p], B->grp, p * gs + bo, ng_b, maxcnt_b, xin, xs, yout, ys, p != 2, B->tok_idx);
        ml_tp(enc, p == 0 ? "experts gate" : p == 1 ? "experts up" : "experts down", ef);
        if (p == 1) {
            ml_un(enc, C->silumul, B->h1, B->h2, m * ff);
            ml_tp(enc, "s: expert silu_mul", 0);
        }
    }
    // shared expert and its gate
    ml_mm(enc, C->mmq, &L->sg, B->mixed, 0, ml_mixed_stride(n), B->so, 0, ffs, T, nil, 0);
    g_dot_x_reuse = true;
    ml_mm(enc, C->mmq, &L->su, B->mixed, 0, ml_mixed_stride(n), B->su, 0, ffs, T, nil, 0);
    g_dot_x_reuse = false;
    ml_un(enc, C->silumul, B->so, B->su, T * ffs);
    ml_mm(enc, C->mmq, &L->sd, B->so, 0, ffs, B->sd, 0, n, T, nil, 0);
    {
        const ml_mat gw = { L->shexp_inp, 0, 0, n, 1, (uint64_t)n * 4 };
        ml_mm(enc, C->mmq, &gw, B->mixed, 0, ml_mixed_stride(n), B->preg, 0, 1, T, nil, 0);
    }
    ml_tp(enc, "mm shared expert", ml_mmf(&L->sg, T) * 3);
    [enc setComputePipelineState:C->t_ffncomb];
    [enc setBuffer:B->res offset:0 atIndex:0]; [enc setBuffer:B->eout offset:0 atIndex:1];
    [enc setBuffer:B->inv offset:0 atIndex:2]; [enc setBuffer:B->topk_p offset:0 atIndex:3];
    [enc setBuffer:B->sd offset:0 atIndex:4]; [enc setBuffer:B->preg offset:0 atIndex:5];
    [enc setBuffer:B->di_f offset:(NSUInteger)h->n_hc_lr * 4 atIndex:6];
    [enc setBytes:&n length:4 atIndex:7]; [enc setBytes:&hc length:4 atIndex:8];
    [enc setBytes:&k length:4 atIndex:9]; [enc setBytes:&lrh length:4 atIndex:10];
    ml_t_grid(enc, n / 4, T);
    ml_tp(enc, "s: ffn combine", 0);
    [enc endEncoding];
    if (B->seed) [cb encodeSignalEvent:B->seed_ev value:B->seed_v + L->il + 1];
    [cb commit];
    B->ffn_cb = cb;
    B->ffn_il = L->il;
    if (TP.on) return ml_t_ffn_wait(C, B);   // the profiler resolves samples per command buffer
    return true;
}

// PLE row gather started on a background queue at the top of the tile (it
// needs only the token ids), joined when the PLE layer's mixer is encoded.
static dispatch_group_t g_ple_group;
static bool g_ple_ok;
// The next tile's rows, gathered while this tile runs: ple_sh is free once the
// PLE layer's mixer is done. It works on its own copy of the n-gram history
// (a session checkpoint reads prev_tok between tiles); the join hands it over.
static struct {
    dispatch_group_t g;
    const uint32_t *tokens;   // what is being gathered
    uint32_t T;
    int64_t prev[8];
    bool joins;               // g_ple_group is this gather
    const uint32_t *want;     // set by the tile loop: the tile after this one
    uint32_t want_T;
} g_ple_ahead;

static bool ml_t_ple_tiled(ml_ctx *C, ml_layer *L, ml_tile *B, uint32_t il) {
    const sg_hparams *h = C->h;
    return L->is_recr && h->has_ple && il == h->ple_layer && B->ple_sh != nil && L->ple_tab != NULL &&
           h->ple_conv_kernel <= 8 && (h->ple_conv_kernel - 1) * h->ple_ngram <= 32 &&
           getenv("SG_TILE_PLE_TOKEN") == NULL;
}

// Encodes and commits layer il's tiled mixer (+ FFN prelude). Returns nil
// when the layer has to run per token (the caller handles it), or on error
// with *fail set.
static id<MTLCommandBuffer> ml_t_mix_commit(ml_ctx *C, ml_layer *LS, ml_layer_state *ST, ml_act *A,
                                            ml_tile *B, const uint32_t *tokens, uint32_t T, uint32_t pos0,
                                            int64_t *prev_tok, uint32_t il, bool *res_staged, bool *fail) {
    const sg_hparams *h = C->h;
    ml_layer *L = &LS[il];
    const bool ple_layer = h->has_ple && il == h->ple_layer;
    const bool tile_attn = !L->is_recr && ml_t_attn_ok(C, L, pos0, T);
    const bool tile_ple = ml_t_ple_tiled(C, L, B, il);
    *fail = false;
    if (!((L->is_recr && !ple_layer) || tile_attn || tile_ple)) return nil;
    ml_state_use(A, &ST[il], !h->is_recr[il]);
    if (tile_ple) {
        const double tg = now_s();
        if (g_ple_group != nil) {   // started at the top of the tile
            dispatch_group_wait(g_ple_group, DISPATCH_TIME_FOREVER);
            g_ple_group = nil;
            if (!g_ple_ok) { *fail = true; return nil; }
            if (g_ple_ahead.joins) memcpy(prev_tok, g_ple_ahead.prev, sizeof(g_ple_ahead.prev));
            g_ple_ahead.joins = false;
        } else if (!ml_t_ple_gather(C, L, B, tokens, T, prev_tok)) { *fail = true; return nil; }
        C->prof_tile_ple_gather += now_s() - tg;   // the wait only, when started early
    }
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    ml_tp(enc, NULL, 0);
    if (*res_staged) ml_vcopy(enc, C->vcopy, B->st_res, 0, B->res, 0, T * h->n_embd_out);
    *res_staged = false;
    if (tile_attn) ml_t_attn(enc, C, L, A, B, T, pos0);
    else {
        if (tile_ple) ml_t_ple(enc, C, L, B, A, T);
        ml_t_ssm(enc, C, L, A, B, T);
    }
    [enc endEncoding];
    [cb commit];
    return cb;
}

static bool ml_prefill_tile(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A,
                            ml_tile *B, const uint32_t *tokens, uint32_t T, uint32_t pos0, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    const uint32_t lr = h->n_hc_lr, lrh = lr + hc;
    if (T == 0 || T > B->cap) return false;
    sg_cpu_set_phase(SG_CPU_PHASE_PREFILL, pos0 + T, T);
    const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *emb_tab = sg_gguf_tensor_data(C->m->g, te);
    float *sres = (float *)[B->st_res contents];
    for (uint32_t t = 0; t < T; t++) {
        float *r0 = sres + (size_t)t * hcd;
        const float *seen = sg_see_row(pos0 + t, NULL);
        if (seen != NULL) memcpy(r0, seen, n * sizeof(float));
        else if (!sg_dequant_row(te->type, emb_tab + (size_t)tokens[t] * row_bytes, r0, n)) return false;
        for (uint32_t s = 1; s < hc; s++) memcpy(r0 + (size_t)s * n, r0, n * sizeof(float));
    }
    bool res_staged = true;   // st_res holds the newest residual (else B->res does)
    g_ple_group = nil;
    if (h->has_ple && h->ple_layer < h->n_layer && ml_t_ple_tiled(C, &LS[h->ple_layer], B, h->ple_layer) &&
        getenv("SG_PLE_SYNC") == NULL) {
        // prev_tok is read and updated only by the gather until the PLE layer
        ml_layer *LP = &LS[h->ple_layer];
        if (g_ple_ahead.g != nil && g_ple_ahead.tokens == tokens && g_ple_ahead.T == T) {
            g_ple_group = g_ple_ahead.g;
            g_ple_ahead.joins = true;
        } else {
            if (g_ple_ahead.g != nil) dispatch_group_wait(g_ple_ahead.g, DISPATCH_TIME_FOREVER);
            dispatch_group_t g = dispatch_group_create();
            g_ple_ok = false;
            dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                g_ple_ok = ml_t_ple_gather(C, LP, B, tokens, T, prev_tok);
            });
            g_ple_group = g;
        }
        g_ple_ahead.g = nil;
    }
    ml_t_stage_init(C, S, B);
    ml_t_stage(C, S, B, 0, T);
    // The next layer's mixer is committed right behind this layer's FFN (it
    // needs nothing from the host), so the host builds the next routing CSR
    // while the GPU is still busy, and the expert copies are committed after
    // both compute command buffers.
    id<MTLCommandBuffer> mcb = nil;
    int32_t mcb_il = -1;
    bool fail = false;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        ml_layer *L = &LS[il];
        const double tm = now_s();
        bool staged = false;
        if (mcb_il != (int32_t)il) {
            mcb = ml_t_mix_commit(C, LS, ST, A, B, tokens, T, pos0, prev_tok, il, &res_staged, &fail);
            if (fail) return false;
        }
        const bool tiled = mcb != nil;
        if (tiled) {
            [mcb waitUntilCompleted];   // queued behind the previous layer's FFN, so that is done too
            if (!ml_t_ffn_wait(C, B)) return false;
            ml_tp_flush();
            if (mcb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "tile: layer %u failed: %s\n", il, mcb.error.localizedDescription.UTF8String);
                return false;
            }
            if (h->has_ple && il == h->ple_layer && g_ple_ahead.want_T > 0 && ml_t_ple_tiled(C, L, B, il) &&
                getenv("SG_PLE_SYNC") == NULL) {
                dispatch_group_t g = dispatch_group_create();
                const uint32_t *nt = g_ple_ahead.want;
                const uint32_t nT = g_ple_ahead.want_T;
                memcpy(g_ple_ahead.prev, prev_tok, sizeof(g_ple_ahead.prev));
                g_ple_ok = false;
                dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    g_ple_ok = ml_t_ple_gather(C, L, B, nt, nT, g_ple_ahead.prev);
                });
                g_ple_ahead.g = g; g_ple_ahead.tokens = nt; g_ple_ahead.T = nT;
            }
            C->prof_gpu_mix += mcb.GPUEndTime - mcb.GPUStartTime;
            if (!L->is_recr && h->compress_ratio[il] > 0) {
                ml_state_use(A, &ST[il], true);
                const float *raw = (const float *)[B->idxraw contents];
                for (uint32_t t = 0; t < T; t++)
                    ml_attn_pool_host(C, L, A, pos0 + t, raw + (size_t)t * h->indexer_head_size);
                if (getenv("SG_SEL_VERIFY") != NULL && !ml_attn_selects_all(h, il, pos0 + T - 1))
                    ml_sel_verify(h, il, A, pos0, T, (const float *)[B->idxq contents], (const uint32_t *)[B->iblk contents]);
            }
        } else {
            if (g_kv_dev && !L->is_recr) {
                fprintf(stderr, "tile: attention layer %u cannot run per token without host KV\n", il);
                return false;
            }
            ml_state_use(A, &ST[il], !h->is_recr[il]);
            if (!ml_t_ffn_wait(C, B)) return false;
            if (!res_staged) {
                id<MTLCommandBuffer> cb = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ml_vcopy(enc, C->vcopy, B->res, 0, B->st_res, 0, T * hcd);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            float *smix = (float *)[B->st_mixed contents], *sdif = (float *)[B->st_dif contents];
            for (uint32_t t = 0; t < T; t++) {
                memcpy([A->res contents], sres + (size_t)t * hcd, (size_t)hcd * sizeof(float));
                if (!ml_mix(C, L, A, tokens[t], pos0 + t, prev_tok, NULL, true)) return false;
                memcpy(sres + (size_t)t * hcd, [A->res contents], (size_t)hcd * sizeof(float));
                memcpy(smix + (size_t)t * n, [A->mixed contents], n * sizeof(float));
                memcpy(sdif + (size_t)t * lrh + lr, (const uint8_t *)[A->inj_buf contents] + A->inj_off, hc * sizeof(float));
                memcpy((uint32_t *)[B->topk_i contents] + (size_t)t * k,
                       (const uint8_t *)[A->topk_i contents] + A->topk_off, k * sizeof(uint32_t));
                memcpy((float *)[B->topk_p contents] + (size_t)t * k,
                       (const uint8_t *)[A->topk_p contents] + A->topk_off, k * sizeof(float));
            }
            staged = true;
            res_staged = false;   // the FFN copies st_res into B->res and updates it there
        }
        C->prof_mix += now_s() - tm;
        if (staged) C->prof_tile_attn += now_s() - tm;
        else if (!L->is_recr || (h->has_ple && il == h->ple_layer)) C->prof_tile_attn_t += now_s() - tm;
        else C->prof_tile_ssm += now_s() - tm;
        const double tf = now_s();
        if (!ml_t_ffn(C, L, S, B, T, staged)) return false;
        mcb = nil;
        mcb_il = -1;
        if (il + 1 < h->n_layer) {
            mcb = ml_t_mix_commit(C, LS, ST, A, B, tokens, T, pos0, prev_tok, il + 1, &res_staged, &fail);
            if (fail) return false;
            mcb_il = (int32_t)(il + 1);
        }
        // Next layer's host records, committed behind both compute command
        // buffers (compute committed after a large copy waits for it on this
        // driver). The buffer it fills was last read by the previous FFN,
        // which finished before this layer's mixer wait returned.
        ml_t_stage(C, S, B, il + 1, T);
        ml_t_seed_layer(C, S, B, il);
        C->prof_ffn += now_s() - tf;
    }
    if (!ml_t_ffn_wait(C, B) || !ml_t_seed_finish(C, S, B)) return false;
    // last token's residual into A->res for the head
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    ml_vcopy(enc, C->vcopy, B->res, (NSUInteger)(T - 1) * hcd * 4, A->res, 0, hcd);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status != MTLCommandBufferStatusError;
}

static void ml_zero_buf(ml_ctx *C, id<MTLBuffer> b) {
    if (b == nil) return;
    if (b.storageMode == MTLStorageModeShared) { memset([b contents], 0, b.length); return; }
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b range:NSMakeRange(0, b.length) value:0];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

// One dummy tile at setup so first-use costs (pipeline finalization, host
// chunk residency for the staging copies) are paid before the first prompt,
// then every piece of sequence state the tile wrote is zeroed again.
static bool ml_tile_warm(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_tile *B) {
    const sg_hparams *h = C->h;
    const uint32_t T = B->cap < 64 ? B->cap : 64;
    uint32_t wt[64];
    int64_t wp[8];
    for (uint32_t i = 0; i < T; i++) wt[i] = 1000 + 37 * i;
    for (int i = 0; i < 8; i++) wp[i] = -1;
    ml_tile_warming = true;
    const bool ok = ml_prefill_tile(C, S, LS, ST, A, B, wt, T, 0, wp);
    ml_tile_warming = false;
    B->stg_layer[0] = B->stg_layer[1] = -1;   // its copies left experts out
    // SG_MM_CHECK=1: the few-token kernel and the 64-token tiles against the
    // weights dequantized on the host, over the matrices of three layers
    if (getenv("SG_MM_CHECK") != NULL) {
        const char *nm[] = { "attn_qkv_gate", "ssm_out", "ssm_beta_alpha", "attn_q", "attn_k", "attn_output", "indexer.q_proj",
                             "hc_attn_down_inject", "hc_attn_up", "ffn_gate_inp", "ffn_down_shexp", "ffn_gate_shexp" };
        const uint32_t few = g_mm_few_max;
        for (uint32_t il = 3; il < 5; il++)
            for (uint32_t m = 0; m < sizeof(nm) / sizeof(nm[0]); m++) {
                char name[96];
                snprintf(name, sizeof(name), "blk.%u.%s.weight", il, nm[m]);
                const sg_gguf_tensor_info *t = sg_model_find(C->m, name);
                ml_mat w;
                if (t == NULL || t->n_dims < 2 || !ml_load(C->dev, C->queue, C->m, name, 0, (uint32_t)t->dims[1], &w)) continue;
                for (uint32_t bt = 1; bt <= 6; bt += 5) {
                    const uint32_t xs = w.n_in + 32, ys = w.n_out + 32;
                    id<MTLBuffer> x = [C->dev newBufferWithLength:(NSUInteger)bt * xs * 4 options:0];
                    id<MTLBuffer> y[2];
                    float *xf = (float *)[x contents];
                    for (uint32_t i = 0; i < bt * xs; i++) xf[i] = (float)(arc4random() % 20001) / 10000.0f - 1.0f;
                    for (int v = 0; v < 2; v++) {
                        y[v] = [C->dev newBufferWithLength:(NSUInteger)bt * ys * 4 options:0];
                        g_mm_few_max = v == 0 ? 8 : 0;
                        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        ml_mm(enc, C->mmq, &w, x, 0, xs, y[v], 0, ys, bt, nil, 0);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    const uint8_t *src = sg_gguf_tensor_data(C->m->g, t);
                    const uint64_t rb = sg_gguf_tensor_nbytes(t) / t->dims[1];
                    float *row = malloc((size_t)w.n_in * 4);
                    double e[2] = { 0, 0 }, nn = 0, mx[2] = { 0, 0 };
                    for (uint32_t r = 0; r < w.n_out; r++) {
                        if (!sg_dequant_row(t->type, src + r * rb, row, w.n_in)) break;
                        for (uint32_t q = 0; q < bt; q++) {
                            double d = 0;
                            for (uint32_t i = 0; i < w.n_in; i++) d += (double)row[i] * xf[(size_t)q * xs + i];
                            nn += d * d;
                            for (int v = 0; v < 2; v++) {
                                const double z = ((float *)[y[v] contents])[(size_t)q * ys + r] - d;
                                e[v] += z * z; mx[v] = fmax(mx[v], fabs(z));
                            }
                        }
                    }
                    free(row);
                    printf("mm check: %-34s type %3u %5ux%-5u T %u  relative error few %.1e  tiles %.1e  (max %.1e, %.1e)\n", name, w.type & 0xff,
                           w.n_in, w.n_out, bt, sqrt(e[0] / nn), sqrt(e[1] / nn), mx[0], mx[1]);
                }
            }
        g_mm_few_max = few;
    }
    // SG_MIX_BENCH=1: every layer's work outside the experts for T tokens in
    // one command buffer (the bound for checking drafts), without PLE
    if (getenv("SG_MIX_BENCH") != NULL) ml_tp_init(C);
    if (getenv("SG_MIX_BENCH") != NULL)
        for (uint32_t bt = 1; bt <= 8 && bt <= B->cap; bt++) {
            double best[3] = { 1e9, 1e9, 1e9 };
            for (int r = 0; r < 18; r++) {
                const int part = r % 3;   // all layers, SSM layers, attention layers
                id<MTLCommandBuffer> cb = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ml_tp(enc, NULL, 0);
                for (uint32_t il = 0; il < h->n_layer; il++) {
                    if ((part == 1 && !LS[il].is_recr) || (part == 2 && LS[il].is_recr)) continue;
                    ml_state_use(A, &ST[il], !h->is_recr[il]);
                    if (LS[il].is_recr) ml_t_ssm(enc, C, &LS[il], A, B, bt);
                    else ml_t_attn(enc, C, &LS[il], A, B, bt, 300);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) { printf("mix bench: %s\n", cb.error.localizedDescription.UTF8String); break; }
                best[part] = fmin(best[part], cb.GPUEndTime - cb.GPUStartTime);
                if (r == 0) { ml_tp_flush(); memset(TP.t, 0, sizeof(TP.t)); }
                else if (part == 0) ml_tp_flush();
                else TP.n = 0;
            }
            if (TP.on && bt == 4) { printf("mix bench, 4 tokens, 5 passes:\n"); ml_tp_report(5e-3 * best[0] * 1e3); }
            memset(TP.t, 0, sizeof(TP.t));
            printf("mix bench: %u tokens, all layers %.2f ms (SSM %.2f, attention %.2f)\n", bt, 1e3 * best[0], 1e3 * best[1], 1e3 * best[2]);
        }
    for (uint32_t il = 0; il < h->n_layer; il++) {
        ml_layer_state *st = &ST[il];
        ml_zero_buf(C, st->kv); ml_zero_buf(C, st->vv); ml_zero_buf(C, st->idx_pool);
        ml_zero_buf(C, st->conv_state); ml_zero_buf(C, st->ssm_state); ml_zero_buf(C, st->ple_hist);
        if (!h->is_recr[il]) {
            const size_t idx_dim = h->indexer_head_size;
            if (st->sel != NULL) memset(st->sel, 0, g_ctx);
            if (st->idx_raw_h != NULL) memset(st->idx_raw_h, 0, (size_t)ML_RAW_ROWS * idx_dim * sizeof(float));
            if (st->idx_pool_h != NULL) memset(st->idx_pool_h, 0, ((size_t)ml_max_pools(h) + 8) * idx_dim * sizeof(float));
            if (st->pool_score_h != NULL) memset(st->pool_score_h, 0, (g_ctx + 8) * sizeof(float));
        }
    }
    C->prof_mix = C->prof_ffn = C->prof_gpu_mix = C->prof_gpu_ffn = 0.0;
    C->prof_tile_ssm = C->prof_tile_attn = C->prof_tile_attn_t = C->prof_tile_ple_gather = C->prof_tile_stage_wait = 0.0;
    return ok;
}

// Submits one keepalive kernel at a time so the GPU stays continuously busy
// (and therefore clocked up) while the main queue runs short command buffers.
static void *ml_keepalive_main(void *arg) {
    ml_ctx *C = (ml_ctx *)arg;
    uint32_t iters = 20000;
    if (getenv("SG_KEEPALIVE_ITERS") != NULL) iters = (uint32_t)strtoul(getenv("SG_KEEPALIVE_ITERS"), NULL, 10);
    while (C->ka_run) {
        id<MTLCommandBuffer> cb = [C->ka_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:C->ka];
        [enc setBuffer:C->ka_sink offset:0 atIndex:0];
        [enc setBytes:&iters length:sizeof(iters) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return NULL;
}

// ---- SG_ONECB: one command buffer per decode token ------------------------
// Each waited command buffer costs ~155 us of dead GPU time on this driver
// (syncbench: 81 waited cbs/token 16.6 ms vs one cb 3.8 ms for the same
// dispatches), and the old decode waited ~90 times a token: twice per
// attention layer for host QSA selection and once per layer so the host could
// read the router's top-k and plan expert copies. Here the top-k never leaves
// the GPU: matvec_group_x reads each expert's record address from xtab, which
// points at its arena slot or straight at its host record. Misses are read
// across PCIe by the matvec itself (a kernel reads host memory at 6.5-6.9
// GB/s, as fast as a blit), so no copy has to finish first.


// GPU virtual address of expert e of layer il in its current home.
static uint64_t ml_xaddr(const ml_store *S, uint32_t il, uint32_t e) {
    const ml_loc *l = &S->loc[sg_expert_index(il, e)];
    if (l->tier == 1) {
        const uint32_t c = S->cls_of_layer[il];
        return S->arena.gpuAddress + S->cls[c].base + (uint64_t)l->slot * S->cls[c].slot_bytes;
    }
    return S->host_chunks[l->host_off / ML_HOST_CHUNK].gpuAddress + l->host_off % ML_HOST_CHUNK;
}

static void ml_xtab_sync(ml_ctx *C, const ml_store *S) {
    // ml_xaddr for every expert, with the buffer addresses asked for once: the
    // driver takes ~0.1 us for each, 1.3 ms a token over 10496 experts
    uint64_t *tab = (uint64_t *)[C->xtab contents];
    const uint64_t arena = S->arena.gpuAddress;
    uint64_t chunk[ML_MAX_CHUNKS] = { 0 };
    for (uint32_t c = 0; c < S->n_host_chunks; c++) chunk[c] = S->host_chunks[c].gpuAddress;
    for (uint32_t il = 0; il < C->h->n_layer_all; il++) {
        const uint32_t c = S->cls_of_layer[il];
        const uint64_t base = arena + S->cls[c].base, rec = S->cls[c].slot_bytes;
        for (uint32_t e = 0; e < C->h->n_expert; e++) {
            const ml_loc *l = &S->loc[sg_expert_index(il, e)];
            // a missing record: some resident's address, and the token runs again (ml_ram_redo)
            const uint64_t at = l->tier == 1 ? 0 : chunk[l->host_off / ML_HOST_CHUNK];
            tab[sg_expert_index(il, e)] = l->tier == 1 ? base + (uint64_t)l->slot * rec : at == 0 ? base : at + l->host_off % ML_HOST_CHUNK;
        }
    }
    C->xtab_valid = true;
    C->prev_ov_n = 0;
}

static inline uint64_t ml_xaddr_cached(const ml_store *S, uint64_t arena, const uint64_t *chunk, uint32_t il, uint32_t e) {
    const uint32_t c = S->cls_of_layer[il];
    const uint64_t base = arena + S->cls[c].base;
    const ml_loc *l = &S->loc[sg_expert_index(il, e)];
    if (l->tier == 1) return base + (uint64_t)l->slot * S->cls[c].slot_bytes;
    const uint64_t at = chunk[l->host_off / ML_HOST_CHUNK];
    return at == 0 ? base : at + l->host_off % ML_HOST_CHUNK;
}

// The temp half this token captures into.
static uint64_t ml_tbase(const ml_ctx *C) {
    return C->promo_temp.gpuAddress + (C->promo_async && (C->tok & 1) ? C->promo_temp_bytes : 0);
}

// Which layers share a submission. Two or three sizes: one submission each. With
// more, sizes change at most layers, so it goes on until its host-RAM chunks are too many.
// Chunks lent to Private VRAM (host_wired == NULL) stay in sub_mask for useResource,
// but do not consume host GART slots.
static uint64_t ml_host_chunk_mask(const ml_store *S) {
    uint64_t m = 0;
    for (uint32_t c = 0; c < S->n_host_chunks; c++)
        if (S->host_wired[c] != NULL && !g_ram.gone[c]) m |= 1ull << c;
    return m;
}
static void ml_sub_plan(ml_ctx *C, const ml_store *S) {
    uint32_t from = 0;
    const uint64_t host_bits = ml_host_chunk_mask(S);
    for (uint32_t il = 0; il < C->h->n_layer; il++) {
        const uint64_t own = C->cls_chunks[S->cls_of_layer[il]], all = il ? C->sub_mask[from] | own : own;
        C->sub_new[il] = il == 0 || (S->n_cls <= 3 ? S->cls_of_layer[il] != S->cls_of_layer[il - 1]
                                                    : __builtin_popcountll(all & host_bits) > ML_SUB_CHUNKS);
        if (C->sub_new[il]) from = il;
        C->sub_mask[from] = from == il ? own : all;
    }
    for (uint32_t il = 1; il < C->h->n_layer; il++) if (!C->sub_new[il]) C->sub_mask[il] = C->sub_mask[il - 1];
}

// The experts' addresses, and the host chunks each size class is in.
static void ml_onecb_map(ml_ctx *C, const ml_store *S) {
    const sg_hparams *h = C->h;
    ml_xtab_sync(C, S);
    memset(C->cls_chunks, 0, sizeof(C->cls_chunks));
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint32_t c = S->cls_of_layer[il];
        for (uint32_t e = 0; e < h->n_expert; e++) {
            const ml_loc *l = &S->loc[sg_expert_index(il, e)];
            if (l->tier == 0 && !g_ram.gone[l->host_off / ML_HOST_CHUNK]) C->cls_chunks[c] |= 1ull << (l->host_off / ML_HOST_CHUNK);
        }
    }
    ml_sub_plan(C, S);
}

static bool ml_onecb_init(ml_ctx *C, const ml_store *S) {
    const sg_hparams *h = C->h;
    if (h->n_expert > 256 || h->n_expert_used > 8) return false;
    // route_i/route_p/xtab also cover the MTP block (layer n_layer), whose
    // experts always run in place from host memory
    C->route_i = ml_alloc_bytes(C->dev, (size_t)h->n_layer_all * h->n_expert_used * sizeof(uint32_t));
    C->route_p = ml_alloc(C->dev, (size_t)h->n_layer_all * h->n_expert_used);
    C->pred_stat = getenv("SG_PRED_STAT") != NULL ? atoi(getenv("SG_PRED_STAT")) : 0;
    if (C->pred_stat > 0) {
        C->pred_stat = C->pred_stat < (int)h->n_expert_used ? (int)h->n_expert_used : C->pred_stat > 32 ? 32 : C->pred_stat;
        C->pred_i = ml_alloc_bytes(C->dev, (size_t)h->n_layer_all * C->pred_stat * sizeof(uint32_t));
        C->pred_p = ml_alloc(C->dev, (size_t)h->n_layer_all * C->pred_stat);
        C->pred_lg = ml_alloc(C->dev, h->n_expert);
    }
    C->route_i2 = ml_alloc_bytes(C->dev, (size_t)h->n_layer * h->n_expert_used * sizeof(uint32_t));
    C->route_p2 = ml_alloc(C->dev, (size_t)h->n_layer * h->n_expert_used);
    if (C->route_i2 == nil || C->route_p2 == nil) return false;
    C->xtab = ml_alloc_bytes(C->dev, (size_t)h->n_layer_all * 256 * sizeof(uint64_t));
    if (C->route_i == nil || C->route_p == nil || C->xtab == nil) return false;
    ml_onecb_map(C, S);
    const uint64_t host_bits = ml_host_chunk_mask(S);
    for (int c = 0; c < (int)S->n_cls; c++) {
        const int nh = __builtin_popcountll(C->cls_chunks[c] & host_bits);
        printf("onecb: class %d records in %d host chunks (%.2f GiB mapped per submission)\n", c, nh, nh / 4.0);
        if (nh > ML_SUB_CHUNKS) return false;
    }
    if (getenv("SG_ONECB_PROBE") != NULL) {
        // How many wired host chunks can one submission make resident? Each
        // step reads one word from every resident chunk through its address.
        uint64_t *tab = (uint64_t *)[C->xtab contents];
        uint64_t saved[ML_MAX_CHUNKS];
        memcpy(saved, tab, sizeof(saved));
        for (uint32_t nc = 16; nc <= S->n_host_chunks; nc++) {
            if (nc > S->n_host_chunks) nc = S->n_host_chunks;
            for (uint32_t c = 0; c < nc; c++) tab[c] = S->host_chunks[c].gpuAddress;
            for (int with_arena = 0; with_arena < 2; with_arena++) {
                id<MTLCommandBuffer> pcb = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> pe = [pcb computeCommandEncoder];
                if (with_arena) [pe useResource:S->arena usage:MTLResourceUsageRead];
                for (uint32_t c = 0; c < nc; c++) [pe useResource:S->host_chunks[c] usage:MTLResourceUsageRead];
                // vcopy n words from the table's chunk addresses is not
                // expressible; read through matvec_group_x instead: 1 row of an
                // F32 "matrix" at each chunk base
                const ml_xargs a = { 0, 32, 1, 0, 128, 0 };
                uint32_t *ids = (uint32_t *)[C->route_i contents];
                for (uint32_t c = 0; c < nc && c < 8; c++) ids[c] = nc - 1 - c;
                [pe setComputePipelineState:C->mvgx];
                [pe setBuffer:C->xtab offset:0 atIndex:0];
                [pe setBuffer:C->route_p offset:0 atIndex:1];
                [pe setBuffer:C->route_p offset:0 atIndex:2];
                [pe setBytes:&a length:sizeof(a) atIndex:3];
                [pe setBuffer:C->route_i offset:0 atIndex:4];
                const uint32_t ng = nc < 8 ? nc : 8;
                [pe dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [pe endEncoding];
                const double tp = now_s();
                [pcb commit];
                [pcb waitUntilCompleted];
                printf("onecb probe: %2u host chunks (%.2f GiB)%s: %s, %.2f ms\n", nc, nc / 4.0,
                       with_arena ? " + arena" : "",
                       pcb.status == MTLCommandBufferStatusError ? [[pcb.error description] UTF8String] : "ok",
                       (now_s() - tp) * 1e3);
            }
            if (nc == S->n_host_chunks) break;
        }
        memcpy(tab, saved, sizeof(saved));
        memset([C->route_i contents], 0, (size_t)C->h->n_layer * C->h->n_expert_used * sizeof(uint32_t));
    }
    return true;
}

// Routed experts (GPU-resolved) + shared expert + combine, all into enc.
// The router wrote this layer's top-k into route_i/route_p at A->topk_off.
// part 0: everything; 1: experts and shared expert; 2: the routing combine
// (SG_CPU_PAR waits for the CPU's experts between 1 and 2).
static void ml_ffn_encode_x(ml_ctx *C, id<MTLComputeCommandEncoder> enc, ml_layer *L, ml_act *A, int part) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, ff = h->n_ff_exp, k = h->n_expert_used;
    // SG_MVR=0: one row per simdgroup (matvec_group_x) instead of 4
    static int mvr = -1;
    if (mvr < 0) mvr = getenv("SG_MVR") == NULL || atoi(getenv("SG_MVR")) != 0;
    const NSUInteger cap_off = (NSUInteger)L->il * k * sizeof(uint64_t);
    if (part != 2) {
    if (C->capture) {
        ml_store *S = L->store;
        const struct {
            uint64_t lo, hi, temp, tlo, thi;
            uint32_t rec, temp_bytes, k, reset, cpu_max, pad;
        } ca = { S->arena.gpuAddress, S->arena.gpuAddress + S->arena.length,
                 ml_tbase(C), C->promo_temp.gpuAddress, C->promo_temp.gpuAddress + C->promo_temp.length,
                 S->cls[S->cls_of_layer[L->il]].slot_bytes,
                 (uint32_t)C->promo_temp_bytes, k, L->il == 0 && !C->cap_noreset, C->cpu_par ? C->cpu_max : 0, 0 };
        [enc setComputePipelineState:C->capa];
        [enc setBuffer:C->xtab offset:(NSUInteger)L->il * 256 * sizeof(uint64_t) atIndex:0];
        [enc setBuffer:C->route_i offset:A->topk_off atIndex:1];
        [enc setBuffer:C->cap_buf offset:cap_off atIndex:2];
        [enc setBuffer:C->cap_ctr offset:0 atIndex:3];
        [enc setBytes:&ca length:sizeof(ca) atIndex:4];
        if (C->cpu_par) [enc setBuffer:C->cpu_pref offset:(NSUInteger)L->il * 256 atIndex:5];
        else [enc setBuffer:C->cap_zero offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    // SG_XF=n: experts through matvec_group_xf, n simdgroups per threadgroup;
    // SG_XF_FUSE=1 gate and up in one dispatch; SG_XF_LUT=1 grid in tg memory
    static int xf = -1, xf_fuse, xf_lut;
    if (xf < 0) {
        xf = getenv("SG_XF") ? atoi(getenv("SG_XF")) : 0;
        xf_fuse = getenv("SG_XF_FUSE") && atoi(getenv("SG_XF_FUSE"));
        xf_lut = getenv("SG_XF_LUT") && atoi(getenv("SG_XF_LUT"));
    }
    bool packed = false;   // xd_x holds this pass's input
    for (int pass = 0; pass < 3; pass++) {
        const ml_mat *w = &L->geom[pass];
        const ml_xargs a = { w->type, w->n_in, w->n_out, pass == 2 ? ff : 0,
                             w->row_bytes, L->proj_off[pass] };
        if (xf > 0 && w->n_out % 4 == 0) {
            const ml_mat *w1 = &L->geom[1];
            const bool fuse = xf_fuse && pass == 0 && w1->type == w->type && w1->n_in == w->n_in &&
                              w1->n_out == w->n_out && w1->row_bytes == w->row_bytes;
            const uint32_t units1 = k * w->n_out / 4;
            const struct { uint32_t off2, n; } fz = { fuse ? (uint32_t)L->proj_off[1] : 0,
                                                      units1 * (fuse ? 2 : 1) };
            [enc setComputePipelineState:xf_lut ? C->mvgxfl : C->mvgxf];
            [enc setBuffer:C->xtab offset:(NSUInteger)L->il * 256 * sizeof(uint64_t) atIndex:0];
            [enc setBuffer:(pass == 2 ? A->eh1 : A->mixed) offset:0 atIndex:1];
            [enc setBuffer:(pass == 0 ? A->eh1 : pass == 1 ? A->eh2 : A->eout) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:C->route_i offset:A->topk_off atIndex:4];
            [enc setBuffer:(C->capture ? C->cap_buf : C->cap_zero) offset:(C->capture ? cap_off : 0) atIndex:5];
            [enc setBuffer:(C->capture ? C->promo_temp : C->cap_zero) offset:0 atIndex:6];
            [enc setBuffer:A->eh2 offset:0 atIndex:7];
            [enc setBytes:&fz length:sizeof(fz) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((fz.n + xf - 1) / xf, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * xf, 1, 1)];
            if (fuse) pass = 1;
            if (pass == 1) ml_un(enc, C->silumul, A->eh1, A->eh2, k * ff);
            continue;
        }
        const bool r4 = mvr && w->n_out % 4 == 0;
        id<MTLBuffer> x = pass == 2 ? A->eh1 : A->mixed;
        id<MTLComputePipelineState> xd = C->xd_x != nil ? ml_xd_pipe(w, L->proj_off[pass], false) : nil;
        if (pass == 0 && xd != nil) {
            static int xd_gu_on = -1;
            if (xd_gu_on < 0) xd_gu_on = getenv("SG_XD_GU") == NULL || atoi(getenv("SG_XD_GU")) != 0;
            id<MTLComputePipelineState> xgu = xd_gu_on ? ml_xd_gu_pipe(&L->geom[0], L->proj_off[0], &L->geom[1], L->proj_off[1]) : nil;
            if (xgu != nil) {
                ml_xd_pack(enc, x, C->xd_x, n);
                const uint64_t up_off = L->proj_off[1];
                [enc setComputePipelineState:xgu];
                [enc setBuffer:C->xtab offset:(NSUInteger)L->il * 256 * sizeof(uint64_t) atIndex:0];
                [enc setBuffer:C->xd_x offset:0 atIndex:1];
                [enc setBuffer:A->eh1 offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc setBuffer:C->route_i offset:A->topk_off atIndex:4];
                [enc setBuffer:(C->capture ? C->cap_buf : C->cap_zero) offset:(C->capture ? cap_off : 0) atIndex:5];
                [enc setBuffer:(C->capture ? C->promo_temp : C->cap_zero) offset:0 atIndex:6];
                [enc setBytes:&up_off length:sizeof(up_off) atIndex:7];
                [enc setBuffer:A->eh2 offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)k * w->n_out / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                const bool down_xd_gu = C->smxdp != nil && (k * ff) % 8 == 0 &&
                                        ml_xd_pipe(&L->geom[2], L->proj_off[2], false) != nil;
                if (down_xd_gu) {
                    [enc setComputePipelineState:C->smxdp];
                    [enc setBuffer:A->eh1 offset:0 atIndex:0];
                    [enc setBuffer:A->eh2 offset:0 atIndex:1];
                    [enc setBuffer:C->xd_x offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(k * ff / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    packed = true;
                } else {
                    ml_un(enc, C->silumul, A->eh1, A->eh2, k * ff);
                    packed = false;
                }
                pass = 1;
                continue;
            }
        }
        const bool down_xd = pass == 1 && C->smxdp != nil && C->xd_x != nil && (k * ff) % 8 == 0 &&
                             ml_xd_pipe(&L->geom[2], L->proj_off[2], false) != nil;
        uint32_t mvr_rows = r4 ? 4 : 1;
        if (xd != nil) {
            if (pass == 0 || (pass == 1 && !packed)) ml_xd_pack(enc, x, C->xd_x, n);
            else if (pass == 2 && !packed) ml_xd_pack(enc, x, C->xd_x, k * ff);
            packed = true;
            x = C->xd_x;
            if (pass == 2) {
                static int xd8_on = -1;
                if (xd8_on < 0) xd8_on = getenv("SG_XD8") == NULL || atoi(getenv("SG_XD8")) != 0;
                id<MTLComputePipelineState> x8 = xd8_on ? ml_xd_8_pipe(w, L->proj_off[2]) : nil;
                if (x8 != nil) { xd = x8; mvr_rows = 8; }
            }
        }
        [enc setComputePipelineState:xd != nil ? xd : r4 ? C->mvgxr : C->mvgx];
        [enc setBuffer:C->xtab offset:(NSUInteger)L->il * 256 * sizeof(uint64_t) atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:(pass == 0 ? A->eh1 : pass == 1 ? A->eh2 : A->eout) offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:C->route_i offset:A->topk_off atIndex:4];
        if (r4) {
            if (C->capture) [enc setBuffer:C->cap_buf offset:cap_off atIndex:5];
            else [enc setBuffer:C->cap_zero offset:0 atIndex:5];
            [enc setBuffer:(C->capture ? C->promo_temp : C->cap_zero) offset:0 atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)k * w->n_out / mvr_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (pass == 1) {
            if (down_xd) {
                [enc setComputePipelineState:C->smxdp];
                [enc setBuffer:A->eh1 offset:0 atIndex:0];
                [enc setBuffer:A->eh2 offset:0 atIndex:1];
                [enc setBuffer:C->xd_x offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(k * ff / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                packed = true;   // C->xd_x already holds packed silu(eh1)*eh2 for pass 2
            } else {
                ml_un(enc, C->silumul, A->eh1, A->eh2, k * ff);
                packed = false;
            }
        }
    }
    // shared expert with its sigmoid gate, then the combine (as ml_ffn_begin)
    ml_mv_fast(C, enc, &L->sg, A->mixed, 0, A->h1, 0);
    ml_mv_fast(C, enc, &L->su, A->mixed, 0, A->h2, 0);
    ml_un(enc, C->silumul, A->h1, A->h2, h->n_ff_shexp);
    ml_mv_fast(C, enc, &L->sd, A->h1, 0, A->out, 0);
    {
        const bool dtg = C->dotsig_tg != nil && n % 4 == 0;
        [enc setComputePipelineState:dtg ? C->dotsig_tg : C->dotsig];
        [enc setBuffer:A->mixed offset:0 atIndex:0];
        [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
        [enc setBuffer:A->shared_gate offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(dtg ? 256 : 32, 1, 1)];
    }
    if (part == 1) return;
    }
    if (C->cpu_par) {
        [enc setComputePipelineState:C->capm];
        [enc setBuffer:A->eout offset:0 atIndex:0];
        [enc setBuffer:C->cpu_out offset:0 atIndex:1];
        [enc setBuffer:C->cap_buf offset:(NSUInteger)L->il * k * sizeof(uint64_t) atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (C->acc8hc != nil) {
        [enc setComputePipelineState:C->acc8hc];
        [enc setBuffer:A->eout offset:0 atIndex:0];
        [enc setBuffer:C->route_p offset:A->topk_off atIndex:1];
        [enc setBuffer:A->out offset:0 atIndex:2];
        [enc setBuffer:A->shared_gate offset:0 atIndex:3];
        [enc setBuffer:A->res offset:0 atIndex:4];
        [enc setBuffer:A->inj_buf offset:A->inj_off atIndex:5];
        [enc setBytes:&n length:sizeof(n) atIndex:6];
        [enc setBytes:&k length:sizeof(k) atIndex:7];
        [enc setBytes:&hc length:sizeof(hc) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [enc setComputePipelineState:C->acc8x];
        [enc setBuffer:A->moe offset:0 atIndex:0];
        [enc setBuffer:A->eout offset:0 atIndex:1];
        [enc setBuffer:C->route_p offset:A->topk_off atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&k length:sizeof(k) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:C->axpgc];
        [enc setBuffer:A->moe offset:0 atIndex:0];
        [enc setBuffer:A->out offset:0 atIndex:1];
        [enc setBuffer:A->shared_gate offset:0 atIndex:2];
        [enc setBuffer:A->res offset:0 atIndex:3];
        [enc setBuffer:A->inj_buf offset:A->inj_off atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        [enc setBytes:&hc length:sizeof(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void ml_ffn_comb(ml_ctx *C, id<MTLComputeCommandEncoder> enc, ml_layer *L, ml_act *X,
                        id<MTLBuffer> route_p);
// Shared expert, its gate, and the routing combine into X's residual.
static void ml_ffn_tail(ml_ctx *C, id<MTLComputeCommandEncoder> enc, ml_layer *L, ml_act *X,
                        id<MTLBuffer> route_p) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, k = h->n_expert_used;
    ml_mv_fast(C, enc, &L->sg, X->mixed, 0, X->h1, 0);
    ml_mv_fast(C, enc, &L->su, X->mixed, 0, X->h2, 0);
    ml_un(enc, C->silumul, X->h1, X->h2, h->n_ff_shexp);
    ml_mv_fast(C, enc, &L->sd, X->h1, 0, X->out, 0);
    ml_ffn_comb(C, enc, L, X, route_p);
}
// The shared expert's gate and the routing combine into X's residual.
static void ml_ffn_comb(ml_ctx *C, id<MTLComputeCommandEncoder> enc, ml_layer *L, ml_act *X,
                        id<MTLBuffer> route_p) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, k = h->n_expert_used;
    const bool dtg = C->dotsig_tg != nil && n % 4 == 0;
    [enc setComputePipelineState:dtg ? C->dotsig_tg : C->dotsig];
    [enc setBuffer:X->mixed offset:0 atIndex:0];
    [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
    [enc setBuffer:X->shared_gate offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(dtg ? 256 : 32, 1, 1)];
    if (C->acc8hc != nil) {
        [enc setComputePipelineState:C->acc8hc];
        [enc setBuffer:X->eout offset:0 atIndex:0];
        [enc setBuffer:route_p offset:X->topk_off atIndex:1];
        [enc setBuffer:X->out offset:0 atIndex:2];
        [enc setBuffer:X->shared_gate offset:0 atIndex:3];
        [enc setBuffer:X->res offset:0 atIndex:4];
        [enc setBuffer:X->inj_buf offset:X->inj_off atIndex:5];
        [enc setBytes:&n length:sizeof(n) atIndex:6];
        [enc setBytes:&k length:sizeof(k) atIndex:7];
        [enc setBytes:&hc length:sizeof(hc) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    [enc setComputePipelineState:C->acc8x];
    [enc setBuffer:X->moe offset:0 atIndex:0];
    [enc setBuffer:X->eout offset:0 atIndex:1];
    [enc setBuffer:route_p offset:X->topk_off atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&k length:sizeof(k) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:C->axpgc];
    [enc setBuffer:X->moe offset:0 atIndex:0];
    [enc setBuffer:X->out offset:0 atIndex:1];
    [enc setBuffer:X->shared_gate offset:0 atIndex:2];
    [enc setBuffer:X->res offset:0 atIndex:3];
    [enc setBuffer:X->inj_buf offset:X->inj_off atIndex:4];
    [enc setBytes:&n length:sizeof(n) atIndex:5];
    [enc setBytes:&hc length:sizeof(hc) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Both tokens of a speculative pair: the routed experts of A (routes in
// route_i) and A2 (route_i2) in one dispatch per projection, an expert routed
// for both read once; then each token's shared expert and combine.
static void ml_ffn_encode_x2(ml_ctx *C, id<MTLComputeCommandEncoder> enc, ml_layer *L, ml_act *A, ml_act *A2) {
    const sg_hparams *h = C->h;
    const uint32_t ff = h->n_ff_exp, k = h->n_expert_used;
    const NSUInteger cap_off = (NSUInteger)L->il * k * sizeof(uint64_t);
    if (C->capture) {
        ml_store *S = L->store;
        const struct {
            uint64_t lo, hi, temp, tlo, thi;
            uint32_t rec, temp_bytes, k, reset, cpu_max, pad;
        } ca = { S->arena.gpuAddress, S->arena.gpuAddress + S->arena.length,
                 ml_tbase(C), C->promo_temp.gpuAddress, C->promo_temp.gpuAddress + C->promo_temp.length,
                 S->cls[S->cls_of_layer[L->il]].slot_bytes,
                 (uint32_t)C->promo_temp_bytes, k, L->il == 0, 0, 0 };
        [enc setComputePipelineState:C->capa];
        [enc setBuffer:C->xtab offset:(NSUInteger)L->il * 256 * sizeof(uint64_t) atIndex:0];
        [enc setBuffer:C->route_i offset:A->topk_off atIndex:1];
        [enc setBuffer:C->cap_buf offset:cap_off atIndex:2];
        [enc setBuffer:C->cap_ctr offset:0 atIndex:3];
        [enc setBytes:&ca length:sizeof(ca) atIndex:4];
        [enc setBuffer:C->cap_zero offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    for (int pass = 0; pass < 3; pass++) {
        const ml_mat *w = &L->geom[pass];
        const ml_xargs a = { w->type, w->n_in, w->n_out, pass == 2 ? ff : 0,
                             w->row_bytes, L->proj_off[pass] };
        [enc setComputePipelineState:C->mvgxr2];
        [enc setBuffer:C->xtab offset:(NSUInteger)L->il * 256 * sizeof(uint64_t) atIndex:0];
        [enc setBuffer:(pass == 2 ? A->eh1 : A->mixed) offset:0 atIndex:1];
        [enc setBuffer:(pass == 0 ? A->eh1 : pass == 1 ? A->eh2 : A->eout) offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:C->route_i offset:A->topk_off atIndex:4];
        if (C->capture) [enc setBuffer:C->cap_buf offset:cap_off atIndex:5];
        else [enc setBuffer:C->cap_zero offset:0 atIndex:5];
        [enc setBuffer:(C->capture ? C->promo_temp : C->cap_zero) offset:0 atIndex:6];
        [enc setBuffer:(pass == 2 ? A2->eh1 : A2->mixed) offset:0 atIndex:7];
        [enc setBuffer:(pass == 0 ? A2->eh1 : pass == 1 ? A2->eh2 : A2->eout) offset:0 atIndex:8];
        [enc setBuffer:C->route_i2 offset:A2->topk_off atIndex:9];
        [enc setBytes:&k length:sizeof(k) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)2 * k * w->n_out / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (pass == 1) {
            ml_un(enc, C->silumul, A->eh1, A->eh2, k * ff);
            ml_un(enc, C->silumul, A2->eh1, A2->eh2, k * ff);
        }
    }
    ml_mv2(C, enc, &L->sg, A->mixed, A->h1, A2->mixed, A2->h1);
    ml_mv2(C, enc, &L->su, A->mixed, A->h2, A2->mixed, A2->h2);
    ml_un(enc, C->silumul, A->h1, A->h2, h->n_ff_shexp);
    ml_un(enc, C->silumul, A2->h1, A2->h2, h->n_ff_shexp);
    ml_mv2(C, enc, &L->sd, A->h1, A->out, A2->h1, A2->out);
    ml_ffn_comb(C, enc, L, A, C->route_p);
    ml_ffn_comb(C, enc, L, A2, C->route_p2);
}

static void ml_vcopy_enc(id<MTLComputeCommandEncoder> enc, ml_ctx *C, id<MTLBuffer> src,
                         NSUInteger soff, id<MTLBuffer> dst, NSUInteger doff, uint32_t n_words) {
    if (C->vcopy4 != nil && (n_words & 3) == 0 && (soff & 15) == 0 && (doff & 15) == 0) {
        const uint32_t n4 = n_words >> 2;
        [enc setComputePipelineState:C->vcopy4];
        [enc setBuffer:src offset:soff atIndex:0];
        [enc setBuffer:dst offset:doff atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [enc setComputePipelineState:C->vcopy];
    [enc setBuffer:src offset:soff atIndex:0];
    [enc setBuffer:dst offset:doff atIndex:1];
    [enc setBytes:&n_words length:sizeof(n_words) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_words + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// One attention layer for both tokens (the onecb select-all case): the
// projections in pairs, both K/V rows appended, then each token's attention
// over the rows up to its own position.
static void ml_attn_pair(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A, ml_act *A2,
                         uint32_t pos, id<MTLBuffer> idx1, id<MTLBuffer> idx2) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    const uint32_t kv_dim = h->n_head_kv * h->n_embd_head_k, idx_dim = h->indexer_head_size;
    const bool ratio = h->compress_ratio[L->il] > 0;
    ml_hc_mix2(enc, C, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, NULL, A, A2);
    ml_mv2(C, enc, &L->wq, A->mixed, A->qfull, A2->mixed, A2->qfull);
    ml_mv2(C, enc, &L->wk, A->mixed, A->kn, A2->mixed, A2->kn);
    ml_mv2(C, enc, &L->wv, A->mixed, A->vnew, A2->mixed, A2->vnew);
    if (ratio) {
        ml_mv2(C, enc, &L->wiq, A->mixed, A->idx_q, A2->mixed, A2->idx_q);
        ml_mv2(C, enc, &L->wik, A->mixed, A->idx_raw, A2->mixed, A2->idx_raw);
    }
    ml_attn_post(enc, C, L, A, pos);
    ml_attn_post(enc, C, L, A2, pos + 1);
    for (uint32_t t = 0; t < 2; t++) {
        ml_act *X = t ? A2 : A;
        ml_vcopy_enc(enc, C, X->kn, 0, X->kv, (NSUInteger)(pos + t) * kv_dim * sizeof(float), kv_dim);
        ml_vcopy_enc(enc, C, X->vnew, 0, X->vv, (NSUInteger)(pos + t) * kv_dim * sizeof(float), kv_dim);
        if (ratio) ml_vcopy_enc(enc, C, X->idx_raw, 0, t ? idx2 : idx1,
                                (NSUInteger)L->il * idx_dim * sizeof(float), idx_dim);
    }
    uint32_t *sel_idx = (uint32_t *)[A->sel_idx contents];
    for (uint32_t j = 0; j <= pos + 1; j++) sel_idx[j] = j;
    ml_attn_core(enc, C, L, A, pos + 1);
    ml_attn_core(enc, C, L, A2, pos + 2);
    ml_mv2(C, enc, &L->wo, A->aout, A->out, A2->aout, A2->out);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->inj_buf, A->inj_off, n, hc);
    ml_hccomb(enc, C->hccomb, A2->res, A2->out, A2->inj_buf, A2->inj_off, n, hc);
    ml_ffn_pre2(enc, C, L, A, A2);
}

// One SSM layer for both tokens: projections in pairs, the state steps in
// order with the state after the first token copied to the backups between
// them. Not for the PLE layer.
static void ml_ssm_pair(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_layer_state *st,
                        ml_act *A, ml_act *A2) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc;
    ml_hc_mix2(enc, C, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, NULL, A, A2);
    ml_mv2(C, enc, &L->qkv, A->mixed, A->qkvz, A2->mixed, A2->qkvz);
    ml_mv2(C, enc, &L->ba, A->mixed, A->ba, A2->mixed, A2->ba);
    ml_ssm_core(enc, C, L, A);
    ml_vcopy_enc(enc, C, st->conv_state, 0, st->conv_bak, 0, 3 * h->ssm_conv_dim);
    ml_vcopy_enc(enc, C, st->ssm_state, 0, st->ssm_bak, 0, h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state);
    ml_ssm_core(enc, C, L, A2);
    ml_ssm_post(enc, C, L, A);
    ml_ssm_post(enc, C, L, A2);
    ml_mv2(C, enc, &L->ssm_out, A->normed, A->out, A2->normed, A2->out);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->inj_buf, A->inj_off, n, hc);
    ml_hccomb(enc, C->hccomb, A2->res, A2->out, A2->inj_buf, A2->inj_off, n, hc);
    ml_ffn_pre2(enc, C, L, A, A2);
}

// Attention entirely on the GPU, valid when ml_onecb_ok(): the new k/v are
// appended to the cache by a copy kernel, then every key is attended, or past
// top_k the ones the QSA kernels select.
// The raw indexer key is copied to idx_last (one row per layer) so the host
// can do the indexer pooling after the token.
static void ml_attn_encode_gpu(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L,
                               ml_act *A, uint32_t pos, id<MTLBuffer> idx_last) {
    const sg_hparams *h = C->h;
    const uint32_t kv_dim = h->n_head_kv * h->n_embd_head_k, idx_dim = h->indexer_head_size;
    ml_attn_enc_a(enc, C, L, A, pos, idx_last, (NSUInteger)L->il * idx_dim * sizeof(float));
    if (A->kv_fmt != ML_KV_F32) {
        for (int t = 0; t < 2; t++) {
            [enc setComputePipelineState:C->kvq];
            [enc setBuffer:(t == 0 ? A->kn : A->vnew) offset:0 atIndex:0];
            [enc setBuffer:(t == 0 ? A->kv : A->vv) offset:0 atIndex:1];
            [enc setBytes:&kv_dim length:4 atIndex:2];
            [enc setBytes:&pos length:4 atIndex:3];
            [enc setBytes:&A->kv_fmt length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kv_dim / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else {
        ml_vcopy_enc(enc, C, A->kn, 0, A->kv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
        ml_vcopy_enc(enc, C, A->vnew, 0, A->vv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
    }
    const uint32_t ratio = h->compress_ratio[L->il];
    if (A->pool_dev != nil && ratio > 0 && pos > 0 && pos % ratio == 0) {
        // the host pooled the block that pos - 1 finished after that token
        const uint32_t b = pos / ratio - 1;
        const NSUInteger off = (NSUInteger)b * idx_dim * sizeof(float);
        ml_vcopy_enc(enc, C, A->idx_pool, off, A->pool_dev, off, idx_dim);
    }
    if (!ml_attn_selects_all(h, L->il, pos)) {
        const uint32_t n_pool = pos / ratio, n_top = h->indexer_top_k / ratio;
        const uint32_t n_sel = n_top * ratio + pos - n_pool * ratio + 1;
        const ml_sel_args sa = { pos, ratio, n_top, ml_max_pools(h), h->indexer_n_head };
        ml_sel_encode(enc, C, A->idx_q, A->pool_dev, C->dsel_score, C->dsel_blk, &sa, 1);
        [enc setComputePipelineState:C->t_iexp];
        [enc setBuffer:C->dsel_blk offset:0 atIndex:0]; [enc setBuffer:C->dsel_idx offset:0 atIndex:1];
        [enc setBytes:&sa length:sizeof(sa) atIndex:2]; [enc setBytes:&n_sel length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_sel + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        id<MTLBuffer> host_sel = A->sel_idx;
        A->sel_idx = C->dsel_idx;
        ml_attn_enc_b(enc, C, L, A, n_sel, true);
        A->sel_idx = host_sel;
        return;
    }
    uint32_t *sel_idx = (uint32_t *)[A->sel_idx contents];
    if (sel_idx[pos] != pos) {
        for (uint32_t j = 0; j <= pos; j++) sel_idx[j] = j;
    }
    ml_attn_enc_b(enc, C, L, A, pos + 1, true);
}

// ---- between-token promotions for SG_ONECB ---------------------------------
// After a token the host knows every layer's routing. Misses are planned with
// the store's own planner (LRU victims, exclusive swap) and executed by one
// copy kernel in three phases at the head of the next token's command buffer:
// incoming host record -> VRAM temp, victim slot -> the incoming record's host
// hole, temp -> slot. Every address is reached through the mapped arena and
// host chunks, so nothing is staged on the CPU and nothing is waited on: queue
// order puts the copies ahead of the next token's expert kernels.

typedef struct {
    uint64_t src, dst;
    uint32_t bytes, pad;
} ml_copy_ent;   // copy_ent in sengine.metal

// The bookkeeping half of ml_cache_commit_plan. The victims' writeback, which
// that function does with a host memcpy from the bounce buffer, is a GPU copy
// here, so only the slot map, locations and counters change.
static void ml_promo_commit(ml_store *S, const ml_cache_plan *P) {
    const uint32_t c = P->cls;
    const uint64_t rec = S->cls[c].slot_bytes;
    for (uint32_t b = 0; b < P->n_plan; b++) {
        const uint32_t e = P->plan[b].expert;
        ml_loc *l = &S->loc[sg_expert_index(P->il, e)];
        S->gen++;
        S->misses++;
        S->miss_cls[c]++;
        S->bytes_h2d += rec;
        S->h2d_cls[c] += rec;
        if (P->plan[b].victim >= 0) {
            ml_slot *vs = &S->slots[c][P->plan[b].victim];
            const ml_owner old = vs->own;
            ml_loc *vl = &S->loc[sg_expert_index(old.layer, old.expert)];
            vl->tier = 0;
            vl->host_off = l->host_off;
            if (P->plan[b].dest != (uint32_t)P->plan[b].victim) {
                S->slots[c][P->plan[b].victim].valid = false;
            }
            S->bytes_d2h += rec;
            S->d2h_cls[c] += rec;
            S->evictions++;
        }
        l->tier = 1;
        l->cls = (uint8_t)c;
        l->slot = P->plan[b].dest;
        S->slots[c][P->plan[b].dest] =
            (ml_slot){ { (uint16_t)P->il, (uint16_t)e }, true, false, S->gen };
    }
}

static bool ml_promo_init(ml_ctx *C) {
    const double mib = getenv("SG_ONECB_TEMP_MIB") ? atof(getenv("SG_ONECB_TEMP_MIB")) : 96.0;
    C->promo_temp_bytes = (uint64_t)(mib * 1048576.0);
    C->promo_async = getenv("SG_PROMO_ASYNC") == NULL || atoi(getenv("SG_PROMO_ASYNC")) != 0;
    C->promo_temp = [C->dev newBufferWithLength:C->promo_temp_bytes * (C->promo_async ? 2 : 1)
                                        options:MTLResourceStorageModePrivate];
    C->promo_ents = ml_alloc_bytes(C->dev, 3 * ML_PROMO_MAX * sizeof(ml_copy_ent));
    if (C->promo_temp == nil || C->promo_ents == nil) return false;
    ml_hold(C->promo_temp);
    C->promo_pending = false;
    // the copy is done by matvec_group_xr, so capture needs the 4-row path
    const bool mvr_on = getenv("SG_MVR") == NULL || atoi(getenv("SG_MVR")) != 0;
    C->capture = mvr_on && (getenv("SG_ONECB_CAPTURE") == NULL || atoi(getenv("SG_ONECB_CAPTURE")) != 0);
    if (C->promo_async && !C->capture) C->promo_async = false;   // needs the captures
    if (C->promo_async) {
        C->dma_ev = [C->dev newSharedEvent];
        for (int i = 0; i < 2; i++) C->ents3[i] = ml_alloc_bytes(C->dev, ML_PROMO_MAX * sizeof(ml_copy_ent));
        if (C->dma_ev == nil || C->ents3[0] == nil || C->ents3[1] == nil || C->q_io == nil) return false;
        fprintf(stderr, "onecb: async promotions (writebacks on the I/O queue, fills two tokens later)\n");
    }
    const size_t ncap = (size_t)C->h->n_layer * C->h->n_expert_used;
    C->cap_buf = ml_alloc_bytes(C->dev, ncap * sizeof(uint64_t));
    C->cap_ctr = [C->dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    C->cap_zero = ml_alloc_bytes(C->dev, 8 * sizeof(uint64_t));
    {
        const size_t wide = (size_t)C->h->n_expert_used * C->h->n_ff_exp;
        C->xd_x = ml_alloc_private(C->dev, (wide > C->h->n_embd ? wide : C->h->n_embd) * 2);
    }
    if (C->cap_buf == nil || C->cap_ctr == nil || C->cap_zero == nil) return false;
    memset([C->cap_buf contents], 0, ncap * sizeof(uint64_t));
    memset([C->cap_zero contents], 0, 8 * sizeof(uint64_t));
    C->cpu_par = C->capture && getenv("SG_CPU_PAR") != NULL && atoi(getenv("SG_CPU_PAR")) != 0;
    if (C->cpu_par) {
        const sg_hparams *h = C->h;
        C->cpu_max = getenv("SG_CPU_MAX") != NULL ? (uint32_t)atoi(getenv("SG_CPU_MAX")) : 2;
        C->cpu_ev = [C->dev newSharedEvent];
        C->cpu_out = ml_alloc_bytes(C->dev, (size_t)h->n_expert_used * h->n_embd * sizeof(float));
        C->cpu_pref = ml_alloc_bytes(C->dev, (size_t)h->n_layer * 256);
        C->cpu_admit = getenv("SG_CPU_POLICY") == NULL || strcmp(getenv("SG_CPU_POLICY"), "all") != 0;
        if (C->cpu_pref == nil) return false;
        memset([C->cpu_pref contents], 1, (size_t)h->n_layer * 256);
        C->cpu_tmp = malloc((size_t)8 * h->n_embd * sizeof(float));
        C->cpu_scr = malloc((size_t)8 * 2 * h->n_ff_exp * sizeof(float));
        C->cpu_q = dispatch_queue_create("metalaxc.cpu-experts", DISPATCH_QUEUE_SERIAL);
        if (C->cpu_ev == nil || C->cpu_out == nil || C->cpu_tmp == NULL || C->cpu_scr == NULL) return false;
        C->ev_base = 0;
        fprintf(stderr, "onecb: CPU computes up to %u cold experts per layer in parallel\n", C->cpu_max);
    }
    return true;
}

// The CPU's share of layer il's cold experts: the first cpu_max non-resident
// ones in top-k order, as cap_alloc assigns them. Outputs go to cpu_out rows.
static bool ml_cpu_layer(ml_ctx *C, ml_store *S, const ml_layer *L, const float *x, const uint32_t *ri) {
    const sg_hparams *h = C->h;
    const uint32_t k = h->n_expert_used, n = h->n_embd, il = L->il;
    const uint8_t *w[8][3];
    uint32_t slot[8], nc = 0, cold = 0;
    // cold exactly as cap_alloc sees it: the address table, not the store's
    // bookkeeping (async promotions point experts in flight at VRAM)
    const uint64_t *tab = (const uint64_t *)[C->xtab contents] + (size_t)il * 256;
    const uint64_t alo = S->arena.gpuAddress, ahi = alo + S->arena.length;
    const uint64_t tlo = C->promo_temp.gpuAddress, thi = tlo + C->promo_temp.length;
    for (uint32_t j = 0; j < k; j++) {
        if (ri[j] >= h->n_expert) return false;
        const ml_loc *l = &S->loc[sg_expert_index(il, ri[j])];
        const uint64_t a = tab[ri[j]];
        if ((a >= alo && a < ahi) || (a >= tlo && a < thi)) continue;
        if (((const uint8_t *)[C->cpu_pref contents])[sg_expert_index(il, ri[j])] == 0) continue;
        if (cold++ >= C->cpu_max) continue;
        const uint8_t *rec = (const uint8_t *)[S->host_chunks[l->host_off / ML_HOST_CHUNK] contents] +
                             l->host_off % ML_HOST_CHUNK;
        for (int pj = 0; pj < 3; pj++) w[nc][pj] = rec + L->proj_off[pj];
        slot[nc++] = j;
    }
    if (nc == 0) return true;
    const sg_expert_geom g = { { L->geom[0].type, L->geom[1].type, L->geom[2].type }, n, h->n_ff_exp,
                               { L->geom[0].row_bytes, L->geom[1].row_bytes, L->geom[2].row_bytes } };
    if (!sg_cpu_experts(nc, (const uint8_t *const (*)[3])w, &g, x, C->cpu_tmp, C->cpu_scr)) return false;
    float *out = (float *)[C->cpu_out contents];
    for (uint32_t q = 0; q < nc; q++) memcpy(out + (size_t)slot[q] * n, C->cpu_tmp + (size_t)q * n, n * sizeof(float));
    C->cpu_experts += nc;
    return true;
}

static bool ml_ev_wait(id<MTLSharedEvent> ev, uint64_t v, double deadline) {
    for (uint32_t spin = 0; ev.signaledValue < v; spin++) {
        if ((spin & 31u) == 0u && now_s() > deadline) return false;
        if (spin < 64u) __builtin_ia32_pause();
        else usleep(50);
    }
    return true;
}

// Plans this token's promotions from route_i and commits their bookkeeping,
// then repoints xtab. The copies are encoded by ml_promo_encode.
static bool ml_promo_plan(ml_ctx *C, ml_store *S) {
    const sg_hparams *h = C->h;
    const uint32_t k = h->n_expert_used;
    const uint32_t *ri = C->few_ri != NULL ? C->few_ri : (const uint32_t *)[C->route_i contents];
    const uint64_t *cap0 = C->few_ri != NULL ? C->few_cap : (const uint64_t *)[C->cap_buf contents];
    // a speculative pair also promotes the second token's misses (SG_PROMO_T2=0: not)
    static int t2_on = -1;
    if (t2_on < 0) t2_on = getenv("SG_PROMO_T2") == NULL || atoi(getenv("SG_PROMO_T2")) != 0;
    const uint32_t *ri2 = C->pair_routes && t2_on ? (const uint32_t *)[C->route_i2 contents] : NULL;
    ml_copy_ent *E = (ml_copy_ent *)[C->promo_ents contents];
    uint32_t n[3] = { 0, 0, 0 };
    uint64_t toff = 0;
    if (C->capture) {
        // host->temp fills go past this token's captures
        const uint64_t *cap = cap0;
        for (uint32_t i = 0; i < h->n_layer * k; i++) {
            if (cap[i] <= 1) continue;
            const uint64_t end = cap[i] - ml_tbase(C) + S->cls[S->cls_of_layer[i / k]].slot_bytes;
            if (end > toff) toff = end;
        }
    }
    // All copies of this batch run phase by phase (every host read, then every
    // writeback, then every slot fill), so no victim may be a record the batch
    // still touches: an expert routed at a later layer of this token would be
    // planned as a miss and read from its new host hole before the writeback
    // lands there, and a slot filled earlier in the batch would be written
    // back with its old contents. Pin every routed resident and every filled
    // slot for the duration of the plan.
    uint32_t pinned[3 * ML_PROMO_MAX + 32 * SG_MAX_LAYERS][2];
    uint32_t n_pin = 0;
    // async: the last plan's slot fills have not run yet; its slots may not
    // be victims (their writeback would read the old contents)
    for (uint32_t i = 0; C->promo_async && i < C->n_pin3; i++) {
        ml_slot *sl = &S->slots[C->pin3[i][0]][C->pin3[i][1]];
        if (sl->pinned) continue;
        sl->pinned = true;
        pinned[n_pin][0] = C->pin3[i][0];
        pinned[n_pin++][1] = C->pin3[i][1];
    }
    // async copies, by buffer and offset (blits), and the address overrides
    // for the token they overlap
    typedef struct { uint32_t chunk; uint64_t host_off, other_off, bytes; } ml_blit;
    ml_blit bf[ML_PROMO_MAX], bw[ML_PROMO_MAX];   // fills host->temp, writebacks arena->host
    uint32_t n_bf = 0, n_bw = 0;
    uint32_t ov_l[2 * ML_PROMO_MAX], ov_e[2 * ML_PROMO_MAX];
    uint64_t ov_a[2 * ML_PROMO_MAX];
    uint32_t n_ov = 0, n_new3 = 0;
    uint32_t chg_l[2 * ML_PROMO_MAX], chg_e[2 * ML_PROMO_MAX];
    uint32_t n_chg = 0;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint32_t c = S->cls_of_layer[il];
        for (uint32_t j = 0; j < (ri2 != NULL ? 2 * k : k); j++) {
            const uint32_t e = j < k ? ri[(size_t)il * k + j] : ri2[(size_t)il * k + j - k];
            const ml_loc *l = &S->loc[sg_expert_index(il, e)];
            if (l->tier == 1 && !S->slots[c][l->slot].pinned && n_pin < 3 * ML_PROMO_MAX) {
                S->slots[c][l->slot].pinned = true;
                pinned[n_pin][0] = c;
                pinned[n_pin++][1] = l->slot;
            }
        }
    }
    for (uint32_t il = 0; C->few_ri != NULL && il < h->n_layer; il++)
        for (uint32_t j = 0; j < C->few_n_pin; j++) {
            const uint32_t e = C->few_pin[(size_t)il * C->few_n_pin + j], c = S->cls_of_layer[il];
            const ml_loc *l = &S->loc[sg_expert_index(il, e)];
            if (l->tier != 1 || S->slots[c][l->slot].pinned) continue;
            S->slots[c][l->slot].pinned = true;
            pinned[n_pin][0] = c;
            pinned[n_pin++][1] = l->slot;
        }
    const uint32_t max_pin = 3 * ML_PROMO_MAX + (C->few_ri != NULL ? 32 * h->n_layer : 0);
    bool ok = true;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint32_t c = S->cls_of_layer[il];
        const uint64_t rec = S->cls[c].slot_bytes;
        if (!C->capture && (toff + k * rec > C->promo_temp_bytes || n[0] + k > ML_PROMO_MAX)) break;
        if (n[2] + k > ML_PROMO_MAX) break;
        // with capture, only misses the token captured can be promoted: the
        // rest stay in host memory (the planner never sees them)
        uint32_t list[8], n_list = 0;
        uint64_t capv[8];
        bool fill[8];   // temp needs a host->temp copy (the CPU ran it, no capture)
        const uint64_t *capt = C->capture ? cap0 + (size_t)il * k : NULL;
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t e = ri[(size_t)il * k + j];
            const bool res = S->loc[sg_expert_index(il, e)].tier == 1;
            if (capt != NULL && !res && capt[j] == 0) continue;
            fill[n_list] = false;
            capv[n_list] = capt != NULL ? capt[j] : 0;
            if (capt != NULL && !res && capt[j] == 1) {
                if (toff + rec > C->promo_temp_bytes || n[0] >= ML_PROMO_MAX) continue;
                capv[n_list] = ml_tbase(C) + toff;
                toff += rec;
                fill[n_list] = true;
            }
            list[n_list++] = e;
        }
        // the second token's misses, uncaptured: host->temp fills, in the
        // list's free entries
        for (uint32_t j = 0; ri2 != NULL && j < k && n_list < 8; j++) {
            const uint32_t e = ri2[(size_t)il * k + j];
            if (S->loc[sg_expert_index(il, e)].tier == 1) continue;
            bool dup = false;
            for (uint32_t q = 0; q < k; q++) if (ri[(size_t)il * k + q] == e) dup = true;
            for (uint32_t q = 0; q < n_list; q++) if (list[q] == e) dup = true;
            if (dup || toff + rec > C->promo_temp_bytes || n[0] >= ML_PROMO_MAX) continue;
            if (!C->capture) {   // the uncaptured path plans its own temp
                list[n_list] = e;
                fill[n_list] = false;
                capv[n_list++] = 0;
                continue;
            }
            capv[n_list] = ml_tbase(C) + toff;
            toff += rec;
            fill[n_list] = true;
            list[n_list++] = e;
        }
        ml_cache_plan P;
        // with SG_COLD=1 the store's frequency admission keeps one-off misses
        // cold (they ran in place already); only re-used experts are swapped in
        if (!ml_cache_plan_build(S, il, list, n_list, &P, S->cold_on)) { ok = false; break; }
        const uint64_t arena = S->arena.gpuAddress + S->cls[c].base;
        for (uint32_t b = 0; b < P.n_plan; b++) {
            const ml_loc *l = &S->loc[sg_expert_index(il, P.plan[b].expert)];
            const uint64_t host = S->host_chunks[l->host_off / ML_HOST_CHUNK].gpuAddress +
                                  l->host_off % ML_HOST_CHUNK;
            uint64_t temp = 0;
            if (C->capture) {
                for (uint32_t q = 0; q < n_list; q++) if (list[q] == P.plan[b].expert) temp = capv[q];
                if (temp == 0) {   // planner promoted an uncaptured expert
                    fprintf(stderr, "onecb: layer %u expert %u promoted without a capture\n", il, P.plan[b].expert);
                    abort();
                }
                // SG_CAPTURE_VERIFY=1: also copy the record from host memory
                // over the capture (diagnostic: isolates capture contents)
                static int cverify = -1;
                if (cverify < 0) cverify = getenv("SG_CAPTURE_VERIFY") != NULL;
                bool fl = false;
                for (uint32_t q = 0; q < n_list; q++) if (list[q] == P.plan[b].expert) fl = fill[q];
                if (C->promo_async) {
                    if (cverify || fl) bf[n_bf++] = (ml_blit){ (uint32_t)(l->host_off / ML_HOST_CHUNK),
                        l->host_off % ML_HOST_CHUNK, temp - C->promo_temp.gpuAddress, rec };
                } else if (cverify || fl) E[0 * ML_PROMO_MAX + n[0]++] = (ml_copy_ent){ host, temp, (uint32_t)rec, 0 };
            } else {
                temp = C->promo_temp.gpuAddress + toff;
                toff += rec;
                E[0 * ML_PROMO_MAX + n[0]++] = (ml_copy_ent){ host, temp, (uint32_t)rec, 0 };
            }
            if (P.plan[b].victim >= 0) {
                if (C->promo_async) {
                    bw[n_bw++] = (ml_blit){ (uint32_t)(l->host_off / ML_HOST_CHUNK), l->host_off % ML_HOST_CHUNK,
                                            S->cls[c].base + (uint64_t)P.plan[b].victim * rec, rec };
                    // until its slot is refilled the victim still lives there
                    const ml_slot *vs = &S->slots[c][P.plan[b].victim];
                    ov_l[n_ov] = vs->own.layer;
                    ov_e[n_ov] = vs->own.expert;
                    ov_a[n_ov++] = arena + (uint64_t)P.plan[b].victim * rec;
                } else {
                    E[1 * ML_PROMO_MAX + n[1]++] = (ml_copy_ent){
                        arena + (uint64_t)P.plan[b].victim * rec, host, (uint32_t)rec, 0 };
                }
            }
            if (C->promo_async) {
                // the promoted expert runs from its temp copy until the fill
                ov_l[n_ov] = il;
                ov_e[n_ov] = P.plan[b].expert;
                ov_a[n_ov++] = temp;
            }
            E[2 * ML_PROMO_MAX + n[2]++] = (ml_copy_ent){
                temp, arena + (uint64_t)P.plan[b].dest * rec, (uint32_t)rec, 0 };
        }
        for (uint32_t b = 0; b < P.n_plan; b++) {
            if (P.plan[b].victim >= 0 && n_chg < 2 * ML_PROMO_MAX) {
                const ml_slot *vs = &S->slots[c][P.plan[b].victim];
                chg_l[n_chg] = vs->own.layer;
                chg_e[n_chg++] = vs->own.expert;
            }
            if (n_chg < 2 * ML_PROMO_MAX) {
                chg_l[n_chg] = il;
                chg_e[n_chg++] = P.plan[b].expert;
            }
        }
        // committed now, so the next layer's plan sees this one's slots
        ml_promo_commit(S, &P);
        for (uint32_t b = 0; b < P.n_plan; b++) {
            if (!S->slots[c][P.plan[b].dest].pinned && n_pin < max_pin) {
                S->slots[c][P.plan[b].dest].pinned = true;
                pinned[n_pin][0] = c;
                pinned[n_pin++][1] = P.plan[b].dest;
            }
        }
    }
    for (uint32_t i = 0; i < n_pin; i++) S->slots[pinned[i][0]][pinned[i][1]].pinned = false;
    if (!ok) return false;
    if (!C->xtab_valid) {
        ml_xtab_sync(C, S);
    } else {
        uint64_t *tab = (uint64_t *)[C->xtab contents];
        const uint64_t arena_g = S->arena.gpuAddress;
        uint64_t chunk[ML_MAX_CHUNKS] = { 0 };
        for (uint32_t ci = 0; ci < S->n_host_chunks; ci++) chunk[ci] = S->host_chunks[ci].gpuAddress;
        for (uint32_t i = 0; i < C->prev_ov_n; i++) {
            const uint32_t rl = C->prev_ov_l[i], re = C->prev_ov_e[i];
            tab[(size_t)rl * 256 + re] = ml_xaddr_cached(S, arena_g, chunk, rl, re);
        }
        for (uint32_t i = 0; i < n_chg; i++) {
            const uint32_t rl = chg_l[i], re = chg_e[i];
            tab[(size_t)rl * 256 + re] = ml_xaddr_cached(S, arena_g, chunk, rl, re);
        }
        C->prev_ov_n = 0;
    }
    if (!C->promo_async) {
        memcpy(C->promo_n, n, sizeof(n));
        C->promo_pending = n[2] > 0;
        return true;
    }
    (void)n_new3;
    // async: overrides for the next token, then the copies on the I/O queue
    uint64_t *tab = (uint64_t *)[C->xtab contents];
    for (uint32_t i = 0; i < n_ov; i++) {
        tab[(size_t)ov_l[i] * 256 + ov_e[i]] = ov_a[i];
        C->prev_ov_l[i] = ov_l[i];
        C->prev_ov_e[i] = ov_e[i];
    }
    C->prev_ov_n = n_ov;
    const uint64_t sq = C->dma_seq++;
    const uint32_t j = (uint32_t)(sq & 1);
    memcpy([C->ents3[j] contents], E + 2 * ML_PROMO_MAX, n[2] * sizeof(ml_copy_ent));
    C->n3[j] = n[2];
    C->wait3[j] = 2 * sq + 2;
    C->fills_last = n_bf > 0;
    C->n_pin3 = 0;
    const uint64_t arena0 = S->arena.gpuAddress;
    for (uint32_t i = 0; i < n[2]; i++) {
        const uint64_t off = E[2 * ML_PROMO_MAX + i].dst - arena0;
        for (uint32_t c = 0; c < S->n_cls; c++) {
            const uint64_t lo = S->cls[c].base, hi = lo + (uint64_t)S->cls[c].n_slots * S->cls[c].slot_bytes;
            if (off >= lo && off < hi && S->cls[c].slot_bytes > 0) {
                C->pin3[C->n_pin3][0] = c;
                C->pin3[C->n_pin3++][1] = (uint32_t)((off - lo) / S->cls[c].slot_bytes);
            }
        }
    }
    id<MTLCommandBuffer> cb = [C->q_io commandBuffer];
    if (n_bf > 0) {
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (uint32_t i = 0; i < n_bf; i++)
            [be copyFromBuffer:S->host_chunks[bf[i].chunk] sourceOffset:(NSUInteger)bf[i].host_off
                      toBuffer:C->promo_temp destinationOffset:(NSUInteger)bf[i].other_off size:(NSUInteger)bf[i].bytes];
        [be endEncoding];
    }
    [cb encodeSignalEvent:C->dma_ev value:2 * sq + 1];
    if (n_bw > 0) {
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (uint32_t i = 0; i < n_bw; i++)
            [be copyFromBuffer:S->arena sourceOffset:(NSUInteger)bw[i].other_off
                      toBuffer:S->host_chunks[bw[i].chunk] destinationOffset:(NSUInteger)bw[i].host_off
                          size:(NSUInteger)bw[i].bytes];
        [be endEncoding];
    }
    [cb encodeSignalEvent:C->dma_ev value:2 * sq + 2];
    // the writebacks into the host chunks would hold a draft command buffer
    // that reads the MTP experts from those chunks (hazard tracking) for the
    // length of the copies: with io_defer the draft commits first
    if (C->io_defer) C->io_cb = cb;
    else [cb commit];
    return true;
}
static void ml_io_flush(ml_ctx *C) {
    if (C->io_cb != nil) {
        [C->io_cb commit];
        C->io_cb = nil;
    }
}

// async: at a token's start, the slot fills of the plan before last (their
// writebacks ran during the previous token), after waiting for them and for
// the last plan's host reads. Encoded on a fresh cb before any compute.
static uint64_t ml_promo_wait_value(const ml_ctx *C) {
    const uint64_t N = C->dma_seq;
    if (N >= 1 && C->fills_last) return 2 * (N - 1) + 1;
    if (N >= 2) return 2 * (N - 2) + 2;
    return 0;
}

static void ml_promo_fill_encode(ml_ctx *C, ml_store *S, id<MTLComputeCommandEncoder> enc, uint64_t list_seq) {
    const uint32_t j = (uint32_t)(list_seq & 1);
    if (C->n3[j] == 0) return;
    [enc useResource:S->arena usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [enc useResource:C->promo_temp usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    const uint32_t nblk = (S->max_rec + 65535) / 65536;
    [enc setComputePipelineState:C->cpl];
    [enc setBuffer:C->ents3[j] offset:0 atIndex:0];
    [enc setBytes:&nblk length:sizeof(nblk) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)C->n3[j] * nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    C->n3[j] = 0;
}

static void ml_promo_encode(ml_ctx *C, ml_store *S, id<MTLComputeCommandEncoder> enc) {
    if (!C->promo_pending) return;
    [enc useResource:S->arena usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [enc useResource:C->promo_temp usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    uint64_t mask = 0;
    for (uint32_t c = 0; c < S->n_cls; c++) mask |= C->cls_chunks[c];
    for (uint32_t c = 0; c < S->n_host_chunks; c++) {
        if (mask & (1ull << c)) {
            [enc useResource:S->host_chunks[c] usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
    }
    const uint32_t nblk = (S->max_rec + 65535) / 65536;
    for (int ph = 0; ph < 3; ph++) {
        if (C->promo_n[ph] == 0) continue;
        [enc setComputePipelineState:C->cpl];
        [enc setBuffer:C->promo_ents offset:(NSUInteger)ph * ML_PROMO_MAX * sizeof(ml_copy_ent) atIndex:0];
        [enc setBytes:&nblk length:sizeof(nblk) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)C->promo_n[ph] * nblk, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    C->promo_pending = false;
}

// mach_absolute_time in seconds: the timebase of GPUStartTime/GPUEndTime.
static double mt_s(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

// Every layer of attention-select-all at pos, and every layer on the store.
static bool ml_onecb_ok(const ml_ctx *C, const ml_layer *LS, uint32_t pos) {
    for (uint32_t il = 0; il < C->h->n_layer; il++) {
        if (LS[il].store == NULL) return false;
        if (!C->h->is_recr[il] && !C->dsel_on && !ml_attn_selects_all(C->h, il, pos)) return false;
    }
    return true;
}

// The second token of a speculative pair: the draft at pos+1, run in the same
// command buffer as the first, layer by layer. Own residual, PLE rows,
// indexer row and logits; the recurrent state after the first token is kept
// in the layer's *_bak buffers for a rollback on rejection.
typedef struct {
    uint32_t token;
    ml_act *A2;                      // its activations (res = its residual)
    id<MTLBuffer> idx_last, logits;
} ml_tok2;

// Index of the first largest value.
static uint32_t ml_argmax(const float *x, uint32_t n) {
    float m = x[0];
    uint32_t best = 0;
    for (uint32_t b = 0; b < n; b += 1024) {
        const uint32_t e = b + 1024 < n ? b + 1024 : n;
        uint32_t i = b;
        __m128 a[4] = { _mm_set1_ps(x[b]), _mm_set1_ps(x[b]), _mm_set1_ps(x[b]), _mm_set1_ps(x[b]) };
        for (; i + 16 <= e; i += 16)
            for (int q = 0; q < 4; q++) a[q] = _mm_max_ps(a[q], _mm_loadu_ps(x + i + 4 * q));
        float w[4], v = x[b];
        _mm_storeu_ps(w, _mm_max_ps(_mm_max_ps(a[0], a[1]), _mm_max_ps(a[2], a[3])));
        for (int q = 0; q < 4; q++) v = w[q] > v ? w[q] : v;
        for (; i < e; i++) v = x[i] > v ? x[i] : v;
        if (v > m) {
            m = v;
            for (best = b; x[best] != v; best++) {}
        }
    }
    return best;
}

// A plain decode token's command buffers (one per run of layers of one expert
// size class), encoded but not committed. Nothing in them depends on the token
// itself: its embedding (res) and PLE rows are written to shared buffers just
// before the commit, and the expert addresses are read from xtab when the GPU
// gets there. So the next token is built while the current one runs.
// Buffers of one token. A queue has 64 that are not finished and waits for ever when
// a thread asks for more: this token's, the next one's and a second run's must fit.
#define ML_PRE_CBS 28
#define ML_PRE_PIECES 24   // past this many no more pieces (ml_ram_piece), a size change still starts one
typedef struct ml_prebuilt {
    bool valid;
    bool has_fill;
    uint32_t fill_j;
    uint32_t pos, n;
    id<MTLCommandBuffer> cb[ML_PRE_CBS];
    uint32_t first[ML_PRE_CBS + 1];   // a buffer's first layer; the last entry: where the buffers end
} ml_prebuilt;

// Layers a decode submission has while experts stay on the SSD, 0: any number. Most
// tokens use one that is missing, and what ran after it runs again: ml_ram_steps
// finds out after every few layers. SG_RAM_PIECE=n.
static uint32_t ml_ram_piece(void) {
    static int env = -2;
    if (env == -2) env = getenv("SG_RAM_PIECE") != NULL ? atoi(getenv("SG_RAM_PIECE")) : -1;
    if (g_ram.base == 0) return 0;
    if (env >= 0) return (uint32_t)env;
    // Few chunks on SSD (<= 6): optimistic whole-token avoids 15-19 serialized CB waits/token.
    return g_ram.n_gone > 6 ? 3 : 0;
}

static bool ml_ram_keep_init(ml_ctx *C, ml_layer_state *ST) {
    const sg_hparams *h = C->h;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        ml_layer_state *t = &ST[il];
        if (!h->is_recr[il] || t->conv_bak != nil) continue;
        t->conv_bak = ml_alloc_state(C, t->conv_state.length / 4);
        t->ssm_bak = ml_alloc_state(C, t->ssm_state.length / 4);
        if (t->ple_hist != nil) t->ple_bak = ml_alloc_state(C, t->ple_hist.length / 4);
        if (t->conv_bak == nil || t->ssm_bak == nil || (t->ple_hist != nil && t->ple_bak == nil)) return false;
    }
    if (g_ram.res == nil) {
        g_ram.res = ml_alloc_private(C->dev, (size_t)h->n_layer * h->n_hc * h->n_embd * 4);
    }
    return g_ram.res != nil;
}

// Layer il's input and state: kept (back = false), or the state brought back
// and, for the first layer of the second run (first), the input too.
static void ml_ram_keep(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer_state *t, ml_act *A, uint32_t il, bool back, bool first) {
    const sg_hparams *h = C->h;
    const uint32_t nr = h->n_hc * h->n_embd;
    const NSUInteger at = (NSUInteger)il * nr * sizeof(float);
    if (first) ml_vcopy_enc(enc, C, g_ram.res, at, A->res, 0, nr);
    else ml_vcopy_enc(enc, C, A->res, 0, g_ram.res, at, nr);
    if (!h->is_recr[il]) return;
    const uint32_t n[3] = { 3 * h->ssm_conv_dim, h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state, (h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out };
    id<MTLBuffer> a[3] = { t->conv_state, t->ssm_state, t->ple_hist }, b[3] = { t->conv_bak, t->ssm_bak, t->ple_bak };
    for (int i = 0; i < 3; i++) {
        if (i == 1 && !back && C->gdn_bak != nil) continue;   // fused into gdn_delta_step_sg4_bak
        if (a[i] != nil) ml_vcopy_enc(enc, C, back ? b[i] : a[i], 0, back ? a[i] : b[i], 0, n[i]);
    }
}

// ahead = 1: for the token after the one now running (its promotion plan, the
// temp half and the copies to wait for are those of one step later).
// With host chunks missing the buffers also keep what a second run needs: each
// layer's input and the recurrent state before it. again: that run, from layer
// `from` on. Layers from `to` on are left out.
static bool ml_onecb_build(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A,
                           uint32_t pos, id<MTLBuffer> idx_last, ml_out_head *H, uint32_t ahead,
                           ml_prebuilt *P, uint32_t from, uint32_t to, bool again) {
    const sg_hparams *h = C->h;
    const uint32_t k = h->n_expert_used;
    id<MTLBuffer> ti = A->topk_i, tp = A->topk_p;
    const uint64_t seq = C->dma_seq + ahead;   // plans committed when this token starts
    P->valid = false;
    P->has_fill = false;
    P->fill_j = 0;
    P->n = 0;
    P->pos = pos;
    const bool keep = g_ram.n_gone > 0;
    const uint32_t piece = ml_ram_piece();
    if (keep && !ml_ram_keep_init(C, ST)) return false;
    C->tok += ahead;
    C->ple_defer = true;
    A->topk_i = C->route_i;
    A->topk_p = C->route_p;
    C->pair_routes = false;
    bool ok = true;
    id<MTLComputeCommandEncoder> enc = nil;
    for (uint32_t il = from; il < to && ok; il++) {
        if (il == from || C->sub_new[il] || (piece > 0 && il % piece == 0 && P->n < ML_PRE_PIECES)) {
            if (P->n == ML_PRE_CBS) { ok = false; break; }
            [enc endEncoding];
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            if (il == from && seq >= 2) [cb encodeWaitForEvent:C->dma_ev value:2 * (seq - 2) + 2];
            enc = [cb computeCommandEncoder];
            [enc useResource:S->arena usage:MTLResourceUsageRead];
            const uint64_t mask = C->sub_mask[il];
            for (uint32_t c = 0; c < S->n_host_chunks; c++)
                if (mask & (1ull << c)) [enc useResource:S->host_chunks[c] usage:MTLResourceUsageRead];
            [enc useResource:C->promo_temp usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            P->first[P->n] = il;
            P->cb[P->n++] = cb;
            if (il == from && seq >= 2) {
                const uint32_t j = (uint32_t)((seq - 2) & 1), n3 = C->n3[j];
                if (n3 > 0) {
                    ml_promo_fill_encode(C, S, enc, seq - 2);
                    C->n3[j] = n3;   // cleared only once P->cb is actually committed
                    P->has_fill = true;
                    P->fill_j = j;
                }
            }
        }
        ml_layer *L = &LS[il];
        if (keep) ml_ram_keep(enc, C, &ST[il], A, il, again, again && il == from);
        ml_state_use(A, &ST[il], !h->is_recr[il]);
        if (!h->is_recr[il] && ST[il].kv_dev != nil) {
            A->kv = ST[il].kv_dev;
            A->vv = ST[il].vv_dev;
            A->kv_fmt = ST[il].kv_dev_fmt;
            A->pool_dev = C->dsel_on ? ST[il].pool_dev : nil;
        }
        A->topk_off = (NSUInteger)il * k * sizeof(uint32_t);
        A->ssm_bak = (keep && !again && C->gdn_bak != nil && h->is_recr[il]) ? ST[il].ssm_bak : nil;
        if (L->is_recr) ok = ml_mix_ssm_encode(enc, C, L, A, 0, NULL, true);
        else ml_attn_encode_gpu(enc, C, L, A, pos, idx_last);
        A->ssm_bak = nil;
        if (ok) ml_ffn_encode_x(C, enc, L, A, 0);
    }
    P->first[P->n] = to;
    if (ok && H != NULL && to == h->n_layer) {
        ml_hc_final(enc, C, H, A);
        ml_mv_fast(C, enc, &H->lm_head, A->mixed, 0, H->logits, 0);
    }
    [enc endEncoding];
    A->topk_i = ti;
    A->topk_p = tp;
    A->topk_off = 0;
    C->ple_defer = false;
    C->tok -= ahead;
    P->valid = ok;
    return ok;
}

// ---- decode with host chunks missing ----------------------------------------
// The GPU picks a token's experts itself, halfway through, and cannot wait for
// the SSD. So the missing chunks hold the records that are used least, their
// addresses point at some other expert, and when a token turns out to have
// used one, the record is read into the place of another little used one and
// the token runs again from that layer on, with the layer's input and the
// recurrent states kept by the first run. K/V rows and everything else a token
// writes are simply written again.

static double ml_ram_score(const ml_store *S, uint32_t i) {
    return g_ram.stamp[i] > 0 ? 1e12 + g_ram.stamp[i] : S->pfreq[i];
}

// Moves the least used records into the missing chunks and those marked in
// `leave`, the others out of them. The GPU must not use any host chunk.
static bool ml_ram_sort(ml_ctx *C, ml_store *S, const bool *leave) {
    typedef struct { double f; uint32_t i; bool out; } ent;
    const uint32_t ne = C->h->n_expert, total = S->n_load * ne;
    ent *v = malloc(total * sizeof(*v));
    uint32_t *in = malloc(total * sizeof(*in));
    const uint8_t **src = malloc(total * sizeof(*src));
    uint32_t n_in = 0;
    if (v == NULL || in == NULL || src == NULL) { free(v); free(in); free(src); return false; }
    for (uint32_t c = 0; c < S->n_cls; c++) {
        uint32_t n = 0, n_out = 0;
        for (uint32_t i = 0; i < total; i++) {
            const uint32_t ch = (uint32_t)(S->loc[i].host_off / ML_HOST_CHUNK);
            if (S->loc[i].tier != 0 || S->cls_of_layer[i / ne] != c || (!g_ram.gone[ch] && S->host_wired[ch] == NULL)) continue;
            v[n++] = (ent){ ml_ram_score(S, i), i, g_ram.gone[ch] || leave[ch] };
            n_out += v[n - 1].out;
        }
        qsort_b(v, n, sizeof(*v), ^int(const void *a, const void *b) {
            const ent *x = a, *y = b;
            return x->f != y->f ? (x->f < y->f ? -1 : 1) : (int)y->out - (int)x->out;
        });
        // v[0, n_out) belongs outside; each one that is inside trades places
        for (uint32_t p = 0, q = n_out; p < n_out; p++) {
            if (v[p].out) continue;
            while (!v[q].out) q++;
            ml_loc *cold = &S->loc[v[p].i], *hot = &S->loc[v[q].i];
            const uint64_t o = hot->host_off;
            src[n_in] = g_ram.gone[o / ML_HOST_CHUNK] ? NULL : ml_host_ptr(S, o);
            in[n_in++] = v[q].i;
            hot->host_off = cold->host_off;
            cold->host_off = o;
            q++;
        }
    }
    __block _Atomic bool ok = true;
    sg_cpu_apply_io(SG_CPU_PHASE_DECODE, n_in, ^(size_t j) {
        uint8_t *to = ml_host_ptr(S, S->loc[in[j]].host_off);
        if (src[j] != NULL) memcpy(to, src[j], S->cls[S->cls_of_layer[in[j] / ne]].slot_bytes);
        else if (!ml_rec_read(C, in[j] / ne, in[j] % ne, to)) ok = false;
    });
    free(v); free(in); free(src);
    return ok;
}

// The copies of the last plans have landed: host records may be moved.
static bool ml_ram_io_done(const ml_ctx *C) {
    return C->dma_seq == 0 || ml_ev_wait(C->dma_ev, 2 * (C->dma_seq - 1) + 2, now_s() + 10.0);
}

// Between two tokens with nothing encoded ahead: exactly `want` chunks missing.
static bool ml_ram_set(ml_ctx *C, ml_store *S, uint32_t want) {
    const uint32_t was = g_ram.n_gone;
    const double t0 = now_s();
    if (want < g_ram.base) want = g_ram.base;
    if (!ml_ram_io_done(C)) return false;
    bool leave[ML_MAX_CHUNKS] = { false };
    uint32_t n = 0;
    for (int32_t c; was + n < want && (c = ml_ram_pick(C, S, leave)) >= 0; n++) leave[c] = true;
    if (n > 0) {
        if (g_ram.files == NULL && (g_ram.files = sg_stream_open(C->m->g, false)) == NULL) return true;   // keep them all
        if (!ml_ram_sort(C, S, leave)) return false;
        for (uint32_t c = 0; c < S->n_host_chunks; c++) if (leave[c]) ml_ram_drop(S, c);
    }
    for (uint32_t c = 0; c < S->n_host_chunks && g_ram.n_gone > want; c++) if (g_ram.gone[c] && !ml_ram_back(C, S, c)) break;
    // Host records only: a record on its way into VRAM keeps the address ml_promo_plan gave it.
    uint64_t *tab = (uint64_t *)[C->xtab contents], chunk[ML_MAX_CHUNKS] = { 0 };
    for (uint32_t c = 0; c < S->n_host_chunks; c++) chunk[c] = S->host_chunks[c].gpuAddress;
    memset(C->cls_chunks, 0, sizeof(C->cls_chunks));
    for (uint32_t i = 0; i < S->n_load * C->h->n_expert; i++) {
        if (S->loc[i].tier != 0) continue;
        const uint32_t il = i / SG_EXPERT_STRIDE;
        const uint32_t c = S->cls_of_layer[il], ch = (uint32_t)(S->loc[i].host_off / ML_HOST_CHUNK);
        tab[i] = chunk[ch] != 0 ? chunk[ch] + S->loc[i].host_off % ML_HOST_CHUNK : S->arena.gpuAddress + S->cls[c].base;
        if (chunk[ch] != 0 && il < C->h->n_layer) C->cls_chunks[c] |= 1ull << ch;
    }
    ml_sub_plan(C, S);
    printf("\nram: decode without %u of %u host chunks (was %u), %.2f s\n", g_ram.n_gone, S->n_host_chunks, was, now_s() - t0);
    fflush(stdout);
    return true;
}

// Before a decode token. A change is announced one token ahead, which then
// encodes nothing for the token after it (*pre_next).
static bool ml_ram_decode(ml_ctx *C, ml_store *S, bool *pre_next) {
    static int fixed, on = -1;
    static double chunk_pct, t_check;
    static uint32_t full = UINT32_MAX;   // nothing more to give at this many: do not ask again
    if (on < 0) {
        on = ml_ram_env(S, &fixed, &chunk_pct);
        g_ram.want = g_ram.n_gone;
    }
    if (!on || !g_ram.dec) return true;
    const uint32_t least = ml_ram_floor(S);
    if (g_ram.want < least) g_ram.want = least;
    if (g_ram.want != g_ram.n_gone && (C->pre == NULL || !C->pre->valid)) {
        const uint32_t was = g_ram.n_gone;
        if (!ml_ram_set(C, S, g_ram.want)) return false;
        full = g_ram.want > was && g_ram.n_gone == was ? was : UINT32_MAX;
        g_ram.want = g_ram.n_gone;
        t_check = now_s();
    }
    if (now_s() - t_check < 0.5) return true;
    t_check = now_s();
    int avail, level;
    uint32_t want = ml_ram_want(chunk_pct, true, fixed, &avail, &level);
    if (want > ML_RAM_DEC_MAX) want = ML_RAM_DEC_MAX;
    if (want < least) want = least;
    // one at a time on the way back: each stops the text for a moment
    if (want < g_ram.n_gone) want = g_ram.n_gone - 1;
    if (want > g_ram.n_gone && g_ram.n_gone == full) return true;
    g_ram.want = want;
    if (want != g_ram.n_gone) *pre_next = false;
    return true;
}

// After layers a to b - 1 of a token ran: 0 it used only records that were there, 1 the missing
// ones are loaded now and it must run again from layer *from, -1 failed. The layers past the
// first miss were routed from a wrong input, which mostly picks the same
// experts: they are loaded too, to run again once and not once per miss.
static int ml_ram_redo(ml_ctx *C, ml_store *S, uint32_t a, uint32_t b, uint32_t *from) {
    const uint32_t k = C->h->n_expert_used, ne = C->h->n_expert, total = S->n_load * ne;
    const uint32_t *ri = (const uint32_t *)[C->route_i contents];
    uint32_t miss[SG_MAX_LAYERS * 8], n = 0;
    for (uint32_t il = a; il < b; il++)
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t e = ri[(size_t)il * k + j], i = il * ne + e;
            if (e >= ne) return -1;
            g_ram.stamp[i] = g_ram.tok;
            if (S->loc[i].tier == 0 && g_ram.gone[S->loc[i].host_off / ML_HOST_CHUNK]) miss[n++] = i;
        }
    if (n == 0) return 0;
    *from = miss[0] / ne;
    if (!ml_ram_io_done(C)) return -1;
    uint64_t *tab = (uint64_t *)[C->xtab contents];
    for (uint32_t q = 0; q < n; q++) {
        const uint32_t c = S->cls_of_layer[miss[q] / ne];
        int32_t v = -1;
        double fv = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (S->cls_of_layer[i / ne] != c) { i += ne - 1 - i % ne; continue; }
            if (S->loc[i].tier != 0 || g_ram.stamp[i] == g_ram.tok || S->host_wired[S->loc[i].host_off / ML_HOST_CHUNK] == NULL) continue;
            const double f = ml_ram_score(S, i);
            if (v < 0 || f < fv) { v = (int32_t)i; fv = f; }
        }
        if (v < 0) { fprintf(stderr, "ram: no room for a record of class %u\n", c); return -1; }
        const uint64_t o = S->loc[miss[q]].host_off, to = S->loc[v].host_off;
        S->loc[miss[q]].host_off = to;
        S->loc[v].host_off = o;
        tab[miss[q]] = S->host_chunks[to / ML_HOST_CHUNK].gpuAddress + to % ML_HOST_CHUNK;
        tab[v] = S->arena.gpuAddress + S->cls[c].base;
    }
    __block _Atomic bool ok = true;
    const uint32_t *m = miss;
    sg_cpu_apply_io(SG_CPU_PHASE_DECODE, n, ^(size_t q) {
        if (!ml_rec_read(C, m[q] / ne, m[q] % ne, ml_host_ptr(S, S->loc[m[q]].host_off))) ok = false;
    });
    g_ram.n_load += n;
    return ok ? 1 : -1;
}

// Speculative-pair version of ml_ram_redo: checks route_i (and route_i2 when check_t2 is true)
// for missing experts in unmapped host chunks, sets `*from` to the first missing layer,
// swaps them into resident host slots and reads from SSD.
static int ml_spec_redo(ml_ctx *C, ml_store *S, bool check_t2, bool first_scan, uint32_t *from) {
    const uint32_t k = C->h->n_expert_used, ne = C->h->n_expert, total = C->h->n_layer * ne;
    const uint32_t *r1 = (const uint32_t *)[C->route_i contents];
    const uint32_t *r2 = check_t2 ? (const uint32_t *)[C->route_i2 contents] : NULL;
    uint32_t miss[SG_MAX_LAYERS * 16], n = 0;
    g_ram.tok++;
    if (first_scan) g_ram.n_hole++;
    for (uint32_t il = 0; il < C->h->n_layer; il++) {
        for (int s = 0; s < (r2 != NULL ? 2 : 1); s++) {
            const uint32_t *ri = s ? r2 : r1;
            for (uint32_t j = 0; j < k; j++) {
                const uint32_t e = ri[(size_t)il * k + j], i = il * ne + e;
                if (e >= ne) return -1;
                const bool fresh = g_ram.stamp[i] != g_ram.tok;
                g_ram.stamp[i] = g_ram.tok;
                if (fresh && S->loc[i].tier == 0 && g_ram.gone[S->loc[i].host_off / ML_HOST_CHUNK]) miss[n++] = i;
            }
        }
    }
    if (n == 0) return 0;
    *from = miss[0] / ne;
    ml_io_flush(C);
    if (!ml_ram_io_done(C)) return -1;
    if (g_ram.files == NULL && (g_ram.files = sg_stream_open(C->m->g, false)) == NULL) return -1;
    uint64_t *tab = (uint64_t *)[C->xtab contents];
    for (uint32_t q = 0; q < n; q++) {
        const uint32_t c = S->cls_of_layer[miss[q] / ne];
        int32_t v = -1;
        double fv = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (S->cls_of_layer[i / ne] != c) { i += ne - 1 - i % ne; continue; }
            const uint32_t ch = (uint32_t)(S->loc[i].host_off / ML_HOST_CHUNK);
            if (S->loc[i].tier != 0 || g_ram.stamp[i] == g_ram.tok || S->host_wired[ch] == NULL || (g_ram.pin_mask & (1ull << ch))) continue;
            const double f = ml_ram_score(S, i);
            if (v < 0 || f < fv) { v = (int32_t)i; fv = f; }
        }
        if (v < 0) { fprintf(stderr, "ram: no room for a record of class %u\n", c); return -1; }
        const uint64_t o = S->loc[miss[q]].host_off, to = S->loc[v].host_off;
        S->loc[miss[q]].host_off = to;
        S->loc[v].host_off = o;
        tab[miss[q]] = S->host_chunks[to / ML_HOST_CHUNK].gpuAddress + to % ML_HOST_CHUNK;
        tab[v] = S->arena.gpuAddress + S->cls[c].base;
    }
    __block _Atomic bool ok = true;
    const uint32_t *m = miss;
    sg_cpu_apply_io(SG_CPU_PHASE_DECODE, n, ^(size_t q) {
        if (!ml_rec_read(C, m[q] / ne, m[q] % ne, ml_host_ptr(S, S->loc[m[q]].host_off))) ok = false;
    });
    g_ram.n_load += n;
    return ok ? 1 : -1;
}

// A token's buffers one after the other: the next one starts when its experts were all there.
// If not, the missing ones are read and the buffer's layers run again from the first of them on.
static bool ml_ram_steps(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, uint32_t pos,
                         id<MTLBuffer> idx_last, ml_out_head *H, id<MTLCommandBuffer> __strong *cbs, double *t_commit,
                         uint32_t n, const uint32_t *first) {
    static ml_prebuilt R;
    g_ram.tok++;
    g_ram.n_hole++;
    for (uint32_t i = 0; i < n; i++) {
        if (i > 0) { t_commit[i] = mt_s(); [cbs[i] commit]; }
        [cbs[i] waitUntilCompleted];
        if (cbs[i].status == MTLCommandBufferStatusError) {
            fprintf(stderr, "onecb: token at pos %u failed in cb %u of %u: %s\n", pos, i, n, [[cbs[i].error description] UTF8String]);
            return false;
        }
        const double t = now_s();
        uint32_t from = 0;
        int again;
        bool any = false;
        while ((again = ml_ram_redo(C, S, first[i], first[i + 1], &from)) == 1) {
            if (!ml_onecb_build(C, S, LS, ST, A, pos, idx_last, H, 0, &R, from, first[i + 1], true)) return false;
            if (R.has_fill) { C->n3[R.fill_j] = 0; R.has_fill = false; }
            for (uint32_t j = 0; j < R.n; j++) [R.cb[j] commit];
            [R.cb[R.n - 1] waitUntilCompleted];
            for (uint32_t j = 0; j < R.n; j++) {
                if (R.cb[j].status == MTLCommandBufferStatusError) again = -1;
                C->prof_gpu_mix += R.cb[j].GPUEndTime - R.cb[j].GPUStartTime;
                R.cb[j] = nil;
            }
            if (again < 0) break;
            g_ram.n_redo++;
            any = true;
        }
        if (again < 0) { fprintf(stderr, "onecb: reading missing experts failed at pos %u\n", pos); return false; }
        if (any) g_ram.t_redo += now_s() - t;
    }
    return true;
}

// One decode position (or two, with t2), all layers, one command buffer, one wait.
static bool ml_token_onecb(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A,
                           uint32_t token, uint32_t pos, int64_t *prev_tok, id<MTLBuffer> idx_last,
                           ml_out_head *H, const ml_tok2 *tk2) {
    const sg_hparams *h = C->h;
    const uint32_t k = h->n_expert_used, idx_dim = h->indexer_head_size;
    sg_cpu_set_phase(SG_CPU_PHASE_DECODE, pos + 1, 1);
    id<MTLBuffer> ti = A->topk_i, tp = A->topk_p;
    ml_io_flush(C);
    const double t0 = now_s();
    // SG_PREBUILD=0: build every token's buffers after the previous token
    static int prebuild = -1;
    if (prebuild < 0) {
        prebuild = (getenv("SG_PREBUILD") == NULL || atoi(getenv("SG_PREBUILD")) != 0) &&
                   getenv("SG_ONECB_SPLIT") == NULL && getenv("SG_ONECB_CHUNKS") == NULL &&
                   getenv("SG_PROMO_TIME") == NULL && getenv("SG_CAPTURE_VERIFY") == NULL;
    }
    const bool plain = prebuild && tk2 == NULL && C->promo_async && C->capture && !C->cpu_par &&
                       C->pred_stat == 0 && !C->fills_last;
    // diagnostics: SG_ONECB_SPLIT=n commits (without waiting) every n layers;
    // SG_ONECB_CHUNKS=c makes only the first c host chunks resident
    static int split = -1, max_chunks = -1;
    if (split < 0) {
        split = getenv("SG_ONECB_SPLIT") ? atoi(getenv("SG_ONECB_SPLIT")) : 0;
        max_chunks = getenv("SG_ONECB_CHUNKS") ? atoi(getenv("SG_ONECB_CHUNKS")) : ML_MAX_CHUNKS;
    }
    id<MTLCommandBuffer> cbs[SG_MAX_LAYERS + 1];
    double t_commit[SG_MAX_LAYERS + 1];
    uint32_t n_cbs = 0;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    void (^open_cb)(void) = ^{};
    (void)open_cb;
#define ONECB_ENC() do { \
        enc = [cb computeCommandEncoder]; \
        [enc useResource:S->arena usage:MTLResourceUsageRead]; \
        for (uint32_t c_ = 0; c_ < S->n_host_chunks && (int)c_ < max_chunks; c_++) \
            if (mask & (1ull << c_)) [enc useResource:S->host_chunks[c_] usage:MTLResourceUsageRead]; \
        if (C->capture) [enc useResource:C->promo_temp usage:MTLResourceUsageRead | MTLResourceUsageWrite]; \
    } while (0)
#define ONECB_OPEN() do { \
        cb = [C->queue commandBuffer]; \
        enc = [cb computeCommandEncoder]; \
        [enc useResource:S->arena usage:MTLResourceUsageRead]; \
        for (uint32_t c_ = 0; c_ < S->n_host_chunks && (int)c_ < max_chunks; c_++) \
            if (mask & (1ull << c_)) [enc useResource:S->host_chunks[c_] usage:MTLResourceUsageRead]; \
        if (C->capture) [enc useResource:C->promo_temp usage:MTLResourceUsageRead | MTLResourceUsageWrite]; \
        cbs[n_cbs++] = cb; \
    } while (0)
    uint64_t mask = C->sub_mask[0];
    bool ok = true;
    double t1;
    id<MTLCommandBuffer> pcb = nil;
    dispatch_group_t cpu_grp = NULL;
    __block bool cpu_ok = true;
    const uint64_t ev0 = C->ev_base;
    bool steps = false;
    uint32_t first[ML_PRE_CBS + 1];
    if (g_ram.n_gone > 0 && !plain && tk2 == NULL) { fprintf(stderr, "onecb: host chunks missing on a path that needs them\n"); return false; }
    int64_t spec_prev[8];
    const bool spec_keep = !plain && tk2 != NULL && g_ram.n_gone > 0;
    if (spec_keep) {
        memcpy(spec_prev, prev_tok, sizeof(spec_prev));
        if (g_ram.res == nil) g_ram.res = ml_alloc_private(C->dev, (size_t)h->n_layer * h->n_embd_out * sizeof(float));
        if (g_ram.res2 == nil) g_ram.res2 = ml_alloc_private(C->dev, (size_t)h->n_layer * h->n_embd_out * sizeof(float));
        if (g_ram.res == nil || g_ram.res2 == nil) return false;
        for (uint32_t il = 0; il < h->n_layer; il++) {
            if (!h->is_recr[il] || ST[il].conv_bak0 != nil) continue;
            ST[il].conv_bak0 = ml_alloc_state(C, ST[il].conv_state.length / 4);
            ST[il].ssm_bak0 = ml_alloc_state(C, ST[il].ssm_state.length / 4);
            if (ST[il].ple_hist != nil) ST[il].ple_bak0 = ml_alloc_state(C, ST[il].ple_hist.length / 4);
            if (ST[il].conv_bak0 == nil || ST[il].ssm_bak0 == nil || (ST[il].ple_hist != nil && ST[il].ple_bak0 == nil)) return false;
        }
    }
    bool spec_retry_pass = false;
    uint32_t spec_from = 0;
    double spec_t_redo0 = 0.0, t_enc_start = t0;
    if (plain) {
        if (C->pre == NULL) C->pre = calloc(1, sizeof(ml_prebuilt));
        ml_prebuilt *P = C->pre;
        if (P == NULL) return false;
        if (!P->valid || P->pos != pos) ok = ml_onecb_build(C, S, LS, ST, A, pos, idx_last, H, 0, P, 0, h->n_layer, false);
        if (ok && h->has_ple) ok = ml_ple_host(C, &LS[h->ple_layer], A, token, prev_tok);
        if (!ok) return false;
        steps = g_ram.n_gone > 0 && ml_ram_piece() > 0;
        memcpy(first, P->first, sizeof(first));
        for (uint32_t i = 0; i < P->n; i++) {
            cbs[n_cbs] = P->cb[i];
            t_commit[n_cbs++] = mt_s();
            if (i == 0 || !steps) [P->cb[i] commit];
            P->cb[i] = nil;
        }
        if (P->has_fill) {
            C->n3[P->fill_j] = 0;
            P->has_fill = false;
        }
        P->valid = false;
        cb = cbs[n_cbs - 1];
        t1 = now_s();
        if (C->pre_next && pos + 1 < g_ctx && ml_onecb_ok(C, LS, pos + 1) &&
            !ml_onecb_build(C, S, LS, ST, A, pos + 1, idx_last, H, 1, P, 0, h->n_layer, false)) return false;
    } else {
    // the CPU worker: per layer, wait for the router, compute its share of
    // the cold experts, release the GPU. Runs while this thread encodes.
    if (C->cpu_par && C->cpu_admit) {
        // the CPU takes the misses the planner will not promote: not hotter
        // than the coldest resident of their class (LFU admission, SG_COLD=1);
        // the GPU keeps the ones that will be, so their capture feeds the swap
        uint32_t fmin[ML_MAX_CLS];
        for (uint32_t c = 0; c < S->n_cls; c++) {
            fmin[c] = UINT32_MAX;
            for (uint32_t i = 0; i < S->cls[c].n_slots && S->slots[c] != NULL; i++) {
                const ml_slot *sl = &S->slots[c][i];
                if (!sl->valid) continue;
                const uint32_t f = ml_freq_of(S, sl->own);
                if (f < fmin[c]) fmin[c] = f;
            }
        }
        uint8_t *pref = (uint8_t *)[C->cpu_pref contents];
        for (uint32_t il = 0; il < h->n_layer; il++) {
            const uint32_t c = S->cls_of_layer[il];
            for (uint32_t e = 0; e < h->n_expert; e++) {
                const uint32_t f = S->freq != NULL ? S->freq[sg_expert_index(il, e)] : 0;
                pref[sg_expert_index(il, e)] = S->cold_on && f + 1 <= fmin[c];
            }
        }
    }
    if (C->cpu_par) {
        cpu_grp = dispatch_group_create();
        const float *xh = (const float *)[A->mixed contents];
        const uint32_t *rih = (const uint32_t *)[C->route_i contents];
        dispatch_group_async(cpu_grp, C->cpu_q, ^{
            for (uint32_t il = 0; il < h->n_layer; il++) {
                const double tw = mt_s();
                if (!ml_ev_wait(C->cpu_ev, ev0 + 2 * il + 1, now_s() + 5.0)) {
                    cpu_ok = false;
                    break;
                }
                const double tb = mt_s();
                C->cpu_wait += tb - tw;
                if (cpu_ok && !ml_cpu_layer(C, S, &LS[il], xh, rih + (size_t)il * k)) cpu_ok = false;
                C->cpu_busy += mt_s() - tb;
                C->cpu_ev.signaledValue = ev0 + 2 * il + 2;
            }
            if (!cpu_ok) C->cpu_ev.signaledValue = ev0 + 2 * h->n_layer + 2;   // never leave the GPU waiting
        });
    }
    static int promo_t = -1;
    if (promo_t < 0) promo_t = getenv("SG_PROMO_TIME") != NULL;
    if (promo_t && C->promo_pending) {
        // timing: the swaps in a buffer of their own
        pcb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
        ml_promo_encode(C, S, penc);
        [penc endEncoding];
        [pcb commit];
    }
    spec_retry_label:
    t_enc_start = now_s();
    if (C->promo_async) {
        cb = [C->queue commandBuffer];
        if (!spec_retry_pass) {
            const uint64_t wv = ml_promo_wait_value(C);
            if (wv > 0) [cb encodeWaitForEvent:C->dma_ev value:wv];
        }
        ONECB_ENC();
        cbs[n_cbs++] = cb;
        if (!spec_retry_pass && C->dma_seq >= 2) ml_promo_fill_encode(C, S, enc, C->dma_seq - 2);
    } else {
        ONECB_OPEN();
        if (!spec_retry_pass) ml_promo_encode(C, S, enc);
    }
    A->topk_i = C->route_i;
    A->topk_p = C->route_p;
    C->pair_routes = tk2 != NULL;
    for (uint32_t il = spec_from; il < h->n_layer && ok; il++) {
        ml_layer *L = &LS[il];
        if (spec_keep) {
            const uint32_t hcd = h->n_embd_out;
            const NSUInteger roff = (NSUInteger)il * hcd * sizeof(float);
            if (spec_retry_pass && il == spec_from) {
                ml_vcopy_enc(enc, C, g_ram.res, roff, A->res, 0, hcd);
                ml_vcopy_enc(enc, C, g_ram.res2, roff, tk2->A2->res, 0, hcd);
            } else {
                ml_vcopy_enc(enc, C, A->res, 0, g_ram.res, roff, hcd);
                ml_vcopy_enc(enc, C, tk2->A2->res, 0, g_ram.res2, roff, hcd);
            }
            if (h->is_recr[il]) {
                const uint32_t nc = 3 * h->ssm_conv_dim;
                const uint32_t ns = h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state;
                if (!spec_retry_pass) {
                    ml_vcopy_enc(enc, C, ST[il].conv_state, 0, ST[il].conv_bak0, 0, nc);
                    ml_vcopy_enc(enc, C, ST[il].ssm_state, 0, ST[il].ssm_bak0, 0, ns);
                    if (ST[il].ple_hist != nil) ml_vcopy_enc(enc, C, ST[il].ple_hist, 0, ST[il].ple_bak0, 0, (h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out);
                } else {
                    ml_vcopy_enc(enc, C, ST[il].conv_bak0, 0, ST[il].conv_state, 0, nc);
                    ml_vcopy_enc(enc, C, ST[il].ssm_bak0, 0, ST[il].ssm_state, 0, ns);
                    if (ST[il].ple_hist != nil) ml_vcopy_enc(enc, C, ST[il].ple_bak0, 0, ST[il].ple_hist, 0, (h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out);
                }
            }
        }
        ml_state_use(A, &ST[il], !h->is_recr[il]);
        if (!h->is_recr[il] && ST[il].kv_dev != nil) {
            A->kv = ST[il].kv_dev;
            A->vv = ST[il].vv_dev;
            A->kv_fmt = ST[il].kv_dev_fmt;
            A->pool_dev = C->dsel_on ? ST[il].pool_dev : nil;
        }
        A->topk_off = (NSUInteger)il * k * sizeof(uint32_t);
        if (tk2 != NULL) {
            // the pair: both mixers (the second on the state after the
            // first, kept for a rollback), then one FFN for both
            ml_act *A2 = tk2->A2;
            const bool ple_layer = h->has_ple && il == h->ple_layer;
            ml_state_use(A2, &ST[il], !h->is_recr[il]);
            A2->topk_i = C->route_i2;
            A2->topk_p = C->route_p2;
            A2->topk_off = A->topk_off;
            if (!h->is_recr[il] && ST[il].kv_dev != nil) {
                A2->kv = ST[il].kv_dev;
                A2->vv = ST[il].vv_dev;
            }
            if (L->is_recr && !ple_layer && getenv("SG_PAIR_SEQ") == NULL) {
                ml_ssm_pair(enc, C, L, &ST[il], A, A2);
                ml_ffn_encode_x2(C, enc, L, A, A2);
            } else if (!L->is_recr && getenv("SG_PAIR_SEQ") == NULL) {
                ml_attn_pair(enc, C, L, A, A2, pos, idx_last, tk2->idx_last);
                ml_ffn_encode_x2(C, enc, L, A, A2);
            } else {
            if (L->is_recr) ok = ml_mix_ssm_encode(enc, C, L, A, token, prev_tok, true);
            else ml_attn_encode_gpu(enc, C, L, A, pos, idx_last);
            if (ok && L->is_recr) {
                const uint32_t nc = 3 * h->ssm_conv_dim;
                const uint32_t ns = h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state;
                ml_vcopy_enc(enc, C, ST[il].conv_state, 0, ST[il].conv_bak, 0, nc);
                ml_vcopy_enc(enc, C, ST[il].ssm_state, 0, ST[il].ssm_bak, 0, ns);
                if (ST[il].ple_hist != nil) {
                    const uint32_t np = (h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out;
                    ml_vcopy_enc(enc, C, ST[il].ple_hist, 0, ST[il].ple_bak, 0, np);
                }
            }
            ml_state_use(A2, &ST[il], !h->is_recr[il]);
            if (!h->is_recr[il] && ST[il].kv_dev != nil) {
                A2->kv = ST[il].kv_dev;
                A2->vv = ST[il].vv_dev;
            }
            A2->topk_i = C->route_i2;
            A2->topk_p = C->route_p2;
            A2->topk_off = A->topk_off;
            if (ok && L->is_recr) ok = ml_mix_ssm_encode(enc, C, L, A2, tk2->token, prev_tok, true);
            else if (ok) ml_attn_encode_gpu(enc, C, L, A2, pos + 1, tk2->idx_last);
            if (ok) ml_ffn_encode_x2(C, enc, L, A, A2);
            }
        } else {
        if (L->is_recr) ok = ml_mix_ssm_encode(enc, C, L, A, token, prev_tok, true);
        else ml_attn_encode_gpu(enc, C, L, A, pos, idx_last);
        if (ok && C->pred_stat > 0 && il + 1 < h->n_layer) {
            ml_mv_fast(C, enc, &LS[il + 1].router, A->mixed, 0, C->pred_lg, 0);
            [enc setComputePipelineState:C->router];
            [enc setBuffer:C->pred_lg offset:0 atIndex:0];
            const uint32_t kp = (uint32_t)C->pred_stat;
            [enc setBuffer:C->pred_i offset:(NSUInteger)(il + 1) * kp * sizeof(uint32_t) atIndex:1];
            [enc setBuffer:C->pred_p offset:(NSUInteger)(il + 1) * kp * sizeof(uint32_t) atIndex:2];
            [enc setBytes:&h->n_expert length:sizeof(h->n_expert) atIndex:3];
            [enc setBytes:&kp length:sizeof(kp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (ok && C->cpu_par) {
            // the CPU takes its share of this layer's cold experts once the
            // router is done; the GPU runs the rest meanwhile, then waits
            [enc endEncoding];
            [cb encodeSignalEvent:C->cpu_ev value:C->ev_base + 2 * il + 1];
            ONECB_ENC();
            ml_ffn_encode_x(C, enc, L, A, 1);
            [enc endEncoding];
            [cb encodeWaitForEvent:C->cpu_ev value:C->ev_base + 2 * il + 2];
            ONECB_ENC();
            ml_ffn_encode_x(C, enc, L, A, 2);
        } else if (ok) {
            ml_ffn_encode_x(C, enc, L, A, 0);
        }
        }
        const bool cls_next = il + 1 < h->n_layer && C->sub_new[il + 1];
        if (ok && il + 1 < h->n_layer &&
            (cls_next || (split > 0 && (il + 1) % (uint32_t)split == 0))) {
            [enc endEncoding];
            t_commit[n_cbs - 1] = mt_s();
            [cb commit];
            mask = C->sub_mask[il + 1];
            ONECB_OPEN();
        }
    }
#undef ONECB_OPEN
#undef ONECB_ENC
    if (ok && H != NULL) {
        // the next token's head rides at the end of this one
        if (tk2 != NULL) {
            ml_hc_mix2(enc, C, H->norm, &H->up, NULL, &H->down, A, tk2->A2);
            ml_mv2(C, enc, &H->lm_head, A->mixed, H->logits, tk2->A2->mixed, tk2->logits);
        } else {
            ml_hc_final(enc, C, H, A);
            ml_mv_fast(C, enc, &H->lm_head, A->mixed, 0, H->logits, 0);
        }
    }
    A->topk_i = ti;
    A->topk_p = tp;
    A->topk_off = 0;
    [enc endEncoding];
    t1 = now_s();
    t_commit[n_cbs - 1] = mt_s();
    [cb commit];
    }
    if (steps && !ml_ram_steps(C, S, LS, ST, A, pos, idx_last, H, cbs, t_commit, n_cbs, first)) return false;
    [cb waitUntilCompleted];
    if (g_ram.dec && !steps && !spec_keep) g_ram.tok++;
    if (spec_keep) {
        if (cb.status != MTLCommandBufferStatusError) {
            const bool check_t2 = H == NULL || ml_argmax((const float *)[H->logits contents], h->n_vocab) == tk2->token;
            uint32_t from = 0;
            const double tr0 = now_s();
            const int again = ml_spec_redo(C, S, check_t2, !spec_retry_pass, &from);
            if (again < 0) { fprintf(stderr, "onecb: reading missing experts failed at pos %u\n", pos); return false; }
            if (again == 1) {
                if (!spec_retry_pass) spec_t_redo0 = tr0;
                for (uint32_t i = 0; i < n_cbs; i++) {
                    if (cbs[i].GPUEndTime > cbs[i].GPUStartTime) C->prof_gpu_mix += cbs[i].GPUEndTime - cbs[i].GPUStartTime;
                    C->prof_cbs_mix++;
                }
                if (h->has_ple && from <= h->ple_layer) memcpy(prev_tok, spec_prev, sizeof(spec_prev));
                n_cbs = 0;
                spec_from = from;
                mask = C->sub_mask[spec_from];
                spec_retry_pass = true;
                g_ram.n_redo++;
                goto spec_retry_label;
            }
        }
        if (spec_retry_pass) g_ram.t_redo += now_s() - spec_t_redo0;
    } else if (g_ram.n_gone > 0 && !steps) {
        g_ram.n_hole++;
        const double tr = now_s();
        int again;
        uint32_t from = 0;
        bool first = true;
        while ((again = cb.status == MTLCommandBufferStatusError ? 0 : ml_ram_redo(C, S, 0, h->n_layer, &from)) == 1) {
            static ml_prebuilt R;
            if (!ml_onecb_build(C, S, LS, ST, A, pos, idx_last, H, 0, &R, from, h->n_layer, true)) return false;
            for (n_cbs = 0; n_cbs < R.n; n_cbs++) {
                cbs[n_cbs] = R.cb[n_cbs];
                t_commit[n_cbs] = mt_s();
                [R.cb[n_cbs] commit];
                R.cb[n_cbs] = nil;
            }
            if (R.has_fill) {
                C->n3[R.fill_j] = 0;
                R.has_fill = false;
            }
            cb = cbs[n_cbs - 1];
            [cb waitUntilCompleted];
            g_ram.n_redo++;
            first = false;
        }
        if (again < 0) { fprintf(stderr, "onecb: reading missing experts failed at pos %u\n", pos); return false; }
        if (!first) g_ram.t_redo += now_s() - tr;
    } else if (g_ram.dec && !steps) {
        const uint32_t *rs = (const uint32_t *)[C->route_i contents];
        for (uint32_t i = 0; i < h->n_layer * k; i++) if (rs[i] < h->n_expert) g_ram.stamp[i / k * h->n_expert + rs[i]] = g_ram.tok;
    }
    const double t_done = mt_s();
    if (pcb != nil && pcb.GPUEndTime > pcb.GPUStartTime) C->promo_time += pcb.GPUEndTime - pcb.GPUStartTime;
    if (cpu_grp != NULL) {
        dispatch_group_wait(cpu_grp, DISPATCH_TIME_FOREVER);
        C->ev_base = ev0 + 2 * h->n_layer + 2;
        if (!cpu_ok) {
            fprintf(stderr, "onecb: CPU expert worker failed at pos %u\n", pos);
            return false;
        }
    }
    const double t_w2 = now_s();
    static int trace = -1, n_trace = 0;
    if (trace < 0) trace = getenv("SG_ONECB_TRACE") != NULL;
    if (trace && n_trace++ < 8) {
        fprintf(stderr, "onecb trace pos %u: encode %.2f ms;", pos, (t1 - t0) * 1e3);
        for (uint32_t i = 0; i < n_cbs; i++) {
            fprintf(stderr, " cb%u commit->start %.2f gpu %.2f%s", i,
                    (cbs[i].GPUStartTime - t_commit[i]) * 1e3,
                    (cbs[i].GPUEndTime - cbs[i].GPUStartTime) * 1e3,
                    i + 1 < n_cbs ? " gap" : "");
            if (i + 1 < n_cbs) fprintf(stderr, " %.2f;", (cbs[i + 1].GPUStartTime - cbs[i].GPUEndTime) * 1e3);
        }
        fprintf(stderr, "; end->wake %.2f ms\n", (t_done - cbs[n_cbs - 1].GPUEndTime) * 1e3);
    }
    for (uint32_t i = 0; i < n_cbs; i++) {
        id<MTLCommandBuffer> b = cbs[i];
        if (!ok || b.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "onecb: token at pos %u failed in cb %u of %u%s%s\n", pos, i, n_cbs,
                    ok ? ": " : " (encode)", ok ? [[b.error description] UTF8String] : "");
            return false;
        }
        if (b.GPUEndTime > b.GPUStartTime) C->prof_gpu_mix += b.GPUEndTime - b.GPUStartTime;
        C->prof_cbs_mix++;
    }
    C->prof_enc += t1 - t_enc_start;
    C->prof_wait += t_w2 - t1;
    if (plain && H != NULL && C->free_run) {
        C->best = ml_argmax((const float *)[H->logits contents], h->n_vocab);
        C->best_ok = true;
        if (C->pre_next && h->has_ple && LS[h->ple_layer].ple_cache != NULL)
            (void)sg_ple_prefetch(LS[h->ple_layer].ple_cache, h, C->best, prev_tok);   // a failure shows at the wait
    }
    // host bookkeeping: indexer pooling, then cache accounting from the routes
    const float *last = (const float *)[idx_last contents];
    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (h->is_recr[il]) continue;
        ml_state_use(A, &ST[il], true);
        ml_attn_pool_host(C, &LS[il], A, pos, last + (size_t)il * idx_dim);
    }
    const uint32_t *ri = (const uint32_t *)[C->route_i contents];
    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (!ml_topk_ok(ri + (size_t)il * k, k, h->n_expert, il)) return false;
        const uint32_t c = S->cls_of_layer[il];
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t e = ri[(size_t)il * k + j];
            if (S->loc[sg_expert_index(il, e)].tier == 1) {
                if (C->promo_ents == nil) S->hits++;
            } else {
                S->cold_runs++;
                S->bytes_cold += S->cls[c].slot_bytes;
            }
            if (C->promo_ents == nil) ml_freq_bump(S, il, e);
            S->usage[sg_expert_index(il, e)]++;
        }
    }
    // SG_ROUTE_DUMP=file: per token, every layer's top-k (uint32 n_layer x k);
    // the first record is a header: n_layer, k, n_cls, cls_of_layer[n_layer],
    // span per class, then the starting residency (n_layer x 256 bytes, 1 = VRAM)
    static FILE *rdump = NULL;
    static int rdump_init = 0;
    if (!rdump_init) {
        rdump_init = 1;
        const char *pth = getenv("SG_ROUTE_DUMP");
        if (pth != NULL && (rdump = fopen(pth, "wb")) != NULL) {
            const uint32_t hd[3] = { h->n_layer, k, S->n_cls };
            fwrite(hd, sizeof(hd), 1, rdump);
            for (uint32_t il = 0; il < h->n_layer; il++) fwrite(&S->cls_of_layer[il], 4, 1, rdump);
            for (uint32_t c = 0; c < S->n_cls; c++) {
                const uint32_t span = S->limit[c] < S->cls[c].n_slots ? S->limit[c] : S->cls[c].n_slots;
                fwrite(&span, 4, 1, rdump);
            }
            for (uint32_t il = 0; il < h->n_layer; il++)
                for (uint32_t e = 0; e < 256; e++) {
                    const uint8_t r = S->loc[sg_expert_index(il, e)].tier == 1;
                    fwrite(&r, 1, 1, rdump);
                }
        }
    }
    if (rdump != NULL) { fwrite(ri, sizeof(uint32_t), (size_t)h->n_layer * k, rdump); fflush(rdump); }
    if (C->pred_stat > 0) {
        const uint32_t *pi = (const uint32_t *)[C->pred_i contents];
        const uint64_t *cap = C->capture ? (const uint64_t *)[C->cap_buf contents] : NULL;
        for (uint32_t il = 1; il < h->n_layer; il++)
            for (uint32_t j = 0; j < k; j++) {
                const uint32_t e = ri[(size_t)il * k + j];
                bool in = false;
                const uint32_t kp = (uint32_t)C->pred_stat;
                for (uint32_t q = 0; q < kp; q++) in |= pi[(size_t)il * kp + q] == e;
                const bool cold = cap ? cap[(size_t)il * k + j] != 0 : S->loc[sg_expert_index(il, e)].tier != 1;
                C->pred_n++; C->pred_hit += in;
                C->pred_cold += cold; C->pred_cold_hit += cold && in;
            }
        fprintf(stderr, "\npred: next-layer top-%d recall %.1f%% (%llu/%llu), on cold experts %.1f%% (%llu/%llu)\n",
                C->pred_stat, 100.0 * C->pred_hit / (double)(C->pred_n ? C->pred_n : 1),
                (unsigned long long)C->pred_hit, (unsigned long long)C->pred_n,
                100.0 * C->pred_cold_hit / (double)(C->pred_cold ? C->pred_cold : 1),
                (unsigned long long)C->pred_cold_hit, (unsigned long long)C->pred_cold);
    }
    // SG_CAPTURE_CHECK=1: compare every captured record with its host source
    static int cap_chk = -1;
    if (cap_chk < 0) cap_chk = getenv("SG_CAPTURE_CHECK") != NULL;
    if (C->capture && cap_chk) {
        id<MTLBuffer> rb = [C->dev newBufferWithLength:C->promo_temp.length options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:C->promo_temp sourceOffset:0 toBuffer:rb destinationOffset:0 size:C->promo_temp.length];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const uint64_t *cap = (const uint64_t *)[C->cap_buf contents];
        const uint32_t *ri = (const uint32_t *)[C->route_i contents];
        const uint32_t k = C->h->n_expert_used;
        uint32_t n_cap = 0, n_bad = 0;
        for (uint32_t il = 0; il < C->h->n_layer; il++) {
            const uint32_t c = S->cls_of_layer[il];
            const uint64_t rec = S->cls[c].slot_bytes;
            for (uint32_t j = 0; j < k; j++) {
                if (cap[il * k + j] <= 1) continue;
                n_cap++;
                const ml_loc *l = &S->loc[sg_expert_index(il, ri[il * k + j])];
                const uint8_t *src = (const uint8_t *)[S->host_chunks[l->host_off / ML_HOST_CHUNK] contents]
                                   + l->host_off % ML_HOST_CHUNK;
                const uint8_t *got = (const uint8_t *)[rb contents] + (cap[il * k + j] - C->promo_temp.gpuAddress);
                uint64_t first = rec, last = 0, nd = 0;
                for (uint64_t b = 0; b < rec; b++) if (src[b] != got[b]) { if (b < first) first = b; last = b; nd++; }
                if (nd != 0) {
                    if (n_bad < 2) fprintf(stderr, "  cap off %llu src %02x%02x%02x%02x got %02x%02x%02x%02x got@4096 %02x%02x\n",
                                           cap[il * k + j] - C->promo_temp.gpuAddress, src[0], src[1], src[2], src[3],
                                           got[0], got[1], got[2], got[3], got[4096], got[4097]);
                    if (n_bad < 6) fprintf(stderr, "capture pos %u layer %u e %u: %llu bytes differ in [%llu, %llu] of %llu (proj_off %llu %llu %llu)\n",
                                           pos, il, ri[il * k + j], nd, first, last, rec,
                                           LS[il].proj_off[0], LS[il].proj_off[1], LS[il].proj_off[2]);
                    n_bad++;
                }
            }
        }
        fprintf(stderr, "capture check pos %u: %u captured, %u bad\n", pos, n_cap, n_bad);
    }
    if (C->promo_ents != nil && !ml_promo_plan(C, S)) {
        fprintf(stderr, "onecb: promotion planning failed at pos %u\n", pos);
        return false;
    }
    C->tok++;
    C->prof_commit += now_s() - t_w2;
    return true;
}

// ---- several tokens in one decode step -------------------------------------
// Tokens at pos0 .. pos0+T-1 (T <= 4) through every layer in one submission:
// the prompt tiles' batched mixers, the experts through few_plan / few_x, and
// the logits of every row. The caller then keeps the first n rows
// (ml_few_keep): K/V rows past them are overwritten later; the recurrent
// states are restored and stepped again over the kept rows.
#define ML_FEW_AHEAD 8   // layers of a check encoded before its tokens are known
typedef struct {
    bool ready;
    uint32_t T;
    id<MTLBuffer> route_i, route_p, ents, ind, inv;         // private, 32 slots a layer
    id<MTLBuffer> h_route, h_ents, h_ind, logits, best;     // host copies; [T][n_vocab] in VRAM; see df_best
    id<MTLBuffer> h_logits;   // the logits for the host too, while set: sampling needs them
    id<MTLBuffer> qkvz[SG_MAX_LAYERS], conv[SG_MAX_LAYERS], decay[SG_MAX_LAYERS], beta[SG_MAX_LAYERS];   // the rows a replay needs
    id<MTLBuffer> idxraw[SG_MAX_LAYERS], pkey;
    id<MTLBuffer> res_bak;   // [n_layer][ML_FEW][hcd] Private: per-layer input snapshot for partial-layer ml_few_redo
    id<MTLComputePipelineState> plan, x[32];
    id<MTLBuffer> xd;   // inputs in int8 for few_xdot
    int64_t prev[8];
    double gpu, gpu1;   // gpu1: the last step alone
    uint64_t n_exp, n_cold;   // distinct experts run, and those read from host memory
} ml_few;
// A check's command buffers, encoded for T tokens before the tokens are known.
#define ML_FEW_CBS 16
typedef struct {
    uint32_t T, pos0, n, next;   // next: first layer not encoded yet
    bool again;                  // true: partial-layer redo starting from `next` (restores B->res from F->res_bak)
    id<MTLCommandBuffer> cb[ML_FEW_CBS];
} ml_few_cbs;

static bool ml_few_init(ml_ctx *C, ml_few *F, ml_layer *LS, ml_layer_state *ST) {
    const sg_hparams *h = C->h;
    const size_t slots = (size_t)h->n_layer * 32, k = h->n_expert_used;
    memset(F->prev, 0, sizeof(F->prev));
    if (k * ML_FEW > 32 || !C->capture || !C->promo_async || g_mm_lib == nil || C->gdnfew == nil || h->ssm_d_state != 128) return false;
    F->route_i = ml_alloc_private(C->dev, slots * 4); F->route_p = ml_alloc_private(C->dev, slots * 4);
    F->ents = ml_alloc_private(C->dev, slots * sizeof(ml_few_ent)); F->ind = ml_alloc_private(C->dev, (size_t)h->n_layer * 32);
    F->h_route = ml_alloc_bytes(C->dev, slots * 4); F->h_ents = ml_alloc_bytes(C->dev, slots * sizeof(ml_few_ent));
    F->h_ind = ml_alloc_bytes(C->dev, (size_t)h->n_layer * 32);
    F->logits = [C->dev newBufferWithLength:(NSUInteger)ML_FEW * h->n_vocab * 4 options:MTLResourceStorageModePrivate];
    F->best = ml_alloc_bytes(C->dev, (size_t)ML_FEW * df_best_bytes(h->n_vocab));
    id<MTLBuffer> id_ = ml_alloc_bytes(C->dev, 32 * 4);
    for (uint32_t i = 0; i < 32; i++) ((uint32_t *)[id_ contents])[i] = i;
    F->inv = ml_vec_private(C, id_);
    bool ok = F->route_i != nil && F->route_p != nil && F->ents != nil && F->ind != nil && F->h_route != nil && F->h_ents != nil && F->h_ind != nil && F->logits != nil && F->best != nil;
    for (uint32_t il = 0; il < h->n_layer && ok; il++) {
        if (!h->is_recr[il]) { F->idxraw[il] = ml_alloc(C->dev, (size_t)ML_FEW * (h->indexer_head_size ? h->indexer_head_size : 1)); ok = F->idxraw[il] != nil; }
        else {
            const size_t qd = h->ssm_conv_dim + h->ssm_d_value;
            F->qkvz[il] = ml_alloc_private(C->dev, ML_FEW * qd * 4); F->conv[il] = ml_alloc_private(C->dev, (size_t)ML_FEW * h->ssm_conv_dim * 4);
            F->decay[il] = ml_alloc_private(C->dev, (size_t)ML_FEW * h->ssm_dt_rank * 4); F->beta[il] = ml_alloc_private(C->dev, (size_t)ML_FEW * h->ssm_dt_rank * 4);
            ST[il].conv_bak = ml_alloc_state(C, (size_t)3 * h->ssm_conv_dim);   // hazard-tracked, as the states they trade places with
            ST[il].ssm_bak = ml_alloc_state(C, (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state);
            ok = F->qkvz[il] != nil && F->conv[il] != nil && F->decay[il] != nil && F->beta[il] != nil && ST[il].conv_bak != nil && ST[il].ssm_bak != nil;
            if (ok && ST[il].ple_hist != nil) {
                ST[il].ple_bak = ml_alloc_state(C, (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out);
                F->pkey = ml_alloc_private(C->dev, (size_t)ML_FEW * h->n_embd_out * 4);
                ok = ST[il].ple_bak != nil && F->pkey != nil;
            }
        }
        for (int p = 0; p < 3 && ok; p++) {
            const ml_mat *w = &LS[il].geom[p];
            if (w->type >= 32 || !(g_xd_types & 1u << w->type) || w->n_out % 4 != 0 || w->n_in % 256 != 0 || w->row_bytes % 4 != 0 || w->row_bytes * 4 > 4352) {
                fprintf(stderr, "few: layer %u experts have an unsupported shape\n", il);
                return false;
            }
        }
    }
    NSError *err = nil;
    id<MTLFunction> f = [g_mm_lib newFunctionWithName:@"few_plan"];
    F->plan = f != nil ? [C->dev newComputePipelineStateWithFunction:f error:&err] : nil;
    const size_t xw = ml_mixed_stride(h->n_embd), xf = k * h->n_ff_exp;
    if (xw % 8 == 0 && h->n_ff_exp % 8 == 0) F->xd = ml_alloc_private(C->dev, (size_t)ML_FEW * (xw > xf ? xw : xf) * 2);
    const uint32_t *ty = XD_TYPE;
    for (int i = 0; i < N_XD && ok; i++) {
        if (!(g_xd_types & 1u << ty[i])) continue;
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&ty[i] type:MTLDataTypeUInt atIndex:41];
        f = [g_mm_lib newFunctionWithName:@"few_x" constantValues:cv error:&err];
        F->x[ty[i]] = f != nil ? [C->dev newComputePipelineStateWithFunction:f error:&err] : nil;
        ok = F->x[ty[i]] != nil;
    }
    if (!ok || F->plan == nil) { fprintf(stderr, "few: setup failed %s\n", err != nil ? err.localizedDescription.UTF8String : ""); return false; }
    return F->ready = true;
}

// The states before and after a step trade places.
static void ml_few_swap(ml_layer_state *st) {
    id<MTLBuffer> x = st->conv_state; st->conv_state = st->conv_bak; st->conv_bak = x;
    x = st->ssm_state; st->ssm_state = st->ssm_bak; st->ssm_bak = x;
    x = st->ple_hist; st->ple_hist = st->ple_bak; st->ple_bak = x;
}

static void ml_few_experts(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_store *S, ml_layer *L, ml_tile *B, ml_few *F, uint32_t T, int skip) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, ff = h->n_ff_exp, k = h->n_expert_used, ffs = h->n_ff_shexp, lrh = h->n_hc_lr + hc;
    const NSUInteger xo = (NSUInteger)L->il * 256 * 8, ro = (NSUInteger)L->il * 32 * 4, eo = (NSUInteger)L->il * 32 * sizeof(ml_few_ent), io = (NSUInteger)L->il * 32;
    const struct { uint64_t lo, hi, temp, tlo, thi; uint32_t rec, temp_bytes, slots, reset, g01, g2; } pa = {
        S->arena.gpuAddress, S->arena.gpuAddress + S->arena.length, ml_tbase(C), C->promo_temp.gpuAddress, C->promo_temp.gpuAddress + C->promo_temp.length,
        S->cls[S->cls_of_layer[L->il]].slot_bytes, (uint32_t)C->promo_temp_bytes, T * k, L->il == 0, L->geom[0].n_out / 4, L->geom[2].n_out / 4 };
    [enc setComputePipelineState:F->plan];
    [enc setBuffer:C->xtab offset:xo atIndex:0]; [enc setBuffer:F->route_i offset:ro atIndex:1];
    [enc setBuffer:F->ents offset:eo atIndex:2]; [enc setBuffer:C->cap_ctr offset:0 atIndex:3];
    [enc setBytes:&pa length:sizeof(pa) atIndex:4]; [enc setBuffer:F->ind offset:io atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ml_tp(enc, "few plan", 0);
    bool packed = false;   // the token inputs, which gate and up share
    for (int p = 0; p < 3 && skip != 1; p++) {
        const ml_mat *w = &L->geom[p];
        id<MTLComputePipelineState> xd = F->xd != nil ? ml_xd_pipe(w, L->proj_off[p], true) : nil;
        if (xd != nil && (p == 2 || !packed)) ml_xd_pack(enc, p == 2 ? B->h1 : B->mixed, F->xd, T * (p == 2 ? k * ff : ml_mixed_stride(n)));
        if (p < 2) packed |= xd != nil;
        const struct { uint32_t n_in, n_out, rb, xs, xd, pad; uint64_t off; } a = {
            w->n_in, w->n_out, (uint32_t)w->row_bytes, p == 2 ? ff : ml_mixed_stride(n), p == 2 ? 1 : k, 0, L->proj_off[p] };
        [enc setComputePipelineState:xd != nil ? xd : F->x[w->type]];
        [enc setBuffer:C->xtab offset:xo atIndex:0]; [enc setBuffer:(xd != nil ? F->xd : p == 2 ? B->h1 : B->mixed) offset:0 atIndex:1];
        [enc setBuffer:(p == 0 ? B->h1 : p == 1 ? B->h2 : B->eout) offset:0 atIndex:2]; [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:F->ents offset:eo atIndex:4]; [enc setBuffer:C->promo_temp offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:F->ind indirectBufferOffset:io + (p == 2 ? 12 : 0) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (p == 1) ml_un(enc, C->silumul, B->h1, B->h2, T * k * ff);
        ml_tp(enc, p == 0 ? "experts gate" : p == 1 ? "experts up + silu" : "experts down", 0);
    }
    ml_mm(enc, C->mmq, &L->sg, B->mixed, 0, ml_mixed_stride(n), B->so, 0, ffs, T, nil, 0);
    ml_mm(enc, C->mmq, &L->su, B->mixed, 0, ml_mixed_stride(n), B->su, 0, ffs, T, nil, 0);
    ml_un(enc, C->silumul, B->so, B->su, T * ffs);
    ml_mm(enc, C->mmq, &L->sd, B->so, 0, ffs, B->sd, 0, n, T, nil, 0);
    const ml_mat gw = { L->shexp_inp, 0, 0, n, 1, (uint64_t)n * 4 };
    ml_mm(enc, C->mmq, &gw, B->mixed, 0, ml_mixed_stride(n), B->preg, 0, 1, T, nil, 0);
    ml_tp(enc, "mm shared expert", ml_mmf(&L->sg, T) * 3);
    [enc setComputePipelineState:C->t_ffncomb];
    [enc setBuffer:B->res offset:0 atIndex:0]; [enc setBuffer:B->eout offset:0 atIndex:1];
    [enc setBuffer:F->inv offset:0 atIndex:2]; [enc setBuffer:F->route_p offset:ro atIndex:3];
    [enc setBuffer:B->sd offset:0 atIndex:4]; [enc setBuffer:B->preg offset:0 atIndex:5];
    [enc setBuffer:B->di_f offset:(NSUInteger)h->n_hc_lr * 4 atIndex:6];
    [enc setBytes:&n length:4 atIndex:7]; [enc setBytes:&hc length:4 atIndex:8];
    [enc setBytes:&k length:4 atIndex:9]; [enc setBytes:&lrh length:4 atIndex:10];
    ml_t_grid(enc, n / 4, T);
    ml_tp(enc, "s: ffn combine", 0);
}

// The embeddings of rows t0 .. T-1.
static bool ml_few_embed(ml_ctx *C, ml_tile *B, const uint32_t *tokens, uint32_t t0, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
    const uint64_t rb = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *tab = sg_gguf_tensor_data(C->m->g, te);
    float *sres = (float *)[B->st_res contents];
    for (uint32_t t = t0; t < T; t++) {
        float *r0 = sres + (size_t)t * hcd;
        if (!sg_dequant_row(te->type, tab + (size_t)tokens[t] * rb, r0, n)) return false;
        for (uint32_t s = 1; s < hc; s++) memcpy(r0 + (size_t)s * n, r0, n * sizeof(float));
    }
    return true;
}

// Encodes layers K->next .. end-1 of a check, and the output matrix behind the
// last layer. No token is read: the embeddings (st_res), PLE rows (ple_sh) and
// expert addresses (xtab) are host memory the caller fills before the commit.
// With `go` the buffers are committed as they fill up.
static bool ml_few_encode(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_tile *B, ml_few *F,
                          ml_few_cbs *K, uint32_t end, ml_out_head *H, bool go) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hcd = h->n_embd_out, T = K->T, pos0 = K->pos0;
    if (T == 0 || T > ML_FEW || T > B->cap || pos0 + T > g_ctx) return false;
    const bool keep_res = g_ram.n_gone > 0;
    if (keep_res && F->res_bak == nil) {
        F->res_bak = ml_alloc_private(C->dev, (size_t)h->n_layer * ML_FEW * hcd * sizeof(float));
        if (F->res_bak == nil) return false;
    }
    const uint32_t start_il = K->next;
    static int skip = -1;   // SG_FEW_SKIP=1: timing only, wrong output
    if (skip < 0) skip = getenv("SG_FEW_SKIP") != NULL ? atoi(getenv("SG_FEW_SKIP")) : 0;
    id<MTLBuffer> k_topk_i = B->topk_i, k_topk_p = B->topk_p;
    id<MTLBuffer> k_qkvz = B->qkvz, k_conv = B->conv, k_decay = B->decay, k_beta = B->beta;
    id<MTLBuffer> k_pkey = B->pkey, k_idxraw = B->idxraw;
    const NSUInteger k_topk_off = B->topk_off;
    B->topk_i = F->route_i; B->topk_p = F->route_p;
    id<MTLComputeCommandEncoder> enc = nil;
    for (uint32_t il = K->next; il < end; il++) {
        // a layer in front of the PLE layer runs while its rows are gathered;
        // then pieces, so the GPU starts while the rest is encoded
        if (enc == nil || il % 8 == 0 || (h->has_ple && il == h->ple_layer) || C->sub_new[il]) {
            if (enc != nil) { [enc endEncoding]; if (go) [K->cb[K->n - 1] commit]; }
            if (K->n == ML_FEW_CBS) {
                B->topk_i = k_topk_i; B->topk_p = k_topk_p; B->topk_off = k_topk_off;
                B->qkvz = k_qkvz; B->conv = k_conv; B->decay = k_decay; B->beta = k_beta;
                B->pkey = k_pkey; B->idxraw = k_idxraw;
                return false;
            }
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            if (il == 0 && !K->again) {
                const uint64_t wv = ml_promo_wait_value(C);
                if (wv > 0) [cb encodeWaitForEvent:C->dma_ev value:wv];
            }
            enc = [cb computeCommandEncoder];
            K->cb[K->n++] = cb;
            ml_tp(enc, NULL, 0);   // time between command buffers belongs to no kernel
            [enc useResource:S->arena usage:MTLResourceUsageRead];
            for (uint32_t c = 0; c < S->n_host_chunks; c++)
                if (C->sub_mask[il] & (1ull << c)) [enc useResource:S->host_chunks[c] usage:MTLResourceUsageRead];
            [enc useResource:C->promo_temp usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            if (il == 0 && !K->again) {
                if (C->dma_seq >= 2) {
                    const uint32_t j = (uint32_t)(C->dma_seq & 1), n3 = C->n3[j];
                    ml_promo_fill_encode(C, S, enc, C->dma_seq - 2);
                    C->n3[j] = n3;   // until one of the buffers with this fill is committed (ml_few_commit)
                }
                ml_vcopy_enc(enc, C, B->st_res, 0, B->res, 0, T * hcd);
                ml_tp(enc, "promo fill + embed", 0);
            }
        }
        if (keep_res) {
            const NSUInteger roff = (NSUInteger)il * ML_FEW * hcd * sizeof(float);
            if (K->again && il == start_il) ml_vcopy_enc(enc, C, F->res_bak, roff, B->res, 0, T * hcd);
            else ml_vcopy_enc(enc, C, B->res, 0, F->res_bak, roff, T * hcd);
        }
        ml_layer *L = &LS[il];
        ml_state_use(A, &ST[il], !h->is_recr[il]);
        B->topk_off = (NSUInteger)il * 32 * 4;
        if (L->is_recr) {
            // the new states go to the other buffers: the old ones stay for ml_few_keep
            ml_layer_state *st = &ST[il];
            A->conv_new = st->conv_bak; A->ssm_new = st->ssm_bak; A->ple_new = st->ple_bak;
            B->qkvz = F->qkvz[il]; B->conv = F->conv[il]; B->decay = F->decay[il]; B->beta = F->beta[il];
            if (h->has_ple && il == h->ple_layer) {
                B->pkey = F->pkey;
                ml_t_ple(enc, C, L, B, A, T);
            }
            ml_t_ssm(enc, C, L, A, B, T);
            A->conv_new = A->ssm_new = A->ple_new = nil;   // ml_few_commit swaps: a check is encoded once per row count
        } else {
            B->idxraw = F->idxraw[il];
            ml_t_attn(enc, C, L, A, B, T, pos0);
        }
        ml_few_experts(enc, C, S, L, B, F, T, skip);
    }
    if (end == h->n_layer) {
        ml_t_hc_mix(enc, C, B, H->norm, &H->up, &H->down, B->di_a, T);
        ml_mm(enc, C->mmq, &H->lm_head, B->mixed, 0, ml_mixed_stride(n), F->logits, 0, h->n_vocab, T, nil, 0);
        ml_tp(enc, "mm head", ml_mmf(&H->lm_head, T));
        df_best(g_df, enc, F->logits, F->best, T);
        if (F->h_logits != nil) ml_vcopy(enc, C->vcopy, F->logits, 0, F->h_logits, 0, T * h->n_vocab);
        ml_vcopy(enc, C->vcopy, F->route_i, 0, F->h_route, 0, h->n_layer * 32);
        ml_vcopy(enc, C->vcopy, F->ents, 0, F->h_ents, 0, h->n_layer * 32 * sizeof(ml_few_ent) / 4);
        ml_vcopy(enc, C->vcopy, F->ind, 0, F->h_ind, 0, h->n_layer * 8);
        ml_tp(enc, "best + routes to host", 0);
    }
    B->topk_i = k_topk_i; B->topk_p = k_topk_p; B->topk_off = k_topk_off;
    B->qkvz = k_qkvz; B->conv = k_conv; B->decay = k_decay; B->beta = k_beta;
    B->pkey = k_pkey; B->idxraw = k_idxraw;
    [enc endEncoding];
    if (go && K->n > 0) [K->cb[K->n - 1] commit];
    K->next = end;
    return true;
}

// Runs a check whose layers before K->next are encoded: the PLE rows are
// gathered while the GPU works on the layers in front of that one.
static bool ml_few_commit(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_tile *B, ml_few *F,
                          ml_few_cbs *K, const uint32_t *tokens, const int64_t *prev_tok, ml_out_head *H) {
    const sg_hparams *h = C->h;
    const uint32_t T = K->T, first = h->has_ple && h->ple_layer > 0 ? 1 : 0;
    ml_io_flush(C);
    F->T = T;
    memcpy(F->prev, prev_tok, sizeof(F->prev));
    if (!ml_few_embed(C, B, tokens, 0, T)) return false;
    for (uint32_t i = 0; i < first && i < K->n; i++) [K->cb[i] commit];
    if (h->has_ple) {
        int64_t pv[8];
        memcpy(pv, prev_tok, sizeof(pv));
        if (!ml_t_ple_tiled(C, &LS[h->ple_layer], B, h->ple_layer) || !ml_t_ple_gather(C, &LS[h->ple_layer], B, tokens, T, pv)) return false;
    }
    for (uint32_t i = first; i < K->n; i++) [K->cb[i] commit];
    if (K->next < h->n_layer && !ml_few_encode(C, S, LS, ST, A, B, F, K, h->n_layer, H, true)) return false;
    for (uint32_t il = 0; il < h->n_layer; il++) if (h->is_recr[il]) ml_few_swap(&ST[il]);
    C->n3[C->dma_seq & 1] = 0;   // its slot fills are on their way
    return true;
}

static bool ml_few_wait(ml_few *F, ml_few_cbs *K) {
    [K->cb[K->n - 1] waitUntilCompleted];
    F->gpu1 = K->cb[K->n - 1].GPUEndTime - K->cb[0].GPUStartTime;
    for (uint32_t i = 0; i < K->n; i++) {
        if (K->cb[i].status == MTLCommandBufferStatusError) {
            fprintf(stderr, "few: pos %u: %s\n", K->pos0, K->cb[i].error.localizedDescription.UTF8String);
            return false;
        }
        F->gpu += K->cb[i].GPUEndTime - K->cb[i].GPUStartTime;
    }
    ml_tp_flush();
    return true;
}

// SG_FEW_TRACE=file: the slots before the first step (class, layer, expert,
// use order), then every step's size, GPU time, routes and expert list, for
// trying cache policies offline.
static void ml_few_trace(const ml_store *S, const ml_few *F, uint32_t n_layer, uint32_t keep) {
    static FILE *f;
    static int on = -1;
    if (on < 0) {
        const char *p = getenv("SG_FEW_TRACE");
        on = p != NULL && (f = fopen(p, "wb")) != NULL;
        for (uint32_t c = 0; on && c < S->n_cls; c++) {
            fwrite(&S->cls[c].n_slots, 4, 1, f);
            for (uint32_t i = 0; i < S->cls[c].n_slots; i++) {
                const ml_slot *s = &S->slots[c][i];
                const uint64_t r[2] = { s->valid ? ((uint64_t)s->own.layer << 32 | s->own.expert) : UINT64_MAX, s->use_gen };
                fwrite(r, 8, 2, f);
            }
        }
        if (on) {
            fwrite(S->pfreq, 4, (size_t)n_layer * 256, f);
            fwrite(S->freq, 2, (size_t)n_layer * 256, f);
        }
    }
    if (!on) return;
    const uint32_t hd[2] = { F->T, keep };
    fwrite(hd, 4, 2, f); fwrite(&F->gpu1, 8, 1, f);
    fwrite([F->h_route contents], 4, (size_t)n_layer * 32, f);
    fwrite([F->h_ind contents], 4, (size_t)n_layer * 8, f);
    fwrite([F->h_ents contents], sizeof(ml_few_ent), (size_t)n_layer * 32, f);
    fflush(f);
}

// The expert cache after a step: the first `keep` tokens' routes count, and up
// to k of their captured misses a layer can move in.
static bool ml_few_plan(ml_ctx *C, ml_store *S, ml_few *F, uint32_t keep) {
    const sg_hparams *h = C->h;
    const uint32_t k = h->n_expert_used, T = F->T;
    static uint32_t ri[SG_MAX_LAYERS * 8], pin[SG_MAX_LAYERS * 32];
    static uint64_t cap[SG_MAX_LAYERS * 8];
    const uint32_t *hr = (const uint32_t *)[F->h_route contents], *hi = (const uint32_t *)[F->h_ind contents];
    const ml_few_ent *he = (const ml_few_ent *)[F->h_ents contents];
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint32_t ng = hi[(size_t)il * 8 + 6], c = S->cls_of_layer[il];
        const ml_few_ent *e = he + (size_t)il * 32;
        // uses by the first `keep` tokens
        uint32_t cnt[32];
        for (uint32_t j = 0; j < ng && j < 32; j++) {
            cnt[j] = 0;
            for (uint32_t q = 0; q < e[j].n && q < 4; q++) cnt[j] += e[j].slot[q] < keep * k;
        }
        for (uint32_t t = 0; t < T; t++) if (!ml_topk_ok(hr + (size_t)il * 32 + t * k, k, h->n_expert, il)) return false;
        if (ng < k || ng > T * k) { fprintf(stderr, "few: layer %u lists %u experts\n", il, ng); return false; }
        for (uint32_t j = 0; j < T * k; j++) pin[(size_t)il * T * k + j] = hr[(size_t)il * 32 + j];
        // every resident used is recent, not only the k handed to the planner
        // (SG_FEW_TOUCH=0: those only)
        static int touch = -1;
        if (touch < 0) touch = getenv("SG_FEW_TOUCH") == NULL || atoi(getenv("SG_FEW_TOUCH")) != 0;
        for (uint32_t j = 0; j < ng && touch; j++) {
            const ml_loc *l = &S->loc[sg_expert_index(il, e[j].e)];
            if (l->tier == 1 && cnt[j] > 0) S->slots[c][l->slot].use_gen = ++S->gen;
        }
        uint32_t m = 0;
        for (int pass = 0; pass < 2; pass++)   // captured misses, the most used first, then residents
            for (uint32_t want = pass == 0 ? keep : 1; want >= 1; want--)
                for (uint32_t j = 0; j < ng; j++) {
                    const bool in = pass == 0 ? e[j].cap > 1 && cnt[j] == want : e[j].cap == 0 && cnt[j] > 0;
                    if (in && m < k) { cap[(size_t)il * k + m] = e[j].cap; ri[(size_t)il * k + m++] = e[j].e; }
                }
        for (uint32_t j = 0; m < k && j < ng; j++)   // uncaptured misses stay where they are
            if (e[j].cap == 1 && cnt[j] > 0) { cap[(size_t)il * k + m] = 0; ri[(size_t)il * k + m++] = e[j].e; }
        if (m < k) { fprintf(stderr, "few: layer %u: %u of %u planned\n", il, m, k); return false; }
        for (uint32_t j = 0; j < ng; j++) {
            F->n_exp++;
            if (e[j].cap != 0) { F->n_cold++; S->cold_runs++; S->bytes_cold += S->cls[c].slot_bytes; }
            S->usage[sg_expert_index(il, e[j].e)] += cnt[j];
            uint32_t extra = cnt[j];
            for (uint32_t q = 0; q < k; q++) if (ri[(size_t)il * k + q] == e[j].e && extra > 0) extra--;   // the planner counts its list
            while (extra-- > 0) ml_freq_bump(S, il, e[j].e);
        }
    }
    C->few_ri = ri; C->few_cap = cap; C->few_pin = pin; C->few_n_pin = T * k;
    const bool pr = C->pair_routes;
    C->pair_routes = false;
    const bool ok = ml_promo_plan(C, S);
    C->pair_routes = pr;
    C->few_ri = NULL;
    C->tok++;
    return ok;
}

// Keeps the first `keep` rows of the last step: the token history, the indexer
// keys and, when rows are dropped, the recurrent states, which go back to where
// the step began and step again over the kept rows.
static void ml_few_keep(ml_ctx *C, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_tile *B, ml_few *F,
                        const uint32_t *tokens, uint32_t keep, uint32_t pos0, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    memcpy(prev_tok, F->prev, sizeof(F->prev));
    for (uint32_t t = 0; t < keep; t++) {
        for (uint32_t s = 7; s > 0; s--) prev_tok[s] = prev_tok[s - 1];
        prev_tok[0] = tokens[t];
    }
    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (h->is_recr[il] || h->compress_ratio[il] == 0) continue;
        ml_state_use(A, &ST[il], true);
        const float *raw = (const float *)[F->idxraw[il] contents];
        for (uint32_t t = 0; t < keep; t++) ml_attn_pool_host(C, &LS[il], A, pos0 + t, raw + (size_t)t * h->indexer_head_size);
    }
    if (keep == F->T) return;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const uint32_t head = h->ssm_d_state, nv = h->ssm_dt_rank, nk = h->ssm_n_group, kd = h->ssm_d_key, cd = h->ssm_conv_dim, vd = h->ssm_d_value, qd = cd + vd;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (!h->is_recr[il]) continue;
        ml_layer_state *st = &ST[il];
        ml_few_swap(st);
        const bool ple = h->has_ple && il == h->ple_layer;
        for (int p = 0; p < (ple ? 2 : 1); p++) {
            const uint32_t ch = p ? h->n_embd_out : cd, kc = p ? h->ple_conv_kernel : 4, xs = p ? h->n_embd_out : qd, dil = p ? h->ple_ngram : 1;
            [enc setComputePipelineState:C->convseq];
            [enc setBuffer:(p ? F->pkey : F->qkvz[il]) offset:0 atIndex:0]; [enc setBuffer:(p ? LS[il].ple_conv_w : LS[il].conv_w) offset:0 atIndex:1];
            [enc setBuffer:(p ? st->ple_hist : st->conv_state) offset:0 atIndex:2]; [enc setBuffer:B->xn offset:0 atIndex:3];
            [enc setBytes:&ch length:4 atIndex:4]; [enc setBytes:&kc length:4 atIndex:5]; [enc setBytes:&keep length:4 atIndex:6];
            [enc setBytes:&xs length:4 atIndex:7]; [enc setBytes:&ch length:4 atIndex:8]; [enc setBytes:&dil length:4 atIndex:9];
            [enc setBuffer:(p ? st->ple_hist : st->conv_state) offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((ch + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        const struct { uint32_t head, n_k, n_v, T, k_stride, q_stride, v_stride, d_stride, o_stride; float scale; }
            ga = { head, nk, nv, keep, cd, cd, cd, nv, vd, 1.0f / sqrtf((float)head) };
        [enc setComputePipelineState:C->gdnfew];
        [enc setBuffer:st->ssm_state offset:0 atIndex:0];
        [enc setBuffer:F->conv[il] offset:(NSUInteger)kd * 4 atIndex:1]; [enc setBuffer:F->conv[il] offset:0 atIndex:2];
        [enc setBuffer:F->conv[il] offset:(NSUInteger)2 * kd * 4 atIndex:3];
        [enc setBuffer:F->decay[il] offset:0 atIndex:4]; [enc setBuffer:F->beta[il] offset:0 atIndex:5];
        [enc setBuffer:B->xn offset:0 atIndex:6]; [enc setBytes:&ga length:sizeof(ga) atIndex:7];
        [enc setBuffer:st->ssm_state offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(nv * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];   // the next step runs behind it on the same queue
}

// The draft step in one command buffer (SG_ONECB): eh_proj, the block's
// attention over the KV rows it has written, its router and experts read in
// place from host memory through xtab, the nextn head and lm_head. One wait.
static bool ml_mtp_step_gpu(ml_ctx *C, ml_store *S, ml_mtp *M, ml_act *A, const float *hres,
                            uint32_t token, uint32_t pos, uint32_t *draft) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, k = h->n_expert_used, il = h->n_layer;
    ml_layer *L = M->L;
    // No indexer-capacity guard here. The MTP block attends over its own sel_idx
    // (draft positions) plus its per-position KV and the trunk residual; it does
    // not consume the QSA indexer's top-k selection. A former ml_attn_selects_all()
    // bail keyed off the indexer's full-selection limit (pos <= ~2051 for this
    // model's ratio 4 / top_k 2048) and made MTP/SPEC fail once a 2000-token
    // prompt's decode crossed that position, although this attention is unaffected.
    const sg_gguf_tensor_info *te = M->te;
    const uint64_t row_bytes = M->emb_row_bytes;
    const uint8_t *emb_tab = M->emb_tab;
    if (!sg_dequant_row(te->type, emb_tab + (size_t)token * row_bytes, M->e, n)) return false;
    float *x = (float *)[M->xin contents];
    sg_rmsnorm(x, M->e, M->enorm, n, h->eps);
    for (uint32_t s = 1; s < hc; s++) memcpy(x + (size_t)s * 2 * n, x, n * sizeof(float));
    for (uint32_t s = 0; s < hc; s++)
        sg_rmsnorm(x + (size_t)s * 2 * n + n, hres + (size_t)s * n, M->hnorm + (size_t)s * n, n, h->eps);
    uint32_t *sel_idx = (uint32_t *)[M->ST->sel_idx contents];
    if (!M->valid[pos]) {
        M->valid[pos] = 1;
        sel_idx[M->sel_n++] = pos;   // draft positions only grow: append keeps sel_idx sorted
    }
    const uint32_t n_sel = M->sel_n;

    id<MTLBuffer> ti = A->topk_i, tp = A->topk_p;
    const NSUInteger toff = A->topk_off;
    const bool cap = C->capture;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (uint32_t c = 0; c < S->n_host_chunks; c++)
        if (M->chunk_mask & (1ull << c)) [enc useResource:S->host_chunks[c] usage:MTLResourceUsageRead];
    for (uint32_t s = 0; s < hc; s++)
        ml_mv_fast(C, enc, &M->eh_proj, M->xin, (NSUInteger)s * 2 * n * sizeof(float),
                   A->res, (NSUInteger)s * n * sizeof(float));
    ml_state_use(A, M->ST, true);
    A->topk_i = C->route_i;
    A->topk_p = C->route_p;
    A->topk_off = (NSUInteger)il * k * sizeof(uint32_t);
    const uint32_t kv_dim = h->n_head_kv * h->n_embd_head_k;
    ml_attn_enc_a(enc, C, L, A, pos, nil, 0);
    if (A->kv_fmt != ML_KV_F32) {
        for (int t = 0; t < 2; t++) {
            [enc setComputePipelineState:C->kvq];
            [enc setBuffer:(t == 0 ? A->kn : A->vnew) offset:0 atIndex:0];
            [enc setBuffer:(t == 0 ? A->kv : A->vv) offset:0 atIndex:1];
            [enc setBytes:&kv_dim length:4 atIndex:2];
            [enc setBytes:&pos length:4 atIndex:3];
            [enc setBytes:&A->kv_fmt length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kv_dim / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else {
        ml_vcopy_enc(enc, C, A->kn, 0, A->kv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
        ml_vcopy_enc(enc, C, A->vnew, 0, A->vv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
    }
    ml_attn_enc_b(enc, C, L, A, n_sel, true);
    // timing diagnostics (wrong drafts): SG_MTP_NOEXP=1 leaves out the
    // block's FFN, SG_MTP_NOHEAD=1 its head
    static int noexp = -1, nohead = -1;
    if (noexp < 0) { noexp = getenv("SG_MTP_NOEXP") != NULL; nohead = getenv("SG_MTP_NOHEAD") != NULL; }
    C->capture = false;   // cap_buf covers the trunk only
    if (!noexp) ml_ffn_encode_x(C, enc, L, A, 0);
    C->capture = cap;
    // SG_MTP_VOCAB=n: the draft only scores token ids below n (a draft only
    // has to be likely; the trunk verifies it). 0 or unset: the full vocab.
    static uint32_t nv = 0;
    if (nv == 0) {
        nv = getenv("SG_MTP_VOCAB") ? (uint32_t)atoi(getenv("SG_MTP_VOCAB")) : 0;
        if (nv == 0 || nv > h->n_vocab) nv = h->n_vocab;
        nv -= nv % 4;
    }
    if (!nohead) {
        ml_hc_final(enc, C, &M->H, A);
        const ml_mat head = ml_rows(&M->H.lm_head, 0, nv);
        ml_mv_fast(C, enc, &head, A->mixed, 0, M->H.logits, 0);
    }
    [enc endEncoding];
    const double tc = now_s();
    [cb commit];
    ml_io_flush(C);
    [cb waitUntilCompleted];
    static int trace = -1, n_tr = 0;
    if (trace < 0) trace = getenv("SG_MTP_TRACE") != NULL;
    if (trace && n_tr++ < 6)
        fprintf(stderr, "mtp trace pos %u: wall %.2f ms, gpu %.2f ms, commit->start %.2f ms\n", pos,
                (now_s() - tc) * 1e3, (cb.GPUEndTime - cb.GPUStartTime) * 1e3,
                (cb.GPUStartTime - mt_s()) * 1e3 + (now_s() - tc) * 1e3);
    A->topk_i = ti;
    A->topk_p = tp;
    A->topk_off = toff;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "mtp: draft command buffer failed: %s\n", [[cb.error description] UTF8String]);
        return false;
    }
    const float *lg = (const float *)[M->H.logits contents];
    *draft = ml_argmax(lg, nv);
    return true;
}

// Past the indexer's select-all range the onecb path cannot run, but its KV
// mirror then holds the only current copy: blit it back into the host buffers
// once so the host path can continue.
static bool ml_kv_unmirror(ml_ctx *C, ml_layer_state *ST, uint32_t pos) {
    const uint32_t kv_dim = C->h->n_head_kv * C->h->n_embd_head_k;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    const NSUInteger used = (NSUInteger)pos * kv_dim * sizeof(float);
    id<MTLComputeCommandEncoder> ce = nil;
    for (uint32_t il = 0; il < C->h->n_layer; il++) {
        if (C->h->is_recr[il] || ST[il].kv_dev == nil) continue;
        if (ST[il].kv_dev_fmt != ML_KV_F32) {
            if (ce == nil) ce = [cb computeCommandEncoder];
            for (int t = 0; t < 2; t++) {
                [ce setComputePipelineState:C->kvqd];
                [ce setBuffer:(t == 0 ? ST[il].kv_dev : ST[il].vv_dev) offset:0 atIndex:0];
                [ce setBuffer:(t == 0 ? ST[il].kv : ST[il].vv) offset:0 atIndex:1];
                [ce setBytes:&kv_dim length:4 atIndex:2];
                [ce setBytes:&ST[il].kv_dev_fmt length:4 atIndex:3];
                [ce dispatchThreadgroups:MTLSizeMake(kv_dim / 32, pos, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        } else {
            [be copyFromBuffer:ST[il].kv_dev sourceOffset:0 toBuffer:ST[il].kv destinationOffset:0 size:used];
            [be copyFromBuffer:ST[il].vv_dev sourceOffset:0 toBuffer:ST[il].vv destinationOffset:0 size:used];
        }
    }
    [ce endEncoding];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    printf("\nonecb: KV returned to host memory at pos %u\n", pos);
    return true;
}

// Decode after a tiled prompt needs none of the tile's buffers. Their VRAM takes
// whole host chunks, the most used ones first: a chunk is the same records at
// the same offsets behind another buffer, so nothing else changes. The driver
// remaps host memory on every token once a token's buffers map more than
// ~5.8 GiB of it (100 tokens: 3.1 s at 5.76 GiB, 6.1 s at 5.94), and the RAM
// goes back to the system. SG_LEND=0: off.
static bool ml_tile_lend(ml_ctx *C, ml_store *S, ml_tile *B) {
    const double t0 = now_s();
    id<MTLBuffer> done[] = { B->res, B->xn, B->gate, B->di_a, B->di_f, B->mixed, B->qkvz, B->ba, B->decay, B->beta,
                             B->conv, B->attn, B->tmp, B->normed, B->out, B->logits, B->h1, B->h2, B->eout, B->so,
                             B->su, B->sd, B->preg, B->st_res, B->st_mixed, B->st_dif, B->topk_i, B->topk_p,
                             B->tok_idx, B->inv, B->grp, B->qfull, B->qn, B->gatev, B->kn, B->vnew, B->aout, B->kbuf,
                             B->vbuf, B->idxq, B->ipool, B->iscore, B->iblk, B->idxraw, B->ple_sh, B->ple_emb, B->pkey,
                             B->pq, B->pval, B->pgated, B->pconv, B->stg[0], B->stg[1], g_mm_unp, g_dot_x };
    const uint64_t room = B->act_bytes + B->stg[0].length + B->stg[1].length;
    if (room < ML_HOST_CHUNK) return true;
    for (int b = 0; b < 2; b++) (void)ml_t_stage_wait(B, b);
    for (size_t i = 0; i < sizeof(done) / sizeof(done[0]); i++) [done[i] setPurgeableState:MTLPurgeableStateEmpty];
    B->cap = 0;   // unusable from here on
    g_mm_unp = nil;
    g_dot_x = nil;
    double use[ML_MAX_CHUNKS] = { 0 };
    for (uint32_t i = 0; i < S->n_load * C->h->n_expert; i++)
        if (S->loc[i].tier == 0) use[S->loc[i].host_off / ML_HOST_CHUNK] += S->pfreq[i] + 1e-6;
    uint32_t n = 0, moved_c[ML_MAX_CHUNKS];
    id<MTLBuffer> dst_v[ML_MAX_CHUNKS];
    void *old_p[ML_MAX_CHUNKS];
    size_t old_len[ML_MAX_CHUNKS];
    uint64_t moved = 0;
    id<MTLCommandBuffer> cb = nil;
    id<MTLBlitCommandEncoder> be = nil;
    for (;;) {
        int32_t c = -1;
        for (uint32_t i = 0; i < S->n_host_chunks; i++)
            if (S->host_wired[i] != NULL && moved + S->host_chunks[i].length <= room && (c < 0 || use[i] > use[c])) {
                double have, rm = 1;
                if (g_ram.dec) ml_ram_left(C, S, NULL, i, &have, &rm);
                if (rm >= ML_RAM_ROOM) c = (int32_t)i;
            }
        if (c < 0) break;
        const NSUInteger len = S->host_chunks[c].length;
        id<MTLBuffer> v = [C->dev newBufferWithLength:len options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        if (v == nil) break;
        if (cb == nil) { cb = [C->queue commandBuffer]; be = [cb blitCommandEncoder]; }
        [be copyFromBuffer:S->host_chunks[c] sourceOffset:0 toBuffer:v destinationOffset:0 size:len];
        moved_c[n] = (uint32_t)c;
        dst_v[n] = v;
        old_p[n] = S->host_wired[c];
        old_len[n] = len;
        S->host_wired[c] = NULL;   // exclude from further iterations
        moved += len;
        n++;
    }
    if (cb != nil) {
        [be endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            for (uint32_t i = 0; i < n; i++) S->host_wired[moved_c[i]] = old_p[i];
            printf("decode: moving a host chunk to VRAM failed\n");
            return false;
        }
        for (uint32_t i = 0; i < n; i++) {
            ml_hold(dst_v[i]);
            S->host_chunks[moved_c[i]] = dst_v[i];
        }
        void *const *pp = old_p;
        const size_t *lp = old_len;
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            munlock(pp[i], lp[i]);
            madvise(pp[i], lp[i], MADV_FREE);
            free(pp[i]);
        });
    }
    uint64_t left = 0;
    for (uint32_t i = 0; i < S->n_host_chunks; i++) if (S->host_wired[i] != NULL) left += S->host_chunks[i].length;
    printf("decode: %u host chunks (%.2f GiB) moved into the prompt's VRAM in %.2f s, %.2f GiB of experts left in RAM\n",
           n, (double)moved / 1073741824.0, now_s() - t0, (double)left / 1073741824.0);
    return true;
}

// ---- sessions (SG_SESSION=file) --------------------------------------------
// The sequence state after a run, so that a prompt which continues the same
// text only processes its new tokens. K/V rows and pooled indexer keys are
// append-only, so one copy serves every position. The recurrent state is not:
// a prompt can only resume at a checkpoint of it. Checkpoints are taken at the
// starts of the last two prompt tiles (chat templates tend to change the last
// tokens of a prompt on the next turn), after the prompt and after the output.
// Needs KV in VRAM (g_kv_dev). The file holds the conversation's token ids.
#define ML_CKPTS 4
typedef struct {
    uint32_t pos;            // positions processed; 0 = empty
    uint32_t pad;
    int64_t prev_tok[8];
} ml_ckpt;
typedef struct {
    char magic[8];
    uint64_t model_bytes, rec_bytes;
    uint32_t n_tensors, n_layer, kv_fmt, kv_dim, idx_dim, n_toks;
    ml_ckpt ck[ML_CKPTS];
} ml_sess_hdr;
typedef struct {
    const char *path;        // NULL: off
    ml_sess_hdr hd;
    uint32_t *toks;          // [g_ctx] tokens of the positions processed
    id<MTLBuffer> rec[ML_CKPTS];
} ml_sess;

// The recurrent buffers of a layer, and its unfinished indexer block.
static uint32_t ml_rec_parts(const ml_layer_state *st, id<MTLBuffer> __strong out[3]) {
    uint32_t n = 0;
    if (st->conv_state != nil) out[n++] = st->conv_state;
    if (st->ssm_state != nil) out[n++] = st->ssm_state;
    if (st->ple_hist != nil) out[n++] = st->ple_hist;
    return n;
}
static bool ml_sess_init(ml_ctx *C, ml_sess *Z, ml_layer_state *ST) {
    const sg_hparams *h = C->h;
    memset(&Z->hd, 0, sizeof(Z->hd));
    memcpy(Z->hd.magic, "SGSESS1", 8);
    Z->hd.n_tensors = (uint32_t)sg_gguf_n_tensors(C->m->g);
    for (uint32_t i = 0; i < Z->hd.n_tensors; i++) Z->hd.model_bytes += sg_gguf_tensor_nbytes(sg_gguf_tensor_at(C->m->g, i));
    Z->hd.n_layer = h->n_layer;
    Z->hd.kv_fmt = ml_kv_type();
    Z->hd.kv_dim = h->n_head_kv * h->n_embd_head_k;
    Z->hd.idx_dim = h->indexer_head_size;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        id<MTLBuffer> b[3];
        const uint32_t n = ml_rec_parts(&ST[il], b);
        for (uint32_t i = 0; i < n; i++) Z->hd.rec_bytes += b[i].length;
        if (!h->is_recr[il]) Z->hd.rec_bytes += (uint64_t)ML_RAW_ROWS * h->indexer_head_size * 4;
    }
    Z->toks = calloc(g_ctx, sizeof(uint32_t));
    bool ok = Z->toks != NULL;
    for (int i = 0; i < ML_CKPTS; i++) {
        Z->rec[i] = [C->dev newBufferWithLength:Z->hd.rec_bytes options:MTLResourceStorageModeShared];
        ok = ok && Z->rec[i] != nil;
    }
    return ok;
}
// Copies the recurrent state to (save) or from checkpoint slot i. The GPU must
// be idle: these buffers are not hazard-tracked.
static bool ml_sess_rec(ml_ctx *C, ml_sess *Z, ml_layer_state *ST, int i, bool save) {
    const sg_hparams *h = C->h;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    NSUInteger off = 0;
    const NSUInteger raw = (NSUInteger)ML_RAW_ROWS * h->indexer_head_size * 4;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        id<MTLBuffer> b[3];
        const uint32_t n = ml_rec_parts(&ST[il], b);
        for (uint32_t j = 0; j < n; j++) {
            if (save) [be copyFromBuffer:b[j] sourceOffset:0 toBuffer:Z->rec[i] destinationOffset:off size:b[j].length];
            else      [be copyFromBuffer:Z->rec[i] sourceOffset:off toBuffer:b[j] destinationOffset:0 size:b[j].length];
            off += b[j].length;
        }
        if (h->is_recr[il]) continue;
        uint8_t *q = (uint8_t *)[Z->rec[i] contents] + off;
        if (save) memcpy(q, ST[il].idx_raw_h, raw); else memcpy(ST[il].idx_raw_h, q, raw);
        off += raw;
    }
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status != MTLCommandBufferStatusError;
}
static bool ml_sess_ckpt(ml_ctx *C, ml_sess *Z, ml_layer_state *ST, int i, uint32_t pos, const int64_t *prev_tok) {
    if (!ml_sess_rec(C, Z, ST, i, true)) return false;
    Z->hd.ck[i].pos = pos;
    memcpy(Z->hd.ck[i].prev_tok, prev_tok, sizeof(Z->hd.ck[i].prev_tok));
    return true;
}
// Layer il's K/V rows and pooled keys of the first n positions, to or from f.
static bool ml_sess_layer(ml_ctx *C, ml_layer_state *st, uint32_t ratio, const ml_sess_hdr *hd, uint32_t n_file,
                          uint32_t n, id<MTLBuffer> tmp, FILE *f, bool save) {
    const size_t row = ml_kv_row_bytes(hd->kv_fmt, hd->kv_dim), prow = (size_t)hd->idx_dim * 4;
    id<MTLBuffer> b[3] = { st->kv_dev, st->vv_dev, st->pool_dev };
    for (int i = 0; i < 3; i++) {
        if (i == 2 && ratio == 0) break;
        const size_t rows = i < 2 ? n : n / ratio, rb = i < 2 ? row : prow, frows = i < 2 ? n_file : n_file / ratio;
        if (!save && (fread([tmp contents], rb, rows, f) != rows ||
                      fseeko(f, (off_t)((frows - rows) * rb), SEEK_CUR) != 0)) return false;
        if (rows > 0) {
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:(save ? b[i] : tmp) sourceOffset:0 toBuffer:(save ? tmp : b[i]) destinationOffset:0 size:rows * rb];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;
        }
        if (save && fwrite([tmp contents], rb, rows, f) != rows) return false;
        if (!save && i == 2) {   // the host's copies
            memcpy([st->idx_pool contents], [tmp contents], rows * rb);
            memcpy(st->idx_pool_h, [tmp contents], rows * rb);
        }
    }
    return true;
}
static id<MTLBuffer> ml_sess_tmp(ml_ctx *C, const ml_sess_hdr *hd, uint32_t n) {
    size_t b = (size_t)n * ml_kv_row_bytes(hd->kv_fmt, hd->kv_dim);
    if (b < (size_t)n * hd->idx_dim * 4) b = (size_t)n * hd->idx_dim * 4;
    return [C->dev newBufferWithLength:b + 4096 options:MTLResourceStorageModeShared];
}
static bool ml_sess_save(ml_ctx *C, ml_sess *Z, ml_layer_state *ST, uint32_t pos) {
    const sg_hparams *h = C->h;
    const double t0 = now_s();
    char tmpn[1100];
    const int tn = snprintf(tmpn, sizeof(tmpn), "%s.tmp.XXXXXX", Z->path);
    const int fd = (tn > 0 && (size_t)tn < sizeof(tmpn)) ? mkstemp(tmpn) : -1;
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
    if (f == NULL) { if (fd >= 0) { close(fd); unlink(tmpn); } fprintf(stderr, "session: %s: %s\n", tmpn, strerror(errno)); return false; }
    Z->hd.n_toks = pos;
    id<MTLBuffer> tmp = ml_sess_tmp(C, &Z->hd, pos);
    bool ok = tmp != nil && fwrite(&Z->hd, sizeof(Z->hd), 1, f) == 1 && fwrite(Z->toks, 4, pos, f) == pos;
    for (int i = 0; i < ML_CKPTS && ok; i++)
        if (Z->hd.ck[i].pos > 0) ok = fwrite([Z->rec[i] contents], Z->hd.rec_bytes, 1, f) == 1;
    for (uint32_t il = 0; il < h->n_layer && ok; il++)
        if (!h->is_recr[il]) ok = ml_sess_layer(C, &ST[il], h->compress_ratio[il], &Z->hd, pos, pos, tmp, f, true);
    const double mb = (double)ftello(f) / 1e6;
    ok = fclose(f) == 0 && ok;
    if (ok) ok = rename(tmpn, Z->path) == 0;
    if (!ok) { fprintf(stderr, "session: writing %s failed: %s\n", Z->path, strerror(errno)); unlink(tmpn); return false; }
    printf("session: saved %u positions, %.0f MB in %.2f s\n", pos, mb, now_s() - t0);
    return true;
}
// Restores the longest checkpoint that is a proper prefix of the prompt and
// returns its position (0: none, the state is untouched). *fail is set when
// the state was partly overwritten.
static uint32_t ml_sess_load(ml_ctx *C, ml_sess *Z, ml_layer_state *ST, const uint32_t *prompt, uint32_t n_prompt,
                             int64_t *prev_tok, bool *fail) {
    const sg_hparams *h = C->h;
    const double t0 = now_s();
    FILE *f = fopen(Z->path, "rb");
    if (f == NULL) { printf("session: %s not found, starting fresh\n", Z->path); return 0; }
    ml_sess_hdr hd;
    const bool same = fread(&hd, sizeof(hd), 1, f) == 1 && memcmp(hd.magic, Z->hd.magic, 8) == 0 &&
                      hd.model_bytes == Z->hd.model_bytes && hd.rec_bytes == Z->hd.rec_bytes &&
                      hd.n_tensors == Z->hd.n_tensors && hd.n_layer == Z->hd.n_layer && hd.kv_fmt == Z->hd.kv_fmt &&
                      hd.kv_dim == Z->hd.kv_dim && hd.idx_dim == Z->hd.idx_dim && hd.n_toks <= ML_CTX_MAX;
    uint32_t *toks = same ? malloc((size_t)hd.n_toks * 4 + 4) : NULL;
    if (toks == NULL || fread(toks, 4, hd.n_toks, f) != hd.n_toks) {
        printf("session: %s is for another model or KV format, starting fresh\n", Z->path);
        free(toks); fclose(f);
        return 0;
    }
    uint32_t common = 0;
    while (common < hd.n_toks && common < n_prompt && toks[common] == prompt[common]) common++;
    free(toks);
    int best = -1, n_ck = 0, best_i = 0;
    for (int i = 0; i < ML_CKPTS; i++) {
        const uint32_t p = hd.ck[i].pos;
        if (p == 0) continue;
        if (p <= common && p < n_prompt && p <= hd.n_toks && (best < 0 || p > hd.ck[best].pos)) { best = i; best_i = n_ck; }
        n_ck++;
    }
    if (best < 0) {
        printf("session: %u tokens in common, no checkpoint within them, starting fresh\n", common);
        fclose(f);
        return 0;
    }
    const uint32_t pos = hd.ck[best].pos;
    id<MTLBuffer> tmp = ml_sess_tmp(C, &hd, pos);
    const off_t base = ftello(f);
    bool ok = tmp != nil && fseeko(f, base + (off_t)best_i * (off_t)hd.rec_bytes, SEEK_SET) == 0 &&
              fread([Z->rec[0] contents], hd.rec_bytes, 1, f) == 1 &&
              fseeko(f, base + (off_t)n_ck * (off_t)hd.rec_bytes, SEEK_SET) == 0;
    for (uint32_t il = 0; il < h->n_layer && ok; il++)
        if (!h->is_recr[il]) ok = ml_sess_layer(C, &ST[il], h->compress_ratio[il], &hd, hd.n_toks, pos, tmp, f, false);
    ok = ok && ml_sess_rec(C, Z, ST, 0, false);
    fclose(f);
    if (!ok) { printf("session: reading %s failed\n", Z->path); *fail = true; return 0; }
    memcpy(prev_tok, hd.ck[best].prev_tok, sizeof(hd.ck[best].prev_tok));
    printf("session: resumed at position %u of %u (%u tokens in common) in %.2f s\n", pos, n_prompt, common, now_s() - t0);
    return pos;
}

// ---- serve: one loaded model, g_slots conversations, many turns --------------
// `metalaxc serve MODEL` (tools/serve.py talks to it). Requests are lines on
// stdin, answers lines on the original stdout; diagnostics go to stderr.
//   E BYTES\n<text>               -> I N id...            (plain text to tokens)
//   G MAX TEMP TOP_P TOP_K SEED N id...  -> R start n slot  (resumed at start)
//                                    P done n             (prompt progress)
//                                    T id                 (one per token)
//                                    D reason pos n_out prompt_s decode_s
//   X  during G: stop. The state stays usable, and the same prompt followed by
//      the tokens sent so far goes on where it stopped.
//   F message: the engine failed and exits.
// The sequence state lives in the KV buffers and in ml_sess's checkpoints (no
// file): a prompt that continues a kept one only reads its new tokens.
#define ML_SV_IM_END 248046
#define ML_SV_END_TEXT 248044
#define ML_SV_TAIL 24   // so few new tokens go through decode: no buffers change hands

// Decode's swaps in flight land, and none is left to replay: afterwards the
// tiles may move experts.
static bool ml_sv_settle(ml_ctx *C, ml_store *S) {
    ml_io_flush(C);
    if (!C->promo_async || C->dma_seq == 0) return true;
    if (!ml_ram_io_done(C)) return false;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (C->dma_seq >= 2) ml_promo_fill_encode(C, S, enc, C->dma_seq - 2);
    ml_promo_fill_encode(C, S, enc, C->dma_seq - 1);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    C->fills_last = false;
    C->n_pin3 = 0;
    ml_xtab_sync(C, S);
    return cb.status != MTLCommandBufferStatusError;
}

// Undoes ml_tile_lend: the chunks it moved (lent[]) go back to host memory and
// the tile's buffers get their VRAM again, with undefined contents.
static bool ml_sv_unlend(ml_ctx *C, ml_store *S, ml_tile *B, bool *lent, uint32_t cap, id<MTLBuffer> unp, id<MTLBuffer> dotx) {
    if (B->cap != 0) return true;
    for (uint32_t c = 0; c < S->n_host_chunks; c++) {
        if (!lent[c]) continue;
        @autoreleasepool {
            id<MTLBuffer> v = S->host_chunks[c];
            const size_t len = v.length;
            void *p = NULL;
            if (posix_memalign(&p, 16384, len) != 0) return false;
            if (mlock(p, len) != 0) fprintf(stderr, "serve: host chunk %u is not wired: %s\n", c, strerror(errno));
            id<MTLBuffer> b = [C->dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared |
                               (S->host_track ? MTLResourceHazardTrackingModeTracked : MTLResourceHazardTrackingModeUntracked) deallocator:nil];
            if (b == nil) { munlock(p, len); free(p); return false; }
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:v sourceOffset:0 toBuffer:b destinationOffset:0 size:len];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;
            S->host_chunks[c] = b;
            S->host_wired[c] = p;
            lent[c] = false;
            CFRelease((__bridge CFTypeRef)v);   // ml_tile_lend's ml_hold
        }
    }
    id<MTLBuffer> back[] = { B->res, B->xn, B->gate, B->di_a, B->di_f, B->mixed, B->qkvz, B->ba, B->decay, B->beta,
                             B->conv, B->attn, B->tmp, B->normed, B->out, B->logits, B->h1, B->h2, B->eout, B->so,
                             B->su, B->sd, B->preg, B->st_res, B->st_mixed, B->st_dif, B->topk_i, B->topk_p,
                             B->tok_idx, B->inv, B->grp, B->qfull, B->qn, B->gatev, B->kn, B->vnew, B->aout, B->kbuf,
                             B->vbuf, B->idxq, B->ipool, B->iscore, B->iblk, B->idxraw, B->ple_sh, B->ple_emb, B->pkey,
                             B->pq, B->pval, B->pgated, B->pconv, B->stg[0], B->stg[1], unp, dotx };
    for (size_t i = 0; i < sizeof(back) / sizeof(back[0]); i++) [back[i] setPurgeableState:MTLPurgeableStateNonVolatile];
    g_mm_unp = unp;
    g_dot_x = dotx;
    B->stg_layer[0] = B->stg_layer[1] = -1;
    B->cap = cap;
    return true;
}

// Decode evicts across the layers of a class, so a layer can end up with more
// host records than the tile's staging buffer holds (stg_cap, sized for the
// even split at load). The rest would be read in place: 40x slower, and not at
// all from a chunk given back. Moves the most used host records of such layers
// into slots of layers that have residents to spare. Nothing may be in flight.
static bool ml_sv_even(ml_ctx *C, ml_store *S, ml_tile *B) {
    enum { BATCH = 16 };
    const uint32_t ne = C->h->n_expert, nl = C->h->n_layer;
    if (B->stg_cap == 0 || B->stg_cap >= ne) return true;
    const uint32_t least = ne - B->stg_cap;   // residents a layer needs
    const double t0 = now_s();
    uint32_t have[SG_MAX_LAYERS] = { 0 }, moved = 0, short_l = 0;
    for (uint32_t i = 0; i < nl * ne; i++) have[i / ne] += S->loc[i].tier == 1;
    for (uint32_t il = 0; il < nl; il++) short_l += have[il] < least;
    if (short_l == 0) return true;
    const uint64_t st = B->stg_rec;
    id<MTLBuffer> tmp = [C->dev newBufferWithLength:(NSUInteger)(2 * BATCH * st) options:MTLResourceStorageModeShared];
    if (tmp == nil) return false;
    for (bool more = true; more;) @autoreleasepool {
        struct { uint32_t in, c; uint64_t slot_at, hole; } sw[BATCH];
        uint32_t n = 0;
        more = false;
        for (uint32_t il = 0; il < nl && n < BATCH; il++) {
            const uint32_t c = S->cls_of_layer[il];
            while (have[il] < least && n < BATCH) {
                int32_t hot = -1, cold = -1;
                for (uint32_t e = 0; e < ne; e++) {
                    const uint32_t i = il * ne + e;
                    if (S->loc[i].tier == 0 && (hot < 0 || S->pfreq[i] > S->pfreq[hot])) hot = (int32_t)i;
                }
                for (uint32_t j = 0; j < S->cls[c].n_slots; j++) {
                    const ml_slot *sl = &S->slots[c][j];
                    if (!sl->valid || sl->pinned || sl->own.layer >= nl || have[sl->own.layer] <= least) continue;
                    const uint32_t i = sl->own.layer * ne + sl->own.expert;
                    if (cold < 0 || S->pfreq[i] < S->pfreq[cold]) cold = (int32_t)i;
                }
                if (hot < 0 || cold < 0) break;   // the class has no more to give
                const uint32_t slot = S->loc[cold].slot;
                const uint64_t hole = S->loc[hot].host_off;
                sw[n].in = (uint32_t)hot;
                sw[n].c = c;
                sw[n].slot_at = S->cls[c].base + (uint64_t)slot * S->cls[c].slot_bytes;
                sw[n++].hole = hole;
                have[(uint32_t)cold / ne]--;
                have[il]++;
                S->loc[cold].tier = 0;
                S->loc[cold].host_off = hole;
                S->loc[hot].tier = 1;
                S->loc[hot].cls = (uint8_t)c;
                S->loc[hot].slot = slot;
                S->slots[c][slot].own = (ml_owner){ (uint16_t)il, (uint16_t)((uint32_t)hot % ne) };
                S->slots[c][slot].use_gen = ++S->gen;
                more = true;
            }
        }
        if (n == 0) break;
        // a batch may touch a slot or a hole twice only if a record moved twice:
        // it cannot, a layer is short or has some to spare, never both
        for (int phase = 0; phase < 2; phase++) {
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (uint32_t j = 0; j < n; j++) {
                const NSUInteger rec = (NSUInteger)S->cls[sw[j].c].slot_bytes, out = (NSUInteger)(2 * j * st), in = out + (NSUInteger)st;
                const uint32_t ch = (uint32_t)(sw[j].hole / ML_HOST_CHUNK);
                const NSUInteger at = (NSUInteger)(sw[j].hole % ML_HOST_CHUNK);
                if (phase == 0) {
                    [be copyFromBuffer:S->arena sourceOffset:(NSUInteger)sw[j].slot_at toBuffer:tmp destinationOffset:out size:rec];
                    if (!g_ram.gone[ch]) [be copyFromBuffer:S->host_chunks[ch] sourceOffset:at toBuffer:tmp destinationOffset:in size:rec];
                } else {
                    if (!g_ram.gone[ch]) [be copyFromBuffer:tmp sourceOffset:out toBuffer:S->host_chunks[ch] destinationOffset:at size:rec];
                    [be copyFromBuffer:tmp sourceOffset:in toBuffer:S->arena destinationOffset:(NSUInteger)sw[j].slot_at size:rec];
                }
            }
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;
            for (uint32_t j = 0; j < n && phase == 0; j++)   // a record of a missing chunk is in the file
                if (g_ram.gone[sw[j].hole / ML_HOST_CHUNK] &&
                    !ml_rec_read(C, sw[j].in / ne, sw[j].in % ne, (uint8_t *)[tmp contents] + (2 * j + 1) * st)) return false;
        }
        moved += n;
    }
    uint32_t still = 0;
    for (uint32_t il = 0; il < nl; il++) still += have[il] < least;
    printf("serve: %u layers had too many experts in RAM, %u swapped in %.2f s, %u layers left\n", short_l, moved, now_s() - t0, still);
    return true;
}

// SG_SERVE_CHECK=1: every expert record where decode or a tile would read it,
// against the model file. Nothing may be in flight. ~8 GB of reads.
static bool ml_sv_check(ml_ctx *C, ml_store *S, const char *when) {
    static int on = -1;
    if (on < 0) on = getenv("SG_SERVE_CHECK") != NULL && atoi(getenv("SG_SERVE_CHECK")) != 0;
    if (!on) return true;
    if (g_ram.files == NULL && (g_ram.files = sg_stream_open(C->m->g, false)) == NULL) return false;
    enum { BATCH = 64 };
    const uint32_t ne = C->h->n_expert, total = S->n_load * ne;
    const uint64_t st = S->max_rec;
    id<MTLBuffer> got = [C->dev newBufferWithLength:BATCH * st options:MTLResourceStorageModeShared];
    uint8_t *want = malloc(BATCH * st);
    if (got == nil || want == NULL) { free(want); return false; }
    uint32_t bad[2] = { 0 }, seen[2] = { 0 };
    bool done = true;
    for (uint32_t i0 = 0; i0 < total && done; i0 += BATCH) @autoreleasepool {
        const uint32_t n = total - i0 < BATCH ? total - i0 : BATCH;
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (uint32_t j = 0; j < n; j++) {
            const ml_loc *l = &S->loc[i0 + j];
            const uint32_t c = S->cls_of_layer[(i0 + j) / ne];
            if (l->tier != 1 && g_ram.gone[l->host_off / ML_HOST_CHUNK]) continue;
            [be copyFromBuffer:l->tier == 1 ? S->arena : S->host_chunks[l->host_off / ML_HOST_CHUNK]
                  sourceOffset:(NSUInteger)(l->tier == 1 ? S->cls[c].base + (uint64_t)l->slot * S->cls[c].slot_bytes : l->host_off % ML_HOST_CHUNK)
                      toBuffer:got destinationOffset:(NSUInteger)(j * st) size:(NSUInteger)S->cls[c].slot_bytes];
        }
        [be endEncoding];
        [cb commit];
        __block _Atomic bool ok = true;
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
            if (!ml_rec_read(C, (i0 + (uint32_t)j) / ne, (i0 + (uint32_t)j) % ne, want + j * st)) ok = false;
        });
        [cb waitUntilCompleted];
        done = ok && cb.status != MTLCommandBufferStatusError;
        if (!done) fprintf(stderr, "check %s: from layer %u expert %u: file %s, copy %s\n", when, i0 / ne, i0 % ne, ok ? "ok" : "failed",
                           cb.status == MTLCommandBufferStatusError ? cb.error.localizedDescription.UTF8String : "ok");
        for (uint32_t j = 0; j < n && done; j++) {
            const ml_loc *l = &S->loc[i0 + j];
            const uint32_t il = (i0 + j) / ne;
            if (l->tier != 1 && g_ram.gone[l->host_off / ML_HOST_CHUNK]) continue;
            seen[l->tier == 1]++;
            const uint8_t *a = (const uint8_t *)[got contents] + j * st, *b = want + j * st;
            uint64_t len = 0;
            for (int p = 0; p < 3; p++) {
                static const char *const EXP[] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
                len += sg_gguf_tensor_nbytes(sg_model_findf(C->m, "blk.%u.%s", il, EXP[p])) / ne;
            }
            if (memcmp(a, b, (size_t)len) == 0) continue;
            uint64_t at = 0;
            while (a[at] == b[at]) at++;
            if (bad[0] + bad[1] < 12)
                fprintf(stderr, "check %s: layer %u expert %u in %s %u differs from byte %llu\n", when, il, (i0 + j) % ne,
                        l->tier == 1 ? "VRAM slot" : "host chunk", l->tier == 1 ? l->slot : (uint32_t)(l->host_off / ML_HOST_CHUNK), (unsigned long long)at);
            bad[l->tier == 1]++;
        }
    }
    free(want);
    fprintf(stderr, "check %s: %u of %u host and %u of %u VRAM records are wrong%s, %u chunks missing\n", when,
            bad[0], seen[0], bad[1], seen[1], done ? "" : " (not finished)", g_ram.n_gone);
    return done && bad[0] + bad[1] == 0;
}

// ---- decode with a DFlash 2 drafter ----------------------------------------
// A step runs a token and the drafts after it through the trunk and keeps the
// drafts the trunk itself would have written. The kept rows reach the recurrent
// states, the expert cache and the drafter during the next step (inj of them are
// still open), or in ml_draft_flush.
typedef uint32_t (*ml_pick)(uint32_t row, void *u);   // the token after a row of a step, asked for in order
typedef struct {
    ml_few F;
    ml_tile B;   // of ML_FEW rows, so that the prompt's can be lent (ml_tile_lend)
    // While a check runs, the next draft is encoded once for every number of
    // tokens the check may keep.
    id<MTLCommandBuffer> dcb[ML_FEW + 1];
    df_mark dmk[ML_FEW + 1];
    uint32_t last[ML_FEW], inj;
    uint32_t steps, kept, rows;
    double t_draft, t_gpu, t_pick;
    // SG_DFLASH_PLAIN=1 (command line): a step whose draft is not worth a row is a
    // plain token, from position 1024 on or at the third such step in a row; then
    // 1, 2, 4 .. SG_DFLASH_REST plain tokens follow without a draft.
    bool to_plain, was_plain;
    uint32_t skip, idle, plain;
    id<MTLBuffer> idx_last;
    const char *emb; size_t emb_row; uint32_t emb_type;
} ml_drafts;
// One token without the check's buffers. Returns 1, 0 = failed.
static uint32_t ml_draft_plain(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_out_head *H, ml_drafts *D,
                               uint32_t tok, uint32_t pos, bool more, int64_t *prev_tok, uint32_t *out) {
    const uint32_t n = C->h->n_embd;
    float *res = (float *)[A->res contents];
    if (!sg_dequant_row(D->emb_type, D->emb + (size_t)tok * D->emb_row, res, n)) return 0;
    for (uint32_t q = 1; q < C->h->n_hc; q++) memcpy(res + (size_t)q * n, res, n * sizeof(float));
    bool pn = more && D->skip > 0;   // a token built ahead must not wait in front of a check
    C->free_run = true;
    C->pre_next = pn;
    if (!ml_ram_decode(C, S, &pn)) return 0;
    C->pre_next = pn;
    C->best_ok = false;
    if (!ml_token_onecb(C, S, LS, ST, A, tok, pos, prev_tok, D->idx_last, H, NULL)) return 0;
    out[0] = C->best_ok ? C->best : ml_argmax((const float *)[H->logits contents], C->h->n_vocab);
    C->best_ok = false;
    D->last[0] = tok;
    D->inj = 1;
    D->was_plain = true;
    D->steps++; D->plain++;
    return 1;
}

static bool ml_draft_init(ml_ctx *C, ml_drafts *D, ml_layer *LS, ml_layer_state *ST) {
    return ml_tile_init(C, &D->B, ML_FEW) && ml_few_init(C, &D->F, LS, ST);
}

// Checks whether the first `check_rows` rows of a drafted step routed any expert living
// in an unmapped (SSD) chunk from layer `start_il` on; if so, sets `*from` to the first
// missing layer, swaps them into the least-used resident host slots of their class, reads
// them from the file and returns 1 so the caller re-runs cleanly from `*from`.
static int ml_few_redo(ml_ctx *C, ml_store *S, const ml_few *F, uint32_t check_rows, bool first_scan, uint32_t *from) {
    const uint32_t k = C->h->n_expert_used, ne = C->h->n_expert, total = S->n_load * ne;
    const uint32_t *hr = (const uint32_t *)[F->h_route contents];
    uint32_t miss[SG_MAX_LAYERS * 32], n = 0;
    g_ram.tok++;
    if (first_scan) g_ram.n_hole++;
    for (uint32_t il = 0; il < C->h->n_layer; il++) {
        for (uint32_t j = 0; j < check_rows * k; j++) {
            const uint32_t e = hr[(size_t)il * 32 + j], i = il * ne + e;
            if (e >= ne) return -1;
            const bool first_seen = g_ram.stamp[i] != g_ram.tok;
            g_ram.stamp[i] = g_ram.tok;
            if (first_seen && S->loc[i].tier == 0 && g_ram.gone[S->loc[i].host_off / ML_HOST_CHUNK]) miss[n++] = i;
        }
    }
    if (n == 0) return 0;
    *from = miss[0] / ne;
    if (!ml_ram_io_done(C)) return -1;
    if (g_ram.files == NULL && (g_ram.files = sg_stream_open(C->m->g, false)) == NULL) return -1;
    uint64_t *tab = (uint64_t *)[C->xtab contents];
    for (uint32_t q = 0; q < n; q++) {
        const uint32_t c = S->cls_of_layer[miss[q] / ne];
        int32_t v = -1;
        double fv = 0;
        for (uint32_t i = 0; i < total; i++) {
            if (S->cls_of_layer[i / ne] != c) { i += ne - 1 - i % ne; continue; }
            if (S->loc[i].tier != 0 || g_ram.stamp[i] == g_ram.tok || S->host_wired[S->loc[i].host_off / ML_HOST_CHUNK] == NULL) continue;
            const double f = ml_ram_score(S, i);
            if (v < 0 || f < fv) { v = (int32_t)i; fv = f; }
        }
        if (v < 0) { fprintf(stderr, "ram: no room for a record of class %u\n", c); return -1; }
        const uint64_t o = S->loc[miss[q]].host_off, to = S->loc[v].host_off;
        S->loc[miss[q]].host_off = to;
        S->loc[v].host_off = o;
        tab[miss[q]] = S->host_chunks[to / ML_HOST_CHUNK].gpuAddress + to % ML_HOST_CHUNK;
        tab[v] = S->arena.gpuAddress + S->cls[c].base;
    }
    __block _Atomic bool ok = true;
    const uint32_t *m = miss;
    sg_cpu_apply_io(SG_CPU_PHASE_DECODE, n, ^(size_t q) {
        if (!ml_rec_read(C, m[q] / ne, m[q] % ne, ml_host_ptr(S, S->loc[m[q]].host_off))) ok = false;
    });
    g_ram.n_load += n;
    return ok ? 1 : -1;
}

static bool ml_draft_flush(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_drafts *D,
                           uint32_t pos, int64_t *prev_tok) {
    const uint32_t inj = D->inj;
    for (uint32_t r = 0; r <= ML_FEW; r++) D->dcb[r] = nil;
    if (inj == 0) return true;
    D->inj = 0;
    if (D->was_plain) { D->was_plain = false; return ml_df_run(C, NULL, 0, inj, pos - inj, NULL, NULL); }
    ml_few_keep(C, LS, ST, A, &D->B, &D->F, D->last, inj, pos - inj, prev_tok);
    return ml_few_plan(C, S, &D->F, D->F.T) && ml_df_run(C, NULL, 0, inj, pos - inj, NULL, NULL);
}

// Token `tok0` at pos and up to most - 1 drafts. out: the tokens that follow, all
// but the last one already run; returns how many, 0 = failed. more: another step
// is likely, its draft is encoded meanwhile.
static uint32_t ml_draft_step(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_out_head *H, ml_drafts *D,
                              uint32_t tok0, uint32_t pos, uint32_t most, bool more, int64_t *prev_tok, ml_pick pick, void *u, uint32_t *out) {
    static float p_min = -1;
    static bool trace, gaps, ahead, few_kept;
    if (p_min < 0) {
        p_min = getenv("SG_DFLASH_P") != NULL ? (float)atof(getenv("SG_DFLASH_P")) : 0.35f;
        trace = getenv("SG_DFLASH_TRACE") != NULL; gaps = getenv("SG_DFLASH_GAP") != NULL; few_kept = getenv("SG_FEW_KEPT") != NULL;
        // SG_DFLASH_AHEAD=0: nothing is encoded before its input is known (nor while profiling: samples go in encoding order)
        ahead = !TP.on && (getenv("SG_DFLASH_AHEAD") == NULL || atoi(getenv("SG_DFLASH_AHEAD")) != 0);
    }
    ml_few *const F = &D->F;
    ml_tile *const B = &D->B;
    const uint32_t inj = D->inj;
    if (most > g_df_n + 1) most = g_df_n + 1;
    if (most > g_ctx - pos) most = g_ctx - pos;   // rows past the context are never run
    if (most == 0) return 0;
    const double a0 = now_s(), gpu0 = F->gpu;
    const uint64_t exp0 = F->n_exp, cold0 = F->n_cold;   // the plan counts, so these are the step before's
    uint32_t tok[ML_FEW] = { tok0 };
    float pr[8] = { 0 }, pc = 1.0f;
    bool ok = true;
    id<MTLCommandBuffer> draft = nil;
    const bool one = D->to_plain && pick == NULL && ml_onecb_ok(C, LS, pos), resting = one && D->skip > 0;
    if (resting) {
        D->skip--;
        if (inj > 0) [ml_df_encode(C, NULL, inj, pos - inj) commit];
    } else if (most > 1) {
        ok = ml_df_embed(C, tok0);
        if (inj > 0 && D->dcb[inj] != nil) { draft = D->dcb[inj]; df_set(g_df, D->dmk[inj]); }
        else draft = ml_df_encode(C, H, inj, pos - inj);
        [draft commit];
    } else if (inj > 0) ok = ml_df_run(C, NULL, 0, inj, pos - inj, NULL, NULL);
    for (uint32_t r = 0; r <= ML_FEW; r++) D->dcb[r] = nil;
    if (inj > 0 && D->was_plain) D->inj = 0;
    else if (inj > 0) {   // the rest of the last step, beside the draft
        ml_few_keep(C, LS, ST, A, B, F, D->last, inj, pos - inj, prev_tok);
        ml_few_trace(S, F, C->h->n_layer, inj);
        // every token's experts count, a rejected draft's too: counting only the kept
        // ones raised cold reads from 144 to 182 a step
        ok = ok && ml_few_plan(C, S, F, few_kept ? inj : F->T);
        D->inj = 0;
    }
    D->was_plain = false;
    if (resting) return ok ? ml_draft_plain(C, S, LS, ST, A, H, D, tok0, pos, more, prev_tok, out) : 0;
    // while the draft runs, the first layers of the check for every number of drafts it may take
    ml_few_cbs K[ML_FEW + 1];
    memset((void *)K, 0, sizeof(K));
    for (uint32_t T = 1; T <= most && ok; T++) {
        K[T].T = T; K[T].pos0 = pos;
        if (ahead) ok = ml_few_encode(C, S, LS, ST, A, B, F, &K[T], ML_FEW_AHEAD, H, false);
    }
    if (draft != nil) {
        uint32_t dr[DF_MAX_BLOCK];
        ok = ml_df_wait(draft) && ok;
        const double a1 = now_s();
        ok = ok && df_pick(g_df, tok0, ml_df_rows(), dr, pr);
        for (uint32_t i = 1; i < most && ok; i++) tok[i] = dr[i - 1];
        D->t_pick += now_s() - a1;
        D->t_gpu += g_df_gpu;
    }
    if (!ok) return 0;
    // a draft is checked while the chance that it and all before it hold is worth its row
    uint32_t T = 1;
    while (T < most && (pc *= pr[T - 1]) >= p_min) T++;
    D->rows += T - 1;
    D->t_draft += now_s() - a0;
    D->idle = T > 1 ? 0 : D->idle + (draft != nil);
    if (T == 1 && one && draft != nil && (pos >= 1024 || D->idle >= 3)) {
        static int rest = -1;
        if (rest < 0) rest = getenv("SG_DFLASH_REST") != NULL ? atoi(getenv("SG_DFLASH_REST")) : 8;
        if (D->idle >= 3) D->skip = D->idle < 8 ? 1u << (D->idle - 3) : 32;
        if (D->skip > (uint32_t)rest) D->skip = (uint32_t)rest;
        return ml_draft_plain(C, S, LS, ST, A, H, D, tok0, pos, more, prev_tok, out);
    }
    ok = ml_few_commit(C, S, LS, ST, A, B, F, &K[T], tok, prev_tok, H);
    for (uint32_t r = 1; ahead && more && ok && r <= T; r++) {
        const df_mark m = df_get(g_df);
        D->dcb[r] = ml_df_encode(C, H, r, pos);
        D->dmk[r] = df_get(g_df);
        df_set(g_df, m);
    }
    if (!ok || !ml_few_wait(F, &K[T])) return 0;
    uint32_t r = 0;
    if (g_ram.n_gone > 0) {
        const double tr = now_s();
        int again;
        bool redone = false;
        for (;;) {
            uint32_t check_rows = T;
            if (pick == NULL) {
                // Causal: if rows 0..r0 (up to first mismatch) have no missing experts, rejected rows r0+1..T-1 need no redo.
                uint32_t r0 = 0;
                for (;; r0++) {
                    float dummy_gap = 0;
                    const uint32_t tk = df_best_of(g_df, F->best, r0, &dummy_gap);
                    if (r0 + 1 == T || tok[r0 + 1] != tk) break;
                }
                check_rows = r0 + 1;
            }
            uint32_t from = 0;
            again = ml_few_redo(C, S, F, check_rows, !redone, &from);
            if (again != 1) break;
            for (uint32_t q = 0; q <= ML_FEW; q++) D->dcb[q] = nil;
            for (uint32_t il = from; il < C->h->n_layer; il++) if (C->h->is_recr[il]) ml_few_swap(&ST[il]);
            ml_few_cbs R = { .T = T, .pos0 = pos, .next = from, .again = true };
            if (!ml_few_encode(C, S, LS, ST, A, B, F, &R, C->h->n_layer, H, true)) return 0;
            for (uint32_t il = from; il < C->h->n_layer; il++) if (C->h->is_recr[il]) ml_few_swap(&ST[il]);
            if (!ml_few_wait(F, &R)) return 0;
            g_ram.n_redo++;
            redone = true;
        }
        if (again < 0) { fprintf(stderr, "dflash: reading missing experts failed at pos %u\n", pos); return 0; }
        if (redone) g_ram.t_redo += now_s() - tr;
    } else if (g_ram.dec) {
        const uint32_t *hr = (const uint32_t *)[F->h_route contents];
        const uint32_t k = C->h->n_expert_used, ne = C->h->n_expert;
        g_ram.tok++;
        for (uint32_t il = 0; il < C->h->n_layer; il++)
            for (uint32_t j = 0; j < T * k; j++) {
                const uint32_t e = hr[(size_t)il * 32 + j];
                if (e < ne) g_ram.stamp[il * ne + e] = g_ram.tok;
            }
    }
    for (;; r++) {
        float gap = 0;
        out[r] = pick != NULL ? pick(r, u) : df_best_of(g_df, F->best, r, &gap);
        if (gaps) fprintf(stderr, "gap %u row %u token %u: %.4f\n", pos + r, r, out[r], gap);
        if (r + 1 == T || tok[r + 1] != out[r]) break;
    }
    if (trace) fprintf(stderr, "dflash: pos %u, drafts with p %.4f %.4f %.4f, %u checked, %u right; %.2f ms, check GPU %.2f, %u experts, %u cold\n", pos,
                       pr[0], pr[1], pr[2], T - 1, r, 1e3 * (now_s() - a0), 1e3 * (F->gpu - gpu0), (uint32_t)(F->n_exp - exp0), (uint32_t)(F->n_cold - cold0));
    memcpy(D->last, tok, sizeof(D->last));
    D->inj = r + 1;
    D->kept += r;
    D->steps++;
    return r + 1;
}
// n given tokens from pos on, nothing drafted. Returns the row of the last one in F.best and F.logits, -1 = failed.
static int ml_draft_feed(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST, ml_act *A, ml_out_head *H, ml_drafts *D,
                         const uint32_t *toks, uint32_t n, uint32_t pos, int64_t *prev_tok) {
    int row = -1;
    for (uint32_t i = 0; i < n;) @autoreleasepool {
        const uint32_t T = n - i < ML_FEW ? n - i : ML_FEW;
        ml_few_cbs K = { .T = T, .pos0 = pos + i };
        memcpy(D->last, toks + i, T * sizeof(uint32_t));
        if (!ml_few_commit(C, S, LS, ST, A, &D->B, &D->F, &K, D->last, prev_tok, H) || !ml_few_wait(&D->F, &K)) return -1;
        if (g_ram.n_gone > 0) {
            const double tr = now_s();
            int again;
            bool redone = false;
            uint32_t from = 0;
            while ((again = ml_few_redo(C, S, &D->F, T, !redone, &from)) == 1) {
                for (uint32_t il = from; il < C->h->n_layer; il++) if (C->h->is_recr[il]) ml_few_swap(&ST[il]);
                ml_few_cbs R = { .T = T, .pos0 = pos + i, .next = from, .again = true };
                if (!ml_few_encode(C, S, LS, ST, A, &D->B, &D->F, &R, C->h->n_layer, H, true)) return -1;
                for (uint32_t il = from; il < C->h->n_layer; il++) if (C->h->is_recr[il]) ml_few_swap(&ST[il]);
                if (!ml_few_wait(&D->F, &R)) return -1;
                g_ram.n_redo++;
                redone = true;
            }
            if (again < 0) return -1;
            if (redone) g_ram.t_redo += now_s() - tr;
        }
        D->inj = T;
        i += T;
        if (!ml_draft_flush(C, S, LS, ST, A, D, pos + i, prev_tok)) return -1;
        row = (int)T - 1;
    }
    return row;
}
static void ml_draft_report(ml_drafts *D, uint32_t n, double dt) {
    const double per = 1e3 / (D->steps ? D->steps : 1), k = D->steps ? D->steps : 1;
    if (D->plain > 0) printf("\ndflash: %u of the steps were plain tokens", D->plain);
    printf("\ndflash: %u tokens in %.2f s, %.1f tok/s; %u steps, %u of %u drafts right, %.2f tokens a step; %.2f ms a step: draft %.2f (GPU %.2f, choice %.2f), check GPU %.2f; %.0f experts of which %.0f cold\n",
           n, dt, n / dt, D->steps, D->kept, D->rows, (D->kept + D->steps) / k, per * dt, per * D->t_draft, per * D->t_gpu, per * D->t_pick,
           per * D->F.gpu, (double)D->F.n_exp / k, (double)D->F.n_cold / k);
    D->steps = D->kept = D->rows = D->plain = 0; D->t_draft = D->t_gpu = D->t_pick = D->F.gpu = 0; D->F.n_exp = D->F.n_cold = 0;
}

// A conversation: its tokens and checkpoints, and its own K/V rows and indexer
// keys. The recurrent buffers are shared: every request restores a checkpoint
// into them (or zeros), whichever conversation ran before.
typedef struct {
    ml_sess Z;
    ml_layer_state *ST;
    uint32_t live;           // tokens in Z.toks whose K/V rows are valid
    uint64_t used;           // when it last ran; 0 = never
} ml_chat;
static bool ml_chat_init(ml_ctx *C, ml_chat *s, ml_layer_state *ST0, bool first) {
    const uint32_t n_layer = C->h->n_layer;
    s->ST = ST0;
    if (!first) {
        s->ST = calloc(n_layer, sizeof(ml_layer_state));
        if (s->ST == NULL) return false;
        for (uint32_t il = 0; il < n_layer; il++) {
            if (C->h->is_recr[il]) s->ST[il] = ST0[il];
            else if (!ml_state_init(C, &s->ST[il], il)) return false;
        }
    }
    return ml_sess_init(C, &s->Z, s->ST);
}
// *best: the checkpoint to resume at (-1: none), *common: tokens that stay.
static ml_chat *ml_chat_pick(ml_chat *slots, const uint32_t *prompt, uint32_t n_prompt, int *best, uint32_t *common) {
    ml_chat *pick = NULL, *old = &slots[0];
    uint32_t top = 0;
    *best = -1;
    *common = 0;
    for (ml_chat *s = slots; s < slots + g_slots; s++) {
        uint32_t c = 0;
        while (c < s->live && c < n_prompt && s->Z.toks[c] == prompt[c]) c++;
        for (int i = 0; i < ML_CKPTS; i++) {
            const uint32_t p = s->Z.hd.ck[i].pos;
            if (p > top && p <= c && p < n_prompt) { top = p; pick = s; *best = i; *common = c; }
        }
        if (s->used < old->used) old = s;
    }
    return pick != NULL ? pick : old;
}
// The logits after the last prompt token, on the host.
static bool ml_head_now(ml_ctx *C, ml_out_head *H, ml_act *A) {
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    ml_hc_final(enc, C, H, A);
    ml_mv_fast(C, enc, &H->lm_head, A->mixed, 0, H->logits, 0);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status != MTLCommandBufferStatusError;
}
typedef struct { const float *lg; uint32_t n_vocab; double temp, top_p; uint32_t top_k; uint64_t *rng; } ml_sv_how;
static uint32_t ml_sv_pick(uint32_t row, void *u) {
    const ml_sv_how *k = u;
    return sg_sv_sample(k->lg + (size_t)row * k->n_vocab, k->n_vocab, k->temp, k->top_p, k->top_k, k->rng);
}
static int ml_serve(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST0, ml_act *A, ml_tile *B, ml_out_head *H, FILE *out) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, n_layer = h->n_layer, tile_cap = B->cap;
    id<MTLBuffer> const unp = g_mm_unp, dotx = g_dot_x;
#define SV_FAIL(msg) do { fprintf(out, "F %s\n", msg); fflush(out); return 1; } while (0)
    if (!g_kv_dev || tile_cap == 0 || !ml_decode_gpu_sel(h) || S->n_load != n_layer || h->n_expert != 256)
        SV_FAIL("serve needs SG_ONECB=1 SG_PREFILL_TILE=1 and this model's layout");
    char err[256];
    sg_tokenizer *tk = sg_tokenizer_init(C->m->g, err, sizeof(err));
    const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *emb_tab = sg_gguf_tensor_data(C->m->g, te);
    float *embd = malloc(n * sizeof(float));
    g_ram.stamp = calloc((size_t)S->n_load * h->n_expert, sizeof(uint32_t));
    uint32_t *prompt = malloc((size_t)g_ctx * sizeof(uint32_t)), *words = malloc((size_t)g_ctx * sizeof(uint32_t));   // words: prompt, ids of the vocabulary only
    if (tk == NULL || embd == NULL || g_ram.stamp == NULL || prompt == NULL || words == NULL) SV_FAIL("setup failed");
    static ml_chat slots[ML_SLOTS_MAX];
    for (uint32_t s = 0; s < g_slots; s++) if (!ml_chat_init(C, &slots[s], ST0, s == 0)) SV_FAIL("no memory for the conversations");
    uint64_t turn = 0;
    g_ram.dec = true;
    ml_tp_init(C);
    sg_sv_in I = { 0 };
    bool lent[ML_MAX_CHUNKS] = { false };
    bool decoding = false;       // the tile's VRAM is lent and swaps may be in flight
    id<MTLBuffer> idx_last = nil;
    int64_t prev_tok[8];
    static ml_drafts DR;          // SG_DFLASH: decode in drafted steps
    id<MTLBuffer> h_logits = nil;
    uint32_t df_si = UINT32_MAX;  // the slot whose text the drafter has read
    if (g_df != NULL && g_df_n > ML_FEW - 1) g_df_n = ML_FEW - 1;
    const char *mmproj = getenv("SG_MMPROJ");
    if (mmproj != NULL && mmproj[0] != 0) {   // its layers pass through VRAM only while it reads a picture
        sg_see_encoder(mmproj);
        sg_see_model(C->m->g, "qwen4exp", n, UINT32_MAX);
        if ((g_place = [C->dev newBufferWithLength:((NSUInteger)g_ctx + 64) * 16 options:MTLResourceStorageModeShared]) == nil) SV_FAIL("setup failed");
    }
    fprintf(out, "READY %u %u\n", g_ctx, h->n_vocab);
    fflush(out);
    for (char *line; (line = sg_sv_line(&I)) != NULL; free(line)) @autoreleasepool {
        if (line[0] == 'X' || line[0] == 0) continue;   // a stop that came after the end
        if (line[0] == 'V' || line[0] == 'M' || line[0] == 'A') { sg_see_request(line, out); continue; }
        if (line[0] == 'E') {
            uint64_t len = 0;
            char eerr[128];
            if (!sg_sv_parse_e(line, 64ull << 20, &len, eerr, sizeof(eerr))) SV_FAIL(eerr);
            while (I.n < len && sg_sv_fill(&I, true)) {}
            if (I.n < len) { free(line); break; }
            size_t nt = 0;
            uint32_t *ids = sg_tokenizer_encode(tk, I.buf, (size_t)len, false, &nt);
            sg_sv_drop(&I, (size_t)len);
            if (ids == NULL) SV_FAIL("encode failed");
            fprintf(out, "I %zu", nt);
            for (size_t i = 0; i < nt; i++) fprintf(out, " %u", ids[i]);
            fputc('\n', out);
            fflush(out);
            free(ids);
            continue;
        }
        if (line[0] != 'G') SV_FAIL("unknown request");
        sg_sv_request req = { 0 };
        char perr[128];
        if (!sg_sv_parse_g(line, prompt, g_ctx, &req, perr, sizeof(perr))) {
            if (req.n_prompt > g_ctx) {
                fprintf(out, "D too_long 0 0 0 0\n");
                fflush(out);
                continue;
            }
            SV_FAIL(perr);
        }
        uint32_t max_new = req.max_new;
        const double temp = req.temp, top_p = req.top_p;
        const uint32_t top_k = req.top_k;
        uint64_t rng = req.seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull;
        if (rng == 0) rng = 1;
        const uint32_t n_prompt = req.n_prompt;
        // one position for the stop token, two that decode may write ahead
        if (n_prompt == 0 || g_ctx < 4 || n_prompt > g_ctx - 4) {
            fprintf(out, "D too_long 0 0 0 0\n");
            fflush(out);
            continue;
        }
        bool ids_ok = true;
        for (uint32_t i = 0; i < n_prompt; i++) {
            if (prompt[i] >= h->n_vocab && !sg_see_known(prompt[i])) ids_ok = false;
        }
        if (!ids_ok) SV_FAIL("bad token ids");
        if (max_new == 0 || max_new > g_ctx - n_prompt - 3) max_new = g_ctx - n_prompt - 3;
        const double t0 = now_s();
        // ---- where to start: the slot with the longest usable checkpoint; a new
        // conversation takes an empty slot, or the one unused for longest
        int best = -1;
        uint32_t common = 0, si = 0;
        ml_chat *sl = ml_chat_pick(slots, prompt, n_prompt, &best, &common);
        si = (uint32_t)(sl - slots);
        sl->used = ++turn;
        ml_sess *const Z = &sl->Z;
        ml_layer_state *const ST = sl->ST;
        for (int i = 0; i < ML_CKPTS; i++) if (Z->hd.ck[i].pos > common) Z->hd.ck[i].pos = 0;   // of text that is gone
        uint32_t start = 0;
        if (best >= 0) {
            start = Z->hd.ck[best].pos;
            memcpy(prev_tok, Z->hd.ck[best].prev_tok, sizeof(prev_tok));
            if (!ml_sess_rec(C, Z, ST, best, false)) SV_FAIL("restoring a checkpoint failed");
        } else {
            for (int i = 0; i < 8; i++) prev_tok[i] = -1;
            id<MTLCommandBuffer> zcb = [C->queue commandBuffer];
            id<MTLBlitCommandEncoder> zbe = [zcb blitCommandEncoder];
            for (uint32_t il = 0; il < n_layer; il++) {
                id<MTLBuffer> b[3];
                const uint32_t nb = ml_rec_parts(&ST[il], b);
                for (uint32_t i = 0; i < nb; i++) if (b[i] != nil) [zbe fillBuffer:b[i] range:NSMakeRange(0, b[i].length) value:0];
                if (!h->is_recr[il]) memset(ST[il].idx_raw_h, 0, (size_t)ML_RAW_ROWS * h->indexer_head_size * 4);
            }
            [zbe endEncoding];
            [zcb commit];
            [zcb waitUntilCompleted];
        }
        memcpy(Z->toks, prompt, (size_t)n_prompt * sizeof(uint32_t));
        sl->live = start;
        g_see = sg_see_prompt(prompt, n_prompt, words, g_place.contents, g_place == nil ? 0 : g_ctx + 64) != 0;
        bool seen = false;   // the new part has pictures: it goes through the tiles
        for (uint32_t i = start; i < n_prompt; i++) seen |= prompt[i] >= h->n_vocab;
        @autoreleasepool { if (!sg_see_ready(start)) SV_FAIL("a picture could not be read again"); }
        fprintf(out, "R %u %u %u\n", start, n_prompt, si);
        fflush(out);
        bool cancel = false, head_ready = false;
        uint32_t pos = start;
        const char *fail = NULL;
        C->best_ok = false;
        if (g_df != NULL) {
            if (df_si == si) df_rewind(g_df, start);
            else df_reset(g_df);
            df_si = si;
        }
        int fed = -1;   // the prompt's last token was row `fed` of a drafted step
        if (decoding && !seen && n_prompt - start <= ML_SV_TAIL && n_prompt > start && g_df != NULL) {
            DR.F.h_logits = h_logits;
            fed = ml_draft_feed(C, S, LS, ST, A, H, &DR, words + pos, n_prompt - pos, pos, prev_tok);
            if (fed < 0) fail = "a prompt token failed";
            pos = n_prompt;
        } else if (decoding && !seen && n_prompt - start <= ML_SV_TAIL && g_df == NULL) {
            // ---- a few tokens: through decode, everything stays where it is
            for (; pos < n_prompt && fail == NULL; pos++) @autoreleasepool {
                bool pn = false;
                if (!sg_dequant_row(te->type, emb_tab + (size_t)words[pos] * row_bytes, embd, n)) { fail = "embedding"; break; }
                for (uint32_t s = 0; s < h->n_hc; s++) memcpy((float *)[A->res contents] + (size_t)s * n, embd, n * sizeof(float));
                C->free_run = false;
                if (!ml_ram_decode(C, S, &pn)) { fail = "host memory"; break; }
                C->pre_next = false;
                if (!ml_token_onecb(C, S, LS, ST, A, words[pos], pos, prev_tok, idx_last, H, NULL)) fail = "a prompt token failed";
            }
            head_ready = true;
        } else {
            if (decoding) @autoreleasepool {
                if (!ml_sv_settle(C, S)) SV_FAIL("the expert swaps did not finish");
            }
            if (decoding && !ml_sv_unlend(C, S, B, lent, tile_cap, unp, dotx)) SV_FAIL("the prompt buffers did not come back");
            if (decoding && !ml_sv_even(C, S, B)) SV_FAIL("evening out the experts failed");
            if (decoding && !ml_sv_check(C, S, "after decode")) SV_FAIL("the experts are damaged");
            decoding = false;
            C->onecb = false;
            C->dsel_on = false;
            // decode copies a finished block's key to VRAM one token late
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [C->queue commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                const NSUInteger kb = (NSUInteger)h->indexer_head_size * 4;
                for (uint32_t il = 0; il < n_layer; il++) {
                    const uint32_t r = h->is_recr[il] ? 0 : h->compress_ratio[il];
                    if (r == 0 || start == 0 || start % r != 0) continue;
                    const NSUInteger off = (NSUInteger)(start / r - 1) * kb;
                    [be copyFromBuffer:ST[il].idx_pool sourceOffset:off toBuffer:ST[il].pool_dev destinationOffset:off size:kb];
                }
                [be endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) fail = "indexer keys";
            }
            // ---- the new part of the prompt, in equal tiles
            const uint32_t n_new = n_prompt - start, n_tiles = (n_new + tile_cap - 1) / tile_cap;
            const uint32_t tile_len = (n_new + n_tiles - 1) / n_tiles;
            while (pos < n_prompt && fail == NULL && !cancel) @autoreleasepool {
                const uint32_t tn = n_prompt - pos < tile_len ? n_prompt - pos : tile_len;
                const uint32_t left = (n_prompt - pos + tile_len - 1) / tile_len;
                const double tt = now_s();
                if (pos > start && left <= 2 && !ml_sess_ckpt(C, Z, ST, (int)left - 1, pos, prev_tok)) { fail = "checkpoint"; break; }
                B->seed = left == 1 && B->stq != nil && S->slots[0] != NULL;
                if (B->seed && B->seed_ev == nil) {
                    B->seed_ev = [C->dev newSharedEvent];
                    B->seed_ev2 = [C->dev newSharedEvent];
                    if (B->seed_ev == nil || B->seed_ev2 == nil) { fail = "events"; break; }
                }
                g_ple_ahead.want = words + pos + tn;
                g_ple_ahead.want_T = pos + tn >= n_prompt ? 0 : n_prompt - pos - tn < tile_len ? n_prompt - pos - tn : tile_len;
                // a short tile copies its experts from the host chunks themselves: all must be there
                for (uint32_t c = 0; g_ram.base == 0 && c < S->n_host_chunks && tile_len < ml_t_stage_min() && fail == NULL; c++)
                    if (g_ram.gone[c] && !ml_ram_back(C, S, c)) fail = "host memory";
                if (fail != NULL) break;
                if (!ml_ram_adapt(C, S, B, tile_len < ml_t_stage_min() ? 1 : left)) { fail = "host memory"; break; }
                if (!ml_prefill_tile(C, S, LS, ST, A, B, words + pos, tn, pos, prev_tok)) { fail = "a prompt tile failed"; break; }
                if (g_df != NULL && !ml_df_run(C, NULL, 0, tn, pos, NULL, NULL)) { fail = "the drafter failed"; break; }
                pos += tn;
                fprintf(out, "P %u %u\n", pos, n_prompt);
                fflush(out);
                if (left > 1) {
                    sg_pace(now_s() - tt);
                    cancel = sg_sv_cancelled(&I);
                }
            }
            // rows read ahead for a tile that will not come
            if (cancel && g_ple_ahead.g != nil) {
                dispatch_group_wait(g_ple_ahead.g, DISPATCH_TIME_FOREVER);
                g_ple_ahead.g = nil;
            }
            g_ram.bounce = nil;
        }
        if (fail == NULL && pos > start && !ml_sess_ckpt(C, Z, ST, 2, pos, prev_tok)) fail = "checkpoint";
        if (fail != NULL) SV_FAIL(fail);
        sl->live = pos;
        const double t_pre = now_s() - t0;
        if (cancel) {
            fprintf(out, "D cancel %u 0 %.3f 0\n", pos, t_pre);
            fflush(out);
            continue;
        }
        // ---- to decode
        const double t1 = now_s();
        if (!decoding) @autoreleasepool {
            for (int b = 0; b < 2; b++) if (!ml_t_stage_wait(B, b)) fail = "expert copies";
            if (fail == NULL && !ml_sv_check(C, S, "after the prompt")) SV_FAIL("the experts are damaged");
            if (g_ram.n_gone > 0) {
                const bool none[ML_MAX_CHUNKS] = { false };
                if (fail == NULL && !ml_ram_sort(C, S, none)) fail = "ordering the experts";
                if (fail == NULL && !ml_sv_check(C, S, "after ordering")) SV_FAIL("the experts are damaged");
            }
            bool host[ML_MAX_CHUNKS];
            for (uint32_t c = 0; c < S->n_host_chunks; c++) host[c] = S->host_wired[c] != NULL;
            if (fail == NULL && !ml_tile_lend(C, S, B)) fail = "lending the prompt buffers";
            for (uint32_t c = 0; c < S->n_host_chunks; c++) lent[c] = host[c] && S->host_wired[c] == NULL;
            C->onecb = true;
            if (fail == NULL && idx_last == nil) {
                idx_last = ml_alloc(C->dev, (size_t)n_layer * h->indexer_head_size);
                C->dsel_score = ml_alloc_private(C->dev, (size_t)ml_max_pools(h) * 4);
                C->dsel_blk = ml_alloc_private(C->dev, (size_t)h->indexer_top_k * 4);
                C->dsel_idx = ml_alloc_private(C->dev, ((size_t)h->indexer_top_k + 64) * 4);
                if (idx_last == nil || C->dsel_score == nil || C->dsel_blk == nil || C->dsel_idx == nil ||
                    !ml_onecb_init(C, S) || !ml_promo_init(C) || !C->promo_async) fail = "decode setup";
                if (fail == NULL && g_df != NULL) {
                    h_logits = [C->dev newBufferWithLength:(NSUInteger)ML_FEW * h->n_vocab * 4 options:MTLResourceStorageModeShared];
                    if (h_logits == nil || !ml_draft_init(C, &DR, LS, slots[0].ST)) fail = "setting up drafts";
                    for (uint32_t k = 1; k < g_slots && fail == NULL; k++)   // the recurrent buffers are shared, so their twins are too
                        for (uint32_t il = 0; il < n_layer; il++) {
                            slots[k].ST[il].conv_bak = slots[0].ST[il].conv_bak;
                            slots[k].ST[il].ssm_bak = slots[0].ST[il].ssm_bak;
                            slots[k].ST[il].ple_bak = slots[0].ST[il].ple_bak;
                        }
                }
            } else if (fail == NULL) {
                ml_onecb_map(C, S);
            }
            if (fail == NULL && g_ram.dec && getenv("SG_RAM_DROP") == NULL) {
                const uint32_t nw = (uint32_t)__builtin_popcountll(ml_host_chunk_mask(S));
                if (nw > 22 && !ml_ram_set(C, S, g_ram.n_gone + (nw - 22))) fail = "host memory";
            }
            C->dsel_on = true;
            g_ram.want = g_ram.n_gone;
            decoding = true;
        }
        if (fail != NULL) SV_FAIL(fail);
        // ---- the answer. Every token sent is also run, the last one too: its
        // command buffers may be built already and carry expert swaps, and the
        // next turn continues after it.
        const char *reason = "length";
        uint32_t n_out = 0, extra = 0;
        if (g_df != NULL) {
            // with drafts: every step may bring several tokens, all but the last one already run
            ml_sv_how how = { [H->logits contents], h->n_vocab, temp, top_p, top_k, &rng };
            DR.F.h_logits = temp > 0 ? h_logits : nil;
            if (fed >= 0) how.lg = [h_logits contents];
            else if (!ml_head_now(C, H, A)) fail = "output head";
            uint32_t next[ML_FEW] = { 0 }, have = 1, at = 0, row = 0;   // next[at, have): not sent yet; row: of the logits after the last token
            if (fail == NULL) next[0] = ml_sv_pick(fed >= 0 ? (uint32_t)fed : 0, &how);
            how.lg = [h_logits contents];
            for (bool fin = false; !fin && fail == NULL;) @autoreleasepool {
                const uint32_t tok = next[at++];
                n_out++;
                fprintf(out, "T %u\n", tok);
                fflush(out);
                if (tok == ML_SV_IM_END || tok == ML_SV_END_TEXT) { fin = true; reason = "stop"; }
                else if (n_out >= max_new) fin = true;
                else if (sg_sv_cancelled(&I)) { fin = true; reason = "cancel"; }
                if (at < have) {   // it has been run
                    if (fin) { pos -= have - 1 - at; DR.inj -= have - 1 - at; row = at; }   // what the step ran after it is dropped
                    continue;
                }
                if (fin && !ml_draft_flush(C, S, LS, ST, A, &DR, pos, prev_tok)) { fail = "a step failed"; break; }
                have = ml_draft_step(C, S, LS, ST, A, H, &DR, tok, pos, fin ? 1 : ML_FEW, !fin, prev_tok, temp > 0 && !fin ? ml_sv_pick : NULL, &how, next);
                if (have == 0) { fail = "a step failed"; break; }
                at = row = 0;
                for (uint32_t t = 0; t < have; t++) Z->toks[pos + t] = DR.last[t];
                pos += have;
            }
            if (fail == NULL && !ml_draft_flush(C, S, LS, ST, A, &DR, pos, prev_tok)) fail = "a step failed";
            if (fail == NULL && strcmp(reason, "cancel") == 0) {   // see below
                float gap;
                extra = temp > 0 ? ml_sv_pick(row, &how) : df_best_of(g_df, DR.F.best, row, &gap);
            }
            if (fail == NULL && DR.steps > 0) ml_draft_report(&DR, n_out, now_s() - t1);
        }
        for (bool fin = g_df != NULL; !fin && fail == NULL;) @autoreleasepool {
            if (!head_ready && !ml_head_now(C, H, A)) { fail = "output head"; break; }
            head_ready = true;
            const uint32_t tok = sg_sv_sample((const float *)[H->logits contents], h->n_vocab, temp, top_p, top_k, &rng);
            C->best_ok = false;
            n_out++;
            fprintf(out, "T %u\n", tok);
            fflush(out);
            if (tok == ML_SV_IM_END || tok == ML_SV_END_TEXT) { fin = true; reason = "stop"; }
            else if (n_out >= max_new) fin = true;
            else if (sg_sv_cancelled(&I)) { fin = true; reason = "cancel"; }
            if (!sg_dequant_row(te->type, emb_tab + (size_t)tok * row_bytes, embd, n)) { fail = "embedding"; break; }
            for (uint32_t s = 0; s < h->n_hc; s++) memcpy((float *)[A->res contents] + (size_t)s * n, embd, n * sizeof(float));
            bool pn = !fin;
            C->free_run = temp <= 0;
            C->pre_next = pn;
            if (!ml_ram_decode(C, S, &pn)) { fail = "host memory"; break; }
            C->pre_next = pn;
            if (!ml_token_onecb(C, S, LS, ST, A, tok, pos, prev_tok, idx_last, H, NULL)) { fail = "a token failed"; break; }
            Z->toks[pos++] = tok;
        }
        if (fail == NULL && !ml_sess_ckpt(C, Z, ST, 3, pos, prev_tok)) fail = "checkpoint";
        if (fail != NULL) SV_FAIL(fail);
        if (strcmp(reason, "cancel") == 0) {
            // one more token, sent but not run: a prompt that ends with it resumes at
            // the checkpoint, so a stopped answer can go on later
            if (g_df == NULL) extra = sg_sv_sample((const float *)[H->logits contents], h->n_vocab, temp, top_p, top_k, &rng);
            fprintf(out, "T %u\n", extra);
        }
        sl->live = pos;
        fprintf(out, "D %s %u %u %.3f %.3f\n", reason, pos, n_out, t_pre, now_s() - t1);
        fflush(out);
    }
#undef SV_FAIL
    return 0;
}

static int ml_gen(ml_ctx *C, ml_store *S, const uint32_t *prompt, uint32_t n_prompt,
                  uint32_t n_gen, const uint32_t *oracle, uint32_t ub_in) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hcd = h->n_embd_out;
    if (n_prompt + n_gen - 1 > g_ctx) {
        printf("gen: %u positions exceed the %u-position harness\n",
               n_prompt + n_gen - 1, (uint32_t)g_ctx);
        return 1;
    }
    ml_act A;
    if (!ml_act_init(C, &A)) {
        printf("gen: activation allocation failed\n");
        return 1;
    }
    ml_layer *LS = calloc(h->n_layer, sizeof(ml_layer));
    ml_layer_state *ST = calloc(h->n_layer, sizeof(ml_layer_state));
    char gerr[256];
    sg_ple_cache *pc = sg_ple_cache_for_model(C->m, 4096, gerr, sizeof(gerr));
    if (LS == NULL || ST == NULL || pc == NULL) {
        printf("gen: allocation failed%s%s\n", pc == NULL ? ": " : "", pc == NULL ? gerr : "");
        return 1;
    }
    int failures = 0;
    const double t_setup = now_s();
    sg_stream *files = sg_stream_open(C->m->g, true);
    if (files == NULL) {
        printf("gen: opening the model for reading failed\n");
        return 1;
    }
    for (uint32_t il = 0; il < h->n_layer; il++) {
        for (uint64_t i = 0; i < sg_gguf_n_tensors(C->m->g); i++) {
            const sg_gguf_tensor_info *ti = sg_gguf_tensor_at(C->m->g, i);
            char pre[32], name[128];
            snprintf(pre, sizeof(pre), "blk.%u.", il);
            snprintf(name, sizeof(name), "%.*s", (int)ti->name.len, ti->name.data);
            if (strncmp(name, pre, strlen(pre)) == 0 && strstr(name, "_exps.") == NULL)
                (void)sg_stream_warm(files, ti);   // only a head start: the mapping serves what it misses
        }
        if (!ml_layer_load(C, &LS[il], il, S) || !ml_state_init(C, &ST[il], il)) {
            printf("gen: layer %u setup failed\n", il);
            return 1;
        }
        LS[il].ple_cache = pc;
        LS[il].wave = h->n_expert_used;
    }
    ml_out_head H;
    (void)sg_stream_warm(files, sg_model_find(C->m, "output.weight"));
    sg_stream_close(files);
    if (!ml_head_load(C, &H)) {
        printf("gen: output head load failed\n");
        return 1;
    }
    // SG_MTP=1: run the nextn block after every token and report how often its
    // draft matches the trunk's next token
    ml_mtp MT;
    memset(&MT, 0, sizeof(MT));
    ml_layer LM;
    ml_layer_state STM;
    if (getenv("SG_MTP") != NULL) {
        if (!ml_mtp_init(C, &MT, &LM, &STM, S, &H, pc)) {
            printf("gen: MTP block load failed\n");
            return 1;
        }
        printf("gen: MTP draft block loaded (blk.%u)\n", h->n_layer);
        g_ram.pin_mask = MT.chunk_mask;
    }
    if (getenv("SG_PREFILL_TILE") != NULL && atoi(getenv("SG_PREFILL_TILE")) != 0) ml_spec_init(C, LS);
    if (getenv("SG_DFLASH") != NULL) {
        g_df = df_open(C->dev, C->queue, getenv("SG_DFLASH"), h->n_embd, h->n_vocab, ml_tile_cap());
        if (g_df == NULL) return 1;
        if (df_residual(g_df)) { fprintf(stderr, "dflash: this drafter reads the input of whole layers, not of their attention\n"); return 1; }
        if (getenv("SG_DFLASH_N") != NULL) g_df_n = (uint32_t)atoi(getenv("SG_DFLASH_N"));
        if (g_df_n < 1 || g_df_n >= df_block(g_df)) g_df_n = df_block(g_df) - 1;
        if (getenv("SG_DRAFT8") == NULL || atoi(getenv("SG_DRAFT8")) != 0) df_fast8(g_df, (H.lm_head.type & 0xff) - 200);   // unsigned: 64 or more when not repacked
        printf("dflash: %u drafts a step, %.0f MiB of VRAM\n", g_df_n, (double)df_vram(g_df) / 1048576.0);
    }
    static ml_tile TB;
    if (getenv("SG_PREFILL_TILE") != NULL && atoi(getenv("SG_PREFILL_TILE")) != 0 &&
        (getenv("SG_TILE_WARM") == NULL || atoi(getenv("SG_TILE_WARM")) != 0)) {
        const uint32_t cap = ml_tile_cap();
        if (cap >= 1 && cap <= ML_TILE_MAX && (TB.cap == cap || ml_tile_init(C, &TB, cap))) {
            const double tw = now_s();
            const bool wok = ml_tile_warm(C, S, LS, ST, &A, &TB);
            printf("tile: warm-up %.2f s%s\n", now_s() - tw, wok ? "" : " (failed)");
        }
    }
    printf("gen: layer+head setup %.1f s\n", now_s() - t_setup);
    if (g_serve != NULL) return ml_serve(C, S, LS, ST, &A, &TB, &H, g_serve);
    if (getenv("SG_EMPTY_CB") != NULL) {
        // Diagnostic: per-command-buffer round-trip cost in this process.
        const double te = now_s();
        for (int i = 0; i < 100; i++) {
            id<MTLCommandBuffer> ecb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> eenc = [ecb computeCommandEncoder];
            [eenc endEncoding];
            [ecb commit];
            [ecb waitUntilCompleted];
        }
        fprintf(stderr, "gen: empty cb round trip %.1f us\n", (now_s() - te) / 100.0 * 1e6);
    }
    if (getenv("SG_GPU_PROBE") != NULL) {
        // Diagnostic: find the dispatch-count knee and whether concurrent
        // dispatch changes it.
        struct { const ml_mat *w; const char *name; const int *counts; int n_counts; } PB[] = {
            { &LS[0].sg, "small", (const int[]){ 20, 30, 60, 120 }, 4 },
            { &LS[0].qkv, "qkv", (const int[]){ 20, 30 }, 2 },
        };
        const int only_mode = getenv("SG_PROBE_MODE") ? atoi(getenv("SG_PROBE_MODE")) : -1;
        for (int mode = 0; mode < 2; mode++) {
            if (only_mode >= 0 && mode != only_mode) continue;
            for (size_t pi = 0; pi < sizeof(PB) / sizeof(PB[0]); pi++) {
            const ml_mat *w = PB[pi].w;
            for (int ci = 0; ci < PB[pi].n_counts; ci++) {
                const int cnt = PB[pi].counts[ci];
                id<MTLCommandBuffer> pcb = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> penc =
                    mode == 0 ? [pcb computeCommandEncoder]
                              : [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int i = 0; i < cnt; i++) ml_mv_fast(C, penc, w, A.mixed, 0, A.out, 0);
                [penc endEncoding];
                const double tp = now_s();
                [pcb commit];
                [pcb waitUntilCompleted];
                const double dt = now_s() - tp;
                const double gpu = pcb.GPUEndTime > pcb.GPUStartTime ? pcb.GPUEndTime - pcb.GPUStartTime : 0.0;
                const double mb = (double)w->n_out * (double)w->row_bytes * cnt / 1e6;
                fprintf(stderr, "gen: probe %-10s %-5s %3d dispatch: wall %8.2f ms gpu %8.2f ms (%.1f GB/s) %s\n",
                        mode == 0 ? "serial" : "concurrent", PB[pi].name, cnt, dt * 1e3, gpu * 1e3,
                        mb / dt / 1e3,
                        pcb.status == MTLCommandBufferStatusError
                            ? [[pcb error] description].UTF8String : "ok");
                if (pcb.status == MTLCommandBufferStatusError) break;
            }
            }
        }
    }

    if (getenv("SG_GPU_PROBE2") != NULL) {
        // Diagnostic: cost of a chain of dependent dispatches as a function of
        // threadgroup count - is a decode token bound by dispatch count or by
        // work per dispatch?
        id<MTLBuffer> pb = ml_alloc_act(C, (size_t)256 * 1024);
        const uint32_t groups[] = { 1, 8, 64, 512, 1024 };
        for (int gi = 0; gi < 5; gi++) {
            for (int rep = 0; rep < 2; rep++) {
                const uint32_t cnt = groups[gi] * 256;
                const float sc = 1.0f;
                id<MTLCommandBuffer> pcb = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                for (int i = 0; i < 400; i++) {
                    [penc setComputePipelineState:C->sscal];
                    [penc setBuffer:pb offset:0 atIndex:0];
                    [penc setBytes:&sc length:sizeof(sc) atIndex:1];
                    [penc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                    [penc dispatchThreadgroups:MTLSizeMake(groups[gi], 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [penc endEncoding];
                [pcb commit];
                [pcb waitUntilCompleted];
                if (rep == 1)
                    fprintf(stderr, "probe2: %4u groups: %.1f us per dependent dispatch (gpu)\n", groups[gi],
                            (pcb.GPUEndTime - pcb.GPUStartTime) / 400.0 * 1e6);
            }
        }
    }
    ml_batch B;
    if (!ml_batch_init(C, &B)) {
        printf("gen: batch allocation failed\n");
        return 1;
    }
    const bool keepalive = getenv("SG_KEEPALIVE") != NULL;
    if (keepalive) {
        C->ka_queue = [C->dev newCommandQueue];
        C->ka_sink = ml_alloc_bytes(C->dev, 4);
        C->ka_run = 1;
        pthread_create(&C->ka_thread, NULL, ml_keepalive_main, C);
    }
    const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *emb_tab = sg_gguf_tensor_data(C->m->g, te);
    float *embd = malloc(n * sizeof(float));
    float *res_host = malloc((size_t)hcd * sizeof(float));
    int64_t prev_tok[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    // SG_PREFILL_ONECB=1 (with SG_ONECB=1): only the first prompt token takes
    // the grouped prefill path (it sets up the per-layer state); the rest run
    // through the one-command-buffer decode path, two at a time
    // (SG_PREFILL_PAIRS=0: one at a time), with the last one's head merged.
    const bool pre_onecb = getenv("SG_PREFILL_ONECB") != NULL && atoi(getenv("SG_PREFILL_ONECB")) != 0 &&
                           getenv("SG_ONECB") != NULL && atoi(getenv("SG_ONECB")) != 0 && n_prompt > 1;
    // SG_PREFILL_ONECB=2: token 0 too (the per-layer state starts zeroed)
    uint32_t n_pre = pre_onecb ? (atoi(getenv("SG_PREFILL_ONECB")) >= 2 ? 0 : 1) : n_prompt;
    uint32_t pos = n_pre, mism = 0;
    const uint32_t ub = ub_in ? (ub_in > ML_UB ? ML_UB : ub_in) : ML_UB;
    printf("gen: prompt");
    for (uint32_t i = 0; i < n_prompt; i++) printf(" %u", prompt[i]);
    printf(" ->");

    const uint64_t ssd0 = S->sync_ssd_expert_reads;
    const uint64_t hits0 = S->hits, miss0 = S->misses, ev0 = S->evictions;
    const uint64_t cold0 = S->cold_runs, coldb0 = S->bytes_cold;
    // SG_SWAP_FRAC=f (diagnostic): only the first f of each class's slots take
    // part in swaps, the rest stay fixed residents. Simulates a smaller expert
    // cache (as a long-context KV would leave) without wiring more host RAM.
    if (getenv("SG_SWAP_FRAC") != NULL) {
        const double f = atof(getenv("SG_SWAP_FRAC"));
        for (uint32_t c = 0; c < S->n_cls; c++) {
            uint32_t lim = (uint32_t)((double)S->cls[c].n_slots * f);
            if (lim < 2) lim = 2;
            if (lim < S->cls[c].n_slots) S->limit[c] = lim;
        }
        printf("cache: %.0f%% of slots swap (SG_SWAP_FRAC)\n", f * 100.0);
    }
    const uint64_t h2d0 = S->bytes_h2d, d2h0 = S->bytes_d2h;
    // SG_SEQ_TEST=1: gdn_seq / conv1d_seq against T per-token dispatches
    if (getenv("SG_GRMS_TEST") != NULL) {
        // Isolated timing of the tile's grouped RMS norm: VRAM in/out, 20 calls per command buffer
        const uint32_t T = getenv("SG_MM_T") ? (uint32_t)atoi(getenv("SG_MM_T")) : 350;
        const uint32_t hcd = h->n_embd_out;
        id<MTLBuffer> xs = ml_alloc0(C->dev, (size_t)T * hcd);
        float *p = (float *)[xs contents];
        for (size_t i = 0; i < (size_t)T * hcd; i++) p[i] = (float)((i * 2654435761u) % 1000) * 1e-3f - 0.5f;
        id<MTLBuffer> xv = [C->dev newBufferWithLength:xs.length options:MTLResourceStorageModePrivate];
        id<MTLBuffer> yv = [C->dev newBufferWithLength:xs.length options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> c0 = [C->queue commandBuffer];
        id<MTLBlitCommandEncoder> b0 = [c0 blitCommandEncoder];
        [b0 copyFromBuffer:xs sourceOffset:0 toBuffer:xv destinationOffset:0 size:xs.length];
        [b0 endEncoding]; [c0 commit]; [c0 waitUntilCompleted];
        for (int v = 0; v < 2; v++) {
            if (v == 1) setenv("SG_GRMS_OLD", "1", 1);
            double best = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                id<MTLCommandBuffer> c1 = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
                for (int i = 0; i < 20; i++) ml_t_grms(e1, C, xv, LS[0].hc_attn_norm, yv, T, 0);
                [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
                const double g = (c1.GPUEndTime - c1.GPUStartTime) / 20.0;
                if (g < best) best = g;
            }
            printf("grms-test %s T=%u: %.3f ms per call (%.1f GB/s)\n", v ? "32-thread" : "256-thread float4", T,
                   best * 1e3, 2.0 * T * hcd * 4 / best / 1e9);
        }
        return 0;
    }
    if (getenv("SG_SEQ_TEST") != NULL) {
        const uint32_t T = getenv("SG_MM_T") ? (uint32_t)atoi(getenv("SG_MM_T")) : 512;
        const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank, n_k = h->ssm_n_group;
        const uint32_t ks = n_k * head, vs = n_v * head, cd = h->ssm_conv_dim;
        uint32_t sd = 777u;
        #define ML_RND(lo, hi) ({ sd = sd * 1664525u + 1013904223u; (lo) + ((hi) - (lo)) * (float)(sd >> 8) / 16777216.0f; })
        id<MTLBuffer> S0 = ml_alloc(C->dev, (size_t)n_v * head * head), S1 = ml_alloc(C->dev, (size_t)n_v * head * head);
        id<MTLBuffer> kb = ml_alloc(C->dev, (size_t)T * ks), qb = ml_alloc(C->dev, (size_t)T * ks);
        id<MTLBuffer> vb = ml_alloc(C->dev, (size_t)T * vs), db = ml_alloc(C->dev, (size_t)T * n_v), bb = ml_alloc(C->dev, (size_t)T * n_v);
        id<MTLBuffer> o0 = ml_alloc(C->dev, (size_t)T * vs), o1 = ml_alloc(C->dev, (size_t)T * vs);
        float *p;
        p = (float *)[S0 contents]; for (size_t i = 0; i < (size_t)n_v * head * head; i++) p[i] = ML_RND(-0.1f, 0.1f);
        memcpy([S1 contents], [S0 contents], (size_t)n_v * head * head * 4);
        p = (float *)[kb contents]; for (size_t i = 0; i < (size_t)T * ks; i++) p[i] = ML_RND(-0.2f, 0.2f);
        p = (float *)[qb contents]; for (size_t i = 0; i < (size_t)T * ks; i++) p[i] = ML_RND(-0.2f, 0.2f);
        p = (float *)[vb contents]; for (size_t i = 0; i < (size_t)T * vs; i++) p[i] = ML_RND(-1.0f, 1.0f);
        p = (float *)[db contents]; for (size_t i = 0; i < (size_t)T * n_v; i++) p[i] = ML_RND(0.9f, 1.0f);
        p = (float *)[bb contents]; for (size_t i = 0; i < (size_t)T * n_v; i++) p[i] = ML_RND(0.0f, 1.0f);
        const float scale = 1.0f / sqrtf((float)head);
        id<MTLCommandBuffer> c1 = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
        for (uint32_t t = 0; t < T; t++) {
            [e1 setComputePipelineState:C->gdn];
            [e1 setBuffer:S0 offset:0 atIndex:0];
            [e1 setBuffer:kb offset:(NSUInteger)t * ks * 4 atIndex:1];
            [e1 setBuffer:qb offset:(NSUInteger)t * ks * 4 atIndex:2];
            [e1 setBuffer:vb offset:(NSUInteger)t * vs * 4 atIndex:3];
            [e1 setBuffer:db offset:(NSUInteger)t * n_v * 4 atIndex:4];
            [e1 setBuffer:bb offset:(NSUInteger)t * n_v * 4 atIndex:5];
            [e1 setBuffer:o0 offset:(NSUInteger)t * vs * 4 atIndex:6];
            [e1 setBytes:&head length:4 atIndex:7];
            [e1 setBytes:&n_k length:4 atIndex:8];
            [e1 setBytes:&scale length:4 atIndex:9];
            [e1 dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(head, 1, 1)];
        }
        [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
        const struct { uint32_t head, n_k, n_v, T, k_stride, q_stride, v_stride, d_stride, o_stride; float scale; }
            ga = { head, n_k, n_v, T, ks, ks, vs, n_v, vs, scale };
        id<MTLCommandBuffer> c2 = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
        const bool rowk = C->gdnrow != nil && head == 128;
        [e2 setComputePipelineState:rowk ? C->gdnrow : C->gdnseq];
        [e2 setBuffer:S1 offset:0 atIndex:0]; [e2 setBuffer:kb offset:0 atIndex:1]; [e2 setBuffer:qb offset:0 atIndex:2];
        [e2 setBuffer:vb offset:0 atIndex:3]; [e2 setBuffer:db offset:0 atIndex:4]; [e2 setBuffer:bb offset:0 atIndex:5];
        [e2 setBuffer:o1 offset:0 atIndex:6]; [e2 setBytes:&ga length:sizeof(ga) atIndex:7];
        [e2 dispatchThreadgroups:MTLSizeMake(rowk ? n_v * 16 : (n_v * head + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(rowk ? 32 : 256, 1, 1)];
        [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
        double md = 0, mx = 0, sdm = 0;
        const float *a0 = [o0 contents], *a1 = [o1 contents];
        for (size_t i = 0; i < (size_t)T * vs; i++) { md = fmax(md, fabs(a0[i] - a1[i])); mx = fmax(mx, fabs(a0[i])); }
        a0 = [S0 contents]; a1 = [S1 contents];
        for (size_t i = 0; i < (size_t)n_v * head * head; i++) sdm = fmax(sdm, fabs(a0[i] - a1[i]));
        printf("seq-test gdn T=%u heads %u x %u: per-token %.2f ms, seq %.3f ms, out max|d| %.2e of %.2e, state max|d| %.2e\n",
               T, n_v, head, (c1.GPUEndTime - c1.GPUStartTime) * 1e3, (c2.GPUEndTime - c2.GPUStartTime) * 1e3, md, mx, sdm);
        // conv
        id<MTLBuffer> xb = ml_alloc(C->dev, (size_t)T * cd), wb = ml_alloc(C->dev, (size_t)cd * 4);
        id<MTLBuffer> h0 = ml_alloc(C->dev, (size_t)cd * 3), h1 = ml_alloc(C->dev, (size_t)cd * 3);
        id<MTLBuffer> y0 = ml_alloc(C->dev, (size_t)T * cd), y1 = ml_alloc(C->dev, (size_t)T * cd);
        p = (float *)[xb contents]; for (size_t i = 0; i < (size_t)T * cd; i++) p[i] = ML_RND(-1.0f, 1.0f);
        p = (float *)[wb contents]; for (size_t i = 0; i < (size_t)cd * 4; i++) p[i] = ML_RND(-0.5f, 0.5f);
        p = (float *)[h0 contents]; for (size_t i = 0; i < (size_t)cd * 3; i++) p[i] = ML_RND(-1.0f, 1.0f);
        memcpy([h1 contents], [h0 contents], (size_t)cd * 3 * 4);
        const uint32_t kk = 4, dil = 1;
        c1 = [C->queue commandBuffer]; e1 = [c1 computeCommandEncoder];
        for (uint32_t t = 0; t < T; t++) {
            [e1 setComputePipelineState:C->conv];
            [e1 setBuffer:xb offset:(NSUInteger)t * cd * 4 atIndex:0]; [e1 setBuffer:wb offset:0 atIndex:1];
            [e1 setBuffer:h0 offset:0 atIndex:2]; [e1 setBuffer:y0 offset:(NSUInteger)t * cd * 4 atIndex:3];
            [e1 setBytes:&cd length:4 atIndex:4]; [e1 setBytes:&kk length:4 atIndex:5]; [e1 setBytes:&dil length:4 atIndex:6];
            [e1 dispatchThreadgroups:MTLSizeMake((cd + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
        c2 = [C->queue commandBuffer]; e2 = [c2 computeCommandEncoder];
        [e2 setComputePipelineState:C->convseq];
        [e2 setBuffer:xb offset:0 atIndex:0]; [e2 setBuffer:wb offset:0 atIndex:1];
        [e2 setBuffer:h1 offset:0 atIndex:2]; [e2 setBuffer:y1 offset:0 atIndex:3];
        [e2 setBytes:&cd length:4 atIndex:4]; [e2 setBytes:&kk length:4 atIndex:5]; [e2 setBytes:&T length:4 atIndex:6];
        [e2 setBytes:&cd length:4 atIndex:7]; [e2 setBytes:&cd length:4 atIndex:8];
        [e2 setBytes:&dil length:4 atIndex:9]; [e2 setBuffer:h1 offset:0 atIndex:10];
        [e2 dispatchThreadgroups:MTLSizeMake((cd + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
        md = 0; sdm = 0;
        a0 = [y0 contents]; a1 = [y1 contents];
        for (size_t i = 0; i < (size_t)T * cd; i++) md = fmax(md, fabs(a0[i] - a1[i]));
        a0 = [h0 contents]; a1 = [h1 contents];
        for (size_t i = 0; i < (size_t)cd * 3; i++) sdm = fmax(sdm, fabs(a0[i] - a1[i]));
        printf("seq-test conv T=%u ch %u: per-token %.2f ms, seq %.3f ms, out max|d| %.2e, hist max|d| %.2e\n",
               T, cd, (c1.GPUEndTime - c1.GPUStartTime) * 1e3, (c2.GPUEndTime - c2.GPUStartTime) * 1e3, md, sdm);
        #undef ML_RND
        return 0;
    }
    // SG_MM_TEST=1: mm_q against T per-token ml_mv_fast calls on real weights
    if (getenv("SG_MM_TEST") != NULL) {
        const uint32_t T = getenv("SG_MM_T") ? (uint32_t)atoi(getenv("SG_MM_T")) : 512;
        uint32_t ia = 0;
        while (ia < h->n_layer && h->is_recr[ia]) ia++;
        const ml_mat *mats[] = { &LS[0].qkv, &LS[0].ba, &LS[0].ssm_out, &LS[0].hc_attn_up, &LS[0].hc_attn_di,
                                 &LS[0].router, &LS[0].sg, &LS[0].sd, &LS[ia].wq, &LS[ia].wk, &LS[ia].wo };
        const char *names[] = { "ssm qkv", "ssm ba", "ssm_out", "hc_attn_up", "hc_attn_di", "router",
                                "shexp gate", "shexp down", "attn q", "attn k", "attn o" };
        for (uint32_t mi = 0; mi < sizeof(mats) / sizeof(mats[0]); mi++) {
            const ml_mat *w = mats[mi];
            if (w->buf == nil) continue;
            id<MTLBuffer> xb = ml_alloc(C->dev, (size_t)T * w->n_in);
            id<MTLBuffer> yr = ml_alloc(C->dev, (size_t)T * w->n_out);
            id<MTLBuffer> ym = ml_alloc(C->dev, (size_t)T * w->n_out);
            float *xp = (float *)[xb contents];
            uint32_t sd = 12345u + mi;
            for (size_t i = 0; i < (size_t)T * w->n_in; i++) {
                sd = sd * 1664525u + 1013904223u;
                xp[i] = (float)((int)(sd >> 9) - (1 << 22)) / (float)(1 << 22);
            }
            id<MTLCommandBuffer> c1 = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
            for (uint32_t t = 0; t < T; t++)
                ml_mv_fast(C, e1, w, xb, (NSUInteger)t * w->n_in * 4, yr, (NSUInteger)t * w->n_out * 4);
            [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
            // Timed with x and y in VRAM (Shared buffers are host RAM on this GPU)
            id<MTLBuffer> xv = [C->dev newBufferWithLength:xb.length options:MTLResourceStorageModePrivate];
            id<MTLBuffer> yv = [C->dev newBufferWithLength:ym.length options:MTLResourceStorageModePrivate];
            {
                id<MTLCommandBuffer> c0 = [C->queue commandBuffer];
                id<MTLBlitCommandEncoder> b0 = [c0 blitCommandEncoder];
                [b0 copyFromBuffer:xb sourceOffset:0 toBuffer:xv destinationOffset:0 size:xb.length];
                [b0 endEncoding]; [c0 commit]; [c0 waitUntilCompleted];
            }
            id<MTLComputePipelineState> mps[5] = { C->mmq, C->mmq84, C->mmq88, C->mmqdb, C->mmqh };
            const char *mnames[5] = { "64x64/4x4", "128x64/8x4", "128x128/8x8", "64x64/4x4 db", "64x64/4x4 hp" };
            const int nv = getenv("SG_MM_ALLTILES") ? 5 : 1;
            for (int vi = 0; vi < nv; vi++) {
            double tm = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                id<MTLCommandBuffer> c2 = [C->queue commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                for (int i = 0; i < 10; i++) ml_mm(e2, mps[vi], w, xv, 0, w->n_in, yv, 0, w->n_out, T, nil, 0);
                [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                if (c2.status == MTLCommandBufferStatusError) { printf("mm: cb error\n"); break; }
                const double g = (c2.GPUEndTime - c2.GPUStartTime) / 10.0;
                if (g < tm) tm = g;
            }
            {
                id<MTLCommandBuffer> c0 = [C->queue commandBuffer];
                id<MTLBlitCommandEncoder> b0 = [c0 blitCommandEncoder];
                [b0 copyFromBuffer:yv sourceOffset:0 toBuffer:ym destinationOffset:0 size:ym.length];
                [b0 endEncoding]; [c0 commit]; [c0 waitUntilCompleted];
            }
            const float *a = (const float *)[yr contents], *b = (const float *)[ym contents];
            double md = 0.0, mx = 0.0;
            for (size_t i = 0; i < (size_t)T * w->n_out; i++) {
                const double d = fabs((double)a[i] - (double)b[i]);
                if (d > md) md = d;
                if (fabs((double)a[i]) > mx) mx = fabs((double)a[i]);
            }
            const double gflop = 2.0 * T * w->n_in * w->n_out / 1e9;
            printf("mm-test %-11s %-7s %5ux%-6u T=%u %-12s: per-token %.2f ms, mm %.3f ms (%.0f GFLOP/s, %.0fx), max|d| %.2e of max %.2e\n",
                   names[mi], sg_ggml_type_name(w->type), w->n_in, w->n_out, T, mnames[vi],
                   (c1.GPUEndTime - c1.GPUStartTime) * 1e3, tm * 1e3, gflop / tm,
                   (c1.GPUEndTime - c1.GPUStartTime) / tm, md, mx);
            }
        }
        return 0;
    }
    // ---- prompt through the grouped prefill path ----
    const double t_pre = now_s();
    const uint32_t tile_cap = ml_tile_cap();
    const bool use_tile = getenv("SG_PREFILL_TILE") != NULL && atoi(getenv("SG_PREFILL_TILE")) != 0 &&
                          tile_cap >= 1 && tile_cap <= ML_TILE_MAX && (TB.cap == tile_cap || ml_tile_init(C, &TB, tile_cap));
    if (getenv("SG_PREFILL_TILE") != NULL && !use_tile) printf("tile: init failed, using the grouped path\n");
    if (g_kv_dev && !use_tile) { printf("gen: KV is only in VRAM, the grouped path needs SG_KV_HOST=1\n"); return 1; }
    // equal tiles: every tile reads (nearly) all of a layer's experts once, so
    // a short remainder tile costs almost as much as a full one
    static ml_sess Z;
    Z.path = getenv("SG_SESSION");
    uint32_t start = 0;
    if (Z.path != NULL && !g_kv_dev) {
        printf("session: needs KV in VRAM (SG_ONECB=1 SG_PREFILL_TILE=1, no MTP/spec), ignored\n");
        Z.path = NULL;
    }
    if (Z.path != NULL) {
        bool bad = !ml_sess_init(C, &Z, ST);
        if (!bad) start = ml_sess_load(C, &Z, ST, prompt, n_prompt, prev_tok, &bad);
        if (bad) return 1;
        memcpy(Z.toks, prompt, (size_t)n_prompt * sizeof(uint32_t));
    }
    // SG_TAIL=n (default 8, 0: off): that few new tokens run through the decode
    // path one by one. A tile costs 0.3 s before its first token, most of it
    // moving experts, a decode step about 0.03 s.
    const uint32_t tail_max = getenv("SG_TAIL") != NULL ? (uint32_t)atoi(getenv("SG_TAIL")) : 8;
    const uint32_t tail_n = g_kv_dev && use_tile && !pre_onecb && n_prompt - start <= tail_max &&
                            (getenv("SG_ONECB_HEAD") == NULL || atoi(getenv("SG_ONECB_HEAD")) != 0) ? n_prompt - start : 0;
    if (tail_n > 0) pos = n_pre = start;
    const uint32_t n_new = n_pre - start;
    const uint32_t n_tiles = use_tile ? (n_new + tile_cap - 1) / tile_cap : 0;
    const uint32_t tile_len = n_tiles ? (n_new + n_tiles - 1) / n_tiles : 0;
    if (use_tile) ml_tp_init(C);
    if (use_tile) printf("tile: up to %u tokens, %.3f GiB of activations in VRAM\n", tile_cap, (double)g_act_bytes / 1073741824.0);
    // Decode with chunks missing: plain one-buffer path, DFlash2, and MTP/SPEC.
    {
        const char *const off[] = { "SG_PROMO_ASYNC", "SG_PREBUILD", "SG_ONECB_PROMOTE", "SG_ONECB_CAPTURE", "SG_ONECB_HEAD" };
        const char *const other[] = { "SG_ONECB_SPLIT", "SG_ONECB_CHUNKS", "SG_PROMO_TIME", "SG_CAPTURE_VERIFY", "SG_CAPTURE_CHECK", "SG_CPU_PAR",
                                      "SG_PRED_STAT", "SG_SELFTEST", "SG_ONECB_PROBE" };
        const bool spec_ram = getenv("SG_SPEC") != NULL && getenv("SG_MTP") != NULL && getenv("SG_FREE_RUN") != NULL;
        g_ram.dec = getenv("SG_ONECB") != NULL && atoi(getenv("SG_ONECB")) != 0 && (g_kv_dev || spec_ram) && use_tile && !pre_onecb &&
                    (ml_decode_gpu_sel(h) || spec_ram) && (S->n_load == h->n_layer || (spec_ram && S->n_load <= h->n_layer_all)) && h->n_expert == 256;
        for (size_t i = 0; i < sizeof(off) / sizeof(off[0]); i++) if (getenv(off[i]) != NULL && atoi(getenv(off[i])) == 0) g_ram.dec = false;
        for (size_t i = 0; i < sizeof(other) / sizeof(other[0]); i++) if (getenv(other[i]) != NULL && atoi(getenv(other[i])) != 0) g_ram.dec = false;
        if (g_ram.dec && (g_ram.stamp = calloc((size_t)S->n_load * h->n_expert, sizeof(uint32_t))) == NULL) g_ram.dec = false;
        if (g_ram.base > 0 && !g_ram.dec) { printf("gen: experts stay on the SSD, and these settings need them all in memory\n"); return 1; }
    }
    const double t_tiles = now_s();
    const double gpu0 = C->prof_gpu_mix + C->prof_gpu_ffn;
    for (uint32_t t0 = start; use_tile && t0 < n_pre && failures == 0; t0 += tile_len) {
        const uint32_t tn = n_pre - t0 < tile_len ? n_pre - t0 : tile_len;
        const uint32_t left = (n_pre - t0 + tile_len - 1) / tile_len;   // tiles from here on
        if (Z.path != NULL && t0 > 0 && left <= 2 && !ml_sess_ckpt(C, &Z, ST, (int)left - 1, t0, prev_tok)) failures++;
        const double tt = now_s();
        // SG_SEED=0: decode keeps the residents it finds; 1: only after a full tile
        const int seed_on = getenv("SG_SEED") != NULL ? atoi(getenv("SG_SEED")) : 2;
        TB.seed = left == 1 && seed_on > (tn < ml_t_stage_min()) && n_gen > 1 && TB.stq != nil && S->slots[0] != NULL;
        if (TB.seed && TB.seed_ev == nil && ((TB.seed_ev = [C->dev newSharedEvent]) == nil || (TB.seed_ev2 = [C->dev newSharedEvent]) == nil)) TB.seed = false;
        g_ple_ahead.want = prompt + t0 + tn;
        g_ple_ahead.want_T = t0 + tn >= n_pre ? 0 : n_pre - t0 - tn < tile_len ? n_pre - t0 - tn : tile_len;
        if (!ml_ram_adapt(C, S, &TB, tile_len < ml_t_stage_min() ? 1 : left)) {
            printf("\ngen: the experts given back could not be read again\n");
            failures++;
            break;
        }
        if (!ml_prefill_tile(C, S, LS, ST, &A, &TB, prompt + t0, tn, t0, prev_tok)) {
            printf("\ngen: tile prefill failed at pos %u\n", t0);
            failures++;
        }
        printf("tile: %u tokens at pos %u in %.3f s (%.1f tok/s; cumulative: ssm mixers %.3f, tiled attn+ple %.3f (ple rows %.3f), per-token layers %.3f, ffn gpu %.3f, staging wait %.3f)\n",
               tn, t0, now_s() - tt, tn / (now_s() - tt), C->prof_tile_ssm, C->prof_tile_attn_t, C->prof_tile_ple_gather,
               C->prof_tile_attn, C->prof_gpu_ffn, C->prof_tile_stage_wait);
        if (g_df != NULL && failures == 0 && !ml_df_run(C, NULL, 0, tn, t0, NULL, NULL)) failures++;
        if (left > 1) sg_pace(now_s() - tt);
    }
    if (g_ram.peak > 0) {
        printf("ram: at most %.2f GiB given back, %.1f GiB read from the SSD, the GPU waited %.2f s\n",
               g_ram.peak * (double)ML_HOST_CHUNK / 1073741824.0, (double)g_ram.bytes / 1073741824.0, g_ram.t_wait);
        g_ram.bounce = nil;
    }
    if (Z.path != NULL && failures == 0 && tail_n == 0 && !ml_sess_ckpt(C, &Z, ST, 2, n_pre, prev_tok)) failures++;
    if (use_tile) {
        const double wall = now_s() - t_tiles, gpu = C->prof_gpu_mix + C->prof_gpu_ffn - gpu0;
        printf("tile: GPU busy %.3f s of %.3f s wall (%.0f%%): command buffers of the tiled layers\n",
               gpu, wall, 100.0 * gpu / wall);
        ml_tp_report(wall);
    }
    for (uint32_t t0 = 0; !use_tile && t0 < n_pre && failures == 0; t0 += ub) {
        const uint32_t tn = n_pre - t0 < ub ? n_pre - t0 : ub;
        if (!ml_prefill(C, S, LS, ST, &A, &B, prompt + t0, tn, t0, prev_tok)) {
            printf("\ngen: prefill failed at pos %u\n", t0);
            failures++;
        }
    }
    C->prof_prefill = now_s() - t_pre;
    const double pre_mix = C->prof_mix, pre_ffn = C->prof_ffn;
    const uint64_t pre_store_h2d = S->bytes_h2d - h2d0;
    const uint64_t pre_store_d2h = S->bytes_d2h - d2h0;
    const uint64_t hits_pre = S->hits, miss_pre = S->misses;

    // ---- decode: one token at a time, teacher-forced after a mismatch ----
    // The expert FFN of each layer is committed but not waited: the next
    // layer's mixer (or the head) is queued behind it, so one wait covers
    // both, and the GPU never idles between layers.
    ml_ffn_pend pend;
    bool pend_live = false;
    // SG_NO_EARLY_COMMIT=1: finish each deferred FFN after the next mixer's
    // wait (the old order) instead of overlapping it with the mixer.
    const bool early_commit = getenv("SG_NO_EARLY_COMMIT") == NULL;
    double t_dec = now_s();
    double prev_wall = t_dec, prev_gpu = 0.0, prev_stage = 0.0, prev_plan = 0.0,
           prev_enc = 0.0, prev_commit = 0.0, prev_h2d = 0.0;
    uint32_t dump_i = 0;
    prev_gpu = C->prof_gpu_ffn + C->prof_gpu_mix + C->prof_gpu_head;
    prev_stage = S->stage_time; prev_plan = C->prof_plan; prev_enc = C->prof_enc;
    prev_commit = C->prof_commit; prev_h2d = S->bytes_h2d;
    const uint32_t pos_dec0 = pos;
    // SG_ONECB=1: one command buffer per decode token (GPU-resolved experts,
    // misses read from the host pool in place, GPU attention). Positions where
    // it does not apply fall back to the per-layer path below.
    id<MTLBuffer> idx_last = nil;
    C->onecb = getenv("SG_ONECB") != NULL && atoi(getenv("SG_ONECB")) != 0;
    if (g_ram.n_gone > 0 && failures == 0) {
        const bool none[ML_MAX_CHUNKS] = { false };
        const double ts = now_s();
        for (int b = 0; b < 2; b++) if (!ml_t_stage_wait(&TB, b)) failures++;
        if (failures == 0 && !ml_ram_sort(C, S, none)) { printf("ram: ordering the experts for decode failed\n"); failures++; }
        printf("ram: decode starts without %u of %u host chunks, the least used experts in them (%.2f s)\n", g_ram.n_gone, S->n_host_chunks, now_s() - ts);
    }
    // not where the host reads records itself
    const bool spec_lend = getenv("SG_MTP") != NULL && getenv("SG_SPEC") != NULL &&
                           getenv("SG_FREE_RUN") != NULL && atoi(getenv("SG_FREE_RUN")) != 0;
    if (C->onecb && ((g_kv_dev && ml_decode_gpu_sel(h)) || spec_lend) && use_tile && failures == 0 && n_gen > 1 && !pre_onecb &&
        (getenv("SG_LEND") == NULL || atoi(getenv("SG_LEND")) != 0) &&
        (getenv("SG_PROMO_ASYNC") == NULL || atoi(getenv("SG_PROMO_ASYNC")) != 0) &&
        (getenv("SG_CPU_PAR") == NULL || atoi(getenv("SG_CPU_PAR")) == 0) &&
        (getenv("SG_CAPTURE_CHECK") == NULL || atoi(getenv("SG_CAPTURE_CHECK")) == 0) &&
        (getenv("SG_ONECB_VERIFY") == NULL || atoi(getenv("SG_ONECB_VERIFY")) == 0) &&
        (getenv("SG_SELFTEST") == NULL || atoi(getenv("SG_SELFTEST")) == 0) && !ml_tile_lend(C, S, &TB)) failures++;
    if (C->onecb) {
        idx_last = ml_alloc(C->dev, (size_t)h->n_layer * h->indexer_head_size);
        const bool promote = getenv("SG_ONECB_PROMOTE") == NULL || atoi(getenv("SG_ONECB_PROMOTE")) != 0;
        if (idx_last == nil || !ml_onecb_init(C, S) || (promote && !ml_promo_init(C))) {
            printf("onecb: init failed, using the per-layer path\n");
            C->onecb = false;
        } else {
            // Keep wired host-RAM chunks <= 22 (5.50 GiB) so the AMD driver stays below the ~5.8 GiB GART cliff.
            if (g_ram.dec && getenv("SG_RAM_DROP") == NULL) {
                const uint32_t cap = getenv("SG_NW_CAP") ? (uint32_t)atoi(getenv("SG_NW_CAP")) : 22;
                const uint32_t nw = (uint32_t)__builtin_popcountll(ml_host_chunk_mask(S));
                if (nw > cap) (void)ml_ram_set(C, S, g_ram.n_gone + (nw - cap));
            }
            printf("onecb: one command buffer per decode token, misses read in place from host\n");
        }
    }
    // SG_ONECB_KVDEV (default on): attention reads its KV from Private copies
    // in VRAM instead of across PCIe; the prefill rows are copied over once.
    bool kv_mirrored = false;
    const bool head_merge = C->onecb && (getenv("SG_ONECB_HEAD") == NULL || atoi(getenv("SG_ONECB_HEAD")) != 0);
    if (C->onecb && g_kv_dev) {
        C->dsel_score = ml_alloc_private(C->dev, (size_t)ml_max_pools(h) * 4);
        C->dsel_blk = ml_alloc_private(C->dev, (size_t)h->indexer_top_k * 4);
        C->dsel_idx = ml_alloc_private(C->dev, ((size_t)h->indexer_top_k + 64) * 4);
        kv_mirrored = C->dsel_on = C->dsel_score != nil && C->dsel_blk != nil && C->dsel_idx != nil;
        if (!kv_mirrored) { printf("onecb: selection buffers failed\n"); failures++; }
        const uint32_t fmt = ml_kv_type();
        printf("onecb: attention KV only in VRAM (%u prefill rows, %s)\n", pos,
               fmt == ML_KV_F32 ? "f32" : fmt == ML_KV_Q4 ? "q4" : "q8");
    } else if (C->onecb && (getenv("SG_ONECB_KVDEV") == NULL || atoi(getenv("SG_ONECB_KVDEV")) != 0)) {
        const uint32_t kv_dim = h->n_head_kv * h->n_embd_head_k;
        // The mirror's row format (SG_KV_TYPE, see kv_elem). The host KV stays
        // f32 for the tile and host paths.
        uint32_t fmt = ml_kv_type();
        // the MTP drafter, speculative pairs and prefill-onecb read KV rows as
        // f32 through their own kernels; keep the mirror f32 when they are on
        if (fmt != ML_KV_F32 && (getenv("SG_MTP") != NULL || getenv("SG_SPEC") != NULL || pre_onecb)) {
            printf("onecb: quantized KV off (MTP, spec or prefill-onecb read KV as f32)\n");
            fmt = ML_KV_F32;
        }
        const bool quant = fmt != ML_KV_F32;
        const NSUInteger bytes = (NSUInteger)g_ctx * ml_kv_row_bytes(fmt, kv_dim);
        id<MTLCommandBuffer> mcb = [C->queue commandBuffer];
        id<MTLBlitCommandEncoder> mb = quant ? nil : [mcb blitCommandEncoder];
        id<MTLComputeCommandEncoder> me = quant ? [mcb computeCommandEncoder] : nil;
        bool ok_alloc = true;
        for (uint32_t il = 0; il < h->n_layer && ok_alloc; il++) {
            if (h->is_recr[il]) continue;
            ST[il].kv_dev = [C->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            ST[il].vv_dev = [C->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (ST[il].kv_dev == nil || ST[il].vv_dev == nil) { ok_alloc = false; break; }
            ml_hold(ST[il].kv_dev);
            ml_hold(ST[il].vv_dev);
            ST[il].kv_dev_fmt = fmt;
            if (pos == 0) continue;
            if (quant) {
                for (int t = 0; t < 2; t++) {
                    [me setComputePipelineState:C->kvq];
                    [me setBuffer:(t == 0 ? ST[il].kv : ST[il].vv) offset:0 atIndex:0];
                    [me setBuffer:(t == 0 ? ST[il].kv_dev : ST[il].vv_dev) offset:0 atIndex:1];
                    [me setBytes:&kv_dim length:4 atIndex:2];
                    const uint32_t row0 = 0;
                    [me setBytes:&row0 length:4 atIndex:3];
                    [me setBytes:&fmt length:4 atIndex:4];
                    [me dispatchThreadgroups:MTLSizeMake(kv_dim / 32, pos, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            } else {
                const NSUInteger used = (NSUInteger)pos * kv_dim * sizeof(float);
                [mb copyFromBuffer:ST[il].kv sourceOffset:0 toBuffer:ST[il].kv_dev destinationOffset:0 size:used];
                [mb copyFromBuffer:ST[il].vv sourceOffset:0 toBuffer:ST[il].vv_dev destinationOffset:0 size:used];
            }
        }
        [mb endEncoding];
        [me endEncoding];
        [mcb commit];
        [mcb waitUntilCompleted];
        if (!ok_alloc || mcb.status == MTLCommandBufferStatusError) {
            printf("onecb: KV mirror failed\n");
            failures++;
        } else {
            kv_mirrored = true;
            if (ml_decode_gpu_sel(h) && g_ctx > h->indexer_top_k) {
                const uint32_t mp = ml_max_pools(h);
                bool sok = true;
                C->dsel_score = ml_alloc_private(C->dev, (size_t)mp * 4);
                C->dsel_blk = ml_alloc_private(C->dev, (size_t)h->indexer_top_k * 4);
                C->dsel_idx = ml_alloc_private(C->dev, ((size_t)h->indexer_top_k + 64) * 4);
                sok = C->dsel_score != nil && C->dsel_blk != nil && C->dsel_idx != nil;
                id<MTLCommandBuffer> pc = [C->queue commandBuffer];
                id<MTLBlitCommandEncoder> pb = [pc blitCommandEncoder];
                for (uint32_t il = 0; il < h->n_layer && sok; il++) {
                    if (h->is_recr[il] || h->compress_ratio[il] == 0) continue;
                    ST[il].pool_dev = ml_alloc_private(C->dev, (size_t)mp * h->indexer_head_size * 4);
                    if (ST[il].pool_dev == nil) { sok = false; break; }
                    const NSUInteger used = (NSUInteger)(pos / h->compress_ratio[il]) * h->indexer_head_size * 4;
                    if (used > 0) [pb copyFromBuffer:ST[il].idx_pool sourceOffset:0
                                            toBuffer:ST[il].pool_dev destinationOffset:0 size:used];
                }
                [pb endEncoding]; [pc commit]; [pc waitUntilCompleted];
                C->dsel_on = sok && pc.status != MTLCommandBufferStatusError;
                if (!C->dsel_on) printf("onecb: GPU key selection off (allocation failed)\n");
            }
            printf("onecb: attention KV in VRAM (%u prefill rows mirrored, %s)\n", pos,
                   fmt == ML_KV_F32 ? "f32" : fmt == ML_KV_Q4 ? "q4" : "q8");
        }
    }
    uint32_t onecb_tokens = 0;
    sg_prof_begin();
    bool head_ready = false;   // the onecb token already computed these logits
    if (pre_onecb && failures == 0) {
        const double tp0 = now_s();
        const bool pairs = (getenv("SG_PREFILL_PAIRS") == NULL || atoi(getenv("SG_PREFILL_PAIRS")) != 0) &&
                           head_merge && !C->cpu_par;
        static ml_act AP;
        id<MTLBuffer> idxp = nil, lgp = nil;
        bool ok = C->onecb && kv_mirrored;
        if (!ok) printf("\nprefill-onecb: needs the onecb path with KV in VRAM\n");
        if (ok && pairs) {
            memset(&AP, 0, sizeof(AP));
            idxp = ml_alloc(C->dev, (size_t)h->n_layer * h->indexer_head_size);
            lgp = ml_alloc(C->dev, h->n_vocab);
            ok = ml_act_init(C, &AP) && idxp != nil && lgp != nil;
            for (uint32_t il = 0; il < h->n_layer && ok; il++) {
                if (!h->is_recr[il] || ST[il].conv_bak != nil) continue;
                ST[il].conv_bak = ml_alloc_state(C, (size_t)3 * h->ssm_conv_dim);
                ST[il].ssm_bak = ml_alloc_state(C, (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state);
                ok = ST[il].conv_bak != nil && ST[il].ssm_bak != nil;
                if (ok && ST[il].ple_hist != nil) {
                    ST[il].ple_bak = ml_alloc_state(C, (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out);
                    ok = ST[il].ple_bak != nil;
                }
            }
            if (!ok) printf("\nprefill-onecb: pair buffers failed\n");
        }
        // hc copies of token t's embedding into act X's residual
        bool (^embed)(uint32_t, ml_act *) = ^bool(uint32_t t, ml_act *X) {
            if (!sg_dequant_row(te->type, emb_tab + (size_t)t * row_bytes, embd, n)) return false;
            for (uint32_t s = 0; s < h->n_hc; s++) memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            memcpy([X->res contents], res_host, (size_t)hcd * sizeof(float));
            return true;
        };
        uint32_t p = n_pre, n_pairs = 0;
        while (ok && p < n_prompt) {
            if (!ml_onecb_ok(C, LS, pos) || pos + 2 > g_ctx) { ok = false; break; }
            if (pairs && p + 1 < n_prompt) {
                const bool last = p + 2 == n_prompt;
                ok = embed(prompt[p], &A) && embed(prompt[p + 1], &AP);
                const ml_tok2 t2 = { prompt[p + 1], &AP, idxp, lgp };
                ok = ok && ml_token_onecb(C, S, LS, ST, &A, prompt[p], pos, prev_tok, idx_last, last ? &H : NULL, &t2);
                if (!ok) break;
                // the second token's indexer row joins the pool, as an accepted draft's
                const float *last_idx = (const float *)[idxp contents];
                for (uint32_t il = 0; il < h->n_layer; il++) {
                    if (h->is_recr[il]) continue;
                    ml_state_use(&A, &ST[il], true);
                    ml_attn_pool_host(C, &LS[il], &A, pos + 1, last_idx + (size_t)il * h->indexer_head_size);
                }
                // the trunk continues from the second token's residual
                memcpy([A.res contents], [AP.res contents], (size_t)hcd * sizeof(float));
                if (last) {
                    memcpy([H.logits contents], [lgp contents], (size_t)h->n_vocab * sizeof(float));
                    head_ready = true;
                }
                onecb_tokens++;
                n_pairs++;
                pos += 2;
                p += 2;
            } else {
                const bool last = p + 1 == n_prompt;
                ok = embed(prompt[p], &A) &&
                     ml_token_onecb(C, S, LS, ST, &A, prompt[p], pos, prev_tok, idx_last,
                                    last && head_merge ? &H : NULL, NULL);
                if (ok && last) head_ready = head_merge;
                onecb_tokens++;
                pos += 1;
                p += 1;
            }
        }
        if (!ok) {
            printf("\ngen: prefill-onecb failed at pos %u\n", pos);
            failures++;
        }
        const double tp = now_s() - tp0;
        printf("\nprefill-onecb: %u prompt tokens in %.3f s (%u pairs), %.1f ms/token\n",
               n_prompt - n_pre, tp, n_pairs, n_prompt > n_pre ? tp * 1e3 / (n_prompt - n_pre) : 0.0);
        C->prof_prefill += tp;
        t_dec += tp;
        prev_wall = t_dec;
    }
    if (tail_n > 0 && failures == 0) {
        const double tp0 = now_s();
        bool ok = C->onecb && head_merge;
        for (uint32_t p = start; p < n_prompt && ok; p++) {
            const bool last = p + 1 == n_prompt;
            // nothing prebuilt in front of a DFlash step: it would drop the buffers, and the slot fills in them
            C->pre_next = !last || (n_gen > 1 && !(g_df != NULL && getenv("SG_DFLASH_SPEC") != NULL));
            C->free_run = last && getenv("SG_FREE_RUN") != NULL;
            ok = sg_dequant_row(te->type, emb_tab + (size_t)prompt[p] * row_bytes, embd, n);
            for (uint32_t s = 0; s < h->n_hc; s++) memcpy((float *)[A.res contents] + (size_t)s * n, embd, n * sizeof(float));
            ok = ok && ml_token_onecb(C, S, LS, ST, &A, prompt[p], p, prev_tok, idx_last, &H, NULL);
            onecb_tokens++;
        }
        pos = n_prompt;
        head_ready = ok;
        if (ok && Z.path != NULL) ok = ml_sess_ckpt(C, &Z, ST, 2, pos, prev_tok);
        if (!ok) { printf("\ngen: the short prompt's decode steps failed\n"); failures++; }
        const double tp = now_s() - tp0;
        printf("\ntail: %u prompt tokens through decode in %.3f s\n", tail_n, tp);
        C->prof_prefill += tp;
        t_dec += tp;
        prev_wall = t_dec;
    }
    uint32_t mtp_draft = 0;
    double mtp_time = 0.0;
    // SG_MTP_GPU=0: the draft step through the per-layer host path
    const bool mtp_gpu = C->onecb && (getenv("SG_MTP_GPU") == NULL || atoi(getenv("SG_MTP_GPU")) != 0);
    C->io_defer = MT.on && mtp_gpu && C->promo_async && getenv("SG_IO_DEFER0") == NULL;
#define ML_MTP_STEP(tok_, pos_, out_) \
    (mtp_gpu ? ml_mtp_step_gpu(C, S, &MT, &A, MT.hsave, (tok_), (pos_), (out_)) \
             : ml_mtp_step(C, &MT, &A, MT.hsave, (tok_), (pos_), (out_)))
    // SG_SPEC=1 (with SG_MTP=1, SG_ONECB=1, SG_FREE_RUN=1): speculative
    // greedy decode. Each pass runs the trunk on [t at pos, draft at pos+1] in
    // one command buffer; the draft is kept when the trunk's own prediction at
    // pos+1 equals it, which also yields the token after it. On rejection the
    // recurrent state rolls back to after t (pointer swap with the backups).
    const bool spec = getenv("SG_SPEC") != NULL && MT.on && C->onecb && head_merge &&
                      !C->cpu_par && getenv("SG_FREE_RUN") != NULL;
    uint64_t spec_passes = 0, spec_acc = 0;
    if (getenv("SG_SPEC") != NULL && !spec)
        printf("spec: needs SG_MTP=1 SG_ONECB=1 SG_FREE_RUN=1, no SG_CPU_PAR, merged head\n");
    if (spec && failures == 0) {
        static ml_act A2;
        memset(&A2, 0, sizeof(A2));
        id<MTLBuffer> idx2 = ml_alloc(C->dev, (size_t)h->n_layer * h->indexer_head_size);
        id<MTLBuffer> lg2 = ml_alloc(C->dev, h->n_vocab);
        bool ok = ml_act_init(C, &A2) && idx2 != nil && lg2 != nil;
        id<MTLBuffer> res2 = A2.res;
        for (uint32_t il = 0; il < h->n_layer && ok; il++) {
            if (!h->is_recr[il]) continue;
            ST[il].conv_bak = ml_alloc_state(C, (size_t)3 * h->ssm_conv_dim);
            ST[il].ssm_bak = ml_alloc_state(C, (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state);
            ok = ST[il].conv_bak != nil && ST[il].ssm_bak != nil;
            if (ok && ST[il].ple_hist != nil) {
                ST[il].ple_bak = ml_alloc_state(C, (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * h->n_embd_out);
                ok = ST[il].ple_bak != nil;
            }
        }
        uint32_t (^argmax)(id<MTLBuffer>) = ^uint32_t(id<MTLBuffer> b) {
            return ml_argmax((const float *)[b contents], h->n_vocab);
        };
        uint32_t emitted = 0;
        void (^emit)(uint32_t) = ^(uint32_t t) {
            ml_tok_out(t);
            printf(" %u", t);
            fflush(stdout);
        };
        // the first token from the prompt's last residual
        if (ok) {
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ml_hc_final(enc, C, &H, &A);
            ml_mv_fast(C, enc, &H.lm_head, A.mixed, 0, H.logits, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = cb.status != MTLCommandBufferStatusError;
        }
        uint32_t t = ok ? argmax(H.logits) : 0, d = 0;
        if (ok) { emit(t); emitted++; }
        memcpy(MT.hsave, [A.res contents], (size_t)hcd * sizeof(float));
        const double tm0 = now_s();
        ok = ok && ML_MTP_STEP(t, pos, &d);
        mtp_time += now_s() - tm0;
        while (ok && emitted < n_gen) {
            if (pos + 2 > g_ctx) { ok = false; break; }
            // trunk inputs: hc copies of each token's embedding
            if (!sg_dequant_row(te->type, emb_tab + (size_t)t * row_bytes, embd, n)) { ok = false; break; }
            for (uint32_t s = 0; s < h->n_hc; s++) memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            memcpy([A.res contents], res_host, (size_t)hcd * sizeof(float));
            if (!sg_dequant_row(te->type, emb_tab + (size_t)d * row_bytes, embd, n)) { ok = false; break; }
            for (uint32_t s = 0; s < h->n_hc; s++) memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            memcpy([res2 contents], res_host, (size_t)hcd * sizeof(float));
            int64_t prev_save[8];
            memcpy(prev_save, prev_tok, sizeof(prev_save));
            const ml_tok2 t2 = { d, &A2, idx2, lg2 };
            ok = ml_token_onecb(C, S, LS, ST, &A, t, pos, prev_tok, idx_last, &H, &t2);
            onecb_tokens++;
            spec_passes++;
            if (!ok) break;
            const uint32_t y1 = argmax(H.logits);
            emit(y1);
            emitted++;
            if (y1 == d) {
                spec_acc++;
                // the draft's position is kept: its indexer row joins the pool
                const float *last = (const float *)[idx2 contents];
                for (uint32_t il = 0; il < h->n_layer; il++) {
                    if (h->is_recr[il]) continue;
                    ml_state_use(&A, &ST[il], true);
                    ml_attn_pool_host(C, &LS[il], &A, pos + 1, last + (size_t)il * h->indexer_head_size);
                }
                t = argmax(lg2);
                if (emitted < n_gen) { emit(t); emitted++; }
                memcpy(MT.hsave, [res2 contents], (size_t)hcd * sizeof(float));
                pos += 2;
            } else {
                // back to the state after t
                for (uint32_t il = 0; il < h->n_layer; il++) {
                    if (!h->is_recr[il]) continue;
                    id<MTLBuffer> x = ST[il].conv_state; ST[il].conv_state = ST[il].conv_bak; ST[il].conv_bak = x;
                    x = ST[il].ssm_state; ST[il].ssm_state = ST[il].ssm_bak; ST[il].ssm_bak = x;
                    if (ST[il].ple_hist != nil) {
                        x = ST[il].ple_hist; ST[il].ple_hist = ST[il].ple_bak; ST[il].ple_bak = x;
                    }
                }
                for (uint32_t s = 7; s > 0; s--) prev_save[s] = prev_save[s - 1];
                prev_save[0] = t;
                memcpy(prev_tok, prev_save, sizeof(prev_save));
                t = y1;
                memcpy(MT.hsave, [A.res contents], (size_t)hcd * sizeof(float));
                pos += 1;
            }
            if (emitted >= n_gen) break;
            const double tm1 = now_s();
            ok = ML_MTP_STEP(t, pos, &d);
            mtp_time += now_s() - tm1;
        }
        if (!ok) {
            printf("\nspec: failed at pos %u\n", pos);
            failures++;
        }
        printf("\nspec: %llu passes, %llu drafts accepted (%.1f%%), %.2f tokens per pass\n",
               (unsigned long long)spec_passes, (unsigned long long)spec_acc,
               spec_passes ? 100.0 * spec_acc / spec_passes : 0.0,
               spec_passes ? (double)(emitted - 1) / spec_passes : 0.0);
    }
    // SG_DFLASH_SPEC=1 (with SG_DFLASH, SG_FREE_RUN=1): greedy decode that runs
    // the drafts through the trunk with the token they follow, SG_DFLASH_N + 1
    // tokens a step, and keeps those the trunk itself would have written.
    bool dspec = g_df != NULL && getenv("SG_DFLASH_SPEC") != NULL && atoi(getenv("SG_DFLASH_SPEC")) != 0;
    static ml_drafts DR;
    if (dspec) {
        if (g_df_n > ML_FEW - 1) g_df_n = ML_FEW - 1;
        if (!C->onecb || !g_kv_dev || (getenv("SG_FREE_RUN") == NULL && oracle == NULL) || !ml_draft_init(C, &DR, LS, ST)) {
            printf("dflash: SG_DFLASH_SPEC needs SG_ONECB=1 SG_PREFILL_TILE=1, and SG_FREE_RUN=1 or --oracle\n");
            failures++;
        }
    }
    if (dspec && failures == 0 && getenv("SG_FREE_RUN") == NULL) {
        // the oracle's tokens through drafted steps, nothing drafted; SG_DUMP_LOGITS as below
        const size_t row = (size_t)h->n_vocab * sizeof(float);
        FILE *f = getenv("SG_DUMP_LOGITS") != NULL ? fopen(getenv("SG_DUMP_LOGITS"), "wb") : NULL;
        DR.F.h_logits = [C->dev newBufferWithLength:ML_FEW * row options:MTLResourceStorageModeShared];
        bool ok = DR.F.h_logits != nil && ml_head_now(C, &H, &A);
        if (ok && ml_argmax((const float *)[H.logits contents], h->n_vocab) != oracle[0]) mism++;
        if (ok && f != NULL) ok = fwrite([H.logits contents], row, 1, f) == 1;
        for (uint32_t i = 0; i + 1 < n_gen && ok;) @autoreleasepool {
            const uint32_t T = n_gen - 1 - i < ML_FEW ? n_gen - 1 - i : ML_FEW;
            const float *lg = (const float *)[DR.F.h_logits contents];
            ok = ml_draft_feed(C, S, LS, ST, &A, &H, &DR, oracle + i, T, pos, prev_tok) >= 0;
            for (uint32_t t = 0; t < T && ok; t++) mism += ml_argmax(lg + (size_t)t * h->n_vocab, h->n_vocab) != oracle[i + t + 1];
            if (ok && f != NULL) ok = fwrite(lg, row, T, f) == T;
            i += T;
            pos += T;
        }
        if (f != NULL && fclose(f) != 0) ok = false;
        if (!ok) { printf("\ndflash: failed at pos %u\n", pos); failures++; }
    } else if (dspec && failures == 0) {
        ml_head_now(C, &H, &A);
        uint32_t tok = ml_argmax((const float *)[H.logits contents], h->n_vocab), done = 1;
        ml_tok_out(tok);
        printf(" %u", tok);
        ml_tp_init(C);   // SG_TILE_PROF: the steps' kernels, summed over all steps
        memset(TP.t, 0, sizeof(TP.t)); memset(TP.f, 0, sizeof(TP.f));
        DR.to_plain = getenv("SG_DFLASH_PLAIN") != NULL && atoi(getenv("SG_DFLASH_PLAIN")) != 0;
        DR.idx_last = idx_last; DR.emb = (const char *)emb_tab; DR.emb_row = row_bytes; DR.emb_type = te->type;
        bool ok = true;
        const double ts = now_s();
        while (ok && done < n_gen && pos < g_ctx) @autoreleasepool {
            uint32_t out[ML_FEW];
            const uint32_t left = n_gen - done, got = ml_draft_step(C, S, LS, ST, &A, &H, &DR, tok, pos, left, left > 1, prev_tok, NULL, NULL, out);
            if (got == 0) { ok = false; break; }
            for (uint32_t r = 0; r < got; r++) { ml_tok_out(out[r]); printf(" %u", out[r]); }
            for (uint32_t t = 0; t < got && Z.path != NULL; t++) Z.toks[pos + t] = DR.last[t];
            done += got;
            pos += got;
            tok = out[got - 1];
        }
        const double dt = now_s() - ts;
        ok = ok && ml_draft_flush(C, S, LS, ST, &A, &DR, pos, prev_tok);   // for the session file
        if (!ok) { printf("\ndflash: failed at pos %u\n", pos); failures++; }
        if (TP.on) printf("\n");
        ml_tp_report(DR.F.gpu);
        ml_draft_report(&DR, done - 1, dt);
    }
    for (uint32_t i = 0; i < (spec || dspec ? 0 : n_gen) && failures == 0; i++) {
        id<MTLCommandBuffer> cb = nil;   // none when the token already computed its head
        const double th0 = now_s();
        if (!head_ready) {
            cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ml_hc_final(enc, C, &H, &A);
            ml_mv_fast(C, enc, &H.lm_head, A.mixed, 0, H.logits, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        head_ready = false;
        if (cb != nil && getenv("SG_ONECB_TRACE") != NULL && i < 8) {
            fprintf(stderr, "head trace: wall %.2f ms gpu %.2f ms\n", (now_s() - th0) * 1e3,
                    (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
        }
        if (cb != nil && cb.status == MTLCommandBufferStatusError) {
            printf("\ngen: head command buffer failed at token %u\n", i);
            failures++;
            break;
        }
        if (cb != nil && cb.GPUEndTime > cb.GPUStartTime) {
            C->prof_gpu_head += cb.GPUEndTime - cb.GPUStartTime;
        }
        if (pend_live) {
            if (!ml_ffn_end(C, &pend)) failures++;
            pend_live = false;
        }
        const float *logits = (const float *)[H.logits contents];
        {
            // SG_DUMP_LOGITS=file appends every position's logits (f32) for
            // offline equivalence checks between decode paths
            static FILE *dump = NULL;
            static int dump_init = 0;
            if (!dump_init) {
                dump_init = 1;
                if (getenv("SG_DUMP_LOGITS") != NULL) dump = fopen(getenv("SG_DUMP_LOGITS"), "wb");
            }
            if (dump != NULL) {
                fwrite(logits, sizeof(float), h->n_vocab, dump);
                fflush(dump);
            }
        }
        const uint32_t best = C->best_ok ? C->best : ml_argmax(logits, h->n_vocab);
        C->best_ok = false;
        const bool has_oracle = oracle != NULL;
        const uint32_t expect = has_oracle ? oracle[i] : best;
        ml_tok_out(best);
        if (MT.on && i > 0) {
            MT.drafts++;
            if (best == mtp_draft) MT.accepted++;
        }
        printf(" %u%s", best, !has_oracle || best == expect ? "" : "*");
        fflush(stdout);
        if (has_oracle && best != expect) mism++;
        if (i + 1 < n_gen) {
            // SG_FREE_RUN=1 feeds back the GPU's own token instead of the
            // oracle's: long decodes then follow natural routing, and runs are
            // compared to each other rather than to the oracle ids
            static int free_run = -1;
            if (free_run < 0) free_run = getenv("SG_FREE_RUN") != NULL;
            const uint32_t next = (free_run || !has_oracle) ? best : expect;
            // the drafter runs beside the decode: its drafts are only compared
            // with the tokens that follow
            if (g_df != NULL) {
                static uint32_t dr[DF_MAX_BLOCK], at, steps, kept;
                static double wall, gpu;
                bool hit = steps > 0 && at < g_df_n && dr[at] == next;
                if (hit) { at++; kept++; }
                const bool redraft = steps == 0 || !hit;
                const double td = now_s();
                if (!ml_df_run(C, redraft ? &H : NULL, next, i > 0 ? 1 : 0, i > 0 ? pos - 1 : pos, dr, NULL)) { failures++; break; }
                if (redraft) {
                    at = 0; steps++;
                    wall += now_s() - td; gpu += g_df_gpu;
                    if (getenv("SG_DFLASH_TRACE") != NULL) {
                        fprintf(stderr, "draft after %u at %u:", next, pos);
                        for (uint32_t k = 0; k < g_df_n; k++) fprintf(stderr, " %u", dr[k]);
                        fprintf(stderr, "\n");
                    }
                }
                if (i + 2 == n_gen) printf("\ndflash: %u steps, %u of %u drafts right, %.2f tokens a step; a draft takes %.2f ms (GPU %.2f)\n",
                                           steps, kept, steps * g_df_n, (double)(kept + steps) / steps, 1e3 * wall / steps, 1e3 * gpu / steps);
            }
            if (MT.on) {
                // draft pos+1 from the trunk residual at pos-1 and the token at pos
                const double tm0 = now_s();
                memcpy(MT.hsave, [A.res contents], (size_t)hcd * sizeof(float));
                if (pos + 1 >= g_ctx || !ML_MTP_STEP(next, pos, &mtp_draft)) {
                    printf("\ngen: MTP step failed at pos %u\n", pos);
                    failures++;
                    break;
                }
                mtp_time += now_s() - tm0;
            }
            if (!sg_dequant_row(te->type, emb_tab + (size_t)next * row_bytes, embd, n)) {
                failures++;
                break;
            }
            for (uint32_t s = 0; s < h->n_hc; s++) {
                memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            }
            memcpy([A.res contents], res_host, (size_t)hcd * sizeof(float));
            bool ok = true;
            bool one = C->onecb && ml_onecb_ok(C, LS, pos);
            if (!one && g_kv_dev) {
                printf("\ngen: the one-buffer path stopped at pos %u and KV is only in VRAM (SG_KV_HOST=1 avoids this)\n", pos);
                failures++;
                break;
            }
            if (!one && kv_mirrored) {
                // selection started: the onecb path is done, hand the KV back
                kv_mirrored = false;
                ok = ml_kv_unmirror(C, ST, pos);
            }
            if (ok && one) {
                C->pre_next = i + 2 < n_gen && !MT.on;
                C->free_run = free_run != 0;
                bool pn = C->pre_next;
                ok = ml_ram_decode(C, S, &pn);
                C->pre_next = pn;
                ok = ok && ml_token_onecb(C, S, LS, ST, &A, next, pos, prev_tok, idx_last,
                                    head_merge ? &H : NULL, NULL);
                head_ready = ok && head_merge;
                onecb_tokens++;
            }
            for (uint32_t il = 0; il < h->n_layer && ok && !one; il++) {
                const double t_l = now_s();
                ml_state_use(&A, &ST[il], !h->is_recr[il]);
                if (early_commit) {
                    C->pend = &pend;
                    C->pend_live = pend_live;
                }
                ok = ml_mix(C, &LS[il], &A, next, pos, prev_tok, NULL, true);
                if (pend_live && !C->pend_live && C->pend == &pend) {
                    // drained inside the mixer, overlapped with its GPU work
                    pend_live = false;
                    if (!C->pend_ok) ok = false;
                }
                C->pend = NULL;
                C->pend_live = false;
                if (ok) {
                    if (pend_live) { ok = ml_ffn_end(C, &pend); pend_live = false; }
                    if (ok) {
                        ok = ml_ffn_begin(C, &LS[il], &A, &pend);
                        pend_live = ok;
                    }
                }
                if (!ok) fprintf(stderr, "decode: layer %u failed\n", il);
                if (il < SG_MAX_LAYERS) C->prof_layer[il] += now_s() - t_l;
            }
            if (pend_live) {
                if (!ml_ffn_end(C, &pend)) ok = false;
                pend_live = false;
            }
            if (Z.path != NULL && ok) Z.toks[pos] = next;
            pos++;
            if (!ok) {
                printf("\ngen: forward failed at pos %u\n", pos - 1);
                failures++;
                break;
            }
        }
    }
    printf("\n");
    if (Z.path != NULL && failures == 0) {
        if (pos > n_prompt && !ml_sess_ckpt(C, &Z, ST, 3, pos, prev_tok)) failures++;
        else if (!ml_sess_save(C, &Z, ST, pos)) failures++;
    }
    ml_io_flush(C);   // a deferred I/O-queue buffer of the last position
    if (g_ram.n_hole > 0) printf("ram: %llu tokens with host chunks missing, run again %llu times for %llu experts from the SSD, %.2f s\n",
                                 (unsigned long long)g_ram.n_hole, (unsigned long long)g_ram.n_redo, (unsigned long long)g_ram.n_load, g_ram.t_redo);
    if (C->cpu_par) printf("cpu-par: %llu experts on the CPU (%.2f per position), worker busy %.2f s, waiting %.2f s\n",
                           (unsigned long long)C->cpu_experts, onecb_tokens ? (double)C->cpu_experts / onecb_tokens : 0.0,
                           C->cpu_busy, C->cpu_wait);
    if (C->onecb && getenv("SG_ONECB_VERIFY") != NULL && C->promo_ents != nil) {
        // every expert record, host or VRAM, against the GGUF bytes: catches
        // lost writebacks of evicted experts
        if (C->promo_async && C->dma_seq >= 1) {
            // land everything in flight: the I/O queue, then the last fill list
            if (!ml_ev_wait(C->dma_ev, 2 * (C->dma_seq - 1) + 2, now_s() + 10.0))
                fprintf(stderr, "onecb verify: I/O queue did not finish\n");
            id<MTLCommandBuffer> pcb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
            // the plan before last has not had its token-start fills yet either
            if (C->dma_seq >= 2) ml_promo_fill_encode(C, S, penc, C->dma_seq - 2);
            ml_promo_fill_encode(C, S, penc, C->dma_seq - 1);
            [penc endEncoding];
            [pcb commit];
            [pcb waitUntilCompleted];
            ml_xtab_sync(C, S);
        }
        if (C->promo_pending) {
            // land the last token's swaps first
            id<MTLCommandBuffer> pcb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
            ml_promo_encode(C, S, penc);
            [penc endEncoding];
            [pcb commit];
            [pcb waitUntilCompleted];
        }
        if (g_ram.n_gone > 0) (void)ml_ram_set(C, S, 0);
        if (g_ram.n_gone > 0) { printf("onecb verify: not with experts on the SSD\n"); return 1; }
        id<MTLBuffer> vb = [C->dev newBufferWithLength:S->max_rec options:MTLResourceStorageModeShared];
        const uint32_t badv = ml_store_check(S, C->queue, C->m, vb, S->arena);
        printf("onecb verify: %u bad expert records after decode\n", badv);
    }
    if (C->promo_time > 0) printf("onecb: promotion copies %.2f ms of GPU per position\n",
                                  C->promo_time * 1e3 / (onecb_tokens ? onecb_tokens : 1));
    if (MT.on) printf("mtp: %llu of %llu drafts accepted (%.1f%%), draft step %.2f ms\n",
                      (unsigned long long)MT.accepted, (unsigned long long)MT.drafts,
                      MT.drafts ? 100.0 * MT.accepted / MT.drafts : 0.0,
                      MT.drafts ? mtp_time * 1e3 / MT.drafts : 0.0);
    if (getenv("SG_USAGE") != NULL && failures == 0) {
        // old counts fade, so the profile follows what the model is used for
        const size_t want_n = (size_t)h->n_layer_all * 256;
        uint64_t sum = 0;
        for (size_t i = 0; i < want_n; i++) sum += S->usage[i];
        for (size_t i = 0; sum > 64000000 && i < want_n; i++) S->usage[i] /= 2;
        char tmp[1040];
        const int un = snprintf(tmp, sizeof(tmp), "%s.tmp.XXXXXX", getenv("SG_USAGE"));
        const int ufd = (un > 0 && (size_t)un < sizeof(tmp)) ? mkstemp(tmp) : -1;
        FILE *f = ufd >= 0 ? fdopen(ufd, "wb") : NULL;
        if (f == NULL && ufd >= 0) { close(ufd); unlink(tmp); }
        const bool ok = f != NULL && fwrite(S->usage, 4, want_n, f) == want_n;
        if ((f != NULL && fclose(f) != 0) || !ok || rename(tmp, getenv("SG_USAGE")) != 0) {
            if (ufd >= 0) unlink(tmp);
            fprintf(stderr, "usage: could not write %s\n", getenv("SG_USAGE"));
        }
    }
    if (C->onecb) printf("onecb: %u of %u decode positions ran as one command buffer\n",
                         onecb_tokens, pos - pos_dec0);
    sg_prof_end(C->dev, pos - pos_dec0);   // every decode buffer has been waited
    {
        const double wall = now_s() - prev_wall;
        const double gpu = (C->prof_gpu_ffn + C->prof_gpu_mix + C->prof_gpu_head) - prev_gpu;
        const double stage = S->stage_time - prev_stage;
        const double plan = C->prof_plan - prev_plan;
        const double enc = C->prof_enc - prev_enc;
        const double commit = C->prof_commit - prev_commit;
        const double mb = (double)(S->bytes_h2d - prev_h2d) / 1048576.0;
        fprintf(stderr, "gen: token %u: wall %.1f ms | gpu %.1f (head+ffn+mix) | cpu stage %.1f (%.1f MB, %.1f GB/s) commit %.1f plan %.1f enc %.1f | idle+sched %.1f\n",
                dump_i++, wall * 1e3, gpu * 1e3, stage * 1e3, mb,
                stage > 0 ? mb / stage / 1e3 : 0.0,
                commit * 1e3, plan * 1e3, enc * 1e3,
                (wall - gpu - stage - plan - enc - commit) * 1e3);
        prev_wall = now_s(); prev_gpu = C->prof_gpu_ffn + C->prof_gpu_mix + C->prof_gpu_head;
        prev_stage = S->stage_time; prev_plan = C->prof_plan; prev_enc = C->prof_enc;
        prev_commit = C->prof_commit; prev_h2d = S->bytes_h2d;
    }
    const uint64_t ssd_reads = S->sync_ssd_expert_reads - ssd0;
    const bool io_ok = ssd_reads == 0;
    if (!io_ok) failures++;
    if (oracle != NULL) {
        printf("gen: %u positions, %u/%u generated tokens mismatched vs CPU %s\n",
               pos, mism, n_gen, mism == 0 && failures == 0 ? "OK" : "FAIL");
    } else {
        printf("gen: %u positions, %u generated tokens (free run) %s\n",
               pos, n_gen, failures == 0 ? "OK" : "FAIL");
    }
    sg_ple_stats ps;
    sg_ple_cache_stats(pc, &ps);
    const double dec_mix = C->prof_mix - pre_mix, dec_ffn = C->prof_ffn - pre_ffn;
    {
        const uint32_t n_dec = pos > n_prompt ? pos - n_prompt : 1;
        double tot = 0.0;
        for (uint32_t i = 0; i < h->n_layer; i++) tot += C->prof_layer[i];
        fprintf(stderr, "gen: per-layer decode (ms/pos, %u positions):", n_dec);
        for (uint32_t i = 0; i < h->n_layer; i++) {
            fprintf(stderr, " %u:%.1f", i, C->prof_layer[i] / n_dec * 1e3);
        }
        fprintf(stderr, "\ngen: gpu mix ssm %.2f s / attn %.2f s\n",
                C->prof_gpu_mix_recr, C->prof_gpu_mix_attn);
        fprintf(stderr, "\nsum %.2f s over %u positions, %.2f s/pos (decode wall %.2f s)\n",
                tot, n_dec, tot / n_dec, now_s() - t_dec);
    }
    printf("gen: decode ffn breakdown plan %.2f enc %.2f wait %.2f commit %.2f "
           "| gpu ffn %.2f (%llu cbs) gpu mix %.2f (%llu cbs)\n",
           C->prof_plan, C->prof_enc, C->prof_wait, C->prof_commit,
           C->prof_gpu_ffn, (unsigned long long)C->prof_cbs_ffn,
           C->prof_gpu_mix, (unsigned long long)C->prof_cbs_mix);
    {
        const uint32_t n_dec = pos > n_prompt ? pos - n_prompt : 1;
        printf("gen: prefill %.2f s (mixer %.2f, ffn %.2f) | decode %.2f s/pos "
               "(mixer %.2f, ffn %.2f) | total %.2f s/pos\n",
               C->prof_prefill, pre_mix, pre_ffn, (now_s() - t_dec) / n_dec,
               dec_mix, dec_ffn, (C->prof_prefill + (now_s() - t_dec)) / (double)pos);
    }
    const uint64_t page_lookups = ps.req;
    printf("gen: ple %llu rows (%llu row hits, %llu row misses, %.1f%% hit), "
           "%llu page lookups (%llu page hits, %.1f%% hit), %llu page reads "
           "(%.2f MiB) in %llu preadv, waited %.3f s\n",
           (unsigned long long)(ps.row_hit + ps.row_miss),
           (unsigned long long)ps.row_hit, (unsigned long long)ps.row_miss,
           (ps.row_hit + ps.row_miss)
               ? 100.0 * (double)ps.row_hit / (double)(ps.row_hit + ps.row_miss) : 0.0,
           (unsigned long long)page_lookups, (unsigned long long)ps.hit,
           page_lookups ? 100.0 * (double)ps.hit / (double)page_lookups : 0.0,
           (unsigned long long)ps.read, (double)ps.bytes / 1048576.0,
           (unsigned long long)ps.calls, ps.wait);
    const uint64_t assigns = S->pre_assign, groups = S->pre_groups;
    printf("gen: prefill %llu assignments in %llu expert groups, %llu groups resident in "
           "VRAM (%.1f%%), %.2f GiB staged H2D, %.2f GiB D2H\n",
           (unsigned long long)assigns, (unsigned long long)groups,
           (unsigned long long)S->pre_hits,
           groups ? 100.0 * (double)S->pre_hits / (double)groups : 0.0,
           (double)S->pre_h2d / 1073741824.0,
           (double)pre_store_d2h / 1073741824.0);
    const uint64_t dh = S->hits - hits_pre, dm = S->misses - miss_pre;
    const uint64_t dev = S->evictions - ev0;
    printf("gen: decode store %llu hits, %llu misses, %llu evictions (%.1f%% hit), "
           "H2D %.2f GiB, D2H %.2f GiB (prefill store D2H %.2f GiB); "
           "sync_ssd_expert_reads %llu %s\n",
           (unsigned long long)(S->hits - hits0), (unsigned long long)(S->misses - miss0),
           (unsigned long long)dev,
           (dh + dm) ? 100.0 * (double)dh / (double)(dh + dm) : 0.0,
           (double)(S->bytes_h2d - h2d0) / 1073741824.0,
           (double)(S->bytes_d2h - d2h0) / 1073741824.0,
           (double)pre_store_d2h / 1073741824.0,
           (unsigned long long)ssd_reads, io_ok ? "OK" : "FAIL");
    printf("gen: decode cold runs %llu (%.2f GiB read from host by the GPU), "
           "%.1f%% of routings served without a swap\n",
           (unsigned long long)(S->cold_runs - cold0),
           (double)(S->bytes_cold - coldb0) / 1073741824.0,
           (S->hits - hits0 + S->misses - miss0 + S->cold_runs - cold0)
               ? 100.0 * (double)(S->hits - hits0 + S->cold_runs - cold0) /
                     (double)(S->hits - hits0 + S->misses - miss0 + S->cold_runs - cold0)
               : 0.0);
    if (keepalive) {
        C->ka_run = 0;
        pthread_join(C->ka_thread, NULL);
    }
    free(embd);
    free(res_host);
    sg_ple_cache_free(pc);
    free(LS);
    free(ST);
    return (int)(failures + mism);
}

int sg_metal_slabs(sg_model *m, uint32_t headroom_mb, bool wave_test, uint32_t n_gen,
                   const uint32_t *oracle_in, uint32_t ub, const uint32_t *prompt_in,
                   uint32_t n_prompt_in) {
    // Reject unsupported routing shapes before device/store allocation. The
    // location tables and several decode paths are hard-coded to 256 experts.
    if (m == NULL || !ml_shape_ok(&m->hp)) return 1;
    @autoreleasepool {
        NSError *err = nil;
        id<MTLDevice> dev = pick_device();
        if (dev == nil) {
            printf("no Metal device\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandQueue> q_io = [dev newCommandQueue];   // prefill staging blits
        sg_prof_init(dev, q);   // SG_PROF_DISPATCH=1 only; before any pipeline
        const sg_hparams *h = &m->hp;
        const uint32_t n_exp = h->n_expert;
        const bool gen = n_gen > 0;
        const uint32_t *prompt = prompt_in != NULL ? prompt_in : ML_GEN_PROMPT;
        const uint32_t n_prompt = prompt_in != NULL ? n_prompt_in : ML_GEN_PROMPT_N;

        // The CPU oracle runs first: its state and the expert store are never
        // resident at the same time. A caller can supply it instead (running
        // it here drags the whole model mapping through the page cache right
        // before the store wants that memory).
        static uint32_t oracle[ML_CTX_MAX];
        bool has_oracle = false;
        if (gen) {
            // + 2: speculative pairs and MTP write past the last position
            const uint64_t need = (uint64_t)n_prompt + n_gen + 2;
            if (need > ML_CTX_MAX) {
                printf("gen: %llu positions exceed the maximum context %u\n",
                       (unsigned long long)need, ML_CTX_MAX);
                return 1;
            }
            const char *ctx_env = getenv("SG_CTX");
            const long ctx = ctx_env != NULL ? atol(ctx_env) : (long)((need + 511) / 512 * 512);
            if (ctx < (long)need || ctx > ML_CTX_MAX) {
                printf("gen: SG_CTX=%ld outside [%llu, %u]\n", ctx, (unsigned long long)need, ML_CTX_MAX);
                return 1;
            }
            g_ctx = (uint32_t)ctx;
            if (g_serve != NULL && getenv("SG_SLOTS") != NULL) {
                const long ns = atol(getenv("SG_SLOTS"));
                if (ns < 1 || ns > ML_SLOTS_MAX) { printf("serve: SG_SLOTS=%ld outside [1, %d]\n", ns, ML_SLOTS_MAX); return 1; }
                g_slots = (uint32_t)ns;
            }
            ml_tile_size_for(g_serve != NULL ? g_ctx : n_prompt);
            g_kv_dev = ml_kv_dev_mode(h);
            printf("context: %u positions\n", g_ctx);
            const bool free_run = getenv("SG_FREE_RUN") != NULL && atoi(getenv("SG_FREE_RUN")) != 0;
            if (oracle_in != NULL) {
                memcpy(oracle, oracle_in, n_gen * sizeof(uint32_t));
                has_oracle = true;
            } else if (!free_run) {
                if (!ml_cpu_oracle(m, prompt, n_prompt, n_gen, oracle)) {
                    return 1;
                }
                has_oracle = true;
            }
            if (has_oracle) {
                printf("oracle:");
                for (uint32_t i = 0; i < n_gen; i++) printf(" %u", oracle[i]);
                printf("\n");
            }
        }

        // ---- budgets: the 6.5 GiB wall includes scratch and driver headroom
        // 6.5 GiB is the measured safe ceiling with the display on the dGPU;
        // SG_VRAM_GIB raises it when the 5600M is dedicated to compute.
        double vram_gib = 6.5;
        if (getenv("SG_VRAM_GIB") != NULL) vram_gib = atof(getenv("SG_VRAM_GIB"));
        const uint64_t VRAM_BUDGET =
            (uint64_t)(vram_gib * (double)(1ull << 30)) - (uint64_t)headroom_mb * 1048576ull;
        // 0.40 GiB runs clean with tiles up to 1024 tokens; larger ones add
        // their activations (0.243 GiB per 1024 tokens measured)
        const uint32_t tcap = ml_tile_cap();
        const double extra = tcap > 1024 ? 0.243 * (tcap - 1024) / 1024.0 : 0.0;
        const uint64_t SCRATCH     = (uint64_t)((0.40 + extra) * (double)(1ull << 30));
        // KV/SSM reserve: every attention layer has its K/V rows and pooled
        // indexer keys in Private VRAM; the host-KV mode also stages one
        // layer's K/V per tile. Size the reserve from
        // that footprint at g_ctx positions, plus SSM state; SG_KV_GIB
        // overrides (it can hand the excess to the expert arena).
        const uint32_t kv_dim_b = h->n_head_kv * h->n_embd_head_k;
        uint32_t n_attn_b = 0;
        for (uint32_t il = 0; il < h->n_layer; il++) if (!h->is_recr[il]) n_attn_b++;
        const uint64_t row_kv = ml_kv_row_bytes(ml_kv_type(), kv_dim_b);
        const uint64_t pool_rows = ml_max_pools(h);
        const uint64_t kv_fixed = pool_rows * n_attn_b * h->indexer_head_size * 4   // pooled indexer keys
                                  + pool_rows * ml_tile_cap() * 4;                 // block scores of a full tile
        const uint64_t kv_pos = (uint64_t)n_attn_b * 2 * row_kv
                                + (g_kv_dev ? 0 : (uint64_t)2 * kv_dim_b * 4);     // f32 staging of one layer
        const uint64_t KV_BYTES    = getenv("SG_KV_GIB") != NULL
                                         ? (uint64_t)(atof(getenv("SG_KV_GIB")) * (double)(1ull << 30))
                                         : g_slots * ((uint64_t)g_ctx * kv_pos + kv_fixed) + (64ull << 20);
        const uint64_t HOST_BUDGET = getenv("SG_HOST_GIB") != NULL
                                         ? (uint64_t)(atof(getenv("SG_HOST_GIB")) * (double)(1ull << 30))
                                         : (uint64_t)(7.0 * (double)(1ull << 30));

        uint64_t total = 0, experts = 0, ple = 0;
        for (uint64_t i = 0; i < sg_gguf_n_tensors(m->g); i++) {
            total += sg_gguf_tensor_nbytes(sg_gguf_tensor_at(m->g, i));
        }
        static const char *const EXP[] = {
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        };
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                if (ti != NULL) experts += sg_gguf_tensor_nbytes(ti);
            }
        }
        const sg_gguf_tensor_info *tp = sg_model_find(m, "per_layer_token_embd.weight");
        if (tp != NULL) ple = sg_gguf_tensor_nbytes(tp);

        // The word table is read from the file, never uploaded. It counts as a Q4_K
        // one, whatever its type: the margin SG_VRAM_GIB was tuned with.
        const sg_gguf_tensor_info *te_ = sg_model_find(m, "token_embd.weight");
        const uint64_t emb = te_ != NULL ? sg_gguf_tensor_nbytes(te_) : 0, emb4 = (uint64_t)h->n_vocab * h->n_embd / 256 * 144;
        const uint64_t dense_bytes = sg_align_up(total - experts - ple - (emb > emb4 ? emb - emb4 : 0), SG_SLAB_ALIGN);
        if (dense_bytes + KV_BYTES + SCRATCH >= VRAM_BUDGET) {
            printf("dense %.2f GiB does not fit\n", (double)dense_bytes / 1073741824.0);
            return 1;
        }
        uint64_t arena_bytes = VRAM_BUDGET - dense_bytes - KV_BYTES - SCRATCH;
        // Kernels cannot read past 4 GiB of a buffer through its binding, only
        // through its GPU address. The tile prefill and the one-buffer decode
        // use addresses; every other path binds the arena, so it stays within
        // 4 GiB unless the whole run (up to where the indexer starts selecting
        // keys and decode returns to the host path) avoids them.
        bool by_address = gen && getenv("SG_ONECB") != NULL && atoi(getenv("SG_ONECB")) != 0 &&
                          getenv("SG_PREFILL_TILE") != NULL && atoi(getenv("SG_PREFILL_TILE")) != 0;
        for (uint32_t il = 0; il < h->n_layer && by_address; il++) {
            if (!h->is_recr[il]) by_address = ml_decode_gpu_sel(h) || ml_attn_selects_all(h, il, n_prompt + n_gen);
        }
        // 4.5 GiB is the largest single private buffer the 5600M driver allocates
        const uint64_t arena_max = by_address ? 9ull << 29 : 4ull << 30;
        if (arena_bytes > arena_max) {
            printf("arena capped at %.1f GiB (budget %.2f), %s\n", (double)arena_max / 1073741824.0,
                   (double)arena_bytes / 1073741824.0,
                   by_address ? "the largest buffer" : "bound by offset in this run");
            arena_bytes = arena_max;
        }

        printf("device: %s, maxBufferLength %.2f GiB\n", [[dev name] UTF8String],
               (double)dev.maxBufferLength / 1073741824.0);
        printf("weights: dense %.3f GiB, experts %.3f GiB, ple %.3f GiB\n",
               (double)dense_bytes / 1073741824.0, (double)experts / 1073741824.0,
               (double)ple / 1073741824.0);
        printf("vram %.2f GiB = dense %.2f + kv/ssm %.2f + scratch %.2f + arena %.2f\n",
               (double)VRAM_BUDGET / 1073741824.0, (double)dense_bytes / 1073741824.0,
               (double)KV_BYTES / 1073741824.0, (double)SCRATCH / 1073741824.0,
               (double)arena_bytes / 1073741824.0);

        // Dense weights, per-layer state and scratch live in their own buffers
        // within the same VRAM envelope (the budget above reserved their
        // sizes); the two placeholder slabs the M6 harness carried were never
        // read, so only the expert arena is allocated here.
        id<MTLBuffer> arena_b = [dev newBufferWithLength:arena_bytes
                                                options:MTLResourceStorageModePrivate |
                                                        MTLResourceHazardTrackingModeUntracked];
        if (arena_b == nil) {
            printf("vram slab allocation failed\n");
            return 1;
        }

        // wired no-copy host pool; posix_memalign (never malloc) so the pages
        // are page-aligned and ASan redzones cannot corrupt the no-copy bounds
        ml_store S;
        memset(&S, 0, sizeof(S));
        S.arena = arena_b;
        // Tracked, a token's command buffer (which reads the chunks) is held until
        // the last token's writebacks into them are done, 2-10 ms. The async
        // promotions order those themselves (dma_ev, address overrides); the
        // synchronous path (SG_PROMO_ASYNC=0) and SG_HOST_TRACK=1 keep tracking.
        const bool host_track = (getenv("SG_HOST_TRACK") != NULL && atoi(getenv("SG_HOST_TRACK")) != 0) ||
                                (getenv("SG_PROMO_ASYNC") != NULL && atoi(getenv("SG_PROMO_ASYNC")) == 0);
        // Room for every record outside the arena; the chunks are allocated below,
        // once the placement says how many it fills.
        S.n_host_chunks = (uint32_t)(HOST_BUDGET / ML_HOST_CHUNK);

        // ---- size classes and the equal-slots-per-trunk-layer split ----
        // One size in other formats is another class: with chunks missing, a
        // record can be read as any other of its class (ml_ram_set).
        uint32_t types = 0, fmt[ML_MAX_CLS];
        uint32_t slot_bytes[ML_MAX_CLS], cls_layer[ML_MAX_CLS], n_layer_cls[ML_MAX_CLS] = { 0 };
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            uint64_t b = 0;
            uint32_t f = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                if (ti == NULL) { printf("blk %u: missing expert tensor\n", il); return 1; }
                if (!ml_type_ok(ti->type)) { printf("blk %u: experts in format %s, which the GPU cannot read\n", il, sg_ggml_type_name(ti->type)); return 1; }
                b += sg_gguf_tensor_nbytes(ti);
                f = f << 8 | (ti->type & 255);
                if (il < h->n_layer && ti->type < 32) types |= 1u << ti->type;
            }
            const uint32_t rec = (uint32_t)sg_align_up(b / n_exp, SG_SLAB_ALIGN);
            uint32_t c = 0;
            while (c < S.n_cls && (slot_bytes[c] != rec || fmt[c] != f)) c++;
            if (c == ML_MAX_CLS) { printf("the experts have more than %d sizes and formats\n", ML_MAX_CLS); return 1; }
            if (c == S.n_cls) { slot_bytes[c] = rec; fmt[c] = f; cls_layer[c] = il; S.n_cls++; }
            if (rec > S.max_rec) S.max_rec = rec;
            S.cls_of_layer[il] = c;
            if (il < h->n_layer) n_layer_cls[c]++;   // the MTP block gets no slots
        }
        g_xd_types = types;
        // More than VRAM and RAM hold: ML_MAP_CHUNKS chunks are kept, the rest is
        // read from the file when it is used (g_ram.base). One submission can map
        // ML_SUB_CHUNKS, so a size that most layers have is cut into two classes.
        uint64_t trunk = 0;
        for (uint32_t c = 0; c < S.n_cls; c++) trunk += (uint64_t)n_layer_cls[c] * slot_bytes[c] * n_exp;
        const bool cold = (double)trunk > (double)arena_bytes + 0.985 * (double)HOST_BUDGET;
        for (uint32_t c = 0, n0 = S.n_cls; cold && c < n0; c++) {
            if ((double)n_layer_cls[c] * slot_bytes[c] * n_exp / (double)trunk * ML_MAP_CHUNKS <= ML_SUB_CHUNKS - 2) continue;
            if (S.n_cls == ML_MAX_CLS) { printf("the experts have more than %d sizes and formats\n", ML_MAX_CLS); return 1; }
            const uint32_t half = n_layer_cls[c] / 2, d = S.n_cls++;
            uint32_t seen = 0;
            slot_bytes[d] = slot_bytes[c];
            for (uint32_t il = 0; il < h->n_layer; il++) {
                if (S.cls_of_layer[il] != c || seen++ < half) continue;
                if (n_layer_cls[d]++ == 0) cls_layer[d] = il;
                n_layer_cls[c]--;
                S.cls_of_layer[il] = d;
            }
        }
        // equal slots per trunk layer: p_hit equalizes when slots match, since
        // marginal PCIe saved is p_hit * expert_bytes / expert_bytes
        uint64_t per_round = 0;
        for (uint32_t c = 0; c < S.n_cls; c++) per_round += (uint64_t)n_layer_cls[c] * slot_bytes[c];
        // the bounce slots come off the top (plus one alignment gap per class)
        uint64_t bounce = 0;
        for (uint32_t c = 0; c < S.n_cls; c++) bounce += 2ull * slot_bytes[c] + SG_SLAB_ALIGN;
        uint32_t per_layer = arena_bytes > bounce ? (uint32_t)((arena_bytes - bounce) / per_round) : 0;
        if (per_layer == 0) { printf("budget rejected: arena %.2f GiB holds no experts\n", (double)arena_bytes / 1073741824.0); return 1; }
        sg_slab arena = { NULL, arena_bytes, 0 };
        for (uint32_t c = 0; c < S.n_cls; c++) {
            const uint32_t want = n_layer_cls[c] * per_layer + 2;   // bounce slots so a promote never overwrites a draining victim
            S.cls[c].slot_bytes = slot_bytes[c];
            S.cls[c].n_slots = want;
            if (!sg_slab_take(&arena, (uint64_t)want * slot_bytes[c], SG_SLAB_ALIGN,
                              &S.cls[c].base)) {
                printf("class %u: arena carve failed\n", c);
                return 1;
            }
            S.owner[c] = calloc(want, sizeof(ml_owner));
            S.limit[c] = want;
            printf("class %u (blk %u): slot %u B, %u slots (%u/layer + 2 bounce), base %llu, %.2f GiB\n",
                   c, cls_layer[c], slot_bytes[c], want, per_layer,
                   (unsigned long long)S.cls[c].base,
                   (double)want * slot_bytes[c] / 1073741824.0);
        }
        printf("arena %.2f of %.2f GiB used, %llu B free\n",
               (double)arena.used / 1073741824.0, (double)arena.size / 1073741824.0,
               (unsigned long long)sg_slab_remaining(&arena));

        // ---- placement: loc[41][256], VRAM slots first, the rest to host ----
        const uint32_t n_rec = h->n_layer_all * SG_EXPERT_STRIDE;
        S.loc = calloc(n_rec, sizeof(ml_loc));
        // SG_USAGE=file: expert use counts of earlier runs. The most used
        // experts of each layer start in VRAM; without it, the first ones.
        S.usage = calloc((size_t)h->n_layer_all * 256, sizeof(uint32_t));
        if (S.usage == NULL) return 1;
        const char *usage_path = getenv("SG_USAGE");
        if (usage_path != NULL) {
            FILE *f = fopen(usage_path, "rb");
            const size_t want_n = (size_t)h->n_layer_all * 256;
            const bool ok = f != NULL && fread(S.usage, 4, want_n, f) == want_n && fgetc(f) == EOF;
            if (f != NULL) fclose(f);
            if (!ok) memset(S.usage, 0, want_n * 4);
            printf("usage: %s %s\n", usage_path, ok ? "read" : f != NULL ? "does not fit this model, ignored" : "starts empty");
        }
        // The MTP block's experts (0.42 GiB) are loaded only for a run that uses them.
        const bool selftest = !gen || (getenv("SG_SELFTEST") != NULL && atoi(getenv("SG_SELFTEST")) != 0);
        const uint32_t n_load = selftest || getenv("SG_MTP") != NULL || getenv("SG_SPEC") != NULL ? h->n_layer_all : h->n_layer;
        S.n_load = n_load;
        uint64_t host_bytes = 0;
        // experts of a layer that stay in RAM; the least used ones do not
        uint32_t keep = n_exp, n_warm = 0;
        if (cold) {
            if (n_load != h->n_layer || !gen || !by_address) {
                printf("the experts (%.2f GiB) do not fit in VRAM and RAM. Plain or DFlash decode can read them from the SSD (SG_ONECB=1 SG_PREFILL_TILE=1), not MTP or the self-test\n",
                       (double)trunk / 1073741824.0);
                return 1;
            }
            // a record never crosses a chunk's end: at most one is lost in each
            keep = (uint32_t)((double)ML_MAP_CHUNKS * (ML_HOST_CHUNK - S.max_rec) / (double)per_round);
            S.n_host_chunks = ML_MAX_CHUNKS;
        }
        // Size by size: a size's records then sit in few chunks, and a submission
        // can only use so many (ML_SUB_CHUNKS).
        for (int pass = 0; pass < (cold ? 2 : 1); pass++) {
        if (pass == 1) n_warm = (uint32_t)((S.host_used = sg_align_up(S.host_used, ML_HOST_CHUNK)) / ML_HOST_CHUNK);
        for (uint32_t c = 0; c < S.n_cls; c++) for (uint32_t il = 0; il < n_load; il++) {
            if (S.cls_of_layer[il] != c) continue;
            const uint64_t rec = slot_bytes[c];
            uint32_t layer_slots = 0;
            uint32_t by_use[256];
            const uint32_t *lu = S.usage + (size_t)il * 256;
            for (uint32_t e = 0; e < n_exp; e++) by_use[e] = e;
            qsort_b(by_use, n_exp, sizeof(uint32_t), ^int(const void *a, const void *b) {
                const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
                if (lu[x] != lu[y]) return lu[x] > lu[y] ? -1 : 1;
                return x < y ? -1 : x > y;
            });
            for (uint32_t o = 0; o < n_exp; o++) {
                if (cold && (o >= per_layer + keep) != (pass == 1)) continue;
                const uint32_t e = by_use[o];
                ml_loc *l = &S.loc[sg_expert_index(il, e)];
                if (pass == 0 && il < h->n_layer && layer_slots < per_layer &&
                    S.cls_used[c] < S.cls[c].n_slots - 2) {
                    layer_slots++;
                    l->tier = 1;
                    l->cls = (uint8_t)c;
                    l->slot = S.cls_used[c]++;
                    S.owner[c][l->slot].layer = (uint16_t)il;
                    S.owner[c][l->slot].expert = (uint16_t)e;
                } else {
                    l->tier = 0;
                    if (!ml_host_take(&S, rec, &l->host_off)) {
                        printf("host pool full at blk %u expert %u: the experts do not fit; a smaller context or SG_TILE=1024 leaves them more VRAM\n", il, e);
                        return 1;
                    }
                    host_bytes += rec;
                }
            }
        }
        }
        uint32_t n_vram = 0, n_host = 0;
        for (uint32_t i = 0; i < n_load * SG_EXPERT_STRIDE; i++) {
            if (S.loc[i].tier) n_vram++; else n_host++;
        }
        printf("placement: %u vram, %u host (%.2f GiB host records), host pool %.2f GiB\n",
               n_vram, n_host, (double)host_bytes / 1073741824.0, (double)S.host_used / 1073741824.0);

        // Only what the records take, so that other apps keep the rest.
        const uint64_t host_need = sg_align_up(S.host_used, 16384);
        S.n_host_chunks = 0;
        S.host_track = host_track;
        for (uint32_t c = 0; (uint64_t)c * ML_HOST_CHUNK < host_need; c++) {
            const size_t len = (size_t)(host_need - (uint64_t)c * ML_HOST_CHUNK < ML_HOST_CHUNK ? host_need - (uint64_t)c * ML_HOST_CHUNK : ML_HOST_CHUNK);
            if (cold && c >= n_warm) {
                g_ram.gone[c] = true;
                g_ram.peak = g_ram.base = ++g_ram.n_gone;
                S.n_host_chunks++;
                continue;
            }
            void *p = NULL;
            if (posix_memalign(&p, 4096, len) != 0 || p == NULL) {
                fprintf(stderr, "host chunk %u: posix_memalign failed: %s\n", c, strerror(errno));
                break;
            }
            // first touch on several cores: one core faults in 2.6 GB/s
            uint8_t *const touch = p;
            sg_cpu_apply(SG_CPU_PHASE_LOAD, 16, ^(size_t i) {
                memset(touch + i * (len / 16), 1, len / 16);
            });
            if (mlock(p, len) != 0) {
                fprintf(stderr, "host chunk %u: mlock failed: %s\n", c, strerror(errno));
                free(p);
                break;
            }
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:p length:len
                                                   options:MTLResourceStorageModeShared |
                                                           (host_track ? MTLResourceHazardTrackingModeTracked
                                                                       : MTLResourceHazardTrackingModeUntracked)
                                               deallocator:nil];
            if (b == nil) {
                fprintf(stderr, "host chunk %u: no-copy Metal buffer failed\n", c);
                munlock(p, len);
                free(p);
                break;
            }
            S.host_wired[c] = p;
            S.host_chunks[c] = b;
            S.n_host_chunks++;
        }
        if ((uint64_t)S.n_host_chunks * ML_HOST_CHUNK < host_need) {
            printf("host pool: %.2f GiB of RAM needed, stopped after %u chunks\n", (double)host_need / 1073741824.0, S.n_host_chunks);
            return 1;
        }
        printf("host pool: %.2f GiB wired in %u chunks%s\n", (double)host_need / 1073741824.0, S.n_host_chunks,
               headroom_mb ? " [headroom requested]" : "");
        if (cold) {
            printf("host pool: %u of the chunks stay on the SSD, %.2f GiB: %u of each layer's %u experts\n", g_ram.base,
                   g_ram.base * (double)ML_HOST_CHUNK / 1073741824.0, n_exp - per_layer - keep, n_exp);
            if ((g_ram.files = sg_stream_open(m->g, false)) == NULL) { printf("opening the model for its experts failed\n"); return 1; }
        }
        if (S.n_host_chunks > ML_MAP_CHUNKS && getenv("SG_DFLASH") != NULL)
            printf("note: drafted steps need all %u chunks at once and get slow above %u; without the drafter this file is faster\n",
                   S.n_host_chunks, ML_MAP_CHUNKS);

        // ---- load: one tensor at a time, sequentially, scattering slices ----
        const double t0 = now_s();
        // two: the GPU copies one layer out while the next is read
        id<MTLBuffer> stages[2];
        id<MTLCommandBuffer> blit[2] = { nil, nil };
        for (int i = 0; i < 2; i++) {
            stages[i] = [dev newBufferWithLength:((NSUInteger)per_layer + 2) * S.max_rec
                                         options:MTLResourceStorageModeShared];
        }
        sg_stream *files = sg_stream_open(m->g, false);
        id<MTLBuffer> back = [dev newBufferWithLength:(NSUInteger)S.max_rec
                                              options:MTLResourceStorageModeShared];
        if (stages[0] == nil || stages[1] == nil || back == nil || files == NULL) {
            printf("staging allocation failed\n");
            return 1;
        }
        uint32_t n_bad = 0;
        for (uint32_t il = 0; il < n_load; il++) {
            const uint32_t c = S.cls_of_layer[il];
            const uint64_t rec = slot_bytes[c];
            id<MTLBuffer> stage = stages[il & 1];
            [blit[il & 1] waitUntilCompleted];
            if (blit[il & 1].status == MTLCommandBufferStatusError) {
                printf("blk %u: vram blit failed\n", il - 2);
                n_bad++;
            }
            blit[il & 1] = nil;
            // rank of each vram expert within the layer's staging block, and
            // the global slot each rank belongs to
            uint32_t rank_of[256], slot_of_rank[256];
            uint32_t n_vram_e = 0;
            for (uint32_t e = 0; e < n_exp; e++) {
                const ml_loc *l = &S.loc[sg_expert_index(il, e)];
                if (l->tier == 1) {
                    rank_of[e] = n_vram_e;
                    slot_of_rank[n_vram_e] = l->slot;
                    n_vram_e++;
                }
            }
            uint64_t proj_off = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                if (ti == NULL) continue;
                const uint32_t n_rows = t == 2 ? h->n_embd : h->n_ff_exp;
                const uint64_t row_bytes = sg_gguf_tensor_nbytes(ti) / ((uint64_t)n_rows * n_exp);
                const uint64_t proj_bytes = (uint64_t)n_rows * row_bytes;
                if ((proj_off & 255) != 0) {
                    printf("blk %u: projection offset %llu not 256-aligned\n", il,
                           (unsigned long long)proj_off);
                    n_bad++;
                }
                ml_store *Sp = &S;
                const uint32_t *rank_p = rank_of;
                uint8_t *stage_p = [stage contents];
                const uint64_t stage_len = stage.length, off0 = proj_off;
                const bool read = sg_stream_tensor(files, ti, ^(uint64_t off, const uint8_t *p, size_t n) {
                    while (n > 0) {   // a chunk spans several experts and may start inside one
                        const uint64_t e = off / proj_bytes, in = off % proj_bytes;
                        const size_t k = n < proj_bytes - in ? n : (size_t)(proj_bytes - in);
                        const ml_loc *l = &Sp->loc[sg_expert_index(il, e)];
                        uint8_t *rec_p;
                        if (l->tier == 1) {
                            if ((uint64_t)(rank_p[e] + 1) * rec > stage_len) {
                                fprintf(stderr, "stage overflow: rank %u rec %llu len %llu\n",
                                        rank_p[e], (unsigned long long)rec,
                                        (unsigned long long)stage_len);
                                abort();
                            }
                            rec_p = stage_p + (size_t)rank_p[e] * rec;
                        } else {
                            rec_p = g_ram.gone[l->host_off / ML_HOST_CHUNK] ? NULL : ml_host_ptr(Sp, l->host_off);
                        }
                        if (rec_p != NULL) memcpy(rec_p + off0 + in, p, k);
                        off += k; p += k; n -= k;
                    }
                });
                if (!read) {
                    fprintf(stderr, "blk %u: reading %s failed\n", il, EXP[t]);
                    return 1;
                }
                proj_off += proj_bytes;
            }
            // one batched blit per layer: contiguous records to their slots
            if (n_vram_e > 0) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                for (uint32_t s = 0; s < n_vram_e; s++) {
                    [be copyFromBuffer:stage sourceOffset:(NSUInteger)s * rec
                            toBuffer:arena_b destinationOffset:(NSUInteger)S.cls[c].base +
                                                            (NSUInteger)slot_of_rank[s] * rec
                                  size:rec];
                }
                [be endEncoding];
                [cb commit];
                blit[il & 1] = cb;
            }
        }
        for (int i = 0; i < 2; i++) {
            [blit[i] waitUntilCompleted];
            if (blit[i].status == MTLCommandBufferStatusError) {
                printf("vram blit of the last layers failed\n");
                n_bad++;
            }
            blit[i] = nil;
            stages[i] = nil;
        }
        sg_stream_close(files);
        const double t_load = now_s() - t0;

        // The checks below read the whole model a second and third time (~35 s):
        // a generation run skips them unless SG_SELFTEST=1.
        // ---- verify: every host record against its source, a vram sample ----
        for (uint32_t il = 0; selftest && il < h->n_layer_all; il++) {
            uint64_t proj_off = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                if (ti == NULL) continue;
                const uint8_t *data = sg_gguf_tensor_data(m->g, ti);
                const uint32_t n_rows = t == 2 ? h->n_embd : h->n_ff_exp;
                const uint64_t row_bytes = sg_gguf_tensor_nbytes(ti) / ((uint64_t)n_rows * n_exp);
                const uint64_t proj_bytes = (uint64_t)n_rows * row_bytes;
                ml_store *Sp = &S;
                const uint64_t off0 = proj_off;
                bool differs[256] = { false };
                bool *dp = differs;
                dispatch_apply(n_exp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
                    const ml_loc *l = &Sp->loc[sg_expert_index(il, e)];
                    dp[e] = l->tier == 0 && memcmp(ml_host_ptr(Sp, l->host_off) + off0,
                                                   data + e * proj_bytes, proj_bytes) != 0;
                });
                for (uint32_t e = 0; e < n_exp; e++) {
                    const ml_loc *l = &S.loc[sg_expert_index(il, e)];
                    if (differs[e]) {
                        if (n_bad < 6) {
                            const uint8_t *hh = ml_host_ptr(&S, l->host_off) + proj_off;
                            const uint8_t *ss = data + (size_t)e * proj_bytes;
                            uint32_t first = 0;
                            while (first < proj_bytes && hh[first] == ss[first]) first++;
                            fprintf(stderr, "bad blk %u e %u t %d off %llu chunk %llu first %u/%llu (%02x vs %02x)\n",
                                    il, e, t, (unsigned long long)l->host_off,
                                    (unsigned long long)(l->host_off / ML_HOST_CHUNK), first,
                                    (unsigned long long)proj_bytes, hh[first], ss[first]);
                        }
                        n_bad++;
                    }
                }
                proj_off += proj_bytes;
            }
        }
        uint32_t n_sample = 0, n_sample_bad = 0;
        uint32_t seed = 0x5eed;
        for (uint32_t s = 0; selftest && s < 64; s++) {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t il = seed % h->n_layer_all;
            const uint32_t e = (seed >> 8) % n_exp;
            const ml_loc *l = &S.loc[sg_expert_index(il, e)];
            if (l->tier != 1) continue;
            const uint32_t c = l->cls;
            const uint64_t rec = slot_bytes[c];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:arena_b sourceOffset:(NSUInteger)S.cls[c].base + (NSUInteger)l->slot * rec
                    toBuffer:back destinationOffset:0 size:(NSUInteger)rec];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t proj_off = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                const uint32_t n_rows = t == 2 ? h->n_embd : h->n_ff_exp;
                const uint64_t row_bytes = sg_gguf_tensor_nbytes(ti) / ((uint64_t)n_rows * n_exp);
                const uint64_t proj_bytes = (uint64_t)n_rows * row_bytes;
                if (memcmp((const uint8_t *)[back contents] + proj_off,
                           sg_gguf_tensor_data(m->g, ti) + (size_t)e * proj_bytes, proj_bytes) != 0) {
                    n_sample_bad++;
                }
                proj_off += proj_bytes;
            }
            n_sample++;
        }
        if (selftest) printf("load %.1f s, host verify + %u vram samples: %u bad\n",
                             t_load, n_sample, n_bad + n_sample_bad);
        else printf("load %.1f s (SG_SELFTEST=1 checks every record)\n", t_load);

        // ---- cache exercise: forced evictions across every class ----
        for (uint32_t c = 0; c < S.n_cls; c++) {
            S.slots[c] = calloc(S.cls[c].n_slots, sizeof(ml_slot));
        }
        S.bounce = [dev newBufferWithLength:(NSUInteger)ML_CACHE_BATCH * S.max_rec
                                  options:MTLResourceStorageModeShared];
        S.stage = [dev newBufferWithLength:(NSUInteger)ML_STAGE_BATCH * S.max_rec
                                 options:MTLResourceStorageModeShared];
        S.fence = [dev newFence];
        ml_hold(S.fence);
        S.n_layer = h->n_layer_all;   // the store also holds the MTP block's experts
        S.freq = calloc((size_t)S.n_layer * 256, sizeof(uint16_t));
        S.pfreq = calloc((size_t)S.n_layer * 256, sizeof(float));
        if (S.freq == NULL || S.pfreq == NULL) return 1;
        S.decay_every = (uint64_t)h->n_layer * h->n_expert_used * 32;   // ~32 tokens
        S.cold_on = getenv("SG_COLD") != NULL && atoi(getenv("SG_COLD")) != 0;
        printf("cache: decode misses %s\n", S.cold_on
               ? "promoted only when hotter than the coldest resident, else run from host (SG_COLD=1)"
               : "always promoted (exclusive swap)");
        {
            S.ring_rec = S.max_rec;
            S.ring = ml_alloc_private(dev, (size_t)2 * ML_STAGE_BATCH * S.max_rec);
            if (S.ring == nil) {
                printf("prefill staging ring allocation failed\n");
                return 1;
            }
        }
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            for (uint32_t e = 0; e < n_exp; e++) {
                const ml_loc *l = &S.loc[sg_expert_index(il, e)];
                if (l->tier == 1) {
                    S.slots[l->cls][l->slot] = (ml_slot){ { (uint16_t)il, (uint16_t)e },
                                                         true, false, 0 };
                }
            }
        }
        // pin one expert and prove it survives a storm of evictions
        const double t_ex = now_s();
        if (!ml_cache_fetch(&S, q, 0, 0)) { printf("pin fetch failed\n"); return 1; }
        ml_cache_pin(&S, 0, 0);
        uint32_t cseed = 0xC0FFEE;
        bool seq_ok = true;
        for (uint32_t i = 0; selftest && i < 4096 && seq_ok; i++) {
            cseed = cseed * 1664525u + 1013904223u;
            uint32_t il, e;
            if ((cseed & 3) == 0) {          // exercises the class-2 path
                il = 40;
                e = (cseed >> 8) % n_exp;
            } else {
                il = (cseed >> 8) % 40;
                e = (cseed >> 16) % n_exp;
            }
            seq_ok = ml_cache_fetch(&S, q, il, e);
        }
        const ml_loc *pl = &S.loc[0];
        const bool pin_ok = pl->tier == 1 && S.slots[pl->cls][pl->slot].own.expert == 0;
        ml_cache_unpin(&S, 0, 0);
        printf("cache: %llu hits, %llu misses, %llu evictions, H2D %.2f GiB, D2H %.2f GiB, pin %s\n",
               (unsigned long long)S.hits, (unsigned long long)S.misses,
               (unsigned long long)S.evictions, (double)S.bytes_h2d / 1073741824.0,
               (double)S.bytes_d2h / 1073741824.0, pin_ok ? "held" : "LOST");
        printf("cache exercise %.1f s\n", now_s() - t_ex);
        // the exercise's forced swaps are not routing: start the counts clean
        memset(S.freq, 0, (size_t)S.n_layer * 256 * sizeof(uint16_t));
        S.visits = 0;
        for (uint32_t c = 0; c < S.n_cls; c++) {
            printf("  class %u: %u misses, avg H2D %.3f MiB (slot %.3f), D2H %.2f GiB\n", c,
                   S.miss_cls[c],
                   S.miss_cls[c] ? (double)S.h2d_cls[c] / S.miss_cls[c] / 1048576.0 : 0.0,
                   (double)slot_bytes[c] / 1048576.0, (double)S.d2h_cls[c] / 1073741824.0);
        }
        const uint32_t bad_cache = selftest ? ml_store_check(&S, q, m, back, arena_b) : 0;
        if (!seq_ok || !pin_ok || bad_cache != 0) n_bad++;
        vm_stat_lines("vm_stat after load");
        printf("currentAllocatedSize: %.2f GiB\n",
               (double)dev.currentAllocatedSize / 1073741824.0);

        if (wave_test) {
            ml_ctx C;
            memset(&C, 0, sizeof(C));
            C.dev = dev;
            C.queue = q;
            C.m = m;
            C.h = h;
            NSError *werr = nil;
            id<MTLLibrary> wlib = load_library(dev, &werr);
            if (wlib == nil || !ml_pipes_init(&C, dev, wlib)) {
                printf("wave test: pipeline init failed\n");
                return 1;
            }
            n_bad += (uint32_t)ml_wave_test(&C, &S, back);
        }
        if (gen) {
            ml_ctx C;
            memset(&C, 0, sizeof(C));
            C.dev = dev;
            C.queue = q;
            C.q_io = q_io;
            C.m = m;
            C.h = h;
            NSError *gerr = nil;
            id<MTLLibrary> glib = load_library(dev, &gerr);
            if (glib == nil || !ml_pipes_init(&C, dev, glib)) {
                if (glib == nil) printf("metallib: %s\n", [[gerr description] UTF8String]);
                printf("gen: pipeline init failed\n");
                return 1;
            }
            n_bad += (uint32_t)ml_gen(&C, &S, prompt, n_prompt, n_gen, has_oracle ? oracle : NULL, ub);
        }
        return n_bad + n_sample_bad == 0 ? 0 : 1;
    }
}


int sg_metal_serve(sg_model *m) {
    // the settings of a normal run; the caller's own win
    setenv("SG_CTX", "131072", 0);
    setenv("SG_VRAM_GIB", "7.0", 0);
    setenv("SG_ONECB", "1", 0);
    setenv("SG_PREFILL_TILE", "1", 0);
    if (getenv("SG_DFLASH") != NULL) setenv("SG_RAM_KEEP", "1", 1);   // drafted steps read experts from every host chunk
    setenv("SG_RAM_KEEP", "1", 0);   // giving host chunks back passed one short chat only (ml_sv_even); SG_RAM_KEEP=0 turns it on
    fflush(stdout);
    const int fd = dup(1);
    if (fd < 0 || dup2(2, 1) < 0 || (g_serve = fdopen(fd, "w")) == NULL) return 1;
    const uint32_t one = 1;
    return sg_metal_slabs(m, 0, false, 1, &one, 0, &one, 1);
}

// SG_MV_BENCH=1: GPU time of matvec on whole real tensors held in Private
// VRAM, the way decode sees them (expert stacks: one 8-expert wave). 20
// dispatches per command buffer, best of 3 after a warm-up buffer. For
// kernel work: on 2026-12-18 decode matvec ran at 40-97 GB/s of ~380, with
// every format near 120-140 G elements/s - decode-ALU bound, not bound by
// threadgroup count or by x traffic (row packing with and without x staged
// in threadgroup memory measured 0-90 % slower; see DESIGN.md).
static int ml_mv_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, sg_model *m) {
    NSError *err = nil;
    id<MTLComputePipelineState> mv = pipeline(dev, lib, @"matvec", &err);
    if (mv == nil) { printf("mvbench: pipeline failed\n"); return 1; }
    static const char *const NAMES[] = {
        "output.weight", "blk.0.attn_qkv_gate.weight", "blk.3.attn_q.weight",
        "blk.0.hc_attn_up.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight",
        "blk.24.ffn_down_exps.weight", "blk.24.ffn_gate_exps.weight", "blk.0.ssm_out.weight",
    };
    for (size_t ti = 0; ti < sizeof(NAMES) / sizeof(NAMES[0]); ti++) {
        const sg_gguf_tensor_info *t = sg_model_find(m, NAMES[ti]);
        if (t == NULL) continue;
        uint64_t total_rows = 1;
        for (uint32_t d = 1; d < t->n_dims; d++) total_rows *= t->dims[d];
        const uint64_t row_bytes = sg_gguf_tensor_nbytes(t) / total_rows;
        const uint32_t n_out = t->n_dims == 3 ? (uint32_t)(t->dims[1] * 8) : (uint32_t)total_rows;
        const uint32_t n_in = (uint32_t)t->dims[0];
        const uint32_t ty = t->type;
        id<MTLBuffer> wb = nil;
        if (!ml_upload_private(dev, q, sg_gguf_tensor_data(m->g, t),
                               (NSUInteger)(n_out * row_bytes), &wb)) {
            printf("mvbench: upload of %s failed\n", NAMES[ti]);
            return 1;
        }
        float *x = malloc((size_t)n_in * sizeof(float));
        uint32_t seed = 0xBEEF;
        for (uint32_t i = 0; i < n_in; i++) x[i] = frand(&seed);
        id<MTLBuffer> xb = nil;
        const bool up = ml_upload_private(dev, q, x, (NSUInteger)n_in * sizeof(float), &xb);
        free(x);
        id<MTLBuffer> yb = [dev newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                           options:MTLResourceStorageModePrivate];
        if (!up || yb == nil) { printf("mvbench: buffers failed\n"); return 1; }
        // arm 1 repeats with x and y in Shared (host) memory, as decode's
        // activation buffers are today
        id<MTLBuffer> xs = [dev newBufferWithLength:(NSUInteger)n_in * sizeof(float)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> ys = [dev newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                           options:MTLResourceStorageModeShared];
        double best_arm[2] = { 1e9, 1e9 };
        for (int arm = 0; arm < 2; arm++) {
        double best = 1e9;
        for (int rep = 0; rep < 4; rep++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mv];
            [enc setBuffer:wb offset:0 atIndex:0];
            [enc setBuffer:arm ? xs : xb offset:0 atIndex:1];
            [enc setBuffer:arm ? ys : yb offset:0 atIndex:2];
            [enc setBytes:&ty length:sizeof(ty) atIndex:3];
            [enc setBytes:&n_in length:sizeof(n_in) atIndex:4];
            [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
            [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
            for (int k = 0; k < 20; k++) {
                [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double g = (cb.GPUEndTime - cb.GPUStartTime) / 20.0;
            if (rep > 0 && g < best) best = g;   // rep 0 warms clocks
        }
        best_arm[arm] = best;
        }
        const double best = best_arm[0];
        const double bytes = (double)n_out * (double)row_bytes;
        {
            // multi-row variants against the 1-row kernel: time and max |dy|
            float *ref = malloc((size_t)n_out * sizeof(float));
            id<MTLBuffer> yr = [dev newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            for (int pass = 0; pass < 4; pass++) {
                const uint32_t R = pass == 0 ? 1 : pass == 1 ? 2 : pass == 2 ? 4 : 8;
                if (n_out % R) continue;
                id<MTLComputePipelineState> ps = R == 1 ? mv : pipeline_r(dev, lib, @"matvec_r", R, &err);
                if (ps == nil) { printf("mvbench: matvec_r%u failed: %s\n", R, err.description.UTF8String); continue; }
                double bt = 1e9;
                for (int rep = 0; rep < 4; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps];
                    [enc setBuffer:wb offset:0 atIndex:0];
                    [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:yr offset:0 atIndex:2];
                    [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                    [enc setBytes:&n_in length:sizeof(n_in) atIndex:4];
                    [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
                    [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
                    for (int k = 0; k < 20; k++) {
                        [enc dispatchThreadgroups:MTLSizeMake(n_out / R, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const double g = (cb.GPUEndTime - cb.GPUStartTime) / 20.0;
                    if (rep > 0 && g < bt) bt = g;
                }
                const float *yv = (const float *)[yr contents];
                double md = 0.0;
                if (R == 1) memcpy(ref, yv, (size_t)n_out * sizeof(float));
                else for (uint32_t i = 0; i < n_out; i++) { const double d = fabs((double)yv[i] - ref[i]); if (d > md) md = d; }
                printf("mvbench %-28s rows/simdgroup %u: %8.1f us  %5.0f GB/s  max|dy| %.3g\n",
                       NAMES[ti], R, bt * 1e6, bytes / bt / 1e9, md);
            }
            free(ref);
        }
        printf("mvbench %-28s x,y in Shared host memory: %8.1f us (%.2fx)\n", NAMES[ti],
               best_arm[1] * 1e6, best_arm[1] / best_arm[0]);
        printf("mvbench %-28s %-7s [%u x %u] %7.1f MiB  %8.1f us  %5.0f GB/s  %5.0f Gelem/s\n",
               NAMES[ti], sg_ggml_type_name(ty), n_in, n_out, bytes / 1048576.0, best * 1e6,
               bytes / best / 1e9, (double)n_in * n_out / best / 1e9);
    }
    // Cost of one small dependent dispatch: N in-place scale_silu passes over
    // the same 2048 floats in one serial encoder (each reads the previous
    // one's output, as decode's elementwise chain does), per dispatch.
    {
        id<MTLComputePipelineState> ps = pipeline(dev, lib, @"scale_silu", &err);
        id<MTLBuffer> b = [dev newBufferWithLength:2048 * sizeof(float)
                                          options:MTLResourceStorageModePrivate];
        static const uint32_t NS[] = { 1, 10, 100, 400 };
        for (int ni = 0; ni < 4; ni++) {
            double best = 1e9;
            for (int rep = 0; rep < 4; rep++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                const float sc = 1.0f;
                const uint32_t n = 2048;
                [enc setComputePipelineState:ps];
                [enc setBuffer:b offset:0 atIndex:0];
                [enc setBytes:&sc length:sizeof(sc) atIndex:1];
                [enc setBytes:&n length:sizeof(n) atIndex:2];
                for (uint32_t k = 0; k < NS[ni]; k++) {
                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double g = cb.GPUEndTime - cb.GPUStartTime;
                if (rep > 0 && g < best) best = g;
            }
            printf("dispatch bench: %3u dependent tiny dispatches  %8.1f us total  %6.2f us each\n",
                   NS[ni], best * 1e6, best * 1e6 / NS[ni]);
        }
    }
    return 0;
}

int sg_metal_test(sg_model *m) {
    if (m == NULL || !ml_shape_ok(&m->hp)) return 1;
    @autoreleasepool {
        NSError *err = nil;
        id<MTLDevice> dev = pick_device();
        if (dev == nil) {
            printf("no Metal device\n");
            return 1;
        }
        printf("device: %s (low-power=%s)\n", [[dev name] UTF8String], dev.isLowPower ? "yes" : "no");
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLLibrary> lib = load_library(dev, &err);
        if (lib == nil) {
            printf("metallib: %s\n", [[err description] UTF8String]);
            return 1;
        }
        // SG_MV_BENCH_ONLY=1: only the matvec bench (no kernel/layer tests)
        if (getenv("SG_MV_BENCH_ONLY") != NULL) {
            id<MTLCommandQueue> bq = [dev newCommandQueue];
            return ml_mv_bench(dev, bq, lib, m);
        }
        id<MTLComputePipelineState> dq = pipeline(dev, lib, @"dequant_to_f32", &err);
        id<MTLComputePipelineState> mv = pipeline(dev, lib, @"matvec", &err);
        id<MTLComputePipelineState> mvm = pipeline(dev, lib, @"matvec_multi", &err);
        if (dq == nil || mv == nil || mvm == nil) {
            printf("pipeline failed: %s\n", [[err description] UTF8String]);
            return 1;
        }
        printf("threadExecutionWidth: %lu (Wave%lu)\n",
               (unsigned long)dq.threadExecutionWidth, (unsigned long)dq.threadExecutionWidth);

        static const struct { const char *name; uint32_t type; } CASES[] = {
            { "F32",     0  }, { "F16",     1  }, { "Q8_0",    8  },
            { "Q4_K",    12 }, { "Q5_K",    13 }, { "Q6_K",    14 },
            { "IQ2_XS",  17 }, { "IQ3_XXS", 18 }, { "IQ4_NL",  20 },
            { "IQ2_S",   22 }, { "BF16",    30 },
        };
        int failures = 0;

        for (size_t ci = 0; ci < sizeof(CASES) / sizeof(CASES[0]); ci++) {
            const char *name = CASES[ci].name;
            const uint32_t type = CASES[ci].type;
            const sg_gguf_tensor_info *t = find_type(m->g, type, 1);
            uint32_t block = 0, bbytes = 0;
            if (t == NULL || !sg_ggml_type_traits(type, &block, &bbytes)) {
                printf("%-7s: no tensor or no traits\n", name);
                failures++;
                continue;
            }

            // ---- dequant on a real tensor slice ----
            const void *data = sg_gguf_tensor_data(m->g, t);
            const uint64_t nblocks_all = sg_gguf_tensor_nbytes(t) / bbytes;
            uint32_t nb = (uint32_t)((8 * 256) / block);
            if (nb < 8) nb = 8;
            if (nb > nblocks_all) nb = (uint32_t)nblocks_all;
            const uint32_t n = nb * block;

            id<MTLBuffer> sbuf = [dev newBufferWithBytes:data length:(NSUInteger)nb * bbytes
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> dbuf = [dev newBufferWithLength:(NSUInteger)n * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:dq];
            [enc setBuffer:sbuf offset:0 atIndex:0];
            [enc setBuffer:dbuf offset:0 atIndex:1];
            const uint32_t nblk = nb, elems = block, bytes = bbytes, ty = type;
            [enc setBytes:&ty    length:sizeof(ty)    atIndex:2];
            [enc setBytes:&nblk  length:sizeof(nblk)  atIndex:3];
            [enc setBytes:&elems length:sizeof(elems) atIndex:4];
            [enc setBytes:&bytes length:sizeof(bytes) atIndex:5];
            const NSUInteger tg = 64;
            [enc dispatchThreadgroups:MTLSizeMake((nb + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                printf("%-7s: dequant command buffer error: %s\n", name, [[cb error] description].UTF8String);
                failures++;
                continue;
            }

            float *ref = malloc((size_t)n * sizeof(float));
            const float *got = (const float *)[dbuf contents];
            uint32_t mism = 0;
            float maxd = 0.0f;
            if (sg_dequant_row(type, data, ref, n)) {
                for (uint32_t i = 0; i < n; i++) {
                    if (memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                        if (mism < 3) {
                            printf("  %s mismatch[%u]: ref=%.9g got=%.9g\n", name, i,
                                   (double)ref[i], (double)got[i]);
                        }
                        mism++;
                        const float d = fabsf(ref[i] - got[i]);
                        if (d > maxd) maxd = d;
                    }
                }
            } else {
                mism = n;
            }
            printf("%-7s dequant: %u blocks from %.*s: %u mismatches, max|d|=%g\n",
                   name, nb, (int)t->name.len, t->name.data, mism, (double)maxd);
            if (mism != 0) failures++;
            free(ref);

            // ---- matvec on a real tensor ----
            const sg_gguf_tensor_info *tm = find_type(m->g, type, 2);
            if (tm == NULL) {
                printf("%-7s matvec:  no 2-D tensor, skipped\n", name);
                continue;
            }
            const uint32_t n_in = (uint32_t)tm->dims[0];
            if (n_in % 32 != 0) {
                printf("%-7s matvec:  n_in=%u not a multiple of 32, skipped\n", name, n_in);
                continue;
            }
            uint64_t total_rows = 1;
            for (uint32_t d = 1; d < tm->n_dims; d++) total_rows *= tm->dims[d];
            const uint32_t n_out = (uint32_t)(total_rows > 64 ? 64 : total_rows);
            const uint64_t row_bytes = sg_gguf_tensor_nbytes(tm) / total_rows;

            float *x = malloc((size_t)n_in * sizeof(float));
            uint32_t seed = 0x12345678u;
            for (uint32_t i = 0; i < n_in; i++) x[i] = frand(&seed);

            id<MTLBuffer> wb = [dev newBufferWithBytes:sg_gguf_tensor_data(m->g, tm)
                                               length:(NSUInteger)n_out * row_bytes
                                              options:MTLResourceStorageModeShared];
            id<MTLBuffer> xb = [dev newBufferWithBytes:x length:(NSUInteger)n_in * sizeof(float)
                                              options:MTLResourceStorageModeShared];
            id<MTLBuffer> yb = [dev newBufferWithLength:(NSUInteger)n_out * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mv];
            [enc setBuffer:wb offset:0 atIndex:0];
            [enc setBuffer:xb offset:0 atIndex:1];
            [enc setBuffer:yb offset:0 atIndex:2];
            [enc setBytes:&ty       length:sizeof(ty)       atIndex:3];
            [enc setBytes:&n_in     length:sizeof(n_in)     atIndex:4];
            [enc setBytes:&n_out    length:sizeof(n_out)    atIndex:5];
            [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                printf("%-7s: matvec command buffer error: %s\n", name, [[cb error] description].UTF8String);
                failures++;
                free(x);
                continue;
            }

            sg_matrix mat = { sg_gguf_tensor_data(m->g, tm), type, n_in, n_out, row_bytes };
            float *yc = malloc((size_t)n_out * sizeof(float));
            if (!sg_mv(&mat, x, yc)) {
                printf("%-7s: cpu matvec failed\n", name);
                failures++;
                free(x);
                free(yc);
                continue;
            }
            const float *yg = (const float *)[yb contents];
            double dot = 0.0, na = 0.0, nbv = 0.0;
            float maxdiff = 0.0f, ymax = 0.0f;
            for (uint32_t i = 0; i < n_out; i++) {
                dot += (double)yc[i] * yg[i];
                na  += (double)yc[i] * yc[i];
                nbv += (double)yg[i] * yg[i];
                if (fabsf(yc[i]) > ymax) ymax = fabsf(yc[i]);
                const float d = fabsf(yc[i] - yg[i]);
                if (d > maxdiff) maxdiff = d;
            }
            const double cos = dot / (sqrt(na) * sqrt(nbv));
            const float rel = maxdiff / (ymax > 1e-30f ? ymax : 1.0f);
            const bool ok = cos >= 0.999999 && maxdiff <= 1e-4f * (ymax > 1.0f ? ymax : 1.0f);
            printf("%-7s matvec:  [%u x %u] cos=%.8f max|d|=%.3g max|rel|=%.3g %s\n",
                   name, n_in, n_out, cos, (double)maxdiff, (double)rel, ok ? "OK" : "FAIL");
            if (!ok) failures++;
            free(yc);
            free(x);
            // ---- matvec_multi: T token rows, one weight dequant per row ----
            {
                const uint32_t T = 3;
                float *x3 = malloc((size_t)T * n_in * sizeof(float));
                for (uint32_t i = 0; i < T * n_in; i++) x3[i] = frand(&seed);
                id<MTLBuffer> xb3 = [dev newBufferWithBytes:x3
                                                    length:(NSUInteger)T * n_in * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> yb3 = [dev newBufferWithLength:(NSUInteger)T * n_out * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:mvm];
                [enc setBuffer:wb offset:0 atIndex:0];
                [enc setBuffer:xb3 offset:0 atIndex:1];
                [enc setBuffer:yb3 offset:0 atIndex:2];
                [enc setBytes:&ty        length:sizeof(ty)        atIndex:3];
                [enc setBytes:&n_in      length:sizeof(n_in)      atIndex:4];
                [enc setBytes:&n_out     length:sizeof(n_out)     atIndex:5];
                [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
                [enc setBytes:&T         length:sizeof(T)         atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                float mmax = 0.0f, mymax = 0.0f;
                const float *yg3 = (const float *)[yb3 contents];
                if (cb.status == MTLCommandBufferStatusError) {
                    mmax = 1.0f;
                } else {
                    float *yc3 = malloc((size_t)n_out * sizeof(float));
                    for (uint32_t t = 0; t < T; t++) {
                        if (!sg_mv(&mat, x3 + (size_t)t * n_in, yc3)) { mmax = 1.0f; break; }
                        for (uint32_t i = 0; i < n_out; i++) {
                            const float r = fabsf(yc3[i]);
                            if (r > mymax) mymax = r;
                            const float d = fabsf(yc3[i] - yg3[(size_t)t * n_out + i]);
                            if (d > mmax) mmax = d;
                        }
                    }
                    free(yc3);
                }
                const bool mok = mmax <= 1e-4f * (mymax > 1.0f ? mymax : 1.0f);
                printf("%-7s mvM:     [%u x %u] T=%u max|d|=%.3g max|rel|=%.3g %s\n",
                       name, n_in, n_out, T, (double)mmax,
                       (double)(mmax / (mymax > 1e-30f ? mymax : 1.0f)), mok ? "OK" : "FAIL");
                if (!mok) failures++;
                free(x3);
            }
            // ---- grouped chain: gather + chunked matvec_multi + weighted accum ----
            {
                const uint32_t pool = 12, cnt = 11;
                uint32_t seed2 = 0x9e3779b9u;
                float *xpool = malloc((size_t)pool * n_in * sizeof(float));
                for (uint32_t i = 0; i < pool * n_in; i++) xpool[i] = frand(&seed2);
                static const uint32_t tok_list[11] = { 7, 0, 10, 3, 1, 9, 2, 8, 5, 4, 6 };
                float wts[11], *refm = calloc((size_t)pool * n_out, sizeof(float));
                for (uint32_t j = 0; j < cnt; j++) wts[j] = frand(&seed2);
                float *yrow = malloc((size_t)n_out * sizeof(float));
                bool gok = true;
                for (uint32_t j = 0; j < cnt && gok; j++) {
                    if (!sg_mv(&mat, xpool + (size_t)tok_list[j] * n_in, yrow)) { gok = false; break; }
                    for (uint32_t i = 0; i < n_out; i++) {
                        refm[(size_t)tok_list[j] * n_out + i] += wts[j] * yrow[i];
                    }
                }
                free(yrow);
                id<MTLComputePipelineState> psg = pipeline(dev, lib, @"moe_gather", &err);
                id<MTLComputePipelineState> psa = pipeline(dev, lib, @"moe_accum", &err);
                if (!gok || psg == nil || psa == nil) {
                    printf("%-7s grp:     pipeline/prep failed\n", name);
                    failures++;
                } else {
                    id<MTLBuffer> xpb = [dev newBufferWithBytes:xpool
                                                          length:(NSUInteger)pool * n_in * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> gxs = [dev newBufferWithLength:(NSUInteger)8 * n_in * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> ys = [dev newBufferWithLength:(NSUInteger)cnt * n_out * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> tks = [dev newBufferWithBytes:tok_list
                                                         length:sizeof(tok_list)
                                                        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> wss = [dev newBufferWithBytes:wts length:sizeof(wts)
                                                        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> mos = [dev newBufferWithLength:(NSUInteger)pool * n_out * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
                    memset([mos contents], 0, (size_t)pool * n_out * sizeof(float));
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    for (uint32_t c0 = 0; c0 < cnt; c0 += 8) {
                        const uint32_t ct = cnt - c0 < 8 ? cnt - c0 : 8;
                        const uint32_t jb = c0, gm = ct * n_in, am = ct * n_out;
                        [enc setComputePipelineState:psg];
                        [enc setBuffer:xpb offset:0 atIndex:0];
                        [enc setBuffer:tks offset:0 atIndex:1];
                        [enc setBuffer:gxs offset:0 atIndex:2];
                        [enc setBytes:&n_in length:sizeof(n_in) atIndex:3];
                        [enc setBytes:&jb   length:sizeof(jb)   atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((gm + 255) / 256, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:mvm];
                        [enc setBuffer:wb offset:0 atIndex:0];
                        [enc setBuffer:gxs offset:0 atIndex:1];
                        [enc setBuffer:ys offset:(NSUInteger)jb * n_out * sizeof(float) atIndex:2];
                        [enc setBytes:&ty        length:sizeof(ty)        atIndex:3];
                        [enc setBytes:&n_in      length:sizeof(n_in)      atIndex:4];
                        [enc setBytes:&n_out     length:sizeof(n_out)     atIndex:5];
                        [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
                        [enc setBytes:&ct        length:sizeof(ct)        atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:psa];
                        [enc setBuffer:mos offset:0 atIndex:0];
                        [enc setBuffer:ys offset:0 atIndex:1];
                        [enc setBuffer:tks offset:0 atIndex:2];
                        [enc setBuffer:wss offset:0 atIndex:3];
                        [enc setBytes:&n_out length:sizeof(n_out) atIndex:4];
                        [enc setBytes:&jb    length:sizeof(jb)    atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((am + 255) / 256, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    float gmax = 0.0f, gref = 0.0f;
                    const float *gotm = (const float *)[mos contents];
                    if (cb.status == MTLCommandBufferStatusError) {
                        gmax = 1.0f;
                    } else {
                        for (uint32_t i = 0; i < pool * n_out; i++) {
                            const float r = fabsf(refm[i]);
                            if (r > gref) gref = r;
                            const float d = fabsf(refm[i] - gotm[i]);
                            if (d > gmax) gmax = d;
                        }
                    }
                    const bool ggok = gmax <= 1e-4f * (gref > 1.0f ? gref : 1.0f);
                    printf("%-7s grp:     pool=%u list=%u chunk=8 max|d|=%.3g max|rel|=%.3g %s\n",
                           name, pool, cnt, (double)gmax,
                           (double)(gmax / (gref > 1e-30f ? gref : 1.0f)), ggok ? "OK" : "FAIL");
                    if (!ggok) failures++;
                }
                free(xpool);
                free(refm);
            }
        }

        // ---- M5 elementwise ops vs the C oracle ----
        {
            const uint32_t n = 2048;
            float *x = malloc(n * sizeof(float));
            float *ref = malloc(n * sizeof(float)), *got = malloc(n * sizeof(float));
            uint32_t seed = 0x42;
            for (uint32_t i = 0; i < n; i++) x[i] = frand(&seed);

            id<MTLComputePipelineState> ps = pipeline(dev, lib, @"silu", &err);
            if (ps == nil || !metal_unary(dev, queue, ps, x, n, got)) { failures++; }
            else { memcpy(ref, x, n * sizeof(float)); sg_silu(ref, n); if (!op_ok("silu", ref, got, n)) failures++; }

            ps = pipeline(dev, lib, @"sigmoid", &err);
            if (ps == nil || !metal_unary(dev, queue, ps, x, n, got)) { failures++; }
            else { memcpy(ref, x, n * sizeof(float)); sg_sigmoid(ref, n); if (!op_ok("sigmoid", ref, got, n)) failures++; }

            ps = pipeline(dev, lib, @"softmax_f32", &err);
            if (ps == nil || !metal_unary(dev, queue, ps, x, 256, got)) { failures++; }
            else { memcpy(ref, x, 256 * sizeof(float)); sg_softmax(ref, 256); if (!op_ok("softmax", ref, got, 256)) failures++; }

            free(x); free(ref); free(got);
        }

        // ---- router: top-k + softmax, including a forced tie ----
        {
            const uint32_t ne = m->hp.n_expert, k = m->hp.n_expert_used;
            float *logits = malloc(ne * sizeof(float));
            uint32_t seed = 7;
            for (uint32_t i = 0; i < ne; i++) logits[i] = frand(&seed) * 5.0f;
            logits[3] = logits[200] = 9.0f;   // tie: the lower index must win
            uint32_t ridx[8], gidx[8] = {0};
            float rprob[8], gprob[8] = {0};
            ref_router(logits, ne, k, ridx, rprob);

            id<MTLComputePipelineState> ps = pipeline(dev, lib, @"router_topk", &err);
            id<MTLBuffer> lb = [dev newBufferWithBytes:logits length:ne * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ib = [dev newBufferWithLength:k * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> pb = [dev newBufferWithLength:k * sizeof(float) options:MTLResourceStorageModeShared];
            if (ps == nil || lb == nil || ib == nil || pb == nil) {
                failures++;
            } else {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:lb offset:0 atIndex:0];
                [enc setBuffer:ib offset:0 atIndex:1];
                [enc setBuffer:pb offset:0 atIndex:2];
                [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                [enc setBytes:&k length:sizeof(k) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                memcpy(gidx, [ib contents], k * sizeof(uint32_t));
                memcpy(gprob, [pb contents], k * sizeof(float));
                const bool same = memcmp(ridx, gidx, k * sizeof(uint32_t)) == 0;
                float maxd = 0.0f;
                for (uint32_t i = 0; i < k; i++) maxd = fmaxf(maxd, fabsf(rprob[i] - gprob[i]));
                printf("router  op:      top-%u idx %s, max|dprob|=%.3g %s\n", k,
                       same ? "exact" : "MISMATCH", (double)maxd, (same && maxd <= 1e-6f) ? "OK" : "FAIL");
                if (!same || maxd > 1e-6f) failures++;
            }
            free(logits);
        }

        // ---- conv1d_step: GDN (k=4, d=1) and PLE (k=4, d=ngram) ----
        // Multi-step rollout, not a single teacher-forced step: the ring and
        // the history register are fed back from the kernel's own output, so a
        // tap or shift error compounds exactly as it would in a real decode.
        {
            const uint32_t cfg[2][3] = {
                { m->hp.ssm_conv_dim, 4, 1 },
                { m->hp.n_embd_out, m->hp.ple_conv_kernel, m->hp.ple_ngram },
            };
            const char *names[2] = { "convG", "convP" };
            const uint32_t steps = 13;
            id<MTLComputePipelineState> ps = pipeline(dev, lib, @"conv1d_step", &err);
            for (int ci = 0; ci < 2; ci++) {
                const uint32_t n_ch = cfg[ci][0], k = cfg[ci][1], dil = cfg[ci][2];
                const uint32_t hlen = (k - 1) * dil;
                if (ps == nil || hlen == 0) { failures++; continue; }
                float *w = malloc((size_t)n_ch * k * sizeof(float));
                float *hist_ref = calloc((size_t)n_ch * hlen, sizeof(float));
                float *x = malloc(n_ch * sizeof(float));
                float *y_ref = malloc(n_ch * sizeof(float));
                uint32_t seed = 0x51 + ci;
                for (uint32_t i = 0; i < n_ch * k; i++) w[i] = frand(&seed);

                id<MTLBuffer> wb = [dev newBufferWithBytes:w length:(NSUInteger)n_ch * k * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> hb = [dev newBufferWithLength:(NSUInteger)n_ch * hlen * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> xb = [dev newBufferWithLength:(NSUInteger)n_ch * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> yb = [dev newBufferWithLength:(NSUInteger)n_ch * sizeof(float) options:MTLResourceStorageModeShared];
                memset([hb contents], 0, (size_t)n_ch * hlen * sizeof(float));

                float maxd = 0.0f;
                bool ok = true;
                for (uint32_t t = 0; t < steps && ok; t++) {
                    for (uint32_t i = 0; i < n_ch; i++) x[i] = frand(&seed);
                    memcpy([xb contents], x, n_ch * sizeof(float));
                    // C reference, same loop as forward.c
                    for (uint32_t c = 0; c < n_ch; c++) {
                        const float *wc = w + (size_t)c * k;
                        float *hst = hist_ref + (size_t)c * hlen;
                        float acc = 0.0f;
                        for (uint32_t kk = 0; kk < k; kk++) {
                            const uint32_t back = (k - 1 - kk) * dil;
                            acc += wc[kk] * (back == 0 ? x[c] : hst[hlen - back]);
                        }
                        memmove(hst, hst + 1, (hlen - 1) * sizeof(float));
                        hst[hlen - 1] = x[c];
                        y_ref[c] = acc;
                    }
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps];
                    [enc setBuffer:xb offset:0 atIndex:0];
                    [enc setBuffer:wb offset:0 atIndex:1];
                    [enc setBuffer:hb offset:0 atIndex:2];
                    [enc setBuffer:yb offset:0 atIndex:3];
                    [enc setBytes:&n_ch length:sizeof(n_ch) atIndex:4];
                    [enc setBytes:&k length:sizeof(k) atIndex:5];
                    [enc setBytes:&dil length:sizeof(dil) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((n_ch + 255) / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const float *y_got = (const float *)[yb contents];
                    const float *hist_got = (const float *)[hb contents];
                    for (uint32_t i = 0; i < n_ch; i++) {
                        maxd = fmaxf(maxd, fabsf(y_ref[i] - y_got[i]));
                    }
                    if (memcmp(hist_ref, hist_got, (size_t)n_ch * hlen * sizeof(float)) != 0) {
                        printf("%s: history mismatch at step %u\n", names[ci], t);
                        ok = false;
                    }
                }
                printf("%-7s op:      k=%u d=%u steps=%u max|d|=%.3g %s\n", names[ci], k, dil, steps,
                       (double)maxd, (ok && maxd <= 1e-5f) ? "OK" : "FAIL");
                if (!ok || maxd > 1e-5f) failures++;
                free(w); free(hist_ref); free(x); free(y_ref);
            }
        }

        // ---- gdn_delta_step (per-thread rows) and gdn_delta_step_sg
        //      (simdgroup rows): 5-step rollout feeding S back ----
        for (int gk = 0; gk < 2; gk++) {
            const char *glabel = gk == 0 ? "gdn" : "gdn_sg";
            const uint32_t head = m->hp.ssm_d_state, n_v = m->hp.ssm_dt_rank, n_k = m->hp.ssm_n_group;
            const size_t S_n = (size_t)n_v * head * head;
            float *S_ref = malloc(S_n * sizeof(float));
            float *k = malloc((size_t)n_k * head * sizeof(float));
            float *q = malloc((size_t)n_k * head * sizeof(float));
            float *v = malloc((size_t)n_v * head * sizeof(float));
            float *decay = malloc(n_v * sizeof(float));
            float *beta = malloc(n_v * sizeof(float));
            float *out_ref = malloc((size_t)n_v * head * sizeof(float));
            float *out_got = malloc((size_t)n_v * head * sizeof(float));
            uint32_t seed = 0x99;
            for (size_t i = 0; i < S_n; i++) S_ref[i] = frand(&seed) * 0.5f;

            id<MTLComputePipelineState> ps =
                pipeline(dev, lib, gk == 0 ? @"gdn_delta_step" : @"gdn_delta_step_sg", &err);
            if (ps == nil) { printf("%s: pipeline failed\n", glabel); failures++; continue; }
            id<MTLBuffer> Sb = [dev newBufferWithBytes:S_ref length:S_n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> kb = [dev newBufferWithLength:(NSUInteger)n_k * head * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> qb = [dev newBufferWithLength:(NSUInteger)n_k * head * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> vb = [dev newBufferWithLength:(NSUInteger)n_v * head * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> db = [dev newBufferWithLength:(NSUInteger)n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithLength:(NSUInteger)n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ob = [dev newBufferWithLength:(NSUInteger)n_v * head * sizeof(float) options:MTLResourceStorageModeShared];

            float maxd = 0.0f;
            const float scale = 1.0f / sqrtf((float)head);
            for (uint32_t t = 0; t < 5; t++) {
                for (uint32_t i = 0; i < n_k * head; i++) { k[i] = frand(&seed); q[i] = frand(&seed); }
                for (uint32_t i = 0; i < n_v * head; i++) v[i] = frand(&seed);
                for (uint32_t hh = 0; hh < n_v; hh++) {
                    decay[hh] = 0.5f + 0.5f * (frand(&seed) * 0.5f + 0.5f);
                    beta[hh] = 0.25f + 0.75f * (frand(&seed) * 0.5f + 0.5f);
                }
                memcpy([kb contents], k, (size_t)n_k * head * sizeof(float));
                memcpy([qb contents], q, (size_t)n_k * head * sizeof(float));
                memcpy([vb contents], v, (size_t)n_v * head * sizeof(float));
                memcpy([db contents], decay, n_v * sizeof(float));
                memcpy([bb contents], beta, n_v * sizeof(float));

                // C reference, same loop as forward.c (state rows contiguous over k)
                for (uint32_t hh = 0; hh < n_v; hh++) {
                    float *M = S_ref + (size_t)hh * head * head;
                    const float *kd = k + (size_t)(hh % n_k) * head;
                    const float *qd = q + (size_t)(hh % n_k) * head;
                    const float *vd = v + (size_t)hh * head;
                    const float dcy = decay[hh], bt = beta[hh];
                    for (size_t i = 0; i < (size_t)head * head; i++) M[i] *= dcy;
                    float delta[512];
                    for (uint32_t j = 0; j < head; j++) {
                        delta[j] = (vd[j] - sg_dot(M + (size_t)j * head, kd, head)) * bt;
                    }
                    for (uint32_t j = 0; j < head; j++) {
                        sg_axpy(M + (size_t)j * head, kd, delta[j], head);
                    }
                    for (uint32_t j = 0; j < head; j++) {
                        out_ref[(size_t)hh * head + j] = sg_dot(M + (size_t)j * head, qd, head) * scale;
                    }
                }

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:Sb offset:0 atIndex:0];
                [enc setBuffer:kb offset:0 atIndex:1];
                [enc setBuffer:qb offset:0 atIndex:2];
                [enc setBuffer:vb offset:0 atIndex:3];
                [enc setBuffer:db offset:0 atIndex:4];
                [enc setBuffer:bb offset:0 atIndex:5];
                [enc setBuffer:ob offset:0 atIndex:6];
                [enc setBytes:&head length:sizeof(head) atIndex:7];
                [enc setBytes:&n_k length:sizeof(n_k) atIndex:8];
                [enc setBytes:&scale length:sizeof(scale) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(head, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                memcpy(out_got, [ob contents], (size_t)n_v * head * sizeof(float));
                for (uint32_t i = 0; i < n_v * head; i++) maxd = fmaxf(maxd, fabsf(out_ref[i] - out_got[i]));
            }
            const bool ok = op_ok_tol(glabel, out_ref, out_got, n_v * head, 1e-5f, 1e-4f) && maxd <= 1e-4f;
            if (!ok) failures++;
            // the persistent state must match too, not just the outputs
            const float *S_got = (const float *)[Sb contents];
            float sd = 0.0f;
            for (size_t i = 0; i < S_n; i++) sd = fmaxf(sd, fabsf(S_ref[i] - S_got[i]));
            printf("%-7s state:  n=%zu max|d|=%.3g %s\n", glabel, S_n, (double)sd, sd <= 1e-4f ? "OK" : "FAIL");
            if (sd > 1e-4f) failures++;
            free(S_ref); free(k); free(q); free(v); free(decay); free(beta); free(out_ref); free(out_got);
        }

        // ---- ple_row_gather: real table rows, bit-exact vs sg_dequant_row ----
        {
            const sg_gguf_tensor_info *t = sg_model_find(m, "per_layer_token_embd.weight");
            uint32_t block = 0, bbytes = 0;
            if (t == NULL || !sg_ggml_type_traits(t->type, &block, &bbytes)) {
                printf("pleG    op:      no PLE tensor\n");
                failures++;
            } else {
                const uint32_t hd = m->hp.ple_head_dim, nh = m->hp.ple_n_heads;
                const uint32_t bpr = hd / block;
                const uint64_t row_bytes = sg_gguf_tensor_nbytes(t) / t->dims[1];
                const uint8_t *tab = sg_gguf_tensor_data(m->g, t);
                uint32_t rows[64];
                uint32_t seed = 0x2718;
                for (uint32_t i = 0; i < nh; i++) rows[i] = (uint32_t)(((uint64_t)(uint32_t)(seed = seed * 1664525u + 1013904223u)) % t->dims[1]);

                // stage the selected rows compactly: the kernel indexes from the
                // table base, and the real table does not fit in one buffer
                uint8_t *stage = malloc((size_t)nh * row_bytes);
                for (uint32_t i = 0; i < nh; i++) memcpy(stage + (size_t)i * row_bytes, tab + (size_t)rows[i] * row_bytes, row_bytes);
                for (uint32_t i = 0; i < nh; i++) rows[i] = i;

                float *ref = malloc((size_t)nh * hd * sizeof(float));
                bool ref_ok = true;
                for (uint32_t i = 0; i < nh; i++) {
                    if (!sg_dequant_row(t->type, stage + (size_t)i * row_bytes, ref + (size_t)i * hd, hd)) ref_ok = false;
                }
                id<MTLComputePipelineState> ps = pipeline(dev, lib, @"ple_row_gather", &err);
                id<MTLBuffer> tb = [dev newBufferWithBytes:stage length:(NSUInteger)nh * row_bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> rb = [dev newBufferWithBytes:rows length:nh * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> ob = [dev newBufferWithLength:(NSUInteger)nh * hd * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:tb offset:0 atIndex:0];
                [enc setBuffer:rb offset:0 atIndex:1];
                [enc setBuffer:ob offset:0 atIndex:2];
                const uint32_t ty = t->type, elems = block, bytes = bbytes;
                const uint64_t rb64 = row_bytes;
                [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                [enc setBytes:&rb64 length:sizeof(rb64) atIndex:4];
                [enc setBytes:&elems length:sizeof(elems) atIndex:5];
                [enc setBytes:&bytes length:sizeof(bytes) atIndex:6];
                [enc setBytes:&bpr length:sizeof(bpr) atIndex:7];
                const uint32_t total = nh * bpr;
                [enc dispatchThreadgroups:MTLSizeMake((total + 63) / 64, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const float *got = (const float *)[ob contents];
                uint32_t mism = 0;
                for (uint32_t i = 0; i < nh * hd; i++) if (memcmp(&ref[i], &got[i], sizeof(float)) != 0) mism++;
                printf("pleG    op:      %u rows x %u, %u mismatches %s\n", nh, hd, mism,
                       (ref_ok && mism == 0) ? "OK" : "FAIL");
                if (!ref_ok || mism != 0) failures++;
                free(ref);
            }
        }

        // ---- pleC: async PLE row cache over the big table ----
        {
            const sg_gguf_tensor_info *t = sg_model_find(m, "per_layer_token_embd.weight");
            const sg_hparams *hp = &m->hp;
            const uint32_t hd = hp->ple_head_dim, nh = hp->ple_n_heads;
            const uint64_t row_bytes = sg_gguf_tensor_nbytes(t) / t->dims[1];
            const uint64_t base_off = sg_gguf_tensor_file_offset(m->g, t);
            const uint8_t *tab = sg_gguf_tensor_data(m->g, t);
            const uint8_t *rows[SG_MAX_PLE_HEADS];
            char cerr[256];
            sg_ple_cache *pc = sg_ple_cache_for_model(m, 1024, cerr, sizeof(cerr));
            if (pc == NULL) {
                printf("pleC    init:    %s\n", cerr);
                failures++;
            } else {
                // 248046 is the tokenizer EOS (must NOT cut the n-gram
                // history); 248044 is the PLE EOS (must cut it).
                const uint32_t toks[] = { 1000, 2000, 248046, 3000, 248044, 4000, 4000, 5000 };
                const uint32_t n_toks = (uint32_t)(sizeof(toks) / sizeof(toks[0]));
                uint32_t mism[2] = { 0, 0 }, ctx_bad = 0;
                sg_ple_stats st[2];
                for (int pass = 0; pass < 2; pass++) {
                    int64_t prev[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
                    bool broke = false;
                    for (uint32_t p = 0; p < n_toks && !broke; p++) {
                        if (!sg_ple_prefetch(pc, hp, toks[p], prev)) { broke = true; break; }
                        if (!sg_ple_wait(pc, rows)) { broke = true; break; }
                        uint32_t got_ctx[8];
                        memcpy(got_ctx, sg_ple_cache_ctx(pc), sizeof(got_ctx));
                        uint32_t exp_ctx[8] = { 0 };
                        exp_ctx[0] = toks[p];
                        bool cut = false;
                        for (uint32_t s = 1; s < hp->ple_ngram; s++) {
                            const int64_t pv = cut ? -1 : prev[s - 1];
                            cut = cut || pv < 0 || pv == (int64_t)hp->ple_eos_token;
                            exp_ctx[s] = cut ? hp->ple_eos_token : (uint32_t)pv;
                        }
                        for (uint32_t s = 0; s < 8; s++) {
                            if (exp_ctx[s] != got_ctx[s]) ctx_bad++;
                        }
                        uint32_t hi = 0;
                        for (uint32_t ng = 2; ng <= hp->ple_ngram; ng++) {
                            uint64_t mix = (uint64_t)exp_ctx[0] * hp->ple_layer_multipliers[0];
                            for (uint32_t j = 1; j < ng; j++) {
                                mix ^= (uint64_t)exp_ctx[j] * hp->ple_layer_multipliers[j];
                            }
                            for (uint32_t g = 0; g < hp->ple_heads_per_ngram; g++, hi++) {
                                const uint64_t er = mix % hp->ple_head_vocab[hi] + hp->ple_head_offsets[hi];
                                float ref[256], got[256];
                                if (!sg_dequant_row(t->type, tab + er * row_bytes, ref, hd) ||
                                    !sg_dequant_row(t->type, rows[hi], got, hd) ||
                                    memcmp(ref, got, hd * sizeof(float)) != 0) {
                                    mism[pass]++;
                                }
                            }
                        }
                        for (uint32_t s = 7; s > 0; s--) prev[s] = prev[s - 1];
                        prev[0] = toks[p];
                    }
                    if (broke) mism[pass]++;
                    sg_ple_cache_stats(pc, &st[pass]);
                }
                // the second pass must be served entirely from the ring
                const bool hit_ok = st[1].read == st[0].read && st[1].hit > st[0].hit;
                printf("pleC    seq:     %u positions x2, %u/%u row mismatches, %u ctx mismatches %s\n",
                       n_toks, mism[0], mism[1], ctx_bad,
                       (mism[0] == 0 && mism[1] == 0 && ctx_bad == 0) ? "OK" : "FAIL");
                if (mism[0] || mism[1] || ctx_bad) failures++;
                printf("pleC    hit:     replay read %llu pages (first pass %llu), %llu hits %s\n",
                       (unsigned long long)(st[1].read - st[0].read),
                       (unsigned long long)st[0].read,
                       (unsigned long long)(st[1].hit - st[0].hit), hit_ok ? "OK" : "FAIL");
                if (!hit_ok) failures++;

                int64_t e1[8] = { 248046, 777, -1, -1, -1, -1, -1, -1 };
                int64_t e2[8] = { 248044, 777, -1, -1, -1, -1, -1, -1 };
                uint32_t c1[8], c2[8];
                sg_ple_prefetch(pc, hp, 9, e1);
                memcpy(c1, sg_ple_cache_ctx(pc), sizeof(c1));
                sg_ple_wait(pc, rows);
                sg_ple_prefetch(pc, hp, 9, e2);
                memcpy(c2, sg_ple_cache_ctx(pc), sizeof(c2));
                sg_ple_wait(pc, rows);
                // 248046 passes through as history; 248044 becomes EOS for all
                // older n-gram slots
                const bool eos_ok = c1[1] == 248046 && c1[2] == 777 &&
                                    c2[1] == 248044 && c2[2] == 248044;
                printf("pleC    eos:     248046 keeps %u/%u, 248044 cuts %u/%u %s\n",
                       c1[1], c1[2], c2[1], c2[2], eos_ok ? "OK" : "FAIL");
                if (!eos_ok) failures++;

                sg_ple_cache *pc2 = sg_ple_cache_for_model(m, 256, cerr, sizeof(cerr));
                if (pc2 == NULL) {
                    printf("pleC    init2:   %s\n", cerr);
                    failures++;
                } else {
                    // a row that crosses a 4 KiB page boundary
                    uint64_t srow = 0;
                    while (((base_off + srow * row_bytes) % 4096) + row_bytes <= 4096) {
                        srow++;
                    }
                    sg_ple_cache_fetch_rows(pc2, &srow, 1);
                    sg_ple_wait(pc2, rows);
                    float ref[256], got[256];
                    sg_dequant_row(t->type, tab + srow * row_bytes, ref, hd);
                    sg_dequant_row(t->type, rows[0], got, hd);
                    const bool split_ok = memcmp(ref, got, hd * sizeof(float)) == 0;
                    printf("pleC    split:   row %llu crosses a page, %s\n",
                           (unsigned long long)srow, split_ok ? "OK" : "FAIL");
                    if (!split_ok) failures++;

                    // rows just over a page apart: consecutive pages, one preadv
                    const uint64_t step = 4096 / row_bytes + 1;
                    uint64_t r0 = srow + 10000;
                    while (((base_off + (r0 + 2 * step) * row_bytes) / 4096) -
                           ((base_off + r0 * row_bytes) / 4096) != 2) {
                        r0++;
                    }
                    const uint64_t crows[3] = { r0, r0 + step, r0 + 2 * step };
                    sg_ple_stats q0, q1;
                    sg_ple_cache_stats(pc2, &q0);
                    sg_ple_cache_fetch_rows(pc2, crows, 3);
                    sg_ple_wait(pc2, rows);
                    sg_ple_cache_stats(pc2, &q1);
                    const bool coal_ok = q1.read - q0.read == 3 && q1.calls - q0.calls == 1;
                    printf("pleC    coalesce: %llu pages in %llu preadv %s\n",
                           (unsigned long long)(q1.read - q0.read),
                           (unsigned long long)(q1.calls - q0.calls), coal_ok ? "OK" : "FAIL");
                    if (!coal_ok) failures++;

                    sg_ple_cache_stats(pc2, &q0);
                    sg_ple_cache_fetch_rows(pc2, crows, 1);
                    sg_ple_wait(pc2, rows);
                    sg_ple_cache_stats(pc2, &q1);
                    const bool hot_ok = q1.hit - q0.hit == 1 && q1.read == q0.read;
                    printf("pleC    hot:     repeat row hit without a read %s\n", hot_ok ? "OK" : "FAIL");
                    if (!hot_ok) failures++;
                    sg_ple_cache_free(pc2);
                }
                sg_ple_cache_free(pc);
            }
        }

        // ---- hc_mix_combine / hc_combine / ple_gate ----
        {
            const uint32_t n = m->hp.n_embd, hc = m->hp.n_hc;
            uint32_t seed = 0xBEEF;
            float *xn = malloc((size_t)hc * n * sizeof(float));
            float *gate = malloc((size_t)hc * n * sizeof(float));
            float *got = malloc((size_t)hc * n * sizeof(float));
            float *ref = malloc((size_t)hc * n * sizeof(float));
            for (uint32_t i = 0; i < hc * n; i++) { xn[i] = frand(&seed); gate[i] = frand(&seed); }

            id<MTLComputePipelineState> ps = pipeline(dev, lib, @"hc_mix_combine", &err);
            id<MTLBuffer> xnb = [dev newBufferWithBytes:xn length:(NSUInteger)hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> gb = [dev newBufferWithBytes:gate length:(NSUInteger)hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> mb = [dev newBufferWithLength:(NSUInteger)n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:xnb offset:0 atIndex:0];
            [enc setBuffer:gb offset:0 atIndex:1];
            [enc setBuffer:mb offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            for (uint32_t j = 0; j < n; j++) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; s++) acc += xn[j + (size_t)s * n] / (1.0f + expf(-gate[j + (size_t)s * n]));
                ref[j] = acc / (float)hc;
            }
            if (!op_ok_tol("hcMix", ref, (const float *)[mb contents], n, 1e-5f, 1e-4f)) failures++;

            // hc_combine
            float *res_ref = malloc((size_t)hc * n * sizeof(float));
            float *res_got = malloc((size_t)hc * n * sizeof(float));
            float *blk = malloc(n * sizeof(float));
            float *inj = malloc(hc * sizeof(float));
            for (uint32_t i = 0; i < hc * n; i++) res_ref[i] = res_got[i] = frand(&seed);
            for (uint32_t i = 0; i < n; i++) blk[i] = frand(&seed);
            for (uint32_t s = 0; s < hc; s++) inj[s] = frand(&seed);
            for (uint32_t s = 0; s < hc; s++) {
                const float w = 2.0f / (1.0f + expf(-inj[s] / (float)hc));
                for (uint32_t j = 0; j < n; j++) res_ref[j + (size_t)s * n] += blk[j] * w;
            }
            ps = pipeline(dev, lib, @"hc_combine", &err);
            id<MTLBuffer> rb = [dev newBufferWithBytes:res_got length:(NSUInteger)hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb2 = [dev newBufferWithBytes:blk length:(NSUInteger)n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ib = [dev newBufferWithBytes:inj length:(NSUInteger)hc * sizeof(float) options:MTLResourceStorageModeShared];
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:rb offset:0 atIndex:0];
            [enc setBuffer:bb2 offset:0 atIndex:1];
            [enc setBuffer:ib offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((n >> 2) + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!op_ok_tol("hcComb", res_ref, (const float *)[rb contents], hc * n, 1e-5f, 1e-4f)) failures++;

            // ple_gate: per-stream signed-sqrt gate
            float *qry = malloc((size_t)hc * n * sizeof(float));
            float *val = malloc(n * sizeof(float));
            float *gated_ref = malloc((size_t)hc * n * sizeof(float));
            for (uint32_t i = 0; i < hc * n; i++) qry[i] = frand(&seed);
            for (uint32_t i = 0; i < n; i++) val[i] = frand(&seed);
            const float inv = 1.0f / sqrtf((float)n);
            for (uint32_t s = 0; s < hc; s++) {
                float d = 0.0f;
                for (uint32_t j = 0; j < n; j++) d += xn[j + (size_t)s * n] * qry[j + (size_t)s * n];
                d *= inv;
                const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
                const float sgn = d > 0.0f ? 1.0f : d < 0.0f ? -1.0f : 0.0f;
                const float g = 1.0f / (1.0f + expf(-sgn * mag));
                for (uint32_t j = 0; j < n; j++) gated_ref[j + (size_t)s * n] = val[j] * g;
            }
            ps = pipeline(dev, lib, @"ple_gate", &err);
            id<MTLBuffer> kb = [dev newBufferWithBytes:xn length:(NSUInteger)hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> qb = [dev newBufferWithBytes:qry length:(NSUInteger)hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> vb = [dev newBufferWithBytes:val length:(NSUInteger)n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> gb2 = [dev newBufferWithLength:(NSUInteger)hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:kb offset:0 atIndex:0];
            [enc setBuffer:qb offset:0 atIndex:1];
            [enc setBuffer:vb offset:0 atIndex:2];
            [enc setBuffer:gb2 offset:0 atIndex:3];
            [enc setBytes:&n length:sizeof(n) atIndex:4];
            [enc setBytes:&inv length:sizeof(inv) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!op_ok_tol("pleGate", gated_ref, (const float *)[gb2 contents], hc * n, 1e-5f, 1e-4f)) failures++;

            free(xn); free(gate); free(got); free(ref);
            free(res_ref); free(res_got); free(blk); free(inj);
            free(qry); free(val); free(gated_ref);
        }

        failures += ml_layer_test(dev, queue, lib, m);
        if (getenv("SG_MV_BENCH") != NULL) failures += ml_mv_bench(dev, queue, lib, m);

        printf(failures == 0 ? "all metal kernels OK\n" : "%d metal kernel failures\n", failures);
        return failures == 0 ? 0 : 1;
    }
}
