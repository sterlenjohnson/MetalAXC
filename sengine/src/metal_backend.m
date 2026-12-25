// Metal host shim: device selection, metallib loading, and the M4 kernel test.
//
// The kernels are validated on real GGUF tensor slices (odd block indices
// included) against the CPU oracle, not on synthetic data:
//   dequant_to_f32: bit-exact vs sg_dequant_row
//   matvec:         cosine >= 0.999999, max|d| <= 1e-4 * max(1, max|y|)
// Cosine alone is not enough: a missed 0.5f/0.25f scale still gives cos 1.0,
// so the absolute and relative errors are asserted too.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "metal_backend.h"
#include "cpu.h"
#include "dequant.h"
#include "forward.h"
#include "gguf.h"
#include "governor.h"
#include "slab.h"
#include "ple_cache.h"
#include "metal_prof.h"

#include <libgen.h>
#include <pthread.h>
#include <sched.h>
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
        if (!d.isLowPower) {
            return d;   // the discrete 5600M, never the UHD 630
        }
    }
    return devs.count > 0 ? devs[0] : MTLCreateSystemDefaultDevice();
}

static id<MTLLibrary> load_library(id<MTLDevice> dev, NSError **err) {
    char exe[PATH_MAX];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) == 0) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s", exe);
        char lib[PATH_MAX];
        snprintf(lib, sizeof(lib), "%s/sengine.metallib", dirname(dir));   // next to the binary, not cwd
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

static bool ml_kv_dim(const sg_hparams *h, uint32_t *out) {
    const uint64_t n = (uint64_t)h->n_head_kv * h->n_embd_head_k;
    if (n == 0 || n > UINT32_MAX) return false;
    *out = (uint32_t)n;
    return true;
}

static bool ml_q8_layout(const sg_hparams *h, uint32_t kv_dim) {
    return h->n_embd_head_k != 0 && h->n_embd_head_k % 32 == 0 && kv_dim % 32 == 0;
}

static bool ml_u64_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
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

static bool ml_mv_h16_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("SG_MV_H16");
        on = (e != NULL && atoi(e) != 0) ? 1 : 0;
    }
    return on != 0;
}

static bool ml_mv_s32_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("SG_MV_S32");
        on = (e != NULL && atoi(e) != 0) ? 1 : 0;
    }
    return on != 0;
}

static bool ml_concurrent_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("SG_CONCURRENT");
        on = (e != NULL && atoi(e) != 0) ? 1 : 0;
    }
    return on != 0 && !sg_prof_on();
}

static bool ml_early_topk_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("SG_EARLY_TOPK");
        on = (e == NULL || atoi(e) != 0) ? 1 : 0;
    }
    return on != 0 && !sg_prof_on();
}

static inline id<MTLComputeCommandEncoder> ml_encoder(id<MTLCommandBuffer> cb, bool conc) {
    return conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
}

static inline void ml_barrier(id<MTLComputeCommandEncoder> enc, bool conc) {
    if (conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static id<MTLComputePipelineState> pipeline_spec_s32(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                     NSString *fn, uint32_t type_fc,
                                                     bool h16, bool s32, NSError **err) {
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    bool scalar = getenv("SG_MV_SCALAR") != NULL;
    [cv setConstantValue:&scalar type:MTLDataTypeBool atIndex:0];
    [cv setConstantValue:&type_fc type:MTLDataTypeUInt atIndex:1];
    [cv setConstantValue:&h16 type:MTLDataTypeBool atIndex:2];
    [cv setConstantValue:&s32 type:MTLDataTypeBool atIndex:3];
    id<MTLFunction> f = [lib newFunctionWithName:fn constantValues:cv error:err];
    id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:err] : nil;
    if (type_fc == 0xFFu) sg_prof_name(ps, fn.UTF8String);
    else {
        char nm[96];
        snprintf(nm, sizeof(nm), "%s_t%u%s%s", fn.UTF8String, type_fc,
                 h16 ? "_h16" : "", s32 ? "_s32" : "");
        sg_prof_name(ps, nm);
    }
    return ps;
}

static id<MTLComputePipelineState> pipeline_spec(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                 NSString *fn, uint32_t type_fc, bool h16,
                                                 NSError **err) {
    return pipeline_spec_s32(dev, lib, fn, type_fc, h16, ml_mv_s32_enabled(), err);
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                            NSString *fn, NSError **err) {
    // Generic fallback binds mv_type_fc = 0xFF (runtime branch) and respects SG_MV_H16.
    return pipeline_spec(dev, lib, fn, 0xFFu, ml_mv_h16_enabled(), err);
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

#define BW_STRIDE 65536u
#define BW_WARMUP 2
#define BW_REPS   7
#define BW_BATCH  8

static double time_sum(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                       id<MTLBuffer> src, id<MTLBuffer> out, uint32_t n, uint64_t offset,
                       double *gpu_out) {
    double times[BW_REPS];
    double gtimes[BW_REPS];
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
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:src offset:(NSUInteger)offset atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            const uint32_t stride = BW_STRIDE;
            [enc setBytes:&stride length:sizeof(stride) atIndex:3];
            for (int b = 0; b < BW_BATCH; b++) {
                [enc dispatchThreadgroups:MTLSizeMake(BW_STRIDE / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (r >= 0) {
                gtimes[r] = cb.GPUEndTime > cb.GPUStartTime
                    ? (cb.GPUEndTime - cb.GPUStartTime) / (double)BW_BATCH
                    : times[r];
            }
        }
    }
    if (gpu_out) *gpu_out = median_of(gtimes, BW_REPS);
    return median_of(times, BW_REPS);
}

static double time_copy(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                        id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t n, uint64_t offset,
                        double *gpu_out) {
    double times[BW_REPS];
    double gtimes[BW_REPS];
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
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:src offset:(NSUInteger)offset atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            for (int b = 0; b < BW_BATCH; b++) {
                [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (r >= 0) {
                gtimes[r] = cb.GPUEndTime > cb.GPUStartTime
                    ? (cb.GPUEndTime - cb.GPUStartTime) / (double)BW_BATCH
                    : times[r];
            }
        }
    }
    if (gpu_out) *gpu_out = median_of(gtimes, BW_REPS);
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
                                             options:MTLResourceStorageModePrivate |
                                                     MTLResourceHazardTrackingModeUntracked];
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
                [enc setBuffer:slabs[sb] offset:(NSUInteger)done atIndex:0];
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
            double g_read = 0.0, g_copy = 0.0;
            const double t_read = time_sum(q, sum_ps, CASES[i].buf, out, n_f4, CASES[i].off, &g_read);
            const double t_copy = time_copy(q, copy_ps, CASES[i].buf, dst, n_f4, CASES[i].off, &g_copy);
            const double read_gbs = (double)REGION / t_read / 1e9;
            const double copy_gbs = 2.0 * (double)REGION / t_copy / 1e9;
            const double gread_gbs = (double)REGION / g_read / 1e9;
            const double gcopy_gbs = 2.0 * (double)REGION / g_copy / 1e9;
            if (strcmp(CASES[i].name, "tail") == 0) tail_read = gread_gbs;
            printf("%-6s @ %6.3f GiB: read gpu %.1f / wall %.1f GB/s, copy gpu %.1f / wall %.1f GB/s (r+w)\n",
                   CASES[i].name, (double)CASES[i].off / (1024.0 * 1024.0 * 1024.0),
                   gread_gbs, read_gbs, gcopy_gbs, copy_gbs);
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
    (void)reps;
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

        host = nil;
        host2 = nil;
        munlock(hp2, N);
        free(hp2);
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
static bool op_ok_tol(const char *name, const float *ref, const float *got, size_t n,
                      float atol, float rtol) {
    float maxd = 0.0f, maxv = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float d = fabsf(ref[i] - got[i]);
        if (d > maxd) maxd = d;
        if (fabsf(ref[i]) > maxv) maxv = fabsf(ref[i]);
    }
    const float rel = maxd / (maxv > 1e-30f ? maxv : 1.0f);
    const bool ok = maxd <= atol || rel <= rtol;
    printf("%-7s op:      n=%-5zu max|d|=%.3g max|rel|=%.3g %s\n",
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

#define ML_CTX 80   // positions per layer test run (M7 generates 64)

// The expert store lives further down (M6); the layer harness only needs the
// forward map entry points.
typedef struct ml_store ml_store;
#define ML_CACHE_BATCH 8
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

#define ML_MAX_TYPE 32

typedef struct {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    sg_model *m;
    const sg_hparams *h;
    id<MTLComputePipelineState> mv, silu, sigmoid, softmax, router, grms, rms, conv, gdn, gdnp,
        pgate, hcmix, hccomb, l2n, ssmg, mulsig, silumul, rope, attn, pGather, sscal, axpy, axpyg, dot,
        qgnorm, mvm, gather, accum, accum_c, gemm, gemm32, gemm64, gemm32x64, gemm_h16, gemm32_h16,
        vcopy, sw, mvg, mvr, mvr4, mvg_glu, mvg_down, gdn_f4, axpys, acc8, dotsig, axpgc, ka,
        grms_tg, dotsig_tg, ssmgd, convs, rmsms, add2, dotsig_b, axpgc_b, kv_w8, attn_q8,
        qsa_wr, qsa_sc, attn_gqa_q8, attn_gqa_f32, attn_red, qsa_push, qsa_topk,
        kv_wq, attn_gqa_kv, attn_sel_kv,
        grms_b, hcmix_prep_b, hcmix_b, hccomb_b, router_b,
        ssmgd_b, convs_b, l2n_qk_b, gdn_pf, rmsms_b, ple_gate_b, conv_dil_b,
        rope_b, kv_wq_b, qsa_push_b, attn_causal_b;
    // Per-quant-type function-constant specialized decode pipelines.
    id<MTLComputePipelineState> mv_t[ML_MAX_TYPE], sw_t[ML_MAX_TYPE],
        mvr_t[ML_MAX_TYPE], mvr4_t[ML_MAX_TYPE],
        mvg_glu_t[ML_MAX_TYPE], mvg_down_t[ML_MAX_TYPE],
        mv_glu_pair, mv_glu_pair_t[ML_MAX_TYPE];
    // Early-TopK signal event for overlapping shared expert with host cache plan.
    id<MTLSharedEvent> ev_topk;
    uint64_t ev_topk_seq;
    id<MTLCommandBuffer> cur_mix_cb;
    bool cur_mix_recr;
    bool cur_shared_done;
    id<MTLCommandQueue> q_io;   // second queue so staging blits overlap compute
    id<MTLEvent> ev_blit[2], ev_comp[2];
    uint64_t ev_seq[2];
    uint32_t ctx_len;           // allocated KV/indexer capacity (0 = ML_CTX)
    uint32_t fill_kv;           // synthetic prefix already present in KV/QSA state
    bool per_layer_state;       // ml_gen owns KV/QSA state in ml_layer_state
    sg_kv_type kv_type;         // SG_KV_F32 / F16 / Q8_0 / Q5_0 / Q4_0 (0 -> F32)
    // Deferred FFN of the previous layer, drained inside the next mixer once
    // its command buffer is committed: the FFN buffer finishes before the
    // mixer starts (one serial queue), so the victim writeback memcpy in
    // ml_ffn_end runs while the GPU executes the mixer instead of after it.
    struct ml_ffn_pend *pend;
    bool pend_live, pend_ok;
    // M7/M8 profiling: seconds spent in the token mixer and in the FFN/MoE
    double prof_mix, prof_ffn, prof_prefill;
    double prof_wall_ple, prof_wall_ssm, prof_wall_attn;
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
    sg_gov *gov;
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
} ml_layer;

static bool ml_store_expert_mats(ml_store *S, ml_layer *L, uint32_t e, ml_mat out[3]);

#define ML_UB 2048
#define ML_EXP_CHUNK 128
#define ML_MIX_CHUNK 128
#define ML_SH_CHUNK 512
#define ML_STAGE_BATCH 16

typedef struct ml_batch {
    id<MTLBuffer> res;       // [ML_UB][n_hc*n_embd] residuals (Private)
    id<MTLBuffer> res_stage; // [ML_MIX_CHUNK][n_hc*n_embd] Shared staging for initial prompt embeddings
    id<MTLBuffer> mixed;     // [ML_UB][n_embd] (Private)
    id<MTLBuffer> moe;       // [ML_UB][n_embd] (Private)
    id<MTLBuffer> inject;    // [ML_UB][n_hc] (Private)
    id<MTLBuffer> topk_i;    // [ML_UB][k] (Shared: host builds CSR)
    id<MTLBuffer> topk_p;    // [ML_UB][k] (Shared: host builds CSR)
    id<MTLBuffer> gx;        // [ML_EXP_CHUNK][n_embd] gathered rows for one chunk (Private)
    id<MTLBuffer> h1;        // [ML_EXP_CHUNK][n_ff_exp] chunk-local expert gate (Private)
    id<MTLBuffer> h2;        // [ML_EXP_CHUNK][n_ff_exp] chunk-local expert up (Private)
    id<MTLBuffer> out;       // [ML_EXP_CHUNK][n_embd] chunk-local expert out (Private)
    id<MTLBuffer> so;        // [ML_SH_CHUNK][n_ff_shexp] (Private)
    id<MTLBuffer> su;        // [ML_SH_CHUNK][n_ff_shexp] (Private)
    id<MTLBuffer> sd;        // [ML_SH_CHUNK][n_embd] (Private)
    id<MTLBuffer> tok_idx;   // [ML_UB*k] CSR token list (Shared)
    id<MTLBuffer> weights;   // [ML_UB*k] routing weights in CSR order (Shared)
    id<MTLBuffer> preg;      // [ML_UB] shared-expert gates (Private)
    // Batched mixer scratch (Private, sized for ML_MIX_CHUNK)
    id<MTLBuffer> mix_xn, mix_gate, mix_di, mix_lo, mix_inj;
    id<MTLBuffer> mix_mixed, mix_out, mix_logits;
    id<MTLBuffer> mix_qkvz, mix_ba, mix_decay, mix_beta, mix_conv, mix_attn, mix_normed;
    id<MTLBuffer> mix_qfull, mix_qn, mix_gatev, mix_aout, mix_kn, mix_vnew, mix_iq, mix_iraw;
    id<MTLBuffer> mix_ple_emb, mix_ple_gated;
} ml_batch;

typedef struct {
    ml_batch *B;
    uint32_t  t;
} ml_pf_dst;

typedef struct {
    // shared/private activations
    id<MTLBuffer> res, res_stage, xn, lo, gate, mixed, out, h1, h2, moe;
    bool res_dirty;   // true when host wrote res_stage and GPU must vcopy -> res
    id<MTLBuffer> eh1, eh2, eout;   // grouped experts: 8 experts' outputs stacked
    id<MTLBuffer> qkvz, ba, decay, beta, conv, attn, normed;
    id<MTLBuffer> logits, topk_i, topk_p, shared_gate;
    // persistent state
    id<MTLBuffer> conv_state, ssm_state;
    // PLE
    id<MTLBuffer> ple_emb, ple_key, ple_q, ple_val, ple_gated, ple_conv, ple_hist;
    // full attention
    id<MTLBuffer> qfull, qn, kn, vnew, gatev, idx_q, idx_raw, aout;
    id<MTLBuffer> kv, vv, sel_idx;
    // GPU-resident FP16 QSA pool + scratch (non-nil in ml_gen)
    id<MTLBuffer> idx_pool_gpu, idx_raw_gpu, idx_pool_stage, pool_score_gpu;
    id<MTLBuffer> n_sel_gpu, attn_part_ml, attn_part_o;
    uint32_t pool_score_cap;
    // host-side QSA selection state (persists across positions)
    uint8_t *sel;
    float *idx_raw_h, *idx_pool_h, *pool_score_h;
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
           t == 12 || t == 13 || t == 14 || t == 22 || t == 18;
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
    id<MTLBuffer> st = [dev newBufferWithBytes:src length:nbytes
                                       options:MTLResourceStorageModeShared];
    if (st == nil) return false;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:st sourceOffset:0 toBuffer:b destinationOffset:0 size:nbytes];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "ml_upload_private: blit failed (%lu bytes)\n", (unsigned long)nbytes);
        return false;
    }
    *out = b;
    return true;
}

static bool ml_load(id<MTLDevice> dev, id<MTLCommandQueue> q, sg_model *m, const char *name,
                    uint32_t row0, uint32_t n_rows, ml_mat *out) {
    const sg_gguf_tensor_info *t = sg_model_find(m, name);
    sg_matrix v;
    if (t == NULL || !sg_model_matrix_at(m, t, row0, n_rows, &v)) {
        fprintf(stderr, "ml_load: %s rows %u+%u failed\n", name, row0, n_rows);
        return false;
    }
    if (!ml_type_ok(v.type)) {
        fprintf(stderr, "ml_load: %s: matvec has no branch for type %u\n", name, v.type);
        return false;
    }
    id<MTLBuffer> b = nil;
    if (!ml_upload_private(dev, q, v.data, (NSUInteger)((size_t)v.n_out * v.row_bytes), &b)) {
        return false;
    }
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

// 1-D weights read by GPU kernels (norms, conv taps, SSM biases, shared-expert
// gate) live in Private VRAM so tiny latency-bound kernels never cross PCIe.
static id<MTLBuffer> ml_load_vec(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 sg_model *m, const char *name) {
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
    if (tmp != NULL && sg_model_vector(m, t, tmp)) {
        if (!ml_upload_private(dev, q, tmp, (NSUInteger)((size_t)total * sizeof(float)), &b)) {
            b = nil;
        }
    } else {
        fprintf(stderr, "ml_load_vec: %s dequant failed\n", name);
    }
    free(tmp);
    return b;
}

// Shared-memory variant for 1-D weights read on the host (QSA ik_norm).
static id<MTLBuffer> ml_load_vec_shared(id<MTLDevice> dev, sg_model *m, const char *name) {
    const sg_gguf_tensor_info *t = sg_model_find(m, name);
    if (t == NULL || t->n_dims < 1) {
        fprintf(stderr, "ml_load_vec_shared: %s missing\n", name);
        return nil;
    }
    uint64_t total = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) total *= t->dims[d];
    float *tmp = malloc((size_t)total * sizeof(float));
    id<MTLBuffer> b = nil;
    if (tmp != NULL && sg_model_vector(m, t, tmp)) {
        b = ml_upload(dev, tmp, (size_t)total);
    } else {
        fprintf(stderr, "ml_load_vec_shared: %s dequant failed\n", name);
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

// Multi-row matvec: 8 warps per threadgroup, each warp 8 rows against one
// register-held x. K-quant types with QK_K blocks only (the kernel's loop).
#define ML_MV_ROWS_WARPS 8
static bool ml_mv_rows_use(const ml_mat *w) {
    static int enabled = -1;
    if (enabled < 0) {
        // Specialized matvec_rows4 strictly beat matvec_rows (R=8) across all
        // Qwen4-35B-A3B shapes on 5600M; only enable R=8 when explicitly forced.
        const char *e = getenv("SG_MV_ROWS");
        enabled = (e != NULL && atoi(e) != 0) ? 1 : 0;
    }
    if (!enabled) return false;
    if (w->n_in % 256 != 0 || w->n_out < 256) return false;
    if (w->type != 12 && w->type != 13 && w->type != 14 &&
        w->type != 17 && w->type != 18 && w->type != 22) return false;
    return w->n_in <= 256 || w->n_in >= 4096 || w->n_out >= 32768;
}

static void ml_mv_rows(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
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
    // one threadgroup per ML_MV_ROWS_WARPS warps, each warp 8 rows
    const uint32_t rows_per_tg = ML_MV_ROWS_WARPS * 8;
    [enc dispatchThreadgroups:MTLSizeMake((w->n_out + rows_per_tg - 1) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * ML_MV_ROWS_WARPS, 1, 1)];
}

#define ML_MV_ROWS4_WARPS 4
static bool ml_mv_rows4_use(const ml_mat *w) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = getenv("SG_MV_ROWS4");
        enabled = (e == NULL || atoi(e) != 0) ? 1 : 0;
    }
    if (!enabled) return false;
    if (w->n_out < 256) return false;
    if (w->type == 0) return (w->n_in % 128) == 0 && w->n_in <= 512;
    if (w->n_in % 256 != 0) return false;
    // Measured on 5600M (specialized FP32): R=4 wins on all Q6_K shapes
    // (output.weight, attn_q, hc_up), short-K (n_in <= 512), and huge-N.
    // Plain specialized matvec beats R=4 on Q5_K 2048x12288 and IQ2 2048x4096.
    const bool type_ok = w->type == 8 || w->type == 12 || w->type == 13 || w->type == 14 ||
                         w->type == 17 || w->type == 18 || w->type == 22;
    if (!type_ok) return false;
    return w->type == 14 || w->n_in <= 512 || w->n_out >= 32768;
}

static void ml_mv_rows4(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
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
    const uint32_t rows_per_tg = ML_MV_ROWS4_WARPS * 4;
    [enc dispatchThreadgroups:MTLSizeMake((w->n_out + rows_per_tg - 1) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * ML_MV_ROWS4_WARPS, 1, 1)];
}

static void ml_mv_fast(ml_ctx *C, id<MTLComputeCommandEncoder> enc,
                       const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff,
                       id<MTLBuffer> y, NSUInteger yoff) {
    // the vectorized decoders read x as float4: keep it 16-byte aligned
    if (xoff % 16 != 0) {
        fprintf(stderr, "ml_mv_fast: x offset %lu not 16-byte aligned\n", (unsigned long)xoff);
        abort();
    }
    const uint32_t G = ml_mv_split_g(w->type, w->n_in, w->n_out);
    const bool rows = ml_mv_rows_use(w);
    const bool rows4 = !rows && C->mvr4 != nil && ml_mv_rows4_use(w);
    if (sg_prof_on()) {
        char tag[64];
        snprintf(tag, sizeof(tag), "mv%s%s %s %ux%u",
                 rows ? "_rows" : rows4 ? "_r4" : "",
                 (G <= 1 || rows || rows4) ? "" : "_sw", sg_ggml_type_name(w->type),
                 w->n_in, w->n_out);
        sg_prof_tag(tag);
    }
    if (rows) {
        id<MTLComputePipelineState> ps = (w->type < ML_MAX_TYPE && C->mvr_t[w->type] != nil)
            ? C->mvr_t[w->type] : C->mvr;
        ml_mv_rows(enc, ps, w, x, xoff, y, yoff);
        return;
    }
    if (rows4) {
        id<MTLComputePipelineState> ps = (w->type < ML_MAX_TYPE && C->mvr4_t[w->type] != nil)
            ? C->mvr4_t[w->type] : C->mvr4;
        ml_mv_rows4(enc, ps, w, x, xoff, y, yoff);
        return;
    }
    if (G <= 1) {
        id<MTLComputePipelineState> ps = (w->type < ML_MAX_TYPE && C->mv_t[w->type] != nil)
            ? C->mv_t[w->type] : C->mv;
        ml_mv(enc, ps, w, x, xoff, y, yoff);
        return;
    }
    id<MTLComputePipelineState> psw = (w->type < ML_MAX_TYPE && C->sw_t[w->type] != nil)
        ? C->sw_t[w->type] : C->sw;
    [enc setComputePipelineState:psw];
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

// Tiled quantized GEMM matching sengine.metal's gemm_args layout.
typedef struct {
    uint32_t type;
    uint32_t n_in;
    uint32_t n_out;
    uint32_t T;
    uint64_t row_bytes;
} ml_gemm_args;

static bool ml_gemm_ok(const ml_mat *w) {
    if (w->n_in % 32 != 0) return false;
    switch (w->type) {
        case 0: case 1: case 8: case 20: case 30: return true;
        case 12: case 13: case 14: case 17: case 18: case 22:
            return w->n_in % 256 == 0;
        default: return false;
    }
}

static void ml_gemm(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                    const ml_mat *w, id<MTLBuffer> x, NSUInteger xoff,
                    id<MTLBuffer> y, NSUInteger yoff, uint32_t T) {
    if (T == 0) return;
    if (T < 8 || !ml_gemm_ok(w) || C->gemm == nil) {
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            const uint32_t ct = T - t0 < 8 ? T - t0 : 8;
            ml_mv_multi(enc, C->mvm, w,
                        x, xoff + (NSUInteger)t0 * w->n_in * sizeof(float),
                        y, yoff + (NSUInteger)t0 * w->n_out * sizeof(float), ct);
        }
        return;
    }
    const ml_gemm_args ga = { w->type, w->n_in, w->n_out, T, w->row_bytes };
    static int use_f32 = -1;
    if (use_f32 < 0) use_f32 = getenv("SG_GEMM_F32") != NULL;
    if (!use_f32) {
        if (w->n_out <= 1024 && C->gemm32_h16 != nil) {
            [enc setComputePipelineState:C->gemm32_h16];
            [enc setBuffer:w->buf offset:w->off atIndex:0];
            [enc setBuffer:x offset:xoff atIndex:1];
            [enc setBuffer:y offset:yoff atIndex:2];
            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w->n_out + 31) / 32, (T + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (C->gemm_h16 != nil) {
            [enc setComputePipelineState:C->gemm_h16];
            [enc setBuffer:w->buf offset:w->off atIndex:0];
            [enc setBuffer:x offset:xoff atIndex:1];
            [enc setBuffer:y offset:yoff atIndex:2];
            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w->n_out + 63) / 64, (T + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    if (w->n_out <= 1024 && C->gemm32 != nil) {
        [enc setComputePipelineState:C->gemm32];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBuffer:x offset:xoff atIndex:1];
        [enc setBuffer:y offset:yoff atIndex:2];
        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((w->n_out + 31) / 32, (T + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    [enc setComputePipelineState:C->gemm];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBuffer:x offset:xoff atIndex:1];
    [enc setBuffer:y offset:yoff atIndex:2];
    [enc setBytes:&ga length:sizeof(ga) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w->n_out + 63) / 64, (T + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

static void ml_gdn(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                   id<MTLBuffer> S, id<MTLBuffer> k, NSUInteger koff,
                   id<MTLBuffer> q, NSUInteger qoff,
                   id<MTLBuffer> v, NSUInteger voff, id<MTLBuffer> decay, id<MTLBuffer> beta,
                   id<MTLBuffer> out, uint32_t head, uint32_t n_k, float scale, uint32_t n_v) {
    static int use_f4 = -1;
    if (use_f4 < 0) {
        const char *e = getenv("SG_GDN_F4");
        use_f4 = (e == NULL || atoi(e) != 0) ? 1 : 0;
    }
    const bool f4 = use_f4 && head == 128 && C->gdn_f4 != nil;
    [enc setComputePipelineState:f4 ? C->gdn_f4 : C->gdn];
    [enc setBuffer:S offset:0 atIndex:0];
    [enc setBuffer:k offset:koff atIndex:1];
    [enc setBuffer:q offset:qoff atIndex:2];
    [enc setBuffer:v offset:voff atIndex:3];
    [enc setBuffer:decay offset:0 atIndex:4];
    [enc setBuffer:beta offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    [enc setBytes:&head length:sizeof(head) atIndex:7];
    [enc setBytes:&n_k length:sizeof(n_k) atIndex:8];
    [enc setBytes:&scale length:sizeof(scale) atIndex:9];
    if (f4) {
        [enc dispatchThreadgroups:MTLSizeMake(n_v * 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(head, 1, 1)];
    }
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
    if (h->n_expert == 0 || h->n_expert > 256 || h->n_expert % 32 != 0 ||
        h->n_expert_used == 0 || h->n_expert_used > 8 || h->n_expert_used > h->n_expert) {
        fprintf(stderr, "metal: unsupported routing shape %u experts / %u used "
                        "(need n_expert %% 32 == 0, <= 256, used <= 8)\n",
                h->n_expert, h->n_expert_used);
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
    NSError *err = nil;
    C->mv     = ml_pipe(dev, lib, @"matvec", &err);
    C->silu   = ml_pipe(dev, lib, @"silu", &err);
    C->sigmoid = ml_pipe(dev, lib, @"sigmoid", &err);
    C->softmax = ml_pipe(dev, lib, @"softmax_f32", &err);
    C->router = ml_pipe(dev, lib, @"router_topk", &err);
    C->grms   = ml_pipe(dev, lib, @"grouped_rmsnorm_w", &err);
    C->rms    = ml_pipe(dev, lib, @"rmsnorm_w", &err);
    C->conv   = ml_pipe(dev, lib, @"conv1d_step", &err);
    C->gdn    = ml_pipe(dev, lib, @"gdn_delta_step", &err);
    {
        // Prefer the simdgroup-row GDN step (coalesced, one state pass). It
        // needs 32-wide simdgroups and head % 32 == 0, head <= 256.
        // SG_GDN_ROW=1 keeps the per-thread-row kernel for A/B runs.
        const uint32_t head = C->h->ssm_d_state;
        id<MTLComputePipelineState> sg = ml_pipe(dev, lib, @"gdn_delta_step_sg", &err);
        const bool fits = sg != nil && sg.threadExecutionWidth == 32 && head % 32 == 0 &&
                          head <= 256 && head <= sg.maxTotalThreadsPerThreadgroup;
        if (fits && getenv("SG_GDN_ROW") == NULL) C->gdn = sg;
        fprintf(stderr, "gdn: %s kernel\n", C->gdn == sg ? "simdgroup-row" : "per-thread-row");
    }
    C->gdnp   = ml_pipe(dev, lib, @"gdn_params", &err);
    C->pgate  = ml_pipe(dev, lib, @"ple_gate", &err);
    C->hcmix  = ml_pipe(dev, lib, @"hc_mix_combine", &err);
    C->hccomb = ml_pipe(dev, lib, @"hc_combine", &err);
    C->l2n    = ml_pipe(dev, lib, @"l2norm", &err);
    C->ssmg   = ml_pipe(dev, lib, @"ssm_gates", &err);
    C->mulsig = ml_pipe(dev, lib, @"mul_sigmoid", &err);
    C->silumul = ml_pipe(dev, lib, @"silu_mul", &err);
    C->rope   = ml_pipe(dev, lib, @"rope_neox", &err);
    C->attn   = ml_pipe(dev, lib, @"attn_sel", &err);
    C->sscal  = ml_pipe(dev, lib, @"scale_silu", &err);
    C->axpy   = ml_pipe(dev, lib, @"axpy", &err);
    C->axpyg  = ml_pipe(dev, lib, @"axpy_gate", &err);
    C->dot    = ml_pipe(dev, lib, @"dot_f32", &err);
    C->qgnorm = ml_pipe(dev, lib, @"q_gate_norm", &err);
    C->mvm    = ml_pipe(dev, lib, @"matvec_multi", &err);
    C->gather = ml_pipe(dev, lib, @"moe_gather", &err);
    C->accum  = ml_pipe(dev, lib, @"moe_accum", &err);
    C->accum_c = ml_pipe(dev, lib, @"moe_accum_c", &err);
    C->gemm   = ml_pipe(dev, lib, @"gemm_quant", &err);
    C->gemm32 = ml_pipe(dev, lib, @"gemm_quant_32", &err);
    C->gemm64 = ml_pipe(dev, lib, @"gemm_quant_64x64", &err);
    C->gemm32x64 = ml_pipe(dev, lib, @"gemm_quant_32x64", &err);
    C->gemm_h16 = ml_pipe(dev, lib, @"gemm_quant_h16", &err);
    C->gemm32_h16 = ml_pipe(dev, lib, @"gemm_quant_32_h16", &err);
    C->vcopy  = ml_pipe(dev, lib, @"vcopy", &err);
    C->sw     = ml_pipe(dev, lib, @"matvec_sw", &err);
    C->mvg    = ml_pipe(dev, lib, @"matvec_group", &err);
    C->mvr    = ml_pipe(dev, lib, @"matvec_rows", &err);
    C->mvr4   = ml_pipe(dev, lib, @"matvec_rows4", &err);
    C->mvg_glu = ml_pipe(dev, lib, @"matvec_group_glu", &err);
    C->mvg_down = ml_pipe(dev, lib, @"matvec_group_down_accum", &err);
    C->mv_glu_pair = ml_pipe(dev, lib, @"matvec_glu_pair", &err);
    C->gdn_f4 = ml_pipe(dev, lib, @"gdn_delta_step_sg_f4", &err);
    C->ev_topk = [dev newSharedEvent];
    C->ev_topk_seq = 0;
    {
        // Compile specialized zero-branch pipelines per ggml quant type.
        const bool h16 = ml_mv_h16_enabled();
        static const uint32_t SPEC_TYPES[] = { 0, 1, 8, 12, 13, 14, 17, 18, 20, 22, 30 };
        for (size_t si = 0; si < sizeof(SPEC_TYPES) / sizeof(SPEC_TYPES[0]); si++) {
            const uint32_t t = SPEC_TYPES[si];
            if (t >= ML_MAX_TYPE) continue;
            NSError *serr = nil;
            C->mv_t[t] = pipeline_spec(dev, lib, @"matvec", t, h16, &serr);
            C->sw_t[t] = pipeline_spec(dev, lib, @"matvec_sw", t, h16, &serr);
            if (t == 12 || t == 13 || t == 14 || t == 17 || t == 18 || t == 22) {
                C->mvr_t[t] = pipeline_spec(dev, lib, @"matvec_rows", t, h16, &serr);
            }
            if (t == 0 || t == 8 || t == 12 || t == 13 || t == 14 || t == 17 || t == 18 || t == 22) {
                C->mvr4_t[t] = pipeline_spec(dev, lib, @"matvec_rows4", t, h16, &serr);
            }
            if (t == 8 || t == 12 || t == 13 || t == 14 || t == 17 || t == 18 || t == 22) {
                C->mvg_glu_t[t]  = pipeline_spec(dev, lib, @"matvec_group_glu", t, h16, &serr);
                C->mvg_down_t[t] = pipeline_spec(dev, lib, @"matvec_group_down_accum", t, h16, &serr);
            }
            if (t == 8 || t == 12 || t == 13 || t == 14) {
                C->mv_glu_pair_t[t] = pipeline_spec(dev, lib, @"matvec_glu_pair", t, h16, &serr);
            }
        }
    }
    C->axpys  = ml_pipe(dev, lib, @"axpy_set", &err);
    C->acc8   = ml_pipe(dev, lib, @"moe_accum8", &err);
    C->dotsig = ml_pipe(dev, lib, @"dot_sigmoid", &err);
    // SG_OLD_SMALL=1: the 32-thread norm and gate-dot kernels, for A/B
    const bool old_small = getenv("SG_OLD_SMALL") != NULL;
    C->grms_tg   = old_small ? nil : ml_pipe(dev, lib, @"grouped_rmsnorm_tg", &err);
    C->dotsig_tg = old_small ? nil : ml_pipe(dev, lib, @"dot_sigmoid_tg", &err);
    C->axpgc  = ml_pipe(dev, lib, @"axpyg_hccomb", &err);
    C->ka     = ml_pipe(dev, lib, @"keepalive", &err);
    C->ssmgd  = ml_pipe(dev, lib, @"ssm_gates_decay", &err);
    C->convs  = ml_pipe(dev, lib, @"conv1d_step_silu", &err);
    C->rmsms  = ml_pipe(dev, lib, @"rmsnorm_mul_sigmoid", &err);
    C->add2   = ml_pipe(dev, lib, @"add2_inplace", &err);
    C->dotsig_b = ml_pipe(dev, lib, @"dot_sigmoid_batch", &err);
    C->axpgc_b  = ml_pipe(dev, lib, @"axpyg_hccomb_batch", &err);
    C->kv_w8    = ml_pipe(dev, lib, @"kv_write_q8_0", &err);
    C->attn_q8  = ml_pipe(dev, lib, @"attn_sel_q8_0", &err);
    C->qsa_wr   = ml_pipe(dev, lib, @"qsa_pool_write_f16", &err);
    C->qsa_sc   = ml_pipe(dev, lib, @"qsa_pool_score", &err);
    C->attn_gqa_q8  = ml_pipe(dev, lib, @"attn_gqa_q8_split", &err);
    C->attn_gqa_f32 = ml_pipe(dev, lib, @"attn_gqa_f32_split", &err);
    C->attn_red     = ml_pipe(dev, lib, @"attn_split_reduce", &err);
    C->qsa_push     = ml_pipe(dev, lib, @"qsa_pool_push_f16", &err);
    C->qsa_topk     = ml_pipe(dev, lib, @"qsa_topk_sel", &err);
    C->kv_wq        = ml_pipe(dev, lib, @"kv_write_quant", &err);
    C->attn_gqa_kv  = ml_pipe(dev, lib, @"attn_gqa_kv_split", &err);
    C->attn_sel_kv  = ml_pipe(dev, lib, @"attn_sel_kv", &err);
    C->grms_b       = ml_pipe(dev, lib, @"grouped_rmsnorm_batch", &err);
    C->hcmix_prep_b = ml_pipe(dev, lib, @"hc_mix_prep_batch", &err);
    C->hcmix_b      = ml_pipe(dev, lib, @"hc_mix_combine_batch", &err);
    C->hccomb_b     = ml_pipe(dev, lib, @"hc_combine_batch", &err);
    C->router_b     = ml_pipe(dev, lib, @"router_topk_batch", &err);
    C->ssmgd_b      = ml_pipe(dev, lib, @"ssm_gates_decay_batch", &err);
    C->convs_b      = ml_pipe(dev, lib, @"conv1d_silu_batch", &err);
    C->l2n_qk_b     = ml_pipe(dev, lib, @"l2norm_qk_batch", &err);
    C->gdn_pf       = ml_pipe(dev, lib, @"gdn_delta_prefill_sg", &err);
    C->rmsms_b      = ml_pipe(dev, lib, @"rmsnorm_mul_sigmoid_batch", &err);
    C->ple_gate_b   = ml_pipe(dev, lib, @"ple_gate_batch", &err);
    C->conv_dil_b   = ml_pipe(dev, lib, @"conv1d_silu_dil_batch", &err);
    C->rope_b       = ml_pipe(dev, lib, @"rope_neox_batch", &err);
    C->kv_wq_b      = ml_pipe(dev, lib, @"kv_write_quant_batch", &err);
    C->qsa_push_b   = ml_pipe(dev, lib, @"qsa_pool_push_batch", &err);
    C->attn_causal_b = ml_pipe(dev, lib, @"attn_gqa_kv_causal_prefill", &err);
    if (C->mv == nil || C->silu == nil || C->sigmoid == nil || C->softmax == nil || C->router == nil ||
        C->grms == nil || C->rms == nil || C->conv == nil || C->gdn == nil || C->gdnp == nil ||
        C->pgate == nil || C->hcmix == nil || C->hccomb == nil || C->l2n == nil || C->ssmg == nil ||
        C->mulsig == nil || C->silumul == nil || C->rope == nil || C->attn == nil || C->sscal == nil ||
        C->axpy == nil || C->axpyg == nil || C->dot == nil || C->qgnorm == nil ||
        C->mvm == nil || C->gather == nil || C->accum == nil || C->accum_c == nil || C->gemm == nil || C->gemm32 == nil || C->gemm64 == nil || C->gemm32x64 == nil || C->gemm_h16 == nil || C->gemm32_h16 == nil || C->vcopy == nil ||
        C->sw == nil || C->mvg == nil || C->mvr == nil || C->mvr4 == nil ||
        C->mvg_glu == nil || C->mvg_down == nil || C->gdn_f4 == nil ||
        C->axpys == nil || C->acc8 == nil ||
        C->dotsig == nil || C->axpgc == nil || C->ka == nil ||
        C->ssmgd == nil || C->convs == nil || C->rmsms == nil || C->add2 == nil ||
        C->dotsig_b == nil || C->axpgc_b == nil || C->kv_w8 == nil || C->attn_q8 == nil ||
        C->qsa_wr == nil || C->qsa_sc == nil || C->attn_gqa_q8 == nil ||
        C->attn_gqa_f32 == nil || C->attn_red == nil || C->qsa_push == nil || C->qsa_topk == nil ||
        C->kv_wq == nil || C->attn_gqa_kv == nil || C->attn_sel_kv == nil ||
        C->grms_b == nil || C->hcmix_prep_b == nil || C->hcmix_b == nil || C->hccomb_b == nil ||
        C->router_b == nil || C->ssmgd_b == nil || C->convs_b == nil || C->l2n_qk_b == nil ||
        C->gdn_pf == nil || C->rmsms_b == nil || C->ple_gate_b == nil || C->conv_dil_b == nil ||
        C->rope_b == nil || C->kv_wq_b == nil || C->qsa_push_b == nil || C->attn_causal_b == nil) {
        printf("pipeline failed: %s\n", [[err description] UTF8String]);
        return false;
    }
    return true;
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
        L->field = ml_load_vec(C->dev, C->queue, C->m, nm); \
        if (L->field == nil) return false; \
    } while (0)
#define ML_VS(field, fmt) do { \
        snprintf(nm, sizeof(nm), fmt, il); \
        L->field = ml_load_vec_shared(C->dev, C->m, nm); \
        if (L->field == nil) return false; \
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
            ML_VS(ik_norm, "blk.%u.indexer.k_norm.weight");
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
#undef ML_VS
#undef ML_M
    return true;
}

// Zeroes a buffer whether it is Shared (host memset) or Private (GPU blit).
static void ml_zero_buf(ml_ctx *C, id<MTLBuffer> b) {
    if (b == nil) return;
    if (b.storageMode == MTLStorageModeShared) {
        memset([b contents], 0, b.length);
        return;
    }
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b range:NSMakeRange(0, b.length) value:0];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

// Stages host residual into A->res (zero extra CBs: flushed on GPU by the next
// compute encoder via ml_flush_res).
static void ml_set_res(ml_act *A, const float *src, uint32_t hcd) {
    if (A->res.storageMode == MTLStorageModeShared) {
        memcpy([A->res contents], src, (size_t)hcd * sizeof(float));
        A->res_dirty = false;
    } else {
        memcpy([A->res_stage contents], src, (size_t)hcd * sizeof(float));
        A->res_dirty = true;
    }
}

static void ml_flush_res(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_act *A, uint32_t hcd) {
    if (A->res_dirty) {
        ml_vcopy(enc, C->vcopy, A->res_stage, 0, A->res, 0, hcd);
        A->res_dirty = false;
    }
}

// Reads A->res back to the host (test harnesses only; never called in decode).
static void ml_get_res(ml_ctx *C, const ml_act *A, float *dst, uint32_t hcd) {
    const NSUInteger nbytes = (NSUInteger)hcd * sizeof(float);
    if (A->res.storageMode == MTLStorageModeShared) {
        memcpy(dst, [A->res contents], nbytes);
        return;
    }
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:A->res sourceOffset:0 toBuffer:A->res_stage destinationOffset:0 size:nbytes];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, [A->res_stage contents], nbytes);
}

// A GPU-only activation buffer: Private (VRAM), zero-filled once. Small
// latency-bound kernels (norms, gates, conv step) cannot hide a PCIe round
// trip the way big matvecs do. SG_ACT_SHARED=1 restores Shared.
static id<MTLBuffer> ml_alloc0(id<MTLDevice> dev, size_t n_floats);
static id<MTLBuffer> ml_alloc_state(ml_ctx *C, size_t n_floats);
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
    ml_hold(b);
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b range:NSMakeRange(0, nbytes) value:0];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? nil : b;
}

static inline sg_kv_type ml_kv_eff(const ml_ctx *C) {
    return C->kv_type == SG_KV_AUTO ? SG_KV_F32 : C->kv_type;
}

static const char *ml_kv_type_name(sg_kv_type t) {
    switch (t) {
    case SG_KV_F32:  return "F32";
    case SG_KV_F16:  return "F16";
    case SG_KV_Q8_0: return "Q8_0";
    case SG_KV_Q5_0: return "Q5_0";
    case SG_KV_Q4_0: return "Q4_0";
    default:         return "AUTO";
    }
}

static uint64_t ml_kv_row_bytes(sg_kv_type t, uint32_t kv_dim) {
    switch (t) {
    case SG_KV_F16:  return (uint64_t)kv_dim * 2ull;
    case SG_KV_Q8_0: return (uint64_t)(kv_dim / 32) * 34ull;
    case SG_KV_Q5_0: return (uint64_t)(kv_dim / 32) * 22ull;
    case SG_KV_Q4_0: return (uint64_t)(kv_dim / 32) * 18ull;
    default:         return (uint64_t)kv_dim * sizeof(float);
    }
}

static sg_kv_type ml_kv_resolve(sg_kv_type req, uint32_t ctx_len) {
    if (req != SG_KV_AUTO) return req;
    const char *env = getenv("SG_KV_TYPE");
    if (env != NULL) {
        if (strcmp(env, "f32") == 0) return SG_KV_F32;
        if (strcmp(env, "f16") == 0 || strcmp(env, "fp16") == 0) return SG_KV_F16;
        if (strcmp(env, "q8_0") == 0 || strcmp(env, "q8") == 0) return SG_KV_Q8_0;
        if (strcmp(env, "q5_0") == 0 || strcmp(env, "q5") == 0) return SG_KV_Q5_0;
        if (strcmp(env, "q4_0") == 0 || strcmp(env, "q4") == 0) return SG_KV_Q4_0;
    }
    if (getenv("SG_KV_Q8") != NULL || ctx_len > 2048) return SG_KV_Q8_0;
    return SG_KV_F32;
}

static bool ml_act_init(ml_ctx *C, ml_act *A) {
    const sg_hparams *h = C->h;
    id<MTLDevice> dev = C->dev;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, lr = h->n_hc_lr;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank;
    const uint32_t conv_dim = h->ssm_conv_dim, value_dim = h->ssm_d_value;
    const uint32_t nff = h->n_ff_exp > h->n_ff_shexp ? h->n_ff_exp : h->n_ff_shexp;
    const uint32_t pn = h->ple_n_heads * h->ple_head_dim;

    A->res       = ml_alloc_act(C, hcd);
    A->res_stage = ml_alloc(dev, hcd);
    A->res_dirty = false;
    A->xn        = ml_alloc_act(C, hcd);
    A->lo        = ml_alloc_act(C, lr + hc);   // fused [down (lr) | inject (hc)]
    A->gate      = ml_alloc_act(C, hcd);
    A->mixed     = ml_alloc_act(C, n);
    A->out       = ml_alloc_act(C, n);
    A->h1        = ml_alloc_act(C, nff);
    A->h2        = ml_alloc_act(C, nff);
    A->eh1       = ml_alloc_act(C, 8 * h->n_ff_exp);
    A->eh2       = ml_alloc_act(C, 8 * h->n_ff_exp);
    A->eout      = ml_alloc_act(C, 8 * n);
    A->moe       = ml_alloc_act(C, n);
    A->qkvz      = ml_alloc_act(C, conv_dim + value_dim);
    A->ba        = ml_alloc_act(C, 2 * n_v);
    A->decay     = ml_alloc_act(C, n_v);
    A->beta      = ml_alloc_act(C, n_v);
    A->conv      = ml_alloc_act(C, conv_dim);
    A->attn      = ml_alloc_act(C, value_dim);
    A->normed    = ml_alloc_act(C, value_dim);
    A->logits    = ml_alloc_act(C, h->n_expert);
    A->topk_i    = ml_alloc_bytes(dev, h->n_expert_used * sizeof(uint32_t));
    A->topk_p    = ml_alloc(dev, h->n_expert_used);
    A->shared_gate = ml_alloc_act(C, 1);
    if (!C->per_layer_state) {
        A->conv_state = ml_alloc_state(C, (size_t)3 * conv_dim);
        A->ssm_state  = ml_alloc_state(C, (size_t)n_v * head * head);
    } else {
        A->conv_state = nil;
        A->ssm_state = nil;
    }
    A->ple_emb   = ml_alloc(dev, pn);
    A->ple_key   = ml_alloc_act(C, hcd);
    A->ple_q     = ml_alloc_act(C, hcd);
    A->ple_val   = ml_alloc_act(C, n);
    A->ple_gated = ml_alloc_act(C, hcd);
    A->ple_conv  = ml_alloc_act(C, hcd);
    if (!C->per_layer_state) {
        A->ple_hist = ml_alloc_state(C, (size_t)(h->ple_conv_kernel - 1) * h->ple_ngram * hcd);
    } else {
        A->ple_hist = nil;
    }

    const uint32_t hd = h->n_embd_head_k, nh = h->n_head;
    uint32_t kv_dim = 0;
    const sg_kv_type kvt = ml_kv_eff(C);
    if (!ml_kv_dim(h, &kv_dim) || (kvt != SG_KV_F32 && !ml_q8_layout(h, kv_dim))) return false;
    const uint32_t idx_dim = h->indexer_head_size;
    A->qfull      = ml_alloc_act(C, nh * 2 * hd);
    A->qn         = ml_alloc_act(C, nh * hd);
    A->kn         = ml_alloc_act(C, kv_dim);
    A->vnew       = ml_alloc_act(C, kv_dim);
    A->gatev      = ml_alloc_act(C, nh * hd);
    A->idx_q      = ml_alloc(dev, h->indexer_n_head * idx_dim);
    A->idx_raw    = ml_alloc(dev, idx_dim);
    A->aout       = ml_alloc_act(C, nh * hd);
    A->idx_pool_gpu   = nil;
    A->idx_raw_gpu    = nil;
    A->idx_pool_stage = nil;
    A->pool_score_gpu = nil;
    A->n_sel_gpu      = ml_alloc_act(C, 1);
    A->attn_part_ml   = ml_alloc_act(C, (size_t)nh * 32 * 2);
    A->attn_part_o    = ml_alloc_act(C, (size_t)nh * 32 * hd);
    A->pool_score_cap = 0;
    bool qsa_scratch_ok = A->n_sel_gpu != nil && A->attn_part_ml != nil && A->attn_part_o != nil;
    if (!C->per_layer_state) {
        A->kv         = ml_alloc_state(C, (size_t)ML_CTX * kv_dim);
        A->vv         = ml_alloc_state(C, (size_t)ML_CTX * kv_dim);
        A->sel_idx    = ml_alloc_bytes(dev, ML_CTX * sizeof(uint32_t));
        A->sel        = calloc(ML_CTX, 1);
        A->idx_raw_h  = calloc((size_t)ML_CTX * idx_dim, sizeof(float));
        A->idx_pool_h = calloc(((size_t)ML_CTX + 8) * idx_dim, sizeof(float));
        A->pool_score_h = calloc(ML_CTX + 8, sizeof(float));
    } else {
        A->kv = nil;
        A->vv = nil;
        A->sel_idx = nil;
        A->sel = NULL;
        A->idx_raw_h = NULL;
        A->idx_pool_h = NULL;
        A->pool_score_h = NULL;
        // Allocate one shared QSA score scratch + 1-row staging buffer across all layers.
        const uint32_t ctx = C->ctx_len ? C->ctx_len : ML_CTX;
        uint32_t min_ratio = UINT32_MAX;
        for (uint32_t il = 0; il < h->n_layer; il++) {
            if (!h->is_recr[il] && h->compress_ratio[il] > 0 && h->compress_ratio[il] < min_ratio) {
                min_ratio = h->compress_ratio[il];
            }
        }
        if (min_ratio != UINT32_MAX && idx_dim > 0) {
            const uint64_t max_p64 = (uint64_t)ctx / min_ratio + 8;
            if (max_p64 > UINT32_MAX || max_p64 > (uint64_t)SIZE_MAX / sizeof(float)) {
                qsa_scratch_ok = false;
            } else {
                const uint32_t max_p = (uint32_t)max_p64;
                A->idx_pool_stage = ml_alloc(dev, idx_dim);
                // Keep scores in Shared only when SG_OLD_ATTN=1 (host heap);
                // otherwise Private VRAM keeps 128 KiB QSA scores in HBM.
                A->pool_score_gpu = getenv("SG_OLD_ATTN") != NULL
                    ? ml_alloc(dev, max_p) : ml_alloc_act(C, max_p);
                A->pool_score_cap = max_p;
                if (A->idx_pool_stage == nil || A->pool_score_gpu == nil) {
                    qsa_scratch_ok = false;
                }
            }
        }
    }

    return A->res != nil && A->res_stage != nil && A->xn != nil && A->lo != nil && A->gate != nil &&
           A->mixed != nil && A->out != nil && A->h1 != nil && A->h2 != nil && A->moe != nil &&
           A->eh1 != nil && A->eh2 != nil && A->eout != nil &&
           A->qkvz != nil && A->ba != nil && A->decay != nil && A->beta != nil &&
           A->conv != nil && A->attn != nil &&
           A->normed != nil && A->logits != nil && A->topk_i != nil && A->topk_p != nil &&
           A->shared_gate != nil && qsa_scratch_ok &&
           (C->per_layer_state ||
            (A->conv_state != nil && A->ssm_state != nil && A->ple_hist != nil)) &&
           A->ple_emb != nil && A->ple_key != nil && A->ple_q != nil && A->ple_val != nil &&
           A->ple_gated != nil && A->ple_conv != nil &&
           A->qfull != nil && A->qn != nil && A->kn != nil && A->vnew != nil && A->gatev != nil &&
           A->idx_q != nil && A->idx_raw != nil && A->aout != nil &&
           (C->per_layer_state ||
            (A->kv != nil && A->vv != nil && A->sel_idx != nil &&
             A->sel != NULL && A->idx_raw_h != NULL && A->idx_pool_h != NULL &&
             A->pool_score_h != NULL));
}

// res[j + s*n] += block[j] * 2*sigmoid(inject[s]/hc)
static void ml_hccomb(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                      id<MTLBuffer> res, id<MTLBuffer> block,
                      id<MTLBuffer> inject, NSUInteger ioff,
                      uint32_t n, uint32_t hc) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:res offset:0 atIndex:0];
    [enc setBuffer:block offset:0 atIndex:1];
    [enc setBuffer:inject offset:ioff atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&hc length:sizeof(hc) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((hc * n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// One HC mixer: grouped rmsnorm, fused down|inject matvec into A->lo[0..lr+hc),
// scale+silu on lo[0..lr), up, stream mix. Inject stays in A->lo[lr..lr+hc).
static void ml_hc_mix_c(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                        id<MTLBuffer> res, id<MTLBuffer> norm_w,
                        const ml_mat *up, const ml_mat *di,
                        ml_act *A, bool conc) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr;
    ml_grms(enc, C->grms, res, norm_w, A->xn, n, hc, h->eps, C->grms_tg);
    ml_barrier(enc, conc);
    // Fused down + inject in one matvec: eliminates 80 tiny 4-row matvecs/token.
    ml_mv_fast(C, enc, di, A->xn, 0, A->lo, 0);
    ml_barrier(enc, conc);
    {
        const float s = 1.0f / (float)hc;
        [enc setComputePipelineState:C->sscal];
        [enc setBuffer:A->lo offset:0 atIndex:0];
        [enc setBytes:&s length:sizeof(s) atIndex:1];
        [enc setBytes:&lr length:sizeof(lr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((lr + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_barrier(enc, conc);
    ml_mv_fast(C, enc, up, A->lo, 0, A->gate, 0);
    ml_barrier(enc, conc);
    {
        [enc setComputePipelineState:C->hcmix];
        [enc setBuffer:A->xn offset:0 atIndex:0];
        [enc setBuffer:A->gate offset:0 atIndex:1];
        [enc setBuffer:A->mixed offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void ml_hc_mix(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                      id<MTLBuffer> res, id<MTLBuffer> norm_w,
                      const ml_mat *up, const ml_mat *di,
                      ml_act *A) {
    ml_hc_mix_c(enc, C, res, norm_w, up, di, A, false);
}

// PLE at the PLE layer: rows gathered on the host (the 10.77 GiB table cannot
// be one buffer) exactly as sg_ple_layer does; the rest runs on the GPU.
static bool ml_ple(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A,
                   uint32_t token, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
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

    float *rows_host = malloc((size_t)h->ple_n_heads * hd * sizeof(float));
    if (rows_host == NULL) {
        return false;
    }
    if (L->ple_cache != NULL) {
        const uint8_t *rows[SG_MAX_PLE_HEADS];
        if (!sg_ple_wait(L->ple_cache, rows)) {
            free(rows_host);
            return false;
        }
        for (uint32_t i = 0; i < h->ple_n_heads; i++) {
            if (!sg_dequant_row(L->ple_type, rows[i], rows_host + (size_t)i * hd, hd)) {
                free(rows_host);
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
                    free(rows_host);
                    return false;
                }
            }
        }
    }
    memcpy([A->ple_emb contents], rows_host, (size_t)h->ple_n_heads * hd * sizeof(float));
    free(rows_host);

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
    ml_conv(enc, C->convs, A->ple_key, L->ple_conv_w, A->ple_hist, A->ple_conv,
            hcd, h->ple_conv_kernel, h->ple_ngram);
    {
        [enc setComputePipelineState:C->add2];
        [enc setBuffer:A->res offset:0 atIndex:0];
        [enc setBuffer:A->ple_gated offset:0 atIndex:1];
        [enc setBuffer:A->ple_conv offset:0 atIndex:2];
        [enc setBytes:&hcd length:sizeof(hcd) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((hcd + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

// FFN prelude: HC ffn mix and the router top-k. Writes A->mixed, A->inject,
// A->logits and A->topk_{i,p}; the expert slices need topk on the host, so the
// caller waits before reading them.
static void ml_ffn_pre_c(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A, bool conc) {
    const sg_hparams *h = C->h;
    ml_hc_mix_c(enc, C, A->res, L->hc_ffn_norm, &L->hc_ffn_up, &L->hc_ffn_di, A, conc);
    ml_barrier(enc, conc);
    ml_mv_fast(C, enc, &L->router, A->mixed, 0, A->logits, 0);
    ml_barrier(enc, conc);
    {
        [enc setComputePipelineState:C->router];
        [enc setBuffer:A->logits offset:0 atIndex:0];
        [enc setBuffer:A->topk_i offset:0 atIndex:1];
        [enc setBuffer:A->topk_p offset:0 atIndex:2];
        [enc setBytes:&h->n_expert length:sizeof(h->n_expert) atIndex:3];
        [enc setBytes:&h->n_expert_used length:sizeof(h->n_expert_used) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

static void ml_ffn_pre(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L, ml_act *A) {
    ml_ffn_pre_c(enc, C, L, A, false);
}

#define ML_HOST_CHUNK (256ull << 20)
#define ML_MAX_CHUNKS 32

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
    ml_class cls[3];
    uint32_t cls_used[3];
    ml_owner *owner[3];
    uint32_t limit[3];        // slots participating in swaps (regime control)
    id<MTLBuffer> host_chunks[ML_MAX_CHUNKS];
    void *host_wired[ML_MAX_CHUNKS];
    uint32_t n_host_chunks;
    uint64_t host_used;
    ml_loc *loc;
    uint32_t cls_of_layer[SG_MAX_LAYERS];
    // cache state: per-class slot table, host bounce, LRU generation
    struct ml_slot *slots[3];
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
    uint32_t max_slot_bytes;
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
    int parallel_override;        // -1 = env default, 0 = force serial, 1 = force parallel
    uint16_t *freq;               // n_layer * 256
    uint32_t n_layer;
    uint64_t visits, decay_every;
    uint32_t admit_min;           // routings in the window before a miss may promote
    uint64_t cold_runs, bytes_cold;
    uint64_t gen;
    uint64_t hits, misses, evictions, bytes_h2d, bytes_d2h;
    uint32_t miss_cls[3];
    uint64_t h2d_cls[3], d2h_cls[3];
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
    id<MTLCommandBuffer> mix_cb;
    bool mix_is_recr;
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
                const ml_loc *l = &S->loc[(size_t)L->il * 256 + topk[i]];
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
                    if (slot == UINT32_MAX) {
                        [enc endEncoding];
                        return false;
                    }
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
            [enc setComputePipelineState:i == 0 ? C->axpys : C->axpy];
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
                [enc setBuffer:A->lo offset:(NSUInteger)h->n_hc_lr * sizeof(float) atIndex:4];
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
        {
            static int trace_ffn = -1;
            if (trace_ffn < 0) trace_ffn = getenv("SG_TRACE_FFN") != NULL;
            if (trace_ffn && C->dbg_calls < 40) {
                fprintf(stderr, "trace ffn il=%u n_plan=%u wait=%.2f ms gpu=%.2f ms\n",
                        L->il, P.n_plan, (tp3 - tp2) * 1e3, gpu * 1e3);
            }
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

typedef struct {
    uint64_t off_g[8];
    uint64_t off_u[8];
    uint32_t type;
    uint32_t n_in;
    uint32_t n_out;
    uint32_t n_exp;
    uint64_t row_bytes;
} ml_group_glu_args;

typedef struct {
    uint64_t off[8];
    float    probs[8];
    uint32_t type;
    uint32_t n_in;
    uint32_t n_out;
    uint32_t n_exp;
    uint32_t accum;
    uint64_t row_bytes;
} ml_group_down_args;

static bool ml_fuse_type_ok(uint32_t type) {
    return type == 8 || type == 12 || type == 13 || type == 14 ||
           type == 17 || type == 18 || type == 22;
}

static void ml_enc_experts_group(ml_ctx *C, id<MTLComputeCommandEncoder> enc,
                                 ml_layer *L, ml_act *A, const ml_exp_subset *sub,
                                 uint32_t n_sub, const float *probs, uint32_t n_exp) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, ff = h->n_ff_exp;
    static int gmode_cached = -999;
    static int fuse_cached = -1;
    if (gmode_cached == -999) {
        const char *gm = getenv("SG_GRP");   // diagnostic bisection of the grouped stages
        gmode_cached = gm != NULL ? atoi(gm) : 4;
    }
    if (fuse_cached < 0) {
        const char *fe = getenv("SG_FUSE_EXPS");
        fuse_cached = (fe == NULL || atoi(fe) != 0) ? 1 : 0;
    }
    const int gmode = gmode_cached;
    if (gmode < 0) return;

    const bool can_fuse = fuse_cached && gmode >= 4 &&
                          C->mvg_glu != nil && C->mvg_down != nil &&
                          L->geom[0].type == L->geom[1].type &&
                          ml_fuse_type_ok(L->geom[0].type) &&
                          ml_fuse_type_ok(L->geom[2].type) &&
                          L->geom[0].n_in % 256 == 0 &&
                          L->geom[2].n_in % 256 == 0;
    if (can_fuse) {
        // Fused gate+up+silu_mul per subset (2 rows/warp, 4 warps/TG, zero LDS).
        const ml_mat *wg = &L->geom[0];
        const uint32_t row_tgs_g = (wg->n_out + 7u) / 8u;
        id<MTLComputePipelineState> ps_glu = (wg->type < ML_MAX_TYPE && C->mvg_glu_t[wg->type] != nil)
            ? C->mvg_glu_t[wg->type] : C->mvg_glu;
        for (uint32_t k = 0; k < n_sub; k++) {
            const ml_exp_subset *ss = &sub[k];
            if (ss->n == 0) continue;
            ml_group_glu_args ga;
            memset(&ga, 0, sizeof(ga));
            for (uint32_t e = 0; e < ss->n; e++) {
                ga.off_g[e] = ss->off[0][e];
                ga.off_u[e] = ss->off[1][e];
            }
            ga.type = wg->type;
            ga.n_in = wg->n_in;
            ga.n_out = wg->n_out;
            ga.n_exp = ss->n;
            ga.row_bytes = wg->row_bytes;
            const NSUInteger yoff = (NSUInteger)ss->e0 * ff * sizeof(float);
            [enc setComputePipelineState:ps_glu];
            [enc setBuffer:ss->buf offset:0 atIndex:0];
            [enc setBuffer:A->mixed offset:0 atIndex:1];
            [enc setBuffer:A->eh1 offset:yoff atIndex:2];
            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ss->n * row_tgs_g, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        // Fused down + weighted accumulate per subset (1 row/warp, 4 warps/TG, zero LDS).
        const ml_mat *wd = &L->geom[2];
        const uint32_t row_tgs_d = (wd->n_out + 3u) / 4u;
        id<MTLComputePipelineState> ps_down = (wd->type < ML_MAX_TYPE && C->mvg_down_t[wd->type] != nil)
            ? C->mvg_down_t[wd->type] : C->mvg_down;
        uint32_t accum = 0;
        for (uint32_t k = 0; k < n_sub; k++) {
            const ml_exp_subset *ss = &sub[k];
            if (ss->n == 0) continue;
            ml_group_down_args da;
            memset(&da, 0, sizeof(da));
            for (uint32_t e = 0; e < ss->n; e++) {
                da.off[e] = ss->off[2][e];
                da.probs[e] = probs[ss->e0 + e];
            }
            da.type = wd->type;
            da.n_in = wd->n_in;
            da.n_out = wd->n_out;
            da.n_exp = ss->n;
            da.accum = accum;
            da.row_bytes = wd->row_bytes;
            const NSUInteger xoff = (NSUInteger)ss->e0 * ff * sizeof(float);
            [enc setComputePipelineState:ps_down];
            [enc setBuffer:ss->buf offset:0 atIndex:0];
            [enc setBuffer:A->eh1 offset:xoff atIndex:1];
            [enc setBuffer:A->moe offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof(da) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(row_tgs_d, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            accum = 1;
        }
        return;
    }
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

static void ml_enc_shared_glu_and_gate(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                                       ml_layer *L, ml_act *A, bool conc) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd;
    const uint32_t sty = L->sg.type;
    const bool can_pair = L->sg.type == L->su.type &&
                          (sty == 8 || sty == 12 || sty == 13 || sty == 14) &&
                          (L->sg.n_in % 256 == 0) &&
                          C->mv_glu_pair != nil;
    if (can_pair) {
        id<MTLComputePipelineState> ps = (sty < ML_MAX_TYPE && C->mv_glu_pair_t[sty] != nil)
            ? C->mv_glu_pair_t[sty] : C->mv_glu_pair;
        [enc setComputePipelineState:ps];
        [enc setBuffer:L->sg.buf offset:L->sg.off atIndex:0];
        [enc setBuffer:L->su.buf offset:L->su.off atIndex:1];
        [enc setBuffer:A->mixed offset:0 atIndex:2];
        [enc setBuffer:A->h1 offset:0 atIndex:3];
        [enc setBytes:&L->sg.type length:sizeof(L->sg.type) atIndex:4];
        [enc setBytes:&L->sg.n_in length:sizeof(L->sg.n_in) atIndex:5];
        [enc setBytes:&L->sg.n_out length:sizeof(L->sg.n_out) atIndex:6];
        [enc setBytes:&L->sg.row_bytes length:sizeof(L->sg.row_bytes) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((L->sg.n_out + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        ml_mv_fast(C, enc, &L->sg, A->mixed, 0, A->h1, 0);
        ml_mv_fast(C, enc, &L->su, A->mixed, 0, A->h2, 0);
        ml_barrier(enc, conc);
        ml_un(enc, C->silumul, A->h1, A->h2, h->n_ff_shexp);
    }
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
}

static void ml_enc_shared_exp(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                              ml_layer *L, ml_act *A, bool conc) {
    ml_enc_shared_glu_and_gate(enc, C, L, A, conc);
    ml_barrier(enc, conc);
    ml_mv_fast(C, enc, &L->sd, A->h1, 0, A->out, 0);
}

static void ml_clear_cur_mix(ml_ctx *C) {
    if (C->cur_mix_cb != nil) {
        [C->cur_mix_cb waitUntilCompleted];
        if (C->cur_mix_cb.GPUEndTime > C->cur_mix_cb.GPUStartTime) {
            const double gm = C->cur_mix_cb.GPUEndTime - C->cur_mix_cb.GPUStartTime;
            C->prof_gpu_mix += gm;
            if (C->cur_mix_recr) C->prof_gpu_mix_recr += gm;
            else                 C->prof_gpu_mix_attn += gm;
        }
        C->prof_cbs_mix++;
        C->cur_mix_cb = nil;
    }
    C->cur_shared_done = false;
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
    if (W < h->n_expert_used) { ml_clear_cur_mix(C); return false; }   // deferred form is single-wave
    if (!use_store) { ml_clear_cur_mix(C); return false; }   // grouped form resolves slots from the store
    if (!ml_topk_ok(topk, h->n_expert_used, h->n_expert, L->il)) { ml_clear_cur_mix(C); return false; }
    const double tp0 = now_s();
    pd->P.n_plan = 0;
    if (use_store && !ml_cache_plan_build(L->store, L->il, topk, h->n_expert_used, &pd->P, true)) {
        ml_clear_cur_mix(C);
        return false;
    }
    const double tp1 = now_s();
    const bool shared_done = C->cur_shared_done;
    const bool conc = ml_concurrent_enabled();
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    if (use_store) ml_cache_encode_blits(L->store, &pd->P, cb);
    id<MTLComputeCommandEncoder> enc = ml_encoder(cb, conc);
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
            const ml_loc *l = &S->loc[(size_t)L->il * 256 + topk[i]];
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
                    ml_clear_cur_mix(C);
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
        if (conc && !shared_done && C->mvg_glu != nil && C->mvg_down != nil &&
            L->geom[0].type == L->geom[1].type &&
            ml_fuse_type_ok(L->geom[0].type) && ml_fuse_type_ok(L->geom[2].type) &&
            L->geom[0].n_in % 256 == 0 && L->geom[2].n_in % 256 == 0) {
            // Overlap routed GLU + shared GLU + shared gate, then routed down + shared down.
            const ml_mat *wg = &L->geom[0];
            const uint32_t row_tgs_g = (wg->n_out + 7u) / 8u;
            id<MTLComputePipelineState> ps_glu = (wg->type < ML_MAX_TYPE && C->mvg_glu_t[wg->type] != nil)
                ? C->mvg_glu_t[wg->type] : C->mvg_glu;
            for (uint32_t k = 0; k < 2; k++) {
                const ml_exp_subset *ss = &sub[k];
                if (ss->n == 0) continue;
                ml_group_glu_args ga;
                memset(&ga, 0, sizeof(ga));
                for (uint32_t e = 0; e < ss->n; e++) {
                    ga.off_g[e] = ss->off[0][e];
                    ga.off_u[e] = ss->off[1][e];
                }
                ga.type = wg->type; ga.n_in = wg->n_in; ga.n_out = wg->n_out;
                ga.n_exp = ss->n; ga.row_bytes = wg->row_bytes;
                const NSUInteger yoff = (NSUInteger)ss->e0 * h->n_ff_exp * sizeof(float);
                [enc setComputePipelineState:ps_glu];
                [enc setBuffer:ss->buf offset:0 atIndex:0];
                [enc setBuffer:A->mixed offset:0 atIndex:1];
                [enc setBuffer:A->eh1 offset:yoff atIndex:2];
                [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ss->n * row_tgs_g, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            ml_enc_shared_glu_and_gate(enc, C, L, A, true);
            ml_barrier(enc, true);
            const ml_mat *wd = &L->geom[2];
            const uint32_t row_tgs_d = (wd->n_out + 3u) / 4u;
            id<MTLComputePipelineState> ps_down = (wd->type < ML_MAX_TYPE && C->mvg_down_t[wd->type] != nil)
                ? C->mvg_down_t[wd->type] : C->mvg_down;
            uint32_t accum = 0;
            for (uint32_t k = 0; k < 2; k++) {
                const ml_exp_subset *ss = &sub[k];
                if (ss->n == 0) continue;
                ml_group_down_args da;
                memset(&da, 0, sizeof(da));
                for (uint32_t e = 0; e < ss->n; e++) {
                    da.off[e] = ss->off[2][e];
                    da.probs[e] = probs8[ss->e0 + e];
                }
                da.type = wd->type; da.n_in = wd->n_in; da.n_out = wd->n_out;
                da.n_exp = ss->n; da.accum = accum; da.row_bytes = wd->row_bytes;
                const NSUInteger xoff = (NSUInteger)ss->e0 * h->n_ff_exp * sizeof(float);
                [enc setComputePipelineState:ps_down];
                [enc setBuffer:ss->buf offset:0 atIndex:0];
                [enc setBuffer:A->eh1 offset:xoff atIndex:1];
                [enc setBuffer:A->moe offset:0 atIndex:2];
                [enc setBytes:&da length:sizeof(da) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(row_tgs_d, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                accum = 1;
            }
            ml_mv_fast(C, enc, &L->sd, A->h1, 0, A->out, 0);
            ml_barrier(enc, true);
        } else {
            ml_enc_experts_group(C, enc, L, A, sub, 2, probs8, h->n_expert_used);
            if (!shared_done) {
                ml_barrier(enc, conc);
                ml_enc_shared_exp(enc, C, L, A, conc);
            }
            ml_barrier(enc, conc);
        }
    }
    {
        [enc setComputePipelineState:C->axpgc];
        [enc setBuffer:A->moe offset:0 atIndex:0];
        [enc setBuffer:A->out offset:0 atIndex:1];
        [enc setBuffer:A->shared_gate offset:0 atIndex:2];
        [enc setBuffer:A->res offset:0 atIndex:3];
        [enc setBuffer:A->lo offset:(NSUInteger)h->n_hc_lr * sizeof(float) atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        [enc setBytes:&hc length:sizeof(hc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
    pd->cb = cb;
    pd->mix_cb = C->cur_mix_cb;
    pd->mix_is_recr = C->cur_mix_recr;
    pd->L = L;
    C->cur_mix_cb = nil;
    C->cur_shared_done = false;
    C->prof_plan += tp1 - tp0;
    C->prof_enc += now_s() - tp1;
    [cb commit];
    return true;
}

// Waits for a deferred FFN command buffer (usually already complete, because
// the caller waited on a later buffer) and commits its cache plan on the host.
static bool ml_ffn_end(ml_ctx *C, ml_ffn_pend *pd) {
    const double t0 = now_s();
    if (pd->mix_cb != nil) {
        [pd->mix_cb waitUntilCompleted];
        if (pd->mix_cb.GPUEndTime > pd->mix_cb.GPUStartTime) {
            const double gm = pd->mix_cb.GPUEndTime - pd->mix_cb.GPUStartTime;
            C->prof_gpu_mix += gm;
            if (pd->mix_is_recr) C->prof_gpu_mix_recr += gm;
            else                 C->prof_gpu_mix_attn += gm;
        }
        C->prof_cbs_mix++;
        pd->mix_cb = nil;
    }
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

// Host-side NEOX rope for the pooled indexer key (mirrors forward.c).
static void rope_host_one(float *x, uint32_t n_rot, uint32_t pos, float freq_base) {
    const uint32_t half = n_rot / 2;
    for (uint32_t p = 0; p < half; p++) {
        const float theta = (float)pos * powf(freq_base, -2.0f * (float)p / (float)n_rot);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[p], x1 = x[p + half];
        x[p]        = x0 * c - x1 * s;
        x[p + half] = x0 * s + x1 * c;
    }
}

// Min-heap comparator for QSA top-K selection: keeps the largest scores,
// breaking ties in favor of smaller block indices (exact match to linear scan).
typedef struct {
    float score;
    uint32_t idx;
} ml_qsa_item;

static inline bool ml_qsa_worse(ml_qsa_item a, ml_qsa_item b) {
    return a.score < b.score || (a.score == b.score && a.idx > b.idx);
}

static void ml_qsa_sift_down(ml_qsa_item *heap, uint32_t n, uint32_t i) {
    for (;;) {
        uint32_t l = 2 * i + 1, r = l + 1, w = i;
        if (l < n && ml_qsa_worse(heap[l], heap[w])) w = l;
        if (r < n && ml_qsa_worse(heap[r], heap[w])) w = r;
        if (w == i) break;
        ml_qsa_item tmp = heap[i]; heap[i] = heap[w]; heap[w] = tmp;
        i = w;
    }
}

// True when a full-attention layer can run 100% GPU-side in one command
// encoder (GPU QSA pool push + score + radix top-K + GQA Split-K FlashDecoding).
static bool ml_attn_can_gpu_fast(const ml_ctx *C, const ml_layer *L, const ml_act *A, uint32_t pos) {
    static int old_attn = -1;
    if (old_attn < 0) old_attn = getenv("SG_OLD_ATTN") != NULL;
    if (old_attn) return false;
    const sg_hparams *h = C->h;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    const uint32_t ratio = h->compress_ratio[L->il];
    if (hd != 256 || nkv == 0 || nh % nkv != 0 || (nh / nkv) > 8) return false;
    if (A->attn_part_ml == nil || A->attn_part_o == nil || A->n_sel_gpu == nil || A->sel_idx == nil) {
        return false;
    }
    if (ratio > 0) {
        if (A->idx_pool_gpu == nil || A->idx_raw_gpu == nil || A->pool_score_gpu == nil) return false;
        if ((pos / ratio) > A->pool_score_cap) return false;
    }
    return true;
}

// Encodes one full-attention token mixer + GPU QSA + GQA Split-K FlashDecoding
// + output projection + optional FFN prelude into a single compute encoder.
// Zero host readback and zero mid-layer command-buffer waits.
static bool ml_attn_encode_gpu_c(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                                 ml_layer *L, ml_act *A, uint32_t pos, bool ffn_pre,
                                 const ml_pf_dst *pf, bool conc) {
    const uint32_t ctx = C->ctx_len ? C->ctx_len : ML_CTX;
    if (pos >= ctx) return false;
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    uint32_t kv_dim = 0;
    const sg_kv_type kvt = ml_kv_eff(C);
    if (!ml_kv_dim(h, &kv_dim) || (kvt != SG_KV_F32 && !ml_q8_layout(h, kv_dim))) return false;
    const uint32_t n_q = nh * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    const float scale = 1.0f / sqrtf((float)hd);
    if (ratio == 0 && pos >= 4096) return false;
    const uint32_t max_sel = ctx < 4096 ? ctx : 4096;

    if (pf != NULL) {
        ml_vcopy(enc, C->vcopy, pf->B->res, (NSUInteger)pf->t * hcd * sizeof(float), A->res, 0, hcd);
    } else {
        ml_flush_res(enc, C, A, hcd);
    }
    ml_barrier(enc, conc);
    ml_hc_mix_c(enc, C, A->res, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, A, conc);
    ml_barrier(enc, conc);
    // 5-way concurrent input projections.
    ml_mv_fast(C, enc, &L->wq, A->mixed, 0, A->qfull, 0);
    ml_mv_fast(C, enc, &L->wk, A->mixed, 0, A->kn, 0);
    ml_mv_fast(C, enc, &L->wv, A->mixed, 0, A->vnew, 0);
    if (ratio > 0) {
        ml_mv_fast(C, enc, &L->wiq, A->mixed, 0, A->idx_q, 0);
        ml_mv_fast(C, enc, &L->wik, A->mixed, 0, A->idx_raw, 0);
    }
    ml_barrier(enc, conc);
    // Concurrent per-head norms + QSA pool push.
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
    if (ratio > 0) {
        const uint32_t nrot = h->n_rot;
        const float fb = h->rope_freq_base;
        const uint32_t commit_new = (pos % ratio == 0 && pos > 0 && pos > C->fill_kv) ? 1u : 0u;
        ml_rmsrows(enc, C->rms, A->idx_q, L->iq_norm, A->idx_q, idx_dim, h->indexer_n_head, h->eps);
        [enc setComputePipelineState:C->qsa_push];
        [enc setBuffer:A->idx_raw offset:0 atIndex:0];
        [enc setBuffer:L->ik_norm offset:0 atIndex:1];
        [enc setBuffer:A->idx_raw_gpu offset:0 atIndex:2];
        [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:3];
        [enc setBytes:&pos length:sizeof(pos) atIndex:4];
        [enc setBytes:&ratio length:sizeof(ratio) atIndex:5];
        [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:6];
        [enc setBytes:&nrot length:sizeof(nrot) atIndex:7];
        [enc setBytes:&fb length:sizeof(fb) atIndex:8];
        [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:9];
        [enc setBytes:&commit_new length:sizeof(commit_new) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_barrier(enc, conc);
    // Concurrent RoPE (q, k, iq) + V cache write.
    {
        const uint32_t nrot = h->n_rot;
        const float fb = h->rope_freq_base;
        [enc setComputePipelineState:C->rope];
        [enc setBuffer:A->qn offset:0 atIndex:0];
        [enc setBytes:&hd length:sizeof(hd) atIndex:1];
        [enc setBytes:&nrot length:sizeof(nrot) atIndex:2];
        [enc setBytes:&pos length:sizeof(pos) atIndex:3];
        [enc setBytes:&fb length:sizeof(fb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setBuffer:A->kn offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (ratio > 0) {
            [enc setBuffer:A->idx_q offset:0 atIndex:0];
            [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(h->indexer_n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    if (kvt != SG_KV_F32) {
        const uint32_t kv_blocks = kv_dim / 32;
        const uint32_t kvt_u = (uint32_t)kvt;
        [enc setComputePipelineState:C->kv_wq];
        [enc setBuffer:A->vnew offset:0 atIndex:0];
        [enc setBuffer:A->vv offset:0 atIndex:1];
        [enc setBytes:&pos length:sizeof(pos) atIndex:2];
        [enc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
        [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        ml_vcopy(enc, C->vcopy, A->vnew, 0, A->vv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
    }
    ml_barrier(enc, conc);
    // Concurrent K cache write + QSA pool scoring.
    if (kvt != SG_KV_F32) {
        const uint32_t kv_blocks = kv_dim / 32;
        const uint32_t kvt_u = (uint32_t)kvt;
        [enc setComputePipelineState:C->kv_wq];
        [enc setBuffer:A->kn offset:0 atIndex:0];
        [enc setBuffer:A->kv offset:0 atIndex:1];
        [enc setBytes:&pos length:sizeof(pos) atIndex:2];
        [enc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
        [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        ml_vcopy(enc, C->vcopy, A->kn, 0, A->kv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
    }
    if (ratio > 0) {
        const uint32_t qsa_block = pos / ratio;
        if (qsa_block > 0) {
            const uint32_t n_ih = h->indexer_n_head;
            const float inv_sq = 1.0f / sqrtf((float)idx_dim);
            [enc setComputePipelineState:C->qsa_sc];
            [enc setBuffer:A->idx_q offset:0 atIndex:0];
            [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:1];
            [enc setBuffer:A->pool_score_gpu offset:0 atIndex:2];
            [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:3];
            [enc setBytes:&n_ih length:sizeof(n_ih) atIndex:4];
            [enc setBytes:&qsa_block length:sizeof(qsa_block) atIndex:5];
            [enc setBytes:&inv_sq length:sizeof(inv_sq) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((qsa_block + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    ml_barrier(enc, conc);
    {
        const uint32_t top_k = h->indexer_top_k;
        [enc setComputePipelineState:C->qsa_topk];
        [enc setBuffer:(A->pool_score_gpu != nil ? A->pool_score_gpu : A->n_sel_gpu) offset:0 atIndex:0];
        [enc setBuffer:A->sel_idx offset:0 atIndex:1];
        [enc setBuffer:A->n_sel_gpu offset:0 atIndex:2];
        [enc setBytes:&pos length:sizeof(pos) atIndex:3];
        [enc setBytes:&ratio length:sizeof(ratio) atIndex:4];
        [enc setBytes:&top_k length:sizeof(top_k) atIndex:5];
        [enc setBytes:&max_sel length:sizeof(max_sel) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_barrier(enc, conc);
    // ---- GQA Split-K FlashDecoding + log-sum-exp reduction ----
    {
        const uint32_t est_sel = ratio > 0
            ? (pos + 1 < h->indexer_top_k + ratio ? pos + 1 : h->indexer_top_k + ratio)
            : (pos + 1);
        uint32_t n_splits = (est_sel + 63) / 64;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > 32) n_splits = 32;
        const uint32_t kvt_u = (uint32_t)kvt;
        [enc setComputePipelineState:C->attn_gqa_kv];
        [enc setBuffer:A->qn offset:0 atIndex:0];
        [enc setBuffer:A->kv offset:0 atIndex:1];
        [enc setBuffer:A->vv offset:0 atIndex:2];
        [enc setBuffer:A->sel_idx offset:0 atIndex:3];
        [enc setBuffer:A->n_sel_gpu offset:0 atIndex:4];
        [enc setBuffer:A->attn_part_ml offset:0 atIndex:5];
        [enc setBuffer:A->attn_part_o offset:0 atIndex:6];
        [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
        [enc setBytes:&nkv length:sizeof(nkv) atIndex:8];
        [enc setBytes:&nh length:sizeof(nh) atIndex:9];
        [enc setBytes:&scale length:sizeof(scale) atIndex:10];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
        [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(nkv * n_splits, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_barrier(enc, conc);
        [enc setComputePipelineState:C->attn_red];
        [enc setBuffer:A->attn_part_ml offset:0 atIndex:0];
        [enc setBuffer:A->attn_part_o offset:0 atIndex:1];
        [enc setBuffer:A->aout offset:0 atIndex:2];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_barrier(enc, conc);
    {
        [enc setComputePipelineState:C->mulsig];
        [enc setBuffer:A->aout offset:0 atIndex:0];
        [enc setBuffer:A->gatev offset:0 atIndex:1];
        [enc setBuffer:A->aout offset:0 atIndex:2];
        [enc setBytes:&n_q length:sizeof(n_q) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_q + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_barrier(enc, conc);
    ml_mv_fast(C, enc, &L->wo, A->aout, 0, A->out, 0);
    ml_barrier(enc, conc);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->lo, (NSUInteger)h->n_hc_lr * sizeof(float), n, hc);
    ml_barrier(enc, conc);
    if (ffn_pre) ml_ffn_pre_c(enc, C, L, A, conc);
    if (pf != NULL) {
        ml_barrier(enc, conc);
        const uint32_t k = h->n_expert_used;
        ml_vcopy(enc, C->vcopy, A->res, 0, pf->B->res, (NSUInteger)pf->t * hcd * sizeof(float), hcd);
        ml_vcopy(enc, C->vcopy, A->mixed, 0, pf->B->mixed, (NSUInteger)pf->t * n * sizeof(float), n);
        ml_vcopy(enc, C->vcopy, A->lo, (NSUInteger)h->n_hc_lr * sizeof(float),
                 pf->B->inject, (NSUInteger)pf->t * hc * sizeof(float), hc);
        ml_vcopy(enc, C->vcopy, A->topk_i, 0, pf->B->topk_i,
                 (NSUInteger)pf->t * k * sizeof(uint32_t), k);
        ml_vcopy(enc, C->vcopy, A->topk_p, 0, pf->B->topk_p,
                 (NSUInteger)pf->t * k * sizeof(float), k);
    }
    return true;
}

static bool ml_attn_encode_gpu(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                               ml_layer *L, ml_act *A, uint32_t pos, bool ffn_pre,
                               const ml_pf_dst *pf) {
    return ml_attn_encode_gpu_c(enc, C, L, A, pos, ffn_pre, pf, false);
}

// Full-attention token mixer (mirrors sg_attn_layer): uses single-CB GPU QSA +
// GQA Split-K FlashDecoding when available, falling back to host QSA otherwise.
static bool ml_attn(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t pos, bool ffn_pre,
                    const ml_pf_dst *pf) {
    if (ml_attn_can_gpu_fast(C, L, A, pos)) {
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const bool ok = ml_attn_encode_gpu(enc, C, L, A, pos, ffn_pre, pf);
        [enc endEncoding];
        if (!ok) return false;
        [cb commit];
        ml_drain_pend(C);
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return false;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            C->prof_gpu_mix += cb.GPUEndTime - cb.GPUStartTime;
            C->prof_gpu_mix_attn += cb.GPUEndTime - cb.GPUStartTime;
        }
        C->prof_cbs_mix++;
        return true;
    }
    const uint32_t ctx = C->ctx_len ? C->ctx_len : ML_CTX;
    if (pos >= ctx) return false;
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    uint32_t kv_dim = 0;
    const sg_kv_type kvt = ml_kv_eff(C);
    if (!ml_kv_dim(h, &kv_dim) || (kvt != SG_KV_F32 && !ml_q8_layout(h, kv_dim))) {
        fprintf(stderr, "ml_attn: layer %u has unsupported KV layout (hd=%u nkv=%u kv=%s)\n",
                L->il, hd, nkv, ml_kv_type_name(kvt));
        return false;
    }
    const uint32_t n_q = nh * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t ratio = h->compress_ratio[L->il];
    const float scale = 1.0f / sqrtf((float)hd);
    if (ratio > 0 && (idx_dim == 0 || idx_dim > 512 || h->n_rot > idx_dim)) {
        fprintf(stderr, "ml_attn: layer %u has unsupported indexer shape "
                        "idx_dim=%u n_rot=%u (need 1..512 and n_rot<=idx_dim)\n",
                L->il, idx_dim, h->n_rot);
        return false;
    }
    // ratio==0 is full attention, not a sliding window. The attention kernels
    // have a 4096-key selection limit; fail explicitly rather than dropping
    // older keys after that limit.
    if (ratio == 0 && pos >= 4096) {
        fprintf(stderr, "ml_attn: layer %u full attention exceeds the 4096-key limit at pos %u\n",
                L->il, pos);
        return false;
    }

    // If a new pooled QSA block is completed at this position and we are using
    // the GPU FP16 pool, compute it BEFORE CB #1 so qsa_pool_write_f16 and
    // qsa_pool_score both execute inside CB #1 with zero extra synchronization.
    const bool use_gpu_qsa = ratio > 0 && A->idx_pool_gpu != nil &&
                             A->pool_score_gpu != nil && A->idx_pool_stage != nil &&
                             (pos / ratio) <= A->pool_score_cap;
    const uint32_t qsa_block = ratio > 0 ? pos / ratio : 0;
    const bool qsa_commit_new = ratio > 0 && pos % ratio == 0 && pos > 0 && pos > C->fill_kv;
    if (use_gpu_qsa && qsa_commit_new) {
        float acc[512];
        memset(acc, 0, (size_t)idx_dim * sizeof(float));
        for (uint32_t i = 0; i < ratio; i++) {
            sg_add(acc, A->idx_raw_h + (size_t)i * idx_dim, idx_dim);
        }
        sg_scale(acc, 1.0f / (float)ratio, idx_dim);
        sg_rmsnorm(acc, acc, (const float *)[L->ik_norm contents], idx_dim, h->eps);
        rope_host_one(acc, h->n_rot, pos - ratio, h->rope_freq_base);
        memcpy([A->idx_pool_stage contents], acc, (size_t)idx_dim * sizeof(float));
    }

    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    if (use_gpu_qsa && qsa_commit_new) {
        const uint32_t bidx = qsa_block - 1;
        const uint32_t nt = idx_dim < 256 ? idx_dim : 256;
        [enc setComputePipelineState:C->qsa_wr];
        [enc setBuffer:A->idx_pool_stage offset:0 atIndex:0];
        [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:1];
        [enc setBytes:&bidx length:sizeof(bidx) atIndex:2];
        [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
    }

    if (pf != NULL) {
        ml_vcopy(enc, C->vcopy, pf->B->res, (NSUInteger)pf->t * hcd * sizeof(float), A->res, 0, hcd);
    } else {
        ml_flush_res(enc, C, A, hcd);
    }
    ml_hc_mix(enc, C, A->res, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, A);
    ml_mv_fast(C, enc, &L->wq, A->mixed, 0, A->qfull, 0);
    ml_mv_fast(C, enc, &L->wk, A->mixed, 0, A->kn, 0);
    ml_mv_fast(C, enc, &L->wv, A->mixed, 0, A->vnew, 0);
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
        [enc setBytes:&pos length:sizeof(pos) atIndex:3];
        [enc setBytes:&fb length:sizeof(fb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setBuffer:A->kn offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    // Append new K/V directly into Private VRAM cache on the GPU.
    if (kvt != SG_KV_F32) {
        const uint32_t kv_blocks = kv_dim / 32;
        const uint32_t kvt_u = (uint32_t)kvt;
        [enc setComputePipelineState:C->kv_wq];
        [enc setBuffer:A->kn offset:0 atIndex:0];
        [enc setBuffer:A->kv offset:0 atIndex:1];
        [enc setBytes:&pos length:sizeof(pos) atIndex:2];
        [enc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
        [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setBuffer:A->vnew offset:0 atIndex:0];
        [enc setBuffer:A->vv offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        ml_vcopy(enc, C->vcopy, A->kn, 0, A->kv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
        ml_vcopy(enc, C->vcopy, A->vnew, 0, A->vv, (NSUInteger)pos * kv_dim * sizeof(float), kv_dim);
    }
    if (ratio > 0) {
        ml_mv_fast(C, enc, &L->wiq, A->mixed, 0, A->idx_q, 0);
        ml_mv_fast(C, enc, &L->wik, A->mixed, 0, A->idx_raw, 0);
        ml_rmsrows(enc, C->rms, A->idx_q, L->iq_norm, A->idx_q, idx_dim, h->indexer_n_head, h->eps);
        const uint32_t nrot = h->n_rot;
        const float fb = h->rope_freq_base;
        [enc setComputePipelineState:C->rope];
        [enc setBuffer:A->idx_q offset:0 atIndex:0];
        [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:1];
        [enc setBytes:&nrot length:sizeof(nrot) atIndex:2];
        [enc setBytes:&pos length:sizeof(pos) atIndex:3];
        [enc setBytes:&fb length:sizeof(fb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(h->indexer_n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (use_gpu_qsa && qsa_block > 0) {
            const uint32_t n_ih = h->indexer_n_head;
            const float inv_sq = 1.0f / sqrtf((float)idx_dim);
            [enc setComputePipelineState:C->qsa_sc];
            [enc setBuffer:A->idx_q offset:0 atIndex:0];
            [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:1];
            [enc setBuffer:A->pool_score_gpu offset:0 atIndex:2];
            [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:3];
            [enc setBytes:&n_ih length:sizeof(n_ih) atIndex:4];
            [enc setBytes:&qsa_block length:sizeof(qsa_block) atIndex:5];
            [enc setBytes:&inv_sq length:sizeof(inv_sq) atIndex:6];
            // 8 simdgroups (256 threads) per threadgroup, 1 simdgroup per pooled block
            [enc dispatchThreadgroups:MTLSizeMake((qsa_block + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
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

    // ---- host: O(N log K) QSA selection using ratio-slot raw key ring ----
    uint32_t *sel_idx = (uint32_t *)[A->sel_idx contents];
    uint32_t n_sel = 0;
    const uint32_t max_sel = ctx < 4096 ? ctx : 4096;
    if (ratio > 0) {
        const uint32_t block = qsa_block;
        if (!use_gpu_qsa &&
            (A->idx_pool_h == NULL || A->idx_raw_h == NULL || A->sel_idx == nil)) {
            fprintf(stderr, "ml_attn: GPU QSA unavailable and host fallback is not allocated\n");
            return false;
        }
        // Host-fallback path (ml_layer_test / ml_wave_test where idx_pool_gpu == nil).
        if (!use_gpu_qsa && qsa_commit_new) {
            float acc[512];
            memset(acc, 0, (size_t)idx_dim * sizeof(float));
            for (uint32_t i = 0; i < ratio; i++) {
                sg_add(acc, A->idx_raw_h + (size_t)i * idx_dim, idx_dim);
            }
            sg_scale(acc, 1.0f / (float)ratio, idx_dim);
            sg_rmsnorm(acc, acc, (const float *)[L->ik_norm contents], idx_dim, h->eps);
            rope_host_one(acc, h->n_rot, pos - ratio, h->rope_freq_base);
            memcpy(A->idx_pool_h + (size_t)(block - 1) * idx_dim, acc, (size_t)idx_dim * sizeof(float));
        }
        memcpy(A->idx_raw_h + (size_t)(pos % ratio) * idx_dim, [A->idx_raw contents],
               (size_t)idx_dim * sizeof(float));

        const uint32_t n_pool = block;
        uint32_t tail_start = block * ratio;
        const uint32_t tail_min = pos + 1 > max_sel ? pos + 1 - max_sel : 0;
        if (tail_start < tail_min) tail_start = tail_min;
        const uint32_t recent = pos - tail_start + 1;
        const uint32_t old_budget = max_sel - recent;
        uint32_t n_top = h->indexer_top_k / ratio;
        if (n_top > n_pool) n_top = n_pool;
        if (n_top > old_budget / ratio) n_top = old_budget / ratio;

        if (n_top > 0) {
            ml_qsa_item heap[4096];
            uint32_t hsz = 0;
            if (use_gpu_qsa) {
                const float *scores = (const float *)[A->pool_score_gpu contents];
                for (uint32_t p = 0; p < n_pool; p++) {
                    const ml_qsa_item cur = { scores[p], p };
                    if (hsz < n_top) {
                        heap[hsz++] = cur;
                        if (hsz == n_top) {
                            for (int32_t i = (int32_t)(hsz / 2) - 1; i >= 0; i--) {
                                ml_qsa_sift_down(heap, hsz, (uint32_t)i);
                            }
                        }
                    } else if (ml_qsa_worse(heap[0], cur)) {
                        heap[0] = cur;
                        ml_qsa_sift_down(heap, hsz, 0);
                    }
                }
            } else {
                const float *iq = (const float *)[A->idx_q contents];
                const float inv_sq = 1.0f / sqrtf((float)idx_dim);
                const uint32_t n_ih = h->indexer_n_head;
                for (uint32_t p = 0; p < n_pool; p++) {
                    const float *pk = A->idx_pool_h + (size_t)p * idx_dim;
                    float s = 0.0f;
                    for (uint32_t hh = 0; hh < n_ih; hh++) {
                        const float d = sg_dot(iq + (size_t)hh * idx_dim, pk, idx_dim);
                        if (d > 0.0f) s += d;
                    }
                    const ml_qsa_item cur = { s * inv_sq, p };
                    if (hsz < n_top) {
                        heap[hsz++] = cur;
                        if (hsz == n_top) {
                            for (int32_t i = (int32_t)(hsz / 2) - 1; i >= 0; i--) {
                                ml_qsa_sift_down(heap, hsz, (uint32_t)i);
                            }
                        }
                    } else if (ml_qsa_worse(heap[0], cur)) {
                        heap[0] = cur;
                        ml_qsa_sift_down(heap, hsz, 0);
                    }
                }
            }
            // Sort selected block indices ascending so sel_idx is strictly
            // increasing just like the full bitset scan.
            uint32_t sel_b[4096];
            for (uint32_t i = 0; i < hsz; i++) sel_b[i] = heap[i].idx;
            for (uint32_t gap = hsz / 2; gap > 0; gap /= 2) {
                for (uint32_t i = gap; i < hsz; i++) {
                    const uint32_t v = sel_b[i];
                    uint32_t j = i;
                    while (j >= gap && sel_b[j - gap] > v) {
                        sel_b[j] = sel_b[j - gap];
                        j -= gap;
                    }
                    sel_b[j] = v;
                }
            }
            for (uint32_t i = 0; i < hsz; i++) {
                const uint32_t base = sel_b[i] * ratio;
                for (uint32_t c = 0; c < ratio; c++) sel_idx[n_sel++] = base + c;
            }
        }
        for (uint32_t j = tail_start; j <= pos; j++) sel_idx[n_sel++] = j;
    } else {
        // The guard above keeps ratio==0 full attention within the kernel
        // limit, so every position from 0 through pos is selected.
        for (uint32_t j = 0; j <= pos; j++) sel_idx[n_sel++] = j;
    }

    // ---- attention over the selected keys, gate, output projection ----
    cb = [C->queue commandBuffer];
    enc = [cb computeCommandEncoder];
    {
        if (kvt == SG_KV_F32) {
            [enc setComputePipelineState:C->attn];
        } else {
            const uint32_t kvt_u = (uint32_t)kvt;
            [enc setComputePipelineState:C->attn_sel_kv];
            [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:11];
        }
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
    ml_mv_fast(C, enc, &L->wo, A->aout, 0, A->out, 0);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->lo, (NSUInteger)h->n_hc_lr * sizeof(float), n, hc);
    if (ffn_pre) ml_ffn_pre(enc, C, L, A);
    if (pf != NULL) {
        const uint32_t k = h->n_expert_used;
        ml_vcopy(enc, C->vcopy, A->res, 0, pf->B->res, (NSUInteger)pf->t * hcd * sizeof(float), hcd);
        ml_vcopy(enc, C->vcopy, A->mixed, 0, pf->B->mixed, (NSUInteger)pf->t * n * sizeof(float), n);
        ml_vcopy(enc, C->vcopy, A->lo, (NSUInteger)h->n_hc_lr * sizeof(float),
                 pf->B->inject, (NSUInteger)pf->t * hc * sizeof(float), hc);
        ml_vcopy(enc, C->vcopy, A->topk_i, 0, pf->B->topk_i,
                 (NSUInteger)pf->t * k * sizeof(uint32_t), k);
        ml_vcopy(enc, C->vcopy, A->topk_p, 0, pf->B->topk_p,
                 (NSUInteger)pf->t * k * sizeof(float), k);
    }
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
static bool ml_mix_ssm_encode_c(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L,
                                ml_act *A, uint32_t token, int64_t *prev_tok, bool ffn_pre,
                                const ml_pf_dst *pf, bool conc) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank, n_k = h->ssm_n_group;
    const uint32_t key_dim = h->ssm_d_key, conv_dim = h->ssm_conv_dim;

    if (pf != NULL) {
        ml_vcopy(enc, C->vcopy, pf->B->res, (NSUInteger)pf->t * hcd * sizeof(float), A->res, 0, hcd);
    } else {
        ml_flush_res(enc, C, A, hcd);
    }
    ml_barrier(enc, conc);

    // PLE runs before the token-mixer mix and writes into res
    if (h->has_ple && L->il == h->ple_layer) {
        if (!ml_ple(enc, C, L, A, token, prev_tok)) return false;
        ml_barrier(enc, conc);
    }

    // ---- HC attn mix ----
    ml_hc_mix_c(enc, C, A->res, L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di, A, conc);
    ml_barrier(enc, conc);

    // ---- SSM token mixer (qkv & ba concurrent, then ssmgd & conv concurrent) ----
    ml_mv_fast(C, enc, &L->qkv, A->mixed, 0, A->qkvz, 0);
    ml_mv_fast(C, enc, &L->ba, A->mixed, 0, A->ba, 0);
    ml_barrier(enc, conc);
    {
        [enc setComputePipelineState:C->ssmgd];
        [enc setBuffer:A->ba offset:0 atIndex:0];
        [enc setBuffer:L->dt_b offset:0 atIndex:1];
        [enc setBuffer:L->ssm_a offset:0 atIndex:2];
        [enc setBuffer:A->decay offset:0 atIndex:3];
        [enc setBuffer:A->beta offset:0 atIndex:4];
        [enc setBytes:&n_v length:sizeof(n_v) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_v + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_conv(enc, C->convs, A->qkvz, L->conv_w, A->conv_state, A->conv, conv_dim, 4, 1);
    ml_barrier(enc, conc);
    {
        const float eps = h->eps;
        [enc setComputePipelineState:C->l2n];
        [enc setBuffer:A->conv offset:0 atIndex:0];
        [enc setBuffer:A->conv offset:0 atIndex:1];
        [enc setBytes:&head length:sizeof(head) atIndex:2];
        [enc setBytes:&eps length:sizeof(eps) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2 * n_k, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_barrier(enc, conc);
    ml_gdn(enc, C, A->ssm_state,
           A->conv, (NSUInteger)key_dim * sizeof(float),
           A->conv, 0,
           A->conv, (NSUInteger)2 * key_dim * sizeof(float),
           A->decay, A->beta, A->attn, head, n_k, 1.0f / sqrtf((float)head), n_v);
    ml_barrier(enc, conc);
    {
        [enc setComputePipelineState:C->rmsms];
        [enc setBuffer:A->attn offset:0 atIndex:0];
        [enc setBuffer:L->ssm_norm offset:0 atIndex:1];
        [enc setBuffer:A->qkvz offset:(NSUInteger)conv_dim * sizeof(float) atIndex:2];
        [enc setBuffer:A->normed offset:0 atIndex:3];
        [enc setBytes:&head length:sizeof(head) atIndex:4];
        [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    ml_barrier(enc, conc);
    ml_mv_fast(C, enc, &L->ssm_out, A->normed, 0, A->out, 0);
    ml_barrier(enc, conc);
    ml_hccomb(enc, C->hccomb, A->res, A->out, A->lo, (NSUInteger)h->n_hc_lr * sizeof(float), n, hc);
    ml_barrier(enc, conc);
    if (ffn_pre) ml_ffn_pre_c(enc, C, L, A, conc);
    if (pf != NULL) {
        ml_barrier(enc, conc);
        const uint32_t k = h->n_expert_used;
        ml_vcopy(enc, C->vcopy, A->res, 0, pf->B->res, (NSUInteger)pf->t * hcd * sizeof(float), hcd);
        ml_vcopy(enc, C->vcopy, A->mixed, 0, pf->B->mixed, (NSUInteger)pf->t * n * sizeof(float), n);
        ml_vcopy(enc, C->vcopy, A->lo, (NSUInteger)h->n_hc_lr * sizeof(float),
                 pf->B->inject, (NSUInteger)pf->t * hc * sizeof(float), hc);
        ml_vcopy(enc, C->vcopy, A->topk_i, 0, pf->B->topk_i,
                 (NSUInteger)pf->t * k * sizeof(uint32_t), k);
        ml_vcopy(enc, C->vcopy, A->topk_p, 0, pf->B->topk_p,
                 (NSUInteger)pf->t * k * sizeof(float), k);
    }
    return true;
}

static bool ml_mix_ssm_encode(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_layer *L,
                              ml_act *A, uint32_t token, int64_t *prev_tok, bool ffn_pre,
                              const ml_pf_dst *pf) {
    return ml_mix_ssm_encode_c(enc, C, L, A, token, prev_tok, ffn_pre, pf, false);
}

// Token mixer of one position (attention or SSM including PLE). Updates A->res.
// Snapshots the post-mixer residual into res_attn_snap when non-NULL.
static bool ml_mix(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t token, uint32_t pos,
                   int64_t *prev_tok, float *res_attn_snap, bool ffn_pre,
                   const ml_pf_dst *pf) {
    const sg_hparams *h = C->h;
    const uint32_t hcd = h->n_embd_out;
    const bool is_ple = h->has_ple && L->il == h->ple_layer;
    const bool use_conc = !is_ple && ml_concurrent_enabled();
    const bool use_early = ffn_pre && pf == NULL && res_attn_snap == NULL &&
                           C->ev_topk != nil && ml_early_topk_enabled() &&
                           (L->is_recr || ml_attn_can_gpu_fast(C, L, A, pos));

    if (use_early) {
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = ml_encoder(cb, use_conc);
        const bool ok = L->is_recr
            ? ml_mix_ssm_encode_c(enc, C, L, A, token, prev_tok, true, NULL, use_conc)
            : ml_attn_encode_gpu_c(enc, C, L, A, pos, true, NULL, use_conc);
        [enc endEncoding];
        if (!ok) {
            [cb commit];
            [cb waitUntilCompleted];
            return false;
        }
        const uint64_t seq = ++C->ev_topk_seq;
        [cb encodeSignalEvent:C->ev_topk value:seq];
        id<MTLComputeCommandEncoder> enc2 = ml_encoder(cb, use_conc);
        ml_enc_shared_exp(enc2, C, L, A, use_conc);
        [enc2 endEncoding];
        [cb commit];
        ml_drain_pend(C);
        while (C->ev_topk.signaledValue < seq) {
            if (cb.status >= MTLCommandBufferStatusCompleted) break;
            sched_yield();
        }
        if (cb.status == MTLCommandBufferStatusError) return false;
        C->cur_mix_cb = cb;
        C->cur_mix_recr = L->is_recr;
        C->cur_shared_done = true;
        return true;
    }

    if (!L->is_recr) {
        if (is_ple) return false;   // PLE sits on an SSM layer
        if (!ml_attn(C, L, A, pos, ffn_pre, pf)) return false;
    } else {
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = ml_encoder(cb, use_conc);
        if (!ml_mix_ssm_encode_c(enc, C, L, A, token, prev_tok, ffn_pre, pf, use_conc)) {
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
        ml_get_res(C, A, res_attn_snap, hcd);
    }
    return true;
}

// One position of one layer on Metal: token mixer then FFN/MoE.
static bool ml_step(ml_ctx *C, ml_layer *L, ml_act *A, uint32_t token, uint32_t pos,
                    int64_t *prev_tok, float *res_attn_snap) {
    const double t_mix = now_s();
    if (!ml_mix(C, L, A, token, pos, prev_tok, res_attn_snap, true, NULL)) return false;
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
    float *got_ffn = malloc((size_t)hcd * sizeof(float));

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
        ml_zero_buf(&C, A.conv_state);
        ml_zero_buf(&C, A.ssm_state);
        ml_zero_buf(&C, A.ple_hist);
        memset(A.sel, 0, ML_CTX);
        memset(A.idx_raw_h, 0, (size_t)ML_CTX * h->indexer_head_size * sizeof(float));
        memset(A.idx_pool_h, 0, ((size_t)ML_CTX + 8) * h->indexer_head_size * sizeof(float));
        ml_zero_buf(&C, A.kv);
        ml_zero_buf(&C, A.vv);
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
            ml_set_res(&A, res_host, hcd);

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
            ml_get_res(&C, &A, got_ffn, hcd);
            ml_diff_acc(&da, ra_host, snap, hcd);
            ml_diff_acc(&df, rf_host, got_ffn, hcd);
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

    free(embd); free(res_host); free(ra_host); free(rf_host); free(snap); free(got_ffn);
    free(A.sel); free(A.idx_raw_h); free(A.idx_pool_h); free(A.pool_score_h);
    sg_forward_free(fw);
    return failures;
}

// ---- M6 expert store -------------------------------------------------------
// Holds the M6 budget at once (VRAM slabs + wired no-copy host pool), places
// every (layer, expert) record by size class, and loads them from the GGUF.
// Forward map loc[layer][expert], reverse map owner[class][slot], so a later
// eviction updates both sides in O(1).

static bool ml_parallel_copy(const ml_store *S) {
    if (S != NULL && S->parallel_override >= 0) {
        return S->parallel_override != 0;
    }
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
    const ml_loc *l = &S->loc[(size_t)L->il * 256 + e];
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
    uint16_t *f = &S->freq[(size_t)il * 256 + e];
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
        ml_loc *l = &S->loc[(size_t)il * 256 + e];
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
        ml_loc *l = &S->loc[(size_t)il * 256 + e];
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
        int32_t free_slot = -1;
        for (uint32_t i = 0; i < span; i++) {
            if (S->slots[c][i].valid) continue;
            bool used = false;
            for (uint32_t k = 0; k < n_taken; k++) if (taken[k] == i) used = true;
            if (!used) { free_slot = (int32_t)i; break; }
        }
        int32_t victim = -1;
        uint64_t best = UINT64_MAX;
        uint32_t best_f = UINT32_MAX;
        for (uint32_t i = 0; i < span; i++) {
            const ml_slot *sl = &S->slots[c][i];
            if (!sl->valid || sl->pinned) continue;
            bool used = false;
            for (uint32_t k = 0; k < n_taken; k++) if (taken[k] == i) used = true;
            if (used) continue;
            const uint32_t f = cold ? ml_freq_of(S, sl->own) : 0;
            if (f < best_f || (f == best_f && sl->use_gen < best)) {
                best_f = f;
                best = sl->use_gen;
                victim = (int32_t)i;
            }
        }
        const uint32_t fe = cold ? S->freq[(size_t)il * 256 + e] : 0;
        if (cold && victim >= 0 && P->n_cold < ML_CACHE_BATCH &&
            (fe < S->admit_min || fe <= best_f)) {
            // seen fewer than admit_min times in the window, or not hotter
            // than the coldest resident: run it from host memory. Without the
            // minimum, decayed residents (count 0) let every one-off miss in.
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
    const uint64_t bounce_stride = S->max_slot_bytes;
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
            const ml_loc *l = &S->loc[(size_t)P->il * 256 + e];
            src[b] = ml_host_ptr(S, l->host_off);
        }
        if (ml_parallel_copy(S) && n_src > 1) {
            const uint8_t *const *srcp = src;   // blocks cannot capture arrays
            dispatch_apply(n_src, DISPATCH_APPLY_AUTO, ^(size_t b) {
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
    const uint64_t bounce_stride = S->max_slot_bytes;
    // Victim writebacks first, in parallel: each goes bounce slot b -> the
    // incoming record's host hole, all distinct (victims are unique per plan).
    {
        uint8_t *dst[ML_CACHE_BATCH];
        uint32_t idx[ML_CACHE_BATCH], nw = 0;
        for (uint32_t b = 0; b < P->n_plan; b++) {
            if (P->plan[b].victim < 0) continue;
            const ml_loc *l = &S->loc[(size_t)P->il * 256 + P->plan[b].expert];
            dst[nw] = ml_host_ptr(S, l->host_off);
            idx[nw++] = b;
        }
        const uint8_t *bounce = (const uint8_t *)[S->bounce contents];
        if (ml_parallel_copy(S) && nw > 1) {
            uint8_t *const *dstp = dst;          // blocks cannot capture arrays
            const uint32_t *idxp = idx;
            dispatch_apply(nw, DISPATCH_APPLY_AUTO, ^(size_t i) {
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
        ml_loc *l = &S->loc[(size_t)P->il * 256 + e];
        S->gen++;
        S->misses++;
        S->miss_cls[c]++;
        S->bytes_h2d += rec;
        S->h2d_cls[c] += rec;
        if (P->plan[b].victim >= 0) {
            ml_slot *vs = &S->slots[c][P->plan[b].victim];
            const ml_owner old = vs->own;
            ml_loc *vl = &S->loc[(size_t)old.layer * 256 + old.expert];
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
    const ml_loc *l = &S->loc[(size_t)il * 256 + e];
    S->slots[l->cls][l->slot].pinned = true;
}

static void ml_cache_unpin(ml_store *S, uint32_t il, uint32_t e) {
    const ml_loc *l = &S->loc[(size_t)il * 256 + e];
    S->slots[l->cls][l->slot].pinned = false;
}

// ---- M8 grouped prefill ----------------------------------------------------
// A ubatch keeps per-token FFN intermediates in one place so a layer can route
// all its tokens together: an expert is fetched once and its projections run
// over the tokens that chose it with matvec_multi. Token mixers still run one
// token at a time until the batched mixer lands; the experts are the streamed
// part, so grouping them is what matters for PCIe.
static bool ml_batch_init(ml_ctx *C, ml_batch *B) {
    const sg_hparams *h = C->h;
    id<MTLDevice> dev = C->dev;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    const uint32_t items = ML_UB * k;
    memset(B, 0, sizeof(*B));
    B->res       = ml_alloc_act(C, (size_t)ML_UB * hcd);
    B->res_stage = ml_alloc(dev, (size_t)ML_MIX_CHUNK * hcd);
    B->mixed     = ml_alloc_act(C, (size_t)ML_UB * n);
    B->moe       = ml_alloc_act(C, (size_t)ML_UB * n);
    B->inject    = ml_alloc_act(C, (size_t)ML_UB * hc);
    B->topk_i    = ml_alloc_bytes(dev, (size_t)items * sizeof(uint32_t));
    B->topk_p    = ml_alloc(dev, (size_t)items);
    B->gx        = ml_alloc_act(C, (size_t)ML_EXP_CHUNK * n);
    B->h1        = ml_alloc_act(C, (size_t)ML_EXP_CHUNK * h->n_ff_exp);
    B->h2        = ml_alloc_act(C, (size_t)ML_EXP_CHUNK * h->n_ff_exp);
    B->out       = ml_alloc_act(C, (size_t)ML_EXP_CHUNK * n);
    B->so        = ml_alloc_act(C, (size_t)ML_SH_CHUNK * h->n_ff_shexp);
    B->su        = ml_alloc_act(C, (size_t)ML_SH_CHUNK * h->n_ff_shexp);
    B->sd        = ml_alloc_act(C, (size_t)ML_SH_CHUNK * n);
    B->tok_idx   = ml_alloc_bytes(dev, (size_t)items * sizeof(uint32_t));
    B->weights   = ml_alloc(dev, (size_t)items);
    B->preg      = ml_alloc_act(C, (size_t)ML_UB);
    const uint32_t lr = h->n_hc_lr, conv_dim = h->ssm_conv_dim, value_dim = h->ssm_d_value;
    const uint32_t n_v = h->ssm_dt_rank, hd = h->n_embd_head_k, nh = h->n_head;
    uint32_t kv_dim = 0;
    ml_kv_dim(h, &kv_dim);
    if (kv_dim == 0) kv_dim = 1;
    const uint32_t idx_dim = h->indexer_head_size ? h->indexer_head_size : 1;
    const uint32_t n_ih = h->indexer_n_head ? h->indexer_n_head : 1;
    B->mix_xn     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * hcd);
    B->mix_gate   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * hcd);
    B->mix_di     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * (lr + hc));
    B->mix_lo     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * lr);
    B->mix_inj    = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * hc);
    B->mix_mixed  = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * n);
    B->mix_out    = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * n);
    B->mix_logits = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * h->n_expert);
    B->mix_qkvz   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * (conv_dim + value_dim));
    B->mix_ba     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * 2 * n_v);
    B->mix_decay  = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * n_v);
    B->mix_beta   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * n_v);
    B->mix_conv   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * conv_dim);
    B->mix_attn   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * value_dim);
    B->mix_normed = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * value_dim);
    B->mix_qfull  = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * nh * 2 * hd);
    B->mix_qn     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * nh * hd);
    B->mix_gatev  = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * nh * hd);
    B->mix_aout   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * nh * hd);
    B->mix_kn     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * kv_dim);
    B->mix_vnew   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * kv_dim);
    B->mix_iq     = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * n_ih * idx_dim);
    B->mix_iraw   = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * idx_dim);
    const uint32_t pn = h->ple_n_heads * h->ple_head_dim;
    B->mix_ple_emb   = ml_alloc(dev, (size_t)ML_MIX_CHUNK * (pn ? pn : 1));
    B->mix_ple_gated = ml_alloc_act(C, (size_t)ML_MIX_CHUNK * hcd);
    return B->res != nil && B->res_stage != nil && B->mixed != nil && B->moe != nil &&
           B->inject != nil && B->topk_i != nil && B->topk_p != nil && B->gx != nil &&
           B->h1 != nil && B->h2 != nil && B->out != nil && B->so != nil && B->su != nil &&
           B->sd != nil && B->tok_idx != nil && B->weights != nil && B->preg != nil &&
           B->mix_xn != nil && B->mix_gate != nil && B->mix_di != nil && B->mix_lo != nil &&
           B->mix_inj != nil && B->mix_mixed != nil && B->mix_out != nil && B->mix_logits != nil &&
           B->mix_qkvz != nil && B->mix_ba != nil && B->mix_decay != nil && B->mix_beta != nil &&
           B->mix_conv != nil && B->mix_attn != nil && B->mix_normed != nil &&
           B->mix_qfull != nil && B->mix_qn != nil && B->mix_gatev != nil && B->mix_aout != nil &&
           B->mix_kn != nil && B->mix_vnew != nil && B->mix_iq != nil && B->mix_iraw != nil &&
           B->mix_ple_emb != nil && B->mix_ple_gated != nil;
}

// Encodes one expert over its token range [j0, j0+cnt) in chunks of ML_EXP_CHUNK:
// gather routed rows into B->gx, run tiled gemm_quant (or matvec_multi when ct < 8)
// through chunk-local B->h1/h2/out at offset 0, then accumulate into B->moe.
static void ml_enc_expert(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_batch *B,
                          const ml_mat w[3], uint32_t j0, uint32_t cnt) {
    const uint32_t n = C->h->n_embd, ff = C->h->n_ff_exp;
    for (uint32_t c0 = 0; c0 < cnt; c0 += ML_EXP_CHUNK) {
        const uint32_t ct = cnt - c0 < ML_EXP_CHUNK ? cnt - c0 : ML_EXP_CHUNK;
        const uint32_t jb = j0 + c0;
        uint32_t m = ct * n;
        [enc setComputePipelineState:C->gather];
        [enc setBuffer:B->mixed offset:0 atIndex:0];
        [enc setBuffer:B->tok_idx offset:0 atIndex:1];
        [enc setBuffer:B->gx offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&jb length:sizeof(jb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_gemm(enc, C, &w[0], B->gx, 0, B->h1, 0, ct);
        ml_gemm(enc, C, &w[1], B->gx, 0, B->h2, 0, ct);
        m = ct * ff;
        [enc setComputePipelineState:C->silumul];
        [enc setBuffer:B->h1 offset:0 atIndex:0];
        [enc setBuffer:B->h2 offset:0 atIndex:1];
        [enc setBytes:&m length:sizeof(m) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ml_gemm(enc, C, &w[2], B->h1, 0, B->out, 0, ct);
        m = ct * n;
        [enc setComputePipelineState:C->accum_c];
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
static bool ml_ffn_batch(ml_ctx *C, ml_layer *L, ml_store *S, ml_batch *B, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, k = h->n_expert_used;
    const uint32_t ne = h->n_expert, ffs = h->n_ff_shexp;
    const uint32_t m = T * k;
    const uint32_t c = S->cls_of_layer[L->il];
    const uint64_t rec = S->cls[c].slot_bytes;

    const uint32_t *tk = (const uint32_t *)[B->topk_i contents];
    const float *tp = (const float *)[B->topk_p contents];
    if (!ml_topk_ok(tk, m, ne, L->il)) return false;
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

    uint32_t miss[256], n_miss = 0, hit[256], n_hit = 0;
    for (uint32_t e = 0; e < ne; e++) {
        if (counts[e] == 0) continue;
        const ml_loc *l = &S->loc[(size_t)L->il * 256 + e];
        if (l->tier == 1) hit[n_hit++] = e; else miss[n_miss++] = e;
    }

    S->pre_assign += m;
    S->pre_groups += n_hit + n_miss;
    S->pre_hits += n_hit;
    S->pre_h2d += (uint64_t)n_miss * rec;

    const bool use_async_ring = (C->q_io != nil && C->ev_blit[0] != nil && C->ev_blit[1] != nil &&
                                 C->ev_comp[0] != nil && C->ev_comp[1] != nil &&
                                 getenv("SG_SYNC_RING") == NULL);
    const NSUInteger ring_half = (NSUInteger)ML_STAGE_BATCH * S->ring_rec;

    // Submit the first miss batch on q_io immediately so PCIe H2D overlaps
    // with zeroing B->moe and computing all VRAM-resident hit experts.
    if (use_async_ring && n_miss > 0) {
        const uint32_t n_batches = (n_miss + ML_STAGE_BATCH - 1) / ML_STAGE_BATCH;
        const uint32_t r1_0 = ML_STAGE_BATCH < n_miss ? ML_STAGE_BATCH : n_miss;
        {
            id<MTLCommandBuffer> bcb = [C->q_io commandBuffer];
            id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
            for (uint32_t r = 0; r < r1_0; r++) {
                const ml_loc *l = &S->loc[(size_t)L->il * 256 + miss[r]];
                const NSUInteger hoff = (NSUInteger)(l->host_off % ML_HOST_CHUNK);
                id<MTLBuffer> hsrc = S->host_chunks[l->host_off / ML_HOST_CHUNK];
                [be copyFromBuffer:hsrc sourceOffset:hoff toBuffer:S->ring
                    destinationOffset:(NSUInteger)r * S->ring_rec
                              size:(NSUInteger)rec];
            }
            [be endEncoding];
            [bcb encodeSignalEvent:C->ev_blit[0] value:++C->ev_seq[0]];
            [bcb commit];
        }
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        {
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be fillBuffer:B->moe range:NSMakeRange(0, (NSUInteger)T * n * sizeof(float)) value:0];
            [be endEncoding];
        }
        if (n_hit > 0) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t i = 0; i < n_hit; i++) {
                const uint32_t e = hit[i];
                const ml_loc *l = &S->loc[(size_t)L->il * 256 + e];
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
        [cb commit];
        for (uint32_t bi = 0; bi < n_batches; bi++) {
            const uint32_t cur = bi & 1u;
            const uint32_t r0 = bi * ML_STAGE_BATCH;
            const uint32_t r1 = r0 + ML_STAGE_BATCH < n_miss ? r0 + ML_STAGE_BATCH : n_miss;
            const uint64_t wait_val = C->ev_seq[cur];

            // Prefetch batch bi+1 into the opposite ring half while batch bi computes.
            if (bi + 1 < n_batches) {
                const uint32_t nxt = (bi + 1) & 1u;
                const uint32_t nr0 = (bi + 1) * ML_STAGE_BATCH;
                const uint32_t nr1 = nr0 + ML_STAGE_BATCH < n_miss ? nr0 + ML_STAGE_BATCH : n_miss;
                id<MTLCommandBuffer> bcb = [C->q_io commandBuffer];
                if (bi + 1 >= 2) {
                    [bcb encodeWaitForEvent:C->ev_comp[nxt] value:C->ev_seq[nxt]];
                }
                id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
                for (uint32_t r = nr0; r < nr1; r++) {
                    const ml_loc *l = &S->loc[(size_t)L->il * 256 + miss[r]];
                    const NSUInteger hoff = (NSUInteger)(l->host_off % ML_HOST_CHUNK);
                    id<MTLBuffer> hsrc = S->host_chunks[l->host_off / ML_HOST_CHUNK];
                    [be copyFromBuffer:hsrc sourceOffset:hoff toBuffer:S->ring
                        destinationOffset:(NSUInteger)nxt * ring_half + (NSUInteger)(r - nr0) * S->ring_rec
                                  size:(NSUInteger)rec];
                }
                [be endEncoding];
                [bcb encodeSignalEvent:C->ev_blit[nxt] value:++C->ev_seq[nxt]];
                [bcb commit];
            }

            id<MTLCommandBuffer> ccb = [C->queue commandBuffer];
            [ccb encodeWaitForEvent:C->ev_blit[cur] value:wait_val];
            {
                id<MTLComputeCommandEncoder> enc = [ccb computeCommandEncoder];
                for (uint32_t r = r0; r < r1; r++) {
                    const uint32_t e = miss[r];
                    ml_mat w[3];
                    for (int t = 0; t < 3; t++) {
                        w[t] = L->geom[t];
                        w[t].buf = S->ring;
                        w[t].off = (NSUInteger)cur * ring_half + (NSUInteger)(r - r0) * S->ring_rec + L->proj_off[t];
                    }
                    ml_enc_expert(enc, C, B, w, off[e], counts[e]);
                }
                [enc endEncoding];
            }
            [ccb encodeSignalEvent:C->ev_comp[cur] value:wait_val];
            [ccb commit];
        }
        id<MTLCommandBuffer> tail = [C->queue commandBuffer];
        {
            const uint32_t hcd = h->n_embd_out;
            id<MTLComputeCommandEncoder> enc = [tail computeCommandEncoder];
            for (uint32_t s0 = 0; s0 < T; s0 += ML_SH_CHUNK) {
                const uint32_t st = T - s0 < ML_SH_CHUNK ? T - s0 : ML_SH_CHUNK;
                const NSUInteger n_off = (NSUInteger)s0 * n * sizeof(float);
                const NSUInteger p_off = (NSUInteger)s0 * sizeof(float);
                const NSUInteger r_off = (NSUInteger)s0 * hcd * sizeof(float);
                const NSUInteger i_off = (NSUInteger)s0 * hc * sizeof(float);
                ml_gemm(enc, C, &L->sg, B->mixed, n_off, B->so, 0, st);
                ml_gemm(enc, C, &L->su, B->mixed, n_off, B->su, 0, st);
                {
                    uint32_t mm = st * ffs;
                    [enc setComputePipelineState:C->silumul];
                    [enc setBuffer:B->so offset:0 atIndex:0];
                    [enc setBuffer:B->su offset:0 atIndex:1];
                    [enc setBytes:&mm length:sizeof(mm) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((mm + 255) / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                ml_gemm(enc, C, &L->sd, B->so, 0, B->sd, 0, st);
                {
                    [enc setComputePipelineState:C->dotsig_b];
                    [enc setBuffer:B->mixed offset:n_off atIndex:0];
                    [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
                    [enc setBuffer:B->preg offset:p_off atIndex:2];
                    [enc setBytes:&n length:sizeof(n) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(st, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    const uint32_t tn = st * n;
                    [enc setComputePipelineState:C->axpgc_b];
                    [enc setBuffer:B->moe offset:n_off atIndex:0];
                    [enc setBuffer:B->sd offset:0 atIndex:1];
                    [enc setBuffer:B->preg offset:p_off atIndex:2];
                    [enc setBuffer:B->res offset:r_off atIndex:3];
                    [enc setBuffer:B->inject offset:i_off atIndex:4];
                    [enc setBytes:&n length:sizeof(n) atIndex:5];
                    [enc setBytes:&hc length:sizeof(hc) atIndex:6];
                    [enc setBytes:&st length:sizeof(st) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((tn + 255) / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [enc endEncoding];
        }
        [tail commit];
        [tail waitUntilCompleted];
        return tail.status != MTLCommandBufferStatusError;
    }

    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    {
        // Zero B->moe on the GPU (Private VRAM).
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be fillBuffer:B->moe range:NSMakeRange(0, (NSUInteger)T * n * sizeof(float)) value:0];
        [be endEncoding];
    }
    if (n_hit > 0) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < n_hit; i++) {
            const uint32_t e = hit[i];
            const ml_loc *l = &S->loc[(size_t)L->il * 256 + e];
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
                const ml_loc *l = &S->loc[(size_t)L->il * 256 + miss[r]];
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
        const uint32_t hcd = h->n_embd_out;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (n_miss > 0) [enc waitForFence:S->fence];
        for (uint32_t s0 = 0; s0 < T; s0 += ML_SH_CHUNK) {
            const uint32_t st = T - s0 < ML_SH_CHUNK ? T - s0 : ML_SH_CHUNK;
            const NSUInteger n_off = (NSUInteger)s0 * n * sizeof(float);
            const NSUInteger p_off = (NSUInteger)s0 * sizeof(float);
            const NSUInteger r_off = (NSUInteger)s0 * hcd * sizeof(float);
            const NSUInteger i_off = (NSUInteger)s0 * hc * sizeof(float);
            ml_gemm(enc, C, &L->sg, B->mixed, n_off, B->so, 0, st);
            ml_gemm(enc, C, &L->su, B->mixed, n_off, B->su, 0, st);
            {
                uint32_t mm = st * ffs;
                [enc setComputePipelineState:C->silumul];
                [enc setBuffer:B->so offset:0 atIndex:0];
                [enc setBuffer:B->su offset:0 atIndex:1];
                [enc setBytes:&mm length:sizeof(mm) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((mm + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ml_gemm(enc, C, &L->sd, B->so, 0, B->sd, 0, st);
            // Batched shared-expert gate + residual combine: 2 dispatches per chunk.
            {
                [enc setComputePipelineState:C->dotsig_b];
                [enc setBuffer:B->mixed offset:n_off atIndex:0];
                [enc setBuffer:L->shexp_inp offset:0 atIndex:1];
                [enc setBuffer:B->preg offset:p_off atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(st, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                const uint32_t tn = st * n;
                [enc setComputePipelineState:C->axpgc_b];
                [enc setBuffer:B->moe offset:n_off atIndex:0];
                [enc setBuffer:B->sd offset:0 atIndex:1];
                [enc setBuffer:B->preg offset:p_off atIndex:2];
                [enc setBuffer:B->res offset:r_off atIndex:3];
                [enc setBuffer:B->inject offset:i_off atIndex:4];
                [enc setBytes:&n length:sizeof(n) atIndex:5];
                [enc setBytes:&hc length:sizeof(hc) atIndex:6];
                [enc setBytes:&st length:sizeof(st) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((tn + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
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
static uint32_t ml_store_check(ml_store *S, id<MTLCommandQueue> q, sg_model *m,
                               id<MTLBuffer> back, id<MTLBuffer> arena_b) {
    const sg_hparams *h = &m->hp;
    const uint32_t n_exp = h->n_expert;
    uint32_t bad = 0, bad_map = 0, bad_crc = 0;

    uint64_t *host_offs = malloc((size_t)h->n_layer_all * n_exp * sizeof(uint64_t));
    uint32_t n_host = 0;
    for (uint32_t il = 0; il < h->n_layer_all; il++) {
        for (uint32_t e = 0; e < n_exp; e++) {
            const ml_loc *l = &S->loc[(size_t)il * n_exp + e];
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

    for (uint32_t il = 0; il < h->n_layer_all; il++) {
        const ml_loc *l0 = &S->loc[(size_t)il * n_exp];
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
static void ml_state_reset(ml_ctx *C, ml_act *A, const sg_hparams *h, int64_t *prev_tok) {
    ml_zero_buf(C, A->conv_state);
    ml_zero_buf(C, A->ssm_state);
    ml_zero_buf(C, A->ple_hist);
    memset(A->sel, 0, ML_CTX);
    memset(A->idx_raw_h, 0, (size_t)ML_CTX * h->indexer_head_size * sizeof(float));
    memset(A->idx_pool_h, 0, ((size_t)ML_CTX + 8) * h->indexer_head_size * sizeof(float));
    ml_zero_buf(C, A->kv);
    ml_zero_buf(C, A->vv);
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
    float *got_ffn = malloc((size_t)hcd * sizeof(float));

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
        for (int c = 0; c < 3; c++) {
            S->limit[c] = REG[r].limit == UINT32_MAX ? S->cls[c].n_slots : REG[r].limit;
        }
        sg_forward_reset(fw);
        int64_t prev_tok[8];
        ml_state_reset(C, &A, h, prev_tok);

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
            ml_set_res(&A, res_host, hcd);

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
            ml_get_res(C, &A, got_ffn, hcd);
            ml_diff_acc(&da, ra, snap, hcd);
            ml_diff_acc(&df, rf, got_ffn, hcd);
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
        for (int c = 0; c < 3; c++) S->limit[c] = S->cls[c].n_slots;
    }
    free(embd); free(res_host); free(ra); free(rf); free(snap); free(got_ffn);
    free(A.sel); free(A.idx_raw_h); free(A.idx_pool_h); free(A.pool_score_h);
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
    id<MTLBuffer> kv, vv, sel_idx, idx_pool_gpu, idx_raw_gpu;
    id<MTLBuffer> conv_state, ssm_state, ple_hist;
    uint8_t *sel;
    float *idx_raw_h, *idx_pool_h, *pool_score_h;
} ml_layer_state;

typedef struct {
    id<MTLBuffer> norm;
    ml_mat down, up, lm_head;
    id<MTLBuffer> logits;
} ml_out_head;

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
static id<MTLBuffer> ml_alloc_state_bytes(ml_ctx *C, size_t nbytes) {
    static int shared = -1;
    if (shared < 0) {
        shared = getenv("SG_STATE_SHARED") != NULL;
        fprintf(stderr, "state: recurrent state in %s memory\n",
                shared ? "Shared (host, SG_STATE_SHARED)" : "Private (VRAM)");
    }
    // Q8 rows can be 34 bytes, so the total state size need not be aligned.
    // Metal buffer fills and allocations require 4-byte alignment; padding at
    // the end does not change the logical row stride used by the kernels.
    if (nbytes > SIZE_MAX - 3) return nil;
    const size_t alloc_bytes = (nbytes + 3) & ~(size_t)3;
    if (shared) {
        id<MTLBuffer> b = ml_alloc_bytes(C->dev, alloc_bytes);
        if (b != nil) memset([b contents], 0, alloc_bytes);
        return b;
    }
    id<MTLBuffer> b = [C->dev newBufferWithLength:(NSUInteger)alloc_bytes options:MTLResourceStorageModePrivate];
    if (b == nil) return nil;
    id<MTLCommandBuffer> cb = [C->queue commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b range:NSMakeRange(0, (NSUInteger)alloc_bytes) value:0];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return nil;
    ml_hold(b);
    return b;
}

static id<MTLBuffer> ml_alloc_state(ml_ctx *C, size_t n_floats) {
    return ml_alloc_state_bytes(C, n_floats * sizeof(float));
}

static bool ml_state_init(ml_ctx *C, ml_layer_state *st, uint32_t il) {
    const sg_hparams *h = C->h;
    memset(st, 0, sizeof(*st));
    if (!h->is_recr[il]) {
        const uint32_t ctx = C->ctx_len ? C->ctx_len : ML_CTX;
        const uint32_t idx_dim = h->indexer_head_size;
        const uint32_t ratio = h->compress_ratio[il] ? h->compress_ratio[il] : 1;
        uint32_t kv_dim = 0;
        const sg_kv_type kvt = ml_kv_eff(C);
        if (!ml_kv_dim(h, &kv_dim) || (kvt != SG_KV_F32 && !ml_q8_layout(h, kv_dim)) ||
            (h->compress_ratio[il] == 0 && ctx > 4096)) {
            fprintf(stderr, "ml_state_init: layer %u has an unsupported context/KV layout\n", il);
            return false;
        }
        const uint32_t max_sel = ctx < 4096 ? ctx : 4096;
        const uint64_t max_pool = (uint64_t)ctx / ratio + 8;
        uint64_t raw_elems = 0, pool_elems = 0, kv_bytes64 = 0;
        const uint64_t row_bytes = ml_kv_row_bytes(kvt, kv_dim);
        if (!ml_u64_mul(ratio, idx_dim, &raw_elems) ||
            !ml_u64_mul(max_pool, idx_dim, &pool_elems) ||
            !ml_u64_mul(ctx, row_bytes, &kv_bytes64) ||
            raw_elems > (uint64_t)SIZE_MAX / sizeof(float) ||
            pool_elems > (uint64_t)SIZE_MAX / sizeof(float) ||
            kv_bytes64 > (uint64_t)SIZE_MAX) {
            fprintf(stderr, "ml_state_init: layer %u state size overflow\n", il);
            return false;
        }
        const size_t kv_bytes = (size_t)kv_bytes64;
        st->kv = ml_alloc_state_bytes(C, kv_bytes);
        st->vv = ml_alloc_state_bytes(C, kv_bytes);
        st->sel_idx = ml_alloc_bytes(C->dev, (size_t)max_sel * sizeof(uint32_t));
        st->sel = NULL;
        st->idx_raw_h = calloc((size_t)raw_elems, sizeof(float));
        // Store pooled QSA keys as FP16 in Private VRAM (8 MiB/layer at 128k)
        // and the ratio-slot raw key ring in Private VRAM (2 KiB/layer) so the
        // entire attention + QSA mixer executes GPU-side in one command buffer.
        if (h->compress_ratio[il] > 0 && idx_dim > 0) {
            st->idx_pool_gpu = ml_alloc_state_bytes(C, (size_t)pool_elems * sizeof(uint16_t));
            st->idx_raw_gpu = ml_alloc_state(C, (size_t)raw_elems);
            st->idx_pool_h = NULL;
        } else {
            st->idx_pool_gpu = nil;
            st->idx_raw_gpu = nil;
            st->idx_pool_h = NULL;
        }
        st->pool_score_h = NULL;
        return st->kv != nil && st->vv != nil && st->sel_idx != nil &&
               st->idx_raw_h != NULL &&
               (h->compress_ratio[il] == 0 || idx_dim == 0 ||
                (st->idx_pool_gpu != nil && st->idx_raw_gpu != nil));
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
        A->kv = st->kv;
        A->vv = st->vv;
        A->sel_idx = st->sel_idx;
        A->idx_pool_gpu = st->idx_pool_gpu;
        A->idx_raw_gpu = st->idx_raw_gpu;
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
    H->norm = ml_load_vec(C->dev, C->queue, C->m, "output_hc_norm.weight");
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
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
typedef struct {
    uint32_t n_ch;
    uint32_t in_stride;
    uint32_t T;
} ml_conv_batch_args;

typedef struct {
    uint32_t head;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t key_dim;
    uint32_t conv_dim;
    uint32_t T;
    float    scale;
} ml_gdn_prefill_args;

typedef struct {
    uint32_t head;
    uint32_t n_v;
    uint32_t conv_dim;
    uint32_t qkvz_stride;
    float    eps;
} ml_rmsms_batch_args;

static void ml_hc_mix_batch(id<MTLComputeCommandEncoder> enc, ml_ctx *C, ml_batch *B,
                            id<MTLBuffer> res_buf, NSUInteger res_off,
                            id<MTLBuffer> norm_w, const ml_mat *up, const ml_mat *di,
                            id<MTLBuffer> mixed_dst, NSUInteger mixed_off,
                            id<MTLBuffer> inj_dst, NSUInteger inj_off, uint32_t Tc) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, lr = h->n_hc_lr;
    {
        [enc setComputePipelineState:C->grms_b];
        [enc setBuffer:res_buf offset:res_off atIndex:0];
        [enc setBuffer:norm_w offset:0 atIndex:1];
        [enc setBuffer:B->mix_xn offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Tc * hc, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_gemm(enc, C, di, B->mix_xn, 0, B->mix_di, 0, Tc);
    {
        const uint32_t tot = Tc * (lr + hc);
        [enc setComputePipelineState:C->hcmix_prep_b];
        [enc setBuffer:B->mix_di offset:0 atIndex:0];
        [enc setBuffer:B->mix_lo offset:0 atIndex:1];
        [enc setBuffer:inj_dst offset:inj_off atIndex:2];
        [enc setBytes:&lr length:sizeof(lr) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc setBytes:&Tc length:sizeof(Tc) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ml_gemm(enc, C, up, B->mix_lo, 0, B->mix_gate, 0, Tc);
    {
        const uint32_t tot = Tc * n;
        [enc setComputePipelineState:C->hcmix_b];
        [enc setBuffer:B->mix_xn offset:0 atIndex:0];
        [enc setBuffer:B->mix_gate offset:0 atIndex:1];
        [enc setBuffer:mixed_dst offset:mixed_off atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc setBytes:&hc length:sizeof(hc) atIndex:4];
        [enc setBytes:&Tc length:sizeof(Tc) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void ml_ffn_pre_batch(id<MTLComputeCommandEncoder> enc, ml_ctx *C,
                             ml_layer *L, ml_batch *B, uint32_t t0, uint32_t Tc) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out, k = h->n_expert_used;
    ml_hc_mix_batch(enc, C, B, B->res, (NSUInteger)t0 * hcd * sizeof(float),
                    L->hc_ffn_norm, &L->hc_ffn_up, &L->hc_ffn_di,
                    B->mixed, (NSUInteger)t0 * n * sizeof(float),
                    B->inject, (NSUInteger)t0 * hc * sizeof(float), Tc);
    ml_gemm(enc, C, &L->router, B->mixed, (NSUInteger)t0 * n * sizeof(float),
            B->mix_logits, 0, Tc);
    [enc setComputePipelineState:C->router_b];
    [enc setBuffer:B->mix_logits offset:0 atIndex:0];
    [enc setBuffer:B->topk_i offset:(NSUInteger)t0 * k * sizeof(uint32_t) atIndex:1];
    [enc setBuffer:B->topk_p offset:(NSUInteger)t0 * k * sizeof(float) atIndex:2];
    [enc setBytes:&h->n_expert length:sizeof(h->n_expert) atIndex:3];
    [enc setBytes:&k length:sizeof(k) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(Tc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static bool ml_mix_ssm_batch(ml_ctx *C, ml_layer *L, ml_act *A, ml_batch *B, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t head = h->ssm_d_state, n_v = h->ssm_dt_rank, n_k = h->ssm_n_group;
    const uint32_t key_dim = h->ssm_d_key, conv_dim = h->ssm_conv_dim, value_dim = h->ssm_d_value;
    const uint32_t qkvz_stride = conv_dim + value_dim;

    for (uint32_t t0 = 0; t0 < T; t0 += ML_MIX_CHUNK) {
        const uint32_t Tc = T - t0 < ML_MIX_CHUNK ? T - t0 : ML_MIX_CHUNK;
        const NSUInteger res_off = (NSUInteger)t0 * hcd * sizeof(float);
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        ml_hc_mix_batch(enc, C, B, B->res, res_off,
                        L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di,
                        B->mix_mixed, 0, B->mix_inj, 0, Tc);
        ml_gemm(enc, C, &L->qkv, B->mix_mixed, 0, B->mix_qkvz, 0, Tc);
        ml_gemm(enc, C, &L->ba, B->mix_mixed, 0, B->mix_ba, 0, Tc);
        {
            const uint32_t tot = Tc * n_v;
            [enc setComputePipelineState:C->ssmgd_b];
            [enc setBuffer:B->mix_ba offset:0 atIndex:0];
            [enc setBuffer:L->dt_b offset:0 atIndex:1];
            [enc setBuffer:L->ssm_a offset:0 atIndex:2];
            [enc setBuffer:B->mix_decay offset:0 atIndex:3];
            [enc setBuffer:B->mix_beta offset:0 atIndex:4];
            [enc setBytes:&n_v length:sizeof(n_v) atIndex:5];
            [enc setBytes:&Tc length:sizeof(Tc) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            const ml_conv_batch_args ca = { conv_dim, qkvz_stride, Tc };
            [enc setComputePipelineState:C->convs_b];
            [enc setBuffer:B->mix_qkvz offset:0 atIndex:0];
            [enc setBuffer:L->conv_w offset:0 atIndex:1];
            [enc setBuffer:A->conv_state offset:0 atIndex:2];
            [enc setBuffer:B->mix_conv offset:0 atIndex:3];
            [enc setBytes:&ca length:sizeof(ca) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            [enc setComputePipelineState:C->l2n_qk_b];
            [enc setBuffer:B->mix_conv offset:0 atIndex:0];
            [enc setBytes:&head length:sizeof(head) atIndex:1];
            [enc setBytes:&n_k length:sizeof(n_k) atIndex:2];
            [enc setBytes:&conv_dim length:sizeof(conv_dim) atIndex:3];
            [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Tc * 2 * n_k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        {
            const ml_gdn_prefill_args ga = { head, n_k, n_v, key_dim, conv_dim, Tc,
                                             1.0f / sqrtf((float)head) };
            [enc setComputePipelineState:C->gdn_pf];
            [enc setBuffer:A->ssm_state offset:0 atIndex:0];
            [enc setBuffer:B->mix_conv offset:0 atIndex:1];
            [enc setBuffer:B->mix_decay offset:0 atIndex:2];
            [enc setBuffer:B->mix_beta offset:0 atIndex:3];
            [enc setBuffer:B->mix_attn offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_v, (head + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            const ml_rmsms_batch_args ra = { head, n_v, conv_dim, qkvz_stride, h->eps };
            [enc setComputePipelineState:C->rmsms_b];
            [enc setBuffer:B->mix_attn offset:0 atIndex:0];
            [enc setBuffer:L->ssm_norm offset:0 atIndex:1];
            [enc setBuffer:B->mix_qkvz offset:0 atIndex:2];
            [enc setBuffer:B->mix_normed offset:0 atIndex:3];
            [enc setBytes:&ra length:sizeof(ra) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Tc * n_v, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ml_gemm(enc, C, &L->ssm_out, B->mix_normed, 0, B->mix_out, 0, Tc);
        {
            const uint32_t tot = Tc * hcd;
            [enc setComputePipelineState:C->hccomb_b];
            [enc setBuffer:B->res offset:res_off atIndex:0];
            [enc setBuffer:B->mix_out offset:0 atIndex:1];
            [enc setBuffer:B->mix_inj offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc setBytes:&Tc length:sizeof(Tc) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ml_ffn_pre_batch(enc, C, L, B, t0, Tc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return false;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            const double dt = cb.GPUEndTime - cb.GPUStartTime;
            C->prof_gpu_mix += dt;
            C->prof_gpu_mix_recr += dt;
        }
        C->prof_cbs_mix++;
    }
    return true;
}

static bool ml_mix_attn_batch(ml_ctx *C, ml_layer *L, ml_act *A, ml_batch *B,
                              uint32_t T, uint32_t pos0) {
    const sg_hparams *h = C->h;
    const uint32_t ctx = C->ctx_len ? C->ctx_len : ML_CTX;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t hd = h->n_embd_head_k, nh = h->n_head, nkv = h->n_head_kv;
    uint32_t kv_dim = 0;
    const sg_kv_type kvt = ml_kv_eff(C);
    if (!ml_kv_dim(h, &kv_dim) || (kvt != SG_KV_F32 && !ml_q8_layout(h, kv_dim))) return false;
    const uint32_t n_q = nh * hd;
    const uint32_t idx_dim = h->indexer_head_size;
    const uint32_t n_ih = h->indexer_n_head;
    const uint32_t ratio = h->compress_ratio[L->il];
    const float scale = 1.0f / sqrtf((float)hd);
    const uint32_t max_sel = ctx < 4096 ? ctx : 4096;
    const uint32_t nrot = h->n_rot;
    const float fb = h->rope_freq_base;

    for (uint32_t t0 = 0; t0 < T; t0 += ML_MIX_CHUNK) {
        const uint32_t Tc = T - t0 < ML_MIX_CHUNK ? T - t0 : ML_MIX_CHUNK;
        const NSUInteger res_off = (NSUInteger)t0 * hcd * sizeof(float);
        const uint32_t pos_last = pos0 + t0 + Tc - 1;
        const bool causal_fast = (hd == 256 && (nh / nkv) <= 8 && pos_last + 1 <= max_sel &&
                                  (ratio == 0 || (pos_last / ratio) <= (h->indexer_top_k / ratio)) &&
                                  C->attn_causal_b != nil && C->qsa_push_b != nil &&
                                  getenv("SG_NO_CAUSAL_ATTN") == NULL);

        if (causal_fast) {
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ml_hc_mix_batch(enc, C, B, B->res, res_off,
                            L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di,
                            B->mix_mixed, 0, B->mix_inj, 0, Tc);
            ml_gemm(enc, C, &L->wq, B->mix_mixed, 0, B->mix_qfull, 0, Tc);
            ml_gemm(enc, C, &L->wk, B->mix_mixed, 0, B->mix_kn, 0, Tc);
            ml_gemm(enc, C, &L->wv, B->mix_mixed, 0, B->mix_vnew, 0, Tc);
            {
                [enc setComputePipelineState:C->qgnorm];
                [enc setBuffer:B->mix_qfull offset:0 atIndex:0];
                [enc setBuffer:L->q_norm offset:0 atIndex:1];
                [enc setBuffer:B->mix_qn offset:0 atIndex:2];
                [enc setBuffer:B->mix_gatev offset:0 atIndex:3];
                [enc setBytes:&hd length:sizeof(hd) atIndex:4];
                [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * nh, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            ml_rmsrows(enc, C->rms, B->mix_kn, L->k_norm, B->mix_kn, hd, Tc * nkv, h->eps);
            if (ratio > 0) {
                ml_gemm(enc, C, &L->wiq, B->mix_mixed, 0, B->mix_iq, 0, Tc);
                ml_gemm(enc, C, &L->wik, B->mix_mixed, 0, B->mix_iraw, 0, Tc);
                ml_rmsrows(enc, C->rms, B->mix_iq, L->iq_norm, B->mix_iq, idx_dim, Tc * n_ih, h->eps);
            }
            {
                const struct { uint32_t hd, nrot, nh, pos0; float fb; } rq = { hd, nrot, nh, pos0 + t0, fb };
                const struct { uint32_t hd, nrot, nh, pos0; float fb; } rk = { hd, nrot, nkv, pos0 + t0, fb };
                [enc setComputePipelineState:C->rope_b];
                [enc setBuffer:B->mix_qn offset:0 atIndex:0];
                [enc setBytes:&rq length:sizeof(rq) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * nh, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:B->mix_kn offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * nkv, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (ratio > 0) {
                    const struct { uint32_t hd, nrot, nh, pos0; float fb; } ri = { idx_dim, nrot, n_ih, pos0 + t0, fb };
                    [enc setBuffer:B->mix_iq offset:0 atIndex:0];
                    [enc setBytes:&ri length:sizeof(ri) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(Tc * n_ih, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            {
                const uint32_t kv_blocks = kv_dim / 32;
                const struct { uint32_t pos0, kv_blocks, kv_type; } ka = { pos0 + t0, kv_blocks, (uint32_t)kvt };
                [enc setComputePipelineState:C->kv_wq_b];
                [enc setBuffer:B->mix_kn offset:0 atIndex:0];
                [enc setBuffer:A->kv offset:0 atIndex:1];
                [enc setBytes:&ka length:sizeof(ka) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * kv_blocks, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:B->mix_vnew offset:0 atIndex:0];
                [enc setBuffer:A->vv offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * kv_blocks, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (ratio > 0) {
                const struct {
                    uint32_t pos0, Tc, ratio, idx_dim, n_rot, fill_kv;
                    float freq_base, eps;
                } pa = { pos0 + t0, Tc, ratio, idx_dim, nrot, C->fill_kv, fb, h->eps };
                [enc setComputePipelineState:C->qsa_push_b];
                [enc setBuffer:B->mix_iraw offset:0 atIndex:0];
                [enc setBuffer:L->ik_norm offset:0 atIndex:1];
                [enc setBuffer:A->idx_raw_gpu offset:0 atIndex:2];
                [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:3];
                [enc setBytes:&pa length:sizeof(pa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            {
                const struct {
                    uint32_t pos0, kv_dim, nkv, nh, kv_type;
                    float scale;
                } aa = { pos0 + t0, kv_dim, nkv, nh, (uint32_t)kvt, scale };
                [enc setComputePipelineState:C->attn_causal_b];
                [enc setBuffer:B->mix_qn offset:0 atIndex:0];
                [enc setBuffer:A->kv offset:0 atIndex:1];
                [enc setBuffer:A->vv offset:0 atIndex:2];
                [enc setBuffer:B->mix_aout offset:0 atIndex:3];
                [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nkv, Tc, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                const uint32_t tot = Tc * n_q;
                [enc setComputePipelineState:C->mulsig];
                [enc setBuffer:B->mix_aout offset:0 atIndex:0];
                [enc setBuffer:B->mix_gatev offset:0 atIndex:1];
                [enc setBuffer:B->mix_aout offset:0 atIndex:2];
                [enc setBytes:&tot length:sizeof(tot) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ml_gemm(enc, C, &L->wo, B->mix_aout, 0, B->mix_out, 0, Tc);
            {
                const uint32_t tot = Tc * hcd;
                [enc setComputePipelineState:C->hccomb_b];
                [enc setBuffer:B->res offset:res_off atIndex:0];
                [enc setBuffer:B->mix_out offset:0 atIndex:1];
                [enc setBuffer:B->mix_inj offset:0 atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc setBytes:&hc length:sizeof(hc) atIndex:4];
                [enc setBytes:&Tc length:sizeof(Tc) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ml_ffn_pre_batch(enc, C, L, B, t0, Tc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;
            if (cb.GPUEndTime > cb.GPUStartTime) {
                const double dt = cb.GPUEndTime - cb.GPUStartTime;
                C->prof_gpu_mix += dt;
                C->prof_gpu_mix_attn += dt;
            }
            C->prof_cbs_mix++;
            continue;
        }

        // CB 1: batched pre-projections and head norms.
        {
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ml_hc_mix_batch(enc, C, B, B->res, res_off,
                            L->hc_attn_norm, &L->hc_attn_up, &L->hc_attn_di,
                            B->mix_mixed, 0, B->mix_inj, 0, Tc);
            ml_gemm(enc, C, &L->wq, B->mix_mixed, 0, B->mix_qfull, 0, Tc);
            ml_gemm(enc, C, &L->wk, B->mix_mixed, 0, B->mix_kn, 0, Tc);
            ml_gemm(enc, C, &L->wv, B->mix_mixed, 0, B->mix_vnew, 0, Tc);
            {
                [enc setComputePipelineState:C->qgnorm];
                [enc setBuffer:B->mix_qfull offset:0 atIndex:0];
                [enc setBuffer:L->q_norm offset:0 atIndex:1];
                [enc setBuffer:B->mix_qn offset:0 atIndex:2];
                [enc setBuffer:B->mix_gatev offset:0 atIndex:3];
                [enc setBytes:&hd length:sizeof(hd) atIndex:4];
                [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * nh, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            ml_rmsrows(enc, C->rms, B->mix_kn, L->k_norm, B->mix_kn, hd, Tc * nkv, h->eps);
            if (ratio > 0) {
                ml_gemm(enc, C, &L->wiq, B->mix_mixed, 0, B->mix_iq, 0, Tc);
                ml_gemm(enc, C, &L->wik, B->mix_mixed, 0, B->mix_iraw, 0, Tc);
                ml_rmsrows(enc, C->rms, B->mix_iq, L->iq_norm, B->mix_iq, idx_dim, Tc * n_ih, h->eps);
            }
            {
                const struct { uint32_t hd, nrot, nh, pos0; float fb; } rq = { hd, nrot, nh, pos0 + t0, fb };
                const struct { uint32_t hd, nrot, nh, pos0; float fb; } rk = { hd, nrot, nkv, pos0 + t0, fb };
                [enc setComputePipelineState:C->rope_b];
                [enc setBuffer:B->mix_qn offset:0 atIndex:0];
                [enc setBytes:&rq length:sizeof(rq) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * nh, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:B->mix_kn offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * nkv, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (ratio > 0) {
                    const struct { uint32_t hd, nrot, nh, pos0; float fb; } ri = { idx_dim, nrot, n_ih, pos0 + t0, fb };
                    [enc setBuffer:B->mix_iq offset:0 atIndex:0];
                    [enc setBytes:&ri length:sizeof(ri) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(Tc * n_ih, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            {
                const uint32_t kv_blocks = kv_dim / 32;
                const struct { uint32_t pos0, kv_blocks, kv_type; } ka = { pos0 + t0, kv_blocks, (uint32_t)kvt };
                [enc setComputePipelineState:C->kv_wq_b];
                [enc setBuffer:B->mix_kn offset:0 atIndex:0];
                [enc setBuffer:A->kv offset:0 atIndex:1];
                [enc setBytes:&ka length:sizeof(ka) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * kv_blocks, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:B->mix_vnew offset:0 atIndex:0];
                [enc setBuffer:A->vv offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(Tc * kv_blocks, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
        }

        // Inner attention CBs: sub-chunked by 32 tokens (RoPE + KV write already done in CB 1).
        for (uint32_t s0 = 0; s0 < Tc; s0 += 32) {
            const uint32_t s1 = s0 + 32 < Tc ? s0 + 32 : Tc;
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t t = s0; t < s1; t++) {
                const uint32_t pos = pos0 + t0 + t;
                const NSUInteger q_off = (NSUInteger)t * n_q * sizeof(float);
                if (ratio > 0) {
                    const NSUInteger iq_off = (NSUInteger)t * n_ih * idx_dim * sizeof(float);
                    const NSUInteger ir_off = (NSUInteger)t * idx_dim * sizeof(float);
                    const uint32_t commit_new = (pos % ratio == 0 && pos > 0 && pos > C->fill_kv) ? 1u : 0u;
                    [enc setComputePipelineState:C->qsa_push];
                    [enc setBuffer:B->mix_iraw offset:ir_off atIndex:0];
                    [enc setBuffer:L->ik_norm offset:0 atIndex:1];
                    [enc setBuffer:A->idx_raw_gpu offset:0 atIndex:2];
                    [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:3];
                    [enc setBytes:&pos length:sizeof(pos) atIndex:4];
                    [enc setBytes:&ratio length:sizeof(ratio) atIndex:5];
                    [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:6];
                    [enc setBytes:&nrot length:sizeof(nrot) atIndex:7];
                    [enc setBytes:&fb length:sizeof(fb) atIndex:8];
                    [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:9];
                    [enc setBytes:&commit_new length:sizeof(commit_new) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    const uint32_t qsa_block = pos / ratio;
                    if (qsa_block > 0) {
                        const float inv_sq = 1.0f / sqrtf((float)idx_dim);
                        [enc setComputePipelineState:C->qsa_sc];
                        [enc setBuffer:B->mix_iq offset:iq_off atIndex:0];
                        [enc setBuffer:A->idx_pool_gpu offset:0 atIndex:1];
                        [enc setBuffer:A->pool_score_gpu offset:0 atIndex:2];
                        [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:3];
                        [enc setBytes:&n_ih length:sizeof(n_ih) atIndex:4];
                        [enc setBytes:&qsa_block length:sizeof(qsa_block) atIndex:5];
                        [enc setBytes:&inv_sq length:sizeof(inv_sq) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((qsa_block + 7) / 8, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                {
                    const uint32_t top_k = h->indexer_top_k;
                    [enc setComputePipelineState:C->qsa_topk];
                    [enc setBuffer:(A->pool_score_gpu != nil ? A->pool_score_gpu : A->n_sel_gpu) offset:0 atIndex:0];
                    [enc setBuffer:A->sel_idx offset:0 atIndex:1];
                    [enc setBuffer:A->n_sel_gpu offset:0 atIndex:2];
                    [enc setBytes:&pos length:sizeof(pos) atIndex:3];
                    [enc setBytes:&ratio length:sizeof(ratio) atIndex:4];
                    [enc setBytes:&top_k length:sizeof(top_k) atIndex:5];
                    [enc setBytes:&max_sel length:sizeof(max_sel) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    const uint32_t est_sel = ratio > 0
                        ? (pos + 1 < h->indexer_top_k + ratio ? pos + 1 : h->indexer_top_k + ratio)
                        : (pos + 1);
                    uint32_t n_splits = (est_sel + 63) / 64;
                    if (n_splits < 1) n_splits = 1;
                    if (n_splits > 32) n_splits = 32;
                    const uint32_t kvt_u = (uint32_t)kvt;
                    [enc setComputePipelineState:C->attn_gqa_kv];
                    [enc setBuffer:B->mix_qn offset:q_off atIndex:0];
                    [enc setBuffer:A->kv offset:0 atIndex:1];
                    [enc setBuffer:A->vv offset:0 atIndex:2];
                    [enc setBuffer:A->sel_idx offset:0 atIndex:3];
                    [enc setBuffer:A->n_sel_gpu offset:0 atIndex:4];
                    [enc setBuffer:A->attn_part_ml offset:0 atIndex:5];
                    [enc setBuffer:A->attn_part_o offset:0 atIndex:6];
                    [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
                    [enc setBytes:&nkv length:sizeof(nkv) atIndex:8];
                    [enc setBytes:&nh length:sizeof(nh) atIndex:9];
                    [enc setBytes:&scale length:sizeof(scale) atIndex:10];
                    [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
                    [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv * n_splits, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:C->attn_red];
                    [enc setBuffer:A->attn_part_ml offset:0 atIndex:0];
                    [enc setBuffer:A->attn_part_o offset:0 atIndex:1];
                    [enc setBuffer:B->mix_aout offset:q_off atIndex:2];
                    [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [enc endEncoding];
            [cb commit];
        }

        // CB tail: batched output gate + wo + residual combine + FFN prelude.
        {
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            {
                const uint32_t tot = Tc * n_q;
                [enc setComputePipelineState:C->mulsig];
                [enc setBuffer:B->mix_aout offset:0 atIndex:0];
                [enc setBuffer:B->mix_gatev offset:0 atIndex:1];
                [enc setBuffer:B->mix_aout offset:0 atIndex:2];
                [enc setBytes:&tot length:sizeof(tot) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ml_gemm(enc, C, &L->wo, B->mix_aout, 0, B->mix_out, 0, Tc);
            {
                const uint32_t tot = Tc * hcd;
                [enc setComputePipelineState:C->hccomb_b];
                [enc setBuffer:B->res offset:res_off atIndex:0];
                [enc setBuffer:B->mix_out offset:0 atIndex:1];
                [enc setBuffer:B->mix_inj offset:0 atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc setBytes:&hc length:sizeof(hc) atIndex:4];
                [enc setBytes:&Tc length:sizeof(Tc) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ml_ffn_pre_batch(enc, C, L, B, t0, Tc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;
            if (cb.GPUEndTime > cb.GPUStartTime) {
                const double dt = cb.GPUEndTime - cb.GPUStartTime;
                C->prof_gpu_mix += dt;
                C->prof_gpu_mix_attn += dt;
            }
            C->prof_cbs_mix++;
        }
    }
    return true;
}

typedef struct {
    uint32_t n_ch;
    uint32_t k;
    uint32_t dil;
    uint32_t T;
} ml_conv_dil_args;

typedef struct {
    sg_ple_cache   *pc;
    const sg_hparams *h;
    const uint32_t *tokens;
    uint32_t        T;
    int64_t        *prev_tok;
    float          *rows_host;
    bool            ok;
} ml_ple_async;

static void *ml_ple_async_fn(void *arg) {
    ml_ple_async *pa = (ml_ple_async *)arg;
    pa->ok = sg_ple_fetch_batch(pa->pc, pa->h, pa->tokens, pa->T, pa->prev_tok, pa->rows_host);
    return NULL;
}

static bool ml_ple_batch_gpu(ml_ctx *C, ml_layer *L, ml_act *A, ml_batch *B,
                             const float *rows_host, uint32_t T) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const uint32_t pn = h->ple_n_heads * h->ple_head_dim;
    const float inv = 1.0f / sqrtf((float)n);
    bool ok = true;
    for (uint32_t t0 = 0; t0 < T && ok; t0 += ML_MIX_CHUNK) {
        const uint32_t Tc = T - t0 < ML_MIX_CHUNK ? T - t0 : ML_MIX_CHUNK;
        const NSUInteger res_off = (NSUInteger)t0 * hcd * sizeof(float);
        memcpy([B->mix_ple_emb contents], rows_host + (size_t)t0 * pn,
               (size_t)Tc * pn * sizeof(float));
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ml_gemm(enc, C, &L->ple_k, B->mix_ple_emb, 0, B->mix_xn, 0, Tc);
        ml_gemm(enc, C, &L->ple_v, B->mix_ple_emb, 0, B->mix_mixed, 0, Tc);
        {
            [enc setComputePipelineState:C->grms_b];
            [enc setBuffer:B->mix_xn offset:0 atIndex:0];
            [enc setBuffer:L->ple_norm_k offset:0 atIndex:1];
            [enc setBuffer:B->mix_xn offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Tc * hc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            [enc setComputePipelineState:C->grms_b];
            [enc setBuffer:B->res offset:res_off atIndex:0];
            [enc setBuffer:L->ple_norm_q offset:0 atIndex:1];
            [enc setBuffer:B->mix_gate offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Tc * hc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            [enc setComputePipelineState:C->ple_gate_b];
            [enc setBuffer:B->mix_xn offset:0 atIndex:0];
            [enc setBuffer:B->mix_gate offset:0 atIndex:1];
            [enc setBuffer:B->mix_mixed offset:0 atIndex:2];
            [enc setBuffer:B->mix_ple_gated offset:0 atIndex:3];
            [enc setBytes:&n length:sizeof(n) atIndex:4];
            [enc setBytes:&hc length:sizeof(hc) atIndex:5];
            [enc setBytes:&inv length:sizeof(inv) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Tc * hc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        {
            [enc setComputePipelineState:C->grms_b];
            [enc setBuffer:B->mix_ple_gated offset:0 atIndex:0];
            [enc setBuffer:L->ple_norm_c offset:0 atIndex:1];
            [enc setBuffer:B->mix_xn offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc setBytes:&hc length:sizeof(hc) atIndex:4];
            [enc setBytes:&h->eps length:sizeof(h->eps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Tc * hc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            const ml_conv_dil_args ca = { hcd, h->ple_conv_kernel, h->ple_ngram, Tc };
            [enc setComputePipelineState:C->conv_dil_b];
            [enc setBuffer:B->mix_xn offset:0 atIndex:0];
            [enc setBuffer:L->ple_conv_w offset:0 atIndex:1];
            [enc setBuffer:A->ple_hist offset:0 atIndex:2];
            [enc setBuffer:B->mix_gate offset:0 atIndex:3];
            [enc setBytes:&ca length:sizeof(ca) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((hcd + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            const uint32_t tot = Tc * hcd;
            [enc setComputePipelineState:C->add2];
            [enc setBuffer:B->res offset:res_off atIndex:0];
            [enc setBuffer:B->mix_ple_gated offset:0 atIndex:1];
            [enc setBuffer:B->mix_gate offset:0 atIndex:2];
            [enc setBytes:&tot length:sizeof(tot) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) ok = false;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            const double dt = cb.GPUEndTime - cb.GPUStartTime;
            C->prof_gpu_mix += dt;
            C->prof_gpu_mix_recr += dt;
        }
        C->prof_cbs_mix++;
    }
    return ok;
}

static bool ml_prefill(ml_ctx *C, ml_store *S, ml_layer *LS, ml_layer_state *ST,
                       ml_act *A, ml_batch *B, const uint32_t *tokens, uint32_t T,
                       uint32_t pos0, int64_t *prev_tok) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hc = h->n_hc, hcd = h->n_embd_out;
    const bool batch_mix = (getenv("SG_NO_BATCH_MIX") == NULL && T >= 8 &&
                            C->gdn_pf != nil && h->ssm_d_state % 32 == 0 && h->ssm_d_state <= 256);
    // Start Layer-1 PLE SSD fetch concurrently with embedding upload + Layer 0.
    // Layer 0 never touches prev_tok, so this is race-free.
    ml_ple_async pa;
    memset(&pa, 0, sizeof(pa));
    pthread_t ple_th;
    bool ple_started = false;
    if (batch_mix && h->has_ple && h->ple_layer > 0 && h->ple_layer < h->n_layer &&
        LS[h->ple_layer].ple_cache != NULL) {
        const uint32_t pn = h->ple_n_heads * h->ple_head_dim;
        pa.rows_host = malloc((size_t)T * pn * sizeof(float));
        if (pa.rows_host != NULL) {
            pa.pc = LS[h->ple_layer].ple_cache;
            pa.h = h;
            pa.tokens = tokens;
            pa.T = T;
            pa.prev_tok = prev_tok;
            if (pthread_create(&ple_th, NULL, ml_ple_async_fn, &pa) == 0) {
                ple_started = true;
            } else {
                free(pa.rows_host);
                pa.rows_host = NULL;
            }
        }
    }
    const sg_gguf_tensor_info *te = sg_model_find(C->m, "token_embd.weight");
    const uint64_t row_bytes = sg_gguf_tensor_nbytes(te) / te->dims[1];
    const uint8_t *emb_tab = sg_gguf_tensor_data(C->m->g, te);
    float *embd = malloc(n * sizeof(float));
    bool ok = embd != NULL && T > 0 && T <= ML_UB;
    if (ok && B->res.storageMode == MTLStorageModePrivate) {
        float *bres = (float *)[B->res_stage contents];
        for (uint32_t t0 = 0; t0 < T && ok; t0 += ML_MIX_CHUNK) {
            const uint32_t Tc = T - t0 < ML_MIX_CHUNK ? T - t0 : ML_MIX_CHUNK;
            for (uint32_t t = 0; t < Tc && ok; t++) {
                if (!sg_dequant_row(te->type, emb_tab + (size_t)tokens[t0 + t] * row_bytes, embd, n)) {
                    ok = false;
                    break;
                }
                for (uint32_t s = 0; s < hc; s++) {
                    memcpy(bres + (size_t)t * hcd + (size_t)s * n, embd, n * sizeof(float));
                }
            }
            if (!ok) break;
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:B->res_stage sourceOffset:0 toBuffer:B->res
                destinationOffset:(NSUInteger)t0 * hcd * sizeof(float)
                          size:(NSUInteger)Tc * hcd * sizeof(float)];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) ok = false;
        }
    } else if (ok) {
        float *bres = (float *)[B->res contents];
        for (uint32_t t = 0; t < T && ok; t++) {
            if (!sg_dequant_row(te->type, emb_tab + (size_t)tokens[t] * row_bytes, embd, n)) {
                ok = false;
                break;
            }
            for (uint32_t s = 0; s < hc; s++) {
                memcpy(bres + (size_t)t * hcd + (size_t)s * n, embd, n * sizeof(float));
            }
        }
    }
    for (uint32_t il = 0; il < h->n_layer && ok; il++) {
        ml_layer *L = &LS[il];
        ml_state_use(A, &ST[il], !h->is_recr[il]);
        const double tm = now_s();
        const bool ple_layer = h->has_ple && il == h->ple_layer;
        if (L->is_recr && ple_layer && batch_mix && L->ple_cache != NULL) {
            const double tp0 = now_s();
            if (ple_started) {
                pthread_join(ple_th, NULL);
                ple_started = false;
                ok = pa.ok && ml_ple_batch_gpu(C, L, A, B, pa.rows_host, T);
                free(pa.rows_host);
                pa.rows_host = NULL;
            } else {
                const uint32_t pn = h->ple_n_heads * h->ple_head_dim;
                float *rh = malloc((size_t)T * pn * sizeof(float));
                ok = rh != NULL &&
                     sg_ple_fetch_batch(L->ple_cache, h, tokens, T, prev_tok, rh) &&
                     ml_ple_batch_gpu(C, L, A, B, rh, T);
                free(rh);
            }
            const double tp1 = now_s();
            C->prof_wall_ple += tp1 - tp0;
            if (ok) {
                ok = ml_mix_ssm_batch(C, L, A, B, T);
                C->prof_wall_ssm += now_s() - tp1;
            }
        } else if (L->is_recr && !ple_layer && batch_mix) {
            ok = ml_mix_ssm_batch(C, L, A, B, T);
            C->prof_wall_ssm += now_s() - tm;
        } else if (L->is_recr && !ple_layer) {
            // Pure SSM layer: every token's mixer + router runs GPU-side in one
            // command buffer; vcopy moves the per-token residual/ffn inputs
            // between the batch arrays and the shared scratch.
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t t = 0; t < T && ok; t++) {
                const ml_pf_dst pf = { B, t };
                ok = ml_mix_ssm_encode(enc, C, L, A, tokens[t], prev_tok, true, &pf);
            }
            [enc endEncoding];
            [cb commit];
            if (ok) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) ok = false;
            }
            C->prof_wall_ssm += now_s() - tm;
        } else if (!L->is_recr && ml_attn_can_gpu_fast(C, L, A, pos0 + T - 1) && batch_mix) {
            ok = ml_mix_attn_batch(C, L, A, B, T, pos0);
            C->prof_wall_attn += now_s() - tm;
        } else if (!L->is_recr && ml_attn_can_gpu_fast(C, L, A, pos0 + T - 1)) {
            // Full-attention layer with GPU QSA + GQA Split-K: all T tokens
            // run inside one command buffer with zero host readbacks.
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t t = 0; t < T && ok; t++) {
                const ml_pf_dst pf = { B, t };
                ok = ml_attn_encode_gpu(enc, C, L, A, pos0 + t, true, &pf);
            }
            [enc endEncoding];
            [cb commit];
            if (ok) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) ok = false;
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    C->prof_gpu_mix += cb.GPUEndTime - cb.GPUStartTime;
                    C->prof_gpu_mix_attn += cb.GPUEndTime - cb.GPUStartTime;
                }
                C->prof_cbs_mix++;
            }
        } else {
            for (uint32_t t = 0; t < T && ok; t++) {
                const ml_pf_dst pf = { B, t };
                ok = ml_mix(C, L, A, tokens[t], pos0 + t, prev_tok, NULL, true, &pf);
            }
        }
        C->prof_mix += now_s() - tm;
        if (!ok) break;
        const double tb = now_s();
        ok = ml_ffn_batch(C, L, S, B, T);
        C->prof_ffn += now_s() - tb;
    }
    if (ok) {
        // Leave the last prompt token's final residual in A->res for the head.
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be copyFromBuffer:B->res sourceOffset:(NSUInteger)(T - 1) * hcd * sizeof(float)
                  toBuffer:A->res destinationOffset:0 size:(NSUInteger)hcd * sizeof(float)];
        [be endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        A->res_dirty = false;
        if (cb.status == MTLCommandBufferStatusError) ok = false;
    }
    if (ple_started) {
        pthread_join(ple_th, NULL);
        free(pa.rows_host);
        pa.rows_host = NULL;
    }
    free(embd);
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

static void ml_gen_free_state(ml_layer *LS, ml_layer_state *ST, uint32_t n_layer,
                              sg_ple_cache *pc) {
    if (ST != NULL) {
        for (uint32_t il = 0; il < n_layer; il++) {
            free(ST[il].sel);
            free(ST[il].idx_raw_h);
            free(ST[il].idx_pool_h);
            free(ST[il].pool_score_h);
        }
    }
    if (pc != NULL) sg_ple_cache_free(pc);
    free(LS);
    free(ST);
}

static int ml_gen_fail(ml_layer *LS, ml_layer_state *ST, uint32_t n_layer, sg_ple_cache *pc) {
    ml_gen_free_state(LS, ST, n_layer, pc);
    return 1;
}

static int ml_gen(ml_ctx *C, ml_store *S, const uint32_t *prompt, uint32_t n_prompt,
                  uint32_t n_gen, const uint32_t *oracle, uint32_t ub_in, uint32_t fill_kv) {
    const sg_hparams *h = C->h;
    const uint32_t n = h->n_embd, hcd = h->n_embd_out;
    const uint32_t ctx = C->ctx_len ? C->ctx_len : ML_CTX;
    if (n_gen == 0) return 0;
    uint32_t kv_dim = 0;
    const sg_kv_type kvt = ml_kv_eff(C);
    if (!ml_kv_dim(h, &kv_dim) || (kvt != SG_KV_F32 && !ml_q8_layout(h, kv_dim))) {
        printf("gen: unsupported KV layout (hd=%u nkv=%u kv=%s)\n",
               h->n_embd_head_k, h->n_head_kv, ml_kv_type_name(kvt));
        return 1;
    }
    const uint64_t required = (uint64_t)fill_kv + n_prompt + (uint64_t)n_gen;
    if (required - 1 >= ctx) {
        printf("gen: %llu positions (fill %u + prompt %u + gen %u) exceed ctx %u\n",
               (unsigned long long)required, fill_kv, n_prompt, n_gen, ctx);
        return 1;
    }
    // Per-layer ST entries own the KV/QSA state; do not allocate unused
    // fixed-capacity F32 copies in the activation scratch object.
    C->per_layer_state = true;
    ml_act A;
    if (!ml_act_init(C, &A)) {
        printf("gen: activation allocation failed\n");
        return 1;
    }
    // ml_gen uses per-layer ST[il] host arrays via ml_state_use, so release A's.
    free(A.sel); A.sel = NULL;
    free(A.idx_raw_h); A.idx_raw_h = NULL;
    free(A.idx_pool_h); A.idx_pool_h = NULL;
    free(A.pool_score_h); A.pool_score_h = NULL;
    ml_layer *LS = calloc(h->n_layer, sizeof(ml_layer));
    ml_layer_state *ST = calloc(h->n_layer, sizeof(ml_layer_state));
    char gerr[256];
    sg_ple_cache *pc = sg_ple_cache_for_model(C->m, 4096, gerr, sizeof(gerr));
    if (LS == NULL || ST == NULL || pc == NULL) {
        printf("gen: allocation failed%s%s\n", pc == NULL ? ": " : "", pc == NULL ? gerr : "");
        return ml_gen_fail(LS, ST, h->n_layer, pc);
    }
    int failures = 0;
    const double t_setup = now_s();
    for (uint32_t il = 0; il < h->n_layer; il++) {
        if (!ml_layer_load(C, &LS[il], il, S) || !ml_state_init(C, &ST[il], il)) {
            printf("gen: layer %u setup failed\n", il);
            return ml_gen_fail(LS, ST, h->n_layer, pc);
        }
        LS[il].ple_cache = pc;
        LS[il].wave = h->n_expert_used;
    }
    ml_out_head H;
    if (!ml_head_load(C, &H)) {
        printf("gen: output head load failed\n");
        return ml_gen_fail(LS, ST, h->n_layer, pc);
    }
    sg_gguf_shed_cache(C->m->g);
    printf("gen: layer+head setup %.1f s (ctx=%u, kv=%s)\n",
           now_s() - t_setup, ctx, ml_kv_type_name(kvt));

    // Optional synthetic KV + QSA pool pre-population for long-context (e.g. 128k)
    // decode and QSA selection benchmarks without hours of sequential prefill.
    if (fill_kv > 0) {
        const double t_fill = now_s();
        const uint32_t idx_dim = h->indexer_head_size;
        const size_t row_b = (size_t)ml_kv_row_bytes(kvt, kv_dim);
        const uint32_t tile_rows = 256;
        if (row_b % 4 != 0) {
            printf("gen: %s synthetic fill row is not 4-byte aligned\n", ml_kv_type_name(kvt));
            return ml_gen_fail(LS, ST, h->n_layer, pc);
        }
        if (row_b == 0 || row_b > SIZE_MAX / tile_rows) {
            printf("gen: fill-kv row size overflow\n");
            return ml_gen_fail(LS, ST, h->n_layer, pc);
        }
        id<MTLBuffer> tile_f32 = [C->dev newBufferWithLength:(NSUInteger)((size_t)tile_rows * kv_dim * sizeof(float))
                                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> tile = [C->dev newBufferWithLength:(NSUInteger)(tile_rows * row_b)
                                                options:MTLResourceStorageModePrivate];
        if (tile_f32 == nil || tile == nil) {
            printf("gen: fill-kv staging alloc failed\n");
            return ml_gen_fail(LS, ST, h->n_layer, pc);
        }
        uint32_t fseed = 0x128000u;
        {
            float *tp = (float *)[tile_f32 contents];
            for (size_t i = 0; i < (size_t)tile_rows * kv_dim; i++) tp[i] = frand(&fseed) * 0.25f;
            id<MTLCommandBuffer> qcb = [C->queue commandBuffer];
            id<MTLComputeCommandEncoder> qenc = [qcb computeCommandEncoder];
            const uint32_t kv_blocks = kv_dim / 32;
            const uint32_t kvt_u = (uint32_t)kvt;
            [qenc setComputePipelineState:C->kv_wq];
            for (uint32_t r = 0; r < tile_rows; r++) {
                [qenc setBuffer:tile_f32 offset:(NSUInteger)((size_t)r * kv_dim * sizeof(float)) atIndex:0];
                [qenc setBuffer:tile offset:0 atIndex:1];
                [qenc setBytes:&r length:sizeof(r) atIndex:2];
                [qenc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
                [qenc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:4];
                [qenc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [qenc endEncoding];
            [qcb commit];
            [qcb waitUntilCompleted];
            if (qcb.status == MTLCommandBufferStatusError) {
                printf("gen: fill-kv quantize tile failed\n");
                return ml_gen_fail(LS, ST, h->n_layer, pc);
            }
        }
        uint32_t n_attn_filled = 0;
        for (uint32_t il = 0; il < h->n_layer; il++) {
            if (h->is_recr[il]) continue;
            n_attn_filled++;
            id<MTLCommandBuffer> cb = [C->queue commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (uint64_t r0 = 0; r0 < (uint64_t)fill_kv;) {
                const uint64_t remaining = (uint64_t)fill_kv - r0;
                const uint32_t rn = remaining < tile_rows ? (uint32_t)remaining : tile_rows;
                const NSUInteger off = (NSUInteger)(r0 * (uint64_t)row_b);
                const NSUInteger sz  = (NSUInteger)((uint64_t)rn * row_b);
                [be copyFromBuffer:tile sourceOffset:0 toBuffer:ST[il].kv destinationOffset:off size:sz];
                [be copyFromBuffer:tile sourceOffset:0 toBuffer:ST[il].vv destinationOffset:off size:sz];
                r0 += rn;   // always advances; no uint32 wraparound at large fill_kv
            }
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                printf("gen: fill-kv blit failed at layer %u\n", il);
                return ml_gen_fail(LS, ST, h->n_layer, pc);
            }
            const uint32_t ratio = h->compress_ratio[il];
            if (ratio == 0) continue;   // full attention has no QSA pool
            const uint32_t n_pool = fill_kv / ratio;
            if (ST[il].idx_pool_gpu != nil && n_pool > 0) {
                // Fast GPU blit of 256-block FP16 unit-norm pooled key tile.
                const uint32_t ptile = 256;
                const size_t prow_b = (size_t)idx_dim * sizeof(uint16_t);
                id<MTLBuffer> pbuf = [C->dev newBufferWithLength:(NSUInteger)(ptile * prow_b)
                                                       options:MTLResourceStorageModeShared];
                if (pbuf == nil) return ml_gen_fail(LS, ST, h->n_layer, pc);
                __fp16 *pp = (__fp16 *)[pbuf contents];
                for (uint32_t p = 0; p < ptile; p++) {
                    float tmp[512], ss = 0.0f;
                    for (uint32_t d = 0; d < idx_dim; d++) {
                        tmp[d] = frand(&fseed);
                        ss += tmp[d] * tmp[d];
                    }
                    const float inv = 1.0f / sqrtf(ss + 1e-6f);
                    for (uint32_t d = 0; d < idx_dim; d++) {
                        pp[(size_t)p * idx_dim + d] = (__fp16)(tmp[d] * inv);
                    }
                }
                id<MTLCommandBuffer> pcb = [C->queue commandBuffer];
                id<MTLBlitCommandEncoder> pbe = [pcb blitCommandEncoder];
                for (uint32_t p0 = 0; p0 < n_pool; p0 += ptile) {
                    const uint32_t pn = n_pool - p0 < ptile ? n_pool - p0 : ptile;
                    [pbe copyFromBuffer:pbuf sourceOffset:0
                               toBuffer:ST[il].idx_pool_gpu
                      destinationOffset:(NSUInteger)((size_t)p0 * prow_b)
                                   size:(NSUInteger)((size_t)pn * prow_b)];
                }
                [pbe endEncoding];
                [pcb commit];
                [pcb waitUntilCompleted];
                if (pcb.status == MTLCommandBufferStatusError) {
                    printf("gen: fill-kv QSA pool blit failed at layer %u\n", il);
                    return ml_gen_fail(LS, ST, h->n_layer, pc);
                }
            }
            // The next pool block may straddle the synthetic/actual boundary.
            // Seed the raw ring with the synthetic tail; actual tokens overwrite
            // their slots as they are processed, leaving a complete input block.
            const uint32_t raw_start = fill_kv > ratio ? fill_kv - ratio : 0;
            for (uint32_t p = raw_start; p < fill_kv; p++) {
                float *raw = ST[il].idx_raw_h + (size_t)(p % ratio) * idx_dim;
                for (uint32_t d = 0; d < idx_dim; d++) raw[d] = frand(&fseed);
            }
            if (ST[il].idx_raw_gpu != nil) {
                const NSUInteger rbytes = (NSUInteger)((size_t)ratio * idx_dim * sizeof(float));
                id<MTLBuffer> rstage = [C->dev newBufferWithBytes:ST[il].idx_raw_h
                                                           length:rbytes
                                                          options:MTLResourceStorageModeShared];
                if (rstage != nil) {
                    id<MTLCommandBuffer> rcb = [C->queue commandBuffer];
                    id<MTLBlitCommandEncoder> rbe = [rcb blitCommandEncoder];
                    [rbe copyFromBuffer:rstage sourceOffset:0 toBuffer:ST[il].idx_raw_gpu
                      destinationOffset:0 size:rbytes];
                    [rbe endEncoding];
                    [rcb commit];
                    [rcb waitUntilCompleted];
                }
            }
        }
        printf("gen: pre-filled %u KV positions (%u attn layers, %.2f GiB %s) + QSA pool in %.2f s\n",
               fill_kv, n_attn_filled,
               (double)n_attn_filled * 2.0 * (double)fill_kv * (double)row_b / 1073741824.0,
               ml_kv_type_name(kvt), now_s() - t_fill);
    }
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

    ml_batch B;
    if (!ml_batch_init(C, &B)) {
        printf("gen: batch allocation failed\n");
        return ml_gen_fail(LS, ST, h->n_layer, pc);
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
    uint32_t pos = (uint32_t)((uint64_t)fill_kv + n_prompt), mism = 0;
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
        for (int c = 0; c < 3; c++) {
            uint32_t lim = (uint32_t)((double)S->cls[c].n_slots * f);
            if (lim < 2) lim = 2;
            if (lim < S->cls[c].n_slots) S->limit[c] = lim;
        }
        printf("cache: %.0f%% of slots swap (SG_SWAP_FRAC)\n", f * 100.0);
    }
    const uint64_t h2d0 = S->bytes_h2d, d2h0 = S->bytes_d2h;
    const bool cold_base = S->cold_on;
    // ---- prompt through the grouped prefill path ----
    const double t_pre = now_s();
    {
        uint32_t t0 = 0;
        uint32_t cur_ub = ub;
        while (t0 < n_prompt && failures == 0) {
            const uint32_t tn = n_prompt - t0 < cur_ub ? n_prompt - t0 : cur_ub;
            const double t_u0 = now_s();
            if (!ml_prefill(C, S, LS, ST, &A, &B, prompt + t0, tn,
                            (uint32_t)((uint64_t)fill_kv + t0), prev_tok)) {
                printf("\ngen: prefill failed at pos %llu\n",
                       (unsigned long long)((uint64_t)fill_kv + t0));
                failures++;
                break;
            }
            t0 += tn;
            const uint32_t u_us = (uint32_t)((now_s() - t_u0) * 1e6);
            const uint32_t pre_hit_x10 = S->pre_groups
                ? (uint32_t)(1000.0 * (double)S->pre_hits / (double)S->pre_groups) : 0;
            const sg_gov_ctrl gc = sg_gov_step(
                C->gov, SG_GOV_PHASE_PREFILL, t0, u_us, tn, pre_hit_x10,
                ml_parallel_copy(S), S->cold_on, true, C->m->g);
            cur_ub = (gc.ub_cap > 0 && gc.ub_cap < ub) ? gc.ub_cap : ub;
            S->parallel_override = gc.parallel_stage;
            S->cold_on = gc.cold_mode >= 0 ? (gc.cold_mode != 0) : cold_base;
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
    pend.cb = nil;
    pend.mix_cb = nil;
    pend.mix_is_recr = false;
    pend.L = NULL;
    bool pend_live = false;
    // SG_NO_EARLY_COMMIT=1: finish each deferred FFN after the next mixer's
    // wait (the old order) instead of overlapping it with the mixer.
    const bool early_commit = getenv("SG_NO_EARLY_COMMIT") == NULL;
    const double t_dec = now_s();
    double prev_wall = t_dec, prev_gpu = 0.0, prev_stage = 0.0, prev_plan = 0.0,
           prev_enc = 0.0, prev_commit = 0.0, prev_h2d = 0.0;
    uint32_t dump_i = 0;
    prev_gpu = C->prof_gpu_ffn + C->prof_gpu_mix + C->prof_gpu_head;
    prev_stage = S->stage_time; prev_plan = C->prof_plan; prev_enc = C->prof_enc;
    prev_commit = C->prof_commit; prev_h2d = S->bytes_h2d;
    const uint32_t pos_dec0 = pos;
    sg_prof_begin();
    for (uint32_t i = 0; i < n_gen && failures == 0; i++) {
        const double t_tok0 = now_s();
        id<MTLCommandBuffer> cb = [C->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ml_hc_final(enc, C, &H, &A);
        ml_mv_fast(C, enc, &H.lm_head, A.mixed, 0, H.logits, 0);
        [enc endEncoding];
        [cb commit];
        // Pipeline the last layer's deferred FFN commit with the 4.9 ms lm_head.
        if (pend_live) {
            if (!ml_ffn_end(C, &pend)) failures++;
            pend_live = false;
        }
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            printf("\ngen: head command buffer failed at token %u\n", i);
            failures++;
            break;
        }
        if (cb.GPUEndTime > cb.GPUStartTime) {
            C->prof_gpu_head += cb.GPUEndTime - cb.GPUStartTime;
        }
        if (failures != 0) break;
        const float *logits = (const float *)[H.logits contents];
        uint32_t best = 0;
        for (uint32_t v = 1; v < h->n_vocab; v++) {
            if (logits[v] > logits[best]) best = v;
        }
        const uint32_t expect = oracle[i];
        printf(" %u%s", best, best == expect ? "" : "*");
        fflush(stdout);
        if (best != expect) mism++;
        if (i + 1 < n_gen) {
            // SG_FREE_RUN=1 feeds back the GPU's own token instead of the
            // oracle's: long decodes then follow natural routing, and runs are
            // compared to each other rather than to the oracle ids
            static int free_run = -1;
            if (free_run < 0) free_run = getenv("SG_FREE_RUN") != NULL;
            const uint32_t next = free_run ? best : expect;
            if (!sg_dequant_row(te->type, emb_tab + (size_t)next * row_bytes, embd, n)) {
                failures++;
                break;
            }
            for (uint32_t s = 0; s < h->n_hc; s++) {
                memcpy(res_host + (size_t)s * n, embd, n * sizeof(float));
            }
            ml_set_res(&A, res_host, hcd);
            bool ok = true;
            for (uint32_t il = 0; il < h->n_layer && ok; il++) {
                const double t_l = now_s();
                ml_state_use(&A, &ST[il], !h->is_recr[il]);
                if (early_commit) {
                    C->pend = &pend;
                    C->pend_live = pend_live;
                }
                ok = ml_mix(C, &LS[il], &A, next, pos, prev_tok, NULL, true, NULL);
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
            pos++;
            if (!ok) {
                if (pend_live) {
                    (void)ml_ffn_end(C, &pend);
                    pend_live = false;
                }
                printf("\ngen: forward failed at pos %u\n", pos - 1);
                failures++;
                break;
            }
        }
        {
            const uint32_t step_us = (uint32_t)((now_s() - t_tok0) * 1e6);
            const uint64_t dh_now = S->hits - hits_pre;
            const uint64_t dm_now = S->misses - miss_pre;
            const uint32_t hit_x10 = (dh_now + dm_now)
                ? (uint32_t)(1000.0 * (double)dh_now / (double)(dh_now + dm_now)) : 0;
            const sg_gov_ctrl gc = sg_gov_step(
                C->gov, SG_GOV_PHASE_DECODE, (uint64_t)(i + 1), step_us, 1, hit_x10,
                ml_parallel_copy(S), S->cold_on, i + 1 < n_gen, C->m->g);
            S->parallel_override = gc.parallel_stage;
            S->cold_on = gc.cold_mode >= 0 ? (gc.cold_mode != 0) : cold_base;
        }
    }
    sg_gov_set_phase(C->gov, SG_GOV_PHASE_IDLE);
    if (pend_live) {
        if (!ml_ffn_end(C, &pend)) failures++;
        pend_live = false;
    }
    printf("\n");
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
    printf("gen: %u positions, %u/%u generated tokens mismatched vs CPU %s\n",
           pos, mism, n_gen, mism == 0 && failures == 0 ? "OK" : "FAIL");
    sg_ple_stats ps;
    sg_ple_cache_stats(pc, &ps);
    const double dec_mix = C->prof_mix - pre_mix, dec_ffn = C->prof_ffn - pre_ffn;
    {
        const uint32_t n_dec = pos > pos_dec0 ? pos - pos_dec0 : 1;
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
        const uint32_t n_dec = pos > pos_dec0 ? pos - pos_dec0 : 1;
        const uint32_t n_run = n_prompt + n_dec;
        printf("gen: prefill %.2f s (mixer %.2f [ple %.2f ssm %.2f attn %.2f], ffn %.2f) | decode %.2f s/pos "
               "(mixer %.2f, ffn %.2f) | total %.2f s/pos\n",
               C->prof_prefill, pre_mix, C->prof_wall_ple, C->prof_wall_ssm, C->prof_wall_attn,
               pre_ffn, (now_s() - t_dec) / n_dec,
               dec_mix, dec_ffn, (C->prof_prefill + (now_s() - t_dec)) / (double)n_run);
    }
    const uint64_t page_lookups = ps.req;
    printf("gen: ple %llu rows (%llu row hits, %llu row misses, %.1f%% hit), "
           "%llu page lookups (%llu page hits, %.1f%% hit), %llu page reads "
           "(%.2f MiB) in %llu preadv\n",
           (unsigned long long)(ps.row_hit + ps.row_miss),
           (unsigned long long)ps.row_hit, (unsigned long long)ps.row_miss,
           (ps.row_hit + ps.row_miss)
               ? 100.0 * (double)ps.row_hit / (double)(ps.row_hit + ps.row_miss) : 0.0,
           (unsigned long long)page_lookups, (unsigned long long)ps.hit,
           page_lookups ? 100.0 * (double)ps.hit / (double)page_lookups : 0.0,
           (unsigned long long)ps.read, (double)ps.bytes / 1048576.0,
           (unsigned long long)ps.calls);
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
    ml_gen_free_state(LS, ST, h->n_layer, pc);
    return (int)(failures + mism);
}

static void ml_store_cleanup(ml_store *S) {
    for (int c = 0; c < 3; c++) {
        free(S->owner[c]);
        S->owner[c] = NULL;
        free(S->slots[c]);
        S->slots[c] = NULL;
    }
    free(S->loc);
    S->loc = NULL;
    free(S->freq);
    S->freq = NULL;
    for (uint32_t c = 0; c < S->n_host_chunks; c++) {
        S->host_chunks[c] = nil;
        if (S->host_wired[c] != NULL) {
            munlock(S->host_wired[c], ML_HOST_CHUNK);
            free(S->host_wired[c]);
            S->host_wired[c] = NULL;
        }
    }
    S->n_host_chunks = 0;
}

int sg_metal_slabs(sg_model *m, uint32_t headroom_mb, bool wave_test, uint32_t n_gen,
                   const uint32_t *oracle_in, uint32_t ub, const uint32_t *prompt_in,
                   uint32_t n_prompt_in, uint32_t ctx_len_in, uint32_t fill_kv,
                   sg_kv_type kv_type_in) {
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

        // Align fill_kv down to compress_ratio so pooled QSA blocks stay aligned.
        if (fill_kv > 0) {
            uint32_t max_ratio = 1;
            for (uint32_t il = 0; il < h->n_layer; il++) {
                if (!h->is_recr[il] && h->compress_ratio[il] > max_ratio) {
                    max_ratio = h->compress_ratio[il];
                }
            }
            fill_kv = (fill_kv / max_ratio) * max_ratio;
        }
        uint32_t ctx_len = ctx_len_in;
        const uint64_t min_ctx64 = (uint64_t)fill_kv + n_prompt + (uint64_t)n_gen + 8;
        if (min_ctx64 > UINT32_MAX) {
            printf("metal-slabs: requested context %llu exceeds uint32 position range\n",
                   (unsigned long long)min_ctx64);
            return 1;
        }
        const uint32_t min_ctx = (uint32_t)min_ctx64;
        if (ctx_len == 0) ctx_len = min_ctx > ML_CTX ? min_ctx : ML_CTX;
        if (ctx_len < min_ctx) ctx_len = min_ctx;
        uint32_t kv_dim_total = 0;
        if (!ml_kv_dim(h, &kv_dim_total)) {
            printf("metal-slabs: invalid KV dimensions (hd=%u nkv=%u)\n",
                   h->n_embd_head_k, h->n_head_kv);
            return 1;
        }
        for (uint32_t il = 0; il < h->n_layer; il++) {
            if (!h->is_recr[il] && h->compress_ratio[il] == 0 && ctx_len > 4096) {
                printf("metal-slabs: full-attention layer %u exceeds the 4096-position "
                       "kernel limit (ctx %u)\n", il, ctx_len);
                return 1;
            }
        }
        // Per-layer FP16 QSA pools are allocated in ml_state_init. Reserve
        // their rounded sizes here as well as the K/V caches.
        uint64_t qsa_bytes = 0;
        bool qsa_budget_ok = true;
        for (uint32_t il = 0; il < h->n_layer; il++) {
            const uint32_t ratio = h->compress_ratio[il];
            if (h->is_recr[il] || ratio == 0 || h->indexer_head_size == 0) continue;
            const uint64_t max_pool = (uint64_t)ctx_len / ratio + 8;
            uint64_t pool_elems = 0, pool_bytes = 0;
            if (!ml_u64_mul(max_pool, (uint64_t)h->indexer_head_size, &pool_elems) ||
                !ml_u64_mul(pool_elems, sizeof(uint16_t), &pool_bytes) ||
                pool_bytes > UINT64_MAX - 3) {
                qsa_budget_ok = false;
                break;
            }
            const uint64_t aligned = (pool_bytes + 3) & ~(uint64_t)3;
            if (qsa_bytes > UINT64_MAX - aligned) {
                qsa_budget_ok = false;
                break;
            }
            qsa_bytes += aligned;
        }
        if (!qsa_budget_ok) {
            printf("metal-slabs: QSA pool budget size overflow\n");
            return 1;
        }
        sg_kv_type kv_type = ml_kv_resolve(kv_type_in, ctx_len);
        if (kv_type != SG_KV_F32 && !ml_q8_layout(h, kv_dim_total)) {
            fprintf(stderr, "metal-slabs: %s KV requires hd and kv_dim multiples of 32 "
                            "(hd=%u kv_dim=%u); falling back to F32\n",
                    ml_kv_type_name(kv_type), h->n_embd_head_k, kv_dim_total);
            kv_type = SG_KV_F32;
        }
        if (kv_type != SG_KV_F32 && fill_kv > 0) {
            const uint64_t row_b = ml_kv_row_bytes(kv_type, kv_dim_total);
            if (row_b % 4 != 0) {
                fprintf(stderr, "metal-slabs: %s synthetic fill requires 4-byte-aligned "
                                "copies (row_b=%llu); falling back to F32\n",
                        ml_kv_type_name(kv_type), (unsigned long long)row_b);
                kv_type = SG_KV_F32;
            }
        }

        // The CPU oracle runs first: its state and the expert store are never
        // resident at the same time. A caller can supply it instead (running
        // it here drags the whole model mapping through the page cache right
        // before the store wants that memory).
        uint32_t *oracle = NULL;
        if (gen) {
            oracle = calloc(n_gen, sizeof(uint32_t));
            if (oracle == NULL) return 1;
            if (oracle_in != NULL) {
                memcpy(oracle, oracle_in, n_gen * sizeof(uint32_t));
            } else if (!ml_cpu_oracle(m, prompt, n_prompt, n_gen, oracle)) {
                free(oracle);
                return 1;
            }
            printf("oracle:");
            for (uint32_t i = 0; i < n_gen; i++) printf(" %u", oracle[i]);
            printf("\n");
        }

        // ---- budgets: the 6.5 GiB wall includes scratch and driver headroom
        // 6.5 GiB is the measured safe ceiling with the display on the dGPU;
        // SG_VRAM_GIB raises it when the 5600M is dedicated to compute.
        // Live Mach VM and optional external sengine-gov caps may lower these
        // before mlock so macOS never enters compressor thrashing / swap death.
        sg_gov *gov = sg_gov_open(NULL);
        sg_gov_set_phase(gov, SG_GOV_PHASE_LOAD);
        double vram_gib = 6.5;
        if (getenv("SG_VRAM_GIB") != NULL) vram_gib = atof(getenv("SG_VRAM_GIB"));
        double host_gib = 7.0;
        if (getenv("SG_HOST_GIB") != NULL) host_gib = atof(getenv("SG_HOST_GIB"));
        sg_gov_safe_budgets(gov, &vram_gib, &host_gib);
        const double max_gib = (double)(UINT64_MAX / (1ull << 30));
        if (!isfinite(vram_gib) || !isfinite(host_gib) ||
            vram_gib <= 0.0 || host_gib <= 0.0 ||
            vram_gib > max_gib || host_gib > max_gib) {
            printf("metal-slabs: invalid VRAM/host budget\n");
            free(oracle);
            sg_gov_close(gov);
            return 1;
        }
        const uint64_t vram_bytes = (uint64_t)(vram_gib * (double)(1ull << 30));
        const uint64_t headroom_bytes = (uint64_t)headroom_mb * 1048576ull;
        if (vram_bytes <= headroom_bytes) {
            printf("metal-slabs: headroom exceeds VRAM budget\n");
            free(oracle);
            sg_gov_close(gov);
            return 1;
        }
        const uint64_t VRAM_BUDGET = vram_bytes - headroom_bytes;
        const uint64_t SCRATCH     = (uint64_t)(0.40 * (double)(1ull << 30));
        uint32_t n_attn_layers = 0;
        for (uint32_t il = 0; il < h->n_layer; il++) if (!h->is_recr[il]) n_attn_layers++;
        const uint64_t kv_dim_b = ml_kv_row_bytes(kv_type, kv_dim_total);
        const uint64_t kv_reserve = 192ull << 20, kv_align = 64ull << 20;
        uint64_t kv_state_bytes = 0, kv_exact = 0;
        const uint64_t kv_layers = (uint64_t)n_attn_layers * 2ull;
        if (!ml_u64_mul((uint64_t)ctx_len, kv_dim_b, &kv_state_bytes) ||
            kv_state_bytes > UINT64_MAX - 3 ||
            !ml_u64_mul(kv_layers, (kv_state_bytes + 3) & ~(uint64_t)3, &kv_exact) ||
            kv_exact > UINT64_MAX - kv_reserve - (kv_align - 1) ||
            qsa_bytes > UINT64_MAX - kv_exact - kv_reserve - (kv_align - 1)) {
            printf("metal-slabs: KV budget size overflow\n");
            free(oracle);
            sg_gov_close(gov);
            return 1;
        }
        kv_exact += qsa_bytes;
        kv_exact += kv_reserve;
        const uint64_t kv_aligned = sg_align_up(kv_exact, kv_align);
        const uint64_t KV_BYTES = kv_aligned;
        const uint64_t HOST_BUDGET = (uint64_t)(host_gib * (double)(1ull << 30));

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

        const uint64_t dense_bytes = sg_align_up(total - experts - ple, SG_SLAB_ALIGN);
        // Compare against the remaining budget instead of adding sizes, so a
        // maliciously large model/context cannot wrap the fit check.
        if (dense_bytes >= VRAM_BUDGET ||
            KV_BYTES >= VRAM_BUDGET - dense_bytes ||
            SCRATCH >= VRAM_BUDGET - dense_bytes - KV_BYTES) {
            printf("dense %.2f GiB does not fit\n", (double)dense_bytes / 1073741824.0);
            free(oracle);
            sg_gov_close(gov);
            return 1;
        }
        const uint64_t arena_bytes = VRAM_BUDGET - dense_bytes - KV_BYTES - SCRATCH;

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
            free(oracle);
            sg_gov_close(gov);
            return 1;
        }

        // wired no-copy host pool; posix_memalign (never malloc) so the pages
        // are page-aligned and ASan redzones cannot corrupt the no-copy bounds
        ml_store S;
        memset(&S, 0, sizeof(S));
        S.parallel_override = -1;
        S.arena = arena_b;
        for (uint32_t c = 0; c < ML_MAX_CHUNKS; c++) {
            if ((uint64_t)(c + 1) * ML_HOST_CHUNK > HOST_BUDGET) break;
            void *p = NULL;
            if (posix_memalign(&p, 4096, ML_HOST_CHUNK) != 0 || p == NULL) break;
            memset(p, 1, ML_HOST_CHUNK);
            if (mlock(p, ML_HOST_CHUNK) != 0) { free(p); break; }
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:p length:ML_HOST_CHUNK
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
            if (b == nil) { munlock(p, ML_HOST_CHUNK); free(p); break; }
            S.host_wired[c] = p;
            S.host_chunks[c] = b;
            S.n_host_chunks++;
        }
        printf("host pool: %u x 256 MiB wired (%.2f GiB)%s\n",
               S.n_host_chunks, (double)S.n_host_chunks / 4.0,
               headroom_mb ? " [headroom requested]" : "");
        // exclusive caching needs every expert record resident somewhere;
        // shrinking the arena pushes experts into the host pool, so reject a
        // budget that cannot hold the full expert set
        if ((uint64_t)arena_bytes + (uint64_t)S.n_host_chunks * ML_HOST_CHUNK < experts) {
            printf("budget rejected: arena %.2f + host %.2f < experts %.2f GiB\n",
                   (double)arena_bytes / 1073741824.0,
                   (double)S.n_host_chunks * ML_HOST_CHUNK / 1073741824.0,
                   (double)experts / 1073741824.0);
            free(oracle);
            ml_store_cleanup(&S);
            sg_gov_close(gov);
            return 1;
        }
        sg_gov_set_footprint(gov, (uint32_t)(VRAM_BUDGET / 1048576ull),
                             (uint32_t)((uint64_t)S.n_host_chunks * (ML_HOST_CHUNK / 1048576ull)),
                             4096);

        // ---- size classes and the equal-slots-per-trunk-layer split ----
        static const uint32_t CLS_LAYER[3] = { 0, 24, 40 };
        uint32_t slot_bytes[3];
        for (int c = 0; c < 3; c++) {
            uint64_t b = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti =
                    sg_model_findf(m, "blk.%u.%s", CLS_LAYER[c], EXP[t]);
                if (ti == NULL) {
                    printf("class %d: missing expert tensor\n", c);
                    free(oracle);
                    ml_store_cleanup(&S);
                    sg_gov_close(gov);
                    return 1;
                }
                b += sg_gguf_tensor_nbytes(ti);
            }
            slot_bytes[c] = (uint32_t)sg_align_up(b / n_exp, SG_SLAB_ALIGN);
        }
        uint32_t n_layer_cls[3] = {0, 0, 0};
        for (uint32_t il = 0; il < h->n_layer; il++) {   // trunk only; MTP waits for M8
            n_layer_cls[il < 24 ? 0 : 1]++;
        }
        // equal slots per trunk layer: p_hit equalizes when slots match, since
        // marginal PCIe saved is p_hit * expert_bytes / expert_bytes.
        // Subtract the 2 bounce slots per class (+ alignment slack) before dividing.
        const uint64_t per_round = (uint64_t)n_layer_cls[0] * slot_bytes[0] +
                                   (uint64_t)n_layer_cls[1] * slot_bytes[1];
        const uint64_t bounce_bytes =
            2ull * ((uint64_t)slot_bytes[0] + slot_bytes[1] + slot_bytes[2]) +
            3ull * SG_SLAB_ALIGN;
        uint32_t per_layer = (arena_bytes > bounce_bytes && per_round > 0)
            ? (uint32_t)((arena_bytes - bounce_bytes) / per_round)
            : 0;
        if (per_layer > n_exp) per_layer = n_exp;
        uint32_t want[3] = { n_layer_cls[0] * per_layer, n_layer_cls[1] * per_layer, 0 };
        sg_slab arena = { NULL, arena_bytes, 0 };
        for (int c = 0; c < 3; c++) {
            want[c] += 2;   // bounce slots so a promote never overwrites a draining victim
            S.cls[c].slot_bytes = slot_bytes[c];
            S.cls[c].n_slots = want[c];
            if (!sg_slab_take(&arena, (uint64_t)want[c] * slot_bytes[c], SG_SLAB_ALIGN,
                              &S.cls[c].base)) {
                printf("class %d: arena carve failed\n", c);
                free(oracle);
                ml_store_cleanup(&S);
                sg_gov_close(gov);
                return 1;
            }
            S.owner[c] = calloc(want[c], sizeof(ml_owner));
            S.limit[c] = want[c];
            printf("class %d (blk %u): slot %u B, %u slots (%u/layer + 2 bounce), base %llu, %.2f GiB\n",
                   c, CLS_LAYER[c], slot_bytes[c], want[c], per_layer,
                   (unsigned long long)S.cls[c].base,
                   (double)want[c] * slot_bytes[c] / 1073741824.0);
        }
        printf("arena %.2f of %.2f GiB used, %llu B free\n",
               (double)arena.used / 1073741824.0, (double)arena.size / 1073741824.0,
               (unsigned long long)sg_slab_remaining(&arena));

        // ---- placement: loc[41][256], VRAM slots first, the rest to host ----
        const uint32_t n_rec = h->n_layer_all * n_exp;
        S.loc = calloc(n_rec, sizeof(ml_loc));
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            uint64_t b = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                if (ti != NULL) b += sg_gguf_tensor_nbytes(ti);
            }
            uint32_t c = 0;
            for (; c < 3; c++) if (sg_align_up(b / n_exp, SG_SLAB_ALIGN) == slot_bytes[c]) break;
            S.cls_of_layer[il] = c < 3 ? c : 0;
        }
        uint64_t host_bytes = 0;
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            const uint32_t c = S.cls_of_layer[il];
            const uint64_t rec = slot_bytes[c];
            uint32_t layer_slots = 0;
            for (uint32_t e = 0; e < n_exp; e++) {
                ml_loc *l = &S.loc[(size_t)il * n_exp + e];
                if (il < h->n_layer && layer_slots < per_layer &&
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
                        printf("host pool full at blk %u expert %u\n", il, e);
                        free(oracle);
                        ml_store_cleanup(&S);
                        sg_gov_close(gov);
                        return 1;
                    }
                    host_bytes += rec;
                }
            }
        }
        uint32_t n_vram = 0, n_host = 0;
        for (uint32_t i = 0; i < n_rec; i++) {
            if (S.loc[i].tier) n_vram++; else n_host++;
        }
        printf("placement: %u vram, %u host (%.2f GiB host records), host pool %.2f GiB\n",
               n_vram, n_host, (double)host_bytes / 1073741824.0, (double)S.host_used / 1073741824.0);

        // ---- load: one tensor at a time, sequentially, scattering slices ----
        uint32_t max_rec = 0;
        for (int c = 0; c < 3; c++) if (slot_bytes[c] > max_rec) max_rec = slot_bytes[c];
        S.max_slot_bytes = max_rec;
        const double t0 = now_s();
        id<MTLBuffer> stage = [dev newBufferWithLength:((NSUInteger)per_layer + 2) * max_rec
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> back = [dev newBufferWithLength:(NSUInteger)max_rec
                                              options:MTLResourceStorageModeShared];
        if (stage == nil || back == nil) {
            printf("staging allocation failed\n");
            free(oracle);
            ml_store_cleanup(&S);
            sg_gov_close(gov);
            return 1;
        }
        uint32_t n_bad = 0;
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            const uint32_t c = S.cls_of_layer[il];
            const uint64_t rec = slot_bytes[c];
            // rank of each vram expert within the layer's staging block, and
            // the global slot each rank belongs to
            uint32_t rank_of[256], slot_of_rank[256];
            uint32_t n_vram_e = 0;
            for (uint32_t e = 0; e < n_exp; e++) {
                const ml_loc *l = &S.loc[(size_t)il * n_exp + e];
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
                const uint8_t *data = sg_gguf_tensor_data(m->g, ti);
                const uint32_t n_rows = t == 2 ? h->n_embd : h->n_ff_exp;
                const uint64_t row_bytes = sg_gguf_tensor_nbytes(ti) / ((uint64_t)n_rows * n_exp);
                const uint64_t proj_bytes = (uint64_t)n_rows * row_bytes;
                if ((proj_off & 255) != 0) {
                    printf("blk %u: projection offset %llu not 256-aligned\n", il,
                           (unsigned long long)proj_off);
                    n_bad++;
                }
                for (uint32_t e = 0; e < n_exp; e++) {
                    const uint8_t *src = data + (size_t)e * proj_bytes;
                    const ml_loc *l = &S.loc[(size_t)il * n_exp + e];
                    if (l->tier == 1) {
                        if ((uint64_t)(rank_of[e] + 1) * rec > (uint64_t)stage.length) {
                            fprintf(stderr, "stage overflow: rank %u rec %llu len %llu\n",
                                    rank_of[e], (unsigned long long)rec,
                                    (unsigned long long)stage.length);
                            abort();
                        }
                        memcpy((uint8_t *)[stage contents] + (size_t)rank_of[e] * rec + proj_off,
                               src, proj_bytes);
                    } else {
                        memcpy(ml_host_ptr(&S, l->host_off) + proj_off, src, proj_bytes);
                    }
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
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    printf("blk %u: vram blit failed\n", il);
                    n_bad++;
                }
            }
        }
        const double t_load = now_s() - t0;

        // ---- verify: every host record against its source, a vram sample ----
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            uint64_t proj_off = 0;
            for (int t = 0; t < 3; t++) {
                const sg_gguf_tensor_info *ti = sg_model_findf(m, "blk.%u.%s", il, EXP[t]);
                if (ti == NULL) continue;
                const uint8_t *data = sg_gguf_tensor_data(m->g, ti);
                const uint32_t n_rows = t == 2 ? h->n_embd : h->n_ff_exp;
                const uint64_t row_bytes = sg_gguf_tensor_nbytes(ti) / ((uint64_t)n_rows * n_exp);
                const uint64_t proj_bytes = (uint64_t)n_rows * row_bytes;
                for (uint32_t e = 0; e < n_exp; e++) {
                    const ml_loc *l = &S.loc[(size_t)il * n_exp + e];
                    if (l->tier == 0 &&
                        memcmp(ml_host_ptr(&S, l->host_off) + proj_off,
                               data + (size_t)e * proj_bytes, proj_bytes) != 0) {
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
        for (uint32_t s = 0; s < 64; s++) {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t il = seed % h->n_layer_all;
            const uint32_t e = (seed >> 8) % n_exp;
            const ml_loc *l = &S.loc[(size_t)il * n_exp + e];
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
        printf("load %.1f s, host verify + %u vram samples: %u bad\n",
               t_load, n_sample, n_bad + n_sample_bad);
        // Shed GGUF mmap pages from macOS UBC now that experts are in VRAM/wired RAM.
        sg_gguf_shed_cache(m->g);

        // ---- cache exercise: forced evictions across every class ----
        for (int c = 0; c < 3; c++) {
            S.slots[c] = calloc(S.cls[c].n_slots, sizeof(ml_slot));
        }
        S.bounce = [dev newBufferWithLength:(NSUInteger)ML_CACHE_BATCH * max_rec
                                  options:MTLResourceStorageModeShared];
        S.stage = [dev newBufferWithLength:(NSUInteger)ML_STAGE_BATCH * max_rec
                                 options:MTLResourceStorageModeShared];
        S.fence = [dev newFence];
        ml_hold(S.fence);
        S.n_layer = h->n_layer;
        S.freq = calloc((size_t)h->n_layer * 256, sizeof(uint16_t));
        S.decay_every = (uint64_t)h->n_layer * h->n_expert_used * 32;   // ~32 tokens
        S.cold_on = getenv("SG_COLD") != NULL && atoi(getenv("SG_COLD")) != 0;
        S.admit_min = 2;
        if (getenv("SG_COLD_MIN") != NULL) {
            const long v = strtol(getenv("SG_COLD_MIN"), NULL, 10);
            S.admit_min = v > 0 ? (uint32_t)v : 0;   // 0 disables the minimum
        }
        if (S.cold_on) {
            printf("cache: decode misses promoted only when hotter than the coldest "
                   "resident, else run from host (SG_COLD=1, admission minimum %u "
                   "routings)\n", S.admit_min);
        } else {
            printf("cache: decode misses always promoted (exclusive swap)\n");
        }
        {
            S.ring_rec = max_rec;
            S.ring = ml_alloc_private(dev, (size_t)2 * ML_STAGE_BATCH * max_rec);
            if (S.ring == nil) {
                printf("prefill staging ring allocation failed\n");
                free(oracle);
                ml_store_cleanup(&S);
                sg_gov_close(gov);
                return 1;
            }
        }
        for (uint32_t il = 0; il < h->n_layer_all; il++) {
            for (uint32_t e = 0; e < n_exp; e++) {
                const ml_loc *l = &S.loc[(size_t)il * n_exp + e];
                if (l->tier == 1) {
                    S.slots[l->cls][l->slot] = (ml_slot){ { (uint16_t)il, (uint16_t)e },
                                                         true, false, 0 };
                }
            }
        }
        if (!gen || getenv("SG_SKIP_STORE_CHECK") == NULL) {
            // pin one expert and prove it survives a storm of evictions
            const double t_ex = now_s();
            if (!ml_cache_fetch(&S, q, 0, 0)) {
                printf("pin fetch failed\n");
                free(oracle);
                ml_store_cleanup(&S);
                sg_gov_close(gov);
                return 1;
            }
            ml_cache_pin(&S, 0, 0);
            uint32_t cseed = 0xC0FFEE;
            bool seq_ok = true;
            for (uint32_t i = 0; i < 4096 && seq_ok; i++) {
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
            for (int c = 0; c < 3; c++) {
                printf("  class %d: %u misses, avg H2D %.3f MiB (slot %.3f), D2H %.2f GiB\n", c,
                       S.miss_cls[c],
                       S.miss_cls[c] ? (double)S.h2d_cls[c] / S.miss_cls[c] / 1048576.0 : 0.0,
                       (double)slot_bytes[c] / 1048576.0, (double)S.d2h_cls[c] / 1073741824.0);
            }
            const uint32_t bad_cache = ml_store_check(&S, q, m, back, arena_b);
            if (!seq_ok || !pin_ok || bad_cache != 0) n_bad++;
        } else {
            printf("cache: startup exercise/check skipped (SG_SKIP_STORE_CHECK=1)\n");
        }
        sg_gguf_shed_cache(m->g);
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
                free(oracle);
                ml_store_cleanup(&S);
                sg_gov_close(gov);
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
            for (int ei = 0; ei < 2; ei++) {
                C.ev_blit[ei] = [dev newEvent];
                C.ev_comp[ei] = [dev newEvent];
                C.ev_seq[ei] = 0;
                ml_hold(C.ev_blit[ei]);
                ml_hold(C.ev_comp[ei]);
            }
            C.m = m;
            C.h = h;
            C.gov = gov;
            C.ctx_len = ctx_len;
            C.fill_kv = fill_kv;
            C.kv_type = kv_type;
            NSError *gerr = nil;
            id<MTLLibrary> glib = load_library(dev, &gerr);
            if (glib == nil || !ml_pipes_init(&C, dev, glib)) {
                printf("gen: pipeline init failed\n");
                free(oracle);
                ml_store_cleanup(&S);
                sg_gov_close(gov);
                return 1;
            }
            n_bad += (uint32_t)ml_gen(&C, &S, prompt, n_prompt, n_gen, oracle, ub, fill_kv);
        }
        free(oracle);
        ml_store_cleanup(&S);
        sg_gov_close(gov);
        return n_bad + n_sample_bad == 0 ? 0 : 1;
    }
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
        printf("mvbench %-28s x,y in Shared host memory: %8.1f us (%.2fx)\n", NAMES[ti],
               best_arm[1] * 1e6, best_arm[1] / best_arm[0]);
        printf("mvbench %-28s %-7s [%u x %u] %7.1f MiB  %8.1f us  %5.0f GB/s  %5.0f Gelem/s\n",
               NAMES[ti], sg_ggml_type_name(ty), n_in, n_out, bytes / 1048576.0, best * 1e6,
               bytes / best / 1e9, (double)n_in * n_out / best / 1e9);

        // Compare type-specialized matvec, rows8, rows4 (both FP32 and h16!).
        const bool ok_r8 = (n_in % 256 == 0) &&
                           (ty == 12 || ty == 13 || ty == 14 || ty == 17 || ty == 18 || ty == 22);
        const bool ok_r4 = (ty == 0 ? (n_in % 128 == 0) : (n_in % 256 == 0)) &&
                           (ty == 0 || ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 17 || ty == 18 || ty == 22);
        for (int h16 = 0; h16 < 2; h16++) {
            for (int kind = 0; kind < 3; kind++) {
                if ((kind == 1 && !ok_r8) || (kind == 2 && !ok_r4)) continue;
                NSString *kname = kind == 0 ? @"matvec" : kind == 1 ? @"matvec_rows" : @"matvec_rows4";
                id<MTLComputePipelineState> ps = pipeline_spec(dev, lib, kname, ty, h16 != 0, &err);
                if (ps == nil) continue;
                const uint32_t rptg = kind == 0 ? 1u : kind == 1 ? 64u : 16u;
                const uint32_t tptg = kind == 0 ? 32u : kind == 1 ? 256u : 128u;
                double br = 1e9;
                for (int rep = 0; rep < 4; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps];
                    [enc setBuffer:wb offset:0 atIndex:0];
                    [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:yb offset:0 atIndex:2];
                    [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                    [enc setBytes:&n_in length:sizeof(n_in) atIndex:4];
                    [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
                    [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
                    for (int k = 0; k < 20; k++) {
                        [enc dispatchThreadgroups:MTLSizeMake((n_out + rptg - 1) / rptg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const double g = (cb.GPUEndTime - cb.GPUStartTime) / 20.0;
                    if (rep > 0 && g < br) br = g;
                }
                const char *lbl = kind == 0 ? "spec_mv" : kind == 1 ? "spec_r8" : "spec_r4";
                printf("mvbench %-28s %-7s %s_%s  %8.1f us  %5.0f GB/s  %5.0f Gelem/s\n",
                       NAMES[ti], sg_ggml_type_name(ty), lbl, h16 ? "h16" : "f32",
                       br * 1e6, bytes / br / 1e9, (double)n_in * n_out / br / 1e9);
            }
        }
        // Stride-32 A/B on K-quant types (Q4_K/Q5_K/Q6_K): s32=0 vs s32=1
        if (ty == 12 || ty == 13 || ty == 14) {
            for (int s32 = 0; s32 < 2; s32++) {
                for (int kind = 0; kind < 2; kind++) {
                    NSString *kname = kind == 0 ? @"matvec" : @"matvec_rows4";
                    id<MTLComputePipelineState> ps = pipeline_spec_s32(dev, lib, kname, ty, false, s32 != 0, &err);
                    if (ps == nil) continue;
                    const uint32_t rptg = kind == 0 ? 1u : 16u;
                    const uint32_t tptg = kind == 0 ? 32u : 128u;
                    double br = 1e9;
                    for (int rep = 0; rep < 4; rep++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ps];
                        [enc setBuffer:wb offset:0 atIndex:0];
                        [enc setBuffer:xb offset:0 atIndex:1];
                        [enc setBuffer:yb offset:0 atIndex:2];
                        [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                        [enc setBytes:&n_in length:sizeof(n_in) atIndex:4];
                        [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
                        [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
                        for (int k = 0; k < 20; k++) {
                            [enc dispatchThreadgroups:MTLSizeMake((n_out + rptg - 1) / rptg, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        const double g = (cb.GPUEndTime - cb.GPUStartTime) / 20.0;
                        if (rep > 0 && g < br) br = g;
                    }
                    printf("mvbench %-28s %-7s %s_s32=%d  %8.1f us  %5.0f GB/s  %5.0f Gelem/s\n",
                           NAMES[ti], sg_ggml_type_name(ty), kind == 0 ? "mv " : "r4 ", s32,
                           br * 1e6, bytes / br / 1e9, (double)n_in * n_out / br / 1e9);
                }
            }
        }
    }
    // Benchmark specialized fused matvec_group_glu & matvec_group_down_accum on 8 experts of layer 0.
    {
        const sg_gguf_tensor_info *tg = sg_model_find(m, "blk.0.ffn_gate_exps.weight");
        const sg_gguf_tensor_info *tu = sg_model_find(m, "blk.0.ffn_up_exps.weight");
        const sg_gguf_tensor_info *td = sg_model_find(m, "blk.0.ffn_down_exps.weight");
        if (tg != NULL && tu != NULL && td != NULL && tg->type == tu->type) {
            const uint32_t ne = 8, n_in = (uint32_t)tg->dims[0], ff = (uint32_t)tg->dims[1];
            const uint64_t g_rb = sg_gguf_tensor_nbytes(tg) / (tg->dims[1] * tg->dims[2]);
            const uint64_t d_rb = sg_gguf_tensor_nbytes(td) / (td->dims[1] * td->dims[2]);
            const uint64_t g_eb = (uint64_t)ff * g_rb, d_eb = (uint64_t)n_in * d_rb;
            const uint64_t total_b = (uint64_t)ne * (2 * g_eb + d_eb);
            uint8_t *host = malloc((size_t)total_b);
            ml_group_glu_args ga; memset(&ga, 0, sizeof(ga));
            ml_group_down_args da; memset(&da, 0, sizeof(da));
            uint64_t cur = 0;
            for (uint32_t e = 0; e < ne; e++) {
                ga.off_g[e] = cur; memcpy(host + cur, sg_gguf_tensor_data(m->g, tg) + (size_t)e * g_eb, g_eb); cur += g_eb;
                ga.off_u[e] = cur; memcpy(host + cur, sg_gguf_tensor_data(m->g, tu) + (size_t)e * g_eb, g_eb); cur += g_eb;
                da.off[e]   = cur; memcpy(host + cur, sg_gguf_tensor_data(m->g, td) + (size_t)e * d_eb, d_eb); cur += d_eb;
                da.probs[e] = 0.125f;
            }
            ga.type = tg->type; ga.n_in = n_in; ga.n_out = ff; ga.n_exp = ne; ga.row_bytes = g_rb;
            da.type = td->type; da.n_in = ff; da.n_out = n_in; da.n_exp = ne; da.accum = 0; da.row_bytes = d_rb;
            id<MTLBuffer> wb = nil;
            ml_upload_private(dev, q, host, (NSUInteger)total_b, &wb);
            free(host);
            id<MTLBuffer> xb  = [dev newBufferWithLength:(NSUInteger)n_in * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> eh1 = [dev newBufferWithLength:(NSUInteger)ne * ff * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> moe = [dev newBufferWithLength:(NSUInteger)n_in * sizeof(float) options:MTLResourceStorageModePrivate];
            const double bg = (double)ne * 2.0 * (double)g_eb;
            const double bd = (double)ne * (double)d_eb;
            for (int h16 = 0; h16 < 2; h16++) {
                id<MTLComputePipelineState> ps_glu  = pipeline_spec(dev, lib, @"matvec_group_glu", tg->type, h16 != 0, &err);
                id<MTLComputePipelineState> ps_down = pipeline_spec(dev, lib, @"matvec_group_down_accum", td->type, h16 != 0, &err);
                double best_g = 1e9, best_d = 1e9;
                for (int rep = 0; rep < 4; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_glu];
                    [enc setBuffer:wb offset:0 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:eh1 offset:0 atIndex:2]; [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                    for (int k = 0; k < 20; k++) {
                        [enc dispatchThreadgroups:MTLSizeMake(ne * ((ff + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const double g = (cb.GPUEndTime - cb.GPUStartTime) / 20.0;
                    if (rep > 0 && g < best_g) best_g = g;
                }
                for (int rep = 0; rep < 4; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_down];
                    [enc setBuffer:wb offset:0 atIndex:0]; [enc setBuffer:eh1 offset:0 atIndex:1];
                    [enc setBuffer:moe offset:0 atIndex:2]; [enc setBytes:&da length:sizeof(da) atIndex:3];
                    for (int k = 0; k < 20; k++) {
                        [enc dispatchThreadgroups:MTLSizeMake((n_in + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const double g = (cb.GPUEndTime - cb.GPUStartTime) / 20.0;
                    if (rep > 0 && g < best_d) best_d = g;
                }
                printf("mvbench fused_gate_up_8x_%s       %-7s [%u x %u] %7.1f MiB  %8.1f us  %5.0f GB/s\n",
                       h16 ? "h16" : "f32", sg_ggml_type_name(tg->type), n_in, ff * ne, bg / 1048576.0, best_g * 1e6, bg / best_g / 1e9);
                printf("mvbench fused_down_accum_8x_%s    %-7s [%u x %u] %7.1f MiB  %8.1f us  %5.0f GB/s\n",
                       h16 ? "h16" : "f32", sg_ggml_type_name(td->type), ff, n_in * ne, bd / 1048576.0, best_d * 1e6, bd / best_d / 1e9);
            }
        }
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
        id<MTLComputePipelineState> dq = pipeline(dev, lib, @"dequant_to_f32", &err);
        id<MTLComputePipelineState> mv = pipeline(dev, lib, @"matvec", &err);
        id<MTLComputePipelineState> mvm = pipeline(dev, lib, @"matvec_multi", &err);
        id<MTLComputePipelineState> gq = pipeline(dev, lib, @"gemm_quant", &err);
        id<MTLComputePipelineState> gq32 = pipeline(dev, lib, @"gemm_quant_32", &err);
        id<MTLComputePipelineState> gq64 = pipeline(dev, lib, @"gemm_quant_64x64", &err);
        id<MTLComputePipelineState> gq32x64 = pipeline(dev, lib, @"gemm_quant_32x64", &err);
        id<MTLComputePipelineState> gqh16 = pipeline(dev, lib, @"gemm_quant_h16", &err);
        id<MTLComputePipelineState> gq32h16 = pipeline(dev, lib, @"gemm_quant_32_h16", &err);
        if (dq == nil || mv == nil || mvm == nil || gq == nil || gq32 == nil || gq64 == nil || gq32x64 == nil || gqh16 == nil || gq32h16 == nil) {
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
                    for (uint32_t ti = 0; ti < T; ti++) {
                        if (!sg_mv(&mat, x3 + (size_t)ti * n_in, yc3)) { mmax = 1.0f; break; }
                        for (uint32_t i = 0; i < n_out; i++) {
                            const float r = fabsf(yc3[i]);
                            if (r > mymax) mymax = r;
                            const float d = fabsf(yc3[i] - yg3[(size_t)ti * n_out + i]);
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
            // ---- gemm_quant: tiled 64x32 GEMM across T = 1, 7, 32, 33, 128 ----
            {
                const ml_mat mtest = { wb, 0, type, n_in, n_out, row_bytes };
                if (ml_gemm_ok(&mtest)) {
                    static const uint32_t TS[] = { 1, 7, 32, 33, 128 };
                    float gmax = 0.0f, gymax = 0.0f;
                    uint32_t bad_t = 0;
                    for (size_t tii = 0; tii < sizeof(TS) / sizeof(TS[0]); tii++) {
                        const uint32_t T = TS[tii];
                        float *xt = malloc((size_t)T * n_in * sizeof(float));
                        for (size_t i = 0; i < (size_t)T * n_in; i++) xt[i] = frand(&seed);
                        id<MTLBuffer> xbt = [dev newBufferWithBytes:xt
                                                             length:(NSUInteger)T * n_in * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ybt = [dev newBufferWithLength:(NSUInteger)T * n_out * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
                        const ml_gemm_args ga = { type, n_in, n_out, T, row_bytes };
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:gq];
                        [enc setBuffer:wb offset:0 atIndex:0];
                        [enc setBuffer:xbt offset:0 atIndex:1];
                        [enc setBuffer:ybt offset:0 atIndex:2];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_out + 63) / 64, (T + 31) / 32, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status == MTLCommandBufferStatusError) {
                            gmax = 1.0f;
                            bad_t = T;
                            free(xt);
                            break;
                        }
                        const float *ygt = (const float *)[ybt contents];
                        float *yct = malloc((size_t)n_out * sizeof(float));
                        for (uint32_t ti = 0; ti < T; ti++) {
                            if (!sg_mv(&mat, xt + (size_t)ti * n_in, yct)) { gmax = 1.0f; bad_t = T; break; }
                            for (uint32_t i = 0; i < n_out; i++) {
                                const float r = fabsf(yct[i]);
                                if (r > gymax) gymax = r;
                                const float d = fabsf(yct[i] - ygt[(size_t)ti * n_out + i]);
                                if (d > gmax) { gmax = d; bad_t = T; }
                            }
                        }
                        free(yct);
                        free(xt);
                    }
                    const bool gqok = gmax <= 1e-3f * (gymax > 1.0f ? gymax : 1.0f);
                    printf("%-7s gemm:    [%u x %u] T=1..128 max|d|=%.3g max|rel|=%.3g %s\n",
                           name, n_in, n_out, (double)gmax,
                           (double)(gmax / (gymax > 1e-30f ? gymax : 1.0f)), gqok ? "OK" : "FAIL");
                    if (!gqok) {
                        printf("  worst T=%u\n", bad_t);
                        failures++;
                    }
                    // ---- gemm_quant_32: narrow 32x32 tile across T = 1..128 ----
                    float g32max = 0.0f, g32ymax = 0.0f;
                    uint32_t bad32_t = 0;
                    for (size_t tii = 0; tii < sizeof(TS) / sizeof(TS[0]); tii++) {
                        const uint32_t T = TS[tii];
                        float *xt = malloc((size_t)T * n_in * sizeof(float));
                        for (size_t i = 0; i < (size_t)T * n_in; i++) xt[i] = frand(&seed);
                        id<MTLBuffer> xbt = [dev newBufferWithBytes:xt
                                                             length:(NSUInteger)T * n_in * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ybt = [dev newBufferWithLength:(NSUInteger)T * n_out * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
                        const ml_gemm_args ga = { type, n_in, n_out, T, row_bytes };
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:gq32];
                        [enc setBuffer:wb offset:0 atIndex:0];
                        [enc setBuffer:xbt offset:0 atIndex:1];
                        [enc setBuffer:ybt offset:0 atIndex:2];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_out + 31) / 32, (T + 31) / 32, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status == MTLCommandBufferStatusError) {
                            g32max = 1.0f;
                            bad32_t = T;
                            free(xt);
                            break;
                        }
                        const float *ygt = (const float *)[ybt contents];
                        float *yct = malloc((size_t)n_out * sizeof(float));
                        for (uint32_t ti = 0; ti < T; ti++) {
                            if (!sg_mv(&mat, xt + (size_t)ti * n_in, yct)) { g32max = 1.0f; bad32_t = T; break; }
                            for (uint32_t i = 0; i < n_out; i++) {
                                const float r = fabsf(yct[i]);
                                if (r > g32ymax) g32ymax = r;
                                const float d = fabsf(yct[i] - ygt[(size_t)ti * n_out + i]);
                                if (d > g32max) { g32max = d; bad32_t = T; }
                            }
                        }
                        free(yct);
                        free(xt);
                    }
                    const bool g32ok = g32max <= 1e-3f * (g32ymax > 1.0f ? g32ymax : 1.0f);
                    printf("%-7s gemm32:  [%u x %u] T=1..128 max|d|=%.3g max|rel|=%.3g %s\n",
                           name, n_in, n_out, (double)g32max,
                           (double)(g32max / (g32ymax > 1e-30f ? g32ymax : 1.0f)), g32ok ? "OK" : "FAIL");
                    if (!g32ok) {
                        printf("  worst T=%u\n", bad32_t);
                        failures++;
                    }
                    // ---- gemm_quant_64x64 & gemm_quant_32x64 across T = 1..128 ----
                    static const uint32_t TS64[] = { 1, 7, 32, 33, 64, 65, 128 };
                    for (int variant = 0; variant < 2; variant++) {
                        id<MTLComputePipelineState> gvp = variant == 0 ? gq64 : gq32x64;
                        const uint32_t tile_m = variant == 0 ? 64u : 32u;
                        const uint32_t tg_sz  = variant == 0 ? 128u : 64u;
                        float vmax = 0.0f, vymax = 0.0f;
                        uint32_t badv_t = 0;
                        for (size_t tii = 0; tii < sizeof(TS64) / sizeof(TS64[0]); tii++) {
                            const uint32_t T = TS64[tii];
                            float *xt = malloc((size_t)T * n_in * sizeof(float));
                            for (size_t i = 0; i < (size_t)T * n_in; i++) xt[i] = frand(&seed);
                            id<MTLBuffer> xbt = [dev newBufferWithBytes:xt
                                                                 length:(NSUInteger)T * n_in * sizeof(float)
                                                                options:MTLResourceStorageModeShared];
                            id<MTLBuffer> ybt = [dev newBufferWithLength:(NSUInteger)T * n_out * sizeof(float)
                                                                 options:MTLResourceStorageModeShared];
                            const ml_gemm_args ga = { type, n_in, n_out, T, row_bytes };
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:gvp];
                            [enc setBuffer:wb offset:0 atIndex:0];
                            [enc setBuffer:xbt offset:0 atIndex:1];
                            [enc setBuffer:ybt offset:0 atIndex:2];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((n_out + tile_m - 1) / tile_m, (T + 63) / 64, 1)
                                threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status == MTLCommandBufferStatusError) {
                                vmax = 1.0f;
                                badv_t = T;
                                free(xt);
                                break;
                            }
                            const float *ygt = (const float *)[ybt contents];
                            float *yct = malloc((size_t)n_out * sizeof(float));
                            for (uint32_t ti = 0; ti < T; ti++) {
                                if (!sg_mv(&mat, xt + (size_t)ti * n_in, yct)) { vmax = 1.0f; badv_t = T; break; }
                                for (uint32_t i = 0; i < n_out; i++) {
                                    const float r = fabsf(yct[i]);
                                    if (r > vymax) vymax = r;
                                    const float d = fabsf(yct[i] - ygt[(size_t)ti * n_out + i]);
                                    if (d > vmax) { vmax = d; badv_t = T; }
                                }
                            }
                            free(yct);
                            free(xt);
                        }
                        const bool vok = vmax <= 1e-3f * (vymax > 1.0f ? vymax : 1.0f);
                        printf("%-7s %-8s [%u x %u] T=1..128 max|d|=%.3g max|rel|=%.3g %s\n",
                               name, variant == 0 ? "gemm64:" : "g32x64:", n_in, n_out, (double)vmax,
                               (double)(vmax / (vymax > 1e-30f ? vymax : 1.0f)), vok ? "OK" : "FAIL");
                        if (!vok) {
                            printf("  worst T=%u\n", badv_t);
                            failures++;
                        }
                    }
                    // ---- gemm_quant_h16 & gemm_quant_32_h16 across T = 1..128 ----
                    for (int variant = 0; variant < 2; variant++) {
                        id<MTLComputePipelineState> gvp = variant == 0 ? gqh16 : gq32h16;
                        const uint32_t tile_m = variant == 0 ? 64u : 32u;
                        const uint32_t tg_sz  = variant == 0 ? 128u : 64u;
                        float vmax = 0.0f, vymax = 0.0f;
                        uint32_t badv_t = 0;
                        for (size_t tii = 0; tii < sizeof(TS) / sizeof(TS[0]); tii++) {
                            const uint32_t T = TS[tii];
                            float *xt = malloc((size_t)T * n_in * sizeof(float));
                            for (size_t i = 0; i < (size_t)T * n_in; i++) xt[i] = frand(&seed);
                            id<MTLBuffer> xbt = [dev newBufferWithBytes:xt
                                                                 length:(NSUInteger)T * n_in * sizeof(float)
                                                                options:MTLResourceStorageModeShared];
                            id<MTLBuffer> ybt = [dev newBufferWithLength:(NSUInteger)T * n_out * sizeof(float)
                                                                 options:MTLResourceStorageModeShared];
                            const ml_gemm_args ga = { type, n_in, n_out, T, row_bytes };
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:gvp];
                            [enc setBuffer:wb offset:0 atIndex:0];
                            [enc setBuffer:xbt offset:0 atIndex:1];
                            [enc setBuffer:ybt offset:0 atIndex:2];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((n_out + tile_m - 1) / tile_m, (T + 31) / 32, 1)
                                threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status == MTLCommandBufferStatusError) {
                                vmax = 1.0f;
                                badv_t = T;
                                free(xt);
                                break;
                            }
                            const float *ygt = (const float *)[ybt contents];
                            float *yct = malloc((size_t)n_out * sizeof(float));
                            for (uint32_t ti = 0; ti < T; ti++) {
                                if (!sg_mv(&mat, xt + (size_t)ti * n_in, yct)) { vmax = 1.0f; badv_t = T; break; }
                                for (uint32_t i = 0; i < n_out; i++) {
                                    const float r = fabsf(yct[i]);
                                    if (r > vymax) vymax = r;
                                    const float d = fabsf(yct[i] - ygt[(size_t)ti * n_out + i]);
                                    if (d > vmax) { vmax = d; badv_t = T; }
                                }
                            }
                            free(yct);
                            free(xt);
                        }
                        const bool vok = vmax <= 5e-3f * (vymax > 1.0f ? vymax : 1.0f);
                        printf("%-7s %-8s [%u x %u] T=1..128 max|d|=%.3g max|rel|=%.3g %s\n",
                               name, variant == 0 ? "gemmH16:" : "g32H16:", n_in, n_out, (double)vmax,
                               (double)(vmax / (vymax > 1e-30f ? vymax : 1.0f)), vok ? "OK" : "FAIL");
                        if (!vok) {
                            printf("  worst T=%u\n", badv_t);
                            failures++;
                        }
                    }
                } else {
                    printf("%-7s gemm:    [%u x %u] skipped (n_in alignment)\n", name, n_in, n_out);
                }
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

        // ---- gdn_delta_step (per-thread rows), gdn_delta_step_sg,
        //      and gdn_delta_step_sg_f4: 5-step rollout feeding S back ----
        for (int gk = 0; gk < 3; gk++) {
            const char *glabel = gk == 0 ? "gdn" : gk == 1 ? "gdn_sg" : "gdn_f4";
            const uint32_t head = m->hp.ssm_d_state, n_v = m->hp.ssm_dt_rank, n_k = m->hp.ssm_n_group;
            if (gk == 2 && head != 128) continue;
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
                pipeline(dev, lib, gk == 0 ? @"gdn_delta_step"
                                 : gk == 1 ? @"gdn_delta_step_sg"
                                           : @"gdn_delta_step_sg_f4", &err);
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
                if (gk == 2) {
                    [enc dispatchThreadgroups:MTLSizeMake(n_v * 4, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(head, 1, 1)];
                }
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
                free(stage);
            }
        }

        // ---- pleC: async PLE row cache over the big table ----
        {
            const sg_gguf_tensor_info *t = sg_model_find(m, "per_layer_token_embd.weight");
            const sg_hparams *hp = &m->hp;
            const uint32_t hd = hp->ple_head_dim;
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
            [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
            [enc dispatchThreadgroups:MTLSizeMake((hc * n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

        // ---- Fused kernels: ssm_gates_decay, rmsnorm_mul_sigmoid,
        //      dot_sigmoid_batch, axpyg_hccomb_batch, add2_inplace ----
        {
            uint32_t seed = 0xCAFE;
            const uint32_t n_v = m->hp.ssm_dt_rank, head = m->hp.ssm_d_state;
            float *ba = malloc((size_t)2 * n_v * sizeof(float));
            float *dt = malloc((size_t)n_v * sizeof(float));
            float *aa = malloc((size_t)n_v * sizeof(float));
            float *d_ref = malloc((size_t)n_v * sizeof(float));
            float *b_ref = malloc((size_t)n_v * sizeof(float));
            for (uint32_t i = 0; i < 2 * n_v; i++) ba[i] = frand(&seed);
            for (uint32_t i = 0; i < n_v; i++) {
                dt[i] = frand(&seed);
                aa[i] = -fabsf(frand(&seed));
                b_ref[i] = 1.0f / (1.0f + expf(-ba[i]));
                const float x = ba[n_v + i] + dt[i];
                const float sp = x > 20.0f ? x : log1pf(expf(x));
                d_ref[i] = expf(aa[i] * sp);
            }
            id<MTLComputePipelineState> ps_gd = pipeline(dev, lib, @"ssm_gates_decay", &err);
            id<MTLBuffer> bab = [dev newBufferWithBytes:ba length:2 * n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> dtb = [dev newBufferWithBytes:dt length:n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> aab = [dev newBufferWithBytes:aa length:n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> db2 = [dev newBufferWithLength:n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb2 = [dev newBufferWithLength:n_v * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps_gd];
            [enc setBuffer:bab offset:0 atIndex:0];
            [enc setBuffer:dtb offset:0 atIndex:1];
            [enc setBuffer:aab offset:0 atIndex:2];
            [enc setBuffer:db2 offset:0 atIndex:3];
            [enc setBuffer:bb2 offset:0 atIndex:4];
            [enc setBytes:&n_v length:sizeof(n_v) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_v + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!op_ok_tol("ssmGD.d", d_ref, (const float *)[db2 contents], n_v, 1e-5f, 1e-5f)) failures++;
            if (!op_ok_tol("ssmGD.b", b_ref, (const float *)[bb2 contents], n_v, 1e-5f, 1e-5f)) failures++;
            free(ba); free(dt); free(aa); free(d_ref); free(b_ref);

            // rmsnorm_mul_sigmoid
            const uint32_t vn = n_v * head;
            float *x = malloc((size_t)vn * sizeof(float));
            float *w = malloc((size_t)head * sizeof(float));
            float *z = malloc((size_t)vn * sizeof(float));
            float *y_ref = malloc((size_t)vn * sizeof(float));
            float *tmp = malloc((size_t)head * sizeof(float));
            for (uint32_t i = 0; i < vn; i++) { x[i] = frand(&seed); z[i] = frand(&seed); }
            for (uint32_t i = 0; i < head; i++) w[i] = frand(&seed);
            const float eps = m->hp.eps;
            for (uint32_t hh = 0; hh < n_v; hh++) {
                sg_rmsnorm(tmp, x + (size_t)hh * head, w, head, eps);
                for (uint32_t j = 0; j < head; j++) {
                    const uint32_t idx = hh * head + j;
                    y_ref[idx] = tmp[j] / (1.0f + expf(-z[idx]));
                }
            }
            id<MTLComputePipelineState> ps_rms = pipeline(dev, lib, @"rmsnorm_mul_sigmoid", &err);
            id<MTLBuffer> xb = [dev newBufferWithBytes:x length:vn * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> wb = [dev newBufferWithBytes:w length:head * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> zb = [dev newBufferWithBytes:z length:vn * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> yb = [dev newBufferWithLength:vn * sizeof(float) options:MTLResourceStorageModeShared];
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps_rms];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:wb offset:0 atIndex:1];
            [enc setBuffer:zb offset:0 atIndex:2];
            [enc setBuffer:yb offset:0 atIndex:3];
            [enc setBytes:&head length:sizeof(head) atIndex:4];
            [enc setBytes:&eps length:sizeof(eps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!op_ok_tol("rmsSig", y_ref, (const float *)[yb contents], vn, 1e-5f, 1e-4f)) failures++;
            free(x); free(w); free(z); free(y_ref); free(tmp);

            // dot_sigmoid_batch + axpyg_hccomb_batch
            const uint32_t T = 5, n = m->hp.n_embd, hc = m->hp.n_hc;
            float *am = malloc((size_t)T * n * sizeof(float));
            float *bw = malloc((size_t)n * sizeof(float));
            float *sd = malloc((size_t)T * n * sizeof(float));
            float *moe = malloc((size_t)T * n * sizeof(float));
            float *res = malloc((size_t)T * hc * n * sizeof(float));
            float *inj = malloc((size_t)T * hc * sizeof(float));
            float *g_ref = malloc((size_t)T * sizeof(float));
            for (uint32_t i = 0; i < T * n; i++) { am[i] = frand(&seed); sd[i] = frand(&seed); moe[i] = frand(&seed); }
            for (uint32_t i = 0; i < n; i++) bw[i] = frand(&seed);
            for (uint32_t i = 0; i < T * hc * n; i++) res[i] = frand(&seed);
            for (uint32_t i = 0; i < T * hc; i++) inj[i] = frand(&seed);

            id<MTLBuffer> amb = [dev newBufferWithBytes:am length:T * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bwb = [dev newBufferWithBytes:bw length:n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> gb  = [dev newBufferWithLength:T * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> mob = [dev newBufferWithBytes:moe length:T * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> sdb = [dev newBufferWithBytes:sd length:T * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> rsb = [dev newBufferWithBytes:res length:T * hc * n * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> inb = [dev newBufferWithBytes:inj length:T * hc * sizeof(float) options:MTLResourceStorageModeShared];

            for (uint32_t t = 0; t < T; t++) {
                g_ref[t] = 1.0f / (1.0f + expf(-sg_dot(am + (size_t)t * n, bw, n)));
                for (uint32_t j = 0; j < n; j++) {
                    const float mv_val = moe[(size_t)t * n + j] + sd[(size_t)t * n + j] * g_ref[t];
                    for (uint32_t s = 0; s < hc; s++) {
                        res[(size_t)t * hc * n + (size_t)s * n + j] +=
                            mv_val * 2.0f / (1.0f + expf(-inj[(size_t)t * hc + s] / (float)hc));
                    }
                }
            }
            id<MTLComputePipelineState> ps_dsb = pipeline(dev, lib, @"dot_sigmoid_batch", &err);
            id<MTLComputePipelineState> ps_ahb = pipeline(dev, lib, @"axpyg_hccomb_batch", &err);
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps_dsb];
            [enc setBuffer:amb offset:0 atIndex:0];
            [enc setBuffer:bwb offset:0 atIndex:1];
            [enc setBuffer:gb offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ps_ahb];
            [enc setBuffer:mob offset:0 atIndex:0];
            [enc setBuffer:sdb offset:0 atIndex:1];
            [enc setBuffer:gb offset:0 atIndex:2];
            [enc setBuffer:rsb offset:0 atIndex:3];
            [enc setBuffer:inb offset:0 atIndex:4];
            [enc setBytes:&n length:sizeof(n) atIndex:5];
            [enc setBytes:&hc length:sizeof(hc) atIndex:6];
            [enc setBytes:&T length:sizeof(T) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((T * n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!op_ok_tol("dotSigB", g_ref, (const float *)[gb contents], T, 1e-5f, 1e-4f)) failures++;
            if (!op_ok_tol("axpgcB", res, (const float *)[rsb contents], T * hc * n, 1e-5f, 1e-4f)) failures++;
            free(am); free(bw); free(sd); free(moe); free(res); free(inj); free(g_ref);

            // kv_write_q8_0 + attn_sel_q8_0 vs FP32 attn_sel
            uint32_t kv_dim = 0, kv_blocks = 0;
            const uint32_t hd = m->hp.n_embd_head_k, nh = m->hp.n_head, nkv = m->hp.n_head_kv;
            const uint32_t n_pos = 16;
            uint64_t q_elems64 = 0, q_bytes64 = 0, kv_elems64 = 0, kv_bytes64 = 0;
            uint64_t q8_row_bytes = 0, q8_bytes64 = 0;
            bool q8_test_ok = ml_kv_dim(&m->hp, &kv_dim) && ml_q8_layout(&m->hp, kv_dim);
            if (q8_test_ok) {
                kv_blocks = kv_dim / 32;
                q8_test_ok = ml_u64_mul(nh, hd, &q_elems64) &&
                             ml_u64_mul(q_elems64, sizeof(float), &q_bytes64) &&
                             ml_u64_mul(n_pos, kv_dim, &kv_elems64) &&
                             ml_u64_mul(kv_elems64, sizeof(float), &kv_bytes64) &&
                             ml_u64_mul(kv_blocks, 34, &q8_row_bytes) &&
                             ml_u64_mul(n_pos, q8_row_bytes, &q8_bytes64) &&
                             q_bytes64 <= SIZE_MAX && kv_bytes64 <= SIZE_MAX &&
                             q8_bytes64 <= SIZE_MAX;
            }
            if (!q8_test_ok) {
                fprintf(stderr, "kvQ8: unsupported KV layout or size; failing Q8 self-test\n");
                failures++;
            } else {
            const size_t q_elems = (size_t)q_elems64, kv_elems = (size_t)kv_elems64;
            const size_t q_bytes = (size_t)q_bytes64, kv_bytes = (size_t)kv_bytes64;
            const size_t q8_bytes = (size_t)q8_bytes64;
            const float ascale = 1.0f / sqrtf((float)hd);
            float *qq = malloc(q_bytes);
            float *kf = malloc(kv_bytes);
            float *vf = malloc(kv_bytes);
            if (qq == NULL || kf == NULL || vf == NULL) {
                free(qq); free(kf); free(vf);
                failures++;
            } else {
            uint32_t sel_a[16];
            for (size_t i = 0; i < q_elems; i++) qq[i] = frand(&seed);
            for (size_t i = 0; i < kv_elems; i++) { kf[i] = frand(&seed); vf[i] = frand(&seed); }
            for (uint32_t i = 0; i < n_pos; i++) sel_a[i] = i;

            id<MTLComputePipelineState> ps_kw8 = pipeline(dev, lib, @"kv_write_q8_0", &err);
            id<MTLComputePipelineState> ps_af  = pipeline(dev, lib, @"attn_sel", &err);
            id<MTLComputePipelineState> ps_a8  = pipeline(dev, lib, @"attn_sel_q8_0", &err);
            id<MTLBuffer> qb  = [dev newBufferWithBytes:qq length:q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> kfb = [dev newBufferWithBytes:kf length:kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> vfb = [dev newBufferWithBytes:vf length:kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> k8b = [dev newBufferWithLength:q8_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> v8b = [dev newBufferWithLength:q8_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> sb  = [dev newBufferWithBytes:sel_a length:sizeof(sel_a) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ofb = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> o8b = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
            cb = [queue commandBuffer];
            enc = cb != nil ? [cb computeCommandEncoder] : nil;
            if (ps_kw8 == nil || ps_af == nil || ps_a8 == nil ||
                qb == nil || kfb == nil || vfb == nil || k8b == nil || v8b == nil ||
                sb == nil || ofb == nil || o8b == nil || cb == nil || enc == nil) {
                fprintf(stderr, "kvQ8: pipeline, buffer, or command-buffer allocation failed\n");
                failures++;
            } else {
            [enc setComputePipelineState:ps_kw8];
            for (uint32_t p = 0; p < n_pos; p++) {
                [enc setBuffer:kfb offset:(NSUInteger)((uint64_t)p * kv_dim * sizeof(float)) atIndex:0];
                [enc setBuffer:k8b offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:vfb offset:(NSUInteger)((uint64_t)p * kv_dim * sizeof(float)) atIndex:0];
                [enc setBuffer:v8b offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc setComputePipelineState:ps_af];
            [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kfb offset:0 atIndex:1];
            [enc setBuffer:vfb offset:0 atIndex:2]; [enc setBuffer:sb offset:0 atIndex:3];
            [enc setBytes:&n_pos length:sizeof(n_pos) atIndex:4]; [enc setBuffer:ofb offset:0 atIndex:5];
            [enc setBytes:&hd length:sizeof(hd) atIndex:6]; [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
            [enc setBytes:&nkv length:sizeof(nkv) atIndex:8]; [enc setBytes:&nh length:sizeof(nh) atIndex:9];
            [enc setBytes:&ascale length:sizeof(ascale) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ps_a8];
            [enc setBuffer:k8b offset:0 atIndex:1]; [enc setBuffer:v8b offset:0 atIndex:2];
            [enc setBuffer:o8b offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "kvQ8: command buffer failed: %s\n",
                        [[cb error] description].UTF8String);
                failures++;
            } else if (!op_ok_tol("kvQ8", (const float *)[ofb contents],
                                  (const float *)[o8b contents], q_elems, 2e-2f, 2e-2f)) {
                failures++;
            }
            }
            free(qq); free(kf); free(vf);
            }
            }

            // qsa_pool_write_f16 + qsa_pool_score vs CPU reference
            {
                const uint32_t idx_dim = m->hp.indexer_head_size, n_ih = m->hp.indexer_n_head;
                const uint32_t n_pool = 37;
                const float inv_sq = 1.0f / sqrtf((float)idx_dim);
                float *iq = malloc((size_t)n_ih * idx_dim * sizeof(float));
                float *pk = malloc((size_t)n_pool * idx_dim * sizeof(float));
                float *sc_ref = malloc((size_t)n_pool * sizeof(float));
                for (uint32_t i = 0; i < n_ih * idx_dim; i++) iq[i] = frand(&seed);
                for (uint32_t i = 0; i < n_pool * idx_dim; i++) pk[i] = frand(&seed);
                for (uint32_t p = 0; p < n_pool; p++) {
                    float s = 0.0f;
                    for (uint32_t hh = 0; hh < n_ih; hh++) {
                        const float d = sg_dot(iq + (size_t)hh * idx_dim,
                                               pk + (size_t)p * idx_dim, idx_dim);
                        if (d > 0.0f) s += d;
                    }
                    sc_ref[p] = s * inv_sq;
                }
                id<MTLComputePipelineState> ps_qw = pipeline(dev, lib, @"qsa_pool_write_f16", &err);
                id<MTLComputePipelineState> ps_qs = pipeline(dev, lib, @"qsa_pool_score", &err);
                id<MTLBuffer> iqb  = [dev newBufferWithBytes:iq length:n_ih * idx_dim * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> pkb  = [dev newBufferWithBytes:pk length:n_pool * idx_dim * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> plb  = [dev newBufferWithLength:n_pool * idx_dim * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> scb  = [dev newBufferWithLength:n_pool * sizeof(float) options:MTLResourceStorageModeShared];
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_qw];
                for (uint32_t p = 0; p < n_pool; p++) {
                    [enc setBuffer:pkb offset:(NSUInteger)p * idx_dim * sizeof(float) atIndex:0];
                    [enc setBuffer:plb offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc setComputePipelineState:ps_qs];
                [enc setBuffer:iqb offset:0 atIndex:0];
                [enc setBuffer:plb offset:0 atIndex:1];
                [enc setBuffer:scb offset:0 atIndex:2];
                [enc setBytes:&idx_dim length:sizeof(idx_dim) atIndex:3];
                [enc setBytes:&n_ih length:sizeof(n_ih) atIndex:4];
                [enc setBytes:&n_pool length:sizeof(n_pool) atIndex:5];
                [enc setBytes:&inv_sq length:sizeof(inv_sq) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((n_pool + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (!op_ok_tol("qsaSc", sc_ref, (const float *)[scb contents], n_pool, 5e-3f, 5e-3f)) failures++;
                free(iq); free(pk); free(sc_ref);
            }

            // GQA Split-K FlashDecoding (F32 & Q8_0) vs attn_sel / attn_sel_q8_0
            {
                const uint32_t hd = m->hp.n_embd_head_k, nh = m->hp.n_head, nkv = m->hp.n_head_kv;
                const uint32_t kv_dim = nkv * hd, kv_blocks = kv_dim / 32;
                const uint32_t n_pos = 300, n_splits = 8;
                const float ascale = 1.0f / sqrtf((float)hd);
                float *qq = malloc((size_t)nh * hd * sizeof(float));
                float *kf = malloc((size_t)n_pos * kv_dim * sizeof(float));
                float *vf = malloc((size_t)n_pos * kv_dim * sizeof(float));
                uint32_t *sel_a = malloc((size_t)n_pos * sizeof(uint32_t));
                for (uint32_t i = 0; i < nh * hd; i++) qq[i] = frand(&seed);
                for (uint32_t i = 0; i < n_pos * kv_dim; i++) { kf[i] = frand(&seed); vf[i] = frand(&seed); }
                for (uint32_t i = 0; i < n_pos; i++) sel_a[i] = i;

                id<MTLComputePipelineState> ps_kw8 = pipeline(dev, lib, @"kv_write_q8_0", &err);
                id<MTLComputePipelineState> ps_af  = pipeline(dev, lib, @"attn_sel", &err);
                id<MTLComputePipelineState> ps_a8  = pipeline(dev, lib, @"attn_sel_q8_0", &err);
                id<MTLComputePipelineState> ps_gf  = pipeline(dev, lib, @"attn_gqa_f32_split", &err);
                id<MTLComputePipelineState> ps_g8  = pipeline(dev, lib, @"attn_gqa_q8_split", &err);
                id<MTLComputePipelineState> ps_rd  = pipeline(dev, lib, @"attn_split_reduce", &err);

                id<MTLBuffer> qb  = [dev newBufferWithBytes:qq length:nh * hd * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> kfb = [dev newBufferWithBytes:kf length:(NSUInteger)n_pos * kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> vfb = [dev newBufferWithBytes:vf length:(NSUInteger)n_pos * kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> k8b = [dev newBufferWithLength:(NSUInteger)n_pos * kv_blocks * 34 options:MTLResourceStorageModeShared];
                id<MTLBuffer> v8b = [dev newBufferWithLength:(NSUInteger)n_pos * kv_blocks * 34 options:MTLResourceStorageModeShared];
                id<MTLBuffer> sb  = [dev newBufferWithBytes:sel_a length:n_pos * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> nsb = [dev newBufferWithBytes:&n_pos length:sizeof(n_pos) options:MTLResourceStorageModeShared];
                id<MTLBuffer> pml = [dev newBufferWithLength:(NSUInteger)nh * n_splits * 2 * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> po  = [dev newBufferWithLength:(NSUInteger)nh * n_splits * hd * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> oref_f = [dev newBufferWithLength:nh * hd * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> ogqa_f = [dev newBufferWithLength:nh * hd * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> oref_8 = [dev newBufferWithLength:nh * hd * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> ogqa_8 = [dev newBufferWithLength:nh * hd * sizeof(float) options:MTLResourceStorageModeShared];

                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_kw8];
                for (uint32_t p = 0; p < n_pos; p++) {
                    [enc setBuffer:kfb offset:(NSUInteger)p * kv_dim * sizeof(float) atIndex:0];
                    [enc setBuffer:k8b offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:vfb offset:(NSUInteger)p * kv_dim * sizeof(float) atIndex:0];
                    [enc setBuffer:v8b offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                // F32 reference + GQA Split-K F32
                [enc setComputePipelineState:ps_af];
                [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kfb offset:0 atIndex:1];
                [enc setBuffer:vfb offset:0 atIndex:2]; [enc setBuffer:sb offset:0 atIndex:3];
                [enc setBytes:&n_pos length:sizeof(n_pos) atIndex:4]; [enc setBuffer:oref_f offset:0 atIndex:5];
                [enc setBytes:&hd length:sizeof(hd) atIndex:6]; [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
                [enc setBytes:&nkv length:sizeof(nkv) atIndex:8]; [enc setBytes:&nh length:sizeof(nh) atIndex:9];
                [enc setBytes:&ascale length:sizeof(ascale) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ps_gf];
                [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kfb offset:0 atIndex:1];
                [enc setBuffer:vfb offset:0 atIndex:2]; [enc setBuffer:sb offset:0 atIndex:3];
                [enc setBuffer:nsb offset:0 atIndex:4]; [enc setBuffer:pml offset:0 atIndex:5];
                [enc setBuffer:po offset:0 atIndex:6]; [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
                [enc setBytes:&nkv length:sizeof(nkv) atIndex:8]; [enc setBytes:&nh length:sizeof(nh) atIndex:9];
                [enc setBytes:&ascale length:sizeof(ascale) atIndex:10]; [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nkv * n_splits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:ps_rd];
                [enc setBuffer:pml offset:0 atIndex:0]; [enc setBuffer:po offset:0 atIndex:1];
                [enc setBuffer:ogqa_f offset:0 atIndex:2]; [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Q8_0 reference + GQA Split-K Q8_0
                [enc setComputePipelineState:ps_a8];
                [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:k8b offset:0 atIndex:1];
                [enc setBuffer:v8b offset:0 atIndex:2]; [enc setBuffer:sb offset:0 atIndex:3];
                [enc setBytes:&n_pos length:sizeof(n_pos) atIndex:4]; [enc setBuffer:oref_8 offset:0 atIndex:5];
                [enc setBytes:&hd length:sizeof(hd) atIndex:6]; [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
                [enc setBytes:&nkv length:sizeof(nkv) atIndex:8]; [enc setBytes:&nh length:sizeof(nh) atIndex:9];
                [enc setBytes:&ascale length:sizeof(ascale) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ps_g8];
                [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:k8b offset:0 atIndex:1];
                [enc setBuffer:v8b offset:0 atIndex:2]; [enc setBuffer:sb offset:0 atIndex:3];
                [enc setBuffer:nsb offset:0 atIndex:4]; [enc setBuffer:pml offset:0 atIndex:5];
                [enc setBuffer:po offset:0 atIndex:6]; [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
                [enc setBytes:&nkv length:sizeof(nkv) atIndex:8]; [enc setBytes:&nh length:sizeof(nh) atIndex:9];
                [enc setBytes:&ascale length:sizeof(ascale) atIndex:10]; [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nkv * n_splits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:ps_rd];
                [enc setBuffer:pml offset:0 atIndex:0]; [enc setBuffer:po offset:0 atIndex:1];
                [enc setBuffer:ogqa_8 offset:0 atIndex:2]; [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (!op_ok_tol("gqaF32", (const float *)[oref_f contents], (const float *)[ogqa_f contents], nh * hd, 1e-5f, 1e-4f)) failures++;
                if (!op_ok_tol("gqaQ8",  (const float *)[oref_8 contents], (const float *)[ogqa_8 contents], nh * hd, 1e-5f, 1e-4f)) failures++;

                // Unified kv_write_quant + attn_gqa_kv_split + attn_split_reduce
                // across F16, Q8_0, Q5_0, and Q4_0 vs FP32 reference.
                static const struct { const char *name; sg_kv_type ty; float atol; float rtol; } KVT[] = {
                    { "kvF16",  SG_KV_F16,  2e-3f, 2e-3f },
                    { "kvQ8_0", SG_KV_Q8_0, 2e-2f, 2e-2f },
                    { "kvQ5_0", SG_KV_Q5_0, 5e-2f, 5e-2f },
                    { "kvQ4_0", SG_KV_Q4_0, 1e-1f, 1e-1f },
                };
                id<MTLComputePipelineState> ps_kwq = pipeline(dev, lib, @"kv_write_quant", &err);
                id<MTLComputePipelineState> ps_gkv = pipeline(dev, lib, @"attn_gqa_kv_split", &err);
                for (size_t ki = 0; ki < sizeof(KVT) / sizeof(KVT[0]); ki++) {
                    const uint32_t kvt_u = (uint32_t)KVT[ki].ty;
                    const size_t rb = (size_t)ml_kv_row_bytes(KVT[ki].ty, kv_dim);
                    id<MTLBuffer> kqb = [dev newBufferWithLength:(NSUInteger)(n_pos * rb) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> vqb = [dev newBufferWithLength:(NSUInteger)(n_pos * rb) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> oqb = [dev newBufferWithLength:(NSUInteger)(nh * hd * sizeof(float)) options:MTLResourceStorageModeShared];
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_kwq];
                    for (uint32_t p = 0; p < n_pos; p++) {
                        [enc setBuffer:kfb offset:(NSUInteger)p * kv_dim * sizeof(float) atIndex:0];
                        [enc setBuffer:kqb offset:0 atIndex:1];
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                        [enc setBytes:&kv_blocks length:sizeof(kv_blocks) atIndex:3];
                        [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setBuffer:vfb offset:(NSUInteger)p * kv_dim * sizeof(float) atIndex:0];
                        [enc setBuffer:vqb offset:0 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(kv_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc setComputePipelineState:ps_gkv];
                    [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kqb offset:0 atIndex:1];
                    [enc setBuffer:vqb offset:0 atIndex:2]; [enc setBuffer:sb offset:0 atIndex:3];
                    [enc setBuffer:nsb offset:0 atIndex:4]; [enc setBuffer:pml offset:0 atIndex:5];
                    [enc setBuffer:po offset:0 atIndex:6]; [enc setBytes:&kv_dim length:sizeof(kv_dim) atIndex:7];
                    [enc setBytes:&nkv length:sizeof(nkv) atIndex:8]; [enc setBytes:&nh length:sizeof(nh) atIndex:9];
                    [enc setBytes:&ascale length:sizeof(ascale) atIndex:10]; [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:11];
                    [enc setBytes:&kvt_u length:sizeof(kvt_u) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv * n_splits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:ps_rd];
                    [enc setBuffer:pml offset:0 atIndex:0]; [enc setBuffer:po offset:0 atIndex:1];
                    [enc setBuffer:oqb offset:0 atIndex:2]; [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (!op_ok_tol(KVT[ki].name, (const float *)[oref_f contents], (const float *)[oqb contents], nh * hd, KVT[ki].atol, KVT[ki].rtol)) failures++;
                }
                free(qq); free(kf); free(vf); free(sel_a);
            }

            // qsa_topk_sel (3-pass radix top-K with forced ties) vs CPU exact heap
            {
                const uint32_t ratio = 4, n_pool = 4096, top_k = 2048, max_sel = 4096;
                const uint32_t pos = n_pool * ratio + 2;
                float *sc = malloc((size_t)n_pool * sizeof(float));
                for (uint32_t p = 0; p < n_pool; p++) sc[p] = fabsf(frand(&seed)) * 10.0f;
                // Force a cluster of ties right near the 512th largest value.
                for (uint32_t p = 100; p < 160; p++) sc[p] = 8.75f;
                for (uint32_t p = 2000; p < 2080; p++) sc[p] = 8.75f;

                const uint32_t n_top = top_k / ratio;
                ml_qsa_item heap[512];
                uint32_t hsz = 0;
                for (uint32_t p = 0; p < n_pool; p++) {
                    const ml_qsa_item cur = { sc[p], p };
                    if (hsz < n_top) {
                        heap[hsz++] = cur;
                        if (hsz == n_top) {
                            for (int32_t i = (int32_t)(hsz / 2) - 1; i >= 0; i--) ml_qsa_sift_down(heap, hsz, (uint32_t)i);
                        }
                    } else if (ml_qsa_worse(heap[0], cur)) {
                        heap[0] = cur;
                        ml_qsa_sift_down(heap, hsz, 0);
                    }
                }
                uint32_t ref_b[512];
                for (uint32_t i = 0; i < n_top; i++) ref_b[i] = heap[i].idx;
                for (uint32_t gap = n_top / 2; gap > 0; gap /= 2) {
                    for (uint32_t i = gap; i < n_top; i++) {
                        uint32_t v = ref_b[i], j = i;
                        while (j >= gap && ref_b[j - gap] > v) { ref_b[j] = ref_b[j - gap]; j -= gap; }
                        ref_b[j] = v;
                    }
                }
                uint32_t ref_sel[4096], ref_n = 0;
                for (uint32_t i = 0; i < n_top; i++) {
                    for (uint32_t c = 0; c < ratio; c++) ref_sel[ref_n++] = ref_b[i] * ratio + c;
                }
                for (uint32_t j = n_pool * ratio; j <= pos; j++) ref_sel[ref_n++] = j;

                id<MTLComputePipelineState> ps_tk = pipeline(dev, lib, @"qsa_topk_sel", &err);
                id<MTLBuffer> scb = [dev newBufferWithBytes:sc length:n_pool * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> slb = [dev newBufferWithLength:max_sel * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> nsb = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_tk];
                [enc setBuffer:scb offset:0 atIndex:0];
                [enc setBuffer:slb offset:0 atIndex:1];
                [enc setBuffer:nsb offset:0 atIndex:2];
                [enc setBytes:&pos length:sizeof(pos) atIndex:3];
                [enc setBytes:&ratio length:sizeof(ratio) atIndex:4];
                [enc setBytes:&top_k length:sizeof(top_k) atIndex:5];
                [enc setBytes:&max_sel length:sizeof(max_sel) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const uint32_t got_n = *(const uint32_t *)[nsb contents];
                const uint32_t *got_sel = (const uint32_t *)[slb contents];
                uint32_t mism = got_n == ref_n ? 0 : 1;
                for (uint32_t i = 0; i < ref_n && i < got_n; i++) {
                    if (got_sel[i] != ref_sel[i]) mism++;
                }
                printf("qsaTopK op:      n_pool=%u top=%u n_sel=%u/%u mism=%u %s\n",
                       n_pool, n_top, got_n, ref_n, mism, mism == 0 ? "OK" : "FAIL");
                if (mism != 0) failures++;
                free(sc);
            }

            // ---- matvec_rows4, matvec_group_glu, matvec_group_down_accum parity ----
            {
                id<MTLComputePipelineState> ps_mv   = pipeline(dev, lib, @"matvec", &err);
                id<MTLComputePipelineState> ps_r4   = pipeline(dev, lib, @"matvec_rows4", &err);
                id<MTLComputePipelineState> ps_glu  = pipeline(dev, lib, @"matvec_group_glu", &err);
                id<MTLComputePipelineState> ps_down = pipeline(dev, lib, @"matvec_group_down_accum", &err);
                if (ps_r4 == nil || ps_glu == nil || ps_down == nil) {
                    printf("new decode kernels: pipeline failed\n");
                    failures++;
                } else {
                    // Check matvec_rows4 vs matvec on representative real tensors across quant types.
                    static const char *const R4_NAMES[] = {
                        "blk.0.attn_qkv_gate.weight",  // Q5_K
                        "blk.3.attn_q.weight",         // Q6_K
                        "blk.0.hc_attn_down_inject.weight", // Q8_0
                        "blk.0.ffn_gate_inp.weight",   // F32
                        "blk.0.ffn_gate_exps.weight",  // IQ2_XS
                        "blk.0.ffn_down_exps.weight",  // IQ2_S
                    };
                    for (size_t ri = 0; ri < sizeof(R4_NAMES) / sizeof(R4_NAMES[0]); ri++) {
                        const sg_gguf_tensor_info *t = sg_model_find(m, R4_NAMES[ri]);
                        if (t == NULL) continue;
                        const uint32_t n_in = (uint32_t)t->dims[0];
                        const uint32_t n_out = (uint32_t)t->dims[1];
                        const uint64_t total_rows = t->n_dims == 3 ? t->dims[1] * t->dims[2] : t->dims[1];
                        const uint64_t row_bytes = sg_gguf_tensor_nbytes(t) / total_rows;
                        const uint32_t ty = t->type;
                        if (ty == 0 && n_in % 128 != 0) continue;
                        if (ty != 0 && n_in % 256 != 0) continue;
                        id<MTLBuffer> wb = [dev newBufferWithBytes:sg_gguf_tensor_data(m->g, t)
                                                            length:(NSUInteger)(n_out * row_bytes)
                                                           options:MTLResourceStorageModeShared];
                        float *xv = malloc((size_t)n_in * sizeof(float));
                        for (uint32_t i = 0; i < n_in; i++) xv[i] = frand(&seed);
                        id<MTLBuffer> xb = [dev newBufferWithBytes:xv length:n_in * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> yr = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> yg = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ps_mv];
                        [enc setBuffer:wb offset:0 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                        [enc setBuffer:yr offset:0 atIndex:2]; [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                        [enc setBytes:&n_in length:sizeof(n_in) atIndex:4]; [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
                        [enc setBytes:&row_bytes length:sizeof(row_bytes) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:ps_r4];
                        [enc setBuffer:yg offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_out + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        char tag[64];
                        snprintf(tag, sizeof(tag), "r4_%s", sg_ggml_type_name(ty));
                        if (!op_ok_tol(tag, (const float *)[yr contents], (const float *)[yg contents], n_out, 1e-4f, 1e-4f)) failures++;
                        free(xv);
                    }

                    // Check fused matvec_group_glu & matvec_group_down_accum on 4 experts of layer 0 (IQ2_XS / IQ2_S)
                    const sg_gguf_tensor_info *tg = sg_model_find(m, "blk.0.ffn_gate_exps.weight");
                    const sg_gguf_tensor_info *tu = sg_model_find(m, "blk.0.ffn_up_exps.weight");
                    const sg_gguf_tensor_info *td = sg_model_find(m, "blk.0.ffn_down_exps.weight");
                    if (tg != NULL && tu != NULL && td != NULL && tg->type == tu->type) {
                        const uint32_t ne = 4;
                        const uint32_t n_in = (uint32_t)tg->dims[0], ff = (uint32_t)tg->dims[1];
                        const uint64_t g_rb = sg_gguf_tensor_nbytes(tg) / (tg->dims[1] * tg->dims[2]);
                        const uint64_t d_rb = sg_gguf_tensor_nbytes(td) / (td->dims[1] * td->dims[2]);
                        const uint64_t g_eb = (uint64_t)ff * g_rb;
                        const uint64_t d_eb = (uint64_t)n_in * d_rb;
                        const uint64_t arena_b = (uint64_t)ne * (2 * g_eb + d_eb);
                        id<MTLBuffer> arena = [dev newBufferWithLength:(NSUInteger)arena_b options:MTLResourceStorageModeShared];
                        uint8_t *ap = (uint8_t *)[arena contents];
                        ml_group_glu_args ga; memset(&ga, 0, sizeof(ga));
                        ml_group_down_args da; memset(&da, 0, sizeof(da));
                        uint64_t cur_off = 0;
                        const uint8_t *pg = sg_gguf_tensor_data(m->g, tg);
                        const uint8_t *pu = sg_gguf_tensor_data(m->g, tu);
                        const uint8_t *pd = sg_gguf_tensor_data(m->g, td);
                        for (uint32_t e = 0; e < ne; e++) {
                            ga.off_g[e] = cur_off; memcpy(ap + cur_off, pg + (size_t)e * g_eb, g_eb); cur_off += g_eb;
                            ga.off_u[e] = cur_off; memcpy(ap + cur_off, pu + (size_t)e * g_eb, g_eb); cur_off += g_eb;
                            da.off[e]   = cur_off; memcpy(ap + cur_off, pd + (size_t)e * d_eb, d_eb); cur_off += d_eb;
                            da.probs[e] = 0.2f + 0.05f * (float)e;
                        }
                        ga.type = tg->type; ga.n_in = n_in; ga.n_out = ff; ga.n_exp = ne; ga.row_bytes = g_rb;
                        da.type = td->type; da.n_in = ff; da.n_out = n_in; da.n_exp = ne; da.accum = 0; da.row_bytes = d_rb;

                        float *xv = malloc((size_t)n_in * sizeof(float));
                        for (uint32_t i = 0; i < n_in; i++) xv[i] = frand(&seed);
                        id<MTLBuffer> xb  = [dev newBufferWithBytes:xv length:n_in * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> eh1 = [dev newBufferWithLength:(size_t)ne * ff * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> moe = [dev newBufferWithLength:(size_t)n_in * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> rg  = [dev newBufferWithLength:(size_t)ne * ff * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ru  = [dev newBufferWithLength:(size_t)ne * ff * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> rd  = [dev newBufferWithLength:(size_t)n_in * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> rm  = [dev newBufferWithLength:(size_t)n_in * sizeof(float) options:MTLResourceStorageModeShared];

                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        // Fused path
                        [enc setComputePipelineState:ps_glu];
                        [enc setBuffer:arena offset:0 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                        [enc setBuffer:eh1 offset:0 atIndex:2]; [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(ne * ((ff + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:ps_down];
                        [enc setBuffer:arena offset:0 atIndex:0]; [enc setBuffer:eh1 offset:0 atIndex:1];
                        [enc setBuffer:moe offset:0 atIndex:2]; [enc setBytes:&da length:sizeof(da) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_in + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];

                        // Reference path via plain matvec + host silu_mul & accum
                        float *ref_glu = malloc((size_t)ne * ff * sizeof(float));
                        float *ref_moe = calloc((size_t)n_in, sizeof(float));
                        const uint32_t gty = tg->type, dty = td->type;
                        for (uint32_t e = 0; e < ne; e++) {
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:ps_mv];
                            [enc setBuffer:arena offset:(NSUInteger)ga.off_g[e] atIndex:0];
                            [enc setBuffer:xb offset:0 atIndex:1]; [enc setBuffer:rg offset:(NSUInteger)e * ff * sizeof(float) atIndex:2];
                            [enc setBytes:&gty length:sizeof(gty) atIndex:3]; [enc setBytes:&n_in length:sizeof(n_in) atIndex:4];
                            [enc setBytes:&ff length:sizeof(ff) atIndex:5]; [enc setBytes:&g_rb length:sizeof(g_rb) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc setBuffer:arena offset:(NSUInteger)ga.off_u[e] atIndex:0];
                            [enc setBuffer:ru offset:(NSUInteger)e * ff * sizeof(float) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float *gp = (const float *)[rg contents] + (size_t)e * ff;
                            const float *up = (const float *)[ru contents] + (size_t)e * ff;
                            for (uint32_t i = 0; i < ff; i++) ref_glu[(size_t)e * ff + i] = (gp[i] / (1.0f + expf(-gp[i]))) * up[i];
                            memcpy((float *)[rm contents], ref_glu + (size_t)e * ff, ff * sizeof(float));
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:ps_mv];
                            [enc setBuffer:arena offset:(NSUInteger)da.off[e] atIndex:0];
                            [enc setBuffer:rm offset:0 atIndex:1]; [enc setBuffer:rd offset:0 atIndex:2];
                            [enc setBytes:&dty length:sizeof(dty) atIndex:3]; [enc setBytes:&ff length:sizeof(ff) atIndex:4];
                            [enc setBytes:&n_in length:sizeof(n_in) atIndex:5]; [enc setBytes:&d_rb length:sizeof(d_rb) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(n_in, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float *dp = (const float *)[rd contents];
                            for (uint32_t i = 0; i < n_in; i++) ref_moe[i] += da.probs[e] * dp[i];
                        }
                        if (!op_ok_tol("mvg_glu", ref_glu, (const float *)[eh1 contents], ne * ff, 1e-4f, 1e-4f)) failures++;
                        if (!op_ok_tol("mvg_down", ref_moe, (const float *)[moe contents], n_in, 1e-4f, 1e-4f)) failures++;
                        free(xv); free(ref_glu); free(ref_moe);
                    }

                    // Stride-32 K-quant parity (mv_s32=true vs mv_s32=false) across matvec & matvec_rows4
                    static const char *const S32_NAMES[] = {
                        "blk.0.attn_qkv_gate.weight", // Q5_K
                        "blk.3.attn_q.weight",        // Q6_K
                    };
                    for (size_t si = 0; si < sizeof(S32_NAMES) / sizeof(S32_NAMES[0]); si++) {
                        const sg_gguf_tensor_info *t = sg_model_find(m, S32_NAMES[si]);
                        if (t == NULL) continue;
                        const uint32_t n_in = (uint32_t)t->dims[0], n_out = (uint32_t)t->dims[1], ty = t->type;
                        const uint64_t rb = sg_gguf_tensor_nbytes(t) / n_out;
                        id<MTLBuffer> wb = [dev newBufferWithBytes:sg_gguf_tensor_data(m->g, t)
                                                            length:(NSUInteger)(n_out * rb) options:MTLResourceStorageModeShared];
                        float *xv = malloc((size_t)n_in * sizeof(float));
                        for (uint32_t i = 0; i < n_in; i++) xv[i] = frand(&seed);
                        id<MTLBuffer> xb = [dev newBufferWithBytes:xv length:n_in * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> yref = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ymvs = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> yr4s = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLComputePipelineState> p_ref = pipeline_spec_s32(dev, lib, @"matvec", ty, false, false, &err);
                        id<MTLComputePipelineState> p_mvs = pipeline_spec_s32(dev, lib, @"matvec", ty, false, true, &err);
                        id<MTLComputePipelineState> p_r4s = pipeline_spec_s32(dev, lib, @"matvec_rows4", ty, false, true, &err);
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_ref];
                        [enc setBuffer:wb offset:0 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                        [enc setBuffer:yref offset:0 atIndex:2]; [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                        [enc setBytes:&n_in length:sizeof(n_in) atIndex:4]; [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
                        [enc setBytes:&rb length:sizeof(rb) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:p_mvs]; [enc setBuffer:ymvs offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:p_r4s]; [enc setBuffer:yr4s offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_out + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        char tg1[32], tg2[32];
                        snprintf(tg1, sizeof(tg1), "s32mv_%s", sg_ggml_type_name(ty));
                        snprintf(tg2, sizeof(tg2), "s32r4_%s", sg_ggml_type_name(ty));
                        if (!op_ok_tol(tg1, (const float *)[yref contents], (const float *)[ymvs contents], n_out, 1e-4f, 1e-4f)) failures++;
                        if (!op_ok_tol(tg2, (const float *)[yref contents], (const float *)[yr4s contents], n_out, 1e-4f, 1e-4f)) failures++;
                        free(xv);
                    }

                    // matvec_glu_pair vs matvec + host silu_mul on shared expert (Q8_0)
                    {
                        const sg_gguf_tensor_info *sg = sg_model_find(m, "blk.0.ffn_gate_shexp.weight");
                        const sg_gguf_tensor_info *su = sg_model_find(m, "blk.0.ffn_up_shexp.weight");
                        id<MTLComputePipelineState> ps_pair = (sg != NULL)
                            ? pipeline_spec(dev, lib, @"matvec_glu_pair", sg->type, false, &err) : nil;
                        if (sg != NULL && su != NULL && ps_pair != nil && sg->type == su->type) {
                            const uint32_t n_in = (uint32_t)sg->dims[0], n_out = (uint32_t)sg->dims[1], ty = sg->type;
                            const uint64_t rb = sg_gguf_tensor_nbytes(sg) / n_out;
                            id<MTLBuffer> bg = [dev newBufferWithBytes:sg_gguf_tensor_data(m->g, sg) length:(NSUInteger)(n_out * rb) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> bu = [dev newBufferWithBytes:sg_gguf_tensor_data(m->g, su) length:(NSUInteger)(n_out * rb) options:MTLResourceStorageModeShared];
                            float *xv = malloc((size_t)n_in * sizeof(float));
                            for (uint32_t i = 0; i < n_in; i++) xv[i] = frand(&seed);
                            id<MTLBuffer> xb = [dev newBufferWithBytes:xv length:n_in * sizeof(float) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> yp = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> yg0 = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> yu0 = [dev newBufferWithLength:n_out * sizeof(float) options:MTLResourceStorageModeShared];
                            cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:ps_pair];
                            [enc setBuffer:bg offset:0 atIndex:0]; [enc setBuffer:bu offset:0 atIndex:1];
                            [enc setBuffer:xb offset:0 atIndex:2]; [enc setBuffer:yp offset:0 atIndex:3];
                            [enc setBytes:&ty length:sizeof(ty) atIndex:4]; [enc setBytes:&n_in length:sizeof(n_in) atIndex:5];
                            [enc setBytes:&n_out length:sizeof(n_out) atIndex:6]; [enc setBytes:&rb length:sizeof(rb) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((n_out + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc setComputePipelineState:ps_mv];
                            [enc setBuffer:bg offset:0 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                            [enc setBuffer:yg0 offset:0 atIndex:2]; [enc setBytes:&ty length:sizeof(ty) atIndex:3];
                            [enc setBytes:&n_in length:sizeof(n_in) atIndex:4]; [enc setBytes:&n_out length:sizeof(n_out) atIndex:5];
                            [enc setBytes:&rb length:sizeof(rb) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc setBuffer:bu offset:0 atIndex:0]; [enc setBuffer:yu0 offset:0 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            float *ref = malloc(n_out * sizeof(float));
                            const float *gp = (const float *)[yg0 contents], *up = (const float *)[yu0 contents];
                            for (uint32_t i = 0; i < n_out; i++) ref[i] = (gp[i] / (1.0f + expf(-gp[i]))) * up[i];
                            if (!op_ok_tol("gluPair", ref, (const float *)[yp contents], n_out, 1e-4f, 1e-4f)) failures++;
                            free(xv); free(ref);
                        }
                    }
                }
            }
        }

        failures += ml_layer_test(dev, queue, lib, m);
        if (getenv("SG_MV_BENCH") != NULL) failures += ml_mv_bench(dev, queue, lib, m);

        printf(failures == 0 ? "all metal kernels OK\n" : "%d metal kernel failures\n", failures);
        return failures == 0 ? 0 : 1;
    }
}
