// Per-dispatch GPU profiler (SG_PROF_DISPATCH=1). See metal_prof.h.
//
// Wraps the concrete compute encoder class's setComputePipelineState: and
// dispatchThreadgroups:threadsPerThreadgroup: once at runtime, so every
// existing dispatch site is covered without touching it. Each dispatch inside
// a begin/end window is bracketed by two timestamp samples (dispatch-boundary
// sampling, supported on the 5600M); the difference is that dispatch's GPU
// execution time, excluding the launch gap between dispatches. Results are
// summed per (kernel, threadgroup count) so every matrix shows up separately.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <os/lock.h>

#include "metal_prof.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PROF_MAX_SAMPLES 32000u
#define PROF_MAX_KEYS    256u

static _Atomic bool g_on;
static bool g_swizzled;
static _Atomic bool g_window;
static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLCounterSampleBuffer> g_buf;
static uint32_t g_next;                       // next free sample index
static NSMapTable *g_names;                   // pipeline -> function name
static NSMapTable *g_cur;                     // encoder -> current pipeline (weak keys)

typedef struct {
    char     name[64];
    uint32_t tgs;
    uint32_t count;
    double   us;
} prof_key;

static uint32_t g_lab_key[PROF_MAX_SAMPLES / 2];   // per dispatch: key index
static prof_key g_keys[PROF_MAX_KEYS];
static uint32_t g_n_keys;
static uint32_t g_dropped;

static IMP g_orig_set, g_orig_dispatch;
static char g_tag[64];   // overrides the next dispatch's name when set

static uint32_t key_for(const char *name, uint32_t tgs) {
    for (uint32_t i = 0; i < g_n_keys; i++) {
        if (g_keys[i].tgs == tgs && strcmp(g_keys[i].name, name) == 0) return i;
    }
    if (g_n_keys == PROF_MAX_KEYS) return PROF_MAX_KEYS - 1;
    prof_key *k = &g_keys[g_n_keys];
    snprintf(k->name, sizeof(k->name), "%s", name);
    k->tgs = tgs;
    return g_n_keys++;
}

static void hook_set(id self, SEL sel, id<MTLComputePipelineState> ps) {
    ((void (*)(id, SEL, id))g_orig_set)(self, sel, ps);
    os_unfair_lock_lock(&g_lock);
    if (g_window) [g_cur setObject:ps forKey:self];
    os_unfair_lock_unlock(&g_lock);
}

static void hook_dispatch(id self, SEL sel, MTLSize tg, MTLSize tpt) {
    os_unfair_lock_lock(&g_lock);
    if (!g_window || g_next + 2 > PROF_MAX_SAMPLES) {
        if (g_window) g_dropped++;
        os_unfair_lock_unlock(&g_lock);
        ((void (*)(id, SEL, MTLSize, MTLSize))g_orig_dispatch)(self, sel, tg, tpt);
        return;
    }
    const uint32_t i = g_next;
    g_next += 2;
    id ps = [g_cur objectForKey:self];
    NSString *nm = ps ? [g_names objectForKey:ps] : nil;
    g_lab_key[i / 2] = key_for(g_tag[0] ? g_tag : nm ? nm.UTF8String : "?",
                               (uint32_t)(tg.width * tg.height * tg.depth));
    g_tag[0] = 0;
    os_unfair_lock_unlock(&g_lock);
    id<MTLComputeCommandEncoder> enc = self;
    [enc sampleCountersInBuffer:g_buf atSampleIndex:i withBarrier:YES];
    ((void (*)(id, SEL, MTLSize, MTLSize))g_orig_dispatch)(self, sel, tg, tpt);
    [enc sampleCountersInBuffer:g_buf atSampleIndex:i + 1 withBarrier:YES];
}

bool sg_prof_init(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    if (getenv("SG_PROF_DISPATCH") == NULL) return false;
    if (atomic_load_explicit(&g_on, memory_order_acquire)) return true;
    os_unfair_lock_lock(&g_lock);
    if (atomic_load_explicit(&g_on, memory_order_relaxed)) {
        os_unfair_lock_unlock(&g_lock);
        return true;
    }
    os_unfair_lock_unlock(&g_lock);
    if (![dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]) {
        fprintf(stderr, "prof: no dispatch-boundary counter sampling on this device\n");
        return false;
    }
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> cs in dev.counterSets) {
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
    }
    if (ts == nil) return false;
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts;
    d.storageMode = MTLStorageModeShared;
    d.sampleCount = PROF_MAX_SAMPLES;
    NSError *err = nil;
    g_buf = [dev newCounterSampleBufferWithDescriptor:d error:&err];
    if (g_buf == nil) {
        fprintf(stderr, "prof: sample buffer: %s\n", err.localizedDescription.UTF8String);
        return false;
    }
    g_names = [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsObjectPointerPersonality |
                                                 NSPointerFunctionsStrongMemory
                                    valueOptions:NSPointerFunctionsStrongMemory];
    g_cur = [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsObjectPointerPersonality |
                                               NSPointerFunctionsWeakMemory
                                  valueOptions:NSPointerFunctionsStrongMemory];
    // find the driver's concrete encoder class and wrap its two methods
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    Class cls = [enc class];
    [enc endEncoding];
    os_unfair_lock_lock(&g_lock);
    if (!g_swizzled) {
        Method ms = class_getInstanceMethod(cls, @selector(setComputePipelineState:));
        Method md = class_getInstanceMethod(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:));
        if (ms == NULL || md == NULL) {
            os_unfair_lock_unlock(&g_lock);
            return false;
        }
        g_orig_set = method_setImplementation(ms, (IMP)hook_set);
        g_orig_dispatch = method_setImplementation(md, (IMP)hook_dispatch);
        g_swizzled = true;
    }
    atomic_store_explicit(&g_on, true, memory_order_release);
    os_unfair_lock_unlock(&g_lock);
    fprintf(stderr, "prof: dispatch profiler on (%s)\n", class_getName(cls));
    return true;
}

void sg_prof_name(id<MTLComputePipelineState> ps, const char *name) {
    if (!atomic_load_explicit(&g_on, memory_order_relaxed) || ps == nil) return;
    os_unfair_lock_lock(&g_lock);
    if (atomic_load_explicit(&g_on, memory_order_relaxed)) [g_names setObject:@(name) forKey:ps];
    os_unfair_lock_unlock(&g_lock);
}

bool sg_prof_on(void) {
    return atomic_load_explicit(&g_on, memory_order_relaxed) &&
           atomic_load_explicit(&g_window, memory_order_relaxed);
}

void sg_prof_tag(const char *tag) {
    if (!atomic_load_explicit(&g_on, memory_order_relaxed)) return;
    os_unfair_lock_lock(&g_lock);
    if (atomic_load_explicit(&g_on, memory_order_relaxed)) snprintf(g_tag, sizeof(g_tag), "%s", tag);
    os_unfair_lock_unlock(&g_lock);
}

void sg_prof_begin(void) {
    if (!atomic_load_explicit(&g_on, memory_order_relaxed)) return;
    os_unfair_lock_lock(&g_lock);
    if (!atomic_load_explicit(&g_on, memory_order_relaxed)) { os_unfair_lock_unlock(&g_lock); return; }
    g_next = 0;
    g_n_keys = 0;
    g_dropped = 0;
    memset(g_keys, 0, sizeof(g_keys));
    atomic_store_explicit(&g_window, true, memory_order_release);
    os_unfair_lock_unlock(&g_lock);
}

static int cmp_us(const void *a, const void *b) {
    const double x = ((const prof_key *)a)->us, y = ((const prof_key *)b)->us;
    return x < y ? 1 : x > y ? -1 : 0;
}

// Call after every command buffer of the window has completed.
void sg_prof_end(id<MTLDevice> dev, uint32_t n_positions) {
    if (!atomic_load_explicit(&g_on, memory_order_relaxed) || !atomic_load_explicit(&g_window, memory_order_relaxed)) return;
    os_unfair_lock_lock(&g_lock);
    if (!atomic_load_explicit(&g_on, memory_order_relaxed) || !atomic_load_explicit(&g_window, memory_order_relaxed)) { os_unfair_lock_unlock(&g_lock); return; }
    atomic_store_explicit(&g_window, false, memory_order_release);
    const uint32_t next = g_next;
    const uint32_t dropped = g_dropped;
    os_unfair_lock_unlock(&g_lock);
    if (next == 0) return;
    NSData *data = [g_buf resolveCounterRange:NSMakeRange(0, next)];
    if (data == nil) { fprintf(stderr, "prof: resolve failed\n"); return; }
    const MTLCounterResultTimestamp *t = data.bytes;
    // GPU ticks -> ns, from two CPU/GPU timestamp pairs taken now
    MTLTimestamp c0, g0, c1, g1;
    [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    usleep(20000);
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    const double ns_per_tick = g1 > g0 ? (double)(c1 - c0) / (double)(g1 - g0) : 1.0;
    double total = 0.0;
    uint32_t n_disp = 0, bad = 0;
    for (uint32_t i = 0; i + 1 < next; i += 2) {
        if (t[i].timestamp == MTLCounterErrorValue || t[i + 1].timestamp == MTLCounterErrorValue ||
            t[i + 1].timestamp < t[i].timestamp) {
            bad++;
            continue;
        }
        const double us = (double)(t[i + 1].timestamp - t[i].timestamp) * ns_per_tick / 1e3;
        g_keys[g_lab_key[i / 2]].us += us;
        g_keys[g_lab_key[i / 2]].count++;
        total += us;
        n_disp++;
    }
    qsort(g_keys, g_n_keys, sizeof(g_keys[0]), cmp_us);
    const double per = n_positions ? (double)n_positions : 1.0;
    fprintf(stderr, "prof: %u dispatches, %.2f ms GPU inside dispatches per position "
                    "(%u bad samples, %u not sampled, %.3f ns/tick)\n",
            n_disp, total / 1e3 / per, bad, dropped, ns_per_tick);
    fprintf(stderr, "prof: %-34s %8s %8s %10s %8s %6s\n", "kernel", "groups", "calls/pos",
            "us/pos", "us/call", "share");
    for (uint32_t i = 0; i < g_n_keys && i < 40; i++) {
        const prof_key *k = &g_keys[i];
        fprintf(stderr, "prof: %-34s %8u %8.1f %10.1f %8.2f %5.1f%%\n", k->name, k->tgs,
                k->count / per, k->us / per, k->count ? k->us / k->count : 0.0,
                total > 0 ? 100.0 * k->us / total : 0.0);
    }
}
