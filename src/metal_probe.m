// Metal/RDNA1 capability probe. Answers the questions the backend design
// depends on, before a single kernel exists:
//   - which GPU does Metal actually hand us (5600M vs UHD 630)?
//   - what are the driver limits (buffer size, threadgroup memory, ...)?
//   - how much private VRAM can we really allocate?
//   - how much shared (host) memory, and can we wire it with mlock?

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "metal_probe.h"

#include <sys/mman.h>
#include <stdio.h>

#define MB (1024u * 1024u)
#define CHUNK (256u * MB)
#define MAX_PROBE_BYTES (8ull * 1024 * MB)

static const char *yesno(bool b) {
    return b ? "yes" : "no";
}

static void probe_devices(id<MTLDevice> *chosen) {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    printf("Metal devices: %lu\n", (unsigned long)devs.count);
    *chosen = nil;
    for (id<MTLDevice> d in devs) {
        printf("  %s\n", [[d name] UTF8String]);
        printf("    low-power=%s headless=%s unified-memory=%s removable=%s\n",
               yesno(d.isLowPower), yesno(d.isHeadless), yesno(d.hasUnifiedMemory), yesno(d.isRemovable));
        printf("    maxBufferLength        %.2f GiB\n", (double)d.maxBufferLength / (1024.0 * MB));
        printf("    recommendedWorkingSet  %.2f GiB\n", (double)d.recommendedMaxWorkingSetSize / (1024.0 * MB));
        printf("    maxThreadgroupMemory   %lu bytes\n", (unsigned long)d.maxThreadgroupMemoryLength);
        const MTLSize tg = d.maxThreadsPerThreadgroup;
        printf("    maxThreadsPerTG        %lu x %lu x %lu\n",
               (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth);
        if (!d.isLowPower && *chosen == nil) {
            *chosen = d;
        }
    }
    if (*chosen == nil && devs.count > 0) {
        *chosen = devs[0];
    }
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    printf("system default device: %s\n", def ? [[def name] UTF8String] : "(none)");
    if (def && *chosen) {
        printf("default %s chosen %s\n",
               def.registryID == (*chosen).registryID ? "==" : "!=",
               def.registryID == (*chosen).registryID ? "" : "(we pick the discrete GPU)");
    }
}

static void probe_private(id<MTLDevice> dev) {
    NSMutableArray<id<MTLBuffer>> *held = [NSMutableArray array];
    uint64_t total = 0;
    while (total < MAX_PROBE_BYTES) {
        id<MTLBuffer> b = [dev newBufferWithLength:CHUNK options:MTLResourceStorageModePrivate];
        if (b == nil) {
            break;
        }
        [held addObject:b];   // keep alive: ARC would otherwise release each chunk
        total += CHUNK;
    }
    printf("private VRAM allocation ceiling: %.2f GiB%s\n", (double)total / (1024.0 * MB),
           total >= MAX_PROBE_BYTES ? " (capped by probe)" : "");
}

static void probe_shared(id<MTLDevice> dev) {
    NSMutableArray<id<MTLBuffer>> *held = [NSMutableArray array];
    uint64_t total = 0;
    while (total < MAX_PROBE_BYTES) {
        id<MTLBuffer> b = [dev newBufferWithLength:CHUNK options:MTLResourceStorageModeShared];
        if (b == nil) {
            break;
        }
        char *p = (char *)[b contents];
        if (p == NULL) {
            break;
        }
        memset(p, 1, CHUNK);   // touch pages so nothing is lazily skipped
        [held addObject:b];
        total += CHUNK;
    }
    printf("shared host allocation ceiling:  %.2f GiB%s\n",
           (double)total / (1024.0 * MB), total >= MAX_PROBE_BYTES ? " (capped by probe)" : "");
}

static void probe_wired(id<MTLDevice> dev) {
    uint64_t locked = 0;
    enum { MAX_CHUNKS = MAX_PROBE_BYTES / CHUNK };
    void *chunks[MAX_CHUNKS] = {0};
    size_t n_chunks = 0;
    while (locked < MAX_PROBE_BYTES && n_chunks < MAX_CHUNKS) {
        void *p = NULL;
        if (posix_memalign(&p, 4096, CHUNK) != 0 || p == NULL) {
            break;
        }
        memset(p, 1, CHUNK);
        if (mlock(p, CHUNK) != 0) {
            free(p);
            break;
        }
        chunks[n_chunks++] = p;
        locked += CHUNK;
    }
    printf("mlock (wired) ceiling:           %.2f GiB%s\n",
           (double)locked / (1024.0 * MB), locked >= MAX_PROBE_BYTES ? " (capped by probe)" : "");

    if (n_chunks > 0) {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:chunks[n_chunks - 1] length:CHUNK
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
        printf("newBufferWithBytesNoCopy over wired memory: %s\n", b ? "ok" : "failed");
        b = nil;
    }
    for (size_t i = 0; i < n_chunks; i++) {
        munlock(chunks[i], CHUNK);
        free(chunks[i]);
    }
}

int sg_metal_probe(void) {
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        probe_devices(&dev);
        if (dev == nil) {
            printf("no Metal device\n");
            return 1;
        }
        printf("\nusing %s\n", [[dev name] UTF8String]);
        probe_private(dev);
        probe_shared(dev);
        probe_wired(dev);
    }
    return 0;
}
