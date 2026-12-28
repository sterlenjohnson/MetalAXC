// The prompt tile's 8-bit attention: every head size and kind against the CPU (the check in dattn.m). GPU, no model file.
#include "dattn.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) { @autoreleasepool {
    id<MTLDevice> dev = nil;
    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) dev = d;
    if (dev == nil) { puts("test_dattn: no discrete GPU, skipped"); return 0; }
    setenv("SG_DATTN_CHECK", "1", 0);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    int bad = 0;
    for (uint32_t hd = 64; hd <= 512; hd *= 2) for (int i = 0; i < 6; i++) bad += !sg_dattn_open(dev, q, hd, (const uint32_t[]){ 0, 1, 2, 4, 8, 15 }[i]);   // each kind alone, and all of them
    bad += sg_dattn_open(dev, q, 96, 0);   // no such kernel
    bad += !sg_dfit_open(dev, q);
    printf("test_dattn: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
} }
