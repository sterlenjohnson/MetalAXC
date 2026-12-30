#include "dotmake.h"
#include "dotpatch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// fn with its want multiply-adds turned into 8-bit dot products. Any surprise
// (another GPU, another compiler or archive format) gives nil and says why.
id<MTLComputePipelineState> sg_dot_load(id<MTLDevice> dev, id<MTLFunction> fn, uint32_t want, uint32_t perms, char *why, size_t why_n) {
    NSError *err = nil;
    id<MTLComputePipelineState> ps = nil;
    if (fn == nil) { snprintf(why, why_n, "no function"); return nil; }
    // Private 0700 directory avoids TOCTOU file-swap attacks in a shared TMPDIR.
    const char *base = NSTemporaryDirectory().fileSystemRepresentation;
    char dir[1024];
    const int dn = snprintf(dir, sizeof(dir), "%s/metalaxc-dot-XXXXXX", base ? base : "/tmp");
    if (dn < 0 || (size_t)dn >= sizeof(dir) || mkdtemp(dir) == NULL) {
        snprintf(why, why_n, "cannot create private temp dir");
        return nil;
    }
    (void)chmod(dir, 0700);
    char path[1088];
    snprintf(path, sizeof(path), "%s/patch.metallib", dir);
    NSURL *url = [NSURL fileURLWithPath:@(path)];

    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn;
    id<MTLBinaryArchive> ar = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    NSMutableData *code = nil;
    if (ar != nil && [ar addComputePipelineFunctionsWithDescriptor:pd error:&err] && [ar serializeToURL:url error:&err])
        code = [NSMutableData dataWithContentsOfURL:url];
    if (code == nil) {
        snprintf(why, why_n, "no binary archive");
    } else if (sg_dot_patch(code.mutableBytes, code.length, want, perms, why, why_n)) {
        if (![code writeToURL:url options:NSDataWritingAtomic error:&err]) {
            snprintf(why, why_n, "write patched archive: %s",
                     err ? err.localizedDescription.UTF8String : "failed");
        } else {
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            bd.url = url;
            ar = [dev newBinaryArchiveWithDescriptor:bd error:&err];
            if (ar != nil) {
                pd.binaryArchives = @[ ar ];
                ps = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
            }
            if (ps == nil) snprintf(why, why_n, "the patched archive did not load");
        }
    }
    unlink(path);
    rmdir(dir);
    return ps;
}
