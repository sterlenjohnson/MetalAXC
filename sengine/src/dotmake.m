#include "dotmake.h"
#include "dotpatch.h"
#include <stdio.h>
#include <unistd.h>

// fn with its want multiply-adds turned into 8-bit dot products. Any surprise
// (another GPU, another compiler or archive format) gives nil and says why.
id<MTLComputePipelineState> sg_dot_load(id<MTLDevice> dev, id<MTLFunction> fn, uint32_t want, uint32_t perms, char *why, size_t why_n) {
    NSError *err = nil;
    NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:
                  [NSString stringWithFormat:@"metalaxc-dot-%@.metallib", [NSUUID UUID].UUIDString]]];
    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    id<MTLComputePipelineState> ps = nil;
    if (fn == nil) { snprintf(why, why_n, "no function"); return nil; }
    pd.computeFunction = fn;
    id<MTLBinaryArchive> ar = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    NSMutableData *code = nil;
    if (ar != nil && [ar addComputePipelineFunctionsWithDescriptor:pd error:&err] && [ar serializeToURL:url error:&err])
        code = [NSMutableData dataWithContentsOfURL:url];
    if (code == nil) snprintf(why, why_n, "no binary archive");
    else if (sg_dot_patch(code.mutableBytes, code.length, want, perms, why, why_n) && [code writeToURL:url options:NSDataWritingAtomic error:&err]) {
        MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
        bd.url = url;
        ar = [dev newBinaryArchiveWithDescriptor:bd error:&err];
        if (ar != nil) {
            pd.binaryArchives = @[ ar ];
            ps = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
        }
        if (ps == nil) snprintf(why, why_n, "the patched archive did not load");
    }
    unlink(url.fileSystemRepresentation);
    return ps;
}
