#include "dotmake.h"
#include "dotpatch.h"
#include <CommonCrypto/CommonDigest.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

static bool dot_cache_dir(char *out, size_t n) {
    const char *off = getenv("SG_SHADER_CACHE");
    if (off != NULL && atoi(off) == 0) return false;
    const char *env = getenv("METALAXC_CACHE_DIR");
    if (env == NULL || !env[0]) env = getenv("SG_SHADER_CACHE_DIR");
    if (env != NULL && env[0]) {
        const int r = snprintf(out, n, "%s/dot", env);
        if (r < 0 || (size_t)r >= n) return false;
    } else {
        const char *home = getenv("HOME");
        if (home == NULL || !home[0]) return false;
        const int r = snprintf(out, n, "%s/Library/Caches/MetalAXC/dot", home);
        if (r < 0 || (size_t)r >= n) return false;
    }
    // Create parent and dot directories with private 0700 permissions
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", out);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0700);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0700);
    struct stat st;
    return stat(out, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool dot_cache_path(id<MTLDevice> dev, id<MTLFunction> fn, uint32_t want, uint32_t perms, char *out, size_t n) {
    NSString *lbl = fn.label;
    if (lbl == nil || lbl.length == 0) return false;
    char dir[896];
    if (!dot_cache_dir(dir, sizeof(dir))) return false;
    char osv[64] = "unknown";
    size_t osv_n = sizeof(osv) - 1;
    (void)sysctlbyname("kern.osversion", osv, &osv_n, NULL, 0);
    osv[osv_n] = '\0';
    const char *dname = dev.name ? dev.name.UTF8String : "gpu";
    const char *fname = fn.name ? fn.name.UTF8String : "";
    const char *ls = lbl.UTF8String;
    char key[1024];
    const int kn = snprintf(key, sizeof(key), "v1|%s|%s|%s|%s|%u|%u", dname, osv, fname, ls, want, perms);
    if (kn <= 0 || (size_t)kn >= sizeof(key)) return false;
    unsigned char dig[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(key, (CC_LONG)kn, dig);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char H[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[2 * i] = H[dig[i] >> 4];
        hex[2 * i + 1] = H[dig[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    const int rn = snprintf(out, n, "%s/%s.metallib", dir, hex);
    return rn > 0 && (size_t)rn < n;
}

// fn with its want multiply-adds turned into 8-bit dot products. Any surprise
// (another GPU, another compiler or archive format) gives nil and says why.
id<MTLComputePipelineState> sg_dot_load(id<MTLDevice> dev, id<MTLFunction> fn, uint32_t want, uint32_t perms, char *why, size_t why_n) {
    NSError *err = nil;
    id<MTLComputePipelineState> ps = nil;
    if (fn == nil) { snprintf(why, why_n, "no function"); return nil; }

    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn;

    // Fast path: load pre-patched binary archive from persistent disk cache
    char cpath[1024] = "";
    const bool has_cache = dot_cache_path(dev, fn, want, perms, cpath, sizeof(cpath));
    if (has_cache && access(cpath, R_OK) == 0) {
        MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
        bd.url = [NSURL fileURLWithPath:@(cpath)];
        id<MTLBinaryArchive> ar = [dev newBinaryArchiveWithDescriptor:bd error:&err];
        if (ar != nil) {
            pd.binaryArchives = @[ ar ];
            ps = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
            if (ps != nil) return ps;
        }
        pd.binaryArchives = nil;
        (void)unlink(cpath);   // stale/corrupt cache entry: regenerate below
    }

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
            if (ps == nil) {
                snprintf(why, why_n, "the patched archive did not load");
            } else if (has_cache) {
                // Persist validated patched archive atomically for instant subsequent launches
                char ctmp[1088];
                snprintf(ctmp, sizeof(ctmp), "%s.%d.%u.tmp", cpath, (int)getpid(), arc4random());
                NSURL *turl = [NSURL fileURLWithPath:@(ctmp)];
                if ([code writeToURL:turl options:0 error:nil]) {
                    (void)chmod(ctmp, 0600);
                    if (rename(ctmp, cpath) != 0) (void)unlink(ctmp);
                }
            }
        }
    }
    unlink(path);
    rmdir(dir);
    return ps;
}
