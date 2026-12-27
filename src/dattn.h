#ifndef SG_DATTN_H
#define SG_DATTN_H
#import <Metal/Metal.h>
#include <stdint.h>
// Attention of a prompt tile over all its keys, with the scores in the GPU's own 8-bit dot products (dattn.metal).
// Queries, sinks and the output are fp32 [token][head][hd]; keys and values are rows of the KV cache.
#define SG_DA_T 64u   // from this many tokens on it pays
enum { SG_DA_Q8 = 1, SG_DA_SINK = 2, SG_DA_REL = 4, SG_DA_BOTH = 8 };   // 8-bit cache rows; a sink a head; a bias by distance; tokens of a tile see each other both ways
typedef struct { uint32_t hd, nh, nkv, pos0, win; float scale; uint32_t rows, T, ss; } sg_dattn_args;   // win 0: every key. rows: the cache's length, a ring. ss: sinks from token to token
typedef struct {
    __unsafe_unretained id<MTLBuffer> q, k, v, y, sink, rel, zk, zq;   // zk, zq: scratch of at least sg_dattn_keys / _queries bytes
    NSUInteger ko, vo, so;
} sg_dattn_io;
size_t sg_dattn_keys(const sg_dattn_args *a);
size_t sg_dattn_queries(const sg_dattn_args *a);
// Loads and checks the kernel once for each head size and kind. false: use another one (SG_DATTN=0: always).
bool sg_dattn_open(id<MTLDevice> dev, id<MTLCommandQueue> q, uint32_t hd, uint32_t kind);
void sg_dattn_encode(id<MTLComputeCommandEncoder> e, const sg_dattn_args *a, uint32_t kind, sg_dattn_io io);
// Qwen4's scores of the finished key blocks for a tile of T tokens: score[token][block], stride floats a token,
// the sum over 4 queries of max(q . key, 0) / sqrt(128). q: fp32 [T][4][128], pool: fp32 [block][128].
typedef struct { uint32_t pos0, ratio, stride, T; } sg_dfit_args;   // da_fit_args
size_t sg_dfit_keys(const sg_dfit_args *a);   // scratch
size_t sg_dfit_queries(const sg_dfit_args *a);
bool sg_dfit_open(id<MTLDevice> dev, id<MTLCommandQueue> q);   // like sg_dattn_open
void sg_dfit_encode(id<MTLComputeCommandEncoder> e, const sg_dfit_args *a, id<MTLBuffer> q, id<MTLBuffer> pool, id<MTLBuffer> score, id<MTLBuffer> zk, id<MTLBuffer> zq);
#endif
