// General graph backend.
//
// Runs any model whose layers are built from a small set of blocks: causal
// attention (with optional q/k norms, output gate, sliding window), gated
// linear attention, short convolution, dense and mixture-of-experts feed-
// forward. Each architecture only fills a layer table (gx_open); the encoder
// (gx_encode) is shared. One command buffer carries a whole prompt tile or
// decode token, and the next token's id stays on the GPU, so decode command
// buffers are queued ahead without a CPU round trip.
//
//   metalaxc run MODEL --prompt-ids "1 2 3" [--gen N] [--dump FILE] [--tile N]
//   metalaxc run SMALL_MODEL --ids-file LONG --skim SHORT [--keep 25]   what a larger model should read, src/skim.h
//   metalaxc run MODEL --bench PP TG
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <unistd.h>
#include "pace.h"
#include "cpu_budget.h"
#include "serve_io.h"
#include "tokenizer.h"
#include "dequant.h"
#include "genx.h"
#include "gguf.h"
#include "dflash.h"
#include "gx_format.h"
#include "see.h"
#include "dattn.h"
#include "dotmake.h"
#include "lookup.h"
#include "skim.h"
#include "stream.h"
#include "msl_source.h"
#include "genx_source.h"

#define GX_MAXL 128
#define GX_MAXE 512   // experts of a layer
#define GX_IXK 128u   // Mistral 5: width of a key of the index, fp16
#define GX_SLAB (1ull << 30)
#define GX_AHEAD 3
static inline uint64_t gx_host_cb(void) {
    static uint64_t v;
    if (!v) { const char *e = getenv("GX_HOST_CB"); v = (uint64_t)((e ? atof(e) : 5.0) * 1073741824.0); }
    return v;
}
static inline bool gx_trace_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("GX_TRACE") != NULL;
    return v != 0;
}
#define GX_HOST_CB (gx_host_cb())

typedef struct { uint32_t n_in, n_out, T, xs, ys, row_bytes, off_b, off_s, off_d, flags; } gx_mat_args;
typedef struct { uint32_t n, xs, ys, has_w; float eps; } gx_rms_args;
typedef struct { uint32_t n, block, xs, ys, hd, nk, rep, inv; } gx_had_args;
typedef struct { uint32_t hd, xh, xs, yh, ys, pos0, norm, rope, half_out; float eps, mscale; uint32_t rows; float clip, la, lf; } gx_qk_args;
typedef struct { uint32_t hd, nh, nkv, pos0, win; float scale; uint32_t segs, rows, batch, T, gq, ss; } gx_attn_args;
#define GX_SEGS 32u   // most key ranges of a one-token attention, as in genx.metal
typedef struct { uint32_t n, as, bs, ys, op; float s; } gx_ew_args;
typedef struct { uint32_t n_exp, k, T, sigmoid, bias, norm; float scale; uint32_t tt, tr, n_ff, n_embd, dbias; } gx_moe_args;
typedef struct { uint32_t n, T, gs, us, ys, op, bias; } gx_xact_args;
typedef struct { uint32_t n, nb, cur, wn, bs, qs, ys; float eps; } gx_mix_args;
typedef struct { uint32_t n, ys; float eps; } gx_ctl_args;
typedef struct { uint32_t n, T, xs, ys, heads, ds; float s; uint32_t add; } gx_sconv_args;
typedef struct { uint32_t nh, xs, pos0; float clip, la, lf; } gx_rel_args;
enum { EW_ADD, EW_SILU_MUL, EW_GELU_MUL, EW_MUL, EW_RELU2, EW_GATE, EW_SCALE, EW_SILU, EW_BIAS_SILU, XA_OSS, XA_SITU, EW_RELU2_16 };   // XA_*: only between the matrices of an expert (gx_xact)

typedef struct { __unsafe_unretained id<MTLBuffer> buf; NSUInteger off; } gx_ref;
enum { STAGE_UP, STAGE_DOWN, STAGE_N };   // S.stage[]: gate with up, down
typedef struct { gx_ref r; gx_layout l; uint32_t n_in, n_out, n_exp; uint64_t stride, stage; uint32_t place; bool on, had, grouped;   // had: reads its input through the Hadamard transform
    id<MTLBuffer> __unsafe_unretained host, at, ap; uint64_t apo; const sg_gguf_tensor_info *t; uint32_t src; uint64_t src_rb; } gx_w;   // experts: r = VRAM pool, host pool, slot table; ap + apo: spare slots (see G_rm)
enum { MIX_ATTN = 1, MIX_GDN, MIX_CONV, MIX_MAMBA2, MIX_NONE, MIX_GDP };
typedef struct { uint32_t n, ys, flags; float eps; } gx_cnorm_args;
typedef struct { uint32_t n, op; float eps; } gx_loop_args;
typedef struct { uint32_t hk, hv, m, T, xs, gs, ys; } gx_gdp_args;
typedef struct { uint32_t n, ss, ys, flags; float eps; float mix[9], w[3], ra[3], rb[3]; } gx_hc_args;
typedef struct { uint32_t n, xs, ys, half_out; float eps; } gx_lnorm_args;
typedef struct { uint32_t T, P, pos0, top, qs, wo; float s; } gx_ix_args;
typedef struct { uint32_t T, pos0, top; float scale; } gx_sel_args;
typedef struct { gx_ref w, b, mix, exit; } gx_loopc;   // what one loop number turns the conditioning into
typedef struct { uint32_t hd, heads_per_group, T, xs, dts, ys, b_off, c_off; } gx_mamba_args;

typedef struct {
    int mix;
    bool moe;
    // attention
    uint32_t hd, nh, nkv, win, rows, freq, rot;   // rot: rotated dims per head; freq: index of the inverse-frequency table
    gx_w q, k, v, o;
    gx_ref qn, kn; bool has_qkn;
    gx_ref kc, vc; bool q8;            // KV rows: fp16, or 8-bit blocks (gx_kv4)
    // gated linear attention / short convolution
    gx_w qkv, z, alpha, beta, in_proj;
    gx_ref conv_b, d;                  // Mamba-2: q = input projection
    gx_ref conv_w, dt, a, ssm_norm, conv_state, ssm_state;
    // feed-forward
    gx_w up, gate, down, route, sh_up, sh_down, sh_gate;   // sh_*: shared expert
    gx_ref sh_scale; bool has_sh_scale;           // shared expert scaled by sigmoid(<w, x>)
    uint64_t host_bytes;
    gx_ref ebias; bool has_ebias;
    gx_ref attn_norm, ffn_norm, post_attn, post_ffn;
    bool has_post_attn, has_post_ffn;
    float out_scale;
    gx_w ad_down, ad_up;               // Dory 2: adapter; norm offset, output gate and adapter gate of this loop
    gx_ref norm_b, res_gate, ad_gate; bool cond;
    uint32_t phys, own;                // block in the file; first layer that runs it (looped blocks share their weights)
    // experts: up = gate and up rows in one matrix; a scale for each expert; biases (router, gate, up, down)
    bool joined, xbias;
    gx_ref up_sc, down_sc, route_b, gate_b, up_b, down_b;
    gx_ref route_norm, exp_norm, post_mlp, post_exp; bool beside;   // Gemma 4: the dense layer (sh_*) and the experts have their own norms
    gx_ref qb, kb, vb, ob, sink; bool qkv_bias, has_sink;
    // Inkling 2 (z: output gate, alpha: distance features, beta: sinks)
    gx_w kdyn, vdyn, c_down[4], c_gain[4], c_forget[4];
    // Mistral 5 (nemochonk): three residual streams, experts of their own width between lat_down and lat_up, chosen keys (ix*)
    gx_w lat_down, lat_up, ixk, ixq, ixp;
    gx_ref lat_norm, ixkn, ixqn, ix; bool has_ffn;
    struct { float read[3], write[3], mix[9]; } hc_mix, hc_ffn; float hc_moe[3];
    uint32_t n_ram;                    // slots of the pool in RAM; higher ones are experts that stay in the file (G_dk)
    gx_ref rel_tab, rel_clip, res_q, ffn_q, msg_q, in_norm[3], post_w, ffn_w; bool full, mixed;
} gx_layer;

typedef struct {
    sg_gguf *g;
    char arch[64];
    uint32_t n_layer, n_embd, n_vocab, n_ctx, tile, slice;   // slice: most rows a mixer takes at once
    uint64_t kv_bytes;
    float eps, embd_scale, softcap, mscale;
    bool single;                       // one op per layer: mixer or feed-forward, one residual add
    uint32_t m_inner, m_heads, m_groups;   // Mamba-2
    uint64_t vram_limit, host; const char *hot; uint32_t n_hot, n_all, n_paired; double hot_share;   // expert placement
    bool legacy_q2, qk_full, v_norm, q_gate, softmax_norm_w, moe_sigmoid;
    float attn_scale;                  // 0: 1/sqrt(hd)
    int act;
    uint32_t n_exp, n_used; float exp_scale;
    uint32_t s_head, s_nv, s_nk;       // gated linear attention
    gx_w embd, head;
    uint32_t had_block; bool had_embd;  // weights in a Hadamard-rotated basis
    struct { uint32_t n; gx_ref r; } sign[4];
    gx_ref out_norm;
    gx_layer L[GX_MAXL];
    uint32_t n_in, n_rec, loops, house;   // Dory 2: input layers, looped layers, loops, writes per token
    gx_loopc loop[16]; gx_w st_up; gx_ref st_bias;
    bool nemo5, disk; uint32_t lat, gdp_v, gdp_k, ix_top; float hc_out[3];   // Mistral 5: width of the experts' rows, values and keys of a delta product head, keys a token attends to
    bool ink; uint32_t core0, core1, passes; gx_ref tok_norm, out_q; float qk_clip, rel_clip, log_a, log_f;   // Inkling 2: looped blocks [core0, core1)
    uint64_t vram;
} gx_model;

static id<MTLDevice> G_dev;
static id<MTLLibrary> G_lib, G_lib0;
static id<MTLCommandQueue> G_q;
static NSMutableArray *G_hold;
static NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *G_ps;
static id<MTLBuffer> G_inv[2];
static gx_model M;

static double now_s(void) { struct timeval t; gettimeofday(&t, NULL); return (double)t.tv_sec + (double)t.tv_usec * 1e-6; }
static void die(const char *what, const char *why) { fprintf(stderr, "genx: %s: %s\n", what, why ? why : "failed"); exit(1); }

// ---- pipelines --------------------------------------------------------------
enum { P_MV, P_MV2, P_MV4, P_PACKX, P_MVDX, P_MVDXP, P_MVP, P_MM_L, P_MM_M, P_MM_S, P_MM_T, P_MMX, P_MVX, P_EMBED, P_RMS, P_ADDRMS, P_ADDRMS_AFTER, P_QK, P_QK3, P_AT64, P_AT128, P_AT256, P_AT512, P_PA64, P_PA128, P_PA256, P_PA512, P_BLK64, P_BLK, P_BLK256, P_BLK512, P_ONE64, P_ONE128, P_ONE256, P_ONE512, P_MERGE, P_EW, P_EWP, P_GPRE, P_GPOST, P_DPRE, P_DPOST, P_ARGMAX, P_HAD,
       P_ROUTE, P_COUNT, P_TILES, P_SLOTS, P_COMB, P_MAMBA, P_SHGATE, P_FETCH, P_FETCH1, P_MVF32, P_CNORM, P_LOOP, P_GDP, P_GDPR, P_GDPG, P_XACT, P_MIX, P_CTLI, P_CTLO, P_CTL1D, P_CTL1U, P_SCONV, P_SKEEP, P_REL, P_DOTW, P_DOTWX, P_GDN_GATES, P_GDNX, P_CONVX, P_HC, P_GDPW, P_LNORM, P_IXS, P_IXT, P_SELD, P_SELS, P_SELV, P_GDN, P_GDNR, P_CONV, P_GATES, P_L2N, P_DOTX, P_N };
static const char *P_NAME[P_N] = { "gx_mv", "gx_mv2", "gx_mv4", "gx_packx", "gx_mvd_x", "gx_mvd_xp", "gx_mvp", "gx_mm_l", "gx_mm_m", "gx_mm_s", "gx_mm_t", "gx_mmx", "gx_mvx", "gx_embed", "gx_rms", "gx_addrms", "gx_addrms_after", "gx_qk", "gx_qk3",
    "gx_attn_64", "gx_attn_128", "gx_attn_256", "gx_attn_512", "gx_pair_64", "gx_pair_128", "gx_pair_256", "gx_pair_512", "gx_block_64", "gx_block_128", "gx_block_256", "gx_block_512", "gx_one_64", "gx_one_128", "gx_one_256", "gx_one_512", "gx_attn_merge", "gx_ew", "gx_ewp", "gx_gdn_pre", "gx_gdn_post", "gx_gdp_pre", "gx_gdp_post", "gx_argmax", "gx_hadamard", "gx_route", "gx_moe_count", "gx_moe_tiles",
    "gx_moe_slots", "gx_moe_comb", "gx_mamba2", "gx_shgate", "gx_fetch", "gx_fetch1", "gx_mv_f32", "gx_cnorm", "gx_loop", "gx_gdp", "gx_gdp_rows", "gx_gdp_gates", "gx_xact", "gx_mix", "gx_ctl_in", "gx_ctl_out", "gx_ctl1_down", "gx_ctl1_up", "gx_sconv", "gx_sconv_keep", "gx_rel", "gx_dot_w", "gx_dot_wx", "gx_gdn_gates", "gx_gdn_redo", "gx_conv_redo", "gx_hc", "gx_gdp_wide", "gx_lnorm", "gx_ix_score", "gx_ix_select", "gx_sel_dot", "gx_sel_soft", "gx_sel_sum", "gdn_seq", "gdn_seq_rows", "conv1d_seq", "t_ssm_gates", "t_l2norm", "dot_x" };

static uint64_t gx_src_hash(void) {
    static uint64_t h;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ h = sg_dot_fnv64(GX_MSL_SOURCE); });
    return h;
}
static id<MTLLibrary> compile(const char *src) {
    MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = NO;
#pragma clang diagnostic pop
    NSError *e = nil;
    id<MTLLibrary> l = [G_dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:o error:&e];
    if (l == nil) die("kernel library", e.localizedDescription.UTF8String);
    return l;
}

static id<MTLComputePipelineState> G_ps_fast[P_N][256];

static id<MTLComputePipelineState> P(int p, uint32_t type) {
    if (p >= 0 && p < P_N && type < 256) {
        id<MTLComputePipelineState> __unsafe_unretained fast = G_ps_fast[p][type];
        if (fast != nil) return fast;
    }
    NSNumber *key = @(p * 1024 + (int)type);
    id<MTLComputePipelineState> ps = G_ps[key];
    if (ps != nil) {
        if (p >= 0 && p < P_N && type < 256) G_ps_fast[p][type] = ps;
        return ps;
    }
    id<MTLLibrary> lib = G_lib;
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    if (p >= P_GDN) {
        if (G_lib0 == nil) G_lib0 = compile(SG_MSL_SOURCE);
        lib = G_lib0;
    } else {
        const uint32_t R = 4;
        [cv setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&R type:MTLDataTypeUInt atIndex:1];
    }
    NSError *e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:@(P_NAME[p]) constantValues:cv error:&e];
    if (f != nil) ps = [G_dev newComputePipelineStateWithFunction:f error:&e];
    if (ps == nil) die(P_NAME[p], e.localizedDescription.UTF8String);
    G_ps[key] = ps;
    if (p >= 0 && p < P_N && type < 256) G_ps_fast[p][type] = ps;
    if (getenv("GX_DEBUG") != NULL) fprintf(stderr, "pipeline %s type %u: simd width %lu, max threads %lu\n", P_NAME[p], type,
                                           (unsigned long)ps.threadExecutionWidth, (unsigned long)ps.maxTotalThreadsPerThreadgroup);
    return ps;
}

typedef struct {
    id<MTLBuffer> x, nrm, a, b, c, d, e, f, logits, out_id, ids, moe_ids, moe_w, slot, tok, cnt, off, tiles, ind, use, stage[STAGE_N], dump, part, st, h, in, dw, dx, last, nrs, had, pack, side, rel, og, blk, bank, pre, mix, msg, cat, q3, dt, ex, first, xi, lat, ixs, ixi, ixw;   // dw, dx: weights and activations in int8;   // last: serve reads the logits of the last row here
    NSUInteger pack_len;
} gx_scratch;
static gx_scratch S;

// ---- pictures (see.h) ----------------------------------------------------------
static bool G_rows, G_see;    // the prompt has some; and its places are not 0, 1, 2, ..
static bool G_both;           // the tile is a picture whose tokens see each other in both directions
static id<MTLBuffer> G_pos;   // then: the place (time, row, column) of every row of the K/V cache

// ---- memory and weights -------------------------------------------------------
// Only the weight slabs (written once, waited for) skip hazard tracking:
// scratch and state are read by later encoders and copied out by blits.
static id<MTLBuffer> vram_opt(NSUInteger n, MTLResourceOptions o) {
    id<MTLBuffer> b = [G_dev newBufferWithLength:n options:MTLResourceStorageModePrivate | o];
    if (b == nil) die("VRAM allocation", "out of memory");
    [G_hold addObject:b];
    M.vram += n;
    return b;
}
static id<MTLBuffer> vram(NSUInteger n) { return vram_opt(n, 0); }
static id<MTLBuffer> zeroed(NSUInteger n) {
    id<MTLBuffer> b = vram(n);
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:b range:NSMakeRange(0, n) value:0];
    [bl endEncoding]; [cb commit];   // FIFO on G_q: completes before any subsequent compute CB
    return b;
}

// Weights go into 1 GiB private slabs. A tensor is repacked by all cores into
// one of two shared staging buffers while the GPU copies the other.
static struct { __unsafe_unretained id<MTLBuffer> slab; uint64_t used, cap; id<MTLBuffer> st[2]; id<MTLCommandBuffer> cb[2]; int cur; uint64_t left; sg_stream *files; uint8_t *rows; uint64_t rows_cap; } U;
#define GX_STAGE (64ull << 20)
static gx_ref place(uint64_t n) {   // one right after the other: see joins()
    n = (n + 15) & ~15ull;
    if (U.slab == nil || U.used + n > U.cap) {
        uint64_t cap = U.left < GX_SLAB ? U.left : GX_SLAB;
        if (cap < n) cap = n;
        U.slab = vram_opt(cap, MTLResourceHazardTrackingModeUntracked); U.cap = cap; U.used = 0;
    }
    gx_ref r = { U.slab, U.used };
    U.used += n;
    U.left -= U.left < n ? U.left : n;
    return r;
}
static void repack(uint8_t *dst, const gx_layout *l, const uint8_t *src, uint64_t src_rb, uint64_t n, uint32_t src_type) {
    sg_cpu_apply(SG_CPU_PHASE_LOAD, (size_t)(n + 63) / 64, ^(size_t k) {
        for (uint64_t i = k * 64; i < n && i < (k + 1) * 64; i++) {
            const uint8_t *s = src + i * src_rb;
            uint8_t *d = dst + i * l->row_bytes;
            if (src_type == l->type) gx_repack_row(l, s, d);
            else if (src_type == SG_GGML_TYPE_PTQ1_0) {
                uint8_t t[34 * 256];   // rows up to 32768 weights, checked in shape()
                gx_ptq1_to_pq2(s, t, l->n_in);
                gx_repack_row(l, t, d);
            }
            else sg_dequant_row(src_type, s, (float *)d, l->n_in);
        }
    });
}
static void upload(gx_ref r, const gx_layout *l, const uint8_t *src, uint64_t src_rb, uint64_t rows, uint32_t src_type) {
    const uint64_t per = GX_STAGE / l->row_bytes;
    for (uint64_t r0 = 0; r0 < rows; r0 += per) {
        const uint64_t n = rows - r0 < per ? rows - r0 : per;
        const int c = U.cur ^= 1;
        if (U.cb[c] != nil) [U.cb[c] waitUntilCompleted];
        repack(U.st[c].contents, l, src + r0 * src_rb, src_rb, n, src_type);
        id<MTLCommandBuffer> cb = [G_q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:U.st[c] sourceOffset:0 toBuffer:r.buf destinationOffset:r.off + r0 * l->row_bytes size:n * l->row_bytes];
        [bl endEncoding]; [cb commit];
        U.cb[c] = cb;
    }
}

static const sg_gguf_tensor_info *tensor(const char *name, bool must) {
    const sg_gguf_tensor_info *t = sg_gguf_find_tensor(M.g, name);
    if (t == NULL && must) die(name, "tensor missing");
    return t;
}
// the tensor's bytes, checked against the file size
static const uint8_t *tensor_bytes(const sg_gguf_tensor_info *t, const char *name, uint64_t n) {
    const uint8_t *p = sg_gguf_tensor_data(M.g, t);
    if (M.legacy_q2 && t->type == SG_GGML_TYPE_Q2_0) {   // the reader checks the longer group-64 size
        sg_gguf_tensor_info b = *t;
        b.type = SG_GGML_TYPE_PQ2_0;
        p = sg_gguf_tensor_data(M.g, &b);
        n = 0;
    }
    if (p == NULL || n > sg_gguf_tensor_nbytes(t)) die(name, "tensor data outside the file");
    return p;
}
// Old repositories store 128-weight groups under the id of today's 64-weight
// Q2_0: consecutive tensors are then closer than a Q2_0 tensor is long.
static bool legacy_q2(void) {
    const uint64_t nt = sg_gguf_n_tensors(M.g);
    for (uint64_t i = 0; i < nt; i++) {
        const sg_gguf_tensor_info *a = sg_gguf_tensor_at(M.g, i);
        if (a->type != SG_GGML_TYPE_Q2_0) continue;
        const uint64_t anb = sg_gguf_tensor_nbytes(a);
        for (uint64_t j = 0; j < nt; j++) {
            const sg_gguf_tensor_info *b = sg_gguf_tensor_at(M.g, j);
            if (b->shard == a->shard && b->offset > a->offset && b->offset - a->offset < anb) return true;
        }
    }
    return false;
}
static uint32_t weight_type(const sg_gguf_tensor_info *t) { return t->type == SG_GGML_TYPE_Q2_0 && M.legacy_q2 ? SG_GGML_TYPE_PQ2_0 : t->type; }
static gx_w shape(const char *name, bool must) {   // everything but the weights
    gx_w w; memset(&w, 0, sizeof(w));
    const sg_gguf_tensor_info *t = tensor(name, must);
    if (t == NULL) return w;
    w.n_in = (uint32_t)t->dims[0]; w.n_out = (uint32_t)t->dims[1]; w.n_exp = t->n_dims > 2 ? (uint32_t)t->dims[2] : 1;
    uint32_t bs, bb;
    const uint32_t type = weight_type(t);
    if (!sg_ggml_type_traits(type, &bs, &bb)) die(name, "unknown weight type");
    const uint32_t to = type == SG_GGML_TYPE_PTQ1_0 ? SG_GGML_TYPE_PQ2_0 : type;   // ternary digits run as 2-bit rows
    if (!gx_layout_of(to, w.n_in, &w.l) && !gx_layout_of(0, w.n_in, &w.l)) die(name, "row length is not a multiple of 32");
    if (w.n_in > 32768) die(name, "rows longer than 32768");
    if (w.l.type != to) {
        if (bs > 256) die(name, "block size exceeds probe buffer");
        float probe[256];
        uint8_t z[1024] = { 0 };
        if (!sg_dequant_row(type, z, probe, bs)) die(name, sg_ggml_type_name(t->type));
    }
    w.stride = (uint64_t)w.l.row_bytes * w.n_out;
    w.on = true;
    return w;
}
// the tensor's data in file order, valid until the next call; *rb bytes per row
static const uint8_t *weight_rows(const gx_w *w, const char *name, uint64_t *rb, uint32_t *type) {
    const sg_gguf_tensor_info *t = tensor(name, true);
    uint32_t bs = 1, bb = 0;
    *type = weight_type(t);
    sg_ggml_type_traits(*type, &bs, &bb);
    *rb = (uint64_t)w->n_in / bs * bb;
    const uint64_t n = *rb * w->n_out * w->n_exp;
    (void)tensor_bytes(t, name, n);   // checks the size
    if (U.files == NULL && (U.files = sg_stream_open(M.g, false)) == NULL) die(name, "cannot open the model for reading");
    if (n > U.rows_cap) {
        free(U.rows);
        if ((U.rows = malloc(n)) == NULL) die(name, "out of memory");
        U.rows_cap = n;
    }
    sg_gguf_tensor_info b = *t;
    b.type = *type;   // an old Q2_0 is shorter than its type id says
    uint8_t *const rows = U.rows;
    if (!sg_stream_tensor(U.files, &b, ^(uint64_t off, const uint8_t *p, size_t k) { memcpy(rows + off, p, k); })) die(name, "read failed");
    return rows;
}
static bool had_listed(const char *key, const char *name) {
    const sg_gguf_value *v = M.had_block ? sg_gguf_find(M.g, key) : NULL;
    if (v == NULL || v->type != SG_GGUF_TYPE_ARRAY || v->v.arr.type != SG_GGUF_TYPE_STRING) return false;
    for (uint64_t i = 0; i < v->v.arr.n; i++) {
        const sg_str *s = &v->v.arr.items[i].v.str;
        if (s->len == strlen(name) && memcmp(s->data, name, s->len) == 0) return true;
    }
    return false;
}
// Q2_0 has a scale for every 64 weights, 18 bytes a block. Ternary models have one
// for 128, so their files repeat each: if every pair of blocks in the matrix agrees,
// its rows become PQ2_0, 34 bytes for 36, with the same values. GX_PAIR=0: as in the file.
static bool pair_scales(gx_w *w, uint8_t *rows, uint64_t *rb, uint32_t *type) {
    static int on = -1;
    if (on < 0) on = getenv("GX_PAIR") == NULL || atoi(getenv("GX_PAIR")) != 0;
    gx_layout l;
    if (!on || *type != SG_GGML_TYPE_Q2_0 || w->l.type != SG_GGML_TYPE_Q2_0 || w->n_in % 128 != 0 || !gx_layout_of(SG_GGML_TYPE_PQ2_0, w->n_in, &l)) return false;
    const uint64_t n = *rb * w->n_out / 36;
    const size_t parts = 64;
    __block atomic_bool same = true;
    sg_cpu_apply(SG_CPU_PHASE_LOAD, parts, ^(size_t k) {
        for (uint64_t i = n * k / parts; i < n * (k + 1) / parts; i++) if (memcmp(rows + i * 36, rows + i * 36 + 18, 2) != 0) { atomic_store(&same, false); return; }
    });
    if (!atomic_load(&same)) return false;
    for (uint64_t i = 0; i < n; i++) {   // front to back: never writes past what it has read
        memmove(rows + i * 34, rows + i * 36, 18);
        memmove(rows + i * 34 + 18, rows + i * 36 + 20, 16);
    }
    const uint64_t was = w->stride;
    w->l = l; w->stride = (uint64_t)l.row_bytes * w->n_out;
    U.left -= U.left < was - w->stride ? U.left : was - w->stride;   // the last slab gets that much smaller
    *rb = (uint64_t)w->n_in / 128 * 34; *type = SG_GGML_TYPE_PQ2_0;
    M.n_paired++;
    return true;
}
static gx_w matrix(const char *name, bool must) {
    gx_w w = shape(name, must);
    if (!w.on) return w;
    uint64_t rb; uint32_t type;
    const uint8_t *src = weight_rows(&w, name, &rb, &type);
    pair_scales(&w, U.rows, &rb, &type);
    w.r = place(w.stride);
    upload(w.r, &w.l, src, rb, w.n_out, type);
    w.had = had_listed("prism.hadamard.weight_names", name);
    return w;
}
static uint64_t vram_bytes(const sg_gguf_tensor_info *t) {   // an upper bound of a tensor's size as the kernels read it
    const bool pt = t->type == SG_GGML_TYPE_PTQ1_0;
    return sg_gguf_tensor_nbytes(t) / (pt ? 28 : 34) * (pt ? 34 : 35) + 1024;
}
// The word table is read one row per token, so when the file is too big for VRAM
// it goes to RAM and the matrices, read whole for every token, keep the VRAM.
// GX_EMBD_HOST=0/1: never, always.
#define GX_TIGHT (6656ull << 20)   // bytes of weights from which room is short
static bool embd_host(void) {
    if (tensor("output.weight", false) == NULL) return false;   // the table is the head too
    if (getenv("GX_EMBD_HOST")) return atoi(getenv("GX_EMBD_HOST")) != 0;
    uint64_t n = 0;
    for (uint64_t i = 0; i < sg_gguf_n_tensors(M.g); i++) n += vram_bytes(sg_gguf_tensor_at(M.g, i));
    return n > GX_TIGHT;
}
static gx_w table(const char *name) {
    if (!embd_host()) return matrix(name, true);
    gx_w w = shape(name, true);
    uint64_t rb; uint32_t type;
    const uint8_t *src = weight_rows(&w, name, &rb, &type);
    id<MTLBuffer> b = [G_dev newBufferWithLength:w.stride options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (b == nil) die(name, "out of memory");
    [G_hold addObject:b];
    repack(b.contents, &w.l, src, rb, w.n_out, type);
    U.left -= U.left < w.stride ? U.left : w.stride;
    M.host += w.stride;
    w.r = (gx_ref){ b, 0 };
    return w;
}
// Experts that fit neither in VRAM nor in RAM stay in the file (M.disk). A layer's cold experts
// have slots 0 .. n_ram - 1 in its pool in RAM and the slots after those are experts in the file,
// so a slot is a place in the stage for both. While one token is written the CPU brings what the
// token uses (bounce) and an expert it had to read takes the slot of the one not used for longest.
static struct {
    sg_stream *f;
    uint64_t ram;            // bytes for experts in RAM
    int16_t *owner;          // [layer][cold slot]: the expert there
    uint32_t *stamp, clock;  // [layer][expert]: when it was last used
    _Atomic uint64_t reads, bytes;
    uint64_t used, cold, file;   // while single tokens are written: experts used, those of them not in VRAM, those read from the file
    double fill;                 // seconds the card waited for them
} G_dk;
static void disk_show(uint32_t tokens) {
    if (G_dk.used && tokens) printf("genx: experts of a token: %.1f in VRAM, %.1f in RAM, %.1f from the file; %.1f ms to bring them\n", (double)(G_dk.used - G_dk.cold) / tokens, (double)(G_dk.cold - G_dk.file) / tokens,
        (double)G_dk.file / tokens, G_dk.fill * 1e3 / tokens);
}
// GX_RAM_GIB, or what is available now but 6 GiB: the system counts memory as available that it has to swap
// for (10 GiB of experts swapped out gigabytes and wrote a quarter as fast as 3). 6.5 GiB at most, as
// Qwen4 has: of the pools past what the card can map (GX_MAPPED) the CPU copies what a token needs.
static uint64_t ram_room(void) {
    if (getenv("GX_RAM_GIB")) return (uint64_t)(atof(getenv("GX_RAM_GIB")) * 1073741824.0);
    int level = 50; uint64_t mem = 16ull << 30; size_t a = sizeof(level), b = sizeof(mem);
    sysctlbyname("kern.memorystatus_level", &level, &a, NULL, 0); sysctlbyname("hw.memsize", &mem, &b, NULL, 0);
    const uint64_t have = mem / 100 * (uint64_t)level, keep = 6ull << 30, most = 13ull << 29;
    const uint64_t room = have > keep + (1ull << 30) ? have - keep : 1ull << 30;
    return room < most ? room : most;
}
// rows [r0, r1) of expert e as the kernels read them; dst: where the expert begins. Any number of threads.
static void expert_load(const gx_w *w, uint32_t e, uint32_t r0, uint32_t r1, uint8_t *dst) {
    enum { N = 32 };
    static uint8_t *buf[N]; static size_t cap[N]; static atomic_flag busy[N];
    const uint64_t at = ((uint64_t)e * w->n_out + r0) * w->src_rb, n = (uint64_t)(r1 - r0) * w->src_rb;
    const uint64_t fo = sg_gguf_tensor_file_offset(M.g, w->t) + at, nb = sg_gguf_tensor_nbytes(w->t);
    uint64_t lead = fo & 4095, len;   // whole pages past the cache
    if (lead > at) lead = 0;
    len = (lead + n + 4095) & ~4095ull;
    if (at - lead + len > nb) len = nb - (at - lead);
    int k = 0;
    while (atomic_flag_test_and_set(&busy[k])) { k = (k + 1) % N; __builtin_ia32_pause(); }
    if (cap[k] < len) { free(buf[k]); cap[k] = 0; if (posix_memalign((void **)&buf[k], 16384, (len + 16383) & ~16383ull) != 0) die("experts", "out of memory"); cap[k] = len; }
    if (!sg_stream_read(G_dk.f, w->t, at - lead, buf[k], len)) die("experts", "read failed");
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *src = buf[k] + lead + (uint64_t)(r - r0) * w->src_rb;
        if (w->src == w->l.type) gx_repack_row(&w->l, src, dst + (uint64_t)r * w->l.row_bytes);
        else sg_dequant_row(w->src, src, (float *)(dst + (uint64_t)r * w->l.row_bytes), w->l.n_in);
    }
    atomic_flag_clear(&busy[k]);
    atomic_fetch_add(&G_dk.reads, 1); atomic_fetch_add(&G_dk.bytes, len);
}
// all experts of matrix w to their slots in VRAM and RAM
static void experts_in(const gx_w *w, uint32_t n_ram) {
    const uint32_t *slot = w->at.contents;
    uint32_t *ex = malloc(M.n_exp * 4ul), nv = 0;
    for (uint32_t e = 0; e < M.n_exp; e++) if (!(slot[e] >> 31)) nv++;
    for (uint32_t e = 0; e < M.n_exp; e++) if (!(slot[e] >> 31)) ex[slot[e]] = e;
    const uint32_t per = (uint32_t)(GX_STAGE / w->stride);
    if (per == 0) die("experts", "too big for the staging buffer");
    for (uint32_t s = 0; s < nv; s += per) {
        const uint32_t n = nv - s < per ? nv - s : per;
        const int c = U.cur ^= 1;
        if (U.cb[c] != nil) [U.cb[c] waitUntilCompleted];
        uint8_t *st = U.st[c].contents;
        sg_cpu_apply(SG_CPU_PHASE_LOAD, n, ^(size_t i) { expert_load(w, ex[s + i], 0, w->n_out, st + i * w->stride); });
        id<MTLCommandBuffer> cb = [G_q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:U.st[c] sourceOffset:0 toBuffer:w->r.buf destinationOffset:s * w->stride size:n * w->stride];
        [bl endEncoding]; [cb commit];
        U.cb[c] = cb;
    }
    uint8_t *host = w->host.contents;
    sg_cpu_apply(SG_CPU_PHASE_LOAD, M.n_exp, ^(size_t e) {
        const uint32_t c = slot[e] & 0x7fffffffu;
        if (slot[e] >> 31 && c < n_ram) expert_load(w, (uint32_t)e, 0, w->n_out, host + c * w->stride);
    });
    free(ex);
}
// Experts are placed last, into what the VRAM limit leaves. With --hot the
// most used experts of earlier runs go first, else every layer gets the same share.
typedef struct { uint32_t il, e; uint64_t score; } gx_rank;
static int by_score(const void *a, const void *b) {
    const gx_rank *x = a, *y = b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return x->e != y->e ? (x->e < y->e ? -1 : 1) : (x->il > y->il) - (x->il < y->il);
}
static void place_experts(void) {
    const uint32_t N = M.n_layer * M.n_exp;
    if (N == 0) return;
    uint32_t *use = calloc(N, 4), nr = 0;
    FILE *f = M.hot ? fopen(M.hot, "rb") : NULL;
    if (f) { if (fread(use, 4, N, f) != N) die(M.hot, "expert usage file does not fit this model"); fclose(f); }
    gx_rank *r = malloc(N * sizeof(*r));
    uint32_t *at_r = malloc(N * 4ul);
    uint8_t *in = calloc(N, 1);
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe)
        for (uint32_t e = 0; e < M.n_exp; e++) {   // a looped block is read once a loop
            const uint32_t own = M.L[il].own * M.n_exp + e;
            if (M.L[il].own == il) { at_r[own] = nr; r[nr++] = (gx_rank){ il, e, 0 }; }
            r[at_r[own]].score += f ? use[il * M.n_exp + e] : 1;
        }
    qsort(r, nr, sizeof(*r), by_score);
    // The stage holds one layer's host experts, each kind of matrix at the same place for all layers
    // (gate and up may already be the next layer's while down is in use), and comes out of the same limit,
    // so its size and the placement are settled together. A buffer for each place: as one buffer Metal
    // would let no copy into it run beside a layer that reads the other part.
    uint64_t stage = 0, hits = 0, all = 0, part[3] = { 0 };   // up, down, gate
    for (int pass = 0;; pass++) {
        uint64_t left = M.vram_limit > M.vram + stage ? M.vram_limit - M.vram - stage : 0, cold[GX_MAXL] = { 0 }, big = 0;   // cold: experts of a layer
        memset(in, 0, N); hits = all = 0; M.n_hot = 0;
        for (uint32_t i = 0; i < nr; i++) {
            const gx_layer *L = &M.L[r[i].il];
            const uint64_t b = L->up.stride + L->down.stride + (L->gate.on ? L->gate.stride : 0);
            all += r[i].score;
            if (b <= left) { left -= b; in[r[i].il * M.n_exp + r[i].e] = 1; hits += r[i].score; M.n_hot++; continue; }
            left = 0; cold[r[i].il]++;
        }
        memset(part, 0, sizeof(part));
        for (uint32_t il = 0; il < M.n_layer; il++) if (cold[il]) {
            const gx_layer *L = &M.L[il];
            const uint64_t b[3] = { L->up.stride, L->down.stride, L->gate.on ? L->gate.stride : 0 };
            for (int k = 0; k < 3; k++) if (cold[il] * b[k] > part[k]) part[k] = (cold[il] * b[k] + 255) & ~255ull;
        }
        big = part[0] + part[1] + part[2];
        if (big <= stage) break;
        if (pass == 20) die("experts", "no stable placement for this VRAM limit");
        stage = big + (pass > 5 ? big / 16 : 0);
    }
    if (stage) { S.stage[STAGE_UP] = vram(part[0] + part[2]); S.stage[STAGE_DOWN] = vram(part[1]); }
    M.n_all = nr; M.hot_share = all ? (double)hits / (double)all : 0;
    uint64_t cold = 0;
    uint32_t quota[GX_MAXL];   // experts of a layer in RAM
    for (uint32_t i = 0; i < nr; i++) if (!in[r[i].il * M.n_exp + r[i].e]) { const gx_layer *L = &M.L[r[i].il]; cold += L->up.stride + L->down.stride + (L->gate.on ? L->gate.stride : 0); }
    if (cold) {
        G_dk.ram = ram_room();
        M.disk = cold > G_dk.ram && (getenv("GX_DISK") == NULL || atoi(getenv("GX_DISK")) != 0);
    }
    if (M.disk) {
        for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own != il) die("experts", "looped layers cannot leave them in the file");
        if ((G_dk.f = sg_stream_open(M.g, false)) == NULL) die("experts", "cannot open the model for reading");
        G_dk.owner = malloc(N * sizeof(int16_t)); G_dk.stamp = calloc(N, 4);
        if (G_dk.owner == NULL || G_dk.stamp == NULL) die("experts", "out of memory");
    }
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own == il) {
        gx_layer *L = &M.L[il];
        gx_w *ws[3] = { &L->up, &L->down, &L->gate };
        static const char *const nm[3] = { "up", "down", "gate" };
        uint32_t nv = 0, nh = 0;
        id<MTLBuffer> at = [G_dev newBufferWithLength:M.n_exp * 4 options:MTLResourceStorageModeShared];
        [G_hold addObject:at];
        uint32_t *slot = at.contents;
        for (uint32_t e = 0; e < M.n_exp; e++) slot[e] = in[il * M.n_exp + e] ? nv++ : (nh++ | 0x80000000u);
        quota[il] = nh;
        if (M.disk && nh) {   // the most used of them in RAM
            quota[il] = (uint32_t)((double)nh * (double)G_dk.ram / (double)cold);
            if (quota[il] < 2 * M.n_used) quota[il] = 2 * M.n_used;
            if (quota[il] > nh) quota[il] = nh;
            uint32_t c = 0;
            for (uint32_t i = 0; i < nr; i++) if (r[i].il == il && slot[r[i].e] >> 31) { G_dk.owner[il * M.n_exp + c] = (int16_t)r[i].e; slot[r[i].e] = c++ | 0x80000000u; }
        }
        L->n_ram = nh = quota[il];
        const uint32_t n_cold = M.n_exp - nv;
        for (int k = 0; k < 3; k++) if (ws[k]->on) {
            gx_w *w = ws[k];
            char name[96]; snprintf(name, sizeof(name), "blk.%u.ffn_%s_exps.weight", L->phys, k == 0 && L->joined ? "gate_up" : nm[k]);
            uint64_t rb = 0; uint32_t type = 0;
            const uint8_t *src = M.disk ? NULL : weight_rows(w, name, &rb, &type);
            if (M.disk) {
                uint32_t bs = 1, bb = 0;
                w->t = tensor(name, true); w->src = weight_type(w->t);
                sg_ggml_type_traits(w->src, &bs, &bb);
                w->src_rb = (uint64_t)w->n_in / bs * bb;
                (void)tensor_bytes(w->t, name, w->src_rb * w->n_out * w->n_exp);
                if (w->src == SG_GGML_TYPE_PTQ1_0) die(name, "cannot stay in the file");
            }
            w->at = at;
            if (nv > 0) {
                w->r.buf = vram_opt(nv * w->stride, MTLResourceHazardTrackingModeUntracked);
            } else {
                static id<MTLBuffer> dummy_exp = nil;
                if (dummy_exp == nil) dummy_exp = [G_dev newBufferWithLength:16 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
                w->r.buf = dummy_exp;
            }
            w->r.off = 0;
            if (nh) {
                id<MTLBuffer> hb = [G_dev newBufferWithLength:nh * w->stride options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (hb == nil) die("host memory for experts", "out of memory");
                [G_hold addObject:hb];
                w->host = hb;
                L->host_bytes += nh * w->stride;
                w->stage = k == 2 ? part[0] : 0; w->place = k == 1 ? STAGE_DOWN : STAGE_UP;
                if (n_cold * w->stride > part[k]) die("experts", "stage too small");
            }
            if (M.disk) experts_in(w, nh);
            else for (uint32_t e = 0; e < M.n_exp;) {   // runs of neighbours in one pool
                uint32_t e1 = e + 1;
                while (e1 < M.n_exp && slot[e1] >> 31 == slot[e] >> 31) e1++;
                const uint8_t *s = src + (uint64_t)e * w->n_out * rb;
                const uint64_t off = (uint64_t)(slot[e] & 0x7fffffffu) * w->stride, rows = (uint64_t)(e1 - e) * w->n_out;
                if (slot[e] >> 31) repack((uint8_t *)w->host.contents + off, &w->l, s, rb, rows, type);
                else upload((gx_ref){ w->r.buf, off }, &w->l, s, rb, rows, type);
                e = e1;
            }
        }
        M.host += L->host_bytes;
    }
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own != il) {
        const gx_layer *o = &M.L[M.L[il].own];
        M.L[il].up = o->up; M.L[il].down = o->down; M.L[il].gate = o->gate; M.L[il].host_bytes = o->host_bytes; M.L[il].n_ram = o->n_ram;
    }
    free(use); free(r); free(in); free(at_r);
}
static gx_ref vecf(const float *v, uint32_t n) {
    gx_ref r = place(((uint64_t)n * 4 + 15) & ~15ull);
    id<MTLBuffer> s = [G_dev newBufferWithBytes:v length:n * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:s sourceOffset:0 toBuffer:r.buf destinationOffset:r.off size:n * 4];
    [bl endEncoding]; [cb commit];   // FIFO on G_q: completes before any subsequent compute CB
    return r;
}
static bool vec(const char *name, gx_ref *r, bool must) {
    const sg_gguf_tensor_info *t = tensor(name, must);
    if (t == NULL) return false;
    const uint64_t n64 = sg_gguf_tensor_nelements(t);
    if (n64 == 0 || n64 > UINT32_MAX || n64 > SIZE_MAX / 4) die(name, "invalid vector length");
    const uint32_t n = (uint32_t)n64;
    float *f = malloc((size_t)n * 4);
    if (f == NULL) die(name, "out of memory");
    if (!sg_dequant_row(t->type, tensor_bytes(t, name, 0), f, n)) die(name, "unsupported vector type");
    *r = vecf(f, n);
    free(f);
    return true;
}

static gx_ref vecs(uint32_t k, const char (*name)[128]) {   // k tensors one after the other
    uint64_t n64 = 0;
    for (uint32_t i = 0; i < k; i++) {
        const uint64_t m = sg_gguf_tensor_nelements(tensor(name[i], true));
        if (m == 0 || m == UINT64_MAX || n64 > UINT32_MAX - m) die(name[i], "vector length overflow");
        n64 += m;
    }
    const uint32_t n = (uint32_t)n64;
    float *f = malloc((size_t)n * 4), *p = f;
    if (f == NULL) die(name[0], "out of memory");
    for (uint32_t i = 0; i < k; i++) {
        const sg_gguf_tensor_info *t = tensor(name[i], true);
        const uint32_t m = (uint32_t)sg_gguf_tensor_nelements(t);
        if (!sg_dequant_row(t->type, tensor_bytes(t, name[i], 0), p, m)) die(name[i], "unsupported vector type");
        p += m;
    }
    const gx_ref r = vecf(f, n);
    free(f);
    return r;
}

// ---- metadata -----------------------------------------------------------------
static const sg_gguf_value *kv(const char *key) {
    char k[160]; snprintf(k, sizeof(k), "%s.%s", M.arch, key);
    return sg_gguf_find(M.g, k);
}
static double num(const sg_gguf_value *v, double dflt) {
    if (v == NULL) return dflt;
    switch (v->type) {
    case SG_GGUF_TYPE_UINT8: return v->v.u8; case SG_GGUF_TYPE_INT8: return v->v.i8;
    case SG_GGUF_TYPE_UINT16: return v->v.u16; case SG_GGUF_TYPE_INT16: return v->v.i16;
    case SG_GGUF_TYPE_UINT32: return v->v.u32; case SG_GGUF_TYPE_INT32: return v->v.i32;
    case SG_GGUF_TYPE_UINT64: return (double)v->v.u64; case SG_GGUF_TYPE_INT64: return (double)v->v.i64;
    case SG_GGUF_TYPE_FLOAT32: return (double)v->v.f32; case SG_GGUF_TYPE_FLOAT64: return v->v.f64;
    case SG_GGUF_TYPE_BOOL: return v->v.b;
    default: return dflt;
    }
}
static double kvn(const char *key, double dflt) { return num(kv(key), dflt); }
static double kvi(const char *key, uint32_t i, double dflt) {   // scalar or per-layer array
    const sg_gguf_value *v = kv(key);
    if (v != NULL && v->type == SG_GGUF_TYPE_ARRAY) return i < v->v.arr.n ? num(&v->v.arr.items[i], dflt) : dflt;
    return num(v, dflt);
}
static bool kvs(const char *key, const char *want) {
    const sg_gguf_value *v = kv(key);
    return v != NULL && v->type == SG_GGUF_TYPE_STRING && v->v.str.len == strlen(want) && memcmp(v->v.str.data, want, strlen(want)) == 0;
}

// theta_i = pos * inv[i]; yarn blends the scaled and unscaled frequencies as
// ggml_rope does and scales the rotated vectors by mscale
static void inv_table(int slot, uint32_t hd, double base, const float *factors) {
    const NSUInteger len = hd > 0 ? (NSUInteger)hd * 2 : 16;
    G_inv[slot] = [G_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    float *t = G_inv[slot].contents;
    if (hd == 0) { memset(t, 0, len); return; }
    const bool yarn = kvs("rope.scaling.type", "yarn");
    const double fac = kvn("rope.scaling.factor", 1), fs = kvs("rope.scaling.type", "linear") || yarn ? 1.0 / fac : 1.0;
    const double orig = kvn("rope.scaling.original_context_length", kvn("context_length", 4096));
    double lo = 0, hi = 0;
    if (yarn) {
        lo = fmax(0, floor(hd * log(orig / (32.0 * 2 * M_PI)) / (2 * log(base))));
        hi = fmin(hd - 1, ceil(hd * log(orig / (1.0 * 2 * M_PI)) / (2 * log(base))));
        M.mscale = (float)(1.0 + 0.1 * log(fac));
    }
    for (uint32_t i = 0; i < hd / 2; i++) {
        double f = pow(base, -2.0 * i / hd);
        if (factors != NULL) f /= factors[i];
        if (yarn) {
            const double y = fmin(1, fmax(0, (i - lo) / fmax(0.001, hi - lo))), mix = 1 - y;
            f = f * fs * (1 - mix) + f * mix;
        } else f *= fs;
        t[i] = (float)f;
    }
}

// GX_KV=f16 or q8. Without it only the models checked with 8-bit rows use them, and only for a long
// context: they take 0.56 of the memory, but gx_one_*, the fast kernels for one token, read fp16.
static bool kv_q8(void) {
    const char *v = getenv("GX_KV");
    if (v == NULL) return M.n_ctx > 32768 && (!strcmp(M.arch, "nemotron_h_moe") || !strcmp(M.arch, "dory2"));
    if (!strcmp(v, "f16")) return false;
    if (strcmp(v, "q8") != 0) die("GX_KV", "use f16 or q8");
    return true;
}
// query heads per threadgroup of the pair kernels; whether they can run this layer
static uint32_t pair_heads(const gx_layer *L) {
    const uint32_t g = L->nh / L->nkv, most = L->hd >= 256 ? 8 : 16;
    return g < most ? g : most;
}
static bool pair_ok(const gx_layer *L) {
    static int pair = -1;
    if (pair < 0) pair = getenv("GX_PAIR") == NULL || atoi(getenv("GX_PAIR")) != 0;
    return pair && L->nh / L->nkv % pair_heads(L) == 0;
}
// ---- Dory 2: conditioning ------------------------------------------------------
// The conditioning of a loop depends on its number only, so every projection of
// it is computed here once.
static float *lin(const char *base, const float *x, uint32_t n_in, uint32_t n_out) {   // W x + b
    char nm[160];
    snprintf(nm, sizeof(nm), "%s.weight", base);
    const sg_gguf_tensor_info *t = tensor(nm, true);
    uint32_t bs, bb;
    if (t->dims[0] != n_in || t->dims[1] != n_out || !sg_ggml_type_traits(t->type, &bs, &bb) || n_in % bs != 0) die(nm, "unexpected shape");
    const uint8_t *src = tensor_bytes(t, nm, 0);
    float *row = malloc((size_t)n_in * 4), *y = malloc((size_t)n_out * 4), *b = malloc((size_t)n_out * 4);
    for (uint32_t i = 0; i < n_out; i++) {
        if (!sg_dequant_row(t->type, src + (size_t)i * (n_in / bs * bb), row, n_in)) die(nm, "unsupported type");
        y[i] = 0;
        for (uint32_t j = 0; j < n_in; j++) y[i] += row[j] * x[j];
    }
    snprintf(nm, sizeof(nm), "%s.bias", base);
    t = tensor(nm, true);
    if (sg_gguf_tensor_nelements(t) != n_out || !sg_dequant_row(t->type, tensor_bytes(t, nm, 0), b, n_out)) die(nm, "unexpected bias");
    for (uint32_t i = 0; i < n_out; i++) y[i] += b[i];
    free(row); free(b);
    return y;
}
static gx_ref lin_ref(const char *base, const float *c, uint32_t n_in, uint32_t n_out, float add) {
    float *y = lin(base, c, n_in, n_out);
    for (uint32_t i = 0; i < n_out; i++) y[i] += add;
    const gx_ref r = vecf(y, n_out);
    free(y);
    return r;
}
static gx_ref scaled_norm(const char *norm, const char *gamma, const float *c, uint32_t nc) {   // norm * (1 + gamma(c))
    const sg_gguf_tensor_info *t = tensor(norm, true);
    float *w = malloc((size_t)M.n_embd * 4), *g = lin(gamma, c, nc, M.n_embd);
    if (sg_gguf_tensor_nelements(t) != M.n_embd || !sg_dequant_row(t->type, tensor_bytes(t, norm, 0), w, M.n_embd)) die(norm, "unexpected norm");
    for (uint32_t i = 0; i < M.n_embd; i++) w[i] *= 1 + g[i];
    const gx_ref r = vecf(w, M.n_embd);
    free(w); free(g);
    return r;
}
static void dory_open(const char *path) {
    const uint32_t n = M.n_embd, n_phys = M.n_layer, nc = (uint32_t)kvn("loop_conditioning.hidden_size", 0), most = (uint32_t)kvn("loop_conditioning.max_loops", 0);
    const uint32_t rank = (uint32_t)kvn("loop_adapter_rank", 0), n_out = (uint32_t)kvn("output_layer_count", 0);
    const uint32_t nh = (uint32_t)kvn("attention.head_count", 0), nkv = (uint32_t)kvn("attention.head_count_kv", 0), hd = (uint32_t)kvn("attention.key_length", 0);
    M.n_in = (uint32_t)kvn("input_layer_count", 0); M.n_rec = (uint32_t)kvn("recurrent_layer_count", 0);
    if (M.loops == 0) M.loops = (uint32_t)kvn("num_loops", 0);
    M.s_nv = (uint32_t)kvn("ssm.time_step_rank", 0); M.s_nk = (uint32_t)kvn("ssm.group_count", 0); M.house = (uint32_t)kvn("ssm.householder_count", 0);
    char key[96];
    snprintf(key, sizeof(key), "%s.layer_pattern", M.arch);
    const sg_gguf_value *pat = sg_gguf_find(M.g, key), *mixing = kv("loop_input_mixing");
    if (pat == NULL || pat->type != SG_GGUF_TYPE_STRING || pat->v.str.len != n_phys || !M.n_in || !M.n_rec || !n_out || M.n_in + M.n_rec + n_out != n_phys) die(path, "bad layer pattern");
    if (M.loops < 1 || M.loops > most || most > 16 || M.n_in + M.n_rec * M.loops + n_out > GX_MAXL) die("--loops", "outside what the model was trained for");
    if (nc < 2 || nc % 2 || nc > 1024 || !rank || rank % 4 || !M.s_nk || M.s_nv % M.s_nk || !M.house || kvn("ssm.state_size", 0) != 64 || kvn("ssm.inner_size", 0) != M.s_nv * 32.0 ||
        kvn("ssm.conv_kernel", 0) != 4 || hd != 128 || !nkv || nh % nkv) die(path, "Dory 2 shape not supported");
    M.gdp_v = 32; M.gdp_k = 64;
    const uint32_t vd = M.s_nv * 32, kd = M.s_nk * 64;
    float *c[16];
    for (uint32_t k = 0; k < M.loops; k++) {
        float e[2048];
        const float in[2] = { (float)(k + 1) / (float)M.loops, (float)M.loops / (float)most };
        for (uint32_t j = 0; j < 2; j++) for (uint32_t i = 0; i < nc / 2; i++) {
            const float a = 100.0f * in[j] * expf(-logf(100.0f) / (float)(nc / 2) * (float)i);
            e[j * nc + i] = cosf(a); e[j * nc + nc / 2 + i] = sinf(a);
        }
        float *u = lin("loop_cond_up", e, 2 * nc, nc);
        for (uint32_t i = 0; i < nc; i++) u[i] /= 1 + expf(-u[i]);
        c[k] = lin("loop_cond_down", u, nc, nc);
        free(u);
        if (k > 0) {
            M.loop[k].w = scaled_norm("loop_entry_norm.weight", "loop_entry_gamma", c[k], nc);
            M.loop[k].b = lin_ref("loop_entry_beta", c[k], nc, n, 0);
            float *z = calloc(n, 4);
            M.loop[k].mix = mixing != NULL && num(mixing, 0) != 0 ? lin_ref("loop_input_mix", c[k], nc, n, 0) : vecf(z, n);
            free(z);
        }
        float al[8192], *x = lin("loop_exit_gate", c[k], nc, n);
        const sg_gguf_tensor_info *t = tensor("state_alpha.weight", true);
        if (n > 8192 || sg_gguf_tensor_nelements(t) != n || !sg_dequant_row(t->type, tensor_bytes(t, "state_alpha.weight", 0), al, n)) die(path, "bad state_alpha");
        for (uint32_t i = 0; i < n; i++) x[i] = (x[i] + (k == 0 ? 1 : 0)) * (al[i] > 20 ? al[i] : log1pf(expf(al[i])));
        M.loop[k].exit = vecf(x, n);
        free(x);
    }
    M.st_up = matrix("state_update.weight", true);
    vec("state_update.bias", &M.st_bias, true);
    static gx_layer ph[GX_MAXL];   // weights, shared by the loops
    char nm[128], nb[128];
#define N(suffix) (snprintf(nm, sizeof(nm), "blk.%u." suffix, p), nm)
    for (uint32_t p = 0; p < n_phys; p++) {
        gx_layer *L = &ph[p];
        const char kind = pat->v.str.data[p];
        L->mix = kind == 'M' ? MIX_GDP : kind == '*' ? MIX_ATTN : MIX_NONE;
        L->out_scale = 1; L->nh = nh; L->nkv = nkv; L->hd = hd; L->rows = M.n_ctx;
        if (kind == '*') {
            L->q = matrix(N("attn_q.weight"), true); L->k = matrix(N("attn_k.weight"), true);
            L->v = matrix(N("attn_v.weight"), true); L->o = matrix(N("attn_output.weight"), true);
            if (L->q.n_out != nh * hd || L->k.n_out != nkv * hd || L->v.n_out != nkv * hd || L->o.n_in != nh * hd) die(nm, "unexpected attention size");
            L->q8 = kv_q8() && pair_ok(L);
        } else if (kind == 'M') {
            L->v = matrix(N("attn_v.weight"), true); L->k = matrix(N("attn_k.weight"), true); L->q = matrix(N("attn_q.weight"), true);   // in the order of S.a: see joins()
            L->z = matrix(N("attn_gate.weight"), true); L->alpha = matrix(N("ssm_alpha.weight"), true); L->beta = matrix(N("ssm_beta.weight"), true);
            L->o = matrix(N("ssm_out.weight"), true);
            if (L->q.n_out != kd || L->k.n_out != M.house * kd || L->v.n_out != M.house * vd || L->z.n_out != vd || L->o.n_in != vd ||
                L->alpha.n_out != M.s_nv || L->beta.n_out != M.house * M.s_nv) die(nm, "unexpected delta product size");
            vec(N("ssm_conv1d.weight"), &L->conv_w, true); vec(N("ssm_dt.bias"), &L->dt, true);
            vec(N("ssm_a"), &L->a, true); vec(N("ssm_norm.weight"), &L->ssm_norm, true);
        } else if (kind == '-') { L->up = matrix(N("ffn_up.weight"), true); L->down = matrix(N("ffn_down.weight"), true); }
        else die(path, "bad layer pattern");
        if (p < M.n_in) { vec(N("attn_norm.weight"), &L->attn_norm, true); continue; }
        L->cond = true;
        L->ad_down = matrix(N("loop_adapter_down.weight"), true); L->ad_up = matrix(N("loop_adapter_up.weight"), true);
        if (L->ad_down.n_out != rank || L->ad_up.n_in != rank) die(nm, "unexpected adapter size");
    }
    M.n_layer = M.n_in + M.n_rec * M.loops + n_out;
    for (uint32_t il = 0; il < M.n_layer; il++) {   // a layer per loop: own state and conditioning
        const uint32_t past = M.n_in + M.n_rec * M.loops, k = il < M.n_in ? 0 : il < past ? (il - M.n_in) / M.n_rec : M.loops - 1;
        const uint32_t p = il < M.n_in ? il : il < past ? M.n_in + (il - M.n_in) % M.n_rec : il - past + M.n_in + M.n_rec;
        gx_layer *L = &M.L[il];
        *L = ph[p];
        if (L->mix == MIX_ATTN) {
        } else if (L->mix == MIX_GDP) {
            L->conv_state.buf = zeroed((NSUInteger)(M.house * vd + (M.house + 1) * kd) * 3 * 4);
            L->ssm_state.buf = zeroed((NSUInteger)vd * 64 * 4);
        }
        if (!L->cond) continue;
        snprintf(nb, sizeof(nb), "blk.%u.loop_gamma", p);
        L->attn_norm = scaled_norm(N("attn_norm.weight"), nb, c[k], nc);
        L->norm_b = lin_ref(N("loop_beta"), c[k], nc, n, 0);
        L->res_gate = lin_ref(N("loop_gate"), c[k], nc, n, 1);
        L->ad_gate = lin_ref(N("loop_adapter_gate"), c[k], nc, rank, 0);
    }
#undef N
    for (uint32_t k = 0; k < M.loops; k++) free(c[k]);
}
// ---- Mistral 5 (nemochonk) --------------------------------------------------------
static void few_floats(const char *name, float *y, uint32_t n) {
    const sg_gguf_tensor_info *t = tensor(name, true);
    if (sg_gguf_tensor_nelements(t) != n || !sg_dequant_row(t->type, tensor_bytes(t, name, 0), y, n)) die(name, "unexpected shape");
}
static void nemo5_open(const char *path) {
    const uint32_t nh = (uint32_t)kvi("attention.head_count", 0, 0), hd = (uint32_t)kvn("attention.key_length", 0);
    M.s_nv = M.s_nk = (uint32_t)kvn("ssm.group_count", 0); M.house = (uint32_t)kvn("ssm.householder_count", 3);
    M.gdp_k = (uint32_t)kvn("ssm.state_size", 0); M.gdp_v = M.s_nv ? (uint32_t)kvn("ssm.inner_size", 0) / M.s_nv : 0;
    // Less VRAM for this one: with 7.4 GiB the server had 20 MiB left, and in a prompt of 5,000 tokens the
    // card stood still for 15 seconds until macOS reset it, probably while the driver moved buffers out.
    if (getenv("GX_VRAM_GIB") == NULL) M.vram_limit -= 256ull << 20;
    M.lat = (uint32_t)kvn("moe_latent_size", 0); M.ix_top = (uint32_t)kvn("attention.indexer.top_k", 0);
    const uint32_t top_file = M.ix_top;
    if (getenv("GX_TOPK")) M.ix_top = (uint32_t)atoi(getenv("GX_TOPK")) & ~63u;   // for tests
    if (kvn("hyper_connection.count", 0) != 3 || M.gdp_k != 128 || M.gdp_v != 64 || M.house < 1 || M.house > 4 || !M.s_nv || kvn("ssm.time_step_rank", 0) != M.s_nv || kvn("ssm.conv_kernel", 0) != 4 ||
        kvn("ssm.decay_min", 0) != 0 || hd != 256 || kvn("attention.value_length", hd) != hd || nh != 16 || kvn("attention.indexer.head_count", 0) != 4 || kvn("attention.indexer.key_length", 0) != GX_IXK ||
        top_file != 2048 || M.ix_top < 64 || !M.lat || M.lat % 128 || !M.n_exp || M.n_embd % 128) die(path, "Mistral 5 shape not supported");
    const sg_gguf_value *space = kv("router_bias_space");
    if (space == NULL || space->type != SG_GGUF_TYPE_STRING || space->v.str.len != 5 || memcmp(space->v.str.data, "score", 5) != 0) die(path, "router bias not supported");
    M.act = EW_RELU2_16; M.softmax_norm_w = kvn("expert_weights_norm", 0) != 0;
    few_floats("hc_head_read.weight", M.hc_out, 3);
    const uint32_t vd = M.s_nv * M.gdp_v, kd = M.s_nk * M.gdp_k, m = M.house, cd = m * vd + (m + 1) * kd;
    char nm[128], n2[2][128];
#define N(suffix) (snprintf(nm, sizeof(nm), "blk.%u." suffix, il), nm)
#define N2(a, b) (snprintf(n2[0], 128, "blk.%u." a, il), snprintf(n2[1], 128, "blk.%u." b, il), (const char (*)[128])n2)
    for (uint32_t il = 0; il < M.n_layer; il++) {
        gx_layer *L = &M.L[il];
        L->out_scale = 1; L->nh = nh; L->hd = hd; L->rows = M.n_ctx; L->rot = 0;
        L->nkv = (uint32_t)kvi("attention.head_count_kv", il, 0);
        L->mix = L->nkv ? MIX_ATTN : MIX_GDP;
        vec(N("attn_norm.weight"), &L->attn_norm, true);
        few_floats(N("hc_attn_read.weight"), L->hc_mix.read, 3); few_floats(N("hc_attn_write.weight"), L->hc_mix.write, 3); few_floats(N("hc_attn_mix.weight"), L->hc_mix.mix, 9);
        if (L->mix == MIX_ATTN) {
            if (L->nkv != 1 || !pair_ok(L)) die(path, "head grouping not supported");
            L->q = matrix(N("attn_q.weight"), true); L->k = matrix(N("attn_k.weight"), true);
            L->v = matrix(N("attn_v.weight"), true); L->o = matrix(N("attn_output.weight"), true);
            L->ixk = matrix(N("indexer.attn_k.weight"), true); L->ixq = matrix(N("indexer.attn_q_b.weight"), true); L->ixp = matrix(N("indexer.proj.weight"), true);
            if (L->q.n_out != nh * hd || L->k.n_out != hd || L->v.n_out != hd || L->o.n_in != nh * hd || L->ixk.n_out != GX_IXK || L->ixq.n_out != 4 * GX_IXK || L->ixp.n_out != 4) die(nm, "unexpected attention size");
            L->ixkn = vecs(2, N2("indexer.k_norm.weight", "indexer.k_norm.bias")); L->ixqn = vecs(2, N2("indexer.q_norm.weight", "indexer.q_norm.bias"));
            L->q8 = kv_q8();
        } else {
            L->v = matrix(N("attn_v.weight"), true); L->k = matrix(N("attn_k.weight"), true); L->q = matrix(N("attn_q.weight"), true);   // in the order of S.a: see joins()
            L->z = matrix(N("attn_gate.weight"), true); L->alpha = matrix(N("ssm_alpha.weight"), true); L->beta = matrix(N("ssm_beta.weight"), true);
            L->o = matrix(N("attn_output.weight"), true);
            if (L->q.n_out != kd || L->k.n_out != m * kd || L->v.n_out != m * vd || L->z.n_out != vd || L->o.n_in != vd || L->alpha.n_out != M.s_nv || L->beta.n_out != m * M.s_nv) die(nm, "unexpected delta product size");
            float *c = malloc((size_t)cd * 16), *y = malloc((size_t)cd * 16);   // the file has query, keys, values
            few_floats(N("ssm_conv1d.weight"), c, cd * 4);
            memcpy(y, c + (size_t)(m + 1) * kd * 4, (size_t)m * vd * 16);
            memcpy(y + (size_t)m * vd * 4, c + (size_t)kd * 4, (size_t)m * kd * 16);
            memcpy(y + (size_t)m * (vd + kd) * 4, c, (size_t)kd * 16);
            L->conv_w = vecf(y, cd * 4);
            free(c); free(y);
            vec(N("ssm_dt.bias"), &L->dt, true); vec(N("ssm_a.weight"), &L->a, true); vec(N("ssm_norm.weight"), &L->ssm_norm, true);
            L->conv_state.buf = zeroed((NSUInteger)cd * 3 * 4); L->ssm_state.buf = zeroed((NSUInteger)vd * M.gdp_k * 4);
        }
        L->has_ffn = vec(N("ffn_norm.weight"), &L->ffn_norm, false);
        if (!L->has_ffn) continue;
        few_floats(N("hc_ffn_read.weight"), L->hc_ffn.read, 3); few_floats(N("hc_ffn_write.weight"), L->hc_ffn.write, 3); few_floats(N("hc_ffn_mix.weight"), L->hc_ffn.mix, 9);
        L->route = matrix(N("ffn_gate_inp.weight"), false);
        L->moe = L->route.on;
        if (!L->moe) { L->up = matrix(N("ffn_up.weight"), true); L->down = matrix(N("ffn_down.weight"), true); continue; }
        few_floats(N("hc_moe_read.weight"), L->hc_moe, 3);
        vec(N("ffn_pre_exp_norm.weight"), &L->exp_norm, true); vec(N("ffn_routed_norm.weight"), &L->lat_norm, true);
        L->has_ebias = vec(N("exp_probs_b.bias"), &L->ebias, false);
        L->lat_down = matrix(N("ffn_latent_down.weight"), true); L->lat_up = matrix(N("ffn_latent_up.weight"), true);
        L->up = shape(N("ffn_up_exps.weight"), true); L->down = shape(N("ffn_down_exps.weight"), true);
        L->sh_up = matrix(N("ffn_up_shexp.weight"), true); L->sh_down = matrix(N("ffn_down_shexp.weight"), true);
        if (L->lat_down.n_out != M.lat || L->lat_up.n_in != M.lat || L->up.n_in != M.lat || L->down.n_out != M.lat || L->up.n_out != L->down.n_in || L->up.n_exp != M.n_exp || L->route.n_out != M.n_exp) die(nm, "unexpected expert size");
    }
#undef N
#undef N2
}
static bool kvb(const char *full) { const sg_gguf_value *v = sg_gguf_find(M.g, full); return v != NULL && v->type == SG_GGUF_TYPE_BOOL && v->v.b; }
// ---- Inkling 2 -----------------------------------------------------------------
// The blocks [core0, core1) run `passes` times, each time from the output of the
// blocks before them; later passes also read what the last one left (gx_mix). A
// run of a block is a layer here, with its own K/V rows and convolution history.
static void ink_open(const char *path) {
    const uint32_t n = M.n_embd, n_phys = M.n_layer, nh = (uint32_t)kvi("attention.head_count", 0, 0), nkv = (uint32_t)kvi("attention.head_count_kv", 0, 0), hd = (uint32_t)kvn("attention.key_length", 0);
    const uint32_t win = (uint32_t)kvn("attention.sliding_window", 0), rank = (uint32_t)kvn("loop.gate_rank", 0);
    M.ink = true;
    const bool looped = !strcmp(M.arch, "inkling2_loop");
    M.core0 = looped ? (uint32_t)kvn("loop.start", 0) : 0; M.core1 = looped ? (uint32_t)kvn("loop.end", 0) : 0; M.passes = looped ? (uint32_t)kvn("loop.count", 1) : 1;
    M.act = XA_SITU; M.moe_sigmoid = true; M.softmax_norm_w = true;
    M.softcap = (float)kvn("final_logit_softcapping", 0);
    M.qk_clip = (float)kvn("attention.qk_clip", 0); M.rel_clip = (float)kvn("attention.relative_clip", 0);
    M.log_a = (float)kvn("attention.log_scale_alpha", 0); M.log_f = (float)kvn("attention.log_scale_floor", 1);
    if (hd != 128 || nh != 24 || nkv != 8 || n % 4 || kvn("attention.relative_length", 0) != 16 || kvn("attention.relative_extent", 0) != 1024 || kvn("shortconv.l_cache", 0) != 4 ||
        kvn("attn_res.block_size", 0) != 6 || kvn("activation.situ_beta", 0) != 4 || kvn("activation.situ_linear_beta", 0) != 25 || kvn("loop.varying", 0) != 0 ||
        M.core0 % 6 || (M.core1 - M.core0) % 6 || M.core1 > n_phys || (looped && M.core1 - M.core0 != 12) || M.passes < 1 || n_phys > 24 || fabsf(M.eps - 1e-6f) > 1e-9f ||
        n_phys + (M.passes - 1) * (M.core1 - M.core0) > GX_MAXL) die(path, "Inkling 2 shape not supported");
    vec("token_embd_norm.weight", &M.tok_norm, true); vec("output_res_query.weight", &M.out_q, true);
    const uint32_t real = (uint32_t)kvn("vocab_size_unpadded", M.n_vocab);
    if (real <= M.n_vocab) { M.n_vocab = real; M.head.n_out = real; }   // the last rows are padding
    static gx_layer ph[GX_MAXL];
    char nm[128], two[3][128];
#define N(suffix) (snprintf(nm, sizeof(nm), "blk.%u." suffix, p), nm)
#define NN(i, suffix) snprintf(two[i], sizeof(two[i]), "blk.%u." suffix, p)
    for (uint32_t p = 0; p < n_phys; p++) {
        gx_layer *L = &ph[p];
        L->mix = MIX_ATTN; L->moe = true; L->joined = true; L->out_scale = 1; L->nh = nh; L->nkv = nkv; L->hd = hd; L->phys = p; L->has_sink = true;
        L->full = kvi("attention.sliding_window_pattern", p, 0) == 0; L->win = L->full ? 0 : win;
        L->q = matrix(N("attn_q.weight"), true); L->z = matrix(N("attn_gate.weight"), true);   // neighbours in memory: see joins()
        L->k = matrix(N("attn_k.weight"), true); L->v = matrix(N("attn_v.weight"), true);
        L->o = matrix(N("attn_output.weight"), true);
        L->alpha = matrix(N("attn_rel.weight"), true); L->beta = matrix(N("attn_sink_proj.weight"), true);
        if (L->q.n_out != nh * hd || L->k.n_out != nkv * hd || L->v.n_out != nkv * hd || L->z.n_out != nh * hd || L->o.n_in != nh * hd || L->alpha.n_out != nh * 16 || L->beta.n_out != nh) die(nm, "unexpected attention size");
        vec(N("attn_rel_bias.weight"), &L->rel_tab, true); vec(N("attn_rel_clip.weight"), &L->rel_clip, true); vec(N("attn_q_clip.weight"), &L->qn, true);
        NN(0, "attn_k_conv.weight"); NN(1, "attn_v_conv.weight");
        L->conv_w = vecs(2, two);
        vec(N("attn_post_conv.weight"), &L->post_w, true); vec(N("ffn_post_conv.weight"), &L->ffn_w, true);
        if (L->full) {
            L->kdyn = matrix(N("attn_k_conv_proj.weight"), true); L->vdyn = matrix(N("attn_v_conv_proj.weight"), true);
            if (L->kdyn.n_out != 4 * nkv || L->vdyn.n_out != 4 * nkv) die(nm, "unexpected convolution size");
            NN(0, "attn_q_inp_norm.weight"); NN(1, "attn_k_inp_norm.weight"); NN(2, "attn_v_inp_norm.weight");
            L->in_norm[0] = vecs(3, two);
            for (uint32_t i = 1; i < 3; i++) L->in_norm[i] = (gx_ref){ L->in_norm[0].buf, L->in_norm[0].off + (NSUInteger)i * n * 4 };
        } else { vec(N("attn_norm.weight"), &L->in_norm[0], true); L->in_norm[1] = L->in_norm[2] = L->in_norm[0]; }
        L->mixed = vec(N("attn_res_query.weight"), &L->res_q, p > 0);
        vec(N("ffn_res_query.weight"), &L->ffn_q, true); vec(N("ffn_norm.weight"), &L->ffn_norm, true);
        L->route = matrix(N("ffn_gate_inp.weight"), true); L->has_ebias = vec(N("exp_probs_b.bias"), &L->ebias, false);
        L->up = shape(N("ffn_gate_up_exps.weight"), true); L->down = shape(N("ffn_down_exps.weight"), true);
        vec(N("ffn_gate_up_exps.scale"), &L->up_sc, false); vec(N("ffn_down_exps.scale"), &L->down_sc, false);
        if (p >= M.core0 && p < M.core1 && M.passes > 1) {
            static const char *const c[4] = { "q", "k", "v", "ffn" };
            for (uint32_t i = 0; i < 4; i++) {
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_ctrl_down.weight", p, c[i]); L->c_down[i] = matrix(nm, true);
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_ctrl_gain.weight", p, c[i]); L->c_gain[i] = matrix(nm, true);
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_ctrl_forget.weight", p, c[i]); L->c_forget[i] = matrix(nm, true);
                if (L->c_down[i].n_in != 2 * n || L->c_down[i].n_out != rank || L->c_gain[i].n_in != rank || L->c_forget[i].n_in != rank) die(nm, "unexpected controller size");
            }
            vec(N("loop_msg_query.weight"), &L->msg_q, true);
        }
        L->rows = L->win && (L->win + M.slice + 31) / 32 * 32 < M.n_ctx ? (L->win + M.slice + 31) / 32 * 32 : M.n_ctx;
        L->q8 = kv_q8();
        if (!pair_ok(L)) die(path, "GX_PAIR=0 does not work with this model");
    }
#undef N
#undef NN
    const uint32_t core = M.core1 - M.core0, past = M.core0 + core * M.passes;
    M.n_layer = n_phys + (M.passes - 1) * core;
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const uint32_t p = il < M.core0 ? il : il < past ? M.core0 + (il - M.core0) % core : il - past + M.core1;
        gx_layer *L = &M.L[il];
        *L = ph[p];
        L->own = il < past && il >= M.core0 ? p : il;
        L->conv_state.buf = zeroed((NSUInteger)(2 * nkv * hd + 2 * n) * 3 * 4);
    }
}
// Weights stored as W D H (signs D, normalized blockwise Hadamard H): the
// activations go through D, then H, before the product.
static void had_open(const char *path, bool known) {
    const sg_gguf_value *b = sg_gguf_find(M.g, "prism.hadamard.block_size"), *w = sg_gguf_find(M.g, "prism.hadamard.sign_widths"),
                        *d = sg_gguf_find(M.g, "prism.hadamard.sign_values");
    if (sg_gguf_find(M.g, "prism.hadamard.version") == NULL) return;
    if (!known) die(path, "rotated weights are not supported for this architecture");
    if (num(sg_gguf_find(M.g, "prism.hadamard.version"), 0) != 1) die(path, "prism.hadamard version not supported");
    M.had_block = (uint32_t)num(b, 0);
    if (M.had_block < 128 || M.had_block > 4096 || (M.had_block & (M.had_block - 1))) die(path, "Hadamard block size not supported");
    if (w == NULL || d == NULL || w->type != SG_GGUF_TYPE_ARRAY || d->type != SG_GGUF_TYPE_ARRAY || w->v.arr.n > 4) die(path, "Hadamard signs missing");
    uint64_t at = 0;
    for (uint64_t i = 0; i < w->v.arr.n; i++) {
        const uint32_t n = (uint32_t)num(&w->v.arr.items[i], 0);
        if (n == 0 || n % M.had_block || at + n > d->v.arr.n) die(path, "bad Hadamard sign widths");
        float *f = malloc(n * 4ul);
        for (uint32_t j = 0; j < n; j++) f[j] = (float)num(&d->v.arr.items[at + j], 0);
        at += n;
        M.sign[i].n = n; M.sign[i].r = vecf(f, n);
        free(f);
    }
    M.had_embd = had_listed("prism.hadamard.inverse_weight_names", "token_embd.weight");
}
// tile: tokens a block, 0 = what suits the model; no block is longer than the most tokens there will be
static uint32_t G_big;   // tokens of the largest picture of the prompt: Gemma reads one in a single tile
static void gx_open(const char *path, uint32_t ctx, uint32_t tile, uint32_t longest) {
    char err[256];
    M.g = sg_gguf_open(path, err, sizeof(err));
    if (M.g == NULL) die(path, err);
    const sg_gguf_value *a = sg_gguf_find(M.g, "general.architecture");
    if (a == NULL || a->type != SG_GGUF_TYPE_STRING || a->v.str.len >= sizeof(M.arch)) die(path, "no architecture");
    memcpy(M.arch, a->v.str.data, a->v.str.len);
    const bool qwen3 = !strcmp(M.arch, "qwen3"), q35moe = !strcmp(M.arch, "qwen35moe"), qwen35 = q35moe || !strcmp(M.arch, "qwen35"), gemma = !strcmp(M.arch, "gemma4"),
               olmoe = !strcmp(M.arch, "olmoe"), nemo = !strcmp(M.arch, "nemotron_h_moe") || !strcmp(M.arch, "nemotron_h"), lfm = !strcmp(M.arch, "lfm2moe") || !strcmp(M.arch, "lfm2"),
               dory = !strcmp(M.arch, "dory2"), ink = !strcmp(M.arch, "inkling2") || !strcmp(M.arch, "inkling2_loop"), oss = !strcmp(M.arch, "gpt-oss"), nemo5 = !strcmp(M.arch, "nemochonk");
    if (!(nemo5 || ink || oss || dory || qwen3 || qwen35 || gemma || olmoe || lfm || nemo)) die(M.arch, "architecture not supported by this backend");

    for (id<MTLDevice> d in MTLCopyAllDevices()) if (!d.isLowPower) G_dev = d;
    if (G_dev == nil) die("GPU", "no discrete AMD GPU found, MetalAXC cannot run on this Mac");
    if ([G_dev.name rangeOfString:@"5600M"].location == NSNotFound)
        fprintf(stderr, "metalaxc: %s is not tested, only the Radeon Pro 5600M is. Check the answers.\n", G_dev.name.UTF8String);
    G_q = [G_dev newCommandQueue]; G_hold = [NSMutableArray new]; G_ps = [NSMutableDictionary new];
    G_lib = compile(GX_MSL_SOURCE);
    for (int i = 0; i < 2; i++) U.st[i] = [G_dev newBufferWithLength:GX_STAGE options:MTLResourceStorageModeShared];
    M.legacy_q2 = legacy_q2();
    for (uint64_t i = 0; i < sg_gguf_n_tensors(M.g); i++) {   // an upper bound of what place() will hand out
        const sg_gguf_tensor_info *t = sg_gguf_tensor_at(M.g, i);
        if (t->n_dims > 2 && t->dims[2] > 1) continue;   // experts get their own buffers
        U.left += vram_bytes(t);
    }

    M.n_layer = (uint32_t)(kvn("block_count", 0) - kvn("nextn_predict_layers", 0));   // draft (MTP) blocks come last and are not run
    M.n_embd = (uint32_t)kvn("embedding_length", 0);
    M.eps = (float)kvn("attention.layer_norm_rms_epsilon", 1e-5);
    if (tile == 0 && (dory || kvn("expert_count", 0)) && !ink) tile = 2048;   // experts cross PCIe once a block, and Dory 2 unpacks its looped weights once a loop and block
    // 1,024 tokens are 4 to 8 % faster than 512, but take 0.1 to 0.3 GiB more: not beside weights that leave little VRAM, for writing would pay for it
    if (tile == 0) tile = ink || U.left < 6ull << 30 ? 1024 : 512;
    if (tile < G_big) tile = G_big < 2048 ? (G_big + 31) / 32 * 32 : 2048;
    if (tile > longest) tile = longest;
    M.n_ctx = ctx; M.tile = M.slice = tile; M.mscale = 1; M.embd_scale = 1; M.act = EW_SILU_MUL;
    M.n_exp = (uint32_t)kvn("expert_count", 0); M.n_used = (uint32_t)kvn("expert_used_count", 0);
    M.exp_scale = (float)kvn("expert_weights_scale", 1); if (M.exp_scale == 0) M.exp_scale = 1;
    M.moe_sigmoid = kvn("expert_gating_func", 1) == 2;
    if (M.n_layer == 0 || M.n_layer > GX_MAXL || M.n_embd == 0) die(path, "bad layer count or width");
    if (M.n_used > 16 || M.n_exp > GX_MAXE || M.n_exp % 32 != 0) die(path, "expert counts out of range");
    if (gemma && (kvn("embedding_length_per_layer_input", 0) || kvn("attention.shared_kv_layers", 0)))
        die(path, "gemma4 with per-layer embeddings or shared KV is not supported");
    const uint32_t nh = (uint32_t)kvi("attention.head_count", 0, 0);
    const uint32_t hd = (uint32_t)kvn("attention.key_length", nh ? M.n_embd / nh : 0);
    const double base = kvn("rope.freq_base", 10000);
    const uint32_t rot = (uint32_t)kvn("rope.dimension_count", hd);
    if (nemo) {
        M.single = true; M.act = EW_RELU2; M.moe_sigmoid = true; M.softmax_norm_w = kvn("expert_weights_norm", 0) != 0;
        M.m_inner = (uint32_t)kvn("ssm.inner_size", 0); M.m_heads = (uint32_t)kvn("ssm.time_step_rank", 0); M.m_groups = (uint32_t)kvn("ssm.group_count", 0);
        if (kvn("ssm.state_size", 0) != 128 || kvn("ssm.conv_kernel", 0) != 4 || !M.m_heads || !M.m_groups || M.m_inner % M.m_heads || M.m_heads % M.m_groups ||
            M.m_inner / M.m_heads % 8 || kvn("moe_latent_size", 0) != 0) die(path, "Mamba-2 shape not supported");
    }
    if (M.n_exp && !ink && !dory) {
        const uint32_t most = getenv("GX_SLICE") ? (uint32_t)atoi(getenv("GX_SLICE")) : 512;
        if (most >= 32 && most < tile) M.slice = most;
        if (M.slice < G_big) M.slice = tile;   // all of a picture's keys are there before its tokens look at them
    }
    M.qk_full = olmoe; M.softmax_norm_w |= lfm || q35moe || oss || gemma;   // gpt-oss: a softmax over the chosen experts only, which is the same
    if (oss) M.act = XA_OSS; M.q_gate = qwen35;
    if (gemma) {
        M.embd_scale = sqrtf((float)M.n_embd); M.softcap = (float)kvn("final_logit_softcapping", 0);
        M.attn_scale = 1; M.v_norm = true; M.act = EW_GELU_MUL;
        const sg_gguf_tensor_info *rf = tensor("rope_freqs.weight", false);
        float *rf_f = NULL;
        if (rf != NULL && rot / 2 > 0) {
            if (rf->dims[0] < rot / 2) die("rope_freqs.weight", "fewer factors than rotary frequencies");
            rf_f = malloc((size_t)(rot / 2) * sizeof(float));
            const uint8_t *rb = tensor_bytes(rf, "rope_freqs.weight", sg_gguf_tensor_nbytes(rf));
            if (rf_f == NULL || !sg_dequant_row(rf->type, rb, rf_f, rot / 2)) die("rope_freqs.weight", "cannot decode");
        }
        inv_table(0, rot, base, rf_f);
        free(rf_f);
        inv_table(1, (uint32_t)kvn("rope.dimension_count_swa", kvn("attention.key_length_swa", hd)), kvn("rope.freq_base_swa", base), NULL);
    } else inv_table(0, rot, base, NULL);
    if (qwen35) {
        M.s_head = (uint32_t)kvn("ssm.state_size", 0); M.s_nv = (uint32_t)kvn("ssm.time_step_rank", 0); M.s_nk = (uint32_t)kvn("ssm.group_count", 0);
        if (M.s_nv > 512) die("ssm.time_step_rank", "exceeds scratch buffer capacity (512)");
    }

    had_open(path, qwen35);
    M.embd = table("token_embd.weight");
    M.n_vocab = M.embd.n_out;
    M.head = matrix("output.weight", false);
    if (!M.head.on) M.head = M.embd;
    if (!vec("output_norm.weight", &M.out_norm, false)) vec("token_embd_norm.weight", &M.out_norm, true);

    if (M.loops && !dory) die("--loops", "only Dory 2 has loops");
    for (uint32_t il = 0; il < GX_MAXL; il++) M.L[il].phys = M.L[il].own = il;
    if (ink) { ink_open(path); return; }
    if (nemo5) { M.nemo5 = true; nemo5_open(path); return; }
    if (dory) { M.single = true; M.act = EW_RELU2; dory_open(path); return; }
    char nm[128];
#define N(suffix) (snprintf(nm, sizeof(nm), "blk.%u." suffix, il), nm)
    for (uint32_t il = 0; il < M.n_layer; il++) {
        gx_layer *L = &M.L[il];
        L->out_scale = 1;
        vec(N("attn_norm.weight"), &L->attn_norm, true);
        L->nh = nh; L->nkv = (uint32_t)kvi("attention.head_count_kv", il, nh); L->hd = hd; L->rot = nemo ? 0 : rot;
        L->mix = MIX_ATTN;
        if (lfm && L->nkv == 0) L->mix = MIX_CONV;
        if (nemo && L->nkv == 0) L->mix = tensor(N("ssm_a"), false) != NULL ? MIX_MAMBA2 : MIX_NONE;
        if (qwen35 && tensor(N("ssm_a"), false) != NULL) L->mix = MIX_GDN;
        if (gemma && kvi("attention.sliding_window_pattern", il, 0) != 0) {
            L->win = (uint32_t)kvn("attention.sliding_window", 0); L->freq = 1;
            L->hd = (uint32_t)kvn("attention.key_length_swa", hd);
            L->rot = (uint32_t)kvn("rope.dimension_count_swa", L->hd);
        }
        if (oss && il % 2 == 0) L->win = (uint32_t)kvn("attention.sliding_window", 0);
        if (L->mix == MIX_ATTN) {
            if (L->hd != 64 && L->hd != 128 && L->hd != 256 && L->hd != 512) die(path, "head size not supported");
            if (L->rot > L->hd || L->rot % 2 != 0) die(path, "rotary width not supported");
            if (L->nkv == 0 || L->nh % L->nkv != 0 || L->nh / L->nkv > 16) die(path, "head grouping not supported");
            L->q = matrix(N("attn_q.weight"), true); L->k = matrix(N("attn_k.weight"), true);
            L->v = matrix(N("attn_v.weight"), !gemma); L->o = matrix(N("attn_output.weight"), true);
            L->has_qkn = vec(N("attn_q_norm.weight"), &L->qn, false) && vec(N("attn_k_norm.weight"), &L->kn, true);
            if (oss) {
                L->qkv_bias = L->has_sink = true;
                vec(N("attn_q.bias"), &L->qb, true); vec(N("attn_k.bias"), &L->kb, true); vec(N("attn_v.bias"), &L->vb, true); vec(N("attn_output.bias"), &L->ob, true);
                vec(N("attn_sinks.weight"), &L->sink, true);
                if (!pair_ok(L)) die(path, "GX_PAIR=0 does not work with this model");
            }
            // a windowed layer keeps its window and the tile being written
            L->rows = L->win && (L->win + M.slice + 31) / 32 * 32 < ctx ? (L->win + M.slice + 31) / 32 * 32 : ctx;
            // 8-bit rows need whole blocks of 32 on both sides of a rotated pair
            // and the pair kernels, the only readers of that format
            L->q8 = kv_q8() && L->rot % 64 == 0 && pair_ok(L);
        } else if (L->mix == MIX_MAMBA2) {
            const uint32_t di = M.m_inner, cx = di + 2 * M.m_groups * 128;
            L->q = matrix(N("ssm_in.weight"), true); L->o = matrix(N("ssm_out.weight"), true);
            if (L->q.n_out != di + cx + M.m_heads || L->o.n_in != di) die(nm, "unexpected Mamba-2 projection size");
            vec(N("ssm_conv1d.weight"), &L->conv_w, true); vec(N("ssm_conv1d.bias"), &L->conv_b, true);
            vec(N("ssm_dt.bias"), &L->dt, true); vec(N("ssm_a"), &L->a, true); vec(N("ssm_d"), &L->d, true);
            vec(N("ssm_norm.weight"), &L->ssm_norm, true);
            L->conv_state.buf = zeroed((NSUInteger)cx * 3 * 4); L->ssm_state.buf = zeroed((NSUInteger)di * 128 * 4);
        } else if (L->mix == MIX_NONE) {
        } else if (L->mix == MIX_CONV) {
            L->in_proj = matrix(N("shortconv.in_proj.weight"), true); L->o = matrix(N("shortconv.out_proj.weight"), true);
            vec(N("shortconv.conv.weight"), &L->conv_w, true);
            L->conv_state.buf = zeroed((NSUInteger)M.n_embd * 2 * 4);
        } else {
            L->qkv = matrix(N("attn_qkv.weight"), true); L->z = matrix(N("attn_gate.weight"), true);
            L->beta = matrix(N("ssm_beta.weight"), true); L->alpha = matrix(N("ssm_alpha.weight"), true);
            L->o = matrix(N("ssm_out.weight"), true);
            L->o.grouped = L->o.had && kvb("prism.hadamard.gdn_v_grouped") && M.s_nv > M.s_nk;
            vec(N("ssm_conv1d.weight"), &L->conv_w, true); vec(N("ssm_dt.bias"), &L->dt, true);
            vec(N("ssm_a"), &L->a, true); vec(N("ssm_norm.weight"), &L->ssm_norm, true);
            L->conv_state.buf = zeroed((NSUInteger)L->qkv.n_out * 3 * 4);
            L->ssm_state.buf = zeroed((NSUInteger)M.s_nv * M.s_head * M.s_head * 4);
        }
        if (gemma) {
            L->has_post_attn = vec(N("post_attention_norm.weight"), &L->post_attn, true);
            L->has_post_ffn = vec(N("post_ffw_norm.weight"), &L->post_ffn, true);
            const sg_gguf_tensor_info *s = tensor(N("layer_output_scale.weight"), false);
            if (s != NULL) {
                const uint8_t *sb = tensor_bytes(s, nm, sg_gguf_tensor_nbytes(s));
                float sv = 1.0f;
                if (!sg_dequant_row(s->type, sb, &sv, 1)) die(nm, "cannot decode layer_output_scale");
                L->out_scale = sv;
            }
        }
        if (M.single && L->mix != MIX_NONE) continue;
        if (M.single) {}
        else if (qwen35 || oss) vec(N("post_attention_norm.weight"), &L->ffn_norm, true);
        else vec(N("ffn_norm.weight"), &L->ffn_norm, true);
        L->route = matrix(N("ffn_gate_inp.weight"), false);
        L->moe = L->route.on;
        if (L->moe) {
            L->joined = tensor(N("ffn_gate_up_exps.weight"), false) != NULL;
            if (L->joined) L->up = shape(nm, true);
            else { L->up = shape(N("ffn_up_exps.weight"), true); L->gate = shape(N("ffn_gate_exps.weight"), !nemo); }
            L->down = shape(N("ffn_down_exps.weight"), true);
            vec(N("ffn_gate_up_exps.scale"), &L->up_sc, false); vec(N("ffn_down_exps.scale"), &L->down_sc, false);
            if (oss) {
                L->xbias = true;
                vec(N("ffn_gate_inp.bias"), &L->route_b, true); vec(N("ffn_gate_exps.bias"), &L->gate_b, true); vec(N("ffn_up_exps.bias"), &L->up_b, true); vec(N("ffn_down_exps.bias"), &L->down_b, true);
            }
            if (gemma) {
                L->beside = true;
                L->sh_up = matrix(N("ffn_up.weight"), true); L->sh_gate = matrix(N("ffn_gate.weight"), true); L->sh_down = matrix(N("ffn_down.weight"), true);
                vec(N("pre_ffw_norm_2.weight"), &L->exp_norm, true); vec(N("post_ffw_norm_1.weight"), &L->post_mlp, true); vec(N("post_ffw_norm_2.weight"), &L->post_exp, true);
                const sg_gguf_tensor_info *s = tensor(N("ffn_gate_inp.scale"), true);
                float *f = malloc((size_t)M.n_embd * 4);
                if (sg_gguf_tensor_nelements(s) != M.n_embd || !sg_dequant_row(s->type, tensor_bytes(s, nm, 0), f, M.n_embd)) die(nm, "unexpected router scale");
                for (uint32_t i = 0; i < M.n_embd; i++) f[i] /= sqrtf((float)M.n_embd);
                L->route_norm = vecf(f, M.n_embd);
                free(f);
            }
            if (q35moe) {
                L->sh_up = matrix(N("ffn_up_shexp.weight"), true); L->sh_gate = matrix(N("ffn_gate_shexp.weight"), true);
                L->sh_down = matrix(N("ffn_down_shexp.weight"), true); L->has_sh_scale = vec(N("ffn_gate_inp_shexp.weight"), &L->sh_scale, true);
            }
            if (nemo) { L->sh_up = matrix(N("ffn_up_shexp.weight"), true); L->sh_down = matrix(N("ffn_down_shexp.weight"), true); }
            L->has_ebias = vec(N("exp_probs_b.bias"), &L->ebias, false);
        } else {
            L->up = matrix(N("ffn_up.weight"), true); L->gate = matrix(N("ffn_gate.weight"), !nemo);
            L->down = matrix(N("ffn_down.weight"), true);
        }
    }
#undef N
}
static void loaded(void) {
    for (int i = 0; i < 2; i++) { [U.cb[i] waitUntilCompleted]; U.cb[i] = nil; U.st[i] = nil; }
    // Drain any async vecf()/zeroed() blits queued on G_q so load timing reflects GPU completion.
    id<MTLCommandBuffer> drain = [G_q commandBuffer];
    [drain commit];
    [drain waitUntilCompleted];
    sg_stream_close(U.files); U.files = NULL; free(U.rows); U.rows = NULL; U.rows_cap = 0; }

// ---- encoding -------------------------------------------------------------------
static id<MTLComputeCommandEncoder> E;
static id<MTLCommandBuffer> G_cb;

// GX_PROF=1: GPU time per op, from timestamps with a barrier between ops
#define TP_MAX 4096
static struct { int on; id<MTLCounterSampleBuffer> sb; uint32_t n, nl; char tag[64]; int lab[TP_MAX]; double w[TP_MAX];
                char name[128][64]; double t[128], f[128]; uint32_t c[128]; double ns; } TP;
static void tp_init(void) {
    if (getenv("GX_PROF") == NULL) return;
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> c in G_dev.counterSets) if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = c;
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = TP_MAX;
    TP.sb = ts ? [G_dev newCounterSampleBufferWithDescriptor:d error:NULL] : nil;
    if (TP.sb == nil) die("GX_PROF", "no timestamp counters");
    MTLTimestamp c0, g0, c1, g1;
    [G_dev sampleTimestamps:&c0 gpuTimestamp:&g0]; usleep(200000); [G_dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    TP.ns = (double)(c1 - c0) / (double)(g1 - g0);
    TP.on = 1;
}
static void tp(const char *label, double work) {   // closes the op that was just encoded
    if (!TP.on || TP.n >= TP_MAX) return;
    int l = -1;
    if (label != NULL) {
        for (uint32_t i = 0; i < TP.nl; i++) if (!strcmp(TP.name[i], label)) l = (int)i;
        if (l < 0 && TP.nl < 128) { l = (int)TP.nl++; snprintf(TP.name[l], 64, "%s", label); }
    }
    TP.lab[TP.n] = l; TP.w[TP.n] = work;
    [E sampleCountersInBuffer:TP.sb atSampleIndex:TP.n++ withBarrier:YES];
}
static void tp_flush(void) {
    if (!TP.on || TP.n < 2) return;
    NSData *d = [TP.sb resolveCounterRange:NSMakeRange(0, TP.n)];
    const MTLCounterResultTimestamp *r = d.bytes;
    for (uint32_t i = 1; i < TP.n; i++) if (TP.lab[i] >= 0) {
        TP.t[TP.lab[i]] += (double)(r[i].timestamp - r[i - 1].timestamp) * TP.ns * 1e-9; TP.f[TP.lab[i]] += TP.w[i]; TP.c[TP.lab[i]]++;
    }
    TP.n = 0;
}
static void tp_report(const char *what) {
    if (!TP.on) return;
    double tot = 0;
    for (uint32_t i = 0; i < TP.nl; i++) tot += TP.t[i];
    printf("prof %s: %.1f ms on the GPU\n", what, tot * 1e3);
    for (uint32_t k = 0; k < TP.nl; k++) {
        uint32_t b = 0;
        for (uint32_t i = 1; i < TP.nl; i++) if (TP.t[i] > TP.t[b]) b = i;
        if (TP.t[b] <= 0) break;
        printf("  %-28s %8.2f ms %5.1f%% %6u x %6.1f us", TP.name[b], TP.t[b] * 1e3, 100 * TP.t[b] / tot, TP.c[b], TP.t[b] * 1e6 / TP.c[b]);
        if (TP.f[b] > 0) printf("  %7.0f G/s", TP.f[b] / TP.t[b] * 1e-9);
        printf("\n");
        TP.t[b] = TP.f[b] = 0; TP.c[b] = 0;
    }
    TP.nl = 0;
}

// Rows read many at a time by the matrix kernels are 32 floats longer than
// their contents: a power-of-two stride makes them compete for cache sets.
static uint32_t pad(void) {
    static int v = -1;
    if (v < 0) v = getenv("GX_PAD") ? atoi(getenv("GX_PAD")) & 0x1e0 : 32;
    return (uint32_t)v;
}
typedef struct { uint32_t head, n_k, n_v; float eps; } gx_pre_args;
static uint32_t nst(void) { return M.n_embd + pad(); }   // row stride of S.nrm
// Drafts checked by the model (--draft FILE, dflash.h). A step runs the last
// token and up to GX_SPEC - 1 drafts; K/V rows of refused ones are overwritten,
// recurrent layers replay the accepted ones (gx_gdn_redo).
#define GX_SPEC 8u
typedef struct { uint32_t head, n_k, n_v, T, keep, xs, gs, ys; float scale; } gx_redo_args;
static lk_text G_lk;   // the text so far, drafts are looked up in it
static struct {
    df_model *d;
    bool on, look;                   // steps of several tokens are possible: with a drafter, or with drafts from the text
    bool step, off, rows;            // the tile being encoded is such a step; nothing goes to the drafter; a step's logits go to S.last
    uint32_t cur, keep, last_T;      // which half of the kept inputs is written next; rows of the other half that are accepted, not yet in the state; T run by last step
    uint32_t nd, B;                  // most drafts a step, rows of a block
    __strong id<MTLCommandBuffer> held;   // a plain step at held_pos, written and not yet started
    uint32_t held_pos;
    double got_n, got_s;             // running sums: tokens and seconds of steps with the drafter
    double unit, dcost, hoped, came; // running means: seconds of a 4-token step and of a draft; drafts hoped for (by the drafter's odds) and kept
    id<MTLBuffer> x[GX_MAXL][2], c[GX_MAXL][2], g[GX_MAXL][2], ic[GX_MAXL], ids, top;
} G_sp;
#define GX_IXT 64u   // tokens that choose their keys at once (attend_top)
static NSUInteger G_xo;   // where the rows of a mixer's slice begin in S.x
static void scratch(bool all_logits) {
    const NSUInteger T = M.tile, n = M.n_embd;
    NSUInteger wide = n * 3, ff = 0, sh = 0;   // widest row of a..d
    bool moe = false;
    for (uint32_t i = 0; i < M.n_layer; i++) {
        const gx_layer *L = &M.L[i];
        const NSUInteger k = L->moe ? M.n_used : 1;
        if (L->up.n_out * k > ff) ff = L->up.n_out * k;
        if (L->moe && M.n_exp > ff) ff = M.n_exp;
        if (L->sh_up.n_out > ff) ff = L->sh_up.n_out;
        if (L->q.n_out > wide) wide = L->q.n_out;
        if (L->qkv.n_out > wide) wide = L->qkv.n_out;
        if (L->sh_up.n_out > sh) sh = L->sh_up.n_out;
        if (L->mix == MIX_GDP && L->v.n_out + L->k.n_out + L->q.n_out > wide) wide = L->v.n_out + L->k.n_out + L->q.n_out;
        moe |= L->moe;
    }
    const NSUInteger row = (wide > ff ? wide : ff) + pad(), most = M.slice * (wide + pad()) > T * (ff + pad()) ? M.slice * (wide + pad()) : T * (ff + pad());   // floats of a..d
    // Mistral 5: only S.a holds the rows of all experts of a tile, their activation runs in place
    const NSUInteger most_b = !M.nemo5 ? most : M.slice * (wide + pad()) > T * (sh + pad()) ? M.slice * (wide + pad()) : T * (sh + pad()), en = M.lat ? M.lat : n;
    wide = row;
    if (M.had_block) {
        NSUInteger in = n;
        for (uint32_t i = 0; i < M.n_layer; i++) { if (M.L[i].down.n_in > in) in = M.L[i].down.n_in; if (M.L[i].o.n_in > in) in = M.L[i].o.n_in; }
        S.had = vram(T * (in + pad()) * 4);
    }
    S.pack = vram(16 * wide * 2);   // widest input of a matrix, 16 tokens in fp16
    S.pack_len = S.pack.length;
    S.x = vram((M.nemo5 ? 3 : 1) * T * n * 4); S.nrm = vram(T * nst() * 4);
    S.a = vram((most < 3 * wide ? 3 * wide : most) * 4); S.b = vram(most_b * 4); S.d = vram(M.nemo5 ? M.slice * (wide + pad()) * 4 : most * 4);
    S.c = vram((moe && T * en * M.n_used > most_b ? T * en * M.n_used : most_b) * 4);
    if (M.slice < T) S.nrs = vram(M.slice * nst() * 4);
    NSUInteger pn = 0;   // floats of the attention ranges
    for (uint32_t i = 0; i < M.n_layer; i++) if ((NSUInteger)M.L[i].nh * (M.L[i].hd + 4) > pn) pn = (NSUInteger)M.L[i].nh * (M.L[i].hd + 4);
    S.part = vram((pn ? pn : 1) * GX_SEGS * GX_SPEC * 4);
    S.e = vram(T * 4096); S.f = vram(T * n * 4);
    if (M.loops) { S.st = vram(T * n * 4); S.h = vram(T * n * 4); S.in = vram(T * n * 4); }
    if (M.n_layer && M.L[0].beside) S.side = vram(T * n * 4);
    if (M.nemo5) {
        S.side = vram(T * nst() * 4); S.lat = vram(T * (M.lat + pad()) * 4);
        if (M.n_ctx > M.ix_top) { S.ixs = vram((NSUInteger)GX_IXT * M.n_ctx * 4); S.ixi = vram((NSUInteger)GX_IXT * M.ix_top * 4); S.ixw = vram((NSUInteger)GX_IXT * M.ix_top * 16 * 4); }
    }
    if (M.ink) {
        S.rel = vram(T * M.L[0].nh * 1024 * 2); S.og = vram(T * M.L[0].z.n_out * 4);
        S.blk = vram(4 * T * n * 4); S.bank = vram(2 * T * n * 4); S.pre = vram(T * n * 4); S.mix = vram(3 * T * n * 4); S.msg = vram(4 * T * n * 4);
        S.cat = vram(T * (2 * n + pad()) * 4); S.q3 = vram(3 * T * nst() * 4);
    }
    S.logits = vram((all_logits ? T : G_sp.on ? GX_SPEC : 1) * M.n_vocab * 4);
    S.ids = [G_dev newBufferWithLength:(M.n_ctx + 8) * 4 options:MTLResourceStorageModeShared];
    S.out_id = [G_dev newBufferWithLength:(M.n_ctx + 8) * 4 options:MTLResourceStorageModeShared];
    if (all_logits) S.dump = [G_dev newBufferWithLength:T * M.n_vocab * 4 options:MTLResourceStorageModeShared];
    if (moe) {
        const NSUInteger s = T * M.n_used;
        S.moe_ids = vram(s * 4); S.moe_w = vram(s * 4); S.slot = vram(s * 4); S.tok = vram(s * 4);
        S.cnt = zeroed(GX_MAXE * 4); S.use = zeroed((NSUInteger)M.n_layer * M.n_exp * 4); S.off = vram(GX_MAXE * 4); S.tiles = vram((s / 32 + GX_MAXE + 1) * 16); S.ind = vram(64);
    }
}

static MTLSize sz(NSUInteger a, NSUInteger b, NSUInteger c) { return MTLSizeMake(a, b, c); }
// nx * T threads in groups of 64; kernels ignore positions past their width
static void grid(uint32_t nx, uint32_t T) { [E dispatchThreadgroups:sz((nx + 63) / 64, T, 1) threadsPerThreadgroup:sz(64, 1, 1)]; }
// threads for a row of n floats: see gx_row
static MTLSize row_group(uint32_t n, uint32_t rows) {
    static int on = -1; if (on < 0) on = getenv("GX_WIDE") == NULL ? 1 : atoi(getenv("GX_WIDE"));
    if (!on || rows > 8) return sz(32, 1, 1);
    uint32_t w = (n / 4 + 31) / 32 * 32;
    while (w > 1024) w = (w / 2 + 31) / 32 * 32;
    return sz(w, 1, 1);
}
static gx_mat_args margs(const gx_w *w, uint32_t T, uint32_t xs, uint32_t ys, uint32_t flags) {
    return (gx_mat_args){ w->n_in, w->n_out, T, xs, ys, w->l.row_bytes, w->l.off_b, w->l.off_s, w->l.off_d, flags };
}
// Long tiles multiply in int8 (sengine.metal, "The 8-bit path"): the weights are
// unpacked once per tile into S.dw, in slices of rows, the activations into S.dx.
#define GX_DW_BYTES ((NSUInteger)48 << 20)
#define GX_DW_MOST ((NSUInteger)144 << 20)
typedef struct { uint32_t n_in, n_out, T, row, srow, y_stride, gather, pad; } gx_dot_args;
static id<MTLComputePipelineState> G_dot;   // nil: no usable 8-bit kernel
static id<MTLComputePipelineState> G_dotx;  // the same for the experts of a tile
typedef struct { uint32_t least, per[2], batches[2], in32[2], out[2]; } gx_xd_args;
typedef struct { uint32_t e, s0, cnt, pad; } gx_xtile;
static struct { void *x; NSUInteger xo; uint32_t n_in, T, how; } G_dx;   // what S.dx holds
static uint32_t G_dot_min = 256;            // shortest tile that goes through it (GX_DOT_MIN), GX_DOT=0: none
static bool x_same;                         // the next product reads the same x as the last one
#define SAME (x_same = true)
static gx_dot_args dot_args(uint32_t n_in, uint32_t T) {   // neither rows nor scales a power of two apart
    return (gx_dot_args){ n_in, 0, T, n_in + 32, n_in / 32 + 12, 0, 0, 0 };
}
// gx_dotx against the CPU: three experts, tiles that are not full, tokens picked from a list.
static bool dotx_check(id<MTLComputePipelineState> ps) {
    enum { NI = 256, NR = 200, NX = 90, NT = 5 };
    const gx_xtile tl[NT + 1] = { { 9, 0, 0, 0 }, { 1, 0, 32, 0 }, { 1, 32, 3, 0 }, { 2, 35, 17, 0 }, { 3, 52, 32, 0 }, { 3, 84, 6, 0 } };   // experts 1.., one tile before them
    const uint32_t from[4] = { 0, 1, 3, 4 };
    gx_dot_args d = dot_args(NI, NX);
    d.n_out = NR; d.y_stride = NR + 8; d.gather = 3; d.pad = 1;
    const size_t nw = 3 * sg_dot_rows(NR);
    id<MTLBuffer> w = [G_dev newBufferWithLength:nw * (d.row + d.srow * 4) options:0], x = [G_dev newBufferWithLength:NX * (d.row + d.srow * 4) options:0],
                  y = [G_dev newBufferWithLength:NX * d.y_stride * 4 options:0], tk = [G_dev newBufferWithLength:NX * 4 options:0];
    if (w == nil || x == nil || y == nil || tk == nil) return false;
    int8_t *W = w.contents, *X = x.contents;
    float *WS = (float *)(W + nw * d.row), *XS = (float *)(X + (size_t)NX * d.row), *Y = y.contents;
    uint32_t *K = tk.contents;
    for (size_t i = 0; i < nw * d.row; i++) W[i] = (int8_t)((int)arc4random_uniform(255) - 127);
    for (size_t i = 0; i < (size_t)NX * d.row; i++) X[i] = (int8_t)((int)arc4random_uniform(255) - 127);
    for (size_t i = 0; i < nw * d.srow; i++) WS[i] = sg_dot_even((float)(1 + arc4random_uniform(1000)) * 1e-5f);
    for (size_t i = 0; i < (size_t)NX * d.srow; i++) XS[i] = (float)(1 + arc4random_uniform(1000)) * 1e-3f;
    for (uint32_t i = 0; i < NX; i++) K[i] = (i * 37 + 5) % NX;
    for (size_t i = 0; i < (size_t)NX * d.y_stride; i++) Y[i] = 12345.0f;
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ps];
    [e setBuffer:w offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:y offset:0 atIndex:2]; [e setBytes:&d length:sizeof(d) atIndex:3];
    [e setBuffer:w offset:nw * d.row atIndex:4]; [e setBuffer:x offset:(NSUInteger)NX * d.row atIndex:5];
    [e setBytes:tl length:sizeof(tl) atIndex:6]; [e setBuffer:tk offset:0 atIndex:7]; [e setBytes:from length:sizeof(from) atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake((NR + 127) / 128, NT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    for (int t = 1; t <= NT; t++) for (uint32_t j = 0; j < tl[t].cnt; j++) for (uint32_t r = 0; r < d.y_stride; r++) {
        const size_t rw = (size_t)(tl[t].e - 1) * sg_dot_rows(NR) + r, tx = K[tl[t].s0 + j];
        double f = 0, mag = 0;
        for (uint32_t b = 0; r < NR && b < NI / 32; b++) {
            int m = 0;
            for (uint32_t k = 0; k < 32; k++) m += W[sg_dot_at(d.row, rw, b, k)] * X[tx * d.row + b * 32 + k];
            const double v = (double)m * WS[sg_dot_scale(d.srow, rw, b)] * XS[tx * d.srow + b];
            f += v; mag += fabs(v);
        }
        const float got = Y[(tl[t].s0 + j) * d.y_stride + r];
        if (r >= NR ? got != 12345.0f : !(fabs(got - f) <= 1e-5 * mag + 1e-7)) return false;
    }
    return true;
}
static void dot_open(void) {
    if (getenv("GX_DOT") != NULL && atoi(getenv("GX_DOT")) == 0) return;
    if (getenv("GX_DOT_MIN") != NULL) G_dot_min = (uint32_t)atoi(getenv("GX_DOT_MIN"));
    if (G_dot_min < 2) G_dot_min = 2;
    if (M.tile < G_dot_min) return;
    NSUInteger wide = 0;
    for (uint32_t i = 0; i < M.n_layer; i++) {
        const gx_layer *L = &M.L[i];
        const gx_w *ws[] = { &L->q, &L->k, &L->v, &L->o, &L->up, &L->gate, &L->down, &L->qkv, &L->z, &L->in_proj, &L->sh_up, &L->sh_gate, &L->sh_down, &L->lat_down, &L->lat_up, &L->ixk, &L->ixq };
        for (size_t k = 0; k < sizeof(ws) / sizeof(ws[0]); k++) if (ws[k]->on && ws[k]->n_in > wide) wide = ws[k]->n_in;
    }
    if (wide == 0) return;
    if (G_lib0 == nil) G_lib0 = compile(SG_MSL_SOURCE);
    G_dot = sg_dot_make(G_dev, G_lib0, false);
    if (G_dot == nil) return;
    const gx_dot_args d = dot_args((uint32_t)wide, 0);
    NSUInteger dx = (NSUInteger)sg_dot_rows(M.tile) * (d.row + (NSUInteger)d.srow * 4);
    if (M.n_exp && (getenv("GX_DOTX") == NULL || atoi(getenv("GX_DOTX")) != 0)) {
        char why[160] = "wrong results";
        uint32_t ff = 0;
        for (uint32_t i = 0; i < M.n_layer; i++) if (M.L[i].moe && M.L[i].down.n_in > ff) ff = M.L[i].down.n_in;
        id<MTLFunction> fn = [G_lib newFunctionWithName:@"gx_dotx"];
        if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|0", (unsigned long long)gx_src_hash()];
        G_dotx = sg_dot_load(G_dev, fn, 512, 0, why, sizeof(why));
        if (G_dotx != nil && (G_dotx.maxTotalThreadsPerThreadgroup < 64 || !dotx_check(G_dotx))) G_dotx = nil;
        if (G_dotx == nil) fprintf(stderr, "genx: no 8-bit expert kernel (%s): fp16 instead\n", why);
        else {
            const gx_dot_args f = dot_args(ff, 0);
            const NSUInteger s = (NSUInteger)M.tile * M.n_used, b = (NSUInteger)sg_dot_rows((uint32_t)s) * (f.row + (NSUInteger)f.srow * 4);
            if (b > dx) dx = b;
            S.dt = vram((s / 32 + GX_MAXE + 1) * 16); S.ex = vram((GX_MAXE + 1) * 4); S.first = vram((GX_MAXE + 1) * 4); S.xi = vram(2 * (GX_MAXE + 1) * 24);
        }
    }
    NSUInteger dw = GX_DW_BYTES;
    for (uint32_t i = 0; i < M.n_layer; i++) {   // the tile's 8-bit attention: its keys lie in S.dw, its queries in S.dx
        const gx_layer *L = &M.L[i];
        if (L->mix != MIX_ATTN || !pair_ok(L) || M.tile < SG_DA_T || !sg_dattn_open(G_dev, G_q, L->hd, L->q8 | (L->sink.buf ? SG_DA_SINK : 0))) continue;
        const uint32_t keys = M.ix_top && M.ix_top < L->rows ? M.ix_top : L->rows;   // more of them: attend_top
        const sg_dattn_args a = { L->hd, L->nh, L->nkv, 0, 0, 1, L->rows, keys, 0 }, q = { L->hd, L->nh, L->nkv, 0, 0, 1, L->rows, M.tile, 0 };
        if (sg_dattn_keys(&a) > dw) dw = sg_dattn_keys(&a) < GX_DW_MOST ? sg_dattn_keys(&a) : GX_DW_MOST;   // longer contexts: the fp16 kernel for the last part
        if (sg_dattn_queries(&q) > dx) dx = sg_dattn_queries(&q);
    }
    S.dw = vram(dw); S.dx = vram(dx);
}
// One token in int8 (gx_mvd, for experts gx_mvxd), a pipeline for each weight type.
static const uint32_t MVD_TYPE[] = { 2, 6, 8, 12, 13, 14, 16, 17, 18, 19, 20, 22, 23, 39, 40, 41, 42, 142 };
#define MVD_N (sizeof(MVD_TYPE) / sizeof(MVD_TYPE[0]))
enum { MVD_1, MVD_2, MVD_4, MVD_6, MVD_8, MVD_X, MVD_W, MVD_K };   // 1, 2, 4, 6, 8 tokens a group; experts; 1 token, two simdgroups a group
static const uint32_t MVD_C[MVD_K] = { 1, 2, 4, 6, 8, 1, 1 }, MVD_S[MVD_K] = { 32, 32, 32, 32, 32, 32, 64 };
static id<MTLComputePipelineState> G_mvd[MVD_K][MVD_N];   // nil: the fp32 kernels
static id<MTLComputePipelineState> __unsafe_unretained G_mvd_lut[MVD_K][256];
typedef struct { void *x; NSUInteger xo; uint32_t n_in, rows; } gx_px;
static gx_px G_px;   // what S.pack holds
static bool px_new;   // S.pack was written together with the x the next product reads
static inline id<MTLComputePipelineState> mvd_of(uint32_t type, int kind) {
    return type < 256 ? G_mvd_lut[kind][type] : nil;
}
static int mvd_kind(uint32_t T) { return T == 1 ? MVD_1 : T == 2 ? MVD_2 : T <= 4 ? MVD_4 : T <= 6 ? MVD_6 : MVD_8; }
static void mvd_x(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, NSUInteger xo, uint32_t xs, id<MTLBuffer> z, uint32_t n_in, uint32_t rows) {
    const uint32_t a[2] = { xs, n_in / 32 };
    [e setComputePipelineState:P(P_MVDX, 0)];
    [e setBuffer:x offset:xo * 4 atIndex:0]; [e setBuffer:z offset:0 atIndex:1]; [e setBytes:a length:sizeof(a) atIndex:2];
    [e dispatchThreads:sz(n_in / 32, rows, 1) threadsPerThreadgroup:sz(32, 1, 1)];
}
// rows of x in S.pack, unless they are there already; false: they do not fit
static bool mvd_pack(id<MTLBuffer> x, NSUInteger xo, uint32_t xs, uint32_t n_in, uint32_t rows, bool same) {
    if ((NSUInteger)n_in / 32 * 48 * rows > S.pack_len || xs % 4) return false;
    if (same && G_px.x == (__bridge void *)x && G_px.xo == xo && G_px.n_in == n_in && G_px.rows == rows) return true;
    mvd_x(E, x, xo, xs, S.pack, n_in, rows);
    G_px.x = (__bridge void *)x; G_px.xo = xo; G_px.n_in = n_in; G_px.rows = rows;
    if (TP.on) { char l[64]; snprintf(l, sizeof(l), "mvd x %u", n_in); tp(l, 0); }
    return true;
}
enum { MG_NORM = 1, MG_ACT = 2, MG_QKV = 4, MG_PRE = 8, MG_POST = 16, MG_HAD = 32, MG_JOIN = 64, MG_CTL = 128 };
static bool merges(int what) {   // small steps in one (GX_MERGE: a sum of MG_*)
    static int on = -1;
    if (on < 0) on = getenv("GX_MERGE") == NULL ? 255 : atoi(getenv("GX_MERGE"));
    return (on & what) != 0;
}
// true: the step that makes x (n floats a row) leaves it in S.pack too, for its reader w.
static bool packs(int what, const gx_w *w, id<MTLBuffer> x, uint32_t n, uint32_t rows) {
    if (!merges(what) || w == NULL || !w->on || (w->had && x != S.had) || w->n_in != n || n % 32 || (NSUInteger)n / 32 * 48 * rows > S.pack_len) return false;
    if (mvd_of(w->l.type, w->n_exp > 1 ? MVD_X : mvd_kind(rows)) == nil) return false;
    G_px.x = (__bridge void *)x; G_px.xo = 0; G_px.n_in = n; G_px.rows = rows;
    px_new = true;
    return true;
}
// Against gx_mv (gx_mvx) on random weights and activations that int8 holds
// exactly, so the two may differ only by rounding of the sums.
static bool mvd_check(id<MTLComputePipelineState> ps, uint32_t type, int kind) {
    enum { NI = 2048, NR = 10, NX = 3 };   // the last group is not full; NX tokens or experts
    gx_layout l;
    if (!gx_layout_of(type, NI, &l)) return false;
    const bool expert = kind == MVD_X;
    const uint32_t nx = kind == MVD_1 || kind == MVD_W ? 1 : NX, ids[NX] = { 1, 2, 0 }, at[NX] = { 0, 1, 2 }, C = MVD_C[kind];
    const uint64_t stride = (uint64_t)l.row_bytes * NR;
    id<MTLBuffer> w = [G_dev newBufferWithLength:stride * nx options:0], x = [G_dev newBufferWithLength:NI * 4 * nx options:0],
                  z = [G_dev newBufferWithLength:NI / 32 * 48 * nx options:0], y = [G_dev newBufferWithLength:NR * 8 * nx options:0];
    if (w == nil || x == nil || z == nil || y == nil) return false;
    uint8_t *W = w.contents; float *X = x.contents;
    arc4random_buf(W, w.length);
    if (type == SG_GGML_TYPE_MXFP4 || type == SG_GGML_TYPE_NVFP4)   // the scales are bytes: keep them near each other
        for (uint32_t r = 0; r < NR * nx; r++) for (uint32_t o = l.off_s; o < l.off_d; o++) W[r * l.row_bytes + o] = (uint8_t)(112 + W[r * l.row_bytes + o] % 14);
    for (uint32_t r = 0; r < NR * nx; r++)
        for (uint32_t o = l.off_d; o + 2 <= l.row_bytes; o += 2) {
            const __fp16 d = (__fp16)((float)(1 + arc4random_uniform(1000)) * 1e-4f);
            memcpy(W + r * l.row_bytes + o, &d, 2);
        }
    for (uint32_t i = 0; i < NI * nx; i += 16) {
        const float sc = (float)(1 + arc4random_uniform(1000)) / 1024.0f;
        for (uint32_t k = 0; k < 16; k++) X[i + k] = (float)(k == 0 ? 127 : (int)arc4random_uniform(255) - 127) * sc;
    }
    const gx_mat_args a = { NI, NR, expert ? 1 : nx, NI, NR, l.row_bytes, l.off_b, l.off_s, l.off_d, 0 };
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    mvd_x(e, x, 0, NI, z, NI, nx);
    for (int k = 0; k < 2; k++) {
        [e setComputePipelineState:k ? ps : P(expert ? P_MVX : P_MV, type)];
        [e setBuffer:w offset:0 atIndex:0]; [e setBuffer:k ? z : x offset:0 atIndex:1]; [e setBuffer:y offset:(NSUInteger)k * NR * nx * 4 atIndex:2];
        [e setBytes:&a length:sizeof(a) atIndex:3];
        if (expert) {
            [e setBytes:ids length:sizeof(ids) atIndex:4]; [e setBytes:&stride length:8 atIndex:6];
            [e setBuffer:w offset:0 atIndex:5]; [e setBuffer:w offset:0 atIndex:7]; [e setBytes:at length:sizeof(at) atIndex:8];
        }
        if (k || expert) [e dispatchThreadgroups:sz((NR + 3) / 4, (nx + C - 1) / C, 1) threadsPerThreadgroup:sz(k ? MVD_S[kind] : 32, 1, 1)];
        else for (uint32_t t = 0; t < nx; t++) {   // gx_mv is one token
            [e setBufferOffset:(NSUInteger)t * NI * 4 atIndex:1]; [e setBufferOffset:(NSUInteger)t * NR * 4 atIndex:2];
            [e dispatchThreadgroups:sz((NR + 3) / 4, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        }
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return false;
    const float *Y = y.contents;
    float big = 0;
    for (uint32_t r = 0; r < NR * nx; r++) big = fmaxf(big, fabsf(Y[r]));
    for (uint32_t r = 0; r < NR * nx; r++) if (!(fabsf(Y[r] - Y[NR * nx + r]) <= 1e-4f * big)) return false;
    return big > 0;
}
static void mvd_open(void) {
    if (getenv("GX_MVD") != NULL && atoi(getenv("GX_MVD")) == 0) return;
    const double t0 = now_s();
    uint32_t have[2] = { 0, 0 };
    for (uint32_t i = 0; i < M.n_layer; i++) {
        const gx_layer *L = &M.L[i];
        const gx_w *ws[] = { &L->q, &L->k, &L->v, &L->o, &L->up, &L->gate, &L->down, &L->qkv, &L->z, &L->in_proj, &L->sh_up, &L->sh_gate, &L->sh_down, &L->alpha, &L->beta, &L->route, &L->ad_down, &L->ad_up, &L->kdyn, &L->vdyn, &L->lat_down, &L->lat_up, &L->ixk, &L->ixq, &L->ixp, &M.head };
        for (size_t k = 0; k < sizeof(ws) / sizeof(ws[0]); k++)
            for (size_t j = 0; j < MVD_N; j++) if (ws[k]->on && ws[k]->l.type == MVD_TYPE[j]) have[ws[k]->n_exp > 1] |= 1u << j;
    }
    if (G_sp.d != NULL) {
        const uint64_t t = df_types(G_sp.d);
        for (size_t j = 0; j < MVD_N; j++) if (MVD_TYPE[j] < 64 && (t >> MVD_TYPE[j] & 1)) have[0] |= 1u << j;
    }
    const uint64_t hv = have[0] | (uint64_t)have[1] << MVD_N;
    const uint64_t shash = gx_src_hash();
    dispatch_apply(MVD_K * MVD_N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t q) { @autoreleasepool {
        const size_t k = q / MVD_N, j = q % MVD_N;
        if (!(hv >> (k == MVD_X ? MVD_N + j : j) & 1)) return;
        const uint32_t type = MVD_TYPE[j];
        const bool nl = type == SG_GGML_TYPE_IQ4_NL || type == SG_GGML_TYPE_IQ4_XS || type == SG_GGML_TYPE_MXFP4 || type == SG_GGML_TYPE_NVFP4;   // weights through a table
        char why[160] = "";
        NSError *err = nil;
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [G_lib newFunctionWithName:@[ @"gx_mvd", @"gx_mvd2", @"gx_mvd4", @"gx_mvd6", @"gx_mvd8", @"gx_mvxd", @"gx_mvdw" ][k] constantValues:cv error:&err];
        if (fn != nil) fn.label = [NSString stringWithFormat:@"%016llx|t=%u", (unsigned long long)shash, type];
        G_mvd[k][j] = sg_dot_load(G_dev, fn, 32 * MVD_C[k], nl ? 64 : 0, why, sizeof(why));
        if (G_mvd[k][j] == nil) fprintf(stderr, "genx: no 8-bit writing for %s, kind %zu (%s)\n", sg_ggml_type_name(type), k, why);
    } });
    uint32_t ok = 0;
    for (size_t k = 0; k < MVD_K; k++) for (size_t j = 0; j < MVD_N; j++) {
        if (G_mvd[k][j] == nil) continue;
        if (mvd_check(G_mvd[k][j], MVD_TYPE[j], (int)k)) {
            if (MVD_TYPE[j] < 256) G_mvd_lut[k][MVD_TYPE[j]] = G_mvd[k][j];
            ok++;
            continue;
        }
        fprintf(stderr, "genx: no 8-bit writing for %s, kind %zu (wrong results)\n", sg_ggml_type_name(MVD_TYPE[j]), k);
        G_mvd[k][j] = nil;
    }
    if (ok) fprintf(stderr, "genx: %u 8-bit writing kernels checked in %.2f s\n", ok, now_s() - t0);
}
static void dot_x(id<MTLBuffer> x, NSUInteger xo, uint32_t xs, const gx_dot_args *d) {   // d->T rows of x into S.dx, unless they are there
    if (G_dx.x == (__bridge void *)x && G_dx.xo == xo && G_dx.n_in == d->n_in && G_dx.T == d->T && G_dx.how == (d->gather & 2)) return;
    [E setComputePipelineState:P(P_DOTX, 0)];
    [E setBuffer:x offset:xo * 4 atIndex:0]; [E setBuffer:S.dx offset:0 atIndex:1]; [E setBytes:&xs length:4 atIndex:2];
    [E setBytes:d length:sizeof(*d) atIndex:3]; [E setBuffer:S.dx offset:(NSUInteger)d->row * sg_dot_rows(d->T) atIndex:4];
    [E dispatchThreads:MTLSizeMake(d->n_in / 32, d->T, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    G_dx.x = (__bridge void *)x; G_dx.xo = xo; G_dx.n_in = d->n_in; G_dx.T = d->T; G_dx.how = d->gather & 2;
    tp("int8 activations", 0);
}
// false: not a product for this path, nothing was encoded
static bool mm_dot(const gx_w *w, id<MTLBuffer> x, NSUInteger xo, uint32_t xs, id<MTLBuffer> y, NSUInteger yo, uint32_t ys, uint32_t T) {
    if (!x_same) G_dx.x = NULL;
    x_same = false;
    if (G_dot == nil || T < G_dot_min || w->n_in % 32 || w->n_in < 256 || w->n_out < 64 || xs % 4) return false;
    gx_dot_args d = dot_args(w->n_in, T);
    const NSUInteger per = d.row + (NSUInteger)d.srow * 4, xsc = (NSUInteger)d.row * sg_dot_rows(T);
    if (per * sg_dot_rows(T) > S.dx.length || per * 64 > S.dw.length) return false;
    d.y_stride = ys;
    dot_x(x, xo, xs, &d);
    const uint32_t fit = (uint32_t)(S.dw.length / per) / 64 * 64, parts = (w->n_out + fit - 1) / fit, step = ((w->n_out + parts - 1) / parts + 63) & ~63u;
    const gx_mat_args a = margs(w, T, xs, ys, 0);
    for (uint32_t r0 = 0; r0 < w->n_out; r0 += step) {
        d.n_out = w->n_out - r0 < step ? w->n_out - r0 : step;
        const NSUInteger ws = (NSUInteger)d.row * sg_dot_rows(d.n_out);
        [E setComputePipelineState:P(P_DOTW, w->l.type)];
        [E setBuffer:w->r.buf offset:w->r.off + (NSUInteger)r0 * w->l.row_bytes atIndex:0]; [E setBuffer:S.dw offset:0 atIndex:1];
        [E setBytes:&a length:sizeof(a) atIndex:2]; [E setBytes:&d length:sizeof(d) atIndex:3]; [E setBuffer:S.dw offset:ws atIndex:4];
        [E dispatchThreads:sz(w->n_in / 32, d.n_out, 1) threadsPerThreadgroup:sz(8, 8, 1)];
        tp("int8 weights", 0);
        [E setComputePipelineState:G_dot];
        [E setBuffer:S.dw offset:0 atIndex:0]; [E setBuffer:S.dx offset:0 atIndex:1]; [E setBuffer:y offset:(yo + r0) * 4 atIndex:2];
        [E setBytes:&d length:sizeof(d) atIndex:3]; [E setBuffer:S.dw offset:ws atIndex:4]; [E setBuffer:S.dx offset:xsc atIndex:5];
        [E dispatchThreadgroups:sz((d.n_out + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        if (TP.on) {
            char l[64];
            snprintf(l, sizeof(l), "dot %ux%u", w->n_in, w->n_out);
            tp(l, 2.0 * w->n_in * d.n_out * T);
        }
    }
    return true;
}
// S.had = transform of x; q, k, v and the two halves of a feed-forward layer
// read the same normed rows, so the last transform of S.nrm is kept until
// S.nrm (or S.had) is written again
static NSInteger had_key = -1;
static void hadamard(id<MTLBuffer> x, NSUInteger xo, uint32_t xs, uint32_t n, id<MTLBuffer> y, uint32_t ys, uint32_t T, bool grouped, bool inv, bool pack) {
    gx_ref d = { nil, 0 };
    for (int i = 0; i < 4; i++) if (M.sign[i].n == n) d = M.sign[i].r;
    if (d.buf == nil) die("hadamard", "missing sign vector for width");
    const gx_had_args a = { n, M.had_block, xs, ys, M.s_head, M.s_nk, grouped ? M.s_nv / M.s_nk : 1, inv };
    [E setComputePipelineState:P(P_HAD, pack)];
    if (pack) [E setBuffer:S.pack offset:0 atIndex:4];
    [E setBuffer:x offset:xo * 4 atIndex:0]; [E setBuffer:d.buf offset:d.off atIndex:1];
    [E setBuffer:y offset:0 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    [E setThreadgroupMemoryLength:M.had_block / 128 * 33 * 16 atIndex:0];
    [E dispatchThreadgroups:sz(n / M.had_block, T, 1) threadsPerThreadgroup:sz(M.had_block > 1024 ? 256 : M.had_block / 4, 1, 1)];
    tp("hadamard", 0);
}
static void mm(const gx_w *w, id<MTLBuffer> x, NSUInteger xo, uint32_t xs, id<MTLBuffer> y, NSUInteger yo, uint32_t ys, uint32_t T) {
    if (w->had) {
        const uint32_t hs = w->n_in + pad();
        if (x != S.nrm || had_key != (NSInteger)xo) hadamard(x, xo, xs, w->n_in, S.had, hs, T, w->grouped, false, T <= 8 && packs(MG_HAD, w, S.had, w->n_in, T));
        had_key = x == S.nrm ? (NSInteger)xo : -1;
        x = S.had; xo = 0; xs = hs;
    }
    const bool same = x_same || px_new;
    if (!same) G_px.x = NULL;   // a new x
    px_new = false;
    if (mm_dot(w, x, xo, xs, y, yo, ys, T)) return;
    const gx_mat_args a = margs(w, T, xs, ys, 0);
    static uint32_t mvd_t = 0;   // GX_MVDT: longest tile for the one-token kernels in int8
    if (mvd_t == 0) mvd_t = getenv("GX_MVDT") ? (uint32_t)atoi(getenv("GX_MVDT")) : 8;
    static uint32_t w8 = 0;   // GX_W8: narrowest input for two simdgroups on 4 rows
    if (w8 == 0) w8 = getenv("GX_W8") ? (uint32_t)atoi(getenv("GX_W8")) : 2560;
    const int kind = T == 1 && w->n_in >= w8 && mvd_of(w->l.type, MVD_W) != nil ? MVD_W : mvd_kind(T);
    id<MTLComputePipelineState> dot = T <= mvd_t ? mvd_of(w->l.type, kind) : nil;
    if (dot != nil && mvd_pack(x, xo, xs, w->n_in, T, same)) {
        const uint32_t c = MVD_C[kind];
        [E setComputePipelineState:dot];
        [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:S.pack offset:0 atIndex:1];
        [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
        [E dispatchThreadgroups:sz((w->n_out + 3) / 4, (T + c - 1) / c, 1) threadsPerThreadgroup:sz(MVD_S[kind], 1, 1)];
        if (TP.on) { char l[64]; snprintf(l, sizeof(l), "mvd%u %s %ux%u", c, sg_ggml_type_name(w->l.type), w->n_in, w->n_out); tp(l, (double)w->stride * ((T + c - 1) / c)); }
        return;
    }
    static int most = -1;   // GX_MVC: longest tile that goes through the few-token kernels
    if (most < 0) { most = getenv("GX_MVC") ? atoi(getenv("GX_MVC")) : 12; if (most > 16) most = 16; }
    if (T > 2 && T <= (uint32_t)most && w->l.type != SG_GGML_TYPE_F32) {
        G_px.x = NULL;   // S.pack is written here
        const uint32_t slots = (T + 3) / 4 * 4;
        if ((NSUInteger)slots * w->n_in * 2 > S.pack_len) die("matrix", "input wider than the packing buffer");
        const struct { uint32_t n, T, xs, C; } pa = { w->n_in, T, xs, 4 };
        [E setComputePipelineState:P(P_PACKX, 0)];
        [E setBuffer:x offset:xo * 4 atIndex:0]; [E setBuffer:S.pack offset:0 atIndex:1]; [E setBytes:&pa length:sizeof(pa) atIndex:2];
        grid(w->n_in / 4, slots);
        tp("packx", 0);
        [E setComputePipelineState:P(P_MVP, w->l.type)];
        [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:S.pack offset:0 atIndex:1];
        [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
        [E dispatchThreadgroups:sz((w->n_out + 11) / 12, slots / 4, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        if (TP.on) { char l[64]; snprintf(l, sizeof(l), "mvp %s %ux%u", sg_ggml_type_name(w->l.type), w->n_in, w->n_out); tp(l, 2.0 * w->n_in * w->n_out * T); }
        return;
    }
    if (T > 1 && T <= (uint32_t)most) {
        const uint32_t c = T == 2 ? 2 : 4;
        [E setComputePipelineState:P(c == 2 ? P_MV2 : P_MV4, w->l.type)];
        [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:x offset:xo * 4 atIndex:1];
        [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
        [E dispatchThreadgroups:sz((w->n_out + 3) / 4, (T + c - 1) / c, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        if (TP.on) { char l[64]; snprintf(l, sizeof(l), "mv%u %s %ux%u", c, sg_ggml_type_name(w->l.type), w->n_in, w->n_out); tp(l, (double)w->stride * ((T + c - 1) / c)); }
        return;
    }
    static int mvf32_on = -1;
    if (mvf32_on < 0) mvf32_on = getenv("GX_MVF32") == NULL || atoi(getenv("GX_MVF32")) != 0;
    if (mvf32_on && T == 1 && w->l.type == SG_GGML_TYPE_F32 && w->n_in % 16 == 0 && w->n_in >= 512 && w->n_out % 4 == 0 && w->l.row_bytes % 16 == 0 && w->r.off % 16 == 0 && xo % 4 == 0) {
        [E setComputePipelineState:P(P_MVF32, 0)];
        [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:x offset:xo * 4 atIndex:1];
        [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
        [E setThreadgroupMemoryLength:128 atIndex:0];
        [E dispatchThreadgroups:sz(w->n_out / 4, 1, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        if (TP.on) {
            char l[64];
            snprintf(l, sizeof(l), "mvf32 %ux%u", w->n_in, w->n_out);
            tp(l, (double)w->stride);
        }
        return;
    }
    const int p = T == 1 ? P_MV : T > 48 ? P_MM_L : T > 16 ? P_MM_M : P_MM_T;
    [E setComputePipelineState:P(p, w->l.type)];
    [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:x offset:xo * 4 atIndex:1];
    [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    if (T == 1) [E dispatchThreadgroups:sz((w->n_out + 3) / 4, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    else if (p == P_MM_L) [E dispatchThreadgroups:sz((w->n_out + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:sz(128, 1, 1)];
    else if (p == P_MM_M) [E dispatchThreadgroups:sz((w->n_out + 31) / 32, (T + 63) / 64, 1) threadsPerThreadgroup:sz(64, 1, 1)];
    else [E dispatchThreadgroups:sz((w->n_out + 15) / 16, (T + 15) / 16, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    if (TP.on) {   // tile: flops, one token: weight bytes
        char l[64];
        snprintf(l, sizeof(l), "%s %s %ux%u", T == 1 ? "mv" : "mm", sg_ggml_type_name(w->l.type), w->n_in, w->n_out);
        tp(l, T == 1 ? (double)w->stride : 2.0 * w->n_in * w->n_out * T);
    }
}
// Matrices of the same x that lie one after the other in VRAM are one matrix for a single token.
static bool joins(const gx_w *a, const gx_w *b, uint32_t T) {
    return T == 1 && merges(MG_JOIN) && a->on && b->on && a->l.type == b->l.type && a->n_in == b->n_in && a->n_exp <= 1 && b->n_exp <= 1 && a->had == b->had && a->grouped == b->grouped &&
           a->r.buf == b->r.buf && b->r.off == a->r.off + (uint64_t)a->l.row_bytes * a->n_out;
}
// x times n of them, their results one after the other in y
static void mm_joined(const gx_w *const *m, int n, id<MTLBuffer> x, NSUInteger xo, uint32_t xs, id<MTLBuffer> y) {
    gx_w w = *m[0];
    for (int i = 1; i < n; i++) { w.n_out += m[i]->n_out; w.stride += m[i]->stride; }
    mm(&w, x, xo, xs, y, 0, w.n_out, 1);
}
// a and b, joined if they can be; xs: floats from one row of x to the next
static bool mm_two(const gx_w *a, const gx_w *b, id<MTLBuffer> x, NSUInteger xo, uint32_t xs, id<MTLBuffer> y, uint32_t T) {
    if (!joins(a, b, T)) return false;
    mm_joined((const gx_w *const[]){ a, b }, 2, x, xo, xs, y);
    return true;
}
#define MM_JOINED(y, ...) mm_joined((const gx_w *const[]){ __VA_ARGS__ }, (int)(sizeof((const gx_w *const[]){ __VA_ARGS__ }) / sizeof(gx_w *)), S.nrm, 0, nst(), y)
static void rmsw_to(id<MTLBuffer> x, gx_ref w, uint32_t wrows, id<MTLBuffer> y, uint32_t n, uint32_t ys, uint32_t rows, const gx_w *to) {
    if (y == S.nrm) had_key = -1;
    const gx_rms_args a = { n, n, ys, w.buf != nil ? wrows : 0, M.eps };
    const bool pk = rows <= 8 && wrows == 1 && w.buf != nil && packs(MG_NORM, to, y, n, rows);
    [E setComputePipelineState:P(P_RMS, pk)];
    if (pk) [E setBuffer:S.pack offset:0 atIndex:10];
    [E setBuffer:x offset:x == S.x ? G_xo : 0 atIndex:0]; [E setBuffer:w.buf ? w.buf : x offset:w.off atIndex:1];
    [E setBuffer:y offset:0 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    [E dispatchThreadgroups:sz(rows, 1, 1) threadsPerThreadgroup:row_group(a.n, rows)];
    tp("rms", 0);
}
static void rmsw(id<MTLBuffer> x, gx_ref w, uint32_t wrows, id<MTLBuffer> y, uint32_t n, uint32_t ys, uint32_t rows) { rmsw_to(x, w, wrows, y, n, ys, rows, NULL); }
static void rms(id<MTLBuffer> x, gx_ref w, id<MTLBuffer> y, uint32_t n, uint32_t rows) { rmsw(x, w, 1, y, n, n, rows); }
static void ew(int op, id<MTLBuffer> a, NSUInteger ao, uint32_t as, id<MTLBuffer> b, NSUInteger bo, uint32_t bs,
               id<MTLBuffer> y, uint32_t ys, uint32_t n, uint32_t T, float s) {
    const gx_ew_args p = { n, as, bs, ys, (uint32_t)op, s };
    [E setComputePipelineState:P(P_EW, 0)];
    [E setBuffer:a offset:ao * 4 atIndex:0]; [E setBuffer:b offset:bo * 4 atIndex:1];
    [E setBuffer:y offset:0 atIndex:2]; [E setBytes:&p length:sizeof(p) atIndex:3];
    grid(n / 4, T);
    { static const char *const l[] = { "add", "silu mul", "gelu mul", "mul", "relu2", "gate", "scale", "silu", "add silu" }; tp(op < 9 ? l[op] : "ew", 0); }
}
// ew for an activation whose result only w reads
static void ewp(int op, id<MTLBuffer> a, NSUInteger ao, id<MTLBuffer> b, NSUInteger bo, id<MTLBuffer> y, uint32_t s, uint32_t n, uint32_t T, const gx_w *w) {
    if (T > 8 || (op != EW_SILU_MUL && op != EW_GELU_MUL && op != EW_RELU2 && op != EW_RELU2_16) || !packs(MG_ACT, w, y, n, T)) { ew(op, a, ao, s, b, bo, s, y, s, n, T, 0); return; }
    const gx_ew_args p = { n, s, s, s, (uint32_t)op, 0 };
    [E setComputePipelineState:P(P_EWP, 0)];
    [E setBuffer:a offset:ao * 4 atIndex:0]; [E setBuffer:b offset:bo * 4 atIndex:1]; [E setBytes:&p length:sizeof(p) atIndex:3];
    [E setBuffer:S.pack offset:0 atIndex:4];
    [E dispatchThreadgroups:sz((n + 127) / 128, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    { static const char *const l[] = { "add", "silu mul", "gelu mul", "mul", "relu2", "gate", "scale", "silu", "add silu" }; tp(op < 9 ? l[op] : "ew", 0); }
}
static void qk(id<MTLBuffer> x, uint32_t xh, uint32_t xs, gx_ref w, gx_ref y, uint32_t yh, uint32_t ys, uint32_t heads,
               const gx_layer *L, uint32_t pos0, uint32_t T, int norm, bool rope, bool half_out, uint32_t rows) {
    const gx_qk_args a = { L->hd, xh, xs, yh, ys, pos0, (uint32_t)norm, rope ? L->rot : 0, half_out, M.eps, M.mscale, rows, 0, 0, 0 };
    [E setComputePipelineState:P(P_QK, (half_out && L->q8) | (G_see ? 2u : 0))];
    if (G_see) [E setBuffer:G_pos offset:0 atIndex:5];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w.buf ? w.buf : x offset:w.buf ? w.off : 0 atIndex:1];
    [E setBuffer:G_inv[L->freq] offset:0 atIndex:2]; [E setBuffer:y.buf offset:y.off atIndex:3];
    [E setBytes:&a length:sizeof(a) atIndex:4];
    [E dispatchThreadgroups:sz(heads, T, 1) threadsPerThreadgroup:row_group(L->hd > 64 ? 2 * L->hd : 128, T)];
    tp("qk", 0);
}

// GX_DEBUG=1: stop the encoder, run what is queued and print a buffer's stats
static void probe(const char *what, id<MTLBuffer> b, NSUInteger n) {
    static int on = -1;
    if (on < 0) on = getenv("GX_DEBUG") != NULL;
    if (!on) return;
    [E endEncoding];
    id<MTLBuffer> s = [G_dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> bl = [G_cb blitCommandEncoder];
    [bl copyFromBuffer:b sourceOffset:0 toBuffer:s destinationOffset:0 size:n * 4];
    [bl endEncoding]; [G_cb commit]; [G_cb waitUntilCompleted];
    const float *f = s.contents;
    double q = 0, m = 0; size_t bad = 0;
    for (NSUInteger i = 0; i < n; i++) { if (!isfinite(f[i])) { bad++; continue; } q += (double)f[i] * f[i]; m = fmax(m, fabsf(f[i])); }
    fprintf(stderr, "%-12s rms %.5g max %.5g bad %zu | %.5g %.5g %.5g %.5g\n", what, sqrt(q / n), m, bad, f[0], f[1], f[2], f[3]);
    G_cb = [G_q commandBuffer];
    E = [G_cb computeCommandEncoder];
}

// S.f, first normed if it has weights: f, plus S.side by g, the sum by p; then S.x = (S.x + it) * scale; S.nrm = norm(S.x)
static void addrms_after(gx_ref f, gx_ref g, gx_ref p, gx_ref w, float scale, uint32_t T, const gx_w *to) {
    const uint32_t n = M.n_embd, how = (f.buf != nil ? 1 : 0) | (g.buf != nil ? 2 : 0) | (p.buf != nil ? 4 : 0);
    const gx_rms_args a = { n, n, nst(), how, M.eps };
    had_key = -1;
    const bool pk = T <= 8 && packs(MG_NORM, to, S.nrm, n, T);
    [E setComputePipelineState:P(how ? P_ADDRMS_AFTER : P_ADDRMS, pk)];
    if (pk) [E setBuffer:S.pack offset:0 atIndex:10];
    [E setBuffer:S.x offset:G_xo atIndex:0]; [E setBuffer:w.buf offset:w.off atIndex:1]; [E setBuffer:S.nrm offset:0 atIndex:2];
    [E setBytes:&a length:sizeof(a) atIndex:3]; [E setBuffer:S.f offset:0 atIndex:4]; [E setBytes:&scale length:4 atIndex:5];
    if (how) {
        [E setBuffer:(how & 2 ? S.side : S.f) offset:0 atIndex:6];
        [E setBuffer:(how & 1 ? f : w).buf offset:(how & 1 ? f : w).off atIndex:7];
        [E setBuffer:(how & 2 ? g : w).buf offset:(how & 2 ? g : w).off atIndex:8];
        [E setBuffer:(how & 4 ? p : w).buf offset:(how & 4 ? p : w).off atIndex:9];
    }
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:row_group(a.n, T)];
    tp("add + norm", 0);
}
static void addrms(gx_ref w, float scale, uint32_t T, const gx_w *to) { addrms_after((gx_ref){ 0 }, (gx_ref){ 0 }, (gx_ref){ 0 }, w, scale, T, to); }
// who reads S.nrm first, in the mixer or in the feed-forward part of a layer
static const gx_w *first_mix(const gx_layer *L) { return L->mix == MIX_ATTN ? &L->q : L->mix == MIX_CONV ? &L->in_proj : L->mix == MIX_GDN ? &L->qkv : L->mix == MIX_MAMBA2 ? &L->q : NULL; }
static const gx_w *first_ffn(const gx_layer *L) { return L->beside ? &L->sh_up : L->moe ? (mvd_of(L->route.l.type, MVD_1) != nil ? &L->route : L->gate.on ? &L->gate : &L->up) : L->gate.on ? &L->gate : &L->up; }

#define GX_SKIM 8u   // tokens written to see where they look
static struct { bool on; uint32_t step; id<MTLBuffer> q[GX_SKIM]; } G_skim;   // q: the queries of every layer
static NSUInteger skim_row(void) { NSUInteger r = 0; for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].mix == MIX_ATTN && (NSUInteger)M.L[il].nh * M.L[il].hd > r) r = (NSUInteger)M.L[il].nh * M.L[il].hd; return r * 4; }
static int blk_of(uint32_t hd) { return hd == 64 ? P_BLK64 : hd == 128 ? P_BLK : hd == 256 ? P_BLK256 : P_BLK512; }
// S.d (queries) and the K/V rows -> S.c. sink, rel: see GX_SINK and GX_REL in genx.metal; ss: floats from one token's sinks to the next.
static void attend(const gx_layer *L, uint32_t pos0, uint32_t T, gx_ref sink, uint32_t ss, id<MTLBuffer> rel) {
    const uint32_t hd = L->hd;
    // one thread per (head, key) pair (GX_PAIR=0: the first core); a single token's keys are cut into ranges to fill the GPU
    const uint32_t g = L->nh / L->nkv, keys = L->win && pos0 + T > L->win ? L->win : pos0 + T;
    const uint32_t most_q = hd >= 256 ? 8 : 16, ph = pair_heads(L);
    const bool up = pair_ok(L);
    static int one_ok = -1, cut = -1;   // GX_ONE=0: gx_pair_* for one token too; GX_CUT: up to so many tokens get ranges of the keys of their own
    if (one_ok < 0) one_ok = getenv("GX_ONE") == NULL || atoi(getenv("GX_ONE")) != 0;
    if (cut < 0) cut = getenv("GX_CUT") == NULL ? GX_SPEC : atoi(getenv("GX_CUT")) < (int)GX_SPEC ? atoi(getenv("GX_CUT")) : (int)GX_SPEC;
    const bool few_ = up && (T == 1 || (T <= (uint32_t)cut && keys > 64)), one = one_ok && few_ && !L->q8;
    const uint32_t gq = !one ? ph : hd == 256 ? 1 : g % 2 == 0 ? 2 : g == 3 && hd < 256 ? 3 : 1;   // query heads per group
    uint32_t segs = one ? (keys + 31) / 32 : few_ && keys > 64 ? (keys + 63) / 64 : 0;
    if (segs > GX_SEGS) segs = GX_SEGS;
    // consecutive tokens share a group and the keys it stages
    static int most = -1;
    if (most < 0) most = getenv("GX_BATCH") ? atoi(getenv("GX_BATCH")) : 16;
    uint32_t batch = up && T > 1 ? most_q / gq : 1;
    if (batch > (uint32_t)most) batch = (uint32_t)most;
    if (batch < 1 || segs) batch = 1;
    const gx_attn_args a = { hd, L->nh, L->nkv, pos0, L->win, M.attn_scale ? M.attn_scale : 1.0f / sqrtf((float)hd), segs, L->rows, batch, T, gq, ss };
    const uint32_t kind = L->q8 | (sink.buf ? 2u : 0) | (rel ? 4u : 0);
    static int blk = -1;   // GX_BLOCK=0: tiles use the pair kernels too; =n: only tiles of n tokens and more use blocks
    if (blk < 0) blk = getenv("GX_BLOCK") == NULL ? 8 : atoi(getenv("GX_BLOCK"));
    const bool block = blk && up && !segs && T > 1 && T >= (uint32_t)blk;
    if (block && G_dot != nil && T >= SG_DA_T) {   // G_dot: the 8-bit path is on, S.dw and S.dx are there
        const sg_dattn_args d = { hd, L->nh, L->nkv, pos0, L->win, a.scale, L->rows, T, ss };
        const uint32_t how = (kind & 7) | (G_both ? SG_DA_BOTH : 0);
        if (sg_dattn_keys(&d) <= S.dw.length && sg_dattn_queries(&d) <= S.dx.length && sg_dattn_open(G_dev, G_q, hd, how)) {
            sg_dattn_encode(E, &d, how, (sg_dattn_io){ S.d, L->kc.buf, L->vc.buf, S.c, sink.buf, rel, S.dw, S.dx, L->kc.off, L->vc.off, sink.off });
            G_dx.x = NULL;
            tp("attention", 0);
            return;
        }
    }
    if (one) [E setComputePipelineState:P(hd == 64 ? P_ONE64 : hd == 128 ? P_ONE128 : hd == 256 ? P_ONE256 : P_ONE512, (kind & 4) | gq << 3)];
    else [E setComputePipelineState:P(block ? blk_of(hd) : up ? (hd == 64 ? P_PA64 : hd == 128 ? P_PA128 : hd == 256 ? P_PA256 : P_PA512)
                                    : hd == 64 ? P_AT64 : hd == 128 ? P_AT128 : hd == 256 ? P_AT256 : P_AT512, kind | (G_both ? 8u : 0))];
    if (G_both && !block) die("pictures", "this model's attention cannot run them");
    [E setBuffer:S.d offset:0 atIndex:0]; [E setBuffer:L->kc.buf offset:L->kc.off atIndex:1]; [E setBuffer:L->vc.buf offset:L->vc.off atIndex:2];
    [E setBuffer:(segs ? S.part : S.c) offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4];
    if (sink.buf) [E setBuffer:sink.buf offset:sink.off atIndex:5];
    if (rel) [E setBuffer:rel offset:0 atIndex:6];
    if (block) [E dispatchThreadgroups:sz(L->nh, (T + 31) / 32, 1) threadsPerThreadgroup:sz(128, 1, 1)];
    else [E dispatchThreadgroups:sz(up ? L->nh / gq : L->nkv, segs ? segs * T : (T + batch - 1) / batch, 1) threadsPerThreadgroup:sz(32 * (one ? 1 : up ? gq * batch : g), 1, 1)];
    if (segs) {
        tp("attention", 0);
        [E setComputePipelineState:P(P_MERGE, kind & 2)];
        [E setBuffer:S.part offset:0 atIndex:0]; [E setBuffer:S.c offset:0 atIndex:1]; [E setBytes:&a length:sizeof(a) atIndex:2];
        [E dispatchThreads:sz(hd / 4, L->nh * T, 1) threadsPerThreadgroup:sz(hd / 4, 128 * 4 / hd, 1)];
    }
    tp(segs ? "attention merge" : "attention", 0);
}
static void lnorm(id<MTLBuffer> x, uint32_t xs, gx_ref w, gx_ref y, uint32_t ys, uint32_t n, uint32_t T, bool half_out) {
    const gx_lnorm_args a = { n, xs, ys, half_out, 1e-6f };
    [E setComputePipelineState:P(P_LNORM, 0)];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w.buf offset:w.off atIndex:1]; [E setBuffer:y.buf offset:y.off atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("layer norm", 0);
}
// Mistral 5: past M.ix_top tokens each token attends to the M.ix_top keys with the best scores
// of a small index (4 heads of 128, keys in L->ix). S.d: queries, S.nrm: the layer's input -> S.c.
static void attend_top(const gx_layer *L, uint32_t pos0, uint32_t T) {
    const uint32_t n = M.n_embd, top = M.ix_top;
    lnorm(S.nrm, nst(), L->ixqn, (gx_ref){ S.b, 0 }, n, n, T, false);
    mm(&L->ixq, S.b, 0, n, S.a, 0, L->ixq.n_out, T);
    mm(&L->ixp, S.nrm, 0, nst(), S.e, 0, 4, T);
    for (uint32_t t = 0; t < T; t += GX_IXT) {
        const uint32_t Tc = T - t < GX_IXT ? T - t : GX_IXT, p0 = pos0 + t, all = p0 + Tc;
        const gx_ix_args a = { Tc, all, p0, top, L->ixq.n_out, 0, 1.0f / sqrtf(4.0f * GX_IXK) };
        const gx_sel_args b = { Tc, p0, top, 1.0f / sqrtf((float)L->hd) };
        [E setComputePipelineState:P(P_IXS, 0)];
        [E setBuffer:S.a offset:(NSUInteger)t * a.qs * 4 atIndex:0]; [E setBuffer:L->ix.buf offset:L->ix.off atIndex:1]; [E setBuffer:S.e offset:(NSUInteger)t * 16 atIndex:2];
        [E setBuffer:S.ixs offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4];
        [E dispatchThreadgroups:sz((all + 63) / 64, (Tc + 7) / 8, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        tp("index scores", 0);
        [E setComputePipelineState:P(P_IXT, 0)];
        [E setBuffer:S.ixs offset:0 atIndex:0]; [E setBuffer:S.ixi offset:0 atIndex:1]; [E setBytes:&a length:sizeof(a) atIndex:4];
        [E dispatchThreadgroups:sz(Tc, 1, 1) threadsPerThreadgroup:sz(256, 1, 1)];
        tp("index top", 0);
        [E setComputePipelineState:P(P_SELD, L->q8)];
        [E setBuffer:S.d offset:(NSUInteger)t * L->nh * L->hd * 4 atIndex:0]; [E setBuffer:L->kc.buf offset:L->kc.off atIndex:1]; [E setBuffer:S.ixi offset:0 atIndex:2];
        [E setBuffer:S.ixw offset:0 atIndex:3]; [E setBytes:&b length:sizeof(b) atIndex:4];
        [E dispatchThreadgroups:sz((top + 63) / 64, Tc, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        [E setComputePipelineState:P(P_SELS, 0)];
        [E dispatchThreadgroups:sz(4, Tc, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        [E setComputePipelineState:P(P_SELV, L->q8)];
        [E setBuffer:L->vc.buf offset:L->vc.off atIndex:1]; [E setBuffer:S.c offset:(NSUInteger)t * L->nh * L->hd * 4 atIndex:5];
        [E dispatchThreadgroups:sz(L->hd / 4, Tc, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        tp("attention, chosen keys", 0);
    }
}
// each mixer reads S.nrm and leaves its output in S.f
static void mix_attn(const gx_layer *L, uint32_t pos0, uint32_t T) {
    const uint32_t n = M.n_embd, hd = L->hd, qd = L->nh * hd, kd = L->nkv * hd, qs = L->q.n_out;
    const gx_ref none = { nil, 0 };
    const bool one = merges(MG_QKV) && !L->qkv_bias && !M.qk_full && L->v.on && joins(&L->q, &L->k, T) && joins(&L->k, &L->v, T);   // S.a = [q | k | v]
    if (one) MM_JOINED(S.a, &L->q, &L->k, &L->v);
    else {
        mm(&L->q, S.nrm, 0, nst(), S.a, 0, qs, T);
        SAME; mm(&L->k, S.nrm, 0, nst(), S.b, 0, kd, T);
        if (L->v.on) SAME, mm(&L->v, S.nrm, 0, nst(), S.c, 0, kd, T);
    }
    if (L->qkv_bias) {
        ew(EW_ADD, S.a, 0, qs, L->qb.buf, L->qb.off / 4, 0, S.a, qs, qs, T, 0);
        ew(EW_ADD, S.b, 0, kd, L->kb.buf, L->kb.off / 4, 0, S.b, kd, kd, T, 0); ew(EW_ADD, S.c, 0, kd, L->vb.buf, L->vb.off / 4, 0, S.c, kd, kd, T, 0);
    }
    if (M.qk_full) { rms(S.a, L->qn, S.a, qd, T); rms(S.b, L->kn, S.b, kd, T); }
    const int norm = L->has_qkn && !M.qk_full;
    const gx_ref qo = { S.d, 0 }, ko = L->kc, vo = L->vc;
    if (merges(MG_QKV)) {
        const gx_qk_args a[3] = { { hd, M.q_gate ? 2 * hd : hd, qs, hd, qd, pos0, (uint32_t)norm, L->rot, 0, M.eps, M.mscale, 0, 0, 0, 0 },
                                  { hd, hd, kd, hd, kd, pos0, (uint32_t)norm, L->rot, 1, M.eps, M.mscale, L->rows, 0, 0, 0 },
                                  { hd, hd, kd, hd, kd, pos0, M.v_norm ? 2 : 0, 0, 1, M.eps, M.mscale, L->rows, 0, 0, 0 } };
        const uint32_t heads[2] = { L->nh, L->nkv };
        const gx_ref in[9] = { { S.a, 0 }, { one ? S.a : S.b, one ? qs * 4ull : 0 }, { one ? S.a : L->v.on ? S.c : S.b, one ? (qs + kd) * 4ull : 0 }, L->qn.buf ? L->qn : qo, L->kn.buf ? L->kn : qo, { G_inv[L->freq], 0 }, qo, ko, vo };
        [E setComputePipelineState:P(P_QK3, L->q8 | (G_see ? 2u : 0))];
        if (G_see) [E setBuffer:G_pos offset:0 atIndex:11];
        for (NSUInteger i = 0; i < 9; i++) [E setBuffer:in[i].buf offset:in[i].off atIndex:i];
        [E setBytes:a length:sizeof(a) atIndex:9]; [E setBytes:heads length:sizeof(heads) atIndex:10];
        [E dispatchThreadgroups:sz(L->nh + 2 * L->nkv, T, 1) threadsPerThreadgroup:row_group(L->hd > 64 ? 2 * L->hd : 128, T)];   // a float a thread, half a head at once
        tp("qk", 0);
    } else {
        qk(S.a, M.q_gate ? 2 * hd : hd, qs, L->qn, qo, hd, qd, L->nh, L, pos0, T, norm, true, false, 0);
        qk(S.b, hd, kd, L->kn, ko, hd, kd, L->nkv, L, pos0, T, norm, true, true, L->rows);
        qk(L->v.on ? S.c : S.b, hd, kd, none, vo, hd, kd, L->nkv, L, pos0, T, M.v_norm ? 2 : 0, false, true, L->rows);
    }
    if (G_skim.on && T == 1) {
        const gx_ew_args p = { qd, qd, qd, qd, EW_SCALE, 1 };
        [E setComputePipelineState:P(P_EW, 0)];
        [E setBuffer:S.d offset:0 atIndex:0]; [E setBuffer:S.d offset:0 atIndex:1];
        [E setBuffer:G_skim.q[G_skim.step] offset:(NSUInteger)(L - M.L) * skim_row() atIndex:2]; [E setBytes:&p length:sizeof(p) atIndex:3];
        grid(qd / 4, 1);
    }
    if (L->ixk.on) {
        mm(&L->ixk, S.nrm, 0, nst(), S.a, 0, GX_IXK, T);
        lnorm(S.a, GX_IXK, L->ixkn, (gx_ref){ L->ix.buf, L->ix.off + (NSUInteger)pos0 * GX_IXK * 2 }, GX_IXK, GX_IXK, T, true);
    }
    if (L->ixk.on && pos0 + T > M.ix_top) attend_top(L, pos0, T);
    else attend(L, pos0, T, L->sink, 0, nil);
    if (M.q_gate) {   // gate values sit behind each head's query
        ew(EW_GATE, S.c, 0, hd, S.a, hd, 2 * hd, S.c, hd, hd, T * L->nh, 0);
    }
    mm(&L->o, S.c, 0, qd, S.f, 0, n, T);
    if (L->qkv_bias) ew(EW_ADD, S.f, 0, n, L->ob.buf, L->ob.off / 4, 0, S.f, n, n, T, 0);
}
static void conv(id<MTLBuffer> x, NSUInteger xo, uint32_t xs, const gx_layer *L, id<MTLBuffer> y, uint32_t ch, uint32_t k, uint32_t T) {
    const uint32_t dil = 1;
    [E setComputePipelineState:P(P_CONV, 0)];
    [E setBuffer:x offset:xo * 4 atIndex:0]; [E setBuffer:L->conv_w.buf offset:L->conv_w.off atIndex:1];
    [E setBuffer:L->conv_state.buf offset:0 atIndex:2]; [E setBuffer:y offset:0 atIndex:3];
    [E setBytes:&ch length:4 atIndex:4]; [E setBytes:&k length:4 atIndex:5]; [E setBytes:&T length:4 atIndex:6];
    [E setBytes:&xs length:4 atIndex:7]; [E setBytes:&ch length:4 atIndex:8]; [E setBytes:&dil length:4 atIndex:9];
    [E setBuffer:L->conv_state.buf offset:0 atIndex:10];   // the new history replaces the old
    grid(ch, 1);
    tp("conv", 0);
}
static void mix_conv(const gx_layer *L, uint32_t T) {   // in_proj -> b, c, x; out_proj(c * conv(b * x))
    const uint32_t n = M.n_embd;
    mm(&L->in_proj, S.nrm, 0, nst(), S.a, 0, 3 * n, T);
    ew(EW_MUL, S.a, 0, 3 * n, S.a, 2 * n, 3 * n, S.b, n, n, T, 0);
    conv(S.b, 0, n, L, S.c, n, 3, T);
    ew(EW_MUL, S.a, n, 3 * n, S.c, 0, n, S.b, n, n, T, 0);
    mm(&L->o, S.b, 0, n, S.f, 0, n, T);
}
// the two recurrent kernels of a step; with T = 0 they only take in the accepted rows of the last one
static void conv_redo(const gx_layer *L, uint32_t T) {
    const uint32_t cd = L->qkv.n_out, head = M.s_head, nv = M.s_nv, il = (uint32_t)(L - M.L), u = G_sp.cur;
    const gx_redo_args a = { head, M.s_nk, nv, T, G_sp.keep, cd, 2 * nv, nv * head, 1.0f / sqrtf((float)head) };
    id<MTLBuffer> c = G_sp.c[il][u];
    id<MTLBuffer> x = G_sp.x[il][u];
    [E setComputePipelineState:P(P_CONVX, 0)];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:L->conv_w.buf offset:L->conv_w.off atIndex:1]; [E setBuffer:L->conv_state.buf offset:0 atIndex:2];
    [E setBuffer:G_sp.x[il][u ^ 1] offset:0 atIndex:3]; [E setBuffer:c offset:0 atIndex:4]; [E setBytes:&a length:sizeof(a) atIndex:5];
    grid(cd, 1);
    tp("conv", 0);
}
static void scan_redo(const gx_layer *L, uint32_t T) {
    const uint32_t cd = L->qkv.n_out, head = M.s_head, nv = M.s_nv, il = (uint32_t)(L - M.L), u = G_sp.cur;
    const gx_redo_args a = { head, M.s_nk, nv, T, G_sp.keep, cd, 2 * nv, nv * head, 1.0f / sqrtf((float)head) };
    id<MTLBuffer> c = G_sp.c[il][u];
    id<MTLBuffer> g = G_sp.g[il][u];
    [E setComputePipelineState:P(P_GDNX, 0)];
    [E setBuffer:L->ssm_state.buf offset:0 atIndex:0]; [E setBuffer:c offset:0 atIndex:1]; [E setBuffer:g offset:0 atIndex:2];
    [E setBuffer:G_sp.c[il][u ^ 1] offset:0 atIndex:3]; [E setBuffer:G_sp.g[il][u ^ 1] offset:0 atIndex:4];
    [E setBuffer:S.a offset:0 atIndex:5]; [E setBytes:&a length:sizeof(a) atIndex:6];
    [E dispatchThreadgroups:sz(nv * 32, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("gdn", 0);
}
static void gdn_redo(const gx_layer *L, uint32_t T) { conv_redo(L, T); scan_redo(L, T); }
// mix_gdn for a step that may be taken back
static void mix_gdn_step(const gx_layer *L, uint32_t T) {
    const uint32_t n = M.n_embd, cd = L->qkv.n_out, head = M.s_head, nv = M.s_nv, nk = M.s_nk, vd = nv * head, il = (uint32_t)(L - M.L), u = G_sp.cur;
    id<MTLBuffer> x = G_sp.x[il][u], c = G_sp.c[il][u], g = G_sp.g[il][u];
    mm(&L->qkv, S.nrm, 0, nst(), x, 0, cd, T);
    SAME; mm(&L->z, S.nrm, 0, nst(), S.b, 0, vd, T);
    SAME; mm(&L->beta, S.nrm, 0, nst(), S.d, 0, 2 * nv, T);
    SAME; mm(&L->alpha, S.nrm, 0, nst(), S.d, nv, 2 * nv, T);
    [E setComputePipelineState:P(P_GDN_GATES, 0)];
    [E setBuffer:S.d offset:0 atIndex:0]; [E setBuffer:L->dt.buf offset:L->dt.off atIndex:1];
    [E setBuffer:L->a.buf offset:L->a.off atIndex:2]; [E setBuffer:g offset:0 atIndex:3];
    [E setBytes:&nv length:4 atIndex:4];
    grid(nv, T);
    tp("gdn gates", 0);
    conv_redo(L, T);
    ew(EW_SILU, c, 0, cd, c, 0, cd, c, cd, cd, T, 0);
    [E setComputePipelineState:P(P_L2N, 0)];
    [E setBuffer:c offset:0 atIndex:0]; [E setBytes:&head length:4 atIndex:1];
    [E setBytes:&M.eps length:4 atIndex:2]; [E setBytes:&cd length:4 atIndex:3];
    [E dispatchThreadgroups:sz(2 * nk, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    scan_redo(L, T);
    rms(S.a, L->ssm_norm, S.a, head, T * nv);
    ew(EW_SILU_MUL, S.b, 0, vd, S.a, 0, vd, S.a, vd, vd, T, 0);
    mm(&L->o, S.a, 0, vd, S.f, 0, n, T);
}
static void mix_gdn(const gx_layer *L, uint32_t T) {
    if (G_sp.step) { mix_gdn_step(L, T); return; }
    const uint32_t n = M.n_embd, cd = L->qkv.n_out, head = M.s_head, nv = M.s_nv, nk = M.s_nk, kd = nk * head, vd = nv * head;
    const NSUInteger beta = 0, decay = (NSUInteger)M.slice * nv * 4;
    const bool jz = joins(&L->qkv, &L->z, T);   // S.a = [q k v | z], its first part is free again after the convolution
    const gx_ref z = { jz ? S.a : S.b, jz ? cd * 4ull : 0 };
    if (jz) MM_JOINED(S.a, &L->qkv, &L->z);
    else { mm(&L->qkv, S.nrm, 0, nst(), S.a, 0, cd, T); SAME; mm(&L->z, S.nrm, 0, nst(), S.b, 0, vd, T); }
    if (joins(&L->beta, &L->alpha, T)) { SAME; MM_JOINED(S.d, &L->beta, &L->alpha); }
    else { SAME; mm(&L->beta, S.nrm, 0, nst(), S.d, 0, 2 * nv, T); SAME; mm(&L->alpha, S.nrm, 0, nst(), S.d, nv, 2 * nv, T); }
    const gx_pre_args pa = { head, nk, nv, M.eps };
    const bool one = T == 1 && head <= 256 && head % 32 == 0;
    if (one && merges(MG_PRE)) {
        [E setComputePipelineState:P(P_GPRE, 0)];
        [E setBuffer:S.a offset:0 atIndex:0]; [E setBuffer:L->conv_w.buf offset:L->conv_w.off atIndex:1]; [E setBuffer:L->conv_state.buf offset:0 atIndex:2];
        [E setBuffer:S.c offset:0 atIndex:3]; [E setBytes:&pa length:sizeof(pa) atIndex:4]; [E setBuffer:S.d offset:0 atIndex:5];
        [E setBuffer:L->dt.buf offset:L->dt.off atIndex:6]; [E setBuffer:L->a.buf offset:L->a.off atIndex:7];
        [E setBuffer:S.e offset:decay atIndex:8]; [E setBuffer:S.e offset:beta atIndex:9];
        [E dispatchThreadgroups:sz(2 * nk + nv + 1, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        tp("gdn before", 0);
    } else {
    [E setComputePipelineState:P(P_GATES, 0)];
    [E setBuffer:S.d offset:0 atIndex:0]; [E setBuffer:L->dt.buf offset:L->dt.off atIndex:1];
    [E setBuffer:L->a.buf offset:L->a.off atIndex:2]; [E setBuffer:S.e offset:decay atIndex:3];
    [E setBuffer:S.e offset:beta atIndex:4]; [E setBytes:&nv length:4 atIndex:5];
    grid(nv, T);
    tp("gdn gates", 0);
    conv(S.a, 0, cd, L, S.c, cd, 4, T);
    ew(EW_SILU, S.c, 0, cd, S.c, 0, cd, S.c, cd, cd, T, 0);
    [E setComputePipelineState:P(P_L2N, 0)];
    [E setBuffer:S.c offset:0 atIndex:0]; [E setBytes:&head length:4 atIndex:1];
    [E setBytes:&M.eps length:4 atIndex:2]; [E setBytes:&cd length:4 atIndex:3];
    [E dispatchThreadgroups:sz(2 * nk, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    }
    const struct { uint32_t head, n_k, n_v, T, k_stride, q_stride, v_stride, d_stride, o_stride; float scale; }
        ga = { head, nk, nv, T, cd, cd, cd, nv, vd, 1.0f / sqrtf((float)head) };
    const bool rowk = T > 1 && head == 128;
    [E setComputePipelineState:P(rowk ? P_GDNR : P_GDN, 0)];
    [E setBuffer:L->ssm_state.buf offset:0 atIndex:0]; [E setBuffer:S.c offset:(NSUInteger)kd * 4 atIndex:1];
    [E setBuffer:S.c offset:0 atIndex:2]; [E setBuffer:S.c offset:(NSUInteger)2 * kd * 4 atIndex:3];
    [E setBuffer:S.e offset:decay atIndex:4]; [E setBuffer:S.e offset:beta atIndex:5];
    [E setBuffer:S.a offset:0 atIndex:6]; [E setBytes:&ga length:sizeof(ga) atIndex:7];
    [E dispatchThreadgroups:sz(rowk ? nv * 16 : (nv * head + 7) / 8, 1, 1) threadsPerThreadgroup:sz(rowk ? 32 : 256, 1, 1)];
    tp("gdn", 0);
    if (one && packs(MG_POST, &L->o, S.a, vd, 1)) {
        [E setComputePipelineState:P(P_GPOST, 0)];
        [E setBuffer:S.a offset:0 atIndex:0]; [E setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:1]; [E setBuffer:z.buf offset:z.off atIndex:2];
        [E setBuffer:S.pack offset:0 atIndex:3]; [E setBytes:&pa length:sizeof(pa) atIndex:4];
        [E dispatchThreadgroups:sz(nv, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        tp("gdn after", 0);
        mm(&L->o, S.a, 0, vd, S.f, 0, n, T);
        return;
    }
    rms(S.a, L->ssm_norm, S.a, head, T * nv);
    ew(EW_SILU_MUL, z.buf, z.off / 4, vd, S.a, 0, vd, S.a, vd, vd, T, 0);
    mm(&L->o, S.a, 0, vd, S.f, 0, n, T);
}

// one token: convolution + bias + SiLU of cd channels of S.a, heads of 64 from channel first on get length 1
static void conv_silu(const gx_layer *L, uint32_t xo, uint32_t cd, uint32_t first, id<MTLBuffer> y) {
    const uint32_t pa[4] = { cd, first, L->conv_b.buf != nil };
    [E setComputePipelineState:P(P_DPRE, L->mix == MIX_GDP && M.gdp_k == 128)];
    [E setBuffer:S.a offset:(NSUInteger)xo * 4 atIndex:0]; [E setBuffer:L->conv_w.buf offset:L->conv_w.off atIndex:1]; [E setBuffer:L->conv_state.buf offset:0 atIndex:2];
    [E setBuffer:y offset:0 atIndex:3]; [E setBytes:pa length:sizeof(pa) atIndex:4]; [E setBuffer:pa[2] ? L->conv_b.buf : S.a offset:pa[2] ? L->conv_b.off : 0 atIndex:5];
    [E dispatchThreadgroups:sz(cd / 128, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("conv + silu", 0);
}
// one token: S.f = o * norm(x * SiLU(z)), a norm for each of the parts of x's n floats; false: nothing done
static bool silu_norm(const gx_layer *L, gx_ref z, id<MTLBuffer> x, uint32_t n, uint32_t parts) {
    if (n / parts % 128 || !packs(MG_POST, &L->o, x, n, 1)) return false;
    const gx_pre_args pa = { 0, parts, n / parts, M.eps };
    [E setComputePipelineState:P(P_DPOST, 0)];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:1]; [E setBuffer:z.buf offset:z.off atIndex:2];
    [E setBuffer:S.pack offset:0 atIndex:3]; [E setBytes:&pa length:sizeof(pa) atIndex:4];
    [E dispatchThreadgroups:sz(parts, 1, 1) threadsPerThreadgroup:row_group(n / parts, 1)];
    tp("silu + norm", 0);
    mm(&L->o, x, 0, n, S.f, 0, M.n_embd, 1);
    return true;
}
static void mix_mamba2(const gx_layer *L, uint32_t T) {   // in: [z | x B C | dt]
    const uint32_t n = M.n_embd, di = M.m_inner, nh = M.m_heads, ng = M.m_groups, cx = di + 2 * ng * 128, w = L->q.n_out;
    mm(&L->q, S.nrm, 0, nst(), S.a, 0, w, T);
    if (T == 1 && merges(MG_PRE) && cx % 128 == 0) conv_silu(L, di, cx, cx, S.b);
    else {
        conv(S.a, di, w, L, S.b, cx, 4, T);
        ew(EW_BIAS_SILU, S.b, 0, cx, L->conv_b.buf, L->conv_b.off / 4, 0, S.b, cx, cx, T, 0);
    }
    const gx_mamba_args a = { di / nh, nh / ng, T, cx, w, di, di, di + ng * 128 };
    [E setComputePipelineState:P(P_MAMBA, 0)];
    [E setBuffer:L->ssm_state.buf offset:0 atIndex:0]; [E setBuffer:S.b offset:0 atIndex:1];
    [E setBuffer:S.a offset:(NSUInteger)(di + cx) * 4 atIndex:2]; [E setBuffer:L->dt.buf offset:L->dt.off atIndex:3];
    [E setBuffer:L->a.buf offset:L->a.off atIndex:4]; [E setBuffer:L->d.buf offset:L->d.off atIndex:5];
    [E setBuffer:S.c offset:0 atIndex:6]; [E setBytes:&a length:sizeof(a) atIndex:7];
    [E dispatchThreadgroups:sz(di / 8, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("mamba2 scan", 0);
    if (T == 1 && silu_norm(L, (gx_ref){ S.a, 0 }, S.c, di, ng)) return;
    ew(EW_SILU_MUL, S.a, 0, w, S.c, 0, di, S.c, di, di, T, 0);
    rmsw(S.c, L->ssm_norm, ng, S.c, di / ng, di / ng, T * ng);
    mm(&L->o, S.c, 0, di, S.f, 0, n, T);
}

static void mix_gdp(const gx_layer *L, uint32_t T) {
    const uint32_t n = M.n_embd, m = M.house, hv = M.s_nv, hk = M.s_nk, vd = hv * M.gdp_v, kd = hk * M.gdp_k, cd = m * vd + (m + 1) * kd, gs = (m + 1) * hv, head = M.gdp_k;
    const float eps = 1e-6f;
    const bool jx = joins(&L->v, &L->k, T) && joins(&L->k, &L->q, T) && joins(&L->q, &L->z, T), jg = joins(&L->alpha, &L->beta, T), all = jx && jg && joins(&L->z, &L->alpha, T);
    const gx_ref z = { jx ? S.a : S.b, jx ? cd * 4ull : 0 }, ab = { all ? S.a : S.d, all ? (cd + vd) * 4ull : 0 };   // the output overwrites S.a[0, vd): free by then
    if (all) MM_JOINED(S.a, &L->v, &L->k, &L->q, &L->z, &L->alpha, &L->beta);
    else {
        if (jx) MM_JOINED(S.a, &L->v, &L->k, &L->q, &L->z);
        else {
            mm(&L->v, S.nrm, 0, nst(), S.a, 0, cd, T);
            SAME; mm(&L->k, S.nrm, 0, nst(), S.a, m * vd, cd, T);
            SAME; mm(&L->q, S.nrm, 0, nst(), S.a, m * (vd + kd), cd, T);
            SAME; mm(&L->z, S.nrm, 0, nst(), S.b, 0, vd, T);
        }
        SAME;
        if (jg) MM_JOINED(S.d, &L->alpha, &L->beta);
        else { mm(&L->alpha, S.nrm, 0, nst(), S.d, 0, gs, T); SAME; mm(&L->beta, S.nrm, 0, nst(), S.d, hv, gs, T); }
    }
    if (T == 1 && merges(MG_PRE) && m * vd % 128 == 0 && cd % 128 == 0) conv_silu(L, 0, cd, m * vd, S.c);
    else {
        conv(S.a, 0, cd, L, S.c, cd, 4, T);
        ew(EW_SILU, S.c, 0, cd, S.c, 0, cd, S.c, cd, cd, T, 0);
        [E setComputePipelineState:P(P_L2N, 0)];
        [E setBuffer:S.c offset:(NSUInteger)m * vd * 4 atIndex:0]; [E setBytes:&head length:4 atIndex:1];
        [E setBytes:&eps length:4 atIndex:2]; [E setBytes:&cd length:4 atIndex:3];
        [E dispatchThreadgroups:sz((m + 1) * hk, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    }
    const gx_gdp_args a = { hk, hv, m, T, cd, gs, vd };
    static int by_rows = -1;   // GX_GDP=0: tiles use the one-token kernel too
    if (by_rows < 0) by_rows = getenv("GX_GDP") == NULL || atoi(getenv("GX_GDP")) != 0;
    const bool wide = head == 128, rows = wide || (by_rows && T >= 32 && m <= 4);
    if (rows) {
        [E setComputePipelineState:P(P_GDPG, 0)];
        [E setBuffer:ab.buf offset:ab.off atIndex:2]; [E setBuffer:L->dt.buf offset:L->dt.off atIndex:3];
        [E setBuffer:L->a.buf offset:L->a.off atIndex:4]; [E setBytes:&a length:sizeof(a) atIndex:6];
        [E dispatchThreads:sz(gs, T, 1) threadsPerThreadgroup:sz(32, 2, 1)];
        tp("gdp gates", 0);
    }
    [E setComputePipelineState:P(wide ? P_GDPW : rows ? P_GDPR : P_GDP, wide ? m | (T == 1 ? 8 : 0) : rows ? m : 0)];
    [E setBuffer:L->ssm_state.buf offset:0 atIndex:0]; [E setBuffer:S.c offset:0 atIndex:1]; [E setBuffer:ab.buf offset:ab.off atIndex:2];
    [E setBuffer:L->dt.buf offset:L->dt.off atIndex:3]; [E setBuffer:L->a.buf offset:L->a.off atIndex:4];
    [E setBuffer:S.a offset:0 atIndex:5]; [E setBytes:&a length:sizeof(a) atIndex:6];
    [E dispatchThreadgroups:sz(wide ? hv * 8 : rows ? hv * 4 : hv, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("gdp", 0);
    if (T == 1 && silu_norm(L, z, S.a, vd, hk)) return;
    ew(EW_SILU_MUL, z.buf, z.off / 4, vd, S.a, 0, vd, S.a, vd, vd, T, 0);
    rmsw(S.a, L->ssm_norm, hk, S.a, vd / hk, vd / hk, T * hk);
    mm(&L->o, S.a, 0, vd, S.f, 0, n, T);
}
// add: S.x += S.f, gated by the layer from; to: S.nrm = the normed input of that layer, or of the output matrix
static void cnorm(const gx_layer *from, const gx_layer *to, bool norm, uint32_t T) {
    const uint32_t n = M.n_embd;
    const gx_ref none = { S.x, 0 }, w = to ? to->attn_norm : M.out_norm, b = to && to->cond ? to->norm_b : none, g = from && from->cond ? from->res_gate : none;
    const gx_cnorm_args a = { n, nst(), (from != NULL) | (from && from->cond ? 2u : 0) | (norm ? 4u : 0) | (to && to->cond ? 8u : 0), M.eps };
    const bool pk = norm && T <= 8 && !(to && to->cond) && packs(MG_NORM, !to ? &M.head : to->mix == MIX_GDP ? &to->v : to->mix == MIX_ATTN ? &to->q : &to->up, S.nrm, n, T);
    [E setComputePipelineState:P(P_CNORM, pk)];
    if (pk) [E setBuffer:S.pack offset:0 atIndex:7];
    [E setBuffer:S.x offset:0 atIndex:0]; [E setBuffer:S.f offset:0 atIndex:1]; [E setBuffer:g.buf offset:g.off atIndex:2];
    [E setBuffer:w.buf offset:w.off atIndex:3]; [E setBuffer:b.buf offset:b.off atIndex:4]; [E setBuffer:S.nrm offset:0 atIndex:5];
    [E setBytes:&a length:sizeof(a) atIndex:6];
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:row_group(a.n, T)];
    tp("add + norm", 0);
    if (!norm || !to || !to->cond) return;
    const uint32_t r = to->ad_down.n_out;
    mm(&to->ad_down, S.nrm, 0, nst(), S.a, 0, r, T);
    ew(EW_MUL, S.a, 0, r, to->ad_gate.buf, to->ad_gate.off / 4, 0, S.a, r, r, T, 0);
    mm(&to->ad_up, S.a, 0, r, S.b, 0, n, T);
    ew(EW_ADD, S.nrm, 0, nst(), S.b, 0, n, S.nrm, nst(), n, T, 0);
}
static void loop_op(uint32_t op, const gx_loopc *c, uint32_t T) {
    const gx_ref none = { S.x, 0 }, w = op == 1 ? c->w : op == 2 ? c->exit : none, b = op == 1 ? c->b : op == 2 ? M.st_bias : none, mix = op == 1 ? c->mix : none;
    const gx_loop_args a = { M.n_embd, op, M.eps };
    if (op == 2) mm(&M.st_up, S.in, 0, M.n_embd, S.f, 0, M.n_embd, T);
    [E setComputePipelineState:P(P_LOOP, 0)];
    [E setBuffer:S.x offset:0 atIndex:0]; [E setBuffer:S.st offset:0 atIndex:1]; [E setBuffer:S.h offset:0 atIndex:2];
    [E setBuffer:S.in offset:0 atIndex:3]; [E setBuffer:S.f offset:0 atIndex:4]; [E setBuffer:w.buf offset:w.off atIndex:5];
    [E setBuffer:b.buf offset:b.off atIndex:6]; [E setBuffer:mix.buf offset:mix.off atIndex:7]; [E setBytes:&a length:sizeof(a) atIndex:8];
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("loop", 0);
}

static void mlp(const gx_w *up, const gx_w *gate, const gx_w *down, uint32_t T) {
    const uint32_t n = M.n_embd, ff = up->n_out, fs = ff + pad();
    if (joins(up, gate, T)) { MM_JOINED(S.a, up, gate); ewp(M.act, S.a, ff, S.a, 0, S.a, fs, ff, T, down); }
    else {
        if (gate->on) mm(gate, S.nrm, 0, nst(), S.a, 0, fs, T);
        id<MTLBuffer> const u = gate->on ? S.b : S.a;
        SAME; mm(up, S.nrm, 0, nst(), u, 0, fs, T);
        ewp(M.act, S.a, 0, u, 0, S.a, fs, ff, T, down);
    }
    mm(down, S.a, 0, fs, S.f, 0, n, T);
}
static void ffn_dense(const gx_layer *L, uint32_t T) { mlp(&L->up, &L->gate, &L->down, T); }
// How a layer's experts are cut into batches that fit S.dw; false: its tiles stay in fp16.
static bool xdot_args(const gx_layer *L, uint32_t T, gx_xd_args *d) {
    *d = (gx_xd_args){ .least = UINT32_MAX };
    const gx_w *ws[2] = { &L->up, &L->down };
    if (G_dotx == nil || T < G_dot_min) return false;
    for (int k = 0; k < 2; k++) {
        const uint32_t in = ws[k]->n_in, out = ws[k]->n_out;
        const gx_dot_args a = dot_args(in, 0);
        if (in % 32 || in < 256 || out < 64) return false;
        const uint32_t per = (uint32_t)(S.dw.length / ((a.row + (NSUInteger)a.srow * 4) * sg_dot_rows(out)));
        if (per == 0) return false;
        d->per[k] = per < M.n_exp ? per : M.n_exp; d->batches[k] = (M.n_exp + d->per[k] - 1) / d->per[k];
        d->in32[k] = in / 32; d->out[k] = out;
    }
    if (L->gate.on && L->gate.n_out != L->up.n_out) return false;
    d->least = getenv("GX_DOTX_MIN") ? (uint32_t)atoi(getenv("GX_DOTX_MIN")) : 16;
    if (d->least == 0) d->least = 1;
    return true;
}
static uint32_t G_xs;
static void xdot(const gx_w *w, gx_ref sc, id<MTLBuffer> x, uint32_t rows, id<MTLBuffer> y, bool gather, int k, const gx_xd_args *p, bool same) {
    if (!same) G_dx.x = NULL;
    gx_dot_args d = dot_args(w->n_in, rows);
    d.gather = 2;
    dot_x(x, 0, gather ? G_xs : w->n_in, &d);
    const gx_mat_args a = margs(w, rows, 0, w->n_out, sc.buf ? 2u : 0);
    d.n_out = w->n_out; d.y_stride = w->n_out; d.gather = 2u | gather;
    const NSUInteger ws = (NSUInteger)d.row * sg_dot_rows(d.n_out) * p->per[k];
    NSUInteger xi = k ? p->batches[0] * 24ul : 0;
    for (uint32_t b = 0; b < p->batches[k]; b++, xi += 24) {
        d.pad = b * p->per[k];
        [E setComputePipelineState:P(P_DOTWX, w->l.type)];
        [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:S.dw offset:0 atIndex:1]; [E setBytes:&a length:sizeof(a) atIndex:2];
        [E setBytes:&d length:sizeof(d) atIndex:3]; [E setBuffer:S.dw offset:ws atIndex:4]; [E setBuffer:S.ex offset:0 atIndex:5]; [E setBytes:&w->stride length:8 atIndex:6];
        if (w->host) [E setBuffer:S.stage[w->place] offset:w->stage atIndex:7]; else [E setBuffer:w->r.buf offset:0 atIndex:7];
        [E setBuffer:w->at offset:0 atIndex:8]; [E setBuffer:sc.buf ? sc.buf : x offset:sc.off atIndex:9];
        [E dispatchThreadgroupsWithIndirectBuffer:S.xi indirectBufferOffset:xi threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [E setComputePipelineState:G_dotx];
        [E setBuffer:S.dw offset:0 atIndex:0]; [E setBuffer:S.dx offset:0 atIndex:1]; [E setBuffer:y offset:0 atIndex:2]; [E setBytes:&d length:sizeof(d) atIndex:3];
        [E setBuffer:S.dw offset:ws atIndex:4]; [E setBuffer:S.dx offset:(NSUInteger)d.row * sg_dot_rows(rows) atIndex:5];
        [E setBuffer:S.dt offset:0 atIndex:6]; [E setBuffer:S.tok offset:0 atIndex:7]; [E setBuffer:S.first offset:0 atIndex:8];
        [E dispatchThreadgroupsWithIndirectBuffer:S.xi indirectBufferOffset:xi + 12 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    if (TP.on) {
        char l[64];
        snprintf(l, sizeof(l), "dotx %s %ux%u", sg_ggml_type_name(w->l.type), w->n_in, w->n_out);
        tp(l, 2.0 * w->n_in * w->n_out * (gather ? rows * M.n_used : rows));
    }
}
static uint64_t G_bo_off = UINT64_MAX;   // set around xmul: the cold experts are in the small buffer (bounce)
static id<MTLBuffer> G_bo_rec, G_bo_at;
// One token, or one and its drafts: each chosen expert of each token is a product of its own,
// row i for S.moe_ids[i]. Few tokens share an expert, and gx_mvx reads RAM much faster than gx_mmx.
static uint32_t G_xs;   // floats from one gathered row to the next
static bool few(uint32_t T) { return T == 1 || G_sp.step; }
static uint64_t G_fetch1_cap = 0;   // bytes reserved at start of S.stage[STAGE_UP] for gx_fetch1
static void xmul(const gx_w *w, gx_ref sc, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t T, bool gather, NSUInteger ind) {
    const bool f = few(T);
    const uint32_t np = T * M.n_used;   // products when f
    const bool same = x_same || px_new;
    x_same = px_new = false;
    if (!same) G_px.x = NULL;
    id<MTLComputePipelineState> dot = f ? mvd_of(w->l.type, MVD_X) : nil;
    if (dot != nil && !mvd_pack(x, 0, gather && T > 1 ? G_xs : w->n_in, w->n_in, gather ? T : np, same)) dot = nil;
    static int fetch1_on = -1;
    if (fetch1_on < 0) fetch1_on = getenv("GX_FETCH1") == NULL || atoi(getenv("GX_FETCH1")) != 0;
    const uint64_t f1_need = (uint64_t)np * w->stride;
    const bool use_fetch1 = (T == 1) && fetch1_on && S.stage[STAGE_UP] != nil && (w->host != nil || G_bo_off != UINT64_MAX) &&
                            f1_need <= (G_fetch1_cap ? G_fetch1_cap : S.stage[STAGE_UP].length);
    const gx_mat_args a = margs(w, f ? M.n_used : T, gather ? G_xs : w->n_in, w->n_out,
                                gather | (sc.buf ? 2u : 0) | (use_fetch1 ? 4u : 0));   // gathered rows are S.nrm's
    if (use_fetch1) {
        [E setComputePipelineState:P(P_FETCH1, 0)];
        if (G_bo_off != UINT64_MAX) {
            [E setBuffer:G_bo_rec offset:G_bo_off atIndex:0];
            [E setBuffer:G_bo_at offset:0 atIndex:2];
        } else {
            [E setBuffer:w->host offset:0 atIndex:0];
            [E setBuffer:w->at offset:0 atIndex:2];
        }
        [E setBuffer:S.stage[STAGE_UP] offset:0 atIndex:1];
        [E setBuffer:S.moe_ids offset:0 atIndex:3];
        [E setBytes:&w->stride length:8 atIndex:4];
        [E dispatchThreadgroups:sz((w->stride + 16383) / 16384, np, 1) threadsPerThreadgroup:sz(64, 1, 1)];
        tp("fetch1 cold experts", 0);
    }
    [E setComputePipelineState:dot ? dot : P(f ? P_MVX : P_MMX, w->l.type)];
    [E setBuffer:w->r.buf offset:w->r.off atIndex:0]; [E setBuffer:dot ? S.pack : x offset:0 atIndex:1]; [E setBuffer:y offset:0 atIndex:2];
    [E setBytes:&a length:sizeof(a) atIndex:3]; [E setBytes:&w->stride length:8 atIndex:6];
    [E setBuffer:sc.buf ? sc.buf : x offset:sc.off atIndex:9];
    [E setBuffer:G_bo_off != UINT64_MAX ? G_bo_at : w->at offset:0 atIndex:8];
    if (use_fetch1) [E setBuffer:S.stage[STAGE_UP] offset:0 atIndex:7];
    else if (w->host && !f) [E setBuffer:S.stage[w->place] offset:w->stage atIndex:7];
    else if (G_bo_off != UINT64_MAX) [E setBuffer:G_bo_rec offset:G_bo_off atIndex:7];
    else [E setBuffer:w->host ? w->host : w->r.buf offset:0 atIndex:7];
    if (f) {
        [E setBuffer:S.moe_ids offset:0 atIndex:4]; [E setBuffer:w->ap ? w->ap : w->r.buf offset:w->apo atIndex:5];
        [E dispatchThreadgroups:sz((w->n_out + 3) / 4, np, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    } else {
        [E setBuffer:S.tiles offset:0 atIndex:4]; [E setBuffer:S.tok offset:0 atIndex:5];
        [E dispatchThreadgroupsWithIndirectBuffer:S.ind indirectBufferOffset:ind threadsPerThreadgroup:sz(64, 1, 1)];
    }
    if (TP.on) {
        char l[64];
        snprintf(l, sizeof(l), "%s %s %ux%u", dot ? "mvxd" : f ? "mvx" : "mmx", sg_ggml_type_name(w->l.type), w->n_in, w->n_out);
        tp(l, f ? (double)w->stride * np : 2.0 * w->n_in * w->n_out * T * M.n_used);
    }
}
// One submission can map about 5.75 GiB of RAM, and two that map different parts
// throw each other's out: 15 to 18 ms each time. When the experts in RAM are more
// than that, the layers with the most of them do without the mapping when one
// token is written, or one and its drafts: the GPU stops after the router, the CPU copies the few cold
// experts of the token into a small buffer, and the GPU goes on.
#define GX_MAPPED (5120ull << 20)
// Of a model whose experts are partly in the file every layer stops there, but as many pools as fit are
// mapped (map): the CPU then only reads the few experts from the file into their pool, and copies nothing.
static struct { bool set, on[GX_MAXL], map[GX_MAXL]; uint64_t v; uint32_t n, most, cold[GX_SPEC * 16]; id<MTLSharedEvent> ev; MTLSharedEventListener *ls; id<MTLBuffer> ids, at, rec; } G_bo;
static void bounce_open(void) {
    G_bo.set = true;
    uint64_t host = embd_host() ? M.embd.stride : 0, rec = 0, mapped = host;
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own == il) host += M.L[il].host_bytes;
    const char *v = getenv("GX_BOUNCE");   // layers, for tests
    uint32_t want = v ? (uint32_t)atoi(v) : UINT32_MAX;
    if (M.disk) want = UINT32_MAX;
    while (want ? (M.disk || v || host > GX_MAPPED) : false) {
        int b = -1;
        for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own == il && !G_bo.on[il] && M.L[il].host_bytes && (b < 0 || M.L[il].host_bytes > M.L[b].host_bytes)) b = (int)il;
        if (b < 0) break;
        const gx_layer *L = &M.L[b];
        const uint64_t one = ((L->up.stride + 255) & ~255ull) + ((L->down.stride + 255) & ~255ull) + (L->gate.on ? (L->gate.stride + 255) & ~255ull : 0);
        if (one > rec) rec = one;
        G_bo.on[b] = true; G_bo.n++; host -= L->host_bytes; want--;
        if (M.disk && mapped + L->host_bytes <= GX_MAPPED) { G_bo.map[b] = true; mapped += L->host_bytes; }
    }
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own != il) G_bo.on[il] = G_bo.on[M.L[il].own];
    if (G_bo.n == 0) return;
    G_bo.ev = [G_dev newSharedEvent];
    G_bo.ls = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("experts", dispatch_queue_attr_make_with_qos_class(NULL, QOS_CLASS_USER_INTERACTIVE, 0))];
    G_bo.most = M.n_used * (G_sp.on ? GX_SPEC : 1);   // experts a step can use
    if (G_bo.most > sizeof(G_bo.cold) / 4) die("experts", "too many a token");
    G_bo.ids = [G_dev newBufferWithLength:G_bo.most * 4 options:MTLResourceStorageModeShared];
    G_bo.at = [G_dev newBufferWithLength:M.n_exp * 4 options:MTLResourceStorageModeShared];
    G_bo.rec = [G_dev newBufferWithLength:rec * G_bo.most options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (G_bo.ev == nil || G_bo.ls == nil || G_bo.ids == nil || G_bo.at == nil || G_bo.rec == nil) die("experts", "out of memory");
}
// Where matrix k's copies start in the small buffer.
static uint64_t bounce_off(const gx_layer *L, int k) {
    const uint64_t u = (L->up.stride + 255) & ~255ull, d = (L->down.stride + 255) & ~255ull;
    return G_bo.most * (k == 0 ? 0 : k == 1 ? u : u + d);
}
// Expert e of layer il is in the file: it gets a slot in RAM, from an expert that has a copy
// in VRAM or else from the one not used for longest, and that one is in the file from now on.
static uint32_t take_slot(const gx_layer *L, uint32_t e);
static void bounce_fill(const gx_layer *L, uint32_t T) {
    const double t0 = now_s();
    const uint32_t *ids = G_bo.ids.contents, *at = L->up.at.contents, base = (uint32_t)(L - M.L) * M.n_exp;
    uint32_t *to = G_bo.at.contents, n = 0, load[GX_SPEC * 16];
    uint8_t seen[GX_MAXE] = { 0 };
    const bool map = G_bo.map[L - M.L];
    if (M.disk) {
        G_dk.clock++;
        for (uint32_t i = 0; i < T * M.n_used; i++) {
            const uint32_t e = ids[i];
            if (e < M.n_exp) G_dk.stamp[base + e] = G_dk.clock;
        }
    }
    for (uint32_t i = 0; i < T * M.n_used; i++) {
        const uint32_t e = ids[i];
        if (e >= M.n_exp || e >= GX_MAXE) continue;
        if (seen[e]++) continue;
        G_dk.used++;
        if (!(at[e] >> 31)) { to[e] = at[e]; continue; }
        load[n] = UINT32_MAX;
        if (M.disk && (at[e] & 0x7fffffffu) >= L->n_ram) { load[n] = e; take_slot(L, e); G_dk.file++; }
        else if (map) { G_dk.cold++; continue; }
        to[e] = n | 0x80000000u; G_bo.cold[n++] = at[e] & 0x7fffffffu;
    }
    const uint32_t *const ld = load;
    const uint32_t K = L->gate.on ? 3 : 2;
    if (n) sg_cpu_apply_io(T > 1 ? SG_CPU_PHASE_PREFILL : SG_CPU_PHASE_DECODE, n * 2 * K, ^(size_t j) {   // halves of an expert's matrices
        const int k = (int)(j % K);
        const gx_w *w = k == 0 ? &L->up : k == 1 ? &L->down : &L->gate;
        const uint32_t c = (uint32_t)(j / K / 2), half = w->n_out / 2, r0 = j / K % 2 ? half : 0, r1 = j / K % 2 ? w->n_out : half;
        uint8_t *pool = (uint8_t *)w->host.contents + G_bo.cold[c] * w->stride;
        if (ld[c] != UINT32_MAX) expert_load(w, ld[c], r0, r1, pool);
        if (!map) memcpy((uint8_t *)G_bo.rec.contents + bounce_off(L, k) + c * w->stride + (uint64_t)r0 * w->l.row_bytes, pool + (uint64_t)r0 * w->l.row_bytes, (uint64_t)(r1 - r0) * w->l.row_bytes);
    });
    G_dk.cold += n; G_dk.fill += now_s() - t0;
}
static uint64_t bounce_begin(const gx_layer *L, uint32_t T) {
    [E endEncoding];
    id<MTLBlitCommandEncoder> bl = [G_cb blitCommandEncoder];
    [bl copyFromBuffer:S.moe_ids sourceOffset:0 toBuffer:G_bo.ids destinationOffset:0 size:T * M.n_used * 4];
    [bl endEncoding];
    const uint64_t v = G_bo.v + 1;
    G_bo.v += 2;
    [G_bo.ev notifyListener:G_bo.ls atValue:v block:^(id<MTLSharedEvent> ev, uint64_t at) { (void)at; bounce_fill(L, T); ev.signaledValue = v + 1; }];
    [G_cb encodeSignalEvent:G_bo.ev value:v];
    E = [G_cb computeCommandEncoder];
    return v + 1;
}
static void bounce_wait(uint64_t wait_v) {
    [E endEncoding];
    [G_cb encodeWaitForEvent:G_bo.ev value:wait_v];
    E = [G_cb computeCommandEncoder];
}
static void bounce(const gx_layer *L, uint32_t T) {
    bounce_wait(bounce_begin(L, T));
}
static void submit(id<MTLCommandBuffer> cb);
// Long blocks: the RAM experts of a layer reach the stage on a queue of their own while the main one
// computes what comes before that layer's experts. All of a layer's, for which ones the block needs
// is not known yet; a block of early_min() tokens uses most. A place has the layout of the RAM pool.
// Two places, gate with up and down, each with an event that goes up by two a layer:
// place free (main queue), place full (copies). If the caller says that another long block follows
// (G_early.next), its first layer is copied at the end of this one. GX_EARLY=0: off.
static uint32_t early_min(void) {   // GX_EARLY: shortest block whose RAM experts come on a queue of their own, 0: none
    static int m = -1;
    if (m < 0) m = getenv("GX_EARLY") ? atoi(getenv("GX_EARLY")) : 1024;
    return (uint32_t)m;
}
// With experts in the file (M.disk) the CPU puts together what a block needs of a layer, from RAM and
// from the file, in a ring of buffers that the copy queue empties into the stage.
#define LD_N 4
#define LD_BYTES (48ull << 20)
static struct { dispatch_queue_t dq; id<MTLCommandQueue> q; id<MTLBuffer> b[LD_N], cnt; id<MTLCommandBuffer> cb[LD_N]; uint32_t at; id<MTLSharedEvent> ev; MTLSharedEventListener *ls; uint64_t v; double wait, fill; } G_ld;
static void load_open(void) {
    if (G_ld.dq != nil) return;
    G_ld.dq = dispatch_queue_create("expert blocks", dispatch_queue_attr_make_with_qos_class(NULL, QOS_CLASS_USER_INITIATED, 0));
    G_ld.q = [G_dev newCommandQueue]; G_ld.ev = [G_dev newSharedEvent]; G_ld.ls = [[MTLSharedEventListener alloc] initWithDispatchQueue:G_ld.dq];
    G_ld.cnt = [G_dev newBufferWithLength:M.n_exp * 4 options:MTLResourceStorageModeShared];
    for (int i = 0; i < LD_N; i++) if ((G_ld.b[i] = [G_dev newBufferWithLength:LD_BYTES options:MTLResourceStorageModeShared]) == nil) die("experts", "out of memory");
    if (G_ld.q == nil || G_ld.ev == nil || G_ld.ls == nil || G_ld.cnt == nil) die("experts", "out of memory");
}
typedef struct { const gx_w *w; uint32_t slot, e; uint64_t off; } gx_piece;
// Runs on G_ld.dq. parts: 1 gate and up, 2 down; need: uses of each expert, NULL: all of them.
// The first copy waits for ev = v0, then the stage is free; the last one sets it to v1.
static void load_run(const gx_layer *L, uint32_t parts, const uint32_t *need, id<MTLSharedEvent> ev, uint64_t v0, uint64_t v1) {
    const int16_t *owner = G_dk.owner + (size_t)(L - M.L) * M.n_exp;
    const uint32_t *slot = L->up.at.contents;
    gx_piece *p = malloc(3ul * M.n_exp * sizeof(*p));
    uint32_t n = 0, cold = 0;
    for (uint32_t e = 0; e < M.n_exp; e++) cold += slot[e] >> 31;
    const gx_w *ws[3] = { &L->gate, &L->up, &L->down };
    for (int k = 0; k < 3; k++) if (ws[k]->on && (parts & (k == 2 ? 2 : 1)))
        for (uint32_t c = 0; c < cold; c++) if (need == NULL || need[owner[c]]) p[n++] = (gx_piece){ ws[k], c, (uint32_t)owner[c], 0 };
    for (uint32_t i = 0; i < n || i == 0;) @autoreleasepool {
        const uint32_t k = G_ld.at++ % LD_N;
        const double t0 = now_s();
        if (G_ld.cb[k] != nil) { [G_ld.cb[k] waitUntilCompleted]; G_ld.cb[k] = nil; }
        const double t1 = now_s();
        uint32_t m = 0;
        for (uint64_t o = 0; i + m < n && o + p[i + m].w->stride <= LD_BYTES; m++) { p[i + m].off = o; o += p[i + m].w->stride; }
        if (n && m == 0) die("experts", "too big for the loader");
        uint8_t *b = G_ld.b[k].contents;
        const gx_piece *q = p + i;
        if (m) sg_cpu_apply_io(SG_CPU_PHASE_PREFILL, m, ^(size_t j) {
            const gx_w *w = q[j].w;
            if (q[j].slot < L->n_ram) memcpy(b + q[j].off, (const uint8_t *)w->host.contents + q[j].slot * w->stride, w->stride);
            else expert_load(w, q[j].e, 0, w->n_out, b + q[j].off);
        });
        G_ld.wait += t1 - t0; G_ld.fill += now_s() - t1;
        id<MTLCommandBuffer> cb = [G_ld.q commandBuffer];
        if (i == 0) [cb encodeWaitForEvent:ev value:v0];
        if (m) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            for (uint32_t j = 0; j < m;) {   // neighbours in one copy
                uint32_t j1 = j + 1;
                while (j1 < m && q[j1].w == q[j].w && q[j1].slot == q[j1 - 1].slot + 1) j1++;
                [bl copyFromBuffer:G_ld.b[k] sourceOffset:q[j].off toBuffer:S.stage[q[j].w->place] destinationOffset:q[j].w->stage + q[j].slot * q[j].w->stride size:(j1 - j) * q[j].w->stride];
                j = j1;
            }
            [bl endEncoding];
        }
        i += m;
        if (i >= n) [cb encodeSignalEvent:ev value:v1];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { if (c.error != nil) die("GPU copy of experts", c.error.localizedDescription.UTF8String); }];
        [cb commit];
        G_ld.cb[k] = cb;
        if (n == 0) break;
    }
    free(p);
}
static struct { bool on, ahead; uint32_t next; uint64_t v[STAGE_N]; id<MTLCommandQueue> q; id<MTLSharedEvent> ev[STAGE_N]; } G_early;
static void early_copy(uint32_t il, bool down);
static void early_drop(void) {   // the block that was to come does not, or experts are about to move
    if (!G_early.ahead) return;
    if (M.disk) { dispatch_sync(G_ld.dq, ^{}); for (int i = 0; i < LD_N; i++) if (G_ld.cb[i] != nil) [G_ld.cb[i] waitUntilCompleted]; G_early.ahead = false; return; }
    id<MTLCommandBuffer> cb = [G_early.q commandBuffer];
    [cb commit]; [cb waitUntilCompleted];
    G_early.ahead = false;
}
static void early_open(uint32_t T) {   // start of a block: E is open and nothing in it yet
    static bool set;
    if (!set && early_min() && S.stage[STAGE_DOWN] != nil && M.n_exp) { G_early.q = [G_dev newCommandQueue]; for (int i = 0; i < STAGE_N; i++) G_early.ev[i] = [G_dev newSharedEvent]; }
    set = true;
    G_early.on = G_early.q != nil && T >= early_min() && G_early.ev[0] != nil && G_early.ev[1] != nil;
    if (G_early.on && !G_early.ahead) {
        [E endEncoding];
        for (int i = 0; i < STAGE_N; i++) [G_cb encodeSignalEvent:G_early.ev[i] value:++G_early.v[i]];
        submit(G_cb);
        G_cb = [G_q commandBuffer]; E = [G_cb computeCommandEncoder];
        early_copy(0, false); early_copy(0, true);
    } else if (!G_early.on) early_drop();
    G_early.ahead = false;
}
// A wait within a command buffer holds the whole GPU, the copies too (timeout): it has to come first in a new one.
static void early_cut(int done, int need) {   // place done is free; place need has to be full; -1: neither
    [E endEncoding];
    if (done >= 0) [G_cb encodeSignalEvent:G_early.ev[done] value:++G_early.v[done]];
    submit(G_cb);
    G_cb = [G_q commandBuffer];
    if (need >= 0) [G_cb encodeWaitForEvent:G_early.ev[need] value:G_early.v[need]];
    E = [G_cb computeCommandEncoder];
}
static void early_copy(uint32_t il, bool down) {   // for the next layer with RAM experts, from il on, as soon as its place is free
    while (il < M.n_layer && !(M.L[il].moe && M.L[il].host_bytes)) il++;
    if (il == M.n_layer) {
        if (G_early.next < early_min() || G_early.next == 0) return;
        G_early.ahead = true;
        for (il = 0; !(M.L[il].moe && M.L[il].host_bytes); il++) {}
    }
    const gx_layer *L = &M.L[il];
    const uint32_t at = down ? STAGE_DOWN : STAGE_UP;
    if (M.disk) {
        load_open();
        id<MTLSharedEvent> ev = G_early.ev[at];
        const uint64_t v0 = G_early.v[at], v1 = ++G_early.v[at];
        dispatch_async(G_ld.dq, ^{ load_run(L, down ? 2 : 1, NULL, ev, v0, v1); });
        return;
    }
    id<MTLCommandBuffer> cb = [G_early.q commandBuffer];
    [cb encodeWaitForEvent:G_early.ev[at] value:G_early.v[at]];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    const gx_w *ws[3] = { &L->gate, &L->up, &L->down };
    for (int k = down ? 2 : 0; k < (down ? 3 : 2); k++) if (ws[k]->on && ws[k]->host) [bl copyFromBuffer:ws[k]->host sourceOffset:0 toBuffer:S.stage[at] destinationOffset:ws[k]->stage size:ws[k]->host.length];
    [bl endEncoding];
    [cb encodeSignalEvent:G_early.ev[at] value:++G_early.v[at]];
    [cb commit];
}
// Short blocks: only the experts the router chose. The GPU leaves its counts, the CPU brings those.
static void load_chosen(const gx_layer *L) {
    if (!L->host_bytes) return;
    load_open();
    [E endEncoding];
    id<MTLBlitCommandEncoder> bl = [G_cb blitCommandEncoder];
    [bl copyFromBuffer:S.cnt sourceOffset:0 toBuffer:G_ld.cnt destinationOffset:0 size:M.n_exp * 4];
    [bl endEncoding];
    const uint64_t v = G_ld.v + 1;
    G_ld.v += 2;
    [G_ld.ev notifyListener:G_ld.ls atValue:v block:^(id<MTLSharedEvent> ev, uint64_t at) { (void)at; load_run(L, 3, G_ld.cnt.contents, ev, v, v + 1); }];
    [G_cb encodeSignalEvent:G_ld.ev value:v];
    submit(G_cb);
    G_cb = [G_q commandBuffer];
    [G_cb encodeWaitForEvent:G_ld.ev value:v + 1];
    E = [G_cb computeCommandEncoder];
}
static void ffn_moe_body(const gx_layer *L, uint32_t T, uint64_t bounce_v) {
    const bool lat = L->lat_down.on;   // the router reads S.side, the experts a narrow projection of it
    const uint32_t n = lat ? M.lat : M.n_embd, ff = L->down.n_in;
    id<MTLBuffer> const x = lat ? S.lat : S.nrm, up = L->gate.on || L->joined || !M.nemo5 ? S.b : S.a;
    G_xs = lat ? n + pad() : nst();
    const gx_moe_args a = { M.n_exp, M.n_used, T, M.moe_sigmoid, L->has_ebias, M.softmax_norm_w, M.exp_scale, 32, 64, L->up.n_out, n, L->xbias };
    gx_xd_args da;
    bool xd = false;
    static id<MTLBuffer> in_order;   // the rows of few() as slots
    if (T > 1 && few(T) && in_order == nil) {
        in_order = [G_dev newBufferWithLength:GX_SPEC * M.n_used * 4 options:MTLResourceStorageModeShared];
        if (in_order == nil) die("experts", "out of memory");
        for (uint32_t i = 0; i < GX_SPEC * M.n_used; i++) ((uint32_t *)in_order.contents)[i] = i;
    }
    id<MTLBuffer> slot = few(T) && T > 1 ? in_order : S.slot;
    if (bounce_v == 0) {
        if (L->beside) rmsw_to(S.x, L->route_norm, 1, S.nrm, n, nst(), T, &L->route);
        mm(&L->route, lat ? S.side : S.nrm, 0, nst(), S.a, 0, M.n_exp, T);
        if (L->route_b.buf) ew(EW_ADD, S.a, 0, M.n_exp, L->route_b.buf, L->route_b.off / 4, 0, S.a, M.n_exp, M.n_exp, T, 0);
        [E setComputePipelineState:P(P_ROUTE, 0)];
        [E setBuffer:S.a offset:0 atIndex:0]; [E setBuffer:L->has_ebias ? L->ebias.buf : S.a offset:L->has_ebias ? L->ebias.off : 0 atIndex:1];
        [E setBuffer:S.moe_ids offset:0 atIndex:2]; [E setBuffer:S.moe_w offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4];
        [E setBuffer:S.use offset:(NSUInteger)(L - M.L) * M.n_exp * 4 atIndex:5];
        [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        if (lat) { SAME; mm(&L->lat_down, S.side, 0, nst(), S.lat, 0, G_xs, T); [E setBytes:&a length:sizeof(a) atIndex:4]; }   // the kernels below count on a
        if (!few(T)) {
            [E setComputePipelineState:P(P_COUNT, 0)];
            [E setBuffer:S.moe_ids offset:0 atIndex:0]; [E setBuffer:S.cnt offset:0 atIndex:1]; [E setBuffer:S.slot offset:0 atIndex:2];
            grid(T * M.n_used, 1);
            const gx_w *ws[3] = { &L->up, &L->down, &L->gate };
            if (G_early.on && L->host_bytes) { early_cut(-1, STAGE_UP); [E setBytes:&a length:sizeof(a) atIndex:4]; }
            else if (M.disk) { load_chosen(L); [E setBytes:&a length:sizeof(a) atIndex:4]; }
            else for (int k = 0; k < 3; k++) if (ws[k]->on && ws[k]->host) {
                [E setComputePipelineState:P(P_FETCH, 0)];
                [E setBuffer:ws[k]->host offset:0 atIndex:0]; [E setBuffer:S.stage[ws[k]->place] offset:ws[k]->stage atIndex:1];
                [E setBuffer:ws[k]->at offset:0 atIndex:2]; [E setBuffer:S.cnt offset:0 atIndex:3]; [E setBytes:&ws[k]->stride length:8 atIndex:5];   // 4: a, still in use
                [E dispatchThreadgroups:sz((ws[k]->stride + 16383) / 16384, M.n_exp, 1) threadsPerThreadgroup:sz(64, 1, 1)];
            }
            tp("fetch cold experts", 0);
            [E setComputePipelineState:P(P_TILES, 0)];
            [E setBuffer:S.cnt offset:0 atIndex:0]; [E setBuffer:S.off offset:0 atIndex:1];
            [E setBuffer:S.tiles offset:0 atIndex:2]; [E setBuffer:S.ind offset:0 atIndex:3];
            xd = xdot_args(L, T, &da);
            [E setBytes:&da length:sizeof(da) atIndex:5];
            if (xd) { [E setBuffer:S.dt offset:0 atIndex:6]; [E setBuffer:S.ex offset:0 atIndex:7]; [E setBuffer:S.first offset:0 atIndex:8]; [E setBuffer:S.xi offset:0 atIndex:9]; }
            else for (NSUInteger k = 6; k < 10; k++) [E setBuffer:k == 8 ? S.off : S.tiles offset:0 atIndex:k];
            [E dispatchThreadgroups:sz(1, 1, 1) threadsPerThreadgroup:sz(1, 1, 1)];
            [E setComputePipelineState:P(P_SLOTS, 0)];
            [E setBuffer:S.moe_ids offset:0 atIndex:0]; [E setBuffer:S.off offset:0 atIndex:1];
            [E setBuffer:S.slot offset:0 atIndex:2]; [E setBuffer:S.tok offset:0 atIndex:3];
            grid(T * M.n_used, 1);
        }
        tp("route + lists", 0);
    }
    const bool stop = few(T) && G_bo.on[L - M.L], bo = stop && !G_bo.map[L - M.L];
    if (bounce_v != 0) {
        if (L->beside) rmsw_to(S.x, L->exp_norm, 1, S.nrm, n, nst(), T, T == 1 ? &L->up : NULL);
        bounce_wait(bounce_v); G_bo_rec = G_bo.rec; G_bo_at = G_bo.at; tp("cold experts by the CPU", 0);
    } else {
        if (stop) { bounce(L, T); G_bo_rec = G_bo.rec; G_bo_at = G_bo.at; tp("cold experts by the CPU", 0); }
        if (L->beside) rmsw_to(S.x, L->exp_norm, 1, S.nrm, n, nst(), T, T == 1 ? &L->up : NULL);
        else if (!lat) SAME;   // the router's x
    }
    const gx_ref one = { nil, 0 };
    if (L->gate.on) { if (bo) G_bo_off = bounce_off(L, 2); if (xd) { xdot(&L->gate, one, x, T, S.a, true, 0, &da, x_same); SAME; } xmul(&L->gate, one, x, S.a, T, true, 0); SAME; }
    if (bo) G_bo_off = bounce_off(L, 0);
    if (xd) { xdot(&L->up, L->up_sc, x, T, up, true, 0, &da, x_same); SAME; }
    xmul(&L->up, L->up_sc, x, up, T, true, 0);
    if (L->joined || L->xbias) {
        const gx_xact_args xa = { ff, T, L->joined ? 2 * ff : ff, L->joined ? 2 * ff : ff, ff, (uint32_t)M.act, L->xbias };
        [E setComputePipelineState:P(P_XACT, 0)];
        [E setBuffer:L->joined ? S.b : S.a offset:0 atIndex:0]; [E setBuffer:S.b offset:L->joined ? (NSUInteger)ff * 4 : 0 atIndex:1]; [E setBuffer:S.a offset:0 atIndex:2];
        [E setBytes:&xa length:sizeof(xa) atIndex:3]; [E setBuffer:S.moe_ids offset:0 atIndex:4]; [E setBuffer:slot offset:0 atIndex:5];
        [E setBuffer:L->xbias ? L->gate_b.buf : S.a offset:L->xbias ? L->gate_b.off : 0 atIndex:6]; [E setBuffer:L->xbias ? L->up_b.buf : S.a offset:L->xbias ? L->up_b.off : 0 atIndex:7];
        grid(ff / 4, T * M.n_used);
        tp("expert activation", 0);
    } else if (T == 1) ewp(M.act, L->gate.on ? S.a : up, 0, up, 0, S.a, ff, ff, M.n_used, &L->down);
    else ew(M.act, L->gate.on ? S.a : up, 0, ff, up, 0, ff, S.a, ff, ff, T * M.n_used, 0);
    const bool early = G_early.on && L->host_bytes;
    const uint32_t after = (uint32_t)(L - M.L) + 1;
    if (early) { early_cut(STAGE_UP, STAGE_DOWN); early_copy(after, false); }
    if (bo) G_bo_off = bounce_off(L, 1);
    if (xd) xdot(&L->down, L->down_sc, S.a, T * M.n_used, S.c, false, 1, &da, false);
    xmul(&L->down, L->down_sc, S.a, S.c, T, false, 12);
    if (early) { early_cut(STAGE_DOWN, -1); early_copy(after, true); }
    G_bo_off = UINT64_MAX;
    [E setComputePipelineState:P(P_COMB, 0)];
    [E setBuffer:S.c offset:0 atIndex:0]; [E setBuffer:slot offset:0 atIndex:1]; [E setBuffer:S.moe_w offset:0 atIndex:2];
    [E setBuffer:lat ? S.lat : S.f offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4];
    [E setBuffer:S.moe_ids offset:0 atIndex:5]; [E setBuffer:L->xbias ? L->down_b.buf : S.c offset:L->xbias ? L->down_b.off : 0 atIndex:6];
    grid(n / 4, T);
    tp("combine", 0);
    if (lat) { rms(S.lat, L->lat_norm, S.lat, n, T); mm(&L->lat_up, S.lat, 0, n, S.f, 0, M.n_embd, T); }
    if (L->beside) return;
    if (L->sh_up.on) {
        const uint32_t nx = M.n_embd, sf = L->sh_up.n_out;   // the shared expert works on the full width
        if (joins(&L->sh_up, &L->sh_gate, T)) { MM_JOINED(S.a, &L->sh_up, &L->sh_gate); ewp(M.act, S.a, sf, S.a, 0, S.b, sf, sf, T, &L->sh_down); }
        else {
            if (L->sh_gate.on) mm(&L->sh_gate, S.nrm, 0, nst(), S.a, 0, sf, T);
            SAME; mm(&L->sh_up, S.nrm, 0, nst(), S.b, 0, sf, T);
            ewp(M.act, L->sh_gate.on ? S.a : S.b, 0, S.b, 0, S.b, sf, sf, T, &L->sh_down);
        }
        mm(&L->sh_down, S.b, 0, sf, S.c, 0, nx, T);
        if (!L->has_sh_scale) { ew(EW_ADD, S.f, 0, nx, S.c, 0, nx, S.f, nx, nx, T, 0); return; }
        [E setComputePipelineState:P(P_SHGATE, 0)];
        [E setBuffer:S.nrm offset:0 atIndex:0]; [E setBuffer:L->sh_scale.buf offset:L->sh_scale.off atIndex:1];
        [E setBuffer:S.c offset:0 atIndex:2]; [E setBuffer:S.f offset:0 atIndex:3]; [E setBytes:&nx length:4 atIndex:4];
        const uint32_t xs = nst();
        [E setBytes:&xs length:4 atIndex:5];
        [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        tp("shared gate", 0);
    }
}

// S.nrm: the dense layer's input. Dense layer (to S.side) and experts (to S.f) side by side,
// both read S.x. The caller norms and adds them.
static void ffn_moe(const gx_layer *L, uint32_t T) { ffn_moe_body(L, T, 0); }
static void ffn_beside(const gx_layer *L, uint32_t T) {
    static int ovl_on = -1;
    if (ovl_on < 0) ovl_on = getenv("GX_OVL") == NULL || atoi(getenv("GX_OVL")) != 0;
    if (ovl_on && few(T) && G_bo.on[L - M.L] && L->route.l.type == SG_GGML_TYPE_F32 && !L->route.had && !L->lat_down.on) {
        // Run router + signal CPU bounce BEFORE the dense MLP so the GPU executes
        // mlp() + exp_norm concurrently with the SharedEvent round-trip + CPU fill.
        const uint32_t n = M.n_embd;
        const gx_moe_args a = { M.n_exp, M.n_used, T, M.moe_sigmoid, L->has_ebias, M.softmax_norm_w, M.exp_scale, 32, 64, L->up.n_out, n, L->xbias };
        const gx_px saved_px = G_px;
        const bool saved_px_new = px_new;
        rmsw_to(S.x, L->route_norm, 1, S.side, n, n, T, NULL);
        mm(&L->route, S.side, 0, n, S.a, 0, M.n_exp, T);
        if (L->route_b.buf) ew(EW_ADD, S.a, 0, M.n_exp, L->route_b.buf, L->route_b.off / 4, 0, S.a, M.n_exp, M.n_exp, T, 0);
        [E setComputePipelineState:P(P_ROUTE, 0)];
        [E setBuffer:S.a offset:0 atIndex:0]; [E setBuffer:L->has_ebias ? L->ebias.buf : S.a offset:L->has_ebias ? L->ebias.off : 0 atIndex:1];
        [E setBuffer:S.moe_ids offset:0 atIndex:2]; [E setBuffer:S.moe_w offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4];
        [E setBuffer:S.use offset:(NSUInteger)(L - M.L) * M.n_exp * 4 atIndex:5];
        [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        tp("route + lists", 0);
        const uint64_t bv = bounce_begin(L, T);
        G_px = saved_px;
        px_new = saved_px_new;
        mlp(&L->sh_up, &L->sh_gate, &L->sh_down, T);
        id<MTLBuffer> t = S.f; S.f = S.side; S.side = t;
        ffn_moe_body(L, T, bv);
        return;
    }
    mlp(&L->sh_up, &L->sh_gate, &L->sh_down, T);
    id<MTLBuffer> t = S.f; S.f = S.side; S.side = t;
    ffn_moe(L, T);
}

// ---- Inkling 2 (kernels at the end of genx.metal) ----
// rows of y = the mix of nb stored blocks and, with x, its norm, for nq queries; w: normed, times w
static void ink_mix(id<MTLBuffer> b, uint32_t nb, id<MTLBuffer> x, gx_ref q, uint32_t nq, gx_ref w, id<MTLBuffer> y, uint32_t ys, uint32_t T) {
    const uint32_t n = M.n_embd;
    if (y == S.nrm) had_key = -1;
    const gx_mix_args a = { n, nb, x != nil, w.buf != nil, M.tile * n, ys * M.tile, ys, M.eps };
    [E setComputePipelineState:P(P_MIX, nb * 2 + (x != nil))];
    [E setBuffer:b offset:0 atIndex:0]; [E setBuffer:x ? x : b offset:0 atIndex:1]; [E setBuffer:q.buf offset:q.off atIndex:2];
    [E setBuffer:w.buf ? w.buf : q.buf offset:w.off atIndex:3]; [E setBuffer:y offset:0 atIndex:4]; [E setBytes:&a length:sizeof(a) atIndex:5];
    [E dispatchThreadgroups:sz(nq, T, 1) threadsPerThreadgroup:row_group(n, T)];
    tp("depth mix", 0);
}
// controller i of a looped block: row set `from` of S.mix and message i -> normed rows of y
static void ink_ctl(const gx_layer *L, uint32_t i, uint32_t from, gx_ref w, id<MTLBuffer> y, NSUInteger yo, uint32_t T) {
    const uint32_t n = M.n_embd, r = L->c_down[i].n_out, cs = 2 * n + pad();
    const NSUInteger xo = (NSUInteger)from * M.tile * n * 4, mo = (NSUInteger)i * M.tile * n * 4;
    gx_ctl_args a = { n, cs, M.eps };
    [E setComputePipelineState:P(P_CTLI, 0)];
    [E setBuffer:S.mix offset:xo atIndex:0]; [E setBuffer:S.msg offset:mo atIndex:1]; [E setBuffer:S.cat offset:0 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    [E dispatchThreadgroups:sz(2, T, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    x_same = false;
    mm(&L->c_down[i], S.cat, 0, cs, S.d, 0, r, T);
    const bool two = mm_two(&L->c_gain[i], &L->c_forget[i], S.d, 0, r, S.a, T);
    if (!two) { mm(&L->c_gain[i], S.d, 0, r, S.a, 0, n, T); mm(&L->c_forget[i], S.d, 0, r, S.b, 0, n, T); }
    a.ys = nst();
    [E setComputePipelineState:P(P_CTLO, 0)];
    [E setBuffer:S.mix offset:xo atIndex:0]; [E setBuffer:S.msg offset:mo atIndex:1]; [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    [E setBuffer:S.a offset:0 atIndex:4]; [E setBuffer:two ? S.a : S.b offset:two ? n * 4ul : 0 atIndex:5]; [E setBuffer:w.buf offset:w.off atIndex:6];
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:sz(32, 1, 1)];
    tp("loop controller", 0);
}
// k controllers from i on for one token, all at once; the general product would keep
// 30 of 32 lanes idle on rows of 64. to: who reads y first
static bool ink_ctl1(const gx_layer *L, uint32_t i, uint32_t k, bool from, id<MTLBuffer> y, NSUInteger yo, uint32_t ys, const gx_w *to) {
    if (!merges(MG_CTL)) return false;
    const uint32_t n = M.n_embd, r = L->c_down[i].n_out;
    struct { uint32_t n, r, down_s, up_s; float eps; uint32_t ms, xo[3], down[3], gain[3], forget[3]; } a = { .n = n, .r = r, .down_s = L->c_down[i].l.row_bytes / 4, .up_s = L->c_gain[i].l.row_bytes / 4, .eps = M.eps, .ms = M.tile * n };
    const id<MTLBuffer> buf = L->c_down[i].r.buf;
    for (uint32_t j = 0; j < k; j++) {
        const gx_w *const w[3] = { &L->c_down[i + j], &L->c_gain[i + j], &L->c_forget[i + j] };
        uint32_t *const at[3] = { a.down, a.gain, a.forget };
        for (uint32_t h = 0; h < 3; h++) {
            if (w[h]->l.type != SG_GGML_TYPE_F32 || w[h]->had || w[h]->r.buf != buf || w[h]->r.off / 4 > UINT32_MAX || w[h]->l.row_bytes / 4 != (h ? a.up_s : a.down_s)) return false;
            at[h][j] = (uint32_t)(w[h]->r.off / 4);
        }
        a.xo[j] = from ? j * M.tile * n : 0;
    }
    const NSUInteger mo = (NSUInteger)i * M.tile * n * 4;
    for (uint32_t h = 0; h < 2; h++) {
        [E setComputePipelineState:P(h ? P_CTL1U : P_CTL1D, 0)];
        [E setBuffer:S.mix offset:0 atIndex:0]; [E setBuffer:S.msg offset:mo atIndex:1]; [E setBuffer:h ? S.a : S.d offset:0 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
        [E setBuffer:buf offset:0 atIndex:4]; if (h) [E setBuffer:S.d offset:0 atIndex:5];
        [E dispatchThreadgroups:sz(h ? (n + 31) / 32 : r / 4, k, 1) threadsPerThreadgroup:sz(32, 1, 1)];
        tp(h ? "controllers up" : "controllers down", 0);
    }
    const gx_ref w = i < 3 ? L->in_norm[0] : L->ffn_norm;
    G_px.x = NULL;
    const gx_rms_args ra = { n, n, ys, i < 3 && L->full ? 3 : 1, M.eps };
    const bool pk = k == 1 && packs(MG_NORM, to, y, n, 1);
    if (y == S.nrm) had_key = -1;
    [E setComputePipelineState:P(P_RMS, pk)];
    if (pk) [E setBuffer:S.pack offset:0 atIndex:10];
    [E setBuffer:S.a offset:0 atIndex:0]; [E setBuffer:w.buf offset:w.off atIndex:1]; [E setBuffer:y offset:yo * 4 atIndex:2]; [E setBytes:&ra length:sizeof(ra) atIndex:3];
    [E dispatchThreadgroups:sz(k, 1, 1) threadsPerThreadgroup:row_group(n, k)];
    tp("norm", 0);
    return true;
}
// replay accepted inputs of a speculative step into one Inkling 2 shortconv history
static void ink_conv_keep(const gx_layer *L, uint32_t at, uint32_t n, uint32_t keep) {
    const gx_sconv_args a = { n, keep, n, n, 0, 0, 1.0f, 0 };
    [E setComputePipelineState:P(P_SKEEP, 0)];
    [E setBuffer:G_sp.ic[L - M.L] offset:(NSUInteger)at * GX_SPEC * 4 atIndex:0];
    [E setBuffer:L->conv_state.buf offset:(NSUInteger)at * 12 atIndex:2];
    [E setBytes:&a length:sizeof(a) atIndex:4];
    grid(n / 4, 1);
}
// at: first of the n channels in the layer's history; dyn: 4 taps for each of `heads` heads
static void ink_conv(const gx_layer *L, uint32_t at, id<MTLBuffer> x, gx_ref w, id<MTLBuffer> y, uint32_t n, uint32_t heads, id<MTLBuffer> dyn, NSUInteger dyo, uint32_t ds, uint32_t T, bool add) {
    if (G_sp.step && G_sp.keep > 0) ink_conv_keep(L, at, n, G_sp.keep);
    const gx_sconv_args a = { n, T, n, n, heads, ds, 1.0f / sqrtf(heads ? 9.0f : 5.0f), (add ? 1u : 0u) | (G_sp.step ? 2u : 0u) };
    [E setComputePipelineState:P(P_SCONV, 0)];
    [E setBuffer:x offset:0 atIndex:0]; [E setBuffer:w.buf offset:w.off atIndex:1]; [E setBuffer:L->conv_state.buf offset:(NSUInteger)at * 12 atIndex:2];
    [E setBuffer:y offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4]; [E setBuffer:dyn ? dyn : x offset:dyo * 4 atIndex:5];
    [E setBuffer:G_sp.step ? G_sp.ic[L - M.L] : y offset:G_sp.step ? (NSUInteger)at * GX_SPEC * 4 : 0 atIndex:6];
    grid(n / 4, T);
    if (!G_sp.step && T > 1) { [E setComputePipelineState:P(P_SKEEP, 0)]; grid(n / 4, 1); }
    tp(add ? at % 1024 ? "conv + add" : "conv + add 2" : heads ? "conv dyn" : "conv", at);
}
static uint32_t G_nb;   // blocks stored in S.blk
static void ink_layer(const gx_layer *L, uint32_t pos0, uint32_t T, bool msg) {
    enum { SINK = 384, DYN = 416, ES = 480 };   // row of S.e: distance features, sinks, taps
    const uint32_t n = M.n_embd, hd = L->hd, qd = L->nh * hd, kd = L->nkv * hd;
    const gx_ref none = { nil, 0 };
    const NSUInteger q3 = (NSUInteger)M.tile * nst();   // from the input of Q to that of K, to that of V
    if (msg) ink_mix(S.bank, 2, nil, L->msg_q, 4, none, S.msg, n, T);
    if (!L->mixed) rmsw(S.x, L->in_norm[0], 1, S.q3, n, nst(), T);
    else if (!msg) ink_mix(S.blk, G_nb, S.x, L->res_q, L->full ? 3 : 1, L->in_norm[0], S.q3, nst(), T);
    else {
        ink_mix(S.blk, G_nb, S.x, L->res_q, L->full ? 3 : 1, none, S.mix, n, T);
        if (T > 1 || !ink_ctl1(L, 0, 3, L->full, S.q3, 0, (uint32_t)q3, NULL)) for (uint32_t i = 0; i < 3; i++) ink_ctl(L, i, L->full ? i : 0, L->in_norm[i], S.q3, i * q3, T);
    }
    probe("attn input", S.q3, (NSUInteger)T * nst());
    const NSUInteger kx = msg || L->full ? q3 : 0, vx = 2 * kx;
    const bool qz = mm_two(&L->q, &L->z, S.q3, 0, nst(), S.a, T);   // S.a = [q | gate]
    if (!qz) { mm(&L->q, S.q3, 0, nst(), S.a, 0, qd, T); SAME; mm(&L->z, S.q3, 0, nst(), S.og, 0, qd, T); }
    SAME;
    if (L->alpha.n_out != SINK || !mm_two(&L->alpha, &L->beta, S.q3, 0, nst(), S.e, T)) {
        mm(&L->alpha, S.q3, 0, nst(), S.e, 0, ES, T);
        SAME; mm(&L->beta, S.q3, 0, nst(), S.e, SINK, ES, T);
    }
    SAME;
    const bool kv = kx == vx && mm_two(&L->k, &L->v, S.q3, kx, nst(), S.b, T);
    if (!kv) mm(&L->k, S.q3, kx, nst(), S.b, 0, 2 * kd, T);
    if (L->full) SAME, mm(&L->kdyn, S.q3, kx, nst(), S.e, DYN, ES, T);
    if (!kv) SAME, mm(&L->v, S.q3, vx, nst(), S.b, kd, 2 * kd, T);
    if (L->full) SAME, mm(&L->vdyn, S.q3, vx, nst(), S.e, DYN + 32, ES, T);
    ink_conv(L, 0, S.b, L->conv_w, S.c, 2 * kd, L->full ? 2 * L->nkv : 0, S.e, DYN, ES, T, false);
    const float la = L->full ? M.log_a : 0;
    const struct { id<MTLBuffer> x, y; gx_ref w; uint32_t xo, xs, ys, heads, norm, half, rows; float clip, la; } j[3] = {
        { S.a, S.d, L->qn, 0, qd, qd, L->nh, 4, 0, 0, M.qk_clip, la }, { S.c, L->kc.buf, none, 0, 2 * kd, kd, L->nkv, 3, 1, L->rows, M.qk_clip, 0 }, { S.c, L->vc.buf, none, kd, 2 * kd, kd, L->nkv, 2, 1, L->rows, 0, 0 } };
    for (uint32_t i = 0; i < 3; i++) {
        const gx_qk_args a = { hd, hd, j[i].xs, hd, j[i].ys, pos0, j[i].norm, 0, j[i].half, M.eps, 1, j[i].rows, j[i].clip, j[i].la, M.log_f };
        [E setComputePipelineState:P(P_QK, j[i].half && L->q8)];
        [E setBuffer:j[i].x offset:j[i].xo * 4 atIndex:0]; [E setBuffer:j[i].w.buf ? j[i].w.buf : j[i].x offset:j[i].w.off atIndex:1];
        [E setBuffer:G_inv[0] offset:0 atIndex:2]; [E setBuffer:j[i].y offset:0 atIndex:3]; [E setBytes:&a length:sizeof(a) atIndex:4];
        [E dispatchThreadgroups:sz(j[i].heads, T, 1) threadsPerThreadgroup:row_group(hd > 64 ? 2 * hd : 128, T)];
    }
    tp("qk", 0);
    const gx_rel_args ra = { L->nh, ES, pos0, M.rel_clip, la, M.log_f };
    [E setComputePipelineState:P(P_REL, 0)];
    [E setBuffer:S.e offset:0 atIndex:0]; [E setBuffer:L->rel_clip.buf offset:L->rel_clip.off atIndex:1]; [E setBuffer:L->rel_tab.buf offset:L->rel_tab.off atIndex:2];
    [E setBuffer:S.rel offset:0 atIndex:3]; [E setBytes:&ra length:sizeof(ra) atIndex:4];
    [E dispatchThreadgroups:sz(L->nh, T, 1) threadsPerThreadgroup:sz(256, 1, 1)];
    tp("distance bias", 0);
    attend(L, pos0, T, (gx_ref){ S.e, SINK * 4 }, ES, S.rel);
    ew(EW_GATE, S.c, 0, qd, qz ? S.a : S.og, qz ? qd : 0, qd, S.c, qd, qd, T, 0);
    mm(&L->o, S.c, 0, qd, S.a, 0, n, T);
    const bool fresh = L->phys % 6 == 0;   // a new stream starts here, the old one joins the stored blocks
    if (fresh) {
        const gx_rms_args a = { n, n, n, 0, M.eps };
        [E setComputePipelineState:P(P_RMS, 0)];
        [E setBuffer:S.x offset:0 atIndex:0]; [E setBuffer:S.x offset:0 atIndex:1]; [E setBuffer:S.blk offset:(NSUInteger)G_nb++ * M.tile * n * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
        [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:row_group(a.n, T)];
        tp("norm", 0);
    }
    ink_conv(L, 2 * kd, S.a, L->post_w, S.x, n, 0, nil, 0, 0, T, !fresh);
    probe("attention + x", S.x, (NSUInteger)T * n);
    if (!msg) ink_mix(S.blk, G_nb, S.x, L->ffn_q, 1, L->ffn_norm, S.nrm, nst(), T);
    else { ink_mix(S.blk, G_nb, S.x, L->ffn_q, 1, none, S.mix, n, T); if (T > 1 || !ink_ctl1(L, 3, 1, false, S.nrm, 0, nst(), first_ffn(L))) ink_ctl(L, 3, 0, L->ffn_norm, S.nrm, 0, T); }
    ffn_moe(L, T);
    ink_conv(L, 2 * kd + n, S.f, L->ffn_w, S.x, n, 0, nil, 0, 0, T, true);
    probe("ffn + x", S.x, (NSUInteger)T * n);
}
// what the passes hand on, before layer il
static void ink_edge(uint32_t il, uint32_t T) {
    const uint32_t n = M.n_embd, core = M.core1 - M.core0;
    if (il == 0) { G_nb = 0; return; }
    if (core == 0 || M.passes < 2 || il < M.core0 || il >= M.core0 + M.passes * core || (il - M.core0) % core) return;
    if (il == M.core0) { ew(EW_SCALE, S.x, 0, n, S.x, 0, n, S.pre, n, n, T, 1); return; }
    // the bank: the block that ended in the middle of the last pass and its output, normed
    const gx_ew_args c = { n, n, n, n, EW_SCALE, 1 };
    [E setComputePipelineState:P(P_EW, 0)];
    [E setBuffer:S.blk offset:(NSUInteger)(G_nb - 1) * M.tile * n * 4 atIndex:0]; [E setBuffer:S.blk offset:0 atIndex:1]; [E setBuffer:S.bank offset:0 atIndex:2]; [E setBytes:&c length:sizeof(c) atIndex:3];
    grid(n / 4, T);
    const gx_rms_args a = { n, n, n, 0, M.eps };
    [E setComputePipelineState:P(P_RMS, 0)];
    [E setBuffer:S.x offset:0 atIndex:0]; [E setBuffer:S.x offset:0 atIndex:1]; [E setBuffer:S.bank offset:(NSUInteger)M.tile * n * 4 atIndex:2]; [E setBytes:&a length:sizeof(a) atIndex:3];
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:row_group(a.n, T)];
    ew(EW_SCALE, S.pre, 0, n, S.pre, 0, n, S.x, n, n, T, 1);
    G_nb -= 2;
    tp("loop", 0);
}

static void submit(id<MTLCommandBuffer> cb) {   // a split tile is only waited for at its last buffer
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { if (c.error != nil) die("GPU command buffer", c.error.localizedDescription.UTF8String); }];
    [cb commit];
}
static void embed(id<MTLBuffer> ids, uint32_t idx0, id<MTLBuffer> y, uint32_t T) {
    const uint32_t n = M.n_embd;
    gx_mat_args ea = margs(&M.embd, T, 0, n, 0);
    [E setComputePipelineState:P(P_EMBED, M.embd.l.type)];
    [E setBuffer:M.embd.r.buf offset:M.embd.r.off atIndex:0]; [E setBuffer:ids offset:(NSUInteger)idx0 * 4 atIndex:1];
    [E setBuffer:y offset:0 atIndex:2]; [E setBytes:&ea length:sizeof(ea) atIndex:3]; [E setBytes:&M.embd_scale length:4 atIndex:4];
    grid(n / 16, T);
    tp("embed", 0);
    if (M.had_embd) hadamard(y, 0, n, n, y, n, T, false, true, false);   // table rows are stored rotated
}
static void see_prompt(const uint32_t *id, uint32_t np, uint32_t *sid) {   // nothing of it runs yet
    for (uint32_t i = 0; i < np && G_pos == nil; i++) if (id[i] >= SG_SEE && (G_pos = [G_dev newBufferWithLength:(NSUInteger)M.n_ctx * 16 options:MTLResourceStorageModeShared]) == nil) die("pictures", "out of memory");
    const int how = sg_see_prompt(id, np, sid, G_pos.contents, G_pos == nil ? 0 : M.n_ctx);
    G_rows = how & SG_SEE_ROWS; G_see = how & SG_SEE_PLACES;
}
static uint32_t step(uint32_t pos, uint32_t T) {   // the next tile: T tokens, less where a picture of Gemma begins, or that picture
    T = sg_see_step(pos, T, &G_both);
    if (T > M.tile || (G_both && T > M.slice)) die("pictures", "a picture does not fit into a tile");
    return T;
}
static void see_rows(uint32_t pos0, uint32_t T) {   // picture rows over the word rows in S.x
    const uint32_t n = M.n_embd;
    for (uint32_t i = pos0; i < pos0 + T; i++) {
        uint32_t k;
        const float *row = sg_see_row(i, &k);
        if (row == NULL) continue;
        if (k > pos0 + T - i) k = pos0 + T - i;
        const gx_ew_args p = { n, n, 0, n, EW_SCALE, 1.0f };
        [E setComputePipelineState:P(P_EW, 0)];
        [E setBuffer:[G_dev newBufferWithBytes:row length:(NSUInteger)k * n * 4 options:MTLResourceStorageModeShared] offset:0 atIndex:0]; [E setBuffer:S.x offset:0 atIndex:1];
        [E setBuffer:S.x offset:(NSUInteger)(i - pos0) * n * 4 atIndex:2]; [E setBytes:&p length:sizeof(p) atIndex:3];
        grid(n / 4, k);
        tp("picture rows", 0);
        i += k - 1;
    }
}
static void argmax(NSUInteger row, id<MTLBuffer> out, NSUInteger at) {
    [E setComputePipelineState:P(P_ARGMAX, 0)];
    [E setBuffer:S.logits offset:row * M.n_vocab * 4 atIndex:0];
    [E setBuffer:out offset:at * 4 atIndex:1]; [E setBytes:&M.n_vocab length:4 atIndex:2];
    const NSUInteger most = P(P_ARGMAX, 0).maxTotalThreadsPerThreadgroup / 32 * 32;
    [E dispatchThreadgroups:sz(1, 1, 1) threadsPerThreadgroup:sz(most < 1024 ? most : 1024, 1, 1)];
}
// The mixer of L and its residual add; S.nrm = norm of the sum by w, read first by to.
// Wide blocks are for the experts, which cross PCIe once a block. The mixers take them
// in slices, so their wide rows need no more memory than short blocks do.
static void mix(const gx_layer *L, uint32_t pos0, uint32_t T, gx_ref w, const gx_w *to) {
    const uint32_t n = M.n_embd;
    const bool cut = T > M.slice;
    id<MTLBuffer> nrm = S.nrm;
    if (cut) S.nrm = S.nrs;
    for (uint32_t t = 0; t < T; t += M.slice) {
        const uint32_t Ts = T - t < M.slice ? T - t : M.slice;
        G_xo = (NSUInteger)t * n * 4;
        if (cut) rmsw(S.x, L->attn_norm, 1, S.nrm, n, nst(), Ts);
        if (L->mix == MIX_ATTN) mix_attn(L, pos0 + t, Ts);
        else if (L->mix == MIX_CONV) mix_conv(L, Ts);
        else if (L->mix == MIX_MAMBA2) mix_mamba2(L, Ts);
        else mix_gdn(L, Ts);
        probe("mixer", S.f, (NSUInteger)Ts * n);
        const gx_ref none = { 0 };
        addrms_after(none, none, L->has_post_attn ? L->post_attn : none, w, 1.0f, Ts, to);
    }
    G_xo = 0; S.nrm = nrm;
    if (cut) rmsw(S.x, w, 1, S.nrm, n, nst(), T);
}
// Mistral 5: the residual is three streams in S.x, M.tile rows apart (gx_hc). An update waits in S.f
// until the next block reads the streams, so that writing and reading are one pass.
typedef struct { const float *w, *mix; bool first; } gx_upd;   // first: all streams = S.f
static void hc(gx_upd *u, const float *ra, gx_ref na, id<MTLBuffer> ya, const float *rb, gx_ref nb, uint32_t t, uint32_t T) {
    gx_hc_args a = { M.n_embd, M.tile * M.n_embd, nst(), (u->first ? 8u : u->w ? 1u : 0) | (ra ? 2u : 0) | (rb ? 4u : 0), M.eps, { 0 }, { 0 }, { 0 }, { 0 } };
    if (a.flags == 0) return;
    if (u->w) { memcpy(a.mix, u->mix, 36); memcpy(a.w, u->w, 12); }
    if (ra) memcpy(a.ra, ra, 12);
    if (rb) memcpy(a.rb, rb, 12);
    had_key = -1;
    [E setComputePipelineState:P(P_HC, 0)];
    [E setBuffer:S.x offset:(NSUInteger)t * M.n_embd * 4 atIndex:0]; [E setBuffer:S.f offset:0 atIndex:1];
    [E setBuffer:ra ? na.buf : S.f offset:ra ? na.off : 0 atIndex:2]; [E setBuffer:rb ? nb.buf : S.f offset:rb ? nb.off : 0 atIndex:3];
    [E setBuffer:ya ? ya : S.nrm offset:0 atIndex:4]; [E setBuffer:S.side offset:0 atIndex:5]; [E setBytes:&a length:sizeof(a) atIndex:6];
    [E dispatchThreadgroups:sz(T, 1, 1) threadsPerThreadgroup:row_group(M.n_embd, T)];
    tp("streams", 0);
    *u = (gx_upd){ 0 };
}
static void nemo5_layer(const gx_layer *L, uint32_t pos0, uint32_t T, gx_upd *u) {
    const gx_ref none = { nil, 0 };
    const float *side = L->moe ? L->hc_moe : NULL;
    if (T <= M.slice) {
        hc(u, L->hc_mix.read, L->attn_norm, S.nrm, side, L->exp_norm, 0, T);
        if (L->mix == MIX_ATTN) mix_attn(L, pos0, T); else mix_gdp(L, T);
        *u = (gx_upd){ L->hc_mix.write, L->hc_mix.mix, false };
    } else {
        hc(u, NULL, none, nil, side, L->exp_norm, 0, T);
        id<MTLBuffer> nrm = S.nrm;
        for (uint32_t t = 0; t < T; t += M.slice) {
            const uint32_t Ts = T - t < M.slice ? T - t : M.slice;
            S.nrm = S.nrs;
            hc(u, L->hc_mix.read, L->attn_norm, S.nrm, NULL, none, t, Ts);
            if (L->mix == MIX_ATTN) mix_attn(L, pos0 + t, Ts); else mix_gdp(L, Ts);
            *u = (gx_upd){ L->hc_mix.write, L->hc_mix.mix, false };
            S.nrm = nrm;
            hc(u, NULL, none, nil, NULL, none, t, Ts);
        }
    }
    probe(L->mix == MIX_ATTN ? "attention" : "gdp", S.f, (NSUInteger)(T <= M.slice ? T : 1) * M.n_embd);
    if (!L->has_ffn) return;
    hc(u, L->hc_ffn.read, L->ffn_norm, S.nrm, NULL, none, 0, T);
    if (L->moe) ffn_moe(L, T); else ffn_dense(L, T);
    probe("ffn", S.f, (NSUInteger)T * M.n_embd);
    *u = (gx_upd){ L->hc_ffn.write, L->hc_ffn.mix, false };
}
// Encode T tokens at pos0. ids[idx0..] hold them; the greedy next token goes to
// out[out_idx]. all: logits of every position into S.dump.
static void room_for(uint32_t T);
static bool G_written;   // gx_encode leaves the commit to the caller; only for a step that is one command buffer
static id<MTLCommandBuffer> gx_encode(id<MTLBuffer> ids, uint32_t idx0, uint32_t pos0, uint32_t T, uint32_t out_idx, bool all, bool want) {
    sg_cpu_set_phase(T > 1 ? SG_CPU_PHASE_PREFILL : SG_CPU_PHASE_DECODE, pos0 + T, T);
    room_for(T);
    const uint32_t n = M.n_embd;
    G_px.x = NULL; px_new = x_same = false; had_key = -1;   // nothing is packed yet: the last step may have ended before its reader
    if (!G_bo.set) bounce_open();
    G_cb = [G_q commandBuffer];
    // Serial on purpose. In a concurrent encoder this GPU's driver ignores
    // memoryBarrierWithScope/WithResources: one-token runs went wrong even with
    // a barrier after every dispatch, and the same graph is exact when serial.
    E = [G_cb computeCommandEncoder];
    early_open(T);
    tp(NULL, 0);
    embed(ids, idx0, M.nemo5 ? S.f : S.x, T);
    gx_upd upd = { NULL, NULL, true };
    if (G_rows && !M.ink) see_rows(pos0, T);
    probe("embed", S.x, (NSUInteger)T * n);
    if (M.ink) { rms(S.x, M.tok_norm, S.x, n, T); if (G_rows) see_rows(pos0, T); }   // this norm is for words only
    else if (!M.nemo5) rmsw(S.x, M.L[0].attn_norm, 1, S.nrm, n, nst(), T);
    uint64_t hostb = 0, pairs = 0;   // pairs: token-key pairs of the attention layers in this buffer
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        // one submission can hold about 5.75 GiB of host memory resident
        // and one with seconds of work risks the GPU watchdog, above all on a hot GPU
        const uint64_t pr = L->mix == MIX_ATTN ? (uint64_t)T * pos0 : 0;
        const uint64_t hl = (few(T) && G_bo.on[il]) || G_early.on || M.disk ? 0 : L->host_bytes;
        if (hostb + hl > GX_HOST_CB || (pairs > 0 && pairs + pr > 64ull << 20) || (T > 512 && il && il % 10 == 0)) { [E endEncoding]; submit(G_cb); G_cb = [G_q commandBuffer]; E = [G_cb computeCommandEncoder]; hostb = pairs = 0; }
        hostb += hl; pairs += pr;
        if (M.nemo5) { nemo5_layer(L, pos0, T, &upd); continue; }
        if (M.ink) ink_edge(il, T);
        const int tap = G_sp.d != NULL && !G_sp.off ? df_tap(G_sp.d, il) : -1;
        if (tap >= 0) df_tap_rows(G_sp.d, E, tap, S.x, n, T);
        if (M.ink) { ink_layer(L, pos0, T, il >= M.core1 && il < M.core0 + M.passes * (M.core1 - M.core0)); probe("layer", S.x, (NSUInteger)T * n); continue; }
        if (M.loops) {
            const uint32_t past = M.n_in + M.n_rec * M.loops, next = il + 1;
            if (L->mix == MIX_ATTN) mix_attn(L, pos0, T);
            else if (L->mix == MIX_GDP) mix_gdp(L, T);
            else ffn_dense(L, T);
            probe(L->mix == MIX_ATTN ? "attention" : L->mix == MIX_GDP ? "gdp" : "ffn", S.f, (NSUInteger)T * n);
            const bool edge = next >= M.n_in && next <= past && (next - M.n_in) % M.n_rec == 0;
            const gx_layer *to = next < M.n_layer ? &M.L[next] : NULL;
            cnorm(L, to, !edge, T);
            if (!edge) continue;
            const uint32_t k = (next - M.n_in) / M.n_rec;   // loops finished
            if (k > 0) loop_op(2, &M.loop[k - 1], T);
            if (k < M.loops) loop_op(k > 0, &M.loop[k], T);
            probe("loop", S.x, (NSUInteger)T * n);
            if (T > 1) { [E endEncoding]; submit(G_cb); G_cb = [G_q commandBuffer]; E = [G_cb computeCommandEncoder]; hostb = pairs = 0; }
            cnorm(NULL, to, true, T);
            continue;
        }
        const gx_layer *nx = il + 1 < M.n_layer ? &M.L[il + 1] : NULL;
        if (M.single) {
            const gx_ref w = nx ? nx->attn_norm : M.out_norm;
            if (L->mix != MIX_NONE) mix(L, pos0, T, w, nx == NULL ? &M.head : nx->mix == MIX_NONE ? first_ffn(nx) : first_mix(nx));
            else {
                if (L->moe) ffn_moe(L, T); else ffn_dense(L, T);
                probe("ffn", S.f, (NSUInteger)T * n);
                addrms(w, 1.0f, T, nx == NULL ? &M.head : nx->mix == MIX_NONE ? first_ffn(nx) : first_mix(nx));
            }
            continue;
        }
        mix(L, pos0, T, L->ffn_norm, first_ffn(L));
        const gx_ref none = { 0 };
        if (L->beside) ffn_beside(L, T); else if (L->moe) ffn_moe(L, T); else ffn_dense(L, T);
        probe("ffn", S.f, (NSUInteger)T * n);
        addrms_after(L->beside ? L->post_exp : none, L->beside ? L->post_mlp : none, L->has_post_ffn ? L->post_ffn : none, il + 1 < M.n_layer ? M.L[il + 1].attn_norm : M.out_norm, L->out_scale, T, il + 1 < M.n_layer ? first_mix(&M.L[il + 1]) : T == 1 ? &M.head : NULL);
    }
    if (M.ink) ink_mix(S.blk, G_nb, S.x, M.out_q, 1, M.out_norm, S.nrm, nst(), T);
    if (M.nemo5) hc(&upd, M.hc_out, M.out_norm, S.nrm, NULL, (gx_ref){ nil, 0 }, 0, T);
    if (G_sp.d != NULL && !G_sp.off) {
        const int tap = df_tap(G_sp.d, M.n_layer);
        if (tap >= 0) df_tap_rows(G_sp.d, E, tap, S.nrm, nst(), T);
    }
    // S.nrm now holds the output-normed rows
    if (all || G_sp.step) mm(&M.head, S.nrm, 0, nst(), S.logits, 0, M.n_vocab, T);
    else if (want) mm(&M.head, S.nrm, (NSUInteger)(T - 1) * nst(), nst(), S.logits, 0, M.n_vocab, 1);
    if (all || want) {
        if (G_sp.step) for (uint32_t t = 0; t < T; t++) argmax(t, G_sp.top, t);
        else argmax(all ? T - 1 : 0, S.out_id, out_idx);
        tp("argmax", 0);
    }
    if (G_sp.d != NULL && !G_sp.step && !G_sp.off) { df_inject(G_sp.d, E, 0, pos0, T); tp("drafter context", 0); }
    [E endEncoding]; E = nil;
    id<MTLCommandBuffer> cb = G_cb;
    G_cb = nil;
    if (all) {
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:S.logits sourceOffset:0 toBuffer:S.dump destinationOffset:0 size:(NSUInteger)T * M.n_vocab * 4];
        [bl endEncoding];
    } else if (want && S.last != nil && G_sp.rows) {
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:S.logits sourceOffset:0 toBuffer:S.last destinationOffset:0 size:(NSUInteger)(G_sp.step ? T : 1) * M.n_vocab * 4];
        [bl endEncoding];
    }
    if (!G_written) submit(cb);
    return cb;
}
static void done(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) die("GPU command buffer", cb.error.localizedDescription.UTF8String);
    tp_flush();
}

// ---- experts follow the text -----------------------------------------------------
// The experts a text needs change slowly: what the last tokens used is the best
// guess for the next ones. So experts in RAM that are used more than some of the
// same layer in VRAM trade places with them, after the prompt and every GX_MOVE
// tokens. Both pools hold the same layout, so answers do not change by a bit.
#define GX_MOVE 16
#define GX_GAIN 2.0f   // uses in the window; a swap costs about two reads of an expert from RAM
#define GX_MOST 64     // swaps at a time while writing
typedef struct { uint32_t il, cold, hot; float gain; } gx_swap;
#define GX_SWAPS 64     // at a time through the small buffers
static struct { float *heat; uint32_t *seen; id<MTLCommandQueue> q; id<MTLBuffer> use, in[2], out[2]; uint64_t off[2][GX_SWAPS * 3]; uint32_t moved; double t; } G_mv;
static int by_gain(const void *a, const void *b) {
    const gx_swap *x = a, *y = b;
    return x->gain != y->gain ? (x->gain < y->gain ? 1 : -1) : x->il != y->il ? (x->il < y->il ? -1 : 1) : (x->cold > y->cold) - (x->cold < y->cold);
}
static const gx_w *swap_part(const gx_swap *w, size_t j) {   // up, down, gate of swap j / 3; NULL: no such matrix
    const gx_layer *L = &M.L[w[j / 3].il];
    const gx_w *m = j % 3 == 0 ? &L->up : j % 3 == 1 ? &L->down : &L->gate;
    return m->on ? m : NULL;
}
static uint32_t swap_fit(const gx_swap *w, uint32_t n, uint64_t *off) {   // how many swaps fill the small buffers
    uint32_t i = 0;
    for (uint64_t so = 0; i < n && i < GX_SWAPS; i++) {
        uint64_t b = so;
        for (uint32_t k = 0; k < 3; k++) {
            const gx_w *m = swap_part(w, i * 3 + k);
            if (m != NULL) { off[i * 3 + k] = b; b += (m->stride + 255) & ~255ull; }
        }
        if (b > G_mv.in[0].length) break;
        so = b;
    }
    return i;
}
// Spare room: S.a..d, the 8-bit rows and the stage are big because of long blocks and lie
// idle while one token at a time is written. Then they hold copies of the experts the text
// uses most of those in RAM, and one-token steps work in small buffers of their own. The
// next block of a prompt takes the memory back: the originals never left RAM.
#define GX_SPARE 0x40000000u
static struct {
    int on;                       // 0: not looked at yet, -1: no
    bool one, shown;              // S is the small set; at[] points to the copies
    gx_scratch other;             // the set not in use
    uint32_t n[GX_MAXL];          // slots of a layer
    int16_t e[GX_MAXL][GX_MAXE];    // which expert a slot holds, -1: none
    uint32_t h[GX_MAXL][GX_MAXE];    // where its original is
    uint32_t total;
} G_rm;
static void room_open(void) {
    G_rm.on = -1;
    const char *v = getenv("GX_ROOM");
    if ((v != NULL && atoi(v) == 0) || G_sp.on || S.stage[STAGE_DOWN] == nil) return;
    struct { id<MTLBuffer> __unsafe_unretained b; uint64_t used; } rm[] = { { S.stage[STAGE_UP], 0 }, { S.stage[STAGE_DOWN], 0 }, { S.c, 0 }, { S.a, 0 }, { S.b, 0 }, { S.d, 0 }, { S.dw, 0 }, { S.dx, 0 } };
    enum { R = sizeof(rm) / sizeof(rm[0]) };
    // Reserve space at the start of S.stage[STAGE_UP] for gx_fetch1 (one token's active experts)
    // so decode-time cold expert burst copies never collide with room_open() expert copies.
    uint64_t max_stride = 0;
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own == il) {
        const gx_layer *L = &M.L[il];
        if (L->up.stride > max_stride) max_stride = L->up.stride;
        if (L->down.stride > max_stride) max_stride = L->down.stride;
        if (L->gate.on && L->gate.stride > max_stride) max_stride = L->gate.stride;
    }
    const uint64_t f1_res = ((uint64_t)M.n_used * max_stride + 255) & ~255ull;
    if ((getenv("GX_FETCH1") == NULL || atoi(getenv("GX_FETCH1")) != 0) && f1_res > 0 && f1_res <= S.stage[STAGE_UP].length) {
        rm[0].used = f1_res;
        G_fetch1_cap = f1_res;
    }
    uint64_t free = 0, need = 0;
    for (int k = 0; k < R; k++) free += rm[k].b.length - rm[k].used;
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own == il) need += M.L[il].host_bytes;
    if (need == 0) return;
    for (uint32_t il = 0; il < M.n_layer; il++) {
        gx_layer *L = &M.L[il];
        if (!L->moe || L->own != il || L->host_bytes == 0) continue;
        gx_w *w[3] = { &L->up, &L->down, &L->gate };
        uint64_t one = 0;
        for (int k = 0; k < 3; k++) if (w[k]->on) one += w[k]->stride;
        int b = 0;
        for (int k = 1; k < R; k++) if (rm[k].b != nil && rm[k].b.length - rm[k].used > rm[b].b.length - rm[b].used) b = k;
        const uint64_t fit = rm[b].b.length - rm[b].used, cold = L->host_bytes / one;   // a share of the room as the layer's share of the RAM
        uint64_t n = (uint64_t)((double)free * (double)L->host_bytes / (double)need / (double)one + 0.5);
        if (n > cold) n = cold;
        while (n > 0 && n * one + 3 * 256 > fit) n--;
        for (uint32_t i = 0; i < GX_MAXE; i++) G_rm.e[il][i] = -1;
        G_rm.n[il] = (uint32_t)n; G_rm.total += (uint32_t)n;
        for (int k = 0; k < 3; k++) if (n && w[k]->on) { w[k]->ap = rm[b].b; w[k]->apo = rm[b].used; rm[b].used += (n * w[k]->stride + 255) & ~255ull; }
    }
    if (G_rm.total == 0) return;
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].own != il) {
        const gx_layer *o = &M.L[M.L[il].own];
        M.L[il].up = o->up; M.L[il].down = o->down; M.L[il].gate = o->gate;
    }
    G_rm.other = S;
    const NSUInteger wide = S.pack.length / 32 * 4, c = (NSUInteger)M.n_embd * M.n_used * 4;   // a row of a..d, as in scratch()
    G_rm.other.a = vram(3 * wide); G_rm.other.b = vram(wide); G_rm.other.d = vram(wide); G_rm.other.c = vram(c > wide ? c : wide);
    G_rm.on = 1;
}
// at[] shows the copies or, as while experts move, only the originals. Nothing may be in flight.
static void room_show(bool show) {
    if (G_rm.on != 1 || show == G_rm.shown) return;
    for (uint32_t il = 0; il < M.n_layer; il++) for (uint32_t i = 0; i < G_rm.n[il]; i++) if (G_rm.e[il][i] >= 0) {
        uint32_t *at = (uint32_t *)M.L[il].up.at.contents + G_rm.e[il][i];
        if (show) { G_rm.h[il][i] = *at; *at = GX_SPARE | i; } else *at = G_rm.h[il][i];
    }
    G_rm.shown = show;
}
static void room_for(uint32_t T) {   // before T tokens are encoded
    if (G_rm.on != 1 || G_rm.one == (T == 1)) return;
    if (T > 1) {
        id<MTLCommandBuffer> cb = [G_q commandBuffer];
        [cb commit]; [cb waitUntilCompleted];
        room_show(false);
        memset(G_rm.e, -1, sizeof(G_rm.e));
    }
    const gx_scratch s = S;
    S = G_rm.other; G_rm.other = s;
    S.f = s.f; S.side = s.side; S.last = s.last; S.nrm = s.nrm;
    G_rm.one = T == 1;
}
// n swaps, all of different experts, through small shared buffers. The GPU never maps
// the big pools for it: that costs up to 18 ms a submission and throws out what writing
// has mapped. While one batch leaves both pools, the batch before it enters them, so
// PCIe carries data both ways at once and the CPU copies meanwhile.
static void swap_run(const gx_swap *w, uint32_t n) {
    const gx_swap *old = w;
    uint32_t no = 0;   // the batch before
    for (uint32_t i = 0, k = 0; i < n || no; k ^= 1) @autoreleasepool {
        const gx_swap *new = w + i;
        const uint32_t nn = swap_fit(new, n - i, G_mv.off[k]), o = k ^ 1;
        id<MTLCommandBuffer> cb[2] = { nil, nil };
        for (int in = 0; in < 2; in++) {
            if ((in ? no : nn) == 0) continue;
            cb[in] = [in ? G_mv.q : G_q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb[in] blitCommandEncoder];
            const gx_swap *b = in ? old : new;
            for (size_t j = 0; j < (size_t)(in ? no : nn) * 3; j++) {
                const gx_w *m = swap_part(b, j);
                if (m == NULL) continue;
                const uint32_t hot = b[j / 3].hot;
                if (hot & GX_SPARE) {   // a copy, nothing comes back
                    if (in) [bl copyFromBuffer:G_mv.in[o] sourceOffset:G_mv.off[o][j] toBuffer:m->ap destinationOffset:m->apo + (hot & ~GX_SPARE) * m->stride size:m->stride];
                    continue;
                }
                const NSUInteger v = m->r.off + (NSUInteger)((const uint32_t *)m->at.contents)[hot] * m->stride;
                if (in) [bl copyFromBuffer:G_mv.in[o] sourceOffset:G_mv.off[o][j] toBuffer:m->r.buf destinationOffset:v size:m->stride];
                else [bl copyFromBuffer:m->r.buf sourceOffset:v toBuffer:G_mv.out[k] destinationOffset:G_mv.off[k][j] size:m->stride];
            }
            [bl endEncoding]; [cb[in] commit];
        }
        uint8_t *to = G_mv.in[k].contents;
        const uint8_t *from = G_mv.out[o].contents;
        const uint64_t *ot = G_mv.off[k], *of = G_mv.off[o];
        sg_cpu_apply_io(SG_CPU_PHASE_DECODE, (size_t)(nn + no) * 3, ^(size_t p) {
            const bool in = p < (size_t)nn * 3;
            const size_t j = in ? p : p - (size_t)nn * 3;
            const gx_swap *b = in ? new : old;
            const gx_w *m = swap_part(b, j);
            if (m == NULL || (!in && b[j / 3].hot & GX_SPARE)) return;
            uint8_t *h = (uint8_t *)m->host.contents + (uint64_t)(((const uint32_t *)m->at.contents)[b[j / 3].cold] & 0x7fffffffu) * m->stride;
            if (in) memcpy(to + ot[j], h, m->stride); else memcpy(h, from + of[j], m->stride);
        });
        for (int in = 0; in < 2; in++) if (cb[in] != nil) done(cb[in]);
        old = new; no = nn; i += nn;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (w[i].hot & GX_SPARE) { G_rm.e[w[i].il][w[i].hot & ~GX_SPARE] = (int16_t)w[i].cold; continue; }
        uint32_t *at = M.L[w[i].il].up.at.contents;   // one table for the three matrices
        const uint32_t c = at[w[i].cold]; at[w[i].cold] = at[w[i].hot]; at[w[i].hot] = c;
        if (M.disk) G_dk.owner[w[i].il * M.n_exp + (c & 0x7fffffffu)] = (int16_t)w[i].hot;
    }
}
static uint32_t take_slot(const gx_layer *L, uint32_t e) {
    const uint32_t il = (uint32_t)(L - M.L);
    uint32_t *at = L->up.at.contents, best = 0;
    int16_t *owner = G_dk.owner + (size_t)il * M.n_exp;
    uint64_t low = UINT64_MAX;
    for (uint32_t s = 0; s < L->n_ram; s++) {
        const uint32_t o = (uint32_t)owner[s], st = G_dk.stamp[il * M.n_exp + o];
        if (st == G_dk.clock && G_dk.clock) continue;   // this token's
        const uint64_t v = st | (at[o] >> 31 ? 1ull << 32 : 0);   // copies first
        if (v < low) { low = v; best = s; }
    }
    const uint32_t file = at[e] & 0x7fffffffu, o = (uint32_t)owner[best];
    if (at[o] >> 31) at[o] = file | 0x80000000u; else G_rm.h[il][at[o] & ~GX_SPARE] = file | 0x80000000u;
    at[e] = best | 0x80000000u;
    owner[best] = (int16_t)e; owner[file] = (int16_t)o;
    return best;
}
// After a prompt: experts in the file that it used more than some in RAM change places with them.
static void disk_follow(void) {
    const uint32_t N = M.n_layer * M.n_exp;
    struct mv { const gx_layer *L; uint32_t e, slot; } *mv = malloc(N * sizeof(*mv));
    uint32_t n = 0;
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        if (!L->moe || !L->host_bytes) continue;
        uint32_t *at = L->up.at.contents;
        const float *h = G_mv.heat + il * M.n_exp;
        float top = 1e-9f;
        for (uint32_t e = 0; e < M.n_exp; e++) if (h[e] > top) top = h[e];
        for (uint32_t e = 0; e < M.n_exp; e++) G_dk.stamp[il * M.n_exp + e] = G_dk.clock + 1 + (uint32_t)(h[e] / top * 1000);
        int16_t *owner = G_dk.owner + (size_t)il * M.n_exp;
        for (;;) {
            int c = -1, v = -1;
            for (uint32_t e = 0; e < M.n_exp; e++) if (at[e] >> 31) {
                if ((at[e] & 0x7fffffffu) >= L->n_ram) { if (c < 0 || h[e] > h[c]) c = (int)e; }
                else if (v < 0 || h[e] < h[v]) v = (int)e;
            }
            if (c < 0 || v < 0 || h[c] - h[v] < GX_GAIN / 2) break;
            const uint32_t a = at[v]; at[v] = at[c]; at[c] = a;
            owner[at[v] & 0x7fffffffu] = (int16_t)v; owner[a & 0x7fffffffu] = (int16_t)c;
            mv[n++] = (struct mv){ L, (uint32_t)c, a & 0x7fffffffu };
        }
    }
    G_dk.clock += 1002;
    if (n) sg_cpu_apply_io(SG_CPU_PHASE_PREFILL, n, ^(size_t i) {
        const gx_w *ws[3] = { &mv[i].L->up, &mv[i].L->down, &mv[i].L->gate };
        for (int k = 0; k < 3; k++) if (ws[k]->on) expert_load(ws[k], mv[i].e, 0, ws[k]->n_out, (uint8_t *)ws[k]->host.contents + mv[i].slot * ws[k]->stride);
    });
    free(mv);
}
// GX_TRACE=file: the use counts after every prompt tile and token, for tools/expert_sim.c
static void trace_use(void) {
    static FILE *f;
    static id<MTLBuffer> b;
    if (getenv("GX_TRACE") == NULL || S.use == nil) return;
    const uint32_t N = M.n_layer * M.n_exp;
    if (f == NULL) { f = fopen(getenv("GX_TRACE"), "wb"); b = [G_dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared]; }
    if (f == NULL || b == nil) die("GX_TRACE", "cannot write");
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:S.use sourceOffset:0 toBuffer:b destinationOffset:0 size:N * 4];
    [bl endEncoding]; [cb commit]; done(cb);
    if (fwrite(b.contents, 4, N, f) != N || fflush(f)) die("GX_TRACE", "cannot write");
}
// Nothing may be in flight. keep: how much of the older counts still matters;
// prompt: the counts since the last call are a prompt's and weigh as 64 tokens do.
static void follow(float keep, uint32_t prompt) {
    static int on = -1;
    if (on < 0) on = getenv("GX_FOLLOW") == NULL || atoi(getenv("GX_FOLLOW")) != 0;
    if (!on || S.stage[STAGE_DOWN] == nil || M.n_exp == 0) return;
    early_drop();
    const double t0 = now_s();
    const uint32_t N = M.n_layer * M.n_exp;
    if (G_mv.heat == NULL) {
        G_mv.heat = calloc(N, sizeof(float)); G_mv.seen = calloc(N, 4);
        G_mv.use = [G_dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        uint64_t one = 0;
        for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe) {
            const uint64_t b = M.L[il].up.stride + M.L[il].down.stride + (M.L[il].gate.on ? M.L[il].gate.stride : 0) + 768;
            if (b > one) one = b;
        }
        const uint64_t buf = one > 32ull << 20 ? one : 32ull << 20;
        for (int k = 0; k < 2; k++) {
            G_mv.in[k] = [G_dev newBufferWithLength:buf options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
            G_mv.out[k] = [G_dev newBufferWithLength:buf options:MTLResourceStorageModeShared];
        }
        G_mv.q = [G_dev newCommandQueue];
        if (G_mv.heat == NULL || G_mv.seen == NULL || G_mv.use == nil || G_mv.in[1] == nil || G_mv.out[1] == nil || G_mv.in[0] == nil || G_mv.out[0] == nil || G_mv.q == nil) die("experts", "out of memory");
    }
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:S.use sourceOffset:0 toBuffer:G_mv.use destinationOffset:0 size:N * 4];
    [bl endEncoding]; [cb commit]; done(cb);
    const uint32_t *use = G_mv.use.contents;
    const float w = prompt > 64 ? 64.0f / (float)prompt : 1;
    for (uint32_t i = 0; i < N; i++) G_mv.heat[i] *= keep;
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe)
        for (uint32_t e = 0; e < M.n_exp; e++) {
            const uint32_t i = il * M.n_exp + e;
            G_mv.heat[M.L[il].own * M.n_exp + e] += w * (float)(use[i] - G_mv.seen[i]);
            G_mv.seen[i] = use[i];
        }
    if (G_rm.on == 0) room_open();
    if (prompt) room_for(1);   // blocks of the prompt are done with it
    room_show(false);
    if (M.disk && prompt) disk_follow();
    static gx_swap sw[GX_MAXL * GX_MAXE];
    uint32_t n = 0;
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        if (!L->moe || L->own != il || L->host_bytes == 0) continue;
        const uint32_t *at = L->up.at.contents;
        const float *h = G_mv.heat + il * M.n_exp;
        uint8_t used[GX_MAXE] = { 0 }, taken[GX_MAXE] = { 0 };
        const uint32_t spare = G_rm.on == 1 ? G_rm.n[il] : 0;
        for (uint32_t i = 0; i < spare; i++) if (G_rm.e[il][i] >= 0) used[G_rm.e[il][i]] = 1;
        while (n < GX_MAXL * GX_MAXE) {   // hottest in RAM against coldest in VRAM or among the copies, which cost half
            int c = -1, v = -1, k = -1;
            for (uint32_t i = 0; i < spare; i++) if (!taken[i] && (k < 0 || (G_rm.e[il][k] >= 0 && (G_rm.e[il][i] < 0 || h[G_rm.e[il][i]] < h[G_rm.e[il][k]])))) k = (int)i;
            for (uint32_t e = 0; e < M.n_exp; e++) if (!used[e]) {
                if (at[e] >> 31) { if ((at[e] & 0x7fffffffu) < L->n_ram && (c < 0 || h[e] > h[c])) c = (int)e; }
                else if (v < 0 || h[e] < h[v]) v = (int)e;
            }
            if (c >= 0 && k >= 0) {
                const float g = h[c] - (G_rm.e[il][k] >= 0 ? h[G_rm.e[il][k]] : 0);
                if (g >= GX_GAIN / 2 && (v < 0 || 2 * g >= h[c] - h[v])) {
                    used[c] = taken[k] = 1;
                    sw[n++] = (gx_swap){ il, (uint32_t)c, GX_SPARE | (uint32_t)k, 2 * g };
                    continue;
                }
            }
            if (c < 0 || v < 0 || h[c] - h[v] < GX_GAIN) break;
            used[c] = used[v] = 1;
            sw[n++] = (gx_swap){ il, (uint32_t)c, (uint32_t)v, h[c] - h[v] };
        }
    }
    qsort(sw, n, sizeof(*sw), by_gain);
    if (!prompt && n > GX_MOST) n = GX_MOST;
    swap_run(sw, n);
    room_show(true);
    G_mv.moved += n; G_mv.t += now_s() - t0;
}
static void dump_rows(FILE *f, uint32_t T) {
    float *l = S.dump.contents;
    if (M.softcap > 0) for (size_t i = 0; i < (size_t)T * M.n_vocab; i++) l[i] = M.softcap * tanhf(l[i] / M.softcap);
    fwrite(l, 4, (size_t)T * M.n_vocab, f);
}

// prefill ids[0..np), then ng greedy tokens; returns seconds in *tp, *tg
static uint32_t G_from;   // --dump-from: tiles that end before this position leave no logits
static void gx_run(uint32_t np, uint32_t ng, FILE *dump, double *tp, double *tg) {
    const uint32_t every = getenv("GX_PROGRESS") ? (uint32_t)atoi(getenv("GX_PROGRESS")) : 0;   // tokens between progress lines
    double t0 = now_s();
    for (uint32_t p = 0, T; p < np; p += T) @autoreleasepool {
        T = step(p, np - p < M.tile ? np - p : M.tile);
        const double tt = now_s();
        G_early.next = np - p - T < M.tile ? np - p - T : M.tile;
        id<MTLCommandBuffer> cb = gx_encode(S.ids, p, p, T, 0, dump != NULL && p + T > G_from, p + T == np);
        done(cb); trace_use();
        if (dump != NULL && p + T > G_from) dump_rows(dump, T);
        if (every && (p + T) / every > p / every) { printf("genx: at %u tokens, %.2f s\n", p + T, now_s() - t0); fflush(stdout); }
        if (p + T < np) sg_pace(now_s() - tt);
    }
    *tp = now_s() - t0;
    if (np > 1 && ng > 0) tp_report("prompt");
    t0 = now_s();
    id<MTLCommandBuffer> fly[GX_AHEAD] = { nil };
    if (ng > 1) follow(0, np);
    for (uint32_t i = 0; i < ng; i++) @autoreleasepool {
        if (i > 0 && i % GX_MOVE == 0 && S.stage[STAGE_DOWN] != nil) {
            for (int k = 0; k < GX_AHEAD; k++) if (fly[k] != nil) { done(fly[k]); fly[k] = nil; }
            follow(0.8f, 0);
        }
        if (fly[i % GX_AHEAD] != nil) done(fly[i % GX_AHEAD]);
        G_skim.step = i % GX_SKIM;
        fly[i % GX_AHEAD] = gx_encode(S.out_id, i, np + i, 1, i + 1, dump != NULL, true);
        if (dump != NULL || TP.on || gx_trace_on()) done(fly[i % GX_AHEAD]);
        trace_use();
        if (dump != NULL) { done(fly[i % GX_AHEAD]); dump_rows(dump, 1); }
    }
    for (int i = 0; i < GX_AHEAD; i++) if (fly[i] != nil) done(fly[i]);
    *tg = now_s() - t0;
    if (G_bo.n && ng > 1) printf("genx: cold experts of %u layers %s by the CPU\n", G_bo.n, M.disk ? "read" : "copied");
    if (G_mv.moved) printf("genx: %u experts moved to VRAM in %.2f s\n", G_mv.moved, G_mv.t);
    if (M.disk) disk_show(ng);
}

// ---- drafts ------------------------------------------------------------------
// the drafter's matrices through the 8-bit kernels (df_fast)
static id<MTLComputePipelineState> spec_mv(uint32_t type, uint32_t T, uint32_t *C) {
    const int k = mvd_kind(T);
    *C = MVD_C[k];
    return mvd_of(type, k);
}
static void spec_pack(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> p, id<MTLBuffer> z, uint32_t n_in, uint32_t rows) {
    const uint32_t a[2] = { n_in, n_in / 32 };
    [enc setComputePipelineState:P(P_MVDXP, 0)];
    [enc setBuffer:p offset:0 atIndex:0]; [enc setBuffer:z offset:0 atIndex:1]; [enc setBytes:a length:8 atIndex:2];
    [enc dispatchThreads:sz(n_in / 32, rows, 1) threadsPerThreadgroup:sz(32, 1, 1)];
}
static struct { uint32_t steps, tried, kept, looked, found, right; double t_draft, t_step; } G_sp_n;   // looked: steps with drafts from the text
static gx_w G_draft_head;   // the output matrix, only the first rows: token ids are sorted by how common they are
// path NULL: drafts from the text alone; false: not for this model
static bool spec_open(const char *path) {
    if (M.loops) { if (path == NULL) return false; die(path, "drafts are not supported for looped layers"); }
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        if (L->mix == MIX_ATTN || L->mix == MIX_NONE || (L->mix == MIX_GDN && M.s_head == 128)) continue;
        if (path == NULL) return false;
        die(path, "drafts are not supported for this kind of layer");
    }
    if (path != NULL) {
        G_sp.d = df_open(G_dev, G_q, path, M.n_embd, M.n_vocab, M.tile < GX_SPEC ? GX_SPEC : M.tile);
        if (G_sp.d == NULL) die(path, "cannot be used as a drafter");
        if (!df_residual(G_sp.d)) die(path, "reads the attention input, which this model's path does not keep");
    }
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        if (M.ink) {
            const uint32_t kd = L->nkv * L->hd;
            G_sp.ic[il] = vram((NSUInteger)GX_SPEC * (2 * kd + 2 * M.n_embd) * 4);
        }
        if (L->mix == MIX_GDN) for (int u = 0; u < 2; u++) {
            G_sp.x[il][u] = vram((NSUInteger)GX_SPEC * L->qkv.n_out * 4); G_sp.c[il][u] = vram((NSUInteger)GX_SPEC * L->qkv.n_out * 4);
            G_sp.g[il][u] = vram((NSUInteger)GX_SPEC * M.s_nv * 8);
        }
    }
    G_sp.unit = 0.025; G_sp.dcost = 0.01; G_sp.hoped = G_sp.came = 4;
    G_sp.ids = [G_dev newBufferWithLength:(GX_SPEC + DF_MAX_BLOCK) * 4 options:MTLResourceStorageModeShared];
    G_sp.top = [G_dev newBufferWithLength:GX_SPEC * 4 options:MTLResourceStorageModeShared];
    G_sp.on = true;
    G_sp.look = getenv("GX_LOOKUP") == NULL || atoi(getenv("GX_LOOKUP")) != 0;
    if (path == NULL) return true;
    if (getenv("GX_DRAFT8") == NULL || atoi(getenv("GX_DRAFT8")) != 0) df_fast(G_sp.d, spec_mv, spec_pack);
    M.vram += df_vram(G_sp.d);
    G_draft_head = M.head;
    const uint32_t def_lim = (M.ink || df_is_dspark(G_sp.d)) ? M.n_vocab : 98304;
    const uint32_t lim = getenv("GX_DRAFT_V") ? (uint32_t)atoi(getenv("GX_DRAFT_V")) : def_lim;
    if (lim >= 2048 && lim < M.n_vocab) { G_draft_head.n_out = lim; df_limit(G_sp.d, lim); }
    G_sp.B = getenv("GX_DRAFT_B") ? (uint32_t)atoi(getenv("GX_DRAFT_B")) : 8;   // drafters made for blocks of 16 lose little with 8
    if (G_sp.B < 2 || G_sp.B > df_block(G_sp.d)) G_sp.B = df_block(G_sp.d);
    G_sp.nd = df_sample_from_anchor(G_sp.d) ? (G_sp.B < GX_SPEC - 1 ? G_sp.B : GX_SPEC - 1) : ((G_sp.B < GX_SPEC ? G_sp.B : GX_SPEC) - 1);
    return true;
}
// The accepted rows of the last step go into the recurrent state and the drafter's
// context; needed before anything but another step.
static void spec_context(uint32_t pos) { if (G_sp.keep > 0 && G_sp.d != NULL) df_inject(G_sp.d, E, 0, pos - G_sp.keep, G_sp.keep); }
static void spec_flush(uint32_t pos) {
    if (G_sp.keep == 0) return;
    G_cb = [G_q commandBuffer]; E = [G_cb computeCommandEncoder];
    spec_context(pos);
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        if (L->mix == MIX_GDN) gdn_redo(L, 0);
        if (M.ink) {
            const uint32_t kd = L->nkv * L->hd, n = M.n_embd;
            ink_conv_keep(L, 0, 2 * kd, G_sp.keep);
            ink_conv_keep(L, 2 * kd, n, G_sp.keep);
            ink_conv_keep(L, 2 * kd + n, n, G_sp.keep);
        }
    }
    [E endEncoding]; E = nil;
    id<MTLCommandBuffer> cb = G_cb;
    G_cb = nil;
    submit(cb); done(cb);
    G_sp.keep = 0;
}
typedef uint32_t (*spec_pick)(uint32_t row, void *u);   // the token after a row of a step, asked for in order
// One step: token `last` at pos and the drafts after it, at most `most` rows.
// out: the tokens that follow, returned: how many. All but the last one have been
// run. A draft is kept when it is the token pick gives, so drafting does not
// change what is written or how likely it is. GX_SPEC_T: fixed length; else the
// one expected to give the most tokens a second.
static uint32_t spec_step(uint32_t last, uint32_t pos, uint32_t most, spec_pick pick, void *u, uint32_t *out) {
    static const double shape[GX_SPEC + 1] = { 0, 0.68, 0.77, 0.96, 1, 1.25, 1.28, 1.58, 1.62 };   // a step of T tokens next to one of 4
    // Experts in RAM: every token reads its own, so a step costs as much as its tokens one by one
    // (Gemma 4 26B: 49, 96 and 144 ms for 1, 2 and 3), and a draft can save next to nothing.
    static bool ram;
    static int fix = -1, trace;
    if (fix < 0) {
        for (uint32_t il = 0; il < M.n_layer; il++) ram |= M.L[il].moe && M.L[il].host_bytes;
        fix = getenv("GX_SPEC_T") ? atoi(getenv("GX_SPEC_T")) : 0; trace = getenv("GX_SPEC_TRACE") != NULL;
    }
    uint32_t *ids = G_sp.ids.contents, *blk = ids + GX_SPEC, draft[DF_MAX_BLOCK], seen[GX_SPEC];
    const uint32_t *top = G_sp.top.contents, nd = G_sp.nd < most ? G_sp.nd : most - 1;
    float pr[DF_MAX_BLOCK], ps[GX_SPEC];
    const double ta = now_s();
    // Drafts from the text cost nothing: they are taken if they promise more than a step with
    // the drafter gave lately, or than one plain token.
    const bool text = G_sp.look && !ram && G_lk.n == pos && lk_add(&G_lk, &last, 1);
    uint32_t ns = text ? lk_find(&G_lk, most - 1, seen, ps) : 0, by_text = 0;
    for (uint32_t i = 0; i < ns; i++) if (seen[i] >= M.n_vocab) ns = i;   // a picture
    {
        double sum = 1, p = 1, best = G_sp.d != NULL ? (G_sp.got_n + 3) / (G_sp.got_s + G_sp.dcost + G_sp.unit) : 1 / (G_sp.unit * shape[1]);
        for (uint32_t t = 2; t <= ns + 1; t++) {
            sum += p *= ps[t - 2];
            const double v = sum / (G_sp.unit * shape[t]);
            if (v > best) { best = v; by_text = t; }
        }
    }
    id<MTLCommandBuffer> first = nil;
    uint32_t T = 1;
    if (by_text > 0) {
        if (G_sp.d != NULL && G_sp.keep > 0) {   // the drafter goes on reading
            G_cb = [G_q commandBuffer]; E = [G_cb computeCommandEncoder];
            spec_context(pos);
            [E endEncoding]; E = nil;
            first = G_cb; G_cb = nil;
            submit(first);
        }
        T = by_text;
        memcpy(draft, seen, (T - 1) * 4ul);
    } else if (G_sp.d == NULL) {   // a plain token
        spec_flush(pos);
        const NSUInteger at = M.n_ctx + 1;   // [0, n_ctx) may hold what was written
        id<MTLCommandBuffer> cb = G_sp.held_pos == pos ? G_sp.held : nil;
        G_sp.held = nil;
        G_sp.last_T = 1;
        ids[0] = last;
        if (cb != nil) submit(cb); else cb = gx_encode(G_sp.ids, 0, pos, 1, at, false, true);
        // The next step is most often another one of these: its commands are written while this one runs,
        // and it starts as soon as its token is known. If it is another kind they are dropped.
        if (!ram && !TP.on && !G_see && G_rows == 0 && pos + 2 < M.n_ctx) {
            G_written = true;
            G_sp.held = gx_encode(G_sp.ids, 0, pos + 1, 1, at, false, true); G_sp.held_pos = pos + 1;
            G_written = false;
        }
        done(cb);
        out[0] = pick ? pick(0, u) : ((const uint32_t *)S.out_id.contents)[at];
        if (ns > 0) lk_learn(&G_lk, 1, out[0] == seen[0]);
        const double t = now_s() - ta;
        G_sp.unit += 0.2 * (t / shape[1] - G_sp.unit);
        G_sp_n.steps++; G_sp_n.t_step += t;
        return 1;
    } else if (nd > 0) {
        G_cb = [G_q commandBuffer]; E = [G_cb computeCommandEncoder];
        tp(NULL, 0);
        spec_context(pos);
        blk[0] = last;
        for (uint32_t i = 1; i < G_sp.B; i++) blk[i] = df_mask(G_sp.d);
        embed(G_sp.ids, GX_SPEC, df_rows(G_sp.d), df_has_mask_embd(G_sp.d) ? 1 : G_sp.B);
        df_draft(G_sp.d, E, pos, G_sp.B);
        tp("draft layers", 0);
        G_px.x = NULL;
        const uint32_t h_off = df_sample_from_anchor(G_sp.d) ? 0 : M.n_embd;
        const uint32_t top_T = df_sample_from_anchor(G_sp.d) ? nd : nd + 1;
        mm(&G_draft_head, df_hidden(G_sp.d), h_off, M.n_embd, df_logits(G_sp.d), 0, M.n_vocab, nd);
        df_anchor(G_sp.d, last);
        df_top(G_sp.d, E, top_T);
        tp("draft head", 0);
        [E endEncoding]; E = nil;
        id<MTLCommandBuffer> cb = G_cb;
        G_cb = nil;
        submit(cb); done(cb);
        if (!df_pick(G_sp.d, last, top_T, draft, pr)) die("drafter", "no choice");
    } else spec_flush(pos);
    const double tb = now_s();
    if (!by_text) {
        double sum = 1, p = 1, best = 0;
        for (uint32_t t = 1; t <= nd + 1; t++) {   // t - 1 drafts
            if (t > 1) sum += p *= pr[t - 2] * fmin(1, G_sp.came / G_sp.hoped);
            const double v = sum / (G_sp.dcost + G_sp.unit * (ram ? 0.25 * t : shape[t]));
            if (v > best) { best = v; T = t; }
        }
        if (fix) T = (uint32_t)fix < nd + 1 ? (uint32_t)fix : nd + 1;
    }
    ids[0] = last;
    memcpy(ids + 1, draft, (T - 1) * 4ul);
    G_sp.step = true;
    G_sp.last_T = T;
    id<MTLCommandBuffer> cb = gx_encode(G_sp.ids, 0, pos, T, 0, false, true);
    G_sp.step = false; G_sp.cur ^= 1;
    if (first != nil) done(first);
    done(cb);
    const double tc = now_s();
    uint32_t a = 0;
    for (;; a++) {
        out[a] = pick ? pick(a, u) : top[a];
        if (a + 1 == T || out[a] != draft[a]) break;
    }
    G_sp.keep = a + 1;
    if (ns > 0) {   // out[0, a] is the text, whoever drafted it
        uint32_t m = 0;
        while (m < ns && m <= a && seen[m] == out[m]) m++;
        lk_learn(&G_lk, m <= a ? m + 1 : m, m);
    }
    if (text) lk_add(&G_lk, out, a);
    if (trace) {
        fprintf(stderr, "spec: at %u T %u kept %u draft %.1f ms step %.1f ms  %s", pos, T, a, 1e3 * (tb - ta), 1e3 * (tc - tb), by_text ? "text" : "p");
        for (uint32_t i = 0; i < (by_text ? ns : nd); i++) fprintf(stderr, " %.2f%s", by_text ? ps[i] : pr[i], i < a ? "+" : i + 1 < T ? "-" : "");
        fprintf(stderr, "\n");
    }
    if (by_text) { G_sp_n.looked++; G_sp_n.found += T - 1; G_sp_n.right += a; }
    else {
        for (uint32_t i = 0; i <= a && i + 1 < T; i++) { G_sp.hoped = 0.97 * G_sp.hoped + pr[i]; G_sp.came = 0.97 * G_sp.came + (i < a); }
        if (nd > 0) { G_sp.dcost += 0.2 * (tb - ta - G_sp.dcost); G_sp.got_n = 0.9 * G_sp.got_n + a + 1; G_sp.got_s = 0.9 * G_sp.got_s + tc - ta; }
    }
    if (by_text || nd > 0) G_sp.unit += 0.2 * ((tc - tb) / (ram ? 0.25 * T : shape[T]) - G_sp.unit);
    G_sp_n.steps++; G_sp_n.tried += T - 1; G_sp_n.kept += a; G_sp_n.t_draft += tb - ta; G_sp_n.t_step += tc - tb;
    return a + 1;
}
static void spec_report(void) {
    const double n = fmax(G_sp_n.steps, 1);
    printf("genx: drafts: %u steps, %.2f tokens a step, %u of %u drafts kept, draft %.1f ms, step %.1f ms\n",
           G_sp_n.steps, 1 + G_sp_n.kept / n, G_sp_n.kept, G_sp_n.tried, 1e3 * G_sp_n.t_draft / n, 1e3 * G_sp_n.t_step / n);
    if (G_sp_n.looked) printf("genx: %u of the steps with drafts from the text, %u of %u kept\n", G_sp_n.looked, G_sp_n.right, G_sp_n.found);
    memset(&G_sp_n, 0, sizeof(G_sp_n));
}
// Greedy decode of ng tokens with drafts, after gx_run(np, 0).
static void gx_run_spec(uint32_t np, uint32_t ng, double *tg) {
    uint32_t *oid = S.out_id.contents, pos = np, got = 0;
    const double t0 = now_s();
    if (G_sp.look) lk_set(&G_lk, S.ids.contents, np);
    follow(0, np);
    for (uint32_t moved = 0; got < ng;) @autoreleasepool {
        uint32_t out[GX_SPEC];
        if (got - moved >= GX_MOVE) { follow(0.8f, 0); moved = got; }
        const uint32_t n = spec_step(oid[got], pos, GX_SPEC, NULL, NULL, out);
        pos += n;
        for (uint32_t i = 0; i < n && got < ng; i++) oid[++got] = out[i];
    }
    spec_flush(pos);
    *tg = now_s() - t0;
    spec_report();
    if (G_mv.moved) printf("genx: %u experts moved to VRAM in %.2f s\n", G_mv.moved, G_mv.t);
}

// recurrent state and usage counts back to zero; KV rows are overwritten in place
static void reset_state(void) {
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_ref r[2] = { M.L[il].conv_state, M.L[il].ssm_state };
        for (int i = 0; i < 2; i++) if (r[i].buf != nil) [bl fillBuffer:r[i].buf range:NSMakeRange(0, r[i].buf.length) value:0];
    }
    if (S.use != nil) [bl fillBuffer:S.use range:NSMakeRange(0, S.use.length) value:0];
    [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (G_mv.seen != NULL) memset(G_mv.seen, 0, (size_t)M.n_layer * M.n_exp * 4);
}
// add this run's expert uses to the file; bench runs (synthetic ids) do not
static void save_use(const char *path) {
    const uint32_t N = M.n_layer * M.n_exp;
    id<MTLBuffer> b = [G_dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:S.use sourceOffset:0 toBuffer:b destinationOffset:0 size:N * 4];
    [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    uint32_t *u = b.contents, *old = calloc(N, 4);
    FILE *f = fopen(path, "rb");
    if (f) { if (fread(old, 4, N, f) == N) for (uint32_t i = 0; i < N; i++) u[i] += old[i]; fclose(f); }
    free(old);
    if ((f = fopen(path, "wb")) == NULL || fwrite(u, 4, N, f) != N) die(path, "cannot write");
    fclose(f);
}
// ---- serve: one loaded model, one conversation ----------------------------------
// The protocol is described at ml_serve in metal_backend.m. K/V rows stay where
// they are; what the recurrent layers carry is copied at a few positions, and a
// prompt resumes at the last of them that lies inside the text it shares with
// the conversation so far.
#define GX_CKPTS 4   // start of the last prompt tile, one token before the prompt's end, its end, the answer's end
typedef struct { uint32_t pos; id<MTLBuffer> b; } gx_ckpt;
static NSUInteger state_bytes(void) {
    NSUInteger n = 0;
    for (uint32_t il = 0; il < M.n_layer; il++) n += M.L[il].conv_state.buf.length + M.L[il].ssm_state.buf.length;
    return n;
}
static void state_copy(gx_ckpt *c, bool save) {
    id<MTLCommandBuffer> cb = [G_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    NSUInteger o = 0;
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_ref r[2] = { M.L[il].conv_state, M.L[il].ssm_state };
        for (int i = 0; i < 2; i++) if (r[i].buf != nil) {
            const NSUInteger n = r[i].buf.length;
            if (save) [bl copyFromBuffer:r[i].buf sourceOffset:0 toBuffer:c->b destinationOffset:o size:n];
            else [bl copyFromBuffer:c->b sourceOffset:o toBuffer:r[i].buf destinationOffset:0 size:n];
            o += n;
        }
    }
    [bl endEncoding]; [cb commit];
    done(cb);
}
static void ckpt(gx_ckpt *c, uint32_t pos) { state_copy(c, true); c->pos = pos; }
// Does every sliding window still hold the rows position p needs? They are
// overwritten a ring length later; high: the furthest position written.
static bool rows_there(uint32_t p, uint32_t high) {
    for (uint32_t il = 0; il < M.n_layer; il++) {
        const gx_layer *L = &M.L[il];
        if (L->mix == MIX_ATTN && L->rows < M.n_ctx && (uint64_t)high + L->win > (uint64_t)p + L->rows) return false;
    }
    return true;
}
// A short request that has nothing to do with a long conversation (apps ask for
// a title next to the first question) runs in the last GX_SIDE rows of the K/V
// buffers, so the conversation does not have to be read again.
#define GX_SIDE 8192u
static void side_rows(bool on) {
    for (uint32_t il = 0; il < M.n_layer; il++) {
        gx_layer *L = &M.L[il];
        if (L->mix != MIX_ATTN) continue;
        const NSUInteger row = L->q8 ? (NSUInteger)L->nkv * L->hd / 32 * 36 : (NSUInteger)L->nkv * L->hd * 2;
        L->kc.off = L->vc.off = on ? (M.n_ctx - GX_SIDE) * row : 0;
        L->ix.off = on ? (NSUInteger)(M.n_ctx - GX_SIDE) * GX_IXK * 2 : 0;
    }
}
typedef struct { double temp, top_p; uint32_t top_k; uint64_t *rng; } sv_pick;
static uint32_t sv_token(uint32_t row, void *u) {
    const sv_pick *k = u;
    float *lg = (float *)S.last.contents + (size_t)row * M.n_vocab;
    if (M.softcap > 0) {
        const float sc = M.softcap, inv_sc = 1.0f / sc;
        const int nv = (int)M.n_vocab;
        vDSP_vsmul(lg, 1, &inv_sc, lg, 1, M.n_vocab);
        vvtanhf(lg, lg, &nv);
        vDSP_vsmul(lg, 1, &sc, lg, 1, M.n_vocab);
    }
    return sg_sv_sample(lg, M.n_vocab, k->temp, k->top_p, k->top_k, k->rng);
}
// The K/V rows, after everything but the experts. fit: with fewer tokens than
// asked for if they would not fit in VRAM, where the GPU slows to a crawl.
static void kv_open(bool fit) {
    const uint64_t room = M.vram_limit > M.vram ? M.vram_limit - M.vram : 0;
    uint64_t fix = 0, per = 0;   // bytes of the windows, bytes per token of the rest
    for (int go = 0; go < 2; go++) {
        for (uint32_t il = 0; il < M.n_layer; il++) {
            gx_layer *L = &M.L[il];
            if (L->mix != MIX_ATTN) continue;
            const uint64_t v = (uint64_t)L->nkv * L->hd, row = L->q8 ? v / 32 * 36 : v * 2, ix = L->ixk.on ? GX_IXK * 2 : 0;
            if (go) {
                M.kv_bytes += (2 * row + ix) * L->rows;
                if (ix) L->ix.buf = vram(ix * L->rows);
                L->kc.buf = vram(row * L->rows); L->vc.buf = vram(row * L->rows);
            } else if (L->rows < M.n_ctx) fix += (2 * row + ix) * L->rows;
            else per += 2 * row + ix;
        }
        if (go || !fit || per == 0 || fix + per * M.n_ctx <= room) continue;
        const uint64_t most = room > fix ? (room - fix) / per / 32 * 32 : 0;
        const uint32_t ctx = most > 2048 ? (uint32_t)most : M.n_ctx < 2048 ? M.n_ctx : 2048;
        printf("genx: room for %u tokens of context instead of %u\n", ctx, M.n_ctx);
        for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].rows >= M.n_ctx || M.L[il].rows > ctx) M.L[il].rows = ctx;
        M.n_ctx = ctx;
    }
}
int gx_serve(const char *path) { @autoreleasepool {
    fflush(stdout);
    const int fd = dup(1);
    FILE *out;
    if (fd < 0 || dup2(2, 1) < 0 || (out = fdopen(fd, "w")) == NULL) return 1;
    const uint32_t ctx = getenv("SG_CTX") ? (uint32_t)atoi(getenv("SG_CTX")) : 32768;
    if (ctx < 64) die("SG_CTX", "too small");
    M.vram_limit = (uint64_t)((getenv("GX_VRAM_GIB") ? atof(getenv("GX_VRAM_GIB")) : 7.4) * 1073741824.0);
    if (getenv("GX_LOOPS")) M.loops = (uint32_t)atoi(getenv("GX_LOOPS"));
    const char *mmproj = getenv("SG_MMPROJ");
    if (mmproj != NULL && mmproj[0]) {
        sg_see_encoder(mmproj);
        const uint64_t sb = sg_see_bytes();
        M.vram_limit = M.vram_limit > sb ? M.vram_limit - sb : 0;
    }
    gx_open(path, (ctx + 31) / 32 * 32, 0, ctx);
    if (sg_see_on()) sg_see_model(M.g, M.arch, M.n_embd, M.slice);
    const bool by_file = getenv("SG_DRAFT") != NULL && getenv("SG_DRAFT")[0];
    if (by_file || getenv("GX_LOOKUP") == NULL || atoi(getenv("GX_LOOKUP")) != 0) spec_open(by_file ? getenv("SG_DRAFT") : NULL);
    scratch(false); dot_open(); mvd_open(); kv_open(true);
    place_experts();
    if (!by_file) for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].moe && M.L[il].host_bytes) G_sp.on = false;   // experts in RAM: a step costs as much as its tokens
    loaded();
    S.last = [G_dev newBufferWithLength:(NSUInteger)(G_sp.on ? GX_SPEC : 1) * M.n_vocab * 4 options:MTLResourceStorageModeShared];
    printf("genx: %s, %u layers, %.2f GiB VRAM, %.2f GiB host, KV cache %.2f GiB for %u tokens\n", M.arch, M.n_layer, (double)M.vram / 1073741824.0,
           (double)M.host / 1073741824.0, (double)M.kv_bytes / 1073741824.0, M.n_ctx);
    char err[256];
    sg_tokenizer *tk = sg_tokenizer_init(M.g, err, sizeof(err));
    if (tk == NULL) die("tokenizer", err);
    const sg_gguf_value *ev = sg_gguf_find(M.g, "tokenizer.ggml.eos_token_id");
    const sg_gguf_value *et = sg_gguf_find(M.g, "tokenizer.ggml.eot_token_id");
    static const char *const end[6] = {
        "<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>", "<|return|>", "<|call|>"
    };
    uint32_t ends[8] = {
        (uint32_t)num(ev, UINT32_MAX), (uint32_t)num(et, UINT32_MAX),
        UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX
    };
    for (uint32_t v = 0; v < M.n_vocab && v < sg_tokenizer_n_vocab(tk); v++) {
        size_t n;
        const char *t = sg_tokenizer_token_text(tk, v, &n);
        for (int i = 0; i < 6; i++) {
            const bool match = (i < 2) ||
                               ((i == 2 || i == 3) && !strcmp(M.arch, "gemma4")) ||
                               ((i == 4 || i == 5) && !strcmp(M.arch, "gpt-oss"));
            if (match && n == strlen(end[i]) && !memcmp(t, end[i], n)) ends[i + 2] = v;
        }
        if (M.ink && n == strlen("<|content_model_end_sampling|>") &&
            !memcmp(t, "<|content_model_end_sampling|>", n)) {
            ends[2] = v;
        }
    }
    gx_ckpt ck[GX_CKPTS] = { { 0, nil } };
    bool side_ok = M.n_ctx >= 4 * GX_SIDE;
    for (uint32_t il = 0; il < M.n_layer; il++) if (M.L[il].mix == MIX_ATTN && M.L[il].rows < M.n_ctx) side_ok = false;   // sliding windows: no room behind them
    const NSUInteger nb = state_bytes();
    for (int i = 0; i < GX_CKPTS; i++) if ((ck[i].b = [G_dev newBufferWithLength:nb > 0 ? nb : 4 options:MTLResourceStorageModeShared]) == nil) die("serve", "no memory for the state copies");
    uint32_t *sid = S.ids.contents, *toks = malloc((size_t)M.n_ctx * 4), live = 0, high = 0;   // toks[0, live): what the K/V rows hold
    uint32_t *prompt = malloc((size_t)M.n_ctx * 4);
    if (toks == NULL || prompt == NULL) die("serve", "out of memory");
    for (uint32_t i = 0; i < 40; i++) sid[i] = i;
    done(gx_encode(S.ids, 0, 0, 32, 0, false, true)); done(gx_encode(S.ids, 0, 32, 1, 0, false, true));   // pipelines
    if (G_sp.on) {
        uint32_t o[GX_SPEC];
        for (uint32_t i = 0, p = 33; i < 4; i++) p += spec_step(1, p, 9 - 2 * i, NULL, NULL, o);
        G_sp.keep = 0; memset(&G_sp_n, 0, sizeof(G_sp_n)); if (G_sp.d != NULL) df_reset(G_sp.d);
    }
    reset_state();
    sg_sv_in I = { 0 };
    fprintf(out, "READY %u %u\n", M.n_ctx, M.n_vocab);
    fflush(out);
    for (char *line; (line = sg_sv_line(&I)) != NULL; free(line)) @autoreleasepool {
        if (line[0] == 'X' || line[0] == 0) continue;
        if (line[0] == 'E') {
            uint64_t len = 0;
            char eerr[128];
            if (!sg_sv_parse_e(line, 64ull << 20, &len, eerr, sizeof(eerr))) {
                fprintf(out, "F %s\n", eerr); fflush(out); return 1;
            }
            while (I.n < len && sg_sv_fill(&I, true)) {}
            if (I.n < len) { free(line); break; }
            size_t nt = 0;
            uint32_t *ids = sg_tokenizer_encode(tk, I.buf, (size_t)len, false, &nt);
            sg_sv_drop(&I, (size_t)len);
            if (ids == NULL) { fprintf(out, "F encode failed\n"); fflush(out); return 1; }
            fprintf(out, "I %zu", nt);
            for (size_t i = 0; i < nt; i++) fprintf(out, " %u", ids[i]);
            fputc('\n', out);
            fflush(out);
            free(ids);
            continue;
        }
        if (line[0] == 'V' || line[0] == 'M' || line[0] == 'A') { sg_see_request(line, out); continue; }
        if (line[0] != 'G') { fprintf(out, "F unknown request\n"); fflush(out); return 1; }
        sg_sv_request req = { 0 };
        char perr[128];
        if (!sg_sv_parse_g(line, prompt, M.n_ctx, &req, perr, sizeof(perr))) {
            if (req.n_prompt > M.n_ctx) {
                fprintf(out, "D too_long 0 0 0 0\n");
                fflush(out);
                continue;
            }
            fprintf(out, "F %s\n", perr); fflush(out); return 1;
        }
        uint32_t max_new = req.max_new;
        const double temp = req.temp, top_p = req.top_p;
        const uint32_t top_k = req.top_k;
        uint64_t rng = req.seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull;
        if (rng == 0) rng = 1;
        const uint32_t np = req.n_prompt;
        if (np == 0 || np >= M.n_ctx) { fprintf(out, "D too_long 0 0 0 0\n"); fflush(out); continue; }
        for (uint32_t i = 0; i < np; i++) {
            if (prompt[i] >= M.n_vocab && !sg_see_known(prompt[i])) { fprintf(out, "F bad token ids\n"); fflush(out); return 1; }
        }
        uint32_t common = 0, pos = 0;
        while (common < live && common < np && toks[common] == prompt[common]) common++;
        const double t0 = now_s();
        const bool side = side_ok && common < live / 2 && live >= 2048 && high <= M.n_ctx - GX_SIDE && np <= GX_SIDE / 8;
        const uint32_t room = (side ? GX_SIDE : M.n_ctx) - np;
        if (max_new == 0 || max_new > room) max_new = room;
        int best = -1;
        for (int i = 0; i < GX_CKPTS && !side; i++) {
            if (ck[i].pos > common) ck[i].pos = 0;   // of text that is gone
            if (ck[i].pos > 0 && ck[i].pos < np && rows_there(ck[i].pos, high) && (best < 0 || ck[i].pos > ck[best].pos)) best = i;
        }
        if (best >= 0) { pos = ck[best].pos; state_copy(&ck[best], false); }
        else if (nb == 0 && !side && common > 0) {
            const uint32_t reuse = common < np ? common : np - 1;
            if (reuse > 0 && rows_there(reuse, high)) pos = reuse;
            else reset_state();
        } else reset_state();
        if (G_sp.d != NULL && !side) df_rewind(G_sp.d, pos);
        G_sp.off = side;
        G_sp.rows = temp > 0;
        G_sp.held = nil;   // written for the last request's way of choosing
        if (side) side_rows(true);
        else {
            if (best < 0 && pos == 0) high = 0;
            memcpy(toks, prompt, (size_t)np * 4);
        }
        memcpy(sid, prompt, (size_t)np * 4);
        see_prompt(prompt, np, sid);
        if (!sg_see_ready(pos)) { fprintf(out, "F a picture is gone\n"); fflush(out); return 1; }
        const uint32_t start = pos;
        fprintf(out, "R %u %u\n", start, np);
        fflush(out);
        bool cancel = false;
        while (pos < np && !cancel) @autoreleasepool {
            // the last token goes alone: the next turn often differs from there on
            const uint32_t left = np - pos, T = step(pos, left == 1 ? 1 : left - 1 < M.tile ? left - 1 : M.tile);
            const double tt = now_s();
            if (side) {}
            else if (left == 1) ckpt(&ck[1], pos);
            else if (left - 1 <= M.tile && pos > start) ckpt(&ck[0], pos);
            G_early.next = left - T <= 1 ? 0 : left - T - 1 < M.tile ? left - T - 1 : M.tile;
            done(gx_encode(S.ids, pos, pos, T, 0, false, pos + T == np));
            pos += T;
            if (!side && pos > high) high = pos;
            fprintf(out, "P %u %u\n", pos, np);
            fflush(out);
            if (pos < np) {
                if (T == M.tile) sg_pace(now_s() - tt);
                cancel = sg_sv_cancelled(&I);
            }
        }
        if (!side) { ckpt(&ck[2], pos); live = pos; }
        if (!cancel) follow(np - start < 256 ? 0.5f : 0, np - start);   // a short turn goes on with what the last one used
        const double t_pre = now_s() - t0, t1 = now_s();
        const char *reason = cancel ? "cancel" : "length";
        uint32_t n_out = 0;
        const bool drafts = G_sp.on && !side;
        if (drafts && G_sp.look) lk_set(&G_lk, toks, pos);
        sv_pick how = { temp, top_p, top_k, &rng };
        const bool can_pre = !drafts && !side && !M.disk && !TP.on && !G_see && G_rows == 0 && !G_bo.n;
        id<MTLCommandBuffer> held_cb = nil;
        uint32_t held_pos = UINT32_MAX;
        uint32_t next[GX_SPEC], have = 0, at = 0;   // tokens of a step: next[at, have) are still to be written; all but the last one have been run
        for (bool fin = cancel; !fin;) @autoreleasepool {
            const bool ran = at + 1 < have;
            const uint32_t tok = at < have ? next[at] : (temp <= 0 ? ((const uint32_t *)S.out_id.contents)[0] : sv_token(0, &how));
            at++;
            if (++n_out % GX_MOVE == 0) { held_cb = nil; held_pos = UINT32_MAX; follow(0.8f, 0); }
            fprintf(out, "T %u\n", tok);
            fflush(out);
            bool is_end = false;
            for (int ei = 0; ei < 8; ei++) if (ends[ei] != UINT32_MAX && tok == ends[ei]) { is_end = true; break; }
            if (is_end) { fin = true; reason = "stop"; }
            else if (n_out >= max_new) fin = true;
            else if (sg_sv_cancelled(&I)) { fin = true; reason = "cancel"; }
            if (side && fin) break;
            if (ran) {
                if (fin) { G_sp.keep -= have - 1 - at; pos -= have - 1 - at; }   // what the step ran after it is dropped
                continue;
            }
            if (drafts && !fin && pos + GX_SPEC < M.n_ctx) {
                const uint32_t base_pos = pos;
                have = spec_step(tok, pos, GX_SPEC, temp > 0 ? sv_token : NULL, &how, next);
                at = 0;
                toks[pos] = tok;
                memcpy(toks + pos + 1, next, (have - 1) * 4ul);
                pos += have;
                const uint32_t touched = base_pos + G_sp.last_T;
                if (touched > high) high = touched;
                continue;
            }
            if (drafts) spec_flush(pos);
            have = 0;
            sid[pos] = tok;   // the last one is run too: the next turn continues after it
            if (!side) toks[pos] = tok;
            id<MTLCommandBuffer> cb = (held_cb != nil && held_pos == pos && !fin) ? held_cb : nil;
            held_cb = nil; held_pos = UINT32_MAX;
            if (cb != nil) submit(cb); else cb = gx_encode(S.ids, pos, pos, 1, 0, false, !fin);
            // Pre-encode token pos+1 while the GPU executes token pos (zero idle bubble on plain decode)
            if (can_pre && !fin && pos + 2 < M.n_ctx && (n_out + 1) < max_new && ((n_out + 1) % GX_MOVE != 0)) {
                G_written = true;
                held_cb = gx_encode(S.ids, pos + 1, pos + 1, 1, 0, false, true);
                held_pos = pos + 1;
                G_written = false;
            }
            done(cb);
            if (++pos > high && !side) high = pos;
        }
        held_cb = nil;
        if (drafts) spec_flush(pos);
        if (drafts && G_sp_n.steps) spec_report();
        G_sp.off = false;
        if (side) side_rows(false);
        else { if (!cancel) ckpt(&ck[3], pos); live = pos; }
        fprintf(out, "D %s %u %u %.3f %.3f\n", reason, pos, n_out, t_pre, cancel ? 0.0 : now_s() - t1);
        fflush(out);
    }
    return 0;
} }

static void skim_open(void) {
    for (uint32_t il = 0; il < M.n_layer; il++)
        if (M.L[il].mix == MIX_ATTN && (M.L[il].q8 || M.L[il].win || M.L[il].rows < M.n_ctx)) die("--skim", "not for a model with a sliding window or 8-bit keys");
    if (skim_row() == 0) die("--skim", "the model has no attention layer");
    for (uint32_t i = 0; i < GX_SKIM; i++) {
        G_skim.q[i] = [G_dev newBufferWithLength:skim_row() * M.n_layer options:MTLResourceStorageModeShared];
        if (G_skim.q[i] == nil) die("--skim", "out of memory");
    }
    G_skim.on = true;
}
// The ids that the GX_SKIM written tokens look at most, mean over layers and heads, into a file.
static void skim_write(const char *path, const uint32_t *tok, uint32_t np, uint32_t percent) {
    const double t0 = now_s();
    const uint32_t n = np + GX_SKIM;
    float *sum = calloc(np, 4);
    uint32_t *at = malloc(np * 4ul);
    if (sum == NULL || at == NULL) die("--skim", "out of memory");
    for (uint32_t il = 0; il < M.n_layer; il++) @autoreleasepool {
        const gx_layer *L = &M.L[il];
        if (L->mix != MIX_ATTN) continue;
        const uint32_t row = L->nkv * L->hd;
        const NSUInteger len = (NSUInteger)n * row * 2;
        id<MTLBuffer> kb = [G_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
        float *part = calloc((size_t)L->nh * np, 4), *tmp = malloc((size_t)L->nh * n * 4);
        if (kb == nil || part == NULL || tmp == NULL) die("--skim", "out of memory");
        id<MTLCommandBuffer> cb = [G_q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:L->kc.buf sourceOffset:L->kc.off toBuffer:kb destinationOffset:0 size:len];
        [bl endEncoding]; [cb commit]; done(cb);
        const uint16_t *k = kb.contents;
        const float scale = M.attn_scale ? M.attn_scale : 1.0f / sqrtf((float)L->hd);
        dispatch_apply(L->nh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h) {
            for (uint32_t i = 0; i < GX_SKIM; i++)
                sg_skim_attend((const float *)((const char *)G_skim.q[i].contents + il * skim_row()) + h * L->hd, k + h / (L->nh / L->nkv) * L->hd, row, L->hd,
                               np + i + 1, scale, np, tmp + h * n, part + h * np);
        });
        for (uint32_t h = 0; h < L->nh; h++) for (uint32_t i = 0; i < np; i++) sum[i] += part[(size_t)h * np + i] / (float)L->nh;
        free(part); free(tmp);
    }
    const uint32_t m = sg_skim_choose(sum, np, percent, at);
    FILE *f = fopen(path, "w");
    if (m == 0 || f == NULL) die(path, "cannot write");
    for (uint32_t i = 0; i < m; i++) fprintf(f, "%u ", tok[at[i]]);
    if (fclose(f) != 0) die(path, "cannot write");
    printf("genx: %u of %u prompt tokens kept, chosen in %.3f s\n", m, np, now_s() - t0);
    free(sum); free(at);
}
int gx_main(int argc, char **argv) { @autoreleasepool {
    if (argc < 1) {
        fprintf(stderr, "usage: metalaxc run MODEL (--prompt-ids \"...\" | --ids-file F) [--gen N] [--dump F [--dump-from POS]] [--tile N] [--hot F] [--warm] [--loops N] [--draft F] [--lookup]\n"
                        "                           [--mmproj F --image PICTURE.. [--image-tokens N]]   the prompt has one <|image_pad|> for each\n"
                        "       metalaxc run SMALL_MODEL --ids-file LONG --skim SHORT [--keep 25]   the part of a long prompt a larger model should read, in percent\n"
                        "       metalaxc run MODEL --bench PP TG [REPS]\n");
        return 2;
    }
    const char *path = argv[0], *ids = NULL, *dumpf = NULL, *idf = NULL, *hot = NULL, *drafter = NULL, *mmproj = NULL, *skim = NULL, *see[16];
    bool loud[16] = { false };   // see[i] is a sound
    uint32_t n_see = 0, most = 1024;
    sg_picture seen[16];
    uint32_t gen = 0, tile = 0, pp = 0, tg = 0, reps = 2, keep = 25;
    bool warm = false, spec = false;   // spec: steps with drafts
    for (int i = 1; i < argc; i++) {
        const bool more = i + 1 < argc;
        if (!strcmp(argv[i], "--prompt-ids") && more) ids = argv[++i];
        else if (!strcmp(argv[i], "--ids-file") && more) idf = argv[++i];
        else if (!strcmp(argv[i], "--gen") && more) gen = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && more) dumpf = argv[++i];
        else if (!strcmp(argv[i], "--dump-from") && more) G_from = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm")) warm = true;
        else if (!strcmp(argv[i], "--loops") && more) M.loops = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--hot") && more) hot = argv[++i];
        else if (!strcmp(argv[i], "--mmproj") && more) mmproj = argv[++i];
        else if (!strcmp(argv[i], "--image") && more && n_see < 16) see[n_see++] = argv[++i];
        else if (!strcmp(argv[i], "--sound") && more && n_see < 16) { loud[n_see] = true; see[n_see++] = argv[++i]; }
        else if (!strcmp(argv[i], "--image-tokens") && more) most = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft") && more) { drafter = argv[++i]; spec = true; }
        else if (!strcmp(argv[i], "--lookup")) spec = true;
        else if (!strcmp(argv[i], "--skim") && more) { skim = argv[++i]; gen = GX_SKIM; }
        else if (!strcmp(argv[i], "--keep") && more) keep = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tile") && more) tile = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench") && i + 2 < argc) {
            pp = (uint32_t)atoi(argv[++i]); tg = (uint32_t)atoi(argv[++i]);
            if (i + 1 < argc && argv[i + 1][0] != '-') reps = (uint32_t)atoi(argv[++i]);
        } else die(argv[i], "unknown or incomplete option");
    }
    uint32_t *tok = NULL, n = 0, cap = 0;
    if (pp == 0) {
        FILE *f = idf ? fopen(idf, "r") : NULL;
        if (idf && f == NULL) die(idf, "cannot open");
        if (!idf && !ids) die("run", "no prompt ids");
        const char *s = ids;
        for (;;) {
            long v;
            if (f) { if (fscanf(f, "%ld", &v) != 1) break; }
            else { char *e; v = strtol(s, &e, 10); if (e == s) break; s = e; }
            if (n == cap) tok = realloc(tok, (cap = cap ? 2 * cap : 256) * 4ul);
            tok[n++] = (uint32_t)v;
        }
        if (f) fclose(f);
        if (n == 0) die("run", "empty prompt");
    } else n = pp > tg ? pp : tg;
    if (tile > 2048) die("--tile", "must be 1..2048");
    if (skim && (pp || spec || n_see || dumpf || gen != GX_SKIM)) die("--skim", "not together with --bench, --draft, --lookup, --image, --dump or --gen");
    if (keep < 1 || keep > 100) die("--keep", "must be 1..100");
    const double t0 = now_s();
    M.vram_limit = (uint64_t)((getenv("GX_VRAM_GIB") ? atof(getenv("GX_VRAM_GIB")) : 7.4) * 1073741824.0);
    M.hot = hot;
    if (n_see) {   // the encoder is gone again before the model is loaded
        if (mmproj == NULL || most < 64 || most > SG_VISION_MOST) die("--image", "needs --mmproj FILE and 64 to 2304 --image-tokens");
        sg_see_encoder(mmproj);
        for (uint32_t i = 0; i < n_see; i++) {
            if (!sg_see_file(see[i], loud[i], most, &seen[i])) die(see[i], loud[i] ? "not a readable sound, or not for this model" : "not a readable picture");
            if (loud[i]) printf("genx: sound of %u tokens, %.0f ms\n", seen[i].n, (seen[i].prep_s + seen[i].encode_s) * 1e3);
            else printf("genx: picture of %u x %u tokens, pixels %.0f ms, encoder %.0f ms\n", seen[i].w, seen[i].h, seen[i].prep_s * 1e3, seen[i].encode_s * 1e3);
            n += seen[i].n - 1;
            if (!loud[i] && seen[i].n > G_big) G_big = seen[i].n;
        }
        sg_see_close();
    }
    const uint32_t warm_need = warm ? (n < 32 ? n : 32) + (spec ? 12 + GX_SPEC : 3) : 0;
    uint32_t total_need = n + gen + tg + (spec ? GX_SPEC : 0);
    if (warm_need > total_need) total_need = warm_need;
    if (spec && tile > 0 && tile < GX_SPEC) tile = GX_SPEC;
    const uint32_t longest = (spec && n < GX_SPEC) ? GX_SPEC : (uint32_t)n;
    gx_open(path, (total_need + 31) / 32 * 32, tile, longest);
    if (spec) { if (pp || dumpf) die("--draft, --lookup", "not together with --bench or --dump"); if (!spec_open(drafter)) die("--lookup", "not for this kind of layer"); }
    scratch(dumpf != NULL); dot_open(); mvd_open(); kv_open(false);
    place_experts();
    loaded();
    tp_init();
    printf("genx: %s, %u layers, %.2f GiB VRAM, %.2f GiB host, loaded in %.1f s\n", M.arch, M.n_layer, (double)M.vram / 1073741824.0, (double)M.host / 1073741824.0, now_s() - t0);
    if (M.n_paired) printf("genx: %u matrices with one scale for 128 weights instead of two equal ones\n", M.n_paired);
    if (M.kv_bytes) printf("genx: KV cache %.3f GiB for %u tokens\n", (double)M.kv_bytes / 1073741824.0, M.n_ctx);
    if (M.vram > M.vram_limit) fprintf(stderr, "genx: this needs more VRAM than the %.1f GiB that are free: macOS may move parts of it to system memory, and writing can become many times slower%s\n",
                                       (double)M.vram_limit / 1073741824.0, drafter ? ". Try without the drafter" : "");
    if (M.n_all > M.n_hot) printf("genx: %u of %u experts in VRAM%s\n", M.n_hot, M.n_all, M.hot_share > 0 ? "" : ", no usage file");
    if (M.hot_share > 0 && M.host) printf("genx: they took %.1f%% of the recorded uses\n", 100 * M.hot_share);
    double a, b;
    uint32_t *sid = S.ids.contents, *oid = S.out_id.contents;
    if (pp) {
        for (uint32_t i = 0; i < pp; i++) sid[i] = (uint32_t)((i * 7919ull + 13) % (M.n_vocab < 50000 ? M.n_vocab : 50000));
        double bp = 1e9, bg = 1e9;
        gx_run(pp < 32 ? pp : 32, 4, NULL, &a, &b);   // pipelines and first-touch
        for (uint32_t r = 0; r < reps; r++) {
            tp_report("warm-up");
            reset_state();
            gx_run(pp, 0, NULL, &a, &b); bp = fmin(bp, a);
            tp_report("prompt");
            reset_state();
            double c; gx_run(1, tg, NULL, &c, &b); bg = fmin(bg, b);
            tp_report("decode");
        }
        printf("genx: pp%u %.1f tok/s   tg%u %.2f tok/s\n", pp, pp / bp, tg, tg > 0 ? tg / bg : 0.0);
        return 0;
    }
    if (n_see) {
        sg_see_model(M.g, M.arch, M.n_embd, M.slice);
        uint32_t *all = malloc((size_t)n * 4), from = 0, to = 0, k = 0, nt = n;
        for (uint32_t i = 0; i < n_see; i++) nt -= seen[i].n - 1;
        for (; from < nt; from++) {
            if (k == n_see || tok[from] != sg_see_pad(loud[k])) { if (to < n) all[to++] = tok[from]; continue; }
            const uint32_t id = sg_see_add(&seen[k], loud[k]);
            for (uint32_t j = 0; j < seen[k].n && to < n; j++) all[to++] = id | j;
            k++;
        }
        if (k != n_see || to != n) die("--image", "the prompt needs one <|image_pad|> (Gemma: <|image|>, <|audio|>) for each picture and sound, in the same order");
        free(tok); tok = all;
    }
    for (uint32_t i = 0; i < n; i++) { if (tok[i] >= M.n_vocab && !sg_see_known(tok[i])) die("run", "token id out of range"); sid[i] = tok[i]; }
    see_prompt(tok, n, sid);
    FILE *df = dumpf ? fopen(dumpf, "wb") : NULL;
    if (dumpf && df == NULL) die(dumpf, "cannot write");
    if (warm) {
        gx_run(n < 32 ? n : 32, spec ? 0 : 3, NULL, &a, &b);
        if (spec) { gx_run_spec(n < 32 ? n : 32, 12, &b); if (drafter) df_reset(G_sp.d); G_sp.keep = 0; }
        G_mv.moved = 0; G_mv.t = 0;
        reset_state();
    }   // pipelines and first touch, outside the timing
    if (skim) skim_open();
    gx_run(n, spec ? 0 : gen, df, &a, &b);
    if (skim) skim_write(skim, tok, n, keep);
    if (spec) { tp_report("prompt"); gx_run_spec(n, gen, &b); }
    tp_report("decode");
    if (df) fclose(df);
    if (hot && M.n_exp) save_use(hot);
    printf("genx: prompt %u tokens %.3f s (%.1f tok/s), %u tokens %.3f s (%.2f tok/s)\n", n, a, n / a, gen, b, gen / fmax(b, 1e-9));
    printf("genx: ids");
    for (uint32_t i = 0; i <= gen; i++) printf(" %u", oid[i]);
    printf("\n");
    return 0;
} }
