// MetalAXC Metal kernels, M4 bring-up: dequant + Wave32 matvec for all 11
// quant types of the 35B, validated against the C oracle.
//
// Rules learned on this hardware:
//  - block formats are only 2-byte aligned (34, 18, 74, 82, 98, 210 bytes):
//    never cast block pointers to uint32_t/float; read the half scale with a
//    2-byte load and reconstruct wider values from bytes
//  - lookup tables live in `constant` (quant_tables.h), never inside a function
//  - one simdgroup per output row; the reduction is simd_sum(), no barriers
//  - never use bare `char` for quant data: use sg_u8 / sg_i8 explicitly

#include <metal_stdlib>
using namespace metal;

#include "quant_tables.h"

#define QK8_0  32
#define QK4_NL 32
#define QK_K   256

// ---- small helpers -------------------------------------------------------

static inline int sign8(uchar b) {
    return b < 128 ? (int)b : (int)b - 256;
}

static inline float half_at(device const uchar *p) {
    return float(*(device const half *)p);
}

static inline ushort u16_at(device const uchar *p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

static inline uint u32_at(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

// For 1-element blocks (F32/F16/BF16): element e of the row starting at p.
static inline float elem_val(uint type, device const uchar *p, uint e) {
    if (type == 0) return *(device const float *)(p + (ulong)e * 4);
    if (type == 1) return float(*(device const half *)(p + (ulong)e * 2));
    return as_type<float>(uint(u16_at(p + (ulong)e * 2)) << 16);   // BF16
}

// ---- shared per-format decode (used by both dequant and matvec) ----------

static inline float q8_0_val(device const uchar *p, uint i) {
    return half_at(p) * float(sign8(p[2 + i]));
}

static inline float iq4_nl_val(device const uchar *p, uint i) {
    // first half of the block holds the low nibbles, second half the high ones
    const uint j = i & (QK4_NL / 2 - 1);
    const uchar b = p[2 + j];
    const uint nib = (i < QK4_NL / 2) ? (b & 0xF) : (b >> 4);
    return half_at(p) * float(kvalues_iq4nl[nib]);
}

// 8 grid magnitudes (bytes) times d, negated where a sign bit is set
static inline void grid_signs8(float d, ulong grid, uint signs, thread float *out) {
    const uint2 g = as_type<uint2>(grid);
    const float4 a = d * float4(as_type<uchar4>(g.x)), b = d * float4(as_type<uchar4>(g.y));
    const float4 x = select(a, -a, (uint4(signs) & uint4(1, 2, 4, 8)) != 0);
    const float4 y = select(b, -b, (uint4(signs) & uint4(16, 32, 64, 128)) != 0);
    for (uint j = 0; j < 4; j++) { out[j] = x[j]; out[4 + j] = y[j]; }
}
// 8 consecutive values starting at i (i % 8 == 0) of one IQ2_XS block
static inline void iq2_xs_sub(device const uchar *p, uint i, thread float *out) {
    device const ushort *qs = (device const ushort *)(p + 2);
    device const uchar *scales = p + 2 + QK_K / 8 * 2;
    const uint ib32 = i >> 5;
    const uint l    = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const ushort q = qs[4 * ib32 + l];
    const ulong  grid = iq2xs_grid[q & 511];
    const uint   signs = ksigns_iq2xs[q >> 9];
    grid_signs8(db, grid, signs, out);
}

static inline void get_scale_min_k4(uint j, device const uchar *q, thread uchar *d, thread uchar *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static inline void q4_K_sub(device const uchar *p, uint i, thread float *out) {
    device const uchar *scales = p + 4;
    device const uchar *qs = p + 16;
    const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
    uchar sc, mm;
    get_scale_min_k4(2 * j + hf, scales, &sc, &mm);
    const float d1 = half_at(p) * float(sc);
    const float m1 = half_at(p + 2) * float(mm);
    for (uint t = 0; t < 8; t++) {
        const uchar q = qs[j * 32 + l + t];
        out[t] = d1 * float(hf ? (q >> 4) : (q & 0xF)) - m1;
    }
}

static inline void q5_K_sub(device const uchar *p, uint i, thread float *out) {
    device const uchar *scales = p + 4;
    device const uchar *qh = p + 16;
    device const uchar *qs = p + 48;
    const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
    uchar sc, mm;
    get_scale_min_k4(2 * j + hf, scales, &sc, &mm);
    const float d1 = half_at(p) * float(sc);
    const float m1 = half_at(p + 2) * float(mm);
    const uchar u = (uchar)((hf ? 2u : 1u) << (2 * j));
    for (uint t = 0; t < 8; t++) {
        const uchar q = qs[j * 32 + l + t];
        const uint v = (hf ? (q >> 4) : (q & 0xF)) + ((qh[l + t] & u) ? 16u : 0u);
        out[t] = d1 * float(v) - m1;
    }
}

static inline void q6_K_sub(device const uchar *p, uint i, thread float *out) {
    device const uchar *ql = p;
    device const uchar *qh = p + 128;
    device const sg_i8 *sc = (device const sg_i8 *)(p + 192);
    const float d = half_at(p + 208);
    const uint n128 = i >> 7, e = i & 127;
    const uint grp = e >> 5, l = e & 31;
    const uint ql_off = n128 * 64 + l + (grp & 1) * 32;
    const uint qh_off = n128 * 32 + l;
    const uint shift = 2 * grp;
    const int is = (int)(l >> 4);
    for (uint t = 0; t < 8; t++) {
        const uint lo = (grp < 2) ? (ql[ql_off + t] & 0xF) : (ql[ql_off + t] >> 4);
        const int q = (int)(lo | (((qh[qh_off + t] >> shift) & 3) << 4)) - 32;
        out[t] = d * float(sc[n128 * 8 + is + 2 * grp]) * float(q);
    }
}

static inline void iq2_s_sub(device const uchar *p, uint i, thread float *out) {
    device const uchar *qs = p + 2;
    device const uchar *qh = p + 2 + QK_K / 4;
    device const uchar *signs = qs + QK_K / 8;
    device const uchar *scales = p + 2 + QK_K / 4 + QK_K / 32;
    const uint ib32 = i >> 5;
    const uint l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint grid_idx = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const ulong grid = iq2s_grid[grid_idx];
    const uint sgn = signs[ib32 * 4 + l];
    grid_signs8(db, grid, sgn, out);
}

static inline void iq3_xxs_sub(device const uchar *p, uint i, thread float *out) {
    device const uchar *qs = p + 2;
    device const uchar *ss = qs + QK_K / 4;
    const uint ib32 = i >> 5;
    const uint l = (i & 31) >> 3;
    // scales_and_signs starts at byte 66: only 2-byte aligned, never cast to uint32_t
    const uint aux32 = u32_at(ss + 4 * ib32);
    const float db = half_at(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
    const uint g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
    const uint g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
    for (uint j = 0; j < 4; j++) {
        out[j]     = db * float((g1 >> (8 * j)) & 0xFF) * ((signs & kmask_iq2xs[j])     ? -1.0f : 1.0f);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xFF) * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
    }
}

// ---- IQ2_XXS (16), IQ3_S (21), IQ4_XS (23), IQ1_M (29): decoded to small integers ----
static inline uint iqn_u16(device const uchar *p) { return *(device const ushort *)p; }
static inline uint iqn_u16(threadgroup const uchar *p) { return *(threadgroup const ushort *)p; }
static inline uint neg4(uint g, uint s) {   // the 4 bytes of g, negated where s has a bit
    const uint b = mul24(s, 0x204081u) & 0x01010101u;
    return (g ^ ((b << 8) - b)) + b;
}
static inline bool iqn_is(uint type) { return type == 16 || type == 21 || type == 23 || type == 29; }
static inline uint iq_bb(uint type) {   // bytes for 256 weights
    return type == 17 ? 74 : type == 22 ? 82 : type == 18 ? 98 : type == 16 ? 66 : type == 21 ? 110 : type == 23 ? 136 : 56;
}
static inline uint iq4_4(uint x) {   // the low 4 bits of 4 bytes, looked up in the IQ4_NL table
    return as_type<uint>(char4(kvalues_iq4nl[x & 15u], kvalues_iq4nl[(x >> 8) & 15u], kvalues_iq4nl[(x >> 16) & 15u], kvalues_iq4nl[(x >> 24) & 15u]));
}
static inline uint iq1_4(uint x) {   // 4 x 2 bits to 4 bytes
    x = (x | (x << 12)) & 0x000F000Fu;
    return (x | (x << 6)) & 0x03030303u;
}
// weights lane * 8 .. + 7 of a block as int8 in g, their scale returned
template <typename P> static inline float iqn_w(uint type, P p, uint lane, thread uint2 &g) {
    const uint i = lane >> 2, l = lane & 3;
    if (type == 16) {
        P q = p + 2 + 8 * i;
        const uint a = iqn_u16(q + 4) | (iqn_u16(q + 6) << 16), s7 = (a >> (7 * l)) & 127u, s = s7 | ((popcount(s7) & 1u) << 7);
        const uint2 v = as_type<uint2>(iq2xxs_grid[q[l]]);
        g = uint2(neg4(v.x, s & 15), neg4(v.y, s >> 4));
        return float(as_type<half>(ushort(iqn_u16(p)))) * (0.5f + float(a >> 28)) * 0.25f;
    }
    if (type == 21) {
        const uint h = p[66 + i] >> (2 * l), s = p[74 + lane], sc = (p[106 + (i >> 1)] >> (4 * (i & 1))) & 15u;
        const uint q16 = iqn_u16(p + 2 + 2 * lane);
        g = uint2(neg4(iq3s_grid[(q16 & 255u) | ((h & 1u) << 8)], s & 15),
                  neg4(iq3s_grid[(q16 >> 8) | ((h & 2u) << 7)], s >> 4));
        return float(as_type<half>(ushort(iqn_u16(p)))) * float(1 + 2 * sc);
    }
    if (type == 23) {
        P q = p + 8 + 16 * i + 8 * (l & 1);   // 16 bytes: the low halves are the first 16 weights
        const uint hi = l < 2 ? 0u : 4u;
        g = uint2(iq4_4((iqn_u16(q) | (iqn_u16(q + 2) << 16)) >> hi), iq4_4((iqn_u16(q + 4) | (iqn_u16(q + 6) << 16)) >> hi));
        const uint sc = ((uint(p[4 + (i >> 1)]) >> (4 * (i & 1))) & 15u) | (((iqn_u16(p + 2) >> (2 * i)) & 3u) << 4);
        return float(as_type<half>(ushort(iqn_u16(p)))) * float(int(sc) - 32);
    }
    // IQ1_M: -1, 0, 1 plus or minus 1/8, in eighths; the fp16 scale is in the
    // top bits of the four words of 3-bit scales
    const uint c0 = iqn_u16(p + 48), c1 = iqn_u16(p + 50), c2 = iqn_u16(p + 52), c3 = iqn_u16(p + 54);
    const uint d = (c0 >> 12) | ((c1 >> 12) << 4) | ((c2 >> 12) << 8) | ((c3 >> 12) << 12);
    const uint h = p[32 + (lane >> 1)] >> (4 * (l & 1)), c = i < 4 ? (i < 2 ? c0 : c1) : (i < 6 ? c2 : c3);
    const uint v = iq1s_grid2[uint(p[lane]) | ((h & 7u) << 8)], k = (h & 8u) ? 0x09090909u : 0x07070707u;
    g = uint2(((iq1_4(v & 255u) * 8u + 0x80808080u) - k) ^ 0x80808080u, ((iq1_4(v >> 8) * 8u + 0x80808080u) - k) ^ 0x80808080u);
    return float(as_type<half>(ushort(d))) * float(2 * ((c >> (6 * (i & 1) + 3 * (l >> 1))) & 7u) + 1) * 0.125f;
}
template <typename P> static inline void iqn_w8(uint type, P p, uint lane, thread float4 &w0, thread float4 &w1) {
    uint2 g;
    const float f = iqn_w(type, p, lane, g);
    w0 = f * float4(as_type<char4>(g.x)); w1 = f * float4(as_type<char4>(g.y));
}

// Decodes `block_elems` values of one block into out.
static inline void decode_block(uint type, device const uchar *p, uint block_elems, thread float *out) {
    switch (type) {
    case 0: case 1: case 30:
        out[0] = elem_val(type, p, 0);
        break;
    case 8:
        for (uint i = 0; i < QK8_0; i++) out[i] = q8_0_val(p, i);
        break;
    case 20:
        for (uint i = 0; i < QK4_NL; i++) out[i] = iq4_nl_val(p, i);
        break;
    case 17:
        for (uint i = 0; i < QK_K; i += 8) iq2_xs_sub(p, i, out + i);
        break;
    case 12:
        for (uint i = 0; i < QK_K; i += 8) q4_K_sub(p, i, out + i);
        break;
    case 13:
        for (uint i = 0; i < QK_K; i += 8) q5_K_sub(p, i, out + i);
        break;
    case 14:
        for (uint i = 0; i < QK_K; i += 8) q6_K_sub(p, i, out + i);
        break;
    case 22:
        for (uint i = 0; i < QK_K; i += 8) iq2_s_sub(p, i, out + i);
        break;
    case 18:
        for (uint i = 0; i < QK_K; i += 8) iq3_xxs_sub(p, i, out + i);
        break;
    default:
        for (uint i = 0; i < block_elems; i++) out[i] = 0.0f;
        break;
    }
}

// ---- M5 elementwise kernels ----------------------------------------------
// Simple layouts, float accumulation, no fast-math. One simdgroup per row;
// reductions use simd_sum/simd_max, so no threadgroup memory or barriers.

kernel void silu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                 constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = x[gid] / (1.0f + exp(-x[gid]));
}

kernel void sigmoid(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = 1.0f / (1.0f + exp(-x[gid]));
}

kernel void rmsnorm_w(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                      constant float &eps [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_position_in_threadgroup]]) {
    device const float *xr = x + (ulong)row * n;
    device float *yr = y + (ulong)row * n;
    float sum = 0.0f;
    for (uint i = lane; i < n; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = lane; i < n; i += 32) yr[i] = xr[i] * scale * w[i];
}

// grouped: one threadgroup per stream s of n elements; w is [n * n_streams]
kernel void grouped_rmsnorm_w(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                             device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                             constant float &eps [[buffer(4)]],
                             uint s [[threadgroup_position_in_grid]],
                             uint lane [[thread_position_in_threadgroup]]) {
    device const float *xs = x + (ulong)s * n;
    device float *ys = y + (ulong)s * n;
    device const float *ws = w + (ulong)s * n;
    float sum = 0.0f;
    for (uint i = lane; i < n; i += 32) sum += xs[i] * xs[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = lane; i < n; i += 32) ys[i] = xs[i] * scale * ws[i];
}

kernel void softmax_f32(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    device const float *xr = x + (ulong)row * n;
    device float *yr = y + (ulong)row * n;
    float mx = -INFINITY;
    for (uint i = lane; i < n; i += 32) mx = max(mx, xr[i]);
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < n; i += 32) sum += exp(xr[i] - mx);
    sum = simd_sum(sum);
    for (uint i = lane; i < n; i += 32) yr[i] = exp(xr[i] - mx) / sum;
}

// Router: top-k over n_expert logits in one simdgroup, then softmax over the
// selection. Tie-break is (max value, min expert index), matching the C loop.
#define ROUTER_MAX_PER_LANE 8

kernel void router_topk(device const float *logits   [[buffer(0)]],
                        device uint        *idx_out  [[buffer(1)]],
                        device float       *prob_out [[buffer(2)]],
                        constant uint      &n_expert [[buffer(3)]],
                        constant uint      &n_used   [[buffer(4)]],
                        uint lane [[thread_position_in_threadgroup]]) {
    const uint per = n_expert / 32;
    if (per > ROUTER_MAX_PER_LANE) return;

    float vals[ROUTER_MAX_PER_LANE];
    bool used[ROUTER_MAX_PER_LANE];
    for (uint i = 0; i < per; i++) {
        vals[i] = logits[lane + i * 32];
        used[i] = false;
    }

    float sel_val[32];   // n_used <= 32 (8 for routing; more for SG_PRED_STAT)
    uint  sel_idx[32];
    for (uint r = 0; r < n_used; r++) {
        float local = -INFINITY;
        for (uint i = 0; i < per; i++) if (!used[i]) local = max(local, vals[i]);
        const float mx = simd_max(local);
        uint local_idx = 0xFFFFFFFFu;
        for (uint i = 0; i < per; i++) {
            if (!used[i] && vals[i] == mx) local_idx = min(local_idx, lane + i * 32);
        }
        const uint best = simd_min(local_idx);
        for (uint i = 0; i < per; i++) if (lane + i * 32 == best) used[i] = true;
        if (lane == 0) {
            sel_idx[r] = best;
            sel_val[r] = mx;
        }
    }

    if (lane == 0) {
        float mx = -INFINITY;
        for (uint r = 0; r < n_used; r++) mx = max(mx, sel_val[r]);
        float sum = 0.0f;
        for (uint r = 0; r < n_used; r++) sum += exp(sel_val[r] - mx);
        for (uint r = 0; r < n_used; r++) {
            idx_out[r]  = sel_idx[r];
            prob_out[r] = exp(sel_val[r] - mx) / sum;
        }
    }
}

// The same selection with one thread per expert (n_expert <= 256): a thread
// counts the experts that rank before its own, by the same tie-break, so no
// reduction rounds are needed. Same bits out.
kernel void router_topk_rank(device const float *logits   [[buffer(0)]],
                             device uint        *idx_out  [[buffer(1)]],
                             device float       *prob_out [[buffer(2)]],
                             constant uint      &n_expert [[buffer(3)]],
                             constant uint      &n_used   [[buffer(4)]],
                             threadgroup float  *lg       [[threadgroup(0)]],
                             threadgroup float  *sel      [[threadgroup(1)]],
                             uint e [[thread_position_in_threadgroup]]) {
    // the same selection with one thread per expert (n_expert <= 256): a thread
    // counts the experts that rank before its own, by the same tie-break, so no
    // reduction rounds are needed. Same bits out.
    const float me = logits[e];
    lg[e] = me;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float4 *l4 = (threadgroup const float4 *)lg;
    uint4 before = 0;
    for (uint i = 0; i < n_expert / 4; i++) {
        const float4 v = l4[i];
        const uint4 id = uint4(0, 1, 2, 3) + 4 * i;
        before += select(uint4(0), uint4(1), v > me || (v == me && id < e));
    }
    const uint rank = before.x + before.y + before.z + before.w;
    if (rank < n_used) { sel[rank] = me; idx_out[rank] = e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (isnan(me)) idx_out[0] = 0xFFFFFFFFu;
    if (rank < n_used) {
        const float mx = sel[0];
        float sum = 0.0f;
        for (uint r = 0; r < n_used; r++) sum += exp(sel[r] - mx);
        prob_out[rank] = exp(me - mx) / sum;
    }
}

// ---- M5 stateful kernels --------------------------------------------------
// conv1d_step: dilated depthwise causal conv with a per-channel history
// register, oldest first, exactly like the C reference: for tap kk the input
// from t - (k-1-kk)*dil is used, then the register shifts by one and appends
// x[t]. One thread per channel; each thread owns its channel's history, so no
// synchronization is needed. Serves GDN (k=4, dil=1) and PLE (k=4, dil=ngram).

kernel void conv1d_step(device const float *x    [[buffer(0)]],
                        device const float *w    [[buffer(1)]],
                        device float       *hist [[buffer(2)]],
                        device float       *y    [[buffer(3)]],
                        constant uint      &n_ch [[buffer(4)]],
                        constant uint      &k    [[buffer(5)]],
                        constant uint      &dil  [[buffer(6)]],
                        uint c [[thread_position_in_grid]]) {
    if (c >= n_ch) return;
    const uint hlen = (k - 1) * dil;
    device const float *wc = w + (ulong)c * k;
    device float *hc = hist + (ulong)c * hlen;
    float acc = 0.0f;
    for (uint kk = 0; kk < k; kk++) {
        const uint back = (k - 1 - kk) * dil;
        acc += wc[kk] * (back == 0 ? x[c] : hc[hlen - back]);
    }
    for (uint j = 0; j + 1 < hlen; j++) hc[j] = hc[j + 1];
    if (hlen > 0) hc[hlen - 1] = x[c];
    y[c] = acc;
}

// gdn_delta_step: one threadgroup per value head, one thread per state row.
// State row j is contiguous over k: S[j*head + i]. Row j is only touched by
// thread j, so the update is race-free and each dot keeps the C sum order.
kernel void gdn_delta_step(device float       *S     [[buffer(0)]],
                           device const float *k     [[buffer(1)]],
                           device const float *q     [[buffer(2)]],
                           device const float *v     [[buffer(3)]],
                           device const float *decay [[buffer(4)]],
                           device const float *beta  [[buffer(5)]],
                           device float       *out   [[buffer(6)]],
                           constant uint      &head  [[buffer(7)]],
                           constant uint      &n_k   [[buffer(8)]],
                           constant float     &scale [[buffer(9)]],
                           uint j  [[thread_position_in_threadgroup]],
                           uint hh [[threadgroup_position_in_grid]]) {
    if (j >= head) return;
    device float *Mr = S + ((ulong)hh * head + j) * head;
    device const float *kd = k + (ulong)(hh % n_k) * head;
    device const float *qd = q + (ulong)(hh % n_k) * head;
    const float dcy = decay[hh];
    const float bt  = beta[hh];

    float s = 0.0f;
    for (uint i = 0; i < head; i++) { Mr[i] *= dcy; s += Mr[i] * kd[i]; }
    const float dj = (v[(ulong)hh * head + j] - s) * bt;

    float o = 0.0f;
    for (uint i = 0; i < head; i++) {
        Mr[i] += dj * kd[i];
        o += Mr[i] * qd[i];
    }
    out[(ulong)hh * head + j] = o * scale;
}

// gdn_delta_step_sg: same math, laid out for HBM. One simdgroup per state
// row: the 32 lanes hold consecutive elements of the row (lane + 32*t), so
// every load and store is one contiguous 128-byte transaction instead of 32
// scattered rows, and the row stays in registers between the two dots - each
// state element is read once and written once (the per-thread form reads and
// writes it twice). The dots reduce with simd_sum, so the summation order
// differs from the C oracle at rounding level. head must be a multiple of 32
// and at most 32 * GDN_SG_MAX_T; the host checks this before selecting it.
#define GDN_SG_MAX_T 8

kernel void gdn_delta_step_sg(device float       *S     [[buffer(0)]],
                              device const float *k     [[buffer(1)]],
                              device const float *q     [[buffer(2)]],
                              device const float *v     [[buffer(3)]],
                              device const float *decay [[buffer(4)]],
                              device const float *beta  [[buffer(5)]],
                              device float       *out   [[buffer(6)]],
                              constant uint      &head  [[buffer(7)]],
                              constant uint      &n_k   [[buffer(8)]],
                              constant float     &scale [[buffer(9)]],
                              uint hh   [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint n_sg [[simdgroups_per_threadgroup]]) {
    const uint T = head / 32;
    device const float *kd = k + (ulong)(hh % n_k) * head;
    device const float *qd = q + (ulong)(hh % n_k) * head;
    const float dcy = decay[hh];
    const float bt  = beta[hh];
    float kr[GDN_SG_MAX_T], qr[GDN_SG_MAX_T];
    for (uint t = 0; t < T; t++) {
        kr[t] = kd[lane + 32 * t];
        qr[t] = qd[lane + 32 * t];
    }
    for (uint j = sg; j < head; j += n_sg) {
        device float *Mr = S + ((ulong)hh * head + j) * head;
        float m[GDN_SG_MAX_T];
        float s = 0.0f;
        for (uint t = 0; t < T; t++) {
            m[t] = Mr[lane + 32 * t] * dcy;
            s += m[t] * kr[t];
        }
        s = simd_sum(s);
        const float dj = (v[(ulong)hh * head + j] - s) * bt;
        float o = 0.0f;
        for (uint t = 0; t < T; t++) {
            m[t] += dj * kr[t];
            o += m[t] * qr[t];
            Mr[lane + 32 * t] = m[t];
        }
        o = simd_sum(o);
        if (lane == 0) out[(ulong)hh * head + j] = o * scale;
    }
}

// gdn_delta_step_sg with a float4 per lane: head 128 or 256, so a state row is
// one or two contiguous loads. The reductions add in another order.
kernel void gdn_delta_step_sg4(device float       *S     [[buffer(0)]],
                              device const float *k     [[buffer(1)]],
                              device const float *q     [[buffer(2)]],
                              device const float *v     [[buffer(3)]],
                              device const float *decay [[buffer(4)]],
                              device const float *beta  [[buffer(5)]],
                              device float       *out   [[buffer(6)]],
                              constant uint      &head  [[buffer(7)]],
                              constant uint      &n_k   [[buffer(8)]],
                              constant float     &scale [[buffer(9)]],
                              uint hh   [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint n_sg [[simdgroups_per_threadgroup]]) {
    const uint T = head / 128;
    device const float4 *kd = (device const float4 *)(k + (ulong)(hh % n_k) * head);
    device const float4 *qd = (device const float4 *)(q + (ulong)(hh % n_k) * head);
    const float dcy = decay[hh];
    const float bt  = beta[hh];
    float4 kr[2], qr[2];
    for (uint t = 0; t < T; t++) {
        kr[t] = kd[lane + 32 * t];
        qr[t] = qd[lane + 32 * t];
    }
    for (uint j = sg; j < head; j += n_sg) {
        device float4 *Mr = (device float4 *)(S + ((ulong)hh * head + j) * head);
        float4 m[2];
        float s = 0.0f;
        for (uint t = 0; t < T; t++) {
            m[t] = Mr[lane + 32 * t] * dcy;
            s += dot(m[t], kr[t]);
        }
        s = simd_sum(s);
        const float dj = (v[(ulong)hh * head + j] - s) * bt;
        float o = 0.0f;
        for (uint t = 0; t < T; t++) {
            m[t] += dj * kr[t];
            o += dot(m[t], qr[t]);
            Mr[lane + 32 * t] = m[t];
        }
        o = simd_sum(o);
        if (lane == 0) out[(ulong)hh * head + j] = o * scale;
    }
}

// Same as gdn_delta_step_sg4, also saving the pre-step state S into bak (eliminates separate 2 MB vcopy).
kernel void gdn_delta_step_sg4_bak(device float       *S     [[buffer(0)]],
                                  device const float *k     [[buffer(1)]],
                                  device const float *q     [[buffer(2)]],
                                  device const float *v     [[buffer(3)]],
                                  device const float *decay [[buffer(4)]],
                                  device const float *beta  [[buffer(5)]],
                                  device float       *out   [[buffer(6)]],
                                  constant uint      &head  [[buffer(7)]],
                                  constant uint      &n_k   [[buffer(8)]],
                                  constant float     &scale [[buffer(9)]],
                                  device float       *bak   [[buffer(10)]],
                                  uint hh   [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]],
                                  uint n_sg [[simdgroups_per_threadgroup]]) {
    const uint T = head / 128;
    device const float4 *kd = (device const float4 *)(k + (ulong)(hh % n_k) * head);
    device const float4 *qd = (device const float4 *)(q + (ulong)(hh % n_k) * head);
    const float dcy = decay[hh];
    const float bt  = beta[hh];
    float4 kr[2], qr[2];
    for (uint t = 0; t < T; t++) {
        kr[t] = kd[lane + 32 * t];
        qr[t] = qd[lane + 32 * t];
    }
    for (uint j = sg; j < head; j += n_sg) {
        const ulong row_off = ((ulong)hh * head + j) * head;
        device float4 *Mr = (device float4 *)(S + row_off);
        device float4 *Br = (device float4 *)(bak + row_off);
        float4 m[2];
        float s = 0.0f;
        for (uint t = 0; t < T; t++) {
            const float4 orig = Mr[lane + 32 * t];
            Br[lane + 32 * t] = orig;
            m[t] = orig * dcy;
            s += dot(m[t], kr[t]);
        }
        s = simd_sum(s);
        const float dj = (v[(ulong)hh * head + j] - s) * bt;
        float o = 0.0f;
        for (uint t = 0; t < T; t++) {
            m[t] += dj * kr[t];
            o += dot(m[t], qr[t]);
            Mr[lane + 32 * t] = m[t];
        }
        o = simd_sum(o);
        if (lane == 0) out[(ulong)hh * head + j] = o * scale;
    }
}

// ple_gate: per-stream signed-sqrt gate. One simdgroup per stream: the dot is
// reduced with simd_sum, then the stream scales the shared value vector.
kernel void ple_gate(device const float *key   [[buffer(0)]],
                     device const float *qry   [[buffer(1)]],
                     device const float *val   [[buffer(2)]],
                     device float       *gated [[buffer(3)]],
                     constant uint      &n     [[buffer(4)]],
                     constant float     &inv   [[buffer(5)]],
                     uint s    [[threadgroup_position_in_grid]],
                     uint lane [[thread_position_in_threadgroup]]) {
    device const float *ks = key + (ulong)s * n;
    device const float *qs = qry + (ulong)s * n;
    device float *gs = gated + (ulong)s * n;
    float d = 0.0f;
    for (uint i = lane; i < n; i += 32) d += ks[i] * qs[i];
    d = simd_sum(d) * inv;
    const float mag = sqrt(max(fabs(d), 1e-6f));
    const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + exp(-sgn * mag));
    for (uint i = lane; i < n; i += 32) gs[i] = val[i] * g;
}

// hc_mix_combine: mixed[j] = mean over streams of xn[j + s*n] * sigmoid(gate[j + s*n]).
// float4-vectorized HC mix combine (n % 4 == 0, grid = ceil((n/4)/256)).
kernel void hc_mix_combine(device const float4 *xn    [[buffer(0)]],
                          device const float4 *gate  [[buffer(1)]],
                          device float4       *mixed [[buffer(2)]],
                          constant uint       &n     [[buffer(3)]],
                          constant uint       &hc    [[buffer(4)]],
                          uint j4 [[thread_position_in_grid]]) {
    const uint n4 = n >> 2;
    if (j4 >= n4) return;
    float4 acc = 0.0f;
    for (uint s = 0; s < hc; s++) {
        const uint i = j4 + s * n4;
        acc += xn[i] / (1.0f + exp(-gate[i]));
    }
    mixed[j4] = acc * (1.0f / float(hc));
}

// hc_combine: res[j + s*n] += block_out[j] * 2*sigmoid(inject[s]/hc), float4 vectorized (grid = ceil((n/4)/256)).
kernel void hc_combine(device float4       *res       [[buffer(0)]],
                      device const float4 *block_out [[buffer(1)]],
                      device const float  *inject    [[buffer(2)]],
                      constant uint       &n         [[buffer(3)]],
                      constant uint       &hc        [[buffer(4)]],
                      uint j4 [[thread_position_in_grid]]) {
    const uint n4 = n >> 2;
    if (j4 >= n4) return;
    const float4 b = block_out[j4];
    const float inv_hc = 1.0f / float(hc);
    for (uint s = 0; s < hc; s++) {
        const float w = 2.0f / (1.0f + exp(-inject[s] * inv_hc));
        res[j4 + s * n4] += b * w;
    }
}

// ple_row_gather: dequantize one table row per head. gid = head * blocks_per_row
// + block; rows[head] picks the row. Block 0 is row-aligned but later blocks
// are not, so every access goes through the byte-safe decode_block.
kernel void ple_row_gather(device const uchar *tab          [[buffer(0)]],
                           device const uint  *rows         [[buffer(1)]],
                           device float       *out          [[buffer(2)]],
                           constant uint      &type         [[buffer(3)]],
                           constant ulong     &row_bytes    [[buffer(4)]],
                           constant uint      &block_elems  [[buffer(5)]],
                           constant uint      &block_bytes  [[buffer(6)]],
                           constant uint      &blocks_per_row [[buffer(7)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint hi = gid / blocks_per_row;
    const uint b  = gid % blocks_per_row;
    device const uchar *p = tab + (ulong)rows[hi] * row_bytes + (ulong)b * block_bytes;
    float vals[QK_K];
    decode_block(type, p, block_elems, vals);
    device float *dst = out + (ulong)hi * (blocks_per_row * block_elems) + (ulong)b * block_elems;
    for (uint i = 0; i < block_elems; i++) dst[i] = vals[i];
}

// l2norm per row: 1/sqrt(sum + eps), the form the model was trained
// with (llama.cpp build_gdn_l2_norm), not ggml's L2_NORM.
kernel void l2norm(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant uint      &n   [[buffer(2)]], constant float &eps [[buffer(3)]],
                   uint row  [[threadgroup_position_in_grid]],
                   uint lane [[thread_position_in_threadgroup]]) {
    device const float *xr = x + (ulong)row * n;
    device float *yr = y + (ulong)row * n;
    float sum = 0.0f;
    if (n % 4 == 0) {
        // float4 per lane: a 128-wide head is one step, not four
        device const float4 *x4 = (device const float4 *)xr;
        device float4 *y4 = (device float4 *)yr;
        for (uint i = lane; i < n / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
        sum = simd_sum(sum);
        const float s = 1.0f / sqrt(sum + eps);
        for (uint i = lane; i < n / 4; i += 32) y4[i] = x4[i] * s;
        return;
    }
    for (uint i = lane; i < n; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float s = 1.0f / sqrt(sum + eps);
    for (uint i = lane; i < n; i += 32) yr[i] = xr[i] * s;
}

// l2norm of the GDN's q and k in one dispatch: rows 0..n_k-1 of x go to q,
// the next n_k to k. n % 128 == 0.
kernel void l2norm_qk(device const float4 *x [[buffer(0)]], device float4 *q [[buffer(1)]],
                      constant uint       &n [[buffer(2)]], constant float &eps [[buffer(3)]],
                      device float4       *k [[buffer(4)]], constant uint &n_k [[buffer(5)]],
                      uint row  [[threadgroup_position_in_grid]],
                      uint lane [[thread_position_in_threadgroup]]) {
    device const float4 *xr = x + (ulong)row * (n / 4);
    device float4 *yr = row < n_k ? q + (ulong)row * (n / 4) : k + (ulong)(row - n_k) * (n / 4);
    float sum = 0.0f;
    for (uint i = lane; i < n / 4; i += 32) { const float4 v = xr[i]; sum += dot(v, v); }
    sum = simd_sum(sum);
    const float s = 1.0f / sqrt(sum + eps);
    for (uint i = lane; i < n / 4; i += 32) yr[i] = xr[i] * s;
}

// Fused one-token SSM pre-GDN step: ssm_gates + gdn_params + conv1d_step (k=4, dil=1) + silu + l2norm_qk.
// Grid: (2*n_k + n_v + 1, 1, 1) x (32, 1, 1).
// tg < n_k: q -> q_out; n_k <= tg < 2*n_k: k -> k_out; 2*n_k <= tg < 2*n_k + n_v: v -> conv[tg*head..];
// tg == 2*n_k + n_v: ba -> decay, beta.
struct gdn_pre_args { uint head, n_k, n_v; float eps; };
kernel void gdn_pre(device const float *x     [[buffer(0)]],
                    device const float4 *w    [[buffer(1)]],
                    device packed_float3 *hist [[buffer(2)]],
                    device float4 *q_out      [[buffer(3)]],
                    device float4 *k_out      [[buffer(4)]],
                    device float4 *conv_out   [[buffer(5)]],
                    device const float *ba    [[buffer(6)]],
                    device const float *dt    [[buffer(7)]],
                    device const float *la    [[buffer(8)]],
                    device float *decay       [[buffer(9)]],
                    device float *beta        [[buffer(10)]],
                    constant gdn_pre_args &a  [[buffer(11)]],
                    uint tg   [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint n_heads = 2 * a.n_k + a.n_v;
    if (tg >= n_heads) {
        for (uint hh = lane; hh < a.n_v; hh += 32) {
            beta[hh] = 1.0f / (1.0f + exp(-ba[hh]));
            const float u = ba[a.n_v + hh] + dt[hh];
            const float sp = u > 20.0f ? u : log(1.0f + exp(u));
            decay[hh] = exp(la[hh] * sp);
        }
        return;
    }
    const uint h4 = a.head / 4;
    if (h4 <= 64) {
        float4 v[2];
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; j++) {
            const uint i = lane + j * 32;
            v[j] = 0.0f;
            if (i >= h4) continue;
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4; q++) {
                const uint c = tg * a.head + i * 4 + q;
                const float4 wc = w[c];
                const float3 h = hist[c];
                const float xv = x[c];
                float r = 0.0f;
                r += wc.x * h.x; r += wc.y * h.y; r += wc.z * h.z; r += wc.w * xv;
                hist[c] = float3(h.y, h.z, xv);
                v[j][q] = r;
            }
            v[j] = v[j] / (1.0f + exp(-v[j]));
            s += dot(v[j], v[j]);
        }
        if (tg < 2 * a.n_k) {
            const float sc = 1.0f / sqrt(simd_sum(s) + a.eps);
            device float4 *dst = tg < a.n_k ? q_out + (ulong)tg * h4 : k_out + (ulong)(tg - a.n_k) * h4;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; j++) {
                const uint i = lane + j * 32;
                if (i < h4) dst[i] = v[j] * sc;
            }
        } else {
            device float4 *dst = conv_out + (ulong)tg * h4;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; j++) {
                const uint i = lane + j * 32;
                if (i < h4) dst[i] = v[j];
            }
        }
        return;
    }
    device float4 *dst = tg < a.n_k ? q_out + (ulong)tg * h4
                       : tg < 2 * a.n_k ? k_out + (ulong)(tg - a.n_k) * h4
                       : conv_out + (ulong)tg * h4;
    float s = 0.0f;
    for (uint i = lane; i < h4; i += 32) {
        float4 v;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; q++) {
            const uint c = tg * a.head + i * 4 + q;
            const float4 wc = w[c];
            const float3 h = hist[c];
            const float xv = x[c];
            float r = 0.0f;
            r += wc.x * h.x; r += wc.y * h.y; r += wc.z * h.z; r += wc.w * xv;
            hist[c] = float3(h.y, h.z, xv);
            v[q] = r;
        }
        v = v / (1.0f + exp(-v));
        dst[i] = v;
        s += dot(v, v);
    }
    if (tg < 2 * a.n_k) {
        const float sc = 1.0f / sqrt(simd_sum(s) + a.eps);
        for (uint i = lane; i < h4; i += 32) dst[i] *= sc;
    }
}

// Fused one-token SSM post-GDN: rmsnorm_w(attn, ssm_norm) * sigmoid(z) -> normed.
// One 32-lane simdgroup per head (n_v TGs). head % 4 == 0.
// Fused rmsnorm_w (one value-head row per threadgroup) + mul_sigmoid.
// Bit-exact with the rmsnorm_w + mul_sigmoid pair: the same lane-strided
// scalar sum of squares (no float4 dot, no fma-heavy regrouping) and the
// same per-element expressions. Any other rounding order perturbs the MoE
// router logits just enough to flip discrete top-k expert picks and the
// decoded text diverges from the unfused path.
kernel void ssm_post(device const float *attn [[buffer(0)]],
                     device const float *w    [[buffer(1)]],
                     device const float *z    [[buffer(2)]],
                     device float       *out  [[buffer(3)]],
                     constant uint      &head [[buffer(4)]],
                     constant float     &eps  [[buffer(5)]],
                     uint tg   [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    device const float *xr = attn + (ulong)tg * head;
    device const float *zr = z + (ulong)tg * head;
    device float *yr = out + (ulong)tg * head;
    float sum = 0.0f;
    for (uint i = lane; i < head; i += 32) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(head) + eps);
    for (uint i = lane; i < head; i += 32) yr[i] = xr[i] * scale * w[i];
    for (uint i = lane; i < head; i += 32) yr[i] = yr[i] / (1.0f + exp(-zr[i]));
}

// GDN gates: beta = sigmoid(ba[h]), alpha = a[h] * softplus(ba[n_v+h] + dt[h]).
kernel void ssm_gates(device const float *ba    [[buffer(0)]],
                      device const float *dt    [[buffer(1)]],
                      device const float *a     [[buffer(2)]],
                      device float       *gates [[buffer(3)]],
                      constant uint      &n_v   [[buffer(4)]],
                      uint hh [[thread_position_in_grid]]) {
    if (hh >= n_v) return;
    gates[hh] = 1.0f / (1.0f + exp(-ba[hh]));
    const float x = ba[n_v + hh] + dt[hh];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    gates[n_v + hh] = a[hh] * sp;
}

// y = x * sigmoid(z): the per-head output gate of the GDN norm.
kernel void mul_sigmoid(device const float *x [[buffer(0)]], device const float *z [[buffer(1)]],
                        device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = x[gid] / (1.0f + exp(-z[gid]));
}

// h1 = silu(h1) * h2: the MoE expert activation.
kernel void silu_mul(device float *h1 [[buffer(0)]], device const float *h2 [[buffer(1)]],
                     constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        const float g = h1[gid] / (1.0f + exp(-h1[gid]));
        h1[gid] = g * h2[gid];
    }
}

// NEOX rope: rotate pairs (p, p + n_rot/2) for the first n_rot dims of each
// head. One threadgroup per head; positions are all equal for text.
kernel void rope_neox(device float *x [[buffer(0)]],
                      constant uint  &head_dim  [[buffer(1)]],
                      constant uint  &n_rot     [[buffer(2)]],
                      constant uint  &pos       [[buffer(3)]],
                      constant float &freq_base [[buffer(4)]],
                      uint hh   [[threadgroup_position_in_grid]],
                      uint lane [[thread_position_in_threadgroup]]) {
    const uint hrot = n_rot / 2;
    device float *xh = x + (ulong)hh * head_dim;
    for (uint p = lane; p < hrot; p += 32) {
        const float theta = (float)pos * pow(freq_base, -2.0f * (float)p / (float)n_rot);
        const float c = cos(theta), s = sin(theta);
        const float x0 = xh[p], x1 = xh[p + hrot];
        xh[p]        = x0 * c - x1 * s;
        xh[p + hrot] = x0 * s + x1 * c;
    }
}

// q | gate split: per-head rmsnorm of the first hd elements with w, then copy
// the second hd elements (the output gate) unchanged. One simdgroup per head.
kernel void q_gate_norm(device const float *qfull [[buffer(0)]],
                        device const float *w     [[buffer(1)]],
                        device float       *qn    [[buffer(2)]],
                        device float       *gatev [[buffer(3)]],
                        constant uint      &hd    [[buffer(4)]],
                        constant float     &eps   [[buffer(5)]],
                        uint hh   [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    device const float *xh = qfull + (ulong)hh * 2 * hd;
    device float *qh = qn + (ulong)hh * hd;
    device float *gh = gatev + (ulong)hh * hd;
    float sum = 0.0f;
    for (uint i = lane; i < hd; i += 32) sum += xh[i] * xh[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(hd) + eps);
    for (uint i = lane; i < hd; i += 32) {
        qh[i] = xh[i] * scale * w[i];
        gh[i] = xh[hd + i];
    }
}

// Selected-key attention: one threadgroup per query head, NW warps splitting
// the keys. Phase 1 scores the selected keys (lane-strided dot), phase 2
// softmaxes in threadgroup memory, phase 3 accumulates the weighted V rows.
// A single warp left the GPU almost idle (nh threadgroups) and serialized one
// simd_sum per key; the key loops are split across the warps instead.
#define ATTN_MAX_SEL 4096
#define ATTN_MAX_WARPS 8

// ---- quantized KV rows (SG_KV_TYPE) ----
// fmt 0: f32. fmt 1 (q4): 32 values as a half scale and 16 nibble bytes, value
// = (nibble - 8) * scale, 18 bytes. fmt 2 (q8): a half scale, 2 bytes of
// padding and 32 signed bytes, 36 bytes. The padding is needed: in 34-byte
// blocks four adjacent byte loads at 2 mod 4 read wrong values on the 5600M
// (tests/test_kvq.m). Rows of kv_dim values are kv_dim/32 blocks.
static inline uint kv_block(uint fmt) { return fmt == 1 ? 18 : 36; }
static inline float kv_elem(device const float *pf, uint fmt, uint kv_dim, ulong row, uint col) {
    if (fmt == 0) return pf[row * kv_dim + col];
    device const uchar *bp = (device const uchar *)pf + (row * (kv_dim / 32) + col / 32) * kv_block(fmt);
    const float d = float(*(device const half *)bp);
    if (fmt == 2) return float(as_type<char>(bp[4 + col % 32])) * d;
    const uchar byte = bp[2 + (col % 32) / 2];
    return (float((col & 1) ? (byte >> 4) : (byte & 0xF)) - 8.0f) * d;
}
// Values 4*c4 .. 4*c4+3 of a row.
static inline float4 kv_elem4(device const float *pf, uint fmt, uint kv_dim, ulong row, uint c4) {
    if (fmt == 0) return *(device const float4 *)(pf + row * kv_dim + c4 * 4);
    device const uchar *bp = (device const uchar *)pf + (row * (kv_dim / 32) + c4 / 8) * kv_block(fmt);
    const float d = float(*(device const half *)bp);
    const uint j = c4 % 8;
    if (fmt == 2) {
        return float4(as_type<char4>(*(device const uint *)(bp + 4 + j * 4))) * d;
    }
    const uint w = *(device const ushort *)(bp + 2 + j * 2);
    return (float4(w & 0xF, (w >> 4) & 0xF, (w >> 8) & 0xF, w >> 12) - 8.0f) * d;
}

// Quantize one 32-value block of a row: tg.x = block, tg.y = row. The q8 scale
// is the block's max magnitude over 127. The q4 codes are [-8, 7], so its scale
// has a sign: the largest value gets code -8 and is not clipped to 7 steps.
// KVQ_FIT 1 stops there; 2 (default) also tries smaller steps of both signs,
// keeps the one with the least squared error and refits it to its codes.
#ifndef KVQ_FIT
#define KVQ_FIT 2
#endif
static inline float kvq_widen(half h) {   // normal numbers; smaller ones count as 0
    const uint b = as_type<ushort>(h), e = (b >> 10) & 31;
    return e == 0 ? 0.0f : as_type<float>(((b & 0x8000) << 16) | ((e + 112) << 23) | ((b & 0x3FF) << 13));
}
static inline float kvq_err(float x, float d) {
    const float inv = 1.0f / d;
    const float e = clamp(round(x * inv), -8.0f, 7.0f) * d - x;
    return simd_sum(e * e);
}
static inline half kvq_scale4(float x, float mx) {
#if KVQ_FIT == 0
    return half(mx / 8.0f);
#else
    const float top = simd_max(x) >= mx ? -mx / 8.0f : mx / 8.0f;
    float best = kvq_widen(half(top));
    if (best == 0.0f) return 0.0h;
#if KVQ_FIT == 2
    float eb = kvq_err(x, best);
    for (uint i = 1; i < 16; i++) {
        const float d = kvq_widen(half(((i & 1) ? -top : top) * (1.0f - 0.05f * float(i / 2))));
        if (d == 0.0f) continue;
        const float e = kvq_err(x, d);
        if (e < eb) { eb = e; best = d; }
    }
    const float inv_b = 1.0f / best;
    const float c = clamp(round(x * inv_b), -8.0f, 7.0f), cc = simd_sum(c * c);
    const float d = cc > 0.0f ? kvq_widen(half(simd_sum(c * x) / cc)) : 0.0f;
    if (d != 0.0f && kvq_err(x, d) < eb) best = d;
#endif
    return half(best);
#endif
}
kernel void kvq_store(device const float *src [[buffer(0)]],
                      device uchar       *dst [[buffer(1)]],
                      constant uint      &kv_dim [[buffer(2)]],
                      constant uint      &row0 [[buffer(3)]],
                      constant uint      &fmt  [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    const uint nb = kv_dim / 32;
    if (tg.x >= nb) return;
    const uint row = row0 + tg.y;
    const float v = src[(ulong)tg.y * kv_dim + tg.x * 32 + lane];
    const float mx = simd_max(fabs(v));
    const half d = fmt == 2 ? half(mx / 127.0f) : kvq_scale4(v, mx);
    // The step is widened by its bits: from float(d) the compiler takes the
    // reciprocal in half precision, 4e-4 off, and codes near .5 go astray.
    const float df = kvq_widen(d), inv = df != 0.0f ? 1.0f / df : 0.0f;
    device uchar *o = dst + ((ulong)row * nb + tg.x) * kv_block(fmt);
    if (lane == 0) *(device half *)o = d;
    if (fmt == 2) {
        const uchar q = as_type<uchar>((char)clamp((int)round(v * inv), -127, 127));
        const uint q0 = uint(q);
        const uint q1 = simd_shuffle_down(q0, 1);
        const uint q2 = simd_shuffle_down(q0, 2);
        const uint q3 = simd_shuffle_down(q0, 3);
        if ((lane & 3u) == 0u) {
            ((device uint *)(o + 4))[lane >> 2] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    } else {
        const int q = clamp((int)round(v * inv), -8, 7) + 8;
        const int q1 = simd_shuffle_down(q, 1);
        if ((lane & 1u) == 0u) {
            o[2 + (lane >> 1)] = (uchar)(q | (q1 << 4));
        }
    }
}

// The inverse, for handing a quantized mirror back to the host path.
kernel void kvq_load(device const float *src [[buffer(0)]],
                     device float       *dst [[buffer(1)]],
                     constant uint      &kv_dim [[buffer(2)]],
                     constant uint      &fmt [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    if (tg.x >= kv_dim / 32) return;
    const uint col = tg.x * 32 + lane;
    dst[(ulong)tg.y * kv_dim + col] = kv_elem(src, fmt, kv_dim, tg.y, col);
}

kernel void attn_sel(device const float *q   [[buffer(0)]],
                     device const float *k   [[buffer(1)]],
                     device const float *v   [[buffer(2)]],
                     device const uint  *sel [[buffer(3)]],
                     constant uint      &n_sel   [[buffer(4)]],
                     device float       *out     [[buffer(5)]],
                     constant uint      &hd      [[buffer(6)]],
                     constant uint      &kv_dim  [[buffer(7)]],
                     constant uint      &nkv     [[buffer(8)]],
                     constant uint      &nh      [[buffer(9)]],
                     constant float     &scale   [[buffer(10)]],
                     constant uint      &q4      [[buffer(11)]],
                     uint hh   [[threadgroup_position_in_grid]],
                     uint tid  [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint warp [[simdgroup_index_in_threadgroup]],
                     uint nw   [[simdgroups_per_threadgroup]]) {
    threadgroup float scores[ATTN_MAX_SEL];
    threadgroup float red[32 * ATTN_MAX_WARPS];   // per-warp partials
    threadgroup float total;
    if (n_sel > ATTN_MAX_SEL || nw > ATTN_MAX_WARPS) return;
    const uint stride = nw * 32;
    const uint kvh = hh * nkv / nh;
    device const float *qh = q + (ulong)hh * hd;

    for (uint i = warp; i < n_sel; i += nw) {
        float acc = 0.0f;
        for (uint d = lane; d < hd; d += 32) acc += qh[d] * kv_elem(k, q4, kv_dim, sel[i], kvh * hd + d);
        acc = simd_sum(acc) * scale;
        if (lane == 0) scores[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // max over all scores, warp partials combined in shared memory
    float mx = -INFINITY;
    for (uint i = tid; i < n_sel; i += stride) mx = max(mx, scores[i]);
    mx = simd_max(mx);
    if (lane == 0) red[warp] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = red[0];
        for (uint w = 1; w < nw; w++) m = max(m, red[w]);
        red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];

    float s = 0.0f;
    for (uint i = tid; i < n_sel; i += stride) { scores[i] = exp(scores[i] - mx); s += scores[i]; }
    s = simd_sum(s);
    if (lane == 0) red[warp] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint w = 0; w < nw; w++) t += red[w];
        total = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_sel; i += stride) scores[i] /= total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // weighted sum of the selected V rows: each warp accumulates its keys per
    // d, then the warps' partials are summed. The d loop is uniform across
    // threads (lane may be past hd) so the barriers stay in uniform control.
    device float *oh = out + (ulong)hh * hd;
    for (uint d0 = 0; d0 < hd; d0 += 32) {
        const uint d = d0 + lane;
        float acc = 0.0f;
        if (d < hd) {
            for (uint i = warp; i < n_sel; i += nw) {
                acc += scores[i] * kv_elem(v, q4, kv_dim, sel[i], kvh * hd + d);
            }
        }
        red[warp * 32 + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0 && d < hd) {
            float t = 0.0f;
            for (uint w = 0; w < nw; w++) t += red[w * 32 + lane];
            oh[d] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// x = silu(x * s): the HC low-rank bottleneck (pre-scaled by 1/hc).
kernel void scale_silu(device float *x [[buffer(0)]], constant float &s [[buffer(1)]],
                       constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        const float v = x[gid] * s;
        x[gid] = v / (1.0f + exp(-v));
    }
}

// scale_silu_inj was removed: fusing the inject copy required one full
// di matvec (n_out = lr + hc) instead of the two row-split matvecs, and
// ml_mv_fast picks a different accumulation grouping for the wider n_out,
// so the bits differed and top-k expert routing flipped (measured maxdiff
// 0.85 on Qwen4-35B logits). The unfused scale_silu + separate inject
// matvec is bit-exact and costs only one extra tiny dispatch.

// decay = exp(alpha), beta = sigmoid logit: splits the GDN gate vector.
kernel void gdn_params(device const float *gates [[buffer(0)]],
                       device float *decay [[buffer(1)]], device float *beta [[buffer(2)]],
                       constant uint &n_v [[buffer(3)]], uint hh [[thread_position_in_grid]]) {
    if (hh < n_v) {
        decay[hh] = exp(gates[n_v + hh]);
        beta[hh] = gates[hh];
    }
}

kernel void axpy(device float *y [[buffer(0)]], device const float *x [[buffer(1)]],
                 constant float &a [[buffer(2)]], constant uint &n [[buffer(3)]],
                 uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] += a * x[gid];
}

// y += x * gate[0]: weighted accumulate with the weight still on the GPU.
kernel void axpy_gate(device float *y [[buffer(0)]], device const float *x [[buffer(1)]],
                      device const float *gate [[buffer(2)]], constant uint &n [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] += x[gid] * gate[0];
}

kernel void dot_f32(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                    device float *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                    uint lane [[thread_position_in_threadgroup]]) {
    float s = 0.0f;
    for (uint i = lane; i < n; i += 32) s += a[i] * b[i];
    s = simd_sum(s);
    if (lane == 0) out[0] = s;
}

// ---- bandwidth / residency probe kernels ---------------------------------

kernel void fill_f4(device float4 *dst [[buffer(0)]],
                    constant uint &n [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = float4(1.0f, 2.0f, 3.0f, 4.0f);
}

kernel void sum_f4(device const float4 *src [[buffer(0)]],
                   device float *out [[buffer(1)]],
                   constant uint &n [[buffer(2)]],
                   constant uint &stride [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    uint i = gid;
    for (; i + 3 * stride < n; i += 4 * stride) {
        a0 += src[i];
        a1 += src[i + stride];
        a2 += src[i + 2 * stride];
        a3 += src[i + 3 * stride];
    }
    for (; i < n; i += stride) a0 += src[i];
    const float4 acc = (a0 + a1) + (a2 + a3);
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}

kernel void copy_f4(device const float4 *src [[buffer(0)]],
                    device float4 *dst [[buffer(1)]],
                    constant uint &n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

// ---- dequant_to_f32: one thread per block --------------------------------

kernel void dequant_to_f32(device const uchar *src        [[buffer(0)]],
                           device float       *dst        [[buffer(1)]],
                           constant uint      &type       [[buffer(2)]],
                           constant uint      &n_blocks   [[buffer(3)]],
                           constant uint      &block_elems[[buffer(4)]],
                           constant uint      &block_bytes[[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= n_blocks) return;
    device const uchar *p = src + (ulong)gid * block_bytes;
    float vals[QK_K];
    decode_block(type, p, block_elems, vals);
    for (uint i = 0; i < block_elems; i++) dst[(ulong)gid * block_elems + i] = vals[i];
}

// ---- matvec, M = 1: one simdgroup (32 lanes) per output row ---------------

// ---- vectorized matvec decoders ------------------------------------------
// Fused decode+dot of one lane's 8 consecutive weights (i % 8 == 0) of a
// 256-element block against x0 = x[i..i+3], x1 = x[i+4..i+7]. Same values as
// the *_sub decoders, but: weights come in as whole 16-bit words (blocks are
// only 2-byte aligned) and unpack 4 at a time through uchar4; the block scale
// multiplies the 8-wide sum once instead of each element; x is two float4
// loads into hardware dot(). Summation order differs from the per-element
// form, so results match the oracle to rounding, not bit for bit (the dequant
// kernel keeps the exact *_sub path).

static inline uint w32_at(device const ushort *w) {   // 2-byte aligned dword
    return uint(w[0]) | (uint(w[1]) << 16);
}

static inline float4 u8x4(uint w) {
    return float4(as_type<uchar4>(w));
}

// Sign masks for 8 weights from one byte: bit j set -> negative.
static inline float4 sgn4(uint s, uint4 bits) {
    return select(float4(1.0f), float4(-1.0f), (uint4(s) & bits) != 0u);
}

static inline float q6_K_dot8(device const uchar *p, uint i, float4 x0, float4 x1) {
    const uint n128 = i >> 7, e = i & 127;
    const uint grp = e >> 5, l = e & 31;
    device const ushort *ql = (device const ushort *)(p + n128 * 64 + l + (grp & 1) * 32);
    device const ushort *qh = (device const ushort *)(p + 128 + n128 * 32 + l);
    const float scale = half_at(p + 208) *
                        float(((device const char *)(p + 192))[n128 * 8 + (l >> 4) + 2 * grp]);
    const uint nib = (grp >> 1) * 4, shift = 2 * grp;
    const uint qa = ((w32_at(ql)     >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh)     >> shift) & 0x03030303u) << 4);
    const uint qb = ((w32_at(ql + 2) >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh + 2) >> shift) & 0x03030303u) << 4);
    return scale * (dot(u8x4(qa) - 32.0f, x0) + dot(u8x4(qb) - 32.0f, x1));
}

// Q5_K: weight = d*sc * (nibble | high bit << 4) - dmin*m, so the 8-wide dot
// is d*sc * dot(q, x) - dmin*m * sum(x). The high bits of 8 weights sit in
// bit 2*j + hf of 8 consecutive qh bytes: one mask per 32-bit word.
static inline float q5_K_dot8(device const uchar *p, uint i, float4 x0, float4 x1) {
    const uint j = i >> 6, e = i & 63, l = e & 31, hf = e >> 5;
    uchar sc, mm;
    get_scale_min_k4(2 * j + hf, p + 4, &sc, &mm);
    const float d1 = half_at(p) * float(sc);
    const float m1 = half_at(p + 2) * float(mm);
    device const ushort *qh = (device const ushort *)(p + 16 + l);
    device const ushort *qs = (device const ushort *)(p + 48 + j * 32 + l);
    const uint nib = hf * 4, hb = 2 * j + hf;
    const uint va = ((w32_at(qs)     >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh)     >> hb) & 0x01010101u) << 4);
    const uint vb = ((w32_at(qs + 2) >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh + 2) >> hb) & 0x01010101u) << 4);
    const float4 one = float4(1.0f);
    return d1 * (dot(u8x4(va), x0) + dot(u8x4(vb), x1)) - m1 * (dot(x0, one) + dot(x1, one));
}

// Branchless get_scale_min_k4 from the 12 scale bytes loaded as 3 dwords.
static inline float2 scale_min_k4w(uint idx, uint s0, uint s1, uint s2) {
    const uint k = idx & 3, sh = 8 * k;
    const uint b0 = (s0 >> sh) & 0xFFu, b1 = (s1 >> sh) & 0xFFu, b2 = (s2 >> sh) & 0xFFu;
    const uint dl = b0 & 63u, ml = b1 & 63u;
    const uint dh = (b2 & 0xFu) | ((b0 >> 6) << 4), mh = (b2 >> 4) | ((b1 >> 6) << 4);
    return idx < 4 ? float2(float(dl), float(ml)) : float2(float(dh), float(mh));
}

// Q5_K with a lane layout matched to the storage: lane = 8*j + t takes qs
// bytes 4t..4t+3 of 64-chunk j, both nibbles - weights 64j+4t..+3 (low) and
// 64j+32+4t..+3 (high) - so it reads one aligned qs dword and one aligned qh
// dword instead of four 2-byte-aligned words, and no qs byte is read twice.
// Needs 4-byte aligned blocks (rows of 176-byte blocks at 4-aligned offsets).
static inline float q5_K_dot8a(device const uchar *p, uint lane, device const float *xb) {
    const uint j = lane >> 3, t = lane & 7;
    device const uint *sw = (device const uint *)(p + 4);
    const uint s0 = sw[0], s1 = sw[1], s2 = sw[2];
    const float2 a0 = scale_min_k4w(2 * j, s0, s1, s2), a1 = scale_min_k4w(2 * j + 1, s0, s1, s2);
    const float sc0 = a0.x, m0 = a0.y, sc1 = a1.x, m1 = a1.y;
    const float d = half_at(p), dmin = half_at(p + 2);
    const uint qs = *(device const uint *)(p + 48 + j * 32 + 4 * t);
    const uint qh = *(device const uint *)(p + 16 + 4 * t);
    const uint va = (qs & 0x0F0F0F0Fu)        | (((qh >> (2 * j))     & 0x01010101u) << 4);
    const uint vb = ((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * j + 1)) & 0x01010101u) << 4);
    const float4 xa = *(device const float4 *)(xb + 64 * j + 4 * t);
    const float4 xc = *(device const float4 *)(xb + 64 * j + 32 + 4 * t);
    const float4 one = float4(1.0f);
    return d * (float(sc0) * dot(u8x4(va), xa) + float(sc1) * dot(u8x4(vb), xc))
         - dmin * (float(m0) * dot(xa, one) + float(m1) * dot(xc, one));
}

static inline float iq2_xs_dot8(device const uchar *p, uint i, float4 x0, float4 x1) {
    device const ushort *qs = (device const ushort *)(p + 2);
    device const uchar *scales = p + 2 + QK_K / 8 * 2;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint q = qs[4 * ib32 + l];
    const ulong grid = iq2xs_grid[q & 511];
    // ksigns_iq2xs[k] == k | parity(k) << 7: an even count of negatives
    const uint s7 = q >> 9;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    return db * (dot(u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                 dot(u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)), x1));
}

static inline float iq2_s_dot8(device const uchar *p, uint i, float4 x0, float4 x1) {
    device const uchar *qs = p + 2;
    device const uchar *qh = p + 2 + QK_K / 4;
    device const uchar *signs = qs + QK_K / 8;
    device const uchar *scales = p + 2 + QK_K / 4 + QK_K / 32;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint gi = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const ulong grid = iq2s_grid[gi];
    const uint s = signs[ib32 * 4 + l];
    return db * (dot(u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                 dot(u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)), x1));
}

// ---- repacked dense rows (gx_format.h) -------------------------------------
// Q8_0, Q5_K and Q6_K rows rewritten at load as separate aligned arrays over
// chunks of 32 weights: A main bits, B high bits, S small scales, D fp16
// scales. The type is 200 + the ggml type, with n_in / 256 in the bits above
// the low byte (it gives the array offsets). Same bits, same values.
static inline bool rp_is(uint type) { return (type & 0xffu) >= 200u; }
// Prompt kernels compiled for one format (function constant 23): the decoder's
// type tests fold away.
constant uint mm_ty_c [[function_constant(23)]];
constant bool mm_ty_on = is_function_constant_defined(mm_ty_c);
static inline uint mm_ty(uint type) { return mm_ty_on ? mm_ty_c : type; }
// Types 245 and 246: Q5_K and Q6_K rows that keep the A, B, S and D of each 256
// weights together (RP_B5, RP_B6 bytes). With whole-row arrays the 64 rows of a
// prompt tile touch four cache lines each, more than the 16 KB L0 cache holds
// (2048 -> 12288, 1024 tokens: 18.9 against 12.2 ms for the ggml blocks and 11.9
// for these). The output matrix keeps the arrays, which the drafter reads too.
#define RP_B4 152
#define RP_B5 184
#define RP_B6 216
#define RP_B20 144
static inline bool rp4(uint t) { return t == 212u || t == 244u; }
static inline bool rp5(uint t) { return t == 213u || t == 245u; }
static inline bool rp6(uint t) { return t == 214u || t == 246u; }
static inline bool rp20(uint t) { return t == 220u || t == 252u; }
struct rp_chunk { uint4 a, b; uint2 h; float2 s, m; };
// where chunk c of a Q4_K, Q5_K, Q6_K or IQ4_NL row keeps its parts
struct rp_at { device const uint2 *a; device const uchar *b, *s, *d; };
static inline rp_at rp_where(uint t, device const uchar *row, uint nc, uint c) {
    if (rp20(t)) {
        if (t >= 240) {
            device const uchar *p = row + (c / 8) * RP_B20;
            const uint k = c & 7;
            return { (device const uint2 *)(p + k * 16), p, p, p + 128 + k * 2 };
        }
        return { (device const uint2 *)(row + c * 16), row, row, row + nc * 16 + c * 2 };
    }
    const uint hb = rp4(t) ? 0 : rp5(t) ? 4 : 8, db = (rp4(t) || rp5(t)) ? 4 : 2;   // bytes of high bits a chunk, of scales a block
    if (t >= 240) {
        device const uchar *p = row + (c / 8) * (rp4(t) ? RP_B4 : rp5(t) ? RP_B5 : RP_B6);
        const uint k = c & 7;
        return { (device const uint2 *)(p + k * 16), p + 128 + k * hb, p + 128 + 8 * hb + k * 2, p + 144 + 8 * hb };
    }
    return { (device const uint2 *)(row + c * 16), row + nc * 16 + c * hb, row + nc * (16 + hb) + c * 2, row + nc * (18 + hb) + c / 8 * db };
}
static inline rp_chunk rp_load(uint t, device const uchar *row, uint nc, uint c) {
    rp_chunk r;
    r.b = 0; r.h = 0; r.m = 0.0f;
    if (t == 208) {
        r.a = ((device const uint4 *)row)[2 * c];
        r.b = ((device const uint4 *)row)[2 * c + 1];
        r.s = float2(float(((device const half *)(row + nc * 32))[c]));
        return r;
    }
    const rp_at p = rp_where(t, row, nc, c);
    r.a = uint4(p.a[0], p.a[1]);
    if (rp20(t)) {
        r.s = float2(float(*(device const half *)p.d));
    } else if (rp4(t) || rp5(t)) {
        if (rp5(t)) r.h.x = *(device const uint *)p.b;
        const float2 sm = float2(*(device const uchar2 *)p.s) * float2(*(device const half2 *)p.d);
        r.s = sm.xx; r.m = sm.yy;
    } else {
        r.h = *(device const uint2 *)p.b;
        r.s = float2(*(device const char2 *)p.s) * float(*(device const half *)p.d);
    }
    return r;
}
// the integer part q of weights 16*hf + 4*i .. +3 of a chunk
static inline float4 rp_q4(uint t, thread const rp_chunk &r, uint hf, uint i) {
    if (t == 208) return float4(as_type<char4>(hf ? r.b[i] : r.a[i]));
    const uint n = (r.a[i] >> (4 * hf)) & 0x0F0F0F0Fu;
    if (rp20(t)) {
        const uchar4 q = as_type<uchar4>(n);
        return float4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y], kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]);
    }
    if (rp4(t)) return float4(as_type<uchar4>(n));
    if (rp5(t)) return float4(as_type<uchar4>(n | (((r.h.x >> (4 * hf + i)) & 0x01010101u) << 4)));
    return float4(as_type<uchar4>(n | (((r.h[hf] >> (2 * i)) & 0x03030303u) << 4)));
}
static inline float4 rp_w4(uint t, thread const rp_chunk &r, uint hf, uint i) {
    const float4 q = rp_q4(t, r, hf, i);
    return (rp4(t) || rp5(t)) ? r.s.x * q - r.m.x : rp6(t) ? r.s[hf] * (q - 32.0f) : r.s.x * q;
}

// One lane's partial dot product of a weight row with x, over blocks
// b0, b0+bstep, ... < nb. Shared by matvec, matvec_group and matvec_sw so the
// quant branches exist once.
// MV_SCALAR (function constant 0, default false) selects the per-element
// decoders for A/B runs: SG_MV_SCALAR=1 on the host.
constant bool mv_scalar [[function_constant(0)]];
// function constant 2 (default on): the aligned Q5_K layout (SG_Q5A=0 off)
constant bool q5a_c [[function_constant(2)]];
constant bool q5a_on = is_function_constant_defined(q5a_c) ? q5a_c : true;
constant bool skip_cold_c [[function_constant(3)]];
constant bool skip_cold = is_function_constant_defined(skip_cold_c) ? skip_cold_c : false;
// matvec_group_xr stages cold rows in threadgroup memory (off: function constant 4 = false)
constant bool xr_stage_c [[function_constant(4)]];
constant bool xr_stage = is_function_constant_defined(xr_stage_c) ? xr_stage_c : true;
#define XR_STAGE 4352   // bytes: 4 rows of a 2048-wide IQ4_XS row (1088 B)

static inline float mv_acc(uint type, device const uchar *p, device const float *x,
                           uint n_in, uint lane, uint b0, uint bstep) {
    float acc = 0.0f;
    if (rp_is(type)) {
        const uint t = type & 0xffu, nc = n_in / 32;
        for (uint b = b0; b < n_in / 256; b += bstep) {
            const rp_chunk c = rp_load(t, p, nc, b * 8 + (lane >> 2));
            device const float4 *x4 = (device const float4 *)(x + b * 256 + lane * 8);
            const uint i = 2 * (lane & 1), hf = (lane >> 1) & 1;
            acc += dot(rp_w4(t, c, hf, i), x4[0]) + dot(rp_w4(t, c, hf, i + 1), x4[1]);
        }
    } else if (type == 8 && n_in % 256 == 0 && !mv_scalar) {
        // Q8_0, 8 blocks of 32 per simdgroup step: 4 lanes per block, 8
        // consecutive int8 weights per lane read as four 16-bit words (blocks
        // are 34 bytes, so only 2-byte aligned), x as two float4.
        const uint n8 = n_in / 256, sub = lane & 3;
        for (uint b = b0; b < n8; b += bstep) {
            const uint bi = b * 8 + (lane >> 2);
            device const uchar *q = p + (ulong)bi * 34;
            device const ushort *qs = (device const ushort *)(q + 2 + sub * 8);
            device const float4 *x4 = (device const float4 *)(x + bi * 32 + sub * 8);
            const float4 w0 = float4(as_type<char4>(w32_at(qs)));
            const float4 w1 = float4(as_type<char4>(w32_at(qs + 2)));
            acc += half_at(q) * (dot(w0, x4[0]) + dot(w1, x4[1]));
        }
    } else if (type == 0 && n_in % 128 == 0 && !mv_scalar) {
        // F32, 4 consecutive weights per lane (rows are 4-byte aligned)
        device const packed_float4 *w4 = (device const packed_float4 *)p;
        device const float4 *x4 = (device const float4 *)x;
        for (uint b = b0 * 32 + lane; b < n_in / 4; b += 32 * bstep) acc += dot(float4(w4[b]), x4[b]);
    } else if (type == 30 && n_in % 256 == 0 && !mv_scalar) {
        // BF16: 8 consecutive values per lane as one 16-byte load. A bf16 is
        // the high half of a float, so each pair expands with a shift and a
        // mask instead of per-element 2-byte loads.
        const uint nb = n_in / 256;
        for (uint b = b0; b < nb; b += bstep) {
            const uint4 q = *(device const uint4 *)(p + (ulong)b * 512 + lane * 16);
            device const float4 *x4 = (device const float4 *)(x + b * 256 + lane * 8);
            const float4 a = float4(as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u),
                                    as_type<float>(q.y << 16), as_type<float>(q.y & 0xFFFF0000u));
            const float4 c = float4(as_type<float>(q.z << 16), as_type<float>(q.z & 0xFFFF0000u),
                                    as_type<float>(q.w << 16), as_type<float>(q.w & 0xFFFF0000u));
            acc += dot(a, x4[0]) + dot(c, x4[1]);
        }
    } else if (type == 0 || type == 1 || type == 30) {
        for (uint b = b0 * 32; b < n_in; b += 32 * bstep) {
            const uint e = b + lane;
            if (e < n_in) acc += elem_val(type, p, e) * x[e];
        }
    } else if (type == 8) {
        const uint nb = n_in / QK8_0;
        for (uint b = b0; b < nb; b += bstep) acc += q8_0_val(p + (ulong)b * 34, lane) * x[b * QK8_0 + lane];
    } else if (type == 20) {
        const uint nb = n_in / QK4_NL;
        for (uint b = b0; b < nb; b += bstep) acc += iq4_nl_val(p + (ulong)b * 18, lane) * x[b * QK4_NL + lane];
    } else if (type == 13 && n_in % 256 == 0 && !mv_scalar && q5a_on) {
        const uint nb = n_in / QK_K;
        for (uint b = b0; b < nb; b += bstep) acc += q5_K_dot8a(p + (ulong)b * 176, lane, x + b * QK_K);
    } else if ((type == 17 || type == 22 || type == 14 || type == 13) && !mv_scalar) {
        // vectorized decoders; x + lane*8 is 32-byte aligned (host asserts
        // a 16-byte aligned x offset, n_in % 256 == 0)
        const uint nb = n_in / QK_K;
        const uint bb = type == 17 ? 74 : type == 22 ? 82 : type == 13 ? 176 : 210;
        for (uint b = b0; b < nb; b += bstep) {
            device const uchar *q = p + (ulong)b * bb;
            device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8);
            const float4 x0 = x4[0], x1 = x4[1];
            if (type == 17)      acc += iq2_xs_dot8(q, lane * 8, x0, x1);
            else if (type == 22) acc += iq2_s_dot8(q, lane * 8, x0, x1);
            else if (type == 13) acc += q5_K_dot8(q, lane * 8, x0, x1);
            else                 acc += q6_K_dot8(q, lane * 8, x0, x1);
        }
    } else if (iqn_is(type)) {
        for (uint b = b0; b < n_in / QK_K; b += bstep) {
            device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8);
            float4 w0, w1;
            iqn_w8(type, p + (ulong)b * iq_bb(type), lane, w0, w1);
            acc += dot(w0, x4[0]) + dot(w1, x4[1]);
        }
    } else if (type == 17) {
        const uint nb = n_in / QK_K;
        for (uint b = b0; b < nb; b += bstep) {
            float v[8];
            iq2_xs_sub(p + (ulong)b * 74, lane * 8, v);
            for (uint j = 0; j < 8; j++) acc += v[j] * x[b * QK_K + lane * 8 + j];
        }
    } else if (type == 12 || type == 13 || type == 14 || type == 22 || type == 18) {
        const uint nb = n_in / QK_K;
        const uint bb = (type == 12) ? 144 : (type == 13) ? 176 : (type == 14) ? 210 : (type == 22) ? 82 : 98;
        for (uint b = b0; b < nb; b += bstep) {
            float v[8];
            device const uchar *q = p + (ulong)b * bb;
            if (type == 12)      q4_K_sub(q, lane * 8, v);
            else if (type == 13) q5_K_sub(q, lane * 8, v);
            else if (type == 14) q6_K_sub(q, lane * 8, v);
            else if (type == 22) iq2_s_sub(q, lane * 8, v);
            else                 iq3_xxs_sub(q, lane * 8, v);
            for (uint j = 0; j < 8; j++) acc += v[j] * x[b * QK_K + lane * 8 + j];
        }
    }
    return acc;
}

kernel void matvec(device const uchar *w         [[buffer(0)]],
                   device const float *x         [[buffer(1)]],
                   device float       *y         [[buffer(2)]],
                   constant uint      &type      [[buffer(3)]],
                   constant uint      &n_in      [[buffer(4)]],
                   constant uint      &n_out     [[buffer(5)]],
                   constant ulong     &row_bytes [[buffer(6)]],
                   uint row  [[threadgroup_position_in_grid]],
                   uint lane [[thread_position_in_threadgroup]]) {
    if (row >= n_out) return;
    device const uchar *p = w + (ulong)row * row_bytes;
    float acc = mv_acc(type, p, x, n_in, lane, 0, 1);
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Split-warp matvec: G warps cooperate on one output row, each taking every
// G-th block, then reduce across warps through threadgroup memory. More warps
// per row keeps latency-bound short matrices (few output rows) fed.
kernel void matvec_sw(device const uchar *w         [[buffer(0)]],
                      device const float *x         [[buffer(1)]],
                      device float       *y         [[buffer(2)]],
                      constant uint      &type      [[buffer(3)]],
                      constant uint      &n_in      [[buffer(4)]],
                      constant uint      &n_out     [[buffer(5)]],
                      constant ulong     &row_bytes [[buffer(6)]],
                      constant uint      &G         [[buffer(7)]],
                      uint row  [[threadgroup_position_in_grid]],
                      uint tid  [[thread_index_in_threadgroup]]) {
    if (row >= n_out) return;
    threadgroup float red[16];
    const uint lane = tid % 32;
    const uint warp = tid / 32;
    device const uchar *p = w + (ulong)row * row_bytes;
    float acc = mv_acc(type, p, x, n_in, lane, warp, G);
    acc = simd_sum(acc);
    if (lane == 0) red[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0 && lane == 0) {
        float s = 0.0f;
        for (uint g = 0; g < G; g++) s += red[g];
        y[row] = s;
    }
}

// Grouped matvec: G matrices of identical geometry, matrix g at byte offset
// off[g]; threadgroup tg handles row (tg % n_out) of matrix (tg / n_out).
// y is written as [g][n_out]. x_stride lets each matrix read its own slice of
// x (0 shares one input vector). Used to run every routed expert of a wave in
// one dispatch. The arguments travel in one struct because this driver drops
// setBytes beyond buffer index 7.
typedef struct {
    ulong off[8];
    uint  x_stride;
} mv_group_args;

kernel void matvec_group(device const uchar          *w         [[buffer(0)]],
                         device const float          *x         [[buffer(1)]],
                         device float                *y         [[buffer(2)]],
                         constant uint               &type      [[buffer(3)]],
                         constant uint               &n_in      [[buffer(4)]],
                         constant uint               &n_out     [[buffer(5)]],
                         constant ulong              &row_bytes [[buffer(6)]],
                         constant mv_group_args      &args      [[buffer(7)]],
                         uint tg   [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]]) {
    const uint g = tg / n_out, row = tg % n_out;
    device const uchar *p = w + args.off[g] + (ulong)row * row_bytes;
    device const float *xg = x + (ulong)g * args.x_stride;
    float acc = mv_acc(type, p, xg, n_in, lane, 0, 1);
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)g * n_out + row] = acc;
}

// Prefill form of matvec: one weight row is dequantized once and applied to
// T activation rows. x is [T][n_in], y is [T][n_out]; T is capped at 8.
kernel void matvec_multi(device const uchar *w   [[buffer(0)]],
                         device const float *x   [[buffer(1)]],
                         device float       *y   [[buffer(2)]],
                         constant uint      &type      [[buffer(3)]],
                         constant uint      &n_in      [[buffer(4)]],
                         constant uint      &n_out     [[buffer(5)]],
                         constant ulong     &row_bytes [[buffer(6)]],
                         constant uint      &T         [[buffer(7)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]]) {
    if (row >= n_out || T > 8) return;
    device const uchar *p = w + (ulong)row * row_bytes;
    float acc[8];
    for (uint t = 0; t < T; t++) acc[t] = 0.0f;

    if (type == 0 || type == 1 || type == 30) {
        for (uint b = 0; b < n_in; b += 32) {
            if (b + lane < n_in) {
                const float v = elem_val(type, p, b + lane);
                for (uint t = 0; t < T; t++) acc[t] += v * x[t * n_in + b + lane];
            }
        }
    } else if (type == 8) {
        const uint nb = n_in / QK8_0;
        for (uint b = 0; b < nb; b++) {
            const float v = q8_0_val(p + (ulong)b * 34, lane);
            for (uint t = 0; t < T; t++) acc[t] += v * x[t * n_in + b * QK8_0 + lane];
        }
    } else if (type == 20) {
        const uint nb = n_in / QK4_NL;
        for (uint b = 0; b < nb; b++) {
            const float v = iq4_nl_val(p + (ulong)b * 18, lane);
            for (uint t = 0; t < T; t++) acc[t] += v * x[t * n_in + b * QK4_NL + lane];
        }
    } else if (type == 17) {
        const uint nb = n_in / QK_K;
        for (uint b = 0; b < nb; b++) {
            float v[8];
            iq2_xs_sub(p + (ulong)b * 74, lane * 8, v);
            for (uint t = 0; t < T; t++)
                for (uint j = 0; j < 8; j++) acc[t] += v[j] * x[t * n_in + b * QK_K + lane * 8 + j];
        }
    } else if (type == 12 || type == 13 || type == 14 || type == 22 || type == 18) {
        const uint nb = n_in / QK_K;
        const uint bb = (type == 12) ? 144 : (type == 13) ? 176 : (type == 14) ? 210 : (type == 22) ? 82 : 98;
        for (uint b = 0; b < nb; b++) {
            float v[8];
            device const uchar *q = p + (ulong)b * bb;
            if (type == 12)      q4_K_sub(q, lane * 8, v);
            else if (type == 13) q5_K_sub(q, lane * 8, v);
            else if (type == 14) q6_K_sub(q, lane * 8, v);
            else if (type == 22) iq2_s_sub(q, lane * 8, v);
            else                 iq3_xxs_sub(q, lane * 8, v);
            for (uint t = 0; t < T; t++)
                for (uint j = 0; j < 8; j++) acc[t] += v[j] * x[t * n_in + b * QK_K + lane * 8 + j];
        }
    }

    for (uint t = 0; t < T; t++) {
        const float sum = simd_sum(acc[t]);
        if (lane == 0) y[t * n_out + row] = sum;
    }
}

// ---- M8 grouped MoE -------------------------------------------------------
// An expert sees only the tokens that routed to it. moe_gather copies those
// activation rows into contiguous order so matvec_multi can run the expert's
// projections with dequant shared across up to 8 tokens at a time; moe_accum
// adds the weighted expert output back into each token's residual accumulate.

kernel void moe_gather(device const float *x         [[buffer(0)]],
                       device const uint  *token_idx [[buffer(1)]],
                       device float       *dst       [[buffer(2)]],
                       constant uint      &n_in      [[buffer(3)]],
                       constant uint      &j0        [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    const uint t = i / n_in, c = i % n_in;
    dst[i] = x[(ulong)token_idx[j0 + t] * n_in + c];
}

// Adds one expert's weighted output into each routed token's moe row. Within
// one dispatch token_idx must be unique (true for a per-expert group: the
// router picks distinct experts, so a token appears at most once per group).
kernel void moe_accum(device float       *moe       [[buffer(0)]],
                      device const float *out       [[buffer(1)]],
                      device const uint  *token_idx [[buffer(2)]],
                      device const float *weights   [[buffer(3)]],
                      constant uint      &n         [[buffer(4)]],
                      constant uint      &j0        [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    const uint t = i / n, c = i % n;
    const uint j = j0 + t;
    moe[(ulong)token_idx[j] * n + c] += weights[j] * out[(ulong)j * n + c];
}

// y = a * x (the write form of axpy, so the first routed expert needs no
// zeroed accumulator and no host memset racing the previous command buffer).
kernel void axpy_set(device float       *y [[buffer(0)]],
                     device const float *x [[buffer(1)]],
                     constant float     &a [[buffer(2)]],
                     constant uint      &n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = a * x[i];
}

// Weighted sum of every routed expert's output in one dispatch: out is
// [ne][n], w holds the ne routing probabilities.
kernel void moe_accum8(device float       *moe [[buffer(0)]],
                       device const float *out [[buffer(1)]],
                       constant float     *w   [[buffer(2)]],
                       constant uint      &n   [[buffer(3)]],
                       constant uint      &ne  [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float acc = 0.0f;
    for (uint e = 0; e < ne; e++) acc += w[e] * out[e * n + i];
    moe[i] = acc;
}

// dot(a, b) with the sigmoid applied on the way out (shared-expert gate).
// Sum over a 256-thread group (8 simdgroups); every thread gets the total.
// One call per kernel: red is not re-armed with a second barrier.
static inline float tg_sum256(float v, threadgroup float *red, uint tid) {
    v = simd_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint g = 0; g < 8; g++) s += red[g];
    return s;
}

// grouped_rmsnorm_w with 256 threads and float4 per stream: the 32-thread
// version made each lane wait on 64 dependent loads per pass (~95 us a call).
// Needs n % 4 == 0 (host checks). In place (y == x) is safe: the second pass
// touches only the thread's own elements.
kernel void grouped_rmsnorm_tg(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                               device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                               constant float &eps [[buffer(4)]],
                               uint s [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    device const float4 *xs = (device const float4 *)(x + (ulong)s * n);
    device const float4 *ws = (device const float4 *)(w + (ulong)s * n);
    device float4 *ys = (device float4 *)(y + (ulong)s * n);
    const uint n4 = n / 4;
    float sum = 0.0f;
    for (uint i = tid; i < n4; i += 256) { const float4 v = xs[i]; sum += dot(v, v); }
    sum = tg_sum256(sum, red, tid);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = tid; i < n4; i += 256) ys[i] = xs[i] * scale * ws[i];
}

// dot_sigmoid with 256 threads and float4; n % 4 == 0.
kernel void dot_sigmoid_tg(device const float *a  [[buffer(0)]],
                           device const float *b  [[buffer(1)]],
                           device float       *out [[buffer(2)]],
                           constant uint      &n   [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    device const float4 *a4 = (device const float4 *)a;
    device const float4 *b4 = (device const float4 *)b;
    float s = 0.0f;
    for (uint i = tid; i < n / 4; i += 256) s += dot(a4[i], b4[i]);
    s = tg_sum256(s, red, tid);
    if (tid == 0) out[0] = 1.0f / (1.0f + exp(-s));
}

kernel void dot_sigmoid(device const float *a  [[buffer(0)]],
                        device const float *b  [[buffer(1)]],
                        device float       *out [[buffer(2)]],
                        constant uint      &n   [[buffer(3)]],
                        uint lane [[thread_position_in_threadgroup]]) {
    float s = 0.0f;
    for (uint i = lane; i < n; i += 32) s += a[i] * b[i];
    s = simd_sum(s);
    if (lane == 0) out[0] = 1.0f / (1.0f + exp(-s));
}

// Shared-expert tail in one dispatch: moe += sd * gate, then
// res[j + s*n] += moe[j] * 2*sigmoid(inject[s]/hc).
kernel void axpyg_hccomb(device float       *moe    [[buffer(0)]],
                        device const float *sd     [[buffer(1)]],
                        device const float *gate   [[buffer(2)]],
                        device float       *res    [[buffer(3)]],
                        device const float *inject [[buffer(4)]],
                        constant uint      &n      [[buffer(5)]],
                        constant uint      &hc     [[buffer(6)]],
                        uint j [[thread_position_in_grid]]) {
    if (j >= n) return;
    const float m = moe[j] + sd[j] * gate[0];
    for (uint s = 0; s < hc; s++) {
        res[j + s * n] += m * 2.0f / (1.0f + exp(-inject[s] / float(hc)));
    }
}

// Clock keep-alive: a long-running but tiny kernel (few threadgroups) so the
// GPU power manager sees sustained utilization and holds its boost clock.
// Without it the undisplayed dGPU sits at ~200 MHz between our short
// command buffers and every kernel runs ~5x slower.
kernel void keepalive(device float *sink [[buffer(0)]],
                      constant uint &iters [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
    float a = 1.0f + float(gid) * 1e-6f;
    for (uint i = 0; i < iters; i++) a = fma(a, 1.0000001f, 1e-7f);
    if (gid == 0xffffffffu) sink[0] = a;
}

// Copies n 32-bit words bit-exactly (floats or uint32 indices).
kernel void vcopy(device const uint *src [[buffer(0)]],
                  device uint       *dst [[buffer(1)]],
                  constant uint     &n   [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

// Vectorized 128-bit copy (n4 = n_words / 4; src/dst 16-byte aligned).
kernel void vcopy4(device const uint4 *src [[buffer(0)]],
                   device uint4       *dst [[buffer(1)]],
                   constant uint      &n4  [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}

// ---- GPU-resolved experts (SG_ONECB) ---------------------------------------
// The whole decode token runs as one command buffer: the router's top-k stays
// on the GPU and each expert's record address comes from xtab, a per-(layer,
// expert) table of GPU virtual addresses that the host keeps pointing at the
// record's current home - an arena slot in VRAM, or the wired host pool, which
// the kernel then reads straight across PCIe (measured 6.5-6.9 GB/s from a
// kernel, the same as a blit). No host round trip between router and experts.
typedef struct {
    uint  type, n_in, n_out, x_stride;
    ulong row_bytes, proj_off;
} mv_xargs;

kernel void matvec_group_x(device const ulong   *xtab [[buffer(0)]],   // this layer's 256 entries
                           device const float   *x    [[buffer(1)]],
                           device float         *y    [[buffer(2)]],
                           constant mv_xargs    &a    [[buffer(3)]],
                           device const uint    *topk [[buffer(4)]],
                           uint tg   [[threadgroup_position_in_grid]],
                           uint lane [[thread_position_in_threadgroup]]) {
    const uint g = tg / a.n_out, row = tg % a.n_out;
    const uint e = topk[g];
    if (e >= 256u) return;
    device const uchar *p = (device const uchar *)(xtab[e] + a.proj_off) + (ulong)row * a.row_bytes;
    device const float *xg = x + (ulong)g * a.x_stride;
    float acc = mv_acc(a.type, p, xg, a.n_in, lane, 0, 1);
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)g * a.n_out + row] = acc;
}

// Fused moe_accum8_x + axpyg_hccomb, float4 vectorized (n % 4 == 0).
// Fused moe_accum8_x + axpyg_hccomb. Bit-exact with that pair: plain mul-add
// accumulation (no fma) and a real divide by hc in the sigmoid. fma or a
// reciprocal multiply perturbs the router logits enough to flip discrete
// top-k expert picks and the decoded text diverges from the unfused path
// (measured: maxdiff 1.47 on Qwen4-35B logits vs 2.1e-6 with this body).
// float4-vectorized fused MoE expert accumulate + shared expert + HC residual combine (grid = ceil((n/4)/256)).
kernel void moe_accum8_hccomb(device const float4 *eout   [[buffer(0)]],
                              device const float  *w      [[buffer(1)]],
                              device const float4 *sd     [[buffer(2)]],
                              device const float  *gate   [[buffer(3)]],
                              device float4       *res    [[buffer(4)]],
                              device const float  *inject [[buffer(5)]],
                              constant uint       &n      [[buffer(6)]],
                              constant uint       &ne     [[buffer(7)]],
                              constant uint       &hc     [[buffer(8)]],
                              uint j4 [[thread_position_in_grid]]) {
    const uint n4 = n >> 2;
    if (j4 >= n4) return;
    float4 acc = 0.0f;
    for (uint e = 0; e < ne; e++) acc = fma(float4(w[e]), eout[(ulong)e * n4 + j4], acc);
    const float4 m = fma(sd[j4], float4(gate[0]), acc);
    const float inv_hc = 1.0f / float(hc);
    for (uint s = 0; s < hc; s++) {
        res[j4 + s * n4] += m * (2.0f / (1.0f + exp(-inject[s] * inv_hc)));
    }
}

// moe_accum8 with the routing weights read from the router's output buffer.
kernel void moe_accum8_x(device float       *moe [[buffer(0)]],
                         device const float *out [[buffer(1)]],
                         device const float *w   [[buffer(2)]],
                         constant uint      &n   [[buffer(3)]],
                         constant uint      &ne  [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float acc = 0.0f;
    for (uint e = 0; e < ne; e++) acc += w[e] * out[e * n + i];
    moe[i] = acc;
}

// Copies records between any two GPU addresses (arena slots, the VRAM promote
// temp, wired host records): entry e, block b of 64 KiB per threadgroup.
// Records are 4 KiB aligned and a multiple of 16 bytes.
typedef struct {
    ulong src, dst;
    uint  bytes, pad;
} copy_ent;

kernel void copy_list(device const copy_ent *ents [[buffer(0)]],
                      constant uint         &nblk [[buffer(1)]],   // 64 KiB blocks per entry
                      uint tg  [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const copy_ent c = ents[tg / nblk];
    const uint b0 = (tg % nblk) * 65536u;
    if (b0 >= c.bytes) return;
    const uint b1 = min(b0 + 65536u, c.bytes);
    device const uint4 *s = (device const uint4 *)c.src;
    device uint4 *d = (device uint4 *)c.dst;
    for (uint i = b0 / 16 + tid; i < b1 / 16; i += 256) d[i] = s[i];
}

// 8 consecutive IQ3_XXS values starting at i (i % 8 == 0), dotted with x0|x1.
static inline float iq3_xxs_dot8(device const uchar *p, uint i, float4 x0, float4 x1) {
    device const uchar *qs = p + 2;
    device const uchar *ss = qs + QK_K / 4;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const uint aux32 = u32_at(ss + 4 * ib32);   // only 2-byte aligned
    const float db = half_at(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint s7 = (aux32 >> (7 * l)) & 127u;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);   // ksigns_iq2xs[s7]
    const uint g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
    const uint g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
    return db * (dot(u8x4(g1) * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                 dot(u8x4(g2) * sgn4(s, uint4(16, 32, 64, 128)), x1));
}

// The IQ dot8 decoders reading the weights from threadgroup memory (cold
// experts staged there by matvec_group_xr in one burst).
static inline float iq2_xs_dot8_t(threadgroup const uchar *p, uint i, float4 x0, float4 x1) {
    threadgroup const ushort *qs = (threadgroup const ushort *)(p + 2);
    threadgroup const uchar *scales = p + 2 + QK_K / 8 * 2;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = float(*(threadgroup const half *)p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint q = qs[4 * ib32 + l];
    const ulong grid = iq2xs_grid[q & 511];
    const uint s7 = q >> 9;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    return db * (dot(u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                 dot(u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)), x1));
}
static inline float iq2_s_dot8_t(threadgroup const uchar *p, uint i, float4 x0, float4 x1) {
    threadgroup const uchar *qs = p + 2;
    threadgroup const uchar *qh = p + 2 + QK_K / 4;
    threadgroup const uchar *signs = qs + QK_K / 8;
    threadgroup const uchar *scales = p + 2 + QK_K / 4 + QK_K / 32;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = float(*(threadgroup const half *)p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint gi = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const ulong grid = iq2s_grid[gi];
    const uint s = signs[ib32 * 4 + l];
    return db * (dot(u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                 dot(u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)), x1));
}
static inline float iq3_xxs_dot8_t(threadgroup const uchar *p, uint i, float4 x0, float4 x1) {
    threadgroup const uchar *qs = p + 2;
    threadgroup const uchar *ss = qs + QK_K / 4;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    threadgroup const uchar *a4 = ss + 4 * ib32;
    const uint aux32 = uint(a4[0]) | (uint(a4[1]) << 8) | (uint(a4[2]) << 16) | (uint(a4[3]) << 24);
    const float db = float(*(threadgroup const half *)p) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint s7 = (aux32 >> (7 * l)) & 127u;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    const uint g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
    const uint g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
    return db * (dot(u8x4(g1) * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                 dot(u8x4(g2) * sgn4(s, uint4(16, 32, 64, 128)), x1));
}

// matvec_group_x with MVR rows per simdgroup: each lane loads its 8 x values
// of a block once and applies them to MVR rows, so x is read from cache once
// per MVR rows instead of once per row (a 2048-wide f32 x is 8 KiB against
// ~0.6 KiB of IQ2 weights per row), and the MVR grid lookups are independent.
#define MVR 4
#define MVR_LOOP(DOT, BB)                                                        \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(xg + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                     \
        for (uint r = 0; r < MVR; r++)                                           \
            acc[r] += DOT(base + (ulong)r * a.row_bytes + (ulong)b * BB, lane * 8, x0, x1); \
    }

// cap[g] != 0: expert g lives in host memory and is being captured - the
// threadgroup first copies its MVR rows to the same place in the VRAM capture
// record at cap[g], then computes from the source, so a later promotion only
// has to move the record VRAM to VRAM instead of reading it across PCIe again.
kernel void matvec_group_xr(device const ulong   *xtab [[buffer(0)]],
                            device const float   *x    [[buffer(1)]],
                            device float         *y    [[buffer(2)]],
                            constant mv_xargs    &a    [[buffer(3)]],
                            device const uint    *topk [[buffer(4)]],
                            device const ulong   *cap  [[buffer(5)]],
                            device uchar         *tmp  [[buffer(6)]],
                            uint tg   [[threadgroup_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]]) {
    const uint rows_g = a.n_out / MVR;
    const uint g = tg / rows_g, r0 = (tg % rows_g) * MVR;
    const uint e = topk[g];
    if (e >= 256u) return;
    const ulong off = a.proj_off + (ulong)r0 * a.row_bytes;
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    const ulong ca = cap[g];
    // SG_SKIP_COLD=1 (timing experiment only, wrong output): cold experts
    // (captured ones) are not computed at all
    if (ca == 1) return;   // computed on the CPU (SG_CPU_PAR)
    if (ca != 0 && skip_cold) return;
    device const float *xg = x + (ulong)g * a.x_stride;
    const uint nb = a.n_in / QK_K;
    // a cold expert's rows come across PCIe: the computing loop below would
    // make ~nb dependent round trips per simdgroup, and host reads are not
    // kept in L2. Fetch the MVR rows in one burst into threadgroup memory
    // (and the capture copy from the same registers), then compute from there.
    threadgroup uint4 wst[XR_STAGE / 16];
    const uint nbytes = MVR * (uint)a.row_bytes;
    const bool iqt = a.n_in % QK_K == 0 && (a.type == 17 || a.type == 22 || a.type == 18);
    if (ca != 0 && xr_stage && iqt && nbytes <= XR_STAGE && (nbytes & 15u) == 0 && (off & 15u) == 0) {
        device const uint4 *s4 = (device const uint4 *)base;
        const bool capt = ca > 1;
        device uint4 *d4 = (device uint4 *)(tmp + (capt ? ca - (ulong)tmp : 0) + off);
        for (uint i = lane; i < nbytes / 16; i += 32) {
            const uint4 v = s4[i];
            wst[i] = v;
            if (capt) d4[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const uchar *tb = (threadgroup const uchar *)wst;
        float acc[MVR];
        for (uint r = 0; r < MVR; r++) acc[r] = 0.0f;
#define MVR_LOOPT(DOT, BB)                                                       \
        for (uint b = 0; b < nb; b++) {                                          \
            device const float4 *x4 = (device const float4 *)(xg + b * QK_K + lane * 8); \
            const float4 x0 = x4[0], x1 = x4[1];                                 \
            for (uint r = 0; r < MVR; r++)                                       \
                acc[r] += DOT(tb + r * (uint)a.row_bytes + b * BB, lane * 8, x0, x1); \
        }
        if (a.type == 17)      { MVR_LOOPT(iq2_xs_dot8_t, 74) }
        else if (a.type == 22) { MVR_LOOPT(iq2_s_dot8_t, 82) }
        else                   { MVR_LOOPT(iq3_xxs_dot8_t, 98) }
#undef MVR_LOOPT
        for (uint r = 0; r < MVR; r++) {
            const float s = simd_sum(acc[r]);
            if (lane == 0) y[(ulong)g * a.n_out + r0 + r] = s;
        }
        return;
    }
    if (ca != 0) {
        // stores through a pointer made from a raw address were dropped on
        // this driver; go through the bound temp buffer instead
        device uchar *dst = tmp + (ca - (ulong)tmp) + off;
        if ((nbytes & 15u) == 0 && (off & 15u) == 0) {
            device const uint4 *s4 = (device const uint4 *)base;
            device uint4 *d4 = (device uint4 *)dst;
            for (uint i = lane; i < nbytes / 16; i += 32) d4[i] = s4[i];
        } else {
            for (uint i = lane; i < nbytes; i += 32) dst[i] = base[i];
        }
        // compute from the source, not the copy: reading back this
        // threadgroup's own stores gave stale data on RDNA1 (uniform loads go
        // through the scalar cache), and the rows just fetched sit in L2
    }
    float acc[MVR];
    for (uint r = 0; r < MVR; r++) acc[r] = 0.0f;
    if (a.n_in % QK_K == 0 && a.type == 17)      { MVR_LOOP(iq2_xs_dot8, 74) }
    else if (a.n_in % QK_K == 0 && a.type == 22) { MVR_LOOP(iq2_s_dot8, 82) }
    else if (a.n_in % QK_K == 0 && a.type == 18) { MVR_LOOP(iq3_xxs_dot8, 98) }
    else if (a.n_in % QK_K == 0 && a.type == 13) { MVR_LOOP(q5_K_dot8, 176) }
    else if (a.n_in % QK_K == 0 && a.type == 14) { MVR_LOOP(q6_K_dot8, 210) }
    else {
        for (uint r = 0; r < MVR; r++) acc[r] = mv_acc(a.type, base + (ulong)r * a.row_bytes, xg, a.n_in, lane, 0, 1);
    }
    for (uint r = 0; r < MVR; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) y[(ulong)g * a.n_out + r0 + r] = s;
    }
}

// matvec_group_xr in units of one simdgroup (MVR rows) with nsg simdgroups
// per threadgroup, and optionally gate and up in one dispatch (np = 2: units
// past the first projection's use proj_off2 and write y2). LUT: the IQ grid
// table is copied into threadgroup memory first.
template <bool LUT>
static inline float xr_dot(uint type, device const uchar *p, uint i, float4 x0, float4 x1,
                           threadgroup const ulong *g64) {
    if (type == 17) {
        device const ushort *qs = (device const ushort *)(p + 2);
        device const uchar *scales = p + 2 + QK_K / 8 * 2;
        const uint ib32 = i >> 5, l = (i & 31) >> 3;
        const float db = half_at(p) *
            (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
        const uint q = qs[4 * ib32 + l];
        const ulong grid = LUT ? g64[q & 511] : iq2xs_grid[q & 511];
        const uint s7 = q >> 9;
        const uint s = s7 | ((popcount(s7) & 1u) << 7);
        return db * (dot(u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                     dot(u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)), x1));
    } else if (type == 22) {
        device const uchar *qs = p + 2;
        device const uchar *qh = p + 2 + QK_K / 4;
        device const uchar *signs = qs + QK_K / 8;
        device const uchar *scales = p + 2 + QK_K / 4 + QK_K / 32;
        const uint ib32 = i >> 5, l = (i & 31) >> 3;
        const float db = half_at(p) *
            (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
        const uint gi = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
        const ulong grid = LUT ? g64[gi] : iq2s_grid[gi];
        const uint s = signs[ib32 * 4 + l];
        return db * (dot(u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                     dot(u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)), x1));
    } else {   // 18
        device const uchar *qs = p + 2;
        device const uchar *ss = qs + QK_K / 4;
        const uint ib32 = i >> 5, l = (i & 31) >> 3;
        const uint aux32 = u32_at(ss + 4 * ib32);
        const float db = half_at(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
        const uint s7 = (aux32 >> (7 * l)) & 127u;
        const uint s = s7 | ((popcount(s7) & 1u) << 7);
        threadgroup const uint *g32 = (threadgroup const uint *)g64;
        const uint g1 = LUT ? g32[qs[ib32 * 8 + 2 * l + 0]] : iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
        const uint g2 = LUT ? g32[qs[ib32 * 8 + 2 * l + 1]] : iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
        return db * (dot(u8x4(g1) * sgn4(s, uint4(1, 2, 4, 8)), x0) +
                     dot(u8x4(g2) * sgn4(s, uint4(16, 32, 64, 128)), x1));
    }
}

template <bool LUT>
kernel void matvec_group_xf(device const ulong   *xtab [[buffer(0)]],
                            device const float   *x    [[buffer(1)]],
                            device float         *y    [[buffer(2)]],
                            constant mv_xargs    &a    [[buffer(3)]],
                            device const uint    *topk [[buffer(4)]],
                            device const ulong   *cap  [[buffer(5)]],
                            device uchar         *tmp  [[buffer(6)]],
                            device float         *y2   [[buffer(7)]],
                            constant uint2       &fz   [[buffer(8)]],   // proj_off2, n units
                            uint tg   [[threadgroup_position_in_grid]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint nsg  [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint tid  [[thread_index_in_threadgroup]],
                            uint ntg  [[threads_per_threadgroup]]) {
    threadgroup ulong lut[LUT ? 1024 : 1];
    const bool iq = a.type == 17 || a.type == 22 || a.type == 18;
    if (LUT && iq) {
        if (a.type == 17)      for (uint i = tid; i < 512; i += ntg) lut[i] = iq2xs_grid[i];
        else if (a.type == 22) for (uint i = tid; i < 1024; i += ntg) lut[i] = iq2s_grid[i];
        else for (uint i = tid; i < 128; i += ntg)
            lut[i] = ulong(iq3xxs_grid[2 * i]) | (ulong(iq3xxs_grid[2 * i + 1]) << 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint unit = tg * nsg + sg;
    if (unit >= fz.y) return;
    const uint rows_g = a.n_out / MVR;
    // fz.y = units over all projections (k * rows_g each); two when fz.x != 0
    const uint np = fz.x != 0 ? 2u : 1u;
    const uint uproj = fz.y / np;
    const uint pj = unit / uproj;
    unit -= pj * uproj;
    device float *yo = pj ? y2 : y;
    const uint g = unit / rows_g, r0 = (unit % rows_g) * MVR;
    const uint e = topk[g];
    if (e >= 256u) return;
    const ulong off = (pj ? (ulong)fz.x : a.proj_off) + (ulong)r0 * a.row_bytes;
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    const ulong ca = cap[g];
    if (ca == 1) return;
    if (ca != 0 && skip_cold) return;
    if (ca != 0) {
        const uint nbytes = MVR * (uint)a.row_bytes;
        device uchar *dst = tmp + (ca - (ulong)tmp) + off;
        if ((nbytes & 15u) == 0 && (off & 15u) == 0) {
            device const uint4 *s4 = (device const uint4 *)base;
            device uint4 *d4 = (device uint4 *)dst;
            for (uint i = lane; i < nbytes / 16; i += 32) d4[i] = s4[i];
        } else {
            for (uint i = lane; i < nbytes; i += 32) dst[i] = base[i];
        }
    }
    device const float *xg = x + (ulong)g * a.x_stride;
    float acc[MVR];
    for (uint r = 0; r < MVR; r++) acc[r] = 0.0f;
    const uint nb = a.n_in / QK_K;
    const uint bb = a.type == 17 ? 74 : a.type == 22 ? 82 : 98;
    if (iq && a.n_in % QK_K == 0) {
        for (uint b = 0; b < nb; b++) {
            device const float4 *x4 = (device const float4 *)(xg + b * QK_K + lane * 8);
            const float4 x0 = x4[0], x1 = x4[1];
            for (uint r = 0; r < MVR; r++)
                acc[r] += xr_dot<LUT>(a.type, base + (ulong)r * a.row_bytes + (ulong)b * bb, lane * 8, x0, x1, lut);
        }
    } else {
        for (uint r = 0; r < MVR; r++) acc[r] = mv_acc(a.type, base + (ulong)r * a.row_bytes, xg, a.n_in, lane, 0, 1);
    }
    for (uint r = 0; r < MVR; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) yo[(ulong)g * a.n_out + r0 + r] = s;
    }
}
template [[host_name("matvec_group_xf")]] kernel void matvec_group_xf<false>(
    device const ulong *, device const float *, device float *, constant mv_xargs &, device const uint *,
    device const ulong *, device uchar *, device float *, constant uint2 &, uint, uint, uint, uint, uint, uint);
template [[host_name("matvec_group_xf_lut")]] kernel void matvec_group_xf<true>(
    device const ulong *, device const float *, device float *, constant mv_xargs &, device const uint *,
    device const ulong *, device uchar *, device float *, constant uint2 &, uint, uint, uint, uint, uint, uint);

// Decode-once forms of the IQ dot8 decoders: the 8 weights of lane chunk i,
// scaled, for kernels that apply them to more than one x.
static inline void iq2_xs_deq8(device const uchar *p, uint i, thread float4 &w0, thread float4 &w1) {
    device const ushort *qs = (device const ushort *)(p + 2);
    device const uchar *scales = p + 2 + QK_K / 8 * 2;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint q = qs[4 * ib32 + l];
    const ulong grid = iq2xs_grid[q & 511];
    const uint s7 = q >> 9;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    w0 = db * (u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)));
    w1 = db * (u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)));
}
static inline void iq2_s_deq8(device const uchar *p, uint i, thread float4 &w0, thread float4 &w1) {
    device const uchar *qs = p + 2;
    device const uchar *qh = p + 2 + QK_K / 4;
    device const uchar *signs = qs + QK_K / 8;
    device const uchar *scales = p + 2 + QK_K / 4 + QK_K / 32;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const float db = half_at(p) *
        (0.5f + float((l < 2) ? (scales[ib32] & 0xf) : (scales[ib32] >> 4))) * 0.25f;
    const uint gi = uint(qs[ib32 * 4 + l]) | ((uint(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const ulong grid = iq2s_grid[gi];
    const uint s = signs[ib32 * 4 + l];
    w0 = db * (u8x4(uint(grid))       * sgn4(s, uint4(1, 2, 4, 8)));
    w1 = db * (u8x4(uint(grid >> 32)) * sgn4(s, uint4(16, 32, 64, 128)));
}
static inline void iq3_xxs_deq8(device const uchar *p, uint i, thread float4 &w0, thread float4 &w1) {
    device const uchar *qs = p + 2;
    device const uchar *ss = qs + QK_K / 4;
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    const uint aux32 = u32_at(ss + 4 * ib32);
    const float db = half_at(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint s7 = (aux32 >> (7 * l)) & 127u;
    const uint s = s7 | ((popcount(s7) & 1u) << 7);
    const uint g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
    const uint g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
    w0 = db * (u8x4(g1) * sgn4(s, uint4(1, 2, 4, 8)));
    w1 = db * (u8x4(g2) * sgn4(s, uint4(16, 32, 64, 128)));
}
#define MVR_LOOP2D(DEQ, BB)                                                      \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(xg + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                     \
        float4 z0 = 0.0f, z1 = 0.0f;                                             \
        if (both) {                                                              \
            device const float4 *z4 = (device const float4 *)(xg2 + b * QK_K + lane * 8); \
            z0 = z4[0]; z1 = z4[1];                                              \
        }                                                                        \
        for (uint r = 0; r < MVR; r++) {                                         \
            float4 w0, w1;                                                       \
            DEQ(base + (ulong)r * a.row_bytes + (ulong)b * BB, lane * 8, w0, w1); \
            acc[r] += dot(w0, x0) + dot(w1, x1);                                 \
            acc2[r] += dot(w0, z0) + dot(w1, z1);                                \
        }                                                                        \
    }

// Two tokens' routed experts in one dispatch (speculative verify). Entries
// g < k are the first token's experts, k <= g < 2k the second's. An expert
// routed for both is read once: the first token's threadgroup also computes
// the second token's dot (the weights are in cache) and the second token's
// entry returns. Only the first token's cold experts are captured.
#define MVR_LOOP2(DOT, BB)                                                       \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(xg + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                     \
        for (uint r = 0; r < MVR; r++)                                           \
            acc[r] += DOT(base + (ulong)r * a.row_bytes + (ulong)b * BB, lane * 8, x0, x1); \
        if (both) {                                                              \
            device const float4 *z4 = (device const float4 *)(xg2 + b * QK_K + lane * 8); \
            const float4 z0 = z4[0], z1 = z4[1];                                 \
            for (uint r = 0; r < MVR; r++)                                       \
                acc2[r] += DOT(base + (ulong)r * a.row_bytes + (ulong)b * BB, lane * 8, z0, z1); \
        }                                                                        \
    }

kernel void matvec_group_xr2(device const ulong   *xtab  [[buffer(0)]],
                             device const float   *x     [[buffer(1)]],
                             device float         *y     [[buffer(2)]],
                             constant mv_xargs    &a     [[buffer(3)]],
                             device const uint    *topk  [[buffer(4)]],
                             device const ulong   *cap   [[buffer(5)]],
                             device uchar         *tmp   [[buffer(6)]],
                             device const float   *x2    [[buffer(7)]],
                             device float         *y2    [[buffer(8)]],
                             device const uint    *topk2 [[buffer(9)]],
                             constant uint        &k     [[buffer(10)]],
                             uint tg   [[threadgroup_position_in_grid]],
                             uint lane [[thread_position_in_threadgroup]]) {
    const uint rows_g = a.n_out / MVR;
    const uint gg = tg / rows_g, r0 = (tg % rows_g) * MVR;
    const bool second = gg >= k;
    const uint g = second ? gg - k : gg;
    const uint e = second ? topk2[g] : topk[g];
    if (e >= 256u) return;
    int j2 = -1;   // the second token's slot of this expert, if it has one
    for (uint j = 0; j < k; j++) {
        if (second) { if (topk[j] == e) return; }      // done by the first token's group
        else if (topk2[j] == e) j2 = (int)j;
    }
    const ulong off = a.proj_off + (ulong)r0 * a.row_bytes;
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    if (!second) {
        const ulong ca = cap[g];
        if (ca != 0) {
            const uint nbytes = MVR * (uint)a.row_bytes;
            device uchar *dst = tmp + (ca - (ulong)tmp) + off;
            if ((nbytes & 15u) == 0 && (off & 15u) == 0) {
                device const uint4 *s4 = (device const uint4 *)base;
                device uint4 *d4 = (device uint4 *)dst;
                for (uint i = lane; i < nbytes / 16; i += 32) d4[i] = s4[i];
            } else {
                for (uint i = lane; i < nbytes; i += 32) dst[i] = base[i];
            }
        }
    }
    // the token whose x feeds acc: the first, or the second for its own experts
    device const float *xg = second ? x2 + (ulong)g * a.x_stride : x + (ulong)g * a.x_stride;
    const bool both = j2 >= 0;
    device const float *xg2 = x2 + (ulong)(both ? j2 : 0) * a.x_stride;
    float acc[MVR], acc2[MVR];
    for (uint r = 0; r < MVR; r++) { acc[r] = 0.0f; acc2[r] = 0.0f; }
    const uint nb = a.n_in / QK_K;
    if (a.n_in % QK_K == 0 && a.type == 17)      { MVR_LOOP2D(iq2_xs_deq8, 74) }
    else if (a.n_in % QK_K == 0 && a.type == 22) { MVR_LOOP2D(iq2_s_deq8, 82) }
    else if (a.n_in % QK_K == 0 && a.type == 18) { MVR_LOOP2D(iq3_xxs_deq8, 98) }
    else if (a.n_in % QK_K == 0 && a.type == 13) { MVR_LOOP2(q5_K_dot8, 176) }
    else if (a.n_in % QK_K == 0 && a.type == 14) { MVR_LOOP2(q6_K_dot8, 210) }
    else {
        for (uint r = 0; r < MVR; r++) {
            acc[r] = mv_acc(a.type, base + (ulong)r * a.row_bytes, xg, a.n_in, lane, 0, 1);
            if (both) acc2[r] = mv_acc(a.type, base + (ulong)r * a.row_bytes, xg2, a.n_in, lane, 0, 1);
        }
    }
    device float *yo = second ? y2 : y;
    for (uint r = 0; r < MVR; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) yo[(ulong)g * a.n_out + r0 + r] = s;
        if (both) {
            const float s2 = simd_sum(acc2[r]);
            if (lane == 0) y2[(ulong)j2 * a.n_out + r0 + r] = s2;
        }
    }
}

// Dense matvec with MVR_N rows per simdgroup (function constant 1): x is read
// once per block per lane and applied to MVR_N rows. n_out % MVR_N == 0.
constant uint mvr_n [[function_constant(1)]];
#define MVRN_LOOP(DOT, BB)                                                       \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                     \
        for (uint r = 0; r < mvr_n; r++)                                         \
            acc[r] += DOT(p + (ulong)r * row_bytes + (ulong)b * BB, lane * 8, x0, x1); \
    }

// y = W x for repacked rows: RP_R rows per threadgroup, RP_G simdgroups that
// walk the 32-weight chunks between them, so x is read once per RP_R rows.
constant uint rp_t [[function_constant(20)]];
constant uint rp_r [[function_constant(21)]];
constant uint rp_g [[function_constant(22)]];
kernel void matvec_rp(device const uchar *w         [[buffer(0)]],
                      device const float4 *x        [[buffer(1)]],
                      device float       *y         [[buffer(2)]],
                      constant uint      &n_in      [[buffer(3)]],
                      constant ulong     &row_bytes [[buffer(4)]],
                      threadgroup float  *part      [[threadgroup(0)]],
                      uint tg   [[threadgroup_position_in_grid]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *p = w + (ulong)(tg * rp_r) * row_bytes;
    const uint nc = n_in / 32;
    float acc[8];
    for (uint r = 0; r < rp_r; r++) acc[r] = 0.0f;
    for (uint c = sg * 32 + lane; c < nc; c += 32 * rp_g) {
        float4 xv[8];
        for (uint i = 0; i < 8; i++) xv[i] = x[c * 8 + i];
        float2 sx = 0.0f;
        if (rp_t != 208 && !rp20(rp_t)) sx = float2(dot(xv[0] + xv[1] + xv[2] + xv[3], float4(1.0f)),
                                     dot(xv[4] + xv[5] + xv[6] + xv[7], float4(1.0f)));
        const float2 sx32 = 32.0f * sx;
        const float sxs = sx.x + sx.y;
        for (uint r = 0; r < rp_r; r++) {
            const rp_chunk k = rp_load(rp_t, p + (ulong)r * row_bytes, nc, c);
            float2 d;
            for (uint hf = 0; hf < 2; hf++) {
                float4 t = rp_q4(rp_t, k, hf, 0) * xv[4 * hf];
                for (uint i = 1; i < 4; i++) t = fma(rp_q4(rp_t, k, hf, i), xv[4 * hf + i], t);
                d[hf] = t.x + t.y + t.z + t.w;
            }
            if (rp6(rp_t)) acc[r] += dot(k.s, d - sx32);
            else {
                acc[r] += dot(k.s, d);
                if (rp4(rp_t) || rp5(rp_t)) acc[r] -= k.m.x * sxs;
            }
        }
    }
    if (rp_g == 1) {
        for (uint r = 0; r < rp_r; r++) {
            const float v = simd_sum(acc[r]);
            if (lane == 0) y[tg * rp_r + r] = v;
        }
        return;
    }
    for (uint r = 0; r < rp_r; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) part[sg * rp_r + r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < rp_r) {
        float v = 0.0f;
        for (uint g = 0; g < rp_g; g++) v += part[g * rp_r + lane];
        y[tg * rp_r + lane] = v;
    }
}

// The same for ggml's own Q5_K rows, whose 176-byte blocks are word aligned:
// a lane takes 64 weights (32 bytes of qs, both nibbles, and the block's 32
// bytes of high bits), RP_R rows per simdgroup.
kernel void matvec_q5(device const uchar *w         [[buffer(0)]],
                      device const float4 *x        [[buffer(1)]],
                      device float       *y         [[buffer(2)]],
                      constant uint      &n_in      [[buffer(3)]],
                      constant ulong     &row_bytes [[buffer(4)]],
                      uint tg   [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *p = w + (ulong)(tg * rp_r) * row_bytes;
    float acc[8];
    for (uint r = 0; r < rp_r; r++) acc[r] = 0.0f;
    for (uint c = lane; c < n_in / 64; c += 32) {
        const uint j = c & 3;
        float4 xv[16];
        for (uint i = 0; i < 16; i++) xv[i] = x[c * 16 + i];
        float2 sx = 0.0f;
        for (uint hf = 0; hf < 2; hf++) {
            float4 t = xv[8 * hf];
            for (uint i = 1; i < 8; i++) t += xv[8 * hf + i];
            sx[hf] = dot(t, float4(1.0f));
        }
        for (uint r = 0; r < rp_r; r++) {
            device const uint4 *b = (device const uint4 *)(p + (ulong)r * row_bytes + (c / 4) * 176);
            const uint4 h = b[0];   // d, dmin, 12 scale bytes
            const float2 dm = float2(as_type<half2>(h.x));
            const float2 s0 = scale_min_k4w(2 * j, h.y, h.z, h.w), s1 = scale_min_k4w(2 * j + 1, h.y, h.z, h.w);
            const uint4 ha = b[1], hb = b[2], qa = b[3 + 2 * j], qb = b[4 + 2 * j];
            float2 d;
            for (uint hf = 0; hf < 2; hf++) {
                const uint4 a = ((qa >> (4 * hf)) & 0x0F0F0F0Fu) | (((ha >> (2 * j + hf)) & 0x01010101u) << 4);
                const uint4 e = ((qb >> (4 * hf)) & 0x0F0F0F0Fu) | (((hb >> (2 * j + hf)) & 0x01010101u) << 4);
                float4 t = u8x4(a[0]) * xv[8 * hf];
                for (uint i = 1; i < 4; i++) t = fma(u8x4(a[i]), xv[8 * hf + i], t);
                for (uint i = 0; i < 4; i++) t = fma(u8x4(e[i]), xv[8 * hf + 4 + i], t);
                d[hf] = t.x + t.y + t.z + t.w;
            }
            acc[r] += dm.x * (s0.x * d.x + s1.x * d.y) - dm.y * (s0.y * sx.x + s1.y * sx.y);
        }
    }
    for (uint r = 0; r < rp_r; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) y[tg * rp_r + r] = v;
    }
}

kernel void matvec_r(device const uchar *w         [[buffer(0)]],
                     device const float *x         [[buffer(1)]],
                     device float       *y         [[buffer(2)]],
                     constant uint      &type      [[buffer(3)]],
                     constant uint      &n_in      [[buffer(4)]],
                     constant uint      &n_out     [[buffer(5)]],
                     constant ulong     &row_bytes [[buffer(6)]],
                     uint tg   [[threadgroup_position_in_grid]],
                     uint lane [[thread_position_in_threadgroup]]) {
    const uint r0 = tg * mvr_n;
    if (r0 >= n_out) return;
    device const uchar *p = w + (ulong)r0 * row_bytes;
    float acc[8];
    for (uint r = 0; r < 8; r++) acc[r] = 0.0f;
    const uint nb = n_in / QK_K;
    if (n_in % QK_K == 0 && type == 17)      { MVRN_LOOP(iq2_xs_dot8, 74) }
    else if (n_in % QK_K == 0 && type == 22) { MVRN_LOOP(iq2_s_dot8, 82) }
    else if (n_in % QK_K == 0 && type == 18) { MVRN_LOOP(iq3_xxs_dot8, 98) }
    else if (n_in % QK_K == 0 && type == 13) { MVRN_LOOP(q5_K_dot8, 176) }
    else if (n_in % QK_K == 0 && type == 14) { MVRN_LOOP(q6_K_dot8, 210) }
    else {
        for (uint r = 0; r < mvr_n; r++) acc[r] = mv_acc(type, p + (ulong)r * row_bytes, x, n_in, lane, 0, 1);
    }
    for (uint r = 0; r < mvr_n; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) y[r0 + r] = s;
    }
}

// Decode-once, two-x forms of the dense decoders for a speculative pair: the
// weights of a lane chunk are unpacked once and dotted with x and x2.
static inline void q6_K_dot8_2(device const uchar *p, uint i, float4 x0, float4 x1,
                               float4 z0, float4 z1, thread float &r1, thread float &r2) {
    const uint n128 = i >> 7, e = i & 127;
    const uint grp = e >> 5, l = e & 31;
    device const ushort *ql = (device const ushort *)(p + n128 * 64 + l + (grp & 1) * 32);
    device const ushort *qh = (device const ushort *)(p + 128 + n128 * 32 + l);
    const float scale = half_at(p + 208) *
                        float(((device const char *)(p + 192))[n128 * 8 + (l >> 4) + 2 * grp]);
    const uint nib = (grp >> 1) * 4, shift = 2 * grp;
    const uint qa = ((w32_at(ql)     >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh)     >> shift) & 0x03030303u) << 4);
    const uint qb = ((w32_at(ql + 2) >> nib) & 0x0F0F0F0Fu) | (((w32_at(qh + 2) >> shift) & 0x03030303u) << 4);
    const float4 wa = u8x4(qa) - 32.0f, wb = u8x4(qb) - 32.0f;
    r1 += scale * (dot(wa, x0) + dot(wb, x1));
    r2 += scale * (dot(wa, z0) + dot(wb, z1));
}
static inline void q5_K_dot8a_2(device const uchar *p, uint lane, device const float *xb,
                                device const float *zb, thread float &r1, thread float &r2) {
    const uint j = lane >> 3, t = lane & 7;
    device const uint *sw = (device const uint *)(p + 4);
    const uint s0 = sw[0], s1 = sw[1], s2 = sw[2];
    const float2 a0 = scale_min_k4w(2 * j, s0, s1, s2), a1 = scale_min_k4w(2 * j + 1, s0, s1, s2);
    const float d = half_at(p), dmin = half_at(p + 2);
    const uint qs = *(device const uint *)(p + 48 + j * 32 + 4 * t);
    const uint qh = *(device const uint *)(p + 16 + 4 * t);
    const uint va = (qs & 0x0F0F0F0Fu)        | (((qh >> (2 * j))     & 0x01010101u) << 4);
    const uint vb = ((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * j + 1)) & 0x01010101u) << 4);
    // weights w = d*sc*q - dmin*m, as two float4 of 4 weights each
    const float4 wa = d * a0.x * u8x4(va) - dmin * a0.y;
    const float4 wb = d * a1.x * u8x4(vb) - dmin * a1.y;
    const uint o = 64 * j + 4 * t;
    r1 += dot(wa, *(device const float4 *)(xb + o)) + dot(wb, *(device const float4 *)(xb + o + 32));
    r2 += dot(wa, *(device const float4 *)(zb + o)) + dot(wb, *(device const float4 *)(zb + o + 32));
}
static inline void mv_acc2(uint type, device const uchar *p, device const float *x,
                           device const float *x2, uint n_in, uint lane, uint b0, uint bstep,
                           thread float &a1, thread float &a2) {
    a1 = 0.0f;
    a2 = 0.0f;
    if (type == 8 && n_in % 256 == 0 && !mv_scalar) {
        const uint n8 = n_in / 256, sub = lane & 3;
        for (uint b = b0; b < n8; b += bstep) {
            const uint bi = b * 8 + (lane >> 2);
            device const uchar *q = p + (ulong)bi * 34;
            device const ushort *qs = (device const ushort *)(q + 2 + sub * 8);
            const float d = half_at(q);
            const float4 w0 = d * float4(as_type<char4>(w32_at(qs)));
            const float4 w1 = d * float4(as_type<char4>(w32_at(qs + 2)));
            device const float4 *x4 = (device const float4 *)(x + bi * 32 + sub * 8);
            device const float4 *z4 = (device const float4 *)(x2 + bi * 32 + sub * 8);
            a1 += dot(w0, x4[0]) + dot(w1, x4[1]);
            a2 += dot(w0, z4[0]) + dot(w1, z4[1]);
        }
    } else if (type == 0 && n_in % 128 == 0 && !mv_scalar) {
        device const packed_float4 *w4 = (device const packed_float4 *)p;
        device const float4 *x4 = (device const float4 *)x;
        device const float4 *z4 = (device const float4 *)x2;
        for (uint b = b0 * 32 + lane; b < n_in / 4; b += 32 * bstep) {
            const float4 w = float4(w4[b]);
            a1 += dot(w, x4[b]);
            a2 += dot(w, z4[b]);
        }
    } else if (type == 13 && n_in % 256 == 0 && !mv_scalar && q5a_on) {
        const uint nb = n_in / QK_K;
        for (uint b = b0; b < nb; b += bstep)
            q5_K_dot8a_2(p + (ulong)b * 176, lane, x + b * QK_K, x2 + b * QK_K, a1, a2);
    } else if ((type == 17 || type == 22 || type == 14) && n_in % 256 == 0 && !mv_scalar) {
        const uint nb = n_in / QK_K;
        const uint bb = type == 17 ? 74 : type == 22 ? 82 : 210;
        for (uint b = b0; b < nb; b += bstep) {
            device const uchar *q = p + (ulong)b * bb;
            device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8);
            device const float4 *z4 = (device const float4 *)(x2 + b * QK_K + lane * 8);
            const float4 x0 = x4[0], x1 = x4[1], z0 = z4[0], z1 = z4[1];
            if (type == 14) { q6_K_dot8_2(q, lane * 8, x0, x1, z0, z1, a1, a2); continue; }
            float4 w0, w1;
            if (type == 17) iq2_xs_deq8(q, lane * 8, w0, w1);
            else            iq2_s_deq8(q, lane * 8, w0, w1);
            a1 += dot(w0, x0) + dot(w1, x1);
            a2 += dot(w0, z0) + dot(w1, z1);
        }
    } else {
        a1 = mv_acc(type, p, x, n_in, lane, b0, bstep);
        a2 = mv_acc(type, p, x2, n_in, lane, b0, bstep);
    }
}

// Two-column forms of matvec, matvec_sw and matvec_r for a speculative pair:
// y = W x and y2 = W x2 with each row's weights read from memory once (the
// second pass over a row finds it in cache).
kernel void matvec2(device const uchar *w         [[buffer(0)]],
                    device const float *x         [[buffer(1)]],
                    device float       *y         [[buffer(2)]],
                    constant uint      &type      [[buffer(3)]],
                    constant uint      &n_in      [[buffer(4)]],
                    constant uint      &n_out     [[buffer(5)]],
                    constant ulong     &row_bytes [[buffer(6)]],
                    device const float *x2        [[buffer(7)]],
                    device float       *y2        [[buffer(8)]],
                    uint row  [[threadgroup_position_in_grid]],
                    uint lane [[thread_position_in_threadgroup]]) {
    if (row >= n_out) return;
    device const uchar *p = w + (ulong)row * row_bytes;
    float a1, a2;
    mv_acc2(type, p, x, x2, n_in, lane, 0, 1, a1, a2);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    if (lane == 0) { y[row] = a1; y2[row] = a2; }
}
kernel void matvec_sw2(device const uchar *w         [[buffer(0)]],
                       device const float *x         [[buffer(1)]],
                       device float       *y         [[buffer(2)]],
                       constant uint      &type      [[buffer(3)]],
                       constant uint      &n_in      [[buffer(4)]],
                       constant uint      &n_out     [[buffer(5)]],
                       constant ulong     &row_bytes [[buffer(6)]],
                       constant uint      &G         [[buffer(7)]],
                       device const float *x2        [[buffer(8)]],
                       device float       *y2        [[buffer(9)]],
                       uint row  [[threadgroup_position_in_grid]],
                       uint tid  [[thread_index_in_threadgroup]]) {
    if (row >= n_out) return;
    threadgroup float red[32];
    const uint lane = tid % 32, warp = tid / 32;
    device const uchar *p = w + (ulong)row * row_bytes;
    float a1, a2;
    mv_acc2(type, p, x, x2, n_in, lane, warp, G, a1, a2);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    if (lane == 0) { red[warp] = a1; red[16 + warp] = a2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0 && lane == 0) {
        float s1 = 0.0f, s2 = 0.0f;
        for (uint g = 0; g < G; g++) { s1 += red[g]; s2 += red[16 + g]; }
        y[row] = s1;
        y2[row] = s2;
    }
}
#define MVRN_LOOPX(DOT, BB, XX, ACC)                                             \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(XX + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1];                                     \
        for (uint r = 0; r < mvr_n; r++)                                         \
            ACC[r] += DOT(p + (ulong)r * row_bytes + (ulong)b * BB, lane * 8, x0, x1); \
    }
#define MVRN_BOTH(DOT, BB) { MVRN_LOOPX(DOT, BB, x, acc) MVRN_LOOPX(DOT, BB, x2, acc2) }
#define MVRN_DEQ2(DEQ, BB)                                                       \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8);  \
        device const float4 *z4 = (device const float4 *)(x2 + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1], z0 = z4[0], z1 = z4[1];             \
        for (uint r = 0; r < mvr_n; r++) {                                       \
            float4 w0, w1;                                                       \
            DEQ(p + (ulong)r * row_bytes + (ulong)b * BB, lane * 8, w0, w1);     \
            acc[r] += dot(w0, x0) + dot(w1, x1);                                 \
            acc2[r] += dot(w0, z0) + dot(w1, z1);                                \
        }                                                                        \
    }
#define MVRN_Q6_2                                                                \
    for (uint b = 0; b < nb; b++) {                                              \
        device const float4 *x4 = (device const float4 *)(x + b * QK_K + lane * 8);  \
        device const float4 *z4 = (device const float4 *)(x2 + b * QK_K + lane * 8); \
        const float4 x0 = x4[0], x1 = x4[1], z0 = z4[0], z1 = z4[1];             \
        for (uint r = 0; r < mvr_n; r++)                                         \
            q6_K_dot8_2(p + (ulong)r * row_bytes + (ulong)b * 210, lane * 8, x0, x1, z0, z1, acc[r], acc2[r]); \
    }
kernel void matvec_r2(device const uchar *w         [[buffer(0)]],
                      device const float *x         [[buffer(1)]],
                      device float       *y         [[buffer(2)]],
                      constant uint      &type      [[buffer(3)]],
                      constant uint      &n_in      [[buffer(4)]],
                      constant uint      &n_out     [[buffer(5)]],
                      constant ulong     &row_bytes [[buffer(6)]],
                      device const float *x2        [[buffer(7)]],
                      device float       *y2        [[buffer(8)]],
                      uint tg   [[threadgroup_position_in_grid]],
                      uint lane [[thread_position_in_threadgroup]]) {
    const uint r0 = tg * mvr_n;
    if (r0 >= n_out) return;
    device const uchar *p = w + (ulong)r0 * row_bytes;
    float acc[8], acc2[8];
    for (uint r = 0; r < 8; r++) { acc[r] = 0.0f; acc2[r] = 0.0f; }
    const uint nb = n_in / QK_K;
    if (n_in % QK_K == 0 && type == 17)      MVRN_DEQ2(iq2_xs_deq8, 74)
    else if (n_in % QK_K == 0 && type == 22) MVRN_DEQ2(iq2_s_deq8, 82)
    else if (n_in % QK_K == 0 && type == 18) MVRN_DEQ2(iq3_xxs_deq8, 98)
    else if (n_in % QK_K == 0 && type == 13) MVRN_BOTH(q5_K_dot8, 176)
    else if (n_in % QK_K == 0 && type == 14) MVRN_Q6_2
    else {
        for (uint r = 0; r < mvr_n; r++) {
            acc[r] = mv_acc(type, p + (ulong)r * row_bytes, x, n_in, lane, 0, 1);
            acc2[r] = mv_acc(type, p + (ulong)r * row_bytes, x2, n_in, lane, 0, 1);
        }
    }
    for (uint r = 0; r < mvr_n; r++) {
        const float s1 = simd_sum(acc[r]), s2 = simd_sum(acc2[r]);
        if (lane == 0) { y[r0 + r] = s1; y2[r0 + r] = s2; }
    }
}

// Per layer: every routed expert whose record is in host memory (its xtab
// address is outside the arena) gets a capture record in the VRAM temp; 0 when
// it is VRAM-resident or the temp is full. One simdgroup, offsets by prefix
// sum, the running byte count in a VRAM word (reset at the token's first
// layer): no atomics, since RMW atomics on host memory are not reliable here.
// With cpu_max > 0 the first cpu_max cold experts (in top-k order) are left
// to the CPU: cap = 1, no capture; the rest are captured as before.
// [tlo, thi): the whole temp buffer. An expert whose address points there
// (an async promotion in flight) is already in VRAM: not cold.
typedef struct {
    ulong arena_lo, arena_hi, temp, tlo, thi;
    uint  rec, temp_bytes, k, reset, cpu_max, pad;
} cap_args;

// pref[e] != 0 (this layer's row of a host-built table): the CPU may take
// cold expert e; the first cpu_max such experts in top-k order go to it.
kernel void cap_alloc(device const ulong *xtab [[buffer(0)]],
                      device const uint  *topk [[buffer(1)]],
                      device ulong       *cap  [[buffer(2)]],
                      device uint        *ctr  [[buffer(3)]],
                      constant cap_args  &c    [[buffer(4)]],
                      device const uchar *pref [[buffer(5)]],
                      uint g [[thread_position_in_grid]]) {
    const uint base = c.reset ? 0u : ctr[0];
    bool cold = false, cand = false;
    if (g < c.k) {
        const uint e = topk[g];
        if (e < 256u) {
            const ulong a = xtab[e];
            cold = (a < c.arena_lo || a >= c.arena_hi) && (a < c.tlo || a >= c.thi);
            cand = cold && c.cpu_max > 0 && pref[e] != 0;
        }
    }
    const bool cpu = cand && simd_prefix_exclusive_sum(cand ? 1u : 0u) < c.cpu_max;
    const bool gpu = cold && !cpu;
    const uint idx = simd_prefix_exclusive_sum(gpu ? 1u : 0u);
    const uint tot = simd_sum(gpu ? 1u : 0u);
    if (g < c.k) {
        const uint o = base + idx * c.rec;
        cap[g] = cpu ? 1 : (gpu && o + c.rec <= c.temp_bytes) ? c.temp + o : 0;
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (g == 0) ctr[0] = base + tot * c.rec;
}

// After the CPU's experts land in cpu_out (Shared): copy their rows into eout
// for the routing combine. Grid (n/256, k).
kernel void cap_merge(device float       *eout [[buffer(0)]],
                      device const float *cpu  [[buffer(1)]],
                      device const ulong *cap  [[buffer(2)]],
                      constant uint      &n    [[buffer(3)]],
                      uint2 tg  [[threadgroup_position_in_grid]],
                      uint2 tid [[thread_position_in_threadgroup]]) {
    const uint g = tg.y, i = tg.x * 256 + tid.x;
    if (cap[g] != 1 || i >= n) return;
    eout[g * n + i] = cpu[g * n + i];
}

// ---- tiled matrix-matrix product for prefill tiles --------------------------
// y[t][r] = sum_k W[r][k] * x[t][k] for T tokens. One threadgroup (256 threads,
// a 16 x 16 grid) owns a 64-row x 64-token output tile and walks k in steps of
// 32: each step dequantizes the 64 x 32 weight slice and loads the 64 x 32 x
// slice into threadgroup memory (k-major, so a thread reads its 4 rows and 4
// tokens as two float4), then every thread accumulates a 4 x 4 block. The
// weights are read once per 64 tokens instead of once per token.
typedef struct {
    uint  type, n_in, n_out, T;
    uint  x_stride, y_stride, gather, pad;
    ulong row_bytes;
} mm_args;

// function constant 5 (timing experiments only, wrong output): 1 = skip the
// weight dequant in mm tiles, 2 = skip the FMA loop
constant uint mm_exp_c [[function_constant(5)]];
constant uint mm_exp = is_function_constant_defined(mm_exp_c) ? mm_exp_c : 0;

#define MM_TR 64
#define MM_TT 64
#define MM_TK 32

// 8 consecutive weights of one row starting at column k0 (k0 % 8 == 0)
static inline void deq8(uint type, device const uchar *row, uint k0, thread float *v) {
    if (iqn_is(type)) {
        float4 w0, w1;
        iqn_w8(type, row + (ulong)(k0 / QK_K) * iq_bb(type), (k0 % QK_K) / 8, w0, w1);
        for (uint j = 0; j < 4; j++) { v[j] = w0[j]; v[4 + j] = w1[j]; }
        return;
    }
    if (rp_is(type)) {
        const uint t = type & 0xffu;
        const rp_chunk c = rp_load(t, row, (type >> 8) * 8, k0 / 32);
        const uint hf = (k0 >> 4) & 1, i = (k0 >> 2) & 3;
        const float4 a = rp_w4(t, c, hf, i), b = rp_w4(t, c, hf, i + 1);
        for (uint j = 0; j < 4; j++) { v[j] = a[j]; v[4 + j] = b[j]; }
        return;
    }
    if (type == 17 || type == 22 || type == 18 || type == 12 || type == 13 || type == 14) {
        const uint bb = type == 17 ? 74 : type == 22 ? 82 : type == 18 ? 98 : type == 12 ? 144 : type == 13 ? 176 : 210;
        device const uchar *p = row + (ulong)(k0 / QK_K) * bb;
        const uint i = k0 % QK_K;
        if (type == 17)      iq2_xs_sub(p, i, v);
        else if (type == 22) iq2_s_sub(p, i, v);
        else if (type == 18) iq3_xxs_sub(p, i, v);
        else if (type == 12) q4_K_sub(p, i, v);
        else if (type == 13) q5_K_sub(p, i, v);
        else                 q6_K_sub(p, i, v);
    } else if (type == 8) {
        device const uchar *p = row + (ulong)(k0 / QK8_0) * 34;
        const uint i = k0 % QK8_0;
        for (uint j = 0; j < 8; j++) v[j] = q8_0_val(p, i + j);
    } else if (type == 20) {
        device const uchar *p = row + (ulong)(k0 / QK4_NL) * 18;
        const uint i = k0 % QK4_NL;
        for (uint j = 0; j < 8; j++) v[j] = iq4_nl_val(p, i + j);
    } else {
        for (uint j = 0; j < 8; j++) v[j] = elem_val(type, row, k0 + j);
    }
}

// One TR x TT output tile, 256 threads as (TR/RB) x (TT/TB), each owning an
// RB x TB register block. Loader: TR*4 weight chunks and TT*4 x chunks of 8
// values per k step, spread over the 256 threads.
template <uint TR, uint TT, uint RB, uint TB, uint NT = 256>
static inline void mm_tile_t(device const uchar *w, device const float *x, device float *y,
                             constant mm_args &a, device const uint *tok_idx,
                             uint r_base, uint t_base, uint t_end, uint tid,
                             threadgroup float (*ws)[TR], threadgroup float (*xs)[TT],
                             uint k_lo = 0, uint k_hi = 0xffffffffu, uint y_st = 0) {
    const uint ys_ = y_st ? y_st : a.y_stride;
    constexpr uint NRG = TR / RB;
    const uint tr = (tid % NRG) * RB, tt = (tid / NRG) * TB;
    float acc[RB][TB];
    for (uint i = 0; i < RB; i++) for (uint j = 0; j < TB; j++) acc[i][j] = 0.0f;
    const uint k_end = min(a.n_in, k_hi);
    // Each thread loads the same x rows at every k step: resolve the gather
    // once (tok_idx can be in host memory, one PCIe read per lookup).
    constexpr uint NXC = (TT * 4 + NT - 1) / NT;
    device const float *xrow[NXC];
    for (uint q = 0; q < NXC; q++) {
        const uint c = tid + q * NT, t = t_base + c / 4;
        xrow[q] = (c < TT * 4 && t < t_end)
            ? x + (ulong)(a.gather ? tok_idx[t] : t) * a.x_stride + (c % 4) * 8 : (device const float *)0;
    }
    for (uint k0 = k_lo; k0 < k_end; k0 += MM_TK) {
        for (uint c = tid; c < TR * 4; c += NT) {
            const uint ll = c / 4, part = c % 4, r = r_base + ll;
            float v[8];
            if (mm_exp == 1) for (uint j = 0; j < 8; j++) v[j] = float(r + j) * 1e-3f;
            else if (r < a.n_out) deq8(mm_ty(a.type), w + (ulong)r * a.row_bytes, k0 + part * 8, v);
            else for (uint j = 0; j < 8; j++) v[j] = 0.0f;
            for (uint j = 0; j < 8; j++) ws[part * 8 + j][ll] = v[j];
        }
        for (uint q = 0; q < NXC; q++) {
            const uint c = tid + q * NT;
            if (c >= TT * 4) break;
            const uint ll = c / 4, part = c % 4;
            float4 x0 = 0.0f, x1 = 0.0f;
            if (xrow[q] != (device const float *)0) {
                device const float4 *x4 = (device const float4 *)(xrow[q] + k0);
                x0 = x4[0]; x1 = x4[1];
            }
            for (uint j = 0; j < 4; j++) { xs[part * 8 + j][ll] = x0[j]; xs[part * 8 + 4 + j][ll] = x1[j]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < (mm_exp == 2 ? 1u : MM_TK); kk++) {
            float wv[RB], xv[TB];
            if (RB % 4 == 0) {
                for (uint i = 0; i < RB; i += 4) {
                    const float4 q = *(threadgroup const float4 *)&ws[kk][tr + i];
                    wv[i] = q.x; wv[i + 1] = q.y; wv[i + 2] = q.z; wv[i + 3] = q.w;
                }
            } else {
                for (uint i = 0; i < RB; i++) wv[i] = ws[kk][tr + i];
            }
            if (TB % 4 == 0) {
                for (uint j = 0; j < TB; j += 4) {
                    const float4 q = *(threadgroup const float4 *)&xs[kk][tt + j];
                    xv[j] = q.x; xv[j + 1] = q.y; xv[j + 2] = q.z; xv[j + 3] = q.w;
                }
            } else {
                for (uint j = 0; j < TB; j++) xv[j] = xs[kk][tt + j];
            }
            for (uint i = 0; i < RB; i++)
                for (uint j = 0; j < TB; j++) acc[i][j] += wv[i] * xv[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < TB; j++) {
        const uint to = t_base + tt + j;
        if (to >= t_end) break;
        for (uint i = 0; i < RB; i++) {
            const uint ro = r_base + tr + i;
            if (ro < a.n_out) y[(ulong)to * ys_ + ro] = acc[i][j];
        }
    }
}

kernel void mm_q(device const uchar *w       [[buffer(0)]],
                 device const float *x       [[buffer(1)]],
                 device float       *y       [[buffer(2)]],
                 constant mm_args   &a       [[buffer(3)]],
                 device const uint  *tok_idx [[buffer(4)]],
                 uint2 tg  [[threadgroup_position_in_grid]],
                 uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MM_TK][MM_TR];
    threadgroup float xs[MM_TK][MM_TT];
    mm_tile_t<MM_TR, MM_TT, 4, 4>(w, x, y, a, tok_idx, tg.x * MM_TR, tg.y * MM_TT, a.T, tid, ws, xs);
}

// A few tokens (up to 4 a group) against 4 rows: the 64-token tiles above do
// the same work for 1 token as for 64. A lane decodes 8 weights of each row
// once and applies them to every token. Several simdgroups share the columns
// of matrices with few rows. n_in is a multiple of 256.
kernel void mm_few(device const uchar *w       [[buffer(0)]],
                   device const float *x       [[buffer(1)]],
                   device float       *y       [[buffer(2)]],
                   constant mm_args   &a       [[buffer(3)]],
                   threadgroup float4 *red     [[threadgroup(0)]],
                   uint2 tg   [[threadgroup_position_in_grid]],
                   uint  lane [[thread_index_in_simdgroup]],
                   uint  sg   [[simdgroup_index_in_threadgroup]],
                   uint  nsg  [[simdgroups_per_threadgroup]]) {
    constexpr uint R = 4, C = 4;
    const uint r0 = tg.x * R, t0 = tg.y * C;
    device const float4 *xp[C];
#pragma clang loop unroll(full)
    for (uint c = 0; c < C; c++) xp[c] = (device const float4 *)(x + (ulong)min(t0 + c, a.T - 1) * a.x_stride);
    float4 acc[R];   // [row], a lane of the vector per token
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    for (uint b = sg; b < a.n_in / 256; b += nsg) {
        const uint k0 = b * 256 + lane * 8;
        float4 x0[C], x1[C];
#pragma clang loop unroll(full)
        for (uint c = 0; c < C; c++) { x0[c] = xp[c][k0 / 4]; x1[c] = xp[c][k0 / 4 + 1]; }
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) {
            float v[8];
            deq8(mm_ty(a.type), w + (ulong)min(r0 + r, a.n_out - 1) * a.row_bytes, k0, v);
            const float4 v0 = float4(v[0], v[1], v[2], v[3]), v1 = float4(v[4], v[5], v[6], v[7]);
            acc[r] += float4(dot(v0, x0[0]) + dot(v1, x1[0]), dot(v0, x0[1]) + dot(v1, x1[1]),
                             dot(v0, x0[2]) + dot(v1, x1[2]), dot(v0, x0[3]) + dot(v1, x1[3]));
        }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) {
        const float4 q = simd_sum(acc[r]);
        if (lane == 0) red[sg * R + r] = q;
    }
    if (nsg > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nsg == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= R || r0 + lane >= a.n_out) return;
    float4 q = 0.0f;
    for (uint g = 0; g < nsg; g++) q += red[g * R + lane];
#pragma clang loop unroll(full)
    for (uint c = 0; c < C; c++) if (t0 + c < a.T) y[(ulong)(t0 + c) * a.y_stride + r0 + lane] = q[c];
}

// 16 weights of a chunk as 2 of its 4 words, both nibbles: threads that take half a chunk each load no byte twice
struct rpw_c { uint2 a, b; uint2 h; float2 s, m; };
static inline rpw_c rpw_load(uint t, device const uchar *row, uint nc, uint u) {
    rpw_c r; const uint c = u / 2; r.b = 0; r.h = 0; r.m = 0.0f;
    if (t == 208) {
        const uint4 v = ((device const uint4 *)row)[u];
        r.a = v.xy; r.b = v.zw; r.s = float2(float(((device const half *)(row + nc * 32))[c]));
        return r;
    }
    const rp_at p = rp_where(t, row, nc, c);
    r.a = p.a[u & 1];
    if (rp20(t)) {
        r.s = float2(float(*(device const half *)p.d));
    } else if (rp4(t) || rp5(t)) {
        if (rp5(t)) r.h.x = *(device const uint *)p.b >> (2 * (u & 1));
        const float2 sm = float2(*(device const uchar2 *)p.s) * float2(*(device const half2 *)p.d);
        r.s = sm.xx; r.m = sm.yy;
    } else {
        r.h = *(device const uint2 *)p.b >> (4 * (u & 1));
        r.s = float2(*(device const char2 *)p.s) * float(*(device const half *)p.d);
    }
    return r;
}
static inline float4 rpw_q(uint t, thread const rpw_c &r, uint hf, uint i) {   // weights 16 hf + 8 (u&1) + 4 i ..
    if (t == 208) return float4(as_type<char4>(hf ? r.b[i] : r.a[i]));
    const uint n = (r.a[i] >> (4 * hf)) & 0x0F0F0F0Fu;
    if (rp20(t)) {
        const uchar4 q = as_type<uchar4>(n);
        return float4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y], kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]);
    }
    if (rp4(t)) return float4(as_type<uchar4>(n));
    if (rp5(t)) return float4(as_type<uchar4>(n | (((r.h.x >> (4 * hf + i)) & 0x01010101u) << 4)));
    return float4(as_type<uchar4>(n | (((r.h[hf] >> (2 * i)) & 0x03030303u) << 4)));
}
// mm_few for repacked rows: R rows and 4 tokens a simdgroup, 16 weights of every
// row a lane. The integer weights are summed first and scaled once per 16 (R = 8:
// 12 rows of whole float4 decodes ran out of registers, 178 against 124 us for
// 2048 -> 12288). SPLIT: n_in 256 has work for 16 lanes, the others take the next R rows.
template <uint R, bool SPLIT>
static inline void mm_few_rows(device const uchar *w, device const float *x, device float *y, constant mm_args &a, threadgroup float4 *red, uint2 tg, uint lane, uint sg, uint nsg) {
    constexpr uint C = 4;
    const uint r0 = SPLIT ? (tg.x * 2 + (lane >> 4)) * R : tg.x * R, t0 = tg.y * C, nc = a.n_in / 32, ty = mm_ty(a.type & 0xffu);
    device const float4 *xp[C];
#pragma clang loop unroll(full)
    for (uint c = 0; c < C; c++) xp[c] = (device const float4 *)(x + (ulong)min(t0 + c, a.T - 1) * a.x_stride);
    float4 acc[R];
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    for (uint u = SPLIT ? (lane & 15) : sg * 32 + lane; u < nc * 2; u += SPLIT ? 16 : nsg * 32) {
        rpw_c ch[R];
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) ch[r] = rpw_load(ty, w + (ulong)min(r0 + r, a.n_out - 1) * a.row_bytes, nc, u);
        float4 s[R], sx = 0.0f;
#pragma clang loop unroll(full)
        for (uint hf = 0; hf < 2; hf++) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 2; i++) {
                // Q8_0 chunks are in weight order: 16 weights from 16 u
                const uint at = ty == 208 ? u * 4 + hf * 2 + i : (u / 2) * 8 + hf * 4 + (u & 1) * 2 + i;
                const float4 x0 = xp[0][at], x1 = xp[1][at], x2 = xp[2][at], x3 = xp[3][at];
                if (ty != 208 && !rp20(ty)) sx += float4(x0.x + x0.y + x0.z + x0.w, x1.x + x1.y + x1.z + x1.w, x2.x + x2.y + x2.z + x2.w, x3.x + x3.y + x3.z + x3.w);
#pragma clang loop unroll(full)
                for (uint r = 0; r < R; r++) {
                    const float4 q = rpw_q(ty, ch[r], hf, i);
                    const bool first = i == 0 && (hf == 0 || rp6(ty));
                    float4 z = first ? q.x * float4(x0.x, x1.x, x2.x, x3.x) : fma(float4(q.x), float4(x0.x, x1.x, x2.x, x3.x), s[r]);
                    z = fma(float4(q.y), float4(x0.y, x1.y, x2.y, x3.y), z);
                    z = fma(float4(q.z), float4(x0.z, x1.z, x2.z, x3.z), z);
                    s[r] = fma(float4(q.w), float4(x0.w, x1.w, x2.w, x3.w), z);
                }
            }
            if (rp6(ty)) {
                sx *= 32.0f;
#pragma clang loop unroll(full)
                for (uint r = 0; r < R; r++) acc[r] = fma(float4(ch[r].s[hf]), s[r] - sx, acc[r]);
                sx = 0.0f;
            }
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < R && !rp6(ty); r++) {
            if (rp4(ty) || rp5(ty)) acc[r] = fma(float4(ch[r].s.x), s[r], fma(float4(-ch[r].m.x), sx, acc[r]));
            else acc[r] = fma(float4(ch[r].s.x), s[r], acc[r]);
        }
    }
    if (SPLIT) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) {
            float4 q = acc[r];
            q += simd_shuffle_xor(q, 8); q += simd_shuffle_xor(q, 4); q += simd_shuffle_xor(q, 2); q += simd_shuffle_xor(q, 1);
            acc[r] = q;
        }
        const uint l = lane & 15;
        if (l >= C || t0 + l >= a.T) return;
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) if (r0 + r < a.n_out) y[(ulong)(t0 + l) * a.y_stride + r0 + r] = l == 0 ? acc[r].x : l == 1 ? acc[r].y : l == 2 ? acc[r].z : acc[r].w;
        return;
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) {
        const float4 q = simd_sum(acc[r]);
        if (lane == 0) red[sg * R + r] = q;
    }
    if (nsg > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= R || r0 + lane >= a.n_out) return;
    float4 q = 0.0f;
    for (uint g = 0; g < nsg; g++) q += red[g * R + lane];
#pragma clang loop unroll(full)
    for (uint c = 0; c < C; c++) if (t0 + c < a.T) y[(ulong)(t0 + c) * a.y_stride + r0 + lane] = q[c];
}
#define MM_FEW_RP(NAME, R, SPLIT) \
kernel void NAME(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant mm_args &a [[buffer(3)]], \
                 threadgroup float4 *red [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) { \
    mm_few_rows<R, SPLIT>(w, x, y, a, red, tg, lane, sg, nsg); \
}
MM_FEW_RP(mm_few_rp, 8, false)
MM_FEW_RP(mm_few_rp12, 12, false)   // the output matrix
MM_FEW_RP(mm_few_rps, 8, true)

// Double-buffered mm_tile_t: the next k step's weights and x are dequantized
// into the other buffer while the current step's FMA loop runs, and one
// barrier per step separates them instead of two. Same tile, same math.
template <uint TR, uint TT, uint RB, uint TB, uint NT = 256>
static inline void mm_tile_db(device const uchar *w, device const float *x, device float *y,
                              constant mm_args &a, device const uint *tok_idx,
                              uint r_base, uint t_base, uint t_end, uint tid,
                              threadgroup float (*ws)[MM_TK][TR], threadgroup float (*xs)[MM_TK][TT],
                              uint k_lo = 0, uint k_hi = 0xffffffffu, uint y_st = 0) {
    const uint ys_ = y_st ? y_st : a.y_stride;
    constexpr uint NRG = TR / RB;
    const uint tr = (tid % NRG) * RB, tt = (tid / NRG) * TB;
    float acc[RB][TB];
    for (uint i = 0; i < RB; i++) for (uint j = 0; j < TB; j++) acc[i][j] = 0.0f;
    const uint k_end = min(a.n_in, k_hi);
    constexpr uint NXC = (TT * 4 + NT - 1) / NT;
    device const float *xrow[NXC];
    for (uint q = 0; q < NXC; q++) {
        const uint c = tid + q * NT, t = t_base + c / 4;
        xrow[q] = (c < TT * 4 && t < t_end)
            ? x + (ulong)(a.gather ? tok_idx[t] : t) * a.x_stride + (c % 4) * 8 : (device const float *)0;
    }
    auto load = [&](uint b, uint k0) {
        for (uint c = tid; c < TR * 4; c += NT) {
            const uint ll = c / 4, part = c % 4, r = r_base + ll;
            float v[8];
            if (r < a.n_out) deq8(mm_ty(a.type), w + (ulong)r * a.row_bytes, k0 + part * 8, v);
            else for (uint j = 0; j < 8; j++) v[j] = 0.0f;
            for (uint j = 0; j < 8; j++) ws[b][part * 8 + j][ll] = v[j];
        }
        for (uint q = 0; q < NXC; q++) {
            const uint c = tid + q * NT;
            if (c >= TT * 4) break;
            const uint ll = c / 4, part = c % 4;
            float4 x0 = 0.0f, x1 = 0.0f;
            if (xrow[q] != (device const float *)0) {
                device const float4 *x4 = (device const float4 *)(xrow[q] + k0);
                x0 = x4[0]; x1 = x4[1];
            }
            for (uint j = 0; j < 4; j++) { xs[b][part * 8 + j][ll] = x0[j]; xs[b][part * 8 + 4 + j][ll] = x1[j]; }
        }
    };
    if (k_lo < k_end) { load(0, k_lo); threadgroup_barrier(mem_flags::mem_threadgroup); }
    uint b = 0;
    for (uint k0 = k_lo; k0 < k_end; k0 += MM_TK, b ^= 1) {
        if (k0 + MM_TK < k_end) load(b ^ 1, k0 + MM_TK);
        for (uint kk = 0; kk < MM_TK; kk++) {
            float wv[RB], xv[TB];
            if (RB % 4 == 0) {
                for (uint i = 0; i < RB; i += 4) {
                    const float4 q = *(threadgroup const float4 *)&ws[b][kk][tr + i];
                    wv[i] = q.x; wv[i + 1] = q.y; wv[i + 2] = q.z; wv[i + 3] = q.w;
                }
            } else {
                for (uint i = 0; i < RB; i++) wv[i] = ws[b][kk][tr + i];
            }
            if (TB % 4 == 0) {
                for (uint j = 0; j < TB; j += 4) {
                    const float4 q = *(threadgroup const float4 *)&xs[b][kk][tt + j];
                    xv[j] = q.x; xv[j + 1] = q.y; xv[j + 2] = q.z; xv[j + 3] = q.w;
                }
            } else {
                for (uint j = 0; j < TB; j++) xv[j] = xs[b][kk][tt + j];
            }
            for (uint i = 0; i < RB; i++)
                for (uint j = 0; j < TB; j++) acc[i][j] += wv[i] * xv[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < TB; j++) {
        const uint to = t_base + tt + j;
        if (to >= t_end) break;
        for (uint i = 0; i < RB; i++) {
            const uint ro = r_base + tr + i;
            if (ro < a.n_out) y[(ulong)to * ys_ + ro] = acc[i][j];
        }
    }
}

// the double-buffered 64x64 tile, measured against mm_q by SG_MM_TEST
kernel void mm_qdb(device const uchar *w       [[buffer(0)]],
                   device const float *x       [[buffer(1)]],
                   device float       *y       [[buffer(2)]],
                   constant mm_args   &a       [[buffer(3)]],
                   device const uint  *tok_idx [[buffer(4)]],
                   uint2 tg  [[threadgroup_position_in_grid]],
                   uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[2][MM_TK][MM_TR];
    threadgroup float xs[2][MM_TK][MM_TT];
    mm_tile_db<MM_TR, MM_TT, 4, 4>(w, x, y, a, tok_idx, tg.x * MM_TR, tg.y * MM_TT, a.T, tid, ws, xs);
}

// Packed fp16 tile: k pairs (k, k+1) are packed in half2 for both the staged
// weights and x, so one v_pk_fma_f16 does two MACs (measured 2.1x the f32 FMA
// rate on this GPU). Half accumulators are promoted into float ones every 16
// k values (their two halves summed), so precision does not decay with k.
#define MM_HP_PROMOTE 8   // in half2 steps = 16 k values
template <uint TR, uint TT, uint RB, uint TB, uint NT = 256>
static inline void mm_tile_h(device const uchar *w, device const float *x, device float *y,
                             constant mm_args &a, device const uint *tok_idx,
                             uint r_base, uint t_base, uint t_end, uint tid,
                             threadgroup half2 (*ws)[TR], threadgroup half2 (*xs)[TT]) {
    const uint ys_ = a.y_stride;
    constexpr uint NRG = TR / RB;
    constexpr uint KT = MM_TK / 2;   // half2 k steps per staging round
    const uint tr = (tid % NRG) * RB, tt = (tid / NRG) * TB;
    float acc[RB][TB];
    half2 hacc[RB][TB];
    for (uint i = 0; i < RB; i++) {
        for (uint j = 0; j < TB; j++) { acc[i][j] = 0.0f; hacc[i][j] = half2(0.0h); }
    }
    const uint k_end = a.n_in;
    constexpr uint NXC = (TT * 4 + NT - 1) / NT;
    device const float *xrow[NXC];
    for (uint q = 0; q < NXC; q++) {
        const uint c = tid + q * NT, t = t_base + c / 4;
        xrow[q] = (c < TT * 4 && t < t_end)
            ? x + (ulong)(a.gather ? tok_idx[t] : t) * a.x_stride + (c % 4) * 8 : (device const float *)0;
    }
    for (uint k0 = 0; k0 < k_end; k0 += MM_TK) {
        for (uint c = tid; c < TR * 4; c += NT) {
            const uint ll = c / 4, part = c % 4, r = r_base + ll;
            float v[8];
            if (r < a.n_out) deq8(mm_ty(a.type), w + (ulong)r * a.row_bytes, k0 + part * 8, v);
            else for (uint j = 0; j < 8; j++) v[j] = 0.0f;
            for (uint j = 0; j < 4; j++)
                ws[part * 4 + j][ll] = half2(half(v[2 * j]), half(v[2 * j + 1]));
        }
        for (uint q = 0; q < NXC; q++) {
            const uint c = tid + q * NT;
            if (c >= TT * 4) break;
            const uint ll = c / 4, part = c % 4;
            float4 x0 = 0.0f, x1 = 0.0f;
            if (xrow[q] != (device const float *)0) {
                device const float4 *x4 = (device const float4 *)(xrow[q] + k0);
                x0 = x4[0]; x1 = x4[1];
            }
            xs[part * 4 + 0][ll] = half2(half(x0[0]), half(x0[1]));
            xs[part * 4 + 1][ll] = half2(half(x0[2]), half(x0[3]));
            xs[part * 4 + 2][ll] = half2(half(x1[0]), half(x1[1]));
            xs[part * 4 + 3][ll] = half2(half(x1[2]), half(x1[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kh = 0; kh < KT; kh++) {
            half2 wv[RB], xv[TB];
            for (uint i = 0; i < RB; i++) wv[i] = ws[kh][tr + i];
            for (uint j = 0; j < TB; j++) xv[j] = xs[kh][tt + j];
            for (uint i = 0; i < RB; i++)
                for (uint j = 0; j < TB; j++) hacc[i][j] = fma(wv[i], xv[j], hacc[i][j]);
            if ((kh & (MM_HP_PROMOTE - 1)) == MM_HP_PROMOTE - 1) {
                for (uint i = 0; i < RB; i++)
                    for (uint j = 0; j < TB; j++) {
                        acc[i][j] += float(hacc[i][j].x) + float(hacc[i][j].y);
                        hacc[i][j] = half2(0.0h);
                    }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < RB; i++)
        for (uint j = 0; j < TB; j++) acc[i][j] += float(hacc[i][j].x) + float(hacc[i][j].y);
    for (uint j = 0; j < TB; j++) {
        const uint to = t_base + tt + j;
        if (to >= t_end) break;
        for (uint i = 0; i < RB; i++) {
            const uint ro = r_base + tr + i;
            if (ro < a.n_out) y[(ulong)to * ys_ + ro] = acc[i][j];
        }
    }
}

// packed-fp16 64x64 tile, measured against mm_q by SG_MM_TEST
kernel void mm_qh(device const uchar *w       [[buffer(0)]],
                  device const float *x       [[buffer(1)]],
                  device float       *y       [[buffer(2)]],
                  constant mm_args   &a       [[buffer(3)]],
                  device const uint  *tok_idx [[buffer(4)]],
                  uint2 tg  [[threadgroup_position_in_grid]],
                  uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup half2 ws[MM_TK / 2][MM_TR];
    threadgroup half2 xs[MM_TK / 2][MM_TT];
    mm_tile_h<MM_TR, MM_TT, 4, 4>(w, x, y, a, tok_idx, tg.x * MM_TR, tg.y * MM_TT, a.T, tid, ws, xs);
}

// 16 weights from column k (k % 16 == 0), for mm_qp
static inline void deq16h(uint type, device const uchar *row, uint k, thread half4 *v) {
    if (rp_is(type)) {
        const uint t = type & 0xffu;
        const rp_chunk c = rp_load(t, row, (type >> 8) * 8, k / 32);
        for (uint i = 0; i < 4; i++) v[i] = half4(rp_w4(t, c, (k >> 4) & 1, i));
    } else if (type == 13) {   // Q5_K: 176-byte blocks, all fields word aligned
        device const uchar *p = row + (ulong)(k / QK_K) * 176;
        const uint i = k % QK_K, j = i >> 6, l = i & 31, hf = (i >> 5) & 1;
        uchar sc, mm;
        get_scale_min_k4(2 * j + hf, p + 4, &sc, &mm);
        const float d1 = half_at(p) * float(sc), m1 = half_at(p + 2) * float(mm);
        const uint4 lo = (*(device const uint4 *)(p + 48 + j * 32 + l) >> (4 * hf)) & 0x0f0f0f0fu;
        const uint4 hi = (*(device const uint4 *)(p + 16 + l) >> (2 * j + hf)) & 0x01010101u;
        const uint4 q = lo | (hi << 4);
        for (uint t = 0; t < 4; t++) v[t] = half4(d1 * float4(as_type<uchar4>(q[t])) - m1);
    } else if (type == 14) {   // Q6_K: 210-byte blocks, 2-byte aligned
        device const uchar *p = row + (ulong)(k / QK_K) * 210;
        const uint i = k % QK_K, n128 = i >> 7, grp = (i & 127) >> 5, l = i & 31;
        const float d = half_at(p + 208) * float(((device const sg_i8 *)(p + 192))[n128 * 8 + (l >> 4) + 2 * grp]);
        device const ushort *ql = (device const ushort *)(p + n128 * 64 + (grp & 1) * 32 + l);
        device const ushort *qh = (device const ushort *)(p + 128 + n128 * 32 + l);
        for (uint t = 0; t < 4; t++) {
            const uint a = uint(ql[2 * t]) | (uint(ql[2 * t + 1]) << 16), b = uint(qh[2 * t]) | (uint(qh[2 * t + 1]) << 16);
            const uint q = ((a >> (grp < 2 ? 0 : 4)) & 0x0f0f0f0fu) | (((b >> (2 * grp)) & 0x03030303u) << 4);
            v[t] = half4(d * (float4(as_type<uchar4>(q)) - 32.0f));
        }
    } else if (type == 30) {   // BF16: the high halves of floats
        device const ushort4 *p = (device const ushort4 *)(row + (ulong)k * 2);
        for (uint t = 0; t < 4; t++) v[t] = half4(as_type<float4>(uint4(p[t]) << 16));
    } else if (type == 1) {
        device const half4 *p = (device const half4 *)(row + (ulong)k * 2);
        for (uint t = 0; t < 4; t++) v[t] = p[t];
    } else if (type == 8) {   // Q8_0: 34-byte blocks, 2-byte aligned (byte loads there return wrong values)
        device const uchar *p = row + (ulong)(k / 32) * 34;
        device const ushort *q = (device const ushort *)(p + 2 + (k & 16));
        const float d = half_at(p);
        for (uint t = 0; t < 4; t++) {
            const uint2 w = uint2(q[2 * t], q[2 * t + 1]);
            v[t] = half4(d * float4(as_type<char4>(w.x | (w.y << 16))));
        }
    } else {
        float f[16];
        deq8(type, row, k, f); deq8(type, row, k + 8, f + 8);
        for (uint t = 0; t < 4; t++) v[t] = half4(half(f[4 * t]), half(f[4 * t + 1]), half(f[4 * t + 2]), half(f[4 * t + 3]));
    }
}

// registers indexed in a loop that stays rolled are slow: unroll every such loop
#define MM_UN _Pragma("clang loop unroll(full)")

// The fp16 tile: TR rows x TT tokens, one thread per 4 x 8 output block, fp16
// staging, fp32 sums after every 32 columns. Rows are staged 9 half4 apart:
// with a stride of 8 the threads of a row group hit the same threadgroup
// memory bank.
template <uint TR, uint TT>
static inline void mm_tile_p(device const uchar *w, device const float *x, device float *y, constant mm_args &a,
                             device const uint *tok_idx, uint r0, uint t0, uint t_end, uint tid,
                             threadgroup half4 (*ws)[9], threadgroup half4 (*xs)[9],
                             uint k_lo = 0, uint k_hi = 0xffffffffu, uint y_st = 0) {
    const uint ys_ = y_st ? y_st : a.y_stride, k_end = min(a.n_in, k_hi);
    constexpr uint NT = TR / 4 * (TT / 8), NW = (TR * 2 + NT - 1) / NT, NX = (TT * 2 + NT - 1) / NT;
    const uint tr = (tid % (TR / 4)) * 4, tt = (tid / (TR / 4)) * 8;
    device const float *xr[NX];   // the gather is resolved once
    for (uint q = 0; q < NX; q++) {
        const uint c = tid + q * NT, t = t0 + c / 2;
        xr[q] = c < TT * 2 && t < t_end ? x + (ulong)(a.gather ? tok_idx[t] : t) * a.x_stride + (c & 1) * 16 : (device const float *)0;
    }
    float2 acc[8][2];
    for (uint j = 0; j < 8; j++) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
    for (uint k0 = k_lo; k0 < k_end; k0 += 32) {
        for (uint q = 0; q < NW; q++) {
            const uint c = tid + q * NT, r = r0 + c / 2, hf = c & 1;
            if (c >= TR * 2) break;
            half4 v[4];
            if (r < a.n_out) deq16h(mm_ty(a.type), w + (ulong)r * a.row_bytes, k0 + hf * 16, v);
            else for (uint i = 0; i < 4; i++) v[i] = 0.0h;
            for (uint i = 0; i < 4; i++) ws[c / 2][hf * 4 + i] = v[i];
        }
        for (uint q = 0; q < NX; q++) {
            const uint c = tid + q * NT;
            if (c >= TT * 2) break;
            const bool on = xr[q] != (device const float *)0;
            for (uint i = 0; i < 4; i++) xs[c / 2][(c & 1) * 4 + i] = on ? half4(((device const float4 *)(xr[q] + k0))[i]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half2 h[8][2];
        for (uint j = 0; j < 8; j++) { h[j][0] = 0.0h; h[j][1] = 0.0h; }
        for (uint kk = 0; kk < 8; kk++) {
            const half4 w0 = ws[tr][kk], w1 = ws[tr + 1][kk], w2 = ws[tr + 2][kk], w3 = ws[tr + 3][kk];
            for (uint j = 0; j < 8; j++) {
                const half4 xv = xs[tt + j][kk];
                half2 p = h[j][0], q = h[j][1];
                p = fma(half2(w0.x, w1.x), xv.xx, p); q = fma(half2(w2.x, w3.x), xv.xx, q);
                p = fma(half2(w0.y, w1.y), xv.yy, p); q = fma(half2(w2.y, w3.y), xv.yy, q);
                p = fma(half2(w0.z, w1.z), xv.zz, p); q = fma(half2(w2.z, w3.z), xv.zz, q);
                p = fma(half2(w0.w, w1.w), xv.ww, p); q = fma(half2(w2.w, w3.w), xv.ww, q);
                h[j][0] = p; h[j][1] = q;
            }
        }
        for (uint j = 0; j < 8; j++) { acc[j][0] += float2(h[j][0]); acc[j][1] += float2(h[j][1]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 8 && t0 + tt + j < t_end; j++)
        for (uint i = 0; i < 4; i++) {
            const uint ro = r0 + tr + i;
            if (ro < a.n_out) y[(ulong)(t0 + tt + j) * ys_ + ro] = acc[j][i / 2][i & 1];
        }
}
// The same tile for dense products (3.5 -> 4.1 TFLOP/s there; the experts, with
// their short token lists, are 6% faster in mm_tile_p). Rows past the end are clamped, not zeroed (their outputs are
// never written), and a block is loaded completely before it is stored. A
// thread takes neighbouring half rows, so both halves share one packed load.
template <uint TR, uint TT>
static inline void mm_tile_d(device const uchar *w, device const float *x, device float *y, constant mm_args &a,
                             device const uint *tok_idx, uint r0, uint t0, uint t_end, uint tid,
                             threadgroup half4 (*ws2)[9], threadgroup half4 (*xs2)[9],
                             uint k_lo = 0, uint k_hi = 0xffffffffu, uint y_st = 0) {
    const uint ys_ = y_st ? y_st : a.y_stride, k_end = min(a.n_in, k_hi);
    constexpr uint NT = TR / 4 * (TT / 8), NW = TR * 2 / NT, NX = TT * 8 / NT;   // half rows and half4 a thread stages
    constexpr uint XR = NX > 8 ? NX / 8 : 1, XC = NX / XR;   // token rows a thread, half4 of each
    static_assert(NW * NT == TR * 2 && NX * NT == TT * 8 && (NX <= 8 || NX % 8 == 0), "staging does not divide");
    threadgroup half4 *ws = &ws2[0][0], *xs = &xs2[0][0];
    const uint tr = (tid % (TR / 4)) * 4, tt = (tid / (TR / 4)) * 8;
    const uint xrow = tid * NX / 8, xcol = tid * NX % 8;
    device const float4 *xp[XR];   // the gather is resolved once
    MM_UN for (uint q = 0; q < XR; q++) {
        const uint t = min(t0 + xrow + q, t_end - 1);
        xp[q] = (device const float4 *)(x + (ulong)(a.gather ? tok_idx[t] : t) * a.x_stride) + xcol;
    }
    float2 acc[8][2];
    MM_UN for (uint j = 0; j < 8; j++) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
    for (uint k0 = k_lo; k0 < k_end; k0 += 32) {
        half4 lw[NW][4], lx[XR][XC];
        MM_UN for (uint q = 0; q < NW; q++) {
            const uint c = tid * NW + q;
            deq16h(mm_ty(a.type), w + (ulong)min(r0 + c / 2, a.n_out - 1) * a.row_bytes, k0 + (c & 1) * 16, lw[q]);
        }
        MM_UN for (uint q = 0; q < XR; q++) MM_UN for (uint i = 0; i < XC; i++) lx[q][i] = half4(xp[q][k0 / 4 + i]);
        MM_UN for (uint q = 0; q < NW; q++) {
            const uint c = tid * NW + q;
            MM_UN for (uint i = 0; i < 4; i++) ws[c / 2 * 9 + (c & 1) * 4 + i] = lw[q][i];
        }
        MM_UN for (uint q = 0; q < XR; q++) MM_UN for (uint i = 0; i < XC; i++) xs[(xrow + q) * 9 + xcol + i] = lx[q][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half2 h[8][2];
        MM_UN for (uint j = 0; j < 8; j++) { h[j][0] = 0.0h; h[j][1] = 0.0h; }
        threadgroup const half4 *wq = ws + tr * 9, *xq = xs + tt * 9;
        MM_UN for (uint k = 0; k < 8; k++) {
            half4 wv[4], xv[8];
            MM_UN for (uint i = 0; i < 4; i++) wv[i] = wq[i * 9 + k];
            MM_UN for (uint j = 0; j < 8; j++) xv[j] = xq[j * 9 + k];
            MM_UN for (uint c = 0; c < 4; c++) MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 2; i++)
                h[j][i] = fma(half2(wv[2 * i][c], wv[2 * i + 1][c]), half2(xv[j][c]), h[j][i]);
        }
        MM_UN for (uint j = 0; j < 8; j++) { acc[j][0] += float2(h[j][0]); acc[j][1] += float2(h[j][1]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MM_UN for (uint j = 0; j < 8; j++) if (t0 + tt + j < t_end)
        MM_UN for (uint i = 0; i < 4; i++) {
            const uint ro = r0 + tr + i;
            if (ro < a.n_out) y[(ulong)(t0 + tt + j) * ys_ + ro] = acc[j][i / 2][i & 1];
        }
}
// dense products (default for large matrices, SG_MM_HP), 128 threads
kernel void mm_qp(device const uchar *w       [[buffer(0)]],
                  device const float *x       [[buffer(1)]],
                  device float       *y       [[buffer(2)]],
                  constant mm_args   &a       [[buffer(3)]],
                  device const uint  *tok_idx [[buffer(4)]],
                  uint2 tg  [[threadgroup_position_in_grid]],
                  uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 ws[64][9];
    threadgroup half4 xs[64][9];
    mm_tile_d<64, 64>(w, x, y, a, tok_idx, tg.x * 64, tg.y * 64, a.T, tid, ws, xs);
}

// Long products unpack the matrix once instead of once per 64 tokens:
// mm_unp writes it as fp16 rows z_st apart, mm_fp multiplies from there.
// Same weights, same order of additions as mm_tile_p.
kernel void mm_unp(device const uchar *w    [[buffer(0)]],
                   device half4       *z    [[buffer(1)]],
                   constant mm_args   &a    [[buffer(2)]],
                   constant uint      &z_st [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]]) {
    half4 v[4];
    deq16h(mm_ty(a.type), w + (ulong)g.y * a.row_bytes, g.x * 16, v);
    device half4 *o = z + (ulong)g.y * (z_st / 4) + g.x * 4;
    MM_UN for (uint i = 0; i < 4; i++) o[i] = v[i];
}

// 64 rows x 64 tokens, 64 threads with 8 x 8 outputs each
kernel void mm_fp(device const half4 *z     [[buffer(0)]],
                  device const float *x     [[buffer(1)]],
                  device float       *y     [[buffer(2)]],
                  constant mm_args   &a     [[buffer(3)]],
                  constant uint      &z_st  [[buffer(4)]],
                  uint2 tg  [[threadgroup_position_in_grid]],
                  uint  tid [[thread_index_in_threadgroup]]) {
    // The shape of this code matters: rows past the end are clamped, not
    // zeroed (their outputs are never written), a block is loaded completely
    // before it is stored, and the staging is flat with rows 9 half4 apart.
    // With conditional zeros and 2D arrays it ran at 2.8 instead of 6 TFLOP/s.
    threadgroup half4 ws[64 * 9], xs[64 * 9];
    const uint r0 = tg.x * 64, t0 = tg.y * 64, tr = (tid & 7) * 8, tt = (tid >> 3) * 8;
    device const half4 *zp = z + (ulong)min(r0 + tid, a.n_out - 1) * (z_st / 4);
    device const float4 *xp = (device const float4 *)(x + (ulong)min(t0 + tid, a.T - 1) * a.x_stride);
    float2 acc[8][4];
    MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 4; i++) acc[j][i] = 0.0f;
    const uint n = a.n_in / 32;
    for (uint b = 0; b < n; b++) {
        half4 lw[8], lx[8];
        MM_UN for (uint i = 0; i < 8; i++) lw[i] = zp[b * 8 + i];
        MM_UN for (uint i = 0; i < 8; i++) lx[i] = half4(xp[b * 8 + i]);
        MM_UN for (uint i = 0; i < 8; i++) ws[tid * 9 + i] = lw[i];
        MM_UN for (uint i = 0; i < 8; i++) xs[tid * 9 + i] = lx[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half2 h[8][4];
        MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 4; i++) h[j][i] = half2(0.0h);
        threadgroup const half4 *wq = ws + tr * 9, *xq = xs + tt * 9;
        MM_UN for (uint k = 0; k < 8; k++) {
            half4 wv[8], xv[8];
            MM_UN for (uint i = 0; i < 8; i++) wv[i] = wq[i * 9 + k];
            MM_UN for (uint j = 0; j < 8; j++) xv[j] = xq[j * 9 + k];
            MM_UN for (uint c = 0; c < 4; c++) MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 4; i++)
                h[j][i] = fma(half2(wv[2 * i][c], wv[2 * i + 1][c]), half2(xv[j][c]), h[j][i]);
        }
        MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 4; i++) acc[j][i] += float2(h[j][i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MM_UN for (uint j = 0; j < 8; j++) if (t0 + tt + j < a.T) {
        device float *o = y + (ulong)(t0 + tt + j) * a.y_stride + r0 + tr;
        MM_UN for (uint i = 0; i < 8; i++) if (r0 + tr + i < a.n_out) o[i] = acc[j][i / 2][i & 1];
    }
}

// The 8-bit path (src/dotpatch.c): weights and activations as int8 with one
// scale per 32 values, multiplied by the GPU's own dot instruction.
typedef struct { uint n_in, n_out, T, row, srow, y_stride, gather, pad; } dot_args;   // row: bytes, srow: scales a row
// Rows lie in panels of 64: block 0 of all 64 rows, 32 bytes each, then block 1. So the lanes of a
// wave read neighbouring bytes; with whole rows every lane read a cache line of its own, which cost
// a sixth of the speed. An expert's rows are rounded up to whole panels. Activations of the expert
// path lie row after row instead (gather & 2): its tokens come from a list.
static inline ulong dot_row(uint r, uint row) { return (ulong)(r & ~63u) * (row / 16) + (r & 63) * 2; }   // in uint4, a block is 128 on
static inline ulong dot_scale(uint r, uint srow) { return (ulong)(r & ~63u) * srow + (r & 63); }          // a block is 64 on
static inline uint dot_rows(uint n) { return (n + 63) & ~63u; }
// The products start at the bits of this float, so that their sum is a float already, that much too large:
// one multiply-add takes it off again and scales. Exact, as a weight's scale has two spare bits.
constant uint DOT_BASE = 0x4b400000u;   // 12582912
static inline float dot_even(float s) { return as_type<float>(as_type<uint>(s) & ~3u); }
static inline uint dot_at(uint r, uint n) { return (r >> 2 & 1) * (n / 2) + (r >> 3) * 4 + (r & 3); }   // row r of n in threadgroup memory: fours without a bank conflict

static inline float dot_pack(thread const float4 *v, thread uint4 *o) {
    float4 m4 = 0.0f;
    MM_UN for (uint i = 0; i < 8; i++) m4 = max(m4, fabs(v[i]));
    const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), inv = m > 0.0f ? 127.0f / m : 0.0f;
    MM_UN for (uint i = 0; i < 8; i++) o[i / 4][i & 3] = as_type<uint>(char4(rint(v[i] * inv)));
    return m / 127.0f;
}

static inline void deq32f(uint type, device const uchar *row, uint col, thread float4 *v) {
    if (rp_is(type)) {
        const uint t = type & 0xffu, nc = (type >> 8) * 8;
        const rp_chunk k = rp_load(t, row, nc, col >> 5);
        MM_UN for (uint hf = 0; hf < 2; hf++)
            MM_UN for (uint i = 0; i < 4; i++) v[hf * 4 + i] = rp_w4(t, k, hf, i);
        return;
    }
    half4 h[8];
    deq16h(type, row, col, h);
    deq16h(type, row, col + 16, h + 4);
    MM_UN for (uint i = 0; i < 8; i++) v[i] = float4(h[i]);
}

// 32 weights a thread
kernel void dot_w(device const uchar *w [[buffer(0)]], device uint4 *z [[buffer(1)]], constant mm_args &a [[buffer(2)]],
                  constant dot_args &d [[buffer(3)]], device float *zs [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    device const uchar *row = w + (ulong)g.y * a.row_bytes;
    float4 v[8]; uint4 o[2];
    deq32f(mm_ty(a.type), row, g.x * 32, v);
    zs[dot_scale(g.y, d.srow) + g.x * 64] = dot_even(dot_pack(v, o));
    device uint4 *q = z + dot_row(g.y, d.row) + g.x * 128;
    q[0] = o[0]; q[1] = o[1];
}

// The same for the experts of z = group: their matrices one after another in z.
typedef struct { ulong addr; uint t0, cnt; } dot_group;   // mm_group
kernel void dot_wg(device const dot_group *grp [[buffer(0)]], device uint4 *z [[buffer(1)]], constant mm_args &a [[buffer(2)]],
                   constant dot_args &d [[buffer(3)]], device float *zs [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    device const uchar *row = (device const uchar *)grp[g.z].addr + (ulong)g.y * a.row_bytes;
    const uint at = g.z * dot_rows(d.n_out) + g.y;
    float4 v[8]; uint4 o[2];
    deq32f(mm_ty(a.type), row, g.x * 32, v);
    zs[dot_scale(at, d.srow) + g.x * 64] = dot_even(dot_pack(v, o));
    device uint4 *q = z + dot_row(at, d.row) + g.x * 128;
    q[0] = o[0]; q[1] = o[1];
}

// 32 activations a thread
kernel void dot_x(device const float *x [[buffer(0)]], device uint4 *z [[buffer(1)]], constant uint &x_stride [[buffer(2)]],
                  constant dot_args &d [[buffer(3)]], device float *zs [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    device const float4 *p = (device const float4 *)(x + (ulong)g.y * x_stride) + g.x * 8;
    float4 v[8]; uint4 o[2];
    MM_UN for (uint i = 0; i < 8; i++) v[i] = p[i];
    const bool flat = d.gather & 2;
    zs[flat ? (ulong)g.y * d.srow + g.x : dot_scale(g.y, d.srow) + g.x * 64] = dot_pack(v, o);
    device uint4 *q = z + (flat ? (ulong)g.y * (d.row / 16) + g.x * 2 : dot_row(g.y, d.row) + g.x * 128);
    q[0] = o[0]; q[1] = o[1];
}

// 64 rows x 64 tokens, 64 threads with 8 x 8 outputs each. NEVER run this as
// compiled: the fma() calls work on packed int8 and only mean something once
// sg_dot_patch has turned all 512 of them into dot products. The two scaling
// steps subtract, so their sign bit tells them apart.
kernel void mm_dot(device const uint4 *w [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                   constant dot_args &a [[buffer(3)]], device const float *ws [[buffer(4)]], device const float *xs [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 lw[8 * 16], lx[8 * 16], sw[16], sx[16];
    const uint r0 = tg.x * 64, t0 = tg.y * 64, tr = tid & 7, tt = tid >> 3, nb = a.n_in / 32, hf = tid & 1;
    device const uint4 *wp = w + dot_row(r0, a.row) + tid, *xp = x + dot_row(t0, a.row) + tid;   // a thread stages half a block of rows tid / 2 and 32 + tid / 2
    device const float *wsp = ws + dot_scale(r0, a.srow) + tid, *xsp = xs + dot_scale(t0, a.srow) + tid;
    float acc[8][8];
    MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 8; i++) acc[j][i] = 0.0f;
    for (uint b = 0; b < nb; b++) {
        float4 vw[2], vx[2];
        MM_UN for (uint q = 0; q < 2; q++) { vw[q] = as_type<float4>(wp[b * 128 + q * 64]); vx[q] = as_type<float4>(xp[b * 128 + q * 64]); }
        const float s0 = wsp[b * 64], s1 = xsp[b * 64];
        MM_UN for (uint q = 0; q < 2; q++) {
            const uint at = hf * 256 + dot_at(tid / 2 + q * 32, 64);
            MM_UN for (uint i = 0; i < 4; i++) { ((threadgroup float *)lw)[i * 64 + at] = vw[q][i]; ((threadgroup float *)lx)[i * 64 + at] = vx[q][i]; }
        }
        ((threadgroup float *)sw)[dot_at(tid, 64)] = s0; ((threadgroup float *)sx)[dot_at(tid, 64)] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A real loop, one of its steps for all 64 sums: unrolled, the compiler makes one sum after the
        // other, eight products that wait for each other, and needs 220 registers in place of 168.
        const float base = as_type<float>(DOT_BASE | a.T >> 31);   // not a constant to the compiler
        float h[8][8];
        MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 8; i++) h[j][i] = base;
        _Pragma("clang loop unroll(disable)") for (uint k = 0; k < 8; k++) {
            const float4 w0 = lw[k * 16 + tr], w1 = lw[k * 16 + 8 + tr], x0 = lx[k * 16 + tt], x1 = lx[k * 16 + 8 + tt];
            MM_UN for (uint j = 0; j < 8; j++) { const float xv = j < 4 ? x0[j & 3] : x1[j & 3];
                MM_UN for (uint i = 0; i < 8; i++) h[j][i] = fma(i < 4 ? w0[i & 3] : w1[i & 3], xv, h[j][i]); }
        }
        const float4 cw[2] = { sw[tr], sw[8 + tr] }, cx[2] = { sx[tt], sx[8 + tt] }, cb[2] = { cw[0] * base, cw[1] * base };
        MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 8; i++) {
            const float p = fma(-h[j][i], cw[i / 4][i & 3], cb[i / 4][i & 3]);   // minus the sum
            acc[j][i] = fma(-p, cx[j / 4][j & 3], acc[j][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MM_UN for (uint j = 0; j < 8; j++) if (t0 + tt * 8 + j < a.T) {
        device float *o = y + (ulong)(t0 + tt * 8 + j) * a.y_stride + r0 + tr * 8;
        MM_UN for (uint i = 0; i < 8; i++) if (r0 + tr * 8 + i < a.n_out) o[i] = acc[j][i];
    }
}

// mm_dot for the experts of z = group (weights from dot_wg): 128 rows x 32
// tokens, 64 threads. Patched like it, never run as compiled.
kernel void mm_dotg(device const uint4 *w [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                    constant dot_args &a [[buffer(3)]], device const float *ws [[buffer(4)]], device const float *xs [[buffer(5)]],
                    device const dot_group *grp [[buffer(6)]], device const uint *tok_idx [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint first = grp[tg.z].t0, cnt = grp[tg.z].cnt;
    if (tg.y * 32 >= cnt) return;
    threadgroup float4 lw[8 * 32], lx[8 * 8], sw[32], sx[8];
    const uint r0 = tg.x * 128, t0 = tg.y * 32, tr = tid % 16, tt = tid / 16, nb = a.n_in / 32, hf = tid & 1;
    // a thread stages half a block of four rows and of one token
    device const uint4 *wp[2]; device const float *wsp[2];
    MM_UN for (uint q = 0; q < 2; q++) {
        const uint r = tg.z * dot_rows(a.n_out) + min(r0 + q * 64, (a.n_out - 1) & ~63u);
        wp[q] = w + dot_row(r, a.row) + tid; wsp[q] = ws + dot_scale(r, a.srow) + tid;
    }
    const uint rt = first + min(t0 + tid / 2, cnt - 1), xt = a.gather & 1 ? tok_idx[rt] : rt;
    device const uint4 *xp = x + (ulong)xt * (a.row / 16) + hf;
    device const float *xsp = xs + (ulong)xt * a.srow;
    float acc[8][8];
    MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 8; i++) acc[j][i] = 0.0f;
    for (uint b = 0; b < nb; b++) {
        float4 vw[4]; float s0[2];
        MM_UN for (uint q = 0; q < 4; q++) vw[q] = as_type<float4>(wp[q / 2][b * 128 + (q & 1) * 64]);
        MM_UN for (uint q = 0; q < 2; q++) s0[q] = wsp[q][b * 64];
        const float4 vx = as_type<float4>(xp[b * 2]); const float s1 = xsp[b];
        MM_UN for (uint i = 0; i < 4; i++) ((threadgroup float *)lx)[(hf * 4 + i) * 32 + dot_at(tid / 2, 32)] = vx[i];
        if (hf == 0) ((threadgroup float *)sx)[dot_at(tid / 2, 32)] = s1;
        MM_UN for (uint q = 0; q < 4; q++) MM_UN for (uint i = 0; i < 4; i++) ((threadgroup float *)lw)[(hf * 4 + i) * 128 + dot_at(tid / 2 + q * 32, 128)] = vw[q][i];
        MM_UN for (uint q = 0; q < 2; q++) ((threadgroup float *)sw)[dot_at(tid + q * 64, 128)] = s0[q];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A real loop, one of its steps for all 64 sums: unrolled, the compiler makes one sum after the
        // other, eight products that wait for each other, and needs 220 registers in place of 168.
        const float base = as_type<float>(DOT_BASE | a.T >> 31);   // not a constant to the compiler
        float h[8][8];
        MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 8; i++) h[j][i] = base;
        _Pragma("clang loop unroll(disable)") for (uint k = 0; k < 8; k++) {
            const float4 w0 = lw[k * 32 + tr], w1 = lw[k * 32 + 16 + tr], x0 = lx[k * 8 + tt], x1 = lx[k * 8 + 4 + tt];
            MM_UN for (uint j = 0; j < 8; j++) { const float xv = j < 4 ? x0[j & 3] : x1[j & 3];
                MM_UN for (uint i = 0; i < 8; i++) h[j][i] = fma(i < 4 ? w0[i & 3] : w1[i & 3], xv, h[j][i]); }
        }
        const float4 cw[2] = { sw[tr], sw[16 + tr] }, cx[2] = { sx[tt], sx[4 + tt] }, cb[2] = { cw[0] * base, cw[1] * base };
        MM_UN for (uint j = 0; j < 8; j++) MM_UN for (uint i = 0; i < 8; i++) {
            const float p = fma(-h[j][i], cw[i / 4][i & 3], cb[i / 4][i & 3]);   // minus the sum
            acc[j][i] = fma(-p, cx[j / 4][j & 3], acc[j][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MM_UN for (uint j = 0; j < 8; j++) if (t0 + tt * 8 + j < cnt) {
        device float *o = y + (ulong)(first + t0 + tt * 8 + j) * a.y_stride + r0 + tr * 8;
        MM_UN for (uint i = 0; i < 8; i++) if (r0 + tr * 8 + i < a.n_out) o[i] = acc[j][i];
    }
}

// Grouped expert GEMM: z = group. Group g multiplies the weight matrix at
// grp[g].addr (+ a.row_bytes per row) with rows [t0, t0+cnt) of its token
// list: x rows come from tok_idx[t0 + t] (a.gather) or t0 + t, output rows
// are t0 + t. 128 rows x 16 tokens per threadgroup (experts see few tokens).
typedef struct { ulong addr; uint t0, cnt; } mm_group;

kernel void mm_qg(device const mm_group *grp     [[buffer(0)]],
                  device const float    *x       [[buffer(1)]],
                  device float          *y       [[buffer(2)]],
                  constant mm_args      &a       [[buffer(3)]],
                  device const uint     *tok_idx [[buffer(4)]],
                  uint3 tg  [[threadgroup_position_in_grid]],
                  uint  tid [[thread_index_in_threadgroup]]) {
    const mm_group gr = grp[tg.z];
    if (tg.y * 16 >= gr.cnt) return;
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][16];
    device const uchar *w = (device const uchar *)gr.addr;
    device const float *xb = a.gather ? x : x + (ulong)gr.t0 * a.x_stride;
    mm_tile_t<128, 16, 4, 2>(w, xb, y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0,
                             tg.x * 128, tg.y * 16, gr.cnt, tid, ws, xs);
}

// mm_qg register-block variants over the same 128x16 tile: 128 threads with a
// 4x4 block (2 FMA per staged float) or 8x2 (1.6), 64 threads with 8x4 (2.7).
// The 4x2 default issues 8 FMAs per 6 staged floats (1.33), under the ~2 the
// shared-memory path needs to keep the FMA units fed.
kernel void mm_qg44(device const mm_group *grp     [[buffer(0)]],
                    device const float    *x       [[buffer(1)]],
                    device float          *y       [[buffer(2)]],
                    constant mm_args      &a       [[buffer(3)]],
                    device const uint     *tok_idx [[buffer(4)]],
                    uint3 tg  [[threadgroup_position_in_grid]],
                    uint  tid [[thread_index_in_threadgroup]]) {
    const mm_group gr = grp[tg.z];
    if (tg.y * 16 >= gr.cnt) return;
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][16];
    device const uchar *w = (device const uchar *)gr.addr;
    device const float *xb = a.gather ? x : x + (ulong)gr.t0 * a.x_stride;
    mm_tile_t<128, 16, 4, 4, 128>(w, xb, y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0,
                                  tg.x * 128, tg.y * 16, gr.cnt, tid, ws, xs);
}

kernel void mm_qg82(device const mm_group *grp     [[buffer(0)]],
                    device const float    *x       [[buffer(1)]],
                    device float          *y       [[buffer(2)]],
                    constant mm_args      &a       [[buffer(3)]],
                    device const uint     *tok_idx [[buffer(4)]],
                    uint3 tg  [[threadgroup_position_in_grid]],
                    uint  tid [[thread_index_in_threadgroup]]) {
    const mm_group gr = grp[tg.z];
    if (tg.y * 16 >= gr.cnt) return;
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][16];
    device const uchar *w = (device const uchar *)gr.addr;
    device const float *xb = a.gather ? x : x + (ulong)gr.t0 * a.x_stride;
    mm_tile_t<128, 16, 8, 2, 128>(w, xb, y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0,
                                  tg.x * 128, tg.y * 16, gr.cnt, tid, ws, xs);
}

kernel void mm_qg84(device const mm_group *grp     [[buffer(0)]],
                    device const float    *x       [[buffer(1)]],
                    device float          *y       [[buffer(2)]],
                    constant mm_args      &a       [[buffer(3)]],
                    device const uint     *tok_idx [[buffer(4)]],
                    uint3 tg  [[threadgroup_position_in_grid]],
                    uint  tid [[thread_index_in_threadgroup]]) {
    const mm_group gr = grp[tg.z];
    if (tg.y * 16 >= gr.cnt) return;
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][16];
    device const uchar *w = (device const uchar *)gr.addr;
    device const float *xb = a.gather ? x : x + (ulong)gr.t0 * a.x_stride;
    mm_tile_t<128, 16, 8, 4, 64>(w, xb, y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0,
                                 tg.x * 128, tg.y * 16, gr.cnt, tid, ws, xs);
}

// ---- prefill tiles: the recurrent pieces over T tokens in one dispatch -----
// gdn_seq: gdn_delta_step_sg for T tokens. A state row evolves on its own
// (M_j <- decay M_j; d = (v_j - M_j.k) beta; M_j += d k; o_j = M_j.q), so one
// simdgroup keeps its row in registers across all T tokens: the state is read
// and written once per tile instead of once per token. Rows: 8 per
// threadgroup (256 threads). k/q/v/decay/beta/out are [T][...] at the given
// strides (floats); head % 32 == 0, head <= 32 * GDN_SG_MAX_T.
typedef struct {
    uint head, n_k, n_v, T;
    uint k_stride, q_stride, v_stride, d_stride, o_stride;
    float scale;
} gdn_seq_args;

#ifndef GDN_BATCH
#define GDN_BATCH 8
#endif
template <uint NT>
static inline void gdn_seq_body(device float *S, device const float *k, device const float *q,
                                device const float *v, device const float *decay, device const float *beta,
                                device float *out, constant gdn_seq_args &a,
                                uint tg, uint lane, uint sg, uint n_sg, threadgroup float *kq) {
    const uint gr = tg * n_sg + sg;            // global row over all heads
    const bool live = gr < a.n_v * a.head;
    const uint hh = live ? gr / a.head : 0, j = gr % a.head;
    const uint g = hh % a.n_k;
    device float *Mr = S + ((ulong)hh * a.head + j) * a.head;
    float m[NT];
    for (uint t = 0; t < NT; t++) m[t] = live ? Mr[lane + 32 * t] : 0.0f;
    // all rows of a threadgroup share one head when head % n_sg == 0: stage
    // that head's k and q for GDN_BATCH tokens at a time
    const uint tid = sg * 32 + lane;
    for (uint t0 = 0; t0 < a.T; t0 += GDN_BATCH) {
        const uint nt = min((uint)GDN_BATCH, a.T - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < nt * a.head; i += n_sg * 32) {
            const uint b = i / a.head, e = i % a.head;
            kq[b * 2 * a.head + e] = k[(ulong)(t0 + b) * a.k_stride + (ulong)g * a.head + e];
            kq[(b * 2 + 1) * a.head + e] = q[(ulong)(t0 + b) * a.q_stride + (ulong)g * a.head + e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0; b < nt; b++) {
            const uint t = t0 + b;
            threadgroup const float *kt = kq + b * 2 * a.head + lane, *qt = kt + a.head;
            const float dcy = decay[(ulong)t * a.d_stride + hh];
            const float bt  = beta[(ulong)t * a.d_stride + hh];
            const float vj  = v[(ulong)t * a.v_stride + (ulong)hh * a.head + j];
            float kr[NT];
            float s = 0.0f;
            for (uint i = 0; i < NT; i++) {
                kr[i] = kt[32 * i];
                m[i] *= dcy;
                s += m[i] * kr[i];
            }
            s = simd_sum(s);
            const float dj = (vj - s) * bt;
            float o = 0.0f;
            for (uint i = 0; i < NT; i++) {
                m[i] += dj * kr[i];
                o += m[i] * qt[32 * i];
            }
            o = simd_sum(o);
            if (live && lane == 0) out[(ulong)t * a.o_stride + (ulong)hh * a.head + j] = o * a.scale;
        }
    }
    if (live) for (uint t = 0; t < NT; t++) Mr[lane + 32 * t] = m[t];
}

kernel void gdn_seq(device float        *S     [[buffer(0)]],
                    device const float  *k     [[buffer(1)]],
                    device const float  *q     [[buffer(2)]],
                    device const float  *v     [[buffer(3)]],
                    device const float  *decay [[buffer(4)]],
                    device const float  *beta  [[buffer(5)]],
                    device float        *out   [[buffer(6)]],
                    constant gdn_seq_args &a   [[buffer(7)]],
                    uint tg   [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg   [[simdgroup_index_in_threadgroup]],
                    uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float kq[2 * 32 * GDN_SG_MAX_T * GDN_BATCH];
    if (a.head == 128)     gdn_seq_body<4>(S, k, q, v, decay, beta, out, a, tg, lane, sg, n_sg, kq);
    else if (a.head == 64) gdn_seq_body<2>(S, k, q, v, decay, beta, out, a, tg, lane, sg, n_sg, kq);
    else if (a.head == 256) gdn_seq_body<8>(S, k, q, v, decay, beta, out, a, tg, lane, sg, n_sg, kq);
    else                   gdn_seq_body<1>(S, k, q, v, decay, beta, out, a, tg, lane, sg, n_sg, kq);
}

// gdn_seq for head 128: a simdgroup holds 8 state rows, a lane 4 of their
// columns, one threadgroup (32 threads) per 8 rows. The time goes with the
// registers a thread needs, not with loads: 2048 tokens take 4.9 ms with these
// 8 float4, 6.5 with 16, 9.1 with 32, 7.7 with a whole row in each thread.
#define GDN_ROWS 8
// x[i] of row i, summed over the simdgroup; the sum of row lane % R is returned.
// Keep lo and hi: with x[i + h] and x[i] picked inside the sum the compiler
// makes the whole kernel 2.5 times slower (12.2 ms).
template <uint R> static inline float gdn_rowsum(thread float *x, uint lane) {
    float n[R];
    #pragma clang loop unroll(full)
    for (uint h = R / 2; h > 0; h /= 2) {   // the lanes h apart split the rows between them
        const bool up = lane & h;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < h; i++) {
            const float lo = x[i], hi = x[i + h];
            n[i] = (up ? hi : lo) + simd_shuffle_xor(up ? lo : hi, h);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < h; i++) x[i] = n[i];
    }
    float r = x[0];
    #pragma clang loop unroll(full)
    for (uint h = R; h < 32; h *= 2) r += simd_shuffle_xor(r, h);
    return r;
}
#define GDN_AHEAD 4u
kernel void gdn_seq_rows(device float        *S     [[buffer(0)]],
                         device const float  *k     [[buffer(1)]],
                         device const float  *q     [[buffer(2)]],
                         device const float  *v     [[buffer(3)]],
                         device const float  *decay [[buffer(4)]],
                         device const float  *beta  [[buffer(5)]],
                         device float        *out   [[buffer(6)]],
                         constant gdn_seq_args &a   [[buffer(7)]],
                         uint tg   [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint hh = tg / (128 / GDN_ROWS), r0 = tg % (128 / GDN_ROWS) * GDN_ROWS, g = hh % a.n_k;
    const ulong row = (ulong)hh * 128 + r0 + lane % GDN_ROWS;
    device float4 *Mr = (device float4 *)(S + ((ulong)hh * 128 + r0) * 128) + lane;
    float4 m[GDN_ROWS];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < GDN_ROWS; i++) m[i] = Mr[i * 32];
    #pragma clang loop unroll(disable)
    for (uint t0 = 0; t0 < a.T; t0 += GDN_AHEAD) {
        float4 kv[GDN_AHEAD], qv[GDN_AHEAD];
        float dcy[GDN_AHEAD], bt[GDN_AHEAD], vj[GDN_AHEAD];
        #pragma clang loop unroll(full)
        for (uint n = 0; n < GDN_AHEAD; n++) {
            const uint t = min(t0 + n, a.T - 1);
            kv[n] = ((device const float4 *)(k + (ulong)t * a.k_stride + (ulong)g * 128))[lane];
            qv[n] = ((device const float4 *)(q + (ulong)t * a.q_stride + (ulong)g * 128))[lane];
            dcy[n] = decay[(ulong)t * a.d_stride + hh];
            bt[n]  = beta[(ulong)t * a.d_stride + hh];
            vj[n]  = v[(ulong)t * a.v_stride + row];
        }
        #pragma clang loop unroll(full)
        for (uint n = 0; n < GDN_AHEAD; n++) if (t0 + n < a.T) {
            float x[GDN_ROWS];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < GDN_ROWS; i++) { m[i] *= dcy[n]; x[i] = dot(m[i], kv[n]); }
            const float dj = (vj[n] - gdn_rowsum<GDN_ROWS>(x, lane)) * bt[n];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < GDN_ROWS; i++) { m[i] = fma(float4(simd_broadcast(dj, i)), kv[n], m[i]); x[i] = dot(m[i], qv[n]); }
            const float o = gdn_rowsum<GDN_ROWS>(x, lane) * a.scale;
            if (lane < GDN_ROWS) out[(ulong)(t0 + n) * a.o_stride + row] = o;
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < GDN_ROWS; i++) Mr[i * 32] = m[i];
}

// gdn_seq for head 128 and few tokens: 4 state rows a simdgroup, 4 columns a
// lane, so a row is one contiguous load (a whole row in each thread: 72 us for 4
// tokens, this 24). The new state goes to D, which may be S.
kernel void gdn_few(device const float4 *S     [[buffer(0)]],
                    device const float  *k     [[buffer(1)]],
                    device const float  *q     [[buffer(2)]],
                    device const float  *v     [[buffer(3)]],
                    device const float  *decay [[buffer(4)]],
                    device const float  *beta  [[buffer(5)]],
                    device float        *out   [[buffer(6)]],
                    constant gdn_seq_args &a   [[buffer(7)]],
                    device float4       *D     [[buffer(8)]],
                    uint tg   [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint hh = tg / 32, j = (tg % 32) * 4, g = hh % a.n_k;
    const ulong at = ((ulong)hh * 128 + j) * 32 + lane;
    float4 m0 = S[at], m1 = S[at + 32], m2 = S[at + 64], m3 = S[at + 96];
    for (uint t = 0; t < a.T; t++) {
        const float4 kv = ((device const float4 *)(k + (ulong)t * a.k_stride + (ulong)g * 128))[lane];
        const float4 qv = ((device const float4 *)(q + (ulong)t * a.q_stride + (ulong)g * 128))[lane];
        const float dcy = decay[(ulong)t * a.d_stride + hh], bt = beta[(ulong)t * a.d_stride + hh];
        const float4 vv = *(device const float4 *)(v + (ulong)t * a.v_stride + (ulong)hh * 128 + j);
        m0 *= dcy; m1 *= dcy; m2 *= dcy; m3 *= dcy;
        const float4 dj = (vv - simd_sum(float4(dot(m0, kv), dot(m1, kv), dot(m2, kv), dot(m3, kv)))) * bt;
        m0 = fma(float4(dj.x), kv, m0); m1 = fma(float4(dj.y), kv, m1);
        m2 = fma(float4(dj.z), kv, m2); m3 = fma(float4(dj.w), kv, m3);
        const float4 o = simd_sum(float4(dot(m0, qv), dot(m1, qv), dot(m2, qv), dot(m3, qv))) * a.scale;
        if (lane == 0) *(device float4 *)(out + (ulong)t * a.o_stride + (ulong)hh * 128 + j) = o;
    }
    D[at] = m0; D[at + 32] = m1; D[at + 64] = m2; D[at + 96] = m3;
}

// conv1d_step over T tokens: one thread per channel walks the tokens with its
// history in registers (k <= 8, (k-1)*dil <= 32). x and y are [T][...] at
// x_stride / y_stride floats. Same per-step sum order as conv1d_step. The new
// history goes to hnew, which may be hist.
kernel void conv1d_seq(device const float *x    [[buffer(0)]],
                       device const float *w    [[buffer(1)]],
                       device const float *hist [[buffer(2)]],
                       device float       *y    [[buffer(3)]],
                       constant uint      &n_ch [[buffer(4)]],
                       constant uint      &k    [[buffer(5)]],
                       constant uint      &T    [[buffer(6)]],
                       constant uint      &x_stride [[buffer(7)]],
                       constant uint      &y_stride [[buffer(8)]],
                       constant uint      &dil  [[buffer(9)]],
                       device float       *hnew [[buffer(10)]],
                       uint c [[thread_position_in_grid]]) {
    const uint hlen = (k - 1) * dil;
    if (c >= n_ch || k > 8 || k < 1 || hlen > 32) return;
    device const float *wc = w + (ulong)c * k;
    device const float *hc = hist + (ulong)c * hlen;
    float wr[8], hr[32];
    for (uint i = 0; i < k; i++) wr[i] = wc[i];
    for (uint i = 0; i < hlen; i++) hr[i] = hc[i];
    for (uint t = 0; t < T; t++) {
        const float xv = x[(ulong)t * x_stride + c];
        float acc = 0.0f;
        for (uint kk = 0; kk + 1 < k; kk++) acc += wr[kk] * hr[hlen - (k - 1 - kk) * dil];
        acc += wr[k - 1] * xv;
        for (uint i = 0; i + 1 < hlen; i++) hr[i] = hr[i + 1];
        if (hlen > 0) hr[hlen - 1] = xv;
        y[(ulong)t * y_stride + c] = acc;
    }
    for (uint i = 0; i < hlen; i++) hnew[(ulong)c * hlen + i] = hr[i];
}

// Parallel 2D causal conv1d (k=4, dil=1) + fused SiLU for prefill tiles (32 tokens/thread).
// Reads hist read-only (no race); conv1d_hist_save writes the final 3 rows to hnew afterwards.
kernel void conv1d_silu_par(device const float *x    [[buffer(0)]],
                            device const float4 *w   [[buffer(1)]],
                            device const float *hist [[buffer(2)]],
                            device float       *y    [[buffer(3)]],
                            constant uint      &n_ch [[buffer(4)]],
                            constant uint      &T    [[buffer(5)]],
                            constant uint      &x_stride [[buffer(6)]],
                            constant uint      &y_stride [[buffer(7)]],
                            uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, t0 = g.y * 32;
    if (c >= n_ch || t0 >= T) return;
    const uint t1 = min(t0 + 32, T);
    const float4 wc = w[c];
    device const float *hc = hist + (ulong)c * 3;
    float h0 = t0 >= 3 ? x[(ulong)(t0 - 3) * x_stride + c] : hc[t0];
    float h1 = t0 >= 2 ? x[(ulong)(t0 - 2) * x_stride + c] : hc[t0 + 1];
    float h2 = t0 >= 1 ? x[(ulong)(t0 - 1) * x_stride + c] : hc[t0 + 2];
    for (uint t = t0; t < t1; t++) {
        const float xv = x[(ulong)t * x_stride + c];
        const float acc = fma(wc.w, xv, fma(wc.z, h2, fma(wc.y, h1, wc.x * h0)));
        y[(ulong)t * y_stride + c] = acc / (1.0f + exp(-acc));
        h0 = h1; h1 = h2; h2 = xv;
    }
}

kernel void conv1d_hist_save(device const float *x    [[buffer(0)]],
                             device float       *hnew [[buffer(1)]],
                             constant uint      &n_ch [[buffer(2)]],
                             constant uint      &T    [[buffer(3)]],
                             constant uint      &x_stride [[buffer(4)]],
                             uint c [[thread_position_in_grid]]) {
    if (c >= n_ch) return;
    device float *hc = hnew + (ulong)c * 3;
    hc[0] = x[(ulong)(T - 3) * x_stride + c];
    hc[1] = x[(ulong)(T - 2) * x_stride + c];
    hc[2] = x[(ulong)(T - 1) * x_stride + c];
}

// ---- prefill tiles: per-token small ops over T tokens (grid.y = token) -----
// Same math as the single-token kernels; t indexes rows at the given strides.
kernel void t_grms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                   device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                   constant float &eps [[buffer(4)]], constant uint &hc [[buffer(5)]],
                   constant uint &pad [[buffer(6)]],   // spare floats after each output row
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg.x, t = tg.y;
    device const float *xs = x + ((ulong)t * hc + s) * n;
    device float *ys = y + ((ulong)t * hc + s) * n + (ulong)t * pad;
    device const float *ws = w + (ulong)s * n;
    float sum = 0.0f;
    for (uint i = lane; i < n; i += 32) sum += xs[i] * xs[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(n) + eps);
    for (uint i = lane; i < n; i += 32) ys[i] = xs[i] * scale * ws[i];
}

kernel void t_scale_silu(device float *x [[buffer(0)]], constant float &s [[buffer(1)]],
                         constant uint &n [[buffer(2)]], constant uint &stride [[buffer(3)]],
                         uint2 g [[thread_position_in_grid]]) {
    if (g.x >= n) return;
    device float *p = x + (ulong)g.y * stride + g.x;
    const float v = *p * s;
    *p = v / (1.0f + exp(-v));
}

// float4-vectorized HC mix (grid.x = ceil((n/4)/256), grid.y = T; n, pad, ms all % 4 == 0)
kernel void t_hcmix(device const float4 *xn [[buffer(0)]], device const float4 *gate [[buffer(1)]],
                    device float4 *mixed [[buffer(2)]], constant uint &n [[buffer(3)]],
                    constant uint &hc [[buffer(4)]], constant uint &pad [[buffer(5)]],   // after each xn row
                    constant uint &ms [[buffer(6)]],    // floats from one mixed row to the next
                    uint2 g [[thread_position_in_grid]]) {
    const uint n4 = n / 4, j4 = g.x, t = g.y;
    if (j4 >= n4) return;
    const ulong base = (ulong)t * hc * n4 + j4;
    const ulong xpad = (ulong)t * (pad / 4);
    float4 acc = 0.0f;
    for (uint s = 0; s < hc; s++) {
        const ulong i = base + (ulong)s * n4;
        acc += xn[i + xpad] / (1.0f + exp(-gate[i]));
    }
    mixed[(ulong)t * (ms / 4) + j4] = acc * (1.0f / float(hc));
}

// ssm_gates + gdn_params: ba [T][2 n_v] -> decay, beta [T][n_v]
kernel void t_ssm_gates(device const float *ba [[buffer(0)]], device const float *dt [[buffer(1)]],
                        device const float *a [[buffer(2)]], device float *decay [[buffer(3)]],
                        device float *beta [[buffer(4)]], constant uint &n_v [[buffer(5)]],
                        uint2 g [[thread_position_in_grid]]) {
    const uint hh = g.x, t = g.y;
    if (hh >= n_v) return;
    device const float *b = ba + (ulong)t * 2 * n_v;
    beta[(ulong)t * n_v + hh] = 1.0f / (1.0f + exp(-b[hh]));
    const float x = b[n_v + hh] + dt[hh];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    decay[(ulong)t * n_v + hh] = exp(a[hh] * sp);
}

// in-place l2norm of `rows` head-size rows at the start of each token's row
kernel void t_l2norm(device float *x [[buffer(0)]], constant uint &n [[buffer(1)]],
                     constant float &eps [[buffer(2)]], constant uint &stride [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    device float4 *x4 = (device float4 *)(x + (ulong)tg.y * stride + (ulong)tg.x * n);
    if (n == 128) {
        const float4 v = x4[lane];
        const float s = 1.0f / sqrt(simd_sum(dot(v, v)) + eps);
        x4[lane] = v * s;
        return;
    }
    float sum = 0.0f;
    for (uint i = lane; i < n / 4; i += 32) { const float4 v = x4[i]; sum += dot(v, v); }
    sum = simd_sum(sum);
    const float s = 1.0f / sqrt(sum + eps);
    for (uint i = lane; i < n / 4; i += 32) x4[i] = x4[i] * s;
}

// Fused rmsnorm_w(head=128) + t_mulsig for prefill SSM post-GDN (saves B->tmp round-trip)
kernel void t_rms_mulsig(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                         device const float *z [[buffer(2)]], device float4 *y [[buffer(3)]],
                         constant uint &nv [[buffer(4)]], constant uint &z_stride [[buffer(5)]],
                         constant float &eps [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint hh = tg.x, t = tg.y;
    const ulong off = ((ulong)t * nv + hh) * 32 + lane;
    const float4 v = x[off];
    const float scale = 1.0f / sqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + eps);
    const float4 zv = ((device const float4 *)(z + (ulong)t * z_stride + (ulong)hh * 128))[lane];
    y[off] = (v * scale * w[lane]) / (1.0f + exp(-zv));
}

kernel void t_mulsig(device const float *x [[buffer(0)]], device const float *z [[buffer(1)]],
                     device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                     constant uint &z_stride [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= n) return;
    const ulong i = (ulong)g.y * n + g.x;
    y[i] = x[i] / (1.0f + exp(-z[(ulong)g.y * z_stride + g.x]));
}

// float4-vectorized HC residual combine: reads block[t, j4] once and updates all hc streams (grid x = n/4)
kernel void t_hccomb(device float4 *res [[buffer(0)]], device const float4 *block [[buffer(1)]],
                     device const float *inject [[buffer(2)]], constant uint &n [[buffer(3)]],
                     constant uint &hc [[buffer(4)]], constant uint &inj_stride [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
    const uint n4 = n / 4, j4 = g.x, t = g.y;
    if (j4 >= n4) return;
    const float4 b = block[(ulong)t * n4 + j4];
    const float inv_hc = 1.0f / float(hc);
    const ulong rbase = (ulong)t * hc * n4 + j4;
    const ulong ibase = (ulong)t * inj_stride;
    for (uint s = 0; s < hc; s++) {
        const float w = 2.0f / (1.0f + exp(-inject[ibase + s] * inv_hc));
        res[rbase + (ulong)s * n4] = fma(b, float4(w), res[rbase + (ulong)s * n4]);
    }
}

// router_topk, one threadgroup per token
kernel void t_router_topk(device const float *logits   [[buffer(0)]],
                          device uint        *idx_out  [[buffer(1)]],
                          device float       *prob_out [[buffer(2)]],
                          constant uint      &n_expert [[buffer(3)]],
                          constant uint      &n_used   [[buffer(4)]],
                          uint t    [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    const uint per = n_expert / 32;
    if (per > ROUTER_MAX_PER_LANE || n_used > 8) return;
    device const float *lg = logits + (ulong)t * n_expert;
    float vals[ROUTER_MAX_PER_LANE];
    bool used[ROUTER_MAX_PER_LANE];
    for (uint i = 0; i < per; i++) { vals[i] = lg[lane + i * 32]; used[i] = false; }
    float sel_val[8];
    uint  sel_idx[8];
    for (uint r = 0; r < n_used; r++) {
        float local = -INFINITY;
        for (uint i = 0; i < per; i++) if (!used[i]) local = max(local, vals[i]);
        const float mx = simd_max(local);
        uint local_idx = 0xFFFFFFFFu;
        for (uint i = 0; i < per; i++) {
            if (!used[i] && vals[i] == mx) local_idx = min(local_idx, lane + i * 32);
        }
        const uint best = simd_min(local_idx);
        for (uint i = 0; i < per; i++) if (lane + i * 32 == best) used[i] = true;
        sel_idx[r] = best;
        sel_val[r] = mx;
    }
    if (lane == 0) {
        float mx = -INFINITY;
        for (uint r = 0; r < n_used; r++) mx = max(mx, sel_val[r]);
        float sum = 0.0f;
        for (uint r = 0; r < n_used; r++) sum += exp(sel_val[r] - mx);
        for (uint r = 0; r < n_used; r++) {
            idx_out[(ulong)t * n_used + r]  = sel_idx[r];
            prob_out[(ulong)t * n_used + r] = exp(sel_val[r] - mx) / sum;
        }
    }
}

// t_router_topk for 256 experts with the values in registers that are never
// indexed at run time: 5 us for 4 tokens instead of 39. Same bits out.
kernel void t_router_topk8(device const float *logits   [[buffer(0)]], device uint *idx_out [[buffer(1)]], device float *prob_out [[buffer(2)]],
                           constant uint &n_expert [[buffer(3)]], constant uint &n_used [[buffer(4)]],
                           uint t [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    device const float *lg = logits + (ulong)t * n_expert + lane;
    float4 a = float4(lg[0], lg[32], lg[64], lg[96]), b = float4(lg[128], lg[160], lg[192], lg[224]);
    const uint4 ia = uint4(0, 32, 64, 96) + lane, ib = uint4(128, 160, 192, 224) + lane;
    float top = 0.0f, mine = 0.0f, sum = 0.0f;   // lane r keeps round r's value
    uint id = 0;
    for (uint r = 0; r < n_used; r++) {
        const float4 m2 = max(a, b);
        const float mx = simd_max(max(max(m2.x, m2.y), max(m2.z, m2.w)));
        const uint4 c2 = min(select(uint4(0xffffffffu), ia, a == mx), select(uint4(0xffffffffu), ib, b == mx));
        const uint best = simd_min(min(min(c2.x, c2.y), min(c2.z, c2.w)));
        a = select(a, float4(-INFINITY), ia == best); b = select(b, float4(-INFINITY), ib == best);
        if (r == 0) top = mx;
        sum += exp(mx - top);
        if (lane == r) { mine = mx; id = best; }
    }
    if (lane < n_used) { idx_out[(ulong)t * n_used + lane] = id; prob_out[(ulong)t * n_used + lane] = exp(mine - top) / sum; }
}

// FFN combine for T tokens (float4 vectorized, grid x = n/4)
kernel void t_ffn_comb(device float4 *res [[buffer(0)]], device const float4 *out [[buffer(1)]],
                       device const uint *inv [[buffer(2)]], device const float *prob [[buffer(3)]],
                       device const float4 *sd [[buffer(4)]], device const float *preg [[buffer(5)]],
                       device const float *inject [[buffer(6)]], constant uint &n [[buffer(7)]],
                       constant uint &hc [[buffer(8)]], constant uint &k [[buffer(9)]],
                       constant uint &inj_stride [[buffer(10)]],
                       uint2 g [[thread_position_in_grid]]) {
    const uint n4 = n / 4, j4 = g.x, t = g.y;
    if (j4 >= n4) return;
    float4 m = 0.0f;
    for (uint r = 0; r < k; r++) m = fma(float4(prob[(ulong)t * k + r]), out[(ulong)inv[(ulong)t * k + r] * n4 + j4], m);
    const float gt = 1.0f / (1.0f + exp(-preg[t]));
    m = fma(sd[(ulong)t * n4 + j4], float4(gt), m);
    const float inv_hc = 1.0f / float(hc);
    const ulong rbase = (ulong)t * hc * n4 + j4;
    const ulong ibase = (ulong)t * inj_stride;
    for (uint s = 0; s < hc; s++) {
        const float w = 2.0f / (1.0f + exp(-inject[ibase + s] * inv_hc));
        res[rbase + (ulong)s * n4] = fma(m, float4(w), res[rbase + (ulong)s * n4]);
    }
}

// ---- prefill tiles: attention pieces over T tokens -----------------------
kernel void t_q_gate_norm(device const float *qfull [[buffer(0)]], device const float *w [[buffer(1)]],
                          device float *qn [[buffer(2)]], device float *gatev [[buffer(3)]],
                          constant uint &hd [[buffer(4)]], constant float &eps [[buffer(5)]],
                          constant uint &nh [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const ulong row = (ulong)tg.y * nh + tg.x;
    device const float *xh = qfull + row * 2 * hd;
    device float *qh = qn + row * hd;
    device float *gh = gatev + row * hd;
    float sum = 0.0f;
    for (uint i = lane; i < hd; i += 32) sum += xh[i] * xh[i];
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(hd) + eps);
    for (uint i = lane; i < hd; i += 32) {
        qh[i] = xh[i] * scale * w[i];
        gh[i] = xh[hd + i];
    }
}

// rope over [T][nh][head_dim], token t at position pos0 + t
kernel void t_rope_neox(device float *x [[buffer(0)]], constant uint &head_dim [[buffer(1)]],
                        constant uint &n_rot [[buffer(2)]], constant uint &pos0 [[buffer(3)]],
                        constant float &freq_base [[buffer(4)]], constant uint &nh [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint hrot = n_rot / 2;
    const uint pos = pos0 + tg.y;
    device float *xh = x + ((ulong)tg.y * nh + tg.x) * head_dim;
    for (uint p = lane; p < hrot; p += 32) {
        const float theta = (float)pos * pow(freq_base, -2.0f * (float)p / (float)n_rot);
        const float c = cos(theta), s = sin(theta);
        const float x0 = xh[p], x1 = xh[p + hrot];
        xh[p]        = x0 * c - x1 * s;
        xh[p + hrot] = x0 * s + x1 * c;
    }
}

// The same for prompts with pictures: a token has a time, a row and a column, taken in turn by the pairs.
kernel void t_rope_neox3(device float *x [[buffer(0)]], constant uint &head_dim [[buffer(1)]],
                        constant uint &n_rot [[buffer(2)]], device const uint4 *place [[buffer(3)]],
                        constant float &freq_base [[buffer(4)]], constant uint &nh [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint hrot = n_rot / 2;
    const uint4 at = place[tg.y];
    device float *xh = x + ((ulong)tg.y * nh + tg.x) * head_dim;
    for (uint p = lane; p < hrot; p += 32) {
        const float theta = (float)at[p % 3] * pow(freq_base, -2.0f * (float)p / (float)n_rot);
        const float c = cos(theta), s = sin(theta);
        const float x0 = xh[p], x1 = xh[p + hrot];
        xh[p]        = x0 * c - x1 * s;
        xh[p + hrot] = x0 * s + x1 * c;
    }
}

// attn_sel with every key 0..pos0+t selected (causal), one threadgroup per
// (head, token). Same summation structure as attn_sel.
kernel void t_attn_causal(device const float *q   [[buffer(0)]],
                          device const float *k   [[buffer(1)]],
                          device const float *v   [[buffer(2)]],
                          constant uint      &pos0    [[buffer(3)]],
                          device float       *out     [[buffer(5)]],
                          constant uint      &hd      [[buffer(6)]],
                          constant uint      &kv_dim  [[buffer(7)]],
                          constant uint      &nkv     [[buffer(8)]],
                          constant uint      &nh      [[buffer(9)]],
                          constant float     &scale   [[buffer(10)]],
                          uint2 tg  [[threadgroup_position_in_grid]],
                          uint tid  [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]],
                          uint nw   [[simdgroups_per_threadgroup]]) {
    threadgroup float scores[ATTN_MAX_SEL];
    threadgroup float red[32 * ATTN_MAX_WARPS];
    threadgroup float total;
    const uint hh = tg.x, t = tg.y;
    const uint n_sel = pos0 + t + 1;
    if (n_sel > ATTN_MAX_SEL || nw > ATTN_MAX_WARPS) return;
    const uint stride = nw * 32;
    const uint kvh = hh * nkv / nh;
    device const float *qh = q + ((ulong)t * nh + hh) * hd;
    for (uint i = warp; i < n_sel; i += nw) {
        device const float *ki = k + (ulong)i * kv_dim + (ulong)kvh * hd;
        float acc = 0.0f;
        for (uint d = lane; d < hd; d += 32) acc += qh[d] * ki[d];
        acc = simd_sum(acc) * scale;
        if (lane == 0) scores[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint i = tid; i < n_sel; i += stride) mx = max(mx, scores[i]);
    mx = simd_max(mx);
    if (lane == 0) red[warp] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = red[0];
        for (uint w = 1; w < nw; w++) m = max(m, red[w]);
        red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    float s = 0.0f;
    for (uint i = tid; i < n_sel; i += stride) { scores[i] = exp(scores[i] - mx); s += scores[i]; }
    s = simd_sum(s);
    if (lane == 0) red[warp] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tt = 0.0f;
        for (uint w = 0; w < nw; w++) tt += red[w];
        total = tt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_sel; i += stride) scores[i] /= total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *oh = out + ((ulong)t * nh + hh) * hd;
    for (uint d0 = 0; d0 < hd; d0 += 32) {
        const uint d = d0 + lane;
        float acc = 0.0f;
        if (d < hd) {
            for (uint i = warp; i < n_sel; i += nw) acc += scores[i] * v[(ulong)i * kv_dim + (ulong)kvh * hd + d];
        }
        red[warp * 32 + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0 && d < hd) {
            float tt = 0.0f;
            for (uint w = 0; w < nw; w++) tt += red[w * 32 + lane];
            oh[d] = tt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- QSA key selection on the GPU ----
// Past top_k keys the indexer keeps, per token, the n_top best pooled blocks of
// `ratio` keys plus the unfinished block the token is in. Three kernels, for a
// tile of T tokens or one decode token (T = 1): pool the raw indexer keys of
// finished blocks, score every block against the token's indexer queries, and
// take the exact top n_top (score descending, index ascending on ties, as the
// reference does), written in ascending block order.
struct sel_args { uint pos0, ratio, n_top, stride, nh; };

// One finished block per threadgroup: mean of its raw keys, rmsnorm, rope at
// its first position. Rows before pos0 come from prev (the host's copy).
kernel void t_idx_pool(device const float *raw [[buffer(0)]], device const float *prev [[buffer(1)]],
                       device const float *w [[buffer(2)]], device float *pool [[buffer(3)]],
                       constant sel_args &a [[buffer(4)]], constant uint &n_rot [[buffer(5)]],
                       constant float &freq_base [[buffer(6)]], constant float &eps [[buffer(7)]],
                       uint bi [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b0 = a.pos0 / a.ratio, block = b0 + bi, first = block * a.ratio;
    float x[4];
    for (uint j = 0; j < 4; j++) {
        x[j] = 0.0f;
        for (uint i = 0; i < a.ratio; i++) {
            const uint p = first + i, d = lane + j * 32;
            x[j] += p >= a.pos0 ? raw[(p - a.pos0) * 128 + d] : prev[(p - b0 * a.ratio) * 128 + d];
        }
        x[j] *= 1.0f / (float)a.ratio;
    }
    const float ss = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    const float g = 1.0f / sqrt(ss / 128.0f + eps);
    for (uint j = 0; j < 4; j++) x[j] = x[j] * g * w[lane + j * 32];
    const uint hrot = n_rot / 2;   // <= 32: the pair (p, p + hrot) needs hrot == 32
    const float theta = (float)first * pow(freq_base, -2.0f * (float)lane / (float)n_rot);
    if (hrot == 32) {
        const float c = cos(theta), s = sin(theta), x0 = x[0], x1 = x[1];
        x[0] = x0 * c - x1 * s;
        x[1] = x0 * s + x1 * c;
    }
    for (uint j = 0; j < 4; j++) pool[block * 128 + lane + j * 32] = x[j];
}

// The same for prompts with pictures (see t_rope_neox3).
kernel void t_idx_pool3(device const float *raw [[buffer(0)]], device const float *prev [[buffer(1)]],
                       device const float *w [[buffer(2)]], device float *pool [[buffer(3)]],
                       constant sel_args &a [[buffer(4)]], constant uint &n_rot [[buffer(5)]],
                       constant float &freq_base [[buffer(6)]], constant float &eps [[buffer(7)]],
                       device const uint4 *place [[buffer(8)]],
                       uint bi [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b0 = a.pos0 / a.ratio, block = b0 + bi, first = block * a.ratio;
    float x[4];
    for (uint j = 0; j < 4; j++) {
        x[j] = 0.0f;
        for (uint i = 0; i < a.ratio; i++) {
            const uint p = first + i, d = lane + j * 32;
            x[j] += p >= a.pos0 ? raw[(p - a.pos0) * 128 + d] : prev[(p - b0 * a.ratio) * 128 + d];
        }
        x[j] *= 1.0f / (float)a.ratio;
    }
    const float ss = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    const float g = 1.0f / sqrt(ss / 128.0f + eps);
    for (uint j = 0; j < 4; j++) x[j] = x[j] * g * w[lane + j * 32];
    const uint hrot = n_rot / 2;   // <= 32: the pair (p, p + hrot) needs hrot == 32
    const float theta = (float)place[first][lane % 3] * pow(freq_base, -2.0f * (float)lane / (float)n_rot);
    if (hrot == 32) {
        const float c = cos(theta), s = sin(theta), x0 = x[0], x1 = x[1];
        x[0] = x0 * c - x1 * s;
        x[1] = x0 * s + x1 * c;
    }
    for (uint j = 0; j < 4; j++) pool[block * 128 + lane + j * 32] = x[j];
}

// score[t][p] = sum over the 4 indexer heads of max(q . pool, 0) / sqrt(128).
// 64 blocks per threadgroup of 256.
kernel void t_idx_score(device const float *q [[buffer(0)]], device const float4 *pool [[buffer(1)]],
                        device float *score [[buffer(2)]], constant sel_args &a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint warp [[simdgroup_index_in_threadgroup]]) {
    const uint t = tg.y, n_pool = (a.pos0 + t) / a.ratio;
    device const float4 *qt = (device const float4 *)(q + (ulong)t * 4 * 128);
    const float4 q0 = qt[lane], q1 = qt[32 + lane], q2 = qt[64 + lane], q3 = qt[96 + lane];
    for (uint i = 0; i < 8; i++) {
        const uint p = tg.x * 64 + warp * 8 + i;
        if (p >= n_pool) break;
        const float4 x = pool[p * 32 + lane];
        const float4 d = max(simd_sum(float4(dot(q0, x), dot(q1, x), dot(q2, x), dot(q3, x))), 0.0f);
        // + 0 turns a -0 into +0: the selection compares bit patterns
        if (lane == 0) score[(ulong)t * a.stride + p] = (d.x + d.y + d.z + d.w) * (1.0f / sqrt(128.0f)) + 0.0f;
    }
}

// t_idx_score as a matrix product: 64 blocks x 16 tokens (64 query heads) per
// threadgroup of 128, so a block's key is read once per 16 tokens. fp32: the
// scores decide which keys are kept.
kernel void t_idx_score_mm(device const float4 *q [[buffer(0)]], device const float4 *pool [[buffer(1)]],
                           device float *score [[buffer(2)]], constant sel_args &a [[buffer(3)]],
                           constant uint &T [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 ps[64][9], qs[64][9];
    const uint p0 = tg.x * 64, t0 = tg.y * 16;
    const uint np = (a.pos0 + min(T, t0 + 16) - 1) / a.ratio;   // blocks of the last token here
    if (p0 >= np) return;
    const uint pr = (tid % 16) * 4, qr = (tid / 16) * 8;        // 4 blocks x 2 tokens per thread
    const uint row = tid / 2, hf = (tid & 1) * 4;
    const bool pon = p0 + row < np, qon = t0 + row / 4 < T;
    float4 acc[8];
    for (uint j = 0; j < 8; j++) acc[j] = 0.0f;
    for (uint k = 0; k < 32; k += 8) {   // 32 of the 128 dims per step
        for (uint i = 0; i < 4; i++) {
            ps[row][hf + i] = pon ? pool[(ulong)(p0 + row) * 32 + k + hf + i] : float4(0.0f);
            qs[row][hf + i] = qon ? q[(ulong)(t0 * 4 + row) * 32 + k + hf + i] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 8; kk++) {
            const float4 w0 = ps[pr][kk], w1 = ps[pr + 1][kk], w2 = ps[pr + 2][kk], w3 = ps[pr + 3][kk];
            for (uint j = 0; j < 8; j++) {
                const float4 x = qs[qr + j][kk];
                acc[j] += float4(dot(w0, x), dot(w1, x), dot(w2, x), dot(w3, x));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 2; j++) {
        const uint t = t0 + qr / 4 + j;
        if (t >= T) break;
        const uint n_pool = (a.pos0 + t) / a.ratio;
        const float4 d = max(acc[4 * j], 0.0f) + max(acc[4 * j + 1], 0.0f) + max(acc[4 * j + 2], 0.0f) + max(acc[4 * j + 3], 0.0f);
        for (uint i = 0; i < 4; i++)
            if (p0 + pr + i < n_pool) score[(ulong)t * a.stride + p0 + pr + i] = d[i] * (1.0f / sqrt(128.0f)) + 0.0f;
    }
}

// Scores are >= 0, so their bit patterns order like the values: bisect for the
// n_top-th largest pattern, then take everything above it and the first of the
// ties. One threadgroup per token, each thread a contiguous run of blocks.
kernel void t_idx_select(device const uint *score [[buffer(0)]], device uint *blk [[buffer(1)]],
                         constant sel_args &a [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint warp [[simdgroup_index_in_threadgroup]], uint nw [[simdgroups_per_threadgroup]]) {
    threadgroup uint red[8];
    threadgroup uint cnt[256];
    if (nw != 8) return;
    const uint n_pool = (a.pos0 + t) / a.ratio, n_top = min(a.n_top, n_pool);
    const uint run = (n_pool + 255) / 256;
    const uint p0 = min(tid * run, n_pool), p1 = min(p0 + run, n_pool);
    device const uint *sc = score + (ulong)t * a.stride;
    uint lo = 0, hi = 0x7f800001u;
    for (uint it = 0; it < 31; it++) {
        const uint mid = lo + (hi - lo) / 2;
        uint c = 0;
        for (uint p = p0; p < p1; p++) c += sc[p] >= mid ? 1 : 0;
        c = simd_sum(c);
        if (lane == 0) red[warp] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0;
        for (uint w = 0; w < 8; w++) tot += red[w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tot >= n_top) lo = mid; else hi = mid;
    }
    uint gt = 0, eq = 0;
    for (uint p = p0; p < p1; p++) { gt += sc[p] > lo ? 1 : 0; eq += sc[p] == lo ? 1 : 0; }
    const uint g1 = simd_sum(gt);
    if (lane == 0) red[warp] = g1;
    cnt[tid] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gtot = 0, before = 0;
    for (uint w = 0; w < 8; w++) gtot += red[w];
    for (uint i = 0; i < tid; i++) before += cnt[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint need = n_top - gtot;                          // ties to take, lowest index first
    uint take = need > before ? min(need - before, eq) : 0;
    cnt[tid] = gt + take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = 0;
    for (uint i = 0; i < tid; i++) o += cnt[i];
    device uint *bt = blk + (ulong)t * a.n_top;
    for (uint p = p0; p < p1; p++) {
        if (sc[p] > lo) bt[o++] = p;
        else if (sc[p] == lo && take > 0) { bt[o++] = p; take--; }
    }
}

// t_idx_select with the same output, reading each score about once instead of
// 32 times. A sample gives a cutoff that keeps the n_top best and a margin;
// the blocks above it go to threadgroup memory in block order, and the exact
// selection runs there. A sample that misjudges falls back to every score.
#define SEL_KEEP 2048
// Sums over a group of 256: every thread's v before this one, and all of them.
static inline uint sel_before(uint v, threadgroup uint *red, uint lane, uint warp, thread uint &all) {
    const uint b = simd_prefix_exclusive_sum(v);
    if (lane == 31) red[warp] = b + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = b;
    all = 0;
    for (uint w = 0; w < 8; w++) { o += w < warp ? red[w] : 0; all += red[w]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return o;
}
// The largest v with count(x >= v) >= rank, 8 ways a step. COUNT(m0, m1) adds up in c0 and c1 how
// many of the thread's x reach each of the 8 values. count(x >= lo) >= rank > count(x >= hi) holds throughout.
#define SEL_SEARCH(LO, RANK, STEPS, COUNT) { \
    uint hi_ = 0x7f800001u; \
    for (uint it_ = 0; it_ < STEPS; it_++) { \
        const uint s_ = (hi_ - LO + 7) / 8; \
        const uint4 m0 = LO + s_ * uint4(1, 2, 3, 4), m1 = LO + s_ * uint4(5, 6, 7, 8); \
        uint4 c0 = 0, c1 = 0; \
        COUNT \
        c0 = simd_sum(c0); c1 = simd_sum(c1); \
        if (lane == 0) { red4[warp * 2] = c0; red4[warp * 2 + 1] = c1; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        c0 = 0; c1 = 0; \
        for (uint w = 0; w < 8; w++) { c0 += red4[w * 2]; c1 += red4[w * 2 + 1]; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint4 y0 = select(uint4(0), uint4(1), c0 >= (RANK)), y1 = select(uint4(0), uint4(1), c1 >= (RANK)); \
        LO += s_ * (y0.x + y0.y + y0.z + y0.w + y1.x + y1.y + y1.z + y1.w); \
        hi_ = min(hi_, LO + s_); \
    } }
#define SEL_ADD(V) { const uint v_ = V; c0 += select(uint4(0), uint4(1), v_ >= m0); c1 += select(uint4(0), uint4(1), v_ >= m1); }
// 8 rows of 32 neighbouring scores at once, a lane one of each: a load for each lane from
// a place of its own, or one load after the other, is mostly waiting. 0 past the last block.
#define SEL_ROWS 8
static inline void sel_load(device const uint *sc, uint p, uint n, thread uint *x) {   // p: the lane's score in the first row
    for (uint j = 0; j < SEL_ROWS; j++) x[j] = sc[min(p + j * 32, n - 1)];
    for (uint j = 0; j < SEL_ROWS; j++) x[j] = p + j * 32 < n ? x[j] : 0;
}
static inline uint sel_mask(bool on) { return (uint)(ulong)(simd_vote::vote_t)simd_ballot(on); }
kernel void t_idx_select_few(device const uint *score [[buffer(0)]], device uint *blk [[buffer(1)]],
                             constant sel_args &a [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint warp [[simdgroup_index_in_threadgroup]], uint nw [[simdgroups_per_threadgroup]]) {
    threadgroup uint red[8], val[SEL_KEEP], idx[SEL_KEEP];
    threadgroup uint4 red4[16];
    if (nw != 8) return;
    const uint n_pool = (a.pos0 + t) / a.ratio, n_top = min(a.n_top, n_pool);
    device const uint *sc = score + (ulong)t * a.stride;
    device uint *bt = blk + (ulong)t * a.n_top;
    const uint step = (n_pool + SEL_KEEP - 1) / SEL_KEEP;
    uint cut = 0;
    if (step > 1) {
        const uint ns = n_pool / step, want = n_top / step;
        uint x[SEL_KEEP / 256];
        for (uint i = 0; i < SEL_KEEP / 256; i++) x[i] = sc[min(tid + i * 256, ns - 1) * step];
        const uint rank = min(ns, want + 4 * (uint)sqrt((float)want) + 4);
        SEL_SEARCH(cut, rank, 6, for (uint i = 0; i < SEL_KEEP / 256; i++) if (tid + i * 256 < ns) SEL_ADD(x[i]))
    }
    // a run of rows for each simdgroup
    const uint run = (n_pool + SEL_ROWS * 256 - 1) / (SEL_ROWS * 256) * (SEL_ROWS * 32);
    const uint p0 = min(warp * run, n_pool), p1 = min(p0 + run, n_pool);
    uint x[SEL_ROWS], c = 0, n, o = 0;
    for (uint p = p0; p < p1; p += SEL_ROWS * 32) {
        sel_load(sc, p + lane, p1, x);
        for (uint j = 0; j < SEL_ROWS; j++) c += x[j] >= cut && p + lane + j * 32 < p1 ? 1 : 0;
    }
    c = simd_sum(c);
    if (lane == 0) red[warp] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n = 0;
    for (uint w = 0; w < 8; w++) { o += w < warp ? red[w] : 0; n += red[w]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool few = n >= n_top && n <= SEL_KEEP;
    uint lo = 0;
    if (few) {
        for (uint p = p0; p < p1; p += SEL_ROWS * 32) {
            sel_load(sc, p + lane, p1, x);
            for (uint j = 0; j < SEL_ROWS; j++) {
                const bool on = x[j] >= cut && p + lane + j * 32 < p1;
                const uint m = sel_mask(on), at = o + popcount(m & ((1u << lane) - 1));
                if (on) { val[at] = x[j]; idx[at] = p + lane + j * 32; }
                o += popcount(m);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        SEL_SEARCH(lo, n_top, 11, for (uint i = tid; i < n; i += 256) SEL_ADD(val[i]))
    } else {
        SEL_SEARCH(lo, n_top, 11, for (uint p = p0; p < p1; p += SEL_ROWS * 32) {
            sel_load(sc, p + lane, p1, x);
            for (uint j = 0; j < SEL_ROWS; j++) if (p + lane + j * 32 < p1) SEL_ADD(x[j])
        })
    }
    // the ones above lo, and of those equal to it the first ones
    uint gt = 0, eq = 0, gtot, etot;
    if (few) {
        const uint r = (n + 255) / 256, q0 = min(tid * r, n), q1 = min(q0 + r, n);
        for (uint q = q0; q < q1; q++) { gt += val[q] > lo ? 1 : 0; eq += val[q] == lo ? 1 : 0; }
        const uint gb = sel_before(gt, red, lane, warp, gtot), eb = sel_before(eq, red, lane, warp, etot);
        const uint need = n_top - gtot;
        uint take = need > eb ? min(need - eb, eq) : 0;
        o = gb + min(eb, need);
        for (uint q = q0; q < q1; q++) {
            if (val[q] > lo) bt[o++] = idx[q];
            else if (val[q] == lo && take > 0) { bt[o++] = idx[q]; take--; }
        }
    } else {
        for (uint p = p0; p < p1; p += SEL_ROWS * 32) {
            sel_load(sc, p + lane, p1, x);
            for (uint j = 0; j < SEL_ROWS; j++) if (p + lane + j * 32 < p1) { gt += x[j] > lo ? 1 : 0; eq += x[j] == lo ? 1 : 0; }
        }
        gt = simd_sum(gt); eq = simd_sum(eq);
        if (lane == 0) { red4[warp].x = gt; red4[warp].y = eq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gb = 0, eb = 0;
        gtot = 0;
        for (uint w = 0; w < 8; w++) { gtot += red4[w].x; if (w < warp) { gb += red4[w].x; eb += red4[w].y; } }
        const uint need = n_top - gtot;
        o = gb + min(eb, need);
        for (uint p = p0; p < p1; p += SEL_ROWS * 32) {
            sel_load(sc, p + lane, p1, x);
            for (uint j = 0; j < SEL_ROWS; j++) {
                const uint me = p + lane + j * 32;
                const uint e = sel_mask(me < p1 && x[j] == lo);
                const bool on = me < p1 && (x[j] > lo || (x[j] == lo && eb + popcount(e & ((1u << lane) - 1)) < need));
                const uint m = sel_mask(on);
                if (on) bt[o + popcount(m & ((1u << lane) - 1))] = me;
                o += popcount(m);
                eb += popcount(e);
            }
        }
    }
}

// The i-th selected key of the token at pos, given its block list.
static inline uint sel_key(device const uint *bt, uint i, uint pos, uint ratio, uint n_top_max) {
    const uint n_pool = pos / ratio, n_top = min(n_top_max, n_pool);
    return i < n_top * ratio ? bt[i / ratio] * ratio + i % ratio : n_pool * ratio + (i - n_top * ratio);
}

// Block list -> key list, for the decode attention (attn_sel).
kernel void t_sel_expand(device const uint *blk [[buffer(0)]], device uint *sel [[buffer(1)]],
                         constant sel_args &a [[buffer(2)]], constant uint &n_sel [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < n_sel) sel[i] = sel_key(blk, i, a.pos0, a.ratio, a.n_top);
}

// Flash-style causal attention for the tile path. One threadgroup handles one
// token and one KV head; its eight warps are the eight query heads sharing that
// KV head. Each 16-key chunk of K/V is staged once in threadgroup memory and
// reused by all eight. A lane holds 8 of the 256 dims, so a key's score is the
// simd_sum of the lanes' partial dots. The softmax is online (running max m,
// running sum l), so no scores[] array bounds the context. Specialized for
// hd = 256, nh = 8 nkv, 256 threads. Blocks of 2/4/8 tokens per threadgroup
// (tests/bench_attn) were slower: 0.8x, 0.8x, 0.35x.
#define FLASH_CHUNK 16
template <bool SEL>
static inline void flash_attn(device const float *q, device const float *k, device const float *v,
                              device const uint *blk, constant sel_args &a, constant uint &pos0,
                              device float *out, constant uint &kv_dim, constant uint &nh,
                              constant float &scale, uint fmt, uint2 tg, uint tid, uint lane, uint warp,
                              threadgroup float4 (*ks)[64], threadgroup float4 (*vs)[64]) {
    const uint kvh = tg.x, t = tg.y, pos = pos0 + t;
    uint n_sel = pos + 1;
    if (SEL) {
        const uint n_pool = pos / a.ratio;
        n_sel = min(a.n_top, n_pool) * a.ratio + pos - n_pool * a.ratio + 1;
    }
    device const uint *bt = blk + (SEL ? (ulong)t * a.n_top : 0);
    const ulong oq = ((ulong)t * nh + kvh * 8 + warp) * 256 + lane * 8;
    device const float4 *qh = (device const float4 *)(q + oq);
    const float4 q0 = qh[0], q1 = qh[1];
    float4 acc0 = 0.0f, acc1 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (uint k0 = 0; k0 < n_sel; k0 += FLASH_CHUNK) {
        const uint valid = min((uint)FLASH_CHUNK, n_sel - k0);
        for (uint i = tid; i < valid * 64; i += 256) {
            const uint row = i / 64, col = i % 64;
            const uint key = SEL ? sel_key(bt, k0 + row, pos, a.ratio, a.n_top) : k0 + row;
            ks[row][col] = kv_elem4(k, fmt, kv_dim, key, kvh * 64 + col);
            vs[row][col] = kv_elem4(v, fmt, kv_dim, key, kvh * 64 + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[FLASH_CHUNK];
        float mn = m;
        for (uint c = 0; c < FLASH_CHUNK; c++) {
            const float d = simd_sum(dot(q0, ks[c][lane * 2]) + dot(q1, ks[c][lane * 2 + 1])) * scale;
            sc[c] = c < valid ? d : -INFINITY;   // rows past valid are stale
            mn = max(mn, sc[c]);
        }
        const float alpha = m > -INFINITY ? exp(m - mn) : 0.0f;
        l *= alpha; acc0 *= alpha; acc1 *= alpha;
        m = mn;
        for (uint c = 0; c < valid; c++) {
            const float p = mn > -INFINITY ? exp(sc[c] - mn) : 0.0f;
            l += p;
            acc0 += p * vs[c][lane * 2];
            acc1 += p * vs[c][lane * 2 + 1];
        }
        // the next chunk must not overwrite K/V while another warp reads them
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *oh = (device float4 *)(out + oq);
    oh[0] = acc0 / l;
    oh[1] = acc1 / l;
}
#define FLASH_KERNEL(NAME, SEL) \
kernel void NAME(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], \
                 device const float *v [[buffer(2)]], constant uint &pos0 [[buffer(3)]], \
                 device float *out [[buffer(5)]], constant uint &kv_dim [[buffer(7)]], \
                 constant uint &nh [[buffer(9)]], constant float &scale [[buffer(10)]], \
                 device const uint *blk [[buffer(11)]], constant sel_args &a [[buffer(12)]], constant uint &fmt [[buffer(13)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], \
                 uint nw [[simdgroups_per_threadgroup]]) { \
    threadgroup float4 ks[FLASH_CHUNK][64]; \
    threadgroup float4 vs[FLASH_CHUNK][64]; \
    if (nw != 8) return; \
    flash_attn<SEL>(q, k, v, blk, a, pos0, out, kv_dim, nh, scale, fmt, tg, tid, lane, warp, ks, vs); \
}
FLASH_KERNEL(t_attn_flash, false)
FLASH_KERNEL(t_attn_flash_sel, true)   // keys from the block lists of t_idx_select

// The prompt tile's attention with one thread per (query head, key) pair: warp =
// query head, lane = one of 32 keys, so a score needs no sum across lanes. The
// chunk's keys are staged as fp16, scored, then replaced by its values; lanes
// then own 8 output dims each. Products are packed fp16 with fp32 sums every
// 32 dims (scores) and every 32 keys (values).
#define PAIR_KEYS 32
template <bool SEL>
static inline void pair_attn(device const float *q, device const float *k, device const float *v,
                             device const uint *blk, constant sel_args &a, constant uint &pos0,
                             device float *out, constant uint &kv_dim, constant uint &nh,
                             constant float &scale, uint fmt, uint2 tg, uint tid, uint lane, uint warp,
                             threadgroup half4 (*st)[65], threadgroup half4 (*qs)[65], threadgroup half (*pw)[34]) {
    const uint kvh = tg.x, t = tg.y, pos = pos0 + t;
    uint n_sel = pos + 1;
    if (SEL) {
        const uint n_pool = pos / a.ratio;
        n_sel = min(a.n_top, n_pool) * a.ratio + pos - n_pool * a.ratio + 1;
    }
    device const uint *bt = blk + (SEL ? (ulong)t * a.n_top : 0);
    const ulong oh = ((ulong)t * nh + kvh * 8 + warp) * 256;
    device const float4 *qd = (device const float4 *)(q + oh);
    qs[warp][lane] = half4(qd[lane]);
    qs[warp][32 + lane] = half4(qd[32 + lane]);
    float4 acc0 = 0.0f, acc1 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (uint k0 = 0; k0 < n_sel; k0 += PAIR_KEYS) {
        const uint valid = min((uint)PAIR_KEYS, n_sel - k0);
        // 8 half4 per thread: a quarter of one row's 32-value blocks
        for (uint i = tid; i < valid * 64; i += 256) {
            const uint row = i / 64, col = i % 64;
            const uint key = SEL ? sel_key(bt, k0 + row, pos, a.ratio, a.n_top) : k0 + row;
            st[row][col] = half4(kv_elem4(k, fmt, kv_dim, key, kvh * 64 + col));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d = 0.0f;
        for (uint c = 0; c < 64; c += 8) {
            half2 h = 0.0h;
            for (uint i = 0; i < 8; i++) {
                const half4 x = qs[warp][c + i], y = st[lane][c + i];
                h = fma(x.xy, y.xy, h);
                h = fma(x.zw, y.zw, h);
            }
            d += float(h.x) + float(h.y);
        }
        const float sc = lane < valid ? d * scale : -INFINITY;   // rows past valid are stale
        const float mn = max(m, simd_max(sc));
        const float p = (lane < valid && mn > -INFINITY) ? exp(sc - mn) : 0.0f;
        pw[warp][lane] = half(p);
        const float alpha = m > -INFINITY ? exp(m - mn) : 0.0f;
        l = l * alpha + simd_sum(p);
        acc0 *= alpha; acc1 *= alpha;
        m = mn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < valid * 64; i += 256) {
            const uint row = i / 64, col = i % 64;
            const uint key = SEL ? sel_key(bt, k0 + row, pos, a.ratio, a.n_top) : k0 + row;
            st[row][col] = half4(kv_elem4(v, fmt, kv_dim, key, kvh * 64 + col));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half4 h0 = 0.0h, h1 = 0.0h;
        for (uint c = 0; c < valid; c++) {
            const half4 w = half4(pw[warp][c]);
            h0 = fma(w, st[c][lane * 2], h0);
            h1 = fma(w, st[c][lane * 2 + 1], h1);
        }
        acc0 += float4(h0); acc1 += float4(h1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *o = (device float4 *)(out + oh + lane * 8);
    o[0] = acc0 / l;
    o[1] = acc1 / l;
}
#define PAIR_KERNEL(NAME, SEL) \
kernel void NAME(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], \
                 device const float *v [[buffer(2)]], constant uint &pos0 [[buffer(3)]], \
                 device float *out [[buffer(5)]], constant uint &kv_dim [[buffer(7)]], \
                 constant uint &nh [[buffer(9)]], constant float &scale [[buffer(10)]], \
                 device const uint *blk [[buffer(11)]], constant sel_args &a [[buffer(12)]], constant uint &fmt [[buffer(13)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], \
                 uint nw [[simdgroups_per_threadgroup]]) { \
    threadgroup half4 st[PAIR_KEYS][65]; \
    threadgroup half4 qs[8][65]; \
    threadgroup half pw[8][34]; \
    if (nw != 8) return; \
    pair_attn<SEL>(q, k, v, blk, a, pos0, out, kv_dim, nh, scale, fmt, tg, tid, lane, warp, st, qs, pw); \
}
PAIR_KERNEL(t_attn_pair, false)
PAIR_KERNEL(t_attn_pair_sel, true)

// One decode token's attention over a key list, any KV format. The key list is
// cut into ATTN_SEGS segments; one threadgroup per (KV head, segment) runs the
// flash loop over its keys and leaves its running max, sum and unnormalized
// output, and attn_merge combines the segments' softmaxes per query head.
#define ATTN_SEGS 16
#define ATTN_PART 260   // m, l, pad, pad, 256 values (16-byte aligned)
struct attn_args { uint n_sel, kv_dim, nh, fmt; float scale; };
// KEYS 0: the list sel. 1: every key. 2: the blocks sel of t_idx_select, for position pos.
template <uint KEYS>
static inline void attn_segment(device const float *q, device const float *k, device const float *v,
                                device const uint *sel, device float *part, constant attn_args &a, uint n_sel,
                                uint pos, uint ratio, uint n_top, uint2 tg, uint tid, uint lane, uint warp,
                                threadgroup float4 (*ks)[64], threadgroup float4 (*vs)[64]) {
    const uint kvh = tg.x, hh = kvh * 8 + warp;
    const uint per = (n_sel + ATTN_SEGS * FLASH_CHUNK - 1) / (ATTN_SEGS * FLASH_CHUNK) * FLASH_CHUNK;
    const uint kb = min(tg.y * per, n_sel), ke = min(kb + per, n_sel);
    device const float4 *qh = (device const float4 *)(q + hh * 256);
    const float4 q0 = qh[lane], q1 = qh[32 + lane];
    float4 acc0 = 0.0f, acc1 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (uint k0 = kb; k0 < ke; k0 += FLASH_CHUNK) {
        const uint valid = min((uint)FLASH_CHUNK, ke - k0);
        for (uint i = tid; i < valid * 64; i += 256) {
            const uint row = i / 64, col = i % 64;
            const uint key = KEYS == 0 ? sel[k0 + row] : KEYS == 1 ? k0 + row : sel_key(sel, k0 + row, pos, ratio, n_top);
            ks[row][col] = kv_elem4(k, a.fmt, a.kv_dim, key, kvh * 64 + col);
            vs[row][col] = kv_elem4(v, a.fmt, a.kv_dim, key, kvh * 64 + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[FLASH_CHUNK];
        float mn = m;
        for (uint c = 0; c < FLASH_CHUNK; c++) {
            const float d = simd_sum(dot(q0, ks[c][lane]) + dot(q1, ks[c][32 + lane])) * a.scale;
            sc[c] = c < valid ? d : -INFINITY;
            mn = max(mn, sc[c]);
        }
        const float alpha = m > -INFINITY ? fast::exp2((m - mn) * 1.44269504f) : 0.0f;
        l *= alpha; acc0 *= alpha; acc1 *= alpha;
        m = mn;
        for (uint c = 0; c < valid; c++) {
            const float p = mn > -INFINITY ? fast::exp2((sc[c] - mn) * 1.44269504f) : 0.0f;
            l += p;
            acc0 = fma(float4(p), vs[c][lane], acc0);
            acc1 = fma(float4(p), vs[c][32 + lane], acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *o = part + (tg.y * a.nh + hh) * ATTN_PART;
    if (lane == 0) { o[0] = m; o[1] = l; }
    device float4 *o4 = (device float4 *)(o + 4);
    o4[lane] = acc0;
    o4[32 + lane] = acc1;
}
kernel void attn_part(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                      device const float *v [[buffer(2)]], device const uint *sel [[buffer(3)]],
                      device float *part [[buffer(4)]], constant attn_args &a [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]],
                      uint nw [[simdgroups_per_threadgroup]]) {
    threadgroup float4 ks[FLASH_CHUNK][64];
    threadgroup float4 vs[FLASH_CHUNK][64];
    if (nw != 8) return;
    attn_segment<0>(q, k, v, sel, part, a, a.n_sel, 0, 1, 0, tg, tid, lane, warp, ks, vs);
}
// attn_part for the few rows of a DFlash step, tg.z = row. With one threadgroup
// per (KV head, row), as in the prompt's kernels, 4 rows are 8 threadgroups and
// leave most of the GPU idle; these are 128.
#define ATTN_FEW(NAME, KEYS) \
kernel void NAME(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], \
                 device const float *v [[buffer(2)]], device const uint *blk [[buffer(3)]], \
                 device float *part [[buffer(4)]], constant attn_args &a [[buffer(5)]], constant sel_args &sa [[buffer(6)]], \
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], \
                 uint nw [[simdgroups_per_threadgroup]]) { \
    threadgroup float4 ks[FLASH_CHUNK][64]; \
    threadgroup float4 vs[FLASH_CHUNK][64]; \
    if (nw != 8) return; \
    const uint t = tg.z, pos = sa.pos0 + t; \
    uint n_sel = pos + 1; \
    if (KEYS == 2) { \
        const uint n_pool = pos / sa.ratio; \
        n_sel = min(sa.n_top, n_pool) * sa.ratio + pos - n_pool * sa.ratio + 1; \
    } \
    attn_segment<KEYS>(q + t * a.nh * 256, k, v, blk + (KEYS == 2 ? t * sa.n_top : 0), part + t * ATTN_SEGS * a.nh * ATTN_PART, \
                       a, n_sel, pos, sa.ratio, sa.n_top, tg.xy, tid, lane, warp, ks, vs); \
}
ATTN_FEW(attn_part_few, 1)
ATTN_FEW(attn_part_few_sel, 2)
// one threadgroup per query head of every row
kernel void attn_merge(device const float *parts [[buffer(0)]], device float *outs [[buffer(1)]],
                       constant attn_args &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    const uint hh = row % a.nh, t = row / a.nh;
    device const float *part = parts + t * ATTN_SEGS * a.nh * ATTN_PART;
    device float4 *out = (device float4 *)(outs + (ulong)(t * a.nh + hh) * 256);
    float m = -INFINITY, l = 0.0f;
    float4 x0 = 0.0f, x1 = 0.0f;
    for (uint g = 0; g < ATTN_SEGS; g++) m = max(m, part[(g * a.nh + hh) * ATTN_PART]);
    for (uint g = 0; g < ATTN_SEGS; g++) {
        device const float *p = part + (g * a.nh + hh) * ATTN_PART;
        const float w = m > -INFINITY ? exp(p[0] - m) : 0.0f;   // 0 for an empty segment
        l += w * p[1];
        device const float4 *p4 = (device const float4 *)(p + 4);
        x0 = fma(float4(w), p4[lane], x0);
        x1 = fma(float4(w), p4[32 + lane], x1);
    }
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    out[lane] = x0 * inv_l;
    out[32 + lane] = x1 * inv_l;
}

// ple_gate over T tokens: key/qry/gated [T][hc][n], val [T][n]
kernel void t_ple_gate(device const float *key [[buffer(0)]], device const float *qry [[buffer(1)]],
                       device const float *val [[buffer(2)]], device float *gated [[buffer(3)]],
                       constant uint &n [[buffer(4)]], constant float &inv [[buffer(5)]],
                       constant uint &hc [[buffer(6)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const ulong row = (ulong)tg.y * hc + tg.x;
    device const float *ks = key + row * n;
    device const float *qs = qry + row * n;
    device float *gs = gated + row * n;
    device const float *vs = val + (ulong)tg.y * n;
    float d = 0.0f;
    for (uint i = lane; i < n; i += 32) d += ks[i] * qs[i];
    d = simd_sum(d) * inv;
    const float mag = sqrt(max(fabs(d), 1e-6f));
    const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + exp(-sgn * mag));
    for (uint i = lane; i < n; i += 32) gs[i] = vs[i] * g;
}

// mm_qg with 64-row x 32-token tiles: half the dequant work per FMA when an
// expert has more than ~16 tokens
kernel void mm_qg32(device const mm_group *grp     [[buffer(0)]],
                    device const float    *x       [[buffer(1)]],
                    device float          *y       [[buffer(2)]],
                    constant mm_args      &a       [[buffer(3)]],
                    device const uint     *tok_idx [[buffer(4)]],
                    uint3 tg  [[threadgroup_position_in_grid]],
                    uint  tid [[thread_index_in_threadgroup]]) {
    const mm_group gr = grp[tg.z];
    if (tg.y * 32 >= gr.cnt) return;
    threadgroup float ws[MM_TK][64];
    threadgroup float xs[MM_TK][32];
    device const uchar *w = (device const uchar *)gr.addr;
    device const float *xb = a.gather ? x : x + (ulong)gr.t0 * a.x_stride;
    mm_tile_t<64, 32, 4, 2>(w, xb, y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0,
                            tg.x * 64, tg.y * 32, gr.cnt, tid, ws, xs);
}

// mm_q with 128-row x 64-token tiles and 8x4 register blocks (more FMAs per
// threadgroup-memory load)
kernel void mm_q84(device const uchar *w       [[buffer(0)]],
                   device const float *x       [[buffer(1)]],
                   device float       *y       [[buffer(2)]],
                   constant mm_args   &a       [[buffer(3)]],
                   device const uint  *tok_idx [[buffer(4)]],
                   uint2 tg  [[threadgroup_position_in_grid]],
                   uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][64];
    mm_tile_t<128, 64, 8, 4>(w, x, y, a, tok_idx, tg.x * 128, tg.y * 64, a.T, tid, ws, xs);
}

// 8x8 register blocks: 128 rows x 128 tokens
kernel void mm_q88(device const uchar *w       [[buffer(0)]],
                   device const float *x       [[buffer(1)]],
                   device float       *y       [[buffer(2)]],
                   constant mm_args   &a       [[buffer(3)]],
                   device const uint  *tok_idx [[buffer(4)]],
                   uint2 tg  [[threadgroup_position_in_grid]],
                   uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][128];
    mm_tile_t<128, 128, 8, 8>(w, x, y, a, tok_idx, tg.x * 128, tg.y * 128, a.T, tid, ws, xs);
}

// grouped expert GEMM, 128 rows x 32 tokens, 4x4 blocks: for experts with
// more than 16 tokens (one dequant of the rows covers up to 32 tokens)
kernel void mm_qgb(device const mm_group *grp     [[buffer(0)]],
                   device const float    *x       [[buffer(1)]],
                   device float          *y       [[buffer(2)]],
                   constant mm_args      &a       [[buffer(3)]],
                   device const uint     *tok_idx [[buffer(4)]],
                   uint3 tg  [[threadgroup_position_in_grid]],
                   uint  tid [[thread_index_in_threadgroup]]) {
    const mm_group gr = grp[tg.z];
    if (tg.y * 32 >= gr.cnt) return;
    threadgroup float ws[MM_TK][128];
    threadgroup float xs[MM_TK][32];
    device const uchar *w = (device const uchar *)gr.addr;
    device const float *xb = a.gather ? x : x + (ulong)gr.t0 * a.x_stride;
    mm_tile_t<128, 32, 4, 4>(w, xb, y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0,
                             tg.x * 128, tg.y * 32, gr.cnt, tid, ws, xs);
}

// fp16 tiles for the experts: 128 rows x 32 tokens (128 threads) and
// 128 x 16 (64 threads); arguments as mm_qg
#define MM_QGP(NAME, TT) \
kernel void NAME(device const mm_group *grp [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
                 constant mm_args &a [[buffer(3)]], device const uint *tok_idx [[buffer(4)]], \
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    const mm_group gr = grp[tg.z]; \
    if (tg.y * TT >= gr.cnt) return; \
    threadgroup half4 ws[128][9]; \
    threadgroup half4 xs[TT][9]; \
    mm_tile_p<128, TT>((device const uchar *)gr.addr, a.gather ? x : x + (ulong)gr.t0 * a.x_stride, \
                       y + (ulong)gr.t0 * a.y_stride, a, tok_idx + gr.t0, tg.x * 128, tg.y * TT, gr.cnt, tid, ws, xs); \
}
MM_QGP(mm_qgp32, 32)
MM_QGP(mm_qgp16, 16)

// t_grms with 256 threads per row and float4 access (n % 4 == 0, n <= 4096)
kernel void t_grms4(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                    device float4 *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                    constant float &eps [[buffer(4)]], constant uint &hc [[buffer(5)]],
                    constant uint &pad [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint s = tg.x, t = tg.y, n4 = n / 4;
    device const float4 *xs = x + ((ulong)t * hc + s) * n4;
    device float4 *ys = y + ((ulong)t * hc + s) * n4 + (ulong)t * (pad / 4);
    device const float4 *ws = w + (ulong)s * n4;
    if (n4 == 512) {
        const float4 v0 = xs[tid], v1 = xs[tid + 256];
        const float sum = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0) part[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint j = 0; j < 8; j++) tot += part[j];
        const float scale = 1.0f / sqrt(tot * (1.0f / 2048.0f) + eps);
        ys[tid]       = v0 * scale * ws[tid];
        ys[tid + 256] = v1 * scale * ws[tid + 256];
        return;
    }
    float4 v[4];
    float sum = 0.0f;
    for (uint j = 0; j < 4; j++) {
        const uint i = tid + j * 256;
        v[j] = i < n4 ? xs[i] : float4(0.0f);
        sum += dot(v[j], v[j]);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0; j < 8; j++) tot += part[j];
    const float scale = 1.0f / sqrt(tot / float(n) + eps);
    for (uint j = 0; j < 4; j++) {
        const uint i = tid + j * 256;
        if (i < n4) ys[i] = v[j] * scale * ws[i];
    }
}

// Split-K mm_q for products with few output tiles (e.g. 8192 -> 260): grid.z
// = K slice of a.pad columns, partial sums to part[z][T][n_out]; mm_sum adds
// the slices in order.
kernel void mm_qsk(device const uchar *w       [[buffer(0)]],
                   device const float *x       [[buffer(1)]],
                   device float       *part    [[buffer(2)]],
                   constant mm_args   &a       [[buffer(3)]],
                   device const uint  *tok_idx [[buffer(4)]],
                   uint3 tg  [[threadgroup_position_in_grid]],
                   uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MM_TK][MM_TR];
    threadgroup float xs[MM_TK][MM_TT];
    device float *yp = part + (ulong)tg.z * a.T * a.n_out;
    mm_tile_t<MM_TR, MM_TT, 4, 4>(w, x, yp, a, tok_idx, tg.x * MM_TR, tg.y * MM_TT, a.T, tid, ws, xs,
                                  tg.z * a.pad, (tg.z + 1) * a.pad, a.n_out);
}

// the last few rows of a matrix, split over k like mm_qsk: 16 x 64 tiles, 32 threads
kernel void mm_qpt(device const uchar *w       [[buffer(0)]],
                   device const float *x       [[buffer(1)]],
                   device float       *part    [[buffer(2)]],
                   constant mm_args   &a       [[buffer(3)]],
                   device const uint  *tok_idx [[buffer(4)]],
                   uint3 tg  [[threadgroup_position_in_grid]],
                   uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 ws[16][9];
    threadgroup half4 xs[64][9];
    mm_tile_p<16, 64>(w, x, part + (ulong)tg.z * a.T * a.n_out, a, tok_idx, tg.x * 16, tg.y * 64, a.T, tid, ws, xs,
                      tg.z * a.pad, (tg.z + 1) * a.pad, a.n_out);
}
// mm_qsk on the fp16 tile, 128 threads
kernel void mm_qskp(device const uchar *w       [[buffer(0)]],
                    device const float *x       [[buffer(1)]],
                    device float       *part    [[buffer(2)]],
                    constant mm_args   &a       [[buffer(3)]],
                    device const uint  *tok_idx [[buffer(4)]],
                    uint3 tg  [[threadgroup_position_in_grid]],
                    uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 ws[64][9];
    threadgroup half4 xs[64][9];
    mm_tile_p<64, 64>(w, x, part + (ulong)tg.z * a.T * a.n_out, a, tok_idx, tg.x * 64, tg.y * 64, a.T, tid, ws, xs,
                      tg.z * a.pad, (tg.z + 1) * a.pad, a.n_out);
}
kernel void mm_sum(device const float *part [[buffer(0)]], device float *y [[buffer(1)]],
                   constant uint &n_out [[buffer(2)]], constant uint &T [[buffer(3)]],
                   constant uint &ns [[buffer(4)]], constant uint &y_stride [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]]) {
    if (g.x >= n_out || g.y >= T) return;
    const ulong plane = (ulong)T * n_out, i = (ulong)g.y * n_out + g.x;
    float acc = 0.0f;
    for (uint z = 0; z < ns; z++) acc += part[z * plane + i];
    y[(ulong)g.y * y_stride + g.x] = acc;
}

// ---- several tokens in one decode step (SG_DFLASH_SPEC) --------------------
// Up to 32 routed slots (token t's k experts are slots t*k ..). few_plan lists
// the distinct experts with the slots that chose them; few_x then decodes an
// expert's rows once and applies them to every slot's input.
constant uint few_type [[function_constant(41)]];
typedef struct { uint e, n, slot[4]; ulong cap; } few_ent;   // cap: 0 in VRAM, 1 host memory, else host memory and captured there
typedef struct {
    ulong arena_lo, arena_hi, temp, tlo, thi;
    uint rec, temp_bytes, slots, reset, groups01, groups2;
} few_args;
kernel void few_plan(device const ulong *xtab [[buffer(0)]], device const uint *topk [[buffer(1)]],
                     device few_ent *ent [[buffer(2)]], device uint *ctr [[buffer(3)]],
                     constant few_args &c [[buffer(4)]], device uint *ind [[buffer(5)]],
                     uint g [[thread_index_in_simdgroup]]) {
    const uint base = c.reset ? 0u : ctr[0];
    const uint e = g < c.slots ? topk[g] : 0xffff0000u + g;
    uint sl[4] = { 0, 0, 0, 0 }, n = 0;
    bool lead = g < c.slots;
    for (uint i = 0; i < 32; i++) {
        if (simd_shuffle(e, i) != e) continue;
        if (i < g) lead = false;
        if (n == 0) sl[0] = i; else if (n == 1) sl[1] = i; else if (n == 2) sl[2] = i; else sl[3] = i;
        n++;
    }
    const uint at = simd_prefix_exclusive_sum(lead ? 1u : 0u), ng = simd_sum(lead ? 1u : 0u);
    ulong a = 0;
    if (lead && e < 256u) a = xtab[e];
    const bool cold = lead && e < 256u && (a < c.arena_lo || a >= c.arena_hi) && (a < c.tlo || a >= c.thi);
    const uint o = base + simd_prefix_exclusive_sum(cold ? 1u : 0u) * c.rec, nc = simd_sum(cold ? 1u : 0u);
    if (lead) {
        ent[at].e = e; ent[at].n = n;
        ent[at].slot[0] = sl[0]; ent[at].slot[1] = sl[1]; ent[at].slot[2] = sl[2]; ent[at].slot[3] = sl[3];
        ent[at].cap = !cold ? 0ul : o + c.rec <= c.temp_bytes ? c.temp + o : 1ul;
    }
    if (g == 0) {
        ctr[0] = min(base + nc * c.rec, c.temp_bytes);
        ind[0] = ng * c.groups01; ind[1] = 1; ind[2] = 1;
        ind[3] = ng * c.groups2; ind[4] = 1; ind[5] = 1;
        ind[6] = ng;
    }
}

static inline uint few_u16(device const uchar *p) { return *(device const ushort *)p; }
static inline uint few_u16(threadgroup const uchar *p) { return *(threadgroup const ushort *)p; }
static inline float few_half(device const uchar *p) { return float(*(device const half *)p); }
static inline float few_half(threadgroup const uchar *p) { return float(*(threadgroup const half *)p); }
template <typename P>
static inline void few_w8(P p, uint i, thread float4 &w0, thread float4 &w1) {
    const uint ib32 = i >> 5, l = (i & 31) >> 3;
    if (iqn_is(few_type)) { iqn_w8(few_type, p, i >> 3, w0, w1); return; }
    uint g0, g1, s; float db = few_half(p);
    if (few_type == 18) {
        P ss = p + 2 + QK_K / 4 + 4 * ib32;
        const uint aux = few_u16(ss) | (few_u16(ss + 2) << 16);
        db *= (0.5f + float(aux >> 28)) * 0.5f;
        const uint s7 = (aux >> (7 * l)) & 127u;
        s = s7 | ((popcount(s7) & 1u) << 7);
        g0 = iq3xxs_grid[p[2 + ib32 * 8 + 2 * l]]; g1 = iq3xxs_grid[p[3 + ib32 * 8 + 2 * l]];
    } else {
        P sc = p + (few_type == 17 ? 66 : 74);
        const uint sb = sc[ib32];
        db *= (0.5f + float(l < 2 ? (sb & 0xf) : (sb >> 4))) * 0.25f;
        ulong grid;
        if (few_type == 17) {
            const uint q = few_u16(p + 2 + 2 * (4 * ib32 + l)), s7 = q >> 9;
            grid = iq2xs_grid[q & 511];
            s = s7 | ((popcount(s7) & 1u) << 7);
        } else {
            grid = iq2s_grid[uint(p[2 + ib32 * 4 + l]) | ((uint(p[66 + ib32]) << (8 - 2 * l)) & 0x300)];
            s = p[34 + ib32 * 4 + l];
        }
        g0 = uint(grid); g1 = uint(grid >> 32);
    }
    w0 = db * u8x4(g0) * sgn4(s, uint4(1, 2, 4, 8));
    w1 = db * u8x4(g1) * sgn4(s, uint4(16, 32, 64, 128));
}
typedef struct { uint n_in, n_out, rb, x_stride, x_div, pad; ulong proj_off; } few_xargs;
template <uint C, typename P>
static inline void few_rows(P rows, device const float *x, device float *y, constant few_xargs &a, thread const uint *slot, uint r0, uint lane) {
    const uint bb = iq_bb(few_type);
    device const float4 *xp[C];
#pragma clang loop unroll(full)
    for (uint c = 0; c < C; c++) xp[c] = (device const float4 *)(x + (ulong)(slot[c] / a.x_div) * a.x_stride) + lane * 2;
    float acc[4][C];
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4; r++)
#pragma clang loop unroll(full)
        for (uint c = 0; c < C; c++) acc[r][c] = 0.0f;
    for (uint b = 0; b < a.n_in / QK_K; b++) {
        float4 x0[C], x1[C];
#pragma clang loop unroll(full)
        for (uint c = 0; c < C; c++) { x0[c] = xp[c][b * 64]; x1[c] = xp[c][b * 64 + 1]; }
#pragma clang loop unroll(full)
        for (uint r = 0; r < 4; r++) {
            float4 w0, w1;
            few_w8(rows + r * a.rb + b * bb, lane * 8, w0, w1);
#pragma clang loop unroll(full)
            for (uint c = 0; c < C; c++) acc[r][c] += dot(w0, x0[c]) + dot(w1, x1[c]);
        }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4; r++)
#pragma clang loop unroll(full)
        for (uint c = 0; c < C; c++) {
            const float v = simd_sum(acc[r][c]);
            if (lane == 0) y[(ulong)slot[c] * a.n_out + r0 + r] = v;
        }
}
kernel void few_x(device const ulong *xtab [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant few_xargs &a [[buffer(3)]], device const few_ent *ent [[buffer(4)]], device uchar *tmp [[buffer(5)]],
                  uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint rg = a.n_out / 4, g = tg / rg, r0 = (tg % rg) * 4;
    const uint e = ent[g].e, n = ent[g].n;
    if (e >= 256u) return;
    const uint slot[4] = { ent[g].slot[0], ent[g].slot[1], ent[g].slot[2], ent[g].slot[3] };
    const ulong cap = ent[g].cap, off = a.proj_off + (ulong)r0 * a.rb;
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    if (cap == 0) {
        if (n == 1)      few_rows<1>(base, x, y, a, slot, r0, lane);
        else if (n == 2) few_rows<2>(base, x, y, a, slot, r0, lane);
        else if (n == 3) few_rows<3>(base, x, y, a, slot, r0, lane);
        else             few_rows<4>(base, x, y, a, slot, r0, lane);
        return;
    }
    // from host memory: one burst into threadgroup memory (and the capture), as matvec_group_xr
    threadgroup uint4 wst[XR_STAGE / 16];
    device const uint4 *s4 = (device const uint4 *)base;
    device uint4 *d4 = (device uint4 *)(tmp + (cap > 1 ? cap - (ulong)tmp : 0) + off);
    for (uint i = lane; i < a.rb / 4; i += 32) {
        const uint4 v = s4[i];
        wst[i] = v;
        if (cap > 1) d4[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *tb = (threadgroup const uchar *)wst;
    if (n == 1)      few_rows<1>(tb, x, y, a, slot, r0, lane);
    else if (n == 2) few_rows<2>(tb, x, y, a, slot, r0, lane);
    else if (n == 3) few_rows<3>(tb, x, y, a, slot, r0, lane);
    else             few_rows<4>(tb, x, y, a, slot, r0, lane);
}

// ---- the routed experts of one token in int8 (SG_XDOT=0: matvec_group_xr) ----
// The IQ grids are small integers, so the weights stay exact; the activations are
// rounded to int8 with one scale per 8 values. Patched by sg_dot_patch like
// mm_dot, never run as compiled: its 16 fma() without a minus are dot products.
constant uint xd_type [[function_constant(60)]];
static inline uint rd16(device const uchar *p) { return *(device const ushort *)p; }
static inline uint rd16(threadgroup const uchar *p) { return *(threadgroup const ushort *)p; }
// weights lane * 8 .. + 7 of a block: int8 in w, their scale returned
template <typename P> static inline float xd_w(P p, uint lane, thread float2 &w) {
    const uint i = lane >> 2, l = lane & 3;
    uint2 g; uint s; float f;
    if (iqn_is(xd_type)) { f = iqn_w(xd_type, p, lane, g); w = as_type<float2>(g); return f; }
    const float d = float(as_type<half>(ushort(rd16(p))));
    if (xd_type == 17) {   // IQ2_XS
        const uint q = rd16(p + 2 + lane * 2), sc = p[2 + 64 + i], s7 = q >> 9;
        g = as_type<uint2>(iq2xs_grid[q & 511]);
        s = s7 | ((popcount(s7) & 1u) << 7);
        f = (0.5f + float(l < 2 ? sc & 15 : sc >> 4)) * 0.25f;
    } else if (xd_type == 22) {   // IQ2_S
        const uint sc = p[2 + 64 + 8 + i];
        g = as_type<uint2>(iq2s_grid[uint(p[2 + lane]) | ((uint(p[2 + 64 + i]) << (8 - 2 * l)) & 0x300)]);
        s = p[2 + 32 + lane];
        f = (0.5f + float(l < 2 ? sc & 15 : sc >> 4)) * 0.25f;
    } else {   // IQ3_XXS
        const uint a = rd16(p + 2 + 64 + 4 * i) | (rd16(p + 4 + 64 + 4 * i) << 16), s7 = (a >> (7 * l)) & 127u;
        const uint q16 = rd16(p + 2 + lane * 2);
        g = uint2(iq3xxs_grid[q16 & 255u], iq3xxs_grid[q16 >> 8]);
        s = s7 | ((popcount(s7) & 1u) << 7);
        f = (0.5f + float(a >> 28)) * 0.5f;
    }
    w = as_type<float2>(uint2(neg4(g.x, s & 15), neg4(g.y, s >> 4)));
    return d * f;
}
// acc: minus the sum
template <typename P> static inline void xd_rows(P base, device const uint4 *x, constant mv_xargs &a, uint lane, thread float *acc) {
    const uint nb = a.n_in / QK_K, bb = iq_bb(xd_type);
    for (uint b = 0; b < nb; b++) {
        const uint4 z = x[b * 32 + lane];
        const float2 xv = as_type<float2>(z.xy);
        const float sx = as_type<float>(z.z);
        float2 w[MVR];
        float sw[MVR];
        MM_UN for (uint r = 0; r < MVR; r++) sw[r] = xd_w(base + r * (uint)a.row_bytes + b * bb, lane, w[r]);
        MM_UN for (uint r = 0; r < MVR; r++) {
            float h = fma(w[r].x, xv.x, 0.0f);
            h = fma(w[r].y, xv.y, h);
            acc[r] = fma(-(float(as_type<int>(h)) * sw[r]), sx, acc[r]);
        }
    }
}
kernel void mv_xdot(device const ulong *xtab [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                    constant mv_xargs &a [[buffer(3)]], device const uint *topk [[buffer(4)]], device const ulong *cap [[buffer(5)]],
                    device uchar *tmp [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    const uint rows_g = a.n_out / MVR, g = tg / rows_g, r0 = (tg % rows_g) * MVR;
    const uint e = topk[g];
    if (e >= 256u) return;
    const ulong off = a.proj_off + (ulong)r0 * a.row_bytes, ca = cap[g];
    if (ca == 1) return;   // computed on the CPU
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    device const uint4 *xg = x + (ulong)g * (a.x_stride / 8);
    float acc[MVR];
    MM_UN for (uint r = 0; r < MVR; r++) acc[r] = 0.0f;
    if (ca == 0) xd_rows(base, xg, a, lane, acc);
    else {   // from host memory: one burst into threadgroup memory and the capture, as matvec_group_xr
        threadgroup uint4 wst[XR_STAGE / 16];
        device const uint4 *s4 = (device const uint4 *)base;
        device uint4 *d4 = (device uint4 *)(tmp + (ca - (ulong)tmp) + off);
        for (uint i = lane; i < (uint)a.row_bytes / 4; i += 32) { const uint4 v = s4[i]; wst[i] = v; d4[i] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xd_rows((threadgroup const uchar *)wst, xg, a, lane, acc);
    }
    MM_UN for (uint r = 0; r < MVR; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) y[(ulong)g * a.n_out + r0 + r] = -s;
    }
}
// Fused gate + up in one dispatch: reads packed x once, computes 4 gate + 4 up rows,
// writes gate -> y and up -> y2 (followed by smxdp). 32 fma() patched, no exp() fmas.
kernel void mv_xdot_gu(device const ulong *xtab [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                       constant mv_xargs &a [[buffer(3)]], device const uint *topk [[buffer(4)]], device const ulong *cap [[buffer(5)]],
                       device uchar *tmp [[buffer(6)]], constant ulong &up_off [[buffer(7)]], device float *y2 [[buffer(8)]],
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    const uint rows_g = a.n_out / MVR, g = tg / rows_g, r0 = (tg % rows_g) * MVR;
    const uint e = topk[g];
    if (e >= 256u) return;
    const ulong off_g = a.proj_off + (ulong)r0 * a.row_bytes, off_u = up_off + (ulong)r0 * a.row_bytes, ca = cap[g];
    if (ca == 1) return;
    device const uchar *base_g = (device const uchar *)(xtab[e] + off_g);
    device const uchar *base_u = (device const uchar *)(xtab[e] + off_u);
    device const uint4 *xg = x + (ulong)g * (a.x_stride / 8);
    float acc_g[MVR], acc_u[MVR];
    MM_UN for (uint r = 0; r < MVR; r++) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    if (ca == 0) {
        const uint nb = a.n_in / QK_K, bb = iq_bb(xd_type);
        for (uint b = 0; b < nb; b++) {
            const uint4 z = xg[b * 32 + lane];
            const float2 xv = as_type<float2>(z.xy);
            const float sx = as_type<float>(z.z);
            float2 w[MVR];
            float sw[MVR];
            MM_UN for (uint r = 0; r < MVR; r++) sw[r] = xd_w(base_g + r * (uint)a.row_bytes + b * bb, lane, w[r]);
            MM_UN for (uint r = 0; r < MVR; r++) {
                float h = fma(w[r].x, xv.x, 0.0f);
                h = fma(w[r].y, xv.y, h);
                acc_g[r] = fma(-(float(as_type<int>(h)) * sw[r]), sx, acc_g[r]);
            }
            MM_UN for (uint r = 0; r < MVR; r++) sw[r] = xd_w(base_u + r * (uint)a.row_bytes + b * bb, lane, w[r]);
            MM_UN for (uint r = 0; r < MVR; r++) {
                float h = fma(w[r].x, xv.x, 0.0f);
                h = fma(w[r].y, xv.y, h);
                acc_u[r] = fma(-(float(as_type<int>(h)) * sw[r]), sx, acc_u[r]);
            }
        }
    } else {
        threadgroup uint4 wst[XR_STAGE / 16];
        const uint nq = (uint)a.row_bytes / 4;
        device const uint4 *sg = (device const uint4 *)base_g;
        device uint4 *dg = (device uint4 *)(tmp + (ca - (ulong)tmp) + off_g);
        for (uint i = lane; i < nq; i += 32) { const uint4 v = sg[i]; wst[i] = v; dg[i] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xd_rows((threadgroup const uchar *)wst, xg, a, lane, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uint4 *su = (device const uint4 *)base_u;
        device uint4 *du = (device uint4 *)(tmp + (ca - (ulong)tmp) + off_u);
        for (uint i = lane; i < nq; i += 32) { const uint4 v = su[i]; wst[i] = v; du[i] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xd_rows((threadgroup const uchar *)wst, xg, a, lane, acc_u);
    }
    MM_UN for (uint r = 0; r < MVR; r++) {
        const float gv = -simd_sum(acc_g[r]);
        const float uv = -simd_sum(acc_u[r]);
        if (lane == 0) {
            y[(ulong)g * a.n_out + r0 + r] = gv;
            y2[(ulong)g * a.n_out + r0 + r] = uv;
        }
    }
}
// 8 rows per simdgroup for short-K projections (down: 512 -> 2048): halves threadgroups and x reads,
// doubles cold PCIe burst size (8 * row_bytes <= XR_STAGE). 32 fma() patched.
template <typename P> static inline void xd_rows8(P base, device const uint4 *x, constant mv_xargs &a, uint lane, thread float *acc) {
    const uint nb = a.n_in / QK_K, bb = iq_bb(xd_type);
    for (uint b = 0; b < nb; b++) {
        const uint4 z = x[b * 32 + lane];
        const float2 xv = as_type<float2>(z.xy);
        const float sx = as_type<float>(z.z);
        MM_UN for (uint grp = 0; grp < 2; grp++) {
            float2 w[4];
            float sw[4];
            MM_UN for (uint r = 0; r < 4; r++) sw[r] = xd_w(base + (grp * 4 + r) * (uint)a.row_bytes + b * bb, lane, w[r]);
            MM_UN for (uint r = 0; r < 4; r++) {
                float h = fma(w[r].x, xv.x, 0.0f);
                h = fma(w[r].y, xv.y, h);
                acc[grp * 4 + r] = fma(-(float(as_type<int>(h)) * sw[r]), sx, acc[grp * 4 + r]);
            }
        }
    }
}
kernel void mv_xdot_8(device const ulong *xtab [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                      constant mv_xargs &a [[buffer(3)]], device const uint *topk [[buffer(4)]], device const ulong *cap [[buffer(5)]],
                      device uchar *tmp [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    const uint rows_g = a.n_out / 8, g = tg / rows_g, r0 = (tg % rows_g) * 8;
    const uint e = topk[g];
    if (e >= 256u) return;
    const ulong off = a.proj_off + (ulong)r0 * a.row_bytes, ca = cap[g];
    if (ca == 1) return;
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    device const uint4 *xg = x + (ulong)g * (a.x_stride / 8);
    float acc[8];
    MM_UN for (uint r = 0; r < 8; r++) acc[r] = 0.0f;
    if (ca == 0) xd_rows8(base, xg, a, lane, acc);
    else {
        threadgroup uint4 wst[XR_STAGE / 16];
        device const uint4 *s4 = (device const uint4 *)base;
        device uint4 *d4 = (device uint4 *)(tmp + (ca - (ulong)tmp) + off);
        for (uint i = lane; i < (uint)a.row_bytes / 2; i += 32) { const uint4 v = s4[i]; wst[i] = v; d4[i] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xd_rows8((threadgroup const uchar *)wst, xg, a, lane, acc);
    }
    MM_UN for (uint r = 0; r < 8; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) y[(ulong)g * a.n_out + r0 + r] = -s;
    }
}
// few_x in int8: the inputs packed by xd_pack, an expert's rows read once for up to
// 4 slots. Patched like mv_xdot; 160 fma() without a minus.
template <uint C, typename P>
static inline void few_xd_rows(P rows, device const uint4 *x, device float *y, constant few_xargs &a, thread const uint *slot, uint r0, uint lane) {
    const uint nb = a.n_in / QK_K, bb = iq_bb(xd_type);
    device const uint4 *xp[C];
    MM_UN for (uint c = 0; c < C; c++) xp[c] = x + (ulong)(slot[c] / a.x_div) * (a.x_stride / 8) + lane;
    float acc[4][C];   // minus the sums
    MM_UN for (uint r = 0; r < 4; r++) MM_UN for (uint c = 0; c < C; c++) acc[r][c] = 0.0f;
    for (uint b = 0; b < nb; b++) {
        uint4 z[C];
        MM_UN for (uint c = 0; c < C; c++) z[c] = xp[c][b * 32];
        MM_UN for (uint r = 0; r < 4; r++) {
            float2 w;
            const float sw = xd_w(rows + r * a.rb + b * bb, lane, w);
            MM_UN for (uint c = 0; c < C; c++) {
                const float2 xv = as_type<float2>(z[c].xy);
                float h = fma(w.x, xv.x, 0.0f);
                h = fma(w.y, xv.y, h);
                acc[r][c] = fma(-(float(as_type<int>(h)) * sw), as_type<float>(z[c].z), acc[r][c]);
            }
        }
    }
    MM_UN for (uint r = 0; r < 4; r++) MM_UN for (uint c = 0; c < C; c++) {
        const float v = simd_sum(acc[r][c]);
        if (lane == 0) y[(ulong)slot[c] * a.n_out + r0 + r] = -v;
    }
}
kernel void few_xdot(device const ulong *xtab [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                     constant few_xargs &a [[buffer(3)]], device const few_ent *ent [[buffer(4)]], device uchar *tmp [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint rg = a.n_out / 4, g = tg / rg, r0 = (tg % rg) * 4;
    const uint e = ent[g].e, n = ent[g].n;
    if (e >= 256u) return;
    const uint slot[4] = { ent[g].slot[0], ent[g].slot[1], ent[g].slot[2], ent[g].slot[3] };
    const ulong cap = ent[g].cap, off = a.proj_off + (ulong)r0 * a.rb;
    device const uchar *base = (device const uchar *)(xtab[e] + off);
    if (cap == 0) {
        if (n == 1)      few_xd_rows<1>(base, x, y, a, slot, r0, lane);
        else if (n == 2) few_xd_rows<2>(base, x, y, a, slot, r0, lane);
        else if (n == 3) few_xd_rows<3>(base, x, y, a, slot, r0, lane);
        else             few_xd_rows<4>(base, x, y, a, slot, r0, lane);
        return;
    }
    threadgroup uint4 wst[XR_STAGE / 16];   // from host memory, as few_x
    device const uint4 *s4 = (device const uint4 *)base;
    device uint4 *d4 = (device uint4 *)(tmp + (cap > 1 ? cap - (ulong)tmp : 0) + off);
    for (uint i = lane; i < a.rb / 4; i += 32) {
        const uint4 v = s4[i];
        wst[i] = v;
        if (cap > 1) d4[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *tb = (threadgroup const uchar *)wst;
    if (n == 1)      few_xd_rows<1>(tb, x, y, a, slot, r0, lane);
    else if (n == 2) few_xd_rows<2>(tb, x, y, a, slot, r0, lane);
    else if (n == 3) few_xd_rows<3>(tb, x, y, a, slot, r0, lane);
    else             few_xd_rows<4>(tb, x, y, a, slot, r0, lane);
}
// 8 activations a thread: int8, and their scale
kernel void xd_pack(device const float4 *x [[buffer(0)]], device uint4 *z [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const float4 v0 = x[i * 2], v1 = x[i * 2 + 1], m4 = max(fabs(v0), fabs(v1));
    const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), inv = m > 0.0f ? 127.0f / m : 0.0f;
    z[i] = uint4(as_type<uint>(char4(rint(v0 * inv))), as_type<uint>(char4(rint(v1 * inv))), as_type<uint>(m / 127.0f), 0);
}

// Fused silu_mul + xd_pack: computes silu(h1) * h2 for 8 elements and writes int8 + scale directly to z.
kernel void silu_mul_xdpack(device const float4 *h1 [[buffer(0)]], device const float4 *h2 [[buffer(1)]],
                            device uint4 *z [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float4 a0 = h1[i * 2], a1 = h1[i * 2 + 1];
    const float4 v0 = (a0 / (1.0f + exp(-a0))) * h2[i * 2];
    const float4 v1 = (a1 / (1.0f + exp(-a1))) * h2[i * 2 + 1];
    const float4 m4 = max(fabs(v0), fabs(v1));
    const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), inv = m > 0.0f ? 127.0f / m : 0.0f;
    z[i] = uint4(as_type<uint>(char4(rint(v0 * inv))), as_type<uint>(char4(rint(v1 * inv))), as_type<uint>(m / 127.0f), 0);
}

// ---- one token through a repacked matrix in int8 (SG_RPDOT=0: matvec_rp) ----
// As gx_mvd of genx.metal: x rounded to int8 with a scale for each 16 values and
// the sum of the rounded ones for the offsets of Q5_K and Q6_K; the weights stay
// exact. Patched by sg_dot_patch, never run as compiled: the 32 fma() without a
// minus are dot products.
constant bool rpd_inl_c [[function_constant(24)]];   // the kernel rounds x itself
constant bool rpd_inl = is_function_constant_defined(rpd_inl_c) ? rpd_inl_c : false;
constant bool rpd_nar_c [[function_constant(25)]];   // rows of 256 weights: 4 x 4 rows a simdgroup
constant bool rpd_nar = is_function_constant_defined(rpd_nar_c) ? rpd_nar_c : false;
static inline void rpd_i8(thread const float4 *v, thread uint4 *z, thread float4 &p) {
    MM_UN for (uint hf = 0; hf < 2; hf++) {
        float4 m4 = 0.0f, t = 0.0f;
        MM_UN for (uint i = 0; i < 4; i++) m4 = max(m4, fabs(v[hf * 4 + i]));
        const float m = max(max(m4.x, m4.y), max(m4.z, m4.w)), s = m * (1.0f / 127.0f), inv = m > 0.0f ? fast::exp2(-fast::log2(s)) : 0.0f;   // a division would bring multiply-adds of its own
        MM_UN for (uint i = 0; i < 4; i++) { const float4 q = rint(v[hf * 4 + i] * inv); z[hf][i] = as_type<uint>(char4(q)); t += q; }
        p[hf] = s; p[2 + hf] = -(t.x + t.y + t.z + t.w) * s;
    }
}
kernel void rpd_pack(device const float4 *x [[buffer(0)]], device uint4 *z [[buffer(1)]], uint c [[thread_position_in_grid]]) {
    float4 v[8], p; uint4 o[2];
    MM_UN for (uint i = 0; i < 8; i++) v[i] = x[c * 8 + i];
    rpd_i8(v, o, p);
    z[c * 3] = o[0]; z[c * 3 + 1] = o[1]; z[c * 3 + 2] = as_type<uint4>(p);
}
static inline uint rp_perm(uint a, uint b, uint c) { return median3(a, b, c); }
static inline uint4 rp_nl_bytes(uint zero) { return uint4(0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u) ^ zero; }
static inline uint rp_nlb(uint v, uint4 t) {
    const uint lo = rp_perm(t.y, t.x, v), hi = rp_perm(t.w, t.z, v & 0x07070707u), s = v >> 3 & 0x01010101u, m = (s << 8) - s;
    return (hi & m) | (lo & ~m);
}
static inline uint4 rpd_b16(thread const rp_chunk &r, uint hf, uint4 nlt) {
    if (rp_t == 208) return hf ? r.b : r.a;
    const uint4 n = (hf ? r.a >> 4 : r.a) & 0x0F0F0F0Fu;
    if (rp20(rp_t)) return uint4(rp_nlb(n.x, nlt), rp_nlb(n.y, nlt), rp_nlb(n.z, nlt), rp_nlb(n.w, nlt));
    if (rp4(rp_t)) return n;
    if (rp5(rp_t)) return n | (((uint4(r.h.x) >> (4 * hf + uint4(0, 1, 2, 3))) & 0x01010101u) << 4);
    return n | (((uint4(r.h[hf]) >> uint4(0, 2, 4, 6)) & 0x03030303u) << 4);
}
kernel void mv_rpd(device const uchar *w [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                   constant uint &n_in [[buffer(3)]], constant ulong &row_bytes [[buffer(4)]], threadgroup float *part [[threadgroup(0)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = rpd_nar ? tg * 16 + lane / 8 * 4 : tg * 4, nc = n_in / 32;
    const uint4 nlt = rp20(rp_t) ? rp_nl_bytes(n_in & 1u) : uint4(0);
    device const uchar *q = w + (ulong)r0 * row_bytes;
    float acc[4];   // minus the sums
    MM_UN for (uint r = 0; r < 4; r++) acc[r] = 0.0f;
    for (uint c = rpd_nar ? lane & 7 : sg * 32 + lane; c < nc; c += 32 * rp_g) {
        uint4 z[2]; float4 p;
        if (rpd_inl) {
            float4 v[8];
            MM_UN for (uint i = 0; i < 8; i++) v[i] = ((device const float4 *)x)[c * 8 + i];
            rpd_i8(v, z, p);
        } else { z[0] = x[c * 3]; z[1] = x[c * 3 + 1]; p = as_type<float4>(x[c * 3 + 2]); }
        const float2 pc = p.zw * 32.0f;
        MM_UN for (uint r = 0; r < 4; r++) {
            const rp_chunk k = rp_load(rp_t, q + r * (uint)row_bytes, nc, c);
            MM_UN for (uint hf = 0; hf < 2; hf++) {
                const float4 a = as_type<float4>(rpd_b16(k, hf, nlt)), v = as_type<float4>(z[hf]);
                float h = fma(a.x, v.x, 0.0f);
                h = fma(a.y, v.y, h); h = fma(a.z, v.z, h); h = fma(a.w, v.w, h);
                acc[r] = fma(-(float(as_type<int>(h)) * k.s[hf]), p[hf], acc[r]);
                if (rp6(rp_t)) acc[r] = fma(-k.s[hf], pc[hf], acc[r]);
                if (rp4(rp_t) || rp5(rp_t)) acc[r] = fma(-k.m[hf], p[2 + hf], acc[r]);
            }
        }
    }
    if (rpd_nar) {
        MM_UN for (uint r = 0; r < 4; r++) {
            float s = acc[r];
            s += simd_shuffle_xor(s, ushort(1)); s += simd_shuffle_xor(s, ushort(2)); s += simd_shuffle_xor(s, ushort(4));
            if ((lane & 7) == 0) y[r0 + r] = -s;
        }
        return;
    }
    if (rp_g == 1) {
        MM_UN for (uint r = 0; r < 4; r++) { const float s = simd_sum(acc[r]); if (lane == 0) y[r0 + r] = -s; }
        return;
    }
    MM_UN for (uint r = 0; r < 4; r++) { const float s = simd_sum(acc[r]); if (lane == 0) part[sg * 4 + r] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4) {
        float s = 0.0f;
        for (uint g = 0; g < rp_g; g++) s += part[g * 4 + lane];
        y[r0 + lane] = -s;
    }
}
// The same for the 2 to 4 tokens of a drafted step, which share each read of the weights: as mm_few_rp, x from few_rpx.
constant uint rpd_c [[function_constant(26)]];   // tokens a group
kernel void few_rpd(device const uchar *w [[buffer(0)]], device const uint4 *x [[buffer(1)]], device float *y [[buffer(2)]], constant mm_args &a [[buffer(3)]],
                    threadgroup float4 *part [[threadgroup(0)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = rpd_nar ? tg * 16 + lane / 8 * 4 : tg * rp_r, nc = a.n_in / 32;
    const uint4 nlt = rp20(rp_t) ? rp_nl_bytes(a.n_in & 1u) : uint4(0);
    device const uchar *q = w + (ulong)r0 * a.row_bytes;
    float acc[4][4];   // minus the sums
    MM_UN for (uint r = 0; r < rp_r; r++) MM_UN for (uint j = 0; j < rpd_c; j++) acc[r][j] = 0.0f;
    for (uint c = rpd_nar ? lane & 7 : sg * 32 + lane; c < nc; c += 32 * rp_g) {
        uint4 z[4][2]; float4 p[4];
        MM_UN for (uint j = 0; j < rpd_c; j++) { device const uint4 *xr = x + (j * nc + c) * 3; z[j][0] = xr[0]; z[j][1] = xr[1]; p[j] = as_type<float4>(xr[2]); }
        MM_UN for (uint r = 0; r < rp_r; r++) {
            const rp_chunk k = rp_load(rp_t, q + r * (uint)a.row_bytes, nc, c);
            MM_UN for (uint hf = 0; hf < 2; hf++) {
                const float4 b = as_type<float4>(rpd_b16(k, hf, nlt));
                MM_UN for (uint j = 0; j < rpd_c; j++) {
                    const float4 v = as_type<float4>(z[j][hf]);
                    const float2 pc = p[j].zw * 32.0f;
                    float h = fma(b.x, v.x, 0.0f);
                    h = fma(b.y, v.y, h); h = fma(b.z, v.z, h); h = fma(b.w, v.w, h);
                    acc[r][j] = fma(-(float(as_type<int>(h)) * k.s[hf]), p[j][hf], acc[r][j]);
                    if (rp6(rp_t)) acc[r][j] = fma(-k.s[hf], pc[hf], acc[r][j]);
                    if (rp4(rp_t) || rp5(rp_t)) acc[r][j] = fma(-k.m[hf], p[j][2 + hf], acc[r][j]);
                }
            }
        }
    }
    if (rpd_nar) {
        MM_UN for (uint r = 0; r < 4; r++) MM_UN for (uint j = 0; j < rpd_c; j++) {
            float s = acc[r][j];
            s += simd_shuffle_xor(s, ushort(1)); s += simd_shuffle_xor(s, ushort(2)); s += simd_shuffle_xor(s, ushort(4));
            if ((lane & 7) == 0) y[(ulong)j * a.y_stride + r0 + r] = -s;
        }
        return;
    }
    if (rp_g == 1) {
        MM_UN for (uint r = 0; r < rp_r; r++) MM_UN for (uint j = 0; j < rpd_c; j++) { const float s = simd_sum(acc[r][j]); if (lane == 0) y[(ulong)j * a.y_stride + r0 + r] = -s; }
        return;
    }
    MM_UN for (uint r = 0; r < rp_r; r++) { float4 s = 0.0f; MM_UN for (uint j = 0; j < rpd_c; j++) s[j] = simd_sum(acc[r][j]); if (lane == 0) part[sg * rp_r + r] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < rp_r) {
        float4 s = 0.0f;
        for (uint g = 0; g < rp_g; g++) s += part[g * rp_r + lane];
        MM_UN for (uint j = 0; j < rpd_c; j++) y[(ulong)j * a.y_stride + r0 + lane] = -s[j];
    }
}
kernel void few_rpx(device const float4 *x [[buffer(0)]], device uint4 *z [[buffer(1)]], constant uint2 &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {   // a: x_stride / 4, chunks a row
    float4 v[8], p; uint4 o[2];
    MM_UN for (uint i = 0; i < 8; i++) v[i] = x[g.y * a.x + g.x * 8 + i];
    rpd_i8(v, o, p);
    device uint4 *q = z + (g.y * a.y + g.x) * 3;
    q[0] = o[0]; q[1] = o[1]; q[2] = as_type<uint4>(p);
}
// y = W x for F32 rows: 4 rows a group, two simdgroups, a lane reads 4 float4 of
// each row and of x before it computes. 2048 x 256: 8.3 us, 28.7 with matvec_sw,
// which waits for every read.
kernel void matvec_f32(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                       constant uint &n_in [[buffer(3)]], constant ulong &row_bytes [[buffer(4)]], threadgroup float *part [[threadgroup(0)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *p = w + (ulong)(tg * 4) * row_bytes;
    float4 acc[4];
    MM_UN for (uint r = 0; r < 4; r++) acc[r] = 0.0f;
    for (uint c = (sg * 32 + lane) * 4; c < n_in / 4; c += 32 * 2 * 4) {
        float4 v[4], q[4][4];
        MM_UN for (uint i = 0; i < 4; i++) v[i] = x[c + i];
        MM_UN for (uint r = 0; r < 4; r++) MM_UN for (uint i = 0; i < 4; i++) q[r][i] = ((device const float4 *)(p + r * (uint)row_bytes))[c + i];
        MM_UN for (uint i = 0; i < 4; i++) MM_UN for (uint r = 0; r < 4; r++) acc[r] = fma(q[r][i], v[i], acc[r]);
    }
    MM_UN for (uint r = 0; r < 4; r++) {
        const float s = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
        if (lane == 0) part[sg * 4 + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4) y[tg * 4 + lane] = part[lane] + part[4 + lane];
}

// y = W x for BF16 rows: 4 rows a group, two simdgroups, 4 ushort4 per lane -> float4.
kernel void matvec_bf16(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                        constant uint &n_in [[buffer(3)]], constant ulong &row_bytes [[buffer(4)]], threadgroup float *part [[threadgroup(0)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *p = w + (ulong)(tg * 4) * row_bytes;
    float4 acc[4];
    MM_UN for (uint r = 0; r < 4; r++) acc[r] = 0.0f;
    for (uint c = (sg * 32 + lane) * 4; c < n_in / 4; c += 32 * 2 * 4) {
        float4 v[4];
        ushort4 q[4][4];
        MM_UN for (uint i = 0; i < 4; i++) v[i] = x[c + i];
        MM_UN for (uint r = 0; r < 4; r++) MM_UN for (uint i = 0; i < 4; i++) q[r][i] = ((device const ushort4 *)(p + r * (uint)row_bytes))[c + i];
        MM_UN for (uint i = 0; i < 4; i++) MM_UN for (uint r = 0; r < 4; r++) acc[r] = fma(as_type<float4>(uint4(q[r][i]) << 16), v[i], acc[r]);
    }
    MM_UN for (uint r = 0; r < 4; r++) {
        const float s = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
        if (lane == 0) part[sg * 4 + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4) y[tg * 4 + lane] = part[lane] + part[4 + lane];
}
